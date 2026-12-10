# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit and end-to-end tests for batch=2 CFG-style logit guidance (Coarse / Fine Style)."""

import os
import unittest

import mlx.core as mx
import mlx.utils
import numpy as np
import sequence_layers.mlx as sl
from magenta_rt import paths
from magenta_rt.config import DROPOUT_ALPHA_CONSTANT, ModelSpec
from magenta_rt.mlx import depthformer, load_weights as lw, model, spectrostream, system


def _log_softmax_np(x: np.ndarray) -> np.ndarray:
  m = np.max(x, axis=-1, keepdims=True)
  e = np.exp(x - m)
  return (x - m) - np.log(np.sum(e, axis=-1, keepdims=True))


def _resolve_optional_checkpoint(model_name: str):
  ckpt_name = system._CHECKPOINT_REGISTRY.get(model_name)
  if not ckpt_name:
    return None
  try:
    path = paths.resolve_checkpoint(ckpt_name)
    return path if path.exists() else None
  except OSError:
    return None


_PARITY_MODEL = os.environ.get("MRT_PARITY_MODEL", "mrt3_base")
_PARITY_CHECKPOINT = _resolve_optional_checkpoint(_PARITY_MODEL)
_E2E_ATOL = 1e-4
_E2E_STEPS = 3


def _step_and_capture_logits(sampler, cond, state, constants, forced_tokens=None):
  """Run one streaming step and capture pre-guidance and post-guidance logits.

  Returns:
    (sampled_tokens_np [B, 1, Q], new_state, raw_logits_list, post_guidance_list)
  """
  raw_logits = []
  post_guidance = []
  orig_apply = depthformer._apply_logit_guidance
  orig_sample = depthformer._sample_categorical_with_temperature

  def wrapped_apply(logits, coarse_style, fine_style, cutoff, rvq_index):
    mx.eval(logits)
    raw_logits.append(np.array(logits))
    out = orig_apply(logits, coarse_style, fine_style, cutoff, rvq_index)
    mx.eval(out)
    post_guidance.append(np.array(out))
    return out

  def wrapped_sample(logits, *args, **kwargs):
    if kwargs.get("logit_guidance_coarse_style") is None:
      mx.eval(logits.values)
      raw_logits.append(np.array(logits.values))
    return orig_sample(logits, *args, **kwargs)

  step_constants = dict(constants)
  if forced_tokens is not None:
    step_constants[depthformer.FORCED_OUTPUT_CONSTANT] = forced_tokens

  depthformer._apply_logit_guidance = wrapped_apply
  depthformer._sample_categorical_with_temperature = wrapped_sample
  try:
    y, new_state = sampler.step(
        cond, state, training=False, constants=step_constants
    )
    mx.eval(y.values)
  finally:
    depthformer._apply_logit_guidance = orig_apply
    depthformer._sample_categorical_with_temperature = orig_sample

  return np.array(y.values), new_state, raw_logits, post_guidance


def _make_distinct_conditioning_rows(exp, seed: int = 123):
  """Build two distinct [1, 1, C] conditioning rows with shared audio tokens."""
  rng = np.random.default_rng(seed)
  c = exp.input_num_channels
  cond0 = np.full((1, 1, c), 7, dtype=np.int32)
  cond1 = np.full((1, 1, c), 7, dtype=np.int32)
  # Distinct MusicCoCa tokens (first 12 slots)
  cond0[0, 0, :12] = rng.integers(7, 100, size=12)
  cond1[0, 0, :12] = rng.integers(100, 200, size=12)
  # Shared input audio tokens (next 8 slots)
  if c >= 20:
    shared_audio = rng.integers(7, 100, size=8)
    cond0[0, 0, 12:20] = shared_audio
    cond1[0, 0, 12:20] = shared_audio
  # Distinct role token if present (slot 20); valid CFG tokens if present (slots 21+)
  if c > 20:
    cond0[0, 0, 20] = 8
    cond1[0, 0, 20] = 6  # masked role
    for idx in range(21, c):
      cond0[0, 0, idx] = 16
      cond1[0, 0, idx] = 16
  return cond0, cond1


def _assert_e2e_logit_guidance_parity(
    test_case: unittest.TestCase,
    sampler,
    exp,
    *,
    num_steps: int = _E2E_STEPS,
    atol: float = _E2E_ATOL,
):
  """End-to-end float32 parity check of batch=2 logit guidance vs batch=1.

  Verifies over `num_steps` autoregressive streaming steps (feeding the exact
  same sampled tokens to both runs each step):
    1. w = 0, identical rows: row-0 logits ≈ batch=1 logits, and combined
       log-probs ≈ log_softmax(batch=1 logits).
    2. w = 0, distinct rows: row-0 logits ≈ batch=1(row 0) logits, and combined
       log-probs ≈ log_softmax(batch=1(row 0) logits) (no cross-batch leakage).
    3. w = 1, distinct rows: row-1 logits ≈ batch=1(row 1) logits, and combined
       log-probs ≈ log_softmax(batch=1(row 1) logits).
    4. Split coarse/fine (coarse=0, fine=1, cutoff=3): CB 0..2 match
       log_softmax(batch=1(row 0)) and CB 3..11 match log_softmax(batch=1(row 1)).
  """
  input_spec = sl.ChannelSpec(shape=(exp.input_num_channels,), dtype=mx.int32)
  base_constants = {
      "temperature": mx.array([1.3], mx.float32),
      "top_k": mx.array([40], mx.int32),
      DROPOUT_ALPHA_CONSTANT: mx.array([0.9], mx.float32),
  }

  cond0, cond1 = _make_distinct_conditioning_rows(exp)
  c_b1_r0 = sl.Sequence(mx.array(cond0), mx.array([[True]]))
  c_b1_r1 = sl.Sequence(mx.array(cond1), mx.array([[True]]))
  c_b2_same = sl.Sequence(
      mx.array(np.concatenate([cond0, cond0], axis=0)),
      mx.array([[True], [True]]),
  )
  c_b2_diff = sl.Sequence(
      mx.array(np.concatenate([cond0, cond1], axis=0)),
      mx.array([[True], [True]]),
  )

  # Run batch=1 on row 0 unforced to collect realistic sampled tokens + logits.
  st_b1_r0 = sampler.get_initial_state(
      1, input_spec, training=False, constants=base_constants
  )
  b1_r0_tokens = []
  b1_r0_logits = []
  for _ in range(num_steps):
    y, st_b1_r0, raw, _ = _step_and_capture_logits(
        sampler, c_b1_r0, st_b1_r0, base_constants
    )
    b1_r0_tokens.append(y[:, 0, :])  # [1, Q]
    b1_r0_logits.append(raw)

  # Run batch=1 on row 1 forced with the same sampled tokens as row 0 (for
  # split coarse/fine comparison) AND unforced (for w=1 comparison).
  st_b1_r1_shared = sampler.get_initial_state(
      1, input_spec, training=False, constants=base_constants
  )
  b1_r1_shared_logits = []
  for step_idx in range(num_steps):
    forced_1 = mx.array(b1_r0_tokens[step_idx], dtype=mx.int32)
    _, st_b1_r1_shared, raw, _ = _step_and_capture_logits(
        sampler, c_b1_r1, st_b1_r1_shared, base_constants, forced_tokens=forced_1
    )
    b1_r1_shared_logits.append(raw)

  st_b1_r1_own = sampler.get_initial_state(
      1, input_spec, training=False, constants=base_constants
  )
  b1_r1_own_tokens = []
  b1_r1_own_logits = []
  for _ in range(num_steps):
    y, st_b1_r1_own, raw, _ = _step_and_capture_logits(
        sampler, c_b1_r1, st_b1_r1_own, base_constants
    )
    b1_r1_own_tokens.append(y[:, 0, :])
    b1_r1_own_logits.append(raw)

  def _guidance_constants(coarse: float, fine: float, cutoff: float = 3.0):
    return {
        **base_constants,
        depthformer.LOGIT_GUIDANCE_COARSE_STYLE_CONSTANT: mx.array(
            [coarse], mx.float32
        ),
        depthformer.LOGIT_GUIDANCE_FINE_STYLE_CONSTANT: mx.array(
            [fine], mx.float32
        ),
        depthformer.LOGIT_GUIDANCE_CUTOFF_CONSTANT: mx.array(
            [cutoff], mx.float32
        ),
    }

  # 1. w = 0, identical rows.
  st_w0_same = sampler.get_initial_state(
      2, input_spec, training=False, constants=base_constants
  )
  const_w0 = _guidance_constants(0.0, 0.0)
  for step_idx in range(num_steps):
    tok = b1_r0_tokens[step_idx]
    forced_2 = mx.array(np.concatenate([tok, tok], axis=0), dtype=mx.int32)
    _, st_w0_same, raw_b2, combined_b2 = _step_and_capture_logits(
        sampler, c_b2_same, st_w0_same, const_w0, forced_tokens=forced_2
    )
    test_case.assertEqual(len(raw_b2), len(b1_r0_logits[step_idx]))
    for rvq_idx, (ref, pair, comb) in enumerate(
        zip(b1_r0_logits[step_idx], raw_b2, combined_b2)
    ):
      np.testing.assert_allclose(
          pair[0:1],
          ref,
          atol=atol,
          rtol=0,
          err_msg=f"w=0 (identical) row-0 logits mismatch at step={step_idx + 1}, rvq={rvq_idx}",
      )
      np.testing.assert_allclose(
          pair[1:2],
          ref,
          atol=atol,
          rtol=0,
          err_msg=f"w=0 (identical) row-1 logits mismatch at step={step_idx + 1}, rvq={rvq_idx}",
      )
      np.testing.assert_allclose(
          comb,
          _log_softmax_np(ref),
          atol=atol,
          rtol=0,
          err_msg=f"w=0 (identical) combined log-probs mismatch at step={step_idx + 1}, rvq={rvq_idx}",
      )

  # 2. w = 0, distinct rows (row 1 differs, row 0 must still match batch=1).
  st_w0_diff = sampler.get_initial_state(
      2, input_spec, training=False, constants=base_constants
  )
  for step_idx in range(num_steps):
    tok = b1_r0_tokens[step_idx]
    forced_2 = mx.array(np.concatenate([tok, tok], axis=0), dtype=mx.int32)
    _, st_w0_diff, raw_b2, combined_b2 = _step_and_capture_logits(
        sampler, c_b2_diff, st_w0_diff, const_w0, forced_tokens=forced_2
    )
    for rvq_idx, (ref, pair, comb) in enumerate(
        zip(b1_r0_logits[step_idx], raw_b2, combined_b2)
    ):
      np.testing.assert_allclose(
          pair[0:1],
          ref,
          atol=atol,
          rtol=0,
          err_msg=f"w=0 (distinct) row-0 logits mismatch at step={step_idx + 1}, rvq={rvq_idx}",
      )
      np.testing.assert_allclose(
          comb,
          _log_softmax_np(ref),
          atol=atol,
          rtol=0,
          err_msg=f"w=0 (distinct) combined log-probs mismatch at step={step_idx + 1}, rvq={rvq_idx}",
      )

  # 3. w = 1, distinct rows (combined log-probs must match batch=1 on row 1).
  st_w1_diff = sampler.get_initial_state(
      2, input_spec, training=False, constants=base_constants
  )
  const_w1 = _guidance_constants(1.0, 1.0)
  for step_idx in range(num_steps):
    tok = b1_r1_own_tokens[step_idx]
    forced_2 = mx.array(np.concatenate([tok, tok], axis=0), dtype=mx.int32)
    _, st_w1_diff, raw_b2, combined_b2 = _step_and_capture_logits(
        sampler, c_b2_diff, st_w1_diff, const_w1, forced_tokens=forced_2
    )
    for rvq_idx, (ref_r1, pair, comb) in enumerate(
        zip(b1_r1_own_logits[step_idx], raw_b2, combined_b2)
    ):
      np.testing.assert_allclose(
          pair[1:2],
          ref_r1,
          atol=atol,
          rtol=0,
          err_msg=f"w=1 (distinct) row-1 logits mismatch at step={step_idx + 1}, rvq={rvq_idx}",
      )
      np.testing.assert_allclose(
          comb,
          _log_softmax_np(ref_r1),
          atol=atol,
          rtol=0,
          err_msg=f"w=1 (distinct) combined log-probs mismatch at step={step_idx + 1}, rvq={rvq_idx}",
      )

  # 4. Split coarse/fine (coarse=0, fine=1, cutoff=3): CB 0..2 match row 0,
  #    CB 3..11 match row 1.
  st_split = sampler.get_initial_state(
      2, input_spec, training=False, constants=base_constants
  )
  const_split = _guidance_constants(0.0, 1.0, cutoff=3.0)
  for step_idx in range(num_steps):
    tok = b1_r0_tokens[step_idx]
    forced_2 = mx.array(np.concatenate([tok, tok], axis=0), dtype=mx.int32)
    _, st_split, _, combined_b2 = _step_and_capture_logits(
        sampler, c_b2_diff, st_split, const_split, forced_tokens=forced_2
    )
    for rvq_idx, comb in enumerate(combined_b2):
      ref = (
          b1_r0_logits[step_idx][rvq_idx]
          if rvq_idx < 3
          else b1_r1_shared_logits[step_idx][rvq_idx]
      )
      np.testing.assert_allclose(
          comb,
          _log_softmax_np(ref),
          atol=atol,
          rtol=0,
          err_msg=f"split (coarse=0, fine=1) mismatch at step={step_idx + 1}, rvq={rvq_idx}",
      )


class LogitGuidanceSamplingTest(unittest.TestCase):

  def _make_logits(self, seed: int = 0, vocab: int = 1024):
    rng = np.random.default_rng(seed)
    l1 = rng.standard_normal((1, 1, vocab)).astype(np.float32) * 3.0
    l2 = rng.standard_normal((1, 1, vocab)).astype(np.float32) * 3.0
    return l1, l2

  def test_zero_and_one_boundary_exact(self):
    l1, l2 = self._make_logits(seed=1)
    pair = mx.array(np.concatenate([l1, l2], axis=0))

    c0 = np.array(
        depthformer._apply_logit_guidance(
            pair,
            coarse_style=mx.array([[[0.0]]], mx.float32),
            fine_style=mx.array([[[0.0]]], mx.float32),
            cutoff=mx.array([[[3.0]]], mx.float32),
            rvq_index=0,
        )
    )
    np.testing.assert_allclose(c0, _log_softmax_np(l1), atol=1e-5)

    c1 = np.array(
        depthformer._apply_logit_guidance(
            pair,
            coarse_style=mx.array([[[1.0]]], mx.float32),
            fine_style=mx.array([[[0.0]]], mx.float32),
            cutoff=mx.array([[[3.0]]], mx.float32),
            rvq_index=0,
        )
    )
    np.testing.assert_allclose(c1, _log_softmax_np(l2), atol=1e-5)

  def test_log_softmax_shift_invariance(self):
    l1, l2 = self._make_logits(seed=2)
    pair_a = mx.array(np.concatenate([l1, l2], axis=0))
    pair_b = mx.array(np.concatenate([l1 + 17.5, l2 - 23.25], axis=0))

    kwargs = dict(
        coarse_style=mx.array([[[0.4]]], mx.float32),
        fine_style=mx.array([[[-0.3]]], mx.float32),
        cutoff=mx.array([[[3.0]]], mx.float32),
        rvq_index=2,
    )
    ca = np.array(depthformer._apply_logit_guidance(pair_a, **kwargs))
    cb = np.array(depthformer._apply_logit_guidance(pair_b, **kwargs))
    np.testing.assert_allclose(ca, cb, atol=1e-4)

  def test_cutoff_gating_and_cfg_contrastive_split(self):
    l1, l2 = self._make_logits(seed=3)
    pair = mx.array(np.concatenate([l1, l2], axis=0))
    lp1 = _log_softmax_np(l1)
    lp2 = _log_softmax_np(l2)

    # Default cutoff = 3.0 -> CB 0..2 use coarse_style (+0.8), CB 3..11 use fine_style (-0.5).
    for idx in range(3):
      c = np.array(
          depthformer._apply_logit_guidance(
              pair,
              coarse_style=mx.array([[[0.8]]], mx.float32),
              fine_style=mx.array([[[-0.5]]], mx.float32),
              cutoff=mx.array([[[3.0]]], mx.float32),
              rvq_index=idx,
          )
      )
      np.testing.assert_allclose(c, 0.2 * lp1 + 0.8 * lp2, atol=1e-4)

    for idx in range(3, 12):
      c = np.array(
          depthformer._apply_logit_guidance(
              pair,
              coarse_style=mx.array([[[0.8]]], mx.float32),
              fine_style=mx.array([[[-0.5]]], mx.float32),
              cutoff=mx.array([[[3.0]]], mx.float32),
              rvq_index=idx,
          )
      )
      # w = -0.5 is CFG with scale s = +0.5: lp1 + 0.5 * (lp1 - lp2) = 1.5*lp1 - 0.5*lp2
      np.testing.assert_allclose(c, 1.5 * lp1 - 0.5 * lp2, atol=1e-4)

    # Cutoff = 0 -> all codebooks use fine_style; cutoff = 12 -> all codebooks use coarse_style.
    c_zero = np.array(
        depthformer._apply_logit_guidance(
            pair,
            coarse_style=mx.array([[[1.0]]], mx.float32),
            fine_style=mx.array([[[0.0]]], mx.float32),
            cutoff=mx.array([[[0.0]]], mx.float32),
            rvq_index=0,
        )
    )
    np.testing.assert_allclose(c_zero, lp1, atol=1e-5)

    c_full = np.array(
        depthformer._apply_logit_guidance(
            pair,
            coarse_style=mx.array([[[1.0]]], mx.float32),
            fine_style=mx.array([[[0.0]]], mx.float32),
            cutoff=mx.array([[[12.0]]], mx.float32),
            rvq_index=11,
        )
    )
    np.testing.assert_allclose(c_full, lp2, atol=1e-5)

    # Fractional cutoff = 3.5 -> CB 3 blends 50% coarse_style, 50% fine_style.
    c_mid = np.array(
        depthformer._apply_logit_guidance(
            pair,
            coarse_style=mx.array([[[1.0]]], mx.float32),
            fine_style=mx.array([[[0.0]]], mx.float32),
            cutoff=mx.array([[[3.5]]], mx.float32),
            rvq_index=3,
        )
    )
    np.testing.assert_allclose(c_mid, 0.5 * lp1 + 0.5 * lp2, atol=1e-5)

  def test_sample_broadcast_and_batch1_parity(self):
    l1, l2 = self._make_logits(seed=4, vocab=1024)
    full_vocab = 6 + 12 * 1024
    window = (6 + 2 * 1024, 6 + 3 * 1024, full_vocab)
    valid = (window[0], window[1])

    rng_b1 = mx.stack([mx.random.key(42)])
    rng_b2 = mx.stack([mx.random.key(42), mx.random.key(43)])

    seq_b1 = sl.Sequence(mx.array(l1), mx.array([[True]]))
    seq_b2 = sl.Sequence(
        mx.array(np.concatenate([l1, l2], axis=0)),
        mx.array([[True], [True]]),
    )

    s_b1 = depthformer._sample_categorical_with_temperature(
        seq_b1,
        temperature=mx.array([1.2], mx.float32),
        top_k=mx.array([40], mx.int32),
        top_p=None,
        rng_key=rng_b1,
        classifier_free_guidance_scale=None,
        classifier_free_guidance_arity=0,
        valid_range=valid,
        logits_window=window,
    )
    s_b2 = depthformer._sample_categorical_with_temperature(
        seq_b2,
        temperature=mx.array([1.2], mx.float32),
        top_k=mx.array([40], mx.int32),
        top_p=None,
        rng_key=rng_b2,
        classifier_free_guidance_scale=None,
        classifier_free_guidance_arity=0,
        valid_range=valid,
        logits_window=window,
        logit_guidance_coarse_style=mx.array([0.0], mx.float32),
        logit_guidance_fine_style=mx.array([0.0], mx.float32),
        logit_guidance_cutoff=mx.array([3.0], mx.float32),
        rvq_index=2,
    )

    arr_b1 = np.array(s_b1.values)
    arr_b2 = np.array(s_b2.values)
    self.assertEqual(arr_b2.shape, (2, 1))
    self.assertEqual(arr_b2[0, 0], arr_b2[1, 0])
    self.assertEqual(arr_b2[0, 0], arr_b1[0, 0])

  def test_weight_clipping_bounds(self):
    l1, l2 = self._make_logits(seed=5)
    pair = mx.array(np.concatenate([l1, l2], axis=0))
    lp1 = _log_softmax_np(l1)
    lp2 = _log_softmax_np(l2)

    c_hi = np.array(
        depthformer._apply_logit_guidance(
            pair,
            coarse_style=mx.array([[[2.5]]], mx.float32),
            fine_style=mx.array([[[0.0]]], mx.float32),
            cutoff=mx.array([[[3.0]]], mx.float32),
            rvq_index=0,
        )
    )
    # Clipped to +1.5: (1 - 1.5) * lp1 + 1.5 * lp2 = -0.5 * lp1 + 1.5 * lp2
    np.testing.assert_allclose(c_hi, -0.5 * lp1 + 1.5 * lp2, atol=1e-4)

    c_lo = np.array(
        depthformer._apply_logit_guidance(
            pair,
            coarse_style=mx.array([[[0.0]]], mx.float32),
            fine_style=mx.array([[[-2.5]]], mx.float32),
            cutoff=mx.array([[[3.0]]], mx.float32),
            rvq_index=5,
        )
    )
    # Clipped to -1.5: (1 - (-1.5)) * lp1 + (-1.5) * lp2 = 2.5 * lp1 - 1.5 * lp2
    np.testing.assert_allclose(c_lo, 2.5 * lp1 - 1.5 * lp2, atol=1e-4)


class LogitGuidanceEndToEndTest(unittest.TestCase):
  """End-to-end float32 parity test on a small unquantized MagentaRTA2A model."""

  @classmethod
  def setUpClass(cls):
    small_spec = ModelSpec(
        num_layers=2,
        model_dims=128,
        hidden_dims=256,
        num_heads=4,
        dim_per_head=32,
        ffn_use_gated_activation=False,
    )

    class _SmallA2A(model.MagentaRTA2A):
      encoder_size = small_spec
      decoder_temporal_size = small_spec
      decoder_depth_size = small_spec

    exp = _SmallA2A()
    exp.compute_dtype = mx.float32
    exp.param_dtype = mx.float32

    df = exp.depthformer_config().make()
    sampler = df.get_sampler_sequence_layer()

    input_spec = sl.ChannelSpec(shape=(exp.input_num_channels,), dtype=mx.int32)
    dummy_constants = {
        "temperature": mx.array([1.3], mx.float32),
        "top_k": mx.array([40], mx.int32),
        DROPOUT_ALPHA_CONSTANT: mx.array([0.9], mx.float32),
    }
    lw.materialize_deferred(
        sampler, batch_size=1, input_spec=input_spec, constants=dummy_constants
    )
    mx.eval(sampler.parameters())

    # Deterministic non-zero float32 weights so logits are non-degenerate.
    def _init_weight(path, arr):
      if (
          isinstance(arr, mx.array)
          and mx.issubdtype(arr.dtype, mx.floating)
          and arr.size > 0
      ):
        seed = sum((i + 1) * ord(ch) for i, ch in enumerate(path)) % (2**32)
        rng = np.random.default_rng(seed)
        return mx.array(rng.normal(0.0, 0.1, size=arr.shape).astype(np.float32))
      return arr

    params = mlx.utils.tree_map_with_path(_init_weight, sampler.parameters())
    sampler.update(params)
    mx.eval(sampler.parameters())

    cls.exp = exp
    cls.sampler = sampler

  def test_full_model_batch2_guidance_parity(self):
    _assert_e2e_logit_guidance_parity(
        self, self.sampler, self.exp, num_steps=_E2E_STEPS, atol=_E2E_ATOL
    )


@unittest.skipUnless(
    _PARITY_CHECKPOINT is not None,
    f"Checkpoint for {_PARITY_MODEL!r} not found locally.",
)
class LogitGuidanceCheckpointParityTest(unittest.TestCase):
  """End-to-end float32 parity test on the full real A2A checkpoint (when present)."""

  @classmethod
  def setUpClass(cls):
    exp = model.get_model_class(_PARITY_MODEL)()
    exp.compute_dtype = mx.float32
    rvq_truncation = exp.spectrostream.rvq_truncation_level
    df_cfg = exp.depthformer_config()
    ss_cfg = spectrostream.stft_spectrostream_40ms_generic_48khz_stereo_config(
        rvq_truncation_level=rvq_truncation,
        use_unique_codes=False,
    )
    mrt_sampler = system.MagentaRTSampler.Config(
        depthformer=df_cfg, spectrostream=ss_cfg
    ).make()

    orig_convert = lw.convert_to_bf16
    lw.convert_to_bf16 = lambda module: None
    try:
      lw.load_weights(
          mrt_sampler,
          _PARITY_CHECKPOINT,
          num_input_channels=exp.input_num_channels,
      )
    finally:
      lw.convert_to_bf16 = orig_convert
    mx.eval(mrt_sampler.parameters())

    cls.exp = exp
    cls.sampler = mrt_sampler.layers[0]

  def test_checkpoint_batch2_guidance_parity(self):
    _assert_e2e_logit_guidance_parity(
        self, self.sampler, self.exp, num_steps=_E2E_STEPS, atol=1e-3
    )


if __name__ == "__main__":
  unittest.main()

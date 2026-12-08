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

"""Depthformer model for sequence generation.

This file contains the implementation of a Depthformer model, including a
`MultivariateDecoder` and an `EncoderDecoder`. The model is designed for
generating multivariate sequences, potentially using vector quantization.
"""

import dataclasses
import fractions
import logging
import math
from typing import Any

import einops
import mlx.core as mx
from mlx import nn
import sequence_layers.mlx as sl

from . import transformer

# pylint: disable=g-multiple-import, g-importing-member
from sequence_layers.mlx.typing import AnyPyTree, ArrayT, Float, Int, ScalarFloat, ScalarInt, typed

from typing import Any


def _mean_in_f32(x, axis):
  """Compute mean with float32 accumulation, matching JAX's jnp.mean behavior.

  MLX's mx.mean accumulates in the input dtype (e.g. bfloat16), which can cause
  significant precision loss. JAX upcasts to float32 for reduction internally.
  """
  original_dtype = x.dtype
  return mx.mean(x.astype(mx.float32), axis=axis).astype(original_dtype)


# Constants for sampling.
TEMPERATURE_CONSTANT = 'temperature'
TOP_K_CONSTANT = 'top_k'
TOP_P_CONSTANT = 'top_p'
CLASSIFIER_FREE_GUIDANCE_SCALE_CONSTANT = 'classifier_free_guidance_scale'
CLASSIFIER_FREE_GUIDANCE_NEGATIVE_CONSTANT = 'classifier_free_guidance_negative'
PRNG_KEY_CONSTANT = 'prng_key'
MAX_LENGTH_CONSTANT = 'max_length'
FORCED_OUTPUT_CONSTANT = 'forced_output'
LOGIT_GUIDANCE_COARSE_STYLE_CONSTANT = 'logit_guidance_coarse_style'
LOGIT_GUIDANCE_FINE_STYLE_CONSTANT = 'logit_guidance_fine_style'
LOGIT_GUIDANCE_CUTOFF_CONSTANT = 'logit_guidance_cutoff'
_USE_SAMPLED_OUTPUT_VALUE = -1

# MLX does not use structured PRNG keys like JAX.
# Use mx.array for RNG state (seeds).
PRNGKeyBatch = Any


def get_prefixed_constants(constants: sl.Constants, prefix: str):
  """Extracts a dict of constants with the given prefix + arbitrary suffixes."""
  result = {}
  for key, value in constants.items():
    if key.startswith(prefix) and value is not None:
      result[key[len(prefix) + 1 :]] = value
  return result


def _tree_map(fn, tree):
  """Simple tree map for tuples/lists/dicts of mx.arrays."""
  if isinstance(tree, mx.array):
    return fn(tree)
  elif isinstance(tree, (sl.Sequence, sl.MaskedSequence)):
    return type(tree)(fn(tree.values), fn(tree.mask))
  elif isinstance(tree, tuple):
    return tuple(_tree_map(fn, x) for x in tree)
  elif isinstance(tree, list):
    return [_tree_map(fn, x) for x in tree]
  elif isinstance(tree, dict):
    return {k: _tree_map(fn, v) for k, v in tree.items()}
  else:
    return tree  # non-array leaf (e.g., int, None)


def split_batch_dim(tree: AnyPyTree, split_size: int) -> AnyPyTree:
  def split_array(v):
    if v.shape[0] % split_size != 0:
      raise ValueError(
          f'Array {v.shape=} / {v.dtype} cannot be split with {split_size=}.'
      )
    return v.reshape((v.shape[0] // split_size, split_size) + v.shape[1:])

  return _tree_map(split_array, tree)


def merge_batch_dim(tree: AnyPyTree) -> AnyPyTree:
  def merge_array(v):
    batch_size, split_size = v.shape[:2]
    return v.reshape((batch_size * split_size,) + v.shape[2:])

  return _tree_map(merge_array, tree)


def interleave_sequences(
    a: sl.Sequence, b: sl.Sequence, *c: sl.Sequence
) -> sl.Sequence:
  """Interleaves at least two sequences on the batch dimension."""
  if a is b and all(a is seq for seq in c):
    # Special case reference equality as a tile.
    result = type(a)(
        mx.tile(
            a.values[:, mx.newaxis], (1, 2 + len(c)) + (1,) * (a.ndim - 1)
        ),
        mx.tile(a.mask[:, mx.newaxis], (1, 2 + len(c), 1)),
    )
  else:
    if (
        isinstance(a, sl.MaskedSequence)
        and isinstance(b, sl.MaskedSequence)
        and all(isinstance(seq, sl.MaskedSequence) for seq in c)
    ):
      result_type = sl.MaskedSequence
    else:
      result_type = sl.Sequence

    all_values = [mx.array(s.values) for s in [a, b, *c]]
    all_masks = [mx.array(s.mask) for s in [a, b, *c]]
    values = mx.stack(all_values, axis=1)
    mask = mx.stack(all_masks, axis=1)
    result = result_type(values, mask)

  return merge_batch_dim(result)


def get_large_negative_number(dtype: mx.Dtype) -> mx.array:
  """Returns a large negative value for the given dtype."""
  # JAX may canonicalize 64-bit types to smaller types if x64 mode isn't
  # enabled. This code avoids an integer overflow in that case.
  dtype = mx.asarray(0, dtype=dtype).dtype
  # -0.7 is a float64 in Jax. Explicit cast output to target dtype.
  if mx.issubdtype(dtype, mx.inexact):
    dtype_max = mx.finfo(dtype).max
  elif mx.issubdtype(dtype, mx.integer):
    dtype_max = mx.iinfo(dtype).max
  else:
    raise ValueError('Unsupported dtype for inputs.')
  return mx.asarray(-0.7 * dtype_max, dtype=dtype)


def _flatten_batch_time(x: sl.Sequence) -> sl.Sequence:
  """Flattens the batch and time dimensions of a Sequence object.

  Args:
    x: The input Sequence object.

  Returns:
    A new Sequence object with the batch and time dimensions flattened.
  """
  return sl.Sequence.from_values(
      einops.rearrange(x.values, 'B T ... -> (B T) ...')
  )


def _unflatten_batch_time(x: sl.Sequence, batch_size: int) -> sl.Sequence:
  """Unflattens the batch and time dimensions of a Sequence object.

  Args:
    x: The input Sequence object with flattened batch and time dimensions.
    batch_size: The original batch size.

  Returns:
    A new Sequence object with the batch and time dimensions restored.
  """
  return sl.Sequence.from_values(
      einops.rearrange(x.values, '(B T) ... -> B T ...', B=batch_size)
  )


def _step_all_but_last(
    serial: sl.SequenceLayer,
    x: sl.Sequence,
    state: sl.State,
    *,
    training: bool,
) -> tuple[sl.Sequence, sl.State]:
  """Steps every layer of an sl.Serial except the last one.

  Mirrors `sl.Serial.step` called with no constants, and leaves the last
  layer's state unchanged.
  """
  state = list(state)
  for i, layer in enumerate(serial.layers[:-1]):
    x, state[i] = layer.step(x, state[i], training=training, constants=None)
  return x, tuple(state)


def _apply_logit_guidance(
    logits: mx.array,
    coarse_style: mx.array,
    fine_style: mx.array,
    cutoff: mx.array,
    rvq_index: int,
) -> mx.array:
  """Combines batch=2 CFG-style codebook logits [2, T, V_cb] -> [1, T, V_cb].

  Generalizes standard batch=2 classifier-free guidance
  (log p1 + s * (log p1 - log p2)) between Condition #1 (prompt) and
  Condition #2 (live input reference) with a signed weight w = -s, clipped to
  [-1.5, 1.5] (nominal UI range [-1, 1]):
    - w < 0 contrasts Condition #1 against Condition #2 (CFG scale s = -w > 0),
      pushing away from the live input so the prompt dominates.
    - w = 0 returns log_softmax of Condition #1 (mathematically equivalent to
      batch=1; in bf16/8-bit, different M=1 vs M=2 kernel reduction orders can
      still cause small ULP differences that flip a sampled token over multiple
      autoregressive steps).
    - w > 0 interpolates in log-probability space toward Condition #2.
    - Coarse codebooks [0 .. cutoff) use `coarse_style`; fine codebooks
      [cutoff .. num_codebooks) use `fine_style`.
  """
  log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
  lp1 = log_probs[0:1]
  lp2 = log_probs[1:2]

  idx_f = mx.array(float(rvq_index), dtype=logits.dtype)
  w_coarse_gate = mx.clip(cutoff - idx_f, 0.0, 1.0)

  w_coarse = mx.clip(coarse_style, -1.5, 1.5)
  w_fine = mx.clip(fine_style, -1.5, 1.5)
  w = w_coarse_gate * w_coarse + (1.0 - w_coarse_gate) * w_fine
  return (1.0 - w) * lp1 + w * lp2


@typed
def _sample_categorical_with_temperature(
    logits: sl.Sequence[Float[ArrayT, 'B T V'], sl.MaskT],
    temperature: float | ScalarFloat | Float[ArrayT, 'B'],
    top_k: int | ScalarInt | Int[ArrayT, 'B'] | None,
    top_p: float | ScalarFloat | Float[ArrayT, 'B'] | None,
    rng_key: PRNGKeyBatch,
    classifier_free_guidance_scale: (
        float | ScalarFloat | Float[ArrayT, 'B'] | None
    ),
    classifier_free_guidance_arity: int,
    valid_range: tuple[int, int] | None,
    logits_window: tuple[int, int, int] | None = None,
    logit_guidance_coarse_style: float | ScalarFloat | None = None,
    logit_guidance_fine_style: float | ScalarFloat | None = None,
    logit_guidance_cutoff: float | ScalarFloat | None = None,
    rvq_index: int = 0,
) -> sl.Sequence[Int[ArrayT, 'B T'], sl.MaskT]:
  """Samples from the provided logits with the given seed and temperature.

  Args:
    logits_window: Optional (start, end, vocab_size). When set, `logits` holds
      only columns [start, end) of a vocab_size-wide distribution, and
      valid_range must equal (start, end). The Gumbel noise is still drawn at
      full width with the same key and then sliced, so the samples and the
      random stream match sampling from all vocab_size logits with
      valid_range masking. Returned ids are in full-vocab coordinates. Not
      supported with top_p, which normalizes over the whole vocabulary.
  """
  original_dtype = logits.dtype
  if logits_window is not None:
    window_start, window_end, full_vocab_size = logits_window
    if valid_range is not None and tuple(valid_range) != (window_start, window_end):
      raise ValueError(f'{valid_range=} must match {logits_window=}.')
    if logits.shape[-1] != window_end - window_start:
      raise ValueError(f'{logits.shape=} does not match {logits_window=}.')
    if top_p is not None:
      raise ValueError('logits_window does not support top_p; pass full logits.')

  temperature = mx.array(temperature, logits.dtype)
  assert (
      top_k is None or top_p is None
  ), 'Only one of top_k and top_p can be set.'
  top_k = mx.array(top_k, mx.int32) if top_k is not None else None
  top_p = mx.array(top_p, mx.float32) if top_p is not None else None

  if classifier_free_guidance_scale is not None:
    # 'arity' is the number of partial conditional inputs plus the one fully
    # conditional input.
    arity = classifier_free_guidance_arity + 1
    classifier_free_guidance_scale = mx.array(
        classifier_free_guidance_scale, logits.dtype
    )
    # The batch is expected to be structured like [fully_cond, partial_cond1,
    # partial_cond2, partial_cond3, ...]. So, the batch size must be divisible
    # by the arity.
    batch_size = logits.shape[0]
    if batch_size % arity != 0:
      raise ValueError(
          f'Batch size {batch_size=} must be divisible by arity'
          f' {arity=} when using CFG.'
      )

    # Since we sample once per group, we only need RNG keys for the original
    # conditional inputs.
    rng_key = rng_key[::arity]

    # Similarly, adjust other per-batch parameters to match the pre-CFG batch
    # size.
    if temperature.ndim == 1:
      temperature = temperature[::arity]
    if top_k is not None and top_k.ndim == 1:
      top_k = top_k[::arity]
    if top_p is not None and top_p.ndim == 1:
      top_p = top_p[::arity]

    # Reshape the CFG scale to allow broadcasting with the logits tensor.
    if classifier_free_guidance_scale.ndim == 0:
      classifier_free_guidance_scale = mx.full(
          [batch_size, 1, 1],
          mx.array(classifier_free_guidance_scale, dtype=logits.dtype),
      )
    elif classifier_free_guidance_scale.ndim == 1:
      classifier_free_guidance_scale = classifier_free_guidance_scale[
          :, mx.newaxis, mx.newaxis
      ]

    # The core CFG logic:
    # new_logits = full_conditional + scale * (full_conditional - negative)
    # This steers the distribution towards the conditional logits.
    orig_logits = logits[::arity]
    cfg_logits = orig_logits
    for i in range(1, arity):
      scale = classifier_free_guidance_scale[i::arity]
      negative = logits.values[i::arity]
      cfg_logits = cfg_logits.apply_values(
          lambda v, s=scale, neg=negative: v + s * (orig_logits.values - neg)
      )
    logits = cfg_logits

  if logit_guidance_coarse_style is not None:
    if classifier_free_guidance_scale is not None:
      raise ValueError(
          'logit_guidance_coarse_style cannot be combined with explicit CFG.'
      )
    if top_p is not None:
      raise ValueError('logit_guidance_coarse_style does not support top_p.')
    if logits.shape[0] != 2:
      raise ValueError(
          'logit_guidance_coarse_style requires batch_size=2, '
          f'got {logits.shape[0]}.'
      )
    if logits_window is None and valid_range is not None:
      window_start, window_end = valid_range
      full_vocab_size = logits.shape[-1]
      logits = logits.apply_values(lambda v: v[..., window_start:window_end])
      logits_window = (window_start, window_end, full_vocab_size)
    coarse_arr = mx.array(logit_guidance_coarse_style, logits.dtype).reshape(
        (1, 1, 1)
    )
    fine_val = (
        0.0 if logit_guidance_fine_style is None else logit_guidance_fine_style
    )
    fine_arr = mx.array(fine_val, logits.dtype).reshape((1, 1, 1))
    cutoff_val = 3.0 if logit_guidance_cutoff is None else logit_guidance_cutoff
    cutoff_arr = mx.array(cutoff_val, logits.dtype).reshape((1, 1, 1))
    combined_values = _apply_logit_guidance(
        logits.values,
        coarse_arr,
        fine_arr,
        cutoff_arr,
        rvq_index,
    )
    logits = sl.Sequence(combined_values, logits.mask[0:1])
    rng_key = rng_key[:1]

  # Reshape temperature, top_k, top_p so they can be applied to the (B, T, V)
  # logits tensor.
  if temperature.ndim == 1:
    temperature = temperature[:, mx.newaxis, mx.newaxis]
  if top_k is not None:
    if top_k.ndim == 1:
      top_k = top_k[:, mx.newaxis, mx.newaxis]
    else:
      assert top_k.ndim == 0
      top_k = top_k[mx.newaxis, mx.newaxis, mx.newaxis]
  if top_p is not None:
    if top_p.ndim == 1:
      top_p = top_p[:, mx.newaxis, mx.newaxis]
    else:
      assert top_p.ndim == 0
      top_p = top_p[mx.newaxis, mx.newaxis, mx.newaxis]

  # Generate Gumbel noise. The Gumbel-Max trick (argmax(logits + gumbel_noise))
  # is a way to sample from a categorical distribution.
  # Generate Gumbel noise using MLX random.
  # MLX mx.random.gumbel takes shape, not a key.
  if logits_window is None:
    gumbel_noise = mx.random.gumbel(logits.shape, key=rng_key[0]).astype(logits.dtype)
  else:
    noise_shape = tuple(logits.shape[:-1]) + (full_vocab_size,)
    gumbel_noise = mx.random.gumbel(noise_shape, key=rng_key[0]).astype(logits.dtype)
    gumbel_noise = gumbel_noise[..., window_start:window_end]

  def sample_logits_fn(logits: mx.array) -> mx.array:
    # If a valid range is given, mask out all logits outside this range by
    # setting them to a large negative number. A logits window holds only the
    # valid range, so there is nothing to mask.
    if valid_range is not None and logits_window is None:
      # Mask out logits outside the valid range.
      indices = mx.arange(logits.shape[-1])[mx.newaxis, mx.newaxis]
      logits = mx.where(
          (indices >= valid_range[0]) & (indices < valid_range[1]),
          logits,
          get_large_negative_number(logits.dtype),
      )
    # If top_k is set, find the k-th largest logit and mask out all smaller
    # logits.
    if top_k is not None:
      # Apply top-k filtering.
      # TODO: use mx.topk(logits, k) instead of sorting?
      k = mx.clip(top_k, 1, logits.shape[-1])
      sorted_logits = mx.sort(logits, axis=-1)
      kth_logit = mx.take_along_axis(sorted_logits, -k, axis=-1)
      logits = mx.where(
          logits >= kth_logit,
          logits,
          get_large_negative_number(logits.dtype),
      )

    # If top_p is set, sort logits, find the smallest set of tokens whose
    # cumulative probability is >= p, and mask out all other logits.
    if top_p is not None:
      sorted_logits = mx.sort(logits, axis=-1)[..., ::-1]
      cum_p = mx.cumsum(mx.softmax(sorted_logits, axis=-1), axis=-1)
      cutoff_indices = mx.sum(
          (cum_p < top_p).astype(mx.int32), axis=-1, keepdims=True
      )
      # Clip the indices to prevent out-of-bounds access if top_p is >= 1.0
      cutoff_indices = mx.minimum(cutoff_indices, logits.shape[-1] - 1)
      logits_threshold = mx.take_along_axis(
          sorted_logits, cutoff_indices, axis=-1
      )
      logits = mx.where(
          logits >= logits_threshold,
          logits,
          get_large_negative_number(logits.dtype),
      )
    # Apply temperature to the noise and add it to the logits.
    # Taking argmax is equivalent to sampling from the distribution.
    logits += gumbel_noise * temperature
    if logits_window is not None:
      return (mx.argmax(logits, axis=-1) + window_start).astype(mx.int32)
    return mx.argmax(logits, axis=-1).astype(mx.int32)

  assert logits.dtype == original_dtype
  assert gumbel_noise.dtype == logits.dtype
  assert temperature.dtype == logits.dtype

  sample = logits.apply_values(sample_logits_fn).mask_invalid()

  # Both standard CFG and batch=2 logit guidance commit to a single sampled
  # token and broadcast it across all batch slots so every conditioning slot
  # shares the exact same output token history.
  if classifier_free_guidance_scale is not None:
    arity = classifier_free_guidance_arity + 1
    sample = interleave_sequences(*([sample] * arity))
  elif logit_guidance_coarse_style is not None:
    sample = interleave_sequences(sample, sample)

  return sample


class Encoder(nn.Module):
  """Embeds an integer sequence and processes it with a SequenceLayer.

  This doesn't really need to be a Module, it could be a pure SequenceLayer.
  Hard-coding processing like embedding w/ vocab size as a param may make
  interpreting the hparams easier for readers.
  """

  @dataclasses.dataclass(frozen=True)
  class Config:
    """Config for Encoder."""

    vocab_size: int
    embedding_dimension: int
    body: sl.SequenceLayerConfig
    use_basic_conditioning: bool = True
    # Whether to perform reductions (for LayerNorm/RMSNorm) in at least fp32.
    reductions_in_at_least_fp32: bool = True
    # If provided, use instead of the default embedding layer.
    embedding: sl.SequenceLayerConfig | None = None
    param_dtype: sl.DType = mx.float32
    compute_dtype: sl.DType | None = None
    name: str | None = None

    def make(self) -> 'Encoder':
      return Encoder(self)

  def __init__(self, config: Config):
    super().__init__()
    self.config = config
    self.global_conditioning_encoder = None

    if config.embedding is not None:
      embedding_layers = [config.embedding]
    else:
      embedding_layers = [
          sl.Embedding.Config(
              num_embeddings=config.vocab_size,
              dimension=config.embedding_dimension,
              param_dtype=config.param_dtype,
              compute_dtype=config.compute_dtype,
              name='encoder_embedding',
          ),
          sl.Scale.Config(math.sqrt(config.embedding_dimension)),
      ]
    conditioning = sl.Identity.Config()
    self.body = sl.Serial.Config([
        *embedding_layers,
        conditioning,
        config.body,
        transformer.Fp32LayerNormalization.Config(
            epsilon=1e-6,
            use_scale=True,
            use_bias=True,
            reductions_in_at_least_fp32=config.reductions_in_at_least_fp32,
            param_dtype=config.param_dtype,
            name='encoder_ln',
        ),
    ]).make()


class MultivariateDecoder(sl.Emitting):
  """A decoder model that generates multivariate sequences.

  This decoder uses an embedder, a temporal body, and a depth body to process
  an input sequence and generate an output sequence. It handles reserved tokens
  and uses vector quantization for the output space.
  """

  @dataclasses.dataclass(frozen=True)
  class Config(sl.SequenceLayerConfig):
    """Configuration for the MultivariateDecoder.

    Attributes:
      embedder: Configuration for the embedder layer.
      temporal_body: Configuration for the temporal body layer.
      depth_body: Configuration for the depth body layer.
      sos_id: The ID of the start-of-sequence (SOS) token.
      num_reserved_tokens: The number of reserved tokens (e.g., SOS, padding).
      codebook_size: The size of the codebook for the output tokens.
      num_codebooks: The number of vector quantization (RVQ) layers used.
      name: Optional name for the layer.
    """

    embedder: sl.SequenceLayerConfig
    temporal_body: sl.SequenceLayerConfig
    depth_body: sl.SequenceLayerConfig

    sos_id: int
    num_reserved_tokens: int
    codebook_size: int
    num_codebooks: int
    num_active_codebooks: int | None = None

    soft_cap_logits: float | None = None
    # When found in forced_output, indicates to use the sampled value instead
    # of the forced value at that (batch, code) location.
    forced_output_use_sample_id: int = _USE_SAMPLED_OUTPUT_VALUE
    name: str | None = None

    def make(self):
      """Creates an instance of MultivariateDecoder based on the config."""
      return MultivariateDecoder(self)

  def __init__(self, config: Config):
    super().__init__()
    self.config = config
    self.embedder = config.embedder.make()
    self.temporal_body = config.temporal_body.make()
    self.depth_body = config.depth_body.make()


  def get_sos(self, batch_size: int) -> sl.MaskedSequence:
    return sl.Sequence.from_values(
        mx.full(
            (batch_size, 1, self.config.num_codebooks),
            self.config.sos_id,
        )
    )

  def layer_with_emits(
      self,
      x: sl.Sequence[Any, Any],
      *,
      training: bool = False,
      constants: sl.Constants | None = None,
  ) -> tuple[sl.Sequence[Any, Any], sl.Emits]:
    """Processes the input sequence and generates the output sequence and targets.

    Args:
      x: The input Sequence object.
      training: Whether the model is in training mode.
      constants: Optional constants passed to the layers.

    Returns:
      A tuple containing:
        - The generated output sequence (depth_outputs).
        - A dictionary containing the target sequence.
    """
    batch_size = x.shape[0]
    # X has shape (B, T, Q) -> (B, T+1, Q)
    x = x.pad_time(
        pad_left=1,
        pad_right=0,
        valid=True,
        pad_value=self.config.sos_id,
    )
    # embedded has shape (B, T+1, Q, D)
    embedded: sl.Sequence = self.embedder.layer(x, training=training)

    # temporal_inputs has shape (B, T, D)
    temporal_inputs = embedded.apply_values(_mean_in_f32, axis=-2)[:, :-1]

    # temporal_outputs has shape (B, T, D)
    temporal_outputs = self.temporal_body.layer(
        temporal_inputs,
        training=training,
        constants=constants,
    )

    # depth_inputs has shape (B, T, Q, D)
    depth_inputs = sl.Sequence.from_values(
        mx.concatenate(
            [
                temporal_outputs.values[..., None, :],
                embedded.values[:, 1:, :-1],
            ],
            axis=-2,
        )
    )

    # depth_outputs has shape (B, T, Q, D)
    # _flatten_batch_time(depth_inputs) has shape (B*T, Q, D)
    # depth_body has shape (B*T, Q, D) -> (B*T, Q, D)
    # depth_outputs via _unflatten_batch_time has shape (B, T, Q, D)
    depth_outputs = _unflatten_batch_time(
        self.depth_body(_flatten_batch_time(depth_inputs), training),
        batch_size=batch_size,
    )

    if self.config.soft_cap_logits is not None:
      depth_outputs = depth_outputs.apply_values(
          lambda x: mx.tanh(x / self.config.soft_cap_logits)
          * self.config.soft_cap_logits,
      )

    # targets has shape (B, T, Q)
    targets = x[:, 1:]

    return depth_outputs, dict(targets=targets)

  def get_initial_state(
      self,
      batch_size: int,
      input_spec: sl.ChannelSpec | None,
      *,
      training: bool = False,
      constants: sl.Constants | None = None,
  ) -> sl.State:
    """Gets the initial state for the decoder.

    Args:
      batch_size: The batch size for the state.
      input_spec: The channel specification of the input to the first step.
      training: Whether the model is in training mode.
      constants: Optional constants passed to the layers.

    Returns:
      A tuple containing:
        - A PRNG key.
        - The initial frame containing the SOS token.
        - The initial state of the temporal body.
    """
    sos_frame = self.get_sos(batch_size)
    embedded = self.embedder.layer(sos_frame, training=False)
    embedded = embedded.apply_values(_mean_in_f32, axis=-2)

    temporal_state = self.temporal_body.get_initial_state(
        batch_size,
        input_spec=embedded.channel_spec,
        training=training,
        constants=constants,
    )
    # MLX doesn't use JAX-style PRNG keys. We use a simple seed-based approach.
    # Create a batch of random keys for sampling.
    rng = mx.stack([mx.random.key(42 + i) for i in range(batch_size)])
    step = mx.zeros([batch_size], mx.int32)
    return (rng, sos_frame, temporal_state, step)

  def get_output_shape(
      self, input_shape: sl.ShapeLike, *, constants: sl.Constants | None = None
  ) -> sl.Shape:
    """Gets the shape of the output sequence.

    Args:
      input_shape: The shape of the input sequence.
      constants: Optional constants passed to the layers.

    Returns:
      The shape of the output sequence.
    """
    return sl.Shape([
        *input_shape,
        self.config.num_codebooks * self.config.codebook_size
        + self.config.num_reserved_tokens,
    ])

  def get_output_dtype(self, input_dtype: sl.DType) -> sl.DType:
    """Gets the data type of the output sequence.

    Args:
      input_dtype: The data type of the input sequence.

    Returns:
      The data type of the output sequence.
    """
    return mx.float32

  def _to_logits_rows_fn(self):
    """Returns fn(hidden, start, end) computing logits [start, end) only.

    The returned function applies the depth body's final Dense to `hidden`
    (the output of the layers before it) for output rows [start, end) only.
    The values match slicing the full logits except for rare one-ulp rounding
    differences: MLX may pick a different matmul kernel for the smaller output.
    Returns None if the final layer is not a plain (optionally quantized) Dense.
    """
    layers = getattr(self.depth_body, 'layers', None)
    if not layers or len(layers) < 2:
      return None
    dense = layers[-1]
    if not isinstance(dense, sl.Dense) or dense.config.activation is not None:
      return None
    linear = dense.linear
    if not isinstance(linear, (nn.Linear, nn.QuantizedLinear)):
      return None
    num_rows = linear['weight'].shape[0]
    if num_rows != (
        self.config.num_codebooks * self.config.codebook_size
        + self.config.num_reserved_tokens
    ):
      # The full-width Gumbel noise is drawn at the config's vocab size, which
      # must match the logits width for the random stream to stay the same.
      return None

    # Same arithmetic as `sl.Dense.layer`, restricted to output rows [lo, hi).
    def matmul_rows(v, lo, hi, dtype):
      v = v.astype(dtype)
      if isinstance(linear, nn.QuantizedLinear):
        biases = linear.get('biases')
        y = mx.quantized_matmul(
            v,
            linear['weight'][lo:hi],
            scales=linear['scales'][lo:hi],
            biases=None if biases is None else biases[lo:hi],
            transpose=True,
            group_size=linear.group_size,
            bits=linear.bits,
            mode=linear.mode,
        )
        if 'bias' in linear:
          y = y + linear['bias'][lo:hi]
        return y.astype(dtype)
      weight = linear['weight'][lo:hi].astype(dtype).T
      if 'bias' in linear:
        return mx.addmm(linear['bias'][lo:hi].astype(dtype), v, weight)
      return v @ weight

    def logits_rows(hidden: sl.Sequence, start: int, end: int) -> sl.Sequence:
      compute_dtype = dense.get_output_dtype(hidden.dtype)

      def fn(v):
        return matmul_rows(v, start, end, compute_dtype)

      if dense.config.use_bias:
        return hidden.apply_values(fn)
      return hidden.apply_values_masked(fn)

    return logits_rows

  def step_with_emits(
      self,
      x: sl.Sequence[Any, Any],
      state: sl.State,
      *,
      training: bool = False,
      constants: sl.Constants | None = None,
  ) -> tuple[sl.Sequence[Any, Any], sl.State, sl.Emits]:
    """Performs one step of the decoding process.

    Args:
      x: The input sequence (unused in this implementation).
      state: The current state of the decoder.
      training: Whether the model is in training mode.
      constants: Optional constants passed to the layers.

    Returns:
      A tuple containing:
        - The generated output sequence for this step.
        - The updated state of the decoder.
        - Any emitted values for this step (None in this implementation).
    """
    rng, previous_frame, temporal_state, step = state
    constants = constants or dict()
    # embedded_frame has shape (B, 1, Q, D)
    batch_size, _, _ = previous_frame.shape

    # Extract forced output from constants.
    forced_output = constants.get(FORCED_OUTPUT_CONSTANT, None)
    if forced_output is not None:
      if isinstance(forced_output, sl.Sequence):
        # Handle sl.Sequence with length-1 time dimension.
        assert forced_output.ndim == 3 and forced_output.shape[1] == 1
        forced_output = forced_output.values[:, 0, :]
      assert forced_output.shape == (batch_size, self.config.num_codebooks), (
          f'Expected {forced_output.shape=} to match'
          f' {(batch_size, self.config.num_codebooks)=}'
      )

    embedded_frame: sl.Sequence = self.embedder.layer(
        previous_frame, training=training
    )
    # temporal_inputs has shape (B, 1, D)
    temporal_inputs = embedded_frame.apply_values(_mean_in_f32, axis=-2)
    # temporal_outputs has shape (B, 1, D)
    temporal_outputs, temporal_state = self.temporal_body.step(
        temporal_inputs,
        temporal_state,
        training=training,
        constants=constants,
    )

    depth_state = self.depth_body.get_initial_state(
        batch_size=temporal_outputs.shape[0],
        input_spec=temporal_outputs.channel_spec,
        training=training,
    )

    depth_samples = []
    depth_inputs = temporal_outputs

    # rngs = iter(random.split(rng[0], self.config.num_codebooks + 1))
    classifier_free_guidance_scales = get_prefixed_constants(
        constants or {},
        prefix=CLASSIFIER_FREE_GUIDANCE_SCALE_CONSTANT,
    )

    # Construct a batch of CFG scales for each CFG key, then rearrange these
    # into a single batch ordered by (batch index, CFG key).
    classifier_free_guidance_arity = len(classifier_free_guidance_scales)
    if classifier_free_guidance_arity > 0:
      original_batch_size = batch_size // (classifier_free_guidance_arity + 1)
      cfg_scale_batches = [mx.zeros(original_batch_size)] + [
          v[:: classifier_free_guidance_arity + 1]
          if mx.array(v).size == batch_size
          else v * mx.ones(original_batch_size)
          for _, v in sorted(classifier_free_guidance_scales.items())
      ]
      classifier_free_guidance_scale = mx.stack(
          cfg_scale_batches, axis=1
      ).flatten()
    else:
      classifier_free_guidance_scale = None

    # Only run the depth body for the first num_active_codebooks iterations,
    # then pad remaining codebooks with dummy (index-0) tokens.
    # This reduces latency by ~1.1ms per skipped codebook.
    num_active_codebooks = self.config.num_active_codebooks or self.config.num_codebooks

    # Each RVQ level can only sample its own codebook_size-wide window of the
    # vocabulary. When possible, compute just that window of the final Dense
    # instead of all vocab_size logits. top_p normalizes over the whole
    # vocabulary, so it keeps the full logits.
    logits_rows_fn = None
    if constants.get('top_p', None) is None:
      logits_rows_fn = self._to_logits_rows_fn()
    vocab_size = (
        self.config.num_codebooks * self.config.codebook_size
        + self.config.num_reserved_tokens
    )

    for rvq_index in range(num_active_codebooks):
      min_valid_value = (
          self.config.num_reserved_tokens
          + rvq_index * self.config.codebook_size
      )
      max_valid_value = min_valid_value + self.config.codebook_size
      if logits_rows_fn is None:
        logits, depth_state = self.depth_body.step(
            depth_inputs,
            depth_state,
            training=training,
        )
        logits_window = None
      else:
        hidden, depth_state = _step_all_but_last(
            self.depth_body, depth_inputs, depth_state, training=training
        )
        logits = logits_rows_fn(hidden, min_valid_value, max_valid_value)
        logits_window = (min_valid_value, max_valid_value, vocab_size)

      if self.config.soft_cap_logits is not None:
        logits = logits.apply_values(
            lambda x: mx.tanh(x / self.config.soft_cap_logits)
            * self.config.soft_cap_logits,
        )

      # Perform sampling in float32 for improved stability.
      logits = logits.apply_values_masked(lambda v: v.astype(mx.float32))
      depth_sample = _sample_categorical_with_temperature(
          logits,
          temperature=constants.get('temperature'),
          top_k=constants.get('top_k'),
          top_p=constants.get('top_p', None),
          rng_key=rng,
          classifier_free_guidance_scale=classifier_free_guidance_scale,
          classifier_free_guidance_arity=classifier_free_guidance_arity,
          valid_range=(min_valid_value, max_valid_value),
          logits_window=logits_window,
          logit_guidance_coarse_style=constants.get(
              LOGIT_GUIDANCE_COARSE_STYLE_CONSTANT
          ),
          logit_guidance_fine_style=constants.get(
              LOGIT_GUIDANCE_FINE_STYLE_CONSTANT
          ),
          logit_guidance_cutoff=constants.get(LOGIT_GUIDANCE_CUTOFF_CONSTANT),
          rvq_index=rvq_index,
      )

      # Apply forced output override.
      if forced_output is not None:
        forced_output_i = forced_output[:, rvq_index : rvq_index + 1]
        depth_sample = depth_sample.apply_values(
            lambda v, foi=forced_output_i: mx.where(
                foi == self.config.forced_output_use_sample_id,
                v,
                foi.astype(v.dtype),
            )
        ).mask_invalid()

      rng = mx.stack([mx.random.split(_rng)[1] for _rng in rng])
      depth_samples.append(depth_sample.values)
      depth_inputs = self.embedder.layer(depth_sample, training=training)

    # Pad remaining codebooks with dummy tokens (first token of each codebook).
    if num_active_codebooks < self.config.num_codebooks:
      batch = depth_samples[0].shape[0]
      for rvq_index in range(num_active_codebooks, self.config.num_codebooks):
        dummy_val = (
            self.config.num_reserved_tokens
            + rvq_index * self.config.codebook_size
        )
        dummy = mx.full(depth_samples[0].shape, dummy_val, dtype=depth_samples[0].dtype)
        depth_samples.append(dummy)

    depth_samples = mx.stack(depth_samples, axis=-1)
    depth_samples = sl.Sequence.from_values(depth_samples)

    state = (rng, depth_samples, temporal_state, step + 1)
    return depth_samples, state, None


class EncoderDecoder(nn.Module):
  """An Encoder-Decoder model for sequence-to-sequence tasks.

  This module combines an encoder and a `MultivariateDecoder` to process a
  source sequence and generate a target sequence. It supports static and
  streaming conditioning.
  """

  @dataclasses.dataclass(frozen=True)
  class Config:
    encoder: Encoder.Config
    decoder: MultivariateDecoder.Config
    conditioning_name: str | None = None
    streaming_encoder: bool = False
    name: str | None = None

    def make(self) -> 'EncoderDecoder':
      return EncoderDecoder(self)

  def __init__(self, config: Config):
    super().__init__()
    self.config = config
    self.encoder = config.encoder.make()
    self.decoder = config.decoder.make()
    self.sampler = StreamingEncoderDecoderSampler(
        encoder=self.encoder,
        decoder=self.decoder,
        streaming_encoder=config.streaming_encoder,
        encoder_lookahead=0,
        conditioning_name=config.conditioning_name,
    )

  def get_sampler_sequence_layer(self) -> sl.SequenceLayer:
    """Returns a SequenceLayer that samples from this model."""
    return self.sampler

  def encode(
      self,
      source: sl.Sequence,
      training: bool = False,
      conditioning: sl.Sequence | None = None,
  ) -> sl.Sequence:
    del conditioning
    return self.encoder.layer(source, training=training)

  # def __call__(
  #     self,
  #     source: sl.Sequence,
  #     target: sl.Sequence,
  #     training: bool,
  #     conditioning: sl.Sequence | None = None,
  # ):
  #   del conditioning
  #   encoded = self.encode(source, training=training)
  #   constants = dict()

  #   if self.config.conditioning_name is not None:
  #     constants[self.config.conditioning_name] = encoded

  #   logits, emits = self.decoder.layer_with_emits(
  #       target,
  #       training=training,
  #       constants=constants,
  #   )
  #   logits = logits.apply_values(lambda v: v.astype(mx.float32))

  #   loss = optax.softmax_cross_entropy_with_integer_labels(
  #       logits=logits.values, labels=emits['targets'].values
  #   )
  #   loss = sl.Sequence.from_values(mx.mean(loss, -1) / loss.shape[1])

  #   return {
  #       'logits': logits,
  #       'negative_log_likelihood': loss,
  #   }


class StreamingEncoderDecoderSampler(sl.SequenceLayer):
  """A streaming encoder and autoregressive sampler as a SequenceLayer."""

  def __init__(self, encoder, decoder, streaming_encoder, encoder_lookahead, conditioning_name=None):
    super().__init__()
    self.encoder = encoder
    self.decoder = decoder
    self.streaming_encoder = streaming_encoder
    self.encoder_lookahead = encoder_lookahead
    self.conditioning_name = conditioning_name
    assert self.decoder.temporal_body.input_latency == 0
    assert self.decoder.temporal_body.output_latency == 0

  @property
  def block_size(self) -> int:
    if self.streaming_encoder:
      return self.encoder.body.block_size
    return 1

  @property
  def output_ratio(self) -> fractions.Fraction:
    if self.streaming_encoder:
      return self.encoder.body.output_ratio
    else:
      return fractions.Fraction(1)

  @property
  def input_latency(self) -> int:
    return self.encoder.body.input_latency

  @property
  def output_latency(self) -> int:
    return self.encoder.body.output_latency


  def get_output_shape(
      self, input_shape: sl.ShapeLike, *, constants: sl.Constants | None = None
  ) -> sl.Shape:
    return (self.decoder.config.num_codebooks,)


  def get_output_dtype(
      self,
      input_dtype: sl.DType,
      *,
      constants: sl.Constants | None = None,
  ) -> sl.DType:
    return mx.int32

  @sl.check_layer
  def layer(
      self,
      x: sl.Sequence,
      *,
      training: bool = False,
      constants: sl.Constants | None = None,
  ) -> sl.Sequence:
    encoded = self.encoder.body.layer(x, training=training, constants=constants)

    if constants is None:
      constants = {}

    temperature = (
        constants[TEMPERATURE_CONSTANT]
        if TEMPERATURE_CONSTANT in constants
        else 1.0
    )
    top_k = (
        constants[TOP_K_CONSTANT]
        if TOP_K_CONSTANT in constants
        else None
    )
    top_p = (
        constants[TOP_P_CONSTANT]
        if TOP_P_CONSTANT in constants
        else None
    )
    prng_key = (constants or {}).get(PRNG_KEY_CONSTANT)
    max_length = (
        constants[MAX_LENGTH_CONSTANT]
        if MAX_LENGTH_CONSTANT in constants
        else x.shape[1]
    )

    samples = self.decoder.sample(
        batch_size=x.shape[0],
        conditioning=encoded,
        training=training,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        max_length=max_length,
        prng_key=prng_key,
    )
    return samples

  def get_initial_state(
      self,
      batch_size: int,
      input_spec: sl.ChannelSpec,
      *,
      training: bool = False,
      constants: sl.Constants | None = None,
  ) -> sl.State:
    constants = dict(constants) or {}
    classifier_free_guidance_scales = get_prefixed_constants(
        constants,
        prefix=CLASSIFIER_FREE_GUIDANCE_SCALE_CONSTANT,
    )
    if classifier_free_guidance_scales:
      # Multiply the effective batch size to account for the negative guidance
      # states.
      batch_size *= len(classifier_free_guidance_scales) + 1

    encoder_state = self.encoder.body.get_initial_state(
        batch_size, input_spec, training=training, constants=constants
    )
    encoder_spec = self.encoder.body.get_output_spec(
        input_spec, constants=constants
    )

    zero_encoded = sl.Sequence(
        mx.zeros(
            (batch_size, self.encoder.body.block_size) + encoder_spec.shape,
            dtype=encoder_spec.dtype,
        ),
        mx.zeros((batch_size, self.encoder.body.block_size), mx.bool_),
    )

    if self.streaming_encoder:
      constants[self.conditioning_name] = zero_encoded

    sampler_sos = self.decoder.get_sos(batch_size)
    sampler_state = self.decoder.get_initial_state(
        batch_size,
        sampler_sos.channel_spec,
        training=training,
        constants=constants,
    )

    # Delay the SOS input until this many timesteps have passed.
    sampler_delay_countdown = mx.full(
        [batch_size], self.encoder_lookahead, mx.int32
    )

    state = (
        encoder_state,
        sampler_sos,
        sampler_state,
        sampler_delay_countdown,
    )
    if classifier_free_guidance_scales:
      # Pack the ordinary and negative guidance states into a single batch
      # element.
      state = split_batch_dim(
          state, len(classifier_free_guidance_scales) + 1
      )

    return state

  @sl.check_step
  def step(
      self,
      x: sl.Sequence,
      state: sl.State,
      *,
      training: bool = False,
      constants: sl.Constants | None = None,
  ) -> tuple[sl.Sequence, sl.State]:
    assert x.shape[1] % self.encoder.body.block_size == 0
    if self.block_size > 1:
      raise NotImplementedError(
          'Block sizes greater than 1 are not implemented.'
      )

    if not self.streaming_encoder:
      raise NotImplementedError(
          'Stepwise processing requires a streaming encoder.'
      )

    if x.shape[1] > 1:
      raise NotImplementedError
      output, state, unused_emits = utils.step_by_step_static(
          self,
          x,
          training=training,
          initial_state=state,
          constants=constants,
          with_emits=False,
          stream_constants=self.streaming_encoder,
      )
      return output, state

    if constants is None:
      constants = {}

    classifier_free_guidance_scales = get_prefixed_constants(
        constants, prefix=CLASSIFIER_FREE_GUIDANCE_SCALE_CONSTANT
    )
    classifier_free_guidance_negatives = get_prefixed_constants(
        constants,
        prefix=CLASSIFIER_FREE_GUIDANCE_NEGATIVE_CONSTANT,
    )

    if classifier_free_guidance_scales:
      # Due to SLEngine requirements, elements of a batch can be mixed up
      # arbitrarily and so must be handled individually.  This forces us to
      # store the negative guidance state(s) in the same batch element as the
      # ordinary state, and take the negative inputs as auxiliary constants.
      state = merge_batch_dim(state)

      if not classifier_free_guidance_negatives:
        logging.warning(
            'Classifier free guidance scale(s) specified, but negative(s) not'
            ' specified; using -1 as negatives.'
        )
        x_neg = [sl.Sequence(values=mx.full(x.values.shape, -1), mask=x.mask)] * len(
            classifier_free_guidance_scales
        )
      else:
        if set(classifier_free_guidance_scales.keys()) != set(
            classifier_free_guidance_negatives.keys()
        ):
          raise ValueError(
              'Classifier free guidance scale keys and negative keys do not'
              ' match.'
          )
        # Order negatives canonically by key to make sure they line up with the
        # scales.
        x_neg = [
            v for _, v in sorted(classifier_free_guidance_negatives.items())
        ]

      arity = len(x_neg) + 1
      x = interleave_sequences(x, *x_neg)

      # We also need to repeat the batched constants to account for the
      # multiplied batch size.
      is_repeatable = lambda v: (
          v is not None
          and not isinstance(v, sl.Sequence)
          and mx.array(v).ndim >= 1
      )
      constants = {
          k: (
              _tree_map(lambda a: mx.repeat(a, arity, axis=0), v)
              if is_repeatable(v)
              else v
          )
          for k, v in constants.items()
          if v is not None
      }

    (
        encoder_state,
        sampler_previous_output,
        sampler_state,
        sampler_delay_countdown,
    ) = state

    encoded, encoder_state = self.encoder.body.step(
        x, encoder_state, training=training, constants=constants
    )

    sampler_constants = constants | {self.conditioning_name: encoded}

    delay_active = sampler_delay_countdown > 0
    sampler_delay_countdown = mx.maximum(0, sampler_delay_countdown - 1)

    def broadcast_delay_active(ndim) -> mx.array:
      return delay_active.reshape(delay_active.shape + (1,) * (ndim - 1))

    delay_active_values = broadcast_delay_active(sampler_previous_output.ndim)
    delay_active_mask = broadcast_delay_active(2)

    # Use an invalid step input until the sampler_delay_countdown countdown
    # timer has elapsed.
    step_input = sl.MaskedSequence(
        mx.where(
            delay_active_values,
            mx.zeros_like(sampler_previous_output.values),
            sampler_previous_output.values,
        ),
        mx.where(
            delay_active_mask,
            mx.zeros_like(sampler_previous_output.mask),
            sampler_previous_output.mask,
        ),
    )

    sampler_output, sampler_state = self.decoder.step(
        step_input,
        sampler_state,
        training=training,
        constants=sampler_constants,
    )
    assert sampler_output.shape[1] == 1, sampler_output.shape

    # Only update sampler_previous_output if the sampler_delay_countdown
    # countdown timer has elapsed.
    sampler_previous_output = sl.MaskedSequence(
        mx.where(
            delay_active_values,
            sampler_previous_output.values,
            sampler_output.values,
        ),
        mx.where(
            delay_active_mask,
            sampler_previous_output.mask,
            sampler_output.mask,
        ),
    )

    state = (
        encoder_state,
        sampler_previous_output,
        sampler_state,
        sampler_delay_countdown,
    )
    if classifier_free_guidance_scales:
      # Pack the negative guidance state into the same batch element as the
      # ordinary state.
      arity = len(classifier_free_guidance_scales) + 1
      sampler_output = sampler_output[::arity]
      state = split_batch_dim(state, arity)

    return sampler_output, state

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

"""Unit test for Fp32LayerNormalization."""

import unittest

import ml_dtypes
import mlx.core as mx
import numpy as np
import sequence_layers.mlx as sl

from magenta_rt.mlx import load_weights
from magenta_rt.mlx import transformer as mlx_transformer


def _to_mx_bf16(arr: np.ndarray) -> mx.array:
  bf16 = arr.astype(ml_dtypes.bfloat16)
  return mx.array(bf16.view(np.uint16)).view(mx.bfloat16)


class TestFp32LayerNormalization(unittest.TestCase):
  """Verify Fp32LayerNormalization matches an fp32 affine NumPy oracle."""

  def test_matches_fp32_oracle_and_differs_from_bf16_layer_norm(self):
    eps = 1e-6
    rng = np.random.default_rng(7)
    x_bf16 = rng.standard_normal((2, 4, 64)).astype(ml_dtypes.bfloat16)
    scale_bf16 = (1.0 + 0.3 * rng.standard_normal((64,))).astype(
        ml_dtypes.bfloat16
    )
    bias_bf16 = (0.2 * rng.standard_normal((64,))).astype(ml_dtypes.bfloat16)

    # Independent fp32 NumPy oracle: mean, variance, normalization, and affine
    # transform are all computed in float32 before rounding once to bfloat16.
    x_f32 = x_bf16.astype(np.float32)
    mean = np.mean(x_f32, axis=-1, keepdims=True)
    var = np.mean((x_f32 - mean) ** 2, axis=-1, keepdims=True)
    normed = (x_f32 - mean) / np.sqrt(var + eps)
    expected_fp32_affine = (
        normed * scale_bf16.astype(np.float32) + bias_bf16.astype(np.float32)
    ).astype(ml_dtypes.bfloat16)

    seq = sl.Sequence(
        _to_mx_bf16(x_bf16),
        mx.ones((2, 4), dtype=mx.bool_),
    )
    linen_params = {
        'scale': scale_bf16.astype(np.float32),
        'bias': bias_bf16.astype(np.float32),
    }

    fp32_cfg = mlx_transformer.Fp32LayerNormalization.Config(
        epsilon=eps,
        use_scale=True,
        use_bias=True,
        reductions_in_at_least_fp32=True,
        name='final_ln',
    )
    fp32_ln = fp32_cfg.make()
    self.assertIsInstance(fp32_ln, sl.LayerNormalization)
    load_weights._load_layer_norm(fp32_ln, linen_params)
    np.testing.assert_array_equal(
        np.array(fp32_ln.scale), linen_params['scale']
    )
    np.testing.assert_array_equal(
        np.array(fp32_ln.bias), linen_params['bias']
    )
    load_weights.convert_to_bf16(fp32_ln)

    y_layer = fp32_ln.layer(seq, training=False)
    y_step, _ = fp32_ln.step(
        seq,
        fp32_ln.get_initial_state(2, seq.channel_spec, training=False),
        training=False,
    )
    mx.eval(y_layer.values, y_step.values)
    self.assertEqual(y_layer.dtype, mx.bfloat16)
    np.testing.assert_array_equal(
        np.array(y_layer.values.view(mx.uint16)),
        expected_fp32_affine.view(np.uint16),
    )
    np.testing.assert_array_equal(
        np.array(y_step.values.view(mx.uint16)),
        np.array(y_layer.values.view(mx.uint16)),
    )

    # Negative control: plain sl.LayerNormalization applies scale and bias in
    # bfloat16 and differs from the float32-affine oracle on these inputs.
    plain_ln = sl.LayerNormalization.Config(
        epsilon=eps,
        use_scale=True,
        use_bias=True,
        reductions_in_at_least_fp32=True,
        name='final_ln',
    ).make()
    plain_ln.scale = _to_mx_bf16(scale_bf16)
    plain_ln.bias = _to_mx_bf16(bias_bf16)
    y_plain = plain_ln.layer(seq, training=False)
    mx.eval(y_plain.values)
    self.assertEqual(y_plain.dtype, mx.bfloat16)
    self.assertFalse(
        np.array_equal(
            np.array(y_plain.values.view(mx.uint16)),
            expected_fp32_affine.view(np.uint16),
        )
    )


if __name__ == '__main__':
  unittest.main(verbosity=2)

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

"""Unit tests for GPTQ quantization (magenta_rt.mlx.gptq).

Tests bit-level parity between gptq_quantize_weight(W, H=I) and mx.quantize(W).
With H=I (identity Hessian), GPTQ performs no error compensation, so the output
should be identical to standard nearest-rounding quantization.

Usage:
  pytest tests/test_gptq.py -v
"""

import unittest

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import sequence_layers.mlx as sl

from magenta_rt.mlx.gptq import (
    _pack_int4,
    gptq_calibrate_and_quantize,
    gptq_quantize_weight,
)
from magenta_rt.mlx.load_weights import convert_to_bf16, materialize_deferred
from magenta_rt.mlx.quantize import quantize_embedding, quantize_model


class TestPackInt4(unittest.TestCase):
  """Test int4 packing/unpacking roundtrip."""

  def test_pack_known_values(self):
    """Pack known int4 values and verify uint32 output."""
    # 8 values [0..7] packed into one uint32, LSB-first
    Q = mx.array([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=mx.int32)
    packed = _pack_int4(Q, bits=4)
    mx.eval(packed)
    # Expected: 0x76543210
    self.assertEqual(packed[0, 0].item(), 0x76543210)

  def test_pack_unpack_roundtrip(self):
    """Pack random int4 values and verify roundtrip."""
    mx.random.seed(99)
    Q = mx.random.randint(0, 16, shape=(32, 64)).astype(mx.int32)
    packed = _pack_int4(Q, bits=4)
    mx.eval(packed)

    # Unpack
    elems_per_int = 8
    Q_unpacked = mx.zeros_like(Q)
    for k in range(elems_per_int):
      nibbles = ((packed >> (k * 4)) & 0xF).astype(mx.int32)
      for p in range(nibbles.shape[1]):
        col = k + p * elems_per_int
        if col < Q.shape[1]:
          Q_unpacked[:, col] = nibbles[:, p]
    mx.eval(Q_unpacked)
    self.assertTrue(mx.array_equal(Q, Q_unpacked).item())


class TestGPTQIdentityParity(unittest.TestCase):
  """gptq_quantize_weight(W, H=I) must be bit-identical to mx.quantize(W).

  This is the fundamental sanity check: with no error compensation (H=I),
  GPTQ should reproduce the exact same packed weights, scales, and biases
  as MLX's native quantization.
  """

  def _assert_parity(self, rows, cols, group_size=32, seed=42):
    """Helper: verify bit-identical output for a given matrix size."""
    mx.random.seed(seed)
    W = mx.random.normal((rows, cols)).astype(mx.bfloat16)
    H = mx.eye(cols)

    packed_gptq, scales_gptq, biases_gptq = gptq_quantize_weight(
        W, H, bits=4, group_size=group_size)
    packed_ref, scales_ref, biases_ref = mx.quantize(
        W, group_size=group_size, bits=4)
    mx.eval(packed_gptq, packed_ref,
            scales_gptq, scales_ref,
            biases_gptq, biases_ref)

    self.assertTrue(
        mx.array_equal(scales_gptq, scales_ref).item(),
        f'Scales mismatch for [{rows}, {cols}] (group_size={group_size})')
    self.assertTrue(
        mx.array_equal(biases_gptq, biases_ref).item(),
        f'Biases mismatch for [{rows}, {cols}] (group_size={group_size})')
    self.assertTrue(
        mx.array_equal(packed_gptq, packed_ref).item(),
        f'Packed weights mismatch for [{rows}, {cols}] (group_size={group_size})')

  def test_small_square(self):
    """[128, 128] matrix with group_size=32."""
    self._assert_parity(128, 128, group_size=32)

  def test_large_square(self):
    """[4096, 4096] matrix with group_size=32 — matches real model layer size."""
    self._assert_parity(4096, 4096, group_size=32)

  def test_rectangular_wide(self):
    """[1024, 4096] — typical FFN up-projection shape."""
    self._assert_parity(1024, 4096, group_size=32)

  def test_rectangular_tall(self):
    """[4096, 1024] — typical FFN down-projection shape."""
    self._assert_parity(4096, 1024, group_size=32)

  def test_group_size_64(self):
    """Verify parity with group_size=64."""
    self._assert_parity(256, 256, group_size=64)

  def test_multiple_seeds(self):
    """Verify parity across different random seeds to catch edge cases."""
    for seed in [0, 1, 7, 13, 42, 99, 123, 256]:
      with self.subTest(seed=seed):
        self._assert_parity(64, 128, group_size=32, seed=seed)


class TestQuantizeModelDispatch(unittest.TestCase):
  """Verify MRT-owned quantization dispatch on Embedding, Dense, EinsumDense, and Attention."""

  @staticmethod
  def _build_and_init_block(seed=7):
    block = sl.Serial.Config([
        sl.LocalDotProductSelfAttention.Config(
            num_heads=2,
            units_per_head=32,
            max_past_horizon=4,
            max_future_horizon=0,
            block_size=4,
            use_bias=True,
            input_projection=sl.SeparateQueryKeyValueProjection(),
            query_network=sl.ApplyRotaryPositionalEncoding.Config(
                max_wavelength=10000
            ),
            key_network=sl.ApplyRotaryPositionalEncoding.Config(
                max_wavelength=10000
            ),
            compute_dtype=mx.bfloat16,
            param_dtype=mx.float32,
        ),
        sl.EinsumDense.Config(
            '...nh,dnh->...d',
            [64],
            bias_axes='d',
            compute_dtype=mx.bfloat16,
            param_dtype=mx.float32,
        ),
        sl.StreamingLocalDotProductAttention.Config(
            source_name='src',
            num_heads=2,
            units_per_head=32,
            max_past_horizon=4,
            max_future_horizon=0,
            block_size=4,
            use_bias=True,
            compute_dtype=mx.bfloat16,
            param_dtype=mx.float32,
        ),
        sl.EinsumDense.Config(
            '...nh,dnh->...d',
            [64],
            compute_dtype=mx.bfloat16,
            param_dtype=mx.float32,
        ),
        sl.Dense.Config(
            64,
            use_bias=True,
            compute_dtype=mx.bfloat16,
            param_dtype=mx.float32,
        ),
    ]).make()

    input_spec = sl.ChannelSpec(shape=(64,), dtype=mx.bfloat16)
    src = sl.Sequence(
        mx.ones((1, 1, 64), dtype=mx.bfloat16),
        mx.ones((1, 1), dtype=mx.bool_),
    )
    materialize_deferred(
        block, batch_size=1, input_spec=input_spec, constants={'src': src}
    )

    mx.random.seed(seed)
    self_attn, out_proj1, cross_attn, out_proj2, dense = block.layers
    self_attn.q_proj = mx.random.normal(self_attn.q_proj.shape)
    self_attn.kv_proj = mx.random.normal(self_attn.kv_proj.shape)
    self_attn.q_bias = mx.random.normal(self_attn.q_bias.shape)
    self_attn.kv_bias = mx.random.normal(self_attn.kv_bias.shape)
    out_proj1.kernel = mx.random.normal(out_proj1.kernel.shape)
    out_proj1.bias = mx.random.normal(out_proj1.bias.shape)
    cross_attn.q_proj = mx.random.normal(cross_attn.q_proj.shape)
    cross_attn.kv_proj = mx.random.normal(cross_attn.kv_proj.shape)
    cross_attn.q_bias = mx.random.normal(cross_attn.q_bias.shape)
    cross_attn.kv_bias = mx.random.normal(cross_attn.kv_bias.shape)
    out_proj2.kernel = mx.random.normal(out_proj2.kernel.shape)
    dense.linear.weight = mx.random.normal(dense.linear.weight.shape)
    dense.linear.bias = mx.random.normal(dense.linear.bias.shape)
    convert_to_bf16(block)
    mx.eval(block.parameters())
    return block

  def test_quantize_embedding_matches_nn_quantized_embedding(self):
    def _to_bits_np(arr: mx.array) -> np.ndarray:
      if arr.dtype == mx.bfloat16:
        return np.array(arr.view(mx.uint16))
      return np.array(arr)

    cases = [
        # (table_dtype, compute_dtype, bits, group_size, via_model)
        (mx.bfloat16, None, 8, 64, True),
        (mx.bfloat16, mx.bfloat16, 8, 64, False),
        (mx.bfloat16, mx.float32, 8, 64, True),
        (mx.float32, None, 8, 64, False),
        (mx.float32, mx.bfloat16, 4, 32, True),
    ]
    indices = mx.array([[0, 5, 17, 31], [3, 12, 12, 29]], dtype=mx.int32)
    mask = mx.array([[True, True, True, False], [True, False, True, True]])
    x = sl.Sequence(indices, mask)

    for idx, (table_dtype, compute_dtype, bits, group_size, via_model) in enumerate(cases):
      with self.subTest(
          table_dtype=table_dtype,
          compute_dtype=compute_dtype,
          bits=bits,
          group_size=group_size,
          via_model=via_model,
      ):
        mx.random.seed(100 + idx)
        table = mx.random.normal((32, 128)).astype(table_dtype)
        mx.eval(table)

        emb = sl.Embedding.Config(
            dimension=128,
            num_embeddings=32,
            compute_dtype=compute_dtype,
            param_dtype=table_dtype,
        ).make()
        emb.embedding = mx.array(table)

        if via_model:
          quantize_model(emb, group_size=group_size, bits=bits)
        else:
          quantize_embedding(emb, group_size=group_size, bits=bits)

        self.assertIsNone(emb.embedding)
        self.assertIsNotNone(getattr(emb, 'q_weight', None))
        self.assertIsNotNone(getattr(emb, 'q_scales', None))
        self.assertIsNotNone(getattr(emb, 'q_biases', None))

        actual = emb.layer(x, training=False)
        mx.eval(actual.values, actual.mask)

        # Reference: nn.QuantizedEmbedding built from the same table + cast.
        ref_emb = nn.Embedding(32, 128)
        ref_emb.weight = mx.array(table)
        ref_q = ref_emb.to_quantized(group_size=group_size, bits=bits)
        expected = ref_q(indices.astype(mx.int32))
        if compute_dtype is not None:
          expected = expected.astype(compute_dtype)
        mx.eval(expected)

        self.assertEqual(actual.dtype, expected.dtype)
        np.testing.assert_array_equal(
            _to_bits_np(actual.values), _to_bits_np(expected)
        )
        np.testing.assert_array_equal(np.array(actual.mask), np.array(mask))

  def test_quantize_model_covers_all_layer_families_and_is_idempotent(self):
    block = self._build_and_init_block(seed=11)
    emb = sl.Embedding.Config(
        dimension=64,
        num_embeddings=16,
        compute_dtype=mx.bfloat16,
        param_dtype=mx.float32,
    ).make()
    mx.random.seed(10)
    emb.embedding = mx.random.normal(emb.embedding.shape).astype(mx.bfloat16)
    mx.eval(emb.embedding)

    class _BlockWithEmbedding(nn.Module):
      def __init__(self, embedding, body):
        super().__init__()
        self.embedding = embedding
        self.body = body

    model = _BlockWithEmbedding(emb, block)
    quantize_model(model, group_size=32, bits=4)

    self_attn, out_proj1, cross_attn, out_proj2, dense = block.layers
    self.assertIsNone(emb.embedding)
    self.assertIsNotNone(getattr(emb, 'q_weight', None))
    self.assertIsNotNone(getattr(emb, 'q_scales', None))
    self.assertIsNotNone(getattr(emb, 'q_biases', None))
    self.assertIsInstance(dense.linear, nn.QuantizedLinear)
    self.assertIsNotNone(getattr(out_proj1, 'q_weight', None))
    self.assertIsNotNone(getattr(out_proj2, 'q_weight', None))
    self.assertIsNotNone(getattr(self_attn, 'qkv_proj_qw', None))
    self.assertIsNotNone(getattr(cross_attn, 'q_proj_qw', None))
    self.assertIsNotNone(getattr(cross_attn, 'kv_proj_qw', None))

    mx.random.seed(12)
    codes = sl.Sequence(
        mx.array([[1, 7]], dtype=mx.int32),
        mx.array([[True, False]]),
    )
    src = sl.Sequence(
        mx.random.normal((1, 2, 64)).astype(mx.bfloat16),
        mx.array([[True, True]]),
    )
    embedded = emb.layer(codes, training=False)
    y_layer = block.layer(embedded, training=False, constants={'src': src})
    mx.eval(y_layer.values)

    # Calling quantize_model a second time preserves weights and outputs.
    quantize_model(model, group_size=32, bits=4)
    embedded_again = emb.layer(codes, training=False)
    y_layer_again = block.layer(
        embedded_again, training=False, constants={'src': src}
    )
    mx.eval(y_layer_again.values)
    self.assertTrue(mx.array_equal(y_layer.values, y_layer_again.values).item())

  def test_gptq_identity_hessian_matches_quantize_model_end_to_end(self):
    ref_block = self._build_and_init_block(seed=23)
    gptq_block = self._build_and_init_block(seed=23)

    mx.random.seed(24)
    x_step = sl.Sequence(
        mx.random.normal((1, 1, 64)).astype(mx.bfloat16),
        mx.ones((1, 1), dtype=mx.bool_),
    )
    src_step = sl.Sequence(
        mx.random.normal((1, 1, 64)).astype(mx.bfloat16),
        mx.ones((1, 1), dtype=mx.bool_),
    )
    input_spec = sl.ChannelSpec(shape=(64,), dtype=mx.bfloat16)

    def calibrate_fn(m):
      st = m.get_initial_state(
          1, input_spec, training=False, constants={'src': src_step}
      )
      y, _ = m.step(
          x_step, st, training=False, constants={'src': src_step}
      )
      mx.eval(y.values)

    quantize_model(ref_block, group_size=32, bits=4)
    gptq_calibrate_and_quantize(
        gptq_block,
        calibrate_fn,
        bits=4,
        group_size=32,
        debug_identity_hessian=True,
    )

    st_ref = ref_block.get_initial_state(
        1, input_spec, training=False, constants={'src': src_step}
    )
    st_gptq = gptq_block.get_initial_state(
        1, input_spec, training=False, constants={'src': src_step}
    )
    y_ref, _ = ref_block.step(
        x_step, st_ref, training=False, constants={'src': src_step}
    )
    y_gptq, _ = gptq_block.step(
        x_step, st_gptq, training=False, constants={'src': src_step}
    )
    mx.eval(y_ref.values, y_gptq.values)
    self.assertTrue(
        mx.array_equal(
            ref_block.layers[0].qkv_proj_qw, gptq_block.layers[0].qkv_proj_qw
        ).item()
    )
    self.assertTrue(
        mx.array_equal(
            ref_block.layers[1].q_weight, gptq_block.layers[1].q_weight
        ).item()
    )
    self.assertTrue(
        mx.array_equal(
            ref_block.layers[4].linear.weight,
            gptq_block.layers[4].linear.weight,
        ).item()
    )
    self.assertTrue(mx.array_equal(y_ref.values, y_gptq.values).item())


if __name__ == '__main__':
  unittest.main(verbosity=2)

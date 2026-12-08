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

"""Weight-only quantization helpers for SequenceLayers MLX modules in MagentaRT.

``mlx.nn.quantize`` converts leaf ``nn.Linear`` submodules (including
``sl.Dense.linear``) to ``nn.QuantizedLinear``. Standalone ``sequence_layers``
does not provide MLX weight quantization, so modules that hold weights directly
as ``mx.array`` attributes — ``sl.Embedding``, ``sl.EinsumDense``
(head-combining ``'...nh,dnh->...d'`` output projections),
``sl.DotProductSelfAttention`` / ``sl.LocalDotProductSelfAttention``, and
``sl.StreamingDotProductAttention`` / ``sl.StreamingLocalDotProductAttention`` —
are quantized in place here by ``isinstance`` dispatch.
"""

import types

import mlx.core as mx
import mlx.nn as nn
import sequence_layers.mlx as sl


def _quantized_matmul_proj(
    x: mx.array,
    q_weight: mx.array,
    q_scales: mx.array,
    q_biases: mx.array,
    group_size: int,
    bits: int,
) -> mx.array:
  """Computes affine weight-only quantized matrix multiplication."""
  return mx.quantized_matmul(
      x,
      q_weight,
      scales=q_scales,
      biases=q_biases,
      transpose=True,
      group_size=group_size,
      bits=bits,
  )


def quantize_embedding(
    layer: sl.Embedding,
    group_size: int = 64,
    bits: int = 4,
) -> None:
  """Quantizes an ``sl.Embedding`` table in place."""
  if (
      getattr(layer, 'q_weight', None) is not None
      or getattr(layer, 'embedding', None) is None
      or layer.embedding.shape[-1] % group_size != 0
  ):
    return

  layer.q_weight, layer.q_scales, layer.q_biases = mx.quantize(
      layer.embedding, group_size=group_size, bits=bits
  )
  layer._q_group_size = group_size
  layer._q_bits = bits
  layer.embedding = None

  @sl.check_layer
  def _quantized_layer(
      self,
      x: sl.Sequence,
      *,
      training: bool = False,
      constants: sl.Constants | None = None,
  ) -> sl.Sequence:
    del training, constants
    self._validate(x.dtype)
    compute_dtype = self.config.compute_dtype

    def lookup(v: mx.array) -> mx.array:
      idx = v.astype(mx.int32)
      result = mx.dequantize(
          self.q_weight[idx],
          scales=self.q_scales[idx],
          biases=self.q_biases[idx],
          group_size=self._q_group_size,
          bits=self._q_bits,
      )
      if compute_dtype is not None:
        result = result.astype(compute_dtype)
      return result

    return x.apply_values(lookup)

  layer.layer = types.MethodType(_quantized_layer, layer)


def quantize_einsum_dense(
    layer: sl.EinsumDense,
    *,
    group_size: int = 64,
    bits: int = 4,
) -> sl.EinsumDense:
  """Quantizes an ``'...nh,dnh->...d'`` ``sl.EinsumDense`` kernel in place."""
  if (
      getattr(layer, 'q_weight', None) is not None
      or layer.kernel is None
      or layer.config.equation != '...nh,dnh->...d'
      or (layer.kernel.shape[-1] * layer.kernel.shape[-2]) % group_size != 0
  ):
    return layer

  d, n, h = layer.kernel.shape
  kernel_2d = layer.kernel.reshape(d, n * h)
  layer.q_weight, layer.q_scales, layer.q_biases = mx.quantize(
      kernel_2d, group_size=group_size, bits=bits
  )
  layer._q_group_size = group_size
  layer._q_bits = bits
  layer.kernel = None

  @sl.check_layer
  def _quantized_layer(
      self,
      x: sl.Sequence,
      *,
      training: bool = False,
      constants: sl.Constants | None = None,
  ) -> sl.Sequence:
    del training, constants
    dtype = self.get_output_dtype(x.dtype)
    activation = self.config.activation

    def quantized_einsum_fn(v: mx.array) -> mx.array:
      v_2d = v.reshape(*v.shape[:-2], n * h).astype(self.q_scales.dtype)
      y = _quantized_matmul_proj(
          v_2d,
          self.q_weight,
          self.q_scales,
          self.q_biases,
          self._q_group_size,
          self._q_bits,
      ).astype(dtype)
      if self.bias is not None:
        y = y + self.bias.astype(dtype)
      if activation is not None:
        y = activation(y)
      return y

    if self.config.bias_axes or activation is not None:
      return x.apply_values(quantized_einsum_fn)
    return x.apply_values_masked(quantized_einsum_fn)

  layer.layer = types.MethodType(_quantized_layer, layer)
  return layer



def _num_kv_heads(config) -> int:
  """Returns ``config.num_kv_heads``, or ``config.num_heads`` when it is unset."""
  return getattr(config, 'num_kv_heads', None) or config.num_heads


def quantize_self_attention(
    layer: sl.DotProductSelfAttention,
    *,
    group_size: int = 64,
    bits: int = 4,
) -> sl.DotProductSelfAttention:
  """Quantizes ``DotProductSelfAttention`` / ``LocalDotProductSelfAttention`` QKV projections in place."""
  if getattr(layer, 'qkv_proj_qw', None) is not None:
    return layer

  in_features = None
  if getattr(layer, 'qkv_proj', None) is not None:
    in_features = layer.qkv_proj.shape[0]
  elif (
      getattr(layer, 'q_proj', None) is not None
      and getattr(layer, 'kv_proj', None) is not None
  ):
    in_features = layer.q_proj.shape[0]

  if in_features is None or in_features % group_size != 0:
    return layer

  if getattr(layer, 'qkv_proj', None) is not None:
    w_qkv = layer.qkv_proj.T
  else:
    w_qkv = mx.concatenate([layer.q_proj.T, layer.kv_proj.T], axis=0)

  layer.qkv_proj_qw, layer.qkv_proj_qs, layer.qkv_proj_qb = mx.quantize(
      w_qkv, group_size=group_size, bits=bits
  )
  layer._quant_group_size = group_size
  layer._quant_bits = bits

  layer.qkv_proj = None
  layer.q_proj = None
  layer.kv_proj = None

  proj = layer.config.input_projection
  shared_kv = (
      isinstance(proj, sl.CombinedQueryKeyValueProjection)
      and proj.share_kv_projection
  ) or isinstance(proj, sl.QueryAndSharedKeyValueProjection)

  if layer.config.use_bias and getattr(layer, 'qkv_bias', None) is not None:
    d_q = layer.config.num_heads * layer.config.units_per_head
    layer.q_bias, layer.kv_bias = mx.split(layer.qkv_bias, [d_q], axis=-1)
    layer.qkv_bias = None

  def _project_qkv(
      self, x: sl.Sequence
  ) -> tuple[sl.Sequence, sl.Sequence, sl.Sequence]:
    b, t = x.shape[:2]
    proj_dtype = self.get_output_dtype(x.dtype)
    v = x.values.astype(self.qkv_proj_qs.dtype)
    qkv = _quantized_matmul_proj(
        v,
        self.qkv_proj_qw,
        self.qkv_proj_qs,
        self.qkv_proj_qb,
        self._quant_group_size,
        self._quant_bits,
    ).astype(proj_dtype)

    d_q = self.config.num_heads * self.config.units_per_head
    d_k = _num_kv_heads(self.config) * self.config.units_per_head
    if shared_kv:
      q, k = mx.split(qkv, [d_q], axis=-1)
      if self.config.use_bias:
        if self.q_bias is not None:
          q = q + self.q_bias.astype(proj_dtype)
        if self.kv_bias is not None:
          k = k + self.kv_bias.astype(proj_dtype)
      q = q.reshape(b, t, self.config.num_heads, self.config.units_per_head)
      k = k.reshape(b, t, _num_kv_heads(self.config), self.config.units_per_head)
      val = k
    else:
      q, k, val = mx.split(qkv, [d_q, d_q + d_k], axis=-1)
      if self.config.use_bias:
        if self.q_bias is not None:
          q = q + self.q_bias.astype(proj_dtype)
        if self.kv_bias is not None:
          kb, vb = mx.split(self.kv_bias.astype(proj_dtype), 2, axis=-1)
          k = k + kb
          val = val + vb
      q = q.reshape(b, t, self.config.num_heads, self.config.units_per_head)
      k = k.reshape(b, t, _num_kv_heads(self.config), self.config.units_per_head)
      val = val.reshape(b, t, _num_kv_heads(self.config), self.config.units_per_head)

    return (
        sl.Sequence(q, x.mask),
        sl.Sequence(k, x.mask),
        sl.Sequence(val, x.mask),
    )

  layer._project_qkv = types.MethodType(_project_qkv, layer)
  return layer


def quantize_streaming_attention(
    layer: sl.StreamingDotProductAttention,
    *,
    group_size: int = 64,
    bits: int = 4,
) -> sl.StreamingDotProductAttention:
  """Quantizes ``StreamingDotProductAttention`` / ``StreamingLocalDotProductAttention`` Q and KV projections in place."""
  if (
      getattr(layer, 'q_proj_qw', None) is not None
      or getattr(layer, 'q_proj', None) is None
      or getattr(layer, 'kv_proj', None) is None
      or layer.q_proj.shape[0] % group_size != 0
      or layer.kv_proj.shape[0] % group_size != 0
  ):
    return layer

  layer._quant_group_size = group_size
  layer._quant_bits = bits

  layer.q_proj_qw, layer.q_proj_qs, layer.q_proj_qb = mx.quantize(
      layer.q_proj.T, group_size=group_size, bits=bits
  )
  layer.kv_proj_qw, layer.kv_proj_qs, layer.kv_proj_qb = mx.quantize(
      layer.kv_proj.T, group_size=group_size, bits=bits
  )

  layer.q_proj = None
  layer.kv_proj = None

  shared_kv = isinstance(
      layer.config.input_projection, sl.QueryAndSharedKeyValueProjection
  )

  def _project_q(self, x: sl.Sequence) -> sl.Sequence:
    b, t = x.shape[:2]
    proj_dtype = self.get_output_dtype(x.dtype)
    v = x.values.astype(self.q_proj_qs.dtype)
    q = _quantized_matmul_proj(
        v,
        self.q_proj_qw,
        self.q_proj_qs,
        self.q_proj_qb,
        self._quant_group_size,
        self._quant_bits,
    ).astype(proj_dtype)
    if self.config.use_bias and self.q_bias is not None:
      q = q + self.q_bias.astype(proj_dtype)
    q = q.reshape(b, t, self.config.num_heads, self.config.units_per_head)
    return sl.Sequence(q, x.mask)

  def _project_kv(
      self, source: sl.Sequence
  ) -> tuple[sl.Sequence, sl.Sequence]:
    b, t = source.shape[:2]
    proj_dtype = self.get_output_dtype(source.dtype)
    v = source.values.astype(self.kv_proj_qs.dtype)
    kv = _quantized_matmul_proj(
        v,
        self.kv_proj_qw,
        self.kv_proj_qs,
        self.kv_proj_qb,
        self._quant_group_size,
        self._quant_bits,
    ).astype(proj_dtype)
    if shared_kv:
      if self.config.use_bias and self.kv_bias is not None:
        kv = kv + self.kv_bias.astype(proj_dtype)
      k = kv.reshape(b, t, _num_kv_heads(self.config), self.config.units_per_head)
      val = k
    else:
      k, val = mx.split(kv, 2, axis=-1)
      if self.config.use_bias and self.kv_bias is not None:
        kb, vb = mx.split(self.kv_bias.astype(proj_dtype), 2, axis=-1)
        k = k + kb
        val = val + vb
      k = k.reshape(b, t, _num_kv_heads(self.config), self.config.units_per_head)
      val = val.reshape(b, t, _num_kv_heads(self.config), self.config.units_per_head)
    return sl.Sequence(k, source.mask), sl.Sequence(val, source.mask)

  layer._project_q = types.MethodType(_project_q, layer)
  layer._project_kv = types.MethodType(_project_kv, layer)
  return layer


def quantize_model(model: nn.Module, group_size: int, bits: int) -> None:
  """Quantizes a model to ``bits`` in place across leaf and SequenceLayers modules.

  Runs ``mlx.nn.quantize`` for leaf ``nn.Linear`` modules (such as
  ``sl.Dense.linear``), then walks the module tree and dispatches by
  ``isinstance`` to quantize ``sl.Embedding``, ``sl.EinsumDense``,
  ``sl.DotProductSelfAttention`` / ``sl.LocalDotProductSelfAttention``, and
  ``sl.StreamingDotProductAttention`` / ``sl.StreamingLocalDotProductAttention``.
  """
  nn.quantize(model, group_size=group_size, bits=bits)

  visited: set[int] = set()

  def _walk(m: nn.Module) -> None:
    if id(m) in visited:
      return
    visited.add(id(m))
    for _, child in m.children().items():
      if isinstance(child, nn.Module):
        _walk(child)
      elif isinstance(child, (list, tuple)):
        for item in child:
          if isinstance(item, nn.Module):
            _walk(item)

    if isinstance(m, sl.Embedding):
      quantize_embedding(m, group_size=group_size, bits=bits)
    elif isinstance(m, sl.EinsumDense):
      quantize_einsum_dense(m, group_size=group_size, bits=bits)
    elif isinstance(
        m, (sl.DotProductSelfAttention, sl.LocalDotProductSelfAttention)
    ):
      quantize_self_attention(m, group_size=group_size, bits=bits)
    elif isinstance(
        m,
        (sl.StreamingDotProductAttention, sl.StreamingLocalDotProductAttention),
    ):
      quantize_streaming_attention(m, group_size=group_size, bits=bits)

  _walk(model)

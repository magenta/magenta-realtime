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

"""Load JAX safetensors weights into the MLX MagentaRTSampler system."""

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import safetensors.flax as safetensors_flax
import flax.traverse_util as flaxtu

import sequence_layers.mlx as sl

from magenta_rt.mlx.quantize import quantize_model
from .spectrostream.load_weights import load_spectrostream_weights


def materialize_deferred(model, batch_size, input_spec, *, constants=None):
  """Run a dummy 1-frame step to materialize all deferred MLX layers."""
  x_values = mx.zeros(
      (batch_size, 1) + input_spec.shape, dtype=input_spec.dtype
  )
  x_mask = mx.ones((batch_size, 1), dtype=mx.bool_)
  x = sl.Sequence(x_values, x_mask)
  state = model.get_initial_state(
      batch_size, input_spec, training=False, constants=constants
  )
  model.step(x, state, training=False, constants=constants)
  mx.eval(model.parameters())


def _load_jax_params(path):
  """Load JAX checkpoint as a nested dict of numpy arrays."""
  flat_weights = safetensors_flax.load_file(path)
  nested_dict = {tuple(k.split('/')): v for k, v in flat_weights.items()}
  return flaxtu.unflatten_dict(nested_dict)


_loaded_param_count = [0]


def _to_mx(arr):
  """Convert numpy/jax array to mx.array."""
  result = mx.array(np.array(arr))
  _loaded_param_count[0] += result.size
  return result


def _collect_all_params(module):
  """Collect all parameters, including those in unregistered lists."""
  params = {}
  def _recurse(obj, path):
    if isinstance(obj, mx.array):
      params[path] = obj
    elif isinstance(obj, dict):
      for k, v in obj.items():
        _recurse(v, path + (k,))
    elif isinstance(obj, list):
      for i, v in enumerate(obj):
        _recurse(v, path + (str(i),))
    elif isinstance(obj, nn.Module):
      _recurse(obj.parameters(), path)
  _recurse(module, ())
  return params

def _check_unupdated_params(module, params_before):
  """Check if any parameters in the module were NOT updated (same id)."""
  params_after = _collect_all_params(module)
  unupdated = []
  for k in params_before:
    if k in params_after and id(params_before[k]) == id(params_after[k]):
      unupdated.append(k)
  return unupdated


def _load_attention_weights(mlx_attn, jax_attn_params, jax_output_params=None):
  """Load self-attention or cross-attention weights.

  JAX layout:
    attention/query_projection/kernel: [in, heads, uph]
    attention/key_projection/kernel: [in, heads, uph]
    attention/value_projection/kernel: [in, heads, uph]
    attention/per_dim_scale: [uph]

  MLX layout (inner DotProductSelfAttention or StreamingDotProductAttention):
    inner.q_proj: [heads*uph, in] (Dense weight is transposed)
    inner.k_proj: [heads*uph, in]
    inner.v_proj: [heads*uph, in]
    inner.per_dim_scale: [uph]
  """
  # Get the inner attention module (unwrap Deferred)
  inner = _get_inner(mlx_attn)

  if 'query_key_value_projection' in jax_attn_params:
    qkv_kernel = np.array(jax_attn_params['query_key_value_projection']['kernel'])
    # Shape: [in, 2|3, heads, uph]
    inner.qkv_proj = _to_mx(qkv_kernel.reshape(qkv_kernel.shape[0], -1))
    if 'bias' in jax_attn_params['query_key_value_projection']:
      inner.qkv_bias = _to_mx(
          np.array(jax_attn_params['query_key_value_projection']['bias']).reshape(-1)
      )
  else:
    q_kernel = np.array(jax_attn_params['query_projection']['kernel'])
    q_flat = q_kernel.reshape(q_kernel.shape[0], -1)
    if 'key_value_projection' in jax_attn_params:
      kv_kernel = np.array(jax_attn_params['key_value_projection']['kernel'])
      kv_flat = kv_kernel.reshape(kv_kernel.shape[0], -1)
      kv_bias_scopes = [jax_attn_params['key_value_projection']]
    elif 'shared_key_value_projection' in jax_attn_params:
      skv_kernel = np.array(jax_attn_params['shared_key_value_projection']['kernel'])
      kv_flat = skv_kernel.reshape(skv_kernel.shape[0], -1)
      kv_bias_scopes = [jax_attn_params['shared_key_value_projection']]
    else:
      k_kernel = np.array(jax_attn_params['key_projection']['kernel'])
      v_kernel = np.array(jax_attn_params['value_projection']['kernel'])
      kv_flat = np.concatenate(
          [k_kernel.reshape(k_kernel.shape[0], -1), v_kernel.reshape(v_kernel.shape[0], -1)],
          axis=-1,
      )
      kv_bias_scopes = [
          jax_attn_params['key_projection'],
          jax_attn_params['value_projection'],
      ]
    inner.q_proj = _to_mx(q_flat)
    inner.kv_proj = _to_mx(kv_flat)
    if 'bias' in jax_attn_params['query_projection']:
      inner.q_bias = _to_mx(
          np.array(jax_attn_params['query_projection']['bias']).reshape(-1)
      )
    if all('bias' in s for s in kv_bias_scopes):
      inner.kv_bias = _to_mx(
          np.concatenate([np.array(s['bias']).reshape(-1) for s in kv_bias_scopes], axis=-1)
      )

  # Per-dim scale
  if 'per_dim_scale' in jax_attn_params:
    assert inner.per_dim_scale is not None
    inner.per_dim_scale = _to_mx(jax_attn_params['per_dim_scale'])

  # Sink embeddings
  if 'sink_key_embeddings' in jax_attn_params:
    inner.sink_key_embeddings = _to_mx(jax_attn_params['sink_key_embeddings'])
  if 'sink_value_embeddings' in jax_attn_params:
    inner.sink_value_embeddings = _to_mx(jax_attn_params['sink_value_embeddings'])
  if 'sink_scalars' in jax_attn_params:
    inner.sink_scalars = _to_mx(jax_attn_params['sink_scalars'])


def _load_rms_norm(mlx_norm, jax_params):
  """Load RMSNormalization weights."""
  mlx_norm.scale = _to_mx(jax_params['scale'])


def _load_layer_norm(mlx_norm, jax_params):
  """Load LayerNormalization weights."""
  mlx_norm.scale = _to_mx(jax_params['scale'])
  if 'bias' in jax_params:
    mlx_norm.bias = _to_mx(jax_params['bias'])


def _load_dense(mlx_dense, jax_params):
  """Load Dense weights: kernel [in, out] -> weight [out, in]."""
  inner = mlx_dense
  if hasattr(inner, 'inner') and inner.inner is not None:
    inner = inner.inner
  kernel = np.array(jax_params['kernel'])
  inner.linear.weight = _to_mx(kernel.T)
  if 'bias' in jax_params:
    inner.linear.bias = _to_mx(jax_params['bias'])


def _get_inner(layer):
  """Unwrap Deferred wrapper to get the actual layer."""
  inner = layer
  if hasattr(inner, 'inner') and inner.inner is not None:
    inner = inner.inner
  return inner


def _load_lstm(mlx_lstm, jax_params):
  """Load LSTM weights."""
  inner = _get_inner(mlx_lstm)
  kernel = np.array(jax_params['kernel']['kernel'])
  recurrent_kernel = np.array(jax_params['recurrent_kernel']['kernel'])

  inner.Wx = _to_mx(kernel.T)
  inner.Wh = _to_mx(recurrent_kernel.T)
  if 'bias' in jax_params:
    inner.bias = _to_mx(jax_params['bias'])


def _load_attn_residual(mlx_residual, jax_params):
  """Load attention residual block.

  MLX body: [RMSNorm(pre), Attention(Deferred), EinsumDense(output), CheckpointName, RMSNorm(post), Dropout]
  JAX: attention/{q,k,v projections, per_dim_scale}, output_projection/{kernel}, pre_norm/{scale}, post_norm/{scale}
  """
  layers = mlx_residual.layers

  rms_count = 0
  for layer in layers:
    inner = _get_inner(layer)
    t = type(inner).__name__

    if 'Attention' in t:
      _load_attention_weights(layer, jax_params['attention'], None)
    elif 'EinsumDense' in t:
      inner.kernel = _to_mx(jax_params['output_projection']['kernel'])
      if 'bias' in jax_params['output_projection']:
        inner.bias = _to_mx(jax_params['output_projection']['bias'])
    elif 'RMS' in t:
      norm_key = 'pre_norm' if rms_count == 0 else 'post_norm'
      _load_rms_norm(layer, jax_params[norm_key])
      rms_count += 1
    elif t in ["CheckpointName", "Dropout"]:
      pass
    else:
      raise RuntimeError(f"layer: {t}")


def _load_ffn_residual(mlx_residual, jax_params):
  """Load FFN residual block.

  MLX body: [RMSNorm(pre), Dense(ffn_layer1), Dropout, Dense(ffn_layer2), CheckpointName, RMSNorm(post), Dropout]
  JAX: ffn_layer1/{kernel,bias}, ffn_layer2/{kernel,bias}, pre_norm/{scale}, post_norm/{scale}
  """
  layers = mlx_residual.layers

  rms_count = 0
  dense_count = 0
  for layer in layers:
    inner = _get_inner(layer)
    t = type(inner).__name__

    if 'Dense' in t and 'Norm' not in t and 'Einsum' not in t:
      dense_key = 'ffn_layer1' if dense_count == 0 else 'ffn_layer2'
      if dense_key in jax_params:
        _load_dense(layer, jax_params[dense_key])
      dense_count += 1
    elif 'RMS' in t:
      norm_key = 'pre_norm' if rms_count == 0 else 'post_norm'
      _load_rms_norm(layer, jax_params[norm_key])
      rms_count += 1
    elif t == "Dropout":
      pass
    else:
      pass


def _load_transformer_block(mlx_block, jax_block_params):
  """Load a single transformer block.

  MLX: Serial(Residual(self_attn), Residual(cross_attn), Residual(ffn))
  JAX: self_attention/..., cross_attention/..., ffn/...
  """
  residuals = [l for l in mlx_block.layers if type(l).__name__ == 'Residual']

  if len(residuals) == 3:
    # self-attention, cross-attention, ffn
    _load_attn_residual(residuals[0], jax_block_params['self_attention'])
    if 'cross_attention' in jax_block_params:
      _load_attn_residual(residuals[1], jax_block_params['cross_attention'])
    _load_ffn_residual(residuals[2], jax_block_params['ffn'])
  elif len(residuals) == 2:
    # self-attention, ffn (no cross-attention)
    _load_attn_residual(residuals[0], jax_block_params['self_attention'])
    _load_ffn_residual(residuals[1], jax_block_params['ffn'])
  else:
    raise ValueError(f'unexpected number of residuals: {len(residuals)}')


def _load_transformer(mlx_xformer, jax_xformer_params):
  """Load transformer weights block by block."""
  for i, mlx_block in enumerate(mlx_xformer.layers):
    jax_key = f'x_layers_{i}'
    if jax_key in jax_xformer_params:
      _load_transformer_block(mlx_block, jax_xformer_params[jax_key])
    else:
      raise ValueError(f'{jax_key} not found in JAX params')


def load_weights(
    mrt_sampler, checkpoint_path, num_input_channels, constants=None,
):
  """Load JAX safetensors checkpoint into MLX MagentaRTSampler.

  Args:
    mrt_sampler: MLX MagentaRTSampler instance.
    checkpoint_path: Path to the safetensors checkpoint.
    num_input_channels: Total encoder input width.
    constants: Constants dict for materializing deferred layers.
  """
  # 1. Materialize deferred layers
  print('Materializing deferred layers...')
  input_width = num_input_channels
  input_spec = sl.ShapeDType((input_width,), mx.int32)
  if constants is None:
    constants = {
      'classifier_free_guidance_scale_musiccoca': mx.array([1.0]),
      'classifier_free_guidance_scale_notes': mx.array([1.0]),
      'temperature': mx.array([1.0]),
      'top_k': mx.array([40]),
    }
  materialize_deferred(
      mrt_sampler, batch_size=1, input_spec=input_spec, constants=constants,
  )
  print('Materialized ✓')
  params_before_depth = _collect_all_params(mrt_sampler.depthformer)

  # 2. Load JAX params
  print(f'Loading checkpoint: {checkpoint_path}')
  all_params = _load_jax_params(checkpoint_path)
  jax_params = all_params['params']

  loaded_count = 0
  _loaded_param_count[0] = 0

  # 3. Load depthformer params
  jax_df = jax_params['depthformer']
  mlx_df = mrt_sampler.depthformer

  # 3a. Encoder
  print('Loading encoder...')
  jax_enc = jax_df['encoder']['body']
  mlx_enc_body = mlx_df.encoder.body  # Serial

  # In JAX, the branched Parallel lives at 'layers_1' (because a Logging
  # layer occupies 'layers_0'). The MLX encoder omits Logging, so the
  # Parallel / MultiChannelEmbedding is layers[0].
  if 'layers_1' in jax_enc:
    # ------------------------------------------------------------------
    # Branched encoder path.
    # JAX checkpoint structure:
    #   layers_1/branched_<name>/mulan_embedder/mulan_dequantizer/embedding
    #   layers_1/branched_<name>/mulan_embedder/depth_input_adapter/kernel
    #   layers_1/branched_<name>/regular_embedder/embedding
    # MLX encoder body structure:
    #   layers[0] = Parallel
    #     layers[0] = Serial (branched_mulan_embedder)
    #       layers[0] = Lambda (crop)
    #       layers[1] = Serial (mulan_embedder)
    #         layers[0] = Lambda (offset)
    #         layers[1] = Embedding (mulan_dequantizer)
    #         layers[2] = Lambda (sum)
    #         layers[3] = Dense (depth_input_adapter)
    #     layers[1] = Serial (branched_regular_embedder)
    #       layers[0] = Lambda (crop)
    #       layers[1] = MultiChannelEmbedding (regular_embedder)
    # ------------------------------------------------------------------
    print('  Detected branched encoder embedding.')
    jax_branched = jax_enc['layers_1']
    mlx_parallel = mlx_enc_body.layers[0]  # Parallel

    # --- Branch 0: MuLan embedder ---
    jax_mulan = jax_branched['branched_mulan_embedder']['mulan_embedder']
    # mlx_parallel.layers[0] is Serial(Lambda_crop, Serial(mulan_embedder))
    mlx_mulan_serial = mlx_parallel.layers[0].layers[1]  # inner Serial

    # mulan_dequantizer Embedding
    for layer in mlx_mulan_serial.layers:
      inner = _get_inner(layer)
      if type(inner).__name__ == 'Embedding':
        inner.embedding = _to_mx(
            jax_mulan['mulan_dequantizer']['embedding']
        )
        loaded_count += 1
        break

    # depth_input_adapter Dense
    for layer in mlx_mulan_serial.layers:
      inner = _get_inner(layer)
      if 'Dense' in type(inner).__name__:
        _load_dense(layer, jax_mulan['depth_input_adapter'])
        loaded_count += 1
        break

    # --- Branch 1: Regular embedder ---
    jax_regular = jax_branched['branched_regular_embedder']['regular_embedder']
    # mlx_parallel.layers[1] is Serial(Lambda_crop, MultiChannelEmbedding)
    mlx_regular_serial = mlx_parallel.layers[1]
    for layer in mlx_regular_serial.layers:
      if hasattr(layer, 'embedding'):
        layer.embedding = _to_mx(jax_regular['embedding'])
        loaded_count += 1
        break
    else:
      raise ValueError('Regular embedder Embedding not found in branch 1')

    print('  Branched encoder embeddings loaded.')
  elif 'encoder_embedding' in jax_enc:
    print('  Detected regular (non-branched) encoder embedding.')
    for layer in mlx_enc_body.layers:
      if type(layer).__name__ == 'MultiChannelEmbedding':
        layer.embedding = _to_mx(jax_enc['encoder_embedding']['embedding'])
        loaded_count += 1
        break
    else:
      raise ValueError('MultiChannelEmbedding not found in encoder body')
    print('  Regular encoder embedding loaded.')
  else:
    raise ValueError(
        'Could not find encoder embedding in checkpoint. '
        f'Available keys: {list(jax_enc.keys())}'
    )

  # encoder transformer
  if 'transformer' in jax_enc:
    print('  Loading encoder transformer...')
    for layer in mlx_enc_body.layers:
      if type(layer).__name__ == 'SLTransformer':
        _load_transformer(layer, jax_enc['transformer'])
        loaded_count += 1
        break
    else:
      raise ValueError("SLTransformer not found in encoder body")

  # encoder_ln (LayerNormalization)
  for layer in mlx_enc_body.layers:
    if isinstance(layer, sl.LayerNormalization):
      _load_layer_norm(layer, jax_enc['encoder_ln'])
      loaded_count += 1
      break
  else:
    raise ValueError("LayerNormalization not found")

  # 3b. Decoder
  print('Loading decoder...')
  jax_dec = jax_df['decoder']
  mlx_dec = mlx_df.decoder

  # Decoder embedding
  jax_emb = jax_dec['decoder_embedding']
  # The embedder is a Serial with Embedding + Scale
  embed_layer, scale_layer = mlx_dec.embedder.layers
  embed_layer.embedding = _to_mx(jax_emb["embedding"]["embedding"])
  loaded_count += 1

  # Temporal body: Serial with SLTransformer (and optional LSTM)
  print('Loading temporal body...')
  jax_temporal = jax_dec['temporal_body']
  if 'augment_inputs_with_lstm' in jax_temporal:
    print('  Found LSTM memory extension.')
    # 1. LSTM
    jax_parallel = jax_temporal['augment_inputs_with_lstm']
    jax_lstm = jax_parallel['lstm_memory']
    mlx_parallel = mlx_dec.temporal_body.layers[0]
    mlx_lstm = mlx_parallel.layers[1]
    _load_lstm(mlx_lstm, jax_lstm)

    # 2. Projection
    jax_dense_proj = jax_temporal['project_augmented_inputs']
    mlx_dense_proj = mlx_dec.temporal_body.layers[1]
    _load_dense(mlx_dense_proj, jax_dense_proj)

    # 3. Transformer
    mlx_temporal_xformer = mlx_dec.temporal_body.layers[2]
    _load_transformer(mlx_temporal_xformer, jax_temporal['transformer'])
  else:
    print('  Standard transformer body.')
    mlx_temporal_xformer = mlx_dec.temporal_body.layers[0]
    _load_transformer(mlx_temporal_xformer, jax_temporal['transformer'])
  loaded_count += 1

  # Depth body: Serial with [depth_input_adapter, transformer, final_ln, to_logits]
  print('Loading depth body...')
  jax_depth = jax_dec['depth_body']
  mlx_depth_body = mlx_dec.depth_body  # Serial

  # depth_input_adapter (Dense that projects temporal_dims -> depth_dims)
  if 'depth_input_adapter' in jax_depth:
    # Find Dense layers in order; the first one is the adapter.
    dense_layers = []
    for layer in mlx_depth_body.layers:
      inner = _get_inner(layer)
      if 'Dense' in type(inner).__name__:
        dense_layers.append(layer)
    if len(dense_layers) >= 2:
      # First Dense = depth_input_adapter, Last Dense = to_logits
      _load_dense(dense_layers[0], jax_depth['depth_input_adapter'])
      loaded_count += 1
      print('  Loaded depth_input_adapter weights.')

  # Transformer
  # Find the SLTransformer in depth_body.layers
  for layer in mlx_depth_body.layers:
    if type(layer).__name__ == 'SLTransformer':
      _load_transformer(layer, jax_depth['transformer'])
      loaded_count += 1
      break
  else:
    raise ValueError("SLTransformer not found")

  # Final LayerNorm
  for layer in mlx_depth_body.layers:
    if isinstance(layer, sl.LayerNormalization):
      _load_layer_norm(layer, jax_depth['final_ln'])
      loaded_count += 1
      break
  else:
    raise ValueError("LayerNormalization not found")

  # to_logits Dense — find the *last* Dense in depth_body
  dense_layers = []
  for layer in mlx_depth_body.layers:
    inner = _get_inner(layer)
    if 'Dense' in type(inner).__name__:
      dense_layers.append(layer)
  if dense_layers:
    _load_dense(dense_layers[-1], jax_depth['to_logits'])
    loaded_count += 1
  else:
    raise ValueError("Dense (to_logits) not found")

  depthformer_param_count = _loaded_param_count[0]
  unupdated_depth = _check_unupdated_params(mrt_sampler.depthformer, params_before_depth)
  if unupdated_depth:
    print(f"Warning: {len(unupdated_depth)} Depthformer parameters were NOT updated during loading.")
    if len(unupdated_depth) < 10:
      for k in unupdated_depth:
        print(f"  NOT UPDATED: {'.'.join(k)}")

  # 4. Load SpectroStream params (quantizer + decoder + encoder).
  # The actual loading lives in the self-contained spectrostream loader; we
  # hand it the already-loaded 'soundstream' params so it doesn't re-read the
  # (large) checkpoint.
  spectrostream_param_count = load_spectrostream_weights(
      mrt_sampler.spectrostream,
      checkpoint_path,
      soundstream_params=jax_params['soundstream'],  # NB: do not rename to spectrostream
  )
  loaded_count += 1

  # 5. Convert depthformer params to float16 to match hardware capabilities and quantization bins.
  print('Converting depthformer params to bfloat16...')
  convert_to_bf16(mrt_sampler.depthformer)

  total_param_count = depthformer_param_count + spectrostream_param_count
  print(f'Weight loading complete ({loaded_count} groups loaded)')
  print(f'  Depthformer params:  {depthformer_param_count:>15,}')
  print(f'  SpectroStream params:  {spectrostream_param_count:>15,}')
  print(f'  Total loaded params: {total_param_count:>15,}')
  mx.eval(mrt_sampler.parameters())
  return mrt_sampler


def convert_to_bf16(module):
  """Recursively convert all float32 parameters to bfloat16.

  Uses MLX's tree_map + update API to properly traverse all parameters,
  including those in private sub-modules (e.g. _rms_norm, _linear).
  """
  import mlx.utils

  def _cast(x):
    if isinstance(x, mx.array) and x.dtype == mx.float32:
      return x.astype(mx.bfloat16)
    return x

  # Convert parameters visible to this module
  params = dict(mlx.utils.tree_map(_cast, module.parameters()))
  module.update(params)

  # Recurse into child modules (including private ones like _rms_norm)
  for name, child in module.children().items():
    if isinstance(child, nn.Module):
      convert_to_bf16(child)
    elif isinstance(child, list):
      for item in child:
        if isinstance(item, nn.Module):
          convert_to_bf16(item)

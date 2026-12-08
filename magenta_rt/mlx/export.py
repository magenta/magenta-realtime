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

import os
import os.path
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

import sequence_layers.mlx as sl

from . import depthformer, model, system
from . import spectrostream
from .load_weights import (
    convert_to_bf16,
    load_weights,
    materialize_deferred,
    quantize_model,
)
from magenta_rt import paths
from magenta_rt.config import (
    DROPOUT_ALPHA_CONSTANT,
    DRUM_PIANOROLL,
    INPUT_SPECTROSTREAM,
    MUSICCOCA,
    PIANOROLL_WITH_ONSETS,
    ROLE,
    SILENT_SPECTROSTREAM_TOKENS,
)


def _flatten_state(state):
  """Flatten a nested pytree state into a list of mx.array.

  Handles tuples, lists, and mx.array leaves. Empty tuples contribute
  zero arrays.

  Args:
    state: Nested tuple/list of mx.array.

  Returns:
    (flat_arrays, structure) where structure encodes the nesting.
  """
  flat = []

  def _record(node):
    if isinstance(node, mx.array):
      flat.append(node)
      return 'array'
    elif isinstance(node, tuple):
      children = [_record(child) for child in node]
      return ('tuple', children)
    elif isinstance(node, list):
      children = [_record(child) for child in node]
      return ('list', children)
    elif isinstance(node, dict):
      # We shouldn't hit dicts, if we do we need to handle keys properly.
      raise TypeError(f'Unsupported state node type: {type(node)}')
    elif isinstance(node, sl.MaskedSequence):
      children = [_record(child) for child in [node.values, node.mask]]
      return ('MaskedSequence', children)
    elif isinstance(node, sl.Sequence):
      children = [_record(child) for child in [node.values, node.mask]]
      return ('Sequence', children)
    else:
      raise TypeError(f'Unsupported state node type: {type(node)}')

  structure = _record(state)
  return flat, structure


def _unflatten_state(flat, structure):
  """Reconstruct a nested state from a flat array list and structure.

  Args:
    flat: List of mx.array.
    structure: Structure descriptor from _flatten_state.

  Returns:
    Nested tuple/list matching the original structure.
  """
  idx = [0]

  def _rebuild(struct):
    if struct == 'array':
      result = flat[idx[0]]
      idx[0] += 1
      return result
    elif isinstance(struct, tuple) and struct[0] == 'tuple':
      return tuple(_rebuild(s) for s in struct[1])
    elif isinstance(struct, tuple) and struct[0] == 'list':
      return [_rebuild(s) for s in struct[1]]
    elif struct[0] == 'MaskedSequence':
       return sl.MaskedSequence(_rebuild(struct[1][0]), _rebuild(struct[1][1]))
    elif struct[0] == 'Sequence':
       return sl.Sequence(_rebuild(struct[1][0]), _rebuild(struct[1][1]))
    else:
      raise ValueError(f'Unknown structure node: {struct}')

  result = _rebuild(structure)
  if idx[0] != len(flat):
    raise ValueError(f'Not all arrays consumed: used {idx[0]} of {len(flat)}')
  return result


def make_arrays_contiguous(module):
  """Replace every array held by ``module`` with a row-contiguous copy.

  ``mx.export_function`` serializes captured constants as raw buffers without
  their strides, so a non-contiguous weight is scrambled on import. Since mlx
  0.32, ``mx.array(<non-C-contiguous numpy array>)`` keeps the numpy strides,
  which our weight loaders produce via transposes. Call this before exporting.

  Unlike ``Module.parameters()``, this also covers underscore-prefixed arrays,
  which are still captured by the exported graph.
  """
  def all_arrays(unused_module, unused_key, value):
    return isinstance(value, (dict, list, mx.array))

  module.apply(mx.contiguous, filter_fn=all_arrays)
  mx.eval(module.filter_and_map(all_arrays))


def _discretize_cfg_token(value, step, max_bin, offset, min_value=-1.0):
  """MLX-op version of ``system.discretize_cfg`` plus the reserved-token offset.

  Bins a float CFG scale to a conditioning token index, then shifts it by
  ``offset`` (the conditioning vocab's reserved-token count). This
  is the MLX-op equivalent of ``magenta_rt.mlx.system.discretize_cfg`` (and of
  the binning that used to live in ``core/src/mlx_engine.cpp``, now removed so
  the C++ runtime passes raw float scales instead). The two agree except at
  exact bin boundaries, where this function's float32 math can round one bin
  differently than the float64 Python version. Operates on a traced
  ``mx.array`` scalar of shape ``[1]`` and returns an int32 token of shape
  ``[1]``.

  Args:
    value: CFG scale; clamped to [min_value, min_value + step * max_bin].
    step: Quantization step (0.2 for musiccoca/notes, 1.0 for drums).
    max_bin: Largest valid token index (40 for musiccoca/notes, 8 for drums).
    offset: Reserved-token offset added to the binned index.
    min_value: CFG scale of token 0 (TokensConfig.cfg_min).

  Returns:
    int32 ``mx.array`` of shape ``[1]`` holding ``bin + offset``.
  """
  max_value = min_value + step * max_bin
  clamped = mx.clip(value, min_value, max_value)
  bin_index = mx.round((clamped - min_value) / step)
  bin_index = mx.clip(bin_index, 0.0, float(max_bin))
  return bin_index.astype(mx.int32) + offset


def main(
    restore: bool = True,
    model_name: str = paths.DEFAULT_MODEL_NAME,
    # speed/performance:
    bits: int | None = None,  # 0/None/32 means no bit quantization
    quantize_group_size: int | None = None,
    num_codebooks: int | None = None,  # 0/None means no reduction in codebooks
    # control
    temperature: float = 1.3,
    top_k: int = 40,
    cfg_musiccoca: float = 3.0,
    cfg_notes: float = 0.1,
    cfg_drums: float = 1.0,
    cfg_audio: float = 1.0,
    cfg_role: float = 2.0,
    num_cfgs: int = 2,  # 0 = disabled, 1 = musiccoca only, 2 = all (musiccoca+notes/audio)
    # utils
    output_name: str | None = None,
    output_dir: str = paths.models_dir(),
    checkpoint: str | None = None,
    output_tokens: bool = False,
    dad_alpha: bool = False,
    logit_guidance: bool = False,
):
    """Export the MLX model to a format suitable for the MLX runtime."""
    if not output_name:
        raise ValueError("output_name must be specified")
    exp_cls = model.get_model_class(model_name)
    exp = exp_cls()


    # Validate model type vs flags
    use_a2a = any(cfg.key == INPUT_SPECTROSTREAM.key for cfg in exp.input_configs)

    # Resolve guidance modalities
    if use_a2a:
        cfg_keys = ['musiccoca', 'audio']
    else:
        cfg_keys = ['musiccoca', 'notes']

    if num_cfgs > len(cfg_keys):
        raise ValueError(
            f"Requested num_cfgs={num_cfgs} exceeds maximum supported by this configuration ({len(cfg_keys)}). "
            f"Supported keys: {cfg_keys}. "
        )

    cfg_keys = cfg_keys[:num_cfgs]

    # Collect CFG token configs up front so we can validate logit_guidance early.
    # todo: This assumes that the input config has the CFG token configs AND
    # the cfg_scale_keys in the exact same order as the inputs to be scaled.
    cfg_token_configs = []
    for config in exp.input_configs:
        if not config.cfg_scale_keys:
            continue
        for key in config.cfg_scale_keys:
            cfg_token_configs.append(config)

    if logit_guidance:
        if len(cfg_keys) > 0:
            raise ValueError(
                "--logit-guidance requires --num-cfgs=0 (CFG-conditioned model)."
            )
        if len(cfg_token_configs) == 0:
            raise ValueError(
                "--logit-guidance requires a CFG-conditioned model with CFG scale tokens."
            )

    musiccoca_tokens_cfg = exp.input_configs[0]
    num_musiccoca_tokens = musiccoca_tokens_cfg.rvq_truncation_level
    print(f"Using model: {model_name} ({exp_cls.__name__})")

    # Build depthformer_config kwargs — only override what was explicitly set,
    # so the model class's own architecture spec (encoder_size, etc.) is used
    # by default.
    df_kwargs = dict(num_active_codebooks=num_codebooks)

    depthformer_config = exp.depthformer_config(**df_kwargs)

    rvq_truncation = exp.spectrostream.rvq_truncation_level
    spectrostream_config = (
        spectrostream.stft_spectrostream_40ms_generic_48khz_stereo_config(
            rvq_truncation_level=rvq_truncation,
            use_unique_codes=False,
        )
    )

    mrt_config = system.MagentaRTSampler.Config(
        depthformer=depthformer_config,
        spectrostream=spectrostream_config,
        int16_outputs=False,
    )
    mrt_sampler = mrt_config.make()

    NUM_RESERVED_TOKENS = system.NUM_RESERVED_TOKENS + 1  # + 1 for dropout token

    # Load weights from checkpoint
    if restore:
        print("Restoring weights.")
        if checkpoint is None:
            if model_name not in system._CHECKPOINT_REGISTRY:
                raise ValueError(
                    f"No default checkpoint for model '{model_name}'. "
                    f"Available: {list(system._CHECKPOINT_REGISTRY.keys())}. "
                    f"Pass --checkpoint explicitly."
                )
            checkpoint = system._CHECKPOINT_REGISTRY[model_name]
        checkpoint_path = paths.resolve_checkpoint(checkpoint)
        print(f"Loading checkpoint: {checkpoint_path}")
        load_weights(mrt_sampler, checkpoint_path, num_input_channels=exp.input_num_channels)
    else:
        print("Materializing deferred layers (random initialization)...")
        input_spec = sl.ChannelSpec(shape=(exp.input_num_channels,), dtype=mx.int32)
        dummy_constants = {
            'classifier_free_guidance_scale_musiccoca': mx.array([1.0]),
            'classifier_free_guidance_scale_notes': mx.array([1.0]),
            'temperature': mx.array([1.0]),
            'top_k': mx.array([40]),
        }
        materialize_deferred(mrt_sampler, batch_size=1, input_spec=input_spec, constants=dummy_constants)
        convert_to_bf16(mrt_sampler.depthformer)

    if bits and bits < 32:
        # Quantize weights to int4/int8 for reduced memory bandwidth
        if quantize_group_size is None:
           quantize_group_size = 32 if bits == 4 else 64
        print(f"Quantizing model weights to {bits}-bit (default nn.quantize).")
        quantize_model(mrt_sampler, group_size=quantize_group_size, bits=bits)

    make_arrays_contiguous(mrt_sampler)

    if num_codebooks:
        print(f"Active codebooks: {num_codebooks} / {mrt_sampler.depthformer.decoder.config.num_codebooks}")

    input_spec = sl.ChannelSpec(shape=(exp.input_num_channels,), dtype=mx.int32)

    def init_state(step_batch_size, constants):
        if step_batch_size == 1:
            return mrt_sampler.get_initial_state(1, input_spec, constants=constants, training=False)
        spec = input_spec
        states = []
        for i, l in enumerate(mrt_sampler.layers):
            layer_bs = step_batch_size if i == 0 else 1
            states.append(l.get_initial_state(layer_bs, spec, training=False, constants=constants))
            spec = l.get_output_spec(spec, constants=constants)
        return tuple(states)

    # --- Set up conditioning inputs ---
    musiccoca = [679, 132, 480, 389, 160, 1010, 254, 533, 156, 85, 874, 981] # disco funk (no norm)
    musiccoca = musiccoca[:num_musiccoca_tokens]

    silent_input_tokens = list(SILENT_SPECTROSTREAM_TOKENS[:8]) # Input RVQ=8

    # Build positive conditioning sequence
    cond_list = []
    for cfg in exp.input_configs:
        if cfg.cfg_scale_keys:
            continue # Skip CFG tokens in the exported function's input block
        if cfg.key == MUSICCOCA.key:
            tokens = list(musiccoca)
        elif cfg.key == INPUT_SPECTROSTREAM.key and use_a2a:
            tokens = list(silent_input_tokens)
        else:
            tokens = [-1] * cfg.rvq_truncation_level
        cond_list.extend(tokens)
    cond_tokens = np.array(cond_list, dtype=np.int32) + NUM_RESERVED_TOKENS
    cond_values_b1 = mx.array(cond_tokens.reshape(1, 1, -1), dtype=mx.int32)
    cond_values_b2 = mx.concatenate([cond_values_b1, cond_values_b1], axis=0)

    # Build negative sequences
    def make_negative(mask_key):
        neg_list = []
        for cfg in exp.input_configs:
            if cfg.cfg_scale_keys:
                continue
            if cfg.key == MUSICCOCA.key and mask_key == 'musiccoca':
                tokens = [-1] * cfg.rvq_truncation_level
            elif cfg.key == PIANOROLL_WITH_ONSETS.key and mask_key == 'notes':
                tokens = [-1] * cfg.rvq_truncation_level
            elif cfg.key == INPUT_SPECTROSTREAM.key and mask_key == 'audio':
                tokens = [-1] * cfg.rvq_truncation_level
            # Otherwise use positive tokens
            elif cfg.key == MUSICCOCA.key:
                tokens = list(musiccoca)
            elif cfg.key == INPUT_SPECTROSTREAM.key:
                tokens = list(silent_input_tokens)
            else:
                tokens = [-1] * cfg.rvq_truncation_level
            neg_list.extend(tokens)
        neg_tokens = np.array(neg_list, dtype=np.int32) + NUM_RESERVED_TOKENS
        return sl.Sequence(
            mx.array(neg_tokens.reshape(1, 1, -1), dtype=mx.int32),
            mx.array([[True]], dtype=mx.bool_),
        )

    negatives = {key: make_negative(key) for key in cfg_keys}

    t_val = mx.array([temperature])
    k_val = mx.array([top_k], dtype=mx.int32)
    cfg_scale_by_key_b1 = {
        MUSICCOCA.key: mx.array([cfg_musiccoca], dtype=mx.float32),
        PIANOROLL_WITH_ONSETS.key: mx.array([cfg_notes], dtype=mx.float32),
        DRUM_PIANOROLL.key: mx.array([cfg_drums], dtype=mx.float32),
        INPUT_SPECTROSTREAM.key: mx.array([cfg_audio], dtype=mx.float32),
        ROLE.key: mx.array([cfg_role], dtype=mx.float32),
    }
    cfg_scale_by_key_b2 = {
        k: mx.concatenate([v, v], axis=0)
        for k, v in cfg_scale_by_key_b1.items()
    }

    coarse_style_val = mx.array([0.0], dtype=mx.float32)
    fine_style_val = mx.array([0.0], dtype=mx.float32)
    cutoff_val = mx.array([3.0], dtype=mx.float32)

    # Resolve dropout alpha for tracing
    default_alpha = getattr(exp, 'temporal_dropout_alpha', 0.1)
    if default_alpha is None:
        default_alpha = 0.1
    alpha_val = mx.array([default_alpha])

    def _build_step_args(step_batch_size, forced_tokens_val, step_flat_state):
        """Build the argument list for a streaming_step call."""
        use_guidance = step_batch_size == 2
        cond_val = cond_values_b2 if use_guidance else cond_values_b1
        scales_map = cfg_scale_by_key_b2 if use_guidance else cfg_scale_by_key_b1
        step_args = [cond_val, t_val, k_val]
        if dad_alpha:
            step_args.append(alpha_val)
        if needs_scales:
            for cfg in exp.input_configs:
                if cfg.key in scales_map:
                    step_args.append(scales_map[cfg.key])
        for key in cfg_keys:
            step_args.append(negatives[key].values)
        if use_guidance:
            step_args.extend([coarse_style_val, fine_style_val, cutoff_val])
        step_args.append(forced_tokens_val)
        step_args.extend(step_flat_state)
        return step_args

    constants = {
        "temperature": t_val,
        "top_k": k_val,
        DROPOUT_ALPHA_CONSTANT: alpha_val,
    }
    for key in cfg_keys:
        scale_val = (
            cfg_scale_by_key_b1[MUSICCOCA.key] if key == 'musiccoca' else
            cfg_scale_by_key_b1[PIANOROLL_WITH_ONSETS.key] if key == 'notes' else
            cfg_scale_by_key_b1[INPUT_SPECTROSTREAM.key]
        )
        constants[f"classifier_free_guidance_scale_{key}"] = scale_val
        constants[f"classifier_free_guidance_negative_{key}"] = negatives[key]

    if logit_guidance:
        print(
            "Using unified batch=1 + batch=2 logit-guidance mode "
            "(exports both batch_size=1 and CFG-style batch_size=2 with shared weights)"
        )
    else:
        print(f"Using {len(cfg_keys)} CFGs ({', '.join(cfg_keys)}) → batch multiplier = {len(cfg_keys)+1}x")

    needs_scales = len(cfg_keys) > 0 or len(cfg_token_configs) > 0
    num_appended_scales = sum(1 for cfg in exp.input_configs if not cfg.cfg_scale_keys) if needs_scales else 0

    state_b1 = init_state(1, constants)
    flat_state_b1, structure = _flatten_state(state_b1)
    if logit_guidance:
        state_b2 = init_state(2, constants)
        flat_state_b2, structure_b2 = _flatten_state(state_b2)
        if structure_b2 != structure:
            raise RuntimeError("batch=1 and batch=2 state structures do not match.")

    # todo: this mx.compile decorator isn't helping performance for some reason.
    # @partial(mx.compile, inputs=(mx.random.state, structure), outputs=mx.random.state)
    def _streaming_step_impl(x_values, temperature_arg, top_k_arg, dropout_alpha_arg, flat_args):
        # Discretize the float CFG scales and append them to the conditioning
        # token slots (musiccoca, notes, drums) if required by the model. This replaces the
        # discretize_cfg() logic that previously lived in
        # core/src/mlx_engine.cpp: the C++ runtime now passes raw float scales
        # and the exported function bins them. The same tokens are written into
        # the positive block and both CFG negative blocks, matching the old C++
        # behavior where each negative was a copy of the positive conditioning
        # with one modality masked.
        step_batch_size = x_values.shape[0]
        use_guidance = logit_guidance and step_batch_size == 2
        num_scales = num_appended_scales
        num_negs = len(cfg_keys)
        num_guidance = 3 if use_guidance else 0

        scales_args = list(flat_args[:num_scales])
        negs_args = list(flat_args[num_scales:num_scales + num_negs])
        guidance_args = list(flat_args[num_scales + num_negs:num_scales + num_negs + num_guidance])
        forced_tokens = flat_args[num_scales + num_negs + num_guidance]
        state_flat = flat_args[num_scales + num_negs + num_guidance + 1:]

        if len(cfg_token_configs) > 0:
            cfg_tokens = mx.stack([
                _discretize_cfg_token(scales_args[i], cfg.step, cfg.codebook_size-1, cfg.token_offset, cfg.cfg_min)
                for i, cfg in enumerate(cfg_token_configs)
            ], axis=-1).reshape(step_batch_size, 1, len(cfg_token_configs))
            x_values = mx.concatenate([x_values, cfg_tokens], axis=-1)
            negs_args = [
                mx.concatenate([neg, cfg_tokens], axis=-1) for neg in negs_args
            ]

        state = _unflatten_state(list(state_flat), structure)
        x = sl.Sequence(x_values, mx.ones((step_batch_size, 1), dtype=mx.bool_))

        dynamic_constants = {
            "temperature": temperature_arg,
            "top_k": top_k_arg,
        }
        if dropout_alpha_arg is not None:
            dynamic_constants[DROPOUT_ALPHA_CONSTANT] = dropout_alpha_arg
        dynamic_constants["forced_output"] = (
            mx.concatenate([forced_tokens, forced_tokens], axis=0)
            if use_guidance
            else forced_tokens
        )
        if use_guidance:
            dynamic_constants[depthformer.LOGIT_GUIDANCE_COARSE_STYLE_CONSTANT] = guidance_args[0]
            dynamic_constants[depthformer.LOGIT_GUIDANCE_FINE_STYLE_CONSTANT] = guidance_args[1]
            dynamic_constants[depthformer.LOGIT_GUIDANCE_CUTOFF_CONSTANT] = guidance_args[2]

        for i, key in enumerate(cfg_keys):
            dynamic_constants[f"classifier_free_guidance_scale_{key}"] = scales_args[i]
            dynamic_constants[f"classifier_free_guidance_negative_{key}"] = sl.Sequence(negs_args[i], mx.array([[True]], dtype=mx.bool_))

        if output_tokens or use_guidance:
            # Step through layers manually to capture intermediate tokens and/or
            # slice the committed batch=2 CFG-style output back to batch=1
            # before SpectroStream decoding.
            new_state = []
            layer_outputs = []
            x_in = x
            for i, (l, s) in enumerate(zip(mrt_sampler.layers, state)):
                x_out, s_out = l.step(x_in, s, training=False, constants=dynamic_constants)
                new_state.append(s_out)
                if use_guidance and i == 0:
                    x_out = x_out[0:1]
                layer_outputs.append(x_out)
                x_in = x_out # feed to next layer

            y = x_in # Final output (audio)

            new_flat, _ = _flatten_state(tuple(new_state))
        else:
            y, new_state, _ = mrt_sampler.step_with_emits(x=x, state=state, constants=dynamic_constants, training=False)
            new_flat, _ = _flatten_state(new_state)

        y = mx.swapaxes(y.values, -2, -1)  # [B, T, C] -> [B, C, T]
        y = mx.reshape(mx.flatten(y), (1, 2, -1)) # Force physically contiguous memory allocation

        if output_tokens:
            # Intermediate output (tokens) is output of layer 1 (convert_from_unique_codes)
            tokens = layer_outputs[1].values
            tokens = mx.reshape(tokens, (-1,)) # Flatten tokens
            return (y, tokens, *new_flat)
        else:
            return (y, *new_flat)

    # Adapt signature if using DAD Alpha
    if dad_alpha:
        def streaming_step(x_values, temperature_arg, top_k_arg, dropout_alpha_arg, *flat_args):
            return _streaming_step_impl(x_values, temperature_arg, top_k_arg, dropout_alpha_arg, flat_args)
    else:
        def streaming_step(x_values, temperature_arg, top_k_arg, *flat_args):
            return _streaming_step_impl(x_values, temperature_arg, top_k_arg, None, flat_args)

    # "No forcing" is signaled by filling all codebooks with the sentinel
    # value (-1 = use sampled output).  Shape is always (1, num_codebooks).
    empty_forced_tokens = mx.full((1, rvq_truncation), -1, dtype=mx.int32)

    def _warmup(step_batch_size, step_flat_state):
        for _ in range(5):
            warmup_args = _build_step_args(step_batch_size, empty_forced_tokens, step_flat_state)
            if output_tokens:
                y_values, tokens_values, *step_flat_state = streaming_step(*warmup_args)
                mx.eval(y_values, tokens_values, *step_flat_state) # Force evaluation
            else:
                y_values, *step_flat_state = streaming_step(*warmup_args)
                mx.eval(y_values, *step_flat_state) # Force evaluation
        return step_flat_state

    print("warming up batch=1 for export...")
    flat_state_b1 = _warmup(1, flat_state_b1)
    if logit_guidance:
        print("warming up batch=2 (CFG-style logit guidance) for export...")
        flat_state_b2 = _warmup(2, flat_state_b2)
    print("warmed up.")

    export_dir = Path(output_dir).resolve()
    export_dir = export_dir / output_name
    os.makedirs(export_dir, exist_ok=True)
    mlxfn_path = str(export_dir / f"{output_name}.mlxfn")
    state_path = str(export_dir / f"{output_name}_state.safetensors")

    print('Exporting transformer...')

    # todo: using shapeless=True could have performance cost, but
    # it would allow us to do parallel prefill over inputs with a dynamic time axis.
    # Forced tokens shape is always (1, num_codebooks) — only one trace needed per
    # batch mode. When logit_guidance=True, both batch=1 and batch=2 traces are
    # exported into the same .mlxfn, deduplicating all model weights on disk.
    with mx.exporter(mlxfn_path, streaming_step, shapeless=False) as exporter:
        exporter(*_build_step_args(1, empty_forced_tokens, flat_state_b1))
        if logit_guidance:
            exporter(*_build_step_args(2, empty_forced_tokens, flat_state_b2))

    print(f'Exported transformer to {mlxfn_path}')

    # Re-initialize to a clean initial state before saving.
    # We must cast each array to match the dtype the mlxfn was traced with
    # (from flat_state after warm-up), since the warm-up loop can promote
    # dtypes (e.g. int32 -> int64).
    # TODO: need to find out why stream_step promotes dtypes
    traced_dtypes_b1 = [arr.dtype for arr in flat_state_b1]
    fresh_b1, _ = _flatten_state(init_state(1, constants))
    clean_b1 = [arr.astype(dt) for arr, dt in zip(fresh_b1, traced_dtypes_b1)]
    mx.eval(*clean_b1) if clean_b1 else None

    guidance_batch_indices = []
    if logit_guidance:
        traced_dtypes_b2 = [arr.dtype for arr in flat_state_b2]
        if traced_dtypes_b2 != traced_dtypes_b1:
            raise RuntimeError(
                "batch=1 and batch=2 traced state dtypes diverged; cannot share "
                "base state_safetensors."
            )
        fresh_b2, _ = _flatten_state(init_state(2, constants))
        clean_b2 = [arr.astype(dt) for arr, dt in zip(fresh_b2, traced_dtypes_b2)]
        mx.eval(*clean_b2) if clean_b2 else None
        for i, (a1, a2) in enumerate(zip(clean_b1, clean_b2)):
            if a1.shape != a2.shape:
                if not (
                    len(a1.shape) >= 1
                    and a1.shape[0] == 1
                    and a2.shape == (2,) + a1.shape[1:]
                ):
                    raise RuntimeError(
                        f"Unexpected batch=1 vs batch=2 state shape mismatch at "
                        f"state_{i}: {a1.shape} vs {a2.shape}"
                    )
                guidance_batch_indices.append(i)

    # Always save the batch=1 initial state under state_0..state_N so the
    # exported directory stays 100% backward-compatible with batch=1-only
    # loaders. Guidance-capable loaders expand `guidance_batch_indices` along
    # axis 0 (concat({s, s}, 0)) to construct the batch=2 state.
    state_dict = {f'state_{i}': arr for i, arr in enumerate(clean_b1)}
    metadata = {
        "signature_num_float_scales": str(num_appended_scales),
        "signature_cond_size": str(cond_values_b1.shape[-1]),
        "signature_num_negative_inputs": str(len(cfg_keys)),
        "signature_has_dad_alpha": "true" if dad_alpha else "false",
        "output_tokens": "true" if output_tokens else "false"
    }
    if logit_guidance:
        metadata["signature_logit_guidance"] = "true"
        metadata["signature_logit_guidance_version"] = "1"
        metadata["signature_supports_batch1"] = "true"
        metadata["signature_logit_guidance_batch_state_indices"] = ",".join(
            str(i) for i in guidance_batch_indices
        )
    mx.save_safetensors(state_path, state_dict, metadata=metadata)
    print(f'Exported {len(clean_b1)} state arrays to {state_path} with metadata: {metadata}')




if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser("export_model")

    parser.add_argument("--model", default=paths.DEFAULT_MODEL_NAME, type=str,
                        help=f"Model variant name (default: {paths.DEFAULT_MODEL_NAME}).")

    parser.add_argument("--bits", default=None, type=int, choices=[2, 3, 4, 5, 6, 8])
    parser.add_argument("--quantize-group-size", default=None, type=int,
        help="Only matters if `--bits` is set.")

    parser.add_argument("--num-codebooks", default=None, type=int)

    parser.add_argument("--temperature", default=1.3, type=float)
    parser.add_argument("--top-k", default=40, type=int)
    parser.add_argument("--cfg-musiccoca", default=3.0, type=float)
    parser.add_argument("--cfg-notes", default=1.0, type=float)
    parser.add_argument("--cfg-drums", default=1.0, type=float)
    parser.add_argument("--cfg-audio", default=1.0, type=float)
    parser.add_argument("--cfg-role", default=2.0, type=float)
    parser.add_argument("--num-cfgs", default=2, type=int, choices=[0, 1, 2],
                        help="Number of CFGs to use: 0=disabled (1x batch), 1=musiccoca only (2x batch), 2=all (3x batch)")
    parser.add_argument("--output-tokens", action="store_true", default=False,
                        help="Include intermediate token output in the exported function.")
    parser.add_argument("--dad-alpha", action="store_true", default=False,
                        help="Export dropout alpha as an inference-time control.")
    parser.add_argument("--logit-guidance", action="store_true", default=False,
                        help="Export unified batch=1 + batch=2 CFG-style logit-guidance model (shared weights) with Coarse/Fine Style and Cutoff controls.")

    parser.add_argument(
        '--skip-restore',
        action='store_false',
        dest='restore',
        default=True,
        help='Disable restoring (default: True). Useful if benchmarking a model spec.'
    )
    parser.add_argument(
        '--output-name',
        default=None,
        type=str,
        help='Name of the exported model (default: None)'
    )
    parser.add_argument(
        '--checkpoint',
        default=None,
        type=str,
        help='Checkpoint filename (default: derived from --model)'
    )
    args = parser.parse_args()

    main(
        restore=args.restore,
        model_name=args.model,
        bits=args.bits,
        quantize_group_size=args.quantize_group_size,
        num_codebooks=args.num_codebooks,
        temperature=args.temperature,
        top_k=args.top_k,
        cfg_musiccoca=args.cfg_musiccoca,
        cfg_notes=args.cfg_notes,
        cfg_drums=args.cfg_drums,
        cfg_audio=args.cfg_audio,
        cfg_role=args.cfg_role,
        num_cfgs=args.num_cfgs,
        output_name=args.output_name,
        checkpoint=args.checkpoint,
        output_tokens=args.output_tokens,
        dad_alpha=args.dad_alpha,
        logit_guidance=args.logit_guidance,
    )

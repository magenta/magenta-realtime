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

"""Generate JAX fp32 reference data for MLX bit-level parity tests.

Runs the JAX depthformer model with compute_dtype=float32, captures
intermediate values (temporal_inputs, temporal_outputs, depth_logits,
depth_samples for all 16 RVQ iterations), and saves them as .npy files
in tests/testdata/<model>/.

The MLX test (test_bitlevel_parity.py) uses these golden references to
verify that the MLX implementation produces matching results. For the
depth decoder, the test uses "teacher forcing" — feeding JAX's sampled
tokens back as input at each RVQ step — so that logits can be compared
deterministically across all 16 iterations.

Usage:
  python scripts/generate_test_reference_a2a.py

Prerequisites:
  - JAX and sequence-layers (JAX backend) must be installed
  - The checkpoint file must exist at the expected path
"""

import click
import jax
from jax import numpy as jnp, random
import safetensors.flax as safetensors_flax
import flax.traverse_util as flaxtu
import numpy as np
import sequence_layers.jax as sl

from pathlib import Path
from magenta_rt.jax import depthformer, model, system, spectrostream
from magenta_rt import paths

REPO_ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# Constants — must match test_bitlevel_parity_a2a.py
# ---------------------------------------------------------------------------
# Fixed reference input frame, token offsets already applied (MuLan/audio/role
# +7, CFG tokens +6): "disco funk" MuLan with the last 6 levels masked, silent
# audio, masked role. The last three (CFG) tokens are recomputed from the
# model's own CFG token configs at the scales below.
_REFERENCE_FRAME = [
    667, 704, 810, 537, 429, 709, 6, 6, 6, 6, 6, 6,
    688, 893, 411, 464, 998, 126, 1030, 42,
    6,
    16, 17, 16,
]
_REFERENCE_CFG_SCALES = (2.0, 0.1, 2.0)  # musiccoca / audio / role


def _reference_frame(exp):
    """Reference frame with CFG tokens binned from exp's own CFG configs."""
    cfg_configs = [c for c in exp.input_configs if c.cfg_scale_keys]
    cfg_tokens = [
        system.discretize_cfg(s, c.step, c.codebook_size - 1, c.cfg_min) + c.token_offset
        for s, c in zip(_REFERENCE_CFG_SCALES, cfg_configs)
    ]
    frame = _REFERENCE_FRAME[:-3] + cfg_tokens
    if len(frame) != exp.input_num_channels:
        raise ValueError(
            f'Reference frame has {len(frame)} channels, model expects'
            f' {exp.input_num_channels}.'
        )
    return frame


@click.command()
@click.option("--model", "model_name", type=str, default="mrt3_base", help="Model registry name.")
@click.option("--checkpoint", type=str, default=None, help="Checkpoint file (default: the model's checkpoint registry entry).")
def main(model_name, checkpoint):
    print("GPUs Available:", jax.devices())

    # Float32 compute for parity testing.
    exp = model.get_model_class(model_name)()
    if checkpoint is None:
        checkpoint = system._CHECKPOINT_REGISTRY[model_name]
    exp.compute_dtype = jnp.float32
    depthformer_config = exp.depthformer_config()
    rvq_truncation = exp.spectrostream.rvq_truncation_level
    spectrostream_config = (
        spectrostream.stft_spectrostream_40ms_generic_48khz_stereo_config(
            rvq_truncation_level=rvq_truncation, use_unique_codes=False,
        )
    )
    mrt_sampler = system.MagentaRTSampler.Config(
        depthformer=depthformer_config, spectrostream=spectrostream_config,
    ).make()

    # Load weights.
    checkpoint_path = paths.resolve_checkpoint(checkpoint)
    flat_weights = safetensors_flax.load_file(str(checkpoint_path))
    nested_dict = {tuple(k.split('/')): v for k, v in flat_weights.items()}
    all_params = flaxtu.unflatten_dict(nested_dict)
    print(f"Loaded params from {checkpoint_path.name}")

    rngs = {"params": random.PRNGKey(42), "random": random.PRNGKey(0)}
    input_channel_spec = jax.ShapeDtypeStruct([exp.input_num_channels], jnp.int32)

    # Conditioning inputs.
    cond_tokens = np.array(_reference_frame(exp))
    block = sl.Sequence.from_values(
        cond_tokens.reshape(1, 1, -1).astype(np.int32)
    )
    constants = {
        "temperature": jnp.array([1.3]),
        "top_k": jnp.array([40]),
    }

    def _init_state(params, constants):
        return mrt_sampler.apply(
            params, 1, input_channel_spec,
            constants=constants, training=False, rngs=rngs,
            method=mrt_sampler.get_initial_state,
        )

    def _streaming_step(params, x, constants, state):
        return mrt_sampler.apply(
            params, x=x, state=state,
            constants=constants, training=False, rngs=rngs,
            method=mrt_sampler.step_with_emits,
            capture_intermediates=True,
        )

    # Run streaming steps.
    # Step 1 uses forced_output to test forced token handling parity.
    # Steps 2-3 run normally (step 2 exercises the effect of forced tokens
    # on the next step's previous_frame via the temporal body).
    num_steps = 3
    state = _init_state(all_params, constants)
    outdir = REPO_ROOT / 'tests' / 'testdata' / model_name
    outdir.mkdir(parents=True, exist_ok=True)

    # Construct forced tokens for step 1: force all codebooks to the first
    # valid token of each codebook. Shape: (batch=1, num_codebooks).
    num_codebooks = depthformer_config.decoder.num_codebooks
    num_reserved = depthformer_config.decoder.num_reserved_tokens
    codebook_size = depthformer_config.decoder.codebook_size
    forced_tokens = jnp.array([[
        num_reserved + rvq_idx * codebook_size
        for rvq_idx in range(num_codebooks)
    ]], dtype=jnp.int32)  # (1, num_codebooks)
    print(f"Forced tokens (step 1): {forced_tokens}")
    np.save(outdir / 'jax_fp32_forced_tokens.npy', np.array(forced_tokens))

    for step_idx in range(1, num_steps + 1):
        print(f"\n--- Step {step_idx} ---")

        # Step 1 forces all codebooks; subsequent steps pass the sentinel
        # value (-1 = use sampled) so the forced_output code path is still
        # exercised on every step.
        step_constants = dict(constants)
        if step_idx == 1:
            step_constants[depthformer.FORCED_OUTPUT_CONSTANT] = forced_tokens
            print(f"  Using forced_output constant for this step.")
        else:
            step_constants[depthformer.FORCED_OUTPUT_CONSTANT] = jnp.full_like(
                forced_tokens, depthformer._USE_SAMPLED_OUTPUT_VALUE
            )
            print(f"  Using forced_output with sentinel (-1) for this step.")

        (y, state, _), intermediates = _streaming_step(
            all_params, block, step_constants, state
        )

        decoder_intermediates = intermediates['intermediates']['depthformer']['decoder']

        # Temporal intermediates.
        temporal_inputs = jax.device_get(decoder_intermediates['temporal_inputs'][0])
        temporal_outputs = jax.device_get(decoder_intermediates['temporal_outputs'][0])
        np.save(outdir / f'jax_fp32_step{step_idx}_temporal_inputs.npy', temporal_inputs)
        np.save(outdir / f'jax_fp32_step{step_idx}_temporal_outputs.npy', temporal_outputs)
        print(f"temporal_inputs:  shape={temporal_inputs.shape}, dtype={temporal_inputs.dtype}")
        print(f"temporal_outputs: shape={temporal_outputs.shape}, dtype={temporal_outputs.dtype}")

        # Depth logits & samples (one per RVQ index, for teacher forcing).
        depth_logits_list = decoder_intermediates['depth_logits']
        depth_samples_list = decoder_intermediates['depth_samples']
        depth_logits_all = np.stack(
            [jax.device_get(dl) for dl in depth_logits_list], axis=0
        )
        depth_samples_all = np.stack(
            [jax.device_get(ds) for ds in depth_samples_list], axis=0
        )
        np.save(outdir / f'jax_fp32_step{step_idx}_depth_logits.npy', depth_logits_all)
        np.save(outdir / f'jax_fp32_step{step_idx}_depth_samples.npy', depth_samples_all)
        print(f"depth_logits:  shape={depth_logits_all.shape}, dtype={depth_logits_all.dtype}")
        print(f"depth_samples: shape={depth_samples_all.shape}, dtype={depth_samples_all.dtype}")

        # Sanity print first 3 RVQ levels.
        for rvq_idx in range(min(3, len(depth_logits_list))):
            logits = depth_logits_all[rvq_idx]
            sample = depth_samples_all[rvq_idx]
            print(f"  rvq={rvq_idx}: logits[0,0,:5]={logits[0, 0, :5]}, sample[0,0]={sample[0, 0]}")

        # For the forced step, verify the depth_samples match forced_tokens.
        if step_idx == 1:
            forced_np = np.array(forced_tokens)
            for rvq_idx in range(num_codebooks):
                expected = forced_np[0, rvq_idx]
                actual = depth_samples_all[rvq_idx, 0, 0]
                status = '✓' if expected == actual else '✗'
                print(f"  forced check rvq={rvq_idx}: expected={expected}, actual={actual} {status}")

    print(f"\nSaved all reference data ({num_steps} steps) to {outdir}")


if __name__ == '__main__':
    main()


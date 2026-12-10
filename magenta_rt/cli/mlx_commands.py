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

"""CLI commands for the MLX backend: mrt mlx {generate,export,benchmark}."""

import click

from magenta_rt.cli import main
from magenta_rt import paths


@main.group()
def mlx():
    """MLX backend commands."""


@mlx.command()
@click.option("--prompt", default="disco funk", help="Text conditioning for MusicCoCa.")
@click.option("--model", default=paths.DEFAULT_MODEL_NAME, type=str, help="Model variant name (e.g. 'mrt2_base', 'mrt2_small').")
@click.option("--duration", default=None, type=float, help="Duration in seconds (default: 4, or the whole --input-audio).")
@click.option("--bits", default=None, type=click.Choice(["2", "3", "4", "5", "6", "8", "16", "32"]), help="Bit quantization level.")
@click.option("--temperature", default=None, type=float, help="Sampling temperature (default: 1.3; 1.0 with --input-audio).")
@click.option("--top-k", default=None, type=int, help="Top-k sampling threshold (default: 40; 30 with --input-audio).")
@click.option("--cfg-musiccoca", default=None, type=float, help="Style CFG scale (default: 3.0; 1.4 with --input-audio).")
@click.option("--cfg-notes", default=1.0, type=float)
@click.option("--cfg-audio", default=None, type=float, help="A2A audio CFG scale (default: 1.0; 0.6 with --input-audio).")
@click.option("--cfg-role", default=None, type=float, help="A2A role CFG scale (default: 2.0; 3.6 with --input-audio).")
@click.option("--checkpoint", default=None, type=str, help="Checkpoint filename in checkpoints/ directory.")
@click.option("--mlxfn/--no-mlxfn", default=True, help="Use exported .mlxfn model (default) or Python model.")
@click.option("--mlxfn-name", default=None, type=str, help="Exported model directory name in models/ (default: registry entry for --model).")
@click.option("--use-a2a/--no-a2a", default=False, help="Use Audio-To-Audio model.")
@click.option("--input-audio", default=None, type=click.Path(exists=True, dir_okay=False), help="A2A: WAV file to accompany (implies --use-a2a).")
@click.option("--role", default=None, type=str, help="A2A: target role, e.g. bass, drums, other (default: masked).")
@click.option("--output", "-o", default=None, type=click.Path(dir_okay=False), help="Output WAV path (default: under the outputs directory).")
def generate(prompt, model, duration, bits, temperature, top_k,
             cfg_musiccoca, cfg_notes, cfg_audio, cfg_role,
             checkpoint, mlxfn, mlxfn_name, use_a2a, input_audio, role, output):
    """Generate audio with the MLX backend."""
    bits = int(bits) if bits else None

    from magenta_rt.mlx.generate import main as run
    kwargs = dict(
        prompt=prompt,
        model_name=model,
        bits=bits,
        temperature=temperature,
        top_k=top_k,
        cfg_musiccoca=cfg_musiccoca,
        cfg_notes=cfg_notes,
        cfg_audio=cfg_audio,
        cfg_role=cfg_role,
        duration=duration,
        checkpoint=checkpoint,
        use_mlxfn=mlxfn,
        mlxfn_name=mlxfn_name,
        use_a2a=use_a2a or input_audio is not None,
        input_audio=input_audio,
        role=role,
        output=output,
    )
    run(**kwargs)


@mlx.command("export")
@click.option("--output-name", required=True, help="Name for the exported model.")
@click.option("--model", default=None, type=str, help="Model variant name (e.g. 'mrt2_base', 'mrt2_small').")
@click.option("--bits", default=None, type=click.Choice(["2", "3", "4", "5", "6", "8"]), help="Bit quantization level.")
@click.option("--num-codebooks", default=None, type=int)
@click.option("--num-cfgs", default=None, type=int, help="Number of CFGs: 0=disabled (1x batch), 1=musiccoca only (2x batch), 2=all (3x batch).")
@click.option("--cfg-audio", default=1.0, type=float)
@click.option("--output-dir", default=paths.models_dir(), help=f"Directory for exported models (default: {paths.models_dir()}).")
@click.option("--skip-restore", is_flag=True, default=False, help="Use random weights.")
@click.option("--checkpoint", default=None, type=str, help="Checkpoint filename in checkpoints/ directory.")
@click.option("--output-tokens/--no-output-tokens", default=False, help="Also export intermediate SpectroStream tokens.")
@click.option("--dad-alpha", is_flag=True, default=False, help="Export dropout alpha as an inference-time control.")
@click.option("--logit-guidance", is_flag=True, default=False, help="Export unified batch=1 + batch=2 CFG-style logit-guidance model (shared weights) with Coarse/Fine Style and Cutoff controls.")
def export_cmd(output_name, model, bits, num_codebooks,
               num_cfgs, cfg_audio, output_dir, skip_restore,
               checkpoint, output_tokens, dad_alpha, logit_guidance):
    """Export .mlxfn model for the Audio Unit plugin."""
    bits = int(bits) if bits else None

    from magenta_rt.mlx.export import main as run
    kwargs = dict(
        restore=not skip_restore,
        bits=bits,
        output_name=output_name,
        output_dir=output_dir,
        output_tokens=output_tokens,
        dad_alpha=dad_alpha,
        logit_guidance=logit_guidance,
    )
    if model is not None:
        kwargs["model_name"] = model
    if num_codebooks is not None:
        kwargs["num_codebooks"] = num_codebooks
    if num_cfgs is not None:
        kwargs["num_cfgs"] = num_cfgs
    if checkpoint is not None:
        kwargs["checkpoint"] = checkpoint
    kwargs["cfg_audio"] = cfg_audio
    run(**kwargs)


SPECTROSTREAM_OUTPUT_PATH = str(paths.spectrostream_dir() / "spectrostream_encoder.mlxfn")


@mlx.command("export-spectrostream")
@click.option("--output", default=SPECTROSTREAM_OUTPUT_PATH,
    help=f"Output path for the .mlxfn file (default: {SPECTROSTREAM_OUTPUT_PATH}).")
@click.option("--checkpoint", default=paths.DEFAULT_CHECKPOINT, type=str,
    help=f"Checkpoint filename in checkpoints directory. (default: {paths.DEFAULT_CHECKPOINT})")
@click.option("--num-samples", default=48_000 * 28, type=int,
    help="Number of samples to use for tracing (default: 48_000 * 28).")
@click.option("--step/--layer", default=False,
    help="Whether to export the step or layer method of SpectroStream.")
@click.option("--encoded-truncation-level", default=None, type=int,
    help="Number of RVQ levels the encoder computes (default: all 64). Codes "
         "below this level are unchanged.")
def export_spectrostream_cmd(output, checkpoint, num_samples, step,
                             encoded_truncation_level):
    """Export SpectroStream encoder to .mlxfn file."""
    import os
    import mlx.core as mx
    import sequence_layers.mlx as sl
    from magenta_rt.mlx import spectrostream, model
    from magenta_rt.mlx.spectrostream.load_weights import load_spectrostream_weights
    from magenta_rt.mlx.export import _flatten_state, _unflatten_state, make_arrays_contiguous
    from magenta_rt import paths

    # Only the SpectroStream sub-model is needed to export its encoder, so we
    # build it directly rather than constructing a full MagentaRT sampler.
    exp = model.get_model_class("mrt3_base")()
    rvq_truncation = exp.spectrostream.rvq_truncation_level
    spectrostream_config = (
        spectrostream.stft_spectrostream_40ms_generic_48khz_stereo_config(
            rvq_truncation_level=rvq_truncation,
            encoded_truncation_level=encoded_truncation_level,
            use_unique_codes=False,
        )
    )
    ss = spectrostream.SpectroStream(spectrostream_config)

    checkpoint_path = paths.resolve_checkpoint(checkpoint)
    load_spectrostream_weights(
        ss, checkpoint_path, encoder_path=str(paths.resolve_encoder_weights()))
    make_arrays_contiguous(ss)
    ss.quantizer.precompute_codebook_norms()

    # Dummy waveform for tracing: 1 batch, 28 seconds at 48 kHz, stereo.
    #
    # We've observed that when performing continuation with low
    # CFG-MusicCoCa, low temperature, and small top-k (intending to strictly
    # imitate the prefill context), a longer prefill (up to 28 seconds) tends to
    # yield better continuation quality, even beyond the model's strict
    # receptive field (~19.7 s). To test this more concretely, try
    # `examples/hello_mrt2`.
    #
    # If you ever change this, also re-validate the trim defaults
    # (`MLXEngine::Impl::prefill_state` uses 25/25 for the mrt2_base STFT
    # config; different SpectroStream hyperparameters could shift the
    # head/tail transient zones).
    dummy_waveform = mx.zeros((1, num_samples, 2), dtype=mx.float32)

    x_init = sl.Sequence(dummy_waveform, mx.ones((1, dummy_waveform.shape[1]), dtype=mx.bool_))
    init_state = ss.waveform_to_codes_layer.get_initial_state(
        1, x_init.channel_spec, training=False
    )
    flat_state, structure = _flatten_state(init_state)

    def spectrostream_encode_step(waveform_values, *flat_state_args):
        state = _unflatten_state(list(flat_state_args), structure)
        x = sl.Sequence(waveform_values, mx.ones((1, waveform_values.shape[1]), dtype=mx.bool_))
        codes, new_state = ss.waveform_to_codes_layer.step(
            x, state, training=False
        )
        new_flat, _ = _flatten_state(new_state)
        return (codes.values, *new_flat)

    def spectrostream_encode_layer(waveform_values):
        x = sl.Sequence(waveform_values, mx.ones((1, waveform_values.shape[1]), dtype=mx.bool_))
        codes = ss.waveform_to_codes_layer.layer(x, training=False)
        return codes.values

    os.makedirs(os.path.dirname(output), exist_ok=True)
    if step:
        print('Exporting SpectroStream encoder\'s step method...')
        mx.export_function(output, spectrostream_encode_step, dummy_waveform, *flat_state)
        
        # Export initial state to _state.safetensors
        state_path = output.replace(".mlxfn", "_state.safetensors")
        state_dict = {f'state_{i}': arr for i, arr in enumerate(flat_state)}
        mx.save_safetensors(state_path, state_dict)
        print(f"Exported {len(flat_state)} initial state arrays to {state_path}")
    else:
        print('Exporting SpectroStream encoder\'s layer method...')
        mx.export_function(output, spectrostream_encode_layer, dummy_waveform)
    print(f'Exported SpectroStream encoder to {output}')

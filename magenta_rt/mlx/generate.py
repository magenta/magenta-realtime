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

"""MLX inference / generation entry point for Magenta RealTime."""

import logging
import time
from pathlib import Path

from magenta_rt import MagentaRTMlx, MagentaRTA2AMlxfn, MagentaRTStdMlxfn
from magenta_rt import audio, paths
from magenta_rt.config import MUSICCOCA


logging.basicConfig(level=logging.INFO, force=True)


def main(
    model_name: str = paths.DEFAULT_MODEL_NAME,
    # speed/performance:
    bits: int | None = None,
    quantize_group_size: int | None = None,
    # control
    prompt: str = "disco funk",
    temperature: float | None = None,
    top_k: int | None = None,
    cfg_musiccoca: float | None = None,
    cfg_notes: float = 0.1,
    cfg_audio: float | None = None,
    cfg_role: float | None = None,
    # utils
    checkpoint: str | None = None,
    duration: float | None = None,
    use_mlxfn: bool = True,
    mlxfn_name: str | None = None,
    use_a2a: bool = False,
    input_audio: str | None = None,
    role: str | None = None,
    output: str | None = None,
):
    a2a_input = input_audio is not None
    if a2a_input and not (use_a2a and use_mlxfn):
        raise ValueError("--input-audio needs the A2A .mlxfn model (--use-a2a, --mlxfn).")
    # With an input track, default to the recommended A2A settings.
    if temperature is None:
        temperature = 1.0 if a2a_input else 1.3
    if top_k is None:
        top_k = 30 if a2a_input else 40
    if cfg_musiccoca is None:
        cfg_musiccoca = 1.4 if a2a_input else 3.0
    if cfg_audio is None:
        cfg_audio = 0.6 if a2a_input else 1.0
    if cfg_role is None:
        cfg_role = 3.6 if a2a_input else 2.0

    if use_a2a:
        mlxfn_class = MagentaRTA2AMlxfn
        cfg_scales = {
            'musiccoca': cfg_musiccoca,
            'audio': cfg_audio,
            'role': cfg_role,
        }
    else:
        mlxfn_class = MagentaRTStdMlxfn
        cfg_scales = {
            'musiccoca': cfg_musiccoca,
            'notes': cfg_notes,
            'drums': 1.0,
        }
    
    if use_mlxfn:
        mrt = mlxfn_class(
            size=model_name,
            mlxfn_name=mlxfn_name,
            temperature=temperature,
            top_k=top_k,
            cfg_scales=cfg_scales
        )
    else:
        mrt = MagentaRTMlx(
            size=model_name,
            checkpoint=checkpoint,
            temperature=temperature,
            top_k=top_k,
            cfg_scales=cfg_scales,
            bits=bits,
            quantize_group_size=quantize_group_size,
        )

    embedding = mrt.embed_style(prompt, use_mapper=True)

    # --- Benchmark ---
    if a2a_input:
        from magenta_rt.mlx.spectrostream.encode import SAMPLE_RATE, load_audio
        wav_in = audio.Waveform(load_audio(input_audio), SAMPLE_RATE)
        if duration is not None:
            wav_in = wav_in[:int(duration * SAMPLE_RATE)]
        start_time = time.time()
        wav, state = mrt.generate(wav_in, style=embedding, role=role)
        frames = state.frames_generated
    else:
        frames = int((4.0 if duration is None else duration) * 25)
        start_time = time.time()
        if use_a2a and use_mlxfn:
            wav, state = mrt.generate(style=embedding, frames=frames,
                                      style_rvq_levels=None, forced_silence_sec=0)
        else:
            wav, state = mrt.generate(conditioning={MUSICCOCA.key: embedding}, frames=frames)
    elapsed = time.time() - start_time
    ms_per_step = (elapsed / frames) * 1000
    print(f"Generated {frames} frames in {elapsed:.1f}s "
          f"({frames/elapsed:.1f} steps/s, {ms_per_step:.1f} ms/step)")
    print(f"Target: 25 steps/s, 40 ms/step for real-time")

    # --- Save output ---
    if output is not None:
        out_path = Path(output)
    elif a2a_input:
        out_path = paths.outputs_dir() / f"{Path(input_audio).stem}_{mlxfn_name or model_name}.wav"
    elif use_mlxfn:
        out_path = paths.outputs_dir() / f"output_audio_mlx_{mlxfn_name or model_name}_mlxfn.wav"
    else:
        out_path = paths.outputs_dir() / f"output_audio_mlx_{model_name}.wav"
    wav.write(str(out_path))
    print(f"Saved to {out_path} ({wav.seconds:.1f}s of audio)")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser("run_model")

    parser.add_argument("--model", default=paths.DEFAULT_MODEL_NAME, type=str,
                        help=f"Model variant name (default: {paths.DEFAULT_MODEL_NAME}).")
    parser.add_argument("--bits", default=None, type=int, choices=[2, 3, 4, 5, 6, 8, 16, 32])
    parser.add_argument("--quantize-group-size", default=None, type=int,
        help="Only matters if `--bits` is set.")
    parser.add_argument("--prompt", default=None, type=str, help="Text conditioning for MusicCoCa.")
    parser.add_argument("--temperature", default=1.3, type=float)
    parser.add_argument("--top-k", default=40, type=int)
    parser.add_argument("--cfg-musiccoca", default=3.0, type=float)
    parser.add_argument("--cfg-notes", default=1.0, type=float)
    parser.add_argument("--duration", default=4.0, type=float, help="Duration in seconds.")
    parser.add_argument(
        '--checkpoint',
        default=None,
        type=str,
        help='Checkpoint filename in checkpoints/ directory.'
    )
    parser.add_argument(
        '--mlxfn',
        action=argparse.BooleanOptionalAction,
        default=True,
        help='Use exported .mlxfn model (default). Use --no-mlxfn for Python model.'
    )
    args = parser.parse_args()

    main(
        model_name=args.model,
        bits=args.bits,
        quantize_group_size=args.quantize_group_size,
        prompt=args.prompt,
        temperature=args.temperature,
        top_k=args.top_k,
        cfg_musiccoca=args.cfg_musiccoca,
        cfg_notes=args.cfg_notes,
        checkpoint=args.checkpoint,
        duration=args.duration,
        use_mlxfn=args.mlxfn,
    )

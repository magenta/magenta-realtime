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

"""Bulk generate audio from a CSV of text prompts using an exported .mlxfn model.

Usage:

    python scripts/bulk_generate.py
    python scripts/bulk_generate.py --size mrt2_base --duration-sec 30

Outputs are saved to `outputs/eval_audio/{size}/`.
"""

import argparse
import time
import logging

import pandas as pd
from pathlib import Path
from scipy.io import wavfile

from magenta_rt.config import MUSICCOCA

logging.basicConfig(level=logging.INFO, force=True)

ROOT_DIR = Path(__file__).parent.parent
DEFAULT_PROMPTS_FILE = "./magenta_rt/data/example_prompt_set.csv"


def main():
    parser = argparse.ArgumentParser(description="Bulk generate audio from text prompts")
    parser.add_argument("--prompts-file", default=DEFAULT_PROMPTS_FILE,
                        help="CSV file with a 'prompt' column, or 'prompt_id' and 'mulan_tokens' "
                             "(t0;t1;...) columns to condition on raw MuLan tokens")
    parser.add_argument("--output-dir-name", default="eval_audio",
                        help="Subdirectory of outputs/ to write clips to")
    parser.add_argument("--size", default=None, help="Model size name (default: paths.DEFAULT_MODEL_NAME)")
    parser.add_argument("--mlxfn-name", default=None, help="MLXFN name")
    parser.add_argument("--duration-sec", default=60, type=int, help="Duration of each clip in seconds")
    parser.add_argument("--temperature", default=1.1, type=float)
    parser.add_argument("--top-k", default=128, type=int)
    parser.add_argument("--cfg-musiccoca", default=3.0, type=float)
    parser.add_argument("--cfg-notes", default=1.0, type=float)
    parser.add_argument("--cfg-audio", default=1.0, type=float)
    parser.add_argument("--use-a2a", action="store_true", default=False, help="Use Audio-to-Audio model.")
    parser.add_argument("--dad-alpha", default=0.912, type=float, help="Distance-aware dropout alpha (A2A only)")
    args = parser.parse_args()

    frames = args.duration_sec * 25  # 25 fps

    # --- Init system ---
    if args.use_a2a:
        from magenta_rt import MagentaRTA2AMlxfn
        mrt = MagentaRTA2AMlxfn(
            size=args.size,
            mlxfn_name=args.mlxfn_name,
            temperature=args.temperature,
            top_k=args.top_k,
            dad_alpha=args.dad_alpha,
            cfg_scales={
                'musiccoca': args.cfg_musiccoca,
                'audio': args.cfg_audio,
            },
        )
    else:
        from magenta_rt import MagentaRTStdMlxfn
        mrt = MagentaRTStdMlxfn(
            size=args.size,
            temperature=args.temperature,
            top_k=args.top_k,
            cfg_scales={
                'musiccoca': args.cfg_musiccoca,
                'notes': args.cfg_notes,
                'drums': 1.0,
            },
        )

    # --- Load prompts ---
    prompts_df = pd.read_csv(args.prompts_file)
    print(f"Loaded {len(prompts_df)} prompts from {args.prompts_file}")

    use_tokens = "mulan_tokens" in prompts_df.columns

    run_name = args.mlxfn_name or args.size
    if args.use_a2a:
        run_name = f"{run_name}_dad{args.dad_alpha}"
    output_dir = ROOT_DIR / "outputs" / args.output_dir_name / run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    grid_rows = []
    for idx, row in prompts_df.iterrows():
        if use_tokens:
            prompt_id = row["prompt_id"]
            prompt_text = row["mulan_tokens"]
            tokens = [int(t) for t in prompt_text.split(";")]
            assert len(tokens) <= MUSICCOCA.rvq_truncation_level, tokens
            conditioning = tokens + [-1] * (MUSICCOCA.rvq_truncation_level - len(tokens))
            out_name = f"{prompt_id}.wav"
        else:
            prompt_id = idx
            prompt_text = row["prompt"]
            out_name = f"sample_prompt_{prompt_id}.wav"

        print(f"\n[{idx+1}/{len(prompts_df)}] Generating {args.duration_sec}s for "
              f"prompt_id={prompt_id}: '{prompt_text}'")

        if not use_tokens:
            conditioning = mrt.embed_style(prompt_text, use_mapper=True)

        start_time = time.time()
        wav, _ = mrt.generate(conditioning={MUSICCOCA.key: conditioning}, frames=frames)
        elapsed = time.time() - start_time
        print(f"  Done in {elapsed:.1f}s ({frames/elapsed:.1f} steps/s)")

        out_path = output_dir / out_name
        wavfile.write(str(out_path), wav.sample_rate, wav.samples)
        print(f"  Saved to {out_path}")

        if use_tokens:
            grid_rows.append({"path": out_name, "prompt_id": prompt_id, "mulan_tokens": prompt_text})

    if use_tokens:
        grid_path = output_dir / "imgrid.csv"
        pd.DataFrame(grid_rows).to_csv(grid_path, index=False)
        print(f"Wrote imgrid CSV to {grid_path}")

    print(f"\nAll done! Generated {len(prompts_df)} clips in {output_dir}")


if __name__ == "__main__":
    main()

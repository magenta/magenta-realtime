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

"""Encode input audio WAV files into SpectroStream token .npy files.

Uses the exported SpectroStream encoder .mlxfn to encode audio frame-by-frame
(1920 samples per step at 48kHz) into RVQ token arrays.

Usage:

    # Encode a single file:
    python scripts/encode_input_audio.py input.wav -o output_tokens.npy

    # Encode all WAV files in a directory:
    python scripts/encode_input_audio.py input_dir/ -o output_dir/

Input audio is loaded via scipy.io.wavfile, scaled to float32 [-1, 1],
resampled to 48kHz if needed, and converted to stereo if mono.
"""

import argparse
import logging
import time
from pathlib import Path

import numpy as np

from magenta_rt.mlx.spectrostream.encode import (
    FRAME_SAMPLES,
    SAMPLE_RATE,
    encode_audio,
    load_audio,
    load_step_encoder,
)

logging.basicConfig(level=logging.INFO, force=True)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="Encode audio WAV files into SpectroStream token .npy files"
    )
    parser.add_argument(
        "input",
        help="Input WAV file or directory of WAV files",
    )
    parser.add_argument(
        "-o", "--output",
        required=True,
        help="Output .npy file or directory for encoded tokens",
    )
    args = parser.parse_args()

    encoder_fn, initial_state = load_step_encoder()

    # --- Determine input/output files ---
    input_path = Path(args.input)
    output_path = Path(args.output)

    if input_path.is_dir():
        wav_files = sorted(input_path.glob("*.wav"))
        if not wav_files:
            raise FileNotFoundError(f"No .wav files found in {input_path}")
        output_path.mkdir(parents=True, exist_ok=True)
        file_pairs = [
            (wf, output_path / f"{wf.stem}_ss_tokens.npy") for wf in wav_files
        ]
    else:
        file_pairs = [(input_path, output_path)]

    logger.info("Encoding %d file(s)...", len(file_pairs))

    for wav_file, out_file in file_pairs:
        logger.info("Encoding %s ...", wav_file.name)
        t0 = time.time()

        audio = load_audio(wav_file)
        num_frames = audio.shape[0] // FRAME_SAMPLES
        duration_sec = audio.shape[0] / SAMPLE_RATE

        tokens = encode_audio(audio, encoder_fn, initial_state)

        elapsed = time.time() - t0
        logger.info(
            "  %d frames (%.1fs audio) in %.1fs (%.1f frames/s) -> %s",
            num_frames, duration_sec, elapsed, num_frames / elapsed, out_file,
        )

        np.save(str(out_file), tokens)

    logger.info("Done!")


if __name__ == "__main__":
    main()

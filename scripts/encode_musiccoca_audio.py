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

"""Encode audio files into MusicCoCa RVQ token arrays.

Uses MusicCoCa to embed audio and quantize the embedding into 12 RVQ tokens.

Usage:

    # Single file:
    python scripts/encode_musiccoca_audio.py audio_prompt.mp3

    # Directory of audio files:
    python scripts/encode_musiccoca_audio.py audio_prompts/

Outputs tokens as semicolon-separated integers to stdout (one line per file).
"""

import argparse
import logging

import librosa
import numpy as np
from pathlib import Path

from magenta_rt import audio, musiccoca

logging.basicConfig(level=logging.INFO, force=True)
logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}


def encode_audio_to_mulan_tokens(
    audio_path: str,
    mc: musiccoca.MusicCoCa,
) -> list[int]:
    """Encode an audio file into MusicCoCa RVQ tokens.

    Args:
        audio_path: Path to the audio file.
        mc: MusicCoCa instance.

    Returns:
        List of 12 RVQ token indices.
    """
    samples, sr = librosa.load(audio_path, sr=None, mono=True, duration=10.0)
    wav = audio.Waveform(samples[:, np.newaxis].astype(np.float32), sr)
    embedding = mc.embed(wav, pool_across_time=True)
    tokens = mc.tokenize(embedding)
    return tokens.tolist()


def main():
    parser = argparse.ArgumentParser(
        description="Encode audio files into MusicCoCa RVQ tokens"
    )
    parser.add_argument(
        "input",
        help="Audio file or directory of audio files",
    )
    parser.add_argument(
        "-o", "--output-dir",
        default=None,
        help="Output directory for .npy token files (default: same dir as input)",
    )
    args = parser.parse_args()

    mc = musiccoca.MusicCoCa()
    input_path = Path(args.input)

    if input_path.is_dir():
        audio_files = sorted(
            f for f in input_path.iterdir()
            if f.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        if not audio_files:
            raise FileNotFoundError(
                f"No audio files found in {input_path}"
            )
        output_dir = Path(args.output_dir) if args.output_dir else input_path
    else:
        audio_files = [input_path]
        output_dir = Path(args.output_dir) if args.output_dir else input_path.parent

    output_dir.mkdir(parents=True, exist_ok=True)

    for audio_file in audio_files:
        tokens = encode_audio_to_mulan_tokens(str(audio_file), mc)
        out_path = output_dir / f"{audio_file.stem}.npy"
        np.save(str(out_path), np.array(tokens, dtype=np.int64))
        token_str = ";".join(str(t) for t in tokens)
        print(f"{audio_file.name} -> {out_path}  [{token_str}]")


if __name__ == "__main__":
    main()

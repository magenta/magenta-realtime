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

"""Generates an accompaniment for a WAV file with the A2A model.

Usage:

    python examples/python/a2a_file_to_file.py input.wav output.wav [prompt] [role]

`role` is one of magenta_rt.config.ROLE_NAMES (e.g. bass, drums, other).
"""

import sys

from magenta_rt import MagentaRTA2AMlxfn, audio
from magenta_rt.mlx.spectrostream.encode import SAMPLE_RATE, load_audio


def main(input_path: str, output_path: str, prompt: str = "flute", role: str | None = None):
    mrt = MagentaRTA2AMlxfn(
        size="mrt3_base",
        temperature=1.0,
        top_k=30,
        cfg_scales={"musiccoca": 1.4, "audio": 0.6, "role": 3.6},
    )
    style = mrt.embed_style(prompt, use_mapper=True)
    track = audio.Waveform(load_audio(input_path), SAMPLE_RATE)
    output, _ = mrt.generate(track, style=style, role=role)
    output.write(output_path)
    print(f"Wrote {output.seconds:.1f}s to {output_path}")


if __name__ == "__main__":
    main(*sys.argv[1:])

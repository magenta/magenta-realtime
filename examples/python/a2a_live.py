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

"""Live A2A jamming: accompanies an audio input in real time.

Reads an input device (e.g. a line-in, loopback device or microphone) in 40 ms
blocks and plays the generated accompaniment on the default output device. Use
headphones, or the model will hear its own output.

Usage:

    pip install sounddevice
    python examples/python/a2a_live.py --prompt bass --role bass

The input level is printed once per second. For reference, the example input
tracks are around -32 dBFS RMS. The default `--input-gain-db 15` suits a
built-in microphone; lower it for line-level or loopback inputs.
`--input-device` takes a device index or name substring from
`python -m sounddevice`. Mono inputs are fine. Stop with Ctrl-C.
"""

import argparse
import queue
import sys
import time

import numpy as np
import sounddevice as sd

from magenta_rt import MagentaRTA2AMlxfn, audio
from magenta_rt.config import ROLE_NAMES
from magenta_rt.mlx.spectrostream.encode import FRAME_SAMPLES, SAMPLE_RATE


def _dbfs(x: np.ndarray) -> float:
    return 20 * np.log10(max(float(np.sqrt(np.mean(x ** 2))), 1e-9))


def main(prompt: str, role: str | None, input_device: str | None, input_gain_db: float):
    if input_device is not None and input_device.isdigit():
        input_device = int(input_device)
    in_channels = min(2, sd.query_devices(input_device, kind="input")["max_input_channels"])
    out_channels = min(2, sd.query_devices(kind="output")["max_output_channels"])
    gain = 10 ** (input_gain_db / 20)

    mrt = MagentaRTA2AMlxfn(
        size="mrt3_base",
        temperature=1.0,
        top_k=30,
        cfg_scales={"musiccoca": 1.4, "audio": 0.6, "role": 3.6},
    )
    style = mrt.embed_style(prompt, use_mapper=True)

    inputs: queue.Queue[np.ndarray] = queue.Queue()
    outputs: queue.Queue[np.ndarray] = queue.Queue()

    def callback(indata, outdata, frames, time_info, status):
        del frames, time_info
        if status:
            print(status, file=sys.stderr)
        inputs.put(indata.copy())
        try:
            outdata[:] = outputs.get_nowait()
        except queue.Empty:
            outdata.fill(0)  # model is behind; play silence for this block

    stream = sd.Stream(
        samplerate=SAMPLE_RATE,
        blocksize=FRAME_SAMPLES,
        device=(input_device, None),
        channels=(in_channels, out_channels),
        dtype="float32",
        callback=callback,
    )
    print(f"Jamming with prompt={prompt!r}, role={role!r}, input gain {input_gain_db:+.1f} dB."
          " Ctrl-C to stop.")
    state, recent_in, recent_out, last_print = None, [], [], time.time()
    with stream:
        try:
            while True:
                block = np.clip(inputs.get() * gain, -1.0, 1.0)
                out, state = mrt.generate(
                    audio.Waveform(block, SAMPLE_RATE), style=style, role=role, state=state,
                )
                recent_in.append(block)
                if out.num_samples:
                    recent_out.append(out.samples)
                    samples = out.samples if out_channels == 2 else out.as_mono().samples
                    outputs.put(samples.astype(np.float32))
                if time.time() - last_print >= 1.0:
                    last_print = time.time()
                    out_db = _dbfs(np.concatenate(recent_out)) if recent_out else float("-inf")
                    print(f"input {_dbfs(np.concatenate(recent_in)):6.1f} dBFS"
                          f" | output {out_db:6.1f} dBFS")
                    recent_in, recent_out = [], []
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--prompt", default="bass", help="Text style prompt.")
    parser.add_argument("--role", default="bass", choices=ROLE_NAMES, help="Target role.")
    parser.add_argument("--input-device", default=None, help="Input device index or name substring.")
    parser.add_argument("--input-gain-db", default=15.0, type=float, help="Gain applied to the input, in dB.")
    args = parser.parse_args()
    main(args.prompt, args.role, args.input_device, args.input_gain_db)

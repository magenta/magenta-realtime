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

"""PyTorch generation entry point (`mrt torch generate`)."""

import time

import numpy as np
import soundfile as sf
import torch

from magenta_rt import paths
from magenta_rt.torch.streaming import StreamingEngine
from magenta_rt.torch.system import MagentaRTTorch, build_conditioning

_DTYPES = {'fp32': torch.float32, 'bf16': torch.bfloat16}


def main(
    model_name='mrt2_small',
    prompt='disco funk',
    temperature=1.3,
    top_k=40,
    cfg_musiccoca=3.0,
    cfg_notes=1.0,
    checkpoint=None,
    duration=4.0,
    device=None,
    dtype='fp32',
    streaming=True,
    output=None,
):
  mrt = MagentaRTTorch(model_name, device=device, dtype=_DTYPES[dtype],
                       checkpoint=checkpoint)
  print(f'Device: {mrt.device} '
        f'({torch.cuda.get_device_name(0) if mrt.device.startswith("cuda") else "cpu"})')
  cond = build_conditioning(mrt.style_tokens(prompt),
                            cfg_musiccoca=cfg_musiccoca, cfg_notes=cfg_notes)
  frames = int(duration * 25)

  if streaming:
    eng = StreamingEngine(mrt, top_k=top_k)
    eng.set_conditioning(cond, temperature)
    eng.warmup()
    eng.reset()
    times, chunks = [], []
    for _ in range(frames):
      t = time.perf_counter()
      chunks.append(eng.next_chunk())
      times.append(time.perf_counter() - t)
    wav = np.concatenate(chunks)
    ms = np.array(times) * 1000
    print(f'Streamed {frames} frames: mean {ms.mean():.1f} ms/frame, '
          f'p95 {np.percentile(ms, 95):.1f} ms, max {ms.max():.1f} ms '
          f'(real-time budget 40 ms)')
  else:
    start = time.time()
    tokens, _ = mrt.generate_tokens(cond, frames, temperature, top_k)
    wav = mrt.decode(tokens)
    elapsed = time.time() - start
    print(f'Generated {frames} frames in {elapsed:.1f}s '
          f'({elapsed / frames * 1000:.1f} ms/step incl. decode)')

  out = output or paths.outputs_dir() / f'output_audio_torch_{model_name}.wav'
  # Same 0.5 output gain as the JAX sampler's int16 conversion.
  sf.write(str(out), np.clip(0.5 * wav, -1, 1), 48000)
  print(f'Saved to {out} ({len(wav) / 48000:.1f}s of audio)')

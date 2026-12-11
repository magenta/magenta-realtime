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

"""Real-time streaming engine: each call returns the next 40 ms of audio.

One frame of work (Depthformer step, SpectroStream decode, inverse STFT) is
captured into a single CUDA/HIP graph, removing per-op Python and launch
overhead. Inputs that change live (the 144 conditioning tokens and the
temperature) are static GPU buffers read by the graph.

The decoder is not run with exact streaming state: each frame re-decodes the
last `decode_window` code frames and keeps the newest 40 ms. The decoder's
receptive field is ~13-16 code frames; with the default window of 16 the newest
frame matches a full-sequence decode to ~1e-5 relative error (fp32 noise
level; see tests/test_torch_parity.py).
"""

import torch

from . import spectrostream as ss
from .depthformer import NUM_INPUT_CHANNELS, to_codec_codes
from .system import MagentaRTTorch


class StreamingEngine:

  def __init__(self, mrt: MagentaRTTorch, top_k=40, decode_window=16,
               use_graph=None, seed=0):
    self.mrt = mrt
    self.model = mrt.model
    dev = self.device = mrt.device
    if use_graph is None:
      use_graph = str(dev).startswith('cuda')
    self.use_graph = use_graph
    self.top_k = top_k
    self.generator = None if use_graph else torch.Generator(dev)
    torch.manual_seed(seed)
    if self.generator is not None:
      self.generator.manual_seed(seed)
    self.cond = torch.zeros(1, NUM_INPUT_CHANNELS, dtype=torch.long,
                            device=dev)
    self.temperature = torch.full((1, 1), 1.3, device=dev)
    self.state = self.model.init_state(1)
    self.codes = torch.zeros(1, decode_window, 12, dtype=torch.long,
                             device=dev)
    self.audio = torch.zeros(ss.TIME_STRIDE * ss.HOP, 2, device=dev)
    self.graph = None

  @torch.inference_mode()
  def _frame(self):
    tokens, new = self.model.step(self.state, self.cond, self.temperature,
                                  self.top_k, generator=self.generator)
    self.state['prev'].copy_(new['prev'])
    self.state['valid'].copy_(new['valid'])
    for key in ('sk', 'sv', 'ck', 'cv'):
      for buf, val in zip(self.state[key], new[key]):
        buf.copy_(val)
    self.codes.copy_(torch.cat(
        [self.codes[:, 1:], to_codec_codes(tokens)[:, None]], 1))
    feats = self.mrt.decoder(self.mrt.quantizer(self.codes))
    frames = ss.features_to_frames(feats[:, -(ss.TIME_STRIDE + 1):],
                                   self.mrt.istft_window)
    self.audio.copy_(ss.overlap_add(frames)[0, -ss.TIME_STRIDE * ss.HOP:])

  def _snapshot(self):
    snap = {k: [t.clone() for t in v] if isinstance(v, list) else v.clone()
            for k, v in self.state.items()}
    snap['codes'] = self.codes.clone()
    return snap

  def _restore(self, snap):
    for k, v in self.state.items():
      if isinstance(v, list):
        for a, b in zip(v, snap[k]):
          a.copy_(b)
      else:
        v.copy_(snap[k])
    self.codes.copy_(snap['codes'])

  def _capture(self):
    snap = self._snapshot()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
      for _ in range(3):
        self._frame()
    torch.cuda.current_stream().wait_stream(side)
    self.graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(self.graph):
      self._frame()
    self._restore(snap)

  def warmup(self):
    """Captures the graph (if enabled); call before starting playback."""
    if self.use_graph and self.graph is None:
      self._capture()

  def reset(self):
    snap = self.model.init_state(1)
    snap['codes'] = torch.zeros_like(self.codes)
    self._restore(snap)

  def set_conditioning(self, cond, temperature=None):
    """cond: [144] tokens from `system.build_conditioning`."""
    self.cond.copy_(torch.as_tensor(cond, device=self.device)[None])
    if temperature is not None:
      self.temperature.fill_(temperature)

  def next_chunk(self):
    """Generates the next 40 ms. Returns float32 numpy [1920, 2]."""
    if self.use_graph:
      self.warmup()
      self.graph.replay()
    else:
      self._frame()
    return self.audio.cpu().numpy()

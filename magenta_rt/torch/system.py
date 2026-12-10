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

"""MRT2 on PyTorch: style / notes conditioning in, 48 kHz stereo audio out."""

import threading

import numpy as np
import torch
from safetensors.numpy import load_file

from .. import paths
from . import spectrostream as ss
from .depthformer import Depthformer, NUM_INPUT_CHANNELS, to_codec_codes

SAMPLE_RATE = 48000
FRAME_RATE = 25


def discretize_cfg(value, step, max_bin, min_value=-1.0):
  """Same binning as magenta_rt.jax.system.discretize_cfg."""
  max_value = min_value + step * max_bin
  v = max(min_value, min(max_value, value))
  return max(0, min(max_bin, int(round((v - min_value) / step))))


def build_conditioning(style_tokens=None, notes=None, drums=None,
                       cfg_musiccoca=3.0, cfg_notes=1.0, cfg_drums=1.0):
  """Builds the 144 offset input tokens for one MRT2 frame.

  Equivalent to `MagentaRTSystem._build_conditioning` in the JAX backend.

  Args:
    style_tokens: 12 MusicCoCa RVQ tokens, or None (unconditioned).
    notes: 128 pianoroll tokens, each 0 = off, 1 = sustain, 2 = onset,
      3 = active (model decides) or -1 = unconstrained; or None.
    drums: drum token (0 = no drums, 1 = drums) or None (model decides).
    cfg_musiccoca, cfg_notes, cfg_drums: guidance scales, fed as tokens.

  Returns:
    int64 array of shape [144].
  """
  st = list(style_tokens) if style_tokens is not None else [-1] * 12
  st = (st + [-1] * 12)[:12]
  nt = list(notes) if notes is not None else [-1] * 128
  dr = [-1 if drums is None else drums]
  # Token inputs with a dropout token are offset by num_extra_tokens + 1 = 7.
  tokens = [t + 7 for t in st + nt + dr]
  # CFG scale inputs have no dropout token: offset 6.
  tokens += [discretize_cfg(cfg_musiccoca, 0.2, 40) + 6,
             discretize_cfg(cfg_notes, 0.2, 40) + 6,
             discretize_cfg(cfg_drums, 1.0, 8) + 6]
  assert len(tokens) == NUM_INPUT_CHANNELS
  return np.array(tokens, np.int64)


class MagentaRTTorch:
  """MRT2 inference on PyTorch (CUDA, ROCm or CPU).

  Example::

      mrt = MagentaRTTorch('mrt2_small', device='cuda')
      cond = build_conditioning(mrt.style_tokens('disco funk'))
      tokens, state = mrt.generate_tokens(cond, frames=100)
      wav = mrt.decode(tokens)  # [samples, 2] float32 at 48 kHz
  """

  def __init__(self, size='mrt2_small', device=None, dtype=torch.float32,
               checkpoint=None, style_model=None):
    if device is None:
      device = 'cuda' if torch.cuda.is_available() else 'cpu'
    ckpt = paths.resolve_checkpoint(checkpoint or f'{size}.safetensors')
    params = load_file(str(ckpt))
    self.device = device
    self.model = Depthformer(params, size, device, dtype)
    self.quantizer = ss.Quantizer(params).to(device, torch.float32)
    self.decoder = ss.Decoder(params).to(device, torch.float32)
    self.istft_window = ss.inverse_stft_window(device=device)
    self._style_model = style_model
    # MusicCoCa's TFLite interpreters are not thread-safe.
    self._style_lock = threading.Lock()

  @property
  def style_model(self):
    if self._style_model is None:
      from .. import musiccoca  # pylint: disable=g-import-not-at-top
      self._style_model = musiccoca.MusicCoCa()
    return self._style_model

  def style_tokens(self, prompts, use_mapper=True):
    """Text / audio prompt(s) -> 12 MusicCoCa tokens.

    A list of prompts is blended by averaging their embeddings. Safe to call
    from several threads.
    """
    if not isinstance(prompts, (list, tuple)):
      prompts = [prompts]
    with self._style_lock:
      sm = self.style_model
      emb = np.mean([sm.embed(p, use_mapper=use_mapper) if isinstance(p, str)
                     else sm.embed(p) for p in prompts], 0)
      return sm.tokenize(emb)[:12].tolist()

  @torch.inference_mode()
  def generate_tokens(self, cond, frames, temperature=1.3, top_k=40, seed=0,
                      state=None):
    g = torch.Generator(device=self.device).manual_seed(seed)
    cond_t = torch.as_tensor(cond, device=self.device)[None]
    state = state or self.model.init_state(1)
    tokens = []
    for _ in range(frames):
      t, state = self.model.step(state, cond_t, temperature, top_k,
                                 generator=g)
      tokens.append(t)
    return torch.stack(tokens, 1), state

  @torch.inference_mode()
  def decode(self, tokens):
    """[1, T, 12] unique-code ids -> float32 waveform [(T - 1) * 1920, 2]."""
    feats = self.decoder(self.quantizer(to_codec_codes(tokens)))
    feats = feats[:, ss.LOOKAHEAD * ss.TIME_STRIDE:]
    frames = ss.features_to_frames(feats, self.istft_window)
    return ss.overlap_add(frames)[0].cpu().numpy()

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

"""PyTorch port of the SpectroStream decoder (codes -> 48 kHz stereo audio).

Layout inside the conv stack is NCHW with H = time, W = frequency.
Matches sequence_layers' padding semantics:
  * Conv2D 'semicausal' time padding, stride 1: (k-1, 0); freq: symmetric.
  * Conv2DTranspose: lax.conv_general_dilated with lhs_dilation=stride and an
    unflipped kernel; time 'causal' and freq 'same' explicit paddings.
"""
import math

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.numpy import load_file

RATIOS = ((1, 2), (1, 2), (1, 3), (1, 2), (1, 2), (2, 2), (2, 1))
LOOKAHEAD = 1  # decoder lookahead in code frames
TIME_STRIDE = 4  # STFT frames per code frame
HOP = 480
FRAME = 960
NUM_BINS = 480


def _conv_w(k):
  # HWIO -> OIHW
  return torch.from_numpy(np.ascontiguousarray(k.transpose(3, 2, 0, 1)))


def _tconv_pad(k, s, mode):
  if mode == "causal":
    total = k + s - 2
    left = k - 1
  elif mode == "same":
    total = k + s - 2
    left = k - 1 if s > k - 1 else int(math.ceil(total / 2))
  else:
    raise ValueError(mode)
  return left, total - left


class Conv:
  """Stride-1 conv, semicausal in time, symmetric in frequency."""

  def __init__(self, p, prefix):
    self.w = _conv_w(p[prefix + "/kernel"])
    self.b = torch.from_numpy(p[prefix + "/bias"])
    kt, kf = self.w.shape[2:]
    pf = kf - 1
    self.pad = (pf // 2, pf - pf // 2, kt - 1, 0)  # (f_l, f_r, t_l, t_r)

  def to(self, dev, dtype):
    self.w, self.b = self.w.to(dev, dtype), self.b.to(dev, dtype)
    return self

  def __call__(self, x):
    if any(self.pad):
      x = F.pad(x, self.pad)
    return F.conv2d(x, self.w, self.b)


class TConv:
  """sequence_layers Conv2DTranspose (time causal, freq same)."""

  def __init__(self, p, prefix, strides):
    self.w = _conv_w(p[prefix + "/kernel"])
    self.b = torch.from_numpy(p[prefix + "/bias"])
    self.s = strides
    kt, kf = self.w.shape[2:]
    tl, tr = _tconv_pad(kt, strides[0], "causal")
    fl, fr = _tconv_pad(kf, strides[1], "same")
    self.pad = (fl, fr, tl, tr)

  def to(self, dev, dtype):
    self.w, self.b = self.w.to(dev, dtype), self.b.to(dev, dtype)
    return self

  def __call__(self, x):
    b, c, t, f = x.shape
    st, sf = self.s
    if st > 1 or sf > 1:
      y = x.new_zeros(b, c, (t - 1) * st + 1, (f - 1) * sf + 1)
      y[:, :, ::st, ::sf] = x
      x = y
    x = F.pad(x, self.pad)
    return F.conv2d(x, self.w, self.b)


class ResUnit:
  """Transposed conv2d residual unit from spectrostream.conv2d_residual_unit."""

  def __init__(self, p, prefix, in_ch, out_ch, strides):
    self.strides = tuple(strides)
    kt, kf = max(3, 2 * strides[0]), max(3, 2 * strides[1])
    if self.strides == (1, 1):
      self.first = Conv(p, f"{prefix}/conv2d_3x3_a/conv")
    else:
      self.first = TConv(p, f"{prefix}/conv2dtranspose_{kt}x{kf}/conv", strides)
    self.second = Conv(p, f"{prefix}/conv2d_3x3/conv")
    self.short = None
    if in_ch != out_ch:
      self.short = Conv(p, f"{prefix}/shortcut_layer/conv1x1/conv")

  def to(self, dev, dtype):
    for m in (self.first, self.second, self.short):
      if m is not None:
        m.to(dev, dtype)
    return self

  def __call__(self, x):
    y = self.second(F.elu(self.first(F.elu(x))))
    s = x
    if self.short is not None:
      s = self.short(s)
    if self.strides != (1, 1):
      s = s.repeat_interleave(self.strides[0], 2).repeat_interleave(
          self.strides[1], 3)
    return y + s


class Decoder:
  """SpectroStream decoder: embeddings [B, T, 256] -> spectrogram features."""

  def __init__(self, p, prefix="params/soundstream/decoder"):
    pre = prefix
    self.in_main = Conv(p, f"{pre}/input_layer/conv1x1_first/conv")
    self.in_b1 = Conv(p, f"{pre}/input_layer/shortcut_layer/conv1x1_b1/conv")
    self.in_b2 = Conv(p, f"{pre}/input_layer/shortcut_layer/conv1x1_b2/conv")
    self.in_res = ResUnit(p, f"{pre}/input_layers_residual_unit", 512, 512,
                          (1, 1))
    chans = [512, 1024, 256, 256, 256, 128, 128, 64]
    ratios = RATIOS[::-1]
    self.blocks = []
    in_ch = 512
    for i, st in enumerate(ratios):
      out_ch = chans[i + 1]
      self.blocks.append(ResUnit(p, f"{pre}/decoder_{i}", in_ch, out_ch, st))
      in_ch = out_ch if i > 0 else out_ch // 2
    self.out = Conv(p, f"{pre}/output_layer/base_conv_last/conv")

  def to(self, dev, dtype):
    for m in [self.in_main, self.in_b1, self.in_b2, self.in_res, *self.blocks,
              self.out]:
      m.to(dev, dtype)
    return self

  def __call__(self, emb):
    b, t, _ = emb.shape
    x = emb.transpose(1, 2).unsqueeze(-1)  # [B, 256, T, 1]
    x = self.in_main(x) + self.in_b2(F.elu(self.in_b1(x)))  # [B, 2560, T, 1]
    # sl.Reshape [1, 2560] -> [5, 512] on the channel dims (row-major).
    x = x.squeeze(-1).view(b, 5, 512, t).permute(0, 2, 3, 1)  # [B,512,T,5]
    x = self.in_res(x)
    x = self.blocks[0](x)  # [B, 1024, T*2, 5]
    # ParallelChannels(num_groups=2): contiguous channel split, shared weights;
    # fold the groups into the batch dimension.
    g = x.shape[1] // 2
    x = torch.cat([x[:, :g], x[:, g:]], 0)
    for blk in self.blocks[1:]:
      x = blk(x)
    x = self.out(F.elu(x))  # [2B, 2, T*4, 480]
    x = torch.cat([x[:b], x[b:]], 1)  # [B, 4, T*4, 480]
    return x.permute(0, 2, 3, 1)  # [B, T*4, 480, 4]


def inverse_stft_window(dtype=torch.float32, device=None):
  # sequence_layers signal.inverse_stft_window_fn(hop, hann_window).
  n = torch.arange(FRAME, dtype=torch.float64)
  w = 0.5 - 0.5 * torch.cos(2 * math.pi * n / FRAME)  # periodic hann
  denom = (w ** 2).view(-1, HOP).sum(0).repeat(FRAME // HOP)
  return (w / denom).to(dtype=dtype, device=device)


def features_to_frames(feats, window):
  """[B, T, 480, 4] -> windowed time frames [B, 2, T, 960]."""
  f = F.pad(feats.float(), (0, 0, 0, 1))  # Nyquist bin = 0  -> [B,T,481,4]
  z = torch.complex(f[..., 0::2], f[..., 1::2])  # [B, T, 481, 2]
  frames = torch.fft.irfft(z, n=FRAME, dim=2)  # [B, T, 960, 2]
  return frames.permute(0, 3, 1, 2) * window


def overlap_add(frames):
  """Causal overlap-add: [B, C, T, 960] -> [B, T*480, C]."""
  a, b = frames[..., :HOP], frames[..., HOP:]
  out = a.clone()
  out[:, :, 1:] += b[:, :, :-1]
  bsz, c, t, _ = out.shape
  return out.reshape(bsz, c, t * HOP).transpose(1, 2)


class Quantizer:

  def __init__(self, p, key="params/soundstream/quantizer/embedding"):
    self.emb = torch.from_numpy(p[key])  # [64, 1024, 256]

  def to(self, dev, dtype):
    self.emb = self.emb.to(dev, dtype)
    return self

  def __call__(self, codes):
    """codes [B, T, L] (0..1023) -> embeddings [B, T, 256]."""
    lv = codes.shape[-1]
    idx = torch.arange(lv, device=codes.device)
    return self.emb[idx, codes.long()].sum(-2)


def load_params(path):
  return load_file(path)

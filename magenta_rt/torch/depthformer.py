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

"""PyTorch Depthformer for MRT2 streaming inference.

A direct, dependency-free re-implementation of the sequence_layers graph built
by `magenta_rt.jax.model.MagentaRTMIDIBase.depthformer_config()`, restricted to
what streaming inference needs. Per 40 ms frame:

  encoder:  144 conditioning tokens -> one source vector (embeddings + LN).
  temporal: one step of the temporal transformer over the previous frame's
            tokens: local self-attention and streaming cross-attention to the
            source (both with a single attention sink and a
            `max_past_horizon` window), then a GELU FFN. primer_hybrid
            RMSNorm (pre and post) around every sub-block.
  depth:    the depth transformer run once per RVQ level, sampling one token
            per level (soft-capped logits, top-k, Gumbel-max sampling).

Weights are loaded directly from the raw JAX checkpoints
(`mrt checkpoints download mrt2_small`).
"""

import dataclasses
import math

import numpy as np
import torch
import torch.nn.functional as F

# 1 / softplus(0); see sequence_layers attention.common._scale_query.
_R_SOFTPLUS_0 = 1.442695041
NUM_RESERVED_TOKENS = 6
CODEBOOK_SIZE = 1024
SOFT_CAP_LOGITS = 30.0


@dataclasses.dataclass(frozen=True)
class DepthformerSpec:
  temporal_layers: int
  temporal_heads: int
  depth_layers: int
  depth_heads: int
  horizon: int  # temporal self/cross attention max_past_horizon
  head_dim: int = 128
  num_codebooks: int = 12


# Mirrors MagentaRTMIDISmall in magenta_rt/jax/model.py. Other MRT2 sizes
# should only need a spec here, but have not been verified yet.
SPECS = {
    'mrt2_small': DepthformerSpec(12, 8, 2, 6, horizon=41),
}

# MRT2 encoder inputs: musiccoca(12) | pianoroll(128) | drums(1) |
# cfg musiccoca+notes(2) | cfg drums(1). Per-channel vocab sizes follow
# TokensConfig.per_rvq_vocab_size in magenta_rt/config.py.
_MUSICCOCA_LEVELS = 12
_MUSICCOCA_PER_RVQ = 1024 + 6 + 1
_REGULAR_PER_CHANNEL = [4 + 6 + 1] * 128 + [2 + 6 + 1] + [41 + 6] * 2 + [9 + 6]
NUM_INPUT_CHANNELS = _MUSICCOCA_LEVELS + len(_REGULAR_PER_CHANNEL)


def _rms_norm(x, scale, eps=1e-6):
  xf = x.float()
  y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
  return y.to(x.dtype) * scale


def _layer_norm(x, scale, bias, eps=1e-6):
  xf = x.float()
  mu = xf.mean(-1, keepdim=True)
  var = (xf - mu).pow(2).mean(-1, keepdim=True)
  y = (xf - mu) * torch.rsqrt(var + eps)
  return y.to(x.dtype) * scale + bias


class _Module:
  """Minimal container: moves every tensor attribute to a device / dtype."""

  def to(self, device, dtype):
    for k, v in list(vars(self).items()):
      if isinstance(v, torch.Tensor):
        if v.is_floating_point():
          setattr(self, k, v.to(device, dtype))
        else:
          setattr(self, k, v.to(device))
      elif isinstance(v, tuple) and v and isinstance(v[0], torch.Tensor):
        setattr(self, k, tuple(t.to(device, dtype) for t in v))
      elif isinstance(v, list) and v and isinstance(v[0], _Module):
        for m in v:
          m.to(device, dtype)
    return self


class _Attention(_Module):
  """Self- or cross-attention sub-block (pre-norm, attend, project, post-norm)."""

  def __init__(self, p, prefix, heads, head_dim, sinks):
    g = lambda k: p[f'{prefix}/{k}']
    self.pre_norm = g('pre_norm/scale')
    self.post_norm = g('post_norm/scale')
    q = g('attention/query_projection/kernel')  # [d, n, h]
    k = g('attention/key_projection/kernel')
    self.wq = q.reshape(q.shape[0], -1)
    self.wk = k.reshape(k.shape[0], -1)
    self.wv = g('attention/value_projection/kernel').reshape(k.shape[0], -1)
    out = g('output_projection/kernel')  # [d, n, h]
    self.wo = out.reshape(out.shape[0], -1).T.contiguous()
    self.per_dim_scale = g('attention/per_dim_scale')
    self.heads, self.head_dim = heads, head_dim
    self.sink_k = g('attention/sink_key_embeddings') if sinks else None
    self.sink_v = g('attention/sink_value_embeddings') if sinks else None

  def project_q(self, y):
    return (y @ self.wq).view(y.shape[0], 1, self.heads, self.head_dim)

  def project_kv(self, src):
    b = src.shape[0]
    k = (src @ self.wk).view(b, 1, self.heads, self.head_dim)
    v = (src @ self.wv).view(b, 1, self.heads, self.head_dim)
    return k, v

  def attend(self, q, k, v, valid):
    """q [B,1,n,h] (unscaled); k, v [B,T,n,h]; valid [B,T] -> [B,1,d]."""
    b = q.shape[0]
    scale = _R_SOFTPLUS_0 / math.sqrt(self.head_dim)
    qs = q * (scale * F.softplus(self.per_dim_scale))
    logits = torch.einsum('bqnh,bknh->bnqk', qs, k).float()
    logits = logits.masked_fill(~valid[:, None, None, :], -1e30)
    if self.sink_k is not None:
      # sequence_layers computes sink logits from the *unscaled* queries.
      sink = torch.einsum('bqnh,snh->bnqs', q, self.sink_k).float()
      logits = torch.cat([sink, logits], -1)
      v = torch.cat([self.sink_v[None].expand(b, -1, -1, -1), v], 1)
    probs = torch.softmax(logits, -1).to(q.dtype)
    ctx = torch.einsum('bnqk,bknh->bqnh', probs, v)
    return _rms_norm(ctx.reshape(b, 1, -1) @ self.wo, self.post_norm)


class _FFN(_Module):

  def __init__(self, p, prefix):
    g = lambda k: p[f'{prefix}/{k}']
    self.pre_norm, self.post_norm = g('pre_norm/scale'), g('post_norm/scale')
    self.w1, self.b1 = g('ffn_layer1/kernel'), g('ffn_layer1/bias')
    self.w2, self.b2 = g('ffn_layer2/kernel'), g('ffn_layer2/bias')

  def __call__(self, x):
    y = _rms_norm(x, self.pre_norm)
    y = F.gelu(y @ self.w1 + self.b1, approximate='tanh') @ self.w2 + self.b2
    return x + _rms_norm(y, self.post_norm)


class Depthformer(_Module):
  """Streaming MRT2 Depthformer. See module docstring."""

  def __init__(self, params, size='mrt2_small', device='cpu',
               dtype=torch.float32):
    if size not in SPECS:
      raise ValueError(f'Unsupported model {size!r}; known: {list(SPECS)}')
    s = self.spec = SPECS[size]
    self.device, self.dtype = device, dtype
    P = {k: torch.from_numpy(np.asarray(v)) for k, v in params.items()
         if k.startswith('params/depthformer/')}

    enc = 'params/depthformer/encoder/body/layers_1'
    mc = f'{enc}/branched_mulan_embedder/mulan_embedder'
    self.mc_table = P[f'{mc}/mulan_dequantizer/embedding']
    self.mc_adapter = P[f'{mc}/depth_input_adapter/kernel']
    self.reg_table = P[
        f'{enc}/branched_regular_embedder/regular_embedder/embedding']
    ln = 'params/depthformer/encoder/body/encoder_ln'
    self.enc_ln = (P[f'{ln}/scale'], P[f'{ln}/bias'])
    self.mc_offsets = torch.arange(_MUSICCOCA_LEVELS) * _MUSICCOCA_PER_RVQ
    self.reg_offsets = torch.tensor(
        np.concatenate([[0], np.cumsum(_REGULAR_PER_CHANNEL)[:-1]]))

    dec = 'params/depthformer/decoder'
    self.emb = P[f'{dec}/decoder_embedding/embedding/embedding']
    self.emb_scale = math.sqrt(self.emb.shape[1])
    tb = f'{dec}/temporal_body/transformer'
    self.t_self = [
        _Attention(P, f'{tb}/x_layers_{i}/self_attention', s.temporal_heads,
                   s.head_dim, sinks=True) for i in range(s.temporal_layers)]
    self.t_cross = [
        _Attention(P, f'{tb}/x_layers_{i}/cross_attention', s.temporal_heads,
                   s.head_dim, sinks=True) for i in range(s.temporal_layers)]
    self.t_ffn = [_FFN(P, f'{tb}/x_layers_{i}/ffn')
                  for i in range(s.temporal_layers)]
    db = f'{dec}/depth_body'
    self.d_adapter = P[f'{db}/depth_input_adapter/kernel']
    self.d_self = [
        _Attention(P, f'{db}/transformer/x_layers_{i}/self_attention',
                   s.depth_heads, s.head_dim, sinks=False)
        for i in range(s.depth_layers)]
    self.d_ffn = [_FFN(P, f'{db}/transformer/x_layers_{i}/ffn')
                  for i in range(s.depth_layers)]
    self.final_ln = (P[f'{db}/final_ln/scale'], P[f'{db}/final_ln/bias'])
    self.w_logits = P[f'{db}/to_logits/kernel']
    self.b_logits = P[f'{db}/to_logits/bias']
    self.to(device, dtype)

  def encode(self, cond):
    """cond [B, 144] offset input tokens -> source [B, 1, encoder_dim]."""
    mc = self.mc_table[cond[:, :_MUSICCOCA_LEVELS] + self.mc_offsets]
    mc = mc.sum(-2) @ self.mc_adapter
    reg = self.reg_table[cond[:, _MUSICCOCA_LEVELS:] + self.reg_offsets]
    x = (mc + reg.mean(-2)) / 2  # sl.Parallel MEAN combination
    return _layer_norm(x, *self.enc_ln)[:, None]

  def init_state(self, batch=1):
    s = self.spec

    def kv():
      return [torch.zeros(batch, s.horizon, s.temporal_heads, s.head_dim,
                          device=self.device, dtype=self.dtype)
              for _ in range(s.temporal_layers)]

    return dict(
        # Previous frame's tokens; starts at the SOS id (0).
        prev=torch.zeros(batch, s.num_codebooks, dtype=torch.long,
                         device=self.device),
        sk=kv(), sv=kv(), ck=kv(), cv=kv(),
        # Which of the `horizon` cached timesteps hold real data.
        valid=torch.zeros(batch, s.horizon, dtype=torch.bool,
                          device=self.device),
    )

  def temporal_step(self, state, source):
    b = source.shape[0]
    x = (self.emb[state['prev']] * self.emb_scale).mean(-2, keepdim=True)
    temporal_inputs = x
    now = torch.ones(b, 1, dtype=torch.bool, device=self.device)
    valid = torch.cat([state['valid'], now], 1)
    new = dict(sk=[], sv=[], ck=[], cv=[], valid=valid[:, 1:])
    for i in range(self.spec.temporal_layers):
      for att, kname, vname, src in (
          (self.t_self[i], 'sk', 'sv', None),
          (self.t_cross[i], 'ck', 'cv', source)):
        y = _rms_norm(x, att.pre_norm)
        k, v = att.project_kv(y if src is None else src)
        K = torch.cat([state[kname][i], k], 1)
        V = torch.cat([state[vname][i], v], 1)
        x = x + att.attend(att.project_q(y), K, V, valid)
        new[kname].append(K[:, 1:])
        new[vname].append(V[:, 1:])
      x = self.t_ffn[i](x)
    return x, temporal_inputs, new

  def depth_logits(self, x, cache, level):
    """One depth step. Returns raw (pre soft-cap) float32 logits [B,1,V]."""
    b = x.shape[0]
    valid = torch.zeros(b, self.spec.num_codebooks, dtype=torch.bool,
                        device=self.device)
    valid[:, :level + 1] = True
    for i in range(self.spec.depth_layers):
      att = self.d_self[i]
      y = _rms_norm(x, att.pre_norm)
      k, v = att.project_kv(y)
      cache[i][0][:, level] = k[:, 0]
      cache[i][1][:, level] = v[:, 0]
      x = x + att.attend(att.project_q(y), cache[i][0], cache[i][1], valid)
      x = self.d_ffn[i](x)
    x = _layer_norm(x, *self.final_ln)
    return (x @ self.w_logits + self.b_logits).float()

  @staticmethod
  def sample(logits, level, temperature, top_k, generator=None):
    """Gumbel-max sampling restricted to `level`'s codebook -> ids [B]."""
    lo = NUM_RESERVED_TOKENS + level * CODEBOOK_SIZE
    lg = logits[:, 0, lo:lo + CODEBOOK_SIZE]
    if top_k:
      kth = torch.topk(lg, top_k, -1).values[:, -1:]
      lg = lg.masked_fill(lg < kth, -1e30)
    u = torch.rand(lg.shape, device=lg.device, generator=generator)
    gumbel = -torch.log(-torch.log(u.clamp_min(1e-20)))
    return (lg + gumbel * temperature).argmax(-1) + lo

  def step(self, state, cond, temperature=1.3, top_k=40, forced=None,
           generator=None, record=None):
    """Generates one 40 ms frame.

    Args:
      state: from `init_state` or a previous `step`.
      cond: [B, 144] offset conditioning tokens
        (see `magenta_rt.torch.system.build_conditioning`).
      temperature: float or tensor broadcastable to [B, 1].
      top_k: int (0 disables).
      forced: optional [B, 12] unique-code ids to use instead of sampling
        (teacher forcing, for parity tests).
      generator: optional torch.Generator.
      record: optional dict of lists; receives temporal_inputs,
        temporal_outputs and depth_logits (pre soft-cap) like the JAX sow().

    Returns:
      (tokens [B, 12] unique-code ids, new_state)
    """
    s = self.spec
    b = cond.shape[0]
    source = self.encode(cond).to(self.dtype)
    t_out, t_in, new = self.temporal_step(state, source)
    if record is not None:
      record['temporal_inputs'].append(t_in)
      record['temporal_outputs'].append(t_out)
    cache = [
        tuple(torch.zeros(b, s.num_codebooks, s.depth_heads, s.head_dim,
                          device=self.device, dtype=self.dtype)
              for _ in range(2))
        for _ in range(s.depth_layers)]
    x = t_out @ self.d_adapter
    tokens = []
    for level in range(s.num_codebooks):
      logits = self.depth_logits(x, cache, level)
      if record is not None:
        record['depth_logits'].append(logits)
      if forced is not None:
        tok = forced[:, level]
      else:
        logits = SOFT_CAP_LOGITS * torch.tanh(logits / SOFT_CAP_LOGITS)
        tok = self.sample(logits, level, temperature, top_k, generator)
      tokens.append(tok)
      x = (self.emb[tok][:, None] * self.emb_scale) @ self.d_adapter
    tokens = torch.stack(tokens, -1)
    new['prev'] = tokens
    return tokens, new


def to_codec_codes(tokens):
  """Depthformer unique-code ids -> per-level SpectroStream codes (0..1023)."""
  return (tokens - NUM_RESERVED_TOKENS) % CODEBOOK_SIZE

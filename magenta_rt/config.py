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

"""Shared model configuration: ModelSpec, TokensConfig, and token constants.

These definitions are framework-agnostic (no JAX / MLX imports) and are shared
between the JAX and MLX model implementations.
"""

import dataclasses

# Constants key carrying a runtime per-frame distance-aware dropout alpha
# (e.g. the exported `dropout_alpha` input). When absent, each
# DistanceAwareDropout uses its configured alpha.
DROPOUT_ALPHA_CONSTANT = 'dropout_alpha'


NUM_RESERVED_TOKENS = 6


# ---------------------------------------------------------------------------
# ModelSpec — Transformer architecture sizes
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class ModelSpec:
  """Specification of the Transformer spec used by Depthformer."""

  num_layers: int = 12
  model_dims: int = 1024
  hidden_dims: int = 1024 * 4
  num_heads: int = 16
  dim_per_head: int = 64
  dropout_prob: float = 0.0
  use_mqa: bool = False
  ffn_use_gated_activation: bool = True
  use_repeat_layers: bool = False

XS = ModelSpec(
    num_layers=2,
    model_dims=64,
    hidden_dims=64,
    num_heads=8,
    dim_per_head=8,
    ffn_use_gated_activation=False,
)

S = ModelSpec(
    num_layers=6,
    model_dims=256,
    hidden_dims=1024,
    num_heads=8,
    dim_per_head=32,
    ffn_use_gated_activation=False,
)

M_SHALLOW_TPU_OPTIMIZED = ModelSpec(
    num_layers=2,
    model_dims=768,
    hidden_dims=3072,
    num_heads=6,
    dim_per_head=128,
    ffn_use_gated_activation=False,
)

L_TPU_OPTIMIZED = ModelSpec(
    num_layers=12,
    model_dims=1024,
    hidden_dims=4096,
    num_heads=8,
    dim_per_head=128,
    ffn_use_gated_activation=False,
)

L_SHALLOW_TPU_OPTIMIZED_2 = ModelSpec(
    num_layers=2,
    model_dims=1024,
    hidden_dims=4096,
    num_heads=8,
    dim_per_head=128,
    ffn_use_gated_activation=False,
)

L_SHALLOW_TPU_OPTIMIZED_3 = ModelSpec(
    num_layers=3,
    model_dims=1024,
    hidden_dims=4096,
    num_heads=8,
    dim_per_head=128,
    ffn_use_gated_activation=False,
)

L_SHALLOW_TPU_OPTIMIZED = ModelSpec(
    num_layers=4,
    model_dims=1024,
    hidden_dims=4096,
    num_heads=8,
    dim_per_head=128,
    ffn_use_gated_activation=False,
)

L_SHALLOW_TPU_OPTIMIZED_6 = ModelSpec(
    num_layers=6,
    model_dims=1024,
    hidden_dims=4096,
    num_heads=8,
    dim_per_head=128,
    ffn_use_gated_activation=False,
)

XXL = ModelSpec(
    num_layers=32,
    model_dims=1024,
    hidden_dims=4096,
    num_heads=32,
    dim_per_head=128,
    ffn_use_gated_activation=False,
)

XXL_SHALLOW = ModelSpec(
    num_layers=20,
    model_dims=3072,
    hidden_dims=8192,
    num_heads=24,
    dim_per_head=128,
    ffn_use_gated_activation=False,
)

XXL_SHALLOW_8 = ModelSpec(
    num_layers=8,
    model_dims=3072,
    hidden_dims=8192,
    num_heads=24,
    dim_per_head=128,
    ffn_use_gated_activation=False,
)

XXL_SHALLOW_10 = ModelSpec(
    num_layers=10,
    model_dims=3072,
    hidden_dims=8192,
    num_heads=24,
    dim_per_head=128,
    ffn_use_gated_activation=False,
)

XXL_SHALLOWEST = ModelSpec(
    num_layers=12,
    model_dims=3072,
    hidden_dims=8192,
    num_heads=24,
    dim_per_head=128,
    ffn_use_gated_activation=False,
)

XXL_SHALLOWEST_WIDE = ModelSpec(
    num_layers=12,
    model_dims=4096,
    hidden_dims=12288,
    num_heads=32,
    dim_per_head=128,
    ffn_use_gated_activation=False,
)


# ---------------------------------------------------------------------------
# TokensConfig — input/output token descriptors
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True, kw_only=True)
class TokensConfig:
  """Describes an SS, MLM or SS2Vec tokens."""

  key: str = 'embeddings'
  codebook_size: int = -1
  step: float | None = None # step used in the CFG discretization
  rvq_levels: int = -1
  rvq_truncation_level: int = -1
  quantizer: str | None = None
  num_extra_tokens: int = NUM_RESERVED_TOKENS  # Doesn't include dropout token.
  frame_rate: float = -1
  dropout_prob: float | None = None
  embedding_size: int = -1
  cfg_scale_keys: list[str] | None = None # If the token represents a CFG value
  cfg_min: float = -1.0  # CFG scale of token 0 (CFG = cfg_min + step * token)

  @property
  def dimension(self) -> int:
    return self.rvq_truncation_level

  @property
  def vocab_size(self) -> int | None:
    total_size = (
        self.codebook_size * self.rvq_truncation_level + self.num_extra_tokens
    )
    if self.dropout_prob is not None:
      total_size += 1  # 1 more token for the dropout token.
    return total_size

  @property
  def per_rvq_vocab_size(self) -> int | None:
    # This method is used for the target vocabulary which uses a
    # multi-categorical distributions (one softmax per rvq level).
    total_size = self.codebook_size + self.num_extra_tokens
    if self.dropout_prob is not None:
      total_size += 1  # 1 more token for the dropout token.
    return total_size

  @property
  def token_offset(self) -> int:
    """Offset from a raw token value to its embedding row within a channel.

    Row `num_extra_tokens` is the mask/dropout token when `dropout_prob` is
    set, so raw tokens start one row later; inputs without dropout (e.g. CFG
    scale tokens) start at `num_extra_tokens`.
    """
    return self.num_extra_tokens + (1 if self.dropout_prob is not None else 0)


# ---------------------------------------------------------------------------
# Token constants
# ---------------------------------------------------------------------------

TOKEN_DROPOUT_PROB = 0.15

# Notes conditioning (128 ints). Each slot represents the state of
# the corresponding pitch (0-127). The state can be:
#   -1: means the pitch is masked out.
#    0: means the pitch is off.
#    1: means the pitch is on, but it's not the first time.
#    2: means the pitch is on for the first time (i.e., onset).
#    3: means the pitch is on (model has freedom to play it as onset or continuation).
PIANOROLL_WITH_ONSETS = TokensConfig(
    key='pianoroll_with_onsets_tokens',
    codebook_size=4,
    rvq_levels=128,
    rvq_truncation_level=128,
    frame_rate=25,
    dropout_prob=TOKEN_DROPOUT_PROB,
)

# Drums conditioning (1 int).
#   -1: means masked
#    0: no drum
#    1: play drum
DRUM_PIANOROLL = TokensConfig(
    key='drum_pianoroll_tokens',
    codebook_size=2,
    rvq_levels=1,
    rvq_truncation_level=1,
    frame_rate=25,
    dropout_prob=TOKEN_DROPOUT_PROB,
)

# CFG scales. Values are assumed to be in the range [-1.0, 7.0].
CFG_CONDITIONING_MUSICCOCA_NOTES = TokensConfig(
    key='cfg_conditioning_tokens',
    codebook_size=41,
    step=0.2,  # step used in the CFG discretization: CFG = -1.0 + step * CFG_codes
    rvq_levels=2,
    rvq_truncation_level=2,
    frame_rate=25,
    dropout_prob=None,
    cfg_scale_keys=['musiccoca', 'notes']
)

# CFG scales. Values in range [-1.0, 7.0].
CFG_CONDITIONING_DRUMS = TokensConfig(
    key='cfg_conditioning_drums_tokens',
    codebook_size=9,
    step=1.0,  # step used in the CFG discretization: CFG = -1.0 + step * CFG_codes
    rvq_levels=1,
    rvq_truncation_level=1,
    frame_rate=25,
    dropout_prob=None,
    cfg_scale_keys=['drums']
)

SPECTROSTREAM = TokensConfig(
    key='spectrostream_tokens',
    codebook_size=1024,
    rvq_levels=64,
    rvq_truncation_level=12,
    frame_rate=25,
)

# SpectroStream tokens (codebook indices, per RVQ level) of silent audio.
SILENT_SPECTROSTREAM_TOKENS = (
    681, 886, 404, 457, 991, 119, 1023, 35, 48, 121, 200, 6, 610, 299, 1009, 348,
)

SPECTROSTREAM_RVQ16 = TokensConfig(
    key='spectrostream_tokens',
    codebook_size=1024,
    rvq_levels=64,
    rvq_truncation_level=16,
    frame_rate=25,
)

MUSICCOCA_RVQ6 = TokensConfig(
    key='mulan_tokens_25hz',
    dropout_prob=TOKEN_DROPOUT_PROB,
    codebook_size=1024,
    rvq_levels=12,
    rvq_truncation_level=6,
    frame_rate=SPECTROSTREAM.frame_rate,
    embedding_size=768,
)

MUSICCOCA = TokensConfig(
    key='mulan_tokens_25hz',
    dropout_prob=TOKEN_DROPOUT_PROB,
    codebook_size=1024,
    rvq_levels=12,
    rvq_truncation_level=12,
    frame_rate=SPECTROSTREAM.frame_rate,
    embedding_size=768,
)

INPUT_SPECTROSTREAM: TokensConfig = TokensConfig(
    key='input_soundstream_tokens',
    codebook_size=1024,
    rvq_levels=64,
    rvq_truncation_level=8,
    frame_rate=25,
    dropout_prob=TOKEN_DROPOUT_PROB,
)

# Target role. 0=bass, 1=drums, 2=other, 3=bass+drums, 4=bass+other,
# 5=drums+other, 6=bass+drums+other.
ROLE = TokensConfig(
    key='role_tokens',
    codebook_size=7,
    rvq_levels=1,
    rvq_truncation_level=1,
    frame_rate=25,
    dropout_prob=0.2,
)
# Role token value -> name (order baked into MagentaRTA2A checkpoints).
ROLE_NAMES = (
    'bass', 'drums', 'other', 'bass+drums', 'bass+other', 'drums+other',
    'bass+drums+other',
)

# Audio CFG tokens for MagentaRTA2A: CFG = 0.0 + 0.1 * token.
CFG_CONDITIONING_A2A_AUDIO_0TO2 = TokensConfig(
    key='cfg_conditioning_audio_tokens',
    codebook_size=21,  # [0.0, 2.0]
    step=0.1,
    cfg_min=0.0,
    rvq_levels=1,
    rvq_truncation_level=1,
    frame_rate=25,
    cfg_scale_keys=['audio'],
)

# MuLan CFG tokens for MagentaRTA2A:
# CFG = -1.0 + 0.2 * token.
CFG_CONDITIONING_A2A_MUSICCOCA_M1TO4 = TokensConfig(
    key='cfg_conditioning_mulan_tokens',
    codebook_size=26,  # [-1.0, 4.0]
    step=0.2,
    cfg_min=-1.0,
    rvq_levels=1,
    rvq_truncation_level=1,
    frame_rate=25,
    cfg_scale_keys=['musiccoca'],
)

# Role CFG tokens for MagentaRTA2A:
# CFG = -1.0 + 0.2 * token.
CFG_CONDITIONING_A2A_ROLE_M1TO4 = TokensConfig(
    key='cfg_conditioning_role_tokens',
    codebook_size=26,  # [-1.0, 4.0]
    step=0.2,
    cfg_min=-1.0,
    rvq_levels=1,
    rvq_truncation_level=1,
    frame_rate=25,
    cfg_scale_keys=['role'],
)

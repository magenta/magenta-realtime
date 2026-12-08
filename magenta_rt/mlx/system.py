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

"""Magenta RealTime system for streaming audio generation."""

import dataclasses
import functools
import logging
import time

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import sequence_layers.mlx as sl
from safetensors import safe_open

from . import depthformer
from . import spectrostream
from . import model as model_configs
from .spectrostream import encode as ss_encode
from .load_weights import load_weights, quantize_model
from .. import audio
from .. import musiccoca
from .. import paths
from ..config import (
    DRUM_PIANOROLL,
    INPUT_SPECTROSTREAM,
    MUSICCOCA,
    PIANOROLL_WITH_ONSETS,
    ROLE,
    ROLE_NAMES,
    SILENT_SPECTROSTREAM_TOKENS,
)


logger = logging.getLogger(__name__)

NUM_RESERVED_TOKENS = 6


def discretize_cfg(
    value: float, step: float, max_bin: int, min_value: float = -1.0
) -> int:
  """Map a CFG scale to a discrete conditioning token index.

  Used by the in-process generate path. The exported ``.mlxfn`` bins the same
  scales with the equivalent MLX ops in ``_discretize_cfg_token()``
  (``mlx/export.py``), and the C++ runtime now feeds raw float scales to that
  exported function rather than binning them itself (the old C++
  ``discretize_cfg()`` has been removed). The two implementations agree except
  at exact bin boundaries, where float32 (mlxfn) vs float64 (here) rounding can
  differ by one bin.

  Args:
    value: CFG scale; clamped to [min_value, min_value + step * max_bin].
    step: Quantization step (0.2 for musiccoca/notes, 1.0 for drums, TBD for audio).
    max_bin: Largest valid token index (40 for musiccoca/notes, 8 for drums, TBD for audio).
    min_value: CFG scale of token 0 (TokensConfig.cfg_min).

  Returns:
    Token index in [0, max_bin].
  """
  max_value = min_value + step * max_bin
  clamped = max(min_value, min(max_value, value))
  bin_index = int(round((clamped - min_value) / step))
  return max(0, min(max_bin, bin_index))


def _float_samples_to_int16(samples: mx.array, gain: float = 0.5) -> mx.array:
  # Gain is applied to reduce potential clipping artifacts when converting from
  # float to int16. Similar logic is used here for Lyria RT model export.
  samples = mx.clip(gain * samples, -1, 1)
  samples = mx.round((mx.iinfo(mx.int16).max + 0.5) * samples - 0.5)
  return samples.astype(mx.int16)


def convert_from_unique_codes(
    tokens: mx.array, codebook_size: int = 1024
) -> mx.array:
  """Transforms Depthformer's unique indexing scheme to non-unique indices.

  This should invert the result of convert_to_unique_codes.

  Args:
    tokens: Array of tokens using the unique indexing scheme.
    codebook_size: Size of the codebook.

  Returns:
    Array of tokens using the non-unique indexing scheme.
  """
  if codebook_size < NUM_RESERVED_TOKENS:
    raise ValueError(
        'Codebook size must be at least common.NUM_RESERVED_TOKENS.'
    )
  return (tokens - NUM_RESERVED_TOKENS) % codebook_size


class MagentaRTSampler(sl.SerialCombinatorMixin, sl.Emitting):
  """Streaming system that samples from a depthformer and decodes SpectroStream."""

  @dataclasses.dataclass(frozen=True)
  class Config(sl.SequenceLayerConfig):
    """Config for MagentaRTSampler."""

    depthformer: depthformer.EncoderDecoder.Config
    spectrostream: spectrostream.SpectroStream.Config

    # Sampler inputs:
    mask_token_id: int = NUM_RESERVED_TOKENS

    # Sampler outputs:
    int16_outputs: bool = True

    name: str | None = None

    def make(self) -> 'MagentaRTSampler':
      return MagentaRTSampler(self)

  def __init__(self, cfg: Config):
    super().__init__()
    self.cfg = cfg

    self.depthformer = cfg.depthformer.make()
    self.spectrostream = spectrostream.SpectroStream(cfg.spectrostream)
    assert self.spectrostream.quantizer is not None
    output_codebooks = self.depthformer.decoder.config.num_codebooks
    output_channels = (
        self.spectrostream.embeddings_to_waveform_layer.get_output_shape((
            self.spectrostream.config.num_features,
        ))
    )
    output_dtype = self.spectrostream.config.compute_dtype

    self.layers = [
        self.depthformer.get_sampler_sequence_layer(),
        sl.Lambda.Config(
            functools.partial(
                convert_from_unique_codes,
                codebook_size=cfg.spectrostream.quantizer.num_embeddings,
            ),
            expected_input_spec=sl.ShapeDType((output_codebooks,), mx.int32),
            mask_required=False,
        ).make(),
        self.spectrostream.quantizer.codes_to_embeddings_layer,
        self.spectrostream.embeddings_to_waveform_layer,
        sl.Lambda.Config(
            _float_samples_to_int16,
            mask_required=False,
            expected_input_spec=sl.ShapeDType(output_channels, output_dtype),
        ).make(),
    ]


NotesArray = list[int] | np.ndarray
MagentaRTState = sl.State


# ---------------------------------------------------------------------------
# Checkpoint registry – maps model size names to checkpoint filenames.
# ---------------------------------------------------------------------------

_CHECKPOINT_REGISTRY: dict[str, str] = {
    'mrt2_base': 'mrt2_base.safetensors',
    'mrt2_small': 'mrt2_small.safetensors',
    'mrt3_base': 'mrt3_base.safetensors',
}

_MLXFN_REGISTRY: dict[str, str] = {
    'mrt2_base': 'mrt2_base',
    'mrt2_small': 'mrt2_small',
    'mrt3_base': 'mrt3_base',
}


class MagentaRTSystem:
  """A Magenta RT streaming system that takes inputs (a combination of style,
 notes, drums, audio) and generates audio. This class needs to be
 extended for each input configuration.

  Example:

      mrt = MagentaRTSystem(size='mrt2_base')
      embedding = mrt.embed_style('disco funk')
      wav, state = mrt.generate(style=embedding, frames=25)
  """

  def __init__(
      self,
      size: str = 'mrt2_base',
      style_model: musiccoca.MusicCoCa | None = None,
      checkpoint: str | None = None,
      temperature: float = 1.3,
      top_k: int = 40,
      cfg_scales: dict[str, float] | None = None,
      bits: int | None = 8,
      quantize_group_size: int | None = None,
  ):
    """Initialise the system: build model, load weights, optionally quantize.

    Args:
      size: Model variant name (must be a key in MODEL_REGISTRY).
      style_model: MusicCoCa instance for text/audio → embedding.  If None, a
          default MusicCoCa is created.
      checkpoint: Override checkpoint filename. If None, looked up from size.
      temperature: Sampling temperature.
      top_k: Top-k sampling threshold.
      cfg_scales: Classifier-free guidance scale for the different inputs.
          Standard models need musiccoca, notes, and drums, while A2A models
          need musiccoca and audio.
      bits: Quantization bit width (4 or 8). None means no quantization.
      quantize_group_size: Group size for quantization. If None, defaults to
          32 for 4-bit and 64 for 8-bit.
    """

    self._model = model_configs.get_model_class(size)()
    self._size = size
    self._style_model = style_model or musiccoca.MusicCoCa()

    depthformer_config = self._model.depthformer_config()
    rvq_truncation = self._model.spectrostream.rvq_truncation_level
    spectrostream_config = spectrostream.stft_spectrostream_40ms_generic_48khz_stereo_config(
        rvq_truncation_level=rvq_truncation,
        use_unique_codes=False,
    )
    self._sample_rate = int(spectrostream_config.audio_sample_rate)
    self._sampler = MagentaRTSampler.Config(
        depthformer=depthformer_config,
        spectrostream=spectrostream_config,
        int16_outputs=False,
    ).make()

    # --- Load checkpoint ---
    if checkpoint is None:
      if size not in _CHECKPOINT_REGISTRY:
        raise ValueError(
            f"No default checkpoint for size '{size}'. "
            f"Available: {list(_CHECKPOINT_REGISTRY.keys())}. "
            f"Pass checkpoint= explicitly."
        )
      checkpoint = _CHECKPOINT_REGISTRY[size]

    checkpoint_path = paths.checkpoints_dir() / checkpoint
    logger.info('Loading checkpoint: %s', checkpoint_path)
    load_weights(
        self._sampler, checkpoint_path,
        num_input_channels=self._model.input_num_channels,
    )

    # --- Quantize for performance ---
    if bits and bits < 32:
      if quantize_group_size is None:
        quantize_group_size = 32 if bits == 4 else 64
      logger.info('Quantizing to %d-bit (group_size=%d).', bits, quantize_group_size)
      quantize_model(self._sampler, group_size=quantize_group_size, bits=bits)

    # --- Sampling defaults ---
    self.temperature = temperature
    self.top_k = top_k
    self.cfg_scales = cfg_scales or {
        'musiccoca': 3.0,
        'notes': 1.0,
        'drums': 1.0,
    }

    # --- Derived constants ---
    self._num_channels = sum(
      x.rvq_truncation_level for x in self._model.input_configs
    )

    # --- Warm up ---
    self._warmup()

  def _warmup(self, steps: int = 5):
    """Run a few dummy streaming steps to warm up MLX kernel caches."""
    logger.info('Warming up...')
    t0 = time.time()

    conditioning = {}
    for cfg in self._model.input_configs:
      conditioning[cfg.key] = [-1] * cfg.rvq_truncation_level

    block, constants = self._build_conditioning(conditioning)

    input_spec = sl.ChannelSpec(
        shape=(self._num_channels,), dtype=mx.int32,
    )
    state = self._sampler.get_initial_state(
        1, input_spec, constants=constants, training=False,
    )
    for _ in range(steps):
      y, state, _ = self._sampler.step_with_emits(
          x=block, state=state, constants=constants, training=False,
      )
      mx.eval(y.values)

    logger.info('Warm-up done (%.1fs).', time.time() - t0)

  def embed_style(
      self, text_or_audio: str | audio.Waveform,
      pool_across_time: bool = True,
      use_mapper: bool = False,
      seed: int = 0,
  ) -> musiccoca.StyleEmbedding:
    """Embed text or audio into a style embedding vector."""
    result = self._style_model.embed(
        text_or_audio, pool_across_time, use_mapper, seed
    )
    assert not isinstance(result, list)
    return result

  def tokenize_style(
      self, embedding: musiccoca.StyleEmbedding,
  ) -> musiccoca.StyleTokens:
    """Tokenize a style embedding into RVQ tokens."""
    return self._style_model.tokenize(embedding)

  def _build_conditioning(
      self,
      conditioning: dict[str, list[int] | np.ndarray],
      cfg_scales: dict[str, float] | None = None,
      temperature: float | None = None,
      top_k: int | None = None,
  ) -> tuple[sl.Sequence, dict]:
    """Build the conditioning block and constants dict for streaming.

    Returns:
      (block, constants) where block is the positive conditioning sequence
      and constants contains temperature, top_k, CFG scales, and negative
      conditioning sequences.
    """
    cond_list = []
    offsets = []

    # Merge class defaults with passed overrides
    scales = self.cfg_scales.copy() if self.cfg_scales else {}
    if cfg_scales:
      scales.update(cfg_scales)

    # ---
    for cfg in self._model.input_configs:
      # If the tokens were passed as conditioning
      if cfg.key in conditioning:
        tokens = list(conditioning[cfg.key])

      # If it's CFG
      elif cfg.cfg_scale_keys:
        tokens = []
        for scale_key in cfg.cfg_scale_keys:
          token = discretize_cfg(
            scales.get(scale_key, 3.0),
            cfg.step,
            cfg.codebook_size - 1,
            cfg.cfg_min,
          )
          tokens.append(token)
        
        tokens = tokens[:cfg.rvq_truncation_level]
      
      # Otherwise, use default unconditioned tokens
      else:
        tokens = [-1] * cfg.rvq_truncation_level

      assert len(tokens) == cfg.rvq_truncation_level, (
          f'Expected {cfg.rvq_truncation_level} tokens for {cfg.key},'
          f' got {len(tokens)}'
      )
      cond_list.extend(tokens)
      offsets.extend([cfg.token_offset] * len(tokens))

    # Positive conditioning.
    cond = np.array(cond_list, dtype=np.int32) + np.array(offsets, dtype=np.int32)
    block = sl.Sequence(
        mx.array(cond.reshape(1, 1, -1), dtype=mx.int32),
        mx.array([[True]], dtype=mx.bool_),
    )

    temperature = self.temperature if temperature is None else temperature
    top_k = self.top_k if top_k is None else top_k
    constants = {
        'temperature': mx.array([temperature]),
        'top_k': mx.array([top_k], dtype=mx.int32),
    }
    return block, constants

  def generate(
      self,
      conditioning: dict[str, list[int] | np.ndarray] | None = None,
      cfg_scales: dict[str, float] | None = None,
      temperature: float | None = None,
      top_k: int | None = None,
      frames: int = 25,
      state: MagentaRTState | None = None,
  ) -> tuple[audio.Waveform, MagentaRTState]:
    """Generate audio from style conditioning.

    Args:
      conditioning: Dictionary mapping TokensConfig.key strings to their values
        Values can be lists of integers (tokens) or raw embeddings (e.g. Style)
      cfg_scales: Optional dictionary to override default CFG scales for this call.
          Example: {'musiccoca': 5.0, 'notes': 3.0}
      temperature: Sampling temperature. None falls back to
        ``self.temperature``.
      top_k: Top-k sampling threshold. None falls back to ``self.top_k``.
      frames: Number of frames to generate (25 frames = 1 second at 48kHz).
      state: Streaming state from a previous call. If None, a fresh state is
          created.

    Returns:
      (waveform, state) — a Waveform at 48kHz stereo, and the updated state
      for continuation.
    """
    conditioning = conditioning or {}
    tokenized_conditioning = {}
    
    for key, value in conditioning.items():
      if value is None:
        continue

      # If it's already an array or list of tokens (not float embedding), no need to tokenize
      if isinstance(value, np.ndarray) and value.dtype in (np.float32, np.float64, np.float16, mx.float32, mx.float16, mx.bfloat16):
        pass # Float embedding, needs tokenization
      elif isinstance(value, (list, np.ndarray)):
        tokenized_conditioning[key] = list(value)
        continue

      # Otherwise, get truncation level and tokenize
      cfg = next((c for c in self._model.input_configs if c.key == key), None)
      if cfg is None:
        raise ValueError(f'No config found for key {key}')

      if key == MUSICCOCA.key:
        tokens = self._style_model.tokenize(value).tolist()
      else:
        raise ValueError(
          f"Automatic tokenization for '{key}' is not implemented."
        )

      # Pad or truncate to expected length.
      if len(tokens) < cfg.rvq_truncation_level:
        tokens = tokens + [-1] * (cfg.rvq_truncation_level - len(tokens))
      tokenized_conditioning[key] = tokens[:cfg.rvq_truncation_level]

    # --- Build conditioning ---
    block, constants = self._build_conditioning(
        tokenized_conditioning, cfg_scales, temperature, top_k
    )

    # --- Init state if needed ---
    if state is None:
      init_constants = {}
      input_spec = sl.ChannelSpec(
          shape=(self._num_channels,), dtype=mx.int32,
      )
      state = self._sampler.get_initial_state(
          1, input_spec, constants=init_constants, training=False,
      )

    # --- Streaming generation ---
    results = []
    t0 = time.time()
    for _ in range(frames):
      step_output, state, _ = self._sampler.step_with_emits(
          x=block, state=state, constants=constants, training=False,
      )
      mx.eval(step_output.values)
      results.append(step_output)

    elapsed = time.time() - t0
    ms_per_step = (elapsed / frames) * 1000
    logger.debug(
        'Generated %d frames in %.2fs (%.1f ms/step, %.1f steps/s)',
        frames, elapsed, ms_per_step, frames / elapsed,
    )

    # --- Assemble audio ---
    samples = sl.Sequence.concatenate_sequences(results).values[0]
    samples = np.array(samples)
    # samples shape: [T*1920, 2] (interleaved stereo float32)
    waveform = audio.Waveform(samples.astype(np.float32) / 32768.0, sample_rate=self._sample_rate)

    return waveform, state


class MagentaRTSystemMlxfn:
  """A Magenta RT system that uses an exported .mlxfn for inference.

  Equivalent to MagentaRTSystem but skips Python model construction,
  weight loading, and quantization — all of that is baked into the .mlxfn
  at export time.

  Example::

      mrt = MagentaRTSystemStdMlxfn(size='mrt2_base')
      embedding = mrt.embed_style('disco funk')
      wav, state = mrt.generate(style=embedding, frames=25)
  """

  # The exported mlxfn uses NUM_RESERVED_TOKENS + 1 (dropout token) as offset.
  _TOKEN_OFFSET = NUM_RESERVED_TOKENS + 1

  def __init__(
      self,
      size: str | None = None,
      mlxfn_name: str | None = None,
      style_model: musiccoca.MusicCoCa | None = None,
      temperature: float = 1.3,
      top_k: int = 40,
      cfg_scales: dict[str, float] | None = None,
      dad_alpha: float | None = None,
      warmup_steps: int = 5,
  ):
    """Initialise from an exported .mlxfn model directory.

    Args:
      size: Model registry name, e.g. "mrt2_base" or "mrt3_base".
      style_model: MusicCoCa instance for text/audio → embedding. If None,
          a default MusicCoCa is created.
      temperature: Sampling temperature.
      top_k: Top-k sampling threshold.
      cfg_scales: Classifier-free guidance scale for the different inputs.
          Standard models need musiccoca, notes, and drums, while A2A models
          need musiccoca and audio.
      dad_alpha: Per-frame distance-aware dropout alpha for temporal
          self-attention. Only used by models exported with `--dad-alpha`.
          If None, the model's `temporal_dropout_alpha` is used.
      warmup_steps: Number of warmup inference steps.
    """
    model_name = size or paths.DEFAULT_MODEL_NAME

    if mlxfn_name is None:
      if model_name not in _MLXFN_REGISTRY:
        raise ValueError(
            f'No .mlxfn export registered for {model_name!r}; known: '
            f'{sorted(_MLXFN_REGISTRY)}')
      mlxfn_name = _MLXFN_REGISTRY[model_name]
    mlxfn_path = str(paths.models_dir() / mlxfn_name / f'{mlxfn_name}.mlxfn')
    state_path = str(paths.models_dir() / mlxfn_name / f'{mlxfn_name}_state.safetensors')

    # --- Load exported function + state ---
    logger.info('Loading mlxfn: %s', mlxfn_path)
    self._fn = mx.import_function(mlxfn_path)

    state_dict = mx.load(state_path)

    # --- Read metadata ---
    try:
      with safe_open(state_path, framework="numpy") as f:
        self.metadata = f.metadata() or {}
    except Exception as e:
      logger.warning('Could not read metadata from %s: %s', state_path, e)
      self.metadata = {}

    self._initial_state = []
    for i in range(len(state_dict)):
      key = f'state_{i}'
      if key not in state_dict:
        break
      self._initial_state.append(state_dict[key])
    mx.eval(self._initial_state)
    logger.info('Loaded %d state arrays', len(self._initial_state))

    # --- Style model ---
    self._style_model = style_model or musiccoca.MusicCoCa()

    # --- Conditioning layout ---
    model_instance = model_configs.get_model_class(model_name)()
    self.input_configs = model_instance.input_configs
    self._rvq_depth = model_instance.target_tokens_config.rvq_truncation_level

    # --- Sampling parameters ---
    self.temperature = temperature
    self.top_k = top_k
    if dad_alpha is None:
      dad_alpha = getattr(model_instance, 'temporal_dropout_alpha', None)
    self.dad_alpha = 1.0 if dad_alpha is None else dad_alpha
    self.cfg_scales = cfg_scales or {
        'musiccoca': 3.0,
        'notes': 1.0,
        'drums': 1.0,
    }

    self._sample_rate = 48_000

    # --- Detect extra outputs from the exported function ---
    self._output_tokens = self.metadata.get('output_tokens', 'false').lower() == 'true'
    # Number of non-state outputs: audio is always first; tokens follow if enabled.
    self._num_extra_outputs = 1 + int(self._output_tokens)

    # --- Warm up ---
    self._warmup(warmup_steps)

  def _warmup(self, steps: int = 5):
    """Run a few dummy steps to warm up MLX kernel caches."""
    logger.info('Warming up (%d steps)...', steps)
    t0 = time.time()
    
    conditioning = {}
    for cfg in self.input_configs:
      conditioning[cfg.key] = [-1] * cfg.rvq_truncation_level
      
    args = self._build_mlxfn_args(conditioning)
    state = list(self._initial_state)
    for _ in range(steps):
      outputs = self._fn(args + state)
      mx.eval(outputs)
      state = list(outputs[self._num_extra_outputs:])
    logger.info('Warm-up done (%.1fs).', time.time() - t0)

  def embed_style(
      self, text_or_audio: str | audio.Waveform,
      pool_across_time: bool = True,
      use_mapper: bool = False,
      seed: int = 0,
  ) -> musiccoca.StyleEmbedding:
    """Embed text or audio into a style embedding vector."""
    result = self._style_model.embed(
        text_or_audio, pool_across_time, use_mapper, seed
    )
    assert not isinstance(result, list)
    return result

  def tokenize_style(
      self, embedding: musiccoca.StyleEmbedding,
  ) -> musiccoca.StyleTokens:
    """Tokenize a style embedding into RVQ tokens."""
    return self._style_model.tokenize(embedding)

  def _build_mlxfn_args(
      self,
      conditioning: dict[str, list[int] | np.ndarray],
      cfg_scales: dict[str, float] | None = None,
      temperature: float | None = None,
      top_k: int | None = None,
  ) -> list[mx.array]:
    """Build the flat arg list expected by the exported mlxfn.

    Returns:
      List of mx.array arguments (without state — caller appends that).
    """
    
    cond_list = []
    tokenized_conditioning = {}

    for cfg in self.input_configs:
      if cfg.cfg_scale_keys:
        continue # CFG scales are not discretized in cond array for mlxfn
      elif cfg.key in conditioning:
        tokens = list(conditioning[cfg.key])
      else:
        tokens = [-1] * cfg.rvq_truncation_level # default
        
      assert len(tokens) == cfg.rvq_truncation_level, (
          f'Expected {cfg.rvq_truncation_level} tokens for {cfg.key},'
          f' got {len(tokens)}'
      )
      tokenized_conditioning[cfg.key] = tokens
      cond_list.extend(tokens)
      
    cond = np.array(cond_list, dtype=np.int32) + self._TOKEN_OFFSET
    cond_array = mx.array(cond.reshape(1, 1, -1), dtype=mx.int32)

    scales = self.cfg_scales.copy() if self.cfg_scales else {}
    if cfg_scales:
      scales.update(cfg_scales)
    
    temperature = self.temperature if temperature is None else temperature
    top_k = self.top_k if top_k is None else top_k

    return self._build_graph_args(
        cond_array, tokenized_conditioning, scales, temperature, top_k
    )

  def _build_graph_args(
      self,
      cond_array: mx.array,
      tokenized: dict[str, list[int]],
      scales: dict[str, float],
      temperature: float,
      top_k: int,
  ) -> list[mx.array]:
    raise NotImplementedError("Subclasses must implement _build_graph_args")

  def generate(
      self,
      conditioning: dict[str, list[int] | np.ndarray] | None = None,
      cfg_scales: dict[str, float] | None = None,
      temperature: float | None = None,
      top_k: int | None = None,
      frames: int = 25,
      state: list[mx.array] | None = None,
  ) -> tuple[audio.Waveform, list[mx.array]]:
    
    conditioning = conditioning or {}
    tokenized_conditioning = {}
    
    for key, value in conditioning.items():
      if value is None:
        continue

      if isinstance(value, np.ndarray) and value.dtype in (np.float32, np.float64, np.float16, mx.float32, mx.float16, mx.bfloat16):
        pass # Float embedding, needs tokenization
      elif isinstance(value, (list, np.ndarray)):
        tokenized_conditioning[key] = list(value)
        continue

      cfg = next((c for c in self.input_configs if c.key == key), None)
      if cfg is None:
        raise ValueError(f'No config found for key {key}')

      if key == MUSICCOCA.key:
        tokens = self._style_model.tokenize(value).tolist()
      else:
        raise ValueError(f"Automatic tokenization for '{key}' is not implemented.")
        
      if len(tokens) < cfg.rvq_truncation_level:
        tokens = tokens + [-1] * (cfg.rvq_truncation_level - len(tokens))
      tokenized_conditioning[key] = tokens[:cfg.rvq_truncation_level]

    args = self._build_mlxfn_args(
        tokenized_conditioning, cfg_scales, temperature, top_k
    )

    # --- Init state if needed ---
    if state is None:
      state = list(self._initial_state)

    # --- Streaming generation ---
    audio_frames = []
    t0 = time.time()
    for _ in range(frames):
      outputs = self._fn(args + state)
      mx.eval(outputs)
      audio_frames.append(np.array(outputs[0]))  # (1, 2, 1920)
      state = list(outputs[self._num_extra_outputs:])

    elapsed = time.time() - t0
    ms_per_step = (elapsed / frames) * 1000
    logger.debug(
        'Generated %d frames in %.2fs (%.1f ms/step, %.1f steps/s)',
        frames, elapsed, ms_per_step, frames / elapsed,
    )

    # --- Assemble audio ---
    # Each frame is (1, 2, T), concatenate along time axis
    all_audio = np.concatenate(audio_frames, axis=-1)  # (1, 2, total_samples)
    samples = all_audio[0].T  # (total_samples, 2)

    waveform = audio.Waveform(
        samples.astype(np.float32) / 32768.0,
        sample_rate=self._sample_rate,
    )
    return waveform, state


class MagentaRTSystemStdMlxfn(MagentaRTSystemMlxfn):
  """Standard Magenta RT .mlxfn wrapper (musiccoca, notes, drums)."""
  def _build_graph_args(
      self,
      cond_array: mx.array,
      tokenized: dict[str, list[int]],
      scales: dict[str, float],
      temperature: float,
      top_k: int,
  ) -> list[mx.array]:
    """
    The exported function signature is:
        fn([cond, temperature, top_k, cfg_musiccoca, cfg_notes, cfg_drums,
            neg_musiccoca, neg_notes, forced_tokens, *state])
    where only the first `signature_num_negative_inputs` negatives are present.
    """
    style_tokens = tokenized.get(MUSICCOCA.key, [])
    notes_tokens = tokenized.get(PIANOROLL_WITH_ONSETS.key, [])
    drums_tokens = tokenized.get(DRUM_PIANOROLL.key, [])
    
    masked_style = [-1] * len(style_tokens)
    meg_musiccoca = np.array(masked_style + notes_tokens + drums_tokens, dtype=np.int32) + self._TOKEN_OFFSET
    meg_musiccoca_array = mx.array(meg_musiccoca.reshape(1, 1, -1), dtype=mx.int32)

    masked_notes = [-1] * len(notes_tokens)
    neg_n = np.array(style_tokens + masked_notes + drums_tokens, dtype=np.int32) + self._TOKEN_OFFSET
    neg_n_array = mx.array(neg_n.reshape(1, 1, -1), dtype=mx.int32)

    cfg_musiccoca = scales.get('musiccoca', 3.0)
    cfg_notes = scales.get('notes', 1.0)
    cfg_drums = scales.get('drums', 1.0)

    args = [
        cond_array,
        mx.array([temperature]),
        mx.array([top_k], dtype=mx.int32),
        mx.array([cfg_musiccoca]),
        mx.array([cfg_notes]),
        mx.array([cfg_drums]),
    ]
    # Negatives follow the export's cfg_keys order: musiccoca, notes.
    signature_num_negative_inputs = int(self.metadata.get("signature_num_negative_inputs", 2))  # Default 2
    args.extend([meg_musiccoca_array, neg_n_array][:signature_num_negative_inputs])
    args.append(mx.full((1, self._rvq_depth), -1, dtype=mx.int32))  # forced_tokens (sentinel = use sampled)
    return args


@dataclasses.dataclass
class A2AStreamState:
  """Streaming state carried between `MagentaRTSystemA2AMlxfn.generate` calls."""

  model_state: list[mx.array]
  # SpectroStream step-encoder state; created on the first waveform input.
  encoder_state: list[mx.array] | None = None
  # Input samples (48 kHz stereo) that did not fill a whole frame yet.
  pending_samples: np.ndarray | None = None
  # The step encoder emits frame N's tokens at step N + 1, so its first output
  # is discarded.
  encoder_primed: bool = False
  frames_generated: int = 0


class MagentaRTSystemA2AMlxfn(MagentaRTSystemMlxfn):
  """A2A Magenta RT .mlxfn wrapper (musiccoca, audio, role).

  Example::

      mrt = MagentaRTSystemA2AMlxfn(size='mrt3_base')
      style = mrt.embed_style('flute', use_mapper=True)
      state = None
      for chunk in chunks:  # audio.Waveform chunks at 48 kHz
        wav, state = mrt.generate(chunk, style=style, role='bass', state=state)
  """

  _encoder: tuple | None = None

  def generate(
      self,
      input_audio: audio.Waveform | np.ndarray | None = None,
      style: musiccoca.StyleEmbedding | np.ndarray | list[int] | None = None,
      role: str | None = None,
      cfg_scales: dict[str, float] | None = None,
      temperature: float | None = None,
      top_k: int | None = None,
      frames: int | None = None,
      style_rvq_levels: int | None = 6,
      forced_silence_sec: float = 0.0,
      state: A2AStreamState | None = None,
  ) -> tuple[audio.Waveform, A2AStreamState]:
    """Generates accompaniment audio, one 40 ms frame per input frame.

    Args:
      input_audio: Input to accompany: a 48 kHz `audio.Waveform` (encoded on
          the fly; any length, leftover samples carry over in `state`), or
          SpectroStream tokens of shape (num_frames, num_rvq). None generates
          `frames` frames with the audio input masked.
      style: MusicCoCa style embedding (e.g. from `embed_style`) or tokens.
          None masks the style input.
      role: Target role, one of `config.ROLE_NAMES`. None masks it.
      cfg_scales: Overrides for the instance CFG scales (musiccoca, audio,
          role).
      temperature: Overrides the instance sampling temperature.
      top_k: Overrides the instance top-k.
      frames: Number of frames to generate; only valid without `input_audio`.
      style_rvq_levels: Style RVQ levels to keep (the rest are masked). None
          keeps all.
      forced_silence_sec: Output is forced to silence for this long at the
          start of the stream (counted across calls).
      state: State from the previous call; None starts a new stream.

    Returns:
      (waveform, state). The waveform has one 1920-sample frame per input
      frame. With waveform input, frames lag the input by one frame (40 ms),
      the step encoder's delay.
    """
    state = (A2AStreamState(model_state=list(self._initial_state))
             if state is None else dataclasses.replace(state))
    audio_rvq = INPUT_SPECTROSTREAM.rvq_truncation_level

    if input_audio is None:
      if frames is None:
        raise ValueError('Pass input_audio or frames.')
      ss_tokens = np.full((frames, audio_rvq), -1, dtype=np.int64)
    elif frames is not None:
      raise ValueError('frames is determined by input_audio; do not pass both.')
    elif isinstance(input_audio, audio.Waveform):
      ss_tokens = self._encode_stream(input_audio, state)
    else:
      ss_tokens = np.asarray(input_audio)

    conditioning = {
        MUSICCOCA.key: self._style_tokens(style, style_rvq_levels),
        ROLE.key: [-1] if role is None else [ROLE_NAMES.index(role)],
    }
    forced_frames = int(round(forced_silence_sec * ss_encode.SAMPLE_RATE
                              / ss_encode.FRAME_SAMPLES))
    silence = (mx.array(SILENT_SPECTROSTREAM_TOKENS[:self._rvq_depth])
               + mx.arange(self._rvq_depth) * 1024
               + NUM_RESERVED_TOKENS)[None]

    audio_frames = []
    for tokens in ss_tokens:
      conditioning[INPUT_SPECTROSTREAM.key] = [int(t) for t in tokens[:audio_rvq]]
      args = self._build_mlxfn_args(conditioning, cfg_scales, temperature, top_k)
      if state.frames_generated < forced_frames:
        args[-1] = silence
      outputs = self._fn(args + state.model_state)
      mx.eval(outputs)
      audio_frames.append(np.array(outputs[0]))  # (1, 2, 1920) int16
      state.model_state = list(outputs[self._num_extra_outputs:])
      state.frames_generated += 1

    if audio_frames:
      samples = np.concatenate(audio_frames, axis=-1)[0].T  # (samples, 2)
    else:
      samples = np.zeros((0, 2))
    waveform = audio.Waveform(
        samples.astype(np.float32) / 32768.0, sample_rate=self._sample_rate,
    )
    return waveform, state

  def _style_tokens(self, style, style_rvq_levels: int | None) -> list[int]:
    """Style embedding or tokens -> MusicCoCa token list with masking."""
    num_rvq = MUSICCOCA.rvq_truncation_level
    if style is None:
      return [-1] * num_rvq
    if isinstance(style, np.ndarray) and np.issubdtype(style.dtype, np.floating):
      tokens = self._style_model.tokenize(style).tolist()
    else:
      tokens = [int(t) for t in style]
    tokens = (tokens + [-1] * num_rvq)[:num_rvq]
    if style_rvq_levels is not None:
      tokens[style_rvq_levels:] = [-1] * (num_rvq - style_rvq_levels)
    return tokens

  def _encode_stream(
      self, wav: audio.Waveform, state: A2AStreamState,
  ) -> np.ndarray:
    """Encodes whole frames of `wav` (plus carried-over samples) to input tokens."""
    if wav.sample_rate != ss_encode.SAMPLE_RATE:
      raise ValueError(
          f'input_audio must be {ss_encode.SAMPLE_RATE} Hz, got'
          f' {wav.sample_rate} Hz; resample the whole track first (e.g. with'
          ' magenta_rt.mlx.spectrostream.encode.load_audio).'
      )
    samples = wav.as_stereo().samples.astype(np.float32)
    if state.pending_samples is not None:
      samples = np.concatenate([state.pending_samples, samples])
    num_frames = samples.shape[0] // ss_encode.FRAME_SAMPLES
    state.pending_samples = samples[num_frames * ss_encode.FRAME_SAMPLES:]

    if self._encoder is None:
      self._encoder = ss_encode.load_step_encoder()
    encoder_fn, initial_state = self._encoder
    if state.encoder_state is None:
      state.encoder_state = list(initial_state)

    tokens = []
    for i in range(num_frames):
      chunk = samples[i * ss_encode.FRAME_SAMPLES:(i + 1) * ss_encode.FRAME_SAMPLES]
      codes, state.encoder_state = ss_encode.encode_step(
          chunk, encoder_fn, state.encoder_state)
      if state.encoder_primed:
        tokens.append(codes)
      else:
        state.encoder_primed = True
    audio_rvq = INPUT_SPECTROSTREAM.rvq_truncation_level
    if not tokens:
      return np.zeros((0, audio_rvq), dtype=np.int64)
    return np.stack(tokens)[:, :audio_rvq].astype(np.int64)

  def _build_graph_args(
      self,
      cond_array: mx.array,
      tokenized: dict[str, list[int]],
      scales: dict[str, float],
      temperature: float,
      top_k: int,
  ) -> list[mx.array]:
    style_tokens = tokenized.get(MUSICCOCA.key, [])
    audio_tokens = tokenized.get(INPUT_SPECTROSTREAM.key, [])
    role_tokens = tokenized.get(ROLE.key, [])

    masked_style = [-1] * len(style_tokens)
    meg_musiccoca = np.array(masked_style + audio_tokens + role_tokens, dtype=np.int32) + self._TOKEN_OFFSET
    meg_musiccoca_array = mx.array(meg_musiccoca.reshape(1, 1, -1), dtype=mx.int32)

    masked_audio = [-1] * len(audio_tokens)
    neg_audio = np.array(style_tokens + masked_audio + role_tokens, dtype=np.int32) + self._TOKEN_OFFSET
    neg_audio_array = mx.array(neg_audio.reshape(1, 1, -1), dtype=mx.int32)

    cfg_musiccoca = scales.get('musiccoca', 3.0)
    cfg_audio = scales.get('audio', 1.0)
    cfg_role = scales.get('role', 2.0)

    args = [
        cond_array,
        mx.array([temperature]),
        mx.array([top_k], dtype=mx.int32),
    ]

    # Handle dad_alpha
    signature_has_dad_alpha = self.metadata["signature_has_dad_alpha"].lower() == "true"
    if signature_has_dad_alpha:
        args.append(mx.array([self.dad_alpha], dtype=mx.float32))

    # Handle scales
    signature_num_float_scales = int(self.metadata["signature_num_float_scales"])

    if signature_num_float_scales >= 1:
        args.append(mx.array([cfg_musiccoca]))
    if signature_num_float_scales >= 2:
        args.append(mx.array([cfg_audio]))
    if signature_num_float_scales >= 3:
        args.append(mx.array([cfg_role]))
    if signature_num_float_scales >= 4:
      raise ValueError("Unsupported number of float scales: {}".format(signature_num_float_scales))

    # Handle negatives
    signature_num_negative_inputs = int(self.metadata["signature_num_negative_inputs"])

    if signature_num_negative_inputs >= 1:
        args.append(meg_musiccoca_array)
    if signature_num_negative_inputs >= 2:
        args.append(neg_audio_array)
    if signature_num_negative_inputs >= 3:
        raise ValueError("Unsupported number of negative inputs: {}".format(signature_num_negative_inputs))

    args.append(mx.full((1, self._rvq_depth), -1, dtype=mx.int32))  # forced_tokens (sentinel = use sampled)

    return args

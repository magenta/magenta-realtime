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

"""Encode audio into SpectroStream tokens with the exported step encoder.

Uses the SpectroStream step encoder .mlxfn to encode audio frame-by-frame
(1920 samples per step at 48kHz) into RVQ token arrays.
"""

import logging
from collections.abc import Callable
from pathlib import Path

import librosa
import mlx.core as mx
import numpy as np
import scipy.fft
from scipy.io import wavfile

from magenta_rt import paths

logger = logging.getLogger(__name__)

SAMPLE_RATE = 48_000
FRAME_SAMPLES = 1920  # samples per frame at 48kHz / 25fps
STEP_ENCODER_NAME = "spectrostream_encoder_step"


def load_audio(wav_path: str | Path) -> np.ndarray:
    """Load a WAV file and prepare it for SpectroStream encoding.

    The audio is scaled to float32 [-1, 1], converted to stereo if mono,
    resampled to 48kHz if needed and truncated to a whole number of frames.

    Returns:
        Float32 array of shape (num_samples, 2) in [-1, 1] at 48kHz stereo.
    """
    sample_rate, audio_samples = wavfile.read(wav_path)

    # Scale integer samples to float32 [-1, 1].
    if np.issubdtype(audio_samples.dtype, np.integer):
        dtype_max = np.iinfo(audio_samples.dtype).max
        audio_samples = audio_samples.astype(np.float32) / dtype_max
    else:
        audio_samples = audio_samples.astype(np.float32)

    # Ensure 2D: (num_samples, num_channels).
    if audio_samples.ndim == 1:
        audio_samples = audio_samples[:, np.newaxis]

    # Convert mono to stereo by duplicating.
    if audio_samples.shape[1] == 1:
        audio_samples = np.concatenate(
            [audio_samples, audio_samples], axis=1
        )

    # Resample to 48kHz if needed (FFT-padded librosa resample for consistency
    # with the reference JAX encoder pipeline).
    if sample_rate != SAMPLE_RATE:
        logger.info(
            "Resampling from %dHz to %dHz...", sample_rate, SAMPLE_RATE
        )
        n = audio_samples.shape[0]
        new_n = scipy.fft.next_fast_len(n, real=True)
        padded = np.pad(
            audio_samples,
            pad_width=[(0, new_n - n)] + [(0, 0)] * (audio_samples.ndim - 1),
        )
        ys = librosa.resample(
            padded.T.squeeze(),
            orig_sr=sample_rate,
            target_sr=SAMPLE_RATE,
            res_type="scipy",
        )
        n_samples = int(np.ceil(n * SAMPLE_RATE / sample_rate))
        ys = librosa.util.fix_length(ys, size=n_samples).T
        if ys.ndim == 1:
            ys = ys[:, np.newaxis]
        audio_samples = ys

    # Truncate to a multiple of FRAME_SAMPLES.
    num_frames = audio_samples.shape[0] // FRAME_SAMPLES
    audio_samples = audio_samples[: num_frames * FRAME_SAMPLES]

    return audio_samples.astype(np.float32)


def load_step_encoder(
    encoder_path: str | Path | None = None,
) -> tuple[Callable[[list[mx.array]], list[mx.array]], list[mx.array]]:
    """Load the SpectroStream step encoder .mlxfn and its initial state.

    Args:
        encoder_path: Path to the encoder .mlxfn. Defaults to
            `<spectrostream_dir>/spectrostream_encoder_step.mlxfn`.

    Returns:
        (encoder_fn, initial_state).
    """
    if encoder_path is None:
        encoder_path = paths.spectrostream_dir() / f"{STEP_ENCODER_NAME}.mlxfn"
    encoder_path = str(encoder_path)
    state_path = encoder_path.replace(".mlxfn", "_state.safetensors")

    logger.info("Loading encoder: %s", encoder_path)
    encoder_fn = mx.import_function(encoder_path)

    state_dict = mx.load(state_path)
    initial_state = []
    for i in range(len(state_dict)):
        key = f"state_{i}"
        if key not in state_dict:
            break
        initial_state.append(state_dict[key])
    mx.eval(initial_state)
    logger.info("Loaded %d encoder state arrays", len(initial_state))
    return encoder_fn, initial_state


def encode_step(
    chunk: np.ndarray,
    encoder_fn,
    state: list[mx.array],
) -> tuple[np.ndarray, list[mx.array]]:
    """Runs the step encoder on one (1920, 2) frame.

    Returns:
        (codes, new_state), where codes is the (num_rvq,) token array the
        encoder emits at this step (for the previous frame; see encode_audio).
    """
    # Encoder expects (1, 1920, 2).
    waveform = mx.array(chunk[np.newaxis], dtype=mx.float32)
    outputs = encoder_fn([waveform] + state)
    mx.eval(outputs)
    # outputs[0] = codes (1, 1, num_rvq), rest = new state.
    return np.array(outputs[0])[0, 0], list(outputs[1:])


def encode_audio(
    audio: np.ndarray,
    encoder_fn,
    initial_state: list[mx.array],
) -> np.ndarray:
    """Encode audio into SpectroStream tokens frame-by-frame.

    The step encoder has a 1-frame delay compared to the layer encoder: it
    outputs tokens for frame N at step N+1. To compensate, we feed one extra
    silent trailing frame and discard the first (stale) output so the result
    aligns with the layer encoder's timing.

    Args:
        audio: Float32 array (num_samples, 2) at 48kHz stereo.
        encoder_fn: The imported SpectroStream encoder mlxfn.
        initial_state: List of initial state arrays for the encoder.

    Returns:
        Int64 array of shape (num_frames, num_rvq) with token indices in [0, 1023].
    """
    num_frames = audio.shape[0] // FRAME_SAMPLES
    state = list(initial_state)
    all_tokens = []

    # Feed num_frames + 1 chunks: the original audio plus one trailing silent
    # frame so the encoder flushes the last real frame's tokens.
    for i in range(num_frames + 1):
        if i < num_frames:
            chunk = audio[i * FRAME_SAMPLES : (i + 1) * FRAME_SAMPLES]
        else:
            chunk = np.zeros((FRAME_SAMPLES, 2), dtype=np.float32)
        codes, state = encode_step(chunk, encoder_fn, state)
        all_tokens.append(codes)

    # Drop the first output (stale due to 1-frame delay).
    return np.stack(all_tokens[1:]).astype(np.int64)

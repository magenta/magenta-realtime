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

"""Bit-exact check for the RVQ-truncated SpectroStream encoder export.

`mrt mlx export-spectrostream --encoded-truncation-level N` makes the encoder
compute only the first N RVQ levels. Level i depends only on levels < i, so
the kept codes must equal the first N codes of the full (64-level) export.
This test exports both through the CLI and compares the exported functions
frame by frame (step) and on a clip (layer).
"""

import pathlib
import tempfile
import unittest

import mlx.core as mx
import numpy as np
import numpy.testing as npt

from magenta_rt import paths
from magenta_rt.cli.mlx_commands import export_spectrostream_cmd

# CI checkpoint: mrt2_small.safetensors (downloaded by the CI workflow).
_CI_CHECKPOINT = 'mrt2_small.safetensors'
_TRUNCATION_LEVEL = 12
_SAMPLE_RATE = 48_000
_FRAME_SAMPLES = 1920
_NUM_STEP_FRAMES = 300
_LAYER_SAMPLES = _FRAME_SAMPLES * 100


def _test_audio(num_samples: int) -> np.ndarray:
    """Deterministic stereo audio: tones, a chirp, noise bursts and silence."""
    rng = np.random.default_rng(0)
    t = np.arange(num_samples) / _SAMPLE_RATE
    tones = 0.2 * np.sin(2 * np.pi * 220 * t) + 0.1 * np.sin(2 * np.pi * 1760 * t)
    chirp = 0.2 * np.sin(2 * np.pi * (50 + 4000 * t / t[-1]) * t)
    noise = rng.normal(0, 0.1, num_samples) * (np.sin(2 * np.pi * 0.5 * t) > 0.3)
    left = tones + noise
    right = chirp + 0.5 * noise
    audio = np.stack([left, right], axis=-1)
    # Silent stretch in the middle third.
    audio[num_samples // 3: num_samples // 3 + num_samples // 6] = 0.0
    return audio.astype(np.float32)[None]  # [1, T, 2]


def _export(out_dir: pathlib.Path, name: str, step: bool, num_samples: int,
            level: int | None) -> pathlib.Path:
    output = out_dir / f'{name}.mlxfn'
    export_spectrostream_cmd.callback(
            output=str(output), checkpoint=_CI_CHECKPOINT, num_samples=num_samples,
            step=step, encoded_truncation_level=level)
    return output


def _load_state(mlxfn_path: pathlib.Path) -> list[mx.array]:
    arrays = mx.load(str(mlxfn_path).replace('.mlxfn', '_state.safetensors'))
    return [arrays[f'state_{i}'] for i in range(len(arrays))]


class TestSpectroStreamTruncation(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        checkpoint_path = paths.resolve_checkpoint(_CI_CHECKPOINT)
        if not checkpoint_path.exists():
            raise unittest.SkipTest(f'Checkpoint not found: {checkpoint_path}')
        encoder_path = paths.resolve_encoder_weights()
        if not encoder_path.exists():
            raise unittest.SkipTest(f'Encoder weights not found: {encoder_path}')

        cls._tmp = tempfile.TemporaryDirectory()
        out = pathlib.Path(cls._tmp.name)
        cls.step_full = _export(out, 'step_full', True, _FRAME_SAMPLES, None)
        cls.step_trunc = _export(
            out, 'step_trunc', True, _FRAME_SAMPLES, _TRUNCATION_LEVEL)
        cls.layer_full = _export(out, 'layer_full', False, _LAYER_SAMPLES, None)
        cls.layer_trunc = _export(
            out, 'layer_trunc', False, _LAYER_SAMPLES, _TRUNCATION_LEVEL)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_step_truncated_codes_match_full(self):
        full_fn = mx.import_function(str(self.step_full))
        trunc_fn = mx.import_function(str(self.step_trunc))
        full_state = _load_state(self.step_full)
        trunc_state = _load_state(self.step_trunc)
        self.assertEqual(len(full_state), len(trunc_state))

        audio = _test_audio(_FRAME_SAMPLES * _NUM_STEP_FRAMES)
        level0_codes = set()
        for i in range(_NUM_STEP_FRAMES):
            frame = mx.array(audio[:, i * _FRAME_SAMPLES:(i + 1) * _FRAME_SAMPLES])
            full_out = full_fn(frame, *full_state)
            trunc_out = trunc_fn(frame, *trunc_state)
            mx.eval(full_out, trunc_out)
            full_codes = np.array(full_out[0])
            trunc_codes = np.array(trunc_out[0])
            self.assertEqual(trunc_codes.shape[-1], _TRUNCATION_LEVEL)
            npt.assert_array_equal(
                trunc_codes, full_codes[..., :_TRUNCATION_LEVEL],
                err_msg=f'codes differ at frame {i}')
            level0_codes.add(int(full_codes.reshape(-1)[0]))
            full_state, trunc_state = list(full_out[1:]), list(trunc_out[1:])
            for j, (a, b) in enumerate(zip(full_state, trunc_state)):
                npt.assert_array_equal(
                    np.array(a), np.array(b),
                    err_msg=f'encoder state {j} differs at frame {i}')
        # Guard against a vacuous pass on degenerate (e.g. constant) codes.
        self.assertGreater(len(level0_codes), 10)

    def test_layer_truncated_codes_match_full(self):
        full_fn = mx.import_function(str(self.layer_full))
        trunc_fn = mx.import_function(str(self.layer_trunc))
        audio = mx.array(_test_audio(_LAYER_SAMPLES))
        full_codes = np.array(full_fn(audio)[0])
        trunc_codes = np.array(trunc_fn(audio)[0])
        self.assertEqual(trunc_codes.shape[-1], _TRUNCATION_LEVEL)
        npt.assert_array_equal(trunc_codes, full_codes[..., :_TRUNCATION_LEVEL])


if __name__ == '__main__':
    unittest.main()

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

"""Parity tests: PyTorch backend vs JAX reference (fp32).

Depthformer: uses the same golden data as tests/test_bitlevel_parity.py,
produced by `python scripts/generate_test_reference.py` (JAX,
compute_dtype=float32). JAX's sampled tokens are teacher-forced into the
PyTorch model at every RVQ level and every step. Use `--num-steps 50` to also
cover the temporal attention window (41 frames for mrt2_small) sliding.

SpectroStream decoder: compared directly against the JAX decoder (needs JAX,
which the base install includes).

Usage:
  python scripts/generate_test_reference.py --num-steps 50
  pytest tests/test_torch_parity.py
  MRT_TORCH_TEST_DEVICE=cpu pytest tests/test_torch_parity.py
"""

import os
import unittest
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip('torch')

from magenta_rt import paths  # noqa: E402
from magenta_rt.torch import spectrostream as ss  # noqa: E402
from magenta_rt.torch.depthformer import Depthformer  # noqa: E402

_TESTDATA_DIR = Path(__file__).parent / 'testdata'
_CHECKPOINT_NAME = 'mrt2_small.safetensors'

# Must match scripts/generate_test_reference.py.
_MUSICCOCA = [660, 1016, 295, 206, 857, 841, 391, 857, 619, 70, 401, 22]
_NOTES = [0] * 127 + [1]
_DRUMS = [-1]
_CFG_CONDITIONING = [4, 4, 4]
_NUM_RESERVED_TOKENS = 7

_RTOL = 1e-4  # max |diff| / max |ref|; measured ~1e-6 on CPU and ROCm.


def _rel_err(a, b):
  a = np.asarray(a, np.float64).ravel()
  b = np.asarray(b, np.float64).ravel()
  return np.abs(a - b).max() / (np.abs(b).max() + 1e-12)


def _checkpoint():
  try:
    return paths.resolve_checkpoint(_CHECKPOINT_NAME)
  except Exception:  # pylint: disable=broad-except
    return None


def _num_reference_steps():
  n = 0
  while (_TESTDATA_DIR / f'jax_fp32_step{n + 1}_depth_samples.npy').exists():
    n += 1
  return n


def _device():
  # MRT_TORCH_TEST_DEVICE=cpu forces CPU even when a GPU is present.
  default = 'cuda' if torch.cuda.is_available() else 'cpu'
  return os.environ.get('MRT_TORCH_TEST_DEVICE', default)


@unittest.skipIf(_checkpoint() is None, 'mrt2_small checkpoint not found')
@unittest.skipIf(_num_reference_steps() == 0,
                 'run scripts/generate_test_reference.py first')
class DepthformerParityTest(unittest.TestCase):

  def test_teacher_forced_steps(self):
    from safetensors.numpy import load_file  # pylint: disable=g-import-not-at-top
    model = Depthformer(load_file(str(_checkpoint())), 'mrt2_small',
                        _device(), torch.float32)
    cond = np.concatenate([_MUSICCOCA, _NOTES, _DRUMS, _CFG_CONDITIONING])
    cond = torch.tensor(cond + _NUM_RESERVED_TOKENS)[None].to(_device())
    state = model.init_state(1)
    for step in range(1, _num_reference_steps() + 1):
      ref = {k: np.load(_TESTDATA_DIR / f'jax_fp32_step{step}_{k}.npy')
             for k in ('temporal_inputs', 'temporal_outputs', 'depth_logits',
                       'depth_samples')}
      forced = torch.tensor(ref['depth_samples'].reshape(12, -1)[:, 0])
      rec = {'temporal_inputs': [], 'temporal_outputs': [],
             'depth_logits': []}
      with torch.inference_mode():
        _, state = model.step(state, cond, forced=forced[None].to(_device()),
                              record=rec)
      got_logits = torch.stack(rec['depth_logits']).cpu().numpy()
      with self.subTest(step=step):
        self.assertLess(_rel_err(rec['temporal_inputs'][0].cpu(),
                                 ref['temporal_inputs']), _RTOL)
        self.assertLess(_rel_err(rec['temporal_outputs'][0].cpu(),
                                 ref['temporal_outputs']), _RTOL)
        self.assertLess(_rel_err(got_logits, ref['depth_logits']), _RTOL)
        np.testing.assert_array_equal(
            got_logits.reshape(12, -1).argmax(-1),
            ref['depth_logits'].reshape(12, -1).argmax(-1))


@unittest.skipIf(_checkpoint() is None, 'mrt2_small checkpoint not found')
class SpectroStreamDecoderParityTest(unittest.TestCase):

  def setUp(self):
    from safetensors.numpy import load_file  # pylint: disable=g-import-not-at-top
    self.params = load_file(str(_checkpoint()))
    rng = np.random.default_rng(0)
    self.codes = rng.integers(0, 1024, size=(1, 40, 12)).astype(np.int32)

  def _torch_decode(self, codes, dev):
    q = ss.Quantizer(self.params).to(dev, torch.float32)
    dec = ss.Decoder(self.params).to(dev, torch.float32)
    with torch.inference_mode():
      feats = dec(q(torch.from_numpy(codes).to(dev)))
      feats = feats[:, ss.LOOKAHEAD * ss.TIME_STRIDE:]
      wav = ss.overlap_add(ss.features_to_frames(
          feats, ss.inverse_stft_window(device=dev)))
    return feats.cpu().numpy(), wav.cpu().numpy()

  def test_matches_jax(self):
    jax = pytest.importorskip('jax')
    import flax.traverse_util as flaxtu  # pylint: disable=g-import-not-at-top
    import sequence_layers.jax as sl  # pylint: disable=g-import-not-at-top
    from magenta_rt.jax import spectrostream  # pylint: disable=g-import-not-at-top

    model = spectrostream.stft_spectrostream_40ms_generic_48khz_stereo_config(
        rvq_truncation_level=12, use_unique_codes=False).make()
    params = flaxtu.unflatten_dict({
        tuple(k.split('/')[2:]): v for k, v in self.params.items()
        if k.startswith('params/soundstream/')})

    def run(m, codes):
      emb = m.quantizer.codes_to_embeddings(codes, use_gather=False)
      feats = m.decoder.layer(emb, training=False)
      return feats.values, m.inverse_stft.layer(feats, training=False).values

    ref_feats, ref_wav = jax.jit(lambda v, c: model.apply(v, c, method=run))(
        {'params': params}, sl.Sequence.from_values(self.codes))
    feats, wav = self._torch_decode(self.codes, _device())
    self.assertEqual(feats.shape, ref_feats.shape)
    self.assertEqual(wav.shape, ref_wav.shape)
    self.assertLess(_rel_err(feats, ref_feats), 1e-4)
    self.assertLess(_rel_err(wav, ref_wav), 1e-3)

  def test_windowed_decode_matches_full(self):
    """The streaming engine's 16-frame re-decode window is near-exact."""
    full, _ = self._torch_decode(self.codes, _device())
    window, _ = self._torch_decode(self.codes[:, -16:], _device())
    self.assertLess(_rel_err(window[:, -4:], full[:, -4:]), 1e-4)


if __name__ == '__main__':
  unittest.main()

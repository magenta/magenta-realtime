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

"""Export -> import round-trip parity for weights built from transposed numpy.

``mx.export_function`` serializes captured constants without their strides,
and since mlx 0.32 ``mx.array(<non-C-contiguous numpy>)`` keeps numpy's
strides. Our weight loaders build kernels from transposed numpy views, so
``export.make_arrays_contiguous`` must run before export.

Usage:
  pytest tests/test_export_roundtrip.py
"""

import os
import tempfile
import unittest

import mlx.core as mx
import mlx.nn as nn
import numpy as np

import sequence_layers.mlx as sl
from magenta_rt.mlx import export
from magenta_rt.mlx import load_weights


class _LoaderStyleModule(nn.Module):
  """Holds weights the way our loaders create them (transposed numpy)."""

  def __init__(self, rng):
    super().__init__()
    k_hwio = rng.standard_normal((3, 3, 8, 16)).astype(np.float32)
    self.conv_kernel = mx.array(np.array(np.transpose(k_hwio, (3, 0, 1, 2))))
    dense_io = rng.standard_normal((16, 4)).astype(np.float32)
    self.dense_weight = mx.array(dense_io.T)
    scale = rng.standard_normal((4, 4)).astype(np.float32)
    self._scale = mx.array(scale.T)

  def __call__(self, x):
    y = mx.conv2d(x, self.conv_kernel)
    y = y @ self.dense_weight.T
    return y @ self._scale


class ExportRoundTripTest(unittest.TestCase):

  def test_make_arrays_contiguous_gives_exact_round_trip(self):
    rng = np.random.default_rng(0)
    module = _LoaderStyleModule(rng)
    x = mx.array(rng.standard_normal((1, 10, 10, 8)).astype(np.float32))
    expected = np.array(module(x))

    export.make_arrays_contiguous(module)
    np.testing.assert_array_equal(np.array(module(x)), expected)

    with tempfile.TemporaryDirectory() as tmp:
      path = os.path.join(tmp, "roundtrip.mlxfn")
      mx.export_function(path, module, x)
      actual = np.array(mx.import_function(path)(x)[0])

    np.testing.assert_array_equal(actual, expected)

  def test_materialize_deferred_initializes_lazy_layers_and_constants(self):
    def _build():
      dense = sl.Dense.Config(features=4).make()
      cond = sl.Conditioning.Config(
          conditioning_name="cond",
          projection=sl.Conditioning.Projection.LINEAR,
          combination=sl.Conditioning.Combination.ADD,
      ).make()
      return sl.Serial.Config(layers=[dense.config, cond.config]).make()

    input_spec = sl.ChannelSpec(shape=(32,), dtype=mx.float32)
    constants = {"cond": mx.ones((2, 8), dtype=mx.float32)}

    # Negative control: without materialize_deferred, lazy submodules stay None
    # and quantize_model leaves 0 QuantizedLinear layers.
    unmaterialized = _build()
    self.assertIsNone(unmaterialized.layers[0].linear)
    load_weights.quantize_model(unmaterialized, group_size=32, bits=8)
    self.assertIsNone(unmaterialized.layers[0].linear)

    # Materializing runs a dummy 1-frame step with constants and populates all
    # deferred submodules so weight loading and quantization see real weights.
    materialized = _build()
    load_weights.materialize_deferred(
        materialized,
        batch_size=2,
        input_spec=input_spec,
        constants=constants,
    )
    self.assertIsInstance(materialized.layers[0].linear, nn.Linear)
    self.assertEqual(materialized.layers[0].linear.weight.shape, (4, 32))
    load_weights.quantize_model(materialized, group_size=32, bits=8)
    self.assertIsInstance(materialized.layers[0].linear, nn.QuantizedLinear)


if __name__ == "__main__":
  unittest.main()

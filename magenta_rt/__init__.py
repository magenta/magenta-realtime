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

"""Magenta RealTime — real-time streaming audio generation."""

__version__ = "3.0.0"
__all__ = ["MagentaRTJax", "MagentaRTMlx", "MagentaRTStdMlxfn", "MagentaRTA2AMlxfn",
           "MagentaRTTorch"]


def __getattr__(name):
  if name == "MagentaRTJax":
    try:
      from magenta_rt.jax.system import MagentaRTSystem
    except ImportError as e:
      raise ImportError(
          "MagentaRTJax requires JAX dependencies. "
          "Install them with: pip install magenta-rt[jax]"
      ) from e
    return MagentaRTSystem
  if name == "MagentaRTMlx":
    try:
      from magenta_rt.mlx.system import MagentaRTSystem
    except ImportError as e:
      raise ImportError(
          "MagentaRTMlx requires MLX dependencies. "
          "Install them with: pip install magenta-rt[mlx]"
      ) from e
    return MagentaRTSystem
  if name == "MagentaRTStdMlxfn":
    try:
      from magenta_rt.mlx.system import MagentaRTSystemStdMlxfn
    except ImportError as e:
      raise ImportError(
          "MagentaRTStdMlxfn requires MLX dependencies. "
          "Install them with: pip install magenta-rt[mlx]"
      ) from e
    return MagentaRTSystemStdMlxfn
  if name == "MagentaRTA2AMlxfn":
    try:
      from magenta_rt.mlx.system import MagentaRTSystemA2AMlxfn
    except ImportError as e:
      raise ImportError(
          "MagentaRTA2AMlxfn requires MLX dependencies. "
          "Install them with: pip install magenta-rt[mlx]"
      ) from e
    return MagentaRTSystemA2AMlxfn
  if name == "MagentaRTTorch":
    try:
      from magenta_rt.torch.system import MagentaRTTorch
    except ImportError as e:
      raise ImportError(
          "MagentaRTTorch requires PyTorch. "
          "Install it with: pip install magenta-rt[torch]"
      ) from e
    return MagentaRTTorch
  raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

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

"""PyTorch backend for MRT2 (CUDA, ROCm, CPU), including real-time streaming.

Inference-only port of the JAX reference that loads the same raw checkpoints
(`mrt checkpoints download mrt2_small`). Does not need JAX or MLX.
"""

from .system import MagentaRTTorch, build_conditioning  # noqa: F401
from .streaming import StreamingEngine  # noqa: F401

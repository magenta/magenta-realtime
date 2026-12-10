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

"""CLI commands for the PyTorch backend: mrt torch {generate}."""

import click

from magenta_rt.cli import main


@main.group()
def torch():
    """PyTorch backend commands (CUDA / ROCm / CPU)."""


@torch.command()
@click.option("--prompt", default="disco funk", help="Text conditioning for MusicCoCa.")
@click.option("--model", default="mrt2_small", type=str, help="Model variant name (currently 'mrt2_small').")
@click.option("--duration", default=4.0, type=float, help="Duration in seconds.")
@click.option("--temperature", default=1.3, type=float)
@click.option("--top-k", default=40, type=int)
@click.option("--cfg-musiccoca", default=3.0, type=float)
@click.option("--cfg-notes", default=1.0, type=float)
@click.option("--checkpoint", default=None, type=str, help="Checkpoint filename in checkpoints/ directory.")
@click.option("--device", default=None, type=str, help="torch device (default: cuda if available, else cpu).")
@click.option("--dtype", default="fp32", type=click.Choice(["fp32", "bf16"]))
@click.option("--streaming/--offline", default=True, help="Use the real-time streaming engine (default) or offline decoding.")
@click.option("-o", "--output", default=None, type=str, help="Output .wav path.")
def generate(prompt, model, duration, temperature, top_k, cfg_musiccoca,
             cfg_notes, checkpoint, device, dtype, streaming, output):
    """Generate audio with the PyTorch backend."""
    from magenta_rt.torch.generate import main as run

    run(model_name=model, prompt=prompt, temperature=temperature, top_k=top_k,
        cfg_musiccoca=cfg_musiccoca, cfg_notes=cfg_notes,
        checkpoint=checkpoint, duration=duration, device=device, dtype=dtype,
        streaming=streaming, output=output)

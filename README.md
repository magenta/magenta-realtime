# Magenta RealTime

[![CLI Tests](https://github.com/magenta/magenta-realtime/actions/workflows/cli_tests.yml/badge.svg)](https://github.com/magenta/magenta-realtime/actions/workflows/cli_tests.yml)

> [!NOTE]
> **Pre-built Apps & Plugins: [MRT2](https://magenta.withgoogle.com/mrt2) and [MRT3](https://magenta.withgoogle.com/mrt3).**

Magenta RealTime is a family of open-weights models for real-time music generation:
Magenta RealTime 2 (MRT2) is steered by text, audio prompts, and MIDI, and Magenta RealTime 3 (MRT3)
generates an accompaniment for an input track. See [MODEL.md](MODEL.md) for the model cards. 

This project contains:
* Open-weights models ([MRT2](https://huggingface.co/google/magenta-realtime-2), [MRT3](https://huggingface.co/google/magenta-realtime-3))
* A [Python library](docs/inference.md) `magenta-rt` for inference with JAX and MLX backends
* A [C++ inference engine](core/README.md) `magentart::core` for efficient streaming audio generation on Apple Silicon MacBooks
* A suite of [example applications](examples/README.md) built on the inference engine.

Use this project to run inference, build a DAW plugin, or embed the model into new applications of your imagination.
Future updates will support supervised fine-tuning.

📖 **Full documentation:** https://magenta.github.io/magenta-realtime/
(or build it locally — see [`docs/README.md`](docs/README.md)).

> [!NOTE]
> **Looking for Magenta RealTime v1?** The original model and code have been moved to the [`v1_legacy`](https://github.com/magenta/magenta-realtime/tree/v1_legacy) branch.

## Repo Highlights

- `magenta_rt/` — Python inference library (JAX / MLX backends).
- `core/` — C++ inference library (`magentart::core`).
- `examples/hello_a2a/` — an app for live audio-to-audio accompaniment (MRT3).
- `examples/mrt2/auv3/` — All-in-one AUv3 plugin for DAWs (MRT2).
- `examples/mrt2/standalone/` — All-in-one standalone macOS app (MRT2).
- `examples/jam/` — App for exploring note control (MRT2).
- `examples/collider/` — App for exploring prompt space (MRT2).
- `examples/python/` — Python audio-to-audio examples: `a2a_file_to_file.py` and `a2a_live.py` (MRT3).
- `notebooks/` — `mrt2_inference_demo.ipynb` and `mrt3_inference_demo.ipynb` for trying the Python API.

## Hardware requirements

**Real-time streaming** requires **Apple Silicon** (M-series). We offer three models so far:

- **`mrt2_small`** (230M parameters) — MIDI model, runs real-time on any Apple Silicon Mac, including Air models.
- **`mrt2_base`** (2.4B parameters) — MIDI model, higher quality; requires a Pro/Max chip for real-time streaming.
- **`mrt3_base`** (2.3B parameters) — A2A model, higher quality; requires a Pro/Max chip for real-time streaming.

The table below shows which devices support **real-time streaming** (generating audio faster than playback):

| Device | `mrt2_small` (230M) | `mrt2_base` (2.4B) | `mrt3_base` (2.3B) |
|---|---|---|---|
| M5 Max | ✅ | ✅ | ✅ |
| M3 Max | ✅ | ✅ | ✅ |
| M2 Max | ✅ | ✅ | ✅ |
| M4 Pro | ✅ | ✅ | ✅ |
| M2 Pro | ✅ | ❌ | ❌ |
| M1 Pro | ✅ | ❌ | ❌ |
| M4 Air | ✅ | ❌ | ❌ |
| M3 Air | ✅ | ❌ | ❌ |
| M1 Air | ✅ | ❌ | ❌ |

> **Note:** All models can also run **offline (non-real-time) inference** on any Apple Silicon Mac or NVIDIA GPU via the Python library. See more details on [`docs/models.md`](docs/models.md).

## Quickstart on Apple Silicon

```bash
# Install uv if you haven't and create a venv
curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv --python 3.12
source .venv/bin/activate

# Install dependencies (Python dev)
uv pip install "magenta-rt[mlx]"

# Download resources: style model and codec model
# (i.e., MusicCoCa and SpectroStream)
mrt models init
# Download the streaming model you want to use
mrt models download
# Generate 4 seconds of music (change to `mrt2_small` for small model)
mrt mlx generate --prompt "disco funk" --duration 4.0 --model=mrt2_base

# Audio-to-audio: generate an accompaniment for a track (see docs/audio_to_audio.md)
mrt models init --a2a
mrt models download mrt3_base --a2a
mrt mlx generate --model=mrt3_base --input-audio song.wav --prompt "flute" --role bass -o out.wav
```

### Python Development

For local development, clone the repo instead of installing from PyPI:

```bash
git clone https://github.com/magenta/magenta-realtime.git
cd magenta-realtime
uv pip install -e ".[mlx]"
```

### C++ App Development

To get started building C++ apps, perform the following setup:

```bash
# Install dependencies
uv pip install "cmake<3.28"
cmake . -B build

# Build hello_mrt2, a basic command-line interface (MRT2)
cmake --build build --target hello_mrt2 -j10
./build/examples/hello_mrt2/hello_mrt2 \
    ~/Documents/Magenta/magenta-rt-v3/models/mrt2_base/mrt2_base.mlxfn \
    ~/Documents/Magenta/magenta-rt-v3/resources \
    100 \
    --prompt "ambient pads with sub bass"

# Build and install the MRT3 - Hello A2A app (MRT3) to ~/Applications
cmake --build build --target deploy_mrt3_hello_a2a -j10
```

See the full documentation:

- [Installation](docs/installation.md)
- [Models & checkpoints](docs/models.md)
- [Inference](docs/inference.md)
- [Audio-to-audio](docs/audio_to_audio.md)
- [Apps](docs/apps/index.md)
- [Exporting models](docs/exporting.md)
- [Latency benchmark](docs/benchmark.md)
- [Testing](docs/testing.md)

## Other resources

- [MRT2 Get Started](https://magenta.withgoogle.com/mrt2)
- [MRT2 Blog Post](https://magenta.withgoogle.com/magenta-realtime-2)
- [MRT2 Hugging Face](https://huggingface.co/google/magenta-realtime-2)
- [MRT3 Get Started](https://magenta.withgoogle.com/mrt3)
- [MRT3 Blog Post](https://magenta.withgoogle.com/magenta-realtime-3)
- [MRT3 Hugging Face](https://huggingface.co/google/magenta-realtime-3)

## License

The code is licensed under [Apache 2.0](LICENSE) and the model weights under
[Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/legalcode).
See the terms of use in the model cards ([MRT2](MODEL-MRT2.md#terms-of-use),
[MRT3](MODEL-MRT3.md#terms-of-use)).

## Citing this work

Please cite our previous [technical report](https://arxiv.org/abs/2508.04651):

**BibTeX:**

```
@inproceedings{gdmlyria2025live,
    title={Live Music Models},
    author={Caillon, Antoine and McWilliams, Brian and Tarakajian, Cassie and Simon, Ian and Manco, Ilaria and Engel, Jesse and Constant, Noah and Li, Pen and Denk, Timo I. and Lalama, Alberto and Agostinelli, Andrea and Huang, Anna and Manilow, Ethan and Brower, George and Erdogan, Hakan and Lei, Heidi and Rolnick, Itai and Grishchenko, Ivan and Orsini, Manu and Kastelic, Matej and Zuluaga, Mauricio and Verzetti, Mauro and Dooley, Michael and Skopek, Ondrej and Ferrer, Rafael and Borsos, Zal{\'a}n and van den Oord, {\"A}aron and Eck, Douglas and Collins, Eli and Baldridge, Jason and Hume, Tom and Donahue, Chris and Han, Kehang and Roberts, Adam},
    booktitle={NeurIPS Creative AI},
    year={2025}
}
```

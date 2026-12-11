# PyTorch backend (Windows / Linux GPUs)

`magenta_rt.torch` runs MRT2 on PyTorch, so `mrt2_small` can stream in real
time on GPUs that the MLX and JAX paths don't cover. That includes AMD Radeon
cards on Windows (ROCm) and NVIDIA cards (CUDA). It is an inference-only port of
the JAX reference. It loads the same raw checkpoints and does not need JAX or
MLX.

| | |
|---|---|
| Models | `mrt2_small` (other MRT2 sizes need verifying; MRT3 isn't ported) |
| Devices | CUDA / ROCm GPUs, CPU (CPU works but isn't real-time) |
| Verified | Windows 11, AMD Radeon RX 9060 XT 16 GB, PyTorch 2.9.1 + ROCm 7.2.1 |

## Install

Install the PyTorch build for your GPU, then `magenta-rt[torch]`:

::::{tab-set}

:::{tab-item} AMD (Windows, ROCm)
AMD publishes PyTorch wheels for Windows on
[repo.radeon.com](https://repo.radeon.com/rocm/windows/). For example, ROCm
7.2.1 with Python 3.12:

```powershell
$B = "https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1"
uv pip install "$B/rocm_sdk_core-7.2.1-py3-none-win_amd64.whl" `
  "$B/rocm_sdk_libraries_custom-7.2.1-py3-none-win_amd64.whl" `
  "$B/rocm-7.2.1.tar.gz" `
  "$B/torch-2.9.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl"
uv pip install "magenta-rt[torch]"
```
:::

:::{tab-item} NVIDIA (CUDA)
```bash
uv pip install torch --index-url https://download.pytorch.org/whl/cu128
uv pip install "magenta-rt[torch]"
```
:::

::::

Then fetch the shared resources and the raw checkpoint:

```bash
mrt models init
mrt checkpoints download mrt2_small
```

## Generate

```bash
# Real-time streaming engine (default); prints per-frame timing.
mrt torch generate --prompt "disco funk" --duration 10 --dtype bf16

# Offline: generate all tokens, then decode in one pass.
mrt torch generate --prompt "disco funk" --duration 10 --offline
```

From Python:

```python
from magenta_rt.torch import MagentaRTTorch, StreamingEngine, build_conditioning

mrt = MagentaRTTorch("mrt2_small")  # device defaults to cuda if available
style = mrt.style_tokens("lofi hip hop, warm piano")  # or a list to blend
cond = build_conditioning(style, cfg_musiccoca=1.6)

engine = StreamingEngine(mrt, top_k=50)
engine.set_conditioning(cond, temperature=1.1)
engine.warmup()  # captures the GPU graph
chunk = engine.next_chunk()  # float32 [1920, 2]: the next 40 ms at 48 kHz
```

`build_conditioning` also takes 128 pianoroll `notes` tokens (0 = off,
1 = sustain, 2 = onset, 3 = active / model decides, -1 = free) and a `drums`
token. Call `set_conditioning` between chunks to steer live.

## Live jam app

`examples/python/torch_jam.py` is a small Tk window. You can type a style prompt
(`;` blends prompts), play notes on the computer keyboard or any MIDI keyboard,
and steer guidance, temperature and drums while it streams:

```bash
uv pip install sounddevice mido python-rtmidi
python examples/python/torch_jam.py
```

## Performance

Streaming, `mrt2_small`, RX 9060 XT (Windows 11, ROCm 7.2.1), 40 ms budget:

| dtype | mean | p95 | max |
|---|---|---|---|
| bf16 | 23.6 ms | 27.8 ms | 36.5 ms |
| fp32 | 26.6 ms | 30.5 ms | 39.0 ms |

The whole frame runs as one GPU graph replay: the Depthformer step (encoder,
temporal transformer, 12 depth steps with sampling), then the SpectroStream
decode and the inverse STFT. Without the graph, Python and kernel-launch
overhead dominate: ~37 ms/frame for the Depthformer alone in eager mode.

On ROCm, the first run of each new decoder input shape spends a while in
MIOpen's kernel search (up to a couple of minutes for offline decoding of long
clips). The results are cached, so later runs are fast.

## How it was verified

`tests/test_torch_parity.py` compares against the JAX reference in float32:

- **Depthformer:** it uses the same golden data as `test_bitlevel_parity.py`
  (`scripts/generate_test_reference.py`). JAX's sampled tokens are
  teacher-forced at every RVQ level and step. Temporal inputs and outputs and
  all depth logits match to ~1e-6 relative error, on CPU and ROCm.
  `--num-steps 50` also covers the 41-frame attention window sliding.
- **SpectroStream decoder:** compared directly with the JAX decoder on random
  codes. Features match to ~1e-6, audio to ~1e-4.
- **Streaming decode:** each frame re-decodes the last 16 code frames instead
  of carrying exact conv state. The decoder's receptive field is ~13-16 code
  frames, so the newest frame matches a full decode to ~1e-5.

```bash
python scripts/generate_test_reference.py --num-steps 50
pytest tests/test_torch_parity.py
MRT_TORCH_TEST_DEVICE=cpu pytest tests/test_torch_parity.py
```

Implementation details that matter for parity, all taken from
`sequence_layers`:

- Attention-sink logits use the *unscaled* queries, while regular keys use the
  `per_dim_scale` (softplus) query scaling.
- Sandwich RMSNorm (`primer_hybrid`) with eps 1e-6, and tanh-approximate GELU.
- Logits are soft-capped (30) only for sampling. The JAX `depth_logits`
  intermediates are pre-cap.
- `Conv2DTranspose` is `conv_general_dilated` with `lhs_dilation` and an
  unflipped kernel, with explicit causal/same padding.

Sampling uses Gumbel-max with PyTorch's RNG, so samples don't match JAX
sample-for-sample, even though the distributions do.

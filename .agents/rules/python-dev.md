---
trigger: model_decision
description: Rules for the Python model code (magenta_rt/ JAX + MLX models, export, system), scripts/, and the C++ benchmarks in core/src/benchmark. Covers when to run parity tests and tracked benchmarks. Not for the macOS example apps.
---

### Environment

- Activate the venv before running scripts that shell out to `mrt` (e.g. `bench_track*.py`): `source .venv/bin/activate`. Calling `.venv/bin/python` alone leaves `mrt` off PATH.
- `sequence-layers` is installed as a standalone package dependency (`sequence-layers>=0.3` / `sequence-layers[mlx]>=0.3` in `pyproject.toml`).
- Data lives under `~/Documents/Magenta/magenta-rt-v3/` (`checkpoints/`, `models/`, `resources/`, `inputs/`; see `magenta_rt/paths.py`).
- Check free disk (`df -h ~`) before exporting: a checkpoint is ~9.5 GB and an 8-bit A2A export ~2.5 GB. A full disk shows up as `Unable to write N bytes` during export and leaves a partial `.mlxfn`; delete it before retrying.

### Verification after model, export or sampling changes

Run this after any change that can affect numerics: `magenta_rt/{jax,mlx}/` models, transformer/depthformer layers, `mlx/export.py`, `mlx/system.py`, sampling/CFG code, or a sequence-layers bump.

1. **Parity** (the list in `.github/pull_request_template.md`). Regenerate JAX references first, then run the MLX test for each model:
   ```bash
   python scripts/generate_test_reference.py && pytest -q tests/test_bitlevel_parity.py
   python scripts/generate_test_reference_a2a.py && pytest -q tests/test_bitlevel_parity_a2a.py
   pytest -q tests/test_prefill_correctness.py
   ```
   - The default A2A parity model (and the `bench_track_a2a.py` model) is `mrt3_base`. Add other registry models via `--model` / `MRT_PARITY_MODEL` when a change only affects them.
   - `tests/testdata/**/*.npy` is gitignored, so `git status` cannot show reference drift. Parity passing is the signal.
   - Parity runs in float32, so it cannot catch bf16-only bugs (dtype casts, promotion), e.g. a cast that is a no-op in f32. For those, the signal is a change in tracked benchmark samples (the 8-bit export runs bf16). JAX vs MLX in bf16 differ by ~0.5–0.8% rel. L2 for unrelated reasons, so they are not a useful comparison.

2. **Tracked benchmarks**:
   ```bash
   python scripts/bench_track.py
   python scripts/bench_track_a2a.py
   python scripts/bench_show.py --samples --last 3
   python scripts/bench_show.py --a2a --samples --last 3
   ```
   - Commit first: export names and log entries use the HEAD short SHA. For a run on an uncommitted tree, pass `--note` saying so.
   - The last-10 audio samples must match the previous run unless the change is meant to alter output. Treat unexpected sample changes as a bug until explained.
   - A single run varies by about ±1 ms. Before reporting a latency regression, benchmark the old and new exports alternately with `./benchmark_build/benchmark_mlxfn_a2a <export_dir> 100`.
   - Keep benchmark-affecting changes in their own commit unless the combined commit leaves the samples unchanged.

### Exported runtime inputs (`.mlxfn`)

- Parity tests the Python model, not the exported function. When an export input is added or changed (temperature, top_k, CFG scales, `dropout_alpha`, ...), check both:
  - changing the input changes the output, and
  - the input at the configured value reproduces the previous export.
- Test with `num_cfgs > 0` (batch > 1) as well as batch 1. CFG repeats batched constants along the batch axis, so a per-call constant reaches layers as `[B]`.
- After a fix that changes what an export computes, re-export the affected models. Use a short name suffix rather than overwriting the old export, and compare old vs new at matching settings, e.g. with `scripts/bulk_generate.py --use-a2a` (MuLan only) or `mrt mlx generate --input-audio` (MuLan + audio).
- `dropout_alpha` is per-frame; `mrt3_base` is configured with 0.9 (`MagentaRTA2A.temporal_dropout_alpha`).

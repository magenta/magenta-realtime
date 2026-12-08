# Title

Description.

## Related Issues

* Tag any related issues here.

## Local Pytests

> [!NOTE]
> Use `mrt models init` to download the necessary resources. Then use `mrt checkpoints download` to download `mrt2_small.safetensors` and `mrt2_base.safetensors`

I ran
```bash
mrt jax generate --model=mrt2_small
mrt mlx generate --model=mrt2_small
mrt mlx generate --model=mrt2_small --no-mlxfn --bits=8

pytest -s tests/test_musiccoca.py
pytest -s tests/test_prefill_correctness.py

python scripts/generate_test_reference.py
pytest -s tests/test_bitlevel_parity.py

mrt jax generate --model=mrt3_base --use-a2a
mrt mlx generate --model=mrt3_base --use-a2a
mrt mlx generate --model=mrt3_base --use-a2a --no-mlxfn --bits=8

python scripts/generate_test_reference_a2a.py
pytest -s tests/test_bitlevel_parity_a2a.py
```
and observed the following output:
```

```

## Benchmark Regression Test

I ran
```bash
python scripts/bench_track.py
python scripts/bench_show.py --samples
python scripts/bench_track_a2a.py
python scripts/bench_show.py --samples --a2a
```
and observed the following output:
```

```

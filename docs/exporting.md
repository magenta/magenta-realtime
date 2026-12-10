# Exporting

## Depthformer: safetensors -> mlxfn

We export the depthformer model to mlxfn for the C++ inference engine.

```bash
# Standard export:
mrt mlx export --output-name=mrt2_base --bits=8

# Export with GPTQ if int4 is needed
mrt mlx export --output-name=mrt2_base --bits=4 --quantize-method=gptq --gptq-cal-steps=128

# Export a custom untrained model spec:
mrt mlx export --output-name=debug --num-layers=2 --depth-num-layers=2 --bits=8 --skip-restore
```

This exports `.mlxfn` and `.safetensors` fresh model state into
`~/Documents/Magenta/magenta-rt-v3/models/<name>`.

## SpectroStream encoder: safetensors -> mlxfn

The SpectroStream encoder is used for audio prefilling in the plugin. Export the `.mlxfn` file:

```bash
mrt mlx export-spectrostream
```

By default, this exports to `~/Documents/Magenta/magenta-rt-v3/resources/spectrostream/spectrostream_encoder.mlxfn`.

## Note: make arrays contiguous before exporting

`mx.export_function` stores captured arrays (model weights) as raw buffers
without their strides, so a non-contiguous array comes back scrambled after
`mx.import_function`. Since mlx 0.32, `mx.array(<non-contiguous numpy>)` keeps
numpy's strides, and our weight loaders build kernels from transposed numpy
views, so loaded weights can be non-contiguous.

Both export paths above call `export.make_arrays_contiguous(module)` right
before exporting. Any new export path must do the same. The regression test
is:

```bash
pytest tests/test_export_roundtrip.py
```

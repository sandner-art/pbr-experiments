# Scene depth: Depth Anything 3 (E11)

Setup and model licences: [da3/README.md](../da3/README.md).

`da3/` holds the generator's Depth Anything 3 tools (setup and licences in `da3/README.md`): `da3_maps.py` runs DA3 on
the GPU and writes the depth files the Unity generator reads, `da3_setup.py` installs what it needs, `da3_onnx.py`
exports DA3 for Sentis, `da3_eval.py` measures what depth adds against ground truth, and `vendor/` holds the DA3 network
code (Apache-2.0). `depth_tools.py` is the Python reference of the package's `DepthTools.cs`
(nearness, distance, sky, the ground plane and the height above it, depth edges, broad shape from depth).

```bash
python da3/da3_eval.py --depth perfect --out results/da3/perfect.json          # ceilings, CPU
python da3/da3_eval.py --depth warped:0.1 --out results/da3/warped_0p1.json    # how much error the fits tolerate
python da3/da3_eval.py --depth da3:depth-anything/DA3MONO-LARGE --images G:\art\backgrounds --out results/da3/mono_large.json
```

The CPU runs (perfect, blurred, warped depth) are in `results/da3/` with a summary in `results/da3/DA3_RESULTS.md`; the
`da3:` run with the real model is the one to do on your GPU.

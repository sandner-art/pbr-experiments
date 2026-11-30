# Data and evaluation

## Data

`data_gen.py` writes shards (memory-mapped `.npy`, so 24k samples do not need to fit in RAM).

* `--source synth`: the procedural generator (`synth.py`), about 0.5 s per 384 px sample per core.
  Ablation switches keep the random stream identical, so the same seed gives the same geometry with or
  without them: `--lights white`, `--no-decals`, `--no-emission`, `--no-pools`, `--no-shadows`.
* `--source blender`: the same geometry and materials rendered by Cycles as displaced meshes (real bevels,
  GI, spec). Run `python data_gen.py --source blender --check` once: it renders one sample and checks the
  normal-pass orientation against the height field (tested here: 4.8° mean, OK).
* `pbr_materials.py`: real PBR materials (ambientCG / Poly Haven folders, your own, or MatSynth from
  Hugging Face) relit with the same renderer; each material's own normal map is the ground truth. Use it as
  a test set of real surfaces (`data/<preset>/test_pbr`, picked up by E8 automatically) and optionally as
  training data. The OpenGL / DirectX convention is detected per material from its height map. Check the
  licence of what you train on; `--licences cc0` is the default filter for Hugging Face.

Your own art style matters most for real use. Hand-painted or AI-generated colour textures can replace the
procedural albedo in `synth.material()` (the geometry stays procedural, so ground truth stays exact).


## Evaluation

```bash
python evaluate.py --test "data/full/test/shard_*" --fit "data/full/main/shard_00000" --out results/mine.json \
    --methods flat sobel classic+ net:runs/full/E1_m/ckpt_best.pt hybrid:runs/full/E1_m/ckpt_best.pt@0.35
```

Per image and as means with 95 % bootstrap intervals: angular error after a per-image strength fit (shape
only; every method gets its best strength, because the height scale of a picture is unknown), the raw
network error without that fit, slope correlation, error on paint edges over flat surfaces, slope correlation
per frequency band, curl (non-integrability), albedo RMSE (gain-invariant), glow IoU and AP, split by light
elevation and by sample kind.

External baselines (`baselines.py`): `ext:deepbump:<onnx>`, `ext:marigold`, `ext:stablenormal`,
`ext:onnx-normal:<onnx>`. Run `python baselines.py --calibrate ext:marigold --val "data/full/val/shard_*"`
first to get their normal convention right. They were written from the projects' documented interfaces but
not run here (their weights could not be downloaded on the machine that prepared this kit).

# Experiments: the plan and what was verified

## The plan

```bash
python experiments.py plan --preset full      # lists datasets, runs, disk and time estimates
python experiments.py data --preset full      # ~40 min on 12 cores for the numpy sets
python experiments.py run E0 E1 --preset full
python experiments.py run E2 E3 E4 E5 E9 --preset full
python experiments.py run E6 E7 --preset full --best E1_m     # whichever E1 run won
python experiments.py report --preset full    # results/full/REPORT.md
```

`--preset medium` is about a third of the compute (8–12 GB GPUs or a first pass). Every step is a plain
command logged to `runs/<preset>/commands.log`; finished runs and evaluations are skipped when re-run.

| | question | runs | what to look at |
|---|---|---|---|
| E0 | Does the PyTorch port train like the JAX original? | xs, the same 1,400 samples (regenerated bit for bit from their seeds), 2,500 steps | E0 table: `net:models/pbr_net_v2_jax.pkl` vs `net:runs/…/E0_reproduce` on the same 80-image test set (JAX reference: learned 18.6°, hybrid 19.5°, flat 23.8°) |
| E1 | How far do data and width go? | widths s / m / l on 24k samples, 100k steps | normal err, albedo RMSE, glow AP; the winner is the model to ship |
| E2 | Do the classical cue channels help the network? | cues none / lum / chroma / both × 3 seeds | normal err and paint-edge err, mean ± std |
| E3 | Do coloured complementary lights in training help, also on white-lit inputs? | train colour vs white × 3 seeds, test on both | the 2×2 table; the claim needs colour-trained ≤ white-trained on the **white** test |
| E4 | Does decoupled paint reduce paint-as-relief; do emitters help glow? | full / no decals / no emitters × 3 seeds | paint-edge err (no-decal should be worse), glow AP (no-emitter should collapse) |
| E5 | Still data-limited? | 500 … 24k samples | `data_size.png`: still falling at 24k means generate more |
| E6 | Best hybrid detail amount? | λ = 0, 0.15, 0.35, 0.6, 1.0 on the E1 model | err, and the band plot (where the classical detail adds or hurts) |
| E7 | Where does everything stand? | flat, Sobel, multi-scale, Retinex, enhanced classical, network, hybrid | full table; external models with `--methods ext:…` |
| E8 | Does the renderer matter? | numpy vs Cycles vs mixed, tested on both (+ real PBR materials) | the cross-renderer table |
| E9 | Does an integrability (curl) loss help? | curl weight 0 / 0.05 / 0.2 | err, curl, and the hybrid row |
| E10 | Extra maps: learned heads vs classical estimators | xs warm-started from the shipped weights, m from scratch, on property data | `evaluate_props.py` tables (synthetic and Cycles) + normals unchanged? |

Rough budget on a 16 GB GPU (RTX 4080 class) for `full`: E1 about 6–10 h, the ablations (E2–E5, E9; 30
runs of 25k steps) about 8–12 h, evaluation under an hour, data 70–80 GB of disk. E8 adds Blender rendering
(4,000 samples at 384 px, 64 samples per pixel: roughly 5–10 h on the GPU) and needs `bpy` or Blender.


## What was verified while preparing this kit

* The PyTorch network loaded with the shipped JAX weights matches the shipped `pbr_net.onnx` to 0.0004°
  mean (0.03° max) on a real 480×272 background; export → ONNX Runtime matches PyTorch to 0.0003°.
* The regenerated legacy test set is bit-identical to the one the published numbers came from.
* The `quick` preset ran end to end (data → 30 training runs → evaluation → report) on a CPU.
* Blender data: one Cycles render with the orientation check (pip `bpy` 5.2).
* PBR import: OpenGL and DirectX normal maps, convention detected correctly, height scale recovered.
* E10 at CPU scale (2,400 samples, 3,000 steps): v3 model, results in `results/PROPS_RESULTS.md`.
* Unity package v0.4 (the Eryxian pack): `props.py` has the references for the new kinds (indices, glow groups, fuel,
  creep order, signed flow); the C# ports match them exactly or to 3e-5, and `tools/contract_check.py` passed on the files
  generated for both sample backgrounds.
* E0 at full size, on the CPU (27 min): the PyTorch retrain scores 18.57° (network) / 19.38° (hybrid)
  against 18.64° / 19.55° for the shipped JAX weights on the same test set (`results/E0_cpu_check.md`).

* Scene depth (v0.5): `depth_tools.py` and the package's `DepthTools.cs` agree to 1e-7 (identical planes); DA3 Small,
  Base and a narrow Mono graph built from the official configs exported to ONNX with ONNX Runtime matching PyTorch;
  `da3_maps.py` ran on the CPU through both of its paths (PyTorch, exported ONNX) and its light fallback loader
  reproduced the network from a config and a safetensors file; `da3_eval.py` ran with perfect, blurred and warped depth.

* v0.6: `normals_alt.py` and the package's `NormalVariants.cs` agree to 6e-5 (the depth light's 8-bit shading
  identically); the rubber scores recomputed from the generator's written PNGs agree with its own within 1 %.

* PBR preview (after medium): the `quick` preset ran end to end again with Windows-style worker processes, now
  ending in the map sets; every exported `.glb` passes the Khronos glTF validator (0 errors, 0 warnings); the viewer
  was checked in headless Chromium over http and with a picked folder (blob URLs), including a picture with alpha;
  the Unity window's index.json reader was run on a real export and the window compiles against the Unity 6 API (it
  was not run inside the Unity editor). The new split was simulated for medium (200 materials) then full (+200): the
  test side reached a tenth of the metals and no material from medium's training side moved to the test side.

Not verified: GPU speed figures (estimates), the external baselines, the MatSynth Hugging Face loader, and Depth
Anything 3 with its real weights (Hugging Face was not reachable from the test machine).

# Training on your GPU

## Should you retrain locally?

Yes. The shipped model is deliberately tiny: 1.2 M parameters, 1,400 procedural samples at 256 px,
2,500 steps on a CPU. On a 16 GB GPU you can afford about 20× the data, 4–8× the parameters and 40× the
training steps in a day, which is where most of the remaining quality is. Expect the largest gains on broad
shapes and on lighting removal (albedo); the hybrid step keeps the fine detail either way. The experiments
below also turn "it seems to help" into numbers with error bars.


## Train and validate on your GPU: local_train.py

One command per stage. It runs the same scripts as below with settings chosen for a 16 GB GPU, skips the steps
that are already done, and ends with a report that compares the new models with the shipped one.

```powershell
python local_train.py plan --preset medium         # the steps and the disk they need
python local_train.py all --preset quick           # 10–20 minutes: proves the chain works on your machine (numbers meaningless)
python local_train.py all --preset medium --art C:\path\to\your\pictures
```

| preset | disk | data | models |
|---|---|---|---|
| quick | under 1 GB | 200 procedural, 16 ambientCG materials | xs_ft 100 steps, m 60 steps |
| medium | about 20 GB | 8,000 procedural with reflections, 200 ambientCG materials (1,800 crops, 1,500 mosaics) | xs_ft 10k steps, m 40k steps |
| full | about 38 GB | 16,000 procedural, 400 materials (3,600 crops, 3,000 mosaics) | xs_ft 15k steps, m 60k steps |

- **The disk** is mostly the procedural set: 1.5 MB per 256 px sample, with all property targets. ambientCG
  materials take about 5 MB each at 1K. `--data-dir D:\pbr_data` puts the data on another drive.
- **The two models:**
  - **xs_ft** fine-tunes the shipped network (same size, same speed in Unity) with real materials, reflections
    and mosaics.
  - **m** is about 4× wider and trained from scratch. It is the one meant to improve the normal maps as well.
- **`validate`** (also the last stage of `all`) scores v3, xs_ft and m on:
  - procedural test images (v3's own domain), with and without reflections;
  - held-out ambientCG materials (normals, albedo, AO, roughness, metal), as crops, with reflections and as
    mosaics;
  - your own pictures (`--art`: roughness and metal sheets).

  It writes `results/local/<preset>/REPORT.md`, with a verdict per model, and an ONNX file per model. Copy the
  ONNX file into your Unity project's Assets and pick it in the generator window under **Advanced → Model**.
  Then check the lit preview, the rubber score and your art before switching. Normals are scored three ways per
  model: the network alone (the generator's *Learned*), and the hybrid with *Fine detail* 0.35 (the default) and 0.15.
- **Looking at the results in a PBR renderer.** `validate` also writes `results/local/<preset>/pbr/`: for each of
  your pictures and for a dozen held-out test samples, every model's maps (albedo, normal, hybrid normal, height,
  roughness, metal, AO, emission, plus the packed textures Unity, HDRP, glTF and the generator's `_material` use) and
  a `.glb` quad. Test samples also get `truth`, their real maps. Three ways to look:
  - Any folder of pictures with their maps (the generator's `_normal`, `_albedo`, `_material`, `_ao`, `_glow`, `_relief`,
    `_height`, `_depth`, read with the `_maps.json` sidecar, or the export's names): open `viewer.html`, **Open
    pictures…**, and **+ Maps folder…** for maps kept elsewhere; each maps folder is one more column to compare.
  - `python local_train.py view --preset medium`: a viewer in your browser, two models side by side on the same
    quad under the same light (the light follows the mouse; orbit, painted light, reflections only; flat views of
    each map; network / hybrid / no normals; maps on and off). Opening `viewer.html` straight from disk also works:
    it then asks for the `pbr` folder.
  - Unity: **Tools → Texture Maps → PBR Preview** (package 0.6.2) builds a scene with one Lit quad per picture
    and model in your pipeline (Built-in, URP, HDRP) and a light that follows the mouse in the Scene view.
  - Anything else: drag a `.glb` into Blender, Windows 3D Viewer or an online glTF viewer.

  `python local_train.py export --preset medium --data-dir G:\pbr_data --art C:\path\to\your\pictures` makes only
  these map sets, for models that were validated before this existed.
- **Medium, then full.** Give both the same `--data-dir`. Full then extends the download and remakes only the data
  whose settings changed, so the disk peaks at about 38 GB instead of 58. Each step's settings are stored with its
  data, and a step made with other settings is made again. Score medium's models next to full's with
  `--compare medium_m=runs/local/medium/m/ckpt_last.pt medium_xs=runs/local/medium/xs_ft/ckpt_last.pt`.
  `--continue-from medium` starts full's m from medium's m (30k steps at a lower learning rate instead of 60k from
  scratch: about half the training time). The new test materials come only from the new downloads, so no
  material medium's m trained on is ever scored as held out.
- **Since medium** (these change the data, so they are made again): the held-out side gets at least a tenth of the
  metal materials (medium had 2 of 54); a third of the training mosaics and half of the test mosaics have one region
  that is a painted backdrop (sky with a sun glow, haze, dust or stars, a flat UI panel): flat, rough, never metal,
  not lit. medium's m called sky, haze and card backgrounds metal in game art; these teach it otherwise and the test
  mosaics measure it.
- **Times** depend on the GPU. Data generation is about 0.5 s per sample per CPU core. Training speed shows in the
  log (`s/it`), so the quick preset gives you the estimate for medium and full.


## Painted art: the style preset (after full)

The material heads learned metal and roughness from physically lit images; painted art shows them by convention.
The `style` preset fine-tunes full's m on painted-style data with exact labels, plus your own labelled pictures:

```powershell
.\.venv\Scripts\python local_train.py plan --preset style --labels G:\art_labels
.\.venv\Scripts\python local_train.py all --preset style --data-dir G:\pbr_data --labels G:\art_labels --art G:\pbr_experiments_art2
```

- **Painted styles on the existing data** (`stylize.py`): each picture is rebuilt from its shading components with
  a random mix of painters' conventions: toon light bands, hard-edged highlights (streaked on metal), the chrome
  "horizon" reflection on metals, rim light, catchlights on convex edges, ink outlines, flat (posterized,
  smoothed) base colour, Kuwahara brush filter, brush texture, colour grading, glow bloom. Labels stay exact; the
  albedo target follows the flattened paint. Used on procedural images (`data_gen.py --style`), on the ambientCG
  materials and their mosaics (`pbr_materials.py --style`).
- **Blender scenes** (`blender_scenes.py`, then `scenes_to_shards.py`): random kitbashed hard-surface objects (a
  core with pipes, rings, boxes, bolts, bevelled) in 3D with perspective, silhouettes and occlusion; materials
  from ambientCG, bare metals, painted metal with bare edges worn through (the paint is not metal, the edges are),
  glossy and matte non-metals, small lights; coloured key, rim light and a painted-sky world. Each render is a
  multilayer EXR with the light passes and three exact label passes (metal, roughness, base colour), and becomes
  two painted-style pictures (sometimes also the plain one) over a painted backdrop. Needs Blender 4.2 or later
  (found on the PATH or in Program Files, or `--blender "C:\Program Files\Blender Foundation\Blender 4.5\blender.exe"`) and `pip install OpenEXR`;
  without Blender this part is left out and the rest still runs. 2,000 scenes on an RTX A4000 should take well
  under an hour (an estimate: it prints its own speed).
- **Your labelled pictures** (`--labels`, format in [labeling](labeling.md)): metal (and optionally roughness)
  painted by hand, transparent where unlabelled. `tools/prelabel.py` makes a first draft from a model to correct.
  Training uses only the labelled pixels; the `test/` side is scored on its own, per group.
- **Training**: m_style starts from full's m (`--continue-from full` is the default) for 20k steps, on full's data
  (so nothing is forgotten) plus all of the above. The report compares it with full's m: metal AP and "metal where
  none" on your art, on painted-style materials and on Blender scenes, and normals on painted images. The style data
  adds about 19 GB to full's 38 GB; it goes into the same data folder as full's (give the same `--data-dir`).
- **Material libraries and models** (`--library G:\blender_materials` = a folder of .blend files, `--models G:\models` = a folder of .glb / .fbx / .obj):
  the scene generator appends materials from any .blend (procedural wear-and-tear sets, BlenderKit downloads, your
  own) and imports models as shapes, keeping their materials or re-texturing them from the palette. Labels come from
  two extra quick renders per scene in which every surface shader is swapped for an emission of its own label
  values, so layered and node-group materials blend their labels exactly as they blend their shaders. Check that a
  library's or a model source's licence allows using renders to train a model (Meshy's terms, for one, forbid
  training models "competitive with Meshy").
- `--preset style_quick` (after a quick run) is the smoke test of the whole chain.


## Training

```bash
python train.py --name my_run --train "data/full/main/shard_*" --val "data/full/val/shard_*" \
    --width m --cues both --steps 100000 --batch 16 --crop 256 --ema 0.999
```

bf16 autocast on GPUs that support it (fp16 + loss scaling otherwise), random rot90 / mirror with the normal
vectors rotated to match, preprocessing on the full sample before cropping (as at inference), Adam with
warm-up and cosine decay, optional weight EMA. `--limit N` and `"glob@N"` cap the training set;
`--init models/pbr_net_v2_jax.pkl` fine-tunes from the shipped model; `--w-curl` adds the integrability loss.


## Export to Unity

```bash
python export.py runs/full/E1_m/ckpt_best.pt --out pbr_net.onnx
```

Writes the same I/O as the shipped model (`image` → `normal`, `albedo`, `emissive`; preprocessing inside
the graph, matching the run's `--cues`) and checks it against PyTorch with ONNX Runtime.

# pbr-experiments

Dan Sandner · https://github.com/sandner-art/pbr-experiments

Training, evaluation and tools for the networks behind the Texture Map Generator (Unity): normals, albedo, glow,
metal, roughness and more from a single painted or rendered picture. Trained models are listed in `models.json`
(newer ones are files on GitHub releases); data, training runs, results and your own pictures stay outside the
repository (see `docs/REPO_PLAN.md`). Third-party code: `THIRD_PARTY.md`.

## Local retraining and experiments

Everything needed to retrain the texture-map network on your own GPU at a useful scale and to run the
experiments that tell you which parts of the method matter (and which claims a paper can make).

The network, its preprocessing and the ONNX export are the ones in the Unity package; a model trained here
drops into `Packages/com.local.texturemapgen/Models/` (or **Advanced → Model** in the window).

## Should you retrain locally?

Yes. The shipped model is deliberately tiny: 1.2 M parameters, 1,400 procedural samples at 256 px,
2,500 steps on a CPU. On a 16 GB GPU you can afford about 20× the data, 4–8× the parameters and 40× the
training steps in a day, which is where most of the remaining quality is. Expect the largest gains on broad
shapes and on lighting removal (albedo); the hybrid step keeps the fine detail either way. The experiments
below also turn "it seems to help" into numbers with error bars.

## Setup

Windows (PowerShell; Windows PowerShell 5 has no `&&`, so one command per line):

```powershell
cd C:\pbr_experiments
python -m venv .venv
.\.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu126    # the CUDA build, first
.\.venv\Scripts\python -m pip install -r requirements.txt
$env:PYTHONUTF8 = "1"                           # UTF-8 for the reports (once per PowerShell window)
.\.venv\Scripts\python local_train.py check --preset medium
```

**Install the CUDA build of PyTorch first.** On Windows, a plain `pip install torch` (and so
`pip install -r requirements.txt` on its own) installs a CPU-only PyTorch, and everything then runs on the CPU.
`check` says which one you have (`GPU: …` or `CPU only: …`), and `train` stops for medium and full when there is
no GPU. To swap a CPU build for the CUDA one:
`.\.venv\Scripts\python -m pip uninstall -y torch`, then the install line above. cu126 runs on any recent NVIDIA
driver.

No activation is needed when you call `.venv\Scripts\python` directly. To activate anyway, run
`.\.venv\Scripts\Activate.ps1`; if PowerShell refuses to run scripts, first run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`. In cmd.exe, use `.venv\Scripts\activate.bat`.

**What runs where.**
- **On the CPU**, by design: rendering the training images (`data`) and the classical parts of the evaluation.
- **On the GPU**: training, and the network's inference in `validate`.

The report's "Machine and time" section says which device each part used.

Linux / macOS:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # PyTorch: pick the CUDA build for your driver from pytorch.org
# optional: pip install bpy                # Blender Cycles data (E8)
# optional: pip install diffusers transformers accelerate   # Marigold baseline
```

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
- **Your labelled pictures** (`--labels`, format in [LABELING.md](LABELING.md)): metal (and optionally roughness)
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

## Which data helps? The study

`study.py` fine-tunes the same starting model (full's m) for the same number of steps with one kind of data added at
a time, over seeds, and scores every arm on the same test sets; `control` adds nothing, so the effect of the extra
steps alone is measured too. On your labelled art it also gives 95 % intervals by resampling pictures.

```powershell
.\.venv\Scripts\python study.py --data-dir G:\pbr_data --labels G:\art_labels --library D:\materials --seeds 2 --steps 8000
```

Arms: control, styles, blender_plain, blender_painted, library, models, glowpaint, lines, paint, styles_paint, art,
all (an arm without data is left out). At 8,000 steps an arm takes about 45 minutes on an RTX A4000, so the eight data
arms with two seeds are about 12 hours; `--arms control,styles,art --seeds 2` is a 4.5-hour first look. The table is
`results/local/study/STUDY.md`. Its `start` row is full's m before any fine-tuning: the previous results, scored on
the same test sets, so every arm is compared with them as well as with `control`.

### Research option: painted lights and ink lines (paint_fx.py)

The training data's lights are small rectangles (LEDs and strips), mostly without bloom, and its ink lines are 1–2 px
of even weight: nothing like painted lightning, glowing eyes, neon outlines or the heavy, varying lines of painted
art. `paint_fx.py` paints those into training pictures with exact labels:

- **lights** (labelled glow, not metal, roughness unknown): lightning, neon tubes and outlines along the object's
  own parts, eyes and LEDs, symbols and letters, screens, energy rings, fire, sparks, lasers; white-hot cores,
  coloured bloom and light spilled on nearby surfaces (bloom and spill are not glow);
- **look-alikes** (labelled not glow): the same shapes painted and lit by the scene without bloom, hazard
  stripes, lamps and screens that are off, small white highlights;
- **ink lines** (normals keep the true shape; metal and roughness unknown under the line; the ink is part of the
  albedo): thick on silhouettes and seams, thin on creases, varying along the stroke, heavier on the shadow side,
  sometimes broken, sometimes hatching in shadows.

Training paints them on the fly (`train.py --paint-glow 0.4 --paint-lines 0.4`, no extra data on disk); the study
makes two fixed test sets from the existing test pictures: `paint_glow` (glow AP, glow F1 and glow where there is
none, also for the generator's current glow and for refine_maps.py) and `paint_lines` (how many degrees the
predicted normals change on the lines when they are added, for the network's normals and for the generator's Hybrid
normals: 0 = the lines are read as paint, not as grooves).

```powershell
.\.venv\Scripts\python study.py --data-dir G:\pbr_data --labels G:\art_labels --arms control,styles,glowpaint,lines,paint,styles_paint --seeds 2 --steps 8000
.\.venv\Scripts\python paint_fx.py --src "G:\pbr_data\proc_style\shard_*" "G:\pbr_data\mat_style\shard_*" --preview paint_examples.jpg --glow 0.7 --lines 0.5 --n 12
```

Six arms with two seeds are about 9 hours (painting runs in the data loader's workers; on a slow CPU, more
`--workers` in train.py help). Read `paint_glow` and `paint_lines` together with your labelled art (`art`): the painted
tests are made the same way as the training, so a gain there is expected; the art test says whether it carries over.

### Labels from generated pairs (pair_labels.py)

A picture made twice by a generative model (lights off / on, clean / worn) gives labels from the difference.
`pair_labels.py` aligns the pair (generators redraw edges a little), matches colours, takes the bright core of each
change as the light (its bloom stays unlabelled), leaves a band around every change unlabelled, and writes the label
files for both pictures: the lit one as glow, the unlit one as not glow. With an inpainting mask (`<name>_mask.png`)
and `--paste`, everything outside the mask is A itself, pixel for pixel. See [LABELING.md](LABELING.md#generated-pairs).

```powershell
.\.venv\Scripts\python pair_labels.py --pairs G:\pairs --out G:\art_labels\train\pairs
```

## Labelling: label_tool.py

`python label_tool.py --root G:\art_labels --model runs\local\full\m\ckpt_last.pt` opens a labelling page in the
browser: click regions (Segment Anything with `pip install transformers`, otherwise superpixels from scikit-image),
brush details, show and accept the model's sure regions, layers for metal, roughness and glow. It writes the files
[LABELING.md](LABELING.md) describes.

## Sky out of the metal map, painted lights into the glow map: refine_maps.py

A prototype of a post-process for the generator, to be judged in the viewer before it goes into the Unity package:

```
python refine_maps.py --images G:\art --model runs\local\full\m\ckpt_last.pt --out results\refine
python refine_maps.py --images G:\art --maps G:\art_maps --out results\refine           # maps the generator made
python refine_maps.py --images G:\art_labels\test --model ... --out results\refine_test --labels   # scores on labels
```

- **Metal** is multiplied by (1 − sky) and by (1 − glow). The sky is Depth Anything 3's sky mask: the
  `<name>_da3_sky.f32` files the Unity window or `da3/da3_maps.py` write, looked for next to the pictures, in `--maps`
  and in `--da3`. Without them, a picture-only estimate is used: soft, featureless areas (sky, haze, smoke, blurred
  background, flat dark backgrounds) that touch the picture's edge, skipped when most of the picture is smooth (a
  polished material, flat-shaded art). `--backdrop 0` turns it off: do that for textures and close-up materials.
  Sky and backdrop are also made matte in the roughness map.
- **Glow** is the generator's current glow plus a detector for painted lights: pixels several stops brighter than the
  natural light around them, near-clipped in some channel, kept per connected light when it is coloured (neon, eyes,
  screens, LEDs, energy), a long thin tinted line (lightning, lasers) or a flat white emitter (signs, crosses), and
  only when a halo surrounds it (paint and hazard stripes drop straight to their surroundings). White highlights with
  texture (specular), bright sky and lit surfaces are left out.
  `--sensitivity` (0..1, default 0.5) shifts every threshold by about half a stop.
- Writes `before/` and `after/` map sets (viewer: **Open pictures…** = the pictures, **+ Maps folder…** = each of
  the two), `masks/` (the sky and the detector's output) and `compare.jpg`. With `--labels`, `scores.md` compares
  metal AP, metal false positives and glow F1 before and after on your labelled pictures.

Tuned by eye on 8 pictures; your labelled test pictures are the real measure. On the synthetic test tiles the glow
detector costs precision (hazard stripes and saturated paint on small texture crops), so it is meant for pictures,
not tileable textures.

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

## Extra maps (E10)

`data_gen.py --props` also stores ground truth for cast shadow, AO, roughness, metal, part ids, emitter ids,
flow orientation, tube thickness and height (and adds brushed-metal panels, which give flow its anisotropic
ground truth). `train.py --props` trains nine extra heads (shadow, AO, roughness, metal, flow, thickness, part
edges, curvature and a global key-light direction), with rotation / mirror augmentation that also turns the
flow field and the light. `evaluate_props.py` scores them against the classical estimators in `props.py`, the
Python reference of the Unity package's `Props.cs`; parity is tested function by function. With Blender
installed, `--source blender --props` gives ray-traced AO and shadows as an independent check.

Results of the CPU-scale run that the package's v3 model comes from: `results/PROPS_RESULTS.md`.

## Material heads from real PBR materials (E12)

The roughness and metal heads learned from procedural panels only. `pbr_materials.py` now turns real material sets
into training shards for them, rendered by the same painted-light renderer. Each sample carries the material's own
roughness and metal, the renderer's shadow and AO, curvature and the light direction, and lists which targets it has
(`known` in meta.json). Part ids, flow, tubes and, without an emission map, glow are unknown for a material, and
`train.py` leaves them out of the loss for those samples.

- **Sources.**
  - `tools/fetch_ambientcg.py` downloads ambientCG materials (CC0) into train / test folders.
  - `pbr_materials.py --hf gvecchio/MatSynth` streams MatSynth (keeps CC0 by default).
  - `tools/gltf_materials.py` turns glTF models' metal-rough atlases (your own game assets, or Khronos samples) into
    material folders.
- **Renderer.** `--env` adds environment reflections (`synth.py` `env`: a random sky and soft lights, widened by
  roughness, Fresnel), without which metal reads as dark paint. `data_gen.py --env` gives the procedural set the same
  reflections.
- **Mosaics.** `--mosaic N` lights 2–4 materials together in one sample, so metal sits next to paint under one light.
- **Training.**
  - `--train-weights` mixes the sets.
  - `--photo-aug` darkens and hazes inputs, so that dark or foggy pixels don't read as metal.
- **Evaluation.** `evaluate_materials.py` scores roughness, metal, normals, albedo, AO and glow per model.
  `material_compare.py` shows the roughness and metal maps on pictures without ground truth.

What it gave here, with the 96 texture sets this machine could reach: better normals, AO and albedo on held-out real
materials (normals 8.3° → 6.0–6.8°), no loss on the procedural and Cycles sets, and **no gain on roughness or metal**.
Both stay near a constant guess on held-out real materials, for v3 as for the fine-tunes. The tables, the reasons and
the commands for a GPU run on MatSynth / ambientCG are in `results/materials/RESULTS.md`. The package keeps v3.

## Training

```bash
python train.py --name my_run --train "data/full/main/shard_*" --val "data/full/val/shard_*" \
    --width m --cues both --steps 100000 --batch 16 --crop 256 --ema 0.999
```

bf16 autocast on GPUs that support it (fp16 + loss scaling otherwise), random rot90 / mirror with the normal
vectors rotated to match, preprocessing on the full sample before cropping (as at inference), Adam with
warm-up and cosine decay, optional weight EMA. `--limit N` and `"glob@N"` cap the training set;
`--init models/pbr_net_v2_jax.pkl` fine-tunes from the shipped model; `--w-curl` adds the integrability loss.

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

## Scene depth: Depth Anything 3 (E11)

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

## The rubber sheet and the normal-map variants (v0.6)

`normals_alt.py` is the Python reference of the package's `NormalVariants.cs`: the steady (*solid*) and fluid normals,
camera-space and ground-frame slopes from scene depth, the point light placed by depth, and the rubber score (how far a
lit picture's pattern shifts per light step, brightness changes not counted as motion). `rubber/` holds the study:

```bash
python rubber/rubber_preview.py                      # the original experiment: boulders on flat ground under a sweeping light
python rubber/rubber_study.py                        # why it slides (an emboss), which normals slide, results/rubber/
python rubber/compare_video.py ART.png --maps OUT/ART            # a light circling over _normal / _solid_normal / _fluid_normal
python rubber/local_light_demo.py ART.png --maps OUT/ART --depth OUT/ART   # a local light through a perspective scene
```

`compare_video.py` and `local_light_demo.py` read the generator's files (`--maps` is the output path without the suffix;
`--depth` the stem of the `_da3` depth files) and need ffmpeg (else they write a GIF).

## Export to Unity

```bash
python export.py runs/full/E1_m/ckpt_best.pt --out pbr_net.onnx
```

Writes the same I/O as the shipped model (`image` → `normal`, `albedo`, `emissive`; preprocessing inside
the graph, matching the run's `--cues`) and checks it against PyTorch with ONNX Runtime.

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

## Files

| file | what it does |
|---|---|
| `experiments.py` | the plan: datasets, runs, evaluations, presets |
| `data_gen.py`, `synth.py`, `blender_passes.py`, `pbr_materials.py`, `data.py` | data generation and shard I/O |
| `model_torch.py`, `train.py` | network, preprocessing, losses, training |
| `evaluate.py`, `methods.py`, `baselines.py` | metrics, classical methods, external baselines |
| `props.py`, `evaluate_props.py`, `props_figure.py`, `props_combos.py` | extra-map estimators, their evaluation, example sheets, combination tests |
| `tools/contract_check.py` | checks generated files against the Eryxian map contract (exact indices against the sidecar, uniform order masks, unit flow vectors, exclusive glow groups, importer settings) |
| `depth_tools.py`, `da3/` | scene depth: the reference of `DepthTools.cs`, the Depth Anything 3 runner, exporter and evaluation |
| `local_train.py` | one command per stage on your own GPU (check, plan, data, train, validate, export, view) with quick / medium / full presets, a validation report and PBR map sets |
| `stylize.py` | painted-art looks for the synthetic renders (toon bands, painted highlights, chrome horizon, rim, outlines, flat paint, brush filters), labels kept |
| `blender_scenes.py` | Blender: random kitbashed hard-surface scenes with exact metal / roughness / base-colour passes, as multilayer EXR |
| `scenes_to_shards.py` | the Blender EXRs -> painted-style training pictures with their labels |
| `label_tool.py`, `label_tool.html` | the labelling page: click regions (Segment Anything or superpixels), brush, the model's sure regions, metal / roughness / glow layers |
| `study.py` | which data helps: one data source added per arm, same steps, seeds, bootstrapped intervals on your art |
| `paint_fx.py` | research option: painted lights, look-alikes and ink lines with line weight, on the fly in training (`--paint-glow`, `--paint-lines`) and as test sets |
| `pair_labels.py` | label files from generated pairs (lights off / on, clean / worn): alignment, colour match, unlabelled bands, both pictures |
| `refine_maps.py` | prototype post-process: sky (Depth Anything 3 or a picture-only estimate) and lights out of the metal map, a painted-light detector for the glow map, before / after sets for the viewer, scores on your labels |
| `art_labels.py` | your hand-labelled pictures (LABELING.md) -> training and test shards, `--preview` to check the labels |
| `tools/prelabel.py` | first-draft labels from a trained model, to correct instead of painting from nothing |
| `LABELING.md` | how to label your art: files, folders, what counts as metal, roughness levels, how many |
| `export_pbr.py` | map sets for a PBR renderer (every map, Unity / HDRP / glTF packs, a .glb quad) for pictures and test samples; `--serve` runs the viewer |
| `viewer/` | the browser viewer (`viewer.html`, `viewer.js` = `src/main.js` bundled with three.js 0.186.1, MIT; `npm install && npm run build` rebuilds it) |
| `evaluate_materials.py`, `material_compare.py`, `tools/fetch_ambientcg.py`, `tools/gltf_materials.py` | E12: scoring the material heads, roughness / metal sheets for any picture, CC0 materials from ambientCG, glTF atlases as material folders |
| `normals_alt.py`, `rubber/` | v0.6: the reference of `NormalVariants.cs` (solid / fluid normals, scene-depth slopes, depth light, rubber score), the rubber-sheet study and comparison videos |
| `export.py`, `export_onnx.py` | ONNX export for Unity Sentis |
| `report.py` | results tables and plots |
| `models/pbr_net_v2_jax.pkl` | the v2 weights (E0 reference, fine-tuning start) |
| `models/pbr_net_v3.onnx`, `models/pbr_net_v3.pt` | the multi-head v3 model now shipped in the Unity package |

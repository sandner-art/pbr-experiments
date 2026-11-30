# Maps: material heads, extra maps, normals, clean-up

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


## Extra maps (E10)

`data_gen.py --props` also stores ground truth for cast shadow, AO, roughness, metal, part ids, emitter ids,
flow orientation, tube thickness and height (and adds brushed-metal panels, which give flow its anisotropic
ground truth). `train.py --props` trains nine extra heads (shadow, AO, roughness, metal, flow, thickness, part
edges, curvature and a global key-light direction), with rotation / mirror augmentation that also turns the
flow field and the light. `evaluate_props.py` scores them against the classical estimators in `props.py`, the
Python reference of the Unity package's `Props.cs`; parity is tested function by function. With Blender
installed, `--source blender --props` gives ray-traced AO and shadows as an independent check.

Results of the CPU-scale run that the package's v3 model comes from: `results/PROPS_RESULTS.md`.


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

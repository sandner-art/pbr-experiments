# Files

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
| `art_labels.py` | your hand-labelled pictures (docs/labeling.md) -> training and test shards, `--preview` to check the labels |
| `tools/prelabel.py` | first-draft labels from a trained model, to correct instead of painting from nothing |
| `docs/labeling.md` | how to label your art: files, folders, what counts as metal, roughness levels, how many |
| `export_pbr.py` | map sets for a PBR renderer (every map, Unity / HDRP / glTF packs, a .glb quad) for pictures and test samples; `--serve` runs the viewer |
| `viewer/` | the browser viewer (`viewer.html`, `viewer.js` = `src/main.js` bundled with three.js 0.186.1, MIT; `npm install && npm run build` rebuilds it) |
| `evaluate_materials.py`, `material_compare.py`, `tools/fetch_ambientcg.py`, `tools/gltf_materials.py` | E12: scoring the material heads, roughness / metal sheets for any picture, CC0 materials from ambientCG, glTF atlases as material folders |
| `normals_alt.py`, `rubber/` | v0.6: the reference of `NormalVariants.cs` (solid / fluid normals, scene-depth slopes, depth light, rubber score), the rubber-sheet study and comparison videos |
| `export.py`, `export_onnx.py` | ONNX export for Unity Sentis |
| `report.py` | results tables and plots |
| `models/pbr_net_v2_jax.pkl` | the v2 weights (E0 reference, fine-tuning start) |
| `models/pbr_net_v3.onnx`, `models/pbr_net_v3.pt` | the multi-head v3 model now shipped in the Unity package |
| `tools/gallery.py` | the work folder's gallery: every picture x every model's maps (raw and cleaned), `gallery.json`, `--serve` for the viewer |
| `tools/albedo_study.py` | albedo check on any ONNX model: network albedo, the generator's `_albedo`, colour kept, lit with metal |
| `models.json` | which trained model is where (repository or GitHub release) |
| `albedo_light.py` | albedo from the picture's light: shading model (normals, key light, cast shadow, AO, fill, glow spill, depth), fitted per picture; `albedo_combined` used by the gallery |
| `tools/albedo_eval.py` | albedo methods scored on test sets with the true albedo: error, colour error, shadow leak |

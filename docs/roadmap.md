# Roadmap

Author: Dan Sandner. Repository: https://github.com/sandner-art/pbr-experiments

## Done

- First commit: the kit as it was, `.gitignore`, `models.json`, `THIRD_PARTY.md`, `tools/albedo_study.py`.
- README split into `docs/`.

## Work folder (not in git)

```
G:\pbr_work\
  data\            generated training data per preset         (--data-dir)
  labels\          train\<group>\..., test\<group>\..., pairs\  (hand labels, docs/labeling.md)
  gallery\         preview pictures by set: boards\, backgrounds\, items\ ...
  maps\<model>\<set>\<picture>_*.png   every model's maps, one folder per model
  runs\  results\
  gallery.json     manifest: picture -> set, train/test, labels, models with maps
```

Picture names are unique (they are the key everywhere). The train / test split lives only in `labels\`.

## Next

1. **Gallery and manifest**: `tools/gallery.py --root G:\pbr_work` exports missing maps for every model and
   picture, runs the clean-ups and writes `gallery.json`; the viewer opens the work folder once.
2. **Albedo from the picture's light**: shading from the light, normals, cast shadow and AO; glow and its spill
   subtracted; Depth Anything 3 depth as an option; scored against `tools/albedo_study.py`'s baseline.
3. **Unity PBR Preview reads `gallery.json`** (the same sets and models as the viewer).
4. **Albedo training**: a colour term in the loss and a fixed brightness level, more saturated synthetic colours,
   the albedo target graded with the picture, a shading head; study arms against full-m.
5. **Package layout**: code into `pbrkit/`, thin commands in `tools/`, presets in `configs/*.yaml`, the Unity
   package under `unity/com.local.texturemapgen/` (installable from the git URL with `?path=`).
6. **Models**: one GitHub release per trained model (ONNX + weights + REPORT.md), listed in `models.json`.

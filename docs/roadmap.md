# Roadmap

Author: Dan Sandner. Repository: https://github.com/sandner-art/pbr-experiments

## Done

- First commit: the kit as it was, `.gitignore`, `models.json`, `THIRD_PARTY.md`, `tools/albedo_study.py`.
- README split into `docs/`.
- Gallery and manifest: `tools/gallery.py`, the viewer's work-folder mode (docs/gallery.md).
- Albedo from the picture's light: `albedo_light.py`, scored by `tools/albedo_eval.py`, used in the gallery's clean
  columns (docs/albedo.md).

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

1. **Unity PBR Preview reads `gallery.json`** (the same sets and models as the viewer).
2. **The albedo in the generator**: port `albedo_combined` to the Unity generator's `_albedo` (and `export_pbr.py`);
   measure Depth Anything 3's depth on labelled art.
3. **Albedo training**: a colour term in the loss and a fixed brightness level, more saturated synthetic colours,
   the albedo target graded with the picture, a shading head; study arms against full-m.
4. **Package layout**: code into `pbrkit/`, thin commands in `tools/`, presets in `configs/*.yaml`, the Unity
   package under `unity/com.local.texturemapgen/` (installable from the git URL with `?path=`).
5. **Models**: one GitHub release per trained model (ONNX + weights + REPORT.md), listed in `models.json`.

# Repository plan

Author: Dan Sandner. Repository: https://github.com/sandner-art/pbr-experiments

## Now (first commit)

The scripts stay where they were (flat, run from the repo folder) so every command in README.md keeps working.
Added: `.gitignore` (data, runs, results, your pictures and trained models stay out of git), `models.json` (which
model is where), `THIRD_PARTY.md`, `tools/albedo_study.py`.

## Work folder (not in git)

```
G:\pbr_work\
  data\            generated training data per preset         (--data-dir)
  labels\          train\<group>\..., test\<group>\..., pairs\  (hand labels, LABELING.md)
  gallery\         preview pictures by set: boards\, backgrounds\, items\ ...
  maps\<model>\<set>\<picture>_*.png   every model's maps, one folder per model
  runs\  results\
  gallery.json     manifest: picture -> set, train/test, labels, models with maps
```

Picture names are unique (they are the key everywhere). The train / test split lives only in `labels\`.

## Next steps, one commit each

1. **Gallery**: `tools/gallery.py --root G:\pbr_work` exports missing maps for every model x picture, runs the
   clean-ups, writes `gallery.json`. The viewer opens the work folder once (set tree, any two models side by side,
   test pictures marked); the Unity PBR Preview reads the same manifest.
2. **Albedo from the picture's light**: shading = light x normals x (1 - cast shadow) x AO + ambient, light colour and
   level fitted per picture; glow and its spill subtracted; Depth Anything 3 depth for spill falloff and shadow
   checks; sky kept as the picture. Scored on test sets with true albedo (error, shadow leakage) and on art
   (colourfulness), against `tools/albedo_study.py`'s baseline.
3. **Albedo training**: a colour term in the loss and a fixed brightness level, more saturated synthetic colours,
   the albedo target graded with the picture, a shading head; study arms against full-m.
4. **Package layout**: code into `pbrkit/`, thin commands in `tools/`, presets in `configs/*.yaml`, the Unity
   package under `unity/com.local.texturemapgen/` (installable from the git URL with `?path=`).
5. **Models**: one GitHub release per trained model (ONNX + weights + REPORT.md), listed in `models.json`.

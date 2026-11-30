# Which data helps? The study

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

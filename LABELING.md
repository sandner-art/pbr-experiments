# Labelling your art for the material heads

The networks learned metal and roughness from rendered images. Painted art shows them by convention, so a few
hundred of your own pictures, labelled by hand, are what teaches the network your style (and the only way to
measure whether anything helped). This page is the format and the rules. `art_labels.py` reads it,
`tools/prelabel.py` makes a first draft of it, and `local_train.py ... --preset style --labels G:\art_labels` trains on it.

## What you label

| file | required | what it holds |
|---|---|---|
| `<name>.png` (or .jpg, .webp, .tga, .bmp, .tif) | yes | the picture itself, as it is used in the game |
| `<name>_metal.png` | yes | per pixel: **white = metal, black = not metal, transparent = not labelled** |
| `<name>_rough.png` | no | per pixel: **black = glossy, mid grey = satin, white = matte, transparent = not labelled** |
| `<name>_glow.png` | no | per pixel: **white = emits light, black = does not, transparent = not labelled** |

- Same size as the picture (or the same shape at another size: it is scaled with nearest-neighbour).
- **Transparent means "I don't know" or "not labelled yet"**: those pixels are left out of training and scoring.
  You never have to label a whole picture. A picture with only its armour and its sky labelled is useful.
- Hard edges are fine. Precision to 2–3 pixels at boundaries is enough; when unsure at an edge, leave a thin
  transparent gap rather than guessing.
- Without an alpha channel (a tool that cannot save transparency), a metal label's mid grey (40–60 %) means
  "not labelled"; every pixel of such a roughness label counts.

Nothing else is labelled: normals and albedo come from the synthetic data and are not trained on these pictures.

## Folders: train, test and groups

```
art_labels/
  train/                      pictures the network learns from
    mechs/                    any sub-folders: the first one is the picture's group
      mech_01.png
      mech_01_metal.png
      mech_01_rough.png       (optional)
    backgrounds/
    cards/
    ui/
  test/                       pictures that are only scored, never trained on
    mechs/
    backgrounds/
    ...
```

- **Groups** are just the first sub-folder name. The report scores metal per group, so name them by what you want
  to compare: `mechs`, `characters`, `environments`, `backgrounds`, `cards`, `ui`, `fx`.
- **test/ comes first.** Without it there is no way to tell whether the stylized data or the labels help. 60–100
  pictures spread over the groups is a good start.
- **Never put the same picture in both**: not a crop of it, not a recolour, not another frame of the same sprite
  sheet. The test score would then measure memory.
- Without `train/` and `test/` folders, a fifth of the pictures (a fixed hash of the name) are held out.

## The rules: what counts as metal

Decide once and label everything the same way. The default, and what the synthetic data and the ambientCG
materials use, is the **physical convention**, the one PBR shaders expect:

| it is | label |
|---|---|
| bare steel, iron, aluminium, chrome, gold, brass, copper, bronze, titanium | metal (white) |
| polished, brushed, scratched, rusty-but-still-shiny bare metal | metal |
| **painted** metal (painted armour, a painted hull), powder coat, enamel | **not metal** (black): the paint is what you see |
| worn edges and chips where bare metal shows through the paint | metal |
| heavy rust, oxide, patina that is no longer shiny | not metal |
| glossy plastic, lacquer, ceramic, glass, gems, water, wet stone, oil | not metal: shiny is not metal |
| skin, cloth, leather, wood, stone, rubber, plants | not metal |
| sky, clouds, haze, smoke, dust, particles, stars | not metal |
| glows, lights, lasers, energy, fire, UI glow | not metal |
| UI panels, card frames and backgrounds | the material they depict: a brushed-gold frame is metal, a flat colour panel is not |
| outlines and ink lines | transparent (leave them out) |
| anything you can't decide in two seconds | transparent |

If your effects want "anything that should get metallic reflections" instead (painted armour included), that is a
valid choice too: then label painted armour white everywhere, consistently, and say so in the folder's name
(`train_look/`) so you remember which convention a set uses. Don't mix the two in one set.

## The rules: roughness (optional)

Three levels are enough; nobody paints 0.37 vs 0.42 reliably.

| level | label | looks like |
|---|---|---|
| glossy | black | sharp, small highlights or mirror reflections: chrome, polished gold, glass, lacquer, wet surfaces |
| satin | mid grey (50 %) | soft, broad highlights: brushed metal, plastic, painted panels, skin, leather |
| matte | white | no visible highlight: cloth, rough stone, rubber, dust, sky and backgrounds |

Label roughness only where the highlight tells you; leave the rest transparent.

## The rules: glow (optional)

Glow means the surface **emits** light: it would shine in a dark room.

| it is | label |
|---|---|
| lamps, LEDs, screens, holograms, neon, glowing eyes, lasers, energy cores, fire, embers, lava, magic | glow (white) |
| the soft halo / bloom painted around a light | glow only where it is drawn as the light itself; leave the outer haze transparent |
| sunlit or brightly lit surfaces, specular highlights, white paint, snow | **not glow** (black): bright is not glowing |
| the sky, the sun, the moon, stars | not glow, unless your effects should treat them as lights: then glow, consistently |
| UI elements that are drawn lit up (active buttons, energy bars) | glow |

## Which pictures

- **Your own art, as it appears in the game**: whole backgrounds, card art, sprites and the crops you actually feed
  the generator. Use art you own or have a licence to train on.
- **Mix the content** (rough targets for the train side):
  - about 40 % with clear metal: armour, weapons, machinery, trims, jewellery;
  - about 30 % shiny things that are **not** metal: glossy plastic, painted armour, wet stone, glass, gems,
    skin and satin with highlights. These are what teach "shiny is not metal";
  - about 30 % backgrounds, skies, haze, particles, glows, card frames and UI: where the model currently
    sees metal that isn't there.
- **Vary the lighting**: rim-lit, low-key, coloured lights, flat UI lighting; close-ups and wide shots.
- **How many**: 60–100 on the test side first; then 300–500 on the train side should give most of the gain; 1,000
  or more if your styles vary a lot. These are rules of thumb, not measured for this model: the test side will tell.

## Fast labelling: the label tool

```
python label_tool.py --root G:\art_labels --model runs\local\full\m\ckpt_last.pt
```

opens a page in your browser with every picture under the folder. The picture is cut into regions: click a region
to label all of it, right-click to unlabel, drag across several; the brush (B) fixes details; G switches between
coarse and fine regions. Layers: metal, roughness, glow (L). With `--model`, M shows the model's guess and A
accepts the regions it is sure about (only where you have not labelled yet), F fills everything still unlabelled
with the current value (e.g. "the rest is not metal"). Ctrl+S saves; moving to another picture saves too. The files
are the ones described above, written next to each picture.

Regions come from Segment Anything when `pip install transformers` is done (it downloads `facebook/sam-vit-base`,
about 375 MB, the first time; on the GPU when there is one), otherwise from superpixels (`pip install
scikit-image`). Segment Anything follows object outlines; superpixels follow colour, so use fine regions or the
brush where they cross a boundary.

Other ways to make the same files:

1. **Start from the model's guess**:
   `python tools/prelabel.py --images G:\art --model runs\local\full\m\ckpt_last.pt --out G:\art_labels\train`
   copies each picture and writes `<name>_metal.png` with only the pixels the model is sure about (white or
   black); everything else is transparent. Correcting is much faster than painting from nothing. For the
   **test** side, check every pre-label pixel: a test set that copies the model's mistakes scores them as right.
2. **Paint** in Krita, Photoshop or GIMP: open the picture, add a transparent layer on top, paint white / black
   with a hard brush (or select with the magic wand / quick selection and fill), lower that layer's opacity while
   you work to see the picture, then export only the label layer as PNG with transparency, at the picture's size.
   Click-to-select tools (Segment Anything in CVAT or Label Studio, Photoshop's object selection) make it about
   3–5 minutes per picture.
3. **Check**: `python art_labels.py --root G:\art_labels --out G:\art_labels_shards --preview G:\art_labels_check` writes
   each picture with the labels tinted over it (metal red, not metal blue, unlabelled dimmed).

## Generated pairs

A generative model can make the same picture twice: lights off and on, clean and worn, painted and bare metal. The
difference is the label, and the unlit or clean version is the most useful "not glow" / "not metal" example there
is: same object, same colour, only the light or the material differs.

- **Name them** `<name>_a.png` (before: off, clean, painted) and `<name>_b.png` (after: on, worn, bare metal), in one
  folder; with inpainting add the mask as `<name>_mask.png` (white = where the generator was allowed to change).
- **Inpaint when you can.** Then paste the original back outside the mask (`--paste`), because the generator alters
  every pixel slightly even outside it. The only difference left is the change itself.
- **Whole-picture regenerations work too**: `pair_labels.py` aligns B to A (a shift and a smooth local flow of up to
  `--max-shift` pixels) and leaves a band around every change and every edge that still moved unlabelled. A slightly
  wrong edge left unlabelled costs nothing; labelled, it would teach the network that edges glow.
- **Run it**:

  ```powershell
  .\.venv\Scripts\python pair_labels.py --pairs G:\pairs --out G:\art_labels\train\pairs
  .\.venv\Scripts\python pair_labels.py --pairs G:\wear_pairs --out G:\art_labels\train\wear --layer metal --b-value 255 --a-value 0
  ```

  glow: the bright core of each change in B is glow, the same place in A is not glow, the bloom around it stays
  unlabelled. metal / rough: the whole change gets `--b-value` in B and `--a-value` in A. `--rest-a 0 --rest-b 0`
  also labels everything unchanged (only when you know nothing else in the pictures glows).
- **Check** the sheets in `.checks/` and open the folder in the label tool to fix what the difference got wrong. In
  tests on simulated pairs (a shift of up to 3 px, a 2 px wobble, colour drift, noise), 64–97 % of the labelled glow
  was within 3 px of the true light, and the thinnest lights (1–3 px lines) were the hardest.
- **Keep both pictures of a pair on the same side** (train or test), and check that the generator's terms allow
  training on its pictures.

## What happens with them

`art_labels.py` cuts each picture (at the generator's 1024 px) into 256 px tiles and stores the labels with a
per-pixel "labelled" mask. Training uses only the labelled pixels for metal and roughness, and nothing else from
these tiles. The report scores the test side: metal AP, the share of not-metal pixels called metal (the sky /
background mistake), and both per group.

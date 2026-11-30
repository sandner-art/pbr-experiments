# Albedo from the picture's light

## The problem

The networks' albedo comes out dark and nearly colourless on painted art (`tools/albedo_study.py`; the bundled v3 on
seven boards and two backgrounds):

| | median brightness (sRGB) | colourfulness |
|---|---|---|
| the pictures | 0.09–0.46 | 0.036–0.231 |
| network albedo | 0.13–0.15 for every picture | 0.009–0.019 |
| the generator's `_albedo` | always about 0.38 | 0.018–0.042 |

Two causes, both in training, not in the Blender data:
- **Dark**: the albedo loss ignores the overall brightness (it rescales the prediction by up to 4× before comparing),
  so the network's level is arbitrary; `export_pbr.py` writes it as it is.
- **Grey**: the training pictures have coloured key and fill lights while the albedo target keeps its colour, most
  synthetic surfaces are low-saturation, and painted samples are colour-graded without the target changing. The
  network learns that colour usually belongs to the light.

The lasting fix is in training (roadmap). `albedo_light.py` fixes the output now, without retraining.

## How albedo_light.py works

The picture is modelled as albedo × shading (+ glow), per colour channel:

    shading = a · AO  +  k · max(0, N·L) · lit  +  f · max(0, N·F)  +  s · spill

- **N, L, lit, AO**: the network's normals, key-light direction, cast-shadow mask and AO. With Depth Anything 3's
  depth, the cast shadow is also traced from the depth (half each).
- **F**: a fill light from the opposite side. **spill**: the light the glows throw on nearby surfaces (the glow's
  colour, blurred; with depth, mostly onto surfaces at the depth of the light).
- **a, k, f, s** are fitted per picture and per channel: neighbouring pixels of the same colour (likely the same
  material) must get the same albedo, so their brightness ratio is their shading ratio (a robust fit in log ratios).
  A coloured key light against a differently coloured ambient comes out as different coefficients per channel.

Two ways to use it:

- **`albedo_from_light`**: the shading entirely from that model.
- **`albedo_combined`** (used by the gallery): *how much* light from the network's own shading (picture brightness ÷
  network-albedo brightness), *what colour* of light from the model above. The network removes shadows well where
  it was trained; the model removes the coloured light the network turned into grey.

Both then:
- leave the picture's overall palette in the albedo (painted art: the palette is the design) and remove only the
  difference between lit and shadowed parts, lamp tints included;
- fill the albedo inside glows from around them (the light itself is the emission map);
- keep the picture in the sky (Depth Anything 3's sky mask);
- set the brightness to the picture's median, but at least 0.08 linear (sRGB 0.31): a dark painting is dark
  because of its light.

## How it scores

`tools/albedo_eval.py` on procedural test sets with the true albedo (v3; 40 samples each; metal and glowing pixels
left out). *error*: RMSE in sRGB after the best overall brightness factor; *colour error*: colour difference with
brightness removed; *shadow leak*: how much darker the albedo is in cast shadow than in the light, relative to the
truth, in stops (0 = shadows fully removed).

| method | procedural |  |  | painted procedural |  |  | with reflections |  |  |
|---|---|---|---|---|---|---|---|---|---|
| | error | colour | leak | error | colour | leak | error | colour | leak |
| the picture itself | 0.103 | 0.182 | −2.15 | 0.089 | 0.173 | −0.81 | 0.070 | 0.158 | −2.11 |
| network albedo | 0.082 | 0.189 | +0.11 | 0.073 | 0.204 | +0.01 | 0.068 | 0.209 | −0.11 |
| generator `_albedo` | 0.081 | 0.188 | +0.11 | 0.072 | 0.205 | +0.01 | 0.067 | 0.208 | −0.11 |
| colour kept | 0.082 | 0.183 | −0.57 | 0.069 | 0.172 | −0.19 | 0.061 | 0.158 | −0.33 |
| light model | 0.084 | 0.177 | −1.69 | 0.079 | 0.171 | −0.51 | 0.062 | 0.151 | −1.60 |
| light model + depth¹ | 0.078 | 0.173 | −0.84 | 0.080 | 0.171 | −0.26 | 0.059 | 0.150 | −0.71 |
| light model, true maps² | 0.070 | 0.165 | −0.46 | 0.082 | 0.170 | +0.21 | 0.053 | 0.149 | −0.46 |
| **combined** | **0.077** | 0.181 | −0.32 | **0.068** | 0.172 | −0.04 | **0.059** | 0.157 | −0.20 |
| combined + depth¹ | 0.077 | 0.179 | −0.32 | 0.068 | 0.172 | −0.04 | 0.059 | 0.157 | −0.20 |

¹ the sample's true height as the depth: an upper bound for what Depth Anything 3 can add.
² the model fed the true normals, shadow, AO and light: how far the model itself goes.

- **combined** has the lowest error on all three sets and a better colour than the network (it keeps the colour the
  network greys out), with little shadow left in it (0.04–0.32 stops).
- **The light model alone** leaves shadows in, because v3's cast-shadow head finds only a fraction of the shadows
  (it marks 4–6 % of the pixels where 15–20 % are in shadow). **Depth** halves that leak; with the network's own
  shading (combined) it adds nothing on these sets. On painted art, where the network's shading is less reliable,
  depth may matter more: not measured yet (Depth Anything 3 needs its weights on your machine).
- **These test sets come from the same renderer v3 was trained on**, which favours the network. Your art has no
  true albedo; there, combined keeps the picture's colourfulness (0.037–0.235 against the pictures' 0.036–0.231)
  and brightness.

## Using it

- **The gallery**: the `<model>+clean` columns use `albedo_combined` with the cleaned glow, and Depth Anything 3's
  sky and depth when `<picture>_da3*.f32` files are next to the picture or in `<work folder>\da3`.
- **Scoring a change**: `python tools\albedo_eval.py --model <checkpoint> --test "<shards>" ... --out <folder>`.
- **A quick look at any ONNX model**: `python tools\albedo_study.py --onnx <model.onnx> --images <folder> --out <folder>`.

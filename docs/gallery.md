# The gallery: every picture, every model, one viewer

`tools/gallery.py` keeps a work folder of pictures, labels and model outputs in order and writes one manifest,
`gallery.json`. The viewer reads the manifest, so you open the work folder once instead of picking folders.

## The work folder

```
G:\pbr_work\
  gallery\boards\runner.png            pictures to look at, one folder per set (boards, backgrounds, items ...)
  gallery\backgrounds\...
  labels\test\mechs\magnet.png         your labelled pictures (docs/labeling.md): they join the gallery,
  labels\test\mechs\magnet_metal.png   marked test or train
  labels\train\props\...
  models.json                          the models to compare (written by --model)
  maps\v3\boards\runner_*.png          written: every map of every picture, one folder per model
  maps\v3+clean\boards\...             written: the same after the clean-ups
  gallery.json                         written: the manifest
  viewer.html, viewer.js               written: the viewer
  data\  runs\  results\               training (local_train.py --data-dir G:\pbr_work\data ...)
```

- **Picture names are the key** in every folder and in the manifest. Keep them unique; a second picture with a name
  already used is listed with a suffix and a warning.
- **Train or test** is decided only by `labels\train` and `labels\test`. A gallery picture with the same name as a
  labelled one takes its split and its labels; the viewer marks it. Test pictures are for scoring only.
- **Sets** are the folders under `gallery\` (`unsorted` for pictures directly in it) and `test/<group>`,
  `train/<group>` for labelled pictures that are not in the gallery.

## Commands

```powershell
.\.venv\Scripts\python tools\gallery.py --root G:\pbr_work --model v3=models\pbr_net_v3.pt
.\.venv\Scripts\python tools\gallery.py --root G:\pbr_work --model full-m=G:\pbr_work\runs\local\full\m\ckpt_last.pt
.\.venv\Scripts\python tools\gallery.py --root G:\pbr_work                 # later: only what is new or changed
.\.venv\Scripts\python tools\gallery.py --root G:\pbr_work --serve         # update, then the viewer in the browser
```

- **Models** are training checkpoints (`.pt`) or ONNX files as the Unity generator uses them (`.onnx`, needs
  `onnxruntime`). `--model name=path` adds or replaces one in `models.json`; without any, the repository's v3 is used.
- **Each model gets two columns**: `<model>` (the network's maps as they come out) and `<model>+clean` (sky and
  lights taken out of the metal, painted lights added to the glow: `refine_maps.py`; Depth Anything 3's sky is used
  when `<picture>_da3_sky.f32` is next to the picture or in `G:\pbr_work\da3`). `--no-clean` leaves them out.
- **Only what changed is made again**: a map set is remade when the picture or the model file changed, or with
  `--force`. 8 pictures x 2 models x 2 columns took 95 s on a CPU; an update with nothing new takes under a second.
- **Every map set** has what `export_pbr.py` writes: albedo, normal (network and Hybrid), height, roughness, metal,
  AO, emission and the packed maps for Unity, glTF and Unreal; `--glb` adds a glTF quad.

## The viewer

- `gallery.py --serve` opens it at `http://localhost:8766/viewer.html` (any browser). The server lists no folders,
  so the training data in the work folder is not exposed; it only answers on this computer.
- Without the server, in Chrome or Edge: open `viewer\viewer.html` (or the copy in the work folder), **Open work
  folder…**, pick `G:\pbr_work`. The browser remembers it: next time **Reopen pbr_work** (it asks for permission).
- The list is grouped by set; test and training pictures carry a badge, and the filter shows all, test, training or
  unlabelled pictures. A and B pick any two model columns; the files panel links every map and the picture's labels.

# Depth Anything 3 for the texture map generator

[Depth Anything 3](https://github.com/ByteDance-Seed/depth-anything-3) (ByteDance Seed, 2025) estimates depth from
a single picture. The generator turns that depth into maps and masks it cannot get from the picture alone:
nearness for parallax, distance for fog, a sky mask, the ground plane with the height above it (low fog and water
that follow the scene), occlusion edges, and the large-scale shape of top-down art.

| file | what it does |
|---|---|
| `da3_maps.py` | runs DA3 on your NVIDIA GPU (PyTorch, CUDA) and writes `<name>_da3.json`, `<name>_da3_depth.f32`, `<name>_da3_sky.f32` beside each texture. The Unity window's **Run Depth Anything 3** button calls it. |
| `da3_setup.py` | checks a Python and installs what DA3 needs (the window's **Set up Python…** button) |
| `vendor/` | the Depth Anything 3 network code (an unmodified subset of the official code, Apache-2.0) |
| `da3_onnx.py` | exports a DA3 model to ONNX at a fixed size, for running inside Unity (Sentis) instead of Python |
| `da3_eval.py` | (in `pbr_experiments/da3/` only) measures what depth adds: low fog, large-scale height, normals, ground fit |

## Which model

| model | size | outputs | licence |
|---|---|---|---|
| **DA3MONO-LARGE** (recommended) | 0.35 B | relative depth + sky | Apache-2.0 |
| DA3METRIC-LARGE | 0.35 B | metric depth + sky | Apache-2.0 |
| DA3-BASE | 0.12 B | depth + camera (field of view) | Apache-2.0 |
| DA3-SMALL | 0.08 B | depth + camera | Apache-2.0 |
| DA3-LARGE-1.1, DA3-GIANT-1.1, DA3NESTED-GIANT-LARGE-1.1 | 0.35–1.4 B | depth + camera | CC BY-NC 4.0 (non-commercial) |

Licences are from the official model table on GitHub. (The Hugging Face card of DA3-LARGE-1.1 says Apache-2.0;
the GitHub table says CC BY-NC 4.0, so treat the LARGE / GIANT checkpoints as non-commercial unless the authors
clarify.) Mono Large is the model trained for single pictures; the any-view models (BASE, SMALL, LARGE, GIANT)
are aimed at several views but also give the field of view, which `--fov-model depth-anything/DA3-BASE` adds to a
Mono Large run. All of them fit easily in 8 GB of VRAM at the default resolution.

## Setup (Windows or Linux, NVIDIA GPU)

**In Unity:** *Depth → Source: Depth Anything 3 file*, then **Set up Python…**. It checks the Python in the *Python*
field (`python` = the one on PATH), shows what is missing and installs it:

* a few small pip packages: omegaconf, einops, addict, safetensors, huggingface_hub (+ hf_xet), opencv-python-headless,
  pillow, numpy;
* PyTorch with CUDA, when PyTorch is missing or was installed without CUDA (the default `pip install torch` on Windows
  is CPU-only): about 2.5-3 GB from download.pytorch.org, the build chosen from your NVIDIA driver (cu130, cu128 or
  cu126). You can put it into that Python or into a **separate environment** (`%LOCALAPPDATA%\TextureMapGen\da3env`),
  which leaves your Python's own PyTorch alone; the *Python* field then points to it;
* the model weights (Mono Large about 1.3 GB, once, into the Hugging Face cache), then a short test on the GPU.

The Depth Anything 3 network code is included (`vendor/`, Apache-2.0, see `vendor/NOTICE.md`), so nothing is installed
from GitHub and no git is needed. **Run Depth Anything 3** (or generating with *Run before generating* on) offers the
setup by itself when the Python lacks something.

**By hand**, the same steps:

```bash
python da3_setup.py --check                      # what is there and what is missing
python da3_setup.py --install                    # install into this Python, download the model, test
python da3_setup.py --install --venv C:\da3env   # or into a separate environment
# or entirely by hand:
pip install omegaconf einops addict safetensors huggingface_hub hf_xet opencv-python-headless pillow
pip install torch --index-url https://download.pytorch.org/whl/cu128   # the CUDA build for your driver (pytorch.org)
python da3_maps.py --selftest                    # downloads the model and runs it once
```

Messages you can ignore on Windows: *"cache-system uses symlinks ... your machine does not support them"* (the cache
still works, it just uses more disk; Developer Mode removes it) and *"Xet Storage is enabled ... hf_xet not installed"*
(downloads fall back to plain HTTP; the setup installs hf_xet).

From a terminal:

```bash
python da3_maps.py Assets/Backgrounds --png                         # every image in the folder, with previews
python da3_maps.py forest.png --fov-model depth-anything/DA3-BASE   # plus the field of view
python da3_maps.py forest.png --process-res 1008                    # finer depth edges (DA3 was trained at 504)
```

## Inside Unity instead (Sentis)

```bash
python da3_onnx.py --model depth-anything/DA3MONO-LARGE --size 504x280 --out da3mono_large_504x280.onnx
```

Import the `.onnx` into the project, choose **Depth model in Unity (Sentis)**, pick it, and the preset
**Depth Anything 3 export**. The size is fixed at export (504 x 280 suits 16:9; 504 x 378 for 4:3; 504 x 504
square); pictures of another shape are stretched to it. Mono Large in fp32 is about 1.3 GB. Every operator in the
exported graph is on Sentis's supported list and the graph has no cubic resize, but Sentis has not run it on a
GPU here, so the Python route is the tested one. `--no-simplify` skips onnxsim, which needs several GB of RAM for
the large models.

## The files

`<name>_da3_depth.f32` is float32, little-endian, row 0 at the top, `width` x `height` from the JSON (the network's
resolution, e.g. 504 x 284); larger = farther. `<name>_da3_sky.f32` is the sky score of mono / metric models (sky
where it is above 0.3, the official threshold). `<name>_da3.json` holds `width`, `height`, `larger_is_farther`,
`fov_v` (radians, 0 = unknown), the model, its licence, the processing resolution, the source size and the time.
The generator resizes the depth to the map, fills the sky with the 99th-percentile depth (the official
post-process), and derives everything else. A depth file older than its texture is rerun by **Run before
generating** and reported in the preview.

## What depth adds (measured with `da3_eval.py`)

`da3_eval.py` scores the derived maps against ground truth: on the procedural test textures (true height and
normals) and on synthetic perspective scenes (ground, boxes, sky, known camera). Without a GPU it runs with
perfect, blurred or warped depth, which bounds what a depth model can add and how much error the ground fit
tolerates; with `--depth da3:depth-anything/DA3MONO-LARGE` it measures the real model and writes contact sheets of
your backgrounds (`--images`). Results: `pbr_experiments/results/da3/`.

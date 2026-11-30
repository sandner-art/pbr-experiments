# Vendored Depth Anything 3 code

`depth_anything_3/` is an unmodified subset of the official Depth Anything 3 code
(https://github.com/ByteDance-Seed/depth-anything-3, commit 3d835ec1a5802d64a8b8b15f817a1ab54809bfe4, 2026-07-27),
Copyright (c) 2025 ByteDance Ltd. and/or its affiliates, licensed under the Apache License 2.0 (`LICENSE` here).

Kept: the network (`model/`: DINOv2 backbone, DPT / DualDPT heads, camera encoder and decoder), the utilities it imports
(`utils/alignment.py`, `constants.py`, `geometry.py`, `logger.py`, `ray_utils.py`), `cfg.py`, and the configs of the six
public models. Left out: the API, exporters, Gaussian-splatting head, apps, benchmarks and services, which pull in
dependencies (moviepy, open3d, pycolmap, xformers, gsplat ...) that inference does not need.

Added: `depth_anything_3/__init__.py` (a comment, so the copy is a regular package). No file was changed.

The model weights are not included; `da3_maps.py` downloads them from Hugging Face on first use. Their licences are
listed in `../README.md` (Mono Large, Metric Large, Base, Small: Apache-2.0; Large, Giant, Nested: CC BY-NC 4.0).

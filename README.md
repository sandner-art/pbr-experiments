# pbr-experiments

Dan Sandner · https://github.com/sandner-art/pbr-experiments

Training, evaluation and tools for the networks behind the Texture Map Generator (Unity): normals, albedo, glow,
metal, roughness, AO and more from one painted or rendered picture. You train on your own GPU, compare models on
fixed test sets and on your own art, and look at the results as lit PBR materials.

## Quick start (Windows, PowerShell)

```powershell
cd G:\pbr-experiments
python -m venv .venv
.\.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python local_train.py all --preset quick --data-dir G:\pbr_work\data          # proves the chain works
```

Then open `viewer\viewer.html` in Chrome or Edge to look at the results as lit PBR materials.

## Where things live

| | where | in git |
|---|---|---|
| code, docs, viewer, small reference models | this repository | yes |
| trained models | GitHub releases, listed in `models.json` | no |
| training data, runs, results | your work folder, e.g. `G:\pbr_work\data`, `runs`, `results` | no |
| your pictures and hand labels | `G:\pbr_work\gallery`, `G:\pbr_work\labels` | no |

Picture names are the key everywhere, so keep them unique. Whether a picture is for training or testing is decided
only by where its labels are (`labels\train` or `labels\test`).

## Documentation

| page | what it covers |
|---|---|
| [docs/setup.md](docs/setup.md) | installing, GPU check, Linux / macOS |
| [docs/training.md](docs/training.md) | `local_train.py` presets, painted-art training, exporting to Unity |
| [docs/labeling.md](docs/labeling.md) | labelling your art: files, rules, the label tool, generated pairs |
| [docs/study.md](docs/study.md) | which data helps: study arms, painted lights and ink lines |
| [docs/maps.md](docs/maps.md) | material heads, extra maps, normal variants, `refine_maps.py` |
| [docs/data.md](docs/data.md) | the training data and the evaluation |
| [docs/depth.md](docs/depth.md) | Depth Anything 3 |
| [docs/experiments.md](docs/experiments.md) | the experiment plan and what was verified |
| [docs/files.md](docs/files.md) | every script in one table |
| [docs/roadmap.md](docs/roadmap.md) | what comes next |

Third-party code and data: [THIRD_PARTY.md](THIRD_PARTY.md).

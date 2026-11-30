# Setup

Windows (PowerShell; Windows PowerShell 5 has no `&&`, so one command per line):

```powershell
cd G:\pbr-experiments
python -m venv .venv
.\.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu126    # the CUDA build, first
.\.venv\Scripts\python -m pip install -r requirements.txt
$env:PYTHONUTF8 = "1"                           # UTF-8 for the reports (once per PowerShell window)
.\.venv\Scripts\python local_train.py check --preset medium
```

**Install the CUDA build of PyTorch first.** On Windows, a plain `pip install torch` (and so
`pip install -r requirements.txt` on its own) installs a CPU-only PyTorch, and everything then runs on the CPU.
`check` says which one you have (`GPU: …` or `CPU only: …`), and `train` stops for medium and full when there is
no GPU. To swap a CPU build for the CUDA one:
`.\.venv\Scripts\python -m pip uninstall -y torch`, then the install line above. cu126 runs on any recent NVIDIA
driver.

No activation is needed when you call `.venv\Scripts\python` directly. To activate anyway, run
`.\.venv\Scripts\Activate.ps1`; if PowerShell refuses to run scripts, first run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`. In cmd.exe, use `.venv\Scripts\activate.bat`.

**What runs where.**
- **On the CPU**, by design: rendering the training images (`data`) and the classical parts of the evaluation.
- **On the GPU**: training, and the network's inference in `validate`.

The report's "Machine and time" section says which device each part used.

Linux / macOS:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # PyTorch: pick the CUDA build for your driver from pytorch.org
# optional: pip install bpy                # Blender Cycles data (E8)
# optional: pip install diffusers transformers accelerate   # Marigold baseline
```

"""Checks and prepares a Python for Depth Anything 3 (the Unity window's "Set up Python" button runs this).

    python da3_setup.py --check                          # what is there, what is missing (last line: DA3SETUP_JSON {...})
    python da3_setup.py --install                        # install what is missing into THIS Python, download the model, test it
    python da3_setup.py --install --venv C:\\da3env       # create a separate environment there and set it up instead
    python da3_setup.py --install --torch cu128          # choose the PyTorch CUDA build (default: from the NVIDIA driver)

What --install does:
  1. pip installs the small packages DA3 needs that are missing: numpy, omegaconf, einops, addict, safetensors,
     huggingface_hub (+ hf_xet for faster downloads), opencv-python-headless, pillow. (The DA3 network code itself is
     vendored next to this script; nothing is installed from GitHub.)
  2. PyTorch: when it is missing, or installed without CUDA while an NVIDIA driver is present, it is replaced by the
     CUDA build from download.pytorch.org (about 2.5-3 GB): cu130 for drivers with CUDA 13, cu128 for 12.8+, cu126 for
     12.6+, trying the next one down if a build is not offered. --torch skip leaves PyTorch alone.
  3. Downloads the model weights into the Hugging Face cache and runs da3_maps.py --selftest on the GPU.
"""
import argparse, importlib.util, json, os, re, shutil, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
SMALL = [("numpy", "numpy"), ("omegaconf", "omegaconf"), ("einops", "einops"), ("addict", "addict"),
         ("safetensors", "safetensors"), ("huggingface_hub", "huggingface_hub"), ("cv2", "opencv-python-headless"),
         ("PIL", "pillow")]
OPTIONAL = [("hf_xet", "hf_xet")]
CUDA_BUILDS = [("cu130", (13, 0)), ("cu128", (12, 8)), ("cu126", (12, 6))]
TORCH_INDEX = "https://download.pytorch.org/whl/"


def say(*a):
    print(*a, flush=True)


def run(cmd, check=False):
    say("> " + " ".join(f'"{c}"' if " " in c else c for c in cmd))
    p = subprocess.run(cmd)
    if check and p.returncode != 0:
        raise SystemExit(f"command failed ({p.returncode})")
    return p.returncode


def pip(*args):
    return run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--progress-bar", "off", *args])


def torch_state():
    """(version, cuda available, cuda version, gpu name) from a fresh interpreter, so a just-installed torch counts."""
    code = ("import json, torch; c = torch.cuda.is_available(); "
            "print(json.dumps([torch.__version__, c, torch.version.cuda, torch.cuda.get_device_name(0) if c else None]))")
    try:
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
        if out.returncode == 0:
            return json.loads(out.stdout.strip().splitlines()[-1])
    except Exception:
        pass
    return [None, False, None, None]


def nvidia():
    """(gpu name, driver version, CUDA version the driver supports, memory MB) from nvidia-smi, or Nones."""
    exe = shutil.which("nvidia-smi") or (r"C:\Windows\System32\nvidia-smi.exe" if os.name == "nt" else None)
    if not exe or not os.path.exists(exe):
        return None, None, None, None
    try:
        head = subprocess.run([exe], capture_output=True, text=True, timeout=30).stdout
        m = re.search(r"CUDA Version:\s*([\d.]+)", head)
        q = subprocess.run([exe, "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=30).stdout.strip().splitlines()
        name, drv, mem = [x.strip() for x in q[0].split(",")] if q else (None, None, None)
        return name, drv, (m.group(1) if m else None), (int(float(mem)) if mem else None)
    except Exception:
        return None, None, None, None


def cuda_builds_for(driver_cuda):
    if not driver_cuda:
        return []
    v = tuple(int(x) for x in driver_cuda.split(".")[:2])
    return [b for b, need in CUDA_BUILDS if v >= need]


def weights_cached(model):
    try:
        from huggingface_hub import try_to_load_from_cache
        return isinstance(try_to_load_from_cache(model, "model.safetensors"), str)
    except Exception:
        return False


def check(model):
    v = sys.version_info
    tv, tcuda, tcv, tgpu = torch_state() if importlib.util.find_spec("torch") else [None, False, None, None]
    gname, drv, dcuda, mem = nvidia()
    pip_ok = subprocess.run([sys.executable, "-m", "pip", "--version"], capture_output=True).returncode == 0
    info = dict(python=sys.executable, version=f"{v.major}.{v.minor}.{v.micro}", version_ok=(3, 9) <= (v.major, v.minor),
                in_venv=sys.prefix != getattr(sys, "base_prefix", sys.prefix), pip_ok=pip_ok,
                missing=[p for m, p in SMALL if importlib.util.find_spec(m) is None],
                optional_missing=[p for m, p in OPTIONAL if importlib.util.find_spec(m) is None],
                torch=tv, torch_cuda=bool(tcuda), torch_cuda_version=tcv, gpu=tgpu or gname, driver=drv, driver_cuda=dcuda,
                gpu_memory_mb=mem, cuda_builds=cuda_builds_for(dcuda), model=model, weights_cached=weights_cached(model))
    info["needs_torch"] = tv is None or (not tcuda and bool(dcuda))
    info["ready"] = info["version_ok"] and not info["missing"] and tv is not None and (tcuda or not dcuda) and info["weights_cached"]
    say(f"Python {info['version']} at {sys.executable}" + (" (virtual environment)" if info["in_venv"] else ""))
    say(f"PyTorch: {tv or 'not installed'}" + (f", CUDA {tcv} on {tgpu}" if tcuda else (" (no CUDA)" if tv else "")))
    say(f"NVIDIA: {gname or 'no driver found'}" + (f", driver {drv} (CUDA up to {dcuda}), {mem} MB" if gname else ""))
    say("missing packages: " + (", ".join(info["missing"]) or "none"))
    say(f"model {model}: " + ("downloaded" if info["weights_cached"] else "not downloaded yet"))
    # no nulls in the machine-readable line (Unity's JsonUtility reads it into plain fields)
    clean = {k: (0 if k == "gpu_memory_mb" else "") if v is None else v for k, v in info.items()}
    say("DA3SETUP_JSON " + json.dumps(clean))
    return info


def install_torch(choice, info):
    if choice == "skip":
        return True
    tv, tcuda = info["torch"], info["torch_cuda"]
    if info["driver_cuda"] and not info["cuda_builds"] and choice == "auto":
        say(f"your NVIDIA driver supports CUDA {info['driver_cuda']}; PyTorch's CUDA builds need 12.6 or newer. Update the "
            "driver (nvidia.com/drivers) and run the setup again for GPU speed; DA3 runs on the CPU until then.")
    if tv and (tcuda or not info["driver_cuda"]) and choice == "auto":
        say(f"PyTorch {tv} is fine ({'CUDA' if tcuda else 'no NVIDIA driver found, CPU'}); left alone.")
        return True
    builds = [choice] if choice.startswith("cu") or choice == "cpu" else (info["cuda_builds"] or ["cpu"])
    if builds == ["cpu"] and tv:
        return True
    present = [p for p in ("torch", "torchvision", "torchaudio") if importlib.util.find_spec(p)]
    if tv:
        say(f"replacing PyTorch {tv} (no CUDA) with the CUDA build ...")
        run([sys.executable, "-m", "pip", "uninstall", "-y", *present])
    pkgs = ["torch"] + [p for p in present if p != "torch"]
    for b in builds:
        say(f"installing {' '.join(pkgs)} ({b}) from {TORCH_INDEX}{b} - about 2.5-3 GB, this takes a while ...")
        if pip(*pkgs, "--index-url", TORCH_INDEX + b) == 0:
            st = torch_state()
            say(f"PyTorch now: {st[0]}, CUDA available: {st[1]} ({st[3] or '-'})")
            if st[1] or b == "cpu":
                return True
        say(f"the {b} build did not install or does not see the GPU; trying the next one")
    return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--install", action="store_true")
    ap.add_argument("--venv", default=None, help="create (or reuse) a virtual environment here and set it up instead")
    ap.add_argument("--torch", default="auto", help="auto | skip | cu130 | cu128 | cu126 | cpu")
    ap.add_argument("--model", default="depth-anything/DA3MONO-LARGE")
    ap.add_argument("--fov-model", default="", help="also download and test this field-of-view model (e.g. depth-anything/DA3-BASE)")
    a = ap.parse_args()
    if not a.install:
        check(a.model)
        return
    if a.venv:
        vpy = os.path.join(a.venv, "Scripts", "python.exe") if os.name == "nt" else os.path.join(a.venv, "bin", "python")
        if not os.path.exists(vpy):
            say(f"creating a virtual environment in {a.venv} ...")
            run([sys.executable, "-m", "venv", a.venv], check=True)
            run([vpy, "-m", "pip", "install", "--disable-pip-version-check", "--progress-bar", "off", "--upgrade", "pip"])
        code = subprocess.run([vpy, os.path.abspath(__file__), "--install", "--torch", a.torch, "--model", a.model]
                              + (["--fov-model", a.fov_model] if a.fov_model else [])).returncode
        say(f"DA3SETUP_PYTHON {vpy}")
        sys.exit(code)
    info = check(a.model)
    if not info["version_ok"]:
        raise SystemExit(f"Python {info['version']} is too old; DA3 needs 3.9 or newer.")
    if not info["pip_ok"]:
        raise SystemExit("pip is not available in this Python (python -m ensurepip --upgrade adds it).")
    todo = info["missing"] + info["optional_missing"]
    if todo:
        say("installing " + ", ".join(todo) + " ...")
        if pip(*info["missing"]) != 0:
            raise SystemExit("pip could not install " + ", ".join(info["missing"]))
        if info["optional_missing"]:
            pip(*info["optional_missing"])                      # faster Hugging Face downloads; fine without
    if not install_torch(a.torch, info):
        raise SystemExit("PyTorch with CUDA could not be installed; see the messages above (an older NVIDIA driver may "
                         "need updating, or pass --torch cu126 / --torch skip).")
    say(f"downloading and testing {a.model} ...")
    code = subprocess.run([sys.executable, os.path.join(HERE, "da3_maps.py"), "--selftest", "--model", a.model]).returncode
    if code != 0:
        raise SystemExit(f"the self-test failed (exit code {code}); see the messages above.")
    if a.fov_model and a.fov_model != a.model:
        say(f"downloading and testing the field-of-view model {a.fov_model} ...")
        if subprocess.run([sys.executable, os.path.join(HERE, "da3_maps.py"), "--selftest", "--model", a.fov_model]).returncode != 0:
            say(f"WARNING: {a.fov_model} did not pass its test; depth still works, the field of view then comes from the window's setting.")
    say("DA3SETUP_DONE ok")


if __name__ == "__main__":
    main()

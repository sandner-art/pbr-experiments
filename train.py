"""
Train the multi-head U-Net on shards (PyTorch, one GPU, mixed precision).

  python train.py --name base --train "data/synth512/shard_*" --val "data/val_synth/shard_*" \
      --width m --cues both --steps 60000 --batch 16 --crop 256 --ema 0.999

Everything the experiments vary is a flag: --cues (input cue channels), --width, --limit (training-set size),
--train (which data: colour / white lights, decals on / off, Blender, PBR materials), --w-curl (integrability).

Outputs in runs/<name>/: config.json, log.csv, val.csv, summary.json (time, device), ckpt_last.pt, ckpt_best.pt (lowest validation normal
error). Export with  python export.py runs/<name>/ckpt_best.pt
"""
import argparse, contextlib, csv, json, math, os, random, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, RandomSampler

import model_torch as MT
from data import TorchShards


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--train", nargs="+", required=True, help="shard globs")
    ap.add_argument("--train-weights", nargs="+", type=float, default=None,
                    help="one weight per --train glob: its share of the drawn samples (e.g. 0.6 0.4 for procedural + real materials)")
    ap.add_argument("--val", nargs="+", default=None)
    ap.add_argument("--limit", type=int, default=0, help="use only the first N training samples (data-size curve)")
    ap.add_argument("--val-n", type=int, default=64)
    ap.add_argument("--width", default="m", help="xs | s | m | l, or comma-separated channels")
    ap.add_argument("--cues", default="both", choices=list(MT.CUES))
    ap.add_argument("--no-norm", action="store_true", help="no GroupNorm (the first JAX model)")
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--crop", type=int, default=256, help="random crop after preprocessing the full sample; 0 = full")
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--min-lr", type=float, default=5e-5)
    ap.add_argument("--warmup", type=int, default=0, help="default: 2%% of the steps")
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--ema", type=float, default=0.0, help="EMA decay of the weights (0 = off); EMA weights are evaluated and exported")
    ap.add_argument("--w-curl", type=float, default=0.0, help="integrability loss weight")
    ap.add_argument("--props", action="store_true", help="train the extra heads (shadow, AO, roughness, metal, flow, "
                    "thickness, part edges, curvature, light direction); needs property shards")
    ap.add_argument("--photo-aug", type=float, default=0.0, help="share of samples darkened (low-key exposure) and / or hazed "
                    "(smooth fog of a random colour) before the network, targets unchanged: dark or foggy art is not metal")
    ap.add_argument("--amp", default="auto", choices=["auto", "bf16", "fp16", "off"])
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--init", default=None, help="start from a torch checkpoint or a JAX .pkl")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--paint-glow", type=float, default=0.0, help="research option: share of training samples that get "
                                                                   "painted lights and look-alikes (paint_fx.py), with --props")
    ap.add_argument("--paint-lines", type=float, default=0.0, help="research option: share of training samples that get "
                                                                    "painted ink lines with line weight (paint_fx.py)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--val-every", type=int, default=2000)
    return ap.parse_args()


def amp(dev, dtype):
    if dtype is None:
        return contextlib.nullcontext()
    return torch.autocast(device_type=dev.split(":")[0], dtype=dtype)


# ------------------------------------------------------------------ GPU-side batch preparation
def decode(batch, device):
    r, a, n, e = (t.to(device, non_blocking=True) for t in batch[:4])
    r = r.permute(0, 3, 1, 2).float() / 255
    a = a.permute(0, 3, 1, 2).float() / 255
    xy = n.permute(0, 3, 1, 2).float() / 127.5 - 1
    nz = torch.sqrt(torch.clamp(1 - (xy ** 2).sum(1, keepdim=True), 0, 1))
    n = torch.cat([xy, nz], 1)
    n = n / n.norm(dim=1, keepdim=True).clamp(min=1e-6)
    e = e[:, None].float() / 255
    return r, a, n, e


def decode_props(batch, device):
    """Property targets -> dict of float tensors (B,C,H,W), light (B,3)."""
    sh, ao, ro, me, fl, rad, ed, cv, li, lm, kn = (t.to(device, non_blocking=True) for t in batch[4:])
    f = fl.permute(0, 3, 1, 2).float() / 255
    P = dict(shadow=sh[:, None].float() / 255, ao=ao[:, None].float() / 255, rough=ro[:, None].float() / 255,
             metal=me[:, None].float() / 255, flow=f[:, :2] * 2 - 1, radius=rad[:, None].float() / 16,
             edges=ed[:, None].float(), curv=cv[:, None].float(), light=li.float())
    lm = lm.long()
    if bool((lm != 7).any()):                       # some pixels are not labelled (hand-labelled pictures)
        P["metal_mask"] = (lm & 1).bool()[:, None].float()
        P["rough_mask"] = (lm & 2).bool()[:, None].float()
        P["glow_mask"] = (lm & 4).bool()[:, None].float()
    return P, kn.float()


def augment(r, a, n, e, gen, props=None):
    """Per-sample rot90 / mirror, with the matching rotation of the normal vectors (OpenGL, y up), the flow
    orientation field (cos2θ, sin2θ) and the light direction."""
    outs = [[], [], [], []]
    pkeys = [k for k in (props or {}) if k != "light"]
    pouts = {k: [] for k in (props or {})}
    for i in range(r.shape[0]):
        k = int(torch.randint(4, (1,), generator=gen))
        flip = bool(torch.randint(2, (1,), generator=gen))
        ri, ai, ni, ei = r[i], a[i], n[i], e[i]
        pi = {key: props[key][i] for key in (props or {})}
        if k:
            ri, ai, ni, ei = (torch.rot90(t, k, (1, 2)) for t in (ri, ai, ni, ei))
            for key in pkeys:
                pi[key] = torch.rot90(pi[key], k, (1, 2))
            for _ in range(k):                      # image turned 90 deg CCW: (x, y) -> (-y, x)
                ni = torch.stack([-ni[1], ni[0], ni[2]])
                if props:
                    L = pi["light"]
                    pi["light"] = torch.stack([-L[1], L[0], L[2]])
                    pi["flow"] = -pi["flow"]        # theta + 90 deg flips both cos2θ and sin2θ
        if flip:
            ri, ai, ni, ei = (torch.flip(t, (2,)) for t in (ri, ai, ni, ei))
            ni = torch.stack([-ni[0], ni[1], ni[2]])
            if props:
                for key in pkeys:
                    pi[key] = torch.flip(pi[key], (2,))
                L = pi["light"]
                pi["light"] = torch.stack([-L[0], L[1], L[2]])
                pi["flow"] = torch.stack([pi["flow"][0], -pi["flow"][1]])   # theta -> pi - theta
        for o, t in zip(outs, (ri, ai, ni, ei)):
            o.append(t)
        for key in pouts:
            pouts[key].append(pi[key])
    res = [torch.stack(o) for o in outs]
    if props:
        return res, {key: torch.stack(v) for key, v in pouts.items()}
    return res


def photo_aug(r, gen, p):
    """Low-key exposure (x0.15..1 in linear light) and smooth haze (density 0.15..0.6, a random grey-blue colour) on a
    share p of the samples; the targets stay as they are."""
    if p <= 0:
        return r
    B, _, H, W = r.shape
    out = []
    for i in range(B):
        x = r[i]
        if float(torch.rand(1, generator=gen)) < p:
            lin = MT.srgb_to_lin(x) * (0.15 + 0.85 * float(torch.rand(1, generator=gen)))
            x = torch.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin.clamp(min=0.0031308) ** (1 / 2.4) - 0.055)
        if float(torch.rand(1, generator=gen)) < p * 0.6:
            g = torch.rand((1, 1, 4, 4), generator=gen).to(x.device)
            field = F.interpolate(g, size=(H, W), mode="bicubic", align_corners=False)[0].clamp(0, 1)
            dens = 0.15 + 0.45 * float(torch.rand(1, generator=gen))
            c = 0.25 + 0.5 * float(torch.rand(1, generator=gen))
            fog = torch.tensor([c * 0.9, c * 0.97, c * 1.05], device=x.device).view(3, 1, 1).clamp(0, 1)
            x = x * (1 - dens * field) + fog * dens * field
        out.append(x.clamp(0, 1))
    return torch.stack(out)


def crop(tensors, size, gen):
    if not size:
        return tensors
    H, W = tensors[0].shape[2:]
    out = [[] for _ in tensors]
    for i in range(tensors[0].shape[0]):
        y = int(torch.randint(0, H - size + 1, (1,), generator=gen))
        x = int(torch.randint(0, W - size + 1, (1,), generator=gen))
        for o, t in zip(out, tensors):
            o.append(t[i, :, y:y + size, x:x + size])
    return [torch.stack(o) for o in out]


class WeightedStream(torch.utils.data.Sampler):
    """Endless weighted draws with replacement, 4096 at a time (WeightedRandomSampler would draw them all up front)."""

    def __init__(self, weights, generator):
        self.w, self.gen = weights.double(), generator

    def __iter__(self):
        while True:
            yield from torch.multinomial(self.w, 4096, replacement=True, generator=self.gen).tolist()

    def __len__(self):
        return 10 ** 9


# ------------------------------------------------------------------ validation
@torch.no_grad()
def validate(model, loader, device, cues, amp_dtype):
    model.eval()
    errs, alb, ious = [], [], []
    for batch in loader:
        r, a, n, e = decode(batch, device)
        H, W = r.shape[2:]
        Hp, Wp = (H + 15) // 16 * 16, (W + 15) // 16 * 16
        x = F.pad(r, (0, Wp - W, 0, Hp - H), mode="reflect")
        with amp(device, amp_dtype):
            nxy, al, logit = model.forward_features(MT.preprocess(x, cues))
        nxy, al, logit = nxy[..., :H, :W].float(), al[..., :H, :W].float(), logit[..., :H, :W].float()
        nn_ = MT.full_normal(nxy)
        errs += torch.rad2deg(torch.acos(torch.clamp((nn_ * n).sum(1), -1, 1))).mean((1, 2)).tolist()
        # albedo: gain-invariant RMSE in sRGB, one gain fitted in linear space
        al_l, gt_l = MT.srgb_to_lin(al), MT.srgb_to_lin(a)
        g = (al_l * gt_l).sum((1, 2, 3), keepdim=True) / ((al_l * al_l).sum((1, 2, 3), keepdim=True) + 1e-9)
        fit = torch.where(al_l * g <= 0.0031308, al_l * g * 12.92, 1.055 * torch.clamp(al_l * g, 0.0031308, 1) ** (1 / 2.4) - 0.055)
        alb += torch.sqrt(((fit.clamp(0, 1) - a) ** 2).mean((1, 2, 3))).tolist()
        pe, ge = torch.sigmoid(logit) > 0.5, e > 0.1
        for i in range(r.shape[0]):
            if ge[i].sum() >= 5:
                ious.append(float((pe[i] & ge[i]).sum() / ((pe[i] | ge[i]).sum() + 1e-9)))
    model.train()
    return dict(normal_err=float(np.mean(errs)), albedo_rmse=float(np.mean(alb)), glow_iou=float(np.mean(ious)) if ious else float("nan"))


# ------------------------------------------------------------------ main
def main():
    a = parse()
    torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed)
    dev = a.device
    run = os.path.join(a.out, a.name)
    os.makedirs(run, exist_ok=True)
    width = a.width if a.width in MT.WIDTHS else tuple(int(c) for c in a.width.split(","))

    if a.init and a.init.endswith(".pkl"):
        import pickle
        model = MT.from_jax_params(pickle.load(open(a.init, "rb")), cues=a.cues, props=a.props)
    else:
        model = MT.UNet(cues=a.cues, width=width, norm=not a.no_norm, props=a.props)
        if a.init:
            ck = torch.load(a.init, map_location="cpu")
            missing = model.load_state_dict(ck.get("ema") or ck["model"], strict=False)
            print("init from", a.init, "missing:", len(missing.missing_keys), "unexpected:", len(missing.unexpected_keys))
    model.to(dev)
    print(f"model {MT.n_params(model) / 1e6:.2f} M parameters, cues={a.cues}, width={width}", flush=True)

    ema = None
    if a.ema > 0:
        ema = MT.UNet(cues=model.cues, width=model.ch, norm=model.norm_layers, props=model.props).to(dev)
        ema.load_state_dict(model.state_dict())
        ema.requires_grad_(False)

    if dev.startswith("cuda"):
        amp_dtype = {"auto": torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
                     "bf16": torch.bfloat16, "fp16": torch.float16, "off": None}[a.amp]
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    else:
        amp_dtype = None if a.amp in ("auto", "off") else {"bf16": torch.bfloat16, "fp16": torch.float16}[a.amp]
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
    if dev.startswith("cuda"):
        p = torch.cuda.get_device_properties(torch.device(dev))
        device_name = f"{p.name}, {p.total_memory / 2**30:.1f} GB, CUDA {torch.version.cuda}"
    else:
        device_name = "CPU" + ("" if torch.cuda.is_available() else
                               (" (this PyTorch has no CUDA)" if torch.version.cuda is None else " (no CUDA GPU found)"))
    print(f"device: {dev} ({device_name}), PyTorch {torch.__version__}, mixed precision: "
          f"{str(amp_dtype).replace('torch.', '') if amp_dtype else 'off'}", flush=True)

    a.workers = min(a.workers, os.cpu_count() or 1)
    if (a.paint_glow or a.paint_lines) and not a.props:
        raise SystemExit("--paint-glow / --paint-lines need --props (property shards)")
    train_ds = TorchShards(a.train, limit=a.limit or None, props=a.props, paint=dict(glow=a.paint_glow, lines=a.paint_lines))
    sizes = {}
    for p, part in zip(train_ds.s.paths, train_ds.s.parts):
        sizes.setdefault(tuple(part["render"].shape[1:3]), []).append(p)
    if len(sizes) > 1:                                  # a batch is stacked before it is cropped: one size for all
        raise SystemExit("training shards of different sizes: " + "; ".join(f"{s[0]}x{s[1]}: {v[0]}" + (f" (+{len(v) - 1})" if len(v) > 1 else "")
                                                                          for s, v in sizes.items()))
    gen = torch.Generator().manual_seed(a.seed)
    if a.train_weights:
        if len(a.train_weights) != len(a.train):
            raise SystemExit("--train-weights needs one weight per --train glob")
        sampler = WeightedStream(torch.as_tensor(train_ds.sample_weights(a.train, a.train_weights)), gen)
    else:
        sampler = RandomSampler(train_ds, replacement=True, num_samples=10 ** 9, generator=gen)
    loader = DataLoader(train_ds, batch_size=a.batch, sampler=sampler,
                        num_workers=a.workers, pin_memory=dev.startswith("cuda"), drop_last=True, persistent_workers=a.workers > 0)
    val_loader = None
    if a.val:
        val_ds = TorchShards(a.val, limit=a.val_n)
        val_loader = DataLoader(val_ds, batch_size=max(1, min(8, a.batch)), shuffle=False, num_workers=min(2, a.workers))
    print(f"train {len(train_ds)} samples at {train_ds.s.res} px" + (f", val {len(val_ds)}" if a.val else ""), flush=True)

    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    warm = a.warmup or max(100, a.steps // 50)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                              (a.min_lr + 0.5 * (a.lr - a.min_lr) * (1 + math.cos(math.pi * (s - warm) / max(1, a.steps - warm)))) / a.lr)
    fwd = torch.compile(model.forward_features) if a.compile else model.forward_features
    json.dump(dict(vars(a), model=model.config(), n_params=MT.n_params(model), n_train=len(train_ds), device_name=device_name, torch=torch.__version__),
              open(os.path.join(run, "config.json"), "w"), indent=1)

    logf = open(os.path.join(run, "log.csv"), "w", newline="")
    pnames = ["shadow", "ao", "rough", "metal", "flow", "thick", "edges", "curv", "light"] if a.props else []
    log = csv.writer(logf); log.writerow(["step", "loss", "normal", "albedo", "emissive", "curl"] + pnames + ["lr", "s_per_it"])
    valf = open(os.path.join(run, "val.csv"), "w", newline="")
    vlog = csv.writer(valf); vlog.writerow(["step", "normal_err", "albedo_rmse", "glow_iou"])
    aug_gen = torch.Generator().manual_seed(a.seed + 1)
    best, hist, t0 = 1e9, [], time.time()
    it = iter(loader)

    def save(path, step, val=None):
        torch.save(dict(model=model.state_dict(), ema=ema.state_dict() if ema is not None else None,
                        config=model.config(), args=vars(a), step=step, val=val), path)

    for step in range(1, a.steps + 1):
        batch = next(it)
        r, al, n, e = decode(batch, dev)
        if a.props:
            P, known = decode_props(batch, dev)
            (r, al, n, e), P = augment(r, al, n, e, aug_gen, P)
        else:
            r, al, n, e = augment(r, al, n, e, aug_gen)
        r = photo_aug(r, aug_gen, a.photo_aug)
        x = MT.preprocess(r, model.cues)                       # on the full sample, like inference on a whole image
        if a.props:
            keys = [k for k in P if k != "light"]
            cr = crop([x, al, n, e] + [P[k] for k in keys], a.crop, aug_gen)
            x, al, n, e = cr[:4]
            P.update(dict(zip(keys, cr[4:])))
            with amp(dev, amp_dtype):
                o = model.forward_all(x)
            o = {k: v.float() for k, v in o.items()}
            loss, parts = MT.losses((o["nxy"], o["albedo"], o["emissive"]), n, al, e, a.w_curl, emi_known=known[:, 9],
                                    base_known=known[:, 10:12], emi_mask=P.get("glow_mask"))
            pl, pparts = MT.prop_losses(o, P, known=known)
            loss = loss + pl
            parts.update(pparts)
        else:
            with amp(dev, amp_dtype):
                out = fwd(x)
            loss, parts = MT.losses(tuple(o.float() for o in out), n, al, e, a.w_curl)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
        scaler.step(opt); scaler.update(); sched.step()
        if ema is not None:
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.lerp_(pm, 1 - a.ema)
                for be, bm in zip(ema.buffers(), model.buffers()):
                    be.copy_(bm)
        hist.append([loss.item(), parts["normal"].item(), parts["albedo"].item(), parts["emissive"].item(),
                     parts["curl"].item() if "curl" in parts else 0.0] + [parts[k].item() for k in pnames])
        if step % a.log_every == 0:
            h = np.mean(hist[-a.log_every:], 0)
            spi = (time.time() - t0) / step
            log.writerow([step, *np.round(h, 5), f"{sched.get_last_lr()[0]:.2e}", f"{spi:.3f}"]); logf.flush()
            print(f"{step:6d} loss {h[0]:.4f} n {h[1]:.4f} alb {h[2]:.4f} emi {h[3]:.4f}" + (f" curl {h[4]:.4f}" if a.w_curl else "") +
                  ("".join(f" {k} {v:.3f}" for k, v in zip(pnames, h[5:])) if a.props else "") +
                  f"  {spi:.3f}s/it  eta {spi * (a.steps - step) / 60:.0f} min", flush=True)
        if val_loader is not None and (step % a.val_every == 0 or step == a.steps):
            v = validate(ema if ema is not None else model, val_loader, dev, model.cues, amp_dtype)
            vlog.writerow([step, round(v["normal_err"], 4), round(v["albedo_rmse"], 5), round(v["glow_iou"], 4)]); valf.flush()
            print(f"        val: normal {v['normal_err']:.3f} deg, albedo RMSE {v['albedo_rmse']:.4f}, glow IoU {v['glow_iou']:.3f}", flush=True)
            if v["normal_err"] < best:
                best = v["normal_err"]
                save(os.path.join(run, "ckpt_best.pt"), step, v)
        if step % a.val_every == 0 or step == a.steps:
            save(os.path.join(run, "ckpt_last.pt"), step)
    if val_loader is None:
        save(os.path.join(run, "ckpt_best.pt"), a.steps)
    took = time.time() - t0
    json.dump(dict(steps=a.steps, seconds=round(took, 1), seconds_per_step=round(took / max(a.steps, 1), 4), device=dev,
                   device_name=device_name, torch=torch.__version__, mixed_precision=str(amp_dtype).replace("torch.", "") if amp_dtype else "off",
                   best_val_normal_err=None if best == 1e9 else round(best, 3)),
              open(os.path.join(run, "summary.json"), "w"), indent=1)
    print(f"done in {took / 60:.1f} min on {device_name}", flush=True)


if __name__ == "__main__":
    main()

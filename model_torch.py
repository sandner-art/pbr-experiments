"""
PyTorch port of the multi-head U-Net (model.py / export_onnx.py), layer for layer, so trained weights convert
to the JAX parameter layout and export through the same verified ONNX builder.

  image (B,3,H,W) sRGB 0..1
    -> preprocess(): sRGB*2-1, normalised log luminance, [de-lit log luminance], [chroma-edge weight]
       (exactly the operations inside pbr_net.onnx, so training sees what Unity feeds)
    -> U-Net: 5 levels, two 3x3 conv + [GroupNorm(8 ch/group)] + GELU(tanh) per block, avg-pool down,
       bilinear (half-pixel) up, skip concat [up, skip]
    -> heads: normal xy (tanh*0.999), albedo (sigmoid), emissive (logit; sigmoid at inference)
    -> with props=True, nine more channels and a global head:
       shadow (logit, 1 = in shadow), ao (sigmoid), roughness (sigmoid), metal (logit), flow (tanh x2:
       c*cos2θ, c*sin2θ), thickness (sigmoid, radius / 8 px), part edges (logit), curvature (tanh of
       4 * LoG of the height: + creases, - edges), and the key-light direction from the pooled bottleneck.
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

WIDTHS = {
    "xs": (16, 32, 64, 112, 160),     # the shipped model (1.2 M parameters)
    "s": (24, 48, 96, 160, 224),
    "m": (32, 64, 128, 224, 320),
    "l": (48, 96, 192, 320, 448),
}
CUES = {"none": (False, False), "lum": (True, False), "chroma": (False, True), "both": (True, True)}
PROP_CHANNELS = (("shadow", 1), ("ao", 1), ("rough", 1), ("metal", 1), ("flow", 2), ("thick", 1), ("edges", 1), ("curv", 1))
N_PROP = sum(c for _, c in PROP_CHANNELS)


def n_inputs(cues):
    lum, chroma = CUES[cues]
    return 4 + int(lum) + int(chroma)


# ------------------------------------------------------------------ preprocessing (matches export_onnx.preprocess)
def _gauss(sigma, device):
    r = int(4.0 * sigma + 0.5)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    return torch.tensor(k / k.sum(), dtype=torch.float32, device=device), r


def blur(x, sigma):
    """Separable Gaussian, truncate 4, numpy-'reflect' padding (ONNX Pad reflect)."""
    C = x.shape[1]
    k, r = _gauss(sigma, x.device)
    x = F.pad(x, (r, r, 0, 0), mode="reflect")
    x = F.conv2d(x, k.view(1, 1, 1, -1).repeat(C, 1, 1, 1), groups=C)
    x = F.pad(x, (0, 0, r, r), mode="reflect")
    return F.conv2d(x, k.view(1, 1, -1, 1).repeat(C, 1, 1, 1), groups=C)


def srgb_to_lin(x):
    return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def preprocess(img, cues="both"):
    """img (B,3,H,W) sRGB 0..1 -> (B, n_inputs(cues), H, W). Always runs in float32."""
    lum, chroma = CUES[cues]
    with torch.autocast(device_type=img.device.type, enabled=False):
        x = img.float().clamp(0, 1)
        lin = srgb_to_lin(x)
        Y = 0.2126 * lin[:, 0:1] + 0.7152 * lin[:, 1:2] + 0.0722 * lin[:, 2:3]
        l = torch.log(Y + 1e-3)
        d = l - l.mean((2, 3), keepdim=True)
        std = torch.sqrt((d * d).mean((2, 3), keepdim=True))
        ch = [x * 2 - 1, d / (std + 1e-6)]
        if lum:
            ch.append((l - blur(l, 16.0)) * 1.5)
        if chroma:
            le = lin + 1e-3
            c = (le / le.sum(1, keepdim=True))[:, :2]
            cb = F.pad(blur(c, 1.0), (1, 1, 1, 1), mode="reflect")
            sm = torch.tensor([1.0, 2.0, 1.0], device=img.device)
            dv = torch.tensor([-1.0, 0.0, 1.0], device=img.device)
            kc = (torch.outer(sm, dv) / 8.0).view(1, 1, 3, 3).repeat(2, 1, 1, 1)
            kr = (torch.outer(dv, sm) / 8.0).view(1, 1, 3, 3).repeat(2, 1, 1, 1)
            gc, gr = F.conv2d(cb, kc, groups=2), F.conv2d(cb, kr, groups=2)
            g = (gc * gc + gr * gr).sum(1, keepdim=True)
            ch.append(1.0 / (1.0 + g / 0.02 ** 2) * 2 - 1)
        return torch.cat(ch, 1)


# ------------------------------------------------------------------ network
class ConvAct(nn.Module):
    def __init__(self, cin, cout, norm):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 3, padding=1)
        self.norm = nn.GroupNorm(max(1, cout // 8), cout, eps=1e-5) if norm else None
        nn.init.normal_(self.conv.weight, 0.0, math.sqrt(2.0 / (9 * cin)))   # same init as model.py
        nn.init.zeros_(self.conv.bias)

    def forward(self, x):
        x = self.conv(x)
        if self.norm is not None:
            x = self.norm(x)
        return F.gelu(x, approximate="tanh")


class UNet(nn.Module):
    def __init__(self, cues="both", width="xs", norm=True, cout=6, props=False):
        super().__init__()
        ch = WIDTHS[width] if isinstance(width, str) else tuple(width)
        self.cues, self.width, self.norm_layers, self.ch, self.props = cues, width, norm, ch, props
        if props:
            cout = 6 + N_PROP
        cin = n_inputs(cues)
        self.enc = nn.ModuleList()
        c_prev = cin
        for c in ch:
            self.enc.append(nn.Sequential(ConvAct(c_prev, c, norm), ConvAct(c, c, norm)))
            c_prev = c
        self.dec = nn.ModuleList()
        for i in range(len(ch) - 2, -1, -1):
            self.dec.append(nn.Sequential(ConvAct(ch[i + 1] + ch[i], ch[i], norm), ConvAct(ch[i], ch[i], norm)))
        self.head = nn.Conv2d(ch[0], cout, 1)
        nn.init.normal_(self.head.weight, 0.0, math.sqrt(2.0 / ch[0]))
        nn.init.zeros_(self.head.bias)
        self.light = nn.Linear(ch[-1], 3) if props else None

    def _trunk(self, x):
        skips = []
        for i, blk in enumerate(self.enc):
            x = blk(x)
            if i < len(self.enc) - 1:
                skips.append(x)
                x = F.avg_pool2d(x, 2)
        bottleneck = x
        for blk, s in zip(self.dec, skips[::-1]):
            x = blk(torch.cat([F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False), s], 1))
        return self.head(x).float(), bottleneck

    def forward_features(self, x):
        """x: preprocessed input. Returns (nxy, albedo, emissive logit)."""
        y, _ = self._trunk(x)
        return torch.tanh(y[:, 0:2]) * 0.999, torch.sigmoid(y[:, 2:5]), y[:, 5:6]

    def forward_all(self, x):
        """All outputs as a dict of raw values (logits where a sigmoid / BCE applies)."""
        y, b = self._trunk(x)
        out = dict(nxy=torch.tanh(y[:, 0:2]) * 0.999, albedo=torch.sigmoid(y[:, 2:5]), emissive=y[:, 5:6])
        if self.props:
            c = 6
            for name, k in PROP_CHANNELS:
                out[name] = y[:, c:c + k]
                c += k
            g = self.light(b.float().mean((2, 3)))
            L = torch.cat([g[:, :2], torch.sigmoid(g[:, 2:3])], 1)
            out["light"] = L / L.norm(dim=1, keepdim=True).clamp(min=1e-6)
        return out

    def forward(self, img):
        return self.forward_features(preprocess(img, self.cues))

    def config(self):
        return dict(cues=self.cues, width=self.width if isinstance(self.width, str) else list(self.ch), norm=self.norm_layers,
                    props=self.props)


def full_normal(nxy):
    nz = torch.sqrt(torch.clamp(1 - (nxy ** 2).sum(1, keepdim=True), 1e-4, 1))
    n = torch.cat([nxy, nz], 1)
    return n / n.norm(dim=1, keepdim=True)


def n_params(m):
    return sum(p.numel() for p in m.parameters())


# ------------------------------------------------------------------ losses (model.loss_fn, plus optional terms)
def losses(out, n_gt, alb_gt, emi_gt, w_curl=0.0, emi_known=None, base_known=None, emi_mask=None):
    """out = (nxy, alb, emi_logit); n_gt (B,3,H,W) unit; alb_gt (B,3,H,W) sRGB; emi_gt (B,1,H,W) 0..1.
    emi_known: optional (B,) 0/1, the samples whose emission is known (the emissive loss averages over those).
    base_known: optional (B, 2) 0/1, the samples with a normal / albedo target (hand-labelled pictures have none).
    emi_mask: optional (B,1,H,W) 1 = this pixel's glow is labelled (hand-labelled pictures label part of a picture)."""
    nxy, alb, logit = out
    n = full_normal(nxy)
    ps = lambda x: x.flatten(1).mean(1)
    def avg(per, k):
        if base_known is None:
            return per.mean()
        w = base_known[:, k].to(per.dtype)
        return (per * w).sum() / w.sum().clamp(min=1.0)
    l_n = avg(ps(1 - (n * n_gt).sum(1)) + ps((nxy - n_gt[:, :2]).abs()), 0)
    # albedo: gain-invariant L1 (exposure / light intensity are ambiguous) + gradient L1
    g = (alb * alb_gt).sum((1, 2, 3), keepdim=True) / ((alb * alb).sum((1, 2, 3), keepdim=True) + 1e-6)
    g = g.clamp(0.25, 4.0).detach()
    a = alb * g
    l_a = avg(ps((a - alb_gt).abs()), 1)
    l_ag = avg(ps(((a[..., :, 1:] - a[..., :, :-1]) - (alb_gt[..., :, 1:] - alb_gt[..., :, :-1])).abs()) +
               ps(((a[..., 1:, :] - a[..., :-1, :]) - (alb_gt[..., 1:, :] - alb_gt[..., :-1, :])).abs()), 1)
    # emissive pixels are rare: positive-weighted BCE so the head does not collapse to 0
    t = (emi_gt > 0.1).float()
    if emi_known is None:
        l_e = F.binary_cross_entropy_with_logits(logit, t, pos_weight=torch.tensor(50.0, device=logit.device)) * 0.2
    else:
        pe = F.binary_cross_entropy_with_logits(logit, t, pos_weight=torch.tensor(50.0, device=logit.device), reduction="none")
        m = emi_known.to(pe.dtype)
        if emi_mask is None:
            pe = pe.flatten(1).mean(1)
        else:
            pe = (pe * emi_mask).flatten(1).sum(1) / emi_mask.flatten(1).sum(1).clamp(min=1.0)
            m = m * (emi_mask.flatten(1).sum(1) > 0).to(m.dtype)
        l_e = (pe * m).sum() / m.sum().clamp(min=1.0) * 0.2
    total = 2.0 * l_n + l_a + l_ag + 0.5 * l_e
    parts = dict(normal=l_n.detach(), albedo=l_a.detach(), emissive=l_e.detach())
    if w_curl > 0:
        # integrability: a real surface has curl-free slopes (dp/drow == dq/dcol)
        nz = n[:, 2:3].clamp(min=1e-3)
        p, q = -n[:, 0:1] / nz, n[:, 1:2] / nz
        curl = (p[..., 1:, :-1] - p[..., :-1, :-1]) - (q[..., :-1, 1:] - q[..., :-1, :-1])
        l_c = curl.abs().mean()
        total = total + w_curl * l_c
        parts["curl"] = l_c.detach()
    return total, parts


def prop_losses(out, t, w=None, known=None):
    """out: forward_all() dict; t: targets dict on the same crop (shadow = 1 lit, ao, rough, metal 0..1;
    flow (B,2,H,W); radius px; edges 0/1; curv (tanh-scaled); light (B,3)). known: optional (B, 9) 0/1 per
    sample and term, in data.PROP_NAMES order (real PBR materials have no part ids, flow or tubes); each term is
    then averaged over the samples that have it."""
    w = w or {}
    bce = F.binary_cross_entropy_with_logits
    per_sample = lambda x: x.flatten(1).mean(1)
    per = {}
    per["shadow"] = per_sample(bce(out["shadow"], 1 - t["shadow"], reduction="none")) * w.get("shadow", 0.5)
    per["ao"] = per_sample((torch.sigmoid(out["ao"]) - t["ao"]).abs()) * w.get("ao", 1.0)
    # hand-labelled pictures: only the labelled pixels count (t["metal_mask"], t["rough_mask"]: 1 = labelled)
    def masked(x, key):
        mk = t.get(key)
        if mk is None:
            return per_sample(x)
        return (x * mk).flatten(1).sum(1) / mk.flatten(1).sum(1).clamp(min=1.0)
    per["rough"] = masked((torch.sigmoid(out["rough"]) - t["rough"]).abs(), "rough_mask") * w.get("rough", 0.5)
    per["metal"] = masked(bce(out["metal"], t["metal"], reduction="none"), "metal_mask") * w.get("metal", 0.3)
    per["flow"] = per_sample((torch.tanh(out["flow"]) - t["flow"]).abs()) * w.get("flow", 1.0)
    per["thick"] = per_sample((torch.sigmoid(out["thick"]) - (t["radius"] / 8).clamp(0, 1)).abs()) * w.get("thick", 1.0)
    per["edges"] = per_sample(bce(out["edges"], t["edges"], pos_weight=torch.tensor(4.0, device=t["edges"].device), reduction="none")) * w.get("edges", 0.3)
    per["curv"] = per_sample((torch.tanh(out["curv"]) - t["curv"]).abs()) * w.get("curv", 1.0)
    per["light"] = (1 - (out["light"] * t["light"]).sum(1)) * w.get("light", 0.2)
    names = ("shadow", "ao", "rough", "metal", "flow", "thick", "edges", "curv", "light")
    ls = {}
    for i, k in enumerate(names):
        if known is None:
            ls[k] = per[k].mean()
        else:
            m = known[:, i].to(per[k].dtype)
            mk = t.get(k + "_mask")
            if mk is not None:                                          # a sample with no labelled pixel adds nothing
                m = m * (mk.flatten(1).sum(1) > 0).to(m.dtype)
            ls[k] = (per[k] * m).sum() / m.sum().clamp(min=1.0)
    return sum(ls.values()), {k: v.detach() for k, v in ls.items()}


# ------------------------------------------------------------------ conversion to / from the JAX layout
def to_jax_params(model):
    """state -> dict(enc=[[{w (HWIO), b, g, beta}, ...]], dec=..., head={w, b}) as numpy (export_onnx.build input)."""
    def conv(ca):
        p = {"w": ca.conv.weight.detach().cpu().float().numpy().transpose(2, 3, 1, 0),
             "b": ca.conv.bias.detach().cpu().float().numpy()}
        if ca.norm is not None:
            p["g"] = ca.norm.weight.detach().cpu().float().numpy()
            p["beta"] = ca.norm.bias.detach().cpu().float().numpy()
        return p
    return {
        "enc": [[conv(b[0]), conv(b[1])] for b in model.enc],
        "dec": [[conv(b[0]), conv(b[1])] for b in model.dec],
        "head": {"w": model.head.weight.detach().cpu().float().numpy().transpose(2, 3, 1, 0),
                 "b": model.head.bias.detach().cpu().float().numpy()},
        **({"light": {"w": model.light.weight.detach().cpu().float().numpy().T,
                      "b": model.light.bias.detach().cpu().float().numpy()}} if model.props else {}),
    }


def from_jax_params(params, cues="both", props=False):
    """Builds a UNet holding the weights of a JAX checkpoint (data/ckpt_v2.pkl). With props=True the extra head
    channels (and the light head) start from their random init and the six original channels are copied."""
    ch = tuple(int(np.asarray(b[1]["w"]).shape[3]) for b in params["enc"])
    norm = "g" in params["enc"][0][0]
    m = UNet(cues=cues, width=ch, norm=norm, props=props)
    def load(ca, p):
        ca.conv.weight.data = torch.tensor(np.asarray(p["w"]).transpose(3, 2, 0, 1).copy())
        ca.conv.bias.data = torch.tensor(np.asarray(p["b"]).copy())
        if ca.norm is not None:
            ca.norm.weight.data = torch.tensor(np.asarray(p["g"]).copy())
            ca.norm.bias.data = torch.tensor(np.asarray(p["beta"]).copy())
    for blk, ps in zip(m.enc, params["enc"]):
        load(blk[0], ps[0]); load(blk[1], ps[1])
    for blk, ps in zip(m.dec, params["dec"]):
        load(blk[0], ps[0]); load(blk[1], ps[1])
    hw = torch.tensor(np.asarray(params["head"]["w"]).transpose(3, 2, 0, 1).copy())
    hb = torch.tensor(np.asarray(params["head"]["b"]).copy())
    if hw.shape[0] == m.head.weight.shape[0]:
        m.head.weight.data, m.head.bias.data = hw, hb
    else:
        m.head.weight.data[:hw.shape[0]] = hw
        m.head.bias.data[:hb.shape[0]] = hb
    if "light" in params and m.light is not None:
        m.light.weight.data = torch.tensor(np.asarray(params["light"]["w"]).T.copy())
        m.light.bias.data = torch.tensor(np.asarray(params["light"]["b"]).copy())
    return m


@torch.no_grad()
def predict(model, img, device=None):
    """img (H,W,3) float sRGB numpy -> normal (H,W,3), albedo (H,W,3), emissive (H,W). Pads to a multiple of 16
    with reflection, like the Unity side."""
    device = device or next(model.parameters()).device
    H, W = img.shape[:2]
    Hp, Wp = (H + 15) // 16 * 16, (W + 15) // 16 * 16
    x = np.pad(img, ((0, Hp - H), (0, Wp - W), (0, 0)), mode="reflect")
    t = torch.tensor(x.transpose(2, 0, 1)[None].copy(), dtype=torch.float32, device=device)
    nxy, alb, logit = model(t)
    n = full_normal(nxy)[0].permute(1, 2, 0).cpu().numpy()[:H, :W]
    return n, alb[0].permute(1, 2, 0).cpu().numpy()[:H, :W], torch.sigmoid(logit)[0, 0].cpu().numpy()[:H, :W]


@torch.no_grad()
def predict_all(model, img, device=None):
    """Every output as numpy, activations applied: normal, albedo, emissive, and with props: shadow (1 = in
    shadow), ao, rough, metal, flow (H,W,2), thick (radius px), edges, curv (-1..1), light (3,)."""
    device = device or next(model.parameters()).device
    H, W = img.shape[:2]
    Hp, Wp = (H + 15) // 16 * 16, (W + 15) // 16 * 16
    x = np.pad(img, ((0, Hp - H), (0, Wp - W), (0, 0)), mode="reflect")
    t = torch.tensor(x.transpose(2, 0, 1)[None].copy(), dtype=torch.float32, device=device)
    o = model.forward_all(preprocess(t, model.cues))
    cut = lambda a: a[0].cpu().numpy()[..., :H, :W]
    r = dict(normal=full_normal(o["nxy"])[0].permute(1, 2, 0).cpu().numpy()[:H, :W],
             albedo=cut(o["albedo"]).transpose(1, 2, 0), emissive=cut(torch.sigmoid(o["emissive"]))[0])
    if model.props:
        r.update(shadow=cut(torch.sigmoid(o["shadow"]))[0], ao=cut(torch.sigmoid(o["ao"]))[0],
                 rough=cut(torch.sigmoid(o["rough"]))[0], metal=cut(torch.sigmoid(o["metal"]))[0],
                 flow=cut(torch.tanh(o["flow"])).transpose(1, 2, 0), thick=cut(torch.sigmoid(o["thick"]))[0] * 8,
                 edges=cut(torch.sigmoid(o["edges"]))[0], curv=cut(torch.tanh(o["curv"]))[0],
                 light=o["light"][0].cpu().numpy())
    return r

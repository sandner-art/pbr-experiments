"""
Export the trained JAX network to ONNX for Unity Sentis (com.unity.ai.inference).

Two files:
  pbr_net.onnx       image (1,3,H,W) sRGB 0..1  ->  normal (1,3,H,W) unit vectors,
                     albedo (1,3,H,W) sRGB, emissive (1,1,H,W).  Pre-processing
                     (linearise, log luminance, de-lighting blur, chroma-edge
                     weight) is inside the graph, so Unity only feeds pixels.
  pbr_net_core.onnx  the network alone, 6-channel input (for debugging).

Only operators listed as supported by Sentis are used (Conv, Pad, Resize,
AveragePool, ReduceMean, Tanh, Sigmoid, Sqrt, Log, Pow, Where, ...); GELU and
GroupNorm are written out from those. H and W must be multiples of 16.
"""
import sys, pickle
import numpy as np
import onnx
from onnx import helper as oh, TensorProto as TP, numpy_helper as nh

OPSET = 17


class G:
    def __init__(self):
        self.nodes, self.inits, self.n = [], [], 0

    def name(self, p="t"):
        self.n += 1
        return f"{p}{self.n}"

    def const(self, arr, p="c"):
        nm = self.name(p)
        self.inits.append(nh.from_array(np.asarray(arr), nm))
        return nm

    def op(self, typ, ins, n_out=1, **attrs):
        outs = [self.name(typ.lower()) for _ in range(n_out)]
        self.nodes.append(oh.make_node(typ, ins, outs, **attrs))
        return outs[0] if n_out == 1 else outs

    # helpers -------------------------------------------------------------
    def f(self, v):
        return self.const(np.array(v, np.float32))

    def conv(self, x, w_oihw, b=None, pad=0, group=1):
        ins = [x, self.const(w_oihw.astype(np.float32), "w")]
        if b is not None:
            ins.append(self.const(b.astype(np.float32), "b"))
        return self.op("Conv", ins, pads=[pad] * 4, group=group)

    def gelu(self, x):  # tanh approximation, same as jax.nn.gelu default
        x3 = self.op("Mul", [self.op("Mul", [x, x]), x])
        inner = self.op("Mul", [self.op("Add", [x, self.op("Mul", [x3, self.f(0.044715)])]), self.f(0.7978845608028654)])
        return self.op("Mul", [self.op("Mul", [x, self.f(0.5)]), self.op("Add", [self.op("Tanh", [inner]), self.f(1.0)])])

    def group_norm(self, x, C, gamma, beta, eps=1e-5):
        Gn = max(1, C // 8)
        shp = self.op("Shape", [x])
        z = self.op("Reshape", [x, self.const(np.array([0, Gn, -1], np.int64))])
        mu = self.op("ReduceMean", [z], axes=[2], keepdims=1)
        d = self.op("Sub", [z, mu])
        var = self.op("ReduceMean", [self.op("Mul", [d, d])], axes=[2], keepdims=1)
        zn = self.op("Div", [d, self.op("Sqrt", [self.op("Add", [var, self.f(eps)])])])
        y = self.op("Reshape", [zn, shp])
        y = self.op("Mul", [y, self.const(gamma.reshape(1, C, 1, 1).astype(np.float32))])
        return self.op("Add", [y, self.const(beta.reshape(1, C, 1, 1).astype(np.float32))])

    def blur(self, x, sigma, C=1):
        """Separable Gaussian matching scipy (truncate=4), reflect padding."""
        r = int(4.0 * sigma + 0.5)
        k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
        k = (k / k.sum()).astype(np.float32)
        x = self.op("Pad", [x, self.const(np.array([0, 0, 0, r, 0, 0, 0, r], np.int64))], mode="reflect")
        x = self.conv(x, np.tile(k.reshape(1, 1, 1, -1), (C, 1, 1, 1)), group=C)
        x = self.op("Pad", [x, self.const(np.array([0, 0, r, 0, 0, 0, r, 0], np.int64))], mode="reflect")
        return self.conv(x, np.tile(k.reshape(1, 1, -1, 1), (C, 1, 1, 1)), group=C)

    def slice_c(self, x, a, b):
        return self.op("Slice", [x, self.const(np.array([a], np.int64)), self.const(np.array([b], np.int64)),
                                 self.const(np.array([1], np.int64))])


def conv_w(p):
    return np.asarray(p["w"]).transpose(3, 2, 0, 1)  # HWIO -> OIHW


def block(g, x, ps):
    for p in ps:
        C = np.asarray(p["w"]).shape[3]
        x = g.conv(x, conv_w(p), np.asarray(p["b"]), pad=1)
        if "g" in p:
            x = g.group_norm(x, C, np.asarray(p["g"]), np.asarray(p["beta"]))
        x = g.gelu(x)
    return x


CUES = {"none": (False, False), "lum": (True, False), "chroma": (False, True), "both": (True, True)}


def preprocess(g, img, cues="both"):
    """sRGB image -> the input channels used in training (model.prep_input / model_torch.preprocess):
    sRGB*2-1, normalised log luminance, [de-lit log luminance], [chroma-edge weight]."""
    use_lum, use_chroma = CUES[cues]
    x = g.op("Clip", [img, g.f(0.0), g.f(1.0)])
    lin = g.op("Where", [g.op("LessOrEqual", [x, g.f(0.04045)]),
                         g.op("Div", [x, g.f(12.92)]),
                         g.op("Pow", [g.op("Div", [g.op("Add", [x, g.f(0.055)]), g.f(1.055)]), g.f(2.4)])])
    Y = g.conv(lin, np.array([0.2126, 0.7152, 0.0722], np.float32).reshape(1, 3, 1, 1))
    l = g.op("Log", [g.op("Add", [Y, g.f(1e-3)])])
    mu = g.op("ReduceMean", [l], axes=[2, 3], keepdims=1)
    d = g.op("Sub", [l, mu])
    std = g.op("Sqrt", [g.op("ReduceMean", [g.op("Mul", [d, d])], axes=[2, 3], keepdims=1)])
    lnorm = g.op("Div", [d, g.op("Add", [std, g.f(1e-6)])])
    x2 = g.op("Sub", [g.op("Mul", [x, g.f(2.0)]), g.f(1.0)])
    chans = [x2, lnorm]
    if use_lum:
        chans.append(g.op("Mul", [g.op("Sub", [l, g.blur(l, 16.0)]), g.f(1.5)]))
    if not use_chroma:
        return g.op("Concat", chans, axis=1)
    # chroma-edge weight
    le = g.op("Add", [lin, g.f(1e-3)])
    s = g.op("ReduceSum", [le, g.const(np.array([1], np.int64))], keepdims=1)
    c = g.slice_c(g.op("Div", [le, s]), 0, 2)
    cb = g.blur(c, 1.0, C=2)
    cb = g.op("Pad", [cb, g.const(np.array([0, 0, 1, 1, 0, 0, 1, 1], np.int64))], mode="reflect")
    sm, dv = np.array([1, 2, 1], np.float32), np.array([-1, 0, 1], np.float32)
    kc = (np.outer(sm, dv) / 8.0).reshape(1, 1, 3, 3)
    kr = (np.outer(dv, sm) / 8.0).reshape(1, 1, 3, 3)
    gc = g.conv(cb, np.tile(kc, (2, 1, 1, 1)), group=2)
    gr = g.conv(cb, np.tile(kr, (2, 1, 1, 1)), group=2)
    gg = g.op("Add", [g.op("Mul", [gc, gc]), g.op("Mul", [gr, gr])])
    gsum = g.op("ReduceSum", [gg, g.const(np.array([1], np.int64))], keepdims=1)
    w = g.op("Div", [g.f(1.0), g.op("Add", [g.f(1.0), g.op("Div", [gsum, g.f(0.02 ** 2)])])])
    chans.append(g.op("Sub", [g.op("Mul", [w, g.f(2.0)]), g.f(1.0)]))
    return g.op("Concat", chans, axis=1)


def build(params, full=True, cues="both"):
    g = G()
    if full:
        inp = oh.make_tensor_value_info("image", TP.FLOAT, [1, 3, "H", "W"])
        x = preprocess(g, "image", cues)
    else:
        cin = np.asarray(params["enc"][0][0]["w"]).shape[2]
        inp = oh.make_tensor_value_info("x", TP.FLOAT, [1, cin, "H", "W"])
        x = "x"
    skips = []
    enc = params["enc"]
    for i, ps in enumerate(enc):
        x = block(g, x, ps)
        if i < len(enc) - 1:
            skips.append(x)
            x = g.op("AveragePool", [x], kernel_shape=[2, 2], strides=[2, 2])
    bottleneck = x
    for ps, s in zip(params["dec"], skips[::-1]):
        up = g.op("Resize", [x, "", g.const(np.array([1, 1, 2, 2], np.float32))],
                  mode="linear", coordinate_transformation_mode="half_pixel")
        x = block(g, g.op("Concat", [up, s], axis=1), ps)
    y = g.conv(x, conv_w(params["head"]), np.asarray(params["head"]["b"]))
    nxy = g.op("Mul", [g.op("Tanh", [g.slice_c(y, 0, 2)]), g.f(0.999)])
    alb = g.op("Sigmoid", [g.slice_c(y, 2, 5)])
    emi = g.op("Sigmoid", [g.slice_c(y, 5, 6)])
    nz = g.op("Sqrt", [g.op("Clip", [g.op("Sub", [g.f(1.0), g.op("ReduceSum", [g.op("Mul", [nxy, nxy]), g.const(np.array([1], np.int64))], keepdims=1)]), g.f(1e-4), g.f(1.0)])])
    n = g.op("Concat", [nxy, nz], axis=1)
    nlen = g.op("Sqrt", [g.op("ReduceSum", [g.op("Mul", [n, n]), g.const(np.array([1], np.int64))], keepdims=1)])
    g.nodes.append(oh.make_node("Div", [n, nlen], ["normal"]))
    g.nodes.append(oh.make_node("Identity", [alb], ["albedo"]))
    g.nodes.append(oh.make_node("Identity", [emi], ["emissive"]))
    outs = [oh.make_tensor_value_info("normal", TP.FLOAT, [1, 3, "H", "W"]),
            oh.make_tensor_value_info("albedo", TP.FLOAT, [1, 3, "H", "W"]),
            oh.make_tensor_value_info("emissive", TP.FLOAT, [1, 1, "H", "W"])]
    # optional property heads (model_torch.PROP_CHANNELS): activations applied, thickness as a radius in pixels
    n_head = np.asarray(params["head"]["w"]).shape[3]
    if n_head > 6:
        spec = (("shadow", 1, "Sigmoid", 1.0), ("ao", 1, "Sigmoid", 1.0), ("rough", 1, "Sigmoid", 1.0), ("metal", 1, "Sigmoid", 1.0),
                ("flow", 2, "Tanh", 1.0), ("thick", 1, "Sigmoid", 8.0), ("edges", 1, "Sigmoid", 1.0), ("curv", 1, "Tanh", 1.0))
        c = 6
        for name, k, act, scale in spec:
            v = g.op(act, [g.slice_c(y, c, c + k)])
            if scale != 1.0:
                v = g.op("Mul", [v, g.f(scale)])
            g.nodes.append(oh.make_node("Identity", [v], [name]))
            outs.append(oh.make_tensor_value_info(name, TP.FLOAT, [1, k, "H", "W"]))
            c += k
    if "light" in params:
        pooled = g.op("ReduceMean", [bottleneck], axes=[2, 3], keepdims=0)                     # (1, C)
        lw = g.const(np.asarray(params["light"]["w"], np.float32))                             # (C, 3)
        lv = g.op("Add", [g.op("MatMul", [pooled, lw]), g.const(np.asarray(params["light"]["b"], np.float32))])
        st = lambda a, b: g.op("Slice", [lv, g.const(np.array([a], np.int64)), g.const(np.array([b], np.int64)), g.const(np.array([1], np.int64))])
        L = g.op("Concat", [st(0, 2), g.op("Sigmoid", [st(2, 3)])], axis=1)
        Ln = g.op("Sqrt", [g.op("ReduceSum", [g.op("Mul", [L, L]), g.const(np.array([1], np.int64))], keepdims=1)])
        g.nodes.append(oh.make_node("Div", [L, Ln], ["light"]))
        outs.append(oh.make_tensor_value_info("light", TP.FLOAT, [1, 3]))
    graph = oh.make_graph(g.nodes, "pbr_net", [inp], outs, g.inits)
    m = oh.make_model(graph, opset_imports=[oh.make_opsetid("", OPSET)], producer_name="normalmap-bench")
    m.ir_version = 8
    onnx.checker.check_model(m)
    return m


if __name__ == "__main__":
    params = pickle.load(open(sys.argv[1] if len(sys.argv) > 1 else "data/ckpt_v2.pkl", "rb"))
    onnx.save(build(params, True), "pbr_net.onnx")
    onnx.save(build(params, False), "pbr_net_core.onnx")
    print("saved pbr_net.onnx, pbr_net_core.onnx")

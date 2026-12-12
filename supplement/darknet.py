"""Load original YOLOv3 cfg and binary weights, cache pre-output features."""

import torch, numpy as np
import torch.nn.functional as F
from pathlib import Path


def load():
    blocks = []
    for line in Path("yolov3.cfg").read_text().splitlines():
        line = line.split("#")[0].strip()
        if line.startswith("["):
            blocks.append(dict(type=line[1:-1]))
        elif "=" in line:
            a, b = line.split("=", 1)
            blocks[-1][a.strip()] = b.strip()
    weights = np.fromfile("yolov3.weights", dtype="<f4", offset=20)
    layers = []
    channels = []
    cursor = 0

    def take(n):
        nonlocal cursor
        cursor += n
        return torch.from_numpy(weights[cursor - n : cursor])

    c = 3
    for b in blocks[1:]:
        t = b["type"]
        if t == "convolutional":
            n = int(b["filters"])
            k = int(b["size"])
            s = int(b["stride"])
            bias = take(n)
            bn = "batch_normalize" in b
            if bn:
                scale = take(n)
                mean = take(n)
                var = take(n)
            w = take(n * c * k * k).reshape(n, c, k, k)
            c = n
            if bn:
                mult = scale / (var + 1e-5).sqrt()
                w = w * mult[:, None, None, None]
                bias = bias - mean * mult
            layers.append(
                (
                    t,
                    w.contiguous(memory_format=torch.channels_last),
                    bias,
                    s,
                    k // 2,
                    bn,
                )
            )
        elif t == "route":
            src = [int(x) for x in b["layers"].split(",")]
            c = sum(channels[j] for j in src)
            layers.append((t, src))
        else:
            assert t in ["shortcut", "upsample", "yolo"]
            layers.append((t,))
        channels.append(c)
    assert cursor == len(weights)
    return layers


@torch.no_grad()
def extract(x, layers):
    out = []
    features = []
    x = x[:, 0:1].expand(-1, 3, -1, -1).contiguous(memory_format=torch.channels_last)
    for layer in layers:
        t = layer[0]
        if t == "convolutional":
            _, w, b, s, p, bn = layer
            if not bn:
                features.append(x)
                out.append(None)
                continue
            x = F.leaky_relu(F.conv2d(x, w, b, s, p), 0.1)
        elif t == "route":
            x = torch.cat([out[j] for j in layer[1]], 1)
        elif t == "shortcut":
            x = x + out[-3]
        elif t == "upsample":
            x = F.interpolate(x, scale_factor=2)
        out.append(x)
    return features[::-1]

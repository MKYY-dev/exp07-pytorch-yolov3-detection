"""Single-class compact YOLOv3 variant. Coordinates in resized pixels."""

from pathlib import Path
import torch, numpy as np
from torch import nn
from torch.nn import functional as F
from PIL import Image
from scipy import ndimage
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

torch.manual_seed(42)
torch.set_num_threads(1)
S = 160
anchors = torch.tensor(
    [
        [1.5, 1.5],
        [3.0, 3.0],
        [5.0, 4.0],
        [6.0, 6.0],
        [9.0, 6.0],
        [8.0, 10.0],
        [12.0, 10.0],
        [15.0, 12.0],
        [19.0, 14.0],
    ]
)


def dataset(split):
    out = []
    for name in Path("sirst/idx_427", split + ".txt").read_text().split():
        x = Image.open("images/" + name + ".png").convert("L")
        w, h = x.size
        a = np.array(x.resize((S, S)), np.float32) / 255
        mask = np.asarray(Image.open(next(Path("masks").glob(name + "_pixels*.png"))))
        labels, _ = ndimage.label(mask > 0)
        boxes = []
        for y, z in ndimage.find_objects(labels):
            boxes.append(
                [
                    (z.start + z.stop) * S / (2 * w),
                    (y.start + y.stop) * S / (2 * h),
                    (z.stop - z.start) * S / w,
                    (y.stop - y.start) * S / h,
                ]
            )
        out.append(
            (
                torch.tensor(np.stack([a, 5 * (a - ndimage.gaussian_filter(a, 3))])),
                torch.tensor(boxes),
                name,
            )
        )
    print(split, len(out), sum(len(b) for _, b, _ in out))
    return out


def conv(i, o, k=3, s=1):
    return nn.Sequential(
        nn.Conv2d(i, o, k, s, k // 2, bias=False), nn.BatchNorm2d(o), nn.LeakyReLU(0.1)
    )


class Residual(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.m = nn.Sequential(conv(c, c // 2, 1), conv(c // 2, c))

    def forward(self, x):
        return x + self.m(x)


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Sequential(conv(2, 8, 3, 2), conv(8, 16, 3, 2), Residual(16))
        self.b = nn.Sequential(conv(16, 32, 3, 2), Residual(32))
        self.c = nn.Sequential(conv(32, 64, 3, 2), Residual(64))
        self.p2 = nn.Sequential(conv(96, 32, 1), conv(32, 32))
        self.p1 = nn.Sequential(conv(48, 16, 1), conv(16, 16))
        self.heads = nn.ModuleList(nn.Conv2d(c, 15, 1) for c in [16, 32, 64])
        for h in self.heads:
            h.bias.data[4::5] = -4

    def forward(self, x):
        a = self.a(x)
        b = self.b(a)
        c = self.c(b)
        b = self.p2(torch.cat([b, F.interpolate(c, scale_factor=2)], 1))
        a = self.p1(torch.cat([a, F.interpolate(b, scale_factor=2)], 1))
        return [
            h(t).reshape(len(x), 3, 5, t.size(2), t.size(3)).permute(0, 1, 3, 4, 2)
            for h, t in zip(self.heads, [a, b, c])
        ]


def loss(pred, boxes):
    targets = [torch.zeros_like(p) for p in pred]
    for i, bs in enumerate(boxes):
        for box in bs:
            wh = box[2:]
            inter = wh.minimum(anchors).prod(1)
            j = int((inter / (wh.prod() + anchors.prod(1) - inter)).argmax())
            s = j // 3
            xy = box[:2] / (4 * 2**s)
            u, v = xy.long()
            t = targets[s][i, j % 3, v, u]
            t[:2] = xy - xy.floor()
            t[2:4] = (wh / anchors[j]).log()
            t[4] = 1
    total = 0
    for p, t in zip(pred, targets):
        fg = t[..., 4] > 0
        raw = p[..., 4]
        total += ((F.softplus(raw) * raw.sigmoid().square()) * (~fg)).sum()
        if fg.any():
            z = p[fg]
            g = t[fg]
            total += (
                2 * F.softplus(-z[:, 4]).sum()
                + 6 * (z[:, :2].sigmoid() - g[:, :2]).square().sum()
                + 2 * F.smooth_l1_loss(z[:, 2:4], g[:, 2:4], reduction="sum")
            )
    return total / len(boxes)


def ious(x, y):
    lo = np.maximum(x[:2] - x[2:] / 2, y[:, :2] - y[:, 2:] / 2)
    hi = np.minimum(x[:2] + x[2:] / 2, y[:, :2] + y[:, 2:] / 2)
    inter = (hi - lo).clip(0).prod(1)
    return inter / (x[2:].prod() + y[:, 2:].prod(1) - inter)


def decode(pred, i):
    rows = []
    for j, pm in enumerate(pred):
        p = pm[i]
        s = p[..., 4].sigmoid()
        a, v, u = torch.where(s >= 0.01)
        z = p[a, v, u]
        rows.append(
            torch.cat(
                [
                    s[a, v, u, None],
                    (z[:, :2].sigmoid() + torch.stack([u, v], 1)) * (4 * 2**j),
                    z[:, 2:4].clamp(-5, 5).exp() * anchors[3 * j + a],
                ],
                1,
            ).numpy()
        )
    r = np.concatenate(rows)
    r = r[np.argsort(-r[:, 0])[:100]]
    keep = []
    while len(r) and len(keep) < 20:
        keep.append(r[0])
        r = r[1:][ious(r[0, 1:], r[1:, 1:]) < 0.45]
    return keep


@torch.no_grad()
def evaluate(ds, final=False):
    net.eval()
    record = []
    total = 0
    examples = []
    for st in range(0, len(ds), 8):
        batch = ds[st : st + 8]
        pr = net(torch.stack([d[0] for d in batch]))
        for i, (x, b, name) in enumerate(batch):
            used = set()
            total += len(b)
            rows = decode(pr, i)
            for row in rows:
                ov = ious(row[1:], b.numpy())
                k = ov.argmax()
                ok = ov[k] >= 0.5 and k not in used
                if ok:
                    used.add(k)
                record.append((row[0], int(ok)))
            if final:
                examples.append((x[0], b, rows, name))
    r = np.array(sorted(record, key=lambda q: -q[0]))
    tp = np.cumsum(r[:, 1])
    rec = tp / total
    prec = tp / np.arange(1, len(tp) + 1)
    ap = np.sum(np.diff(np.r_[0, rec]) * np.maximum.accumulate(prec[::-1])[::-1])
    n = int((r[:, 0] >= 0.3).sum())
    hits = int(tp[n - 1]) if n else 0
    if final:
        np.savetxt("sirst_scores.csv", r, delimiter=",", header="score,tp50")
        fig, axes = plt.subplots(2, 3, figsize=(11, 7))
        for ax, (im, b, rows, name) in zip(axes.flat, examples[:6]):
            ax.imshow(im, cmap="gray")
            ax.axis("off")
            ax.set_title(name)
            for color, boxes in [
                ("lime", b.numpy()),
                ("red", [row[1:] for row in rows if row[0] >= 0.3]),
            ]:
                for x, y, w, h in boxes:
                    ax.add_patch(
                        Rectangle(
                            (x - w / 2, y - h / 2),
                            w,
                            h,
                            fill=False,
                            color=color,
                            lw=1.3,
                        )
                    )
        fig.tight_layout()
        fig.savefig("sirst_test.png", dpi=165)
    return round(float(ap), 5), hits, n, total


tr, va, te = map(dataset, ["train", "val", "test"])
net = Tiny()
opt = torch.optim.AdamW(net.parameters(), lr=0.003)
best = -1
print("params", sum(p.numel() for p in net.parameters()))
for ep in range(1, 21):
    net.train()
    ls = []
    if ep == 15:
        opt.param_groups[0]["lr"] = 0.0007
    for ids in torch.randperm(len(tr)).split(16):
        xs = []
        bs = []
        for k in ids:
            x, b, _ = tr[k]
            b = b.clone()
            if torch.rand(1) < 0.5:
                x = x.flip(-1)
                b[:, 0] = S - b[:, 0]
            xs.append(x)
            bs.append(b)
        l = loss(net(torch.stack(xs)), bs)
        opt.zero_grad()
        l.backward()
        opt.step()
        ls.append(l.item())
    m = evaluate(va)
    print(ep, round(np.mean(ls), 5), *m, flush=True)
    if m[0] > best:
        best = m[0]
        torch.save(net.state_dict(), "sirst_best.pth")
net.load_state_dict(torch.load("sirst_best.pth", weights_only=True))
print("test", evaluate(te, True))

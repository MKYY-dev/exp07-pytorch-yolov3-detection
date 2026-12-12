# -*- coding: utf-8 -*-
"""
读取 YOLO 格式标签，在红外原图上还原 GT 框，拼接样本图作为标注正确性自检。
输出: results/gt_visualization.png
"""
import os
import random

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

BASE = os.path.dirname(os.path.abspath(__file__))
IMG_DIR = os.path.join(BASE, "datasets", "sirst", "images", "train")
LBL_DIR = os.path.join(BASE, "datasets", "sirst", "labels", "train")
OUT_DIR = os.path.join(BASE, "results")
os.makedirs(OUT_DIR, exist_ok=True)


def load_boxes(lbl_path, img_w, img_h):
    boxes = []
    if not os.path.exists(lbl_path):
        return boxes
    with open(lbl_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 5:
                continue
            _, cx, cy, w, h = parts
            cx, cy, w, h = map(float, (cx, cy, w, h))
            x = (cx - w / 2) * img_w
            y = (cy - h / 2) * img_h
            boxes.append((x, y, w * img_w, h * img_h))
    return boxes


def main():
    names = [os.path.splitext(n)[0] for n in os.listdir(IMG_DIR) if n.endswith(".jpg")]
    random.seed(42)
    # 优先选含多目标的样本，再随机补足
    multi = []
    single = []
    for n in names:
        lbl = os.path.join(LBL_DIR, f"{n}.txt")
        cnt = sum(1 for _ in open(lbl, encoding="utf-8")) if os.path.exists(lbl) else 0
        (multi if cnt > 1 else single).append(n)
    random.shuffle(multi)
    random.shuffle(single)
    picked = (multi + single)[:6]

    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    for ax, name in zip(axes.flat, picked):
        img = Image.open(os.path.join(IMG_DIR, f"{name}.jpg")).convert("RGB")
        w, h = img.size
        boxes = load_boxes(os.path.join(LBL_DIR, f"{name}.txt"), w, h)
        ax.imshow(img)
        for x, y, bw, bh in boxes:
            ax.add_patch(Rectangle((x, y), bw, bh, fill=False,
                                   edgecolor="#00ff88", linewidth=1.6))
        ax.set_title(f"{name}  ({len(boxes)} target)", fontsize=10)
        ax.axis("off")
    plt.tight_layout()
    out = os.path.join(OUT_DIR, "gt_visualization.png")
    plt.savefig(out, dpi=130, bbox_inches="tight")
    print(f"已保存: {out}")
    print(f"展示样本: {picked}")


if __name__ == "__main__":
    main()

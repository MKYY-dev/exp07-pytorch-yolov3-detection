# -*- coding: utf-8 -*-
"""汇总 SIRST YOLO 数据集统计：各划分图片/框数、目标宽高分布，写入 results。"""
import os

import numpy as np
from PIL import Image

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(BASE, "datasets", "sirst")
OUT = os.path.join(BASE, "results")
os.makedirs(OUT, exist_ok=True)

SPLITS = ["train", "val", "test"]


def main():
    lines = ["划分,图片数,标签框数"]
    total_img, total_box = 0, 0
    widths, heights = [], []
    for sp in SPLITS:
        img_dir = os.path.join(ROOT, "images", sp)
        lbl_dir = os.path.join(ROOT, "labels", sp)
        imgs = [n for n in os.listdir(img_dir) if n.endswith(".jpg")]
        n_box = 0
        for name in imgs:
            lbl = os.path.join(lbl_dir, os.path.splitext(name)[0] + ".txt")
            if not os.path.exists(lbl):
                continue
            with open(lbl, encoding="utf-8") as f:
                rows = [r.split() for r in f if r.strip()]
            n_box += len(rows)
            im = Image.open(os.path.join(img_dir, name))
            W, H = im.size
            for r in rows:
                _, cx, cy, w, h = r
                widths.append(float(w) * W)
                heights.append(float(h) * H)
        lines.append(f"{sp},{len(imgs)},{n_box}")
        total_img += len(imgs)
        total_box += n_box

    lines.append(f"合计,{total_img},{total_box}")
    lines.append("")
    lines.append(f"目标宽(像素) min/mean/max: {min(widths):.1f}/"
                 f"{np.mean(widths):.1f}/{max(widths):.1f}")
    lines.append(f"目标高(像素) min/mean/max: {min(heights):.1f}/"
                 f"{np.mean(heights):.1f}/{max(heights):.1f}")
    lines.append(f"平均每图目标数: {total_box / total_img:.2f}")

    text = "\n".join(lines)
    print(text)
    with open(os.path.join(OUT, "dataset_stats.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()

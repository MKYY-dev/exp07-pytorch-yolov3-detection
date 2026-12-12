# -*- coding: utf-8 -*-
"""绘制本机 YOLO 数据集目录结构示意图（images/labels 平行存放）。"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

BASE = os.path.dirname(os.path.abspath(__file__))
HEI = FontProperties(fname=r"C:\Windows\Fonts\simhei.ttf")

lines = [
    "datasets/sirst",
    "├── images",
    "│   ├── train/   (256 张红外图)",
    "│   ├── val/     (85 张红外图)",
    "│   └── test/    (86 张红外图)",
    "└── labels",
    "    ├── train/   (256 个 YOLO 标签 txt)",
    "    ├── val/     (85 个 YOLO 标签 txt)",
    "    └── test/    (86 个 YOLO 标签 txt)",
]

fig, ax = plt.subplots(figsize=(11, 4.2))
ax.axis("off")
for i, line in enumerate(lines):
    ax.text(0.02, 0.9 - i * 0.11, line, fontproperties=HEI,
            fontsize=13, color="#222222", va="top")

out = os.path.join(BASE, "results", "dataset_structure.png")
fig.savefig(out, dpi=140, bbox_inches="tight", facecolor="white")
plt.close(fig)
print("saved:", out)

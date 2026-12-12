# -*- coding: utf-8 -*-
"""
实验七：SIRST 红外小目标数据集 -> YOLO 检测格式准备
1. 读取 idx_427 的 train/val/test 划分清单
2. 从二值 mask 提取目标连通域，转成 YOLO 归一化框标签 txt
3. 按 ultralytics YOLO 格式构造 images/labels 平行目录
用法：
    python prepare_dataset.py --stats     # 只统计不落盘
    python prepare_dataset.py --build     # 复制图片并生成标签
"""
import argparse
import glob
import os
import collections

import numpy as np
from PIL import Image
from scipy import ndimage

BASE = os.path.dirname(os.path.abspath(__file__))
SRC_IMG = os.path.join(BASE, "_sirst", "sirst-master", "images", "images")
SRC_MASK = os.path.join(BASE, "_sirst", "sirst-master", "masks", "masks")
IDX_DIR = os.path.join(BASE, "_sirst", "sirst-master", "idx_427")
OUT_DIR = os.path.join(BASE, "datasets", "sirst")

SPLITS = ["train", "val", "test"]
CLASS_ID = 0  # 单类别：红外小目标


def load_split_names():
    """读取各划分清单，返回 {split: [图片名(无扩展名), ...]}。"""
    names = {}
    for sp in SPLITS:
        p = os.path.join(IDX_DIR, f"{sp}.txt")
        with open(p, "r", encoding="utf-8") as f:
            names[sp] = [line.strip() for line in f if line.strip()]
    return names


def mask_to_yolo_lines(mask_arr, img_w, img_h):
    """二值 mask -> YOLO 标签行列表：class cx cy w h（归一化）。"""
    lines = []
    labeled, n = ndimage.label(mask_arr > 0)
    for i in range(1, n + 1):
        ys, xs = np.where(labeled == i)
        if len(xs) == 0:
            continue
        xmin, xmax = xs.min(), xs.max()
        ymin, ymax = ys.min(), ys.max()
        w = xmax - xmin + 1
        h = ymax - ymin + 1
        cx = (xmin + xmax) / 2.0 / img_w
        cy = (ymin + ymax) / 2.0 / img_h
        bw = w / img_w
        bh = h / img_h
        lines.append(f"{CLASS_ID} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return lines


def find_mask(name):
    """按图片名匹配 mask 文件（前缀匹配 _pixels0）。"""
    hits = glob.glob(os.path.join(SRC_MASK, f"{name}_pixels*.png"))
    return hits[0] if hits else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", action="store_true", help="只统计不写文件")
    ap.add_argument("--build", action="store_true", help="复制图片并生成标签")
    args = ap.parse_args()

    names = load_split_names()
    all_obj = 0
    empty_imgs = 0
    target_w, target_h = [], []
    miss_img, miss_mask = [], []

    for sp in SPLITS:
        imgs, labels = [], []
        for name in names[sp]:
            img_path = os.path.join(SRC_IMG, f"{name}.png")
            mask_path = find_mask(name)
            if not os.path.exists(img_path):
                miss_img.append(name)
                continue
            if mask_path is None:
                miss_mask.append(name)
                continue
            im = Image.open(img_path).convert("L")
            img_w, img_h = im.size
            mask_arr = np.asarray(Image.open(mask_path))
            lines = mask_to_yolo_lines(mask_arr, img_w, img_h)
            all_obj += len(lines)
            if len(lines) == 0:
                empty_imgs += 1
            for line in lines:
                _, cx, cy, bw, bh = line.split()
                target_w.append(float(bw) * img_w)
                target_h.append(float(bh) * img_h)
            imgs.append(name)
            labels.append(len(lines))

        print(f"[{sp}] 清单 {len(names[sp])} 张，匹配图片 {len(imgs)} 张，"
              f"标签框 {sum(labels)} 个，空标签 {labels.count(0)} 张")

    print("-" * 50)
    print(f"缺失图片: {len(miss_img)}  缺失mask: {len(miss_mask)}")
    print(f"总目标框: {all_obj}  空标签图: {empty_imgs}")
    if target_w:
        print(f"目标宽(像素) min/mean/max: {min(target_w):.1f}/"
              f"{np.mean(target_w):.1f}/{max(target_w):.1f}")
        print(f"目标高(像素) min/mean/max: {min(target_h):.1f}/"
              f"{np.mean(target_h):.1f}/{max(target_h):.1f}")

    if args.build:
        for sp in SPLITS:
            for sub in ["images", "labels"]:
                os.makedirs(os.path.join(OUT_DIR, sub, sp), exist_ok=True)
            for name in names[sp]:
                img_path = os.path.join(SRC_IMG, f"{name}.png")
                mask_path = find_mask(name)
                if not (os.path.exists(img_path) and mask_path):
                    continue
                im = Image.open(img_path).convert("RGB")
                img_w, img_h = im.size
                mask_arr = np.asarray(Image.open(mask_path))
                lines = mask_to_yolo_lines(mask_arr, img_w, img_h)
                im.save(os.path.join(OUT_DIR, "images", sp, f"{name}.jpg"))
                with open(os.path.join(OUT_DIR, "labels", sp, f"{name}.txt"),
                          "w", encoding="utf-8") as f:
                    f.write("\n".join(lines))
        print(f"数据集已输出到: {OUT_DIR}")


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""
YOLOv3 本机自检（CPU）：
1. 加载单类别 yolov3_sirst.yaml 构建模型，统计参数量；
2. 640 输入前向，记录三尺度输出形状与 CPU 单图耗时；
3. 校验数据集目录与 hongwai.yaml 路径是否齐备。
不进行完整训练，仅验证工程可加载、前向可跑通。
"""
import os
import sys
import time

import torch

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(BASE, "_yolov3", "yolov3-master")
sys.path.append(ROOT)

from models.yolo import Model  # noqa: E402

CFG = os.path.join(ROOT, "models", "yolov3_sirst.yaml")
DATA_YAML = os.path.join(ROOT, "data", "hongwai.yaml")
IMG_SIZE = 640


def main():
    device = torch.device("cpu")
    print(f"PyTorch 版本: {torch.__version__}  设备: {device}")
    print(f"输入尺寸: {IMG_SIZE}×{IMG_SIZE}  类别数: 1")

    # 1. 构建模型
    t0 = time_sync = time.time()
    model = Model(CFG, ch=3, nc=1).to(device)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"模型参数量: {n_params:,}")
    print(f"检测步长 stride: {[int(s) for s in model.stride]}")

    # 2. 前向自检
    x = torch.rand(1, 3, IMG_SIZE, IMG_SIZE, device=device)
    # warmup
    with torch.no_grad():
        _ = model(x)
    times = []
    with torch.no_grad():
        for _ in range(3):
            t = time.time()
            pred, feats = model(x)
            times.append(time.time() - t)
    avg = sum(times) / len(times)
    print(f"前向输出预测形状: {tuple(pred.shape)}  (bs, 锚框数, no=nc+5=6)")
    for i, f in enumerate(feats):
        print(f"  尺度 P{[8,16,32][i]}: 特征图张量形状 {tuple(f.shape)}")
    print(f"CPU 单图前向耗时: 平均 {avg*1000:.1f} ms  "
          f"(三次: {[round(t*1000,1) for t in times]} ms)")

    # 3. 数据集目录校验
    import yaml
    with open(DATA_YAML, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    rel = data["path"]
    data_root = os.path.normpath(os.path.join(ROOT, rel))
    print(f"\n数据集根目录: {data_root}  存在: {os.path.isdir(data_root)}")
    for sp in ["train", "val", "test"]:
        img_dir = os.path.join(data_root, "images", sp)
        lbl_dir = os.path.join(data_root, "labels", sp)
        ni = len(os.listdir(img_dir)) if os.path.isdir(img_dir) else 0
        nl = len(os.listdir(lbl_dir)) if os.path.isdir(lbl_dir) else 0
        print(f"  {sp}: 图片 {ni} 张, 标签 {nl} 个")


if __name__ == "__main__":
    main()

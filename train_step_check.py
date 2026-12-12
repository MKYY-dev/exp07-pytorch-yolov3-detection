# -*- coding: utf-8 -*-
"""
单 batch 训练步自检（CPU）：
验证模型 -> ComputeLoss -> 反向传播整条链路可跑通，损失可计算、梯度可回传。
使用随机图像张量与构造标签，不读取真实数据集，不进行多轮训练。
"""
import os
import sys
import time

import torch
import yaml

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(BASE, "_yolov3", "yolov3-master")
sys.path.append(ROOT)

from models.yolo import Model  # noqa: E402
from utils.loss import ComputeLoss  # noqa: E402

CFG = os.path.join(ROOT, "models", "yolov3_sirst.yaml")
HYP = os.path.join(ROOT, "data", "hyps", "hyp.scratch-low.yaml")
IMG_SIZE = 640
BATCH = 2


def main():
    device = torch.device("cpu")
    model = Model(CFG, ch=3, nc=1).to(device)

    # 载入默认超参数（ComputeLoss 依赖 box/cls/obj 增益与 pw）
    with open(HYP, encoding="utf-8") as f:
        model.hyp = yaml.safe_load(f)

    model.train()
    loss_fn = ComputeLoss(model)

    # 构造一个 batch：随机图像 + 两条归一化标签 [img_idx, cls, cx, cy, w, h]
    imgs = torch.rand(BATCH, 3, IMG_SIZE, IMG_SIZE, device=device)
    targets = torch.tensor(
        [
            [0, 0, 0.50, 0.50, 0.020, 0.020],
            [1, 0, 0.30, 0.70, 0.020, 0.020],
        ],
        dtype=torch.float32,
        device=device,
    )

    # 前向 -> 损失 -> 反向（计时两次，第一次含初始化）
    step_times = []
    for _ in range(2):
        model.zero_grad()
        t = time.time()
        preds = model(imgs)  # 训练模式返回三尺度特征图 list
        loss, loss_items = loss_fn(preds, targets)
        loss.backward()
        step_times.append(time.time() - t)
    lbox, lobj, lcls = loss_items.tolist()
    avg_step = step_times[-1]  # 取第二次（剔除首次初始化）
    print(f"batch 大小: {BATCH}  输入: {IMG_SIZE}×{IMG_SIZE}")
    print(f"总损失(乘 batch 后): {loss.item():.4f}")
    print(f"  box 回归损失: {lbox:.4f}")
    print(f"  obj 置信度损失: {lobj:.4f}")
    print(f"  cls 分类损失: {lcls:.4f}")
    print(f"单训练步(前向+反向, batch={BATCH}) CPU 耗时: {avg_step*1000:.1f} ms")

    # 检查梯度确实回传到主干参数
    grad_ok = any(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in model.parameters()
    )
    n_with_grad = sum(
        1 for p in model.parameters() if p.grad is not None
    )
    n_params = sum(1 for _ in model.parameters())
    print(f"梯度回传: {'通过' if grad_ok else '异常'}；"
          f"有梯度参数 {n_with_grad}/{n_params}")

    # 线性外推：训练集 256 图、batch=2 时一轮所需时间（仅供量级参考）
    steps_per_epoch = 256 // BATCH
    epoch_sec = steps_per_epoch * avg_step
    print(f"按单步耗时线性外推：一轮约 {steps_per_epoch} 步，"
          f"≈ {epoch_sec/60:.1f} 分钟/轮（未含验证与评估，仅量级参考）")


if __name__ == "__main__":
    main()

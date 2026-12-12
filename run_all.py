# -*- coding: utf-8 -*-
"""
实验七：YOLOv3 红外小目标检测 —— 一键运行脚本
按顺序串联：数据准备 -> 数据集统计 -> 标签可视化 -> 模型前向自检 -> 单步反向自检 -> 生成目录结构图。
各步骤输出汇总写入 results/run_log.txt；某一步失败会中断并在日志中标注。
原分脚本保留在本目录，可单独重跑排查问题。

用法：
    python run_all.py
"""
import os
import subprocess
import sys

BASE = os.path.dirname(os.path.abspath(__file__))
RESULT_DIR = os.path.join(BASE, "results")
os.makedirs(RESULT_DIR, exist_ok=True)

# (脚本名, 命令行参数)
STEPS = [
    ("prepare_dataset.py", ["--build"]),
    ("collect_dataset_stats.py", []),
    ("visualize_labels.py", []),
    ("selfcheck_model.py", []),
    ("train_step_check.py", []),
    ("make_structure_image.py", []),
]

# 子进程统一用 UTF-8 输出，避免中文在控制台乱码
ENV = dict(os.environ)
ENV["PYTHONIOENCODING"] = "utf-8"

log_lines = []
failed = False

for i, (script, args) in enumerate(STEPS, 1):
    print("\n" + "=" * 60)
    print(f"[{i}/{len(STEPS)}] 运行 {script}")
    print("=" * 60)

    proc = subprocess.run(
        [sys.executable, os.path.join(BASE, script), *args],
        cwd=BASE,
        env=ENV,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    out = proc.stdout
    if proc.stderr and proc.stderr.strip():
        out += "\n[stderr]\n" + proc.stderr

    print(out)
    log_lines.append(f"===== [{i}/{len(STEPS)}] {script} =====")
    log_lines.append(out)

    if proc.returncode != 0:
        log_lines.append(f"[失败] {script} 退出码 {proc.returncode}")
        failed = True
        break

log_path = os.path.join(RESULT_DIR, "run_log.txt")
with open(log_path, "w", encoding="utf-8") as f:
    f.write("\n".join(log_lines))

print("\n" + "=" * 60)
if failed:
    print("存在失败步骤，详见：", log_path)
    sys.exit(1)
print("全部步骤完成！终端记录已保存：", log_path)

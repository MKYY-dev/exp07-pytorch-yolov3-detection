# 实验七　YOLOv3 红外小目标检测

## 补充实验记录

完整 YOLOv3 冻结特征层、训练三个输出层的测试 AP50 为 0.06626。轻量三尺度模型从头训练的测试 AP50 为 0.37469。两组均在真实 SIRST 数据上进行了参数更新。

[查看补充实验的源码、结果与复现说明](supplement/)

---

# 初次实验

## 数据准备

将 [SIRST](https://github.com/YimianDai/sirst) 解压到 _sirst/sirst-master/，确认 images/images、masks/masks 和 idx_427 均存在。将 [YOLOv3](https://github.com/ultralytics/yolov3) 源码放入 _yolov3/yolov3-master/ 并安装其 requirements.txt。把 configs/yolov3_sirst.yaml 和 configs/hongwai.yaml 分别复制到该源码的 models/ 和 data/。绘图使用 Windows 黑体，其他系统请修改字体路径。

## 实验方法

单类别 YOLOv3 使用 640 × 640 输入和三尺度检测头。脚本执行标注转换、前向检查与模拟输入的反向传播。


## 运行方法

在 Python 3 环境中进入项目根目录执行以下命令。

```bash
python -m pip install -r requirements.txt
python run_all.py
```

## 实验结果

427 张图像共生成 533 个标注框。222 个参数张量均有梯度。未进行完整训练，未计算 mAP。

![dataset_structure](dataset_structure.png)

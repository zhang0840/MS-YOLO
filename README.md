# YOLO11s 单类别检测模型

本仓库基于 Ultralytics 8.3.200。默认检测结构见 ultralytics/cfg/models/11/yolo11.yaml，仅使用 s 尺度。请在仓库根目录运行以下命令，并用自己的数据路径替换示例路径。

    python -m pip install -r requirements.txt
    python train.py --data "path/to/data.yaml"
    python val.py --data "path/to/data.yaml" --weights "runs/train/exp/weights/best.pt"
    python predict.py --source "path/to/images" --weights "runs/train/exp/weights/best.pt"

默认使用 GPU 0，可在训练时指定 --device cpu。训练从随机初始化开始，单类别、640 像素、batch 8、SGD、最多 400 轮、早停耐心值 50。多次训练时请选用对应输出目录的权重。仓库不含数据或训练权重。

## 结构

通过 YOLO("yolo11.yaml") 构建模型。训练时按单类别数据覆盖模型配置中的 nc。单类别模型融合前有 9,672,204 个参数。

- Backbone 在 P2、P3、P4 使用 1×1 卷积、TripletAttention 和 ADD。按图 2 对 HW、CW、CH 三个分支进行 Softmax 加权。将各分支每张图的 Sigmoid 门控均值与可学习偏置相加，再在三个分支间归一化。沿用注意力路径的 1×1 通道投影。
- Neck 的第 22、25、28、31 层使用 C3k2_EfficientVIM_CGLU。四处均显式设置 c3k=False，直接使用 HC（HSM-SSD 和 CGLU）。
- Detect_SEAM 在第 32 层接收第 25、28、31 层特征，步幅为 8、16、32。

相关实现位于 ultralytics/nn/modules/block.py 和 head.py，解析规则见 ultralytics/nn/tasks.py。许可证见 LICENSE。

# Retinal Vessel Segmentation using MONAI and U-Net

基于 PyTorch 和 MONAI 实现的眼底血管分割项目。本项目在经典的 DRIVE 数据集上训练，引入了 FOV（Field of View）视野掩码来屏蔽背景噪声损失，并使用了 OpenCV 形态学操作进行预测结果的后处理。

## 🌟 项目特点
* **基于 MONAI 构建**：使用高度优化的医疗影像处理库 MONAI 的 `BasicUNet` 和 `DiceCELoss`。
* **精准的评估与损失计算**：引入 `FOV Mask`，在计算 Loss 和 Dice/IoU 指标时完全剔除眼底图像边缘无意义黑色区域的干扰。
* **完整的工程流**：包含数据加载、混合精度训练（AMP）、验证集保存最佳模型、批量推理与可视化。
* **后处理优化**：结合 OpenCV 的形态学开运算和连通域分析，自动清除预测结果中的孤立噪点。

## 📁 目录说明
* `train.py`: 模型的主训练脚本，包含数据集切分与验证流。
* `batch_eval.py`: 批量推理脚本，用于在测试集上生成并保存带原图对比的预测结果图。
* `post_process.py`: OpenCV 形态学后处理演示脚本，用于消除细小噪点。

## ⚙️ 环境配置
推荐使用 Python 3.8+ 环境。请克隆仓库后运行以下命令安装依赖：
```bash
pip install -r requirements.txt
import os
import torch
import matplotlib.pyplot as plt
from PIL import Image
import torchvision.transforms as transforms
from tqdm import tqdm

# 引入 MONAI 模型
from monai.networks.nets import BasicUNet

# ==========================================
# 1. 配置参数与路径
# ==========================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMAGE_SIZE = 512
MODEL_PATH = "checkpoints/best_drive_unet.pth"

# 测试集路径 (根据你的报错信息进行了调整)
TEST_IMG_DIR = "./DRIVE/test/images/"
TEST_FOV_DIR = "./DRIVE/test/mask/"

# 结果保存路径
OUTPUT_DIR = "test_predictions/"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==========================================
# 2. 核心预测与可视化逻辑
# ==========================================
def predict_and_visualize():
    # 检查模型是否存在
    if not os.path.exists(MODEL_PATH):
        print(f"找不到模型文件: {MODEL_PATH}")
        return

    # 加载模型
    print("正在加载模型...")
    model = BasicUNet(
        spatial_dims=2, in_channels=3, out_channels=1,
        features=(64, 128, 256, 512, 1024, 128)
    ).to(DEVICE)

    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    # 预处理
    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
    ])

    # 获取所有测试集图片
    test_images = [f for f in os.listdir(TEST_IMG_DIR) if
                   f.endswith('.tif') or f.endswith('.png') or f.endswith('.jpg')]
    print(f"共找到 {len(test_images)} 张测试图片。开始批量处理...\n")

    with torch.no_grad():
        for img_name in tqdm(test_images, desc="Processing Images"):
            prefix = img_name.split('_')[0]

            # 1. 构建路径并读取图像
            img_path = os.path.join(TEST_IMG_DIR, img_name)
            orig_img = Image.open(img_path).convert("RGB")

            # 读取 FOV 掩码 (兼容 test_mask 命名，如果没有 FOV 掩码，这里会报错，但你有 mask 文件夹所以没问题)
            fov_name = [f for f in os.listdir(TEST_FOV_DIR) if f.startswith(prefix) and f.endswith('.gif')][0]
            fov_path = os.path.join(TEST_FOV_DIR, fov_name)
            fov_mask = Image.open(fov_path).convert("L")

            # 2. 转换为 Tensor 并增加 Batch 维度
            img_tensor = transform(orig_img).unsqueeze(0).to(DEVICE)
            fov_tensor = transform(fov_mask).unsqueeze(0).to(DEVICE)

            # 二值化 FOV
            fov_tensor = (fov_tensor > 0.5).float()

            # 3. 模型推理
            logits = model(img_tensor)
            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).float()

            # 4. 生成可视化拼接图 (因为没有真实标签，所以只画两张图: 原图 和 预测图)
            disp_img = orig_img.resize((IMAGE_SIZE, IMAGE_SIZE))
            disp_pred = preds.squeeze().cpu().numpy()

            # 利用 FOV 掩码强制把视野外的预测噪点抹黑
            disp_fov = fov_tensor.squeeze().cpu().numpy()
            disp_pred = disp_pred * disp_fov

            # 1x2 布局
            fig, axes = plt.subplots(1, 2, figsize=(10, 5))

            axes[0].imshow(disp_img)
            axes[0].set_title(f"Original ({prefix})")
            axes[0].axis("off")

            axes[1].imshow(disp_pred, cmap="gray")
            axes[1].set_title("Prediction")
            axes[1].axis("off")

            plt.tight_layout()

            # 保存到本地文件夹并静默关闭图表
            save_path = os.path.join(OUTPUT_DIR, f"{prefix}_prediction.png")
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close(fig)

    print("\n" + "=" * 40)
    print("🎉 批量预测完成！")
    print(f"因为没有真实标签，已跳过指标计算。")
    print(f"所有预测图已保存至: ./{OUTPUT_DIR}")
    print("=" * 40)


if __name__ == "__main__":
    predict_and_visualize()
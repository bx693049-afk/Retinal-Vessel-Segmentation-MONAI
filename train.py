import os
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from PIL import Image
import torchvision.transforms as transforms
from tqdm import tqdm

# 引入 MONAI 的 U-Net
from monai.networks.nets import BasicUNet

# ==========================================
# 1. 超参数与路径配置
# ==========================================
LEARNING_RATE = 1e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 4
NUM_EPOCHS = 50
IMAGE_SIZE = 512  # U-Net 需要尺寸为 16 的倍数

# 数据集路径配置 (请根据实际情况修改)
IMG_DIR = "./DRIVE/training/images/"
MASK_DIR = "./DRIVE/training/1st_manual/"
FOV_DIR = "./DRIVE/training/mask/"
SAVE_DIR = "checkpoints/"

os.makedirs(SAVE_DIR, exist_ok=True)


# ==========================================
# 2. 自定义 DRIVE 数据集加载器 (带 FOV 掩码)
# ==========================================
class DRIVEDatasetWithFOV(Dataset):
    def __init__(self, image_dir, mask_dir, fov_dir, transform=None):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.fov_dir = fov_dir
        self.transform = transform
        self.images = [f for f in os.listdir(image_dir) if f.endswith('.tif')]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]
        prefix = img_name.split('_')[0]  # 提取数字前缀，如 "21"

        # 构建路径
        img_path = os.path.join(self.image_dir, img_name)
        mask_path = os.path.join(self.mask_dir, f"{prefix}_manual1.gif")

        # 查找对应的 FOV 掩码 (兼容 training_mask 和 test_mask 命名)
        fov_name = [f for f in os.listdir(self.fov_dir) if f.startswith(prefix) and f.endswith('.gif')][0]
        fov_path = os.path.join(self.fov_dir, fov_name)

        # 读取图像
        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")
        fov = Image.open(fov_path).convert("L")

        # 预处理与二值化
        if self.transform:
            image = self.transform(image)
            mask = self.transform(mask)
            fov = self.transform(fov)

            mask = (mask > 0.5).float()
            fov = (fov > 0.5).float()

        return image, mask, fov


# ==========================================
# 3. 核心计算：带 FOV 屏蔽的 Loss 与 指标
# ==========================================
def masked_bce_loss(logits, targets, fov_mask):
    """仅在 FOV 视野内计算二元交叉熵损失"""
    pixel_wise_loss = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
    masked_loss = pixel_wise_loss * fov_mask
    valid_pixels = fov_mask.sum()
    return masked_loss.sum() / (valid_pixels + 1e-8)


def calculate_metrics_with_fov(logits, targets, fov_mask, threshold=0.5, eps=1e-8):
    """仅在 FOV 视野内计算评估指标"""
    probs = torch.sigmoid(logits)
    preds = (probs > threshold).float()

    # 利用 FOV 掩码过滤掉黑边像素，展平为一维
    preds = preds[fov_mask > 0.5]
    targets = targets[fov_mask > 0.5]

    TP = (preds * targets).sum()
    FP = ((preds == 1) & (targets == 0)).float().sum()
    FN = ((preds == 0) & (targets == 1)).float().sum()
    TN = ((preds == 0) & (targets == 0)).float().sum()

    accuracy = (TP + TN) / (TP + TN + FP + FN + eps)
    iou = TP / (TP + FP + FN + eps)
    dice = (2.0 * TP) / (2.0 * TP + FP + FN + eps)
    sensitivity = TP / (TP + FN + eps)
    precision = TP / (TP + FP + eps)

    return {
        "Accuracy": accuracy.item(),
        "IoU": iou.item(),
        "Dice": dice.item(),
        "Sensitivity": sensitivity.item(),
        "Precision": precision.item()
    }


# ==========================================
# 4. 训练与验证循环
# ==========================================
def train_one_epoch(loader, model, optimizer, scaler):
    model.train()
    loop = tqdm(loader, desc="Training")
    total_loss = 0

    for data, targets, fov_masks in loop:
        data = data.to(DEVICE)
        targets = targets.to(DEVICE)
        fov_masks = fov_masks.to(DEVICE)

        with torch.cuda.amp.autocast():
            predictions = model(data)
            loss = masked_bce_loss(predictions, targets, fov_masks)

        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        loop.set_postfix(loss=loss.item())

    return total_loss / len(loader)


def validate(loader, model):
    model.eval()
    total_metrics = {"Accuracy": 0, "IoU": 0, "Dice": 0, "Sensitivity": 0, "Precision": 0}

    with torch.no_grad():
        for data, targets, fov_masks in tqdm(loader, desc="Validating"):
            data = data.to(DEVICE)
            targets = targets.to(DEVICE)
            fov_masks = fov_masks.to(DEVICE)

            logits = model(data)
            batch_metrics = calculate_metrics_with_fov(logits, targets, fov_masks)

            for key in total_metrics:
                total_metrics[key] += batch_metrics[key]

    num_batches = len(loader)
    return {k: v / num_batches for k, v in total_metrics.items()}


# ==========================================
# 5. 主函数
# ==========================================
def main():
    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
    ])

    # 加载数据集并进行 8:2 切分
    full_dataset = DRIVEDatasetWithFOV(IMG_DIR, MASK_DIR, FOV_DIR, transform=transform)
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size

    generator = torch.Generator().manual_seed(42)
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size], generator=generator)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    print(f"Total images: {len(full_dataset)} | Training: {train_size} | Validation: {val_size}")

    # 实例化模型、优化器和混合精度 Scaler
    model = BasicUNet(
        spatial_dims=2,
        in_channels=3,
        out_channels=1,
        features=(64, 128, 256, 512, 1024, 128)
    ).to(DEVICE)

    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scaler = torch.cuda.amp.GradScaler()

    best_dice = 0.0

    print(f"Starting training on device: {DEVICE}")
    for epoch in range(NUM_EPOCHS):
        print(f"\n--- Epoch [{epoch + 1}/{NUM_EPOCHS}] ---")

        train_loss = train_one_epoch(train_loader, model, optimizer, scaler)
        print(f"Train Loss (Masked): {train_loss:.4f}")

        val_metrics = validate(val_loader, model)
        print("Validation Results (Within FOV):")
        for k, v in val_metrics.items():
            print(f"  {k}: {v:.4f}")

        # 根据验证集的 Dice 分数保存最佳模型
        if val_metrics["Dice"] > best_dice:
            print(f"🔥 Dice improved from {best_dice:.4f} to {val_metrics['Dice']:.4f}! Saving model...")
            best_dice = val_metrics["Dice"]
            checkpoint = {
                "epoch": epoch + 1,
                "state_dict": model.state_dict(),
                "best_dice": best_dice,
                "optimizer": optimizer.state_dict()
            }
            torch.save(checkpoint, os.path.join(SAVE_DIR, "best_drive_unet.pth"))

    print(f"\nTraining Complete! Best Validation Dice: {best_dice:.4f}")


if __name__ == "__main__":
    main()
import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# ==========================================
# 1. 配置参数
# ==========================================
# 选取一张你之前生成的预测图进行演示 (请修改为实际路径)
PRED_IMAGE_PATH = "test_predictions/20_prediction.png"
OUTPUT_DIR = "post_process_demo/"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 形态学核大小 (越大，去噪越狠，但可能会切断细小血管)
MORPH_KERNEL_SIZE = (3, 3)
# 连通域面积阈值 (小于此面积的斑块将被视为噪点抹除)
MIN_AREA_THRESHOLD = 50


def post_process_mask(mask):
    """
    对二值掩码进行后处理
    参数: mask (uint8 numpy array, 0 or 255)
    返回: processed_mask
    """
    # --- 步骤 1: 形态学开运算 ---
    # 定义结构元素 (矩形核)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, MORPH_KERNEL_SIZE)

    # 执行开运算 (先腐蚀消除小点，再膨胀恢复形状)
    opened_mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    # --- 步骤 2: 连通域分析 ---
    # 查找所有白色连通域
    # connectivity=8 表示考虑周围8个像素
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(opened_mask, connectivity=8)

    # 创建一个全黑的画布用于放置保留下来的连通域
    filtered_mask = np.zeros_like(opened_mask)

    # 遍历所有连通域 (从 1 开始，因为 0 是背景)
    for i in range(1, num_labels):
        # 获取该连通域的面积 (在 stats 表格的第 4 列)
        area = stats[i, cv2.CC_STAT_AREA]

        # 如果面积大于阈值，则将其保留
        if area >= MIN_AREA_THRESHOLD:
            # 将 labels 图中属于当前 ID 的像素设为白色
            filtered_mask[labels == i] = 255

    return filtered_mask


def main():
    if not os.path.exists(PRED_IMAGE_PATH):
        print(f"Error: 找不到预测图片 {PRED_IMAGE_PATH}，请确认路径。")
        return

    print(f"正在读取预测图: {PRED_IMAGE_PATH}...")

    # OpenCV 读取图片 (默认是 BGR 格式)
    # 因为你之前的图是拼接图，左边是彩色原图，右边是黑白预测
    full_img = cv2.imread(PRED_IMAGE_PATH)

    # 分离出右半部分的预测掩码
    height, width = full_img.shape[:2]
    # 假设它是 1x2 拼接，取右半部分
    raw_pred_bgr = full_img[:, width // 2:]

    # 转为灰度图
    raw_pred_gray = cv2.cvtColor(raw_pred_bgr, cv2.COLOR_BGR2GRAY)

    # 确保是严格的二值图 (0 或 255)
    _, binary_mask = cv2.threshold(raw_pred_gray, 127, 255, cv2.THRESH_BINARY)

    print("开始后处理...")
    # 调用后处理函数
    final_mask = post_process_mask(binary_mask)

    # ==========================================
    # 3. 可视化对比
    # ==========================================
    print("正在生成对比图...")
    # 分离出左半部分的彩色原图用于展示 (需要转为 Matplotlib 用的 RGB)
    orig_img_bgr = full_img[:, :width // 2]
    orig_img_rgb = cv2.cvtColor(orig_img_bgr, cv2.COLOR_BGR2RGB)

    # 创建 1x3 布局
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(orig_img_rgb)
    axes[0].set_title("Original Fundus Image")
    axes[0].axis("off")

    axes[1].imshow(binary_mask, cmap="gray")
    axes[1].set_title("Raw U-Net Prediction")
    axes[1].axis("off")

    axes[2].imshow(final_mask, cmap="gray")
    axes[2].set_title(f"Post-Processed\n(Kernel:{MORPH_KERNEL_SIZE[0]}, Area:{MIN_AREA_THRESHOLD})")
    axes[2].axis("off")

    plt.tight_layout()

    # 保存结果
    save_path = os.path.join(OUTPUT_DIR, "demo_result_20.png")
    plt.savefig(save_path, dpi=150)
    print(f"对比图已保存至: {save_path}")

    # 显示图片
    plt.show()


if __name__ == "__main__":
    main()
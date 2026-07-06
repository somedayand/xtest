import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from transformers import ViTImageProcessor, ViTForImageClassification
from PIL import Image
import requests

def show_attention_heatmap(image_path_or_url):
    print("正在加载模型与处理器...")
    model_name = "google/vit-base-patch16-224"
    processor = ViTImageProcessor.from_pretrained(model_name)
    # 核心：必须设置 output_attentions=True
    model = ViTForImageClassification.from_pretrained(model_name, output_attentions=True)

    # 1. 加载图像 (这里为了演示使用网络胸透图片，你本地测试请换成 Image.open("本地路径"))
    print("正在加载图像...")
    if image_path_or_url.startswith('http'):
        image = Image.open(requests.get(image_path_or_url, stream=True).raw).convert('RGB')
    else:
        image = Image.open(image_path_or_url).convert('RGB')

    # 将原图缩放至 224x224，方便后续叠加
    original_img_resized = np.array(image.resize((224, 224)))

    # 2. 预处理图像并进行推理
    inputs = processor(images=image, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)

    # 3. 提取注意力矩阵
    # outputs.attentions 是一个元组，包含每一层的注意力权重
    # 我们取最后一层 (-1)，形状为: [batch_size, num_heads, seq_len, seq_len]
    attentions = outputs.attentions[-1]

    # 提取 CLS Token (索引 0) 对其他所有 Patch 的注意力权重
    # seq_len = 197 (1个 CLS Token + 196个图像 Patch)
    # 我们只需要 1 到 197 的部分，即图像 Patch 的权重
    # 并在所有注意力头 (num_heads) 上取平均值
    cls_attention = attentions[0, :, 0, 1:].mean(dim=0).numpy()

    # 4. 矩阵重塑与上采样
    # 因为 224x224 的图像经过 patch_size=16 切割后，变成了 14x14 的网格 (14*14=196)
    # 所以我们将一维的注意力权重重塑为 14x14 的矩阵
    attention_matrix = cls_attention.reshape(14, 14)

    # 将 14x14 的注意力矩阵上采样(放大)回 224x224，以便与原图对齐
    attention_resized = cv2.resize(attention_matrix, (224, 224))

    # 5. 归一化与热力图生成
    # 将注意力数值归一化到 0-255 之间
    attention_normalized = (attention_resized - attention_resized.min()) / (attention_resized.max() - attention_resized.min())
    attention_normalized = np.uint8(255 * attention_normalized)

    # 应用伪彩色映射 (JET Colormap)，生成热力图
    heatmap = cv2.applyColorMap(attention_normalized, cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    # 6. 图像叠加与可视化
    # 将原图与热力图按照 0.5 的比例混合叠加
    superimposed_img = cv2.addWeighted(original_img_resized, 0.5, heatmap, 0.5, 0)

    # 使用 Matplotlib 绘图展示
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(original_img_resized)
    axes[0].set_title('Original Image (224x224)')
    axes[0].axis('off')

    axes[1].imshow(attention_normalized, cmap='jet')
    axes[1].set_title('Attention Heatmap')
    axes[1].axis('off')

    axes[2].imshow(superimposed_img)
    axes[2].set_title('Superimposed Output')
    axes[2].axis('off')

    plt.tight_layout()
    plt.savefig('attention_result.jpg')
    print("✅ 热力图已生成并保存为 'attention_result.jpg'！")
    plt.show()

if __name__ == "__main__":
    # 测试一张狗狗图片，看看模型关注了狗狗的哪里
    # 等你下载了胸透或医学图像，把这里的 URL 换成你的本地图片路径即可
    test_url = 'http://images.cocodataset.org/val2017/000000039769.jpg' 
    show_attention_heatmap(test_url)
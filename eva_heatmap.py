# -*- coding: utf-8 -*-
import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from transformers import ViTImageProcessor, ViTForImageClassification
from PIL import Image
import os

def generate_attention_map(model, processor, image_path):
    """提取 ViT 的 CLS Token 对所有 Patch 的注意力权重，并生成热力图"""
    image = Image.open(image_path).convert('RGB')
    original_shape = (224, 224)
    original_img_resized = np.array(image.resize(original_shape))

    # 预处理
    inputs = processor(images=image, return_tensors="pt")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    # 前向传播
    with torch.no_grad():
        outputs = model(**inputs, output_attentions=True)

    logits = outputs.logits
    predicted_class_idx = logits.argmax(-1).item()
    
    # 【修复点1】极其鲁棒的标签读取方式，管它是字符串还是整数
    id2label = getattr(model.config, "id2label", {})
    if str(predicted_class_idx) in id2label:
        predicted_label = id2label[str(predicted_class_idx)]
    elif predicted_class_idx in id2label:
        predicted_label = id2label[predicted_class_idx]
    else:
        # 终极兜底：如果字典丢失，直接硬编码 (0是正常，1是肺炎)
        predicted_label = "PNEUMONIA" if predicted_class_idx == 1 else "NORMAL"
        
    confidence = torch.softmax(logits, dim=-1)[0][predicted_class_idx].item()

    # 提取最后一层的注意力矩阵
    attentions = outputs.attentions[-1] 
    cls_attention = attentions[0, :, 0, 1:].mean(dim=0).cpu().numpy()
    attention_matrix = cls_attention.reshape(14, 14)
    attention_resized = cv2.resize(attention_matrix, original_shape)
    
    # 归一化并生成伪彩色热力图
    attention_normalized = (attention_resized - attention_resized.min()) / (attention_resized.max() - attention_resized.min() + 1e-8)
    attention_normalized = np.uint8(255 * attention_normalized)
    heatmap = cv2.applyColorMap(attention_normalized, cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    superimposed_img = cv2.addWeighted(original_img_resized, 0.6, heatmap, 0.4, 0)
    
    return original_img_resized, superimposed_img, predicted_label, confidence

def main():
    test_image_path = "./chest_xray/chest_xray/test/PNEUMONIA/person100_bacteria_475.jpeg" 
    
    if not os.path.exists(test_image_path):
        print(f"❌ 找不到测试图片: {test_image_path}")
        return

    print("🚀 正在加载你亲手微调的医疗垂直大模型...")
    tuned_model_path = "./vit-pneumonia-model-best" 
    
    tuned_processor = ViTImageProcessor.from_pretrained(tuned_model_path)
    tuned_model = ViTForImageClassification.from_pretrained(
        tuned_model_path,
        attn_implementation="eager"  # <--- 逼迫它吐出被隐藏的热力图数据
    )

    print("🔍 正在给 X 光片做智能推理与注意力热力图分析...")
    orig_img, tuned_heatmap, tuned_label, tuned_conf = generate_attention_map(tuned_model, tuned_processor, test_image_path)

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    
    axes[0].imshow(orig_img)
    axes[0].set_title("Original X-Ray", fontsize=14)
    axes[0].axis('off')
    
    axes[1].imshow(tuned_heatmap)
    axes[1].set_title(f"Our Fine-tuned ViT\nPredict: {tuned_label} ({tuned_conf:.1%})", fontsize=14)
    axes[1].axis('off')
    
    plt.tight_layout()
    output_fig_path = "heatmap_result.jpg"
    plt.savefig(output_fig_path, dpi=300)
    print(f"\n🎉 完美！热力图已生成并保存为 '{output_fig_path}'！准备惊艳全场吧！")
    plt.show()

if __name__ == "__main__":
    main()
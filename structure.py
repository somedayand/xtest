import torch
from transformers import ViTImageProcessor, ViTForImageClassification
from PIL import Image
import requests

# ==========================================
# 1. 加载模型与预处理器 (Processor)
# ==========================================
print("正在加载 ViT 模型...")
model_name = "google/vit-base-patch16-224"

# 预处理器：负责将图片缩放、归一化，转换成模型能看懂的 Tensor
processor = ViTImageProcessor.from_pretrained(model_name)

# 模型本身。注意：这里我们传入了 output_attentions=True
# 这是科研和模型分析的杀手锏，允许我们查看模型在预测时“看”了图片的哪里！
model = ViTForImageClassification.from_pretrained(model_name, output_attentions=True)

# ==========================================
# 2. 准备数据

url = 'http://images.cocodataset.org/val2017/000000039769.jpg'
image = Image.open(requests.get(url, stream=True).raw)
print("图片加载成功！")

# 将图片输入预处理器
inputs = processor(images=image, return_tensors="pt")

# ==========================================
# 3. 模型推理 (Forward Pass)
# ==========================================
print("正在进行模型推理...")
# 使用 torch.no_grad() 可以节省内存，因为我们只是推理，不需要反向传播更新梯度
with torch.no_grad():
    outputs = model(**inputs)

# ==========================================
# 4. 结果解析与“深度分析”展示
# ==========================================
# 获取分类结果 (Logits 是未经过 Softmax 的原始得分)
logits = outputs.logits
predicted_class_idx = logits.argmax(-1).item()
predicted_label = model.config.id2label[predicted_class_idx]

print(f"\n✅ [分类结果]: 模型预测这张图片是: {predicted_label}")

# -- 以下是你在汇报时可以“秀肌肉”的分析部分 --
print("\n🔍 [模型深度分析数据提取]:")
# 获取注意力权重矩阵
attentions = outputs.attentions 

print(f"1. 该 ViT 模型共有 {len(attentions)} 层 Transformer Encoder。")
print(f"2. 最后一层的 Attention 矩阵形状为: {attentions[-1].shape}")
print("   (解释：形状通常为 [batch_size, num_heads, sequence_length, sequence_length])")
print("   (这代表我们可以提取出多头注意力机制中，图像的每一个 Patch 之间是如何相互关联的。)")
print("   (在垂直领域微调时，我们可以利用这些矩阵画出热力图，分析模型到底是根据什么特征做出的判断！)")
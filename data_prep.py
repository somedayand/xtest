from datasets import load_dataset
import numpy as np

try:
    from transformers import ViTImageProcessor
except Exception as exc:
    ViTImageProcessor = None
    _transformers_import_error = exc

# ==========================================
# 1. 指定你的数据集路径 (请改成你解压后的实际路径)
# ==========================================
data_dir = r"D:\西电新生\oh\chest_xray\chest_xray" # Windows 路径前加 r 防止转义

print("正在从本地加载数据集 (这可能需要十几秒)...")
# HuggingFace 超强的一键加载本地文件夹功能
dataset = load_dataset("imagefolder", data_dir=data_dir)

print("\n✅ 数据集加载成功！看下它的结构：")
print(dataset)
# 你会看到类似：DatasetDict({ train: Dataset({...}), test: Dataset({...}), val: Dataset({...}) })

# 获取标签字典 (0: NORMAL, 1: PNEUMONIA)
labels = dataset["train"].features["label"].names
# 使用整数键/值，保持与 Trainer / model.config 期待的一致性
id2label = {i: c for i, c in enumerate(labels)}
label2id = {c: i for i, c in enumerate(labels)}
print(f"标签映射表: {id2label}")

# ==========================================
# 2. 图像预处理 (Transforms)
# ==========================================
print("\n正在配置 ViT 图像预处理器...")
model_name = "google/vit-base-patch16-224"
if ViTImageProcessor is not None:
    processor = ViTImageProcessor.from_pretrained(model_name)
else:
    processor = None
    print(f"⚠️ transformers 预处理器导入失败，改用纯 PIL/numpy 方案：{_transformers_import_error}")

# 定义一个转换函数，把图片转换成模型需要的 Tensor
def transform(example_batch):
    # 医学图像很多是灰度图 (1个通道)，ViT需要 RGB (3个通道)
    # convert("RGB") 保证所有图片通道数一致
    images = [x.convert("RGB") for x in example_batch["image"]]
    if processor is not None:
        # 使用 processor 进行缩放、归一化
        inputs = processor(images, return_tensors="pt")
        inputs["labels"] = example_batch["label"]
        return inputs

    # 兜底方案：不依赖 torch/transformers，也能先验证数据流是否正常
    resized = [img.resize((224, 224)) for img in images]
    pixel_values = []
    for img in resized:
        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = (arr - np.array([0.5, 0.5, 0.5], dtype=np.float32)) / np.array([0.5, 0.5, 0.5], dtype=np.float32)
        pixel_values.append(np.transpose(arr, (2, 0, 1)))
    return {"pixel_values": pixel_values, "labels": example_batch["label"]}

# 将预处理函数应用到整个数据集上 (这里使用的是 on-the-fly 动态处理，省内存)
prepared_dataset = dataset.with_transform(transform)

# ==========================================
# 3. 抽查测试 (验证管道是否打通)
# ==========================================
print("\n🔍 抽查第一张训练图片的张量维度：")
sample = prepared_dataset["train"][0]
# processor 返回的是 batch 形式的 tensor，单样本可能是 [1, 3, 224, 224]
pv = sample['pixel_values']
if hasattr(pv, 'ndim') and pv.ndim == 4 and pv.shape[0] == 1:
    shape = tuple(pv.squeeze(0).shape)
else:
    shape = tuple(pv.shape)
print(f"图像 Tensor 形状: {shape}")  # 期望 (3, 224, 224)
# 确保标签为 Python int 以便索引 id2label
label_id = int(sample['labels'])
print(f"对应的标签 ID: {label_id} (即 {id2label[label_id]})")

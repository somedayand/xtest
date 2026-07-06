# -*- coding: utf-8 -*-
import json
import numpy as np
import torch
import os
from datasets import load_dataset
from transformers import ViTImageProcessor, ViTForImageClassification, TrainingArguments, Trainer

# ==========================================
# 1. 使用相对路径，彻底避开中文编码坑
# ==========================================
# ./ 代表当前脚本所在的目录，直接对接本地文件夹
data_dir = "./chest_xray/chest_xray"

print("正在验证数据集相对路径...")
if not os.path.exists(data_dir):
    print(f"当前运行目录: {os.getcwd()}")
    raise FileNotFoundError(f"找不到数据集，请检查文件夹是否在当前目录下: {data_dir}")

print("路径验证通过，正在从本地加载医学图像数据集...")
dataset = load_dataset("imagefolder", data_dir=data_dir)

labels = dataset["train"].features["label"].names
id2label = {i: c for i, c in enumerate(labels)}
label2id = {c: i for i, c in enumerate(labels)}

processor = ViTImageProcessor.from_pretrained("google/vit-base-patch16-224")

def transform(example_batch):
    images = [x.convert("RGB") for x in example_batch["image"]]
    inputs = processor(images, return_tensors="pt")
    inputs["labels"] = example_batch["label"]
    return inputs

prepared_dataset = dataset.with_transform(transform)
val_split_name = "validation" if "validation" in prepared_dataset else "val"

# ==========================================
# 2. 定义评估指标 (Accuracy)
# ==========================================
def compute_metrics(p):
    predictions = np.argmax(p.predictions, axis=1)
    accuracy = (predictions == p.label_ids).mean()
    return {"accuracy": accuracy}


def make_serializable(value):
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def build_binary_classification_report(pred_labels, true_labels):
    pred_labels = np.asarray(pred_labels)
    true_labels = np.asarray(true_labels)

    tp = int(np.sum((pred_labels == 1) & (true_labels == 1)))
    tn = int(np.sum((pred_labels == 0) & (true_labels == 0)))
    fp = int(np.sum((pred_labels == 1) & (true_labels == 0)))
    fn = int(np.sum((pred_labels == 0) & (true_labels == 1)))

    accuracy = (tp + tn) / max(len(true_labels), 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)

    return {
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "support": int(len(true_labels)),
    }

# ==========================================
# 3. 初始化模型并精准解冻
# ==========================================
print("\n正在初始化模型架构并注入医学2分类头...")
model = ViTForImageClassification.from_pretrained(
    "google/vit-base-patch16-224",
    num_labels=len(labels),
    id2label=id2label,
    label2id=label2id,
    ignore_mismatched_sizes=True 
)

print("应用针对当前版本的名称匹配解冻策略...")
for param in model.parameters():
    param.requires_grad = False

for name, param in model.named_parameters():
    if "classifier" in name:  
        param.requires_grad = True
    elif "layernorm" in name.lower(): 
        param.requires_grad = True
    elif "layers.10" in name or "layers.11" in name: 
        param.requires_grad = True

print("\n以下核心网络层已成功激活并参与微调：")
for name, param in model.named_parameters():
    if param.requires_grad:
        print(f" - {name}")

# ==========================================
# 4. 配置训练参数 (Trainer API)
# ==========================================
training_args = TrainingArguments(
    output_dir="./vit-pneumonia-model",
    per_device_train_batch_size=16,      
    eval_strategy="epoch",               
    save_strategy="epoch",               
    num_train_epochs=3,                  
    fp16=False, 
    logging_steps=10,
    learning_rate=2e-4,
    load_best_model_at_end=True,         
    metric_for_best_model="accuracy",
    greater_is_better=True,
    remove_unused_columns=False,         
)

# ==========================================
# 5. 启动训练器
# ==========================================
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=prepared_dataset["train"],
    eval_dataset=prepared_dataset[val_split_name], 
    compute_metrics=compute_metrics,
)

if __name__ == "__main__":
    if torch.cuda.is_available():
        print(f"检测到 CUDA 设备: {torch.cuda.get_device_name(0)}，计算能力: {torch.cuda.get_device_capability(0)}")
    else:
        raise RuntimeError("当前 PyTorch 未检测到可用 CUDA 设备，无法进行 GPU 训练")

    print("\n🚀 引擎点火！正式启动 GPU 加速微调训练...")
    train_result = trainer.train()
    
    print("\n✅ 训练完美完成！正在保存最佳模型权重...")
    trainer.save_model("./vit-pneumonia-model-best")
    processor.save_pretrained("./vit-pneumonia-model-best")

    test_result = trainer.predict(prepared_dataset["test"])
    val_result = trainer.evaluate(prepared_dataset[val_split_name])
    test_pred_labels = np.argmax(test_result.predictions, axis=1)
    test_true_labels = test_result.label_ids

    evidence_dir = "."

    evidence = {
        "cuda_device": torch.cuda.get_device_name(0),
        "cuda_capability": list(torch.cuda.get_device_capability(0)),
        "training_arguments": {key: make_serializable(value) for key, value in training_args.to_dict().items()},
        "trainable_parameters": [name for name, param in model.named_parameters() if param.requires_grad],
        "train_metrics": {key: make_serializable(value) for key, value in train_result.metrics.items()},
        "val_metrics": {key: make_serializable(value) for key, value in val_result.items()},
        "test_metrics": {key: make_serializable(value) for key, value in test_result.metrics.items()},
        "test_report": build_binary_classification_report(test_pred_labels, test_true_labels),
        "id2label": {str(key): value for key, value in id2label.items()},
        "label2id": label2id,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "log_history": [{key: make_serializable(value) for key, value in row.items()} for row in trainer.state.log_history],
    }

    with open(os.path.join(evidence_dir, "training_config.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "training_arguments": evidence["training_arguments"],
                "trainable_parameters": evidence["trainable_parameters"],
                "id2label": evidence["id2label"],
                "label2id": evidence["label2id"],
                "best_checkpoint": evidence["best_checkpoint"],
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    with open(os.path.join(evidence_dir, "training_evidence.json"), "w", encoding="utf-8") as f:
        json.dump(evidence, f, ensure_ascii=False, indent=2)

    with open(os.path.join(evidence_dir, "test_predictions.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "predicted_labels": test_pred_labels.tolist(),
                "true_labels": test_true_labels.tolist(),
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    trainer.save_state()
    print("🎉 垂直领域模型已成功保存在本地！")
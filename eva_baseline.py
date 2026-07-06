# -*- coding: utf-8 -*-
import numpy as np
import torch
import os
from datasets import load_dataset
from transformers import ViTImageProcessor, ViTForImageClassification, Trainer, TrainingArguments

def compute_metrics(p):
    predictions = np.argmax(p.predictions, axis=1)
    accuracy = (predictions == p.label_ids).mean()
    return {"accuracy": accuracy}

def main():
    data_dir = "./chest_xray/chest_xray"
    if not os.path.exists(data_dir):
        print("❌ 找不到数据集，请检查路径！")
        return

    dataset = load_dataset("imagefolder", data_dir=data_dir, split="test")


    model_name = "google/vit-base-patch16-224"
    processor = ViTImageProcessor.from_pretrained(model_name)
    model = ViTForImageClassification.from_pretrained(
        model_name,
        num_labels=2,
        ignore_mismatched_sizes=True
    )

    def transform(example_batch):
        images = [x.convert("RGB") for x in example_batch["image"]]
        inputs = processor(images, return_tensors="pt")
        inputs["labels"] = example_batch["label"]
        return inputs

    prepared_test = dataset.with_transform(transform)

    training_args = TrainingArguments(
        output_dir="./tmp_baseline",
        per_device_eval_batch_size=16, 
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        compute_metrics=compute_metrics,
    )

    print("\n" + "█"*50)
    print(" "*8 + "🚀 开始原始模型的基线 (Baseline) 大考")
    print("█"*50)
    
    results = trainer.predict(prepared_test)
    
    test_loss = results.metrics['test_loss']
    test_accuracy = results.metrics['test_accuracy']

    print(f"\n✅ 批卷完成！微调前原始模型的成绩如下：")
    print("-" * 50)
    print(f"   原始损失值 (Loss)   : {test_loss:.4f} (数值会非常大，说明它在乱猜)")
    print(f"   原始准确率 (Acc)    : {test_accuracy:.2%} (应该在 50% 左右)")
    print("-" * 50)

if __name__ == "__main__":
    main()
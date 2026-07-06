# -*- coding: utf-8 -*-
import torch
import cv2
import numpy as np
import gradio as gr
from transformers import ViTImageProcessor, ViTForImageClassification
from PIL import Image

print("正在加载模型，请稍候...")
# 全局加载模型，避免每次点击都重新加载
model_path = "./vit-pneumonia-model-best" 
processor = ViTImageProcessor.from_pretrained(model_path)
model = ViTForImageClassification.from_pretrained(model_path, attn_implementation="eager")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
print("模型加载完毕！")

def diagnose_and_compare(image, doctor_confidence):
    """处理图像，生成热力图，并对比置信度"""
    if image is None:
        return None, "请先上传一张 X 光片！", "无数据", "无数据"

    image = image.convert("RGB") 
    
    original_shape = (224, 224)
    image_resized = image.resize(original_shape)
    img_array = np.array(image_resized)
    
    inputs = processor(images=image_resized, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    # 2. 核心推理与热力图提取
    with torch.no_grad():
        outputs = model(**inputs, output_attentions=True)

    logits = outputs.logits
    predicted_idx = logits.argmax(-1).item()
    ai_confidence = torch.softmax(logits, dim=-1)[0][predicted_idx].item() * 100
    
    # 获取标签 
    id2label = getattr(model.config, "id2label", {})
    if str(predicted_idx) in id2label:
        predicted_label = id2label[str(predicted_idx)]
    elif predicted_idx in id2label:
        predicted_label = id2label[predicted_idx]
    else:
        predicted_label = "PNEUMONIA" if predicted_idx == 1 else "NORMAL"

    # 3. 生成注意力热力图
    attentions = outputs.attentions[-1] 
    cls_attention = attentions[0, :, 0, 1:].mean(dim=0).cpu().numpy()
    attention_matrix = cls_attention.reshape(14, 14)
    attention_resized = cv2.resize(attention_matrix, original_shape)
    
    attention_normalized = (attention_resized - attention_resized.min()) / (attention_resized.max() - attention_resized.min() + 1e-8)
    attention_normalized = np.uint8(255 * attention_normalized)
    heatmap = cv2.applyColorMap(attention_normalized, cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    
    superimposed_img = cv2.addWeighted(img_array, 0.6, heatmap, 0.4, 0)

    # ==========================================
    # 4. 格式化输出 (提高精度到保留两位小数)
    # ==========================================
    result_text = f"【 {predicted_label} 】"
    
    # 计算 AI 对“肺炎”的概率，保留两位小数防止粗暴舍入为100%
    if predicted_label == "PNEUMONIA":
        ai_prob = ai_confidence
    else:
        ai_prob = 100.0 - ai_confidence
        
    ai_conf_text = f"AI 判断肺炎概率: {ai_prob:.2f}%" 
    doc_conf_text = f"医生初步判断肺炎概率: {doctor_confidence:.2f}%"
    
    # 人机一致性分析话术
    diff = abs(ai_prob - doctor_confidence)
    if diff < 15:
        analysis = "✅ 人机判断高度一致，建议确诊。"
    elif ai_prob > 80 and doctor_confidence < 50:
        analysis = "⚠️ AI 强烈提示肺炎风险（请观察热力图高亮病灶区），建议医生复核防止漏诊。"
    elif ai_prob < 20 and doctor_confidence > 80:
        analysis = "⚠️ 医生提示异常但机器未检出，建议结合临床听诊及血常规复核。"
    else:
        analysis = "🔍 人机判断存在分歧，建议结合临床听诊与血常规进一步查验。"

    return superimposed_img, result_text, f"{ai_conf_text}\n{doc_conf_text}", analysis
# ==========================================
# 搭建网页 UI 界面
# ==========================================
with gr.Blocks(title="AI 医学影像全景诊断系统") as interface:
    gr.Markdown("# 🏥 人机协同：肺炎智能诊断工作站")
    gr.Markdown("上传胸透影像，输入医师初步判断，AI 将自动锁定病灶并进行双盲对比。")
    
    with gr.Row():
        with gr.Column():
            input_image = gr.Image(type="pil", label="上传胸透 X 光片")
            doctor_slider = gr.Slider(minimum=0, maximum=100, value=50, step=1, label="👩‍⚕️ 医生初步判断（肺炎可能性 %）")
            submit_btn = gr.Button("🚀 启动 AI 深度诊断", variant="primary")
            
        with gr.Column():
            output_heatmap = gr.Image(label="AI 视觉病灶热力图")
            output_label = gr.Textbox(label="🚨 AI 最终诊断结论", text_align="center")
            output_compare = gr.Textbox(label="📊 人机置信度对比", lines=2)
            output_analysis = gr.Textbox(label="💡 临床辅助参考建议")

    submit_btn.click(
        fn=diagnose_and_compare,
        inputs=[input_image, doctor_slider],
        outputs=[output_heatmap, output_label, output_compare, output_analysis]
    )

if __name__ == "__main__":
    print("🚀 正在启动 Web 服务...")
    # 启动网页，share=True 会生成一个公网链接，你可以直接发给同学或在手机上打开！
    interface.launch(share=False)
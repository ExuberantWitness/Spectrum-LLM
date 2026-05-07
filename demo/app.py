"""
Gradio Demo: Spectrum Situational Awareness VLM

Upload a spectrogram → model outputs:
1. Detection bounding boxes drawn on the image
2. Modulation classification for each signal
3. Chain-of-thought reasoning
"""

import argparse
import json
import re
import os

import gradio as gr
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from qwen_vl_utils import process_vision_info


# Color map for modulation families
FAMILY_COLORS = {
    "PSK": "#FF6B6B",
    "QAM": "#4ECDC4",
    "FSK": "#45B7D1",
    "OFDM": "#96CEB4",
    "ASK_OOK": "#FFEAA7",
    "AM_FM_CHIRP": "#DDA0DD",
    "UNKNOWN": "#CCCCCC",
}


SYSTEM_PROMPT = """你是一个频谱态势感知分析专家。你的任务是分析时频图（spectrogram），完成以下工作：
1. 信号检测：定位图中所有射频信号的时间和频率范围
2. 调制识别：判断每个信号的调制类型（所属调制家族和具体调制方式）
3. 推理生成：逐步说明你的分析过程和判断依据

输出格式要求：
- 先给出分析推理过程（<thinking>标签内）
- 然后给出结构化JSON结果（<answer>标签内）
- JSON中的信号列表包含：id、freq_norm、time_norm、modulation_family、modulation、confidence"""


USER_PROMPT = "请分析这幅时频图，识别其中的信号，并给出每个信号的位置、调制类型和推理过程。"


def load_model(model_name, adapter_path=None, image_resolution=512, bf16=True):
    dtype = torch.bfloat16 if bf16 else torch.float16

    processor = AutoProcessor.from_pretrained(
        model_name,
        min_pixels=image_resolution * image_resolution,
        max_pixels=image_resolution * image_resolution,
    )

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_name,
        torch_dtype=dtype,
        device_map="auto",
    )

    if adapter_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_path)
        model = model.merge_and_unload()

    model.eval()
    return model, processor


def run_inference(model, processor, image_path, max_new_tokens=2048):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": f"file://{image_path}"},
                {"type": "text", "text": USER_PROMPT},
            ],
        },
    ]

    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs if image_inputs else None,
        videos=video_inputs if video_inputs else None,
        padding=True,
        return_tensors="pt",
    ).to(model.device)

    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )

    generated_ids_trimmed = [
        out_ids[len(in_ids):]
        for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True
    )[0]

    return output_text


def parse_response(response_text):
    """Parse model response into thinking, signals, and answer."""
    thinking = ""
    signals = []
    scene_summary = ""

    # Extract thinking
    think_match = re.search(r'<thinking>(.*?)</thinking>', response_text, re.DOTALL)
    if think_match:
        thinking = think_match.group(1).strip()

    # Extract JSON answer
    json_match = re.search(r'<answer>\s*(.*?)\s*</answer>', response_text, re.DOTALL)
    if json_match:
        try:
            answer = json.loads(json_match.group(1))
            signals = answer.get("signals", [])
            scene_summary = answer.get("scene_summary", "")
        except json.JSONDecodeError:
            pass

    return thinking, signals, scene_summary


def draw_boxes_on_image(image, signals):
    """Draw bounding boxes on the spectrogram image."""
    img = image.copy().convert("RGB")
    draw = ImageDraw.Draw(img)
    width, height = img.size

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
    except (OSError, IOError):
        font = ImageFont.load_default()

    for sig in signals:
        freq = sig.get("freq_norm", [0, 1])
        time_val = sig.get("time_norm", [0, 1])

        # Convert normalized coords to pixel coords
        # Note: freq_norm maps to x-axis, time_norm maps to y-axis
        x1 = int(freq[0] * width)
        y1 = int(time_val[0] * height)
        x2 = int(freq[1] * width)
        y2 = int(time_val[1] * height)

        family = sig.get("modulation_family", "UNKNOWN")
        color = FAMILY_COLORS.get(family, "#CCCCCC")

        # Draw box
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)

        # Draw label
        label = f"#{sig.get('id', '?')} {family} ({sig.get('modulation', '?')})"
        bbox = draw.textbbox((x1, y1 - 20), label, font=font)
        draw.rectangle(bbox, fill=color)
        draw.text((x1, y1 - 20), label, fill="black", font=font)

    return img


def analyze_spectrogram(image, model_name, adapter_path):
    """Main analysis function for Gradio interface."""
    if image is None:
        return None, "Please upload an image.", "", ""

    # Save uploaded image to temp path
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        Image.fromarray(image).save(f.name)
        temp_path = f.name

    try:
        model, processor = load_model(model_name, adapter_path or None)
        response = run_inference(model, processor, temp_path)
    finally:
        os.unlink(temp_path)

    thinking, signals, scene_summary = parse_response(response)

    # Draw boxes
    input_image = Image.fromarray(image)
    annotated_image = draw_boxes_on_image(input_image, signals)

    # Format signal table
    signal_table = ""
    if signals:
        signal_table = "### Detected Signals\n\n"
        signal_table += "| ID | Family | Modulation | Freq Range | Time Range | Conf |\n"
        signal_table += "|----|--------|------------|------------|------------|------|\n"
        for sig in signals:
            freq = sig.get("freq_norm", [0, 1])
            time_val = sig.get("time_norm", [0, 1])
            signal_table += (
                f"| {sig.get('id', '?')} | {sig.get('modulation_family', '?')} "
                f"| {sig.get('modulation', '?')} "
                f"| [{freq[0]:.2f}, {freq[1]:.2f}] "
                f"| [{time_val[0]:.2f}, {time_val[1]:.2f}] "
                f"| {sig.get('confidence', '?')} |\n"
            )
        if scene_summary:
            signal_table += f"\n**Scene**: {scene_summary}\n"

    # Format thinking
    thinking_md = ""
    if thinking:
        thinking_md = f"### Chain-of-Thought\n\n{thinking}"

    return annotated_image, signal_table, thinking_md, response


# Build Gradio interface
with gr.Blocks(title="Spectrum Situational Awareness VLM") as demo:
    gr.Markdown("# Spectrum Situational Awareness VLM Demo")
    gr.Markdown(
        "Upload a spectrogram image to detect signals, classify modulations, "
        "and view the model's chain-of-thought reasoning."
    )

    with gr.Row():
        with gr.Column(scale=1):
            input_image = gr.Image(label="Upload Spectrogram", type="numpy")
            model_name = gr.Textbox(
                label="Model Name",
                value="Qwen/Qwen2.5-VL-3B-Instruct",
            )
            adapter_path = gr.Textbox(
                label="LoRA Adapter Path (optional)",
                value="",
                placeholder="Leave empty for unfinetuned baseline",
            )
            analyze_btn = gr.Button("Analyze", variant="primary")

        with gr.Column(scale=1):
            output_image = gr.Image(label="Detection Results", type="pil")

    with gr.Row():
        signal_table = gr.Markdown(label="Signal Detection Table")

    with gr.Row():
        thinking_output = gr.Markdown(label="Chain-of-Thought")

    with gr.Accordion("Raw Response", open=False):
        raw_response = gr.Textbox(label="Raw Model Output", lines=10)

    analyze_btn.click(
        fn=analyze_spectrogram,
        inputs=[input_image, model_name, adapter_path],
        outputs=[output_image, signal_table, thinking_output, raw_response],
    )

    gr.Examples(
        examples=[
            ["./data/raw/test/images/000000.png"],
        ],
        inputs=[input_image],
        label="Example Spectrograms (if available)",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--share", action="store_true", help="Create public link")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    demo.launch(share=args.share, server_port=args.port)

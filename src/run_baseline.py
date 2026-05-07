"""
Baseline inference: run unfinetuned Qwen2.5-VL-3B on test spectrograms.

Produces predictions JSONL for comparison with SFT models.
"""

import argparse
import json
import os
from pathlib import Path

import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from qwen_vl_utils import process_vision_info


SYSTEM_PROMPT = """你是一个频谱态势感知分析专家。你的任务是分析时频图（spectrogram），完成以下工作：
1. 信号检测：定位图中所有射频信号的时间和频率范围
2. 调制识别：判断每个信号的调制类型（所属调制家族和具体调制方式）
3. 推理生成：逐步说明你的分析过程和判断依据

输出格式要求：
- 先给出分析推理过程（<thinking>标签内）
- 然后给出结构化JSON结果（<answer>标签内）
- JSON中的信号列表包含：id、freq_norm（归一化频率范围）、time_norm（归一化时间范围）、modulation_family、modulation、confidence"""


USER_PROMPT = "请分析这幅时频图，识别其中的信号，并给出每个信号的位置、调制类型和推理过程。"


def parse_args():
    parser = argparse.ArgumentParser(description="Run baseline inference")
    parser.add_argument("--model_name", type=str,
                        default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--adapter_path", type=str, default=None,
                        help="LoRA adapter path (None for unfinetuned baseline)")
    parser.add_argument("--test_data_dir", type=str, default="./data/raw/test")
    parser.add_argument("--output_file", type=str, default="./outputs/baseline/predictions.jsonl")
    parser.add_argument("--max_new_tokens", type=int, default=2048)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--image_resolution", type=int, default=512)
    parser.add_argument("--fp16", action="store_true", default=False)
    parser.add_argument("--bf16", action="store_true", default=True)
    parser.add_argument("--flash_attn", type=str, default="fa2")
    parser.add_argument("--max_samples", type=int, default=None)
    return parser.parse_args()


def load_model(args):
    attn_impl = "flash_attention_2" if args.flash_attn == "fa2" else args.flash_attn
    dtype = torch.bfloat16 if args.bf16 else torch.float16

    processor = AutoProcessor.from_pretrained(
        args.model_name,
        min_pixels=args.image_resolution * args.image_resolution,
        max_pixels=args.image_resolution * args.image_resolution,
    )

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_name,
        torch_dtype=dtype,
        attn_implementation=attn_impl,
        device_map="auto",
    )

    # Load LoRA adapter if provided
    if args.adapter_path:
        from peft import PeftModel
        print(f"  Loading LoRA adapter from {args.adapter_path}")
        model = PeftModel.from_pretrained(model, args.adapter_path)
        model = model.merge_and_unload()

    model.eval()
    return model, processor


def run_inference(model, processor, image_path, prompt, max_new_tokens=2048):
    """Run inference on a single image."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": f"file://{image_path}"},
                {"type": "text", "text": prompt},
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
            temperature=1.0,
            top_p=1.0,
        )

    # Decode only new tokens
    generated_ids_trimmed = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True
    )[0]

    return output_text


def main():
    args = parse_args()

    print(f"=== Running baseline inference ===")
    print(f"  Model: {args.model_name}")
    print(f"  Adapter: {args.adapter_path or 'None (unfinetuned)'}")
    print(f"  Test data: {args.test_data_dir}")

    model, processor = load_model(args)

    # Find test images
    img_dir = Path(args.test_data_dir) / "images"
    lbl_dir = Path(args.test_data_dir) / "labels"
    if not img_dir.exists():
        img_dir = Path(args.test_data_dir)
    images = sorted(img_dir.glob("*.png"))

    if args.max_samples:
        images = images[:args.max_samples]

    print(f"  Found {len(images)} test images")

    # Output directory
    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    results = []
    for i, img_path in enumerate(images):
        response = run_inference(model, processor, str(img_path), USER_PROMPT,
                                 args.max_new_tokens)

        # Load GT label if available
        gt_label = {}
        lbl_path = lbl_dir / f"{img_path.stem}.json"
        if lbl_path.exists():
            with open(lbl_path) as f:
                gt_label = json.load(f)

        result = {
            "image": str(img_path),
            "response": response,
            "ground_truth": gt_label,
        }
        results.append(result)

        if (i + 1) % 10 == 0:
            print(f"  Processed {i+1}/{len(images)}")

    # Save predictions
    with open(output_path, "w") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"=== Saved {len(results)} predictions to {output_path} ===")


if __name__ == "__main__":
    main()

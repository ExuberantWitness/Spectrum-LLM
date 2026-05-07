"""
Few-Shot AMC Inference: Run Spectrum-LLM on RadioML 2016.10A test set.

Runs Qwen2.5-VL-3B (with optional LoRA adapter) on spectrogram images
and outputs predictions JSONL for evaluation.
"""

import argparse
import json
import os
from pathlib import Path

import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from qwen_vl_utils import process_vision_info

CLASSES_11 = ['8PSK', 'AM-DSB', 'AM-SSB', 'BPSK', 'CPFSK',
              'GFSK', 'PAM4', 'QAM16', 'QAM64', 'QPSK', 'WBFM']

SYSTEM_PROMPT = """你是一个射频信号调制识别专家。你的任务是分析时频图（spectrogram），判断信号的调制类型。

可选的调制类型为：8PSK, AM-DSB, AM-SSB, BPSK, CPFSK, GFSK, PAM4, QAM16, QAM64, QPSK, WBFM

输出格式要求：
- 先给出分析推理过程（<thinking>标签内）
- 然后给出分类结果（<answer>标签内）
- JSON包含：class（调制类型）和confidence（置信度）

示例输出：
<thinking>
观察该时频图，分析信号的调制特征。
</thinking>
<answer>
{"class": "QPSK", "confidence": 0.92}
</answer>"""

USER_PROMPT = "请分析这幅时频图，判断信号的调制类型。从以下选项中选择一个：8PSK, AM-DSB, AM-SSB, BPSK, CPFSK, GFSK, PAM4, QAM16, QAM64, QPSK, WBFM"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str,
                        default="/home/client/code/models/Qwen/Qwen2___5-VL-3B-Instruct")
    parser.add_argument("--adapter_path", type=str, default=None)
    parser.add_argument("--test_dir", type=str, required=True,
                        help="Directory with test/images/ and test/labels.json")
    parser.add_argument("--output_file", type=str, required=True)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--bf16", action="store_true", default=True)
    parser.add_argument("--flash_attn", type=str, default="sdpa")
    parser.add_argument("--image_resolution", type=int, default=224)
    parser.add_argument("--batch_size", type=int, default=1)
    return parser.parse_args()


def main():
    args = parse_args()

    print(f"=== Few-Shot AMC Inference ===")
    print(f"  Model: {args.model_name}")
    print(f"  Adapter: {args.adapter_path or 'None (baseline)'}")
    print(f"  Test dir: {args.test_dir}")

    # Load model
    processor = AutoProcessor.from_pretrained(
        args.model_name,
        min_pixels=args.image_resolution * args.image_resolution,
        max_pixels=args.image_resolution * args.image_resolution,
    )

    attn_impl = "flash_attention_2" if args.flash_attn == "fa2" else args.flash_attn
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_name,
        torch_dtype=torch.bfloat16 if args.bf16 else torch.float16,
        attn_implementation=attn_impl,
        device_map="auto",
    )

    if args.adapter_path:
        from peft import PeftModel
        print(f"  Loading LoRA adapter from {args.adapter_path}")
        model = PeftModel.from_pretrained(model, args.adapter_path)
        model = model.merge_and_unload()

    model.eval()

    # Load test data
    test_dir = Path(args.test_dir)
    img_dir = test_dir / "images"
    labels_path = test_dir / "labels.json"

    with open(labels_path) as f:
        labels = json.load(f)

    images = sorted(img_dir.glob("*.png"))
    if args.max_samples:
        images = images[:args.max_samples]
        labels = labels[:args.max_samples]

    print(f"  Found {len(images)} test images")

    # Run inference
    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    results = []
    for i, (img_path, label) in enumerate(zip(images, labels)):
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": [
                {"type": "image", "image": f"file://{img_path}"},
                {"type": "text", "text": USER_PROMPT},
            ]},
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
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
            )

        generated_ids_trimmed = [
            out_ids[len(in_ids):]
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        response = processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True
        )[0]

        results.append({
            "image": str(img_path),
            "response": response,
            "ground_truth": label,
        })

        if (i + 1) % 50 == 0:
            print(f"  Processed {i+1}/{len(images)}")
            # Quick accuracy check
            correct = sum(1 for r in results
                         if parse_class(r["response"]) == r["ground_truth"]["class"])
            print(f"    Running accuracy: {correct}/{i+1} = {correct/(i+1):.4f}")

    # Save predictions
    with open(output_path, 'w') as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')

    # Final accuracy
    correct = sum(1 for r in results
                 if parse_class(r["response"]) == r["ground_truth"]["class"])
    print(f"\n=== Final: {correct}/{len(results)} = {correct/len(results):.4f} ===")
    print(f"Saved to {output_path}")


def parse_class(text):
    """Extract predicted class from response."""
    import re
    match = re.search(r'<answer>\s*(.*?)\s*</answer>', text, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(1))
            return data.get("class", None)
        except json.JSONDecodeError:
            pass
    match = re.search(r'\{[^}]*"class"\s*:\s*"([^"]+)"[^}]*\}', text)
    if match:
        return match.group(1)
    return None


if __name__ == "__main__":
    main()

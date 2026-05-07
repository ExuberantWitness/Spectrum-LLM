"""
Build SFT training data from generated spectrograms + annotations.

Converts raw spectrogram images + GT JSON annotations into
{image, prompt, response} triples formatted for Qwen2.5-VL SFT.

Output format: JSONL with fields:
  - messages: list of chat messages (system, user, assistant)
  - images: list of image paths
"""

import argparse
import json
import os
import random
from pathlib import Path

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cot_templates import build_prompt, build_cot_response


SYSTEM_PROMPT = """你是一个频谱态势感知分析专家。你的任务是分析时频图（spectrogram），完成以下工作：
1. 信号检测：定位图中所有射频信号的时间和频率范围
2. 调制识别：判断每个信号的调制类型（所属调制家族和具体调制方式）
3. 推理生成：逐步说明你的分析过程和判断依据

输出格式要求：
- 先给出分析推理过程（<thinking>标签内）
- 然后给出结构化JSON结果（<answer>标签内）
- JSON中的信号列表包含：id、freq_norm（归一化频率范围）、time_norm（归一化时间范围）、modulation_family、modulation、confidence"""


def build_sft_sample(
    image_path: str,
    annotation: dict,
    use_cot: bool = True,
) -> dict:
    """Build a single SFT training sample.

    Args:
        image_path: Path to the spectrogram image
        annotation: GT annotation dict with 'signals' list
        use_cot: Whether to include chain-of-thought (False for no-CoT baseline)

    Returns:
        Dict with 'messages' and 'images' keys for SFT training.
    """
    prompt = build_prompt()

    if use_cot:
        response = build_cot_response(annotation["signals"])
    else:
        # No-CoT baseline: direct JSON answer
        import json as _json
        answer_signals = []
        for i, sig in enumerate(annotation["signals"]):
            freq = sig.get("freq_norm", [0, 1])
            time_val = sig.get("time_norm", [0, 1])
            answer_signals.append({
                "id": i + 1,
                "freq_norm": [round(freq[0], 4), round(freq[1], 4)],
                "time_norm": [round(time_val[0], 4), round(time_val[1], 4)],
                "modulation_family": sig.get("family_6", "UNKNOWN"),
                "modulation": sig.get("class_name", "unknown"),
                "confidence": round(random.uniform(0.7, 0.98), 2),
            })
        response = _json.dumps({
            "signals": answer_signals,
            "scene_summary": f"检测到{len(annotation['signals'])}个信号",
        }, ensure_ascii=False, indent=2)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_path},
                {"type": "text", "text": prompt},
            ],
        },
        {"role": "assistant", "content": response},
    ]

    return {
        "messages": messages,
        "images": [image_path],
    }


def build_dataset(
    raw_dir: str,
    output_dir: str,
    split: str = "train",
    use_cot: bool = True,
    seed: int = 42,
):
    """Convert raw spectrograms + annotations to SFT JSONL format."""
    random.seed(seed)

    img_dir = Path(raw_dir) / split / "images"
    lbl_dir = Path(raw_dir) / split / "labels"
    out_path = Path(output_dir) / f"{split}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if not img_dir.exists():
        print(f"  [{split}] Image directory not found: {img_dir}")
        return 0

    images = sorted(img_dir.glob("*.png"))
    print(f"  [{split}] Processing {len(images)} samples (CoT={use_cot})")

    count = 0
    with open(out_path, "w") as f:
        for img_path in images:
            lbl_path = lbl_dir / f"{img_path.stem}.json"
            if not lbl_path.exists():
                continue

            with open(lbl_path) as lf:
                annotation = json.load(lf)

            sample = build_sft_sample(
                image_path=str(img_path),
                annotation=annotation,
                use_cot=use_cot,
            )

            f.write(json.dumps(sample, ensure_ascii=False) + "\n")
            count += 1

            if count % 1000 == 0:
                print(f"  [{split}] Processed {count}/{len(images)}")

    print(f"  [{split}] Wrote {count} samples to {out_path}")
    return count


def main():
    parser = argparse.ArgumentParser(description="Build SFT data from spectrograms")
    parser.add_argument("--raw_dir", type=str, default="./data/raw",
                        help="Raw spectrogram directory")
    parser.add_argument("--output_dir", type=str, default="./data/sft",
                        help="Output SFT JSONL directory")
    parser.add_argument("--split", type=str, nargs="+",
                        default=["train", "val", "test"])
    parser.add_argument("--no_cot", action="store_true",
                        help="Build without chain-of-thought (for baseline)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    use_cot = not args.no_cot
    suffix = "" if use_cot else "_no_cot"
    out_dir = args.output_dir + suffix

    print(f"=== Building SFT data (CoT={use_cot}) ===")
    print(f"  Input: {args.raw_dir}")
    print(f"  Output: {out_dir}")

    total = 0
    for split in args.split:
        n = build_dataset(
            raw_dir=args.raw_dir,
            output_dir=out_dir,
            split=split,
            use_cot=use_cot,
            seed=args.seed,
        )
        total += n

    print(f"=== Total: {total} samples ===")


if __name__ == "__main__":
    main()

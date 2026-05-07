"""
Few-Shot AMC Evaluation Script.

Evaluates Spectrum-LLM on the RadioML 2016.10A few-shot classification task.
Pure classification accuracy — no bbox detection required.

Metrics:
1. Overall accuracy (all SNR)
2. High-SNR accuracy (SNR >= 0 dB)
3. Per-SNR accuracy curve
4. Per-class accuracy
5. Confusion matrix
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np


CLASSES_11 = ['8PSK', 'AM-DSB', 'AM-SSB', 'BPSK', 'CPFSK',
              'GFSK', 'PAM4', 'QAM16', 'QAM64', 'QPSK', 'WBFM']

CLASS_TO_FAMILY = {
    '8PSK': 'PSK', 'BPSK': 'PSK', 'QPSK': 'PSK',
    'QAM16': 'QAM', 'QAM64': 'QAM',
    'CPFSK': 'FSK', 'GFSK': 'FSK',
    'PAM4': 'ASK_OOK',
    'AM-DSB': 'AM_FM', 'AM-SSB': 'AM_FM', 'WBFM': 'AM_FM',
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=str, required=True)
    parser.add_argument("--labels", type=str, required=True,
                        help="Path to labels.json or labels.csv")
    parser.add_argument("--output", type=str, default=None)
    return parser.parse_args()


def parse_prediction(text):
    """Extract class prediction from model response."""
    # Try <answer> tag first
    match = re.search(r'<answer>\s*(.*?)\s*</answer>', text, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(1))
            return data.get("class", None)
        except json.JSONDecodeError:
            pass

    # Try finding JSON directly
    match = re.search(r'\{[^}]*"class"\s*:\s*"([^"]+)"[^}]*\}', text)
    if match:
        return match.group(1)

    # Try finding class name directly in text
    for cls in CLASSES_11:
        if cls in text:
            return cls

    return None


def load_labels(path):
    """Load ground truth labels."""
    p = Path(path)
    if p.suffix == '.json':
        with open(p) as f:
            return json.load(f)
    elif p.suffix == '.csv':
        import csv
        with open(p) as f:
            reader = csv.DictReader(f)
            return list(reader)
    return []


def compute_accuracy(predictions, labels):
    """Compute classification metrics."""
    correct = 0
    total = 0
    per_class_correct = defaultdict(int)
    per_class_total = defaultdict(int)
    per_snr_correct = defaultdict(int)
    per_snr_total = defaultdict(int)
    per_class_snr = defaultdict(lambda: defaultdict(lambda: [0, 0]))

    for pred_text, gt in zip(predictions, labels):
        gt_class = gt["class"]
        gt_snr = int(gt["snr"])
        pred_class = parse_prediction(pred_text)

        total += 1
        per_class_total[gt_class] += 1
        per_snr_total[gt_snr] += 1
        per_class_snr[gt_class][gt_snr][1] += 1

        if pred_class == gt_class:
            correct += 1
            per_class_correct[gt_class] += 1
            per_snr_correct[gt_snr] += 1
            per_class_snr[gt_class][gt_snr][0] += 1

    accuracy = correct / total if total > 0 else 0

    # High SNR accuracy
    high_snr_correct = sum(per_snr_correct[s] for s in per_snr_correct if s >= 0)
    high_snr_total = sum(per_snr_total[s] for s in per_snr_total if s >= 0)
    high_snr_acc = high_snr_correct / high_snr_total if high_snr_total > 0 else 0

    # Per-class accuracy
    per_class_acc = {}
    for cls in sorted(per_class_total.keys()):
        per_class_acc[cls] = {
            "accuracy": round(per_class_correct[cls] / per_class_total[cls], 4),
            "total": per_class_total[cls],
            "correct": per_class_correct[cls],
        }

    # Per-SNR accuracy
    per_snr_acc = {}
    for snr in sorted(per_snr_total.keys()):
        per_snr_acc[snr] = round(per_snr_correct[snr] / per_snr_total[snr], 4)

    # Valid prediction rate
    valid = sum(1 for p in predictions if parse_prediction(p) is not None)

    return {
        "overall_accuracy": round(accuracy, 4),
        "high_snr_accuracy": round(high_snr_acc, 4),
        "valid_predictions": valid,
        "total_predictions": total,
        "valid_rate": round(valid / total, 4) if total > 0 else 0,
        "per_class_accuracy": per_class_acc,
        "per_snr_accuracy": per_snr_acc,
    }


def print_confusion_matrix(predictions, labels):
    """Print confusion matrix."""
    idx_map = {c: i for i, c in enumerate(CLASSES_11)}
    n = len(CLASSES_11)
    cm = np.zeros((n, n), dtype=int)

    for pred_text, gt in zip(predictions, labels):
        gt_class = gt["class"]
        pred_class = parse_prediction(pred_text)
        gt_idx = idx_map.get(gt_class, -1)
        pred_idx = idx_map.get(pred_class, -1) if pred_class else -1
        if gt_idx >= 0 and pred_idx >= 0:
            cm[gt_idx][pred_idx] += 1

    # Print header
    print(f"\n{'':>10}", end="")
    for c in CLASSES_11:
        print(f"{c[:6]:>7}", end="")
    print()

    for i, c in enumerate(CLASSES_11):
        print(f"{c:>10}", end="")
        for j in range(n):
            print(f"{cm[i][j]:>7}", end="")
        print()


def main():
    args = parse_args()

    # Load predictions
    predictions_raw = []
    with open(args.predictions) as f:
        for line in f:
            if line.strip():
                entry = json.loads(line)
                predictions_raw.append(entry.get("response", entry.get("prediction", "")))

    # Load labels
    labels = load_labels(args.labels)

    n = min(len(predictions_raw), len(labels))
    predictions_raw = predictions_raw[:n]
    labels = labels[:n]

    print(f"=== Few-Shot AMC Evaluation ===")
    print(f"  Predictions: {len(predictions_raw)}")
    print(f"  Labels: {len(labels)}")

    results = compute_accuracy(predictions_raw, labels)

    print(f"\n--- Overall ---")
    print(f"  Accuracy: {results['overall_accuracy']:.4f} ({results['overall_accuracy']*100:.2f}%)")
    print(f"  High-SNR (>=0 dB): {results['high_snr_accuracy']:.4f} ({results['high_snr_accuracy']*100:.2f}%)")
    print(f"  Valid predictions: {results['valid_predictions']}/{results['total_predictions']} ({results['valid_rate']:.2%})")

    print(f"\n--- Per-Class Accuracy ---")
    for cls, info in sorted(results['per_class_accuracy'].items()):
        print(f"  {cls:>10}: {info['accuracy']:.4f} ({info['correct']}/{info['total']})")

    print(f"\n--- Per-SNR Accuracy ---")
    for snr, acc in sorted(results['per_snr_accuracy'].items()):
        bar = "█" * int(acc * 40)
        print(f"  SNR {snr:>3} dB: {acc:.4f} {bar}")

    print(f"\n--- Confusion Matrix ---")
    print_confusion_matrix(predictions_raw, labels)

    # Save results
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()

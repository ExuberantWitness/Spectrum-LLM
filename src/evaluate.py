"""
Evaluation script for Spectrum MVP.

Metrics:
1. Signal detection mAP@IoU0.5
2. Modulation family classification accuracy (6-family)
3. Fine-grained modulation accuracy (53-class)
4. JSON output validity rate
5. Chain-of-thought quality metrics
"""

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Spectrum MVP model")
    parser.add_argument("--predictions", type=str, required=True,
                        help="Path to predictions JSONL file")
    parser.add_argument("--ground_truth", type=str, required=True,
                        help="Path to ground truth labels directory")
    parser.add_argument("--output", type=str, default="./eval_results.json",
                        help="Output results JSON path")
    parser.add_argument("--iou_threshold", type=float, default=0.5,
                        help="IoU threshold for detection mAP")
    return parser.parse_args()


def compute_iou(box1, box2):
    """Compute IoU between two normalized bounding boxes.
    Boxes are in [x_min, y_min, x_max, y_max] format (normalized 0-1).
    """
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection

    if union <= 0:
        return 0.0
    return intersection / union


def yolo_to_xyxy(yolo_bbox):
    """Convert YOLO format (cx, cy, w, h) to (x_min, y_min, x_max, y_max)."""
    cx, cy, w, h = yolo_bbox
    return [cx - w/2, cy - h/2, cx + w/2, cy + h/2]


def parse_json_from_response(response_text):
    """Extract JSON from model response that may contain <answer> tags."""
    # Try to find JSON in <answer> tags
    match = re.search(r'<answer>\s*(.*?)\s*</answer>', response_text, re.DOTALL)
    if match:
        json_str = match.group(1)
    else:
        # Try to find JSON directly
        match = re.search(r'\{[\s\S]*"signals"[\s\S]*\}', response_text)
        if match:
            json_str = match.group(0)
        else:
            return None

    try:
        return json.loads(json_str)
    except json.JSONDecodeError:
        return None


def compute_detection_metrics(predictions, ground_truths, iou_threshold=0.5):
    """Compute mAP@IoU for signal detection."""
    all_precisions = []
    all_recalls = []
    aps = []

    for pred, gt in zip(predictions, ground_truths):
        pred_signals = pred.get("signals", []) if pred else []
        gt_signals = gt.get("signals", [])

        if not gt_signals:
            if pred_signals:
                # False positives only
                all_precisions.append(0.0)
                all_recalls.append(0.0)
            continue

        if not pred_signals:
            all_precisions.append(0.0)
            all_recalls.append(0.0)
            aps.append(0.0)
            continue

        # Convert GT bounding boxes
        gt_boxes = []
        for sig in gt_signals:
            freq = sig.get("freq_norm", [0, 1])
            time_val = sig.get("time_norm", [0, 1])
            gt_boxes.append([freq[0], time_val[0], freq[1], time_val[1]])

        # Convert prediction bounding boxes
        pred_boxes = []
        for sig in pred_signals:
            freq = sig.get("freq_norm", [0, 1])
            time_val = sig.get("time_norm", [0, 1])
            pred_boxes.append([freq[0], time_val[0], freq[1], time_val[1]])

        # Match predictions to GT by IoU
        matched_gt = set()
        true_positives = 0

        for pb in pred_boxes:
            best_iou = 0
            best_gt_idx = -1
            for gi, gb in enumerate(gt_boxes):
                if gi in matched_gt:
                    continue
                iou = compute_iou(pb, gb)
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = gi

            if best_iou >= iou_threshold and best_gt_idx >= 0:
                true_positives += 1
                matched_gt.add(best_gt_idx)

        precision = true_positives / len(pred_boxes) if pred_boxes else 0
        recall = true_positives / len(gt_boxes) if gt_boxes else 0

        all_precisions.append(precision)
        all_recalls.append(recall)
        aps.append(precision)  # Simplified AP

    mean_ap = np.mean(aps) if aps else 0.0
    mean_precision = np.mean(all_precisions) if all_precisions else 0.0
    mean_recall = np.mean(all_recalls) if all_recalls else 0.0

    return {
        "mAP@IoU0.5": round(mean_ap, 4),
        "mean_precision": round(mean_precision, 4),
        "mean_recall": round(mean_recall, 4),
        "num_samples": len(aps),
    }


def compute_classification_metrics(predictions, ground_truths, level="family"):
    """Compute modulation classification accuracy.

    Args:
        level: "family" for 6-family, "fine" for 53-class
    """
    correct = 0
    total = 0
    per_class_correct = defaultdict(int)
    per_class_total = defaultdict(int)

    for pred, gt in zip(predictions, ground_truths):
        pred_signals = pred.get("signals", []) if pred else []
        gt_signals = gt.get("signals", [])

        # Match predictions to GT by IoU (only count matched)
        gt_boxes = []
        for sig in gt_signals:
            freq = sig.get("freq_norm", [0, 1])
            time_val = sig.get("time_norm", [0, 1])
            gt_boxes.append([freq[0], time_val[0], freq[1], time_val[1]])

        pred_boxes = []
        pred_labels = []
        for sig in pred_signals:
            freq = sig.get("freq_norm", [0, 1])
            time_val = sig.get("time_norm", [0, 1])
            pred_boxes.append([freq[0], time_val[0], freq[1], time_val[1]])
            if level == "family":
                pred_labels.append(sig.get("modulation_family", "UNKNOWN"))
            else:
                pred_labels.append(sig.get("modulation", "unknown"))

        matched_gt = set()
        for pi, pb in enumerate(pred_boxes):
            best_iou = 0
            best_gt_idx = -1
            for gi, gb in enumerate(gt_boxes):
                if gi in matched_gt:
                    continue
                iou = compute_iou(pb, gb)
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = gi

            if best_iou >= 0.5 and best_gt_idx >= 0:
                matched_gt.add(best_gt_idx)
                gt_sig = gt_signals[best_gt_idx]
                if level == "family":
                    gt_label = gt_sig.get("family_6", "UNKNOWN")
                else:
                    gt_label = gt_sig.get("class_name", "unknown")

                pred_label = pred_labels[pi]

                total += 1
                per_class_total[gt_label] += 1
                if pred_label == gt_label:
                    correct += 1
                    per_class_correct[gt_label] += 1

    accuracy = correct / total if total > 0 else 0.0

    per_class_acc = {}
    for cls in sorted(per_class_total.keys()):
        per_class_acc[cls] = {
            "accuracy": round(per_class_correct[cls] / per_class_total[cls], 4)
            if per_class_total[cls] > 0 else 0.0,
            "total": per_class_total[cls],
        }

    return {
        f"accuracy_{level}": round(accuracy, 4),
        f"correct_{level}": correct,
        f"total_matched_{level}": total,
        f"per_class_{level}": per_class_acc,
    }


def compute_json_validity(predictions_raw):
    """Compute JSON output validity rate."""
    valid = 0
    total = len(predictions_raw)
    error_types = defaultdict(int)

    for pred_text in predictions_raw:
        parsed = parse_json_from_response(pred_text)
        if parsed is None:
            error_types["parse_error"] += 1
            continue

        # Check required fields
        if "signals" not in parsed:
            error_types["missing_signals"] += 1
            continue

        signals = parsed["signals"]
        if not isinstance(signals, list):
            error_types["signals_not_list"] += 1
            continue

        # Check each signal has required fields
        all_valid = True
        for sig in signals:
            required = ["freq_norm", "time_norm", "modulation_family", "modulation"]
            for field in required:
                if field not in sig:
                    error_types[f"missing_{field}"] += 1
                    all_valid = False
                    break
            if not all_valid:
                break

        if all_valid:
            valid += 1

    return {
        "json_validity_rate": round(valid / total, 4) if total > 0 else 0.0,
        "valid": valid,
        "total": total,
        "error_types": dict(error_types),
    }


def compute_cot_metrics(predictions_raw):
    """Compute chain-of-thought quality metrics."""
    has_thinking = 0
    has_answer = 0
    avg_thinking_length = 0
    total = len(predictions_raw)

    thinking_lengths = []

    for pred_text in predictions_raw:
        # Check for thinking section
        thinking_match = re.search(r'<thinking>(.*?)</thinking>', pred_text, re.DOTALL)
        if thinking_match:
            has_thinking += 1
            thinking_lengths.append(len(thinking_match.group(1).strip().split()))

        # Check for answer section
        if '<answer>' in pred_text and '</answer>' in pred_text:
            has_answer += 1

    return {
        "thinking_present_rate": round(has_thinking / total, 4) if total > 0 else 0.0,
        "answer_present_rate": round(has_answer / total, 4) if total > 0 else 0.0,
        "avg_thinking_tokens": round(np.mean(thinking_lengths), 1) if thinking_lengths else 0,
        "samples_with_thinking": has_thinking,
    }


def main():
    args = parse_args()

    print(f"=== Evaluating predictions ===")
    print(f"  Predictions: {args.predictions}")
    print(f"  Ground truth: {args.ground_truth}")

    # Load predictions
    predictions_raw = []
    predictions_parsed = []
    with open(args.predictions) as f:
        for line in f:
            if not line.strip():
                continue
            entry = json.loads(line)
            raw_text = entry.get("response", entry.get("prediction", ""))
            predictions_raw.append(raw_text)
            parsed = parse_json_from_response(raw_text)
            predictions_parsed.append(parsed)

    # Load ground truths
    gt_dir = Path(args.ground_truth)
    ground_truths = []
    # Try loading from JSONL first
    gt_jsonl = gt_dir if gt_dir.suffix == ".jsonl" else None
    if gt_jsonl and gt_jsonl.exists():
        with open(gt_jsonl) as f:
            for line in f:
                if line.strip():
                    ground_truths.append(json.loads(line))
    else:
        # Load from individual label files
        label_dir = gt_dir / "labels" if gt_dir.is_dir() else gt_dir
        if label_dir.is_dir():
            for lbl_file in sorted(label_dir.glob("*.json")):
                with open(lbl_file) as f:
                    ground_truths.append(json.load(f))

    print(f"  Loaded {len(predictions_raw)} predictions, {len(ground_truths)} ground truths")

    if len(predictions_raw) != len(ground_truths):
        n = min(len(predictions_raw), len(ground_truths))
        predictions_raw = predictions_raw[:n]
        predictions_parsed = predictions_parsed[:n]
        ground_truths = ground_truths[:n]
        print(f"  Truncated to {n} samples for evaluation")

    # Compute all metrics
    results = {}

    # 1. Detection mAP
    print("\n--- Detection mAP ---")
    detection = compute_detection_metrics(
        predictions_parsed, ground_truths, args.iou_threshold
    )
    results["detection"] = detection
    print(f"  mAP@IoU0.5: {detection['mAP@IoU0.5']}")
    print(f"  Precision: {detection['mean_precision']}")
    print(f"  Recall: {detection['mean_recall']}")

    # 2. Classification (6-family)
    print("\n--- Family Classification (6-class) ---")
    family_cls = compute_classification_metrics(
        predictions_parsed, ground_truths, level="family"
    )
    results["family_classification"] = family_cls
    print(f"  Accuracy: {family_cls['accuracy_family']}")
    for cls, acc in family_cls.get("per_class_family", {}).items():
        print(f"    {cls}: {acc['accuracy']} ({acc['total']} samples)")

    # 3. Classification (fine-grained)
    print("\n--- Fine-grained Classification ---")
    fine_cls = compute_classification_metrics(
        predictions_parsed, ground_truths, level="fine"
    )
    results["fine_classification"] = fine_cls
    print(f"  Accuracy: {fine_cls['accuracy_fine']}")

    # 4. JSON validity
    print("\n--- JSON Validity ---")
    json_val = compute_json_validity(predictions_raw)
    results["json_validity"] = json_val
    print(f"  Validity rate: {json_val['json_validity_rate']}")
    if json_val["error_types"]:
        print(f"  Errors: {json_val['error_types']}")

    # 5. CoT metrics
    print("\n--- Chain-of-Thought Quality ---")
    cot = compute_cot_metrics(predictions_raw)
    results["cot_quality"] = cot
    print(f"  Thinking present: {cot['thinking_present_rate']}")
    print(f"  Answer present: {cot['answer_present_rate']}")
    print(f"  Avg thinking tokens: {cot['avg_thinking_tokens']}")

    # Summary
    results["summary"] = {
        "mAP@IoU0.5": detection["mAP@IoU0.5"],
        "family_accuracy": family_cls["accuracy_family"],
        "fine_accuracy": fine_cls["accuracy_fine"],
        "json_validity": json_val["json_validity_rate"],
        "thinking_present": cot["thinking_present_rate"],
    }

    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\n=== Results saved to {output_path} ===")

    # Print pass/fail against MVP criteria
    print("\n=== MVP Criteria Check ===")
    criteria = [
        ("mAP@IoU0.5 >= 0.6", detection["mAP@IoU0.5"] >= 0.6, detection["mAP@IoU0.5"]),
        ("Family acc >= 85%", family_cls["accuracy_family"] >= 0.85,
         family_cls["accuracy_family"]),
        ("JSON validity >= 95%", json_val["json_validity_rate"] >= 0.95,
         json_val["json_validity_rate"]),
    ]
    all_pass = True
    for name, passed, value in criteria:
        status = "PASS" if passed else "FAIL"
        if not passed:
            all_pass = False
        print(f"  [{status}] {name}: {value}")

    if all_pass:
        print("\n  All MVP criteria PASSED!")
    else:
        print("\n  Some criteria not met yet.")


if __name__ == "__main__":
    main()

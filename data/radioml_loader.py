"""
RadioML 2016.10A Data Pipeline for Few-Shot AMC Comparison.

Converts IQ signals to spectrograms and builds SFT training data
for Spectrum-LLM few-shot experiments.

RadioML 2016.10A: 11 classes, 20 SNR levels (-20 to +18 dB),
1000 samples per (class, SNR) pair, IQ shape: (2, 128).
"""

import argparse
import json
import os
import pickle
import random
from pathlib import Path

import numpy as np
from PIL import Image

CLASSES_11 = ['8PSK', 'AM-DSB', 'AM-SSB', 'BPSK', 'CPFSK',
              'GFSK', 'PAM4', 'QAM16', 'QAM64', 'QPSK', 'WBFM']

# Map RadioML classes to 6-family grouping (for family-level evaluation)
CLASS_TO_FAMILY = {
    '8PSK': 'PSK', 'BPSK': 'PSK', 'QPSK': 'PSK',
    'QAM16': 'QAM', 'QAM64': 'QAM',
    'CPFSK': 'FSK', 'GFSK': 'FSK',
    'PAM4': 'ASK_OOK',
    'AM-DSB': 'AM_FM', 'AM-SSB': 'AM_FM', 'WBFM': 'AM_FM',
}


def load_radioml(pkl_path):
    """Load RadioML 2016.10A pickle file."""
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f, encoding='latin1')
    return data


def iq_to_spectrogram(iq, nfft=128, img_size=224):
    """Convert IQ (2, 128) to spectrogram image.

    Args:
        iq: numpy array shape (2, 128) — [I, Q]
        nfft: FFT size
        img_size: output image size (square)

    Returns:
        numpy array (img_size, img_size, 3) uint8 RGB
    """
    i_ch = iq[0]
    q_ch = iq[1]
    complex_sig = i_ch + 1j * q_ch

    # Compute STFT spectrogram
    spec = np.abs(np.fft.fftshift(np.fft.fft(complex_sig, n=nfft)))

    # Normalize to [0, 255]
    vmin, vmax = spec.min(), spec.max()
    if vmax - vmin < 1e-8:
        spec_norm = np.zeros_like(spec)
    else:
        spec_norm = (spec - vmin) / (vmax - vmin)

    # Apply viridis-like colormap (grayscale → RGB via matplotlib if available)
    try:
        import matplotlib.cm as cm
        rgba = cm.viridis(spec_norm)
        rgb = (rgba[:, :3] * 255).astype(np.uint8)
        rgb_2d = np.expand_dims(rgb, axis=0)  # (1, nfft, 3)
    except ImportError:
        gray = (spec_norm * 255).astype(np.uint8)
        rgb_2d = np.stack([gray] * 3, axis=-1)
        rgb_2d = np.expand_dims(rgb_2d, axis=0)

    # Resize to target image size
    img = Image.fromarray(rgb_2d)
    img = img.resize((img_size, img_size), Image.BILINEAR)
    return np.array(img)


def build_fewshot_splits(data, shots_per_class, seed=42, test_ratio=0.2):
    """Build few-shot train/test splits.

    Args:
        data: RadioML dict keyed by (mod, snr)
        shots_per_class: number of training samples per class (across all SNRs)
        seed: random seed
        test_ratio: fraction of remaining data for test

    Returns:
        train_samples, test_samples: lists of (iq, label, snr, class_name)
    """
    random.seed(seed)
    np.random.seed(seed)

    all_samples = {}
    for (mod, snr), iq_array in data.items():
        if mod not in all_samples:
            all_samples[mod] = []
        for i in range(iq_array.shape[0]):
            all_samples[mod].append((iq_array[i], mod, snr))

    train_samples = []
    remaining = {}

    for cls in CLASSES_11:
        samples = all_samples.get(cls, [])
        random.shuffle(samples)

        # Take shots_per_class for training
        n_train = min(shots_per_class, len(samples))
        train_samples.extend(samples[:n_train])
        remaining[cls] = samples[n_train:]

    # Build test set from remaining (stratified by class, equal size per class)
    test_samples = []
    test_per_class = min(200, min(len(v) for v in remaining.values()))
    for cls in CLASSES_11:
        random.shuffle(remaining[cls])
        test_samples.extend(remaining[cls][:test_per_class])

    return train_samples, test_samples


def save_spectrogram_dataset(samples, output_dir, split_name, img_size=224):
    """Save IQ samples as spectrogram images + labels."""
    img_dir = Path(output_dir) / split_name / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    labels = []
    for idx, (iq, cls, snr) in enumerate(samples):
        spec = iq_to_spectrogram(iq, img_size=img_size)
        img_path = img_dir / f"{idx:06d}.png"
        Image.fromarray(spec).save(img_path)
        labels.append({
            "image": str(img_path),
            "class": cls,
            "family": CLASS_TO_FAMILY.get(cls, "UNKNOWN"),
            "snr": int(snr),
        })

    # Save labels
    lbl_path = Path(output_dir) / split_name / "labels.json"
    with open(lbl_path, 'w') as f:
        json.dump(labels, f, indent=2)

    # Also save as CSV for easy analysis
    import csv
    csv_path = Path(output_dir) / split_name / "labels.csv"
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=["image", "class", "family", "snr"])
        writer.writeheader()
        writer.writerows(labels)

    return len(labels)


def build_amc_sft_data(samples, output_dir, split_name, img_size=224):
    """Build SFT JSONL for AMC classification task."""
    img_dir = Path(output_dir) / split_name / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    out_path = Path(output_dir) / split_name / "sft.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    system_prompt = """你是一个射频信号调制识别专家。你的任务是分析时频图（spectrogram），判断信号的调制类型。

输出格式要求：
- 先给出分析推理过程（<thinking>标签内）
- 然后给出分类结果（<answer>标签内）
- JSON包含：class（调制类型）和confidence（置信度）"""

    with open(out_path, 'w') as f:
        for idx, (iq, cls, snr) in enumerate(samples):
            spec = iq_to_spectrogram(iq, img_size=img_size)
            img_path = img_dir / f"{idx:06d}.png"
            Image.fromarray(spec).save(img_path)

            # Build thinking
            family = CLASS_TO_FAMILY.get(cls, "UNKNOWN")
            thinking = f"观察该时频图，分析信号的调制特征。该信号属于{family}族。"

            # Build answer
            answer = json.dumps({
                "class": cls,
                "family": family,
                "confidence": 0.95,
            }, ensure_ascii=False)

            response = f"<thinking>\n{thinking}\n</thinking>\n<answer>\n{answer}\n</answer>"

            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": [
                    {"type": "image", "image": str(img_path)},
                    {"type": "text", "text": "请分析这幅时频图，判断信号的调制类型。"},
                ]},
                {"role": "assistant", "content": response},
            ]

            f.write(json.dumps({"messages": messages, "images": [str(img_path)]},
                              ensure_ascii=False) + '\n')

    return len(samples)


def main():
    parser = argparse.ArgumentParser(description="RadioML few-shot data pipeline")
    parser.add_argument("--pkl_path", type=str,
                        default="./data/radioml2016/RML2016.10a_dict.pkl")
    parser.add_argument("--output_dir", type=str, default="./data/fewshot_amc")
    parser.add_argument("--shots", type=int, nargs="+",
                        default=[1, 5, 10, 50, 100, 500, -1],
                        help="Shots per class (-1 = full data)")
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print(f"=== Loading RadioML 2016.10A ===")
    data = load_radioml(args.pkl_path)
    print(f"  {len(data)} (class, SNR) groups")

    for shots in args.shots:
        shot_name = "full" if shots == -1 else f"{shots}shot"
        print(f"\n=== Building {shot_name} split ===")

        if shots == -1:
            # Full data: use all training samples
            # Take 80% for train, 20% for test (per class per SNR)
            all_samples = []
            for (mod, snr), iq_array in data.items():
                for i in range(iq_array.shape[0]):
                    all_samples.append((iq_array[i], mod, snr))

            random.seed(args.seed)
            np.random.seed(args.seed)
            random.shuffle(all_samples)

            # Per-class split
            by_class = {c: [] for c in CLASSES_11}
            for s in all_samples:
                by_class[s[1]].append(s)

            train_samples = []
            test_samples = []
            for cls in CLASSES_11:
                n = len(by_class[cls])
                n_train = int(n * 0.8)
                train_samples.extend(by_class[cls][:n_train])
                test_samples.extend(by_class[cls][n_train:])
        else:
            train_samples, test_samples = build_fewshot_splits(
                data, shots, seed=args.seed)

        out_dir = f"{args.output_dir}/{shot_name}"
        print(f"  Train: {len(train_samples)}, Test: {len(test_samples)}")

        # Save spectrograms + labels
        n_train = save_spectrogram_dataset(train_samples, out_dir, "train", args.img_size)
        n_test = save_spectrogram_dataset(test_samples, out_dir, "test", args.img_size)

        # Build SFT data for training
        n_sft = build_amc_sft_data(train_samples, out_dir, "train", args.img_size)

        print(f"  Saved: {n_train} train, {n_test} test, {n_sft} SFT samples")

    print(f"\n=== Done ===")


if __name__ == "__main__":
    main()

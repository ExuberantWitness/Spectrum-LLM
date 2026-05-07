"""
TorchSig Wideband Spectrogram Data Generator for Spectrum MVP.

Generates multi-signal spectrograms with ground truth annotations.
Verified compatible with TorchSig v2.1.1 API:
  - TorchSigIterableDataset(validate_init=False) + metadata override
  - Spectrogram transform applied at dataset level
  - Signal.component_signals for per-signal metadata extraction
  - Manual bbox computation from start/duration/center_freq/bandwidth
"""

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
from PIL import Image

from torchsig.datasets.datasets import TorchSigIterableDataset
from torchsig.transforms.transforms import Spectrogram
from torchsig.utils.defaults import TorchSigDefaults

try:
    import matplotlib.cm as cm
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

# 57 classes from TorchSig v2.1.1 (verified against CLASS_FAMILY_DICT)
MODULATION_FAMILIES = {
    "OOK": ["ook"],
    "ASK": ["4ask", "8ask", "16ask", "32ask", "64ask"],
    "PSK": ["bpsk", "qpsk", "8psk", "16psk", "32psk", "64psk"],
    "QAM": ["16qam", "32qam", "32qam_cross", "64qam", "128qam_cross",
            "256qam", "512qam_cross", "1024qam"],
    "FSK": ["2fsk", "2gfsk", "2msk", "2gmsk", "4fsk", "4gfsk", "4msk",
            "4gmsk", "8fsk", "8gfsk", "8msk", "8gmsk", "16fsk", "16gfsk",
            "16msk", "16gmsk"],
    "OFDM": ["ofdm-64", "ofdm-72", "ofdm-128", "ofdm-180", "ofdm-256",
             "ofdm-300", "ofdm-512", "ofdm-600", "ofdm-900", "ofdm-1024",
             "ofdm-1200", "ofdm-2048"],
    "FM": ["fm"],
    "AM": ["am-dsb-sc", "am-dsb", "am-lsb", "am-usb"],
    "CHIRP": ["lfm_data", "lfm_radar", "chirpss"],
    "TONE": ["tone"],
}

MODULATION_6FAMILIES = {
    "PSK": MODULATION_FAMILIES["PSK"],
    "QAM": MODULATION_FAMILIES["QAM"],
    "FSK": MODULATION_FAMILIES["FSK"],
    "OFDM": MODULATION_FAMILIES["OFDM"],
    "ASK_OOK": MODULATION_FAMILIES["ASK"] + MODULATION_FAMILIES["OOK"],
    "AM_FM_CHIRP": (MODULATION_FAMILIES["AM"] + MODULATION_FAMILIES["FM"]
                    + MODULATION_FAMILIES["CHIRP"] + MODULATION_FAMILIES["TONE"]),
}

CLASS_TO_FAMILY_6 = {}
for _fam, _cls in MODULATION_6FAMILIES.items():
    for _c in _cls:
        CLASS_TO_FAMILY_6[_c] = _fam

ALL_CLASSES = sorted(set(c for fam in MODULATION_FAMILIES.values() for c in fam))
CLASS_TO_IDX = {c: i for i, c in enumerate(ALL_CLASSES)}
FAMILY6_TO_IDX = {f: i for i, f in enumerate(MODULATION_6FAMILIES.keys())}


def spectrogram_to_rgb(spec):
    """Convert (H,W) float32 spectrogram to (H,W,3) uint8 RGB via colormap."""
    vmin, vmax = spec.min(), spec.max()
    norm = (spec - vmin) / (vmax - vmin + 1e-8)
    if HAS_MPL:
        rgba = cm.viridis(norm)
        return (rgba[:, :, :3] * 255).astype(np.uint8)
    gray = (norm * 255).astype(np.uint8)
    return np.stack([gray] * 3, axis=-1)


def compute_bbox(comp, sample_rate):
    """Compute normalized bbox from a Signal component's metadata."""
    start = float(comp.start)
    duration = float(comp.duration)
    cf = float(comp.center_freq)
    bw = float(comp.bandwidth)

    t0 = max(0.0, start)
    t1 = min(1.0, start + duration)
    half = sample_rate / 2.0
    f0 = max(0.0, (cf - bw / 2 + half) / sample_rate)
    f1 = min(1.0, (cf + bw / 2 + half) / sample_rate)

    cx = (t0 + t1) / 2
    cy = 1.0 - (f0 + f1) / 2
    return {
        "freq_norm": [round(f0, 6), round(f1, 6)],
        "time_norm": [round(t0, 6), round(t1, 6)],
        "bbox_yolo": {"cx": round(cx, 6), "cy": round(cy, 6),
                      "w": round(t1 - t0, 6), "h": round(f1 - f0, 6)},
    }


def generate_dataset(output_dir, num_samples, num_signals_min=1, num_signals_max=5,
                      snr_db_min=-5.0, snr_db_max=30.0, fft_size=512,
                      image_size=512, seed=42, split="train"):
    random.seed(seed)
    np.random.seed(seed)

    img_dir = Path(output_dir) / split / "images"
    lbl_dir = Path(output_dir) / split / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    meta = TorchSigDefaults().default_dataset_metadata.copy()
    meta["num_signals_min"] = num_signals_min
    meta["num_signals_max"] = num_signals_max
    meta["snr_db_min"] = snr_db_min
    meta["snr_db_max"] = snr_db_max
    meta["fft_size"] = fft_size
    meta["fft_stride"] = fft_size
    sample_rate = meta["sample_rate"]

    ds = TorchSigIterableDataset(
        signal_generators="all",
        transforms=[Spectrogram(fft_size=fft_size)],
        validate_init=False,
    )
    for k, v in meta.items():
        ds[k] = v

    ds_iter = iter(ds)
    generated = 0
    failed = 0

    while generated < num_samples:
        try:
            signal = next(ds_iter)
        except StopIteration:
            ds_iter = iter(ds)
            continue
        except Exception:
            failed += 1
            if failed > num_samples // 2:
                raise RuntimeError(f"Too many failures: {failed}")
            continue

        try:
            spec = signal.data
            if hasattr(spec, "numpy"):
                spec = spec.numpy()
            comps = signal.component_signals if hasattr(signal, "component_signals") else []
            if not comps:
                continue

            signals = []
            for comp in comps:
                cn = comp.class_name
                fam = CLASS_TO_FAMILY_6.get(cn, "UNKNOWN")
                bbox = compute_bbox(comp, sample_rate)
                signals.append({
                    "class_name": cn,
                    "class_index": CLASS_TO_IDX.get(cn, -1),
                    "family_6": fam,
                    "family_6_index": FAMILY6_TO_IDX.get(fam, -1),
                    **bbox,
                })

            rgb = spectrogram_to_rgb(spec)
            if rgb.shape[0] != image_size or rgb.shape[1] != image_size:
                rgb = np.array(Image.fromarray(rgb).resize(
                    (image_size, image_size), Image.BILINEAR))

            img_path = img_dir / f"{generated:06d}.png"
            Image.fromarray(rgb).save(img_path)

            ann = {"image": str(img_path), "num_signals": len(signals), "signals": signals}
            with open(lbl_dir / f"{generated:06d}.json", "w") as f:
                json.dump(ann, f, indent=2, ensure_ascii=False)

            generated += 1
            if generated % 500 == 0:
                print(f"  [{split}] {generated}/{num_samples}")
        except Exception:
            failed += 1
            if failed > num_samples // 2:
                raise RuntimeError(f"Too many processing failures: {failed}")

    meta_out = {
        "split": split, "num_samples": num_samples,
        "num_signals_range": [num_signals_min, num_signals_max],
        "snr_range_db": [snr_db_min, snr_db_max],
        "class_to_idx": CLASS_TO_IDX,
        "family6_to_idx": FAMILY6_TO_IDX,
        "class_to_family6": CLASS_TO_FAMILY_6,
    }
    with open(Path(output_dir) / split / "dataset_meta.json", "w") as f:
        json.dump(meta_out, f, indent=2, ensure_ascii=False)

    print(f"  [{split}] Done: {generated} samples, {failed} failures")
    return generated


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output_dir", default="./data/raw")
    ap.add_argument("--train_samples", type=int, default=3000)
    ap.add_argument("--val_samples", type=int, default=300)
    ap.add_argument("--test_samples", type=int, default=100)
    ap.add_argument("--num_signals_min", type=int, default=1)
    ap.add_argument("--num_signals_max", type=int, default=5)
    ap.add_argument("--snr_min", type=float, default=-5.0)
    ap.add_argument("--snr_max", type=float, default=30.0)
    ap.add_argument("--fft_size", type=int, default=512)
    ap.add_argument("--image_size", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    print(f"=== Generating dataset → {args.output_dir} ===")
    for split, ns, sd in [("train", args.train_samples, 0),
                           ("val", args.val_samples, 1000),
                           ("test", args.test_samples, 2000)]:
        generate_dataset(args.output_dir, ns,
                         args.num_signals_min, args.num_signals_max,
                         args.snr_min, args.snr_max,
                         args.fft_size, args.image_size,
                         args.seed + sd, split)
    print("=== All splits generated ===")


if __name__ == "__main__":
    main()

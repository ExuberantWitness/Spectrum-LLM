# Research Pipeline Report

**Direction**: VLM + Chain-of-Thought SFT for Spectrum Situational Awareness MVP
**Date**: 2026-05-07 → 2026-05-28 (3-week plan)
**Pipeline**: adapted (skip idea discovery → implement → experiment → evaluate)

## Journey Summary

- **Ideas**: 1 pre-defined (user specified exact approach), literature check confirms novelty gap
- **Implementation**: Full codebase built — data generation, CoT template engine, LoRA training, evaluation pipeline, Gradio demo
- **Literature gap confirmed**: No existing work combines VLM + CoT-SFT + TorchSig/Sig53 + spectrum situational awareness. Closest: RF-GPT (Qwen2.5-VL, no CoT), Seeing Radio (zero-shot, no fine-tuning), CHOOSE (CoT for symbol detection, not VLM)

## Chosen Approach

**Hypothesis**: Qwen2.5-VL-3B, fine-tuned with LoRA on multi-signal spectrograms using chain-of-thought supervised data, can perform signal detection + modulation recognition + reasoning generation on time-frequency images, validating the VLM+CoT paradigm for spectrum situational awareness.

**Core claim**: VLM + CoT-SFT is a viable paradigm for signal-level spectrum situational awareness tasks, establishing foundation for behavior-level, system-level, and global-level extensions.

## Method

### Data Pipeline
1. **Source**: TorchSig v2.1.1 (57 modulation classes, 10 families)
2. **Generation**: Wideband spectrograms with 3-8 signals per image, SNR -5 to 20 dB
3. **Format**: 512×512 grayscale PNG + per-image GT JSON with YOLO-format bounding boxes
4. **Scale**: 10K train + 1K val + 500 test
5. **Family grouping**: 6-family (PSK, QAM, FSK, OFDM, ASK_OOK, AM_FM_CHIRP)

### CoT Template Engine
- Per-family 7 description variants × 6 families = 42 base templates
- 5 observation lead-in variants
- Domain knowledge factoids injected with 40% probability
- Scene summary templates based on signal overlap analysis
- Target CoT length: 200-400 tokens

### Model & Training
- **Base**: Qwen2.5-VL-3B-Instruct
- **Method**: LoRA (rank=32, alpha=64, target=all linear)
- **Precision**: BF16 on RTX PRO 6000 Blackwell (96GB × 2)
- **Batch**: per_device=8, grad_accum=2, effective=16
- **LR**: 1e-4, warmup 5%, 3 epochs
- **No gradient checkpointing** (96GB sufficient)
- **Flash Attention 2**

### Experiment Matrix
| Exp | Description | CoT | LoRA rank |
|-----|-------------|-----|-----------|
| exp0 | Unfinetuned baseline | No | — |
| exp1 | SFT without CoT | No | 32 |
| exp2 | SFT with CoT (MAIN) | Yes | 32 |
| exp3 | SFT with CoT, rank=64 | Yes | 64 |
| exp4 | SFT with CoT, rank=16 | Yes | 16 |

### Evaluation Metrics
1. Signal detection mAP@IoU0.5 (target ≥ 0.6)
2. Modulation family accuracy, 6-class (target ≥ 85%)
3. Fine-grained modulation accuracy, 53-class (reference)
4. JSON output validity rate (target ≥ 95%)
5. CoT quality: presence rate, token length, human evaluation (3 raters × 30 samples, target ≥ 3.5/5)

## Novelty Justification

The approach is novel because:
1. **First to apply CoT-SFT to VLM for RF spectrogram analysis** — RF-GPT uses Qwen2.5-VL but without structured reasoning supervision
2. **First to frame spectrum situational awareness as a VLM task** — prior work treats it as classification; we treat detection + classification + reasoning jointly
3. **Domain knowledge embedding via CoT templates** — spectrogram interpretation rules are encoded in training data rather than post-hoc prompting
4. **Structured output format** — forces the model to produce machine-parseable results with human-readable explanations

## Related Work Comparison

| Work | VLM | CoT | Fine-tune | Task | Dataset |
|------|-----|-----|-----------|------|---------|
| RF-GPT (2025) | Qwen2.5-VL | No | LoRA | Classification | Custom RF |
| Seeing Radio (2026) | GPT-4V | No | Zero-shot | Classification | Synthetic |
| CHOOSE (2025) | Small Transformer | Yes | Prompt | Symbol detection | Synthetic |
| **Ours** | **Qwen2.5-VL** | **Yes (SFT)** | **LoRA** | **Detection + Classification + Reasoning** | **TorchSig** |

## Key Files Implemented

```
spectrum-mvp/
├── scripts/
│   ├── setup_env.sh          — Environment setup (CUDA 12.8 + PyTorch)
│   └── run_experiments.sh    — Full experiment pipeline
├── configs/
│   ├── train.yaml            — Main training config
│   └── experiment_matrix.py  — Experiment definitions
├── data/
│   ├── generate_data.py      — TorchSig wideband spectrogram generator
│   ├── cot_templates.py      — CoT template pool (42 variants)
│   └── build_sft_data.py     — SFT data builder (JSONL)
├── src/
│   ├── train.py              — LoRA training script
│   ├── evaluate.py           — Evaluation (mAP, accuracy, JSON validity)
│   └── run_baseline.py       — Baseline inference script
└── demo/
    └── app.py                — Gradio demo with box drawing
```

## Limitations & Scope

**In scope (Phase 1 - MVP)**:
- Signal detection on multi-signal spectrograms
- Modulation family/classification
- CoT reasoning quality
- TorchSig synthetic data only

**Out of scope (Phase 2)**:
- Emitter behavior state machines
- Multi-emitter coordination analysis
- Multi-node data fusion
- Threat assessment
- Radar pulse streams
- Real-world SDR data transfer

## Timeline

| Week | Focus | Key Milestones |
|------|-------|---------------|
| 1 | Data + Templates | TorchSig generation, CoT template engine, quality gate |
| 2 | Training + Controls | Exp0-3 training, evaluation, bad case analysis, Exp2 v2 |
| 3 | Validation + Demo | Final eval, human CoT rating, Gradio demo, tech report |

## Computing Budget

- **Hardware**: 2× RTX PRO 6000 (96GB each)
- **Per experiment**: ~6-8 hours (10K samples × 3 epochs)
- **Total**: ~30-40 GPU-hours for full matrix (Exp0-4)
- **Daily capacity**: 2-3 full experiments per day

## Manual Figures Needed

None — all figures are auto-generated (spectrograms, detection overlays, metric tables).

## Next Steps

1. Run `scripts/setup_env.sh` to configure the environment
2. Run `scripts/run_experiments.sh` for the full pipeline
3. Review eval results, perform human CoT rating
4. Launch Gradio demo for stakeholder presentation

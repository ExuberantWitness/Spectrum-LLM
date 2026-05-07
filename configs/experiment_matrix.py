"""
Experiment configuration matrix for Spectrum MVP.

Maps experiment names to their configurations.
"""

EXPERIMENTS = {
    "exp0_baseline": {
        "description": "Unfinetuned Qwen2.5-VL-3B (zero-shot baseline)",
        "train": False,
        "use_cot": False,
        "lora_rank": None,
        "lora_alpha": None,
    },
    "exp1_no_cot": {
        "description": "SFT without chain-of-thought",
        "train": True,
        "use_cot": False,
        "data_dir": "./data/sft_no_cot",
        "lora_rank": 32,
        "lora_alpha": 64,
    },
    "exp2_cot": {
        "description": "SFT with chain-of-thought (MAIN)",
        "train": True,
        "use_cot": True,
        "data_dir": "./data/sft",
        "lora_rank": 32,
        "lora_alpha": 64,
    },
    "exp3_cot_rank64": {
        "description": "SFT with CoT, lora_rank=64 (ablation)",
        "train": True,
        "use_cot": True,
        "data_dir": "./data/sft",
        "lora_rank": 64,
        "lora_alpha": 128,
    },
    "exp4_cot_rank16": {
        "description": "SFT with CoT, lora_rank=16 (ablation)",
        "train": True,
        "use_cot": True,
        "data_dir": "./data/sft",
        "lora_rank": 16,
        "lora_alpha": 32,
    },
}

# MVP success criteria
MVP_CRITERIA = {
    "mAP@IoU0.5": {"threshold": 0.6, "description": "Signal detection mAP"},
    "family_accuracy": {"threshold": 0.85, "description": "6-family modulation classification"},
    "json_validity": {"threshold": 0.95, "description": "JSON output format validity"},
}

# Expected relative performance ranking (best to worst)
EXPECTED_RANKING = [
    "exp2_cot",           # Main: CoT + LoRA rank=32
    "exp3_cot_rank64",    # More params, might overfit
    "exp1_no_cot",        # SFT but no reasoning
    "exp0_baseline",      # Zero-shot
]

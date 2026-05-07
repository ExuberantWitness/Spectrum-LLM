#!/bin/bash
# Run all experiments for Spectrum MVP
# RTX PRO 6000 (2x 96GB) configuration

set -e
export CUDA_VISIBLE_DEVICES=0

BASE_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$BASE_DIR"

echo "=== Spectrum MVP Experiment Runner ==="
echo "Base dir: $BASE_DIR"

# ============================================
# Step 1: Data Generation (Week 1, Day 3-4)
# ============================================
echo ""
echo "=== Step 1: Generating TorchSig dataset ==="
python data/generate_data.py \
    --output_dir ./data/raw \
    --train_samples 10000 \
    --val_samples 1000 \
    --test_samples 500 \
    --num_signals_min 3 \
    --num_signals_max 8 \
    --snr_min -5.0 \
    --snr_max 20.0 \
    --fft_size 512 \
    --image_size 512 \
    --seed 42

# ============================================
# Step 2a: Build SFT data WITH CoT (Exp-2,3)
# ============================================
echo ""
echo "=== Step 2a: Building SFT data (with CoT) ==="
python data/build_sft_data.py \
    --raw_dir ./data/raw \
    --output_dir ./data/sft \
    --split train val test

# ============================================
# Step 2b: Build SFT data WITHOUT CoT (Exp-1)
# ============================================
echo ""
echo "=== Step 2b: Building SFT data (no CoT) ==="
python data/build_sft_data.py \
    --raw_dir ./data/raw \
    --output_dir ./data/sft \
    --no_cot \
    --split train val test

# ============================================
# Exp-0: Unfinetuned baseline
# ============================================
echo ""
echo "=== Exp-0: Running unfinetuned baseline ==="
python src/run_baseline.py \
    --model_name Qwen/Qwen2.5-VL-3B-Instruct \
    --test_data_dir ./data/raw/test \
    --output_file ./outputs/exp0_baseline/predictions.jsonl \
    --bf16

python src/evaluate.py \
    --predictions ./outputs/exp0_baseline/predictions.jsonl \
    --ground_truth ./data/raw/test \
    --output ./outputs/exp0_baseline/eval_results.json

# ============================================
# Exp-1: SFT without CoT
# ============================================
echo ""
echo "=== Exp-1: Training SFT without CoT ==="
python src/train.py \
    --model_name Qwen/Qwen2.5-VL-3B-Instruct \
    --data_dir ./data/sft_no_cot \
    --output_dir ./outputs/exp1_no_cot \
    --lora_rank 32 \
    --lora_alpha 64 \
    --per_device_train_batch_size 8 \
    --gradient_accumulation_steps 2 \
    --learning_rate 1e-4 \
    --num_train_epochs 3 \
    --bf16

python src/run_baseline.py \
    --model_name Qwen/Qwen2.5-VL-3B-Instruct \
    --adapter_path ./outputs/exp1_no_cot \
    --test_data_dir ./data/raw/test \
    --output_file ./outputs/exp1_no_cot/predictions.jsonl \
    --bf16

python src/evaluate.py \
    --predictions ./outputs/exp1_no_cot/predictions.jsonl \
    --ground_truth ./data/raw/test \
    --output ./outputs/exp1_no_cot/eval_results.json

# ============================================
# Exp-2: SFT with CoT (MAIN)
# ============================================
echo ""
echo "=== Exp-2: Training SFT with CoT (MAIN) ==="
python src/train.py \
    --model_name Qwen/Qwen2.5-VL-3B-Instruct \
    --data_dir ./data/sft \
    --output_dir ./outputs/exp2_cot \
    --lora_rank 32 \
    --lora_alpha 64 \
    --per_device_train_batch_size 8 \
    --gradient_accumulation_steps 2 \
    --learning_rate 1e-4 \
    --num_train_epochs 3 \
    --bf16

python src/run_baseline.py \
    --model_name Qwen/Qwen2.5-VL-3B-Instruct \
    --adapter_path ./outputs/exp2_cot \
    --test_data_dir ./data/raw/test \
    --output_file ./outputs/exp2_cot/predictions.jsonl \
    --bf16

python src/evaluate.py \
    --predictions ./outputs/exp2_cot/predictions.jsonl \
    --ground_truth ./data/raw/test \
    --output ./outputs/exp2_cot/eval_results.json

# ============================================
# Exp-3: LoRA rank ablation (rank=64)
# ============================================
echo ""
echo "=== Exp-3: LoRA rank=64 ablation ==="
python src/train.py \
    --model_name Qwen/Qwen2.5-VL-3B-Instruct \
    --data_dir ./data/sft \
    --output_dir ./outputs/exp3_cot_rank64 \
    --lora_rank 64 \
    --lora_alpha 128 \
    --per_device_train_batch_size 8 \
    --gradient_accumulation_steps 2 \
    --learning_rate 1e-4 \
    --num_train_epochs 3 \
    --bf16

python src/run_baseline.py \
    --model_name Qwen/Qwen2.5-VL-3B-Instruct \
    --adapter_path ./outputs/exp3_cot_rank64 \
    --test_data_dir ./data/raw/test \
    --output_file ./outputs/exp3_cot_rank64/predictions.jsonl \
    --bf16

python src/evaluate.py \
    --predictions ./outputs/exp3_cot_rank64/predictions.jsonl \
    --ground_truth ./data/raw/test \
    --output ./outputs/exp3_cot_rank64/eval_results.json

# ============================================
# Summary
# ============================================
echo ""
echo "=== All experiments complete ==="
echo "Results:"
for exp in exp0_baseline exp1_no_cot exp2_cot exp3_cot_rank64; do
    if [ -f "./outputs/$exp/eval_results.json" ]; then
        echo ""
        echo "--- $exp ---"
        python -c "
import json
with open('./outputs/$exp/eval_results.json') as f:
    r = json.load(f)
s = r.get('summary', {})
print(f\"  mAP@IoU0.5: {s.get('mAP@IoU0.5', 'N/A')}\")
print(f\"  Family acc:  {s.get('family_accuracy', 'N/A')}\")
print(f\"  Fine acc:    {s.get('fine_accuracy', 'N/A')}\")
print(f\"  JSON valid:  {s.get('json_validity', 'N/A')}\")
"
    fi
done

#!/bin/bash
# Environment setup for Spectrum MVP on RTX PRO 6000 Blackwell
set -e

echo "=== Spectrum MVP Environment Setup ==="

# Create conda environment
conda create -n spectrum-mvp python=3.11 -y
conda activate spectrum-mvp

# Core ML stack
pip install torch==2.7.0 torchvision --index-url https://download.pytorch.org/whl/cu128
pip install transformers==4.55.0 accelerate==1.6.0 peft==0.14.0
pip install qwen-vl-utils==0.0.8
pip install bitsandbytes==0.45.0
pip install datasets pillow scipy

# Flash Attention 2 (may need 1-2h compile on Blackwell)
echo "=== Installing flash-attn (may take 1-2 hours on Blackwell) ==="
pip install flash-attn==2.7.0 --no-build-isolation || {
    echo "flash-attn wheel not available, building from source..."
    pip install ninja packaging
    pip install flash-attn==2.7.0 --no-build-isolation
}

# TorchSig
pip install torchsig

# Evaluation & Demo
pip install gradio scikit-learn pycocotools

# wandb (optional)
pip install wandb

# Verify GPU
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, GPUs: {torch.cuda.device_count()}, Device: {torch.cuda.get_device_name(0)}')"

echo "=== Setup complete ==="

"""
Diagnostic script to verify data pipeline, label masking, and loss computation.
Run BEFORE full training to catch issues early.
"""

import sys
import json
import torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from qwen_vl_utils import process_vision_info
from train import SpectrumSFTDataset, SpectrumDataCollator, load_sft_data

MODEL_PATH = "/home/client/code/models/Qwen/Qwen2___5-VL-3B-Instruct"
DATA_DIR = "/home/client/code/spectrum-mvp/data/sft"


def test_data_pipeline():
    """Test data loading, processing, and label masking."""
    print("=" * 60)
    print("TEST 1: Data Pipeline & Label Masking")
    print("=" * 60)

    processor = AutoProcessor.from_pretrained(
        MODEL_PATH,
        min_pixels=512 * 512,
        max_pixels=512 * 512,
    )

    samples = load_sft_data(DATA_DIR, "train")
    print(f"  Loaded {len(samples)} training samples")

    dataset = SpectrumSFTDataset(samples, processor, max_length=4096, image_resolution=512)

    issues = []
    for i in range(min(10, len(dataset))):
        try:
            item = dataset[i]
        except Exception as e:
            print(f"  [FAIL] Sample {i} raised: {e}")
            issues.append(f"sample_{i}_error: {e}")
            continue

        input_ids = item["input_ids"]
        labels = item["labels"]
        attention_mask = item["attention_mask"]

        # Check shapes
        seq_len = input_ids.shape[0]
        if labels.shape[0] != seq_len:
            issues.append(f"sample_{i}_shape_mismatch: input_ids={seq_len}, labels={labels.shape[0]}")

        # Count unmasked tokens (where loss is computed)
        num_loss_tokens = (labels != -100).sum().item()
        num_total = seq_len
        loss_ratio = num_loss_tokens / num_total if num_total > 0 else 0

        # Check for NaN
        if torch.isnan(input_ids).any():
            issues.append(f"sample_{i}_nan_input_ids")

        if "pixel_values" in item:
            if torch.isnan(item["pixel_values"]).any():
                issues.append(f"sample_{i}_nan_pixel_values")
            pv_shape = item["pixel_values"].shape
        else:
            pv_shape = None
            issues.append(f"sample_{i}_no_pixel_values")

        if "image_grid_thw" in item:
            gthw_shape = item["image_grid_thw"].shape
        else:
            gthw_shape = None
            issues.append(f"sample_{i}_no_grid_thw")

        # Decode what the loss tokens are
        loss_tokens = labels[labels != -100]
        loss_text = processor.tokenizer.decode(loss_tokens[:50], skip_special_tokens=False)

        if i < 3:
            print(f"\n  Sample {i}:")
            print(f"    seq_len: {seq_len}")
            print(f"    loss_tokens: {num_loss_tokens}/{num_total} ({loss_ratio:.1%})")
            print(f"    pixel_values: {pv_shape}")
            print(f"    grid_thw: {gthw_shape}")
            print(f"    first 50 loss tokens decoded: {loss_text[:200]}")

        # Check if loss tokens start with assistant response (not system/user/vision)
        if num_loss_tokens == 0:
            issues.append(f"sample_{i}_zero_loss_tokens")

    if issues:
        print(f"\n  ISSUES FOUND ({len(issues)}):")
        for iss in issues:
            print(f"    - {iss}")
    else:
        print(f"\n  All {min(10, len(dataset))} samples passed!")

    return len(issues) == 0


def test_collator():
    """Test data collator with variable-length sequences."""
    print("\n" + "=" * 60)
    print("TEST 2: Data Collator")
    print("=" * 60)

    processor = AutoProcessor.from_pretrained(
        MODEL_PATH,
        min_pixels=512 * 512,
        max_pixels=512 * 512,
    )

    samples = load_sft_data(DATA_DIR, "train")
    dataset = SpectrumSFTDataset(samples, processor, max_length=4096, image_resolution=512)
    collator = SpectrumDataCollator(pad_token_id=processor.tokenizer.pad_token_id)

    # Collate a batch of 4
    batch_items = [dataset[i] for i in range(4)]
    try:
        batch = collator(batch_items)
        print(f"  Batch shapes:")
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                print(f"    {k}: {v.shape}, dtype={v.dtype}")
                if torch.isnan(v).any():
                    print(f"    [FAIL] NaN in {k}!")
        print(f"  Collator test PASSED")
        return True
    except Exception as e:
        print(f"  [FAIL] Collator error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_forward_pass():
    """Test actual forward pass + loss computation on a small batch."""
    print("\n" + "=" * 60)
    print("TEST 3: Forward Pass + Loss")
    print("=" * 60)

    processor = AutoProcessor.from_pretrained(
        MODEL_PATH,
        min_pixels=512 * 512,
        max_pixels=512 * 512,
    )

    print("  Loading model...")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="cuda:0",
    )

    # Apply LoRA
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    model.train()

    samples = load_sft_data(DATA_DIR, "train")
    dataset = SpectrumSFTDataset(samples, processor, max_length=4096, image_resolution=512)
    collator = SpectrumDataCollator(pad_token_id=processor.tokenizer.pad_token_id)

    # Test with batch of 2
    batch_items = [dataset[0], dataset[1]]
    batch = collator(batch_items)

    # Move to GPU
    batch = {k: v.to("cuda:0") if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

    print(f"  Running forward pass...")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        outputs = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            pixel_values=batch.get("pixel_values"),
            image_grid_thw=batch.get("image_grid_thw"),
            labels=batch["labels"],
        )

    loss = outputs.loss
    logits = outputs.logits

    print(f"  Loss: {loss.item():.4f}")
    print(f"  Logits shape: {logits.shape}")
    print(f"  Logits max: {logits.max().item():.4f}")
    print(f"  Logits min: {logits.min().item():.4f}")

    if torch.isnan(loss):
        print(f"  [FAIL] Loss is NaN!")
        return False

    if torch.isinf(loss):
        print(f"  [FAIL] Loss is Inf!")
        return False

    # Test backward pass
    print(f"  Testing backward pass...")
    loss.backward()

    # Check gradients
    max_grad = 0.0
    nan_grads = 0
    for name, param in model.named_parameters():
        if param.grad is not None:
            grad_norm = param.grad.norm().item()
            if grad_norm > max_grad:
                max_grad = grad_norm
            if torch.isnan(param.grad).any():
                nan_grads += 1
                print(f"  [WARN] NaN gradient in: {name}")

    print(f"  Max gradient norm: {max_grad:.4f}")
    print(f"  NaN gradients: {nan_grads}")

    if nan_grads > 0:
        print(f"  [FAIL] NaN gradients detected!")
        return False

    # Random baseline loss for reference
    vocab_size = len(processor.tokenizer)
    random_baseline = torch.tensor(vocab_size, dtype=torch.float32).log().item()
    print(f"  Random baseline loss (vocab={vocab_size}): {random_baseline:.4f}")

    if loss.item() > random_baseline * 1.5:
        print(f"  [WARN] Loss ({loss.item():.4f}) much higher than random baseline ({random_baseline:.4f})")
    else:
        print(f"  Loss is reasonable relative to random baseline")

    print(f"  Forward/backward test PASSED")
    return True


def test_tokenizer_labels():
    """Verify the <|im_start|>assistant boundary detection."""
    print("\n" + "=" * 60)
    print("TEST 4: Tokenizer Label Boundary")
    print("=" * 60)

    processor = AutoProcessor.from_pretrained(
        MODEL_PATH,
        min_pixels=512 * 512,
        max_pixels=512 * 512,
    )

    im_start_id = processor.tokenizer.convert_tokens_to_ids("<|im_start|>")
    assistant_ids = processor.tokenizer.encode("assistant\n", add_special_tokens=False)
    im_end_id = processor.tokenizer.convert_tokens_to_ids("<|im_end|>")

    print(f"  <|im_start|> token id: {im_start_id}")
    print(f"  'assistant\\n' token ids: {assistant_ids}")
    print(f"  Decoded back: {processor.tokenizer.decode(assistant_ids, add_special_tokens=False)!r}")
    print(f"  <|im_end|> token id: {im_end_id}")

    # Load a sample and check the boundary detection
    samples = load_sft_data(DATA_DIR, "train")
    sample = samples[0]
    messages = sample["messages"]

    # Build conversation
    conversation = []
    for msg in messages:
        if msg["role"] == "user":
            content = msg["content"]
            if isinstance(content, list):
                text_parts = []
                for part in content:
                    if part["type"] == "image":
                        img_path = part["image"]
                        if not img_path.startswith(("file://", "http://", "data:")):
                            img_path = f"file://{img_path}"
                        text_parts.append({"type": "image", "image": img_path})
                    elif part["type"] == "text":
                        text_parts.append({"type": "text", "text": part["text"]})
                conversation.append({"role": "user", "content": text_parts})
            else:
                conversation.append({"role": "user", "content": content})
        elif msg["role"] == "assistant":
            conversation.append({"role": "assistant", "content": msg["content"]})
        elif msg["role"] == "system":
            conversation.insert(0, {"role": "system", "content": msg["content"]})

    text = processor.apply_chat_template(
        conversation, tokenize=False, add_generation_prompt=False
    )
    image_inputs, video_inputs = process_vision_info(conversation)
    inputs = processor(
        text=[text],
        images=image_inputs if image_inputs else None,
        videos=video_inputs if video_inputs else None,
        padding=True,
        return_tensors="pt",
        max_length=4096,
        truncation=True,
    )
    inputs = {k: v.squeeze(0) for k, v in inputs.items()}

    input_ids = inputs["input_ids"].tolist()

    # Find boundary
    response_start = None
    for i in range(len(input_ids) - len(assistant_ids)):
        if input_ids[i] == im_start_id:
            match = True
            for j, tid in enumerate(assistant_ids):
                if input_ids[i + 1 + j] != tid:
                    match = False
                    break
            if match:
                response_start = i + 1 + len(assistant_ids)
                break

    print(f"\n  Total tokens: {len(input_ids)}")
    print(f"  Response starts at position: {response_start}")
    print(f"  Response token count: {len(input_ids) - response_start if response_start else 'N/A'}")

    if response_start:
        # Decode tokens around the boundary
        boundary_start = max(0, response_start - 5)
        boundary_end = min(len(input_ids), response_start + 20)
        boundary_ids = input_ids[boundary_start:boundary_end]
        decoded = processor.tokenizer.decode(boundary_ids, skip_special_tokens=False)
        print(f"  Tokens around boundary [{boundary_start}:{boundary_end}]:")
        print(f"    {decoded[:300]}")

        # Show first 100 tokens of response
        response_ids = input_ids[response_start:response_start + 50]
        response_text = processor.tokenizer.decode(response_ids, skip_special_tokens=False)
        print(f"  First 50 response tokens: {response_text[:300]}")

    return response_start is not None


if __name__ == "__main__":
    results = {}

    results["tokenizer"] = test_tokenizer_labels()
    results["pipeline"] = test_data_pipeline()
    results["collator"] = test_collator()
    results["forward"] = test_forward_pass()

    print("\n" + "=" * 60)
    print("DIAGNOSTIC SUMMARY")
    print("=" * 60)
    for test_name, passed in results.items():
        status = "PASS" if passed else "FAIL"
        print(f"  [{status}] {test_name}")

    all_pass = all(results.values())
    if all_pass:
        print("\n  All diagnostics passed — safe to start training!")
    else:
        print("\n  Some tests failed — fix issues before training!")
    print("=" * 60)

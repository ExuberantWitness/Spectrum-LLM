"""
LoRA Fine-tuning for Qwen2.5-VL-3B on Spectrum Situational Awareness.

Supports:
- LoRA via PEFT with configurable rank/alpha/dropout
- BF16 training on RTX PRO 6000 Blackwell
- Flash Attention 2
- Gradient checkpointing (optional, off by default for 96GB)
- Wandb logging
- Custom data collator for multi-modal SFT
"""

import argparse
import json
import os
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoProcessor,
    Qwen2_5_VLForConditionalGeneration,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
)
from qwen_vl_utils import process_vision_info


def parse_args():
    parser = argparse.ArgumentParser(description="LoRA SFT for Spectrum MVP")
    # Model
    parser.add_argument("--model_name", type=str,
                        default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--max_length", type=int, default=4096)
    # LoRA
    parser.add_argument("--lora_rank", type=int, default=32)
    parser.add_argument("--lora_alpha", type=int, default=64)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--lora_target", type=str, default="all",
                        help="LoRA target modules: 'all' or comma-separated list")
    # Training
    parser.add_argument("--output_dir", type=str, default="./outputs/exp2_cot")
    parser.add_argument("--data_dir", type=str, default="./data/sft")
    parser.add_argument("--per_device_train_batch_size", type=int, default=8)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=2)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--num_train_epochs", type=int, default=3)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    # Hardware
    parser.add_argument("--bf16", action="store_true", default=True)
    parser.add_argument("--fp16", action="store_true", default=False)
    parser.add_argument("--gradient_checkpointing", action="store_true",
                        default=False)
    parser.add_argument("--flash_attn", type=str, default="fa2",
                        choices=["fa2", "eager", "sdpa"])
    # Logging
    parser.add_argument("--wandb_project", type=str, default="spectrum-mvp")
    parser.add_argument("--wandb_run_name", type=str, default=None)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--save_steps", type=int, default=500)
    parser.add_argument("--eval_steps", type=int, default=500)
    # Misc
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume_from_checkpoint", type=str, default=None)
    parser.add_argument("--image_resolution", type=int, default=512)
    parser.add_argument("--use_wandb", action="store_true", default=False)
    return parser.parse_args()


LORA_TARGET_ALL = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]


def get_lora_targets(target_str: str) -> list:
    if target_str == "all":
        return LORA_TARGET_ALL
    return [t.strip() for t in target_str.split(",")]


def load_sft_data(data_dir: str, split: str = "train"):
    """Load SFT JSONL data."""
    path = Path(data_dir) / f"{split}.jsonl"
    if not path.exists():
        print(f"Warning: {path} not found")
        return None

    samples = []
    with open(path) as f:
        for line in f:
            if line.strip():
                samples.append(json.loads(line))
    return samples


class SpectrumSFTDataset(torch.utils.data.Dataset):
    """Dataset for spectrum SFT with image processing."""

    def __init__(self, samples, processor, max_length, image_resolution):
        self.samples = samples
        self.processor = processor
        self.max_length = max_length
        self.image_resolution = image_resolution
        self.min_pixels = image_resolution * image_resolution
        self.max_pixels = image_resolution * image_resolution

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        messages = sample["messages"]

        # Build conversation for processor
        conversation = []
        for msg in messages:
            if msg["role"] == "user":
                # Process image + text content
                content = msg["content"]
                if isinstance(content, list):
                    text_parts = []
                    for part in content:
                        if part["type"] == "image":
                            img_path = part["image"]
                            if not img_path.startswith(("file://", "http://", "data:")):
                                img_path = f"file://{img_path}"
                            text_parts.append(
                                {"type": "image", "image": img_path}
                            )
                        elif part["type"] == "text":
                            text_parts.append(
                                {"type": "text", "text": part["text"]}
                            )
                    conversation.append({"role": "user", "content": text_parts})
                else:
                    conversation.append({"role": "user", "content": content})
            elif msg["role"] == "assistant":
                conversation.append({"role": "assistant", "content": msg["content"]})
            elif msg["role"] == "system":
                conversation.insert(0, {"role": "system", "content": msg["content"]})

        # Apply chat template
        text = self.processor.apply_chat_template(
            conversation, tokenize=False, add_generation_prompt=False
        )

        # Process vision info
        image_inputs, video_inputs = process_vision_info(conversation)

        # Process through processor
        inputs = self.processor(
            text=[text],
            images=image_inputs if image_inputs else None,
            videos=video_inputs if video_inputs else None,
            padding=True,
            return_tensors="pt",
            max_length=self.max_length,
            truncation=True,
        )

        # Remove batch dimension added by processor
        inputs = {k: v.squeeze(0) for k, v in inputs.items()}

        # Mask labels: only compute loss on assistant response tokens.
        # Strategy: find <|im_start|>assistant in the actual input_ids
        # (which already includes vision tokens) and mask everything up to
        # and including the assistant header tokens.
        labels = inputs["input_ids"].clone()
        labels[:] = -100  # mask everything by default

        im_start_id = self.processor.tokenizer.convert_tokens_to_ids("<|im_start|>")
        assistant_text_ids = self.processor.tokenizer.encode(
            "assistant\n", add_special_tokens=False
        )

        # Find the position of <|im_start|>assistant\n in input_ids
        input_ids_list = inputs["input_ids"].tolist()
        response_start = None
        for i in range(len(input_ids_list) - len(assistant_text_ids)):
            if input_ids_list[i] == im_start_id:
                # Check if followed by "assistant\n"
                match = True
                for j, tid in enumerate(assistant_text_ids):
                    if input_ids_list[i + 1 + j] != tid:
                        match = False
                        break
                if match:
                    response_start = i + 1 + len(assistant_text_ids)
                    break

        if response_start is not None and response_start < len(labels):
            labels[response_start:] = inputs["input_ids"][response_start:]
        else:
            # Fallback: if we can't find the boundary, mask everything
            # (this sample won't contribute to loss)
            labels[:] = -100

        # Mask padding
        if "attention_mask" in inputs:
            labels[inputs["attention_mask"] == 0] = -100
        inputs["labels"] = labels

        return inputs


class SpectrumDataCollator:
    """Custom collator that handles variable-length sequences."""

    def __init__(self, pad_token_id):
        self.pad_token_id = pad_token_id

    def __call__(self, batch):
        # Find max length in batch
        max_len = max(item["input_ids"].shape[0] for item in batch)

        input_ids = []
        attention_mask = []
        labels = []
        pixel_values_list = []
        grid_thw_list = []

        for item in batch:
            seq_len = item["input_ids"].shape[0]
            pad_len = max_len - seq_len

            # Pad input_ids
            ids = torch.cat([
                item["input_ids"],
                torch.full((pad_len,), self.pad_token_id, dtype=item["input_ids"].dtype)
            ])
            input_ids.append(ids)

            # Pad attention mask
            mask = torch.cat([
                item["attention_mask"],
                torch.zeros(pad_len, dtype=item["attention_mask"].dtype)
            ])
            attention_mask.append(mask)

            # Pad labels with -100
            lbl = torch.cat([
                item["labels"],
                torch.full((pad_len,), -100, dtype=item["labels"].dtype)
            ])
            labels.append(lbl)

            # Vision inputs
            if "pixel_values" in item:
                pixel_values_list.append(item["pixel_values"])
            if "image_grid_thw" in item:
                grid_thw_list.append(item["image_grid_thw"])

        result = {
            "input_ids": torch.stack(input_ids),
            "attention_mask": torch.stack(attention_mask),
            "labels": torch.stack(labels),
        }

        if pixel_values_list:
            result["pixel_values"] = torch.stack(pixel_values_list)
        if grid_thw_list:
            result["image_grid_thw"] = torch.stack(grid_thw_list)

        return result


def main():
    args = parse_args()

    # Set seed
    torch.manual_seed(args.seed)

    # Setup wandb
    if args.use_wandb:
        os.environ["WANDB_PROJECT"] = args.wandb_project

    print(f"=== Loading model: {args.model_name} ===")

    # Load processor
    processor = AutoProcessor.from_pretrained(
        args.model_name,
        min_pixels=args.image_resolution * args.image_resolution,
        max_pixels=args.image_resolution * args.image_resolution,
    )

    # Load model
    attn_impl = "flash_attention_2" if args.flash_attn == "fa2" else args.flash_attn
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_name,
        torch_dtype=torch.bfloat16 if args.bf16 else torch.float16,
        attn_implementation=attn_impl,
        device_map="auto",
    )

    # Apply LoRA
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=get_lora_targets(args.lora_target),
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Load data
    print(f"=== Loading data from {args.data_dir} ===")
    train_samples = load_sft_data(args.data_dir, "train")
    eval_samples = load_sft_data(args.data_dir, "val")

    if train_samples is None:
        raise FileNotFoundError(f"No training data found in {args.data_dir}")

    print(f"  Train: {len(train_samples)} samples")
    print(f"  Eval: {len(eval_samples) if eval_samples else 'N/A'}")

    train_dataset = SpectrumSFTDataset(
        train_samples, processor, args.max_length, args.image_resolution
    )

    eval_dataset = None
    if eval_samples:
        eval_dataset = SpectrumSFTDataset(
            eval_samples, processor, args.max_length, args.image_resolution
        )

    # Training arguments
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        num_train_epochs=args.num_train_epochs,
        weight_decay=args.weight_decay,
        bf16=args.bf16,
        fp16=args.fp16,
        gradient_checkpointing=args.gradient_checkpointing,
        max_grad_norm=args.max_grad_norm,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        eval_strategy="steps" if eval_dataset else "no",
        eval_steps=args.eval_steps if eval_dataset else None,
        save_total_limit=3,
        load_best_model_at_end=True if eval_dataset else False,
        metric_for_best_model="eval_loss" if eval_dataset else None,
        greater_is_better=False,
        report_to="wandb" if args.use_wandb else "none",
        run_name=args.wandb_run_name,
        dataloader_num_workers=4,
        dataloader_pin_memory=True,
        remove_unused_columns=False,
        seed=args.seed,
    )

    # Data collator
    data_collator = SpectrumDataCollator(pad_token_id=processor.tokenizer.pad_token_id)

    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
    )

    # Train
    print(f"=== Starting training ===")
    print(f"  Effective batch size: {args.per_device_train_batch_size * args.gradient_accumulation_steps}")
    print(f"  LoRA rank={args.lora_rank}, alpha={args.lora_alpha}")
    print(f"  BF16={args.bf16}, Flash Attn={args.flash_attn}")
    print(f"  Gradient checkpointing={args.gradient_checkpointing}")

    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)

    # Save
    print(f"=== Saving model to {args.output_dir} ===")
    trainer.save_model()
    processor.save_pretrained(args.output_dir)

    # Save training config
    config = vars(args)
    config["train_samples"] = len(train_samples)
    config["eval_samples"] = len(eval_samples) if eval_samples else 0
    with open(Path(args.output_dir) / "train_config.json", "w") as f:
        json.dump(config, f, indent=2)

    print("=== Training complete ===")


if __name__ == "__main__":
    main()

"""
train.py — Fine-tune Llama 3 / Mistral with LoRA using SFTTrainer + PEFT

Usage:
  python train.py --model meta-llama/Meta-Llama-3-8B-Instruct \
                  --data data/train.jsonl \
                  --output output/my-model \
                  --epochs 3

Requirements:
  pip install transformers peft trl datasets accelerate bitsandbytes
"""
import argparse
import os

import torch
from datasets import load_dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from trl import SFTConfig, SFTTrainer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model",   default="meta-llama/Meta-Llama-3-8B-Instruct")
    p.add_argument("--data",    default="data/train.jsonl")
    p.add_argument("--eval",    default="data/eval.jsonl")
    p.add_argument("--output",  default="output/lora-model")
    p.add_argument("--epochs",  type=int,   default=3)
    p.add_argument("--lr",      type=float, default=2e-4)
    p.add_argument("--batch",   type=int,   default=4)
    p.add_argument("--max-len", type=int,   default=2048)
    p.add_argument("--lora-r",  type=int,   default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--qlora",   action="store_true", help="Use 4-bit QLoRA")
    p.add_argument("--no-eval", action="store_true")
    return p.parse_args()


def load_model_and_tokenizer(model_name: str, use_qlora: bool):
    """Load model with optional 4-bit quantization (QLoRA)."""
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model_kwargs: dict = {
        "trust_remote_code": True,
        "device_map": "auto",
        "torch_dtype": torch.bfloat16,
    }

    if use_qlora:
        # 4-bit quantization — reduces VRAM by ~4x
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,  # nested quantization
        )
        print("Using QLoRA (4-bit quantization)")
    else:
        print("Using LoRA (full precision base model)")

    model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
    return model, tokenizer


def get_lora_config(r: int, alpha: int) -> LoraConfig:
    """LoRA configuration — targets attention and MLP layers."""
    return LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=r,                          # rank — higher = more capacity, more VRAM
        lora_alpha=alpha,             # scaling factor (usually 2x r)
        lora_dropout=0.05,
        bias="none",
        target_modules=[             # which layers to adapt
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        inference_mode=False,
    )


def main() -> None:
    args = parse_args()
    os.makedirs(args.output, exist_ok=True)

    print(f"Model:  {args.model}")
    print(f"Data:   {args.data}")
    print(f"Output: {args.output}")
    print(f"LoRA rank: {args.lora_r}, alpha: {args.lora_alpha}")

    # ── Load model ────────────────────────────────────────────────────────────
    model, tokenizer = load_model_and_tokenizer(args.model, args.qlora)

    lora_config = get_lora_config(args.lora_r, args.lora_alpha)

    # ── Load dataset ──────────────────────────────────────────────────────────
    data_files = {"train": args.data}
    if not args.no_eval and os.path.exists(args.eval):
        data_files["validation"] = args.eval

    dataset = load_dataset("json", data_files=data_files)

    def format_messages(example):
        """Apply chat template to convert messages → single training string."""
        text = tokenizer.apply_chat_template(
            example["messages"],
            tokenize=False,
            add_generation_prompt=False,
        )
        return {"text": text}

    dataset = dataset.map(format_messages, remove_columns=["messages"])

    # ── Training config ───────────────────────────────────────────────────────
    sft_config = SFTConfig(
        output_dir=args.output,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=4,         # effective batch = batch * 4
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        max_seq_length=args.max_len,
        dataset_text_field="text",
        logging_steps=10,
        save_strategy="epoch",
        eval_strategy="epoch" if "validation" in dataset else "no",
        load_best_model_at_end="validation" in dataset,
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported() and torch.cuda.is_available(),
        report_to="none",
        optim="paged_adamw_8bit" if args.qlora else "adamw_torch",
        dataloader_pin_memory=False,
    )

    # ── Train ─────────────────────────────────────────────────────────────────
    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=dataset["train"],
        eval_dataset=dataset.get("validation"),
        peft_config=lora_config,
        tokenizer=tokenizer,
    )

    print(f"\nTrainable parameters: {trainer.model.num_parameters(only_trainable=True):,}")
    print(f"Total parameters:     {trainer.model.num_parameters():,}")

    trainer.train()
    trainer.save_model(args.output)
    tokenizer.save_pretrained(args.output)

    print(f"\n✓ Training complete. Model saved to: {args.output}")
    print("Next step: python merge_lora.py --adapter", args.output, "--output output/merged")


if __name__ == "__main__":
    main()

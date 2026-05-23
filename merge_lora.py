"""
merge_lora.py — Merge LoRA adapter weights into the base model

After fine-tuning, merge adapter weights into the base model for:
  - Faster inference (no adapter overhead)
  - Easy deployment
  - Compatibility with llama.cpp / Ollama

Usage:
  python merge_lora.py \
    --base  meta-llama/Meta-Llama-3-8B-Instruct \
    --adapter output/lora-model \
    --output output/merged-model
"""
import argparse
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def merge_and_save(
    base_model_name: str,
    adapter_path: str,
    output_path: str,
    push_to_hub: str | None = None,
) -> None:
    print(f"Loading base model: {base_model_name}")
    model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch.bfloat16,
        device_map="cpu",  # merge on CPU to avoid VRAM limits
        trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(adapter_path or base_model_name)

    print(f"Loading LoRA adapter: {adapter_path}")
    model = PeftModel.from_pretrained(model, adapter_path)

    print("Merging weights...")
    model = model.merge_and_unload()

    print(f"Saving merged model to: {output_path}")
    model.save_pretrained(output_path, safe_serialization=True)
    tokenizer.save_pretrained(output_path)

    if push_to_hub:
        print(f"Pushing to HuggingFace Hub: {push_to_hub}")
        model.push_to_hub(push_to_hub)
        tokenizer.push_to_hub(push_to_hub)

    print(f"✓ Merged model saved to {output_path}")
    print(f"\nTest it:")
    print(f"  python inference.py --model {output_path}")
    print(f"\nConvert to GGUF for Ollama:")
    print(f"  python llama.cpp/convert_hf_to_gguf.py {output_path} --outtype q8_0")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base",    required=True, help="Base model name or path")
    p.add_argument("--adapter", required=True, help="Path to LoRA adapter")
    p.add_argument("--output",  required=True, help="Output path for merged model")
    p.add_argument("--hub",     default=None,  help="HuggingFace repo to push to")
    args = p.parse_args()

    merge_and_save(args.base, args.adapter, args.output, args.hub)

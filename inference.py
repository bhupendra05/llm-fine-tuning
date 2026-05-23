"""
inference.py — Run inference on fine-tuned model

Usage:
  # Merged model
  python inference.py --model output/merged-model --prompt "Write a Python sort function"

  # LoRA adapter (loads on top of base)
  python inference.py --model meta-llama/Meta-Llama-3-8B-Instruct \
                      --adapter output/lora-model \
                      --prompt "Write a Python sort function"
"""
import argparse
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer


def load_model(model_path: str, adapter_path: str | None = None, load_4bit: bool = False):
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    kwargs: dict = {
        "torch_dtype": torch.bfloat16,
        "device_map": "auto",
        "trust_remote_code": True,
    }

    if load_4bit:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs)

    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path)
        print(f"Loaded LoRA adapter: {adapter_path}")

    model.eval()
    return model, tokenizer


def generate(
    model,
    tokenizer,
    prompt: str,
    system: str = "You are a helpful assistant.",
    max_new_tokens: int = 512,
    temperature: float = 0.1,
    stream: bool = True,
) -> str:
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": prompt},
    ]

    input_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    ).to(model.device)

    streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True) if stream else None

    with torch.no_grad():
        outputs = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=temperature > 0,
            top_p=0.9,
            repetition_penalty=1.1,
            streamer=streamer,
            pad_token_id=tokenizer.eos_token_id,
        )

    # Decode only newly generated tokens
    new_tokens = outputs[0][input_ids.shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model",   required=True)
    p.add_argument("--adapter", default=None)
    p.add_argument("--prompt",  default="Write a Python function to check if a number is prime.")
    p.add_argument("--system",  default="You are an expert Python programmer.")
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--temp",    type=float, default=0.1)
    p.add_argument("--4bit",    dest="load_4bit", action="store_true")
    args = p.parse_args()

    print(f"Loading: {args.model}")
    model, tokenizer = load_model(args.model, args.adapter, args.load_4bit)

    print(f"\nPrompt: {args.prompt}\n")
    print("Response:")
    result = generate(model, tokenizer, args.prompt, args.system, args.max_tokens, args.temp)

# llm-fine-tuning

> Fine-tune Llama 3, Mistral, Qwen with LoRA / QLoRA — Hugging Face PEFT + SFTTrainer. Works on a single consumer GPU (RTX 3090/4090 with QLoRA).

![Python](https://img.shields.io/badge/python-3.11+-blue) ![HuggingFace](https://img.shields.io/badge/🤗-transformers-yellow) ![License](https://img.shields.io/badge/license-MIT-green)

```
Trainable parameters:  20,971,520  (0.25% of total — that's LoRA!)
Total parameters:    8,030,261,248

Epoch 1/3: loss=1.423, eval_loss=1.198
Epoch 2/3: loss=0.891, eval_loss=0.876
Epoch 3/3: loss=0.712, eval_loss=0.743
✓ Training complete. Model saved to: output/lora-model
```

## Quick Start

```bash
git clone https://github.com/bhupendra05/llm-fine-tuning.git
cd llm-fine-tuning
pip install -r requirements.txt

# 1. Prepare your dataset
python dataset_prep.py           # generates data/train.jsonl + data/eval.jsonl

# 2. Fine-tune (LoRA — requires ~24GB VRAM)
python train.py \
  --model meta-llama/Meta-Llama-3-8B-Instruct \
  --data data/train.jsonl \
  --output output/lora-model \
  --epochs 3

# 2b. Fine-tune with QLoRA (4-bit — requires only ~8-10GB VRAM)
python train.py \
  --model meta-llama/Meta-Llama-3-8B-Instruct \
  --data data/train.jsonl \
  --output output/lora-model \
  --qlora

# 3. Merge adapter into base model
python merge_lora.py \
  --base meta-llama/Meta-Llama-3-8B-Instruct \
  --adapter output/lora-model \
  --output output/merged-model

# 4. Run inference
python inference.py \
  --model output/merged-model \
  --prompt "Write a Python function to check if a number is prime."
```

## Dataset Format

Fine-tuning uses **ChatML format** (works with Llama 3, Mistral, Qwen):

```json
{
  "messages": [
    {"role": "system", "content": "You are an expert Python programmer."},
    {"role": "user", "content": "Write a function to reverse a string."},
    {"role": "assistant", "content": "def reverse_string(s): return s[::-1]"}
  ]
}
```

Prepare your own dataset:
```python
from dataset_prep import Example, to_chatml_format, save_jsonl

examples = [
    Example(instruction="Your question", output="Your answer", system="Your system prompt"),
    ...
]
save_jsonl([to_chatml_format(e) for e in examples], "data/train.jsonl")
```

## VRAM Requirements

| Method | 7B model | 13B model |
|--------|----------|-----------|
| Full fine-tune | ~80GB | ~160GB |
| LoRA (bf16) | ~24GB | ~48GB |
| QLoRA (4-bit) | **~8GB** | **~16GB** |

> QLoRA = 4-bit quantized base + LoRA adapters. Accuracy within 1-2% of full fine-tuning.

## Supported Models

| Model | HuggingFace ID |
|-------|----------------|
| Llama 3 8B | `meta-llama/Meta-Llama-3-8B-Instruct` |
| Mistral 7B | `mistralai/Mistral-7B-Instruct-v0.3` |
| Qwen 2.5 7B | `Qwen/Qwen2.5-7B-Instruct` |
| Gemma 2 9B | `google/gemma-2-9b-it` |

## LoRA Parameters

```yaml
# configs/lora_config.yaml
lora:
  r: 16        # rank — higher = more capacity, more VRAM
  alpha: 32    # scaling (usually 2x r)
  target_modules: [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]
```

| Rank | Trainable params | VRAM delta | Use case |
|------|-----------------|------------|---------|
| 4 | ~5M | minimal | Quick experiments |
| 16 | ~20M | moderate | General fine-tuning |
| 64 | ~80M | significant | High-quality tasks |

## Deploy to Ollama

```bash
# Convert merged model to GGUF
git clone https://github.com/ggerganov/llama.cpp
python llama.cpp/convert_hf_to_gguf.py output/merged-model --outtype q8_0

# Create Modelfile
echo 'FROM ./output/merged-model/ggml-model-q8_0.gguf' > Modelfile
ollama create my-fine-tuned-model -f Modelfile
ollama run my-fine-tuned-model
```

## License

MIT © bhupendra05

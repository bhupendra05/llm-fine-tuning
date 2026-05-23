"""
dataset_prep.py — Prepare datasets for LLM fine-tuning

Supports:
  - Chat format (ShareGPT / ChatML)
  - Instruction format (Alpaca)
  - Custom CSV/JSONL datasets
  - Train/eval splits
"""
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class Example:
    instruction: str
    input: str = ""
    output: str = ""
    system: str = ""


# ── Format converters ─────────────────────────────────────────────────────────

def to_alpaca_format(example: Example) -> dict:
    """Alpaca instruction format."""
    return {
        "instruction": example.instruction,
        "input": example.input,
        "output": example.output,
    }


def to_chatml_format(example: Example) -> dict:
    """ChatML format — used by Mistral, Llama 3, Qwen."""
    messages = []
    if example.system:
        messages.append({"role": "system", "content": example.system})

    user_content = example.instruction
    if example.input:
        user_content += f"\n\n{example.input}"

    messages.append({"role": "user", "content": user_content})
    messages.append({"role": "assistant", "content": example.output})
    return {"messages": messages}


def to_sharegpt_format(example: Example) -> dict:
    """ShareGPT format — human/gpt turns."""
    conversations = []
    if example.system:
        conversations.append({"from": "system", "value": example.system})
    conversations.append({"from": "human", "value": example.instruction})
    conversations.append({"from": "gpt", "value": example.output})
    return {"conversations": conversations}


def apply_chat_template(example: dict, tokenizer) -> dict:
    """Apply tokenizer's chat template — works with any HF model."""
    messages = example.get("messages", [])
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )
    return {"text": text}


# ── Dataset loaders ───────────────────────────────────────────────────────────

def load_jsonl(filepath: str) -> list[dict]:
    data = []
    with open(filepath, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def save_jsonl(data: list[dict], filepath: str) -> None:
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def train_test_split(data: list, test_ratio: float = 0.1, seed: int = 42) -> tuple[list, list]:
    random.seed(seed)
    shuffled = data.copy()
    random.shuffle(shuffled)
    split = int(len(shuffled) * (1 - test_ratio))
    return shuffled[:split], shuffled[split:]


# ── Sample dataset generator ──────────────────────────────────────────────────

def create_sample_dataset(output_dir: str = "data") -> None:
    """Generate a sample instruction-following dataset for demo purposes."""
    samples = [
        Example(
            instruction="Write a Python function to reverse a string.",
            output='def reverse_string(s: str) -> str:\n    return s[::-1]',
            system="You are an expert Python programmer. Write clean, well-documented code.",
        ),
        Example(
            instruction="Explain what a decorator is in Python.",
            output="A decorator is a function that wraps another function to extend its behavior "
                   "without modifying it. Decorators use the @ syntax and are commonly used for "
                   "logging, authentication, caching, and validation.",
            system="You are an expert Python programmer. Write clean, well-documented code.",
        ),
        Example(
            instruction="What is the difference between a list and a tuple in Python?",
            output="Lists are mutable (can be modified after creation) while tuples are immutable. "
                   "Lists use square brackets [], tuples use parentheses (). Tuples are faster and "
                   "use less memory. Use tuples for fixed data, lists for data that changes.",
            system="You are an expert Python programmer. Write clean, well-documented code.",
        ),
        Example(
            instruction="Write a SQL query to find the top 5 customers by revenue.",
            input="Table: orders (customer_id, amount, created_at)",
            output="SELECT customer_id, SUM(amount) as total_revenue\nFROM orders\n"
                   "GROUP BY customer_id\nORDER BY total_revenue DESC\nLIMIT 5;",
            system="You are an expert SQL developer.",
        ),
    ]

    # Convert to different formats
    chatml_data = [to_chatml_format(s) for s in samples]
    alpaca_data = [to_alpaca_format(s) for s in samples]

    train_data, eval_data = train_test_split(chatml_data, test_ratio=0.25)

    save_jsonl(train_data, f"{output_dir}/train.jsonl")
    save_jsonl(eval_data, f"{output_dir}/eval.jsonl")
    save_jsonl(alpaca_data, f"{output_dir}/alpaca_format.jsonl")

    print(f"Created dataset: {len(train_data)} train, {len(eval_data)} eval examples")
    print(f"Files: {output_dir}/train.jsonl, {output_dir}/eval.jsonl")


if __name__ == "__main__":
    create_sample_dataset("data")
    # Preview
    data = load_jsonl("data/train.jsonl")
    print("\nSample entry:")
    print(json.dumps(data[0], indent=2))

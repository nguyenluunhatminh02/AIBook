"""Format small instruction examples and demonstrate assistant-only loss masking."""
from __future__ import annotations
from common import DATA_DIR, OUTPUT_DIR, read_jsonl, write_json

rows = read_jsonl(DATA_DIR / "sft_examples.jsonl")

def format_chat(row: dict) -> str:
    system = f"<|system|>\n{row.get('system', 'You are a helpful assistant.')} </s>\n"
    user = f"<|user|>\n{row['instruction']} </s>\n"
    assistant = f"<|assistant|>\n{row['response']} </s>\n"
    return system + user + assistant

formatted = [{**row, "text": format_chat(row)} for row in rows]
# Tiny whitespace tokenizer to visualize the idea; this is NOT the model tokenizer.
example = formatted[0]
prompt = f"<|system|> You are a helpful assistant. <|user|> {example['instruction']} <|assistant|>"
response = example["response"]
tokens = prompt.split() + response.split() + ["</s>"]
labels = [-100] * len(prompt.split()) + response.split() + ["</s>"]
print("Formatted instruction sample:\n")
print(example["text"])
print("\nToy token/label alignment (prompt labels masked with -100):")
for token, label in zip(tokens, labels):
    print(f"{token:24s} -> {label}")
write_json(OUTPUT_DIR / "sft_formatted_examples.json", formatted)

"""Illustrate pretraining -> SFT -> preference tuning with small deterministic examples."""
from __future__ import annotations
import json
from pathlib import Path
from common import OUTPUT_DIR, write_json

stages = [
    {"stage": "pretraining", "input": "The capital of France is", "target": " Paris", "objective": "next-token prediction on broad unlabeled text"},
    {"stage": "supervised_fine_tuning", "input": "User: Explain a vector database.\nAssistant:", "target": " A vector database stores and retrieves vector embeddings.", "objective": "next-token prediction conditioned on instruction/response examples"},
    {"stage": "preference_tuning", "input": "User: Explain a vector database.\nAssistant:", "chosen": " A clear, accurate explanation...", "rejected": " It is a database.", "objective": "increase relative preference for chosen over rejected responses"},
]
print("Three common LLM training stages")
for item in stages:
    print(f"- {item['stage']}: {item['objective']}")
write_json(OUTPUT_DIR / "training_stages.json", stages)

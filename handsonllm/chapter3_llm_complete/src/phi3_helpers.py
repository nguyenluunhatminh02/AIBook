"""Optional Hugging Face helpers. Transformers is an extra dependency."""
from __future__ import annotations


def load_phi3(model_id: str = "microsoft/Phi-3-mini-4k-instruct", device_map: str = "auto"):
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("Install requirements-llm.txt to use Phi-3") from exc
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map=device_map,
        torch_dtype=dtype,
        trust_remote_code=True,
    )
    return tokenizer, model

import math

import torch

from .config import FACT_QA
from .engine import generate


def vram_gb() -> float:
    return torch.cuda.memory_allocated() / 1024**3


def peak_vram_gb() -> float:
    return torch.cuda.max_memory_allocated() / 1024**3


def reset_peak():
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()


def kv_cache_gb(model, seq_len: int, bytes_per_elem: int = 2) -> float:
    """Analytical KV-cache size for one sequence (K and V, all layers)."""
    c = model.config
    n_kv = getattr(c, "num_key_value_heads", c.num_attention_heads)
    head_dim = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
    return 2 * c.num_hidden_layers * n_kv * head_dim * seq_len * bytes_per_elem / 1024**3


@torch.inference_mode()
def perplexity(model, tok, max_tokens=40_000, max_length=1024, stride=512) -> float:
    """Sliding-window perplexity on WikiText-2 (test)."""
    from datasets import load_dataset

    try:
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    except Exception:
        ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    device = next(model.parameters()).device
    enc = tok("\n\n".join(ds["text"]), return_tensors="pt").input_ids[:, :max_tokens]
    n = enc.size(1)
    nll, count, prev_end = 0.0, 0, 0
    for begin in range(0, n, stride):
        end = min(begin + max_length, n)
        trg = end - prev_end
        ids = enc[:, begin:end].to(device)
        labels = ids.clone()
        labels[:, :-trg] = -100
        loss = model(ids, labels=labels, use_cache=False).loss
        nll += loss.item() * trg
        count += trg
        prev_end = end
        if end == n:
            break
    return math.exp(nll / count)


def factual_accuracy(model, tok, max_new_tokens=24) -> float:
    hits = 0
    for q, answers in FACT_QA:
        r = generate(model, tok, q, max_new_tokens, use_cache=True)
        if any(a in r.text.lower() for a in answers):
            hits += 1
    return hits / len(FACT_QA)

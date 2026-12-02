"""Manual greedy autoregressive loop with a switchable KV cache.

Writing the loop ourselves (instead of model.generate) lets us time the first
token and every subsequent token precisely, and guarantees that "cache off"
really recomputes K/V for the full sequence at every step.
"""
import time
from dataclasses import dataclass, field

import torch


def _sync():
    torch.cuda.synchronize()


@dataclass
class GenResult:
    text: str
    new_tokens: int
    ttft_s: float
    itl_s: list = field(default_factory=list)
    total_s: float = 0.0

    @property
    def tokens_per_sec(self) -> float:
        return self.new_tokens / self.total_s if self.total_s > 0 else 0.0


def build_inputs(tok, prompt: str, device):
    if getattr(tok, "chat_template", None):
        text = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False, add_generation_prompt=True,
        )
    else:
        text = prompt
    return tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)


@torch.inference_mode()
def generate(model, tok, prompt: str, max_new_tokens: int, use_cache: bool) -> GenResult:
    device = next(model.parameters()).device
    ids = build_inputs(tok, prompt, device)
    eos = tok.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos]) if eos is not None else set()

    _sync()
    t0 = time.perf_counter()

    # Prefill
    out = model(input_ids=ids, use_cache=use_cache)
    past = out.past_key_values if use_cache else None
    nxt = out.logits[:, -1, :].argmax(-1, keepdim=True)
    _sync()
    t_first = time.perf_counter()

    generated = [nxt]
    full = torch.cat([ids, nxt], dim=1)
    itl, last = [], t_first

    # Decode
    for _ in range(max_new_tokens - 1):
        if nxt.item() in eos_ids:
            break
        if use_cache:
            out = model(input_ids=nxt, past_key_values=past, use_cache=True)
            past = out.past_key_values
        else:
            out = model(input_ids=full, use_cache=False)  # recompute everything
        nxt = out.logits[:, -1, :].argmax(-1, keepdim=True)
        _sync()
        now = time.perf_counter()
        itl.append(now - last)
        last = now
        generated.append(nxt)
        full = torch.cat([full, nxt], dim=1)

    total = last - t0
    tokens = torch.cat(generated, dim=1)[0]
    return GenResult(
        text=tok.decode(tokens, skip_special_tokens=True),
        new_tokens=tokens.numel(),
        ttft_s=t_first - t0,
        itl_s=itl,
        total_s=total,
    )

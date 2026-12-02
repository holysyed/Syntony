import json
import os
import statistics as st

import pandas as pd
import torch

from .config import BenchConfig, PROMPTS
from .engine import generate
from .loader import load, unload
from . import metrics as M


def run(cfg: BenchConfig) -> pd.DataFrame:
    os.makedirs(cfg.out_dir, exist_ok=True)
    rows = []
    print(f"GPU: {torch.cuda.get_device_name(0)} | model: {cfg.model_id}")

    for prec in cfg.precisions:
        print(f"\n=== Loading {prec} ===")
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        model, tok = load(cfg.model_id, prec)
        weights_gb = M.vram_gb()

        ppl = acc = float("nan")
        if not cfg.skip_quality:
            print("Measuring perplexity ...")
            ppl = M.perplexity(model, tok, cfg.ppl_tokens, cfg.ppl_max_length, cfg.ppl_stride)
            print("Measuring factual accuracy ...")
            acc = M.factual_accuracy(model, tok)
            print(f"  perplexity={ppl:.3f}  accuracy={acc:.2%}")

        for use_cache in cfg.kv_modes:
            tag = f"{prec} | KV cache {'ON' if use_cache else 'OFF'}"
            print(f"--- {tag} ---")
            for _ in range(cfg.warmup_runs):
                generate(model, tok, PROMPTS[0], 16, use_cache)

            M.reset_peak()
            ttfts, itls, tps, tokens = [], [], [], 0
            for _ in range(cfg.repeats):
                for p in PROMPTS:
                    r = generate(model, tok, p, cfg.max_new_tokens, use_cache)
                    ttfts.append(r.ttft_s)
                    itls.extend(r.itl_s)
                    tps.append(r.tokens_per_sec)
                    tokens += r.new_tokens
            itl_sorted = sorted(itls)
            row = dict(
                precision=prec,
                kv_cache=use_cache,
                weights_vram_gb=round(weights_gb, 3),
                peak_vram_gb=round(M.peak_vram_gb(), 3),
                tokens_per_sec=round(st.mean(tps), 2),
                ttft_ms=round(1000 * st.mean(ttfts), 2),
                itl_ms_mean=round(1000 * st.mean(itls), 2) if itls else None,
                itl_ms_p95=round(1000 * itl_sorted[int(0.95 * (len(itl_sorted) - 1))], 2) if itls else None,
                perplexity=round(ppl, 3),
                factual_accuracy=round(acc, 3),
                kv_cache_gb_at_1k_tokens=round(M.kv_cache_gb(model, 1024), 4),
                total_new_tokens=tokens,
            )
            rows.append(row)
            print({k: row[k] for k in ("tokens_per_sec", "ttft_ms", "itl_ms_mean", "peak_vram_gb")})

        unload(model)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(cfg.out_dir, "results.csv"), index=False)
    with open(os.path.join(cfg.out_dir, "results.json"), "w") as f:
        json.dump(rows, f, indent=2)
    return df

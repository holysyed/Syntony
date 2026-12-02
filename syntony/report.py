import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def summarize(df: pd.DataFrame) -> str:
    base = df[(df.precision == "fp16") & (~df.kv_cache)]
    lines = ["\n=== Syntony summary ===", df.to_string(index=False)]
    if len(base):
        b = base.iloc[0]
        lines.append("\nSpeedup / memory vs. baseline (FP16, no KV cache):")
        for _, r in df.iterrows():
            lines.append(
                f"  {r.precision:5s} cache={'on ' if r.kv_cache else 'off'}  "
                f"speed x{r.tokens_per_sec / b.tokens_per_sec:5.2f}   "
                f"peak VRAM x{r.peak_vram_gb / b.peak_vram_gb:4.2f}   "
                f"PPL {r.perplexity}"
            )
    return "\n".join(lines)


def plot(df: pd.DataFrame, out_dir: str):
    df = df.copy()
    df["config"] = df.precision.str.upper() + "\n" + df.kv_cache.map({True: "KV on", False: "KV off"})
    panels = [
        ("peak_vram_gb", "Peak VRAM (GB)"),
        ("tokens_per_sec", "Throughput (tokens/s)"),
        ("ttft_ms", "Time to first token (ms)"),
        ("itl_ms_mean", "Inter-token latency (ms)"),
        ("perplexity", "WikiText-2 perplexity (lower = better)"),
        ("factual_accuracy", "Factual accuracy"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    colors = df.kv_cache.map({True: "#2a9d8f", False: "#e76f51"})
    for ax, (col, title) in zip(axes.flat, panels):
        ax.bar(df.config, df[col], color=list(colors))
        ax.set_title(title, fontsize=10)
        ax.tick_params(axis="x", labelsize=8)
    fig.suptitle("Syntony: LLM inference benchmark", fontsize=14)
    fig.tight_layout()
    path = os.path.join(out_dir, "syntony_benchmark.png")
    fig.savefig(path, dpi=150)
    return path

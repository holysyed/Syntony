import argparse

from .benchmark import run
from .config import BenchConfig
from .report import plot, summarize


def main():
    p = argparse.ArgumentParser(prog="syntony", description=__doc__)
    p.add_argument("--model", default=BenchConfig.model_id)
    p.add_argument("--precisions", nargs="+", default=["fp16", "int8", "int4"],
                   choices=["fp16", "int8", "int4"])
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--ppl-tokens", type=int, default=40_000)
    p.add_argument("--no-cache-off", action="store_true",
                   help="Skip the (slow) KV-cache-OFF runs.")
    p.add_argument("--skip-quality", action="store_true", help="Skip perplexity/accuracy.")
    p.add_argument("--out-dir", default="results")
    a = p.parse_args()

    cfg = BenchConfig(
        model_id=a.model, precisions=a.precisions, max_new_tokens=a.max_new_tokens,
        repeats=a.repeats, ppl_tokens=a.ppl_tokens, skip_quality=a.skip_quality,
        kv_modes=[True] if a.no_cache_off else [True, False], out_dir=a.out_dir,
    )
    df = run(cfg)
    print(summarize(df))
    print("\nChart saved to", plot(df, cfg.out_dir))


if __name__ == "__main__":
    main()

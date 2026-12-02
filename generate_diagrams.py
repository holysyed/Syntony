import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

os.makedirs("diagrams", exist_ok=True)

# -------------------------------------------------------------
# 1. USE CASE DIAGRAM
# -------------------------------------------------------------
def create_use_case_diagram():
    fig, ax = plt.subplots(figsize=(10, 7), dpi=200)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8.5)
    ax.axis("off")

    # Boundary box
    box = patches.FancyBboxPatch((2.4, 0.4), 5.2, 7.6, boxstyle="round,pad=0.2",
                                  edgecolor="#1d3557", facecolor="#f8f9fa", linewidth=2)
    ax.add_patch(box)
    ax.text(5.0, 7.7, "LLM Inference Benchmarking Pipeline (Syntony)", 
            ha="center", va="center", fontsize=12, fontweight="bold", color="#1d3557")

    # Left Actor (ML Engineer)
    ax.plot(0.9, 5.0, 'o', color="#e63946", markersize=16) # head
    ax.plot([0.9, 0.9], [4.1, 4.8], color="#e63946", lw=2.5) # body
    ax.plot([0.5, 1.3], [4.5, 4.5], color="#e63946", lw=2.5) # arms
    ax.plot([0.9, 0.5], [4.1, 3.4], color="#e63946", lw=2.5) # left leg
    ax.plot([0.9, 1.3], [4.1, 3.4], color="#e63946", lw=2.5) # right leg
    ax.text(0.9, 3.0, "ML Engineer /\nEvaluator", ha="center", va="top", fontsize=10, fontweight="bold", color="#1d3557")

    # Right Actor (CUDA Runtime / GPU)
    ax.plot(9.1, 5.0, 's', color="#2a9d8f", markersize=18) # hardware box
    ax.plot([9.1, 9.1], [4.1, 4.8], color="#2a9d8f", lw=2.5)
    ax.plot([8.7, 9.5], [4.5, 4.5], color="#2a9d8f", lw=2.5)
    ax.plot([9.1, 8.7], [4.1, 3.4], color="#2a9d8f", lw=2.5)
    ax.plot([9.1, 9.5], [4.1, 3.4], color="#2a9d8f", lw=2.5)
    ax.text(9.1, 3.0, "NVIDIA GPU /\nCUDA Runtime", ha="center", va="top", fontsize=10, fontweight="bold", color="#1d3557")

    # Use Cases (Ellipses)
    use_cases = [
        ("UC1: Select Precision (FP16 / INT8 / INT4)", 7.0, True, True),
        ("UC2: Toggle KV Cache State (ON / OFF)", 6.1, True, False),
        ("UC3: Allocate / Unload Model Weights", 5.2, False, True),
        ("UC4: Execute Autoregressive Greedy Decode", 4.3, True, True),
        ("UC5: Profile VRAM (Weights & Peak Memory)", 3.4, False, True),
        ("UC6: Measure Latency (TTFT & Per-Token ITL)", 2.5, False, True),
        ("UC7: Evaluate Quality (PPL & Factual QA)", 1.6, True, True),
        ("UC8: Export Benchmark CSV & 6-Panel Charts", 0.8, True, False),
    ]

    for text, y, connect_left, connect_right in use_cases:
        ellipse = patches.Ellipse((5.0, y), 4.2, 0.65, edgecolor="#457b9d", facecolor="#e2eafc", linewidth=1.5)
        ax.add_patch(ellipse)
        ax.text(5.0, y, text, ha="center", va="center", fontsize=8.5, fontweight="semibold", color="#0b2545")
        if connect_left:
            ax.plot([1.3, 2.9], [4.5, y], color="#e63946", lw=1.2, linestyle="-")
        if connect_right:
            ax.plot([7.1, 8.7], [y, 4.5], color="#2a9d8f", lw=1.2, linestyle="-")

    plt.tight_layout()
    path = "diagrams/use_case_diagram.png"
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print("Created:", path)

# -------------------------------------------------------------
# 2. SEQUENCE DIAGRAM
# -------------------------------------------------------------
def create_sequence_diagram():
    fig, ax = plt.subplots(figsize=(11, 7.5), dpi=200)
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 10.5)
    ax.axis("off")

    lifelines = [
        ("ML Evaluator", 1.0, "#e63946"),
        ("CLI Runner\n(benchmark.py)", 3.0, "#457b9d"),
        ("Model Loader\n(loader.py)", 5.0, "#1d3557"),
        ("Inference Engine\n(engine.py)", 7.0, "#2a9d8f"),
        ("Qwen2.5 Model", 9.0, "#e76f51"),
        ("CUDA Runtime\n(torch.cuda)", 10.4, "#264653"),
    ]

    # Draw header boxes & lifelines
    for name, x, color in lifelines:
        box = patches.FancyBboxPatch((x-0.75, 9.4), 1.5, 0.8, boxstyle="round,pad=0.1",
                                      edgecolor=color, facecolor=color, linewidth=1)
        ax.add_patch(box)
        ax.text(x, 9.8, name, ha="center", va="center", fontsize=8.5, fontweight="bold", color="white")
        ax.plot([x, x], [0.6, 9.4], color="#b0b0b0", linestyle="--", lw=1.2)

    # Sequence Messages
    messages = [
        (1.0, 3.0, 8.8, "1. run(model_id, precisions, kv_modes)", True, False),
        (3.0, 5.0, 8.3, "2. load(model_id, precision [FP16/INT8/INT4])", True, False),
        (5.0, 9.0, 7.8, "3. from_pretrained(device_map='cuda:0', bnb_config)", True, False),
        (3.0, 10.4, 7.3, "4. vram_gb() -> query weights memory", True, False),
        (3.0, 7.0, 6.7, "5. generate(model, prompt, use_cache=True/False)", True, False),
        (7.0, 10.4, 6.2, "6. torch.cuda.synchronize() & start timer", True, False),
        (7.0, 9.0, 5.7, "7. forward(input_ids) [Prefill Phase]", True, False),
        (7.0, 10.4, 5.2, "8. sync() -> calculate TTFT (Time To First Token)", True, False),
        (7.0, 9.0, 4.6, "9. forward(token, past_kv) vs forward(full_seq) [Decode]", True, False),
        (7.0, 10.4, 4.1, "10. sync() -> record per-token ITL (Inter-Token Latency)", True, False),
        (3.0, 10.4, 3.5, "11. peak_vram_gb() -> record max memory", True, False),
        (3.0, 9.0, 2.9, "12. perplexity() on WikiText-2 & factual_accuracy()", True, False),
        (3.0, 5.0, 2.3, "13. unload(model) & empty_cache()", True, False),
        (3.0, 1.0, 1.6, "14. Export results.csv & syntony_benchmark.png", False, True),
    ]

    for x1, x2, y, label, forward, dashed in messages:
        style = "--" if dashed else "-"
        arr = "->" if forward else "<-"
        ax.annotate("", xy=(x2, y), xytext=(x1, y),
                    arrowprops=dict(arrowstyle="->", color="#1d3557", lw=1.3, linestyle=style))
        mid_x = (x1 + x2) / 2
        ax.text(mid_x, y + 0.16, label, ha="center", va="bottom", fontsize=7.2, fontweight="semibold", color="#1d3557")

    plt.tight_layout()
    path = "diagrams/sequence_diagram.png"
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print("Created:", path)

# -------------------------------------------------------------
# 3. CLASS DIAGRAM
# -------------------------------------------------------------
def create_class_diagram():
    fig, ax = plt.subplots(figsize=(10.5, 7.5), dpi=200)
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 9.5)
    ax.axis("off")

    classes = [
        # (name, x, y, w, h, fields, methods)
        ("BenchConfig", 0.5, 5.8, 3.1, 3.2, 
         ["+ model_id: str", "+ precisions: List[str]", "+ kv_modes: List[bool]", 
          "+ max_new_tokens: int", "+ repeats: int", "+ ppl_tokens: int", "+ skip_quality: bool", "+ out_dir: str"],
         []),
        ("GenResult", 4.1, 6.2, 2.9, 2.8,
         ["+ text: str", "+ new_tokens: int", "+ ttft_s: float", "+ itl_s: List[float]", "+ total_s: float"],
         ["+ tokens_per_sec() : float"]),
        ("ModelLoader", 7.5, 6.2, 3.1, 2.8,
         ["- bnb_config: BitsAndBytesConfig"],
         ["+ load(model_id, prec) : tuple", "+ unload(model) : void"]),
        ("InferenceEngine", 4.1, 2.2, 3.1, 2.8,
         [],
         ["+ build_inputs(tok, prompt, dev)", "+ generate(m, tok, p, max_tok, use_cache)", "+ _sync() : void"]),
        ("MetricsProfiler", 0.5, 1.8, 3.1, 3.2,
         [],
         ["+ vram_gb() : float", "+ peak_vram_gb() : float", "+ reset_peak() : void",
          "+ kv_cache_gb(m, seq_len) : float", "+ perplexity(m, tok) : float", "+ factual_accuracy(m, tok) : float"]),
        ("ReportGenerator", 7.5, 2.2, 3.1, 2.6,
         [],
         ["+ summarize(df: DataFrame) : str", "+ plot(df: DataFrame, out_dir: str) : str"]),
    ]

    for name, x, y, w, h, fields, methods in classes:
        # Outer box
        rect = patches.Rectangle((x, y), w, h, edgecolor="#1d3557", facecolor="#f8f9fa", linewidth=1.5)
        ax.add_patch(rect)
        # Header box
        header = patches.Rectangle((x, y + h - 0.5), w, 0.5, edgecolor="#1d3557", facecolor="#1d3557", linewidth=1.5)
        ax.add_patch(header)
        ax.text(x + w/2, y + h - 0.25, name, ha="center", va="center", fontsize=9.5, fontweight="bold", color="white")

        curr_y = y + h - 0.75
        for f in fields:
            ax.text(x + 0.15, curr_y, f, ha="left", va="center", fontsize=7.2, color="#2b2d42")
            curr_y -= 0.28
        
        if fields and methods:
            ax.plot([x, x + w], [curr_y + 0.1, curr_y + 0.1], color="#8d99ae", lw=0.8)
            curr_y -= 0.15

        for m in methods:
            ax.text(x + 0.15, curr_y, m, ha="left", va="center", fontsize=7.2, fontweight="medium", color="#1d3557")
            curr_y -= 0.28

    # Associations
    ax.annotate("", xy=(4.1, 7.5), xytext=(3.6, 7.5), arrowprops=dict(arrowstyle="->", color="#457b9d", lw=1.5))
    ax.text(3.85, 7.7, "creates", ha="center", fontsize=7.5, color="#457b9d")

    ax.annotate("", xy=(5.5, 5.0), xytext=(5.5, 6.2), arrowprops=dict(arrowstyle="->", color="#457b9d", lw=1.5))
    ax.text(5.8, 5.6, "instantiates", ha="left", fontsize=7.5, color="#457b9d")

    ax.annotate("", xy=(7.5, 7.5), xytext=(7.0, 7.5), arrowprops=dict(arrowstyle="->", color="#457b9d", lw=1.5))
    ax.text(7.25, 7.7, "loads into", ha="center", fontsize=7.5, color="#457b9d")

    ax.annotate("", xy=(3.6, 3.5), xytext=(4.1, 3.5), arrowprops=dict(arrowstyle="->", color="#457b9d", lw=1.5))
    ax.text(3.85, 3.7, "profiles", ha="center", fontsize=7.5, color="#457b9d")

    ax.annotate("", xy=(7.5, 3.5), xytext=(7.2, 3.5), arrowprops=dict(arrowstyle="->", color="#457b9d", lw=1.5))
    ax.text(7.35, 3.7, "formats", ha="center", fontsize=7.5, color="#457b9d")

    plt.tight_layout()
    path = "diagrams/class_diagram.png"
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print("Created:", path)

# -------------------------------------------------------------
# 4. ACTIVITY DIAGRAM
# -------------------------------------------------------------
def create_activity_diagram():
    fig, ax = plt.subplots(figsize=(10.5, 8.5), dpi=200)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10.5)
    ax.axis("off")

    # Start Node
    ax.plot(5.0, 10.0, 'o', color="#1d3557", markersize=14)
    ax.text(5.0, 10.25, "Start Benchmark", ha="center", fontsize=8.5, fontweight="bold", color="#1d3557")

    activities = [
        (5.0, 9.2, "Initialize BenchConfig & Parse CLI Args", 4.0, 0.55),
        (5.0, 8.3, "For Each Precision: FP16 -> INT8 -> INT4", 4.0, 0.55),
        (5.0, 7.4, "Load Model Weights with BitsAndBytes (GPU:0)", 4.2, 0.55),
        (5.0, 6.5, "Evaluate Perplexity (WikiText-2) & Factual QA", 4.2, 0.55),
        (5.0, 5.5, "For Each KV Cache Mode: ON vs OFF", 3.8, 0.55),
        (5.0, 4.6, "Run Warmup Iteration & Reset CUDA Peak Memory", 4.2, 0.55),
        (5.0, 3.6, "Execute Prefill Phase -> Sync CUDA -> Record TTFT", 4.4, 0.55),
        (5.0, 2.6, "Autoregressive Decoding Loop -> Record Per-Token ITL", 4.5, 0.55),
        (5.0, 1.7, "Unload Model & Clear PyTorch Cache (empty_cache)", 4.4, 0.55),
        (5.0, 0.8, "Export results.csv & Render 6-Panel Charts", 4.2, 0.55),
    ]

    prev_y = 10.0
    for x, y, label, w, h in activities:
        box = patches.FancyBboxPatch((x - w/2, y - h/2), w, h, boxstyle="round,pad=0.15",
                                      edgecolor="#2a9d8f", facecolor="#e8f5e9", linewidth=1.5)
        ax.add_patch(box)
        ax.text(x, y, label, ha="center", va="center", fontsize=8, fontweight="semibold", color="#1b4332")
        # Arrow from previous
        ax.annotate("", xy=(x, y + h/2), xytext=(x, prev_y - 0.15 if prev_y == 10.0 else prev_y - 0.28),
                    arrowprops=dict(arrowstyle="->", color="#1d3557", lw=1.3))
        prev_y = y

    # End Node
    ax.annotate("", xy=(5.0, 0.22), xytext=(5.0, 0.8 - 0.28), arrowprops=dict(arrowstyle="->", color="#1d3557", lw=1.3))
    ax.plot(5.0, 0.18, 'o', color="#1d3557", markersize=15)
    ax.plot(5.0, 0.18, 'o', color="white", markersize=9)
    ax.plot(5.0, 0.18, 'o', color="#1d3557", markersize=6)
    ax.text(5.0, -0.05, "Benchmark Completed", ha="center", fontsize=8, fontweight="bold", color="#1d3557")

    plt.tight_layout()
    path = "diagrams/activity_diagram.png"
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print("Created:", path)

if __name__ == "__main__":
    create_use_case_diagram()
    create_sequence_diagram()
    create_class_diagram()
    create_activity_diagram()

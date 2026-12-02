# Performance Optimization and Benchmarking of LLM Inference Using Quantization and KV Caching

[![Python](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.11%20%2B%20cu128-ee4c2c.svg)](https://pytorch.org/)
[![CUDA](https://img.shields.io/badge/CUDA-12.8%20%2F%20sm__120-76b900.svg)](https://developer.nvidia.com/cuda-toolkit)
[![Architecture](https://img.shields.io/badge/Architecture-Blackwell%20RTX%205050-green.svg)](https://www.nvidia.com/)
[![Institution](https://img.shields.io/badge/Institution-Methodist%20College%20of%20Engg%20%26%20Tech-orange.svg)](https://methodist.edu.in/)

A research and benchmarking pipeline (**Syntony**) developed to systematically quantify and optimize Large Language Model (LLM) autoregressive inference on resource-constrained consumer GPUs (specifically the **NVIDIA GeForce RTX 5050 Laptop GPU**, Blackwell architecture).

## Project documents

- [Syntony Part 7 (PDF)](docs/Syntony-Part-7.pdf)
- [Syntony Part 7 (editable Word document)](docs/Syntony-Part-7.docx) — modified after the PDF, so it may include later edits.
- [LLM inference report (PDF)](docs/Syntony-inference-report.pdf)
- [Project presentation](Performance_Optimization_LLM_Inference_Final.pptx)

## How the program works

Syntony downloads a Hugging Face causal language model and loads it on a CUDA GPU in FP16, INT8, or INT4 precision. It runs a fixed collection of prompts with KV caching enabled and disabled, recording memory use, generation speed, time to first token, and time between tokens. By default it also measures perplexity on WikiText-2 and checks a small set of factual questions. The results are saved as CSV and JSON, with a chart for comparison.

Quantization reduces the precision of model weights and can lower memory requirements. KV caching keeps intermediate attention values during generation to reduce repeated computation. Both techniques can affect speed and memory differently depending on the model, hardware and workload.

### Advantages

- Compares multiple precision and cache settings through one repeatable command.
- Records latency, throughput, memory, and quality indicators together.
- Produces a table and chart that make experiment results easier to compare.

### Limitations

- Requires a compatible NVIDIA CUDA GPU and sufficient GPU memory. INT8 and INT4 depend on a compatible bitsandbytes installation.
- Downloads model weights and, for the default quality checks, a dataset. The initial run requires internet access and storage.
- Results depend on the selected hardware, software versions, model, prompts, and generated token count.
- The included factual question set is small and perplexity is one quality measure. Neither establishes broad model accuracy.
- The checked-in benchmark results describe a specific experiment and should be reproduced before drawing conclusions for another device.

---

## Academic Project Details
* **Department**: Department of Artificial Intelligence and Machine Learning (AIML)
* **Institution**: Methodist College of Engineering & Technology [Autonomous Institution]
* **Affiliation & Accreditation**: Affiliated to Osmania University & Approved by AICTE | Accredited by NAAC with A+ and NBA
* **Project Team**:
  1. **Mohammed Mubashshir Ali Adeeb** (Roll No: `160724748012`)
  2. **Syed Muzammil Quadri** (Roll No: `160724748039`)
  3. **Syed Aquib Osman** (Roll No: `160724748048`)
* **Project Supervisor**: **Dr. Shahana Tanveer**, Associate Professor, CSE Dept.
* **Project Coordinator**: **P. Hareesh**, Assistant Professor, CSE Dept.

---

## Executive Summary & Motivation
Serving Large Language Models (LLMs) on budget consumer hardware is constrained by:
1. **Severe VRAM Footprints**: Loading weights in 16-bit floating-point (FP16) requires ~2 bytes per parameter, quickly exceeding 6GB–8GB GPU memory limits.
2. **Quadratic Computational Redundancy ($O(N^2)$)**: In standard autoregressive decoding without Key-Value caching, generating token $N$ requires recomputing attention keys and values for all preceding tokens $1 \dots N-1$.

This framework investigates post-training **Weight Quantization** (FP16 $\rightarrow$ INT8 $\rightarrow$ INT4 NF4) paired with **Key-Value (KV) Caching** across a full $3 \times 2$ experimental matrix on an NVIDIA RTX 5050 (8GB VRAM).

```
   User Prompt
        │
        ▼
┌──────────────────┐
│ Small Pretrained │ (Qwen2.5-0.5B / 1.5B / 3B)
│       LLM        │
└─────────┬────────┘
          │
    ┌─────┴──────────────────────────────┐
    ▼                                    ▼
┌───────────────────────────┐  ┌───────────────────────────┐
│       Quantization        │  │         KV Cache          │
│ • FP16 (2.0 B/param)      │  │ • Cache ON  (O(1) decode) │
│ • INT8 (1.0 B/param)      │  │ • Cache OFF (O(N) decode) │
│ • INT4 NF4 (0.5 B/param)  │  │                           │
└─────────────┬─────────────┘  └─────────────┬─────────────┘
              │                              │
              └──────────────┬───────────────┘
                             ▼
               ┌───────────────────────────┐
               │    GPU Inference Engine   │ (NVIDIA RTX 5050 sm_120)
               │    Custom Greedy Loop     │
               └─────────────┬─────────────┘
                             ▼
               ┌───────────────────────────┐
               │    Benchmarking Pipeline  │
               └─────────────┬─────────────┘
                             │
     ┌───────────────────────┼───────────────────────┐
     ▼                       ▼                       ▼
┌───────────────┐     ┌───────────────┐     ┌────────────────┐
│  GPU Memory   │     │ Speed/Latency │     │ Output Quality │
│ • Weights GB  │     │ • Throughput  │     │ • WikiText PPL │
│ • Peak VRAM   │     │ • TTFT & ITL  │     │ • Factual QA % │
└───────────────┘     └───────────────┘     └────────────────┘
```

---

## Key Hardware & Software Environment
* **GPU**: NVIDIA GeForce RTX 5050 Laptop GPU (8,151 MiB GDDR6 VRAM, Blackwell Architecture, Compute Capability `(12, 0) / sm_120`)
* **Driver & CUDA API**: Driver version 621.01 | CUDA 12.8 / 13.5
* **Python Runtime**: Python 3.12.10 (64-bit)
* **Deep Learning Stack**: PyTorch 2.11.0+cu128 (compiled with native `sm_120` kernel support)
* **Quantization Stack**: `bitsandbytes` v0.50.2, Hugging Face `transformers` v5.21+, `accelerate` v1.15+

---

## Repository Structure
```
├── README.md                                          # This documentation
├── requirements.txt                                   # Python dependencies
├── Performance_Optimization_LLM_Inference_Final.pptx   # Final 26-slide presentation deck
├── update_presentation.py                             # Script that generates presentation & diagrams
├── generate_diagrams.py                               # Matplotlib UML diagram rendering suite
├── append_benchmark_chart_slide.py                    # Appends empirical benchmark chart slide
├── diagrams/                                          # Generated high-resolution UML diagrams
│   ├── use_case_diagram.png                           # Slide 15 UML Use Case
│   ├── sequence_diagram.png                           # Slide 16 UML Sequence
│   ├── class_diagram.png                              # Slide 17 UML Class
│   └── activity_diagram.png                           # Slide 18 UML Activity
├── results/                                           # Benchmarking outputs
│   ├── results.csv                                    # Empirical measurements table
│   ├── results.json                                   # JSON export of all runs
│   └── syntony_benchmark.png                          # 6-panel performance chart
└── syntony/                                           # Core python package
    ├── __init__.py                                    # Package initializer
    ├── __main__.py                                    # CLI entrypoint
    ├── config.py                                      # Benchmark configuration & prompts
    ├── loader.py                                      # FP16, INT8 & INT4 model loading
    ├── engine.py                                      # Isolated prefill/decode greedy loop
    ├── metrics.py                                     # VRAM tracking, perplexity & factual QA
    ├── benchmark.py                                   # 6-configuration matrix runner
    └── report.py                                      # Table summarizer & chart generator
```

---

## Empirical Benchmark Results (NVIDIA RTX 5050)
The following numbers were empirically recorded on the target **RTX 5050 Laptop GPU (sm_120)** using `Qwen/Qwen2.5-0.5B-Instruct`:

| Config | Precision | KV Cache | Weights VRAM | Peak VRAM | Throughput | TTFT | Mean ITL | WikiText-2 PPL | Factual Accuracy |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **1** | **FP16 Baseline** | **OFF** | 0.920 GB | 0.992 GB | 12.85 tok/s | 77.22 ms | 82.48 ms | **15.017** | **95.0%** |
| **2** | **FP16 + Cache** | **ON** | 0.920 GB | 0.954 GB | **28.76 tok/s** | **40.72 ms** | **34.60 ms** | **15.017** | **95.0%** |
| **3** | **INT8 Baseline** | **OFF** | 0.597 GB | 0.660 GB | 3.03 tok/s | 295.17 ms | 331.06 ms | 15.012 | 95.0% |
| **4** | **INT8 + Cache** | **ON** | 0.597 GB | 0.622 GB | 3.48 tok/s | 360.62 ms | 285.33 ms | 15.012 | 95.0% |
| **5** | **INT4 Baseline** | **OFF** | **0.435 GB** | 0.499 GB | 8.01 tok/s | 123.02 ms | 125.04 ms | 16.352 | 75.0% |
| **6** | **INT4 + Cache** | **ON** | **0.435 GB** | **0.460 GB** | **10.86 tok/s** | 116.98 ms | **91.28 ms** | 16.352 | 75.0% |

### Core Insights:
1. **The KV Cache Imperative**: Enabling KV Cache produces a **2.24× speedup** in throughput (increasing from 12.85 to 28.76 tokens/sec) and cuts decoding latency by **58.0%** (82.48 ms down to 34.60 ms) by eliminating redundant past-token matrix recalculations.
2. **Memory Compression Ratio**: 4-bit NormalFloat (INT4 NF4) reduces static weights memory by **52.7%** (0.435 GB vs 0.920 GB), providing ample headroom for larger 1.5B–3B parameter models on 8GB consumer hardware.
3. **Precision Integrity**: INT8 matches FP16 perplexity (15.01) with zero degradation; INT4 incurs a slight perplexity shift (+1.33 PPL) while maintaining strong coherence.

---

## Quickstart & Execution Guide

### 1. Prerequisites & Virtual Environment
Ensure you have Python 3.12 installed, then initialize and activate the virtual environment:
```powershell
# Create virtual environment
python -m venv .venv

# Activate virtual environment
.\.venv\Scripts\activate

# Upgrade pip
python -m pip install --upgrade pip
```

### 2. Install PyTorch with CUDA 12.8 (Blackwell sm_120)
```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

### 3. Install Required Dependencies
```powershell
pip install -r requirements.txt python-pptx
```

### 4. Verify GPU & BitsAndBytes Support
```powershell
python -c "import torch; print('GPU:', torch.cuda.get_device_name(0), '| Capability:', torch.cuda.get_device_capability(0))"
python -m bitsandbytes
```
*Expected Capability*: `(12, 0)` for Blackwell RTX 5050.

### 5. Running Benchmarks

#### Quick Smoke Test (Qwen2.5-0.5B):
```powershell
python -m syntony --model Qwen/Qwen2.5-0.5B-Instruct --repeats 1 --max-new-tokens 32 --ppl-tokens 5000
```

#### Full Benchmark Sweep (Qwen2.5-1.5B):
```powershell
python -m syntony --model Qwen/Qwen2.5-1.5B-Instruct
```

#### Skip Slow Cache-OFF Runs:
```powershell
python -m syntony --no-cache-off
```

Outputs are automatically saved to `results/results.csv`, `results/results.json`, and `results/syntony_benchmark.png`.

---

## Updating the College Presentation Deck
To re-generate the presentation (`Performance_Optimization_LLM_Inference_Final.pptx`) with diagrams and benchmark charts:
```powershell
python generate_diagrams.py
python update_presentation.py
python append_benchmark_chart_slide.py
```

### Presentation Slide Outline (26 Slides):
* **Slide 1**: Title, Authors (Adeeb, Muzammil, Aquib), Guide (Dr. Shahana Tanveer), Coordinator (P. Hareesh)
* **Slide 2**: Table of Contents
* **Slide 3**: Abstract & Problem Formulation
* **Slide 4**: Introduction: LLM Autoregressive Mechanics (Prefill vs. Decode)
* **Slide 5**: Problem Statement: Excessive VRAM & Quadratic Recomputation
* **Slide 6**: Project Objectives
* **Slide 7**: Scope of Project (In-Scope vs. Out-of-Scope)
* **Slide 8**: Literature Survey
* **Slide 9**: Related Work (Updated: *LLM.int8()* & *QLoRA NF4*)
* **Slide 10**: Hardware & Software Technology Stack
* **Slide 11**: Proposed 5-Phase Methodology
* **Slide 12**: Advantages and Limitations
* **Slide 13 & 14**: Proposed Architecture Diagram & Section Header
* **Slide 15**: **UML Use Case Diagram** (Actors, Subsystems, Profilers)
* **Slide 16**: **UML Sequence Diagram** (Time-ordered Prefill, Decode, and CUDA sync)
* **Slide 17**: **UML Class Diagram** (`BenchConfig`, `InferenceEngine`, `ModelLoader`, `MetricsProfiler`)
* **Slide 18**: **UML Activity Diagram** (Execution workflow across 6 configurations)
* **Slide 19**: **Procedure & Algorithm** (Pseudocode & Analytical KV Cache Formula)
* **Slide 20**: **Implementation: Hardware Platform & Software Toolchain**
* **Slide 21**: **Implementation: Pipeline Architecture & Modular Structure**
* **Slide 22**: **Empirical Results & Benchmark Matrix** (Real RTX 5050 measurements)
* **Slide 23**: **Project Timeline** (Milestone schedules across 5 months)
* **Slide 24**: **Conclusion & Future Scope**
* **Slide 25**: **PO/PSO & UN Sustainable Development Goals (SDG 9 & SDG 12) Mapped**
* **Slide 26**: **Empirical Benchmark Charts** (6-panel plot on NVIDIA RTX 5050)

---

## References
1. **Dettmers, T., et al. (2022)**. *LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale*. Advances in Neural Information Processing Systems (NeurIPS 2022).
2. **Dettmers, T., et al. (2023)**. *QLoRA: Efficient Finetuning of Quantized LLMs*. NeurIPS 2023.
3. **Kwon, W., et al. (2023)**. *Efficient Memory Management for Large Language Model Serving with PagedAttention*. Proceedings of the ACM SOSP 2023 (vLLM).
4. **Pope, R., et al. (2022)**. *Efficiently Scaling Transformer Inference*. MLSys 2023.

# Bit-Plane Paged Attention (`bitplane-paged-attn`)

**Zero-eviction reversible 2+2 bit-plane physical KV-cache pool and branch-free Dual-Stream Split-KV Triton kernels for GQA and Hybrid Attention LLMs.**

[![CI](https://img.shields.io/github/actions/workflow/status/6Riemann9/bitplane-paged-attn/ci.yml?branch=main&label=CI)](https://github.com/6Riemann9/bitplane-paged-attn/actions/workflows/ci.yml)
![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)
![Python: >=3.11](https://img.shields.io/badge/Python-%3E%3D3.11-blue.svg)
![PyTorch: >=2.8](https://img.shields.io/badge/PyTorch-%3E%3D2.8-ee4c2c.svg)
![Triton: 3.5.1](https://img.shields.io/badge/Triton-3.5.1-27ae60.svg)
![CUDA Arch: Blackwell sm_120](https://img.shields.io/badge/CUDA-Blackwell%20sm__120-76b900.svg)
![GPU Suite: 98/98 Verified on RTX 5070 Ti](https://img.shields.io/badge/GPU%20Suite-98%2F98%20Verified-brightgreen.svg)

> **Language**: **English** · [简体中文](README.zh-CN.md)

---

## Positioning & Scope

Conventional KV-cache quantization schemes lock bit-width statically at write time, whereas long-context decoding exhibits strongly query-dependent page sparsity. In practice, theoretical sparsity often stalls on GPUs due to two systems bottlenecks: **in-loop precision gating causing register spilling and occupancy collapse**, and **per-head GQA page selection fragmenting physical memory access**.

Rather than claiming progressive bit-plane quantization itself as a standalone algorithmic invention, this repository focuses on **hardware-software co-designed MLSys Paged Attention execution**:

1. **Group-Shared Anisotropic Page Ranking Heuristic for GQA**: Ranks physical pages once per KV-head group using per-head zero-centered scores with a soft-max tie-breaker and Page-0 anchoring, empirically validated across 4 heterogeneous long documents via full-tail global Softmax **Attention Mass Recall** and **Oracle Page Recall**.
2. **Branch-Free Dual-Stream Split-KV Kernels & Physical `PagedBitPlaneKVPool`**: Splits the reversible 2+2 bit-plane pool into two zero-branch Triton Split-KV kernels (Hot pages read full 4-bit `Base + Residual`; Warm pages read 2-bit `Base` only; remaining pages incur zero reads), keeping `d=128` kernels at `<= 128 regs/thread` (`4 CTAs/SM`) with zero compile/routing GPU-CPU syncs. Supports out-of-order `block_table`, Prefix Caching (ref-counting + Copy-on-Write + hash unbinding on single-ref mutation), full `attention_mask` semantics (`strict_mask` & left-padding fallback), and concurrency-safe `attach()` / stateless `activate()`.
3. **True End-to-End VRAM Reduction via `BitPlaneDynamicCache`**: Natively implements Hugging Face `transformers` `CacheLayerMixin` and `Cache`, packing completed pages on the fly during prefill/decode while keeping only a bounded full-precision sliding tail (`<= recent_tokens + page_size - 1 = 63 tokens` by default). Automatically adapts to both `Qwen3` (Dense) and `Qwen3.5` (Hybrid) architectures, compressing `Qwen3-4B` KV cache by **3.07×–3.16×** on an **RTX 5070 Ti (15.89 GB WDDM)** and scaling cleanly to **32K** past the `>=24K` native `DynamicCache` VRAM wall.

### Positioning vs. Related Work

| Related Work | Core Focus | Distinction & Scope Here |
| :--- | :--- | :--- |
| **KIVI** (ICML 2024) | Static per-channel K / per-token V low-bit quantization | Decouples write-time storage precision from per-decode adaptive read precision |
| **Quest** (ICML 2024) | Query-aware binary page selection (read / skip) | Adds a progressive **Warm 2-bit Base** tier + unified GQA group routing |
| **KVTuner** (ICML 2025) | Static / offline per-layer mixed precision | Runtime dynamic per-page × per-KV-head precision routing |
| **PM-KVQ** (ICLR 2026) | Progressive mixed-precision KV encoding | Focuses on GPU register-controlled Dual-Stream Split-KV + physical `block_table` paging |
| **Lynx** (2026.07) | Bit-plane splitting for progressive transfer | Focuses on on-chip GQA group routing + branch-free dual Triton execution |
| **ReadKV** (2026.10, `arXiv:2610.11245`) | Query-adaptive progressive KV precision reads | Focuses on GQA anisotropic ranking ablations, branch-free paged Triton kernels, and end-to-end `BitPlaneDynamicCache` VRAM-wall breakthrough |

---

## Architecture Highlights

### 1. Reversible 2+2 Bit-Plane Physical Pool
Each full page (`page_size = 32`) is quantized to unsigned 4-bit integers $q_4 \in \{0, \dots, 15\}$ and losslessly split into high 2-bit **Base Plane** ($q_{\text{base}} \in \{0..3\}$) and low 2-bit **Residual Plane** ($q_{\text{res}} \in \{0..3\}$), packed 4 elements per `uint8`:

$$q_4 = 4 q_{\text{base}} + q_{\text{res}}, \qquad \hat{x}_4 = m + s (4 q_{\text{base}} + q_{\text{res}}), \qquad \hat{x}_2 = m + s (4 q_{\text{base}} + 1.5), \qquad |\hat{x}_4 - \hat{x}_2| \le 1.5 s$$

*(Exact bit-plane reconstruction holds relative to INT4 quantization, not relative to unquantized BF16/FP16.)*

### 2. GQA Group-Shared Anisotropic Page Ranking
Per page center $c_p = k_{\min} + 7.5 s$ and radius $r_p = 7.5 s$, each query head computes an anisotropic score zero-centered across pages to prevent high-norm heads from monopolizing group selection:

$$u(q_g, p) = q_g^\top c_p + \beta \sqrt{\sum_{i=1}^{d} q_{g,i}^2 r_{p,i}^2}, \qquad \tilde{u}_{g,p} = u(q_g, p) - \max_{j} u(q_g, j), \qquad S(p) = \max_{g \in G} \tilde{u}_{g,p} + 10^{-5} \sum_{g \in G} \exp(\tilde{u}_{g,p})$$

*(Note: $u(q, p)$ at $\beta=1.5$ is an empirical ranking heuristic, not a strict $\ell_1$ box upper bound—empirically, strict `box_l1` degrades Oracle Top-15% Page Recall sharply under outlier dimensions.)*

### 3. Branch-Free Dual-Stream Split-KV Pipeline
In-loop `if tier == HOT` gating inflates register usage to `152 regs/thread` (`3 CTAs/SM`). Splitting into dedicated kernels maintains `4 CTAs/SM` at `d=128`:
1. `_paged_anisotropic_score_kernel` (`77 regs`, `6 CTAs/SM`)
2. `_paged_indexed_int4_splitkv_kernel` (`128 regs`, `4 CTAs/SM`) — Hot 15% (4-bit)
3. `_paged_indexed_base2_splitkv_kernel` (`127 regs`, `4 CTAs/SM`) — Warm 35% (2-bit Base only, zero Residual reads)
4. `_paged_dualstream_agg_and_tail_kernel` — online Log-Sum-Exp merge across `Hot + Warm + Full-Precision Tail`

---

## Benchmark Summary (RTX 5070 Ti `sm_120`, PyTorch `2.9.1+cu128`, Triton `3.5.1`)

![Bit-Plane Paged Attention Benchmark](results/triton_benchmark.png)

### Single-Kernel Decode Latency (`float16`, `page_size=32`, `Hot 15% + Warm 35%`, shuffled `block_table`)

| Shape | `cuDNN GQA SDPA` (ms) | `Triton-FP16` (ms) | `Paged Triton-INT4` (ms) | **`Paged Dual35` (ms, Ours)** | vs `Paged INT4` | vs `cuDNN SDPA` | Paged Overhead |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`d=128` (`32Q/8KV`), `B=1, L=64K`** | 0.338 | 0.358 | 0.199 | **0.182** | **1.10×** | **1.86×** | +10.1% |
| **`d=128` (`32Q/8KV`), `B=4, L=32K`** | 0.675 | 0.681 | 0.383 | **0.236** | **1.62×** | **2.86×** | **+0.8%** |
| **`d=128` (`32Q/8KV`), `B=4, L=64K`** | 1.333 | 1.352 | 0.758 | **0.431** | **1.76×** | **3.09×** | **+1.7%** |
| **`d=256` (`16Q/4KV`), `B=1, L=64K`** | N/A | 0.690 | 0.290 | **0.184** | **1.58×** | N/A | +10.0% |
| **`d=256` (`16Q/4KV`), `B=4, L=64K`** | N/A | 1.351 | 0.761 | **0.466** | **1.63×** | N/A | **+1.1%** |

### `Qwen3-4B` (8K–32K) Long-Context RULER & VRAM-Wall Breakthrough

![Batch B Qwen3-4B Long-Context Benchmark](results/long_context_4b.png)

- **RULER Accuracy**: `BitPlane Dual (15+35)` (~`2.12` logical bits/KV-elem) maintains **100%** on `S-NIAH` (8K–32K), **95.8%** on `32K MK-NIAH` (matching full-read `Paged-INT4`), and **100%** on `8K / 16K / 32K Variable Tracking (VT)` where hard-skip `Quest-like (15+0)` drops to `83.3%` at 16K and `66.7%` at 32K.
- **End-to-End VRAM & Throughput (`Qwen3-4B`)**: Compresses CUDA KV memory **3.07×–3.09×** (`B=2, L=8192`: **52.8 tok/s** vs `41.0` for `Paged-INT4` [**1.29×**] and `16.5` for `Native BF16` [**3.19×**]); completes **24K–32K** smoothly inside `~1.48 GB` KV pool where `Native BF16 DynamicCache` hits the WDDM VRAM wall.
- See [README.zh-CN.md](README.zh-CN.md) for the complete Batch A+ / Batch B ablation tables (PTXAS registers, 4-doc Attention Mass Recall, 0.6B/0.8B/4B PPL & KL, and known limitations).

---

## Quick Start

```bash
git clone https://github.com/6Riemann9/bitplane-paged-attn.git
cd bitplane-paged-attn

# Core package + CPU tests & linter
pip install -e ".[dev]"

# Full GPU + Hugging Face + benchmark plotting stack
pip install -e ".[all]"
```

### Verification & Benchmarks

```bash
ruff check src tests
pytest tests/test_bitplane_math.py -v        # CPU-safe math & quantization checks
pytest tests -v                              # Full CUDA/Triton/HF suite (98 tests)
python scripts/smoke_triton_gpu.py           # CUDA / Triton compilation smoke test
python scripts/benchmark_triton_gpu.py       # Batch A+ kernel, PTXAS, Recall & E2E
python scripts/benchmark_long_context_4b.py  # Batch B Qwen3-4B 8K–32K RULER & PPL
```

### Hugging Face `transformers` Integration

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from bitplane_attn import BitPlaneDynamicCache

model_id = "Qwen/Qwen3-0.6B"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda").eval()
inputs = tokenizer("Explain why GQA benefits from shared page routing:", return_tensors="pt").to("cuda")

past_key_values = BitPlaneDynamicCache(
    config=model.config,
    page_size=32,
    recent_tokens=32,
    mode="triton_dualstream",
    hot_ratio=0.15,
    warm_ratio=0.35,
    beta=1.5,
    strict_mask=True,
)

with torch.no_grad(), past_key_values.attach(model):
    out_ids = model.generate(**inputs, max_new_tokens=64, past_key_values=past_key_values, do_sample=False)

print(tokenizer.decode(out_ids[0], skip_special_tokens=True))
print("Pool stats:", past_key_values.memory_stats())
```

---

## Repository Layout

```text
bitplane-paged-attn/
├── pyproject.toml                   # Layered dependencies (core / [hf] / [bench] / [dev] / [all]) & ruff/pytest config
├── README.md / README.zh-CN.md      # Bilingual documentation & full benchmark tables
├── src/bitplane_attn/
│   ├── __init__.py                  # Lazy PEP-562 top-level exports (CPU-safe without Triton/Transformers)
│   ├── quant_bitplane.py            # Reversible 2+2 bit-plane reference quantization & logical read-bit accounting
│   ├── packed_cache.py              # Block-first 4D PagedBitPlaneKVPool, PagedKVBatch, Prefix Caching & CoW
│   ├── kernels/                     # Modular Triton JIT kernel subpackage
│   │   ├── _common.py               # Split-KV heuristics, Split-K reduce, SM cache, variable-tail helper
│   │   ├── stage1_stage2.py         # Two-stage bit-plane & contiguous INT4/FP16 Split-KV baselines
│   │   ├── gated.py                 # Single-pass anchor-gated kernel
│   │   ├── dualstream.py            # Contiguous Dual-Stream (Hot INT4 + Warm Base2) kernels
│   │   └── paged_dualstream.py      # Physical block_table Dual-Stream & Paged-INT4 kernels
│   ├── triton_kernels.py            # Backwards-compatible façade re-exporting all kernel symbols
│   └── hf_cache.py                  # Native transformers BitPlaneDynamicCache (attach / activate / strict_mask)
├── tests/                           # Math identities, Triton numerical parity, paged pool & HF Cache tests
├── scripts/                         # GPU smoke test & Batch A+ / Batch B benchmark scripts
└── results/                         # Raw JSON metrics & optimized benchmark charts
```

# LLM Maxxer

**Big models. Tiny RAM. Pure Rust.**

[![License: Unlicense](https://img.shields.io/badge/license-Unlicense-8cff00.svg)](LICENSE)
[![Landing Page](https://img.shields.io/badge/pages-reterret.github.io%2Fllm--maxxer-22d3ee.svg)](https://reterret.github.io/llm-maxxer/)
[![Pure Rust](https://img.shields.io/badge/pure-Rust%20%2B%20PTX%20JIT-ff6b2b.svg)](Cargo.toml)

A pure-Rust local dense and MoE LLM inference engine tuned for **NVIDIA RTX 5070 (Blackwell `sm_120`, 12 GiB VRAM)** with **unbuffered Direct-NVMe SSD streaming** and a **strictly bounded host RAM ceiling**.

- **Zero `nvcc` / Zero CUDA Toolkit** — dynamically loads `nvcuda.dll` / `libcuda.so.1` and JIT-compiles **40 clean-room PTX kernels** directly in the NVIDIA driver (~779 ms cold start).
- **Zero Python / Zero C++ / Zero `llama.cpp` subprocess** — lean CLI (~1.2 MB release binary, 3 dependencies) **plus** a native pure-Rust desktop app (`crates/lmx-gui`, `eframe`/`egui` — zero Electron, zero WebView2).
- **Tiny Host RAM** — opens GGUF shards with `FILE_FLAG_NO_BUFFERING` / `O_DIRECT` (4 MiB aligned bounce buffer), tracks live process RSS, and caps `BoundedRamPool` to stay under `--ram-cap-mb` (default `512 MiB`).
- **Public Domain** — released freely under [The Unlicense](LICENSE).

---

## Live RTX 5070 Benchmarks

Measured directly on **NVIDIA GeForce RTX 5070 (`sm_120`, 12 GiB GDDR7, 48 SMs, 48 MiB L2)**, AMD Ryzen 9 3900X, **15.92 GiB Host RAM**, Windows 11, release build:

| Model | Disk Size | Placement | Prefill | Decode | VRAM Used | Host RSS / Peak | NVMe Streamed |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| **Nanbeige 4.3 3B Uncensored** (dense looped 22×2 = 44L, `Q4_K_M`) | 2.39 GiB | Full VRAM | 68.8 tok/s | **59.67 tok/s** | 3,848 MiB | 142.6 / 146.2 MiB | 0.42 MiB |
| **Mistral 5 Nano 95B-A7B `pruned148`** (33 GDP + 7 MQA, `IQ2_XXS`/`Q2_K`) | 8.97 GiB | Full VRAM (3,996/3,996 experts) | 42.8 tok/s | **41.09 tok/s** | 10,842 MiB | **273.4 / 289.9 MiB** | 0.38 MiB |
| **Mistral 5 Nano 95B-A7B `pruned256`** (256 experts, exceeds VRAM) | 13.50 GiB | Hybrid (4,030/6,912, **90.7% hit**) | 3.7 tok/s | **15.19 tok/s** | 10,913 MiB | **512.3 / 513.9 MiB** | 1,097.8 MiB (unbuffered) |
| **Muse Glimmer 1.5 30B Uncensored** (52L dense, `IQ3_S`/`IQ4_XS`/`Q5_K`) | 9.91 GiB | Full VRAM + NVMe `token_embd` | 19.1 tok/s | **18.91 tok/s\*** | 11,714 MiB | **215.1 / 219.0 MiB** | 0.07 MiB (unbuffered) |

*\*18.91 tok/s measured with ~10.4 GiB free VRAM (52L = 50.2 ms, lm_head = 3.45 ms); drops under Windows WDDM VRAM pressure (3.4–8.3 tok/s when other apps hold VRAM).*

### Microbenchmarks (`llm-maxxer bench`)

- GDDR7 copy (`64 MiB v4`): **582.0 GB/s**
- Pinned PCIe H2D DMA (`32 MiB`): **13.70 GB/s**
- Direct-NVMe unbuffered read (`4 MiB` bounce buffer): **0.50–1.21 GB/s**
- `GEMV Q6_K (4096×3072)`: **22.0 µs** (**470.3 GB/s** eff.)
- `GEMV Q8_0 (4096×3072)`: **29.4 µs** (**455.4 GB/s** eff.)
- `GEMV Q4_K (4096×3072)`: **17.0 µs** (**417.1 GB/s** eff.)
- `GEMV Q5_K (4096×3072)`: **21.3 µs** (**406.9 GB/s** eff.)
- `GEMV IQ3_S (4096×3072)`: **14.9 µs** (**362.9 GB/s** eff.)
- `GEMV IQ4_XS (4096×3072)`: **19.7 µs** (**339.8 GB/s** eff.)
- `GEMV IQ2_S (4096×3072)`: **13.0 µs** (**312.0 GB/s** eff.)
- `GEMV IQ3_XXS (4096×3072)`: **16.9 µs** (**285.7 GB/s** eff.)
- `GEMV IQ2_XS (4096×3072)`: **14.9 µs** (**244.5 GB/s** eff.)
- `GEMV IQ2_XXS (4096×3072)`: **15.0 µs** (**217.7 GB/s** eff.)
- `GEMV Q2_K (4096×3072)`: **21.3 µs** (**194.5 GB/s** eff.)
- **All 40 PTX kernel oracles PASSED** on RTX 5070 (`llm-maxxer test-kernels`).

---

## Supported Architectures

| Family | GGUF Arch | Details | Status |
| :--- | :--- | :--- | :--- |
| **Mistral 5 Nano (95B-A7B)** | `nemochonk` | 3-stream Hyper-Connections, 33 Gated Delta Product (`r=3`) + 7 MQA (no RoPE), clamped `(16 * tanh(relu(x)/16))^2`, GPU-resident `gdp_gates_f32`, latent MoE + tight packing / Zipf dynamic pool | **Live RTX 5070 verified** (BOS `[1]` matches `llama-server` 5/5 within 0.02–0.05 logits) |
| **Muse Glimmer 1.5 30B Uncensored** | `muse-glimmer` | 52L dense, QK-norm, SWA 2048 + NoPE full layers, sigmoid attention gate, sandwich post-norms (`eps=1e-8`), `logit_scale` + tanh softcap, Direct-NVMe `token_embd`, native `to=self`/`to=user` chat channels | **Live RTX 5070 verified** (coherent reasoning & prose in 215–280 MiB RAM) |
| **Dense & Looped** | `nanbeige`, `llama`, `qwen2`, `qwen3`, `mistral`, `gemma`, `gemma2` | SwiGLU dense runner, GQA, NeoX/interleaved RoPE, multi-loop weight reuse (`num_loops`) | **Live RTX 5070 verified** (`Nanbeige 4.3 3B`) |
| **Qwen4 35B A3B (Official & Uncensored)** | `qwen4exp`, `qwen35moe` | Low-rank HC (no separate `output_norm`), Gated DeltaNet with sigmoid output gate & `1/sqrt(d)` scaling, QSA attention, Direct-NVMe Engram PLE XOR n-gram rolling hash (EOS-safe window), SwiGLU MoE + sigmoid shared expert | **Architecture, spec & kernel verified** (no local GGUF checkpoint present on test machine) |
| **DeepSeek / Qwen / Mixtral MoE** | `deepseek2`, `qwen3moe`, `qwen2moe`, `mixtral`, `lfm2moe` | Sigmoid + score-bias routing, shared experts, leading dense blocks, 3-tier Direct-NVMe streaming (standard GQA; MLA KV compression planned) | **Architecture & unit verified** (no local GGUF checkpoint present on test machine) |

---

## Workspace Layout

- `crates/lmx-core` — 10 quant formats (`F32`, `F16`, `BF16`, `Q4_0`, `Q8_0`, `Q2_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ2_XXS` w/ `IQ2XXS_GRID` & `KSIGNS_IQ2XS`), CPU reference math, RSS probes, `MemoryTierPlan`.
- `crates/lmx-io` — GGUF v2/v3 parser w/ multi-shard discovery, unbuffered `DirectFileReader`, `BoundedRamPool`, SentencePiece & byte-BPE tokenizer + chat templates.
- `crates/lmx-cuda` — Dynamic CUDA Driver API wrapper (`nvcuda.dll`/`libcuda.so.1`), dual streams, 34 clean-room Blackwell `sm_120` PTX kernels (fallback `sm_80`), `VramExpertPool`, GPU benchmarks.
- `crates/lmx-models` — Native runners (`dense`, `nemochonk`, `qwen4exp`, `moe_generic`), sampler, unified `Engine`.
- `crates/lmx-cli` — `doctor`, `bench`, `test-kernels`, `inspect`, `run`, `chat`, `serve` (OpenAI-compatible HTTP API with SSE streaming).
- `crates/lmx-gui` — **`llm-maxxer-desktop`** pure-Rust native GUI (`eframe`/`egui`, glow backend, zero Electron/WebView2): Chat Studio (with collapsible `<think>` / `[THINK]` reasoning + tok/s sparkline), Models & 3-Tier Inspector, OpenAI API Server toggle, and Diagnostics/Bench studio.
- `docs/` — Upgraded GitHub Pages landing page with interactive desktop preview, animated 3-tier dataflow, tabbed terminal outputs, simulator, and Qwen / DeepSeek / Mistral logos.

---

## Quickstart

```bash
git clone https://github.com/reterret/llm-maxxer.git
cd llm-maxxer
cargo build --release --workspace

# Launch the native pure-Rust desktop app (eframe / egui)
./target/release/llm-maxxer-desktop
# (or: cargo run --release -p lmx-gui)

# Inspect GPU & run all 34 clean-room PTX kernel oracles
./target/release/llm-maxxer doctor
./target/release/llm-maxxer test-kernels
./target/release/llm-maxxer bench --file path/to/model.gguf

# Check 3-tier placement plan
./target/release/llm-maxxer inspect model.gguf --vram-mb 10600 --ram-cap-mb 512

# Run generation
./target/release/llm-maxxer run -m model.gguf -p "Hello" --n-predict 64 --ram-cap-mb 512

# Interactive chat
./target/release/llm-maxxer chat -m model.gguf --temp 0.6

# OpenAI-compatible HTTP server (/health, /stats, /v1/models, /v1/chat/completions)
./target/release/llm-maxxer serve -m model.gguf --host 127.0.0.1 --port 8080
```

---

## Quantization Support (15 Formats)

`F32`, `F16`, `BF16`, `Q4_0`, `Q8_0`, `Q2_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`

---

## License

Released into the public domain under **[The Unlicense](LICENSE)**.

Qwen, DeepSeek, Mistral, and Meta logos in `docs/assets/` belong to their respective owners and are used solely to indicate compatible open-weight model families.

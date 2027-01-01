# LLM Maxxer

**Big models. Tiny RAM. Pure Rust.**

[![License: Unlicense](https://img.shields.io/badge/license-Unlicense-8cff00.svg)](LICENSE)
[![Landing Page](https://img.shields.io/badge/pages-reterret.github.io%2Fllm--maxxer-22d3ee.svg)](https://reterret.github.io/llm-maxxer/)
[![Pure Rust](https://img.shields.io/badge/pure-Rust%20%2B%20PTX%20JIT-ff6b2b.svg)](Cargo.toml)

A pure-Rust local dense and MoE LLM inference engine tuned for **NVIDIA RTX 5070 (Blackwell `sm_120`, 12 GiB VRAM)** with **unbuffered Direct-NVMe SSD streaming** and a **strictly bounded host RAM ceiling**.

See [runtime weight streaming](docs/weight-streaming.md) for VRAM/pinned-RAM/direct-SSD pack placement, runner coverage, measured fixture results, and verification limits.

- **Zero `nvcc` / Zero CUDA Toolkit** — dynamically loads `nvcuda.dll` / `libcuda.so.1` and JIT-compiles **135 clean-room Blackwell `sm_120` PTX kernels** directly in the NVIDIA driver (~17 ms cached): INT8 Tensor Core `mma.sync.m16n8k32` MMQ (all 12 quant formats, per-quant tuned `N_CTA`), barrier-free register-only Flash-Decoding (`head_dim = 128`, `f16`/`q8_0`/`q4_0`), SWAR zero-bank-conflict `dp4a` GEMVs, batched prefill norms/RoPE/KV, and CUDA Graphs.
- **Adaptive Speculative Decoding & KV Quantization** — built-in zero-VRAM Prompt Lookup Decoding (PLD) with adaptive batched GPU verification (disable with `--no-spec`), plus `f16` / `q8_0` / `q4_0` KV cache quantization (`--kv`). PLD targets greedy decoding; batch and single-token floating-point reduction order can change output tokens.
- **KV Prefix Reuse** — follow-up chat turns only prefill the tokens that changed. In a 4-turn chat on Nanbeige 4.3 3B (`f16` KV), follow-up prefill drops from `300–950 ms` to `40–44 ms`; try it with `cargo run --release -p lmx-models --example multi_turn -- model.gguf`.
- **Zero Python / Zero C++ / Zero `llama.cpp` subprocess** — lean CLI (~1.2 MB release binary, 3 dependencies) **plus** a native pure-Rust desktop app (`crates/lmx-gui`, `eframe`/`egui` — zero Electron, zero WebView2).
- **Tiny Host RAM** — opens GGUF shards with `FILE_FLAG_NO_BUFFERING` / `O_DIRECT` (4 MiB aligned bounce buffer), tracks live process RSS, and caps `BoundedRamPool` to stay under `--ram-cap-mb` (default `512 MiB`).
- **Public Domain** — released freely under [The Unlicense](LICENSE).

---

## Inference changes on the RTX 5070

The desktop, CLI and API use the same engine.

- **Long replies keep their speed.** Single-token Flash-Decoding (`head_dim = 128`) now splits each head's KV walk across 32 warps instead of 4, so decode no longer falls steadily as the cache fills.
- **The VRAM budget is automatic.** The default (`--vram-mb 0`) is the card's memory minus 384 MiB. The old fixed default of 10,600 MiB made Muse Glimmer 1.5 30B stream weights from SSD on every token.
- **Desktop app.** Icon rail, chat list grouped by date with search, status bar with memory meters, model picker, and a command palette (**Ctrl+K**). **Ctrl+N** new chat, **Ctrl+B** chat list, **Ctrl+I** inspector, **Ctrl+J** canvas, **Ctrl+1–4** pages (**Cmd** on macOS).

- Dense and Muse greedy decoding can verify up to 32 positions per batch when memory permits. Drafts grow after successful matches. Use `--no-spec` for single-token decoding. Batched reductions can change output.
- Recurrent runners reuse state only when the next prompt extends the entire cached token sequence. Edits, shorter prompts and identical prompts reset recurrent state.
- Streaming can place a large output matrix first to reduce the active buffer. Two halves of the existing 4 MiB staging allocation overlap SSD reads with uploads. MoE placement prioritizes matrices used on every step over extra expert cache slots.
- Prompt encoding updates only adjacent merge candidates. Temperature sampling reuses buffers and keeps a shortlist for small top-k values. Tied scores favor lower token IDs, so a fixed seed can produce different text from older builds.

### Before and after

One release run each on an RTX 5070 (Windows), compared with `940d798`: F16 KV, 4,096 context, temperature 0.8, repeat penalty 1.0, each build at its default VRAM budget. Reproduce with `cargo run --release -p lmx-models --example decode_profile -- model.gguf 1536 4096 0.8`.

| Workload | Decode tok/s before → after | Prefill tok/s before → after |
| --- | ---: | ---: |
| Nanbeige 4.3 3B Q4_K_M, 1,536 tokens, whole reply | 64.6 → 99.6 | 624 → 658 |
| same run, first 128 tokens | 95.8 → 102.9 | |
| same run, last 128 tokens | 48.0 → 95.4 | |
| Muse Glimmer 1.5 30B IQ3_S_RCO (32 tokens before, 384 after) | 0.9 → 49.5 | 15.5 → 173 |

Muse read 36,961 MiB from SSD in the old 32-token run and 2.6 MiB in the new 384-token run. It needs about 11.4 GiB of VRAM here, so other GPU-heavy programs can push it back to streaming. Muse single-token decode is limited by memory bandwidth, and sampled replies do not use speculative decoding.

### Earlier comparison

Median tokens/s over three release runs per configuration, compared with `2ad0781` on Windows with an RTX 5070, F16 KV, direct reads and a 512 MiB host cap. Each pair used the same prompt and settings. Prefill excludes tokenization. Model loading is excluded.

| Workload | VRAM budget (MiB) | Context | Prompt / generated tokens | Prefill before → after | Decode before → after |
| --- | ---: | ---: | ---: | ---: | ---: |
| Muse Glimmer 1.5 30B IQ3_S_RCO, number sequence, temperature 0.6 | 10,600 | 1,024 | 133 / 48 | 29.9 → 46.3 | 0.72 → 1.23 |
| Nanbeige 4.3 3B Q4_K_M, paragraph copy, greedy PLD | 10,600 | 2,048 | 118 / 96 | 1,161.1 → 1,132.9 | 247.13 → 342.87 |
| Nanbeige, numbered list, greedy PLD | 10,600 | 2,048 | 31 / 96 | 805.5 → 774.8 | 181.75 → 237.32 |
| Nanbeige, numbered list, temperature 0.6 | 10,600 | 2,048 | 31 / 96 | 802.2 → 802.8 | 97.92 → 102.61 |
| Synthetic wide Qwen3 MoE, greedy, partial expert cache | 1,800 | 64 | 5 / 16 | 86.7 → 90.4 | 106.87 → 150.50 |
| Same synthetic fixture, fully resident | 4,096 | 64 | 5 / 16 | 1,495.5 → 1,519.6 | 1,305.89 → 1,302.61 |

The Muse run still reads hundreds of MiB from SSD per step. Its active buffer fell from 881.7 to 208.7 MiB. The Nanbeige greedy outputs were repetitive, which favors prompt lookup. The fully resident fixture showed little change. Results depend on available VRAM, routing and prompt repetition. No real MoE or recurrent checkpoints were benchmarked in this comparison.

## Earlier RTX 5070 Benchmarks

Measured directly on **NVIDIA GeForce RTX 5070 (`sm_120`, 12 GiB GDDR7, 48 SMs, 48 MiB L2)**, AMD Ryzen 9 3900X, **15.92 GiB Host RAM**, Windows 11, release build:

| Model | Disk Size | Placement | Prefill | Decode | VRAM Used | Host RSS / Peak | NVMe Streamed |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| **Nanbeige 4.3 3B Uncensored** (dense looped 22×2 = 44L, `Q4_K_M`, 438 ctx) | 2.39 GiB | Full VRAM | **1,166.3 tok/s** | **76.87 tok/s** (87.69 Q4 KV) | 3,874 MiB | 155.6 / 155.6 MiB | 1.30 MiB |
| **Nanbeige 4.3 3B Uncensored** (code echo, 107 tok, PLD 30/43) | 2.39 GiB | Full VRAM | **1,111.8 tok/s** | **124.53 tok/s** | 3,874 MiB | 156.2 / 156.2 MiB | 0.94 MiB |
| **Muse Glimmer 1.5 30B Uncensored** (52L dense, `IQ3_S_RCO`, 6 / 430 ctx) | 9.91 GiB | Full VRAM + NVMe `token_embd` | **316.9 tok/s** | **48.40–48.66 tok/s** (40.90 @ 430 ctx) | 11,633 MiB | **227.1 / 228.5 MiB** | 0.20–1.09 MiB |
| **Muse Glimmer 1.5 30B Uncensored** (430 tok repeat, PLD 53/58) | 9.91 GiB | Full VRAM + NVMe `token_embd` | **316.0 tok/s** | **75.00 tok/s\*** | 11,633 MiB | **228.7 / 228.7 MiB** | 1.20 MiB |
| **Mistral 5 Nano 95B-A7B `pruned148`**† (33 GDP + 7 MQA, `IQ2_XXS`/`Q2_K`) | 8.97 GiB | Full VRAM (3,996/3,996 experts) | 42.8 tok/s | **41.09 tok/s** | 10,842 MiB | **273.4 / 289.9 MiB** | 0.38 MiB |
| **Mistral 5 Nano 95B-A7B `pruned256`**† (256 experts, exceeds VRAM) | 13.50 GiB | Hybrid (4,030/6,912, **90.7% hit**) | 3.7 tok/s | **15.19 tok/s** | 10,913 MiB | **512.3 / 513.9 MiB** | 1,097.8 MiB (unbuffered) |

*\*Physics note on single-token decode: an RTX 5070 measures `582.7 GB/s` GDDR7 copy (`672.0 GB/s` theoretical), so single-token (`B=1`) dense decode of `Muse Glimmer 1.5` (`10.19 GB` active weights) is hard-bounded by memory bandwidth at **`57.2 tok/s`** measured (`65.9 tok/s` theoretical). Short single-token decode now hits **`48.40–48.66 tok/s`** (~85% of the copy roof; up from `18.91 tok/s` FP32 baseline). Multi-fold speedups come from Blackwell INT8 Tensor Core MMQ (**`17.0×` faster** Nanbeige prefill: `68.8 → 1,166.3 tok/s`; **`7.2×` faster** Muse Glimmer prefill: `43.9 → 316.9 tok/s`), barrier-free Flash-Decoding (**`2.27×`** long-ctx decode: `18.04 → 40.90 tok/s`), and adaptive Speculative PLD (**`75.00 tok/s`** on Muse Glimmer repeat — breaking past the `B=1` GDDR7 bandwidth wall; output is not guaranteed bit-identical to `--no-spec`).*
*†Prior baseline measurements captured before the Tensor Core / Flash-Decoding / PLD upgrade; checkpoints not present on disk during the latest run.*

### Microbenchmarks (`llm-maxxer bench`, cold `19968×6656`)

- GDDR7 copy (`64 MiB v4`): **582.7 GB/s**
- Pinned PCIe H2D DMA (`32 MiB`): **13.99 GB/s**
- Direct-NVMe unbuffered read (`4 MiB` bounce buffer): **0.50–1.21 GB/s**
- **`B=1` SWAR `dp4a` GEMV (12/12 quant formats, `536.8–617.8 GB/s` eff.):**
  - `Q8_0`: **228.6 µs (617.8 GB/s)** • `Q6_K`: **180.7 µs (603.7 GB/s)** • `IQ3_XXS`: **84.5 µs (602.6 GB/s)** • `IQ2_S`: **71.6 µs (595.2 GB/s)**
  - `Q5_K`: **154.0 µs (593.4 GB/s)** • `IQ4_XS`: **120.6 µs (585.8 GB/s)** • `Q4_0`: **128.7 µs (581.2 GB/s)** • `Q4_K`: **128.7 µs (581.0 GB/s)**
  - `IQ2_XS`: **66.6 µs (577.0 GB/s)** • `Q2_K`: **76.8 µs (567.8 GB/s)** • `IQ2_XXS`: **60.5 µs (566.6 GB/s)** • `IQ3_S`: **106.4 µs (536.8 GB/s)**
- **`B=64` Blackwell INT8 Tensor Core MMQ (`mma.sync.m16n8k32`, per-quant `N_CTA` 16/32/64, up to `4.67×` faster than `dp4a`):**
  - `IQ4_XS`: **572.8 µs** • `Q4_0`: **625.1 µs** • `IQ2_XXS`: **645.8 µs** • `Q4_K`: **666.7 µs** • `Q5_K`: **675.1 µs** • `Q2_K`: **706.8 µs**
  - `IQ3_XXS`: **731.0 µs** • `IQ2_XS`: **786.8 µs** • `Q6_K`: **879.3 µs** • `IQ3_S`: **921.8 µs** • `Q8_0`: **922.6 µs** • `IQ2_S`: **1,122.5 µs**
- **All PTX kernel oracle checks PASSED** on RTX 5070 in **both** Tensor Core (`mmq_*_tc`) and `LMX_NO_TC=1` (`dp4a`) modes (`llm-maxxer test-kernels`, including Flash-Decoding `attn_prefill_batch_{f16,q8_0,q4_0}` at `0.00e0` max error).

---

## Supported Architectures

| Family | GGUF Arch | Details | Status |
| :--- | :--- | :--- | :--- |
| **Mistral 5 Nano (95B-A7B)** | `nemochonk` | 3-stream Hyper-Connections, 33 Gated Delta Product (`r=3`) + 7 MQA (no RoPE), clamped `(16 * tanh(relu(x)/16))^2`, GPU-resident `gdp_gates_f32`, latent MoE + tight packing / Zipf dynamic pool | **Live RTX 5070 verified** (BOS `[1]` matches `llama-server` 5/5 within 0.02–0.05 logits) |
| **Muse Glimmer 1.5 30B Uncensored** | `muse-glimmer` | 52L dense, QK-norm, SWA 2048 + NoPE full layers, sigmoid attention gate, sandwich post-norms (`eps=1e-8`), `logit_scale` + tanh softcap, Direct-NVMe `token_embd`, Tensor Core MMQ + Flash-Decoding `hd128` + SWAR `dp4a` + PLD + CUDA Graphs | **Live RTX 5070 verified** (**316.9 tok/s** prefill, **48.4–48.7 tok/s** short / **75.0 tok/s** repeat PLD, 229 MiB RAM) |
| **Neutrino 2** (original and Uncensored) | `inkling2_loop` | 24L looped hybrid run as 48 layer visits (layers 6–18 three times with gated message feedback), depth attention over earlier blocks, causal depthwise convolutions, 128-expert MoE (top-8), 1024-token sliding window with global layers, NF-quantized matrices with Hadamard rotations and trellis-coded experts, 17 hand-written PTX kernels | **Live RTX 5070 verified on the Uncensored file** (about 40–48 tok/s decode, 42 tok/s prefill, 6 s load, about 5.4 GB of VRAM at 8K context). The original file uses the same format and is not yet tested. |
| **Nemotron Labs Cascade 3 30B A3B** (original and abliterated) | `nemotron_h_moe` | 52-layer hybrid: 23 Mamba-2, 23 128-expert MoE (top-6, routed on the GPU) and 6 attention layers, `<think>` reasoning, hand-written PTX kernels that read the prompt 32 tokens at a time | **Live RTX 5070 verified on both files.** Original: about 230 tok/s decode, 650 tok/s prompt reading, 14 s load, 10.8 GB of total VRAM in use at 8K context. Abliterated: about 140–190 tok/s decode, 600 tok/s prompt reading, 12.1 of 12.2 GB in use. |
| **Dense & Looped** | `nanbeige`, `llama`, `qwen2`, `qwen3`, `mistral`, `gemma`, `gemma2` | SwiGLU dense runner, GQA, NeoX/interleaved RoPE, multi-loop weight reuse (`num_loops`) | **Live RTX 5070 verified** (`Nanbeige 4.3 3B`) |
| **Qwen4 35B A3B (Official & Uncensored)** | `qwen4exp`, `qwen4_exp`, `qwen35moe` | Low-rank HC (no separate `output_norm`), Gated DeltaNet with sigmoid output gate & `1/sqrt(d)` scaling, QSA attention, Direct-NVMe Engram PLE XOR n-gram rolling hash (EOS-safe window), SwiGLU MoE + sigmoid shared expert | **Architecture, spec & kernel verified** (no local GGUF checkpoint present on test machine) |
| **Agnes 3.1 Flash & Pro (Official, Uncensored & similar)** | `qwen4exp`, `agnes_moe`, `agnes_pro`, `agnes` | 48L Flash (56L Pro) hybrid: Gated DeltaNet (grouped `k_heads < v_heads` tiled mapping matching llama.cpp `_LinearAttentionVReorderBase`, fused `attn_qkv_gate` & `ssm_beta_alpha` or split tensors) + QSA full attention with compressed-key indexer past `top_k`, GPU low-rank HC (`output_hc_*` & fused `hc_*_down_inject` or split), Direct-NVMe PLE (`embedding_length_per_layer_input`, `Q4_0`/`IQ4_NL` + optional `.scale`), `nextn_predict_layers` MTP skip, Agnes reasoning chat format (no refusal boilerplate injected on uncensored variants) | **Header, kernel & synthetic verified** (verified against live `Preyazz`, `analogalok` & `Numaro` GGUF headers + RTX 5070 oracles; no real 33 GiB checkpoint downloaded on test machine) |
| **DeepSeek / Qwen / Mixtral MoE** | `deepseek2`, `qwen3moe`, `qwen2moe`, `mixtral`, `lfm2moe` | Sigmoid + score-bias routing, shared experts, leading dense blocks, 3-tier Direct-NVMe streaming (standard GQA; MLA KV compression planned) | **Architecture & unit verified** (no local GGUF checkpoint present on test machine) |
| **Ling 3.3 Flash (BailingMoE V3)** | `bailingmoe3` | **TEXT-ONLY.** 72L hybrid: 63 KDA (recurrent delta-rule, per-key-dim safe gate, separate Q/K/V short convs) + 9 MLA (absorbed latent-space attention, trailing-dim NeoX RoPE for the VL converter layout, head-wise sigmoid gate). MoE: 512 experts, top-8, sigmoid group-limited routing with expert bias, 1 shared expert, routing scale 2.5. First 4 layers dense FFN. 3-tier Direct-NVMe expert streaming. Sparse CSA top-k block selection activates at ≥2052 tokens. | **EXPERIMENTAL — source-derived + synthetic CPU/CUDA oracles only. NO Ling model/GGUF/weights downloaded or tested; no GGUF load, real-model generation, or end-to-end long-context run verified.** Strict primary VL schema; KDA + MoE + dense FFN + absorbed MLA + keep/drop sparse CSA implemented. Vision/image/video and MTP are unsupported. Trunk/output WeightStore tiering is source-implemented with bounded router-bias reads; real placement, memory use, and performance are unverified. See [docs/ling-3.3-bailingmoe3.md](docs/ling-3.3-bailingmoe3.md). |

---

Neutrino 2 is read from the single packed GGUF (`Neutrino-2-packed.gguf` or `Neutrino-2-Uncensored-packed.gguf`). All weights stay in VRAM, so it needs a card with about 6 GB free. The KV cache is always F16, and the prompt is processed one token at a time. Powered by Neutrino, Fermion Research; the model is under the Fermion Community License 1.1.

Cascade 3 is read from a single GGUF: `Nemotron-Labs-Cascade-3-30B-A3B-LayerFit-Q2_0.gguf` (netprojects) or the abliterated `Cascade3-30B-A3B-Abliterated-recipeM-ShimQuant.gguf` (BoldingBuilds). All weights stay in VRAM, so it needs a 12 GB card; the abliterated file leaves only about 100 MB free, so close other GPU-heavy programs before loading it (the automatic VRAM margin is 64 MiB for this architecture instead of 384). These are very low-bit quantizations, so expect occasional slips in exact arithmetic.

---

## Workspace Layout

- `crates/lmx-core` — 15 quant formats (`F32`, `F16`, `BF16`, `Q4_0`, `Q8_0`, `Q2_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS` w/ exact GGML IQ grid & sign LUTs), CPU reference math, RSS probes, `MemoryTierPlan`.
- `crates/lmx-io` — GGUF v2/v3 parser w/ multi-shard discovery, unbuffered `DirectFileReader`, `BoundedRamPool`, SentencePiece & byte-BPE tokenizer + chat templates.
- `crates/lmx-cuda` — Dynamic CUDA Driver API wrapper (`nvcuda.dll`/`libcuda.so.1`), dual streams, **135 clean-room Blackwell `sm_120` PTX kernels** (fallback `sm_80`) including INT8 Tensor Core `mma.sync.m16n8k32` MMQ (`ptx_mma.rs`), batched prefill + barrier-free Flash-Decoding `hd128` (`ptx_batch.rs`), `VramExpertPool`, GPU benchmarks.
- `crates/lmx-models` — Native runners (`dense`, `nemochonk`, `qwen4exp`, `moe_generic`, `neutrino`, `nemotron_h`), sampler, unified `Engine`.
- `crates/lmx-cli` — `doctor`, `bench`, `test-kernels`, `inspect`, `run`, `chat`, `serve` (OpenAI-compatible HTTP API with SSE streaming).
- [LMBot](crates/lmbot/README.md) — native Rust desktop agents with shared files, task handoffs, approval previews and recurring tasks. Connect Chromium, GitHub, GitLab and GitHub Codespaces from **Connections**. Uses the model already loaded in Maxxer.
- `crates/lmx-gui` — **`llm-maxxer-desktop`** pure-Rust native GUI (`eframe`/`egui`, glow backend, zero Electron/WebView2): Chat Studio (with collapsible `<think>` / `[THINK]` reasoning + tok/s sparkline), Models & 3-Tier Inspector, OpenAI API Server toggle, and Diagnostics/Bench studio. Replies render as Markdown, and only visible messages are drawn, so long chats stay smooth.
- `docs/` — Upgraded GitHub Pages landing page with interactive desktop preview, animated 3-tier dataflow, tabbed terminal outputs, simulator, and Mistral / DeepSeek / Qwen / Meta / Ling / NVIDIA / Agnes logos.

---

## Quickstart

```bash
git clone https://github.com/reterret/llm-maxxer.git
cd llm-maxxer
cargo build --release --workspace

# Launch the native pure-Rust desktop app (eframe / egui)
./target/release/llm-maxxer-desktop
# (or: cargo run --release -p lmx-gui)

# Inspect GPU & run all clean-room PTX kernel oracles (135 kernels)
./target/release/llm-maxxer doctor
./target/release/llm-maxxer test-kernels
./target/release/llm-maxxer bench --file path/to/model.gguf

# Check 3-tier placement plan
./target/release/llm-maxxer inspect model.gguf --ram-cap-mb 512   # --vram-mb 0 (default) is automatic

# Run generation
./target/release/llm-maxxer run -m model.gguf -p "Hello" --n-predict 64 --ram-cap-mb 512

# Interactive chat
./target/release/llm-maxxer chat -m model.gguf --temp 0.6

# OpenAI-compatible HTTP server (/health, /stats, /v1/models, /v1/chat/completions)
./target/release/llm-maxxer serve -m model.gguf --host 127.0.0.1 --port 8080

# With the server running, open LMBot from another terminal
./target/release/lmbot --port 8080
```

---

## Quantization Support (15 Formats)

`F32`, `F16`, `BF16`, `Q4_0`, `Q8_0`, `Q2_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`

---

## License

Released into the public domain under **[The Unlicense](LICENSE)**.

Qwen, DeepSeek, Mistral, Meta, Ling, NVIDIA, and Agnes logos in `docs/assets/` belong to their respective owners and are used solely to indicate compatible open-weight model families. The Ling logo comes from InclusionAI's official Ling 3.3 Flash model card, and the Agnes logo comes from Agnes AI's official Agnes 3.1 Flash repository.

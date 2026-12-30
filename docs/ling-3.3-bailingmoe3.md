# Ling 3.3 Flash (BailingMoE V3) — experimental text-only GGUF support

## Status: EXPERIMENTAL / SOURCE-DERIVED — no real-model verification

**No Ling model, GGUF file, checkpoint, or weights were downloaded or tested during development.** Only public configuration, model-card, converter, Python, and C++ runtime source material was used. No Ling GGUF load or generation run has been performed, and no official, uncensored, or abliterated artifact has been obtained.

The implementation passes synthetic CPU reference tests and synthetic RTX kernel oracles. This is **not** evidence of real-artifact compatibility, numerical parity, real memory use, end-to-end long-context behavior, or tokens/second. Those remain unverified.

## Implemented scope

| Component | Status | Verification / limitation |
| :--- | :--- | :--- |
| `bailingmoe3` engine dispatch | Implemented | Strict primary Ling 3.3 Flash VL schema; other generations/layouts are rejected |
| GGUF metadata and tensor validation | Implemented | Required keys, exact primary dimensions/topology, critical tensor names and dimensions are checked before allocation |
| KDA layers (63/72) | Implemented | Separate Q/K/V short convolutions, Q/K L2 norm, converted `exp(A_log)` safe gate, vector-gated delta update, output RMSNorm + sigmoid gate |
| Absorbed MLA attention (9/72) | Implemented | Q LoRA, NoPE absorption, compressed f32 latent/RoPE cache, V up-projection, head-wise sigmoid gate |
| MoE and shared expert | Implemented | Sigmoid group-limited top-8 routing, selection-only expert bias, unbiased normalized weights × 2.5, shared expert, per-layer SwiGLU clamps |
| Dense FFN (first 4 layers) | Implemented | Standard SwiGLU |
| Routed-expert storage | Existing 3-tier pool | `VramExpertPool` + bounded RAM cache + Direct-NVMe; no forced 16-slot minimum |
| CSA sparse block selection | Implemented, synthetic-tested only | Complete-block pooling, top-512 selection at 2052+, incomplete-tail retention, and keep/drop masked attention; no real-artifact or end-to-end long-context run |
| Ling trunk weight tiering | **Not implemented in this branch** | Non-expert Ling trunk weights and persistent state are still loaded resident; real memory use is unverified |
| MLA/indexer KV quantization | Not applied | MLA and indexer caches are f32; the requested KV quant option does not quantize them |
| MTP / NextN | Not loaded | Explicitly outside the supported scope |
| Vision encoder / image / video | **Unsupported** | Vision tensors are rejected at load |

## Verification actually performed

The following commands were run on an NVIDIA GeForce RTX 5070 (`sm_120`) using synthetic data only:

```text
cargo check --workspace
cargo test --workspace
cargo run --release -p llm-maxxer -- test-kernels
cargo run --release -p lmx-models --example ling_kernel_oracle
```

- Host tests: **49 passed, 1 ignored** (29 `lmx-core`, 17 GUI, 3 models/engine).
- The complete driver oracle suite passed, so all generated PTX entries were accepted by `ptxas` and the pre-existing kernels still pass.
- The generated driver module contains **134 PTX entries**, 13 more than the base branch.
- `ling_kernel_oracle` passed **19 synthetic checks**: clamp, KDA gate/state, main trailing NeoX RoPE, indexer leading interleaved RoPE, NoPE extraction, Q assembly/absorption, V projection, compressed-cache store, raw indexer K/gate stores, weighted pool + LayerNorm + RoPE, dense absorbed attention, masked-prefix attention, an extreme `+1e30` dropped logit, an all-dropped row returning zero, and the head gate.
- CPU tests cover the exact activation boundary: 2051 is dense, 2052 activates CSA; at 2052 exactly 512 of 513 complete blocks are selected, and a 2053-token sequence also retains its one-token incomplete tail.
- **Not performed:** a Ling GGUF load, real-weight generation, official/uncensored comparison, end-to-end 2052+ runner test, real memory measurement, long-context performance benchmark, or tokens/second measurement.

The oracle source is `crates/lmx-models/examples/ling_kernel_oracle.rs`; it uses no model artifact or weights.

## CSA boundary and mask semantics

The public `BailingCSAIndexer` returns the full causal mask when:

```text
total_tokens < (index_topk / compression_ratio + 1) * compression_ratio
```

For the primary config, `index_topk=2048` and `compression_ratio=4`, so the threshold is `(512 + 1) * 4 = 2052`. The runner no longer caps context at 2051. Below the boundary it uses dense attention and skips indexer query/weight projections while still building the raw K/gate and complete pooled-block caches needed for a later transition.

At 2052 and above, the runner performs weighted-softmax pooling over complete four-token blocks, LayerNorm + leading interleaved RoPE at each block's first position, ReLU(query·key) head scores weighted by `weights_proj`, top-512 block selection, and retention of the incomplete tail. Query, weights, and pooled keys are downloaded for CPU selection; the resulting keep/drop mask is uploaded to the GPU.

Dropped positions bypass both online-softmax and accumulator updates. This is intentionally **not** an additive `-inf` or large-negative mask: additive masking can produce `exp(-inf - -inf)` NaNs or allow an extreme masked logit to cancel the mask. An all-dropped row returns zero. The validated top-k path normally retains visible blocks and the tail; the all-dropped guard is defense in depth.

This is a correctness baseline, not an optimized long-context implementation. Per-token host/device transfers and f32 cache capacity may limit practical context length and speed; neither has been measured on a real artifact.

## Artifact layout and strict schema

The accepted artifact is the primary **BailingMoeV3VL converter layout**, including:

- 72 layers with the exact 63-KDA/9-MLA pattern (`7,7,7,7,7,7,7,0` repeated nine times).
- Hidden size 4096, 64 heads, KDA head dimension 128 and convolution width 4.
- Q LoRA rank 1536, KV LoRA rank 512, QK NoPE/RoPE widths 128/64, V width 128.
- CSA indexer: 32 heads × 128, top-k 2048, compression/kpool 4, tail selection enabled.
- 512 routed experts, top 8, 8 groups with 4 selected groups, one shared expert, routed/shared FF width 1280, dense FF width 10240, first four dense layers.
- `rope.freq_base=20000000`, `kda.gate_lower_bound=-5`, unscaled RoPE, and M-RoPE sections `[8,12,12,0]`.
- Routed and shared SwiGLU limit 10 on layers 64–71 and no clamp elsewhere.

Critical tensor dimensions are checked before allocation. Notable exact names include `blk.N.ssm_a` (**no `.weight` suffix**) and `blk.N.indexer_compressor_{gate,ape}.weight`. Missing CSA metadata, unsupported scaling, non-primary dimensions, or malformed tensors produce an explicit load error rather than silent fallback math.

The VL converter permutes main Q/K trailing RoPE channels from HF interleaved order to NeoX split-half order. The runner applies NeoX RoPE accordingly. Indexer Q and pooled K retain leading adjacent-pair interleaving. Public `bailingmoe3-mrope.h` notes that text has identical temporal/height/width positions and “comes out the same either way,” so scalar text RoPE is valid for this text-only path.

`attn_k_b` and `attn_v_b` are dequantized to f32 at load because the custom absorbed-projection PTX kernels read f32 elements directly. Passing raw F16/BF16/quantized pointers to those kernels would be invalid.

## Uncensored / abliterated conversions

Support is **metadata-based and unverified**. An uncensored or abliterated conversion is accepted only if it preserves the exact primary VL architecture, converter layout, metadata, tensor names, and dimensions above. The model name or an “uncensored” label is not used to select math. No such conversion was downloaded or tested, and compatibility with every similarly named repository is not claimed.

## Public references

- `inclusionAI/Ling-3.3-flash`: `config.json`, `modeling_bailing_moe_v3_3.py`, and configuration source.
- `XylolabsInc/llama.cpp` branch `ling-3.3` at commit `978f60c9db35850f54c3089c5e3b4d1f9d3ec644`:
  - `src/models/bailingmoe3.cpp` and `bailingmoe3-mrope.h`
  - `src/models/glm5-next.cpp` (`build_kpool_select`)
  - `src/models/llama-arch.cpp` / `llama-arch.h`
  - `conversion/bailingmoe3.py` and the shared conversion base

## Main files

- `crates/lmx-core/src/math.rs` — routing, KDA, MLA, RoPE, clamp, CSA scoring/mask reference math and tests.
- `crates/lmx-cuda/src/ptx.rs` — 13 additional PTX kernels and wrappers.
- `crates/lmx-io/src/gguf.rs` — f32-array metadata helpers.
- `crates/lmx-models/src/bailingmoe3.rs` — strict schema validation and text runner.
- `crates/lmx-models/examples/ling_kernel_oracle.rs` — synthetic RTX numerical oracles.
- `crates/lmx-models/src/engine.rs` — dispatch, reset, context reporting, and f32-cache telemetry.

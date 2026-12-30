# Runtime weight streaming

## Current implementation

`crates/lmx-models/src/weight_stream.rs` is the central owner of registered weight packs. Runners register large tensors while loading, then finalize placement after fixed runner state, scratch, and (for MoE runners) expert-arena allocations exist. `WeightBuf` retains the existing public device-pointer call sites while detached pack metadata allows pointers to be rebound before use.

- Device packs contain raw GGUF bytes for raw-quant matrices and canonical little-endian f32 for tensors registered as f32. Host packs contain canonical f32 metadata for CPU-side consumers and are read through bounded `read_host` operations into caller-provided scratch.
- Pack segments use 256-byte alignment. Uploads and canonical reads use bounded chunks and fixed scratch; they do not read a whole layer with `read_vec_at`. Direct-I/O uses 4-KiB alignment, a bounded 4-MiB bounce buffer, short-read retries, and a Windows request cap of `0xfffff000`.
- Stable resident packs have VRAM-owned allocations. Other packs are preloaded into pinned host allocations when the shared RAM allowance permits, or remain on SSD for direct reads at resolve time. Pinned trunk packs are not placed in the evictable expert `BoundedRamPool`.
- One exact-maximum-device-pack VRAM working buffer serves nonresident device packs. Resolution synchronizes compute before overwriting it and invalidates the previous active-pack marker before a load, so a failed partial load cannot be mistaken for a valid cache hit. A -> B -> A can reload; row-chunked GEMM and a multi-pack working cache are not implemented.
- An indivisible device pack that cannot fit the available working buffer returns an explicit error. Placement performs actual VRAM and RSS checks with reserved headroom. Budget and generation-telemetry paths propagate fallible VRAM/RSS probe failures. Display-only CLI/GUI call sites report `unavailable`, use optional values, or emit JSON `null`; legacy compatibility wrappers fail loudly rather than converting failures to zero.
- Finalization remains unsealed until every placement and budget check succeeds. `resolve_pack`, `read_host`, and resident binding cannot be used after a failed attempt. Retry retains existing tiers without reallocating them, charges only unplaced packs again, and still sizes the working buffer for retained pinned/SSD packs. SSD byte deltas are collected even when an operation returns an error after physical I/O.
- MoE runners request trunk working-room reservation before sizing expert VRAM and assign expert RAM from the remainder after trunk finalization. Existing routed-expert VRAM/RAM/SSD streaming remains in place. Zero dynamic experts produce a true zero-slot pool with no arena, staging buffer, or event; an expert-bearing configuration with no usable VRAM slot fails explicitly rather than exceeding budget. Dense, Muse, GenericMoe, Nemo, Qwen4, Ling BailingMoe3, Engine, WeightStore, expert-pool, and context destruction use `sync_before_drop`: context activation and both stream syncs are attempted, and any failure aborts before field/resource destruction rather than unwinding into CUDA frees.
- `BoundedRamPool` charges vector capacity plus consistent Entry/key/HashMap-bucket overhead on insert, replacement, and eviction; empty entries are rejected. GenericMoe, Nemo, Qwen4, and Ling BailingMoe3 call `can_insert` before allocating an expert blob, so existing entries plus a new blob cannot be admitted beyond remaining capacity.
- Ling BailingMoe3 follows that same order with all fixed KDA/MLA/indexer state, GPU scratch, and host scratch allocated first. Its context-sized CSA query/pooled/score/order/mask buffers are touched before reservation so RSS accounting includes them. Active CSA selection downloads directly into those slices and uses allocation-free score/mask helpers rather than fresh O(max_ctx) temporaries.
- Weight and expert counters reset at the generation boundary. Host-pack counters count read operations, direct-I/O counters count physical driver bytes/operations, and `GenStats.weight_working_vram_mb` reports the active weight working buffer separately. CLI/GUI inspector plans are labeled as idealized estimates; runtime placement is measured at load.

Small norm/control tensors in Dense, Muse, and GenericMoe remain fixed resident and are included in actual VRAM/RSS measurements. Ling instead registers its norms/control tensors as canonical-f32 pack entries, including `wk_b`/`wv_b` for the absorbed PTX kernels; raw GEMM matrices retain their source bytes and QuantType. Fixed f32 loading in the other runners has an explicit 16-MiB per-tensor limit; larger fixed tensors fail instead of allocating an unbounded host vector. Dense and Muse enable CUDA graphs only when all registered packs have stable VRAM addresses, and recheck actual VRAM immediately after graph capture. Streaming mode uses eager execution; Ling has no streamed-pack graph path.

## Runner coverage

| Runner | Current code coverage | Runtime verification limit |
| --- | --- | --- |
| Dense | Large raw trunk/output matrices are pack-managed; small norms/control tensors remain fixed resident. Layer and output packs are resolved and bound before kernel use. | No permitted Dense fixture was available; no Dense runtime or batched streaming comparison is claimed. |
| Muse Glimmer | Large raw trunk/output matrices are pack-managed; small fused norm/control tensors remain fixed resident. Layer and output packs are resolved and bound before kernel use. | No permitted Muse fixture was available; no Muse runtime or batched streaming comparison is claimed. |
| GenericMoe | Trunk/shared/router matrices use device packs; optional router bias uses a host pack and bounded reads. Existing routed-expert pools and direct expert streaming are preserved. | Verified with the existing synthetic wide-MoE fixture in full-VRAM, forced-pinned-RAM, and forced-SSD modes. |
| Ling BailingMoe3 | One raw/canonical-f32 device pack per layer plus output; router bias uses host packs and a reusable bounded scratch. Fixed mutable state and all GPU/host scratch are allocated before reservation; every layer/output pack is resolved and rebound before use. Routed experts stay in the existing pool. | Source implemented; host tests cover checked allocation/alignment and CSA into/wrapper equivalence, and synthetic RTX kernel oracles pass. No Ling GGUF, real tier placement, end-to-end generation, numerical parity, memory use, or long-context behavior was tested. |
| Nemo / Nemochonk | Trunk raw matrices and f32 HC/norm/SSM weights use device packs; router bias uses a host pack with bounded reads. Fixed KV/recurrent state remains resident and is included in load-time budget checks. | No real Nemo checkpoint or permitted Nemo fixture was available; runtime behavior and output equivalence are unverified. |
| Qwen4 / Qwen3.5 MoE | Trunk matrices and GPU f32 norms use device packs. HC, PLE, DeltaNet, and shared-router coefficients use host packs with bounded canonical reads. HC/PLE/download/router workspaces are reusable and touched before finalization; PLE token history is fixed to the n-gram window, and internal router math matches the existing softmax top-k helper. Fixed KV/recurrent/PLE history state remains resident and accounted. | No real Qwen4 checkpoint or permitted Qwen4 fixture was available; runtime behavior, CPU-side memory/performance, and output equivalence are unverified. |

The single-pack working set is intentional: an indivisible pack that cannot fit returns an explicit error, and row-chunked GEMM/multi-pack working caches are not implemented. Fixed mutable state remains stable VRAM outside WeightStore and must fit the measured budget. Qwen4 host-side math is bounded in its weight reads but remains CPU-side. Its internal temporary workspaces and token window no longer grow per token; explicit caller-requested `download_logits()` output and Engine/sampler temporaries are separate activation allocations that rely on reserved RAM headroom rather than individual per-allocation enforcement or WeightStore pack accounting. Qwen4 runtime memory/performance and output equivalence remain unverified without a fixture. **No Ling model, GGUF, checkpoint, or weights were downloaded or tested.** Ling tiering is source-implemented but has no real-artifact placement, end-to-end, numerical-parity, memory, long-context, or performance verification.

## Verification performed on this tree

### Final integrated build and host tests

- `cargo check --workspace --message-format short` — passed.
- `cargo build --workspace --message-format short` — passed.
- `cargo build --release --workspace --message-format short` — passed.
- `cargo test --workspace --message-format short` — **78 passed, 2 ignored, 0 failed** (32 `lmx-core`, 2 `lmx-cuda` plus 1 ignored, 17 GUI plus 1 ignored, 8 `lmx-io`, 19 `lmx-models`; other targets had no tests).
- `cargo test -p lmx-cuda pool::tests::zero_slot_pool_cuda_has_empty_stats_and_safe_operations -- --ignored --exact --nocapture` — **1 passed** on the RTX 5070; empty stats, lookup, both insertion errors, and destruction were exercised with a real zero-slot pool.
- Unit tests cover pack alignment and raw-versus-f32 canonical bytes, exact-fit/one-byte-over placement, indivisible-pack errors, failed-load cache invalidation, sealed finalization/retry demand, SSD deltas on errors, fail-closed RSS and invalid VRAM probes, quant-block/range reads, direct-I/O short-read recovery and physical-I/O accounting, bounded unaligned reads, zero-slot pool geometry/insertion guards, RAM-pool capacity/overhead/replacement/eviction/admission, fixed Qwen4 token-history wraparound, and reusable Qwen4 router equivalence. Ling checked allocation/alignment, reusable scratch, and CSA `*_into` wrapper equivalence also remain in the suite.
- Finalize-retry and invalid-probe tests exercise pure state/validation helpers, not injected CUDA driver failures. The destruction guard's abort-on-activation/sync-error policy was source-reviewed and successful destruction was exercised on the RTX 5070, but the error-path abort was not fault-injected.
- No real Dense, Muse, Nemo, or Qwen4 checkpoint/fixture was available or downloaded, so their runtime placement, output equivalence, memory use, and performance remain unverified. No Ling model, GGUF, checkpoint, or weights were downloaded or loaded in this pass.

### Final RTX and synthetic Ling/kernel verification

- `cargo run --release -p llm-maxxer -- test-kernels` — exit 0 with **116 `[PASS]` lines** and no failure lines on the NVIDIA GeForce RTX 5070 (`sm_120`).
- `cargo run --release -p lmx-models --example ling_kernel_oracle` — **19 synthetic checks passed**, and the driver module contained **134 PTX entries**.
- `cargo run --release -p llm-maxxer -- doctor` — passed; the driver JIT compiled **134 clean-room kernels**.
- A scan of 104 raw-string blocks in `ptx.rs`, `ptx_batch.rs`, and `ptx_mma.rs` found **zero non-ASCII characters**.
- These are synthetic/source-level checks only. No Ling tier placement, end-to-end generation, real memory use, numerical parity, long-context behavior, or performance was verified.

### Final GenericMoe fixture regression

- The existing synthetic fixture `lmx-wide-moe-f16.gguf` was rerun serially with the final release CLI using `--n-predict 2 --ctx 64 --no-spec --json`:

| Mode | Budgets (VRAM/RAM MiB) | Trunk placement | Weight telemetry | Result |
| --- | --- | --- | --- | --- |
| Full VRAM | 4096 / 1280 | 42.0 MiB VRAM, 0 pinned, 0 SSD, 0 active | 14 hits, 0 misses, 0 RAM/SSD loads | rc=0; 128/128 experts in VRAM; 2010.4375 MiB VRAM; 130.2890625 MiB RSS |
| Forced pinned RAM | 1800 / 1280 | 1.0 MiB VRAM, 41.0 MiB pinned, 0 SSD, 20.5 MiB active | 2 hits, 12 misses, 12 RAM loads, 0 SSD loads | rc=0; 75/128 experts in VRAM; 1670.4375 MiB VRAM; 209.69140625 MiB RSS |
| Forced SSD | 1800 / 192 | 1.0 MiB VRAM, 20.5 MiB pinned, 20.5 MiB SSD, 20.5 MiB active | 2 hits, 12 misses, 6 RAM loads, 6 SSD loads; 123.234375 MiB pack SSD reads | rc=0; 75/128 experts in VRAM; 1670.4375 MiB VRAM; 163.7109375 MiB RSS |

The three generated output files were compared with `cmp` and were byte-identical (five bytes `ef bf bd 5a 0a`; SHA-256 `a86379131b2a2a477fefc373e46ef9a281543ca67c5badf553a51e896cfbb133`). Programmatic assertions confirmed final VRAM, RSS, and peak RSS remained within every requested budget. This is an output comparison, not a fresh logit-level bitwise comparison. The forced-SSD run reported 159.3515625 MiB total NVMe-streamed bytes, including non-trunk I/O. No model downloads were performed, and this GenericMoe fixture result is not Ling, Dense, Muse, Nemo, or Qwen4 verification.

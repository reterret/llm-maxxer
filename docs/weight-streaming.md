# Runtime weight streaming

## Current implementation

`crates/lmx-models/src/weight_stream.rs` is the central owner of registered weight packs. Runners register large tensors while loading, then finalize placement after fixed runner state, scratch, and (for MoE runners) expert-arena allocations exist. `WeightBuf` retains the existing public device-pointer call sites while detached pack metadata allows pointers to be rebound before use.

- Device packs contain raw GGUF bytes for raw-quant matrices and canonical little-endian f32 for tensors registered as f32. Host packs contain canonical f32 metadata for CPU-side consumers and are read through bounded `read_host` operations into caller-provided scratch.
- Pack segments use 256-byte alignment. Uploads and canonical reads use bounded chunks and fixed scratch; they do not read a whole layer with `read_vec_at`. Direct-I/O uses 4-KiB alignment, a bounded 4-MiB bounce buffer, short-read retries, and a Windows request cap of `0xfffff000`.
- Stable resident packs have VRAM-owned allocations. Other packs are preloaded into pinned host allocations when the shared RAM allowance permits, or remain on SSD for direct reads at resolve time. Pinned trunk packs are not placed in the evictable expert `BoundedRamPool`.
- One exact-maximum-device-pack VRAM working buffer serves nonresident device packs. Resolution synchronizes compute before overwriting it and invalidates the previous active-pack marker before a load, so a failed partial load cannot be mistaken for a valid cache hit. A -> B -> A can reload; row-chunked GEMM and a multi-pack working cache are not implemented.
- An indivisible device pack that cannot fit the available working buffer returns an explicit error. Placement performs actual VRAM and RSS checks with reserved headroom. Budget enforcement uses the fallible RSS probe; display-only telemetry may use best-effort RSS.
- MoE runners request trunk working-room reservation before sizing expert VRAM and assign expert RAM from the remainder after trunk finalization. Existing routed-expert VRAM/RAM/SSD streaming remains in place. Expert-pool destruction synchronizes DMA and compute before releasing its arena and staging buffer.
- Weight and expert counters reset at the generation boundary. Host-pack counters count read operations, direct-I/O counters count physical driver bytes/operations, and `GenStats.weight_working_vram_mb` reports the active weight working buffer separately. CLI/GUI inspector plans are labeled as idealized estimates; runtime placement is measured at load.

Small norm/control tensors in Dense, Muse, and GenericMoe remain fixed resident and are included in actual VRAM/RSS measurements. Fixed f32 loading has an explicit 16-MiB per-tensor limit; larger fixed tensors fail instead of allocating an unbounded host vector. Dense and Muse enable CUDA graphs only when all registered packs have stable VRAM addresses, and recheck actual VRAM immediately after graph capture. Streaming mode uses eager execution.

## Runner coverage

| Runner | Current code coverage | Runtime verification limit |
| --- | --- | --- |
| Dense | Large raw trunk/output matrices are pack-managed; small norms/control tensors remain fixed resident. Layer and output packs are resolved and bound before kernel use. | No permitted Dense fixture was available; no Dense runtime or batched streaming comparison is claimed. |
| Muse Glimmer | Large raw trunk/output matrices are pack-managed; small fused norm/control tensors remain fixed resident. Layer and output packs are resolved and bound before kernel use. | No permitted Muse fixture was available; no Muse runtime or batched streaming comparison is claimed. |
| GenericMoe | Trunk/shared/router matrices use device packs; optional router bias uses a host pack and bounded reads. Existing routed-expert pools and direct expert streaming are preserved. | Verified with the existing synthetic wide-MoE fixture in full-VRAM, forced-pinned-RAM, and forced-SSD modes. |
| Nemo / Nemochonk | Trunk raw matrices and f32 HC/norm/SSM weights use device packs; router bias uses a host pack with bounded reads. Fixed KV/recurrent state remains resident and is included in load-time budget checks. | No real Nemo checkpoint or permitted Nemo fixture was available; runtime behavior and output equivalence are unverified. |
| Qwen4 / Qwen3.5 MoE | Trunk matrices and GPU f32 norms use device packs. HC, PLE, DeltaNet, and shared-router coefficients use host packs with bounded canonical reads. Existing CPU HC/PLE/DeltaNet math and fixed KV/recurrent/PLE history state remain. | No real Qwen4 checkpoint or permitted Qwen4 fixture was available; runtime behavior, CPU-side memory/performance, and output equivalence are unverified. |

The single-pack working set is intentional. Qwen4 host-side math is bounded in its weight reads but remains CPU-side; this is not a claim that all activation/history allocations or performance characteristics have been runtime-verified. No Ling model or weights were downloaded or tested.

## Verification performed on the final tree

- `cargo build --workspace` — passed.
- `cargo test --workspace` — **45 passed, 1 ignored, 0 failed** (`lmx-core` 12, GUI 17 plus 1 ignored, `lmx-io` 4, `lmx-models` 12).
- Unit tests cover pack alignment and raw-versus-f32 canonical bytes, exact-fit/one-byte-over placement, indivisible-pack errors, failed-load cache invalidation, fail-closed RSS accounting, quant-block/range reads, direct-I/O short-read recovery and physical-I/O accounting, and bounded unaligned reads.
- Existing synthetic fixture `lmx-wide-moe-f16.gguf` was run serially with `--n-predict 2 --ctx 64 --no-spec --json`:

| Mode | Budgets (VRAM/RAM MiB) | Trunk placement | Weight telemetry | Result |
| --- | --- | --- | --- | --- |
| Full VRAM | 4096 / 1280 | 42.0 MiB VRAM, 0 pinned, 0 SSD, 0 active | 14 hits, 0 misses, 0 RAM/SSD loads | rc=0; 128/128 experts in VRAM; 2010.4375 MiB VRAM; 130.5195 MiB RSS |
| Forced pinned RAM | 1800 / 1280 | 1.0 MiB VRAM, 41.0 MiB pinned, 0 SSD, 20.5 MiB active | 2 hits, 12 misses, 12 RAM loads, 0 SSD loads | rc=0; 75/128 experts in VRAM; 1670.4375 MiB VRAM; 210.3359 MiB RSS |
| Forced SSD | 1800 / 192 | 1.0 MiB VRAM, 20.5 MiB pinned, 20.5 MiB SSD, 20.5 MiB active | 2 hits, 12 misses, 6 RAM loads, 6 SSD loads; 123.234375 MiB pack SSD reads | rc=0; 75/128 experts in VRAM; 1670.4375 MiB VRAM; 163.8125 MiB RSS |

The generated stdout was byte-identical in all three modes (`cmp` succeeded), with five bytes `ef bf bd 5a 0a`. This is an output comparison, not a fresh logit-level bitwise comparison. The forced-SSD run also reported 159.3515625 MiB total NVMe-streamed bytes, including non-trunk I/O. No model downloads were performed.

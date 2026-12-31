//! Reports decode speed per block of generated tokens, to show whether it falls as a reply grows.
//!
//! `cargo run --release -p lmx-models --example decode_profile -- model.gguf [n_predict] [max_ctx] [temperature] [kv] [prompt]`

use lmx_core::KvQuant;
use lmx_cuda::{CudaContext, GpuKernels};
use lmx_io::ChatMessage;
use lmx_models::{Engine, RunOptions, SamplerConfig};
use std::time::Instant;

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let model = args.first().ok_or("usage: decode_profile <model.gguf> [n_predict] [max_ctx] [temperature] [kv] [prompt]")?;
    let n_predict = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(1024);
    let max_ctx = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(4096);
    let temperature = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(0.0f32);
    let kv_quant = match args.get(4).map(String::as_str) {
        Some("q8") => KvQuant::Q8_0,
        Some("q4") => KvQuant::Q4_0,
        _ => KvQuant::F16,
    };
    let prompt = args.get(5).cloned().unwrap_or_else(|| {
        "Write a long, detailed tutorial on how operating systems schedule processes.".into()
    });

    let ctx = CudaContext::new(0)?;
    let kernels = GpuKernels::compile(&ctx)?;
    let mut eng = Engine::load(&ctx, &kernels, model, RunOptions { max_ctx, kv_quant, ..Default::default() })?;
    println!("{}", eng.summary());
    let tokens = eng.tokenizer.encode(&eng.tokenizer.format_chat(&[ChatMessage { role: "user".into(), content: prompt }]), true);
    // Penalty 1.0 matches the desktop app and keeps prompt-lookup drafting eligible.
    let sampler = SamplerConfig { temperature, repeat_penalty: 1.0, ..Default::default() };

    const BLOCK: usize = 128;
    let mut count = 0usize;
    let mut mark = Instant::now();
    let (_, st) = eng.generate(&tokens, n_predict, sampler, |_, _| {
        count += 1;
        if count % BLOCK == 0 {
            println!("tokens {:>5}..{:<5} {:>7.1} tok/s", count - BLOCK, count, BLOCK as f64 / mark.elapsed().as_secs_f64());
            mark = Instant::now();
        }
        true
    })?;
    println!(
        "prefill {} tok {:.1} tok/s | decode {} tok {:.1} tok/s | draft {}/{} | VRAM {:.0} MiB | NVMe {:.1} MiB",
        st.prompt_tokens, st.prefill_tok_s, st.generated_tokens, st.decode_tok_s, st.spec_accepted, st.spec_drafted, st.vram_used_mb, st.nvme_streamed_mb
    );
    Ok(())
}

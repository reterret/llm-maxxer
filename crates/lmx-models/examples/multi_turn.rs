//! Measures follow-up-turn latency with and without KV prefix reuse, and checks that greedy output
//! is the same either way.
//!
//! `cargo run --release -p lmx-models --example multi_turn -- model.gguf [n_predict] [max_ctx] [kv]`

use lmx_core::KvQuant;
use lmx_cuda::{CudaContext, GpuKernels};
use lmx_io::ChatMessage;
use lmx_models::{Engine, RunOptions, SamplerConfig};

const TURNS: [&str; 4] = [
    "Explain how a hash map works, including collisions.",
    "Now show a minimal implementation in Rust.",
    "What is the worst-case lookup cost, and why?",
    "Summarise all of that in two sentences.",
];

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let model = args.first().ok_or("usage: multi_turn <model.gguf> [n_predict] [max_ctx] [kv]")?;
    let n_predict = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(200);
    let max_ctx = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(4096);
    let kv_quant = match args.get(3).map(String::as_str) {
        Some("q8") => KvQuant::Q8_0,
        Some("q4") => KvQuant::Q4_0,
        _ => KvQuant::F16,
    };

    let ctx = CudaContext::new(0)?;
    let kernels = GpuKernels::compile(&ctx)?;
    let opts = RunOptions { max_ctx, kv_quant, ..Default::default() };
    let mut eng = Engine::load(&ctx, &kernels, model, opts)?;
    let greedy = SamplerConfig { temperature: 0.0, repeat_penalty: 1.0, ..Default::default() };

    // Script the conversation once so both passes see identical prompts.
    let mut messages: Vec<ChatMessage> = Vec::new();
    let mut prompts = Vec::new();
    let mut with_cache = Vec::new();
    for q in TURNS {
        messages.push(ChatMessage { role: "user".into(), content: q.into() });
        let toks = eng.tokenizer.encode(&eng.tokenizer.format_chat(&messages), true);
        let (text, st) = eng.generate(&toks, n_predict, greedy.clone(), |_, _| true)?;
        messages.push(ChatMessage { role: "assistant".into(), content: text.clone() });
        prompts.push(toks);
        with_cache.push((text, st));
    }

    println!("turn  prompt  cached  prefill(cache)  prefill(full)  speedup  same output");
    for (i, (toks, (text, st))) in prompts.iter().zip(&with_cache).enumerate() {
        eng.reset()?;
        let (full_text, full) = eng.generate(toks, n_predict, greedy.clone(), |_, _| true)?;
        println!(
            "{:>4}  {:>6}  {:>6}  {:>11.1} ms  {:>10.1} ms  {:>6.1}x  {}",
            i + 1,
            toks.len(),
            st.reused_tokens,
            st.prefill_ms,
            full.prefill_ms,
            full.prefill_ms / st.prefill_ms,
            if &full_text == text {
                "yes".to_string()
            } else {
                // Expected on some models: the reused reply was computed token by token, the full
                // prefill in one batch, and float rounding differs between the two.
                let n = full_text.bytes().zip(text.bytes()).take_while(|(a, b)| a == b).count();
                format!("diverges at byte {n} of {}", text.len())
            }
        );
    }
    Ok(())
}

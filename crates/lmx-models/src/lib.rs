pub mod bailingmoe3;
pub mod dense;
pub mod engine;
pub mod moe_generic;
pub mod muse_glimmer;
pub mod nemotron_h;
pub mod nemochonk;
pub mod neutrino;
pub mod qwen4exp;
pub mod sampler;
pub mod weight_stream;

pub use bailingmoe3::BailingMoe3Runner;
pub use dense::BatchLogits;
pub use engine::{resolve_vram_budget_mb, Engine, GenStats, RunOptions};
pub use sampler::{repeat_penalty_pairs, Sampler, SamplerConfig, REPEAT_PENALTY_WINDOW};

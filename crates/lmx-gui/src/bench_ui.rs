//! Headless UI timing: `cargo test --release -p lmx-gui ui_frame_time -- --ignored --nocapture`.
use crate::{LmxApp, MsgRole, UiMessage};
use eframe::egui;
use std::time::Instant;

fn msg(role: MsgRole, content: String) -> UiMessage {
    UiMessage { show_reasoning: false, ..UiMessage::new(role, content) }
}

fn reply(i: usize) -> String {
    let mut s = format!("Step {i} builds on the `HashMap` from before. Each key is hashed into a bucket, and collisions are resolved by probing the next slot until a free one is found.\n\n```rust\n");
    for k in 0..24 {
        s.push_str(&format!("fn insert_{i}_{k}(&mut self, key: &str, value: u64) -> Option<u64> {{ let h = hash(key) % {k}; self.slots[h].replace(value) }} // slot {k}\n"));
    }
    s.push_str("```\n\nLookups follow the same path, so the expected cost stays constant while the load factor is low. ");
    s.push_str(&"Resizing doubles the table and re-inserts every entry, which is amortised over many inserts. ".repeat(4));
    s
}

fn frame(ctx: &egui::Context, app: &mut LmxApp) -> f64 {
    let input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1320.0, 840.0))),
        ..Default::default()
    };
    let t = Instant::now();
    let out = ctx.run(input, |ctx| app.frame(ctx));
    std::hint::black_box(ctx.tessellate(out.shapes, out.pixels_per_point));
    t.elapsed().as_secs_f64() * 1000.0
}

fn report(name: &str, mut v: Vec<f64>) {
    v.sort_by(f64::total_cmp);
    println!("{name:<28} median {:>7.3} ms   p95 {:>7.3} ms", v[v.len() / 2], v[v.len() * 95 / 100]);
}

#[test]
#[ignore]
fn ui_frame_time() {
    // Never touch the real chat history.
    let tmp = std::env::temp_dir().join(format!("lmx-ui-bench-{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    std::env::set_var("LOCALAPPDATA", &tmp);

    let ctx = egui::Context::default();
    let t = Instant::now();
    let mut app = LmxApp::with_ctx(&ctx);
    frame(&ctx, &mut app);
    println!("startup to first frame       {:>7.1} ms", t.elapsed().as_secs_f64() * 1000.0);

    for i in 0..20 {
        app.messages.push(msg(MsgRole::User, format!("Question {i}: how does the table handle collisions?")));
        app.messages.push(msg(MsgRole::Assistant, reply(i)));
    }
    for _ in 0..20 {
        frame(&ctx, &mut app);
    }
    report("idle, 40-message chat", (0..150).map(|_| frame(&ctx, &mut app)).collect());

    app.generating = true;
    let stream = (0..150)
        .map(|k| {
            app.messages.last_mut().unwrap().content.push_str(if k % 12 == 0 { "\n" } else { "token " });
            frame(&ctx, &mut app)
        })
        .collect();
    report("streaming, 40-message chat", stream);
    let _ = std::fs::remove_dir_all(&tmp);
}

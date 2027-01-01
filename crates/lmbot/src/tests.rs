use super::*;
use std::{
    io::{BufRead, BufReader, Read, Write},
    net::TcpListener,
};

fn test_app(name: &str) -> (App, PathBuf) {
    let root = std::env::temp_dir().join(format!("lmbot-{name}-{}-{}", std::process::id(), now()));
    let (store, state) = Store::open(root.clone()).unwrap();
    (App::new(store, state), root)
}

#[test]
fn queue_stop_and_restart() {
    let (mut app, root) = test_app("restart");
    app.drafts.insert(None, "First".into());
    app.send();
    let first = app.current.unwrap();
    app.select(1, None);
    app.drafts.insert(None, "Second".into());
    app.send();
    let second = app.current.unwrap();
    assert_eq!(app.queue, [first, second]);
    app.stop(second);
    assert_eq!(app.queue, [first]);
    drop(app);
    let (store, state) = Store::open(root.clone()).unwrap();
    let app = App::new(store, state);
    assert!(app.queue.is_empty());
    assert!(
        matches!(app.state.task(first).history.last(),Some(Entry::Error(e)) if e.contains("Interrupted"))
    );
    assert!(matches!(app.state.task(second).history.last(),Some(Entry::Error(e)) if e=="Stopped"));
    drop(app);
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn scheduled_job_with_teammate_and_review() {
    let (mut app, root) = test_app("schedule");
    let server = TcpListener::bind("127.0.0.1:0").unwrap();
    app.state.port = server.local_addr().unwrap().port();
    let worker = std::thread::spawn(move || {
        for (i, reply) in [
            r#"{"engine":"llm-maxxer"}"#,
            r#"{"data":[{"id":"test"}]}"#,
            r#"{"tool":"ask","bot":"Scout","question":"Pick a color."}"#,
            "Blue",
            r#"{"tool":"create","name":"color.txt","content":"Blue"}"#,
        ]
        .into_iter()
        .enumerate()
        {
            let (mut s, _) = server.accept().unwrap();
            let mut reader = BufReader::new(&s);
            let mut request = String::new();
            let mut len = 0;
            loop {
                let mut line = String::new();
                assert!(reader.read_line(&mut line).unwrap() > 0);
                if let Some(size) = line.strip_prefix("Content-Length: ") {
                    len = size.trim().parse().unwrap();
                }
                if line == "\r\n" {
                    break;
                }
                request.push_str(&line);
            }
            let mut buf = vec![0; len];
            reader.read_exact(&mut buf).unwrap();
            let body = String::from_utf8(buf).unwrap();
            if i == 3 {
                assert!(body.contains("You are Scout"));
            }
            if i == 4 {
                assert!(body.contains("Blue"));
            }
            let res = if i < 2 {
                reply.to_owned()
            } else {
                assert!(request.starts_with("POST /v1/chat/completions"));
                let chunk = serde_json::json!({"choices":[{"delta":{"content":reply}}]});
                format!("data: {chunk}\n\ndata: [DONE]\n\n")
            };
            write!(s, "HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n{res}").unwrap();
        }
    });
    app.state.routines.push(Routine {
        bot: 0,
        minutes: 60,
        prompt: "Make a file".into(),
        enabled: true,
        next: 0,
    });
    let ctx = Context::default();
    let start = Instant::now();
    loop {
        app.poll(&ctx);
        if app
            .state
            .tasks
            .first()
            .is_some_and(|task| task.pending.is_some())
        {
            break;
        }
        assert!(
            start.elapsed() < Duration::from_secs(6),
            "No review. Status {:?}, error {}",
            app.status,
            app.error
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    worker.join().unwrap();
    assert_eq!(app.state.tasks.len(), 1);
    assert!(app.state.routines[0].next > now());
    assert!(store::list(&app.store.files).unwrap().is_empty());
    let id = app.state.tasks[0].id;
    app.review(id, false);
    assert!(app.state.task(id).pending.is_none());
    assert!(store::list(&app.store.files).unwrap().is_empty());
    app.state.edit(id).pending = Some(store::Proposal {
        name: "approved.txt".into(),
        content: "ok".into(),
    });
    app.review(id, true);
    assert_eq!(store::read(&app.store.files, "approved.txt").unwrap(), "ok");
    assert!(app.state.task(id).pending.is_none());
    drop(app);
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn desktop_keyboard_and_pages() {
    let (mut app, root) = test_app("ui");
    let ctx = Context::default();
    lmx_gui::theme::apply_theme(&ctx);
    let frame = |app: &mut App, events: Vec<egui::Event>, modifiers: egui::Modifiers| {
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(850., 600.),
            )),
            events,
            modifiers,
            ..Default::default()
        };
        let output = ctx.run(input, |ctx| app.render(ctx));
        assert!(!output.shapes.is_empty());
    };
    let none = egui::Modifiers::NONE;
    let shift = egui::Modifiers::SHIFT;
    let enter = |modifiers| egui::Event::Key {
        key: egui::Key::Enter,
        physical_key: None,
        pressed: true,
        repeat: false,
        modifiers,
    };
    frame(&mut app, vec![], none);
    frame(
        &mut app,
        vec![egui::Event::Text("Hello".into()), enter(shift)],
        shift,
    );
    assert!(app.queue.is_empty());
    assert!(app.drafts[&None].contains('\n'));
    frame(&mut app, vec![enter(none)], none);
    assert_eq!(app.queue.len(), 1);
    let id = app.current.unwrap();
    app.stop(id);
    app.state.edit(id).pending = Some(store::Proposal {
        name: "test.md".into(),
        content: "A draft".into(),
    });
    app.state.routines.push(Routine {
        bot: 1,
        minutes: 1440,
        prompt: "Morning briefing".into(),
        enabled: true,
        next: now() + 60,
    });
    app.files = vec!["notes.md".into()];
    for (width, dark) in [(850., false), (1200., true)] {
        ui::apply_style(&ctx, dark);
        for page in [Page::Chat, Page::Files, Page::Routines, Page::Connections] {
            app.page = page;
            for dialog in [
                None,
                Some(Dialog::Bot(Some(0), app.state.bots[0].clone())),
                Some(Dialog::Routine(Some(0), app.state.routines[0].clone())),
                Some(Dialog::Port(8080)),
                Some(Dialog::Preview("notes.md".into(), "Text".into())),
                Some(Dialog::Delete(id)),
            ] {
                app.dialog = dialog;
                let input = egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(width, 600.),
                    )),
                    ..Default::default()
                };
                assert!(!ctx.run(input, |ctx| app.render(ctx)).shapes.is_empty());
            }
        }
    }
    drop(app);
    std::fs::remove_dir_all(root).unwrap();
}

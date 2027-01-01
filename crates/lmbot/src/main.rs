#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
mod agent;
mod browser;
mod client;
mod connections;
mod store;
mod ui;

use agent::{Event, Session};
use client::{Cancel, Result};
use eframe::egui::{self, Context};
use std::{
    collections::{HashMap, VecDeque},
    path::PathBuf,
    sync::mpsc::{self, Receiver},
    time::{Duration, Instant},
};
use store::{now, Bot, Entry, Routine, State, Store};

struct Running {
    approval: Option<connections::Approval>,
    id: u64,
    cancel: Cancel,
    events: Receiver<Event>,
    stream: String,
}

#[derive(Clone, Copy, PartialEq)]
enum Page {
    Connections,
    Chat,
    Files,
    Routines,
}

enum Dialog {
    Bot(Option<usize>, Bot),
    Routine(Option<usize>, Routine),
    Port(u16),
    Preview(String, String),
    Delete(u64),
}

struct App {
    store: Store,
    state: State,
    page: Page,
    selected: usize,
    current: Option<u64>,
    drafts: HashMap<Option<u64>, String>,
    tools: bool,
    dialog: Option<Dialog>,
    status: Result<String>,
    probe: Option<Receiver<Result<String>>>,
    checked: Option<Instant>,
    queue: VecDeque<u64>,
    running: Option<Running>,
    error: String,
    focus: bool,
    files: Vec<String>,
    panel: bool,
    search: String,
}

impl App {
    fn new(store: Store, mut state: State) -> Self {
        // A saved user turn can outlive the process that was running it.
        // Leave a retry button instead of silently replaying the task.
        for task in &mut state.tasks {
            let last = task
                .history
                .iter()
                .rev()
                .find(|e| !matches!(e, Entry::Activity(_)));
            let reviewed = matches!(task.history.last(), Some(Entry::Activity(s)) if s.starts_with("Created ") || s.starts_with("Declined "));
            if task.pending.is_none() && !reviewed && matches!(last, Some(Entry::User(_))) {
                task.history
                    .push(Entry::Error("Interrupted when LMBot closed.".into()));
            }
        }
        Self {
            store,
            state,
            page: Page::Chat,
            selected: 0,
            current: None,
            drafts: HashMap::new(),
            tools: true,
            dialog: None,
            status: Err("Connecting to LLM Maxxer…".into()),
            probe: None,
            checked: None,
            queue: VecDeque::new(),
            running: None,
            error: String::new(),
            focus: true,
            files: vec![],
            panel: true,
            search: String::new(),
        }
    }
    fn save(&mut self) {
        if let Err(e) = self.store.save(&self.state) {
            self.error = format!("Could not save tasks. {e}");
        }
    }
    fn busy(&self, id: u64) -> bool {
        self.running.as_ref().is_some_and(|job| job.id == id) || self.queue.contains(&id)
    }
    fn select(&mut self, bot: usize, id: Option<u64>) {
        self.page = Page::Chat;
        self.selected = bot;
        self.current = id;
        self.tools = id.is_none_or(|id| self.state.task(id).tools);
        self.focus = true;
    }
    fn send(&mut self) {
        if self
            .current
            .is_some_and(|id| self.busy(id) || self.state.task(id).pending.is_some())
        {
            return;
        }
        let text = self
            .drafts
            .entry(self.current)
            .or_default()
            .trim()
            .to_owned();
        if text.is_empty() {
            return;
        }
        if text.len() > 9500 {
            self.error = "Message exceeds 9,500 bytes. Import longer text in Files.".into();
            return;
        }
        self.drafts.remove(&self.current);
        let id = if let Some(id) = self.current {
            let task = self.state.edit(id);
            task.history.push(Entry::User(text));
            task.updated = now();
            task.tools = self.tools;
            id
        } else {
            self.state.create(self.selected, &text, self.tools)
        };
        self.queue.push_back(id);
        self.current = Some(id);
        self.focus = true;
        self.save();
    }
    fn stop(&mut self, id: u64) {
        if self.running.as_ref().is_some_and(|r| r.id == id) {
            self.running.take().unwrap().cancel.stop();
        }
        self.queue.retain(|other| *other != id);
        self.state
            .edit(id)
            .history
            .push(Entry::Error("Stopped".into()));
        self.save();
    }
    fn review(&mut self, id: u64, approved: bool) {
        let task = self.state.edit(id);
        let Some(file) = task.pending.as_ref() else {
            return;
        };
        let message = if approved {
            if let Err(e) = store::create_file(&self.store.files, file) {
                self.error = e;
                return;
            }
            format!("Created {} in Files", file.name)
        } else {
            format!("Declined creation of {}", file.name)
        };
        task.pending = None;
        task.history.push(Entry::Activity(message));
        self.save();
    }
    fn poll(&mut self, ctx: &Context) {
        ctx.request_repaint_after(Duration::from_secs(1));
        if let Some(result) = self.probe.as_ref().and_then(|p| p.try_recv().ok()) {
            self.status = result;
            self.checked = Some(Instant::now());
            self.probe = None;
        }
        if let Some(job) = &mut self.running {
            let id = job.id;
            let name = self.state.bots[self.state.task(id).bot].name.clone();
            let task = self.state.edit(id);
            loop {
                let event = match job.events.try_recv() {
                    Ok(v) => v,
                    Err(mpsc::TryRecvError::Empty) => return,
                    Err(_) => Event::Failed("The worker exited unexpectedly.".into()),
                };
                match event {
                    Event::Permission(request) => {
                        job.approval = Some(request);
                        job.stream.clear();
                        continue;
                    }
                    Event::Live(s) => {
                        job.stream = s;
                        continue;
                    }
                    Event::Log(s) => {
                        job.stream.clear();
                        task.history.push(Entry::Activity(s));
                        continue;
                    }
                    Event::Answer(s) => task.history.push(Entry::Reply(name, s)),
                    Event::Review(file) => task.pending = Some(file),
                    Event::Failed(s) => {
                        task.history.push(Entry::Error(s));
                        self.checked = None;
                    }
                }
                task.updated = now();
                break;
            }
            self.running = None;
            self.save();
        }

        if self.probe.is_some() {
            return;
        }
        if self.checked.is_none_or(|t| {
            t.elapsed().as_secs() >= 30 || (self.status.is_err() && t.elapsed().as_secs() >= 5)
        }) {
            let (tx, rx) = mpsc::channel();
            self.probe = Some(rx);
            let port = self.state.port;
            let ctx = ctx.clone();
            std::thread::spawn(move || {
                let _ = tx.send(client::discover(port));
                ctx.request_repaint();
            });
            return;
        }
        let Ok(model) = &self.status else { return };
        // Both Maxxer servers serialize requests on a single engine.
        // Start at most one overdue routine, skipping missed intervals.
        let id = if let Some(id) = self.queue.pop_front() {
            id
        } else if let Some(r) = self
            .state
            .routines
            .iter_mut()
            .find(|r| r.enabled && r.next <= now())
        {
            r.advance(now());
            let (bot, prompt) = (r.bot, r.prompt.clone());
            let id = self.state.create(bot, &prompt, true);
            self.state
                .edit(id)
                .history
                .insert(0, Entry::Activity("Scheduled run".into()));
            if let Err(e) = self.store.save(&self.state) {
                self.error = e;
                return;
            }
            id
        } else {
            return;
        };
        let model = model.clone();
        let task = self.state.task(id).clone();
        let bots = self.state.bots.clone();
        let port = self.state.port;
        let connections = self.state.connections.clone();
        let root = self.store.files.clone();
        let (tx, events) = mpsc::channel();
        let cancel = Cancel::default();
        self.running = Some(Running {
            approval: None,
            id,
            cancel: cancel.clone(),
            events,
            stream: String::new(),
        });
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let session = Session {
                connections: &connections,
                port,
                model: &model,
                bots: &bots,
                root: &root,
                cancel: &cancel,
            };
            let mut notify = |e| {
                let _ = tx.send(e);
                ctx.request_repaint();
            };
            let outcome = session
                .run(&task, &mut notify)
                .unwrap_or_else(Event::Failed);
            notify(outcome);
        });
    }
}

impl eframe::App for App {
    fn update(&mut self, ctx: &Context, _: &mut eframe::Frame) {
        self.poll(ctx);
        self.render(ctx);
    }
}

fn home() -> Result<PathBuf> {
    if let Some(dir) = std::env::var_os("LMBOT_HOME") {
        return Ok(dir.into());
    }
    std::env::var_os("LOCALAPPDATA")
        .map(|s| PathBuf::from(s).join("LMBot"))
        .or_else(|| std::env::var_os("HOME").map(|s| PathBuf::from(s).join(".lmbot")))
        .ok_or("Set LMBOT_HOME to a writable directory.".into())
}

fn launch() -> Result<()> {
    let (store, mut state) = Store::open(home()?)?;
    if let Some(port) = std::env::args().skip_while(|s| s != "--port").nth(1) {
        state.port = port
            .parse()
            .ok()
            .filter(|n| *n != 0)
            .ok_or("Invalid port")?;
    }
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("LMBot")
            .with_inner_size([1200., 800.])
            .with_min_inner_size([850., 600.])
            .with_icon(ui::window_icon()),
        ..Default::default()
    };
    eframe::run_native(
        "LMBot",
        options,
        Box::new(move |cc| {
            lmx_gui::theme::apply_theme(&cc.egui_ctx);
            ui::apply_style(&cc.egui_ctx, state.dark);
            let mut app = App::new(store, state);
            // Reopen the most recent conversation.
            if let Some(task) = app.state.tasks.iter().max_by_key(|t| (t.updated, t.id)) {
                app.select(task.bot, Some(task.id));
            }
            app.refresh_files();
            Ok(Box::new(app))
        }),
    )
    .map_err(|e| e.to_string())
}
fn main() {
    if let Err(error) = launch() {
        rfd::MessageDialog::new()
            .set_title("LMBot")
            .set_description(error)
            .set_level(rfd::MessageLevel::Error)
            .show();
    }
}

#[cfg(test)]
mod tests;

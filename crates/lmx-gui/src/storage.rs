//! Pure-Rust local chat persistence (`chats.json` in OS app data dir),
//! atomic writes, Markdown export, title derivation, and relative timestamps.

use eframe::egui;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::thread::JoinHandle;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone)]
pub struct SavedMsgStats {
    pub decode_tok_s: f64,
    pub generated_tokens: usize,
    pub rss_mb: f64,
}

#[derive(Debug, Clone)]
pub struct SavedMessage {
    pub role: String, // "user" | "assistant"
    pub content: String,
    pub reasoning: String,
    pub show_reasoning: bool,
    pub cancelled: bool,
    pub stats: Option<SavedMsgStats>,
}

#[derive(Debug, Clone)]
pub struct SavedChat {
    pub id: String,
    pub title: String,
    pub model_name: String,
    pub created_at: u64,
    pub updated_at: u64,
    pub messages: Vec<SavedMessage>,
}

pub fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub fn new_chat_id(seq: u64) -> String {
    let ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    format!("chat-{ms}-{seq}")
}

pub fn chats_file_path() -> Option<PathBuf> {
    #[cfg(windows)]
    {
        if let Some(dir) = std::env::var_os("LOCALAPPDATA") {
            return Some(PathBuf::from(dir).join("llm-maxxer").join("chats.json"));
        }
        std::env::var_os("USERPROFILE")
            .map(|h| PathBuf::from(h).join(".llm-maxxer").join("chats.json"))
    }
    #[cfg(not(windows))]
    {
        if let Some(dir) = std::env::var_os("XDG_DATA_HOME") {
            return Some(PathBuf::from(dir).join("llm-maxxer").join("chats.json"));
        }
        std::env::var_os("HOME")
            .map(|h| PathBuf::from(h).join(".local").join("share").join("llm-maxxer").join("chats.json"))
    }
}

pub fn derive_chat_title(first_user_msg: &str) -> String {
    let collapsed = first_user_msg.split_whitespace().collect::<Vec<_>>().join(" ");
    let trimmed = collapsed.trim();
    if trimmed.is_empty() {
        return "New chat".into();
    }
    if trimmed.chars().count() <= 42 {
        trimmed.to_string()
    } else {
        let head: String = trimmed.chars().take(41).collect();
        format!("{}…", head.trim_end())
    }
}

pub fn format_relative_time(unix_secs: u64, now_secs: u64) -> String {
    if unix_secs == 0 || now_secs < unix_secs {
        return "just now".into();
    }
    let diff = now_secs - unix_secs;
    if diff < 45 {
        "just now".into()
    } else if diff < 3600 {
        format!("{}m ago", diff / 60)
    } else if diff < 86_400 {
        format!("{}h ago", diff / 3600)
    } else if diff < 86_400 * 30 {
        format!("{}d ago", diff / 86_400)
    } else {
        format!("{}mo ago", diff / (86_400 * 30))
    }
}

pub fn chats_to_json(chats: &[SavedChat]) -> Value {
    let arr: Vec<Value> = chats
        .iter()
        .map(|c| {
            let msgs: Vec<Value> = c
                .messages
                .iter()
                .map(|m| {
                    let st = m.stats.as_ref().map(|s| {
                        json!({
                            "decode_tok_s": s.decode_tok_s,
                            "generated_tokens": s.generated_tokens,
                            "rss_mb": s.rss_mb,
                        })
                    });
                    json!({
                        "role": m.role,
                        "content": m.content,
                        "reasoning": m.reasoning,
                        "show_reasoning": m.show_reasoning,
                        "cancelled": m.cancelled,
                        "stats": st,
                    })
                })
                .collect();
            json!({
                "id": c.id,
                "title": c.title,
                "model_name": c.model_name,
                "created_at": c.created_at,
                "updated_at": c.updated_at,
                "messages": msgs,
            })
        })
        .collect();
    json!({ "version": 1, "chats": arr })
}

pub fn chats_from_json(v: &Value) -> Vec<SavedChat> {
    let Some(arr) = v.get("chats").and_then(|x| x.as_array()) else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let id = item.get("id").and_then(|x| x.as_str()).unwrap_or("").to_string();
        if id.is_empty() {
            continue;
        }
        let title = item.get("title").and_then(|x| x.as_str()).unwrap_or("Saved chat").to_string();
        let model_name = item.get("model_name").and_then(|x| x.as_str()).unwrap_or("").to_string();
        let created_at = item.get("created_at").and_then(|x| x.as_u64()).unwrap_or(0);
        let updated_at = item.get("updated_at").and_then(|x| x.as_u64()).unwrap_or(created_at);
        let mut messages = Vec::new();
        if let Some(marr) = item.get("messages").and_then(|x| x.as_array()) {
            for m in marr {
                let role = m.get("role").and_then(|x| x.as_str()).unwrap_or("user").to_string();
                let content = m.get("content").and_then(|x| x.as_str()).unwrap_or("").to_string();
                let reasoning = m.get("reasoning").and_then(|x| x.as_str()).unwrap_or("").to_string();
                let show_reasoning = m.get("show_reasoning").and_then(|x| x.as_bool()).unwrap_or(false);
                let cancelled = m.get("cancelled").and_then(|x| x.as_bool()).unwrap_or(false);
                let stats = m.get("stats").and_then(|sv| {
                    if sv.is_null() {
                        None
                    } else {
                        Some(SavedMsgStats {
                            decode_tok_s: sv.get("decode_tok_s").and_then(|x| x.as_f64()).unwrap_or(0.0),
                            generated_tokens: sv.get("generated_tokens").and_then(|x| x.as_u64()).unwrap_or(0) as usize,
                            rss_mb: sv.get("rss_mb").and_then(|x| x.as_f64()).unwrap_or(0.0),
                        })
                    }
                });
                messages.push(SavedMessage {
                    role,
                    content,
                    reasoning,
                    show_reasoning,
                    cancelled,
                    stats,
                });
            }
        }
        out.push(SavedChat {
            id,
            title,
            model_name,
            created_at,
            updated_at,
            messages,
        });
    }
    out.sort_by(|a, b| b.updated_at.cmp(&a.updated_at));
    out
}

pub fn load_chats_from(path: &Path) -> Vec<SavedChat> {
    let Ok(raw) = std::fs::read_to_string(path) else {
        return Vec::new();
    };
    let clean = raw.trim_start_matches('\u{feff}');
    let Ok(v) = serde_json::from_str::<Value>(clean) else {
        return Vec::new();
    };
    chats_from_json(&v)
}

pub fn save_chats_to(path: &Path, chats: &[SavedChat]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("create dir failed: {e}"))?;
    }
    let body = serde_json::to_string_pretty(&chats_to_json(chats))
        .map_err(|e| format!("serialize chats failed: {e}"))?;
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, body.as_bytes()).map_err(|e| format!("write temp chats failed: {e}"))?;
    // Replaces the old file in one step, so a crash never leaves the user without a history.
    std::fs::rename(&tmp, path).map_err(|e| format!("commit chats failed: {e}"))?;
    Ok(())
}

pub fn load_saved_chats() -> Vec<SavedChat> {
    chats_file_path().map(|p| load_chats_from(&p)).unwrap_or_default()
}

/// Writes the chat history on its own thread so the window never waits for the disk.
pub struct ChatSaver {
    tx: Option<Sender<Vec<SavedChat>>>,
    errors: Receiver<String>,
    join: Option<JoinHandle<()>>,
}

impl ChatSaver {
    pub fn spawn(ctx: egui::Context) -> Self {
        Self::spawn_at(chats_file_path(), move || ctx.request_repaint())
    }

    fn spawn_at(path: Option<PathBuf>, on_error: impl Fn() + Send + 'static) -> Self {
        let (tx, rx) = channel::<Vec<SavedChat>>();
        let (err_tx, errors) = channel();
        let join = std::thread::spawn(move || {
            while let Ok(mut chats) = rx.recv() {
                // Only the newest state matters when several are waiting.
                while let Ok(newer) = rx.try_recv() {
                    chats = newer;
                }
                let result = match &path {
                    Some(p) => save_chats_to(p, &chats),
                    None => Err("could not find the app data folder".into()),
                };
                if let Err(e) = result {
                    let _ = err_tx.send(e);
                    on_error();
                }
            }
        });
        Self { tx: Some(tx), errors, join: Some(join) }
    }

    pub fn save(&self, chats: &[SavedChat]) {
        if let Some(tx) = &self.tx {
            let _ = tx.send(chats.to_vec());
        }
    }

    pub fn take_error(&self) -> Option<String> {
        self.errors.try_recv().ok()
    }
}

/// Finishes any pending write before the app exits.
impl Drop for ChatSaver {
    fn drop(&mut self) {
        self.tx = None;
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

pub fn chat_to_markdown(chat: &SavedChat) -> String {
    let mut md = String::new();
    md.push_str(&format!("# {}\n\n", chat.title));
    if !chat.model_name.is_empty() {
        md.push_str(&format!("_Model: {}_\n\n", chat.model_name));
    }
    for m in &chat.messages {
        let heading = if m.role == "user" { "## User" } else { "## Assistant" };
        md.push_str(&format!("{heading}\n\n"));
        if !m.reasoning.is_empty() {
            md.push_str("<details><summary>Thinking</summary>\n\n");
            md.push_str(m.reasoning.trim());
            md.push_str("\n\n</details>\n\n");
        }
        md.push_str(m.content.trim());
        md.push_str("\n\n");
        if let Some(ref st) = m.stats {
            md.push_str(&format!(
                "> {:.1} tok/s · {} tok · {:.0} MiB RSS\n\n",
                st.decode_tok_s, st.generated_tokens, st.rss_mb
            ));
        }
    }
    md
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrips_chats_json_sorted_newest_first() {
        let chats = vec![
            SavedChat {
                id: "old".into(),
                title: "Older".into(),
                model_name: "Nanbeige".into(),
                created_at: 100,
                updated_at: 150,
                messages: vec![SavedMessage {
                    role: "user".into(),
                    content: "Hello".into(),
                    reasoning: String::new(),
                    show_reasoning: false,
                    cancelled: false,
                    stats: None,
                }],
            },
            SavedChat {
                id: "new".into(),
                title: "Newer".into(),
                model_name: "Muse-Glimmer".into(),
                created_at: 200,
                updated_at: 500,
                messages: vec![SavedMessage {
                    role: "assistant".into(),
                    content: "Hi!".into(),
                    reasoning: "think".into(),
                    show_reasoning: true,
                    cancelled: false,
                    stats: Some(SavedMsgStats {
                        decode_tok_s: 41.2,
                        generated_tokens: 12,
                        rss_mb: 230.0,
                    }),
                }],
            },
        ];
        let v = chats_to_json(&chats);
        let back = chats_from_json(&v);
        assert_eq!(back.len(), 2);
        assert_eq!(back[0].id, "new");
        assert_eq!(back[0].messages[0].reasoning, "think");
        assert_eq!(back[0].messages[0].stats.as_ref().unwrap().generated_tokens, 12);
        assert_eq!(back[1].id, "old");
    }

    #[test]
    fn saver_writes_the_latest_state_before_it_goes_away() {
        let dir = std::env::temp_dir().join(format!("lmx-saver-{}", std::process::id()));
        let path = dir.join("chats.json");
        let saver = ChatSaver::spawn_at(Some(path.clone()), || {});
        for n in 0..50 {
            saver.save(&[SavedChat {
                id: "a".into(),
                title: format!("v{n}"),
                model_name: String::new(),
                created_at: 1,
                updated_at: 1,
                messages: Vec::new(),
            }]);
        }
        drop(saver);
        assert_eq!(load_chats_from(&path)[0].title, "v49");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn derives_titles_and_relative_time() {
        assert_eq!(derive_chat_title("  Hello\n  world!  "), "Hello world!");
        assert_eq!(derive_chat_title(""), "New chat");
        let long = derive_chat_title("Write a fast CUDA PTX kernel for quantized matrix multiplication on RTX 5070");
        assert!(long.ends_with('…'));
        assert!(long.chars().count() <= 42);
        assert_eq!(format_relative_time(100, 110), "just now");
        assert_eq!(format_relative_time(100, 400), "5m ago");
        assert_eq!(format_relative_time(100, 7400), "2h ago");
        assert_eq!(format_relative_time(100, 100 + 86_400 * 3), "3d ago");
    }

    #[test]
    fn exports_markdown_cleanly() {
        let chat = SavedChat {
            id: "c1".into(),
            title: "Rust prime check".into(),
            model_name: "Muse-Glimmer".into(),
            created_at: 1,
            updated_at: 2,
            messages: vec![
                SavedMessage {
                    role: "user".into(),
                    content: "Check prime".into(),
                    reasoning: String::new(),
                    show_reasoning: false,
                    cancelled: false,
                    stats: None,
                },
                SavedMessage {
                    role: "assistant".into(),
                    content: "```rs\nfn is_prime(n: u64) -> bool { n >= 2 }\n```".into(),
                    reasoning: "simple".into(),
                    show_reasoning: false,
                    cancelled: false,
                    stats: Some(SavedMsgStats {
                        decode_tok_s: 40.0,
                        generated_tokens: 18,
                        rss_mb: 240.0,
                    }),
                },
            ],
        };
        let md = chat_to_markdown(&chat);
        assert!(md.contains("# Rust prime check"));
        assert!(md.contains("_Model: Muse-Glimmer_"));
        assert!(md.contains("<details><summary>Thinking</summary>"));
        assert!(md.contains("40.0 tok/s · 18 tok · 240 MiB RSS"));
    }
}

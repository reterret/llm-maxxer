//! The two LLM Maxxer servers use HTTP/1.1, Connection: close and unchunked SSE.
use serde_json::{json, Value};
use std::{
    io::{BufRead, BufReader, Read, Write},
    net::{Ipv4Addr, Shutdown, TcpStream},
    sync::{Arc, Mutex},
    time::Duration,
};

pub type Result<T> = std::result::Result<T, String>;

#[derive(Clone, Default)]
pub struct Cancel(Arc<Mutex<(bool, Option<TcpStream>)>>);

impl Cancel {
    pub fn stop(&self) {
        let mut state = self.0.lock().unwrap();
        state.0 = true;
        if let Some(s) = &state.1 {
            let _ = s.shutdown(Shutdown::Both);
        }
    }
    pub fn stopped(&self) -> bool {
        self.0.lock().unwrap().0
    }
}

fn http(port: u16, path: &str, body: Option<Value>, cancel: &Cancel) -> Result<impl BufRead> {
    let mut s =
        TcpStream::connect_timeout(&(Ipv4Addr::LOCALHOST, port).into(), Duration::from_secs(3))
            .map_err(|_| format!("Start LLM Maxxer’s API server on 127.0.0.1:{port}."))?;
    let mut guard = cancel.0.lock().unwrap();
    if guard.0 {
        return Err("Stopped".into());
    }
    guard.1 = Some(s.try_clone().map_err(|e| e.to_string())?);
    drop(guard);
    let timeout = Duration::from_secs(if body.is_some() { 180 } else { 8 });
    s.set_read_timeout(Some(timeout))
        .map_err(|e| e.to_string())?;
    s.set_write_timeout(Some(timeout))
        .map_err(|e| e.to_string())?;
    let method = if body.is_some() { "POST" } else { "GET" };
    let data = body.map(|v| v.to_string()).unwrap_or_default();
    write!(s,"{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{data}", data.len()).map_err(|e| e.to_string())?;
    let mut input = BufReader::new(s.take(8 * 1024 * 1024));
    let mut status = String::new();
    input.read_line(&mut status).map_err(|e| e.to_string())?;
    loop {
        let mut header = String::new();
        if input.read_line(&mut header).map_err(|e| e.to_string())? == 0 {
            return Err("LLM Maxxer closed the connection.".into());
        }
        if header.trim().is_empty() {
            break;
        }
    }
    if status.split_whitespace().nth(1) != Some("200") {
        let err: Value = serde_json::from_reader(input).unwrap_or_default();
        return Err(format!(
            "{} {}",
            status.trim(),
            err["error"].as_str().unwrap_or("")
        ));
    }
    Ok(input)
}

pub fn discover(port: u16) -> Result<String> {
    let get = |path| -> Result<Value> {
        serde_json::from_reader(http(port, path, None, &Cancel::default())?)
            .map_err(|e| e.to_string())
    };
    if get("/health")?["engine"] != "llm-maxxer" {
        return Err(format!("Port {port} does not belong to LLM Maxxer."));
    }
    get("/v1/models")?["data"][0]["id"]
        .as_str()
        .map(str::to_owned)
        .ok_or_else(|| "Load a model in LLM Maxxer.".into())
}

pub fn generate(
    port: u16,
    model: &str,
    messages: &[Value],
    cancel: &Cancel,
    mut progress: impl FnMut(&str),
) -> Result<String> {
    let body = json!({"model":model,"messages":messages,"stream":true,"temperature":0.0,"max_tokens":1536});
    let stream = http(port, "/v1/chat/completions", Some(body), cancel)?;
    let mut raw = String::new();
    for line in stream.lines() {
        let line = line.map_err(|e| e.to_string())?;
        let Some(data) = line.strip_prefix("data:") else {
            continue;
        };
        if data.trim() == "[DONE]" {
            let text = visible(&raw);
            if text.is_empty() {
                return Err(
                    "No final answer. Try a shorter task or raise the server context size.".into(),
                );
            }
            return Ok(text.to_owned());
        }
        let v: Value = serde_json::from_str(data).map_err(|e| e.to_string())?;
        if let Some(piece) = v["choices"][0]["delta"]["content"].as_str() {
            raw.push_str(piece);
            let text = visible(&raw);
            if !text.is_empty() && !text.starts_with(['{', '<', '[', '\u{60}']) {
                progress(text);
            }
        }
    }
    Err("The generation stream ended early.".into())
}

fn visible(mut s: &str) -> &str {
    for (start, end) in [
        ("<think>", "</think>"),
        ("[THINK]", "[/THINK]"),
        ("<|thought|>", "</|thought|>"),
    ] {
        if let Some((_, tail)) = s.rsplit_once(end) {
            s = tail;
        }
        if s.contains(start) {
            return "";
        }
    }
    s.trim()
}

#[test]
fn reasoning_is_not_a_tool_or_answer() {
    assert_eq!(visible("<think>unfinished"), "");
    assert_eq!(visible("plan</think> answer"), "answer");
    assert_eq!(visible("[THINK]plan[/THINK] yes"), "yes");
}

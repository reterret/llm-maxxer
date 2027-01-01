//! A new headless Chromium profile per turn. Only the accessibility tree and
//! targeted interaction are exposed to the model. No script evaluation API.
use crate::client::Result;
use serde_json::{json, Value};
use std::{
    collections::HashMap,
    fs,
    net::TcpStream,
    path::PathBuf,
    process::{Child, Command, Stdio},
    thread::sleep,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use tungstenite::{Message, WebSocket};
use url::Url;

struct Profile {
    child: Child,
    dir: PathBuf,
}
impl Drop for Profile {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        for _ in 0..8 {
            if fs::remove_dir_all(&self.dir).is_ok() {
                break;
            }
            sleep(Duration::from_millis(100));
        }
    }
}
pub fn executable() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("LMBOT_BROWSER") {
        return Some(path.into());
    }
    [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        "/usr/bin/chromium",
        "/usr/bin/google-chrome",
        "/usr/bin/chromium-browser",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    ]
    .iter()
    .map(PathBuf::from)
    .find(|p| p.is_file())
}
fn launch() -> Result<(Profile, String)> {
    let exe = executable().ok_or("Set LMBOT_BROWSER to your Chromium executable.")?;
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("lmbot-browser-{}-{nonce}", std::process::id()));
    let builder = fs::DirBuilder::new();
    #[cfg(unix)]
    let builder = {
        use std::os::unix::fs::DirBuilderExt;
        let mut builder = builder;
        builder.mode(0o700);
        builder
    };
    builder.create(&dir).map_err(|e| e.to_string())?;
    let child = Command::new(exe)
        .arg(format!("--user-data-dir={}", dir.display()))
        .args([
            "--remote-debugging-port=0",
            "--headless=new",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-extensions",
            "--disable-background-networking",
            "--disable-sync",
            "about:blank",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| {
            let _ = fs::remove_dir(&dir);
            e.to_string()
        })?;
    let mut profile = Profile { child, dir };
    for _ in 0..150 {
        if let Ok(file) = fs::read_to_string(profile.dir.join("DevToolsActivePort")) {
            let mut lines = file.lines();
            if let (Some(port), Some(path)) = (lines.next(), lines.next()) {
                let port = port.parse::<u16>().map_err(|e| e.to_string())?;
                return Ok((profile, format!("ws://127.0.0.1:{port}{path}")));
            }
        }
        if profile.child.try_wait().ok().flatten().is_some() {
            break;
        }
        sleep(Duration::from_millis(100));
    }
    Err("Could not start the dedicated Chromium session.".into())
}

pub struct Browser {
    socket: WebSocket<tungstenite::stream::MaybeTlsStream<TcpStream>>,
    _profile: Profile,
    session: Option<String>,
    seq: u64,
    controls: HashMap<u64, (String, String)>,
    location: String,
}
impl Browser {
    pub fn new() -> Result<Self> {
        let (profile, addr) = launch()?;
        let (socket, _) = tungstenite::connect(addr.as_str()).map_err(|e| e.to_string())?;
        if let tungstenite::stream::MaybeTlsStream::Plain(s) = socket.get_ref() {
            let timeout = Some(Duration::from_secs(20));
            s.set_read_timeout(timeout).map_err(|e| e.to_string())?;
            s.set_write_timeout(timeout).map_err(|e| e.to_string())?;
        }
        let mut me = Self {
            socket,
            _profile: profile,
            session: None,
            seq: 0,
            controls: HashMap::new(),
            location: String::new(),
        };
        me.call("Browser.setDownloadBehavior", json!({"behavior":"deny"}))?;
        let targets = me.call("Target.getTargets", json!({}))?;
        let page = targets["targetInfos"]
            .as_array()
            .and_then(|ts| {
                ts.iter()
                    .find(|t| t["type"] == "page" && t["url"] == "about:blank")
            })
            .ok_or("No blank tab.")?;
        let reply = me.call(
            "Target.attachToTarget",
            json!({"targetId":page["targetId"],"flatten":true}),
        )?;
        me.session = Some(
            reply["sessionId"]
                .as_str()
                .ok_or("No browser session.")?
                .into(),
        );
        me.call("DOM.enable", json!({}))?;
        Ok(me)
    }
    fn call(&mut self, method: &str, params: Value) -> Result<Value> {
        self.seq += 1;
        let mut msg = json!({"id":self.seq,"method":method,"params":params});
        if let Some(s) = &self.session {
            msg["sessionId"] = json!(s);
        }
        self.socket
            .send(Message::Text(msg.to_string().into()))
            .map_err(|e| e.to_string())?;
        let start = Instant::now();
        while start.elapsed() < Duration::from_secs(30) {
            let Message::Text(s) = self.socket.read().map_err(|e| e.to_string())? else {
                continue;
            };
            let mut v: Value = serde_json::from_str(&s).map_err(|e| e.to_string())?;
            if v["id"] != self.seq {
                continue;
            }
            if let Some(err) = v.get("error") {
                return Err(format!("{method} failed: {}", err["message"]));
            }
            return Ok(v["result"].take());
        }
        Err("Chromium timed out.".into())
    }
    fn location(&mut self) -> Result<String> {
        let tree = self.call("Page.getFrameTree", json!({}))?;
        let s = tree["frameTree"]["frame"]["url"]
            .as_str()
            .ok_or("No current page.")?;
        checked_url(s)
    }
    pub fn open(&mut self, url: &str) -> Result<String> {
        let url = checked_url(url)?;
        self.controls.clear();
        let response = self.call("Page.navigate", json!({"url":url}))?;
        if let Some(s) = response["errorText"].as_str() {
            return Err(s.into());
        }
        self.snapshot()
    }
    fn snapshot(&mut self) -> Result<String> {
        sleep(Duration::from_millis(700));
        self.location = self.location()?;
        self.controls.clear();
        let mut out = format!("Page {}\n", self.location);
        let tree = self.call("Accessibility.getFullAXTree", json!({}))?;
        for n in tree["nodes"].as_array().ok_or("No page contents.")? {
            if n["ignored"] == true {
                continue;
            }
            let role = n["role"]["value"].as_str().unwrap_or("");
            let name = n["name"]["value"].as_str().unwrap_or("").trim();
            if matches!(role, "button" | "link" | "textbox" | "searchbox") {
                if let Some(id) = n["backendDOMNodeId"].as_u64() {
                    self.controls.insert(id, (role.into(), name.into()));
                    out.push_str(&format!("[{id}] {role} {name}\n"));
                }
            } else if matches!(role, "StaticText" | "heading") && !name.is_empty() {
                out.push_str(name);
                out.push('\n');
            }
            if out.len() > 12000 {
                break;
            }
        }
        Ok(out)
    }
    pub fn describe(&self, id: u64, text: Option<&str>) -> Result<String> {
        let (role, name) = self.controls.get(&id).ok_or("Unknown browser control.")?;
        if text.is_some() != matches!(role.as_str(), "searchbox" | "textbox") {
            return Err("Wrong control type.".into());
        }
        let action = match text {
            Some(value) => format!("Insert {value:?} into"),
            None => "Activate".into(),
        };
        Ok(format!(
            "{action} {role} {name:?} (#{id}) on {:?}",
            self.location
        ))
    }
    pub fn interact(&mut self, id: u64, text: Option<&str>) -> Result<String> {
        self.describe(id, text)?;
        if self.location()? != self.location {
            return Err("The page changed while awaiting approval.".into());
        }
        let node = json!({"backendNodeId":id});
        let detail = self.call("DOM.describeNode", node.clone())?;
        let attrs = detail["node"]["attributes"]
            .as_array()
            .ok_or("Missing control attributes.")?;
        if attrs
            .chunks_exact(2)
            .any(|a| a[0] == "type" && matches!(a[1].as_str(), Some("password" | "file")))
        {
            return Err("Password and file fields are unsupported.".into());
        }
        if let Some(t) = text {
            self.call("DOM.focus", node)?;
            self.call("Input.insertText", json!({"text":t}))?;
        } else {
            self.call("DOM.scrollIntoViewIfNeeded", node.clone())?;
            let layout = self.call("DOM.getBoxModel", node)?;
            let coord = |i: usize| {
                layout["model"]["border"][i]
                    .as_f64()
                    .ok_or("Control is hidden.")
            };
            let x = ((coord(0)? + coord(4)?) / 2.) as i64;
            let y = ((coord(1)? + coord(5)?) / 2.) as i64;
            let hit = self.call("DOM.getNodeForLocation", json!({"x":x,"y":y}))?;
            if hit["backendNodeId"] != id {
                return Err("The control is covered or has moved.".into());
            }
            for kind in ["mousePressed", "mouseReleased"] {
                self.call(
                    "Input.dispatchMouseEvent",
                    json!({"type":kind,"button":"left","x":x,"y":y,"clickCount":1}),
                )?;
            }
        }
        self.snapshot()
    }
}

pub fn checked_url(s: &str) -> Result<String> {
    let url = Url::parse(s).map_err(|e| e.to_string())?;
    if !matches!(url.scheme(), "http" | "https")
        || !url.username().is_empty()
        || url.password().is_some()
        || s.chars().any(char::is_control)
    {
        return Err("Use HTTP(S) without embedded credentials.".into());
    }
    Ok(url.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn web_only() {
        for bad in [
            "file:///secret",
            "javascript:alert(1)",
            "https://a:b@example.org",
            "chrome://settings",
        ] {
            assert!(checked_url(bad).is_err());
        }
    }
    #[test]
    #[ignore = "requires Chrome, Chromium or Edge"]
    fn browser_roundtrip() {
        use std::{
            io::{BufRead, BufReader, Write},
            net::TcpListener,
        };
        let server = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = server.local_addr().unwrap();
        let mut b = Browser::new().unwrap();
        let worker = std::thread::spawn(move || {
            for stream in server.incoming() {
                let mut s = stream.unwrap();
                s.set_read_timeout(Some(Duration::from_millis(200)))
                    .unwrap();
                let mut lines = BufReader::new(&s).lines();
                let Some(Ok(first)) = lines.next() else {
                    continue;
                };
                for l in lines {
                    if l.unwrap_or_default().is_empty() {
                        break;
                    }
                }
                let done = first.contains("/done?q=mint");
                let html = if done {
                    "<h1>Roundtrip confirmed</h1>"
                } else {
                    r#"<form action="/done"><input name="q" aria-label="Word"><button>Go</button></form>"#
                };
                let _ = write!(
                    s,
                    "HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nConnection: close\r\n\r\n{html}"
                );
                if done {
                    break;
                }
            }
        });
        let page = b.open(&format!("http://{addr}/")).unwrap();
        assert!(page.contains("Word"), "{page}");
        let id = |b: &Browser, role: &str| *b.controls.iter().find(|(_, c)| c.0 == role).unwrap().0;
        b.interact(id(&b, "textbox"), Some("mint")).unwrap();
        let result = b.interact(id(&b, "button"), None).unwrap();
        assert!(result.contains("Roundtrip confirmed"), "{result}");
        worker.join().unwrap();
    }
}

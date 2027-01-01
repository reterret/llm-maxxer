use crate::client::Result;
use serde::{Deserialize, Serialize};
use std::{
    fs::{self, File},
    io::{Read, Write},
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

pub fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Bot {
    pub name: String,
    pub role: String,
    pub instructions: String,
}

#[derive(Clone, Serialize, Deserialize)]
pub enum Entry {
    User(String),
    Reply(String, String),
    Activity(String),
    Error(String),
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Proposal {
    pub name: String,
    pub content: String,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Task {
    pub id: u64,
    pub bot: usize,
    pub title: String,
    pub history: Vec<Entry>,
    pub pending: Option<Proposal>,
    pub tools: bool,
    /// Seconds since the epoch of the last turn; 0 in older state files.
    #[serde(default)]
    pub updated: u64,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Routine {
    pub bot: usize,
    pub prompt: String,
    pub minutes: u64,
    pub next: u64,
    pub enabled: bool,
}
impl Routine {
    pub fn advance(&mut self, at: u64) {
        self.next = at + self.minutes.clamp(1, 525600) * 60;
    }
}

#[derive(Serialize, Deserialize)]
pub struct State {
    #[serde(default)]
    pub connections: crate::connections::Connections,
    pub port: u16,
    pub bots: Vec<Bot>,
    pub tasks: Vec<Task>,
    pub routines: Vec<Routine>,
    next_id: u64,
    #[serde(default)]
    pub dark: bool,
}
impl Default for State {
    fn default() -> Self {
        Self{connections:Default::default(),port:8080,tasks:vec![],routines:vec![],next_id:1,dark:false,bots:[
            ("Atlas","General assistant","Help plan projects, organize information and complete practical tasks. Be direct and specific."),
            ("Quill","Writer","Write polished, concise prose. Preserve facts and adapt to the intended reader."),
            ("Scout","Analyst","Analyze evidence, compare options and flag uncertainty. Cite filenames when using files.")
        ].map(|(name,role,instructions)|Bot{name:name.into(),role:role.into(),instructions:instructions.into()}).into()}
    }
}
impl State {
    pub fn create(&mut self, bot: usize, prompt: &str, tools: bool) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        self.tasks.insert(
            0,
            Task {
                id,
                bot,
                tools,
                title: prompt
                    .lines()
                    .next()
                    .unwrap_or("Task")
                    .chars()
                    .take(72)
                    .collect(),
                history: vec![Entry::User(prompt.into())],
                pending: None,
                updated: now(),
            },
        );
        id
    }
    pub fn task(&self, id: u64) -> &Task {
        self.tasks.iter().find(|t| t.id == id).unwrap()
    }
    pub fn edit(&mut self, id: u64) -> &mut Task {
        self.tasks.iter_mut().find(|t| t.id == id).unwrap()
    }
}

pub struct Store {
    pub files: PathBuf,
    root: PathBuf,
    _lock: File,
}

impl Store {
    pub fn open(root: PathBuf) -> Result<(Self, State)> {
        let files = root.join("Files");
        fs::create_dir_all(&files).map_err(|e| e.to_string())?;
        let lock = File::create(root.join("session.lock")).map_err(|e| e.to_string())?;
        lock.try_lock()
            .map_err(|_| "Close the other LMBot window first.".to_string())?;
        let state: State = match fs::read(root.join("state.json")) {
            Ok(bytes) => serde_json::from_slice(&bytes)
                .map_err(|e| format!("Cannot load {}: {e}", root.display()))?,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => State::default(),
            Err(e) => return Err(e.to_string()),
        };
        if state.bots.is_empty()
            || state.tasks.iter().any(|t| t.bot >= state.bots.len())
            || state.routines.iter().any(|r| r.bot >= state.bots.len())
        {
            return Err("Invalid bot reference in state.json".into());
        }
        Ok((
            Self {
                files,
                root,
                _lock: lock,
            },
            state,
        ))
    }
    pub fn save(&self, state: &State) -> Result<()> {
        let tmp = self.root.join("state.tmp");
        let mut f = File::create(&tmp).map_err(|e| e.to_string())?;
        serde_json::to_writer(&mut f, state).map_err(|e| e.to_string())?;
        f.sync_all().map_err(|e| e.to_string())?;
        drop(f);
        fs::rename(tmp, self.root.join("state.json")).map_err(|e| e.to_string())
    }
}

pub const MAX_FILE: u64 = 256 * 1024;

fn ordinary(path: &Path, dir: bool) -> bool {
    let Ok(meta) = fs::symlink_metadata(path) else {
        return false;
    };
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        if meta.file_attributes() & 0x400 != 0 {
            return false;
        }
    }
    if dir {
        meta.is_dir()
    } else {
        meta.is_file()
    }
}

fn checked(root: &Path, name: &str) -> Result<PathBuf> {
    let base = name.split('.').next().unwrap_or("").trim().to_uppercase();
    let ext = name
        .rsplit_once('.')
        .map(|(_, s)| s.to_ascii_lowercase())
        .unwrap_or_default();
    if !ordinary(root, true)
        || base.is_empty()
        || name.len() > 180
        || name.trim() != name
        || name.contains(['/', '\\', ':', '<', '>', '"', '|', '?', '*'])
        || name.chars().any(char::is_control)
        || matches!(
            base.as_str(),
            "CON" | "AUX" | "PRN" | "NUL" | "CONIN$" | "CONOUT$"
        )
        || (base.starts_with("COM") || base.starts_with("LPT")) && base.chars().count() == 4
        || !matches!(
            ext.as_str(),
            "txt" | "md" | "csv" | "tsv" | "json" | "toml" | "log" | "rs" | "yaml" | "yml"
        )
    {
        return Err("Use a plain text filename in Files, such as notes.md or data.csv.".into());
    }
    Ok(root.join(name))
}

pub fn list(root: &Path) -> Result<Vec<String>> {
    if !ordinary(root, true) {
        return Err("Files folder is unavailable.".into());
    }
    let mut files = vec![];
    for item in fs::read_dir(root).map_err(|e| e.to_string())?.flatten() {
        let Ok(name) = item.file_name().into_string() else {
            continue;
        };
        if checked(root, &name).is_ok_and(|p| ordinary(&p, false)) {
            files.push(name);
        }
    }
    files.sort();
    Ok(files)
}

pub fn read(root: &Path, name: &str) -> Result<String> {
    let path = checked(root, name)?;
    if !ordinary(&path, false) {
        return Err("File missing or linked.".into());
    }
    let mut text = String::new();
    File::open(path)
        .and_then(|f| f.take(MAX_FILE + 1).read_to_string(&mut text))
        .map_err(|e| e.to_string())?;
    if text.len() as u64 > MAX_FILE {
        return Err("File exceeds 256 KiB.".into());
    }
    Ok(text)
}

pub fn validate(root: &Path, p: &Proposal) -> Result<PathBuf> {
    let path = checked(root, &p.name)?;
    if path.exists() {
        return Err("File already exists. Choose another name.".into());
    }
    if p.content.len() as u64 > MAX_FILE {
        return Err("File exceeds 256 KiB.".into());
    }
    Ok(path)
}

pub fn create_file(root: &Path, p: &Proposal) -> Result<()> {
    let path = validate(root, p)?;
    let mut f = File::create_new(path).map_err(|e| e.to_string())?;
    if let Err(e) = f.write_all(p.content.as_bytes()).and_then(|_| f.sync_all()) {
        return Err(format!("File may be incomplete. {e}"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn workspace_and_restart() {
        let dir = std::env::temp_dir().join(format!("lmbot-test-{}-{}", std::process::id(), now()));
        let (s, mut state) = Store::open(dir.clone()).unwrap();
        assert!(Store::open(dir.clone()).is_err());
        for name in [
            "../a.txt",
            r"..\b.md",
            "C:notes.txt",
            "NUL.txt",
            "com1.md",
            "data.txt:alt.txt",
            "a.exe",
            ".hidden.txt",
        ] {
            assert!(checked(&s.files, name).is_err(), "{name}");
        }
        let p = Proposal {
            name: "daily plan.md".into(),
            content: "東京".into(),
        };
        let task = state.create(0, "write", true);
        state.edit(task).pending = Some(p);
        s.save(&state).unwrap();
        drop(s);
        let (s, state) = Store::open(dir.clone()).unwrap();
        assert_eq!(list(&s.files).unwrap().len(), 0);
        let p = state.task(task).pending.as_ref().unwrap();
        create_file(&s.files, p).unwrap();
        assert!(create_file(&s.files, p).is_err());
        assert_eq!(read(&s.files, &p.name).unwrap(), p.content);
        drop(s);
        fs::remove_dir_all(dir).unwrap();
    }
}

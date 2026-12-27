//! Native pure-Rust code detector, language classifier, syntax highlighter,
//! and inline-code prose renderer for LLM Maxxer Desktop & Canvas.

use crate::theme::{body_font, mono_font, CYAN, LIME, RUST, TEXT, TEXT_DIM, TEXT_SEC, VIOLET};
use eframe::egui::text::{LayoutJob, TextFormat};
use eframe::egui::{self, Color32, FontId};

const COMMENT_COL: Color32 = Color32::from_rgb(108, 126, 152);
const STRING_COL: Color32 = Color32::from_rgb(168, 228, 148);
const NUMBER_COL: Color32 = Color32::from_rgb(253, 182, 114);
const CODE_FG: Color32 = Color32::from_rgb(226, 232, 244);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodeBlock {
    pub lang: String,
    pub code: String,
    pub closed: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Segment {
    Prose(String),
    Code(CodeBlock),
}

pub const SUPPORTED_LANGS: &[&str] = &[
    "rust",
    "python",
    "javascript",
    "typescript",
    "cpp",
    "cuda",
    "ptx",
    "bash",
    "powershell",
    "sql",
    "json",
    "toml",
    "yaml",
    "html",
    "css",
    "go",
    "markdown",
    "text",
];

/// Split a message into alternating prose and detected code blocks.
/// Supports fenced ```lang blocks (including unclosed streaming fences) and
/// conservatively promotes unmistakable multi-line unfenced code blocks.
pub fn parse_message_segments(text: &str) -> Vec<Segment> {
    let mut segments = Vec::new();
    let mut prose_buf = String::new();
    let mut in_fence = false;
    let mut fence_char = '`';
    let mut fence_len = 3usize;
    let mut fence_hint: Option<String> = None;
    let mut code_buf = String::new();

    for chunk in text.split_inclusive('\n') {
        let line_no_nl = chunk.trim_end_matches(&['\r', '\n'][..]);
        let trimmed = line_no_nl.trim_start();
        let indent = line_no_nl.len() - trimmed.len();

        if !in_fence {
            if indent <= 3 {
                if let Some((ch, n, rest)) = parse_fence_open(trimmed) {
                    push_prose_with_unfenced(&mut segments, &mut prose_buf);
                    in_fence = true;
                    fence_char = ch;
                    fence_len = n;
                    let tag = rest.split_whitespace().next().unwrap_or("").trim();
                    fence_hint = if tag.is_empty() { None } else { Some(tag.to_string()) };
                    code_buf.clear();
                    continue;
                }
            }
            prose_buf.push_str(chunk);
        } else if indent <= 3 && is_fence_close(trimmed, fence_char, fence_len) {
            let trimmed_code = code_buf.trim_end_matches(&['\r', '\n'][..]).to_string();
            let lang = detect_language(&trimmed_code, fence_hint.as_deref());
            segments.push(Segment::Code(CodeBlock {
                lang,
                code: trimmed_code,
                closed: true,
            }));
            in_fence = false;
            fence_hint = None;
            code_buf.clear();
        } else {
            code_buf.push_str(chunk);
        }
    }

    if in_fence {
        let trimmed_code = code_buf.trim_end_matches(&['\r', '\n'][..]).to_string();
        let lang = detect_language(&trimmed_code, fence_hint.as_deref());
        segments.push(Segment::Code(CodeBlock {
            lang,
            code: trimmed_code,
            closed: false,
        }));
    } else {
        push_prose_with_unfenced(&mut segments, &mut prose_buf);
    }

    segments
}

/// Count detected code blocks in a message without allocating highlighted layouts.
pub fn extract_code_blocks(text: &str) -> Vec<CodeBlock> {
    parse_message_segments(text)
        .into_iter()
        .filter_map(|s| match s {
            Segment::Code(b) => Some(b),
            Segment::Prose(_) => None,
        })
        .collect()
}

fn parse_fence_open(trimmed: &str) -> Option<(char, usize, &str)> {
    let ch = trimmed.chars().next()?;
    if ch != '`' && ch != '~' {
        return None;
    }
    let count = trimmed.chars().take_while(|&c| c == ch).count();
    if count < 3 {
        return None;
    }
    let rest = &trimmed[count..];
    // For backtick fences, CommonMark disallows backticks inside the info string.
    if ch == '`' && rest.contains('`') {
        return None;
    }
    Some((ch, count, rest))
}

fn is_fence_close(trimmed: &str, ch: char, min_len: usize) -> bool {
    let count = trimmed.chars().take_while(|&c| c == ch).count();
    count >= min_len && trimmed[count..].trim().is_empty()
}

/// Promote unmistakable multi-line unfenced code blocks inside prose (separated by blank lines).
fn push_prose_with_unfenced(out: &mut Vec<Segment>, prose_buf: &mut String) {
    if prose_buf.is_empty() {
        return;
    }
    let raw = std::mem::take(prose_buf);
    // Split on blank lines while preserving natural spacing.
    let mut blocks: Vec<&str> = Vec::new();
    let mut start = 0usize;
    let bytes = raw.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'\n' {
            let mut j = i + 1;
            while j < bytes.len() && (bytes[j] == b' ' || bytes[j] == b'\t' || bytes[j] == b'\r') {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b'\n' {
                blocks.push(&raw[start..i]);
                while j < bytes.len() && (bytes[j] == b'\n' || bytes[j] == b'\r') {
                    j += 1;
                }
                start = j;
                i = j;
                continue;
            }
        }
        i += 1;
    }
    if start < raw.len() {
        blocks.push(&raw[start..]);
    }

    let mut acc = String::new();
    for blk in blocks {
        let trimmed_blk = blk.trim_matches(&['\r', '\n'][..]);
        if !trimmed_blk.is_empty() && looks_like_unfenced_code(trimmed_blk) {
            let p = acc.trim_matches(&['\r', '\n'][..]).to_string();
            if !p.is_empty() {
                out.push(Segment::Prose(p));
            }
            acc.clear();
            let lang = detect_language(trimmed_blk, None);
            out.push(Segment::Code(CodeBlock {
                lang,
                code: trimmed_blk.to_string(),
                closed: true,
            }));
        } else {
            if !acc.is_empty() {
                acc.push_str("\n\n");
            }
            acc.push_str(trimmed_blk);
        }
    }
    let tail = acc.trim_matches(&['\r', '\n'][..]).to_string();
    if !tail.is_empty() {
        out.push(Segment::Prose(tail));
    }
}

fn looks_like_unfenced_code(block: &str) -> bool {
    let lines: Vec<&str> = block.lines().filter(|l| !l.trim().is_empty()).collect();
    if lines.len() < 3 {
        return false;
    }
    let mut score = 0i32;
    let first = lines[0].trim();
    if first.starts_with("fn ")
        || first.starts_with("pub fn ")
        || first.starts_with("pub struct ")
        || first.starts_with("struct ")
        || first.starts_with("def ")
        || first.starts_with("class ")
        || first.starts_with("import ")
        || first.starts_with("from ")
        || first.starts_with("#include")
        || first.starts_with("<!DOCTYPE")
        || first.starts_with("SELECT ")
        || first.starts_with("select ")
        || first.starts_with(".version ")
        || first.starts_with("const ")
        || first.starts_with("function ")
        || first.starts_with("package ")
    {
        score += 3;
    }
    let mut code_lines = 0usize;
    let mut indented = 0usize;
    for l in &lines {
        let t = l.trim();
        if l.starts_with("    ") || l.starts_with('\t') {
            indented += 1;
        }
        let has_punct = t.ends_with('{')
            || t.ends_with('}')
            || t.ends_with(';')
            || t.ends_with(':')
            || t.contains("->")
            || t.contains("=>")
            || t.contains("::")
            || t.contains("==")
            || t.contains("!=")
            || t.starts_with("//")
            || t.starts_with("#[");
        if has_punct {
            code_lines += 1;
        }
    }
    if code_lines >= 2 {
        score += 2;
    }
    if indented >= 1 {
        score += 1;
    }
    // Reject obvious prose/bullets (sentences ending with periods on most lines).
    let bullet_or_prose = lines
        .iter()
        .filter(|l| {
            let t = l.trim();
            (t.starts_with("- ") || t.starts_with("* ")) && !t.contains("::") && !t.ends_with(';')
        })
        .count();
    if bullet_or_prose * 2 >= lines.len() {
        return false;
    }
    score >= 5
}

pub fn normalize_lang_tag(tag: &str) -> &'static str {
    let l = tag.trim().to_ascii_lowercase();
    match l.as_str() {
        "rs" | "rust" => "rust",
        "py" | "python" | "python3" => "python",
        "js" | "javascript" | "jsx" | "mjs" | "cjs" => "javascript",
        "ts" | "typescript" | "tsx" => "typescript",
        "c" | "h" | "cc" | "cpp" | "cxx" | "hpp" | "c++" => "cpp",
        "cu" | "cuh" | "cuda" => "cuda",
        "ptx" => "ptx",
        "sh" | "bash" | "zsh" | "shell" | "console" => "bash",
        "ps1" | "powershell" | "pwsh" => "powershell",
        "sql" | "postgres" | "sqlite" => "sql",
        "json" | "jsonc" => "json",
        "toml" => "toml",
        "yaml" | "yml" => "yaml",
        "html" | "htm" | "xml" | "svg" => "html",
        "css" | "scss" => "css",
        "go" | "golang" => "go",
        "md" | "markdown" => "markdown",
        _ => "text",
    }
}

/// Auto-detect programming language from optional fence tag + pure-Rust scoring heuristics.
pub fn detect_language(code: &str, hint: Option<&str>) -> String {
    if let Some(h) = hint {
        let norm = normalize_lang_tag(h);
        if norm != "text" {
            return norm.to_string();
        }
    }
    let t = code.trim();
    if t.is_empty() {
        return "text".into();
    }

    // Fast structural checks
    if (t.starts_with('{') && t.ends_with('}')) || (t.starts_with('[') && t.ends_with(']')) {
        if serde_json::from_str::<serde_json::Value>(t).is_ok() {
            return "json".into();
        }
    }
    if t.contains(".version ") && (t.contains(".target sm_") || t.contains(".entry ")) {
        return "ptx".into();
    }
    if t.contains("__global__") || t.contains("blockIdx.") || t.contains("threadIdx.") {
        return "cuda".into();
    }
    if t.starts_with("<!DOCTYPE html") || (t.contains("<html") && t.contains("</html>")) || (t.contains("<div") && t.contains("</div>")) {
        return "html".into();
    }

    let mut scores: [(&str, i32); 12] = [
        ("rust", 0),
        ("python", 0),
        ("javascript", 0),
        ("typescript", 0),
        ("cpp", 0),
        ("bash", 0),
        ("powershell", 0),
        ("sql", 0),
        ("toml", 0),
        ("css", 0),
        ("go", 0),
        ("yaml", 0),
    ];
    let mut bump = |name: &str, pts: i32| {
        if let Some((_, s)) = scores.iter_mut().find(|(n, _)| *n == name) {
            *s += pts;
        }
    };

    for (pat, lang, pts) in [
        ("fn ", "rust", 3),
        ("pub fn ", "rust", 4),
        ("let mut ", "rust", 4),
        ("println!", "rust", 4),
        ("impl ", "rust", 3),
        ("match ", "rust", 2),
        ("::", "rust", 2),
        ("-> Result<", "rust", 4),
        ("Option<", "rust", 2),
        ("#[", "rust", 3),
        ("def ", "python", 4),
        ("elif ", "python", 4),
        ("import ", "python", 1),
        ("from ", "python", 1),
        ("self.", "python", 3),
        ("print(", "python", 2),
        ("__name__", "python", 4),
        ("None", "python", 2),
        ("const ", "javascript", 2),
        ("function ", "javascript", 3),
        ("console.log", "javascript", 4),
        ("=>", "javascript", 2),
        ("async function", "javascript", 3),
        ("interface ", "typescript", 4),
        (": string", "typescript", 4),
        (": number", "typescript", 4),
        (": boolean", "typescript", 4),
        ("#include", "cpp", 4),
        ("std::", "cpp", 4),
        ("int main(", "cpp", 4),
        ("cout <<", "cpp", 4),
        ("#!/bin/", "bash", 5),
        ("sudo ", "bash", 3),
        ("apt-get", "bash", 3),
        ("export ", "bash", 2),
        ("cargo ", "bash", 2),
        ("curl ", "bash", 2),
        ("Get-", "powershell", 4),
        ("Set-", "powershell", 3),
        ("Write-Output", "powershell", 4),
        ("$env:", "powershell", 4),
        ("$LASTEXITCODE", "powershell", 5),
        ("SELECT ", "sql", 4),
        ("FROM ", "sql", 2),
        ("WHERE ", "sql", 2),
        ("CREATE TABLE", "sql", 5),
        ("INSERT INTO", "sql", 5),
        ("[package]", "toml", 5),
        ("[dependencies]", "toml", 5),
        ("package ", "go", 3),
        ("func ", "go", 4),
        ("fmt.Print", "go", 4),
        ("display:", "css", 3),
        ("background:", "css", 3),
        ("color:", "css", 2),
        ("border-radius:", "css", 4),
    ] {
        if t.contains(pat) {
            bump(lang, pts);
        }
    }
    let upper = t.to_ascii_uppercase();
    if upper.contains("SELECT ") && upper.contains(" FROM ") {
        bump("sql", 4);
    }

    let (best_lang, best_score) = scores
        .iter()
        .copied()
        .max_by_key(|(_, s)| *s)
        .unwrap_or(("text", 0));
    if best_score >= 3 {
        best_lang.to_string()
    } else {
        "text".into()
    }
}

pub fn lang_display_name(lang: &str) -> &'static str {
    match lang {
        "rust" => "Rust",
        "python" => "Python",
        "javascript" => "JavaScript",
        "typescript" => "TypeScript",
        "cpp" => "C / C++",
        "cuda" => "CUDA",
        "ptx" => "PTX",
        "bash" => "Shell",
        "powershell" => "PowerShell",
        "sql" => "SQL",
        "json" => "JSON",
        "toml" => "TOML",
        "yaml" => "YAML",
        "html" => "HTML",
        "css" => "CSS",
        "go" => "Go",
        "markdown" => "Markdown",
        _ => "Code",
    }
}

pub fn lang_extension(lang: &str) -> &'static str {
    match lang {
        "rust" => "rs",
        "python" => "py",
        "javascript" => "js",
        "typescript" => "ts",
        "cpp" => "cpp",
        "cuda" => "cu",
        "ptx" => "ptx",
        "bash" => "sh",
        "powershell" => "ps1",
        "sql" => "sql",
        "json" => "json",
        "toml" => "toml",
        "yaml" => "yml",
        "html" => "html",
        "css" => "css",
        "go" => "go",
        "markdown" => "md",
        _ => "txt",
    }
}

pub fn lang_accent(lang: &str) -> Color32 {
    match lang {
        "rust" | "cuda" | "ptx" => RUST,
        "python" | "bash" | "toml" => LIME,
        "javascript" | "typescript" | "sql" | "go" => CYAN,
        "html" | "css" | "json" | "yaml" => VIOLET,
        _ => TEXT_SEC,
    }
}

/// Fast pure-Rust tokenizer building a syntax-highlighted `LayoutJob`.
pub fn highlight_code_layout(code: &str, lang: &str, font: FontId) -> LayoutJob {
    let mut job = LayoutJob::default();
    let fmt = |color: Color32| TextFormat {
        font_id: font.clone(),
        color,
        ..Default::default()
    };

    let bytes = code.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    let hash_comments = matches!(lang, "python" | "bash" | "powershell" | "toml" | "yaml");
    let slash_comments = !matches!(lang, "python" | "sql" | "toml" | "yaml");
    let dash_comments = lang == "sql";

    while i < n {
        let b = bytes[i];

        // Comments
        if slash_comments && b == b'/' && i + 1 < n && bytes[i + 1] == b'/' {
            let start = i;
            while i < n && bytes[i] != b'\n' {
                i += 1;
            }
            job.append(&code[start..i], 0.0, fmt(COMMENT_COL));
            continue;
        }
        if slash_comments && b == b'/' && i + 1 < n && bytes[i + 1] == b'*' {
            let start = i;
            i += 2;
            while i + 1 < n && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(n);
            job.append(&code[start..i], 0.0, fmt(COMMENT_COL));
            continue;
        }
        if hash_comments && b == b'#' {
            let start = i;
            while i < n && bytes[i] != b'\n' {
                i += 1;
            }
            job.append(&code[start..i], 0.0, fmt(COMMENT_COL));
            continue;
        }
        if dash_comments && b == b'-' && i + 1 < n && bytes[i + 1] == b'-' {
            let start = i;
            while i < n && bytes[i] != b'\n' {
                i += 1;
            }
            job.append(&code[start..i], 0.0, fmt(COMMENT_COL));
            continue;
        }
        if lang == "html" && b == b'<' && code[i..].starts_with("<!--") {
            let start = i;
            if let Some(rel) = code[i + 4..].find("-->") {
                i = i + 4 + rel + 3;
            } else {
                i = n;
            }
            job.append(&code[start..i], 0.0, fmt(COMMENT_COL));
            continue;
        }

        // Strings
        if b == b'"' || b == b'\'' || (b == b'`' && matches!(lang, "javascript" | "typescript" | "go" | "bash")) {
            let q = b;
            let start = i;
            i += 1;
            while i < n {
                if bytes[i] == b'\\' && i + 1 < n {
                    i += 2;
                    continue;
                }
                if bytes[i] == q {
                    i += 1;
                    break;
                }
                if q != b'`' && bytes[i] == b'\n' && lang != "rust" {
                    break;
                }
                i += 1;
            }
            job.append(&code[start..i], 0.0, fmt(STRING_COL));
            continue;
        }

        // Attributes / decorators / preprocessor / PTX directives
        if b == b'@' || (b == b'#' && !hash_comments) {
            let start = i;
            i += 1;
            while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'.') {
                i += 1;
            }
            job.append(&code[start..i], 0.0, fmt(CYAN));
            continue;
        }

        // Numbers
        if b.is_ascii_digit() {
            let start = i;
            if b == b'0' && i + 1 < n && (bytes[i + 1] == b'x' || bytes[i + 1] == b'X' || bytes[i + 1] == b'b') {
                i += 2;
                while i < n && (bytes[i].is_ascii_hexdigit() || bytes[i] == b'_') {
                    i += 1;
                }
            } else {
                while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'.' || bytes[i] == b'_') {
                    i += 1;
                }
            }
            job.append(&code[start..i], 0.0, fmt(NUMBER_COL));
            continue;
        }

        // Identifiers / keywords / types
        if b.is_ascii_alphabetic() || b == b'_' || (lang == "ptx" && b == b'.') || (lang == "powershell" && b == b'$') {
            let start = i;
            i += 1;
            while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let word = &code[start..i];
            let color = if is_keyword(word, lang) {
                VIOLET
            } else if is_type_or_literal(word, lang) {
                CYAN
            } else if word.len() > 1 && word.starts_with(char::is_uppercase) && word.chars().any(|c| c.is_lowercase()) && lang != "sql" {
                CYAN
            } else {
                CODE_FG
            };
            job.append(word, 0.0, fmt(color));
            continue;
        }

        // Punctuation / whitespace (coalesce ASCII non-ident UTF-8 safely)
        let start = i;
        let ch = code[i..].chars().next().unwrap_or(' ');
        i += ch.len_utf8();
        let col = if matches!(ch, '{' | '}' | '(' | ')' | '[' | ']') {
            TEXT_SEC
        } else {
            CODE_FG
        };
        job.append(&code[start..i], 0.0, fmt(col));
    }

    job
}

fn is_keyword(word: &str, lang: &str) -> bool {
    match lang {
        "rust" => matches!(
            word,
            "fn" | "pub" | "let" | "mut" | "const" | "static" | "struct" | "enum" | "trait" | "impl"
                | "for" | "in" | "while" | "loop" | "if" | "else" | "match" | "return" | "break"
                | "continue" | "use" | "mod" | "crate" | "super" | "where" | "as" | "async"
                | "await" | "move" | "unsafe" | "extern" | "type" | "ref" | "dyn"
        ),
        "python" => matches!(
            word,
            "def" | "class" | "if" | "elif" | "else" | "for" | "while" | "in" | "not" | "and"
                | "or" | "return" | "yield" | "import" | "from" | "as" | "with" | "try" | "except"
                | "finally" | "raise" | "pass" | "break" | "continue" | "lambda" | "async" | "await"
        ),
        "javascript" | "typescript" => matches!(
            word,
            "function" | "const" | "let" | "var" | "return" | "if" | "else" | "for" | "while"
                | "of" | "in" | "switch" | "case" | "break" | "continue" | "import" | "export"
                | "from" | "default" | "class" | "extends" | "new" | "async" | "await" | "try"
                | "catch" | "throw" | "interface" | "type" | "implements" | "typeof"
        ),
        "cpp" | "cuda" => matches!(
            word,
            "int" | "float" | "double" | "char" | "void" | "bool" | "auto" | "const" | "static"
                | "struct" | "class" | "return" | "if" | "else" | "for" | "while" | "switch"
                | "case" | "break" | "continue" | "template" | "typename" | "namespace" | "using"
                | "inline" | "__global__" | "__device__" | "__host__" | "__shared__"
        ),
        "ptx" => matches!(
            word,
            ".version" | ".target" | ".address_size" | ".visible" | ".entry" | ".func" | ".reg"
                | ".shared" | ".param" | ".global" | ".local" | "ret" | "bra" | "ld" | "st"
                | "mov" | "add" | "sub" | "mul" | "mad" | "fma" | "setp" | "selp" | "bar"
        ),
        "bash" | "powershell" => matches!(
            word,
            "if" | "then" | "else" | "elif" | "fi" | "for" | "in" | "do" | "done" | "while"
                | "export" | "echo" | "cd" | "sudo" | "return" | "function" | "param" | "foreach"
        ),
        "sql" => matches!(
            word.to_ascii_uppercase().as_str(),
            "SELECT" | "FROM" | "WHERE" | "JOIN" | "LEFT" | "RIGHT" | "INNER" | "ON" | "GROUP"
                | "ORDER" | "BY" | "LIMIT" | "INSERT" | "INTO" | "VALUES" | "UPDATE" | "SET"
                | "DELETE" | "CREATE" | "TABLE" | "DROP" | "ALTER" | "AND" | "OR" | "AS"
        ),
        "go" => matches!(
            word,
            "package" | "import" | "func" | "type" | "struct" | "interface" | "var" | "const"
                | "if" | "else" | "for" | "range" | "switch" | "case" | "return" | "go" | "defer"
                | "select" | "chan" | "map"
        ),
        _ => false,
    }
}

fn is_type_or_literal(word: &str, lang: &str) -> bool {
    matches!(
        word,
        "true" | "false" | "True" | "False" | "None" | "null" | "nullptr" | "undefined" | "self"
            | "Self" | "this" | "u8" | "u16" | "u32" | "u64" | "usize" | "i8" | "i16" | "i32"
            | "i64" | "isize" | "f16" | "f32" | "f64" | "bool" | "str" | "String" | "Vec"
            | "Option" | "Result" | "Some" | "Ok" | "Err" | "string" | "number" | "boolean"
            | "int" | "float" | "dict" | "list" | "tuple"
    ) || (lang == "ptx" && word.starts_with('.') && word.len() > 2)
}

/// Render prose with crisp inline `` `code` `` highlights.
pub fn render_inline_prose(ui: &mut egui::Ui, text: &str, font_size: f32) {
    let mut job = LayoutJob::default();
    let body_fmt = TextFormat {
        font_id: body_font(font_size),
        color: TEXT,
        ..Default::default()
    };
    let code_fmt = TextFormat {
        font_id: mono_font((font_size - 1.2).max(11.0)),
        color: CYAN,
        background: Color32::from_rgb(20, 30, 42),
        ..Default::default()
    };

    let mut rest = text;
    while let Some(open) = rest.find('`') {
        let before = &rest[..open];
        if !before.is_empty() {
            job.append(before, 0.0, body_fmt.clone());
        }
        let after_open = &rest[open + 1..];
        if let Some(close) = after_open.find('`') {
            let inline = &after_open[..close];
            if !inline.is_empty() && !inline.contains('\n') {
                job.append(inline, 0.0, code_fmt.clone());
                rest = &after_open[close + 1..];
                continue;
            }
        }
        job.append("`", 0.0, body_fmt.clone());
        rest = after_open;
    }
    if !rest.is_empty() {
        job.append(rest, 0.0, body_fmt);
    }
    ui.add(egui::Label::new(job).selectable(true).wrap());
}

/// Line-number gutter helper.
pub fn line_numbers_text(line_count: usize) -> String {
    (1..=line_count.max(1))
        .map(|i| i.to_string())
        .collect::<Vec<_>>()
        .join("\n")
}

/// Small muted stats text for Canvas / code cards.
pub fn format_code_stats(code: &str, lang: &str) -> String {
    let lines = if code.is_empty() { 0 } else { code.lines().count() };
    let bytes = code.len();
    format!("{lines} lines · {bytes} B · {}", lang_display_name(lang))
}

#[allow(dead_code)]
pub fn muted_dim() -> Color32 {
    TEXT_DIM
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_closed_and_streaming_fences() {
        let msg = "Here you go:\n```rs\nfn main() {\n    println!(\"hi\");\n}\n```\nDone!\n```python\ndef add(a, b):\n    return a + b";
        let segs = parse_message_segments(msg);
        assert_eq!(segs.len(), 4);
        match &segs[1] {
            Segment::Code(b) => {
                assert_eq!(b.lang, "rust");
                assert!(b.closed);
                assert!(b.code.contains("println!"));
            }
            _ => panic!("expected rust code block"),
        }
        match &segs[3] {
            Segment::Code(b) => {
                assert_eq!(b.lang, "python");
                assert!(!b.closed);
            }
            _ => panic!("expected streaming python block"),
        }
    }

    #[test]
    fn detects_languages_without_hint() {
        assert_eq!(detect_language("pub fn foo() -> Result<i32, String> {\n    Ok(42)\n}", None), "rust");
        assert_eq!(detect_language("def fib(n):\n    if n <= 1:\n        return n", None), "python");
        assert_eq!(detect_language("{\"hello\": \"world\", \"n\": 42}", None), "json");
        assert_eq!(detect_language("SELECT id, name FROM users WHERE active = 1;", None), "sql");
        assert_eq!(detect_language(".version 8.7\n.target sm_120\n.entry foo", None), "ptx");
        assert_eq!(detect_language("Get-ChildItem | Write-Output $LASTEXITCODE", None), "powershell");
    }

    #[test]
    fn unfenced_detector_avoids_false_positives_on_prose() {
        let prose = "Here is a summary:\n- First point explains why local models matter.\n- Second point covers GPU speed.\n- Third point keeps RAM tiny.";
        let segs = parse_message_segments(prose);
        assert_eq!(segs.len(), 1);
        assert!(matches!(segs[0], Segment::Prose(_)));

        let code = "pub fn is_prime(n: u64) -> bool {\n    if n < 2 { return false; }\n    !(2..n).any(|d| n % d == 0)\n}";
        let segs2 = parse_message_segments(code);
        assert_eq!(segs2.len(), 1);
        match &segs2[0] {
            Segment::Code(b) => assert_eq!(b.lang, "rust"),
            _ => panic!("expected unfenced rust code block"),
        }
    }

    #[test]
    fn syntax_highlighter_preserves_exact_source() {
        let src = "pub fn main() {\n    // greet\n    let x = 42;\n    println!(\"hi\");\n}\n";
        let job = highlight_code_layout(src, "rust", FontId::monospace(12.0));
        assert_eq!(job.text, src);
        assert!(job.sections.len() > 5);
    }
}

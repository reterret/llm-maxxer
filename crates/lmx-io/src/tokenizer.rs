//! Pure-Rust tokenizer supporting both `llama` SentencePiece (score-merged)
//! and `gpt2` / `tekken-num3` byte-level BPE directly from GGUF metadata,
//! plus chat templates and streaming `<think>` block splitting.

use crate::gguf::{GgufFile, GgufValue};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TokMode {
    SentencePiece,
    ByteBpe,
}

pub struct Tokenizer {
    mode: TokMode,
    vocab: Vec<String>,
    token_to_id: HashMap<String, u32>,
    scores: Vec<f32>,
    merges: HashMap<String, usize>,
    special_tokens: Vec<(String, u32)>,
    byte_decoder: HashMap<char, u8>,
    byte_encoder: [char; 256],
    pub bos_id: Option<u32>,
    pub eos_id: u32,
    pub stop_ids: Vec<u32>,
    pub add_bos: bool,
    pub add_space_prefix: bool,
    pub chat_template: Option<String>,
    pub arch: String,
    pub pre: String,
}

#[derive(Debug, Clone)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

fn build_gpt2_byte_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    for b in b'!'..=b'~' {
        bs.push(b);
    }
    for b in 0xA1u8..=0xACu8 {
        bs.push(b);
    }
    for b in 0xAEu8..=0xFFu8 {
        bs.push(b);
    }
    let mut enc = ['\0'; 256];
    let mut dec = HashMap::with_capacity(256);
    let mut n = 0u32;
    for b in 0..=255u8 {
        let ch = if bs.contains(&b) {
            b as char
        } else {
            let c = char::from_u32(256 + n).unwrap();
            n += 1;
            c
        };
        enc[b as usize] = ch;
        dec.insert(ch, b);
    }
    (enc, dec)
}

impl Tokenizer {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, String> {
        let tokens = match gguf.kv.get("tokenizer.ggml.tokens") {
            Some(GgufValue::ArrayStr(v)) => v.clone(),
            _ => return Err("GGUF missing tokenizer.ggml.tokens".into()),
        };
        let model = gguf.get_str("tokenizer.ggml.model").unwrap_or("llama");
        let pre = gguf.get_str("tokenizer.ggml.pre").unwrap_or("").to_string();
        let mode = if model == "gpt2" || model == "bpe" {
            TokMode::ByteBpe
        } else {
            TokMode::SentencePiece
        };

        let mut token_to_id = HashMap::with_capacity(tokens.len());
        for (i, t) in tokens.iter().enumerate() {
            token_to_id.entry(t.clone()).or_insert(i as u32);
        }

        let scores = match gguf.kv.get("tokenizer.ggml.scores") {
            Some(GgufValue::ArrayF32(v)) => v.clone(),
            _ => vec![0.0; tokens.len()],
        };

        let mut merges = HashMap::new();
        if let Some(GgufValue::ArrayStr(ms)) = gguf.kv.get("tokenizer.ggml.merges") {
            for (rank, m) in ms.iter().enumerate() {
                // GPT byte encoding maps spaces to a non-space glyph, so a
                // single literal space unambiguously separates the two pieces.
                if m.contains(' ') {
                    merges.insert(m.clone(), rank);
                }
            }
        }

        let token_types: Option<&[i32]> = match gguf.kv.get("tokenizer.ggml.token_type") {
            Some(GgufValue::ArrayI32(v)) => Some(v.as_slice()),
            _ => None,
        };

        let mut special_tokens = Vec::new();
        for (i, t) in tokens.iter().enumerate() {
            let is_ctrl = token_types
                .and_then(|tt| tt.get(i))
                .map_or(false, |&ty| ty == 3 || ty == 4);
            if is_ctrl && t.len() >= 3 && (t.starts_with('<') || t.starts_with('[')) {
                special_tokens.push((t.clone(), i as u32));
            }
        }
        // Match longest special tokens first.
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let bos_id = gguf.get_u64("tokenizer.ggml.bos_token_id").map(|v| v as u32);
        let eos_id = gguf.get_u64("tokenizer.ggml.eos_token_id").unwrap_or(2) as u32;
        let mut stop_ids = vec![eos_id];
        for s in [
            "<|im_end|>",
            "<|endoftext|>",
            "<|end_of_text|>",
            "<|eot_id|>",
            "</s>",
            "<|end|>",
            "[INST]",
            "<|end_turn|>",
            "<end_of_turn>",
            "<|user|>",
            "<|return|>",
            "<|eot|>",
            "<|message_user|>",
            "<|agnes_eos|>",
        ] {
            if let Some(&id) = token_to_id.get(s) {
                if !stop_ids.contains(&id) {
                    stop_ids.push(id);
                }
            }
        }
        // Nanbeige/Qwen common EOS variants
        if let Some(eot) = gguf.get_u64("tokenizer.ggml.eot_token_id") {
            let id = eot as u32;
            if !stop_ids.contains(&id) {
                stop_ids.push(id);
            }
        }

        let add_bos = gguf.get_bool("tokenizer.ggml.add_bos_token").unwrap_or(mode == TokMode::SentencePiece);
        let add_space_prefix = gguf.get_bool("tokenizer.ggml.add_space_prefix").unwrap_or(false);
        let chat_template = gguf.get_str("tokenizer.chat_template").map(|s| s.to_string());

        let (byte_encoder, byte_decoder) = build_gpt2_byte_tables();

        Ok(Self {
            mode,
            vocab: tokens,
            token_to_id,
            scores,
            merges,
            special_tokens,
            byte_decoder,
            byte_encoder,
            bos_id,
            eos_id,
            stop_ids,
            add_bos,
            add_space_prefix,
            chat_template,
            arch: gguf.arch().to_string(),
            pre,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    pub fn token_str(&self, id: u32) -> &str {
        self.vocab.get(id as usize).map(|s| s.as_str()).unwrap_or("")
    }

    pub fn is_stop(&self, id: u32) -> bool {
        self.stop_ids.contains(&id)
    }

    pub fn format_chat(&self, msgs: &[ChatMessage]) -> String {
        let tmpl = self.chat_template.as_deref().unwrap_or("");
        if self.arch == "inkling2_loop" {
            return format_neutrino(msgs);
        }
        if self.arch == "muse-glimmer" {
            let mut s = String::new();
            for m in msgs {
                if m.role == "assistant" {
                    s.push_str("<|start|>assistant to=user<|message|>");
                    s.push_str(&m.content);
                    s.push_str("<|eot|>");
                } else {
                    s.push_str("<|start|>");
                    s.push_str(&m.role);
                    s.push_str("<|message|>");
                    s.push_str(&m.content);
                    s.push_str("<|eot|>");
                }
            }
            s.push_str("<|start|>assistant");
            return s;
        }
        if tmpl.contains("Agnes 3.1") || tmpl.contains("AgnesMoe") || self.arch.starts_with("agnes") {
            return format_agnes(msgs);
        }
        if tmpl.contains("<|im_start|>") || self.arch.starts_with("qwen") || self.arch == "nanbeige" {
            let mut s = String::new();
            for m in msgs {
                s.push_str("<|im_start|>");
                s.push_str(&m.role);
                s.push('\n');
                s.push_str(&m.content);
                s.push_str("<|im_end|>\n");
            }
            s.push_str("<|im_start|>assistant\n");
            // Cascade's template opens the reasoning block in the prompt itself.
            if self.arch == "nemotron_h_moe" {
                s.push_str("<think>");
            }
            return s;
        }
        if tmpl.contains("[INST]") || self.arch == "nemochonk" || self.arch == "mistral" || self.arch == "mistral3" {
            let mut s = String::new();
            for m in msgs {
                if m.role == "system" {
                    s.push_str("[SYSTEM_PROMPT]");
                    s.push_str(&m.content);
                    s.push_str("[/SYSTEM_PROMPT]");
                } else if m.role == "user" {
                    s.push_str("[INST]");
                    s.push_str(&m.content);
                    s.push_str("[/INST]");
                } else {
                    s.push_str(&m.content);
                    s.push_str("</s>");
                }
            }
            return s;
        }
        let mut s = String::new();
        for m in msgs {
            s.push_str(&m.role);
            s.push_str(": ");
            s.push_str(&m.content);
            s.push('\n');
        }
        s.push_str("assistant: ");
        s
    }

    pub fn encode(&self, text: &str, prepend_bos: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if prepend_bos && self.add_bos {
            if let Some(bos) = self.bos_id {
                out.push(bos);
            }
        }
        let mut rem = text;
        let mut first_chunk = true;
        while !rem.is_empty() {
            // Control tokens start with '<' or '[' and are already longest first.
            let best = rem.match_indices(['<', '[']).find_map(|(pos, _)| {
                self.special_tokens.iter().find(|(tok, _)| rem[pos..].starts_with(tok))
                    .map(|(tok, id)| (pos, tok.len(), *id))
            });
            if let Some((pos, len, id)) = best {
                if pos > 0 {
                    self.encode_plain(&rem[..pos], first_chunk, &mut out);
                }
                out.push(id);
                rem = &rem[pos + len..];
                first_chunk = false;
            } else {
                self.encode_plain(rem, first_chunk, &mut out);
                break;
            }
        }
        out
    }

    fn encode_plain(&self, text: &str, first: bool, out: &mut Vec<u32>) {
        match self.mode {
            TokMode::SentencePiece => {
                let mut s = String::with_capacity(text.len() + 8);
                if first && self.add_space_prefix && !text.starts_with(' ') && !text.starts_with('\n') {
                    s.push('\u{2581}');
                }
                for ch in text.chars() {
                    if ch == ' ' {
                        s.push('\u{2581}');
                    } else {
                        s.push(ch);
                    }
                }
                self.encode_sp_piece(&s, out);
            }
            TokMode::ByteBpe => {
                for chunk in pretokenize(text, self.pre == "inkling2") {
                    let mapped: String = chunk
                        .bytes()
                        .map(|b| self.byte_encoder[b as usize])
                        .collect();
                    self.encode_bpe_piece(&mapped, out);
                }
            }
        }
    }

    fn encode_sp_piece(&self, s: &str, out: &mut Vec<u32>) {
        if s.is_empty() {
            return;
        }
        merge_symbols(s, |pair, _| {
            let id = *self.token_to_id.get(pair)?;
            let score = self.scores.get(id as usize).copied().unwrap_or(0.0);
            // Monotone key for finite scores and +infinity. Preserve leftmost
            // ties (including signed zeros) and the old -infinity cutoff.
            if score.is_nan() || score == f32::NEG_INFINITY { return None; }
            Some(if score < 0.0 { !score.to_bits() } else { score.to_bits() | (1 << 31) })
        }, |sym| {
            if let Some(&id) = self.token_to_id.get(sym) {
                out.push(id);
            } else {
                for b in sym.bytes() {
                    let hex = format!("<0x{b:02X}>");
                    if let Some(&id) = self.token_to_id.get(&hex) {
                        out.push(id);
                    }
                }
            }
        });
    }

    fn encode_bpe_piece(&self, mapped: &str, out: &mut Vec<u32>) {
        if mapped.is_empty() {
            return;
        }
        if let Some(&id) = self.token_to_id.get(mapped) {
            out.push(id);
            return;
        }
        let mut key = String::new();
        merge_symbols(mapped, |pair, split| {
            key.clear();
            key.push_str(&pair[..split]);
            key.push(' ');
            key.push_str(&pair[split..]);
            self.merges.get(&key).map(|&rank| Reverse(rank))
        }, |sym| {
            if let Some(&id) = self.token_to_id.get(sym) {
                out.push(id);
            }
        });
    }

    pub fn decode_token(&self, id: u32) -> String {
        let Some(tok) = self.vocab.get(id as usize) else {
            return String::new();
        };
        if tok.starts_with("<0x") && tok.ends_with('>') && tok.len() == 6 {
            if let Ok(b) = u8::from_str_radix(&tok[3..5], 16) {
                return String::from_utf8_lossy(&[b]).into_owned();
            }
        }
        if self.mode == TokMode::SentencePiece {
            return tok.replace('\u{2581}', " ");
        }
        // ByteBpe decode via GPT-2 reverse mapping.
        let mut bytes = Vec::with_capacity(tok.len());
        for ch in tok.chars() {
            if let Some(&b) = self.byte_decoder.get(&ch) {
                bytes.push(b);
            } else {
                let mut buf = [0u8; 4];
                bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            let Some(tok) = self.vocab.get(id as usize) else {
                continue;
            };
            if tok.starts_with("<0x") && tok.ends_with('>') && tok.len() == 6 {
                if let Ok(b) = u8::from_str_radix(&tok[3..5], 16) {
                    bytes.push(b);
                    continue;
                }
            }
            if self.mode == TokMode::SentencePiece {
                bytes.extend_from_slice(tok.replace('\u{2581}', " ").as_bytes());
            } else {
                for ch in tok.chars() {
                    if let Some(&b) = self.byte_decoder.get(&ch) {
                        bytes.push(b);
                    } else {
                        let mut buf = [0u8; 4];
                        bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                    }
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

/// Merge only newly adjacent pairs. Nodes store byte offsets in the original
/// UTF-8 string, so even a long SentencePiece prompt needs no substring copies.
fn merge_symbols<P: Ord>(
    input: &str,
    mut priority: impl FnMut(&str, usize) -> Option<P>,
    mut emit: impl FnMut(&str),
) {
    struct Symbol {
        start: usize,
        end: usize,
        prev: usize,
        next: usize,
    }
    let mut nodes: Vec<_> = input.char_indices().enumerate().map(|(i, (start, c))| Symbol {
        start, end: start + c.len_utf8(), prev: i.wrapping_sub(1), next: i + 1,
    }).collect();
    let mut queue = BinaryHeap::new();
    let mut enqueue = |nodes: &[Symbol], i: usize, queue: &mut BinaryHeap<_>| {
        let Some(left) = nodes.get(i) else { return };
        let Some(right) = nodes.get(left.next) else { return };
        if let Some(rank) = priority(&input[left.start..right.end], left.end - left.start) {
            queue.push((rank, Reverse(i), left.next, right.end));
        }
    };
    for i in 0..nodes.len() {
        enqueue(&nodes, i, &mut queue);
    }
    while let Some((_, Reverse(i), j, end)) = queue.pop() {
        // Skip stale pairs when either side has merged in the meantime.
        if nodes[i].next != j || nodes[j].end != end { continue; }
        let next = nodes[j].next;
        nodes[j].next = usize::MAX;
        nodes[i].next = next;
        nodes[i].end = end;
        if let Some(after) = nodes.get_mut(next) { after.prev = i; }
        enqueue(&nodes, nodes[i].prev, &mut queue);
        enqueue(&nodes, i, &mut queue);
    }
    let mut i = 0;
    while let Some(node) = nodes.get(i) {
        emit(&input[node.start..node.end]);
        i = node.next;
    }
}

#[cfg(test)]
mod merge_tests {
    use super::*;

    #[test]
    fn matches_rescanning_leftmost_merges() {
        // Exercise stale entries, overlapping pairs, tied ranks and Unicode.
        for text in ["", "a", "aaabaaaa", "abababa", "éaabéba", "▁abc▁ab"] {
            for seed in 0..40 {
                let rank = |pair: &str, split: usize| {
                    let v = (pair.bytes().map(usize::from).sum::<usize>() + seed * split) % 7;
                    (v > 1).then_some(v)
                };
                let mut expected: Vec<String> = text.chars().map(|c| c.to_string()).collect();
                while let Some((_, Reverse(i))) = expected.windows(2).enumerate()
                    .filter_map(|(i, w)| Some((rank(&w.concat(), w[0].len())?, Reverse(i)))).max()
                {
                    let right = expected.remove(i + 1);
                    expected[i].push_str(&right);
                }
                let mut actual = Vec::new();
                merge_symbols(text, rank, |s| actual.push(s.to_owned()));
                assert_eq!(actual, expected);
            }
        }
    }
}

/// Agnes 3.1 chat format (matches `tokenizer-compat/chat_template.jinja`).
/// Emits the reasoning-effort preamble and opens `<think>` without forcing
/// refusal boilerplate onto uncensored variants or caller system prompts.
fn format_agnes(msgs: &[ChatMessage]) -> String {
    let mut s = String::from("<|im_start|>system\nReasoning effort is set to xhigh.<|im_end|>\n");
    for m in msgs {
        let role = if m.role == "developer" { "system" } else { m.role.as_str() };
        s.push_str("<|im_start|>");
        s.push_str(role);
        s.push('\n');
        s.push_str(&m.content);
        s.push_str("<|im_end|>\n");
    }
    s.push_str("<|im_start|>assistant\n<think>");
    s
}

/// Neutrino 2's chat format. The model writes its own `<|message_model|>`
/// header, so the prompt carries no generation prefix.
fn format_neutrino(msgs: &[ChatMessage]) -> String {
    const IDENTITY: &str = "You are Neutrino-2, a model by Fermion Research.";
    const EFFORT: &str = "<|message_system|><|content_text|>Thinking effort level: 0.45<|end_message|>";
    fn block(s: &mut String, role: &str, content: &str) {
        s.push_str(role);
        s.push_str("<|content_text|>");
        s.push_str(content);
        s.push_str("<|end_message|>");
    }
    let is_system = |m: &ChatMessage| m.role == "system" || m.role == "developer";
    let mut s = String::new();
    if !msgs.iter().any(is_system) {
        block(&mut s, "<|message_system|>", IDENTITY);
    }
    let (mut first_system, mut effort_sent) = (true, false);
    for m in msgs {
        if is_system(m) {
            let content = if !first_system {
                m.content.clone()
            } else if m.content.is_empty() {
                IDENTITY.to_string()
            } else if m.content.to_lowercase().contains("neutrino") {
                m.content.clone()
            } else {
                format!("{IDENTITY}\n\n{}", m.content)
            };
            first_system = false;
            block(&mut s, "<|message_system|>", &content);
            continue;
        }
        if !effort_sent {
            s.push_str(EFFORT);
            effort_sent = true;
        }
        if m.role != "assistant" {
            block(&mut s, "<|message_user|>", &m.content);
            continue;
        }
        if m.content.contains("<|content_text|>") || m.content.contains("<|content_thinking|>") {
            // Raw model output kept as history, possibly cut off mid-message.
            s.push_str(&m.content);
            if !m.content.ends_with("<|end_message|>") {
                s.push_str("<|end_message|>");
            }
        } else {
            block(&mut s, "<|message_model|>", &m.content);
        }
        s.push_str("<|content_model_end_sampling|>");
    }
    if !effort_sent {
        s.push_str(EFFORT);
    }
    s
}

/// Fast whitespace/punctuation/number/letter pre-tokenizer matching GPT-2 / Tekken habits.
/// `digit_runs` groups digits in threes and leaves the space before them on its
/// own, as the GPT-4o style pre-tokenizer does.
fn pretokenize(text: &str, digit_runs: bool) -> Vec<&str> {
    let mut parts = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\r' || b == b'\n' {
            let start = i;
            i += 1;
            while i < bytes.len() && (bytes[i] == b'\r' || bytes[i] == b'\n') {
                i += 1;
            }
            parts.push(&text[start..i]);
        } else if b == b' ' {
            let start = i;
            i += 1;
            if i < bytes.len() && (bytes[i].is_ascii_alphabetic() || bytes[i] >= 0x80) {
                while i < bytes.len() {
                    let c = text[i..].chars().next().unwrap();
                    if c.is_alphabetic() {
                        i += c.len_utf8();
                    } else {
                        break;
                    }
                }
                parts.push(&text[start..i]);
            } else if i < bytes.len() && bytes[i].is_ascii_digit() {
                if !digit_runs {
                    i += 1;
                }
                parts.push(&text[start..i]);
            } else if i < bytes.len() && bytes[i] != b' ' && bytes[i] != b'\r' && bytes[i] != b'\n' {
                while i < bytes.len() {
                    let c = text[i..].chars().next().unwrap();
                    if !c.is_alphanumeric() && c != ' ' && c != '\n' && c != '\r' {
                        i += c.len_utf8();
                    } else {
                        break;
                    }
                }
                parts.push(&text[start..i]);
            } else {
                while i < bytes.len() && bytes[i] == b' ' {
                    i += 1;
                }
                parts.push(&text[start..i]);
            }
        } else if b.is_ascii_digit() {
            let start = i;
            i += 1;
            while digit_runs && i < bytes.len() && i - start < 3 && bytes[i].is_ascii_digit() {
                i += 1;
            }
            parts.push(&text[start..i]);
        } else {
            let ch = text[i..].chars().next().unwrap();
            let start = i;
            if ch.is_alphabetic() {
                i += ch.len_utf8();
                while i < bytes.len() {
                    let c = text[i..].chars().next().unwrap();
                    if c.is_alphabetic() {
                        i += c.len_utf8();
                    } else {
                        break;
                    }
                }
                parts.push(&text[start..i]);
            } else {
                i += ch.len_utf8();
                while i < bytes.len() {
                    let c = text[i..].chars().next().unwrap();
                    if !c.is_alphanumeric() && c != ' ' && c != '\n' && c != '\r' {
                        i += c.len_utf8();
                    } else {
                        break;
                    }
                }
                parts.push(&text[start..i]);
            }
        }
    }
    parts
}

/// Splits streaming `<think>...</think>` or `<|thought|>...</|thought|>` reasoning output.
#[derive(Default)]
pub struct ThinkSplitter {
    buf: String,
    in_think: bool,
}

impl ThinkSplitter {
    pub fn push(&mut self, piece: &str) -> (String, String) {
        self.buf.push_str(piece);
        let mut reasoning = String::new();
        let mut answer = String::new();
        loop {
            if !self.in_think {
                if let Some(pos) = self.buf.find("<think>") {
                    answer.push_str(&self.buf[..pos]);
                    self.buf.drain(..pos + 7);
                    self.in_think = true;
                } else {
                    let safe = keep_partial_tag(&self.buf, "<think>");
                    if safe > 0 {
                        answer.push_str(&self.buf[..safe]);
                        self.buf.drain(..safe);
                    }
                    break;
                }
            } else if let Some(pos) = self.buf.find("</think>") {
                reasoning.push_str(&self.buf[..pos]);
                self.buf.drain(..pos + 8);
                self.in_think = false;
            } else {
                let safe = keep_partial_tag(&self.buf, "</think>");
                if safe > 0 {
                    reasoning.push_str(&self.buf[..safe]);
                    self.buf.drain(..safe);
                }
                break;
            }
        }
        (reasoning, answer)
    }

    pub fn finish(&mut self) -> (String, String) {
        let rest = std::mem::take(&mut self.buf);
        if self.in_think {
            (rest, String::new())
        } else {
            (String::new(), rest)
        }
    }
}

fn keep_partial_tag(s: &str, tag: &str) -> usize {
    let max_k = (tag.len() - 1).min(s.len());
    for k in (1..=max_k).rev() {
        if s.ends_with(&tag[..k]) {
            return s.len() - k;
        }
    }
    s.len()
}

#[cfg(test)]
mod neutrino_tests {
    use super::*;

    #[test]
    fn neutrino_template_adds_identity_and_effort() {
        let msg = |role: &str, content: &str| ChatMessage { role: role.into(), content: content.into() };
        let prompt = format_neutrino(&[msg("user", "hi")]);
        assert_eq!(
            prompt,
            "<|message_system|><|content_text|>You are Neutrino-2, a model by Fermion Research.<|end_message|>\
             <|message_system|><|content_text|>Thinking effort level: 0.45<|end_message|>\
             <|message_user|><|content_text|>hi<|end_message|>"
        );
        let custom = format_neutrino(&[msg("system", "Be brief."), msg("user", "hi"), msg("assistant", "Hello.")]);
        assert!(custom.starts_with("<|message_system|><|content_text|>You are Neutrino-2, a model by Fermion Research.\n\nBe brief.<|end_message|>"));
        assert!(custom.ends_with("<|message_model|><|content_text|>Hello.<|end_message|><|content_model_end_sampling|>"));
    }

    #[test]
    fn digit_runs_are_grouped_in_threes() {
        assert_eq!(pretokenize("x 12345", true), ["x", " ", "123", "45"]);
        assert_eq!(pretokenize("x 12", false), ["x", " 1", "2"]);
    }

    #[test]
    fn agnes_template_adds_effort_and_opens_think() {
        let msg = |role: &str, content: &str| ChatMessage { role: role.into(), content: content.into() };
        let prompt = format_agnes(&[msg("developer", "Be concise."), msg("user", "Hi")]);
        assert_eq!(
            prompt,
            "<|im_start|>system\nReasoning effort is set to xhigh.<|im_end|>\n\
             <|im_start|>system\nBe concise.<|im_end|>\n\
             <|im_start|>user\nHi<|im_end|>\n\
             <|im_start|>assistant\n<think>"
        );
    }
}

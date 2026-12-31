//! Chat message rendering: a small markdown subset (headings, lists, quotes, tables, bold, italic,
//! inline code) plus highlighted code blocks.
//!
//! Parsing and highlighting happen once per message change and are kept in [`MsgView`]. Messages
//! outside the viewport only reserve their last measured height, so frame cost does not grow with
//! the length of the conversation.

use crate::code::{highlight_code_layout, parse_message_segments, CodeBlock, Segment};
use crate::theme::{body_font, mono_font, semibold, BORDER, BORDER_HI, SURFACE_HI, TEXT, TEXT_SEC};
use eframe::egui::text::{LayoutJob, TextFormat};
use eframe::egui::{self, Color32, FontId, Pos2, Sense, Stroke, Vec2};

const PROSE: f32 = 14.5;

pub enum Block {
    Text { job: LayoutJob, indent: f32, marker: Option<String>, quote: bool, gap: f32 },
    Table(Vec<Vec<LayoutJob>>),
    Rule,
    Code { code: CodeBlock, job: LayoutJob },
}

/// Everything needed to draw one message, derived from its text.
#[derive(Default)]
pub struct MsgView {
    /// Length of the text the blocks were built from. Message text only ever grows.
    built_from: Option<usize>,
    pub blocks: Vec<Block>,
    /// Column width and height from the last time the message was drawn.
    pub size: Option<(f32, f32)>,
}

impl MsgView {
    pub fn update(&mut self, text: &str, markdown: bool) {
        if self.built_from == Some(text.len()) {
            return;
        }
        self.built_from = Some(text.len());
        self.size = None;
        self.blocks.clear();
        for seg in parse_message_segments(text) {
            match seg {
                Segment::Prose(p) if markdown => parse_prose(&p, &mut self.blocks),
                Segment::Prose(p) => {
                    let p = p.trim_matches('\n');
                    if !p.is_empty() {
                        let mut job = LayoutJob::default();
                        job.append(p, 0.0, format(body_font(PROSE), TEXT));
                        self.blocks.push(Block::Text { job, indent: 0.0, marker: None, quote: false, gap: 8.0 });
                    }
                }
                Segment::Code(code) => {
                    let job = highlight_code_layout(&code.code, &code.lang, mono_font(12.8));
                    self.blocks.push(Block::Code { code, job });
                }
            }
        }
    }

    pub fn codes(&self) -> impl DoubleEndedIterator<Item = &CodeBlock> {
        self.blocks.iter().filter_map(|b| match b {
            Block::Code { code, .. } => Some(code),
            _ => None,
        })
    }
}

fn format(font_id: FontId, color: Color32) -> TextFormat {
    let line_height = Some((font_id.size * 1.5).round());
    TextFormat { font_id, color, line_height, ..Default::default() }
}

fn parse_prose(text: &str, out: &mut Vec<Block>) {
    let mut para: Vec<&str> = Vec::new();
    let mut table: Vec<&str> = Vec::new();

    fn flush_para(para: &mut Vec<&str>, out: &mut Vec<Block>) {
        if !para.is_empty() {
            let job = inline_job(&para.join("\n"), PROSE, false, TEXT);
            out.push(Block::Text { job, indent: 0.0, marker: None, quote: false, gap: 10.0 });
            para.clear();
        }
    }
    fn flush_table(table: &mut Vec<&str>, out: &mut Vec<Block>) {
        let mut rows = Vec::new();
        for line in table.drain(..) {
            let cells: Vec<&str> = line.trim().trim_matches('|').split('|').map(str::trim).collect();
            if cells.iter().all(|c| !c.is_empty() && c.chars().all(|ch| matches!(ch, '-' | ':'))) {
                continue; // header separator
            }
            let head = rows.is_empty();
            rows.push(cells.iter().map(|c| inline_job(c, 13.5, head, TEXT)).collect());
        }
        if !rows.is_empty() {
            out.push(Block::Table(rows));
        }
    }

    for raw in text.lines() {
        let line = raw.trim_end();
        let body = line.trim_start();
        let indent = ((line.len() - body.len()) / 2).min(4) as f32 * 18.0;

        if body.starts_with('|') && body.len() > 1 {
            flush_para(&mut para, out);
            table.push(body);
            continue;
        }
        flush_table(&mut table, out);

        let hashes = body.bytes().take_while(|b| *b == b'#').count();
        if body.is_empty() {
            flush_para(&mut para, out);
        } else if (1..=6).contains(&hashes) && body[hashes..].starts_with(' ') {
            flush_para(&mut para, out);
            let size = [21.0, 18.0, 16.0][hashes.min(3) - 1];
            let job = inline_job(body[hashes..].trim(), size, true, TEXT);
            out.push(Block::Text { job, indent: 0.0, marker: None, quote: false, gap: 6.0 });
        } else if body.len() >= 3 && ["-", "*", "_"].iter().any(|c| body.replace(' ', "").trim_matches(|x| c.contains(x)).is_empty()) {
            flush_para(&mut para, out);
            out.push(Block::Rule);
        } else if let Some(rest) = body.strip_prefix("- ").or_else(|| body.strip_prefix("* ")).or_else(|| body.strip_prefix("+ ")) {
            flush_para(&mut para, out);
            let job = inline_job(rest, PROSE, false, TEXT);
            out.push(Block::Text { job, indent, marker: Some("•".into()), quote: false, gap: 4.0 });
        } else if let Some((num, rest)) = ordered_item(body) {
            flush_para(&mut para, out);
            let job = inline_job(rest, PROSE, false, TEXT);
            out.push(Block::Text { job, indent, marker: Some(num.into()), quote: false, gap: 4.0 });
        } else if let Some(rest) = body.strip_prefix('>') {
            flush_para(&mut para, out);
            let job = inline_job(rest.trim_start(), PROSE, false, TEXT_SEC);
            out.push(Block::Text { job, indent: 0.0, marker: None, quote: true, gap: 4.0 });
        } else {
            para.push(line);
        }
    }
    flush_table(&mut table, out);
    flush_para(&mut para, out);
}

/// `"12. text"` -> `("12.", "text")`
fn ordered_item(s: &str) -> Option<(&str, &str)> {
    let digits = s.bytes().take_while(u8::is_ascii_digit).count();
    if !(1..=3).contains(&digits) || !s[digits..].starts_with(". ") {
        return None;
    }
    Some((&s[..digits + 1], &s[digits + 2..]))
}

/// Lays out one run of text, resolving `` `code` ``, `**bold**` and `*italic*`.
fn inline_job(text: &str, size: f32, heading: bool, color: Color32) -> LayoutJob {
    let mut job = LayoutJob::default();
    push_inline(&mut job, text, &format(if heading { semibold(size) } else { body_font(size) }, color));
    job
}

/// Appends `text` in `style`. Emphasis may contain further markup, such as code inside bold.
fn push_inline(job: &mut LayoutJob, text: &str, style: &TextFormat) {
    let push = |job: &mut LayoutJob, s: &str, f: &TextFormat| {
        if !s.is_empty() {
            job.append(s, 0.0, f.clone());
        }
    };
    let mut rest = text;
    let mut start = 0;
    while let Some(off) = rest[start..].find(['`', '*']) {
        let at = start + off;
        let tail = &rest[at..];
        let mark = if tail.starts_with("**") { "**" } else { &tail[..1] };
        let inner = &tail[mark.len()..];
        // Emphasis must hug its text; this keeps `a * b` and stray asterisks literal.
        let close = inner.find(mark).filter(|&c| {
            let body = &inner[..c];
            !body.is_empty()
                && !body.contains('\n')
                && (mark == "`" || (!body.starts_with(' ') && !body.ends_with(' ')))
        });
        let Some(c) = close else {
            start = at + mark.len();
            continue;
        };
        push(job, &rest[..at], style);
        let mut f = style.clone();
        let size = f.font_id.size;
        match mark {
            "`" => {
                f.font_id = mono_font(size - 1.5);
                f.background = SURFACE_HI;
                // The mono face sits higher than the prose face; a shorter line box, bottom aligned, evens the baselines.
                f.line_height = f.line_height.map(|h| h - 2.0);
                push(job, &inner[..c], &f);
            }
            "**" => {
                f.font_id = semibold(size);
                push_inline(job, &inner[..c], &f);
            }
            _ => {
                f.italics = true;
                push_inline(job, &inner[..c], &f);
            }
        }
        rest = &inner[c + mark.len()..];
        start = 0;
    }
    push(job, rest, style);
}

/// Draws everything except code blocks, which need app state for their buttons.
pub fn draw_block(ui: &mut egui::Ui, block: &Block, table_id: egui::Id) {
    match block {
        Block::Text { job, indent, marker, quote, gap } => {
            let lead = indent + if marker.is_some() { 22.0 } else if *quote { 14.0 } else { 0.0 };
            let top = ui.cursor().min;
            let width = ui.available_width();
            let resp = ui
                .allocate_ui_with_layout(Vec2::new(width, 0.0), egui::Layout::left_to_right(egui::Align::TOP), |ui| {
                    ui.spacing_mut().item_spacing.x = 0.0;
                    ui.add_space(lead);
                    ui.allocate_ui_with_layout(Vec2::new(width - lead, 0.0), egui::Layout::top_down(egui::Align::LEFT), |ui| {
                        ui.add(egui::Label::new(job.clone()).selectable(true).wrap());
                    });
                })
                .response;
            if let Some(m) = marker {
                let pos = Pos2::new(top.x + indent + 14.0, top.y + (PROSE * 0.75).round());
                ui.painter().text(pos, egui::Align2::RIGHT_CENTER, m, body_font(PROSE - 0.5), TEXT_SEC);
            }
            if *quote {
                let x = top.x + 2.0;
                ui.painter().line_segment([Pos2::new(x, top.y), Pos2::new(x, resp.rect.max.y + gap)], Stroke::new(2.0_f32, BORDER_HI));
            }
            ui.add_space(*gap);
        }
        Block::Table(rows) => {
            ui.add_space(8.0);
            egui::Frame::new()
                .stroke(Stroke::new(1.0_f32, BORDER))
                .corner_radius(egui::CornerRadius::same(10))
                .inner_margin(egui::Margin::symmetric(14, 9))
                .show(ui, |ui| {
                    egui::ScrollArea::horizontal().id_salt(table_id).show(ui, |ui| {
                        // Painted after the rows, once the header's height is known.
                        let rule = ui.painter().add(egui::Shape::Noop);
                        let grid = egui::Grid::new(table_id.with("grid")).spacing(Vec2::new(28.0, 9.0)).show(ui, |ui| {
                            let mut head_bottom = 0.0;
                            for (n, row) in rows.iter().enumerate() {
                                for cell in row {
                                    let r = ui.add(egui::Label::new(cell.clone()).selectable(true));
                                    if n == 0 {
                                        head_bottom = f32::max(head_bottom, r.rect.bottom());
                                    }
                                }
                                ui.end_row();
                            }
                            head_bottom
                        });
                        let y = grid.inner + 4.5;
                        ui.painter().set(rule, egui::Shape::hline(grid.response.rect.x_range(), y, Stroke::new(1.0_f32, BORDER_HI)));
                    });
                });
            ui.add_space(10.0);
        }
        Block::Rule => {
            let (r, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 17.0), Sense::hover());
            ui.painter().hline(r.x_range(), r.center().y, Stroke::new(1.0_f32, BORDER));
        }
        Block::Code { .. } => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn view(text: &str) -> MsgView {
        let mut v = MsgView::default();
        v.update(text, true);
        v
    }

    fn text_of(b: &Block) -> &str {
        match b {
            Block::Text { job, .. } => &job.text,
            _ => "",
        }
    }

    #[test]
    fn parses_the_markdown_models_actually_write() {
        let v = view("# Title\nIntro line\nsecond line\n\n- one\n  - nested\n2. two\n> quoted\n---\n| a | b |\n|---|:-:|\n| 1 | 2 |\n```rust\nfn main() {}\n```\nend");
        let kinds: Vec<String> = v
            .blocks
            .iter()
            .map(|b| match b {
                Block::Text { marker: Some(m), indent, .. } => format!("li{m}{indent}"),
                Block::Text { quote: true, .. } => "quote".into(),
                Block::Text { .. } => "text".into(),
                Block::Table(r) => format!("table{}x{}", r.len(), r[0].len()),
                Block::Rule => "rule".into(),
                Block::Code { .. } => "code".into(),
            })
            .collect();
        assert_eq!(kinds, ["text", "text", "li•0", "li•18", "li2.0", "quote", "rule", "table2x2", "code", "text"]);
        assert_eq!(text_of(&v.blocks[0]), "Title");
        assert_eq!(text_of(&v.blocks[1]), "Intro line\nsecond line");
        assert_eq!(v.codes().count(), 1);
    }

    #[test]
    fn inline_marks_are_removed_only_when_paired() {
        let t = |s: &str| inline_job(s, PROSE, false, TEXT).text;
        assert_eq!(t("a **bold** and `x*y` and *it*"), "a bold and x*y and it");
        assert_eq!(t("2 * 3 * 4 and **open"), "2 * 3 * 4 and **open");
        assert_eq!(t("snake_case `unclosed é"), "snake_case `unclosed é");
        assert_eq!(t("**é** ü*"), "é ü*");
    }

    #[test]
    fn view_is_rebuilt_only_when_text_grows() {
        let mut v = view("hello");
        v.size = Some((700.0, 20.0));
        v.update("hello", true);
        assert!(v.size.is_some());
        v.update("hello world", true);
        assert!(v.size.is_none());
        assert_eq!(text_of(&v.blocks[0]), "hello world");
    }

    #[test]
    fn resolves_code_inside_emphasis() {
        let job = inline_job("**Cost: `O(n)`** and *often `O(1)`.*", 14.0, false, TEXT);
        assert_eq!(job.text, "Cost: O(n) and often O(1).");
        assert_eq!(job.sections.iter().filter(|s| s.format.background == SURFACE_HI).count(), 2);
    }
}

//! Terminal UI for live transcription, built with Ratatui.
//!
//!   ┌ voice-rs live │ mic: Jabra Evolve2 75 │ ● SPEAKING ┐   header: device + status
//!   ┌ VAD  speech probability, 32 ms per bar ────────────┐   sparkline of recent VAD output
//!   ┌ Transcript ────────────────────────────────────────┐   finished sentences, then the
//!   │ Hello, this is a quick test.                       │   dim italic partial with a cursor
//!   │ The weather is nice tod▌                           │
//!   └─ q quit · c clear · last: 4.2s audio in 0.4s ──────┘   footer
//!
//! Ratatui is "immediate mode": every frame we rebuild the whole screen from the current
//! [`App`] state. Nothing is retained between frames, so the UI can't drift out of sync.

use crate::history::Entry;
use crate::live::LiveEvent;
use anyhow::Result;
use crossterm::event::{self, Event as KeyEvt, KeyCode, KeyEventKind, KeyModifiers};
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::buffer::Buffer;
use ratatui::widgets::{Block, BorderType, Borders, Clear, Paragraph, Widget, Wrap};
use ratatui::Frame;
use std::cell::Cell;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Receiver;
use std::sync::Arc;
use std::time::Duration;

const VAD_HISTORY: usize = 400;

/// What the app is doing right now (shown in the header).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Status {
    /// `live` mode: always listening, nobody talking.
    Listening,
    /// `live` mode: VAD hears speech.
    Speaking,
    /// dictation mode: waiting for the hotkey / Space.
    Idle,
    /// dictation mode: an explicit recording is running.
    Recording,
    /// dictation mode: the recording is being transcribed.
    Transcribing,
}

/// Extra info shown only in dictation mode.
pub struct DictationInfo {
    pub hotkey: String,
    pub hotkey_enabled: bool,
    /// first tap of a double tap seen; waiting for the second
    pub armed: bool,
}

/// The history panel: past dictations from the database, oldest first.
struct HistoryView {
    entries: Vec<Entry>,
    /// Lines scrolled up from the newest entry (0 = pinned to the bottom).
    from_bottom: usize,
    /// Furthest useful scroll, measured at the last draw (draw only has `&self`).
    max_scroll: Cell<usize>,
}

/// Retro "phosphor scope": a scrolling bar graph drawn with block glyphs on a dim dotted grid.
/// `data` is 0..=100 per column, oldest first; every column gets as many eighth-blocks as its
/// value earns, from the bottom row up. The tallest cell of a bar is drawn brighter (the "cap").
struct Scope<'a> {
    data: &'a [u64],
    on: bool,
}

impl Widget for Scope<'_> {
    fn render(self, area: Rect, buf: &mut Buffer) {
        const EIGHTHS: [&str; 8] = ["▁", "▂", "▃", "▄", "▅", "▆", "▇", "█"];
        let (neon, cap, dim) = if self.on {
            (Color::Rgb(57, 255, 20), Color::Rgb(190, 255, 170), Color::Rgb(0, 70, 20))
        } else {
            (Color::Rgb(40, 110, 40), Color::Rgb(70, 140, 70), Color::Rgb(25, 45, 25))
        };
        let h = area.height as usize;
        for (col, &v) in self.data.iter().enumerate().take(area.width as usize) {
            let x = area.x + col as u16;
            // Total height in eighths of a row, at least one eighth once there is any signal.
            let eighths = ((v.min(100) as usize * h * 8) + 50) / 100;
            for row in 0..h {
                let y = area.y + (h - 1 - row) as u16; // row 0 = bottom
                let below = row * 8;
                let (sym, style) = if eighths >= below + 8 {
                    let top = eighths < below + 16 || row + 1 == h; // the highest full cell
                    ("█", Style::new().fg(if top && eighths % 8 == 0 { cap } else { neon }))
                } else if eighths > below {
                    (EIGHTHS[eighths - below - 1], Style::new().fg(cap))
                } else {
                    ("·", Style::new().fg(dim)) // empty grid point
                };
                buf.set_string(x, y, sym, style);
            }
        }
    }
}

/// The microphone picker popup.
struct Picker {
    devices: Vec<String>,
    selected: usize,
}

/// Virtual devices record silence from a real microphone's point of view; flag them in the list.
fn looks_virtual(name: &str) -> bool {
    let n = name.to_lowercase();
    ["blackhole", "loopback", "soundflower", "aggregate", "zoom", "teams"].iter().any(|v| n.contains(v))
}

/// A `w`x`h` rectangle centred in `area` (shrunk if the area is smaller).
fn centered(area: Rect, w: u16, h: u16) -> Rect {
    let (w, h) = (w.min(area.width), h.min(area.height));
    Rect::new(area.x + (area.width - w) / 2, area.y + (area.height - h) / 2, w, h)
}

const HELP: &[(&str, &str)] = &[
    ("⌘. ×2 (anywhere)", "start / stop recording (double tap)"),
    ("space", "start / stop recording (in this window)"),
    ("m", "choose the microphone"),
    ("t", "history of past dictations"),
    ("Tab", "models: choose / download VAD and ASR models"),
    ("h", "turn the global hotkey on / off"),
    ("c", "clear the transcript on screen"),
    ("?", "this help"),
    ("q / esc", "quit"),
];

/// Everything the screen shows. Events from the worker update it; `draw` renders it.
pub struct App {
    device: String,
    finals: Vec<String>,
    partial: String,
    status: Status,
    dictation: Option<DictationInfo>,
    note: Option<String>, // short message in the footer, e.g. "copied to clipboard"
    vad: VecDeque<u64>, // recent speech probabilities as 0..=100
    last_asr: Option<(f32, f32)>, // (audio secs, inference secs) of the latest final
    error: Option<String>,
    history_view: Option<HistoryView>,
    picker: Option<Picker>,
    help: bool,
    clipboard: Option<String>, // what we last copied
    pending_copy: Option<String>,
}

impl App {
    pub fn new(device: String) -> Self {
        Self {
            device,
            finals: Vec::new(),
            partial: String::new(),
            status: Status::Listening,
            dictation: None,
            note: None,
            vad: VecDeque::with_capacity(VAD_HISTORY),
            last_asr: None,
            history_view: None,
            picker: None,
            help: false,
            clipboard: None,
            pending_copy: None,
            error: None,
        }
    }

    /// Switch to dictation mode (explicit recordings instead of always-listening).
    pub fn with_dictation(mut self, hotkey: String, enabled: bool) -> Self {
        self.dictation = Some(DictationInfo { hotkey, hotkey_enabled: enabled, armed: false });
        self.status = Status::Idle;
        self
    }

    pub fn set_hotkey_enabled(&mut self, on: bool) {
        if let Some(d) = self.dictation.as_mut() {
            d.hotkey_enabled = on;
        }
    }

    /// Show earlier dictations (from the history database) above new ones.
    pub fn load_history(&mut self, texts: Vec<String>) {
        self.finals.extend(texts);
    }

    /// Open the history panel with these entries (oldest first).
    pub fn open_history(&mut self, entries: Vec<Entry>) {
        self.history_view = Some(HistoryView { entries, from_bottom: 0, max_scroll: Cell::new(0) });
    }

    pub fn close_history(&mut self) {
        self.history_view = None;
    }

    pub fn history_open(&self) -> bool {
        self.history_view.is_some()
    }

    /// Scroll the history panel; positive = towards older entries.
    pub fn scroll_history(&mut self, delta: i32) {
        if let Some(h) = self.history_view.as_mut() {
            let max = h.max_scroll.get();
            h.from_bottom = (h.from_bottom as i64 + delta as i64).clamp(0, max as i64) as usize;
        }
    }

    pub fn set_device(&mut self, name: String) {
        self.device = name;
    }

    pub fn device(&self) -> &str {
        &self.device
    }

    /// Open the microphone picker with `current` pre-selected.
    pub fn open_picker(&mut self, devices: Vec<String>, current: &str) {
        let selected = devices.iter().position(|d| d == current).unwrap_or(0);
        self.picker = Some(Picker { devices, selected });
    }

    pub fn picker_open(&self) -> bool {
        self.picker.is_some()
    }

    pub fn picker_move(&mut self, delta: i32) {
        if let Some(p) = self.picker.as_mut() {
            let n = p.devices.len().max(1) as i32;
            p.selected = (p.selected as i32 + delta).rem_euclid(n) as usize;
        }
    }

    /// Close the picker, returning the highlighted device if `choose` (Enter), none on Esc.
    pub fn close_picker(&mut self, choose: bool) -> Option<String> {
        let p = self.picker.take()?;
        if choose { p.devices.get(p.selected).cloned() } else { None }
    }

    pub fn toggle_help(&mut self) {
        self.help = !self.help;
    }

    pub fn help_open(&self) -> bool {
        self.help
    }

    pub fn set_armed(&mut self, on: bool) {
        if let Some(d) = self.dictation.as_mut() {
            d.armed = on;
        }
    }

    pub fn apply(&mut self, e: LiveEvent) {
        match e {
            LiveEvent::Level(_) => {}
            LiveEvent::Vad(p) => {
                if self.vad.len() == VAD_HISTORY {
                    self.vad.pop_front();
                }
                self.vad.push_back((p.clamp(0.0, 1.0) * 100.0) as u64);
            }
            LiveEvent::Speaking(s) => self.status = if s { Status::Speaking } else { Status::Listening },
            LiveEvent::Partial(t) => self.partial = t,
            LiveEvent::Recording(on) => {
                self.note = None;
                self.partial.clear();
                self.status = if on { Status::Recording } else { Status::Idle };
            }
            LiveEvent::Transcribing => self.status = Status::Transcribing,
            LiveEvent::Copied => {
                self.clipboard = self.pending_copy.take();
                self.status = Status::Idle;
                self.note = Some("copied to clipboard".into());
            }
            LiveEvent::NoSpeech => {
                self.status = Status::Idle;
                self.partial.clear();
                self.note = Some("no speech detected; clipboard unchanged".into());
            }
            LiveEvent::Final { text, audio_secs, infer_secs } => {
                self.pending_copy = Some(text.clone());
                self.finals.push(text);
                self.partial.clear(); // the sentence is done; the partial is replaced by the final
                self.last_asr = Some((audio_secs, infer_secs));
            }
            LiveEvent::Error(m) => self.error = Some(m),
        }
    }

    pub fn clear(&mut self) {
        self.finals.clear();
        self.partial.clear();
    }

    pub fn draw(&self, f: &mut Frame) {
        let [header, meter, body, clip, footer] = Layout::vertical([
            Constraint::Length(1),
            Constraint::Length(7), // border + five rows of bars
            Constraint::Min(3),
            Constraint::Length(1),
            Constraint::Length(1),
        ])
        .areas(f.area());

        // --- header ---
        let active = matches!(self.status, Status::Speaking | Status::Recording);
        let status = match self.status {
            Status::Speaking => Span::styled("● SPEAKING", Style::new().fg(Color::Green).bold()),
            Status::Listening => Span::styled("○ listening", Style::new().fg(Color::DarkGray)),
            Status::Idle => Span::styled("○ idle", Style::new().fg(Color::DarkGray)),
            Status::Recording => Span::styled("● RECORDING", Style::new().fg(Color::Red).bold()),
            Status::Transcribing => Span::styled("◌ transcribing…", Style::new().fg(Color::Yellow).bold()),
        };
        let title = if self.dictation.is_some() { " voice-rs " } else { " voice-rs live " };
        let mut head = vec![
            Span::styled(title, Style::new().bold().reversed()),
            Span::raw(format!("  mic: {}   ", self.device)),
            status,
        ];
        if let Some(d) = &self.dictation {
            let (txt, color) = if d.hotkey_enabled && d.armed {
                (format!("   hotkey {} — tap again…", d.hotkey), Color::Yellow)
            } else if d.hotkey_enabled {
                (format!("   hotkey {} on", d.hotkey), Color::Green)
            } else {
                (format!("   hotkey {} OFF", d.hotkey), Color::DarkGray)
            };
            head.push(Span::styled(txt, Style::new().fg(color)));
        }
        f.render_widget(Line::from(head), header);

        // --- VAD scope: newest on the right, padded with zeros on the left ---
        let width = meter.width.saturating_sub(2) as usize;
        let mut data: Vec<u64> = self.vad.iter().rev().take(width).rev().copied().collect();
        while data.len() < width {
            data.insert(0, 0);
        }
        let edge = if active { Color::Rgb(57, 255, 20) } else { Color::Rgb(40, 110, 40) };
        let now = self.vad.back().copied().unwrap_or(0);
        let block = Block::default()
            .borders(Borders::ALL)
            .border_type(BorderType::Double)
            .border_style(Style::new().fg(edge))
            .title(Span::styled(" ▐ VAD ▌ speech probability ", Style::new().fg(edge).bold()))
            .title_top(Line::from(Span::styled(format!(" {now:>3}% "), Style::new().fg(edge).bold())).right_aligned());
        let inner = block.inner(meter);
        f.render_widget(block, meter);
        f.render_widget(Scope { data: &data, on: active }, inner);

        // --- history panel (replaces the transcript while open) ---
        if let Some(h) = &self.history_view {
            let mut lines: Vec<Line> = Vec::new();
            if h.entries.is_empty() {
                lines.push(Line::from(Span::styled("(no history yet)", Style::new().fg(Color::DarkGray))));
            }
            for e in &h.entries {
                let when = chrono::DateTime::from_timestamp(e.created_at, 0)
                    .map(|t| t.with_timezone(&chrono::Local).format("%b %d %H:%M").to_string())
                    .unwrap_or_default();
                lines.push(Line::from(vec![
                    Span::styled(format!("{when}  "), Style::new().fg(Color::DarkGray)),
                    Span::raw(e.text.as_str()),
                ]));
            }
            let inner_w = body.width.saturating_sub(2).max(1) as usize;
            let inner_h = body.height.saturating_sub(2) as usize;
            let total: usize = lines.iter().map(|l| (l.width().max(1) + inner_w - 1) / inner_w).sum();
            let max = total.saturating_sub(inner_h);
            h.max_scroll.set(max);
            let scroll = max.saturating_sub(h.from_bottom.min(max)) as u16;
            f.render_widget(
                Paragraph::new(lines)
                    .block(Block::default().borders(Borders::ALL).title(format!(
                        " History: {} saved dictations  (↑/↓ PgUp/PgDn scroll, t or Esc closes) ",
                        h.entries.len()
                    )))
                    .wrap(Wrap { trim: false })
                    .scroll((scroll, 0)),
                body,
            );
        } else {
        // --- transcript ---
        let mut lines: Vec<Line> = self.finals.iter().map(|t| Line::from(t.as_str())).collect();
        if !self.partial.is_empty() {
            lines.push(Line::from(Span::styled(
                format!("{} ▌", self.partial),
                Style::new().fg(Color::Cyan).add_modifier(Modifier::ITALIC | Modifier::DIM),
            )));
        } else if active {
            lines.push(Line::from(Span::styled("… ▌", Style::new().fg(Color::Cyan).dim())));
        }
        if let Some(err) = &self.error {
            lines.push(Line::from(Span::styled(format!("error: {err}"), Style::new().fg(Color::Red))));
        }
        // Keep the newest text visible: estimate wrapped height and scroll past the overflow.
        let inner_w = body.width.saturating_sub(2).max(1) as usize;
        let inner_h = body.height.saturating_sub(2) as usize;
        let total: usize = lines.iter().map(|l| (l.width().max(1) + inner_w - 1) / inner_w).sum();
        let scroll = total.saturating_sub(inner_h) as u16;
        f.render_widget(
            Paragraph::new(lines)
                .block(Block::default().borders(Borders::ALL).title(" Transcript "))
                .wrap(Wrap { trim: false })
                .scroll((scroll, 0)),
            body,
        );
        }

        // --- clipboard indicator ---
        let clip_line = match &self.clipboard {
            Some(t) => {
                let one_line: String = t.split_whitespace().collect::<Vec<_>>().join(" ");
                let max = clip.width.saturating_sub(14) as usize;
                let shown = if one_line.chars().count() > max {
                    format!("{}…", one_line.chars().take(max.saturating_sub(1)).collect::<String>())
                } else {
                    one_line
                };
                Line::from(vec![
                    Span::styled(" clipboard: ", Style::new().fg(Color::DarkGray)),
                    Span::styled(shown, Style::new().fg(Color::Gray)),
                ])
            }
            None => Line::from(Span::styled(" clipboard: (nothing copied yet)", Style::new().fg(Color::DarkGray))),
        };
        f.render_widget(clip_line, clip);

        // --- footer ---
        let stats = match self.last_asr {
            Some((a, i)) => format!("  last sentence: {a:.1}s audio in {i:.2}s"),
            None => String::new(),
        };
        let mut keys: Vec<Span> = Vec::new();
        let mut hint = |k: &'static str, what: &'static str| {
            keys.push(Span::styled(format!(" {k}"), Style::new().bold()));
            keys.push(Span::raw(format!(" {what} ")));
        };
        if self.dictation.is_some() {
            hint("space", "rec/stop");
            hint("h", "hotkey");
            hint("t", "history");
            hint("m", "mic");
            hint("Tab", "models");
        }
        hint("?", "help");
        hint("q", "quit");
        if let Some(n) = &self.note {
            keys.push(Span::styled(format!("  ✓ {n}"), Style::new().fg(Color::Green)));
        }
        keys.push(Span::styled(stats, Style::new().fg(Color::DarkGray)));
        f.render_widget(Line::from(keys), footer);

        // --- popups (drawn last, on top) ---
        if let Some(p) = &self.picker {
            let area = centered(f.area(), 64, (p.devices.len() as u16 + 4).min(16));
            let lines: Vec<Line> = p
                .devices
                .iter()
                .enumerate()
                .map(|(i, d)| {
                    let current = if *d == self.device { "  (in use)" } else { "" };
                    let hint = if looks_virtual(d) { "  (virtual: may be silent)" } else { "" };
                    let text = format!(" {} {d}{current}{hint}", if i == p.selected { "▶" } else { " " });
                    if i == p.selected {
                        Line::from(Span::styled(text, Style::new().reversed()))
                    } else {
                        Line::from(text)
                    }
                })
                .collect();
            f.render_widget(Clear, area);
            f.render_widget(
                Paragraph::new(lines).block(
                    Block::default().borders(Borders::ALL).title(" Microphone  (↑/↓, Enter selects, Esc cancels) "),
                ),
                area,
            );
        }
        if self.help {
            let area = centered(f.area(), 64, HELP.len() as u16 + 4);
            let lines: Vec<Line> = HELP
                .iter()
                .map(|(k, what)| {
                    Line::from(vec![
                        Span::styled(format!(" {k:<18}"), Style::new().bold().fg(Color::Cyan)),
                        Span::raw(*what),
                    ])
                })
                .collect();
            f.render_widget(Clear, area);
            f.render_widget(
                Paragraph::new(lines).block(Block::default().borders(Borders::ALL).title(" Help  (any key closes) ")),
                area,
            );
        }
    }
}

/// Run the UI until the user quits (or `stop` is set elsewhere). Restores the terminal on exit,
/// including on error.
pub fn run(rx: Receiver<LiveEvent>, device: String, stop: Arc<AtomicBool>) -> Result<()> {
    let mut terminal = ratatui::init(); // raw mode + alternate screen + panic hook
    let result = (|| -> Result<()> {
        let mut app = App::new(device);
        while !stop.load(Ordering::Relaxed) {
            while let Ok(e) = rx.try_recv() {
                app.apply(e);
            }
            terminal.draw(|f| app.draw(f))?;

            // Wait up to 50 ms for a key: this also sets the redraw rate (~20 fps).
            if event::poll(Duration::from_millis(50))? {
                if let KeyEvt::Key(k) = event::read()? {
                    if k.kind == KeyEventKind::Press {
                        match k.code {
                            KeyCode::Char('q') | KeyCode::Esc => break,
                            KeyCode::Char('c') if k.modifiers.contains(KeyModifiers::CONTROL) => break,
                            KeyCode::Char('c') => app.clear(),
                            _ => {}
                        }
                    }
                }
            }
        }
        Ok(())
    })();
    ratatui::restore();
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use ratatui::backend::TestBackend;
    use ratatui::Terminal;

    /// Render the app into an in-memory screen and return it as text.
    fn render(app: &App, w: u16, h: u16) -> String {
        let mut term = Terminal::new(TestBackend::new(w, h)).unwrap();
        term.draw(|f| app.draw(f)).unwrap();
        let buf = term.backend().buffer().clone();
        (0..h)
            .map(|y| (0..w).map(|x| buf[(x, y)].symbol().to_string()).collect::<String>())
            .collect::<Vec<_>>()
            .join("\n")
    }

    #[test]
    fn shows_device_status_finals_and_partial() {
        let mut app = App::new("Test Mic".into());
        app.apply(LiveEvent::Speaking(true));
        app.apply(LiveEvent::Final { text: "hello world".into(), audio_secs: 2.0, infer_secs: 0.3 });
        app.apply(LiveEvent::Partial("this is partial".into()));
        let s = render(&app, 70, 14);
        assert!(s.contains("mic: Test Mic"), "{s}");
        assert!(s.contains("SPEAKING"), "{s}");
        assert!(s.contains("hello world"), "{s}");
        assert!(s.contains("this is partial"), "{s}");
        assert!(s.contains("2.0s audio in 0.30s"), "{s}");
    }

    #[test]
    fn final_replaces_partial() {
        let mut app = App::new("m".into());
        app.apply(LiveEvent::Partial("draft text".into()));
        app.apply(LiveEvent::Final { text: "final text".into(), audio_secs: 1.0, infer_secs: 0.1 });
        let s = render(&app, 70, 14);
        assert!(s.contains("final text"));
        assert!(!s.contains("draft text"));
    }

    #[test]
    fn clear_empties_transcript() {
        let mut app = App::new("m".into());
        app.apply(LiveEvent::Final { text: "something".into(), audio_secs: 1.0, infer_secs: 0.1 });
        app.clear();
        assert!(!render(&app, 70, 14).contains("something"));
    }

    #[test]
    fn newest_text_stays_visible_when_transcript_overflows() {
        let mut app = App::new("m".into());
        for i in 0..40 {
            app.apply(LiveEvent::Final { text: format!("sentence number {i}"), audio_secs: 1.0, infer_secs: 0.1 });
        }
        let s = render(&app, 60, 14);
        assert!(s.contains("sentence number 39"), "{s}");
        assert!(!s.contains("sentence number 0\n"), "{s}");
    }

    #[test]
    fn vad_meter_draws_bars() {
        let mut app = App::new("m".into());
        for _ in 0..30 {
            app.apply(LiveEvent::Vad(1.0));
        }
        assert!(render(&app, 60, 14).contains('█'));
    }

    #[test]
    fn dictation_mode_shows_hotkey_and_idle_hints() {
        let app = App::new("m".into()).with_dictation("cmd+.".into(), true);
        let s = render(&app, 100, 14);
        assert!(s.contains("idle"), "{s}");
        assert!(s.contains("hotkey cmd+. on"), "{s}");
        assert!(s.contains("rec/stop"), "{s}");
    }

    #[test]
    fn dictation_status_follows_events() {
        let mut app = App::new("m".into()).with_dictation("cmd+.".into(), true);
        app.apply(LiveEvent::Recording(true));
        assert!(render(&app, 100, 14).contains("RECORDING"));
        app.apply(LiveEvent::Recording(false));
        app.apply(LiveEvent::Transcribing);
        assert!(render(&app, 100, 14).contains("transcribing"));
        app.apply(LiveEvent::Final { text: "done text".into(), audio_secs: 1.0, infer_secs: 0.1 });
        app.apply(LiveEvent::Copied);
        let s = render(&app, 100, 14);
        assert!(s.contains("done text") && s.contains("copied to clipboard") && s.contains("idle"), "{s}");
    }

    #[test]
    fn hotkey_can_be_shown_as_off() {
        let mut app = App::new("m".into()).with_dictation("cmd+.".into(), true);
        app.set_hotkey_enabled(false);
        assert!(render(&app, 100, 14).contains("OFF"));
    }

    #[test]
    fn no_speech_leaves_a_note_and_clears_partial() {
        let mut app = App::new("m".into()).with_dictation("cmd+.".into(), true);
        app.apply(LiveEvent::Partial("stale".into()));
        app.apply(LiveEvent::NoSpeech);
        let s = render(&app, 110, 14);
        assert!(s.contains("no speech detected") && !s.contains("stale"), "{s}");
    }

    #[test]
    fn history_panel_lists_past_entries_and_closes() {
        let mut app = App::new("Test Mic".into()).with_dictation("cmd+.".into(), true);
        let e = |id, text: &str| Entry { id, created_at: 1_700_000_000, text: text.into(), audio_secs: 1.0, infer_secs: 0.1, audio_path: None };
        app.open_history(vec![e(1, "older dictation"), e(2, "newer dictation")]);
        assert!(app.history_open());
        let s = render(&app, 90, 20);
        assert!(s.contains("older dictation") && s.contains("newer dictation"), "{s}");
        assert!(s.contains("2 saved dictations"), "{s}");
        app.close_history();
        assert!(!app.history_open());
    }

    #[test]
    fn mic_picker_moves_wraps_and_returns_the_choice() {
        let mut app = App::new("Mic A".into()).with_dictation("cmd+.".into(), true);
        app.open_picker(vec!["Mic A".into(), "Mic B".into(), "BlackHole 2ch".into()], "Mic A");
        let s = render(&app, 90, 20);
        assert!(s.contains("Mic B") && s.contains("(in use)") && s.contains("virtual"), "{s}");
        app.picker_move(1);
        assert_eq!(app.close_picker(true), Some("Mic B".into()));
        app.open_picker(vec!["Mic A".into(), "Mic B".into()], "Mic A");
        app.picker_move(-1); // wraps to the last entry
        assert_eq!(app.close_picker(true), Some("Mic B".into()));
        app.open_picker(vec!["Mic A".into()], "Mic A");
        assert_eq!(app.close_picker(false), None); // Esc
        assert!(!app.picker_open());
    }

    #[test]
    fn help_lists_keys_and_toggles() {
        let mut app = App::new("Test Mic".into()).with_dictation("cmd+.".into(), true);
        app.toggle_help();
        assert!(app.help_open());
        let s = render(&app, 90, 20);
        assert!(s.contains("choose the microphone") && s.contains("double tap"), "{s}");
        app.toggle_help();
        assert!(!app.help_open());
    }

    #[test]
    fn clipboard_line_shows_the_last_copied_text() {
        let mut app = App::new("Test Mic".into()).with_dictation("cmd+.".into(), true);
        assert!(render(&app, 90, 16).contains("nothing copied yet"));
        app.apply(LiveEvent::Final { text: "hello  clipboard world".into(), audio_secs: 1.0, infer_secs: 0.1 });
        assert!(render(&app, 90, 16).contains("nothing copied yet")); // not copied until the Copied event
        app.apply(LiveEvent::Copied);
        let s = render(&app, 90, 16);
        assert!(s.contains("clipboard: hello clipboard world"), "{s}");
    }

    #[test]
    fn scope_draws_partial_blocks_and_a_dotted_grid() {
        let mut app = App::new("m".into());
        for i in 0..40 {
            app.apply(LiveEvent::Vad(((i % 10) as f32) / 10.0));
        }
        let s = render(&app, 60, 16);
        println!("{s}");
        assert!(s.contains('·') && s.contains('█') && s.contains("VAD"), "{s}");
        assert!(["▂", "▃", "▄", "▅", "▆", "▇"].iter().any(|b| s.contains(b)), "{s}");
    }
}

//! The "Models" screen of the terminal UI (Tab switches to it from the dictation screen).
//!
//!   ┌ voice-rs ┐  Dictation  [Models]
//!   VAD │ ASR                                   ┌ details ───────────────────┐
//!   ▶ istupakov/silero-vad-onnx   2 MB   ● active │ repo, size, licence, …     │
//!     other/silero-vad            2 MB   available│ Limitations                │
//!
//! The list merges what is installed with what Hugging Face currently offers that this app can
//! run (fetched in the background when the screen opens, `r` refreshes, `/` searches). Choosing
//! a model saves it to config.json; it is loaded the next time the app starts.

use crate::models::{self, Candidate, Config, Installed, Kind, Progress};
use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ort::environment::Environment;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Paragraph, Wrap};
use ratatui::Frame;
use std::collections::HashMap;
use std::sync::mpsc::Sender;

/// Messages from background threads (listing and downloading) to the UI.
pub enum ModelsMsg {
    Listed(Kind, Result<Vec<Candidate>, String>),
    Progress { id: String, done: u64, total: u64, stage: String },
    Installed(String),
    Failed(String, String),
}

/// What the app should do after a key press.
#[derive(Debug, PartialEq)]
pub enum Action {
    None,
    Back,
    Quit,
    Fetch(Kind, Option<String>),
    Download(Box<CandidateRef>),
    Use(Kind, String),
}

/// `Action` must be comparable in tests, so it carries the candidate's id and kind; the app looks
/// the full candidate up in the view.
#[derive(Debug, PartialEq)]
pub struct CandidateRef {
    pub kind: Kind,
    pub id: String,
}

struct Row {
    id: String,
    installed: Option<Installed>,
    cand: Option<Candidate>,
}

pub struct ModelsView {
    kind: Kind,
    installed: [Vec<Installed>; 2],
    cands: [Vec<Candidate>; 2],
    loading: [bool; 2],
    list_err: [Option<String>; 2],
    sel: [usize; 2],
    searches: [String; 2],
    editing: bool,
    downloads: HashMap<String, (u64, u64, String)>,
    status: Option<(String, bool)>, // (text, is_error)
    cfg: Config,
    /// Ids the running app loaded at start, to tell the user when a restart is needed.
    loaded: [Option<String>; 2],
}

fn ix(k: Kind) -> usize {
    match k {
        Kind::Vad => 0,
        Kind::Asr => 1,
    }
}

impl ModelsView {
    pub fn new() -> Self {
        let mut v = Self {
            kind: Kind::Asr,
            installed: [vec![], vec![]],
            cands: [vec![], vec![]],
            loading: [false; 2],
            list_err: [None, None],
            sel: [0; 2],
            searches: [String::new(), String::new()],
            editing: false,
            downloads: HashMap::new(),
            status: None,
            cfg: Config::load(),
            loaded: [None, None],
        };
        v.loaded = [models::active(Kind::Vad).ok().map(|i| i.manifest.id), models::active(Kind::Asr).ok().map(|i| i.manifest.id)];
        v.refresh_installed();
        v
    }

    pub fn refresh_installed(&mut self) {
        for k in [Kind::Vad, Kind::Asr] {
            self.installed[ix(k)] = models::installed(k);
        }
        self.cfg = Config::load();
    }

    /// Needs a fetch from Hugging Face for this kind (never fetched and not in flight)?
    pub fn needs_fetch(&self, k: Kind) -> bool {
        self.cands[ix(k)].is_empty() && !self.loading[ix(k)] && self.list_err[ix(k)].is_none()
    }

    pub fn mark_loading(&mut self, k: Kind) {
        self.loading[ix(k)] = true;
        self.list_err[ix(k)] = None;
    }

    pub fn candidate(&self, r: &CandidateRef) -> Option<Candidate> {
        self.cands[ix(r.kind)].iter().find(|c| c.id == r.id).cloned()
    }

    pub fn apply(&mut self, m: ModelsMsg) {
        match m {
            ModelsMsg::Listed(k, Ok(c)) => {
                self.loading[ix(k)] = false;
                self.cands[ix(k)] = c;
            }
            ModelsMsg::Listed(k, Err(e)) => {
                self.loading[ix(k)] = false;
                self.list_err[ix(k)] = Some(e);
            }
            ModelsMsg::Progress { id, done, total, stage } => {
                self.downloads.insert(id, (done, total, stage));
            }
            ModelsMsg::Installed(id) => {
                self.downloads.remove(&id);
                self.refresh_installed();
                self.status = Some((format!("Downloaded {id}. Press Enter on it to use it."), false));
            }
            ModelsMsg::Failed(id, e) => {
                self.downloads.remove(&id);
                self.status = Some((format!("{id}: {e}"), true));
            }
        }
    }

    fn rows(&self, k: Kind) -> Vec<Row> {
        let mut rows: Vec<Row> =
            self.installed[ix(k)].iter().map(|i| Row { id: i.manifest.id.clone(), installed: Some(i.clone()), cand: None }).collect();
        for c in &self.cands[ix(k)] {
            if let Some(r) = rows.iter_mut().find(|r| r.id == c.id) {
                r.cand = Some(c.clone());
            } else {
                rows.push(Row { id: c.id.clone(), installed: None, cand: Some(c.clone()) });
            }
        }
        rows
    }

    fn active_id(&self, k: Kind) -> Option<String> {
        self.cfg.get(k).map(String::from).or_else(|| self.installed[ix(k)].first().map(|i| i.manifest.id.clone()))
    }

    fn selected(&self) -> Option<Row> {
        let mut rows = self.rows(self.kind);
        let i = self.sel[ix(self.kind)].min(rows.len().saturating_sub(1));
        if rows.is_empty() { None } else { Some(rows.swap_remove(i)) }
    }

    fn move_sel(&mut self, d: i32) {
        let n = self.rows(self.kind).len();
        let s = &mut self.sel[ix(self.kind)];
        *s = if n == 0 { 0 } else { (*s as i32 + d).clamp(0, n as i32 - 1) as usize };
    }

    pub fn handle_key(&mut self, k: KeyEvent) -> Action {
        if k.code == KeyCode::Char('c') && k.modifiers.contains(KeyModifiers::CONTROL) {
            return Action::Quit;
        }
        if self.editing {
            match k.code {
                KeyCode::Esc => self.editing = false,
                KeyCode::Enter => {
                    self.editing = false;
                    let q = self.searches[ix(self.kind)].clone();
                    self.cands[ix(self.kind)].clear();
                    return Action::Fetch(self.kind, Some(q).filter(|q| !q.trim().is_empty()));
                }
                KeyCode::Backspace => {
                    self.searches[ix(self.kind)].pop();
                }
                KeyCode::Char(c) => self.searches[ix(self.kind)].push(c),
                _ => {}
            }
            return Action::None;
        }
        match k.code {
            KeyCode::Tab | KeyCode::Esc => Action::Back,
            KeyCode::Char('q') => Action::Quit,
            KeyCode::Left | KeyCode::Char('v') => {
                self.kind = Kind::Vad;
                Action::None
            }
            KeyCode::Right | KeyCode::Char('a') => {
                self.kind = Kind::Asr;
                Action::None
            }
            KeyCode::Up => {
                self.move_sel(-1);
                Action::None
            }
            KeyCode::Down => {
                self.move_sel(1);
                Action::None
            }
            KeyCode::PageUp => {
                self.move_sel(-10);
                Action::None
            }
            KeyCode::PageDown => {
                self.move_sel(10);
                Action::None
            }
            KeyCode::Char('/') => {
                self.editing = true;
                Action::None
            }
            KeyCode::Char('r') => {
                self.cands[ix(self.kind)].clear();
                let q = self.searches[ix(self.kind)].clone();
                Action::Fetch(self.kind, Some(q).filter(|q| !q.trim().is_empty()))
            }
            KeyCode::Enter | KeyCode::Char('d') => {
                let Some(row) = self.selected() else { return Action::None };
                let enter = k.code == KeyCode::Enter;
                if row.installed.is_some() {
                    if !enter {
                        self.status = Some(("Already downloaded.".into(), false));
                        return Action::None;
                    }
                    if self.active_id(self.kind).as_deref() == Some(&row.id) {
                        self.status = Some(("That model is already active.".into(), false));
                        return Action::None;
                    }
                    return Action::Use(self.kind, row.id);
                }
                if self.downloads.contains_key(&row.id) {
                    return Action::None;
                }
                match row.cand {
                    Some(c) => {
                        self.status = None;
                        self.downloads.insert(row.id.clone(), (0, c.size, "starting".into()));
                        Action::Download(Box::new(CandidateRef { kind: c.kind, id: c.id }))
                    }
                    None => Action::None,
                }
            }
            _ => Action::None,
        }
    }

    /// Called by the app after it saved the choice.
    pub fn used(&mut self, kind: Kind, id: &str) {
        self.refresh_installed();
        self.status = Some((format!("{} model set to {id}.", kind.label()), false));
    }

    pub fn draw(&self, f: &mut Frame) {
        let [head, sub, body, status, foot] = Layout::vertical([
            Constraint::Length(1),
            Constraint::Length(1),
            Constraint::Min(5),
            Constraint::Length(1),
            Constraint::Length(1),
        ])
        .areas(f.area());

        f.render_widget(
            Line::from(vec![
                Span::styled(" voice-rs ", Style::new().bold().reversed()),
                Span::raw("  "),
                Span::styled("Dictation", Style::new().fg(Color::DarkGray)),
                Span::raw("  "),
                Span::styled(" Models ", Style::new().bold().fg(Color::Cyan).add_modifier(Modifier::UNDERLINED)),
            ]),
            head,
        );

        let tab = |k: Kind| {
            let n = self.rows(k).len();
            let t = format!(" {} ({n}) ", k.label());
            if k == self.kind { Span::styled(t, Style::new().bold().reversed()) } else { Span::styled(t, Style::new().fg(Color::DarkGray)) }
        };
        let mut sub_spans = vec![tab(Kind::Vad), Span::raw(" "), tab(Kind::Asr)];
        let q = &self.searches[ix(self.kind)];
        if self.editing {
            sub_spans.push(Span::styled(format!("   search: {q}▌"), Style::new().fg(Color::Yellow)));
        } else if !q.is_empty() {
            sub_spans.push(Span::styled(format!("   search: {q}"), Style::new().fg(Color::Yellow)));
        }
        if self.loading[ix(self.kind)] {
            sub_spans.push(Span::styled("   ◌ asking Hugging Face…", Style::new().fg(Color::Yellow)));
        }
        f.render_widget(Line::from(sub_spans), sub);

        let [list_area, detail_area] = Layout::horizontal([Constraint::Percentage(56), Constraint::Percentage(44)]).areas(body);
        self.draw_list(f, list_area);
        self.draw_details(f, detail_area);

        // restart notice / status line
        let k = self.kind;
        let restart = [Kind::Vad, Kind::Asr].iter().any(|&kk| self.loaded[ix(kk)].is_some() && self.active_id(kk) != self.loaded[ix(kk)]);
        let line = match (&self.status, restart) {
            (Some((t, true)), _) => Line::from(Span::styled(format!(" ✗ {t}"), Style::new().fg(Color::Red))),
            (Some((t, false)), _) => Line::from(Span::styled(format!(" ✓ {t}"), Style::new().fg(Color::Green))),
            (None, true) => Line::from(Span::styled(" ⟳ Restart voice-rs to load the newly selected model.", Style::new().fg(Color::Yellow))),
            _ => match &self.list_err[ix(k)] {
                Some(e) => Line::from(Span::styled(format!(" ✗ could not reach Hugging Face: {e}"), Style::new().fg(Color::Red))),
                None => Line::from(""),
            },
        };
        f.render_widget(line, status);

        let key = |k: &'static str, what: &'static str| {
            [Span::styled(format!(" {k}"), Style::new().bold().fg(Color::Cyan)), Span::styled(format!(" {what} "), Style::new().fg(Color::DarkGray))]
        };
        let mut hints: Vec<Span> = vec![];
        for (k, w) in [("Tab", "back"), ("←/→", "VAD/ASR"), ("↑/↓", "move"), ("Enter", "use / download"), ("/", "search"), ("r", "refresh"), ("q", "quit")] {
            hints.extend(key(k, w));
        }
        f.render_widget(Line::from(hints), foot);
    }

    fn draw_list(&self, f: &mut Frame, area: Rect) {
        let rows = self.rows(self.kind);
        let active = self.active_id(self.kind);
        let sel = self.sel[ix(self.kind)].min(rows.len().saturating_sub(1));
        let inner_h = area.height.saturating_sub(2) as usize;
        let start = sel.saturating_sub(inner_h.saturating_sub(1));
        let width = area.width.saturating_sub(4) as usize;
        let mut lines: Vec<Line> = vec![];
        for (i, r) in rows.iter().enumerate().skip(start).take(inner_h) {
            let (name, size, variant) = match (&r.installed, &r.cand) {
                (Some(i), _) => (
                    if i.legacy { "./models (local folder)".to_string() } else { i.manifest.repo.clone() },
                    i.manifest.size,
                    i.manifest.variant.clone(),
                ),
                (None, Some(c)) => (c.repo.clone(), c.size, c.variant.clone()),
                _ => continue,
            };
            let state: (String, Color) = if let Some((d, t, _)) = self.downloads.get(&r.id) {
                (format!("↓ {:.0}%", 100.0 * *d as f64 / (*t).max(1) as f64), Color::Yellow)
            } else if active.as_deref() == Some(&r.id) && r.installed.is_some() {
                ("● active".into(), Color::Green)
            } else if r.installed.is_some() {
                ("installed".into(), Color::Gray)
            } else {
                ("available".into(), Color::DarkGray)
            };
            let tail = format!("{:>7} {:<5} {:<9}", models::pretty_size(size), variant, state.0);
            let name_w = width.saturating_sub(tail.chars().count() + 3);
            let mut name = name;
            if name.chars().count() > name_w {
                name = name.chars().take(name_w.saturating_sub(1)).collect::<String>() + "…";
            }
            let text = format!("{} {:<nw$} {}", if i == sel { "▶" } else { " " }, name, tail, nw = name_w);
            let style = if i == sel { Style::new().reversed() } else { Style::new().fg(state.1) };
            lines.push(Line::from(Span::styled(text, style)));
        }
        if rows.is_empty() {
            let msg = if self.loading[ix(self.kind)] { "Looking for compatible models…" } else { "Nothing installed and nothing found. Try / to search or r to refresh." };
            lines.push(Line::from(Span::styled(format!(" {msg}"), Style::new().fg(Color::DarkGray))));
        }
        let title = format!(" {} models ", self.kind.label());
        f.render_widget(Paragraph::new(lines).block(Block::default().borders(Borders::ALL).title(title)), area);
    }

    fn draw_details(&self, f: &mut Frame, area: Rect) {
        let mut lines: Vec<Line> = vec![];
        let bold = |s: &str| Line::from(Span::styled(s.to_string(), Style::new().bold().fg(Color::Cyan)));
        let kv = |k: &str, v: String| Line::from(vec![Span::styled(format!("{k:<10}"), Style::new().fg(Color::DarkGray)), Span::raw(v)]);
        match self.selected() {
            None => lines.push(Line::from("No model selected.")),
            Some(r) => {
                let (arch, variant, size, license, langs, maxs, repo) = match (&r.installed, &r.cand) {
                    (Some(i), _) => {
                        let m = &i.manifest;
                        (m.arch.clone(), m.variant.clone(), m.size, m.license.clone(), m.languages.clone(), m.max_audio_secs, m.repo.clone())
                    }
                    (None, Some(c)) => (c.arch.clone(), c.variant.clone(), c.size, c.license.clone(), c.languages.clone(), c.max_audio_secs, c.repo.clone()),
                    _ => unreachable!(),
                };
                lines.push(bold(&repo));
                lines.push(kv("type", arch.clone()));
                if !variant.is_empty() {
                    lines.push(kv("variant", variant.clone()));
                }
                lines.push(kv("size", models::pretty_size(size)));
                if !license.is_empty() {
                    lines.push(kv("licence", license));
                }
                if !langs.is_empty() {
                    lines.push(kv("languages", langs.join(" ")));
                }
                if let Some(c) = &r.cand {
                    lines.push(kv("downloads", format!("{} on Hugging Face ({} likes)", c.downloads, c.likes)));
                }
                if let Some((d, t, stage)) = self.downloads.get(&r.id) {
                    lines.push(kv("progress", format!("{} / {}  {stage}", models::pretty_size(*d), models::pretty_size(*t))));
                }
                lines.push(Line::from(""));
                lines.push(bold("Limitations"));
                for l in models::limitations(&arch, &variant, maxs, &langs) {
                    lines.push(Line::from(format!("• {l}")));
                }
                if r.installed.is_none() {
                    lines.push(Line::from(""));
                    lines.push(Line::from(Span::styled("Enter downloads it. Checksums are verified.", Style::new().fg(Color::DarkGray))));
                }
            }
        }
        f.render_widget(
            Paragraph::new(lines).wrap(Wrap { trim: false }).block(Block::default().borders(Borders::ALL).title(" Details ")),
            area,
        );
    }
}

// ---------------------------------------------------------------------------------------------
// Background work
// ---------------------------------------------------------------------------------------------

pub fn spawn_fetch(kind: Kind, search: Option<String>, tx: Sender<ModelsMsg>) {
    std::thread::spawn(move || {
        let r = models::discover(kind, search.as_deref()).map_err(|e| format!("{e:#}"));
        let _ = tx.send(ModelsMsg::Listed(kind, r));
    });
}

pub fn spawn_install(c: Candidate, env: Environment, tx: Sender<ModelsMsg>) {
    std::thread::spawn(move || {
        let id = c.id.clone();
        let mut last_sent = std::time::Instant::now();
        let res = models::install(&c, &env, &mut |p| {
            let (done, total, stage) = match p {
                Progress::Bytes { file, done, total } => (done, total, file),
                Progress::Verifying(f) => (c.size, c.size, format!("verifying {f}")),
                Progress::Checking => (c.size, c.size, "checking".into()),
            };
            if last_sent.elapsed().as_millis() > 100 || done == total {
                last_sent = std::time::Instant::now();
                let _ = tx.send(ModelsMsg::Progress { id: id.clone(), done, total, stage });
            }
        });
        let _ = tx.send(match res {
            Ok(_) => ModelsMsg::Installed(c.id),
            Err(e) => ModelsMsg::Failed(c.id, format!("{e:#}")),
        });
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crossterm::event::{KeyEventKind, KeyEventState};
    use ratatui::backend::TestBackend;
    use ratatui::Terminal;
    use std::collections::BTreeMap;

    fn key(c: KeyCode) -> KeyEvent {
        KeyEvent { code: c, modifiers: KeyModifiers::NONE, kind: KeyEventKind::Press, state: KeyEventState::NONE }
    }

    fn cand(kind: Kind, repo: &str, variant: &str, size: u64) -> Candidate {
        Candidate {
            id: format!("{}--{variant}", repo.replace('/', "__")),
            kind,
            arch: if kind == Kind::Asr { "transducer-tdt".into() } else { "silero-vad".into() },
            repo: repo.into(),
            variant: variant.into(),
            files: vec![],
            roles: BTreeMap::new(),
            size,
            license: "cc-by-4.0".into(),
            languages: vec!["en".into(), "de".into()],
            downloads: 1234,
            likes: 1,
            max_audio_secs: Some(400.0),
        }
    }

    fn view() -> ModelsView {
        let mut v = ModelsView {
            kind: Kind::Asr,
            installed: [vec![], vec![]],
            cands: [vec![], vec![]],
            loading: [false; 2],
            list_err: [None, None],
            sel: [0; 2],
            searches: [String::new(), String::new()],
            editing: false,
            downloads: HashMap::new(),
            status: None,
            cfg: Config::default(),
            loaded: [None, None],
        };
        v.apply(ModelsMsg::Listed(Kind::Asr, Ok(vec![cand(Kind::Asr, "a/parakeet-v3", "int8", 700 << 20), cand(Kind::Asr, "a/parakeet-v3", "fp32", 2500 << 20)])));
        v.apply(ModelsMsg::Listed(Kind::Vad, Ok(vec![cand(Kind::Vad, "a/silero", "", 2 << 20)])));
        v
    }

    fn render(v: &ModelsView) -> String {
        let mut t = Terminal::new(TestBackend::new(110, 20)).unwrap();
        t.draw(|f| v.draw(f)).unwrap();
        let b = t.backend().buffer().clone();
        (0..20).map(|y| (0..110).map(|x| b[(x, y)].symbol().to_string()).collect::<String>()).collect::<Vec<_>>().join("\n")
    }

    #[test]
    fn lists_candidates_with_details_and_limitations() {
        let s = render(&view());
        assert!(s.contains("a/parakeet-v3") && s.contains("available"), "{s}");
        assert!(s.contains("Limitations") && s.contains("400 s"), "{s}");
        assert!(s.contains("ASR (2)") && s.contains("VAD (1)"), "{s}");
    }

    #[test]
    fn enter_on_an_available_model_starts_a_download_once() {
        let mut v = view();
        let a = v.handle_key(key(KeyCode::Enter));
        assert_eq!(a, Action::Download(Box::new(CandidateRef { kind: Kind::Asr, id: "a__parakeet-v3--int8".into() })));
        assert_eq!(v.handle_key(key(KeyCode::Enter)), Action::None, "second press while downloading does nothing");
        assert!(render(&v).contains("↓ 0%"));
    }

    #[test]
    fn arrows_switch_section_and_move_selection() {
        let mut v = view();
        v.handle_key(key(KeyCode::Down));
        assert_eq!(v.selected().unwrap().id, "a__parakeet-v3--fp32");
        v.handle_key(key(KeyCode::Down)); // clamps at the end
        assert_eq!(v.selected().unwrap().id, "a__parakeet-v3--fp32");
        v.handle_key(key(KeyCode::Left));
        assert_eq!(v.selected().unwrap().id, "a__silero--");
    }

    #[test]
    fn search_edits_then_fetches() {
        let mut v = view();
        v.handle_key(key(KeyCode::Char('/')));
        for c in "tdt".chars() {
            v.handle_key(key(KeyCode::Char(c)));
        }
        assert!(render(&v).contains("search: tdt▌"));
        assert_eq!(v.handle_key(key(KeyCode::Enter)), Action::Fetch(Kind::Asr, Some("tdt".into())));
    }

    #[test]
    fn typing_q_while_searching_does_not_quit() {
        let mut v = view();
        v.handle_key(key(KeyCode::Char('/')));
        assert_eq!(v.handle_key(key(KeyCode::Char('q'))), Action::None);
        assert_eq!(v.handle_key(key(KeyCode::Esc)), Action::None); // closes the search box only
        assert_eq!(v.handle_key(key(KeyCode::Esc)), Action::Back);
    }

    #[test]
    fn failed_download_and_network_error_are_shown() {
        let mut v = view();
        v.apply(ModelsMsg::Failed("x".into(), "checksum mismatch".into()));
        assert!(render(&v).contains("checksum mismatch"));
        v.apply(ModelsMsg::Listed(Kind::Vad, Err("offline".into())));
        v.status = None;
        v.handle_key(key(KeyCode::Left));
        assert!(render(&v).contains("could not reach Hugging Face: offline"));
    }

    #[test]
    fn restart_notice_appears_when_selection_differs_from_loaded() {
        let mut v = view();
        v.loaded = [None, Some("old".into())];
        v.cfg.set(Kind::Asr, "new");
        assert!(render(&v).contains("Restart voice-rs"));
    }
}

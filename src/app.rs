//! `voice-rs app`: the dictation app. A terminal UI, a global hotkey and a floating overlay.
//!
//!   ⌘.  (anywhere)   ─┐
//!   Space (in the TUI)├─► toggle recording ─► live partials in the TUI ─► stop ─► transcribe
//!                     ┘                                                          │
//!   floating pill: 🔴 Recording → 🟠 Transcribing → 🟢 Copied    paste anywhere ◄─┘ clipboard
//!
//! Everything UI-related runs on the MAIN thread in one loop:
//!   1. pump the macOS event loop (this is what delivers global-hotkey presses and draws the overlay)
//!   2. handle hotkey presses
//!   3. handle events from the engine thread (src/engine.rs), update the overlay and the TUI state
//!   4. draw the TUI, and wait ~20 ms for a key press (which also paces the loop)
//! The slow work (the models) lives on the engine thread, so this loop never blocks.

use crate::audio::{self, Recording};
use crate::dictate::cue;
use crate::doubletap::DoubleTap;
use crate::engine::{self, Cmd};
use crate::models;
use crate::models_view::{spawn_fetch, spawn_install, Action, ModelsMsg, ModelsView};
use crate::history::History;
use crate::live::LiveEvent;
use crate::overlay::{last_words, Overlay, Phase, LIVE_WORDS, WAVE_BARS};
use crate::tui;
use crate::Pipeline;
use anyhow::{anyhow, Result};
use crossterm::event::{self, Event as KeyEvt, KeyCode, KeyEventKind, KeyModifiers};
use global_hotkey::hotkey::HotKey;
use global_hotkey::{GlobalHotKeyEvent, GlobalHotKeyManager, HotKeyState};
use std::collections::VecDeque;
use std::sync::mpsc::{self, Sender};
use std::time::{Duration, Instant};

pub struct Opts {
    /// e.g. "cmd+." (modifiers: ctrl, alt/option, shift, cmd/super).
    pub key: String,
    pub device: Option<String>,
    pub sound: bool,
    /// Double-tap window; `None` = a single press triggers (old behaviour).
    pub double_tap: Option<Duration>,
    /// SQLite file for the transcription history.
    pub db: std::path::PathBuf,
}

/// How long the "Copied" / error pill stays on screen.
/// How many past dictations the UI loads on start.
const HISTORY_SHOWN: usize = 50;

/// How many entries the history panel loads when opened.
const HISTORY_PANEL: usize = 500;

const OVERLAY_LINGER: Duration = Duration::from_millis(1400);

// ---------------------------------------------------------------------------------------------
// Platform event loop. On macOS, global-hotkey events and the overlay window only work while the
// main thread runs the AppKit event loop, so we pump it by hand once per iteration.
// ---------------------------------------------------------------------------------------------

#[cfg(target_os = "macos")]
struct Platform {
    app: objc2::rc::Retained<objc2_app_kit::NSApplication>,
}

#[cfg(target_os = "macos")]
impl Platform {
    fn init() -> Option<Self> {
        use objc2_app_kit::{NSApplication, NSApplicationActivationPolicy};
        let mtm = objc2::MainThreadMarker::new()?;
        let app = NSApplication::sharedApplication(mtm);
        // "Accessory": no Dock icon, no menu bar, never takes focus from the app you're typing in.
        app.setActivationPolicy(NSApplicationActivationPolicy::Accessory);
        app.finishLaunching();
        Some(Self { app })
    }

    /// Dispatch every pending event without waiting.
    fn pump(&self) {
        use objc2_app_kit::NSEventMask;
        use objc2_foundation::{NSDate, NSDefaultRunLoopMode};
        loop {
            let ev = unsafe {
                self.app.nextEventMatchingMask_untilDate_inMode_dequeue(
                    NSEventMask::Any,
                    Some(&NSDate::distantPast()), // distantPast = poll, don't wait
                    NSDefaultRunLoopMode,
                    true,
                )
            };
            match ev {
                Some(e) => self.app.sendEvent(&e),
                None => break,
            }
        }
    }
}

#[cfg(not(target_os = "macos"))]
struct Platform;
#[cfg(not(target_os = "macos"))]
impl Platform {
    fn init() -> Option<Self> {
        Some(Self)
    }
    fn pump(&self) {}
}

// ---------------------------------------------------------------------------------------------

/// State shared by the hotkey and the Space key: start/stop recording.
struct Controller {
    rec: Option<Recording>,
    busy: bool, // a recording is being transcribed
    engine: Sender<Cmd>,
    device: Option<String>,
    sound: bool,
    overlay: Option<Overlay>,
    hide_overlay_at: Option<Instant>,
    /// pill while recording: start time, recent loudness values, live caption, last redraw
    rec_started: Instant,
    levels: VecDeque<f32>,
    caption: String,
    last_refresh: Instant,
}

impl Controller {
    fn show(&mut self, phase: Phase) {
        if let Some(o) = &self.overlay {
            o.set(phase);
        }
        // Result pills fade away on their own; "Recording"/"Transcribing" stay until replaced.
        self.hide_overlay_at = match phase {
            Phase::Copied | Phase::NoSpeech | Phase::Failed => Some(Instant::now() + OVERLAY_LINGER),
            _ => None,
        };
    }

    /// Start recording if idle, stop if recording, ignore while transcribing.
    /// Returns an error message to display, if any.
    fn toggle(&mut self) -> Option<String> {
        if let Some(rec) = self.rec.take() {
            rec.stop(); // stop the mic first so the worker sees every captured sample
            self.busy = true;
            let _ = self.engine.send(Cmd::Stop);
            self.show(Phase::Transcribing);
            return None;
        }
        if self.busy {
            cue(self.sound, "Basso");
            return Some("still transcribing the previous recording".into());
        }
        match audio::start_recording(self.device.as_deref()) {
            Ok(rec) => {
                let (buf, rate) = rec.shared();
                let _ = self.engine.send(Cmd::Start { buf, rate });
                self.rec = Some(rec);
                self.rec_started = Instant::now();
                self.levels.clear();
                self.caption.clear();
                cue(self.sound, "Tink");
                self.show(Phase::Recording);
                None
            }
            Err(e) => {
                cue(self.sound, "Basso");
                self.show(Phase::Failed);
                Some(format!("could not start recording: {e:#}"))
            }
        }
    }

    /// Redraw the recording pill (timer, waveform, caption) about 15 times a second.
    fn refresh_pill(&mut self) {
        if self.rec.is_none() || self.last_refresh.elapsed() < Duration::from_millis(66) {
            return;
        }
        self.last_refresh = Instant::now();
        if let Some(o) = &self.overlay {
            let levels: Vec<f32> = self.levels.iter().copied().collect();
            o.set_recording(self.rec_started.elapsed().as_secs(), &levels, &self.caption);
        }
    }

    /// React to an engine event with overlay + sound (the TUI state is updated separately).
    fn on_event(&mut self, e: &LiveEvent) {
        match e {
            LiveEvent::Partial(text) if self.rec.is_some() => {
                // Live caption: the last few words (ignored once we've stopped).
                self.caption = last_words(text, LIVE_WORDS);
            }
            LiveEvent::Level(l) if self.rec.is_some() => {
                self.levels.push_back(*l);
                if self.levels.len() > WAVE_BARS {
                    self.levels.pop_front();
                }
            }
            LiveEvent::Transcribing => {
                self.busy = true;
                self.show(Phase::Transcribing);
            }
            LiveEvent::Copied => {
                self.busy = false;
                cue(self.sound, "Glass");
                self.show(Phase::Copied);
            }
            LiveEvent::NoSpeech => {
                self.busy = false;
                cue(self.sound, "Basso");
                self.show(Phase::NoSpeech);
            }
            LiveEvent::Error(_) => {
                self.busy = false;
                cue(self.sound, "Basso");
                self.show(Phase::Failed);
            }
            _ => {}
        }
    }
}

pub fn run(pipeline: Pipeline, opts: Opts, env: ort::environment::Environment) -> Result<()> {
    let hotkey: HotKey = opts.key.parse().map_err(|e| anyhow!("bad --key {:?}: {e}", opts.key))?;
    let device_name = audio::resolve_device_name(opts.device.as_deref())?;

    // These must be created on the main thread, before the TUI takes over the terminal.
    let platform = Platform::init().ok_or_else(|| anyhow!("could not start the platform event loop"))?;
    let overlay = Overlay::new();
    let manager = GlobalHotKeyManager::new().map_err(|e| anyhow!("hotkey manager: {e}"))?;
    let registered = manager.register(hotkey);
    let mut hotkey_on = registered.is_ok();

    let (tx, rx) = mpsc::channel::<LiveEvent>();
    // History: open the database, show recent entries, and let the engine append new ones.
    let (history, history_err) = match History::open(&opts.db) {
        Ok(h) => (Some(h), None),
        Err(e) => (None, Some(format!("history disabled: {e:#}"))),
    };
    let past: Vec<String> = history
        .as_ref()
        .and_then(|h| h.recent(HISTORY_SHOWN, None).ok())
        .map(|v| v.into_iter().map(|e| e.text).collect())
        .unwrap_or_default();
    // The engine owns the writing connection; the UI keeps its own to read (SQLite allows both).
    let reader = history.as_ref().and_then(|_| History::open(&opts.db).ok());
    let engine = engine::spawn(pipeline, tx, history);

    let label = if opts.double_tap.is_some() { format!("{} ×2", opts.key) } else { opts.key.clone() };
    let mut taps = opts.double_tap.map_or_else(DoubleTap::single, DoubleTap::new);
    let mut app = tui::App::new(device_name).with_dictation(label, hotkey_on);
    if let Err(e) = &registered {
        app.apply(LiveEvent::Error(format!(
            "could not register {:?} (is another app using it?): {e}. Space still works.",
            opts.key
        )));
    }
    app.load_history(past);
    if let Some(m) = history_err {
        app.apply(LiveEvent::Error(m));
    }
    let mut ctl = Controller {
        rec: None,
        busy: false,
        engine,
        device: opts.device.clone(),
        sound: opts.sound,
        overlay,
        hide_overlay_at: None,
        rec_started: Instant::now(),
        levels: VecDeque::new(),
        caption: String::new(),
        last_refresh: Instant::now(),
    };

    let mut terminal = ratatui::init();
    let hk_rx = GlobalHotKeyEvent::receiver();
    // The Models screen (Tab): created on first use; background fetches/downloads report here.
    let mut mview: Option<ModelsView> = None;
    let (mtx, mrx) = mpsc::channel::<ModelsMsg>();

    let result = (|| -> Result<()> {
        loop {
            platform.pump();

            // 2. global hotkey presses (ignore releases and key auto-repeat of a held key)
            while let Ok(ev) = hk_rx.try_recv() {
                if ev.id == hotkey.id() && ev.state == HotKeyState::Pressed && hotkey_on {
                    // Only a completed double tap starts or stops recording.
                    if taps.press(Instant::now()) {
                        if let Some(msg) = ctl.toggle() {
                            app.apply(LiveEvent::Error(msg));
                        }
                    }
                }
            }
            app.set_armed(taps.armed(Instant::now()));

            // 3. engine events
            while let Ok(e) = rx.try_recv() {
                ctl.on_event(&e);
                app.apply(e);
            }
            ctl.refresh_pill();
            if ctl.hide_overlay_at.is_some_and(|t| Instant::now() >= t) {
                ctl.show(Phase::Hidden);
            }

            while let Ok(m) = mrx.try_recv() {
                if let Some(v) = mview.as_mut() {
                    v.apply(m);
                }
            }

            // 4. draw, then wait up to 20 ms for a key
            terminal.draw(|f| match &mview {
                Some(v) => v.draw(f),
                None => app.draw(f),
            })?;
            if event::poll(Duration::from_millis(20))? {
                if let KeyEvt::Key(k) = event::read()? {
                    if k.kind != KeyEventKind::Press {
                        continue;
                    }
                    if let Some(v) = mview.as_mut() {
                        match v.handle_key(k) {
                            Action::None => {}
                            Action::Back => mview = None,
                            Action::Quit => break,
                            Action::Fetch(kind, q) => {
                                v.mark_loading(kind);
                                spawn_fetch(kind, q, mtx.clone());
                            }
                            Action::Download(r) => {
                                if let Some(c) = v.candidate(&r) {
                                    spawn_install(c, env.clone(), mtx.clone());
                                }
                            }
                            Action::Use(kind, id) => {
                                let mut cfg = models::Config::load();
                                cfg.set(kind, &id);
                                match cfg.save() {
                                    Ok(()) => v.used(kind, &id),
                                    Err(e) => v.apply(ModelsMsg::Failed(id, format!("could not save config: {e:#}"))),
                                }
                            }
                        }
                        continue;
                    }
                    if app.help_open() {
                        app.toggle_help(); // any key closes the help
                        continue;
                    }
                    if app.picker_open() {
                        match k.code {
                            KeyCode::Up => app.picker_move(-1),
                            KeyCode::Down => app.picker_move(1),
                            KeyCode::Enter => {
                                if let Some(name) = app.close_picker(true) {
                                    ctl.device = Some(name.clone());
                                    app.set_device(name);
                                }
                            }
                            KeyCode::Esc => {
                                app.close_picker(false);
                            }
                            KeyCode::Char('c') if k.modifiers.contains(KeyModifiers::CONTROL) => break,
                            _ => {}
                        }
                        continue;
                    }
                    if app.history_open() {
                        // History panel: scroll, or close. Everything else is ignored.
                        match k.code {
                            KeyCode::Up => app.scroll_history(1),
                            KeyCode::Down => app.scroll_history(-1),
                            KeyCode::PageUp => app.scroll_history(10),
                            KeyCode::PageDown => app.scroll_history(-10),
                            KeyCode::Char('t') | KeyCode::Esc => app.close_history(),
                            KeyCode::Char('c') if k.modifiers.contains(KeyModifiers::CONTROL) => break,
                            _ => {}
                        }
                        continue;
                    }
                    match k.code {
                        KeyCode::Tab => {
                            let mut v = ModelsView::new();
                            for kind in [models::Kind::Vad, models::Kind::Asr] {
                                if v.needs_fetch(kind) {
                                    v.mark_loading(kind);
                                    spawn_fetch(kind, None, mtx.clone());
                                }
                            }
                            mview = Some(v);
                        }
                        KeyCode::Char('q') | KeyCode::Esc => break,
                        KeyCode::Char('c') if k.modifiers.contains(KeyModifiers::CONTROL) => break,
                        KeyCode::Char('c') => app.clear(),
                        KeyCode::Char(' ') => {
                            if let Some(msg) = ctl.toggle() {
                                app.apply(LiveEvent::Error(msg));
                            }
                        }
                        KeyCode::Char('?') => app.toggle_help(),
                        KeyCode::Char('m') => {
                            if ctl.rec.is_some() || ctl.busy {
                                app.apply(LiveEvent::Error("stop the recording before changing the microphone".into()));
                            } else {
                                match audio::list_input_devices() {
                                    Ok(d) => app.open_picker(d, &app.device().to_string()),
                                    Err(e) => app.apply(LiveEvent::Error(format!("could not list microphones: {e:#}"))),
                                }
                            }
                        }
                        KeyCode::Char('t') => match reader.as_ref().map(|r| r.recent(HISTORY_PANEL, None)) {
                            Some(Ok(entries)) => app.open_history(entries),
                            Some(Err(e)) => app.apply(LiveEvent::Error(format!("history: {e:#}"))),
                            None => app.apply(LiveEvent::Error("history is disabled".into())),
                        },
                        KeyCode::Char('h') => {
                            // Enable / disable the global hotkey without leaving the app.
                            if hotkey_on {
                                let _ = manager.unregister(hotkey);
                                hotkey_on = false;
                                taps.reset();
                            } else if manager.register(hotkey).is_ok() {
                                hotkey_on = true;
                            }
                            app.set_hotkey_enabled(hotkey_on);
                        }
                        _ => {}
                    }
                }
            }
        }
        Ok(())
    })();

    ratatui::restore();
    ctl.show(Phase::Hidden);
    drop(ctl.rec.take()); // make sure the microphone is released
    result
}

/// `voice-rs overlay-demo`: cycle the floating pill through its states (for checking it looks right).
pub fn overlay_demo() -> Result<()> {
    let platform = Platform::init().ok_or_else(|| anyhow!("no platform event loop"))?;
    let overlay = Overlay::new().ok_or_else(|| anyhow!("overlay unavailable on this platform"))?;
    for phase in [Phase::Recording, Phase::Transcribing, Phase::Copied, Phase::NoSpeech, Phase::Hidden] {
        overlay.set(phase);
        println!("showing {phase:?}");
        let start = Instant::now();
        let until = start + Duration::from_millis(2500);
        while Instant::now() < until {
            if phase == Phase::Recording {
                // fake moving waveform, timer and caption so the recording pill can be eyeballed
                let t = start.elapsed().as_secs_f32();
                let levels: Vec<f32> = (0..WAVE_BARS).map(|i| (t * 6.0 - i as f32 * 0.7).sin() * 0.5 + 0.5).collect();
                let caption = if t > 1.0 { last_words("this is a demo of the live caption text", LIVE_WORDS) } else { String::new() };
                overlay.set_recording(t as u64, &levels, &caption);
            }
            platform.pump();
            std::thread::sleep(Duration::from_millis(20));
        }
    }
    Ok(())
}

/// `voice-rs engine-sim <wav>`: run the dictation engine headlessly, feeding a WAV file as if it
/// were the microphone. Start, stream in real time, Stop; print every event. Copies to the clipboard.
pub fn engine_sim(pipeline: Pipeline, samples_16k: Vec<f32>) -> Result<()> {
    use std::sync::{Arc, Mutex};
    let mut samples = audio::resample(&samples_16k, 16_000, 48_000)?; // pretend it's a 48 kHz mic
    samples.extend(std::iter::repeat(0.0).take(24_000)); // half a second of trailing silence
    let (tx, rx) = mpsc::channel::<LiveEvent>();
    let engine = engine::spawn(pipeline, tx, History::open(&crate::history::default_path()).ok());
    let buf = Arc::new(Mutex::new(Vec::new()));
    engine.send(Cmd::Start { buf: buf.clone(), rate: 48_000 })?;

    let t0 = Instant::now();
    let feeder = std::thread::spawn({
        let buf = buf.clone();
        move || {
            for block in samples.chunks(4_800) {
                buf.lock().unwrap().extend_from_slice(block);
                std::thread::sleep(Duration::from_millis(100)); // real time
            }
        }
    });
    let mut stopped = false;
    // The level meter must keep ticking while the model is busy: track the longest gap between events.
    let mut last_level = Instant::now();
    let mut max_gap = Duration::ZERO;
    loop {
        if feeder.is_finished() && !stopped {
            engine.send(Cmd::Stop)?;
            stopped = true;
        }
        match rx.recv_timeout(Duration::from_millis(100)) {
            Ok(LiveEvent::Level(_)) if !stopped => {
                max_gap = max_gap.max(last_level.elapsed());
                last_level = Instant::now();
            }
            Ok(LiveEvent::Vad(_) | LiveEvent::Level(_)) => {}
            Ok(e) => {
                println!("[{:5.1}s] {e:?}", t0.elapsed().as_secs_f32());
                if matches!(e, LiveEvent::Copied | LiveEvent::NoSpeech | LiveEvent::Error(_)) {
                    println!("longest gap between meter updates while recording: {} ms", max_gap.as_millis());
                    break;
                }
            }
            Err(_) => {}
        }
        if t0.elapsed() > Duration::from_secs(120) {
            return Err(anyhow!("timed out"));
        }
    }
    Ok(())
}

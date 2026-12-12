//! Global-hotkey dictation: press a key anywhere, speak, and the transcript lands on the clipboard.
//!
//!   hotkey ──► start mic ──(hotkey again, or release in --hold mode)──► stop
//!                                                                         │
//!   paste anywhere with ⌘V / Ctrl+V ◄── clipboard ◄── Parakeet ◄── VAD trim
//!
//! Threads:
//!   main thread    owns the hotkey manager and the microphone, and runs the OS event loop
//!                  (macOS delivers global-hotkey events only to a running main-thread loop;
//!                  the audio stream also has to stay on the thread that created it)
//!   worker thread  owns the models; takes finished recordings, transcribes, copies, plays sounds
//! Inference is kept off the main thread so a slow model pass can never make key presses lag.

use crate::audio::{self, Recording};
use crate::Pipeline;
use anyhow::{anyhow, Result};
use global_hotkey::hotkey::HotKey;
use global_hotkey::{GlobalHotKeyEvent, GlobalHotKeyManager, HotKeyState};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant};

pub struct Opts {
    /// e.g. "ctrl+alt+space". Modifiers: ctrl, alt/option, shift, cmd/super.
    pub key: String,
    /// Hold to talk (release stops) instead of press-to-start / press-to-stop.
    pub hold: bool,
    pub device: Option<String>,
    pub sound: bool,
}

/// Recordings longer than this are stopped automatically (a forgotten toggle shouldn't record forever).
const MAX_RECORDING: Duration = Duration::from_secs(120);

/// What the hotkey does, given the current state. Pure logic, so it can be unit tested.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum Action {
    Start,
    Stop,
    Ignore,
}

pub fn decide(hold: bool, state: HotKeyState, recording: bool) -> Action {
    match (hold, state, recording) {
        // Toggle mode: each press flips between recording and not recording; releases are ignored.
        (false, HotKeyState::Pressed, false) => Action::Start,
        (false, HotKeyState::Pressed, true) => Action::Stop,
        // Hold mode: press starts, release stops. Key auto-repeat re-sends Pressed, so a press
        // while already recording must be ignored.
        (true, HotKeyState::Pressed, false) => Action::Start,
        (true, HotKeyState::Released, true) => Action::Stop,
        _ => Action::Ignore,
    }
}

/// Put `text` on the system clipboard.
pub fn copy_to_clipboard(text: &str) -> Result<()> {
    arboard::Clipboard::new()
        .map_err(|e| anyhow!("clipboard unavailable: {e}"))?
        .set_text(text.to_string())
        .map_err(|e| anyhow!("could not set clipboard: {e}"))
}

/// Short audible cue. The terminal is in the background when you use a global hotkey, so sound
/// is the feedback you actually notice. macOS only; elsewhere this does nothing.
pub fn cue(enabled: bool, name: &str) {
    #[cfg(target_os = "macos")]
    if enabled {
        let _ = std::process::Command::new("afplay")
            .arg(format!("/System/Library/Sounds/{name}.aiff"))
            .spawn();
    }
    #[cfg(not(target_os = "macos"))]
    let _ = (enabled, name);
}

fn say(msg: &str) {
    println!("[{}] {msg}", chrono::Local::now().format("%H:%M:%S"));
}

/// Run until the process is killed (Ctrl-C).
pub fn run(mut pipeline: Pipeline, opts: Opts) -> Result<()> {
    let hotkey: HotKey = opts.key.parse().map_err(|e| anyhow!("bad --key {:?}: {e}", opts.key))?;
    let manager = GlobalHotKeyManager::new().map_err(|e| anyhow!("hotkey manager: {e}"))?;
    manager
        .register(hotkey)
        .map_err(|e| anyhow!("could not register {:?} (already used by another app?): {e}", opts.key))?;

    pipeline.quiet = true;
    let busy = Arc::new(AtomicBool::new(false)); // true while a recording is being transcribed
    let (job_tx, job_rx) = mpsc::channel::<Vec<f32>>();

    // Worker: transcribe -> clipboard.
    let worker_busy = busy.clone();
    let sound = opts.sound;
    std::thread::spawn(move || {
        for samples in job_rx {
            let t = Instant::now();
            let secs = samples.len() as f32 / 16_000.0;
            match pipeline.run(samples) {
                Ok(text) if text.trim().is_empty() => {
                    say("no speech detected; clipboard unchanged");
                    cue(sound, "Basso");
                }
                Ok(text) => match copy_to_clipboard(&text) {
                    Ok(()) => {
                        say(&format!("copied ({secs:.1}s audio, {:.2}s): {text}", t.elapsed().as_secs_f32()));
                        cue(sound, "Glass");
                    }
                    Err(e) => {
                        say(&format!("transcribed but {e}\n  text: {text}"));
                        cue(sound, "Basso");
                    }
                },
                Err(e) => {
                    say(&format!("transcription failed: {e:#}"));
                    cue(sound, "Basso");
                }
            }
            worker_busy.store(false, Ordering::SeqCst);
        }
    });

    let mode = if opts.hold { "hold to talk" } else { "press to start, press again to stop" };
    say(&format!("ready: {}  ({mode}). Ctrl-C to quit.", opts.key));

    let mut recording: Option<(Recording, Instant)> = None;
    let rx = GlobalHotKeyEvent::receiver();

    loop {
        pump_events(Duration::from_millis(30));

        while let Ok(ev) = rx.try_recv() {
            if ev.id != hotkey.id() {
                continue;
            }
            match decide(opts.hold, ev.state, recording.is_some()) {
                Action::Start => {
                    if busy.load(Ordering::SeqCst) {
                        say("still transcribing the previous recording; ignored");
                        cue(opts.sound, "Basso");
                        continue;
                    }
                    match audio::start_recording(opts.device.as_deref()) {
                        Ok(rec) => {
                            cue(opts.sound, "Tink");
                            say("recording...");
                            recording = Some((rec, Instant::now()));
                        }
                        Err(e) => say(&format!("could not start recording: {e:#}")),
                    }
                }
                Action::Stop => stop_and_submit(&mut recording, &job_tx, &busy),
                Action::Ignore => {}
            }
        }

        // Safety cap for forgotten recordings.
        if recording.as_ref().is_some_and(|(_, t)| t.elapsed() > MAX_RECORDING) {
            say("recording limit reached; stopping");
            stop_and_submit(&mut recording, &job_tx, &busy);
        }
    }
}

fn stop_and_submit(recording: &mut Option<(Recording, Instant)>, tx: &mpsc::Sender<Vec<f32>>, busy: &AtomicBool) {
    let Some((rec, started)) = recording.take() else { return };
    match rec.finish() {
        Ok(samples) => {
            say(&format!("stopped after {:.1}s; transcribing...", started.elapsed().as_secs_f32()));
            busy.store(true, Ordering::SeqCst);
            let _ = tx.send(samples);
        }
        Err(e) => say(&format!("could not finish recording: {e:#}")),
    }
}

/// Let the OS deliver events (including global-hotkey presses) for up to `d`.
#[cfg(target_os = "macos")]
fn pump_events(d: Duration) {
    use core_foundation::runloop::{kCFRunLoopDefaultMode, CFRunLoop};
    // Runs the main thread's run loop; hotkey events are dispatched while it runs.
    let _ = CFRunLoop::run_in_mode(unsafe { kCFRunLoopDefaultMode }, d, true);
}

#[cfg(not(target_os = "macos"))]
fn pump_events(d: Duration) {
    // Linux (X11): global-hotkey spawns its own listener thread. Windows would need a message
    // loop here; not implemented.
    std::thread::sleep(d);
}

#[cfg(test)]
mod tests {
    use super::*;
    use HotKeyState::{Pressed, Released};

    #[test]
    fn toggle_mode_flips_on_each_press() {
        assert_eq!(decide(false, Pressed, false), Action::Start);
        assert_eq!(decide(false, Pressed, true), Action::Stop);
    }

    #[test]
    fn toggle_mode_ignores_release() {
        assert_eq!(decide(false, Released, false), Action::Ignore);
        assert_eq!(decide(false, Released, true), Action::Ignore);
    }

    #[test]
    fn hold_mode_press_starts_release_stops() {
        assert_eq!(decide(true, Pressed, false), Action::Start);
        assert_eq!(decide(true, Released, true), Action::Stop);
    }

    #[test]
    fn hold_mode_ignores_key_repeat_and_stray_release() {
        assert_eq!(decide(true, Pressed, true), Action::Ignore); // auto-repeat while held
        assert_eq!(decide(true, Released, false), Action::Ignore);
    }

    #[test]
    fn default_and_custom_keys_parse() {
        for k in ["ctrl+alt+space", "cmd+shift+d", "alt+F5", "ctrl+shift+KeyV"] {
            assert!(k.parse::<HotKey>().is_ok(), "{k} should parse");
        }
        assert!("ctrl+alt+".parse::<HotKey>().is_err());
    }
}

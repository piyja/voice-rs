//! voice-rs: Parakeet + Silero VAD on ONNX Runtime.
//!
//!   voice-rs inspect                          print the ONNX I/O contract of every model
//!   voice-rs transcribe <file.wav> [--no-vad] 16 kHz mono WAV -> text
//!   voice-rs app [--key cmd+.] [--single] [--tap-ms 350] [--device <name>] [--no-sound]   (also the default with no arguments)
//!                                             TUI + global hotkey + floating overlay -> clipboard
//!   voice-rs hotkey [--key cmd+.] [--hold] [--device <name>] [--no-sound]
//!                                             global hotkey -> record -> transcribe -> clipboard
//!   voice-rs devices                          list input devices
//!   voice-rs mic [--device <name>] [--no-vad] record from the microphone, Enter to start/stop

mod app;
mod asr;
mod audio;
mod dictate;
mod doubletap;
mod engine;
mod history;
mod live;
mod models;
mod models_view;
mod overlay;
mod segmenter;
mod tui;
mod vad;

use anyhow::{bail, Result};
use ort::environment::Environment;
use ort::session::Session;
use std::io::{self, BufRead, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex};
use std::time::Instant;

fn describe(env: &Environment, path: &str) -> Result<()> {
    let session = Session::builder(env)?.commit_from_file(path)?;
    println!("== {path}");
    for i in session.inputs() {
        println!("  in  {:<22} {:?}", i.name(), i.dtype());
    }
    for o in session.outputs() {
        println!("  out {:<22} {:?}", o.name(), o.dtype());
    }
    Ok(())
}

/// Read a WAV file as f32 mono, resampled to 16 kHz if needed.
fn read_wav(path: &str) -> Result<Vec<f32>> {
    let mut reader = hound::WavReader::open(path)?;
    let spec = reader.spec();
    let ch = spec.channels as usize;
    let raw: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().collect::<Result<_, _>>()?,
        hound::SampleFormat::Int => {
            let max = (1i64 << (spec.bits_per_sample - 1)) as f32;
            reader.samples::<i32>().map(|s| s.map(|v| v as f32 / max)).collect::<Result<_, _>>()?
        }
    };
    let mono: Vec<f32> = raw.chunks(ch).map(|f| f.iter().sum::<f32>() / ch as f32).collect();
    audio::resample(&mono, spec.sample_rate, audio::TARGET_RATE)
}

/// Save 16 kHz mono audio so a recording can be replayed/debugged with `transcribe`.
fn write_wav(path: &str, samples: &[f32]) -> Result<()> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: audio::TARGET_RATE,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut w = hound::WavWriter::create(path, spec)?;
    for &s in samples {
        w.write_sample((s.clamp(-1.0, 1.0) * i16::MAX as f32) as i16)?;
    }
    w.finalize()?;
    Ok(())
}

/// Models loaded once and reused: loading takes ~5 s, inference well under a second.
struct Pipeline {
    asr: asr::Asr,
    vad: vad::Vad,
    /// A second VAD instance for the live level meter, so it can run while `vad` / `asr` are busy.
    meter_vad: Option<vad::Vad>,
    use_vad: bool,
    /// Suppress the per-run VAD/ASR diagnostics (used by the background dictation mode).
    quiet: bool,
}

impl Pipeline {
    fn load(env: &Environment, use_vad: bool) -> Result<Self> {
        let t = Instant::now();
        use anyhow::Context;
        let (am, vm) = (models::active(models::Kind::Asr)?, models::active(models::Kind::Vad)?);
        let f = |role: &str| am.manifest.files.get(role).cloned().with_context(|| format!("model {} has no {role} file", am.manifest.id));
        let files = asr::AsrFiles { pre: f("pre")?, enc: f("enc")?, dec: f("dec")?, vocab: f("vocab")? };
        let asr = asr::Asr::load(env, &am.dir, &files)
            .with_context(|| format!("loading ASR model {:?} (is it a compatible Parakeet-TDT export?)", am.manifest.id))?;
        let vad_path = vm.dir.join(vm.manifest.files.get("model").context("VAD manifest has no model file")?);
        let vad = vad::Vad::load(env, &vad_path).with_context(|| format!("loading VAD model {:?}", vm.manifest.id))?;
        let meter_vad = vad::Vad::load(env, &vad_path).ok();
        eprintln!("models loaded in {:.2}s (ASR {}, VAD {})", t.elapsed().as_secs_f32(), am.manifest.id, vm.manifest.id);
        Ok(Self { asr, vad, meter_vad, use_vad, quiet: false })
    }

    /// 16 kHz mono samples -> (optional VAD trimming) -> text.
    fn run(&mut self, mut samples: Vec<f32>) -> Result<String> {
        let secs = samples.len() as f32 / 16_000.0;

        if self.use_vad {
            let t = Instant::now();
            let probs = self.vad.probabilities(&samples)?;
            let segs = segmenter::segment(&probs, samples.len(), &segmenter::SegmenterConfig::default());

            let trimmed = segmenter::trim(&samples, &segs);
            if !self.quiet {
                // One character per 32 ms chunk: █ speech, ▒ unsure, · silence
                let bar: String = probs
                    .iter()
                    .map(|&p| if p >= 0.5 { '█' } else if p >= 0.35 { '▒' } else { '·' })
                    .collect();
                eprintln!("VAD  {bar}");
                for s in &segs {
                    let (a, b) = s.secs();
                    eprintln!("  speech {a:6.2}s -> {b:6.2}s");
                }
                eprintln!(
                    "VAD kept {:.2}s of {secs:.2}s ({:.0}% removed) in {:.2}s",
                    trimmed.len() as f32 / 16_000.0,
                    100.0 * (1.0 - trimmed.len() as f32 / samples.len().max(1) as f32),
                    t.elapsed().as_secs_f32()
                );
            }
            if trimmed.is_empty() {
                return Ok(String::new()); // no speech detected
            }
            samples = trimmed;
        }

        let t = Instant::now();
        let text = self.asr.transcribe(&samples)?;
        let infer = t.elapsed().as_secs_f32();
        if !self.quiet {
            eprintln!(
                "ASR  {:.2}s of audio in {infer:.2}s (RTF {:.3})",
                samples.len() as f32 / 16_000.0,
                infer / (samples.len() as f32 / 16_000.0)
            );
        }
        Ok(text)
    }
}

/// Start the live worker thread. Any error it hits is reported to the UI as an Error event.
fn spawn_worker(
    p: Pipeline,
    buf: Arc<Mutex<Vec<f32>>>,
    rate: u32,
    tx: Sender<live::LiveEvent>,
    stop: Arc<AtomicBool>,
) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        let err_tx = tx.clone();
        if let Err(e) = live::run_worker(p.asr, p.vad, buf, rate, tx, stop, live::LiveConfig::default()) {
            let _ = err_tx.send(live::LiveEvent::Error(format!("{e:#}")));
        }
    })
}

/// Text rendering of live events, for the headless `live-sim` command.
fn print_event(t0: &Instant, e: &live::LiveEvent, in_speech_bar: &mut bool) {
    use live::LiveEvent::*;
    let t = t0.elapsed().as_secs_f32();
    match e {
        Vad(_) | Level(_) => {}
        Speaking(s) => {
            *in_speech_bar = *s;
            println!("[{t:5.1}s] {}", if *s { "-- speech started" } else { "-- speech ended" });
        }
        Partial(text) => println!("[{t:5.1}s] partial: {text}"),
        Final { text, audio_secs, infer_secs } => {
            println!("[{t:5.1}s] FINAL  : {text}   ({audio_secs:.1}s audio, {infer_secs:.2}s to transcribe)")
        }
        Error(m) => println!("[{t:5.1}s] ERROR  : {m}"),
        Recording(_) | Transcribing | Copied | NoSpeech => {}
    }
}

fn wait_enter(prompt: &str) -> Result<bool> {
    eprint!("{prompt}");
    io::stderr().flush()?;
    let mut line = String::new();
    Ok(io::stdin().lock().read_line(&mut line)? > 0) // false on EOF
}

fn main() -> Result<()> {
    // One environment per process; sessions borrow it.
    let env = ort::init().build()?;
    let args: Vec<String> = std::env::args().collect();
    let use_vad = !args.iter().any(|a| a == "--no-vad");

    match args.get(1).map(String::as_str) {
        Some("inspect") => {
            for m in [
                "models/silero_vad.onnx",
                "models/nemo128.onnx",
                "models/encoder-model.int8.onnx",
                "models/decoder_joint-model.int8.onnx",
            ] {
                if let Err(e) = describe(&env, m) {
                    println!("== {m}\n  error: {e}");
                }
            }
        }
        Some("transcribe") => {
            let Some(path) = args.get(2) else { bail!("usage: voice-rs transcribe <file.wav> [--no-vad]") };
            let samples = read_wav(path)?;
            let mut p = Pipeline::load(&env, use_vad)?;
            let text = p.run(samples)?;
            println!("{text}");
            if args.iter().any(|a| a == "--copy") && !text.is_empty() {
                dictate::copy_to_clipboard(&text)?;
                eprintln!("copied to clipboard");
            }
        }
        None | Some("app") => {
            // The dictation app: TUI + global hotkey + floating overlay.
            let value_of = |flag: &str| args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).cloned();
            let opts = app::Opts {
                key: value_of("--key").unwrap_or_else(|| "cmd+.".to_string()),
                device: value_of("--device"),
                sound: !args.iter().any(|a| a == "--no-sound"),
                // Double tap by default; --single = one press, --tap-ms <n> = window.
                db: value_of("--db").map(Into::into).unwrap_or_else(history::default_path),
                double_tap: if args.iter().any(|a| a == "--single") {
                    None
                } else {
                    Some(value_of("--tap-ms").and_then(|v| v.parse().ok()).map_or(doubletap::DEFAULT_WINDOW, std::time::Duration::from_millis))
                },
            };
            let p = Pipeline::load(&env, true)?;
            app::run(p, opts, env.clone())?;
        }
        Some("models") => {
            let sub = args.get(2).map(String::as_str);
            let kind = || models::parse_kind(args.get(3).map(String::as_str).unwrap_or(""));
            match sub {
                None | Some("list") => models::cli_list(&env, !args.iter().any(|a| a == "--offline"))?,
                Some("pull") => models::cli_pull(&env, kind()?, args.get(4).map(String::as_str))?,
                Some("use") => {
                    let id = args.get(4).ok_or_else(|| anyhow::anyhow!("usage: voice-rs models use <vad|asr> <id>"))?;
                    models::cli_use(kind()?, id)?;
                }
                Some("check") => {
                    let p = Pipeline::load(&env, true)?;
                    let mut p = p;
                    let silence = vec![0.0f32; 16_000];
                    let _ = p.asr.transcribe(&silence)?;
                    let _ = p.vad.probabilities(&silence)?;
                    println!("ok: the active ASR and VAD models load and run");
                }
                _ => bail!("usage: voice-rs models [list [--offline]] | pull <vad|asr> [id|owner/repo] | use <vad|asr> <id> | check"),
            }
        }
        Some("history") => {
            let value_of = |flag: &str| args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).cloned();
            let db = value_of("--db").map(Into::into).unwrap_or_else(history::default_path);
            let limit = value_of("--limit").and_then(|v| v.parse().ok()).unwrap_or(20);
            if let Some(i) = args.iter().position(|a| a == "play") {
                let id: i64 = args.get(i + 1).and_then(|v| v.parse().ok()).ok_or_else(|| anyhow::anyhow!("usage: voice-rs history play <id>"))?;
                return history::play(&db, id);
            }
            history::print(&db, limit, value_of("--search").as_deref())?;
        }
        Some("engine-sim") => {
            let Some(path) = args.get(2) else { bail!("usage: voice-rs engine-sim <file.wav>") };
            let samples = read_wav(path)?;
            let p = Pipeline::load(&env, true)?;
            app::engine_sim(p, samples)?;
        }
        Some("overlay-demo") => app::overlay_demo()?,
        Some("hotkey") => {
            let value_of = |flag: &str| args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).cloned();
            let opts = dictate::Opts {
                key: value_of("--key").unwrap_or_else(|| "cmd+.".to_string()),
                hold: args.iter().any(|a| a == "--hold"),
                device: value_of("--device"),
                sound: !args.iter().any(|a| a == "--no-sound"),
            };
            let p = Pipeline::load(&env, true)?;
            dictate::run(p, opts)?;
        }
        Some("live") => {
            // Live transcription with a terminal UI. Models load first (plain text), then the
            // TUI takes over the screen.
            let device = args.iter().position(|a| a == "--device").and_then(|i| args.get(i + 1)).cloned();
            let p = Pipeline::load(&env, true)?;
            let rec = audio::start_recording(device.as_deref())?;
            eprintln!("mic: {}", rec.device());
            let (buf, rate) = rec.shared();
            let name = rec.device().to_string();

            let (tx, rx) = std::sync::mpsc::channel();
            let stop = Arc::new(AtomicBool::new(false));
            let worker = spawn_worker(p, buf, rate, tx, stop.clone());
            let ui = tui::run(rx, name, stop.clone());

            stop.store(true, Ordering::Relaxed);
            let _ = worker.join();
            drop(rec); // stops the microphone
            ui?;
        }
        Some("live-sim") => {
            // Headless test of the live engine: stream a WAV file in real time (as if from a
            // 48 kHz mic) and print the events. No microphone or terminal UI needed.
            let Some(path) = args.get(2) else { bail!("usage: voice-rs live-sim <file.wav>") };
            let mut samples = audio::resample(&read_wav(path)?, 16_000, 48_000)?;
            samples.extend(std::iter::repeat(0.0).take(48_000 * 2)); // 2 s of trailing silence
            let p = Pipeline::load(&env, true)?;

            let buf = Arc::new(Mutex::new(Vec::new()));
            let (tx, rx) = std::sync::mpsc::channel();
            let stop = Arc::new(AtomicBool::new(false));
            let worker = spawn_worker(p, buf.clone(), 48_000, tx, stop.clone());

            let feeder = std::thread::spawn({
                let buf = buf.clone();
                move || {
                    for block in samples.chunks(4_800) {
                        // 100 ms of audio every 100 ms: real time
                        buf.lock().unwrap().extend_from_slice(block);
                        std::thread::sleep(std::time::Duration::from_millis(100));
                    }
                }
            });

            // Print events as they arrive; stop once the feeder is done and nothing new has
            // happened for 2 s (the worker may still be finishing the last sentence).
            let t0 = Instant::now();
            let mut last_vad_print = false;
            let mut quiet_since = Instant::now();
            loop {
                match rx.recv_timeout(std::time::Duration::from_millis(100)) {
                    Ok(e) => {
                        if !matches!(e, live::LiveEvent::Vad(_) | live::LiveEvent::Level(_)) {
                            quiet_since = Instant::now();
                        }
                        print_event(&t0, &e, &mut last_vad_print);
                    }
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                        if feeder.is_finished() && quiet_since.elapsed().as_secs_f32() > 2.0 {
                            break;
                        }
                    }
                    Err(_) => break,
                }
            }
            stop.store(true, Ordering::Relaxed);
            let _ = worker.join();
            let _ = feeder.join();
            // Drain anything produced during shutdown (the flushed last utterance).
            while let Ok(e) = rx.try_recv() {
                print_event(&t0, &e, &mut last_vad_print);
            }
        }
        Some("devices") => {
            for (i, d) in audio::list_input_devices()?.iter().enumerate() {
                println!("{i}: {d}");
            }
        }
        Some("mic") => {
            // --device <name-substring> picks a specific microphone
            let device = args.iter().position(|a| a == "--device").and_then(|i| args.get(i + 1)).cloned();
            let mut p = Pipeline::load(&env, use_vad)?;
            loop {
                if !wait_enter("\nPress Enter to START recording (Ctrl-C to quit)... ")? {
                    break;
                }
                let rec = audio::start_recording(device.as_deref())?;
                eprintln!("mic: {}", rec.device());
                wait_enter("Recording... press Enter to STOP. ")?;
                let samples = rec.finish()?;
                eprintln!("captured {:.2}s", samples.len() as f32 / 16_000.0);
                write_wav("last_recording.wav", &samples)?; // replay with: voice-rs transcribe last_recording.wav
                let text = p.run(samples)?;
                println!("\n>>> {text}");
            }
        }
        _ => bail!(
            "usage:\n  voice-rs [app] [--key cmd+.] [--single] [--tap-ms N] [--device <name>] [--no-sound]   dictation app (default)\n  voice-rs live [--device <name>]                                always-listening live transcription\n  voice-rs mic [--device <name>] [--no-vad]\n  voice-rs transcribe <file.wav> [--no-vad] [--copy]\n  voice-rs hotkey [--key cmd+.] [--hold]                         headless hotkey dictation\n  voice-rs history [--limit N] [--search text] [play <id>]       past dictations\n  voice-rs models [list] | pull <vad|asr> [id] | use <vad|asr> <id> | check   choose / download models\n  voice-rs devices | inspect\n(with cargo: cargo run --release -- app)"
        ),
    }
    Ok(())
}

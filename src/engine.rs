//! The dictation engine: two worker threads, so the level meter never waits for the model.
//!
//!   main thread          METER thread                         ASR thread
//!   ───────────          ────────────                         ──────────
//!   Cmd::Start ────────► fresh resampler + VAD state ───────► Job::Start
//!                        every ~30 ms: drain mic buffer,
//!                          → 16 kHz, VAD + loudness events     Job::Audio(chunk) ─► append to `pcm`
//!                          (LiveEvent::Vad / Level)            every ~600 ms: transcribe `pcm`
//!                          forward the audio ───────────────►    (LiveEvent::Partial)
//!   Cmd::Stop ─────────► last drain ─────────────────────────► Job::Stop
//!                                                              VAD-trim → transcribe → clipboard
//!                                                              LiveEvent::Transcribing, Final, Copied
//!
//! Why two threads: transcribing takes hundreds of milliseconds (more as the utterance grows).
//! When the meter shared a thread with the model, the bars froze during every partial pass.
//! Now the meter thread only does cheap work (resample + a tiny VAD model) and keeps ticking
//! while the ASR thread is busy; audio simply queues up for it.
//!
//! The microphone itself stays on the main thread (the OS audio stream must live on the thread
//! that created it); the meter thread only reads the shared sample buffer it is handed.

use crate::audio::StreamResampler;
use crate::dictate::copy_to_clipboard;
use crate::history::History;
use crate::live::LiveEvent;
use crate::vad::{Vad, CHUNK};
use crate::Pipeline;
use std::sync::mpsc::{self, RecvTimeoutError, Sender, TryRecvError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const RATE: usize = 16_000;
const PARTIAL_EVERY: Duration = Duration::from_millis(600);
/// Partials only look at the most recent audio so they stay cheap on long recordings.
const PARTIAL_WINDOW: usize = 15 * RATE;
const MIN_PARTIAL: usize = RATE / 2;

pub enum Cmd {
    /// Begin a session reading device-rate samples from `buf`.
    Start { buf: Arc<Mutex<Vec<f32>>>, rate: u32 },
    /// The mic has been stopped; finish up. Any samples still in the buffer are included.
    Stop,
}

/// Meter thread → ASR thread.
enum Job {
    Start,
    Audio(Vec<f32>), // 16 kHz mono
    Stop,
}

/// Parakeet wants a minimum amount of audio; pad very short clips with trailing zeros.
fn padded(audio: &[f32]) -> Vec<f32> {
    let mut v = audio.to_vec();
    if v.len() < RATE {
        v.resize(RATE, 0.0);
    }
    v
}

struct Meter {
    buf: Arc<Mutex<Vec<f32>>>,
    resampler: StreamResampler,
    pending: Vec<f32>, // 16 kHz samples not yet consumed by the VAD (less than one chunk)
}

/// Start the engine. Returns the command channel; events go to `tx`.
pub fn spawn(mut p: Pipeline, tx: Sender<LiveEvent>, history: Option<History>) -> Sender<Cmd> {
    let (cmd_tx, cmd_rx) = mpsc::channel::<Cmd>();
    let (job_tx, job_rx) = mpsc::channel::<Job>();
    p.quiet = true;
    let meter_vad = p.meter_vad.take();

    // ASR thread: owns the speech model.
    {
        let tx = tx.clone();
        std::thread::spawn(move || asr_loop(p, job_rx, tx, history));
    }

    // Meter thread: owns the command channel and its own small VAD instance.
    std::thread::spawn(move || meter_loop(meter_vad, cmd_rx, job_tx, tx));
    cmd_tx
}

fn meter_loop(mut vad: Option<Vad>, cmd_rx: mpsc::Receiver<Cmd>, jobs: Sender<Job>, tx: Sender<LiveEvent>) {
    let mut session: Option<Meter> = None;
    loop {
        // Idle: sleep until a command. Recording: wake every 30 ms to process audio.
        let cmd = if session.is_some() {
            match cmd_rx.recv_timeout(Duration::from_millis(30)) {
                Ok(c) => Some(c),
                Err(RecvTimeoutError::Timeout) => None,
                Err(RecvTimeoutError::Disconnected) => break,
            }
        } else {
            match cmd_rx.recv() {
                Ok(c) => Some(c),
                Err(_) => break,
            }
        };

        match cmd {
            Some(Cmd::Start { buf, rate }) if session.is_none() => {
                if let Some(v) = vad.as_mut() {
                    v.reset();
                }
                match StreamResampler::new(rate, RATE as u32) {
                    Ok(resampler) => {
                        session = Some(Meter { buf, resampler, pending: Vec::new() });
                        let _ = jobs.send(Job::Start);
                        let _ = tx.send(LiveEvent::Recording(true));
                    }
                    Err(e) => {
                        let _ = tx.send(LiveEvent::Error(format!("{e:#}")));
                    }
                }
            }
            Some(Cmd::Stop) => {
                if let Some(mut m) = session.take() {
                    let _ = tx.send(LiveEvent::Recording(false));
                    if let Err(e) = meter_step(&mut m, vad.as_mut(), &jobs, &tx) {
                        let _ = tx.send(LiveEvent::Error(format!("{e:#}")));
                    }
                    let _ = jobs.send(Job::Stop);
                }
            }
            _ => {}
        }

        if let Some(m) = session.as_mut() {
            if let Err(e) = meter_step(m, vad.as_mut(), &jobs, &tx) {
                let _ = tx.send(LiveEvent::Error(format!("{e:#}")));
            }
        }
    }
}

/// Drain the mic buffer: resample, forward to the ASR thread, and emit meter events.
fn meter_step(m: &mut Meter, mut vad: Option<&mut Vad>, jobs: &Sender<Job>, tx: &Sender<LiveEvent>) -> anyhow::Result<()> {
    let fresh = std::mem::take(&mut *m.buf.lock().unwrap());
    if fresh.is_empty() {
        return Ok(());
    }
    let converted = m.resampler.process(&fresh)?;
    if converted.is_empty() {
        return Ok(());
    }
    let _ = jobs.send(Job::Audio(converted.clone()));

    m.pending.extend(converted);
    let mut used = 0;
    while m.pending.len() - used >= CHUNK {
        let chunk = &m.pending[used..used + CHUNK];
        // Loudness for the pill's waveform: RMS, square-rooted so quiet speech still shows.
        let rms = (chunk.iter().map(|x| x * x).sum::<f32>() / CHUNK as f32).sqrt();
        let _ = tx.send(LiveEvent::Level((rms.sqrt() * 2.2).min(1.0)));
        if let Some(v) = vad.as_deref_mut() {
            let prob = v.step(chunk)?;
            let _ = tx.send(LiveEvent::Vad(prob));
        }
        used += CHUNK;
    }
    m.pending.drain(..used);
    Ok(())
}

/// ASR thread: collect audio, produce partials on a timer, and the final text on Stop.
fn asr_loop(mut p: Pipeline, jobs: mpsc::Receiver<Job>, tx: Sender<LiveEvent>, history: Option<History>) {
    let mut pcm: Vec<f32> = Vec::new();
    let mut recording = false;
    let mut last_partial = Instant::now();
    let mut last_partial_len = 0usize;

    loop {
        // Wait for work, then take everything already queued, so a partial always sees the newest
        // audio and a pending Stop is never delayed by a partial.
        let first = match jobs.recv_timeout(Duration::from_millis(30)) {
            Ok(j) => Some(j),
            Err(RecvTimeoutError::Timeout) => None,
            Err(RecvTimeoutError::Disconnected) => break,
        };
        let mut batch: Vec<Job> = first.into_iter().collect();
        loop {
            match jobs.try_recv() {
                Ok(j) => batch.push(j),
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => break,
            }
        }

        for job in batch {
            match job {
                Job::Start => {
                    pcm.clear();
                    recording = true;
                    last_partial = Instant::now();
                    last_partial_len = 0;
                }
                Job::Audio(chunk) if recording => pcm.extend(chunk),
                Job::Audio(_) => {}
                Job::Stop => {
                    if recording {
                        recording = false;
                        let audio = std::mem::take(&mut pcm);
                        if let Err(e) = finish(&mut p, audio, &tx, history.as_ref()) {
                            let _ = tx.send(LiveEvent::Error(format!("{e:#}")));
                        }
                    }
                }
            }
        }

        // Partial text (only while recording, and only if nothing newer is waiting).
        if recording
            && last_partial.elapsed() >= PARTIAL_EVERY
            && pcm.len() >= MIN_PARTIAL
            && pcm.len() >= last_partial_len + CHUNK
        {
            let from = pcm.len().saturating_sub(PARTIAL_WINDOW);
            match p.asr.transcribe(&padded(&pcm[from..])) {
                Ok(text) => {
                    let _ = tx.send(LiveEvent::Partial(text));
                }
                Err(e) => {
                    let _ = tx.send(LiveEvent::Error(format!("{e:#}")));
                }
            }
            last_partial = Instant::now();
            last_partial_len = pcm.len();
        }
    }
}

/// The recording is over: trim silence, transcribe, copy.
fn finish(p: &mut Pipeline, pcm: Vec<f32>, tx: &Sender<LiveEvent>, history: Option<&History>) -> anyhow::Result<()> {
    let _ = tx.send(LiveEvent::Transcribing);
    let audio_secs = pcm.len() as f32 / RATE as f32;
    // Save the raw recording before transcribing, so it is never lost (even on NoSpeech or a crash).
    let saved = history.and_then(|h| h.save_audio(&pcm, false));
    let t = Instant::now();
    let text = p.run(pcm.clone())?; // VAD trim + Parakeet
    if text.trim().is_empty() {
        let _ = tx.send(LiveEvent::NoSpeech);
        return Ok(());
    }
    let infer_secs = t.elapsed().as_secs_f32();
    let _ = tx.send(LiveEvent::Final { text: text.clone(), audio_secs, infer_secs });
    // Keep it in the history first, so a clipboard failure can't lose the transcript.
    if let Some(h) = history {
        let keep = h.save_audio(&pcm, true).or(saved);
        let _ = h.add(&text, audio_secs, infer_secs, keep.as_deref());
    }
    match copy_to_clipboard(&text) {
        Ok(()) => {
            let _ = tx.send(LiveEvent::Copied);
        }
        Err(e) => {
            let _ = tx.send(LiveEvent::Error(format!("{e:#}")));
        }
    }
    Ok(())
}

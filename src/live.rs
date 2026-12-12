//! Live transcription (approach "A"): re-transcribe the growing sentence while you speak.
//!
//! Parakeet is an OFFLINE model: its encoder reads a whole clip with full context, so it cannot
//! emit words one at a time as audio arrives. The trick used here:
//!
//!   - keep an "open utterance" = the audio since speech started
//!   - every ~600 ms, run the model on the whole open utterance and show the result as a
//!     PARTIAL (it may change as more audio arrives, because earlier words get re-read with more
//!     context)
//!   - when VAD hears a pause long enough, the utterance is complete: transcribe it once more
//!     and show it as FINAL, then start a fresh utterance
//!
//! Finalizing at pauses keeps utterances short, which keeps each re-run cheap.
//!
//! Two parts live in this file:
//!   [`LiveSegmenter`]  a pure state machine (no models, easy to test) that decides where
//!                      utterances start and end from the per-chunk VAD probabilities.
//!   [`run_worker`]     the thread that glues capture -> resample -> VAD -> segmenter -> ASR
//!                      and reports [`LiveEvent`]s to the UI.

use crate::asr::Asr;
use crate::audio::StreamResampler;
use crate::vad::{Vad, CHUNK};
use anyhow::Result;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const RATE: usize = 16_000;

fn ms(n: usize) -> usize {
    n * RATE / 1000
}

/// What the worker tells the UI.
#[derive(Debug, Clone)]
pub enum LiveEvent {
    /// Speech probability of the latest 32 ms chunk (for the VAD meter).
    Vad(f32),
    /// Loudness of the latest audio chunk, 0..=1 (drives the pill's waveform).
    Level(f32),
    /// Speech started or stopped.
    Speaking(bool),
    /// Tentative text for the sentence being spoken (replaces the previous partial).
    Partial(String),
    /// Finished sentence.
    Final { text: String, audio_secs: f32, infer_secs: f32 },
    Error(String),
    // --- used by the dictation app (src/app.rs); the always-listening `live` mode never sends these ---
    /// An explicit recording started (true) or stopped (false).
    Recording(bool),
    /// The recording is being transcribed.
    Transcribing,
    /// The final text was copied to the clipboard.
    Copied,
    /// The recording contained no speech; the clipboard was left alone.
    NoSpeech,
}

#[derive(Debug, Clone)]
pub struct LiveConfig {
    /// A chunk with probability >= this counts as speech.
    pub threshold: f32,
    /// A chunk with probability < this counts as silence (lower than `threshold` = hysteresis).
    pub neg_threshold: f32,
    /// Utterances with less speech than this are discarded (clicks, coughs).
    pub min_speech_ms: usize,
    /// This much continuous silence ends an utterance.
    pub endpoint_silence_ms: usize,
    /// Audio kept from before speech was detected, so word starts aren't clipped.
    pub preroll_ms: usize,
    /// Silence kept after the last speech when an utterance is closed.
    pub tail_pad_ms: usize,
    /// Safety limit: force-finalize after this long even without a pause.
    pub max_utterance_ms: usize,
    /// How often to refresh the partial text while speaking.
    pub partial_interval_ms: usize,
}

impl Default for LiveConfig {
    fn default() -> Self {
        Self {
            threshold: 0.5,
            neg_threshold: 0.35,
            min_speech_ms: 250,
            endpoint_silence_ms: 600,
            preroll_ms: 200,
            tail_pad_ms: 150,
            max_utterance_ms: 20_000,
            partial_interval_ms: 600,
        }
    }
}

/// Decides, one VAD chunk at a time, where utterances begin and end.
///
///   Idle ──(p >= threshold)──► Speaking ──(enough silence / too long)──► Idle
///
/// While Idle it keeps a short pre-roll of audio. When speech starts, the pre-roll becomes the
/// beginning of the utterance. While Speaking it appends every chunk. When it closes an
/// utterance it returns the audio (or nothing if it was too short to be real speech).
pub struct LiveSegmenter {
    cfg: LiveConfig,
    preroll: VecDeque<f32>,
    audio: Vec<f32>,
    speaking: bool,
    speech_chunks: usize,
    silence_chunks: usize, // consecutive-ish quiet chunks; reset when speech resumes
}

impl LiveSegmenter {
    pub fn new(cfg: LiveConfig) -> Self {
        Self {
            cfg,
            preroll: VecDeque::new(),
            audio: Vec::new(),
            speaking: false,
            speech_chunks: 0,
            silence_chunks: 0,
        }
    }

    pub fn is_speaking(&self) -> bool {
        self.speaking
    }

    /// Audio of the utterance in progress (empty when idle).
    pub fn current(&self) -> &[f32] {
        &self.audio
    }

    /// Feed one VAD chunk (512 samples) with its speech probability. Returns the finished
    /// utterance's audio when this chunk closes one.
    pub fn push_chunk(&mut self, prob: f32, chunk: &[f32]) -> Option<Vec<f32>> {
        if !self.speaking {
            self.preroll.extend(chunk.iter().copied());
            let max = ms(self.cfg.preroll_ms);
            while self.preroll.len() > max {
                self.preroll.pop_front();
            }
            if prob >= self.cfg.threshold {
                self.speaking = true;
                self.audio = self.preroll.drain(..).collect(); // includes this chunk
                self.speech_chunks = 1;
                self.silence_chunks = 0;
            }
            return None;
        }

        self.audio.extend_from_slice(chunk);
        if prob >= self.cfg.threshold {
            self.speech_chunks += 1;
            self.silence_chunks = 0; // speech resumed: the pause wasn't an ending
        } else if prob < self.cfg.neg_threshold {
            self.silence_chunks += 1;
        } // between the two thresholds: undecided, change nothing

        let silent = self.silence_chunks * CHUNK >= ms(self.cfg.endpoint_silence_ms);
        let too_long = self.audio.len() >= ms(self.cfg.max_utterance_ms);
        if silent || too_long {
            self.finish()
        } else {
            None
        }
    }

    /// Close the current utterance now (used when the stream ends).
    pub fn flush(&mut self) -> Option<Vec<f32>> {
        if self.speaking {
            self.finish()
        } else {
            None
        }
    }

    fn finish(&mut self) -> Option<Vec<f32>> {
        let speech = self.speech_chunks * CHUNK;
        let silence = self.silence_chunks * CHUNK;
        let mut audio = std::mem::take(&mut self.audio);
        self.speaking = false;
        self.speech_chunks = 0;
        self.silence_chunks = 0;
        self.preroll.clear();

        if speech < ms(self.cfg.min_speech_ms) {
            return None; // too short to be speech
        }
        // Trim the trailing silence down to `tail_pad_ms`.
        let tail = ms(self.cfg.tail_pad_ms);
        if silence > tail {
            audio.truncate(audio.len().saturating_sub(silence - tail));
        }
        Some(audio)
    }
}

/// Parakeet wants a minimum amount of audio; pad very short clips with trailing zeros.
fn padded(audio: &[f32]) -> Vec<f32> {
    let mut v = audio.to_vec();
    if v.len() < RATE {
        v.resize(RATE, 0.0);
    }
    v
}

/// Worker thread body. Reads device-rate samples from `buf` (filled by the audio callback),
/// and sends [`LiveEvent`]s until `stop` is set.
///
/// Inference runs here, NOT on the audio callback thread: a slow model pass only delays the UI
/// update, while the callback keeps filling `buf` so no audio is lost.
pub fn run_worker(
    mut asr: Asr,
    mut vad: Vad,
    buf: Arc<Mutex<Vec<f32>>>,
    rate: u32,
    tx: Sender<LiveEvent>,
    stop: Arc<AtomicBool>,
    cfg: LiveConfig,
) -> Result<()> {
    let mut resampler = StreamResampler::new(rate, RATE as u32)?;
    let mut seg = LiveSegmenter::new(cfg.clone());
    let mut pcm: Vec<f32> = Vec::new(); // 16 kHz audio not yet consumed by the VAD
    let mut was_speaking = false;
    let mut last_partial = Instant::now();
    let mut last_partial_len = 0usize;
    let partial_every = Duration::from_millis(cfg.partial_interval_ms as u64);

    // Transcribe audio and report a Final event (skipped if the model heard nothing).
    let finalize = |asr: &mut Asr, utt: &[f32], tx: &Sender<LiveEvent>| -> Result<()> {
        let t = Instant::now();
        let text = asr.transcribe(&padded(utt))?;
        if !text.is_empty() {
            let _ = tx.send(LiveEvent::Final {
                text,
                audio_secs: utt.len() as f32 / RATE as f32,
                infer_secs: t.elapsed().as_secs_f32(),
            });
        }
        Ok(())
    };

    while !stop.load(Ordering::Relaxed) {
        std::thread::sleep(Duration::from_millis(30));

        // 1. Take whatever the mic produced since last time, convert to 16 kHz mono.
        let fresh = std::mem::take(&mut *buf.lock().unwrap());
        if fresh.is_empty() {
            continue;
        }
        pcm.extend(resampler.process(&fresh)?);

        // 2. Run the VAD on every complete 512-sample chunk, feeding the segmenter.
        let mut used = 0;
        while pcm.len() - used >= CHUNK {
            let chunk = &pcm[used..used + CHUNK];
            used += CHUNK;
            let p = vad.step(chunk)?;
            let _ = tx.send(LiveEvent::Vad(p));

            if let Some(utt) = seg.push_chunk(p, chunk) {
                finalize(&mut asr, &utt, &tx)?;
                last_partial_len = 0;
            }
            if seg.is_speaking() != was_speaking {
                was_speaking = seg.is_speaking();
                let _ = tx.send(LiveEvent::Speaking(was_speaking));
                if was_speaking {
                    last_partial = Instant::now();
                    last_partial_len = 0;
                }
            }
        }
        pcm.drain(..used);

        // 3. While speaking, refresh the partial text on a timer, if there is new audio.
        let cur = seg.current();
        if seg.is_speaking()
            && last_partial.elapsed() >= partial_every
            && cur.len() >= ms(500)
            && cur.len() >= last_partial_len + CHUNK
        {
            let text = asr.transcribe(&padded(cur))?;
            let _ = tx.send(LiveEvent::Partial(text));
            last_partial = Instant::now();
            last_partial_len = cur.len();
        }
    }

    // Stream ended: close any open utterance.
    if let Some(utt) = seg.flush() {
        finalize(&mut asr, &utt, &tx)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(cfg: &LiveConfig, pattern: &[(f32, usize)]) -> (Vec<Vec<f32>>, LiveSegmenter) {
        let mut seg = LiveSegmenter::new(cfg.clone());
        let mut out = Vec::new();
        let mut n = 0usize;
        for &(p, count) in pattern {
            for _ in 0..count {
                // Tag each chunk's samples with its index so tests can tell where audio came from.
                let chunk = vec![n as f32; CHUNK];
                n += 1;
                if let Some(u) = seg.push_chunk(p, &chunk) {
                    out.push(u);
                }
            }
        }
        (out, seg)
    }

    #[test]
    fn silence_gives_nothing() {
        let (out, seg) = run(&LiveConfig::default(), &[(0.01, 200)]);
        assert!(out.is_empty());
        assert!(!seg.is_speaking());
    }

    #[test]
    fn speech_then_pause_gives_one_utterance() {
        // 40 speech chunks (1.28 s) then 30 silent chunks (0.96 s > 600 ms endpoint)
        let (out, seg) = run(&LiveConfig::default(), &[(0.01, 20), (0.9, 40), (0.01, 30)]);
        assert_eq!(out.len(), 1);
        assert!(!seg.is_speaking());
        // pre-roll (200 ms ≈ 6 chunks) + 40 speech + tail pad (150 ms ≈ 4 chunks)
        let chunks = out[0].len() / CHUNK;
        assert!((48..=52).contains(&chunks), "got {chunks} chunks");
    }

    #[test]
    fn preroll_keeps_word_onset() {
        let (out, _) = run(&LiveConfig::default(), &[(0.01, 20), (0.9, 40), (0.01, 30)]);
        // The utterance should start ~200 ms (6 chunks) before speech began at chunk 20.
        let first_tag = out[0][0] as usize;
        assert!((12..=15).contains(&first_tag), "starts at chunk {first_tag}");
    }

    #[test]
    fn short_pause_does_not_end_utterance() {
        // 10-chunk (320 ms) dip < 600 ms endpoint: still one open utterance
        let (out, seg) = run(&LiveConfig::default(), &[(0.9, 30), (0.01, 10), (0.9, 30)]);
        assert!(out.is_empty());
        assert!(seg.is_speaking());
    }

    #[test]
    fn click_is_discarded() {
        // 3 chunks of speech = 96 ms < 250 ms minimum
        let (out, seg) = run(&LiveConfig::default(), &[(0.9, 3), (0.01, 40)]);
        assert!(out.is_empty());
        assert!(!seg.is_speaking());
    }

    #[test]
    fn max_length_forces_finalize() {
        let cfg = LiveConfig { max_utterance_ms: 2_000, ..Default::default() };
        let (out, _) = run(&cfg, &[(0.9, 100)]); // 3.2 s of continuous speech
        assert_eq!(out.len(), 1);
    }

    #[test]
    fn flush_closes_open_utterance() {
        let (_, mut seg) = run(&LiveConfig::default(), &[(0.9, 40)]);
        assert!(seg.is_speaking());
        assert!(seg.flush().is_some());
        assert!(!seg.is_speaking());
    }

    #[test]
    fn grey_zone_probabilities_do_not_end_utterance() {
        // 0.4 is between neg_threshold (0.35) and threshold (0.5): undecided, never ends it
        let (out, seg) = run(&LiveConfig::default(), &[(0.9, 30), (0.4, 100)]);
        assert!(out.is_empty());
        assert!(seg.is_speaking());
    }
}

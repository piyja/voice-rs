//! Turns Silero's per-chunk probabilities into speech SEGMENTS (start/end in samples).
//!
//! A raw probability stream is jittery: a single quiet chunk in the middle of a word,
//! or a click in the middle of silence, would chop or create segments. So we use a small
//! state machine with hysteresis and minimum durations:
//!
//!   - ENTER speech when p >= `threshold`            (e.g. 0.5)
//!   - LEAVE speech only when p < `neg_threshold`    (lower, e.g. 0.35) for at least
//!     `min_silence` in a row. Using two thresholds stops flickering near the boundary.
//!   - DROP segments shorter than `min_speech` (clicks, coughs).
//!   - PAD each segment by `pad` on both sides so word starts/ends aren't clipped;
//!     segments that then touch or overlap are merged.
//!
//! This follows the algorithm of Silero's own `get_speech_timestamps`, which is also what
//! FluidAudio's `VadManager+SpeechSegmentation.swift` ports.

use crate::vad::CHUNK;

pub const SAMPLE_RATE: usize = 16_000;

#[derive(Debug, Clone)]
pub struct SegmenterConfig {
    pub threshold: f32,
    pub neg_threshold: f32,
    pub min_speech_ms: usize,
    pub min_silence_ms: usize,
    pub pad_ms: usize,
}

impl Default for SegmenterConfig {
    fn default() -> Self {
        Self { threshold: 0.5, neg_threshold: 0.35, min_speech_ms: 250, min_silence_ms: 300, pad_ms: 100 }
    }
}

/// A half-open range of samples `[start, end)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Segment {
    pub start: usize,
    pub end: usize,
}

impl Segment {
    pub fn secs(&self) -> (f32, f32) {
        (self.start as f32 / SAMPLE_RATE as f32, self.end as f32 / SAMPLE_RATE as f32)
    }
}

fn ms_to_samples(ms: usize) -> usize {
    ms * SAMPLE_RATE / 1000
}

/// `probs[i]` is the speech probability of samples `[i*512, (i+1)*512)`.
/// `total` is the number of samples in the audio.
pub fn segment(probs: &[f32], total: usize, cfg: &SegmenterConfig) -> Vec<Segment> {
    let min_speech = ms_to_samples(cfg.min_speech_ms);
    let min_silence = ms_to_samples(cfg.min_silence_ms);
    let pad = ms_to_samples(cfg.pad_ms);

    let mut raw: Vec<Segment> = Vec::new();
    let mut start: Option<usize> = None; // Some(_) = we are inside speech
    let mut silence_from: Option<usize> = None; // first quiet chunk of the current quiet run

    for (i, &p) in probs.iter().enumerate() {
        let pos = i * CHUNK;
        match start {
            None => {
                if p >= cfg.threshold {
                    start = Some(pos);
                    silence_from = None;
                }
            }
            Some(s) => {
                if p >= cfg.threshold {
                    // Speech resumed before the silence was long enough: forget the quiet run.
                    silence_from = None;
                } else if p < cfg.neg_threshold {
                    let sf = *silence_from.get_or_insert(pos);
                    if pos - sf >= min_silence {
                        // Quiet long enough: the segment ended where the quiet run began.
                        if sf - s >= min_speech {
                            raw.push(Segment { start: s, end: sf });
                        }
                        start = None;
                        silence_from = None;
                    }
                }
                // p between neg_threshold and threshold: the "grey zone". Neither starts nor
                // ends anything; this is the hysteresis that prevents flicker.
            }
        }
    }
    // Audio ended while still in speech.
    if let Some(s) = start {
        let end = silence_from.unwrap_or(total).min(total);
        if end > s && end - s >= min_speech {
            raw.push(Segment { start: s, end });
        }
    }

    // Pad, clamp to the audio, and merge segments that now touch or overlap.
    let mut out: Vec<Segment> = Vec::new();
    for seg in raw {
        let s = seg.start.saturating_sub(pad);
        let e = (seg.end + pad).min(total);
        match out.last_mut() {
            Some(prev) if s <= prev.end => prev.end = prev.end.max(e),
            _ => out.push(Segment { start: s, end: e }),
        }
    }
    out
}

/// Concatenate only the speech regions: this is the "silence trimming".
pub fn trim(samples: &[f32], segments: &[Segment]) -> Vec<f32> {
    segments.iter().flat_map(|s| samples[s.start..s.end.min(samples.len())].iter().copied()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 31.25 chunks per second at 16 kHz, so 1 chunk = 32 ms.
    fn probs(pattern: &[(f32, usize)]) -> Vec<f32> {
        pattern.iter().flat_map(|&(p, n)| std::iter::repeat(p).take(n)).collect()
    }

    fn cfg() -> SegmenterConfig {
        SegmenterConfig { pad_ms: 0, ..Default::default() }
    }

    #[test]
    fn silence_only_gives_no_segments() {
        let p = probs(&[(0.01, 100)]);
        assert!(segment(&p, 100 * CHUNK, &cfg()).is_empty());
    }

    #[test]
    fn single_speech_region() {
        // 20 quiet, 30 speech, 20 quiet chunks
        let p = probs(&[(0.01, 20), (0.9, 30), (0.01, 20)]);
        let segs = segment(&p, 70 * CHUNK, &cfg());
        assert_eq!(segs, vec![Segment { start: 20 * CHUNK, end: 50 * CHUNK }]);
    }

    #[test]
    fn short_click_is_dropped() {
        // 3 chunks = 96 ms < 250 ms min speech
        let p = probs(&[(0.01, 20), (0.9, 3), (0.01, 40)]);
        assert!(segment(&p, 63 * CHUNK, &cfg()).is_empty());
    }

    #[test]
    fn short_pause_does_not_split() {
        // 4-chunk (128 ms) dip is shorter than 300 ms min silence: one segment
        let p = probs(&[(0.9, 20), (0.01, 4), (0.9, 20), (0.01, 30)]);
        let segs = segment(&p, 74 * CHUNK, &cfg());
        assert_eq!(segs.len(), 1);
    }

    #[test]
    fn long_pause_splits() {
        let p = probs(&[(0.9, 20), (0.01, 20), (0.9, 20), (0.01, 20)]);
        let segs = segment(&p, 80 * CHUNK, &cfg());
        assert_eq!(segs.len(), 2);
    }

    #[test]
    fn speech_running_to_end_is_kept() {
        let p = probs(&[(0.01, 10), (0.9, 30)]);
        let segs = segment(&p, 40 * CHUNK, &cfg());
        assert_eq!(segs, vec![Segment { start: 10 * CHUNK, end: 40 * CHUNK }]);
    }

    #[test]
    fn padding_merges_close_segments_and_clamps() {
        let c = SegmenterConfig { pad_ms: 200, ..Default::default() };
        // pause of 10 chunks (320 ms) is >= min_silence so it splits, but 200 ms pad on both
        // sides (400 ms total) bridges the gap, so the segments merge.
        let p = probs(&[(0.9, 20), (0.01, 10), (0.9, 20)]);
        let segs = segment(&p, 50 * CHUNK, &c);
        assert_eq!(segs.len(), 1);
        assert_eq!(segs[0].start, 0); // clamped at 0
        assert_eq!(segs[0].end, 50 * CHUNK); // clamped at total
    }
}

//! Parakeet TDT 0.6B v3 (ONNX) greedy transcription, explained step by step.
//!
//! The whole thing is four ONNX models chained together:
//!
//!   samples ──► [nemo128.onnx] ──► mel features ──► [encoder] ──► encoder frames
//!                (preprocessor)     [1,128,T]        (big)        [1,1024,T']
//!                                                                      │
//!                         text ◄── vocab ◄── tokens ◄── [decoder_joint] ◄┘
//!                                                       called in a loop (TDT)
//!
//! Reading tensor shapes: `[1, 128, T]` means [batch, channels, time]. Batch is
//! always 1 here (we transcribe one clip at a time). `T` is a number that depends
//! on how long the audio is.
//!
//! Worked example used in the comments below: a 5.23 s clip at 16 kHz
//!   samples            = 83 717 numbers    (5.23 s * 16 000/s)
//!   mel frames  T      = 524               (≈ samples / 160: one frame per 10 ms, plus one)
//!   encoder frames T'  = 66                (≈ T / 8: one frame per 80 ms)
//!   decoder loop       = 34 joint calls    (fewer than 66: TDT skipped frames) -> 31 tokens
//! These are the measured values for test.wav. Run with `VOICE_DEBUG=1` to print them
//! for your own clip.

use anyhow::{Context, Result};
use ort::{environment::Environment, session::Session, value::Tensor};
use std::{fs, path::Path};

// ---- Constants: all of these come from the model contract printed by `inspect` ----


// The vocabulary size and the blank token are read from vocab.txt, not hard-coded: the blank
// ("emit nothing at this frame") is the LAST entry (`<blk> 8192` in v3, `<blk> 1024` in v2).

/// Mel bins per frame. Matches `"features_size": 128` in config.json and the preprocessor output.
const FEAT_BINS: usize = 128;

/// Size of one encoder output vector (the "embedding" for 80 ms of audio).
const ENC_DIM: usize = 1024;

/// The decoder's memory is a 2-layer LSTM with 640 units: shape [2, 1, 640].
/// We keep it as a flat Vec<f32> of 2 * 640 numbers (the batch dim of 1 doesn't change the layout).
const STATE_LEN: usize = 2 * 640;

/// Safety valve: if the model keeps emitting tokens with duration 0 on the same frame, force
/// the pointer forward after this many, so we can never loop forever.
const MAX_SYMBOLS_PER_FRAME: usize = 10;

pub struct Asr {
    pre: Session, // nemo128.onnx            waveform  -> mel features
    enc: Session, // encoder-model.int8.onnx features  -> encoder frames
    dec: Session, // decoder_joint...onnx    one frame + previous token -> next token + duration
    vocab: Vec<String>, // token id -> text piece, e.g. 275 -> "▁d"; the last one is the blank
}

/// File names of one ASR model inside its folder (they differ between int8 / fp32 exports).
pub struct AsrFiles {
    pub pre: String,
    pub enc: String,
    pub dec: String,
    pub vocab: String,
}

impl Asr {
    pub fn load(env: &Environment, dir: &Path, files: &AsrFiles) -> Result<Self> {
        let sess = |f: &str| -> Result<Session> {
            Ok(Session::builder(env)?.commit_from_file(dir.join(f))?)
        };
        Ok(Self {
            pre: sess(&files.pre)?,
            enc: sess(&files.enc)?,
            dec: sess(&files.dec)?,
            vocab: load_vocab(&dir.join(&files.vocab))?,
        })
    }

    /// `samples`: 16 kHz mono f32 in [-1, 1]. Returns the transcript.
    pub fn transcribe(&mut self, samples: &[f32]) -> Result<String> {
        let debug = std::env::var_os("VOICE_DEBUG").is_some();
        let n = samples.len(); // e.g. 83 680

        // =====================================================================
        // STEP 1: audio -> mel spectrogram          (the "preprocessor")
        // =====================================================================
        // The encoder doesn't take raw audio. It takes a spectrogram: for every 10 ms
        // slice of audio, 128 numbers describing how much energy there is in each of
        // 128 frequency bands (spaced on the mel scale, which mimics human hearing).
        //
        //   input  waveforms       [1, n]       n raw samples
        //          waveforms_lens  [1]          the number n (needed because batches can be padded)
        //   output features        [1, 128, T]  T ≈ n / 160   (hop of 160 samples = 10 ms)
        //          features_lens   [1]          the valid T
        //
        // `Tensor::from_array((shape, data))` builds an ONNX tensor from a flat Vec plus a shape.
        // The data is row-major, so for [1, 128, T] element (bin, frame) sits at bin * T + frame.
        let (feats, t_feat) = {
            let out = self.pre.run(ort::inputs! {
                "waveforms" => Tensor::from_array(([1usize, n], samples.to_vec()))?,
                "waveforms_lens" => Tensor::from_array(([1usize], vec![n as i64]))?,
            })?;
            let (shape, data) = out["features"].try_extract_tensor::<f32>()?;
            if debug {
                eprintln!("[1] preprocessor: {n} samples -> features shape {shape:?}");
            }
            // `data` borrows from `out`, which is dropped at the end of this block, so we
            // copy it into an owned Vec. shape[2] is T.
            (data.to_vec(), shape[2] as usize)
        };

        // =====================================================================
        // STEP 2: mel features -> encoder frames     (the "ears")
        // =====================================================================
        // The encoder is a FastConformer network (the heavy part, ~600 MB int8). It reads the
        // whole spectrogram and produces one 1024-number vector per *8* mel frames, i.e. one
        // per 80 ms. Each vector summarises what is being said around that moment, using
        // context from the entire clip.
        //
        //   input  audio_signal    [1, 128, T]    the spectrogram from step 1
        //          length          [1]            T
        //   output outputs         [1, 1024, T']  T' ≈ T / 8   (subsampling factor 8)
        //          encoded_lengths [1]            the valid T' (can be a bit less than the buffer width)
        //
        // `t_enc` = valid number of frames; `enc.len() / 1024` = width of the buffer. They are
        // usually equal; we keep both so the indexing below is always correct.
        let (enc, t_enc) = {
            let out = self.enc.run(ort::inputs! {
                "audio_signal" => Tensor::from_array(([1usize, FEAT_BINS, t_feat], feats))?,
                "length" => Tensor::from_array(([1usize], vec![t_feat as i64]))?,
            })?;
            let (shape, data) = out["outputs"].try_extract_tensor::<f32>()?;
            let (_, lens) = out["encoded_lengths"].try_extract_tensor::<i64>()?;
            if debug {
                eprintln!("[2] encoder: features [1,128,{t_feat}] -> outputs shape {shape:?}, encoded_lengths {lens:?}");
            }
            (data.to_vec(), lens[0] as usize)
        };
        let t_stride = enc.len() / ENC_DIM; // buffer width: elements are laid out [channel][time]

        // =====================================================================
        // STEP 3: TDT greedy decoding             (the "mouth": frames -> words)
        // =====================================================================
        // Parakeet is a *transducer*. Two small networks run together, packaged in one
        // ONNX file (decoder_joint):
        //   - the PREDICTOR (decoder): an LSTM that remembers which tokens we've emitted
        //     so far (it's a tiny language model: "what usually comes after 'the'?")
        //   - the JOINT: mixes the predictor's output with ONE encoder frame and outputs scores
        //
        // The joint outputs 8198 numbers (logits), split in two groups:
        //   logits[0 .. 8193]    scores for each token: 8192 text pieces + <blk> (blank = "say nothing")
        //   logits[8193 .. 8198] scores for 5 DURATIONS: skip 0, 1, 2, 3 or 4 encoder frames
        //
        // TDT = Token-and-Duration Transducer: the model predicts the token AND how many frames
        // to jump afterwards. A plain RNN-T always moves one frame at a time, so TDT does fewer
        // steps (faster) because during long vowels or silence it can skip ahead.
        //
        // Greedy decoding = at each step just take the highest score ("argmax"), no beam search.
        //
        // Loop state:
        //   t     pointer into the encoder frames (0 .. t_enc)
        //   last  the last token we emitted (starts as BLANK = "start of sentence")
        //   s1,s2 the LSTM memory (two tensors, h and c); starts as all zeros
        let mut s1 = vec![0f32; STATE_LEN];
        let mut s2 = vec![0f32; STATE_LEN];
        let blank = self.vocab.len() - 1;
        let nvocab = self.vocab.len();
        let mut last = blank as i32;
        let mut tokens: Vec<usize> = Vec::new();
        let mut t = 0usize;
        let mut symbols_here = 0usize; // tokens emitted on this frame without moving on
        let mut steps = 0usize;

        while t < t_enc {
            steps += 1;

            // The encoder output is [1, 1024, T'] row-major, so (channel c, time t) lives at
            // c * T' + t. One frame = 1024 numbers spaced T' apart. We gather them into a
            // contiguous Vec so we can feed a [1, 1024, 1] tensor ("a one-frame encoder output").
            let frame: Vec<f32> = (0..ENC_DIM).map(|c| enc[c * t_stride + t]).collect();

            // One call to the decoder_joint network:
            //   encoder_outputs [1, 1024, 1]  the single encoder frame at position t
            //   targets         [1, 1]        previous token id (what the predictor conditions on)
            //   target_length   [1]           1 (we feed exactly one token)
            //   input_states_1/2 [2, 1, 640]  the LSTM memory before this step
            // Outputs:
            //   outputs         [1, 1, 1, 8198]  the logits described above
            //   output_states_1/2               the LSTM memory AFTER consuming `last`
            let out = self.dec.run(ort::inputs! {
                "encoder_outputs" => Tensor::from_array(([1usize, ENC_DIM, 1], frame))?,
                "targets" => Tensor::from_array(([1usize, 1], vec![last]))?,
                "target_length" => Tensor::from_array(([1usize], vec![1i32]))?,
                "input_states_1" => Tensor::from_array(([2usize, 1, 640], s1.clone()))?,
                "input_states_2" => Tensor::from_array(([2usize, 1, 640], s2.clone()))?,
            })?;
            let (_, logits) = out["outputs"].try_extract_tensor::<f32>()?;

            // Split the 8198 scores and pick the best of each group.
            let token = argmax(&logits[..nvocab]); // which token (or blank)
            let dur = argmax(&logits[nvocab..]); // skip how many frames: 0..=4

            if token != blank {
                // A real token: remember it, and let the predictor "hear" it next step.
                tokens.push(token);
                last = token as i32;
                // The LSTM memory only advances when we actually emit a token. For a blank we
                // keep the old state, because the predictor didn't see anything new.
                s1 = out["output_states_1"].try_extract_tensor::<f32>()?.1.to_vec();
                s2 = out["output_states_2"].try_extract_tensor::<f32>()?.1.to_vec();
            }

            // Move the time pointer.
            if dur > 0 {
                // Normal case: the model told us how far to jump.
                t += dur;
                symbols_here = 0;
            } else if token == blank {
                // Blank with duration 0 would loop forever on this frame, so always advance.
                t += 1;
                symbols_here = 0;
            } else {
                // Real token with duration 0: the model wants to emit another token from the
                // SAME frame (e.g. a word split into several pieces). Allow it, but only up to
                // MAX_SYMBOLS_PER_FRAME times.
                symbols_here += 1;
                if symbols_here >= MAX_SYMBOLS_PER_FRAME {
                    t += 1;
                    symbols_here = 0;
                }
            }
        }
        if debug {
            eprintln!(
                "[3] decoder loop: {t_enc} encoder frames, {steps} joint calls, {} tokens emitted",
                tokens.len()
            );
        }

        // =====================================================================
        // STEP 4: token ids -> text
        // =====================================================================
        Ok(self.detokenize(&tokens))
    }

    /// Token ids -> string. The vocabulary is SentencePiece: each id is a text *piece*, and
    /// a leading "▁" marks the start of a new word. So ids for ["▁Hel", "lo", "▁wor", "ld"]
    /// become "Hello world".
    fn detokenize(&self, tokens: &[usize]) -> String {
        let mut s = String::new();
        for &t in tokens {
            let piece = &self.vocab[t];
            if piece.starts_with("<|") {
                continue; // special tokens such as <|endoftext|>, not spoken text
            }
            s.push_str(&piece.replace('▁', " "));
        }
        s.trim().to_string()
    }
}

/// Index of the largest value. This is "greedy" selection: take the single best-scoring class.
fn argmax(v: &[f32]) -> usize {
    let mut best = 0;
    for (i, x) in v.iter().enumerate() {
        if *x > v[best] {
            best = i;
        }
    }
    best
}

/// vocab.txt has one entry per line: `<piece> <id>`, e.g. `▁d 276`. We split on the LAST
/// space (rsplit_once) because the piece itself could contain odd characters.
fn load_vocab(path: &Path) -> Result<Vec<String>> {
    let text = fs::read_to_string(path).with_context(|| format!("reading {path:?}"))?;
    let entries: Vec<(usize, &str)> = text
        .lines()
        .filter_map(|line| {
            let (tok, id) = line.rsplit_once(' ')?;
            Some((id.parse::<usize>().ok()?, tok))
        })
        .collect();
    let size = entries.iter().map(|(id, _)| id + 1).max().context("vocab.txt has no entries")?;
    let mut vocab = vec![String::new(); size];
    for (id, tok) in entries {
        vocab[id] = tok.to_string();
    }
    Ok(vocab)
}

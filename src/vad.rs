//! Silero VAD (voice activity detection) on ONNX Runtime.
//!
//! Silero answers one question: "is someone speaking in this tiny slice of audio?"
//! It returns a probability between 0 (silence/noise) and 1 (speech).
//!
//! How audio is fed to it (16 kHz):
//!   - The audio is cut into fixed CHUNKS of 512 samples = 32 ms.
//!   - Each call gets the chunk PLUS the last 64 samples of the previous chunk
//!     ("context"), so the model input is 64 + 512 = 576 samples. Without the context
//!     the first few ms of every chunk would be analysed with a hard edge.
//!   - The model is recurrent (an LSTM inside): it carries a `state` tensor from one
//!     call to the next, so its answer for chunk N depends on chunks 0..N-1. That is why
//!     chunks must be processed in order and the state passed along.
//!
//! The state and context live inside [`Vad`], so the same object works both for a whole
//! file ([`Vad::probabilities`]) and for live audio, one chunk at a time ([`Vad::step`]).
//!
//! Contract printed by `voice-rs inspect`:
//!   in  input  [batch, samples]   f32   (here [1, 576])
//!   in  state  [2, batch, 128]    f32   (here [2, 1, 128], zeros at the start)
//!   in  sr     scalar             i64   (sample rate, 16000)
//!   out output [batch, 1]         f32   speech probability
//!   out stateN [2, batch, 128]    f32   state to feed into the next call

use anyhow::{ensure, Result};
use ort::{environment::Environment, session::Session, value::Tensor};
use std::path::Path;

/// Samples per VAD chunk (32 ms at 16 kHz). Fixed by the model.
pub const CHUNK: usize = 512;
/// Samples of look-behind context prepended to each chunk.
const CONTEXT: usize = 64;
const STATE_LEN: usize = 2 * 128;

pub struct Vad {
    session: Session,
    state: Vec<f32>,   // the model's memory between chunks
    context: Vec<f32>, // last 64 samples of the previous chunk
}

impl Vad {
    pub fn load(env: &Environment, path: &Path) -> Result<Self> {
        Ok(Self {
            session: Session::builder(env)?.commit_from_file(path)?,
            state: vec![0.0; STATE_LEN],
            context: vec![0.0; CONTEXT],
        })
    }

    /// Forget everything: start a fresh audio stream.
    pub fn reset(&mut self) {
        self.state.fill(0.0);
        self.context.fill(0.0);
    }

    /// Speech probability for ONE chunk of exactly [`CHUNK`] samples, continuing the stream
    /// (state and context carry over from the previous call).
    pub fn step(&mut self, chunk: &[f32]) -> Result<f32> {
        ensure!(chunk.len() == CHUNK, "VAD chunk must be {CHUNK} samples, got {}", chunk.len());

        // Build [context | chunk].
        let mut input = Vec::with_capacity(CONTEXT + CHUNK);
        input.extend_from_slice(&self.context);
        input.extend_from_slice(chunk);

        // Next call's context = the last 64 samples of what we just fed in.
        self.context.copy_from_slice(&input[input.len() - CONTEXT..]);

        let out = self.session.run(ort::inputs! {
            "input" => Tensor::from_array(([1usize, CONTEXT + CHUNK], input))?,
            "state" => Tensor::from_array(([2usize, 1, 128], self.state.clone()))?,
            "sr" => Tensor::from_array(((), vec![16_000i64]))?,
        })?;
        let prob = out["output"].try_extract_tensor::<f32>()?.1[0];
        self.state = out["stateN"].try_extract_tensor::<f32>()?.1.to_vec();
        Ok(prob)
    }

    /// One speech probability per 512-sample chunk of a whole clip (16 kHz mono f32).
    /// Starts from a fresh state; a trailing partial chunk is zero-padded to 512.
    pub fn probabilities(&mut self, samples: &[f32]) -> Result<Vec<f32>> {
        self.reset();
        let mut probs = Vec::with_capacity(samples.len() / CHUNK + 1);
        for chunk in samples.chunks(CHUNK) {
            if chunk.len() == CHUNK {
                probs.push(self.step(chunk)?);
            } else {
                let mut padded = chunk.to_vec();
                padded.resize(CHUNK, 0.0);
                probs.push(self.step(&padded)?);
            }
        }
        Ok(probs)
    }
}

//! Microphone capture and conversion to what the models expect: 16 kHz mono f32.
//!
//! Why conversion is needed: a laptop mic typically runs at 44.1 or 48 kHz, often with 2
//! channels, and delivers samples in whatever format the OS driver prefers (f32, i16...).
//! Silero and Parakeet were trained on 16 kHz mono audio, so we must:
//!   1. convert every sample to f32 in [-1, 1]
//!   2. average the channels down to one (mono)
//!   3. resample from the device rate to 16 kHz (with an anti-aliasing filter, otherwise
//!      frequencies above 8 kHz fold back into the speech band as noise)

use anyhow::{bail, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, Sample, SampleFormat, SizedSample};
use rubato::audioadapter_buffers::direct::InterleavedSlice;
use rubato::{Fft, FixedSync, Resampler};
use std::sync::{Arc, Mutex};

pub const TARGET_RATE: u32 = 16_000;

/// A running microphone recording. Samples are mono f32 at the *device's* sample rate;
/// call [`Recording::finish`] to stop and get 16 kHz audio.
pub struct Recording {
    stream: cpal::Stream,
    buf: Arc<Mutex<Vec<f32>>>,
    rate: u32,
    name: String,
}

fn device_name(d: &cpal::Device) -> String {
    d.description().map(|x| x.name().to_string()).unwrap_or_else(|_| "?".into())
}

/// Virtual loopback drivers (BlackHole etc.) show up as inputs but carry no microphone audio.
fn looks_virtual(name: &str) -> bool {
    let n = name.to_lowercase();
    ["blackhole", "loopback", "soundflower", "aggregate", "zoom", "teams"].iter().any(|v| n.contains(v))
}

/// Names of all input devices, in the order the OS lists them.
pub fn list_input_devices() -> Result<Vec<String>> {
    Ok(cpal::default_host().input_devices()?.map(|d| device_name(&d)).collect())
}

/// Choose the input device:
///   - `query` given: first device whose name contains it (case-insensitive)
///   - otherwise the system default, unless that is a virtual loopback driver, in which case
///     the first non-virtual input is used (a silent recording is a confusing failure mode).
fn pick_device(query: Option<&str>) -> Result<cpal::Device> {
    let host = cpal::default_host();
    if let Some(q) = query {
        let q = q.to_lowercase();
        return host
            .input_devices()?
            .find(|d| device_name(d).to_lowercase().contains(&q))
            .ok_or_else(|| anyhow::anyhow!("no input device matching {q:?}; run `voice-rs devices`"));
    }
    let default = host.default_input_device();
    if let Some(d) = default {
        if !looks_virtual(&device_name(&d)) {
            return Ok(d);
        }
        // (silent: a TUI may own the screen, so no printing from here)
    }
    host.input_devices()?
        .find(|d| !looks_virtual(&device_name(d)))
        .ok_or_else(|| anyhow::anyhow!("no microphone found; run `voice-rs devices`"))
}

/// Name of the device [`start_recording`] would use, without opening it.
pub fn resolve_device_name(query: Option<&str>) -> Result<String> {
    Ok(device_name(&pick_device(query)?))
}

/// Open an input device and start recording immediately. See [`pick_device`] for selection.
pub fn start_recording(device_query: Option<&str>) -> Result<Recording> {
    let device = pick_device(device_query)?;
    let supported = device.default_input_config()?;
    let rate = supported.sample_rate() as u32;
    let channels = supported.channels() as usize;
    let format = supported.sample_format();
    let name = device_name(&device);

    let config: cpal::StreamConfig = supported.into();
    let buf = Arc::new(Mutex::new(Vec::new()));

    // cpal hands us a different Rust type depending on the device's native sample format,
    // so the stream is built generically and then dispatched on the format.
    let stream = match format {
        SampleFormat::F32 => build::<f32>(&device, &config, channels, buf.clone())?,
        SampleFormat::I16 => build::<i16>(&device, &config, channels, buf.clone())?,
        SampleFormat::I32 => build::<i32>(&device, &config, channels, buf.clone())?,
        SampleFormat::U16 => build::<u16>(&device, &config, channels, buf.clone())?,
        other => bail!("unsupported microphone sample format {other:?}"),
    };
    stream.play()?;
    Ok(Recording { stream, buf, rate, name })
}

fn build<T>(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    channels: usize,
    buf: Arc<Mutex<Vec<f32>>>,
) -> Result<cpal::Stream>
where
    T: SizedSample,
    f32: FromSample<T>,
{
    // This closure runs on the OS audio thread, many times per second, each time with a small
    // block of interleaved samples: [L R L R ...] for stereo. Keep it quick: convert, downmix,
    // append. Never do heavy work (like inference) here or the audio will glitch.
    let stream = device.build_input_stream(
        config.clone(),
        move |data: &[T], _| {
            let mut out = buf.lock().unwrap();
            for frame in data.chunks(channels) {
                let sum: f32 = frame.iter().map(|&s| f32::from_sample(s)).sum();
                out.push(sum / channels as f32); // average channels -> mono
            }
        },
        |err| eprintln!("audio stream error: {err}"),
        None,
    )?;
    Ok(stream)
}

impl Recording {
    /// The shared sample buffer and the device sample rate, for live processing. A worker
    /// thread can drain this buffer while recording continues. (The `Recording` itself holds
    /// the OS audio stream, which must stay on the thread that created it.)
    pub fn shared(&self) -> (Arc<Mutex<Vec<f32>>>, u32) {
        (self.buf.clone(), self.rate)
    }

    /// Stop the microphone but keep the already-captured samples in the shared buffer, so a
    /// worker holding [`Recording::shared`] can still drain them.
    pub fn stop(self) {
        drop(self.stream);
    }

    /// Name of the input device being recorded.
    pub fn device(&self) -> &str {
        &self.name
    }

    /// Stop recording and return 16 kHz mono f32 samples.
    pub fn finish(self) -> Result<Vec<f32>> {
        drop(self.stream); // stops the capture
        let mono = std::mem::take(&mut *self.buf.lock().unwrap());
        resample(&mono, self.rate, TARGET_RATE)
    }
}

/// Resample mono audio from `from` Hz to `to` Hz.
pub fn resample(mono: &[f32], from: u32, to: u32) -> Result<Vec<f32>> {
    if from == to || mono.is_empty() {
        return Ok(mono.to_vec());
    }
    // FFT-based resampler with a built-in low-pass filter. chunk size 1024 is a speed/latency
    // trade-off; for offline use it doesn't matter.
    let mut resampler = Fft::<f32>::new(from as usize, to as usize, 1024, 1, FixedSync::Both)?;
    let input = InterleavedSlice::new(mono, 1, mono.len())?;
    let out = resampler.process_all(&input, mono.len(), None)?;
    let mut data = out.take_data();
    // process_all pads the end; cut to the exact expected length.
    data.truncate(mono.len() * to as usize / from as usize);
    Ok(data)
}

/// Resamples a continuous stream in pieces. Unlike [`resample`], which processes a whole clip,
/// this keeps the filter's history between calls, so there are no clicks at the seams between
/// blocks. Input of any size can be pushed; output is whatever is ready so far.
pub struct StreamResampler {
    rs: Option<Fft<f32>>, // None when the rates already match
    pending: Vec<f32>,    // input waiting for a full resampler chunk
    out_buf: rubato::audioadapter_buffers::owned::InterleavedOwned<f32>,
}

impl StreamResampler {
    pub fn new(from: u32, to: u32) -> Result<Self> {
        use rubato::audioadapter_buffers::owned::InterleavedOwned;
        if from == to {
            return Ok(Self { rs: None, pending: Vec::new(), out_buf: InterleavedOwned::new(0.0, 1, 1) });
        }
        // FixedSync::Input = the resampler always consumes exactly `input_frames_next()` samples.
        let rs = Fft::<f32>::new(from as usize, to as usize, 1024, 1, FixedSync::Input)?;
        let out_buf = InterleavedOwned::new(0.0, 1, rs.output_frames_max());
        Ok(Self { rs: Some(rs), pending: Vec::new(), out_buf })
    }

    /// Push more device-rate samples; returns the newly available 16 kHz samples.
    pub fn process(&mut self, input: &[f32]) -> Result<Vec<f32>> {
        use rubato::audioadapter::Adapter;
        let Some(rs) = self.rs.as_mut() else { return Ok(input.to_vec()) };
        self.pending.extend_from_slice(input);
        let mut out = Vec::new();
        loop {
            let need = rs.input_frames_next();
            if self.pending.len() < need {
                break;
            }
            let chunk = InterleavedSlice::new(&self.pending[..need], 1, need)?;
            let (consumed, produced) = rs.process_into_buffer(&chunk, &mut self.out_buf, None)?;
            out.extend((0..produced).map(|i| self.out_buf.read_sample(0, i).unwrap_or(0.0)));
            self.pending.drain(..consumed);
        }
        Ok(out)
    }
}

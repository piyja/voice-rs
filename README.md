Biggest advantage - everything is local

Things it would make sense to add:
4. History -
    - ability to show text and replay audio from history
5. model independent?
6. Add vocab support?

Setup readme:
- Installation instructions
- Usage instructions
- Configuration options
- Examples

Add requirement txt file with necessary dependencies

---

# Model compatibility

**Status today:** the app runs exactly one speech model, **Parakeet TDT 0.6B v3** (int8 ONNX), and the
code in `src/asr.rs` is written for it (its vocabulary size, blank id, feature size and decoder state
shapes are constants). Other models can be added, but each *family* of model needs its own small
decoding backend. Adding a model means adding (or reusing) a backend, not just dropping in a file.

Everything around the model (microphone, resampling, VAD, hotkey, overlay, history) only needs
"16 kHz mono samples in, text out", so it is already model independent.

## Model families and what each one needs

| Family | Examples | What the ONNX export looks like | Decoding work | Here |
|---|---|---|---|---|
| **Transducer with durations (TDT)** | Parakeet TDT 0.6B v2/v3 | mel preprocessor, encoder, decoder+joint | Frame loop; the model also predicts how many frames to skip | **Implemented** (`src/asr.rs`) |
| **Transducer (RNN-T)** | Parakeet RNNT, Zipformer, Conformer-transducer | encoder, decoder, joiner | Same loop as TDT without the duration skip (always advance 1 frame after a blank) | Not yet; closest to what exists |
| **CTC** | Parakeet CTC, Conformer-CTC, wav2vec2 | usually one model (plus mel features) | Take the best token per frame, merge repeats, drop blanks. About 30 lines | Not yet; simplest to add |
| **Encoder–decoder (attention)** | Whisper, Canary | encoder, plus an autoregressive decoder with a KV cache | Token-by-token generation, language/task prompt tokens, 30 s windows (Whisper), byte-level BPE | Not yet; the most work |
| **Streaming (cache-aware)** | Streaming Zipformer, streaming FastConformer | encoder takes audio chunks plus cache tensors and returns updated caches | Feed fixed chunks, carry the caches. This gives true live text and replaces the "re-run the whole utterance" partials | Not yet |

## What to check before picking a model

1. **ONNX available?** Look for an ONNX export (Hugging Face `onnx-community`, the sherpa-onnx model
   zoo, `istupakov/*` exports). Run `voice-rs inspect` on the files to print every input and output
   name, dtype and shape. That printout *is* the contract you code against.
2. **Which family** (table above)? It decides how much decoding code you write.
3. **Audio features.** Does the ONNX include the mel preprocessor (like `nemo128.onnx`), or must you
   compute it yourself? If yourself, you need the exact mel bins (80 for Whisper and Zipformer, 128 for
   Parakeet), window and hop (usually 25 ms / 10 ms), log floor and normalisation. A mismatch does
   not crash; it just produces garbage text.
4. **Input rate and range.** Almost always 16 kHz mono float in -1..1. Resampling is already done.
5. **Encoder frame rate** (subsampling factor 4 or 8, so 40 or 80 ms per frame). Needed for timing and
   for the decode loop.
6. **Tensor dtypes and state shapes.** Easy to get wrong. For example, the Parakeet decoder wants the
   previous token as `int32`, not `int64`, and two LSTM states of `[2, 1, 640]`.
7. **Vocabulary and tokenizer.** SentencePiece (`▁` marks a word start), byte-level BPE (Whisper) or
   characters. Find the blank id (Parakeet: the last id) and the special tokens to skip.
8. **Languages.** English only, multilingual, or multilingual with a language token you must pass.
9. **Maximum audio length.** Whisper takes 30 s windows; some models use memory that grows quickly
   with length. This is why the live partials only look at the last 15 s.
10. **Output style.** Does it produce punctuation and capitals? Many CTC models output lower-case
    text with no punctuation.
11. **Size and speed on your hardware.** Check real-time factor on your CPU or GPU. int8 files are
    small and fast on CPU but may not run well on every GPU execution provider. fp16 or fp32 are the
    safe fallback.
12. **Licence.** Parakeet v3 is CC-BY-4.0. Whisper is MIT. Check others before using them.

## Planned design: pick a model by type

Not built yet. This is the shape I would give it:

```rust
trait AsrBackend: Send {
    fn name(&self) -> &str;
    /// 16 kHz mono samples in, text out. Everything else stays model-specific.
    fn transcribe(&mut self, samples: &[f32]) -> anyhow::Result<String>;
    /// Longest clip the model handles in one call, if limited (Whisper: 30 s).
    fn max_audio_secs(&self) -> Option<f32> { None }
}
```

Each model lives in its own folder with a small manifest, and a flag selects it:

```
models/parakeet-tdt-v3/   model.toml  encoder.onnx  decoder_joint.onnx  nemo128.onnx  vocab.txt
models/whisper-small/     model.toml  encoder.onnx  decoder.onnx        tokens.txt

# model.toml
type = "transducer-tdt"      # or "transducer", "ctc", "whisper"
sample_rate = 16000
blank_id = 8192
vocab = "vocab.txt"

voice-rs app --model models/whisper-small
```

`type` picks the backend. The backend reads the file names and constants from the manifest instead of
having them hard-coded. `Pipeline` would hold a `Box<dyn AsrBackend>`.

## How to add a model, step by step

1. Put the ONNX files in their own folder and run `voice-rs inspect` on them.
2. Decide the family from the input/output names. For example, `encoder_out` and `joint` mean a
   transducer, `logits` from one model means CTC, `past_key_values.*` means an attention decoder.
3. Write a backend that turns the samples into features (or uses the preprocessor ONNX), runs the
   sessions, and decodes the output into text.
4. Check it against a reference on a clip you know. `voice-rs transcribe test.wav` on both, then
   compare the word error rate on a few clips. The sherpa-onnx and `onnx-asr` projects already
   implement many families and are good references for the exact decoding rules.
5. Register it under a `type` name so `--model` can select it.

# Choosing models

Models live in `~/Library/Application Support/voice-rs/models/` (override with `VOICE_RS_MODELS`).

    voice-rs models list [--offline]        installed models + what Hugging Face offers that this app can run
    voice-rs models pull asr|vad [id]       download one (checksum-verified); no id = pick from a list
    voice-rs models use asr|vad <id>        choose the active one (applies on next start)
    voice-rs models check                   load the active models and run them on silence

In the app press `Tab` for the Models screen: `←/→` VAD/ASR, `Enter` downloads or selects, `/` searches Hugging Face, `r` refreshes.
The list is fetched live; a repo is shown only if it is compatible: ASR needs `config.json` with `model_type: nemo-conformer-tdt`
and 128 mel bins plus the `nemo128 / encoder-model / decoder_joint-model / vocab.txt` files; VAD needs `silero_vad.onnx`
(and passes a run on silence, otherwise it is removed again). If nothing is configured, the old `./models` folder is still used.

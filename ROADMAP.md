1. Create a script to download the models
2. Connect LLM Fit and get info on which model is better suited (ideally 10% or lower for this)
3. Make the app platform generic (macOS, Linux, Windows) by moving all OS-specific code behind a `platform` module (traits: EventLoop, Overlay, SoundPlayer, Paster, Dirs; one file per OS). Steps, in order:
4. Platform step 1: embed the two cue sounds as WAVs and play them (and `history play`) with a Rust audio crate instead of `afplay`/`aplay`. Testable on this Mac.
5. Platform step 2: create the `platform` module and move the existing macOS code into it (NSApp pump, CFRunLoop, NSPanel overlay, sounds), with no behaviour change on macOS.
6. Platform step 3: Windows event loop (Win32 message pump so `global-hotkey` fires) and a per-OS default hotkey (e.g. ctrl+alt+space), then Linux X11. Needs CI or a real machine to test.
7. Platform step 4: Wayland has no global hotkeys, so use the XDG GlobalShortcuts portal, or a `voice-rs toggle` command that signals the running app so users can bind it in their compositor.
8. Platform step 5: overlay pill for Windows (topmost layered window) and Linux (X11 / layer-shell); fallback is the TUI plus a desktop notification. Biggest item.
9. Platform step 6: mic picker "virtual device" filter and device-name handling for ALSA/PulseAudio/PipeWire and WASAPI; Wayland clipboard persistence.
10. Platform step 7: auto-paste per OS (macOS simulated Cmd+V with Accessibility, Windows SendInput, X11 XTest, Wayland wtype/ydotool or clipboard only), with a `--no-paste` option.
11. Platform step 8: hardware acceleration per OS via ONNX Runtime execution providers (CoreML, CUDA/TensorRT, DirectML, ROCm, OpenVINO), a `bench` command, and a log line showing which provider is active.
12. Platform step 9: resolve the models folder from a standard data directory instead of a relative `models/`; ties in with item 1 (download script). Optionally use the `directories` crate for data paths.
13. Platform step 10: CI build matrix for macOS, Linux and Windows, plus packaging (.app, .msi/.exe, AppImage/deb) and ONNX Runtime library handling per OS.
14. Model manager (done, macOS): `voice-rs models list|pull|use|check` and a Models screen in the app (Tab). Models are listed live from the Hugging Face API, filtered to what this app can run (Parakeet-TDT ASR, Silero VAD), downloaded with checksum verification into ~/Library/Application Support/voice-rs/models/.
15. Model manager: switching models currently needs an app restart; hot-swap the loaded pipeline instead.
16. Model manager: `models add <folder>` for bring-your-own local models, `models rm <id>`, and `models migrate` to move the old ./models folder into Application Support.
17. Model manager: more ASR families (CTC, RNNT, Whisper) appear in the list only once their backend exists (see README "Model compatibility").

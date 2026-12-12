//! A small always-on-top "pill" showing the dictation state, visible over every other app
//! (including fullscreen ones), so you can tell the app is listening while you're working elsewhere.
//!
//!   recording:   ┌────────────────────────────────────────────┐
//!                │ ●  0:12  ▂▃▅▇▅▃▂▁  … last five words said   │
//!                └────────────────────────────────────────────┘
//!   other:       ┌──────────────────┐
//!                │ ●  Transcribing…  │      (dot colour = state)
//!                └──────────────────┘
//!
//! macOS only (an AppKit `NSPanel`); on other platforms this is a no-op.
//!
//! The panel is borderless, non-activating (it never steals keyboard focus), and click-through
//! (`ignoresMouseEvents`), so it can't get in the way of whatever you are typing into.
//! AppKit objects may only be touched from the main thread.

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Phase {
    Hidden,
    Recording,
    Transcribing,
    Copied,
    NoSpeech,
    Failed,
}

impl Phase {
    pub fn text(self) -> &'static str {
        match self {
            Phase::Hidden => "",
            Phase::Recording => "Listening…",
            Phase::Transcribing => "Transcribing…",
            Phase::Copied => "Copied",
            Phase::NoSpeech => "No speech heard",
            Phase::Failed => "Failed",
        }
    }
}

/// The last `n` words of `text`, for the live caption in the pill. A leading "…" shows
/// that earlier words were cut, so it's clear the sentence continues.
pub fn last_words(text: &str, n: usize) -> String {
    let words: Vec<&str> = text.split_whitespace().collect();
    let cut = words.len().saturating_sub(n);
    let tail = words[cut..].join(" ");
    if cut > 0 { format!("… {tail}") } else { tail }
}

/// Caption shown next to the dot while recording: the last few spoken words.
pub const LIVE_WORDS: usize = 5;

/// Number of bars in the pill's waveform.
pub const WAVE_BARS: usize = 10;

/// Levels in 0..=1 (oldest first) as a row of bar glyphs, always `n` wide (padded with the lowest bar).
pub fn wave(levels: &[f32], n: usize) -> String {
    const BARS: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
    let tail = &levels[levels.len().saturating_sub(n)..];
    let mut s: String = std::iter::repeat(BARS[0]).take(n - tail.len()).collect();
    for &l in tail {
        s.push(BARS[((l.clamp(0.0, 1.0) * 7.0).round() as usize).min(7)]);
    }
    s
}

/// 75 seconds -> "1:15".
pub fn fmt_time(secs: u64) -> String {
    format!("{}:{:02}", secs / 60, secs % 60)
}

#[cfg(target_os = "macos")]
pub use mac::Overlay;
#[cfg(not(target_os = "macos"))]
pub use stub::Overlay;

#[cfg(not(target_os = "macos"))]
mod stub {
    use super::Phase;
    pub struct Overlay;
    impl Overlay {
        pub fn new() -> Option<Self> {
            None
        }
        pub fn set(&self, _: Phase) {}
        pub fn set_recording(&self, _secs: u64, _levels: &[f32], _caption: &str) {}
    }
}

#[cfg(target_os = "macos")]
mod mac {
    use super::{fmt_time, wave, Phase, WAVE_BARS};
    use objc2::rc::Retained;
    use objc2::{msg_send, MainThreadMarker};
    use objc2_app_kit::{
        NSBackingStoreType, NSColor, NSFont, NSLineBreakMode, NSPanel, NSScreen, NSStatusWindowLevel,
        NSTextAlignment, NSTextField, NSVisualEffectBlendingMode, NSVisualEffectMaterial,
        NSVisualEffectState, NSVisualEffectView, NSWindowCollectionBehavior, NSWindowStyleMask,
    };
    use objc2_foundation::{NSPoint, NSRect, NSSize, NSString};

    const H: f64 = 34.0;
    /// Pill width while recording (dot, timer, waveform, caption) and for the short status texts.
    const W_REC: f64 = 420.0;
    const W_STATUS: f64 = 200.0;

    pub struct Overlay {
        panel: Retained<NSPanel>,
        dot: Retained<NSTextField>,
        timer: Retained<NSTextField>,
        wave: Retained<NSTextField>,
        text: Retained<NSTextField>, // status text, or the live caption while recording
        screen: NSRect,
    }

    fn label(mtm: MainThreadMarker, font: Retained<NSFont>, color: &NSColor) -> Retained<NSTextField> {
        let l = NSTextField::labelWithString(&NSString::from_str(""), mtm);
        l.setFont(Some(&font));
        l.setTextColor(Some(color));
        l
    }

    fn at(l: &NSTextField, x: f64, w: f64) {
        l.setFrame(NSRect::new(NSPoint::new(x, 7.0), NSSize::new(w, 20.0)));
    }

    impl Overlay {
        /// Build the (initially hidden) panel. Must run on the main thread.
        pub fn new() -> Option<Self> {
            let mtm = MainThreadMarker::new()?;
            let screen = NSScreen::mainScreen(mtm)?.frame();

            let panel = NSPanel::initWithContentRect_styleMask_backing_defer(
                mtm.alloc::<NSPanel>(),
                Self::frame_for(screen, W_STATUS),
                NSWindowStyleMask::Borderless | NSWindowStyleMask::NonactivatingPanel,
                NSBackingStoreType::Buffered,
                false,
            );
            panel.setLevel(NSStatusWindowLevel); // above normal and floating windows
            panel.setOpaque(false);
            panel.setBackgroundColor(Some(&NSColor::clearColor()));
            panel.setHasShadow(true);
            panel.setIgnoresMouseEvents(true); // click-through
            unsafe { panel.setReleasedWhenClosed(false) };
            panel.setCollectionBehavior(
                NSWindowCollectionBehavior::CanJoinAllSpaces // visible on every desktop
                    | NSWindowCollectionBehavior::Stationary
                    | NSWindowCollectionBehavior::FullScreenAuxiliary // and over fullscreen apps
                    | NSWindowCollectionBehavior::IgnoresCycle, // not in Cmd-` window cycling
            );

            // Blurred "HUD" background with rounded corners.
            let bounds = NSRect::new(NSPoint::new(0.0, 0.0), NSSize::new(W_STATUS, H));
            let bg = NSVisualEffectView::initWithFrame(mtm.alloc::<NSVisualEffectView>(), bounds);
            bg.setMaterial(NSVisualEffectMaterial::HUDWindow);
            bg.setBlendingMode(NSVisualEffectBlendingMode::BehindWindow);
            bg.setState(NSVisualEffectState::Active);
            bg.setWantsLayer(true);
            if let Some(layer) = bg.layer() {
                // Plain Objective-C messages avoid pulling in a QuartzCore feature just for two setters.
                unsafe {
                    let _: () = msg_send![&*layer, setCornerRadius: H / 2.0];
                    let _: () = msg_send![&*layer, setMasksToBounds: true];
                }
            }

            // The dot is just a small "●" glyph, coloured per state.
            let dot = label(mtm, NSFont::systemFontOfSize(11.0), &NSColor::redColor());
            dot.setStringValue(&NSString::from_str("●"));
            at(&dot, 15.0, 14.0);

            let timer = label(
                mtm,
                NSFont::monospacedDigitSystemFontOfSize_weight(13.0, unsafe { objc2_app_kit::NSFontWeightMedium }),
                &NSColor::whiteColor(),
            );
            let neon = NSColor::colorWithSRGBRed_green_blue_alpha(0.22, 1.0, 0.55, 1.0);
            let wave = label(
                mtm,
                NSFont::monospacedSystemFontOfSize_weight(12.0, unsafe { objc2_app_kit::NSFontWeightRegular }),
                &neon,
            );
            let text = label(
                mtm,
                NSFont::systemFontOfSize_weight(13.0, unsafe { objc2_app_kit::NSFontWeightMedium }),
                &NSColor::whiteColor(),
            );
            text.setAlignment(NSTextAlignment::Left);
            text.setLineBreakMode(NSLineBreakMode::ByTruncatingHead); // keep the newest words visible

            bg.addSubview(&dot);
            bg.addSubview(&timer);
            bg.addSubview(&wave);
            bg.addSubview(&text);
            panel.setContentView(Some(&bg));

            Some(Self { panel, dot, timer, wave, text, screen })
        }

        /// Top-centre of the screen, a little below the menu bar / notch area.
        fn frame_for(screen: NSRect, w: f64) -> NSRect {
            NSRect::new(
                NSPoint::new(screen.origin.x + (screen.size.width - w) / 2.0, screen.origin.y + screen.size.height - H - 60.0),
                NSSize::new(w, H),
            )
        }

        /// Show the pill for `phase`, or hide it for [`Phase::Hidden`].
        pub fn set(&self, phase: Phase) {
            if phase == Phase::Hidden {
                self.panel.orderOut(None);
                return;
            }
            let recording = phase == Phase::Recording;
            let color = match phase {
                Phase::Recording => NSColor::redColor(),
                Phase::Transcribing => NSColor::orangeColor(),
                Phase::Copied => NSColor::greenColor(),
                Phase::NoSpeech => NSColor::grayColor(),
                _ => NSColor::yellowColor(),
            };
            self.dot.setTextColor(Some(&color));
            self.timer.setHidden(!recording);
            self.wave.setHidden(!recording);
            let w = if recording { W_REC } else { W_STATUS };
            self.panel.setFrame_display(Self::frame_for(self.screen, w), true);
            if recording {
                at(&self.timer, 34.0, 44.0);
                at(&self.wave, 80.0, 88.0);
                at(&self.text, 176.0, W_REC - 176.0 - 16.0);
                self.timer.setStringValue(&NSString::from_str(&fmt_time(0)));
                self.wave.setStringValue(&NSString::from_str(&wave(&[], WAVE_BARS)));
            } else {
                at(&self.text, 34.0, W_STATUS - 34.0 - 14.0);
            }
            self.text.setStringValue(&NSString::from_str(phase.text()));
            // orderFrontRegardless shows the panel without activating our app or stealing focus.
            self.panel.orderFrontRegardless();
        }

        /// While recording: elapsed time, level waveform and the live caption (empty = "Listening…").
        pub fn set_recording(&self, secs: u64, levels: &[f32], caption: &str) {
            self.timer.setStringValue(&NSString::from_str(&fmt_time(secs)));
            self.wave.setStringValue(&NSString::from_str(&wave(levels, WAVE_BARS)));
            let c = if caption.is_empty() { Phase::Recording.text() } else { caption };
            self.text.setStringValue(&NSString::from_str(c));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_only_the_last_n_words() {
        assert_eq!(last_words("one two three four five six seven", 5), "… three four five six seven");
    }

    #[test]
    fn short_text_is_unchanged_and_empty_is_empty() {
        assert_eq!(last_words("hello world", 5), "hello world");
        assert_eq!(last_words("  ", 5), "");
    }

    #[test]
    fn wave_is_fixed_width_and_scales_levels() {
        assert_eq!(wave(&[], 4), "▁▁▁▁");
        assert_eq!(wave(&[0.0, 1.0], 4), "▁▁▁█");
        assert_eq!(wave(&[1.0; 20], 4).chars().count(), 4); // only the newest n are used
        assert_eq!(wave(&[5.0, -1.0], 2), "█▁"); // out-of-range values are clamped
    }

    #[test]
    fn time_formats_as_minutes_and_seconds() {
        assert_eq!(fmt_time(0), "0:00");
        assert_eq!(fmt_time(75), "1:15");
    }
}

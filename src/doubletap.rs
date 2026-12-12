//! Double-tap detection for the global hotkey.
//!
//! The OS reports every press of ⌘. ; this turns "two presses close together" into one trigger,
//! so a stray single press does nothing.
//!
//!   press ──► armed (remember the time)
//!   press within `window` ──► fire, reset         (a third quick press starts a new pair)
//!   press after `window`  ──► treated as a new first tap
//!   press within `MIN_GAP` of the previous one ──► ignored (key repeat / bounce)
//!
//! Pure logic: callers pass the current time, so it is unit-testable without sleeping.

use std::time::{Duration, Instant};

pub const DEFAULT_WINDOW: Duration = Duration::from_millis(350);
/// Presses closer together than this are key repeat or bounce, not a deliberate second tap.
const MIN_GAP: Duration = Duration::from_millis(40);

pub struct DoubleTap {
    window: Duration,
    /// `None` = single-press mode (every press fires).
    enabled: bool,
    last: Option<Instant>,
}

impl DoubleTap {
    pub fn new(window: Duration) -> Self {
        Self { window, enabled: true, last: None }
    }

    /// Every press fires immediately (the old behaviour).
    pub fn single() -> Self {
        Self { window: DEFAULT_WINDOW, enabled: false, last: None }
    }

    /// Register a press at `now`. Returns true when this press completes a double tap.
    pub fn press(&mut self, now: Instant) -> bool {
        if !self.enabled {
            return true;
        }
        match self.last {
            Some(prev) => {
                let gap = now.saturating_duration_since(prev);
                if gap < MIN_GAP {
                    return false; // repeat/bounce: keep waiting for a real second tap
                }
                if gap <= self.window {
                    self.last = None;
                    return true;
                }
                self.last = Some(now); // too slow: this press is the new first tap
                false
            }
            None => {
                self.last = Some(now);
                false
            }
        }
    }

    /// True while the first tap of a pair has been seen and the second is still welcome.
    pub fn armed(&self, now: Instant) -> bool {
        self.enabled && self.last.is_some_and(|t| now.saturating_duration_since(t) <= self.window)
    }

    /// Forget a half-finished pair (e.g. when the hotkey is switched off).
    pub fn reset(&mut self) {
        self.last = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ms(t0: Instant, n: u64) -> Instant {
        t0 + Duration::from_millis(n)
    }

    #[test]
    fn single_press_does_nothing() {
        let t0 = Instant::now();
        let mut d = DoubleTap::new(DEFAULT_WINDOW);
        assert!(!d.press(t0));
    }

    #[test]
    fn two_quick_presses_fire() {
        let t0 = Instant::now();
        let mut d = DoubleTap::new(DEFAULT_WINDOW);
        assert!(!d.press(t0));
        assert!(d.press(ms(t0, 200)));
    }

    #[test]
    fn two_slow_presses_do_not_fire_but_rearm() {
        let t0 = Instant::now();
        let mut d = DoubleTap::new(DEFAULT_WINDOW);
        assert!(!d.press(t0));
        assert!(!d.press(ms(t0, 900))); // too slow: new first tap
        assert!(d.press(ms(t0, 1100))); // ...so this completes a pair with the 900 ms press
    }

    #[test]
    fn triple_tap_is_one_double_plus_a_new_first_tap() {
        let t0 = Instant::now();
        let mut d = DoubleTap::new(DEFAULT_WINDOW);
        assert!(!d.press(t0));
        assert!(d.press(ms(t0, 150)));
        assert!(!d.press(ms(t0, 300))); // starts a fresh pair
    }

    #[test]
    fn key_repeat_is_ignored() {
        let t0 = Instant::now();
        let mut d = DoubleTap::new(DEFAULT_WINDOW);
        assert!(!d.press(t0));
        assert!(!d.press(ms(t0, 10))); // repeat
        assert!(!d.press(ms(t0, 20))); // repeat
        assert!(d.press(ms(t0, 200))); // real second tap
    }

    #[test]
    fn armed_reflects_the_window() {
        let t0 = Instant::now();
        let mut d = DoubleTap::new(DEFAULT_WINDOW);
        assert!(!d.armed(t0));
        d.press(t0);
        assert!(d.armed(ms(t0, 100)));
        assert!(!d.armed(ms(t0, 500)));
    }

    #[test]
    fn single_mode_fires_every_press() {
        let t0 = Instant::now();
        let mut d = DoubleTap::single();
        assert!(d.press(t0));
        assert!(d.press(ms(t0, 10)));
    }
}

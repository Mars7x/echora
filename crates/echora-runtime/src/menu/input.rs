//! Menu input. No keyboard event waits for a guest frame. The controller
//! can also navigate the menu while the game is stopped at a present.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU8, Ordering};
use std::time::{Duration, Instant};

use echora_input::button;
use parking_lot::Mutex;
use winit::keyboard::KeyCode;

use super::state::Action;

const CLOSED: u8 = 0;
const KEYBOARD: u8 = 1;
const CONTROLLER: u8 = 2;
const RELEASING: u8 = 3;
const OPEN: u64 = button::MINUS | button::PLUS;

#[derive(Default)]
pub(crate) struct Input {
    state: AtomicU8,
    keys: Mutex<VecDeque<Action>>,
}

impl Input {
    pub(crate) fn active(&self) -> bool {
        matches!(self.state.load(Ordering::Acquire), KEYBOARD | CONTROLLER)
    }

    pub(super) fn controller(&self) -> bool {
        self.state.load(Ordering::Acquire) == CONTROLLER
    }

    pub(crate) fn key_down(&self, key: KeyCode, control: bool, repeat: bool) {
        let toggle = key == KeyCode::Escape || (control && key == KeyCode::Comma);
        if !self.active() {
            if toggle && !repeat {
                let _ = self.state.compare_exchange(
                    CLOSED,
                    KEYBOARD,
                    Ordering::AcqRel,
                    Ordering::Relaxed,
                );
            }
            return;
        }
        let action = match key {
            KeyCode::ArrowUp | KeyCode::KeyI => Action::Up,
            KeyCode::ArrowDown | KeyCode::KeyK => Action::Down,
            KeyCode::ArrowLeft | KeyCode::KeyJ => Action::Left,
            KeyCode::ArrowRight | KeyCode::KeyL => Action::Right,
            _ if repeat => return,
            KeyCode::KeyR => Action::Defaults,
            KeyCode::KeyX | KeyCode::Enter => Action::Accept,
            KeyCode::Backspace | KeyCode::KeyZ => Action::Back,
            _ if toggle => Action::Back,
            _ => return,
        };
        let mut keys = self.keys.lock();
        if self.active() && keys.len() < 32 {
            self.state.store(KEYBOARD, Ordering::Release);
            keys.push_back(action);
        }
    }

    /// Deliver neutral controls from the opening chord through release of
    /// the final key. Confirming a choice must never trigger a game action.
    pub(crate) fn capture(&self, held: u64, controller: u64) -> bool {
        match self.state.load(Ordering::Acquire) {
            CLOSED if controller & OPEN == OPEN => {
                let _ = self.state.compare_exchange(
                    CLOSED,
                    CONTROLLER,
                    Ordering::AcqRel,
                    Ordering::Relaxed,
                );
                true
            }
            CLOSED => false,
            RELEASING if held == 0 => {
                self.state.store(CLOSED, Ordering::Release);
                false
            }
            _ => true,
        }
    }

    pub(super) fn next(&self, pad: &mut Buttons, held: u64) -> Option<Action> {
        if let Some(key) = self.keys.lock().pop_front() {
            return Some(key);
        }
        let button = pad.press(held, Instant::now())?;
        self.state.store(CONTROLLER, Ordering::Release);
        Some(button)
    }

    pub(super) fn close(&self) {
        let mut keys = self.keys.lock();
        self.state.store(RELEASING, Ordering::Release);
        keys.clear();
    }
}

pub(super) struct Buttons {
    previous: u64,
    repeat: Option<(u64, Instant)>,
}

impl Buttons {
    pub(super) fn new(held: u64) -> Self {
        Self {
            previous: held,
            repeat: None,
        }
    }

    fn press(&mut self, held: u64, now: Instant) -> Option<Action> {
        use button::*;
        let pressed = held & !self.previous;
        self.previous = held;
        if pressed & B != 0 {
            return Some(Action::Back);
        }
        if pressed & A != 0 {
            return Some(Action::Accept);
        }
        if pressed & Y != 0 {
            return Some(Action::Defaults);
        }
        // HID reports left-stick directions in the four bits after the D-pad.
        let directions = [
            (UP, Action::Up),
            (DOWN, Action::Down),
            (LEFT, Action::Left),
            (RIGHT, Action::Right),
        ];
        for (bit, action) in directions {
            let mask = bit | bit << 4;
            if pressed & mask != 0 {
                self.repeat = Some((mask, now + Duration::from_millis(375)));
                return Some(action);
            }
            if let Some((active, next)) = self.repeat
                && active == mask
            {
                if held & mask == 0 {
                    self.repeat = None;
                } else if now >= next {
                    self.repeat = Some((mask, now + Duration::from_millis(100)));
                    return Some(action);
                }
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opening_and_closing_do_not_press_buttons_in_game() {
        let input = Input::default();
        assert!(!input.capture(button::PLUS, button::PLUS));
        assert!(input.capture(OPEN, OPEN));
        assert!(input.active() && input.controller());
        let mut pad = Buttons::new(OPEN);
        assert_eq!(input.next(&mut pad, OPEN), None);
        assert!(input.capture(0, 0));
        assert_eq!(input.next(&mut pad, button::A), Some(Action::Accept));
        input.close();
        assert!(input.capture(button::A, button::A));
        assert!(input.capture(OPEN, OPEN));
        assert!(!input.active());
        assert!(!input.capture(0, 0));
        assert!(!input.capture(button::A, button::A));
    }

    #[test]
    fn quick_keys_are_ordered_and_cleared_on_close() {
        let input = Input::default();
        let mut pad = Buttons::new(0);
        input.key_down(KeyCode::Comma, false, false);
        assert!(!input.active());
        input.key_down(KeyCode::Comma, true, false);
        assert!(input.active());
        input.key_down(KeyCode::KeyR, false, false);
        input.key_down(KeyCode::ArrowDown, false, false);
        input.key_down(KeyCode::Escape, false, false);
        assert_eq!(input.next(&mut pad, 0), Some(Action::Defaults));
        assert_eq!(input.next(&mut pad, 0), Some(Action::Down));
        input.close();
        assert!(!input.capture(0, 0));
        input.key_down(KeyCode::Escape, false, false);
        input.key_down(KeyCode::Escape, false, true);
        assert!(input.active());
        assert_eq!(input.next(&mut pad, 0), None);
    }

    #[test]
    fn stick_directions_repeat_but_accept_does_not() {
        let mut pad = Buttons::new(0);
        let now = Instant::now();
        let later = now + Duration::from_secs(1);
        assert_eq!(pad.press(button::STICK_L_LEFT, now), Some(Action::Left));
        assert_eq!(pad.press(button::STICK_L_LEFT, now), None);
        assert_eq!(pad.press(button::STICK_L_LEFT, later), Some(Action::Left));
        assert_eq!(pad.press(0, later), None);
        assert_eq!(pad.press(button::A, later), Some(Action::Accept));
        assert_eq!(pad.press(button::A, later + Duration::from_secs(1)), None);
    }
}

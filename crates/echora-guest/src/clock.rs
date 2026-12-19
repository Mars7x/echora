//! A pausable host timebase for interactive runs. All guest cores in one
//! machine share it. Direct and instruction-counted runs retain their own
//! time sources.

use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

#[derive(Debug)]
enum Time {
    Running(Instant),
    Paused(Duration),
}

#[derive(Clone, Debug)]
pub struct Clock(Arc<RwLock<Time>>);

impl Clock {
    pub(super) fn new(epoch: Instant) -> Self {
        Self(Arc::new(RwLock::new(Time::Running(epoch))))
    }

    pub(super) fn elapsed(&self) -> Duration {
        match *self
            .0
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            Time::Running(epoch) => epoch.elapsed(),
            Time::Paused(elapsed) => elapsed,
        }
    }

    /// Stop the physical counter until the guard is dropped. The presenter
    /// is the sole writer. Readers never wait for a menu to close.
    pub fn pause(&self) -> Option<Pause<'_>> {
        let mut state = self
            .0
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Time::Running(epoch) = *state else {
            return None;
        };
        *state = Time::Paused(epoch.elapsed());
        Some(Pause(self))
    }
}

#[must_use]
pub struct Pause<'a>(&'a Clock);

impl Drop for Pause<'_> {
    fn drop(&mut self) {
        let mut state = self
            .0
            .0
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Time::Paused(elapsed) = *state {
            *state = Time::Running(Instant::now() - elapsed);
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::PhysicalCounter;

    #[test]
    fn an_interactive_pause_is_shared_by_all_clones_in_one_machine() {
        let mut counter = PhysicalCounter::default();
        let clock = counter.interactive_clock();
        let mut other = counter.clone();
        let before = counter.read(0);
        let guard = clock.pause();
        let paused = counter.read(1);
        assert!(paused >= before);
        assert!(clock.pause().is_none());
        std::thread::sleep(std::time::Duration::from_millis(2));
        assert_eq!(other.read(0), paused);
        assert_eq!(counter.read(1000), paused);
        // Instruction-based timing remains wholly independent of host time.
        other.instructions_per_second = Some(crate::PHYSICAL_COUNTER_FREQUENCY_HZ);
        assert_eq!(other.read(u64::MAX / 64), u64::MAX / 64);
        drop(guard);
        assert!(counter.read(1000) >= paused);
        assert!(clock.pause().is_some());
        assert_eq!(counter.backward_samples_clamped, 0);
    }
}

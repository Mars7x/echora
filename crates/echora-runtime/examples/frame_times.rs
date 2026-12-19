//! Frame pacing between pairs of guest presents in an ECHORA_PRESENT_INTERVALS report.
//! cargo run -p echora-runtime --example frame_times -- REPORT.json [FIRST LAST]...

use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::{fs::File, io::BufReader, path::PathBuf};

#[derive(Deserialize)]
struct Report {
    nvn: Presents,
}

#[derive(Deserialize)]
struct Presents {
    presented_frames: usize,
    #[serde(default)]
    present_timestamps_us: Vec<u64>,
}

#[derive(Debug)]
struct Pacing {
    fps: f64,
    percentiles_ms: [f64; 3],
    worst_us: u64,
    worst_present: usize,
    over_budget: usize,
}

impl Presents {
    fn validate(&self) -> Result<()> {
        let times = &self.present_timestamps_us;
        ensure!(
            !times.is_empty(),
            "record the run with ECHORA_PRESENT_INTERVALS=1"
        );
        ensure!(
            self.presented_frames == times.len(),
            "incomplete present timestamps"
        );
        ensure!(
            times[0] == 0 && times.is_sorted(),
            "invalid present timestamps"
        );
        Ok(())
    }

    /// Presents are numbered from 1. A range from N to N+1 measures
    /// the one interval ending at N+1.
    fn pacing(&self, first: usize, last: usize) -> Result<Pacing> {
        ensure!(
            first > 0 && first < last && last <= self.present_timestamps_us.len(),
            "need two distinct presents in order within the report, got {first} to {last}"
        );
        let times = &self.present_timestamps_us[first - 1..last];
        let elapsed = times[last - first] - times[0];
        ensure!(
            elapsed > 0,
            "no time elapsed between presents {first} and {last}"
        );
        let mut intervals: Vec<_> = times.windows(2).map(|pair| pair[1] - pair[0]).collect();
        let (index, &worst_us) = intervals
            .iter()
            .enumerate()
            .max_by_key(|&(_, t)| t)
            .context("no intervals")?;
        // A perfectly paced 60 Hz sequence alternates 16666 and 16667 µs
        // when its timestamps are truncated to whole microseconds.
        let budget_us = 1_000_000_u64.div_ceil(60);
        let over_budget = intervals.iter().filter(|&&us| us > budget_us).count();
        intervals.sort_unstable();
        // Linear interpolation including the endpoints.
        let percentiles_ms = [50, 95, 99].map(|percent| {
            let rank = percent * (intervals.len() - 1);
            let lo = intervals[rank / 100];
            let hi = intervals[rank.div_ceil(100)];
            (lo as f64 + (hi - lo) as f64 * (rank % 100) as f64 / 100.) / 1_000.
        });
        Ok(Pacing {
            fps: intervals.len() as f64 * 1_000_000. / elapsed as f64,
            percentiles_ms,
            worst_us,
            worst_present: first + index + 1,
            over_budget,
        })
    }
}

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let path = PathBuf::from(
        args.next()
            .context("usage: frame_times REPORT.json [FIRST LAST]...")?,
    );
    let file = File::open(&path).with_context(|| path.display().to_string())?;
    // The rest of the report, including large profiles, stays off the heap.
    let Report { nvn } = serde_json::from_reader(BufReader::new(file))?;
    nvn.validate()?;
    let mut ranges = args
        .map(|arg| {
            arg.to_string_lossy()
                .parse()
                .context("expected a present number")
        })
        .collect::<Result<Vec<usize>>>()?;
    if ranges.is_empty() {
        ranges.extend([1, nvn.presented_frames]);
    }
    ensure!(
        ranges.len().is_multiple_of(2),
        "each range needs a first and last present"
    );
    for pair in ranges.chunks_exact(2) {
        let (first, last) = (pair[0], pair[1]);
        let stats = nvn.pacing(first, last)?;
        let [p50, p95, p99] = stats.percentiles_ms;
        println!(
            "{first}–{last}  {:.3} FPS  p50 {p50:.3} ms  p95 {p95:.3} ms  p99 {p99:.3} ms  \
             max {:.3} ms at {}  over 60 Hz budget {}/{}",
            stats.fps,
            stats.worst_us as f64 / 1_000.,
            stats.worst_present,
            stats.over_budget,
            last - first
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn window_excludes_the_interval_before_its_first_present() -> Result<()> {
        let report = Presents {
            presented_frames: 5,
            present_timestamps_us: vec![0, 1_000_000, 1_016_666, 1_033_333, 1_100_000],
        };
        report.validate()?;
        let stats = report.pacing(2, 5)?;
        assert_eq!(stats.fps, 30.);
        assert_eq!(
            (stats.worst_present, stats.worst_us, stats.over_budget),
            (5, 66_667, 1)
        );
        assert_eq!(stats.percentiles_ms, [16.667, 61.667, 65.667]);
        let one = report.pacing(2, 3)?;
        assert_eq!(one.percentiles_ms, [16.666; 3]);
        assert_eq!(one.over_budget, 0);
        Ok(())
    }

    #[test]
    fn quantized_sixty_hertz_fits_the_budget() -> Result<()> {
        let mut report = Presents {
            presented_frames: 61,
            present_timestamps_us: (0..=60).map(|n| n * 1_000_000 / 60).collect(),
        };
        report.validate()?;
        let paced = report.pacing(1, 61)?;
        assert_eq!((paced.fps, paced.over_budget), (60., 0));
        report.present_timestamps_us[60] += 1;
        assert_eq!(report.pacing(1, 61)?.over_budget, 1);
        Ok(())
    }

    #[test]
    fn rejects_incomplete_or_invalid_reports() {
        for times in [vec![], vec![0], vec![10, 20], vec![0, 12, 11]] {
            let report = Presents {
                presented_frames: times.len().max(2),
                present_timestamps_us: times,
            };
            assert!(report.validate().is_err());
        }
        let report = Presents {
            presented_frames: 3,
            present_timestamps_us: vec![0, 0, 1],
        };
        for (first, last) in [(0, 1), (2, 2), (2, 1), (1, 2), (1, 4)] {
            assert!(report.pacing(first, last).is_err());
        }
    }
}

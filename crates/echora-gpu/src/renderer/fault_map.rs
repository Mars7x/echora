//! Optional CPU-side record for matching a driver fault to known buffer ranges.
//! Capture no guest bytes and make no device calls on the failure path.

use super::Renderer;
use std::collections::VecDeque;
use std::io::{self, Write};
use std::path::PathBuf;

const HISTORY: usize = 4096;

pub(super) struct FaultMap {
    path: PathBuf,
    rings: Vec<(u64, u64)>,
    // Retirement is a change of ownership, not a device free. A later
    // allocation can reuse an address, so keep all matches in order.
    retired: VecDeque<(&'static str, u64, u64, u64)>,
}

impl FaultMap {
    pub(super) fn new(path: PathBuf, renderer: &Renderer) -> Self {
        let rings = std::iter::once(&renderer.slot)
            .chain(&renderer.spares)
            .filter_map(|slot| Some((renderer.buffer_address(slot.ring.buffer)?, slot.ring.size)))
            .collect();
        Self {
            path,
            rings,
            retired: VecDeque::new(),
        }
    }

    pub(super) fn retire(&mut self, kind: &'static str, base: u64, bytes: u64, submitted: u64) {
        if self.retired.len() == HISTORY {
            self.retired.pop_front();
        }
        self.retired.push_back((kind, base, bytes, submitted));
    }

    pub(super) fn save(&self, renderer: &Renderer) -> io::Result<()> {
        let file = std::fs::File::create_new(&self.path)?;
        let mut out = io::BufWriter::new(file);
        writeln!(
            out,
            "# submitted {} completed {}",
            renderer.flushes, renderer.completed_serial
        )?;
        for &(kind, base, bytes, submitted) in &self.retired {
            writeln!(out, "retired-{kind} {base:#x} {bytes} {submitted}")?;
        }
        for &(base, bytes) in &self.rings {
            writeln!(out, "ring {base:#x} {bytes}")?;
        }
        if let Some(table) = &renderer.page_table {
            writeln!(out, "table {:#x} {}", table.address, table.buffer.size)?;
        }
        for &(base, bytes) in renderer.report_buffers.values() {
            writeln!(out, "resident {base:#x} {bytes}")?;
        }
        for (kind, spans) in [
            ("import", &renderer.addressed),
            ("superseded", &renderer.superseded),
        ] {
            for span in spans {
                writeln!(out, "{kind} {:#x} {}", span.address, span.size)?;
            }
        }
        for group in &renderer.packed {
            for &(_, bytes, offset) in &group.ranges {
                if let Some(base) = group.address.checked_add(offset) {
                    writeln!(out, "packed {base:#x} {bytes}")?;
                }
            }
        }
        out.flush()
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn first_failure_preserves_live_and_retired_ranges() {
        let Ok(gpu) = crate::vulkan::Gpu::new() else {
            return;
        };
        if !gpu.buffer_device_address {
            return;
        }
        let mut renderer = Renderer::new(gpu).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("fault-map.txt");
        renderer.fault_map = Some(Box::new(FaultMap::new(path.clone(), &renderer)));
        renderer.resident_buffer(7, 4096).unwrap();
        let old = renderer.resident_address(7).unwrap();
        renderer.resident_buffer(7, 8192).unwrap();
        let live = renderer.resident_address(7).unwrap();
        let table = renderer.set_page_table(0, &[live]).unwrap().0;
        renderer.note_command_failure("first");
        let saved = std::fs::read_to_string(&path).unwrap();
        assert!(saved.contains(&format!("retired-resident {old:#x} 4096 0\n")));
        assert!(saved.contains(&format!("resident {live:#x} 8192\n")));
        assert!(saved.contains(&format!("table {:#x} 8\n", table.address)));
        assert!(saved.lines().any(|line| line.starts_with("ring ")));
        renderer.retire_resident_buffer(7);
        renderer.note_command_failure("second");
        assert_eq!(std::fs::read_to_string(path).unwrap(), saved);
    }
}

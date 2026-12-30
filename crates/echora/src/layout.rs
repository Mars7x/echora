//! Profile-driven code layout for a translation.
//!
//! The translation's hot code is a small part of gigabytes of window
//! functions spread across the bundles. `echora layout` reads a run's host
//! profile (`ECHORA_HOST_PROFILE`) and writes, per library of the
//! translation, the functions the guest threads ran in, hottest first, to
//! `layout/<file>.order`. The bundles' and the runner's build scripts link
//! with such a file when it exists: lld places those functions first, and
//! each segment starts on a 2 MiB boundary, so the runtime can move the hot
//! start of each library's code onto 2 MiB pages (`huge_text`). Only the
//! final links change; no region is compiled again.

use anyhow::{Context, Result, bail};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

/// The directory of a translation's order files.
pub fn layout_dir(translation: &Path) -> PathBuf {
    translation.join("layout")
}

/// The build script of a bundle or runner crate whose linked file is named
/// `file` (`libechora_bundle_0.so`, `echora-run`): links with
/// `../../layout/<file>.order` (relative to `layout`, the path from the
/// crate to the layout directory) when it exists.
///
/// Cargo runs the script in the package directory. Keep its watched path
/// relative so a copied build watches the new layout. Resolve the linker's
/// path when the script runs, since a cached build script can have been
/// compiled in another translation directory.
pub fn link_script(file: &str, layout: &str) -> String {
    format!(
        "// Generated. Keep this file local.\n\
         // With the profile's order file (echora layout), lld places its\n\
         // functions first and aligns segments to 2 MiB for huge-page text.\n\
         fn main() {{\n\
         \x20   let dir = std::path::Path::new({layout:?});\n\
         \x20   println!(\"cargo:rerun-if-changed={{}}\", dir.display());\n\
         \x20   let order = dir.join({order:?});\n\
         \x20   if std::env::var(\"CARGO_CFG_TARGET_OS\").as_deref() != Ok(\"linux\") || !order.exists() {{\n\
         \x20       return;\n\
         \x20   }}\n\
         \x20   let order = std::path::absolute(order).expect(\"resolve layout order file\");\n\
         \x20   println!(\"cargo:rerun-if-changed={{}}\", order.display());\n\
         \x20   println!(\"cargo:rustc-link-arg=-Wl,--symbol-ordering-file={{}}\", order.display());\n\
         \x20   println!(\"cargo:rustc-link-arg=-Wl,--no-warn-symbol-ordering\");\n\
         \x20   println!(\"cargo:rustc-link-arg=-Wl,-z,max-page-size=0x200000\");\n\
         \x20   println!(\"cargo:rustc-link-arg=-Wl,-z,separate-loadable-segments\");\n\
         }}\n",
        order = format!("{file}.order"),
    )
}

/// Write the order files of `translation` from the host profile at
/// `profile`: per file of the translation's build (`target/release`), the
/// functions holding `coverage` (a fraction) of the samples taken on guest
/// threads, hottest first. Returns (file, functions) per file written.
pub fn write_order_files(
    translation: &Path,
    profile: &Path,
    coverage: f64,
) -> Result<Vec<(String, usize)>> {
    validate_coverage(coverage)?;
    let Profile { total, weights } = read_profile(translation, profile, &[])?;
    if weights.is_empty() {
        bail!("no named functions in this profile. Use the matching unstripped translation");
    }
    let mut ranked: Vec<_> = weights.into_iter().collect();
    ranked.sort_by(|a, b| b.1.samples.cmp(&a.1.samples).then_with(|| a.0.cmp(&b.0)));
    let mut files: HashMap<String, (Vec<String>, u64)> = HashMap::new();
    let mut taken = 0;
    for ((path, name), weight) in ranked {
        if coverage < 1.0 && taken as f64 / total as f64 >= coverage {
            break;
        }
        taken += weight.samples;
        let file = path.file_name().unwrap_or_default().to_string_lossy();
        let (names, bytes) = files.entry(file.into_owned()).or_default();
        names.push(name);
        *bytes = bytes.saturating_add(weight.bytes);
    }
    let dir = layout_dir(translation);
    std::fs::create_dir_all(&dir)?;
    let mut written: Vec<_> = files
        .into_iter()
        .map(|(file, (names, bytes))| {
            std::fs::write(dir.join(format!("{file}.order")), names.join("\n") + "\n")?;
            std::fs::write(dir.join(format!("{file}.bytes")), format!("{bytes}\n"))?;
            Ok((file, names.len()))
        })
        .collect::<Result<_>>()?;
    written.sort();
    Ok(written)
}

/// Counts for all guest-thread samples in the translation, including
/// helpers and runtime code. Only samples inside a symbol have a name.
struct Profile {
    total: u64,
    weights: HashMap<(PathBuf, String), Weight>,
}

#[derive(Default)]
struct Weight {
    samples: u64,
    bytes: u64,
}

fn read_profile(translation: &Path, profile: &Path, guest_threads: &[u64]) -> Result<Profile> {
    let text = std::fs::read_to_string(profile)
        .with_context(|| format!("read the host profile {}", profile.display()))?;
    let release = translation.join("target/release");
    let release = release.canonicalize().unwrap_or(release);
    let samples = profile_samples(&text, &release, guest_threads)?;
    // A bundle can contain hundreds of MiB of code. Finish each file
    // and release its symbol table before opening the next.
    let mut weights = HashMap::new();
    let mut total = 0_u64;
    for (path, group) in samples {
        let table = Symbols::read(path).with_context(|| format!("read {}", path.display()))?;
        let mut hits = HashMap::<&str, Weight>::new();
        for (offset, count) in group {
            total = total
                .checked_add(count)
                .context("host profile count overflow")?;
            if let Some(name) = table.at_offset(offset) {
                hits.entry(name).or_default().samples += count;
            }
        }
        // The linker orders every occurrence of a matching name, even
        // when the profile sampled only one copy. Allow for alignment
        // between functions. This estimate only bounds startup copying.
        for (_, size, name) in &table.functions {
            if let Some(hit) = hits.get_mut(name.as_str()) {
                hit.bytes = hit.bytes.saturating_add(size.saturating_add(63));
            }
        }
        for (name, count) in hits {
            weights.insert((path.to_owned(), name.to_owned()), count);
        }
    }
    if total == 0 {
        bail!(
            "the profile has no guest-thread samples in {}",
            release.display()
        );
    }
    Ok(Profile { total, weights })
}

fn validate_coverage(coverage: f64) -> Result<()> {
    if !(coverage > 0.0 && coverage <= 1.0) {
        bail!("coverage must be greater than zero and at most one");
    }
    Ok(())
}

pub fn hot_regions(
    translation: &Path,
    profile: &Path,
    coverage: f64,
    guest_threads: &[u64],
) -> Result<Vec<u64>> {
    validate_coverage(coverage)?;
    let profile = read_profile(translation, profile, guest_threads)?;
    rank_regions(
        profile
            .weights
            .into_iter()
            .map(|((_, name), weight)| (name, weight.samples)),
        coverage,
    )
}

fn region_of(symbol: &str) -> Option<u64> {
    let name = format!("{:#}", rustc_demangle::try_demangle(symbol).ok()?);
    let (crate_name, _) = name.split_once("::")?;
    let id = u64::from_str_radix(crate_name.strip_prefix("gen_r_")?, 16).ok()?;
    Some(echora_lift::codegen::source_region(id))
}

fn rank_regions(weights: impl Iterator<Item = (String, u64)>, coverage: f64) -> Result<Vec<u64>> {
    let mut counts = HashMap::<u64, u64>::new();
    for (name, count) in weights {
        if let Some(region) = region_of(&name) {
            *counts.entry(region).or_default() += count;
        }
    }
    // Runtime functions and driver work cannot be accelerated by
    // per-region lift options. Only generated code counts here.
    let total: u64 = counts.values().sum();
    if total == 0 {
        bail!("no generated guest code in this profile. Use the matching unstripped translation");
    }
    let mut ranked: Vec<_> = counts.into_iter().collect();
    ranked.sort_unstable_by_key(|&(id, count)| (std::cmp::Reverse(count), id));
    let mut covered = 0;
    let mut regions = Vec::new();
    for (id, count) in ranked {
        regions.push(id);
        covered += count;
        // Compare the fraction directly. For instance, 0.55 * 100
        // rounds up past 55, which would add an unnecessary region.
        if coverage < 1.0 && covered as f64 / total as f64 >= coverage {
            break;
        }
    }
    Ok(regions)
}

/// File offsets and counts of guest samples grouped by executable path.
type Samples<'a> = BTreeMap<&'a Path, Vec<(u64, u64)>>;

fn profile_samples<'a>(
    text: &'a str,
    release: &Path,
    guest_threads: &[u64],
) -> Result<Samples<'a>> {
    let Some((maps, samples)) = text.split_once("\n--\n") else {
        bail!("not a host profile (no `--` line after the address map)");
    };
    // Executable file mappings under `release`: (start, end, file offset, path).
    let mappings: Vec<(u64, u64, u64, &Path)> = maps
        .lines()
        .filter_map(|line| {
            let mut rest = line;
            let mut field = || {
                let (value, next) = rest.trim_start().split_once(char::is_whitespace)?;
                rest = next;
                Some(value)
            };
            let range = field()?;
            let perms = field()?;
            let offset = u64::from_str_radix(field()?, 16).ok()?;
            field()?; // device
            field()?; // inode
            let path = Path::new(rest.trim_start());
            if !perms.contains('x')
                || !path.starts_with(release)
                || path
                    .components()
                    .any(|part| part == std::path::Component::ParentDir)
            {
                return None;
            }
            let (start, end) = range.split_once('-')?;
            Some((
                u64::from_str_radix(start, 16).ok()?,
                u64::from_str_radix(end, 16).ok()?,
                offset,
                path,
            ))
        })
        .collect();
    let mut out = Samples::new();
    for line in samples.lines() {
        // A worker can switch guest threads between samples. Filter on the
        // guest ID before combining samples at the same instruction.
        let mut fields = line.split_whitespace();
        let [Some(count), Some(address), _, _, Some(guest), None] =
            std::array::from_fn(|_| fields.next())
        else {
            continue;
        };
        let Ok(guest) = guest.parse::<u64>() else {
            continue;
        };
        if guest == 0 || (!guest_threads.is_empty() && !guest_threads.contains(&guest)) {
            continue;
        }
        let (Ok(count), Ok(address)) = (
            count.parse::<u64>(),
            u64::from_str_radix(address.trim_start_matches("0x"), 16),
        ) else {
            continue;
        };
        if count == 0 {
            continue;
        }
        if let Some((start, _, offset, path)) = mappings
            .iter()
            .find(|(start, end, _, _)| (*start..*end).contains(&address))
        {
            let position = (address - start)
                .checked_add(*offset)
                .context("host profile offset overflow")?;
            out.entry(path).or_default().push((position, count));
        }
    }
    Ok(out)
}

/// The function symbols of an ELF64 little-endian file, by file offset.
struct Symbols {
    /// (file offset, size, name), sorted by offset.
    functions: Vec<(u64, u64, String)>,
}

impl Symbols {
    fn read(path: &Path) -> Result<Self> {
        let data = std::fs::read(path)?;
        Self::parse(&data)
    }

    fn parse(data: &[u8]) -> Result<Self> {
        let u16_at = |at: usize| -> Result<u64> {
            Ok(
                u16::from_le_bytes(data.get(at..at + 2).context("truncated ELF")?.try_into()?)
                    .into(),
            )
        };
        let u32_at = |at: usize| -> Result<u64> {
            Ok(
                u32::from_le_bytes(data.get(at..at + 4).context("truncated ELF")?.try_into()?)
                    .into(),
            )
        };
        let u64_at = |at: usize| -> Result<u64> {
            Ok(u64::from_le_bytes(
                data.get(at..at + 8).context("truncated ELF")?.try_into()?,
            ))
        };
        if data.get(..6) != Some(b"\x7fELF\x02\x01") {
            bail!("not a little-endian ELF64 file");
        }
        // Loadable segments: (virtual address, file offset, file size).
        let (phoff, phentsize, phnum) = (u64_at(0x20)?, u16_at(0x36)?, u16_at(0x38)?);
        let mut loads = Vec::new();
        for index in 0..phnum {
            let at = (phoff + index * phentsize) as usize;
            if u32_at(at)? == 1 {
                loads.push((u64_at(at + 0x10)?, u64_at(at + 8)?, u64_at(at + 0x20)?));
            }
        }
        let to_offset = |vaddr: u64| {
            loads.iter().find_map(|&(base, offset, size)| {
                (base..base + size)
                    .contains(&vaddr)
                    .then(|| vaddr - base + offset)
            })
        };
        let (shoff, shentsize, shnum) = (u64_at(0x28)?, u16_at(0x3a)?, u16_at(0x3c)?);
        let section = |index: u64| (shoff + index * shentsize) as usize;
        let mut functions = Vec::new();
        for index in 0..shnum {
            let at = section(index);
            // SHT_SYMTAB (2), else SHT_DYNSYM (11) in a stripped file.
            let kind = u32_at(at + 4)?;
            if kind != 2 && kind != 11 {
                continue;
            }
            let (offset, size, entsize) =
                (u64_at(at + 0x18)?, u64_at(at + 0x20)?, u64_at(at + 0x38)?);
            let strings = section(u32_at(at + 0x28)?);
            let (string_offset, string_size) = (u64_at(strings + 0x18)?, u64_at(strings + 0x20)?);
            let names = data
                .get(string_offset as usize..(string_offset + string_size) as usize)
                .context("truncated ELF string table")?;
            for entry in 0..size / entsize.max(1) {
                let symbol = (offset + entry * entsize) as usize;
                let info = *data.get(symbol + 4).context("truncated ELF symbol")?;
                let (value, length) = (u64_at(symbol + 8)?, u64_at(symbol + 0x10)?);
                // STT_FUNC with a size and an address.
                if info & 0xf != 2 || length == 0 || value == 0 {
                    continue;
                }
                let name_at = u32_at(symbol)? as usize;
                let name = names
                    .get(name_at..)
                    .and_then(|rest| rest.split(|&b| b == 0).next())
                    .map(|bytes| String::from_utf8_lossy(bytes).into_owned())
                    .unwrap_or_default();
                if let (false, Some(file_offset)) = (name.is_empty(), to_offset(value)) {
                    functions.push((file_offset, length, name));
                }
            }
            if kind == 2 {
                break;
            }
        }
        functions.sort();
        functions.dedup_by_key(|function| function.0);
        Ok(Self { functions })
    }

    /// The function holding file offset `offset`.
    fn at_offset(&self, offset: u64) -> Option<&str> {
        let index = self.functions.partition_point(|f| f.0 <= offset);
        let (start, size, name) = self.functions.get(index.checked_sub(1)?)?;
        (offset < start + size).then_some(name.as_str())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Uses the host test executable as the Linux translation ELF.
    #[cfg(all(
        target_os = "linux",
        target_pointer_width = "64",
        target_endian = "little"
    ))]
    #[test]
    fn the_running_test_binary_resolves_its_own_functions() {
        let exe = std::env::current_exe().unwrap();
        let symbols = Symbols::read(&exe).unwrap();
        assert!(!symbols.functions.is_empty());
        // Every function resolves at its own start, and no two overlap.
        let (offset, size, name) = &symbols.functions[symbols.functions.len() / 2];
        assert_eq!(symbols.at_offset(*offset), Some(name.as_str()));
        assert_eq!(symbols.at_offset(offset + size - 1), Some(name.as_str()));
    }

    #[test]
    fn order_files_rank_guest_samples_by_function() {
        let elf = include_bytes!("../tests/fixtures/layout.elf");
        let symbols = Symbols::parse(elf).unwrap();
        let release = std::env::temp_dir().join(format!("echora-layout-{}", std::process::id()));
        let target = release.join("target/release");
        std::fs::create_dir_all(&target).unwrap();
        let copy = target.join("echora-run");
        std::fs::write(&copy, elf).unwrap();
        let copy = copy.canonicalize().unwrap();
        // One mapping of the whole file at 0x10000000, offset 0.
        let len = std::fs::metadata(&copy).unwrap().len();
        let [hot, warm] = &symbols.functions[..] else {
            panic!("expected two fixture functions");
        };
        let profile = |first, second| {
            format!(
                "10000000-{:x} r-xp 00000000 00:00 0 {}\n--\n\
             {first} {:#x} 1 0x0 5\n{second} {:#x} 1 0x0 5\n50 {:#x} 1 0x0 0\n",
                0x1000_0000 + len,
                copy.display(),
                0x1000_0000 + hot.0,
                0x1000_0000 + warm.0,
                0x1000_0000 + warm.0,
            )
        };
        let path = release.join("profile.txt");
        // Multiplying 0.55 by 100 rounds above 55. Exactly 55 hits
        // should still suffice to place just the first symbol.
        std::fs::write(&path, profile(55, 45)).unwrap();
        let written = write_order_files(&release, &path, 0.55).unwrap();
        assert_eq!(written, vec![("echora-run".to_owned(), 1)]);
        let size = std::fs::read_to_string(release.join("layout/echora-run.bytes")).unwrap();
        assert_eq!(size.trim().parse::<u64>().unwrap(), hot.1 + 63);
        std::fs::write(&path, profile(7, 3)).unwrap();
        let written = write_order_files(&release, &path, 1.0).unwrap();
        assert_eq!(written, vec![("echora-run".to_owned(), 2)]);
        let err = hot_regions(&release, &path, 0.8, &[]).unwrap_err();
        assert!(err.to_string().contains("no generated guest code"));
        let order = std::fs::read_to_string(release.join("layout/echora-run.order")).unwrap();
        assert_eq!(order, "hot\nwarm\n");
        std::fs::remove_dir_all(&release).unwrap();
    }

    #[test]
    fn guest_coverage_merges_split_crates_before_ranking() {
        assert_eq!(region_of("_RNvC8gen_r_ab3run"), Some(0xab));
        assert_eq!(region_of("_RNvCs123_8gen_r_ab3run"), Some(0xab));
        assert_eq!(region_of("_RNvC4util8gen_r_ab"), None);
        let weights = || {
            [
                ("_ZN8gen_r_ab3runE", 2),
                ("_ZN17gen_r_100000000ab3runE", 4),
                ("_ZN8gen_r_243runE", 2),
                ("_ZN8gen_r_cd3runE", 2),
                ("_ZN7runtime6helperE", 100),
                ("_ZN8gen_r_gg3runE", 100),
                ("driver", 200),
            ]
            .into_iter()
            .map(|(name, n)| (name.to_owned(), n))
        };
        assert_eq!(rank_regions(weights(), 0.6).unwrap(), [0xab]);
        assert_eq!(rank_regions(weights(), 0.61).unwrap(), [0xab, 0x24]);
        assert_eq!(rank_regions(weights(), 1.0).unwrap(), [0xab, 0x24, 0xcd]);
        assert!(rank_regions(std::iter::empty(), 0.95).is_err());
        let two = |a, b| {
            [
                ("_ZN8gen_r_ab3runE".to_owned(), a),
                ("_ZN8gen_r_243runE".to_owned(), b),
            ]
            .into_iter()
        };
        assert_eq!(rank_regions(two(55, 45), 0.55).unwrap(), [0xab]);
        assert_eq!(
            rank_regions(two(u64::MAX - 1, 1), 1.0).unwrap(),
            [0xab, 0x24]
        );
    }

    #[test]
    fn profile_commands_require_a_valid_fraction() {
        for coverage in [0.0, -1.0, f64::NAN, 1.01] {
            let err = write_order_files(Path::new(""), Path::new(""), coverage).unwrap_err();
            assert!(err.to_string().contains("coverage"));
            let err = hot_regions(Path::new(""), Path::new(""), coverage, &[]).unwrap_err();
            assert!(err.to_string().contains("coverage"));
        }
    }

    #[test]
    fn paths_may_contain_spaces_but_stay_in_the_build_directory() {
        let text = "1000-2000 r-xp 00001000 00:00 0      /a b/target/release/test app\n\
        2000-3000 r-xp 00000000 00:00 0 /a b/target/release/../escape\n--\n\
        22 0x1100 1 0 4\n1 0x2100 0 0 4\n99 0x1150 0 0 0\n0 0x1101 1 0 4\n";
        assert_eq!(
            profile_samples(text, Path::new("/a b/target/release"), &[]).unwrap(),
            BTreeMap::from([(
                Path::new("/a b/target/release/test app"),
                vec![(0x1100, 22)]
            )])
        );
    }

    #[test]
    fn thread_selection_follows_guest_ids_across_host_workers() {
        let text = "1000-2000 r-xp 00000000 00:00 0 /r/app\n--\n\
            5 1100 9 0 7\n10 1100 9 0 8\n3 1100 10 0 7\n4 1200 9 0 9\n6 1300 7 0 0\n";
        let samples = |ids: &[u64]| profile_samples(text, Path::new("/r"), ids).unwrap();
        let app = Path::new("/r/app");
        assert_eq!(samples(&[7, 9])[app], [(256, 5), (256, 3), (512, 4)]);
        assert_eq!(samples(&[])[app].len(), 4);
        assert!(samples(&[11]).is_empty());
    }

    #[test]
    fn invalid_sample_offsets_are_rejected() {
        let profile = "1000-2000 r-xp ffffffffffffffff 00:00 0 /r/test\n--\n1 0x1001 1 0 9\n";
        let err = profile_samples(profile, Path::new("/r"), &[]).unwrap_err();
        assert!(err.to_string().contains("offset overflow"));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn cached_link_script_reads_the_layout_of_its_current_package() {
        use std::{fs, process::Command};
        let root = std::env::temp_dir().join(format!("echora-order-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        let old = root.join("first/bundles/0");
        let package = root.join("second copy/bundles/0");
        let layout = root.join("second copy/layout");
        for dir in [&old, &package, &layout] {
            fs::create_dir_all(dir).unwrap();
        }
        let source = old.join("build.rs");
        let script = root.join("link");
        fs::write(
            &source,
            link_script("libechora_bundle_0.so", "../../layout"),
        )
        .unwrap();
        let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
        assert!(
            Command::new(rustc)
                .env("CARGO_MANIFEST_DIR", &old)
                .arg("--edition=2024")
                .arg(source)
                .arg("-o")
                .arg(&script)
                .status()
                .unwrap()
                .success()
        );
        let run = || {
            let output = Command::new(&script)
                .current_dir(&package)
                .env("CARGO_MANIFEST_DIR", &package)
                .env("CARGO_CFG_TARGET_OS", "linux")
                .output()
                .unwrap();
            assert!(output.status.success());
            String::from_utf8(output.stdout).unwrap()
        };
        let before = run();
        assert!(before.contains("cargo:rerun-if-changed=../../layout"));
        assert!(!before.contains("symbol-ordering-file"));
        let order = layout.join("libechora_bundle_0.so.order");
        fs::write(&order, "hot\n").unwrap();
        let after = run();
        let emitted = after
            .lines()
            .find_map(|line| line.strip_prefix("cargo:rustc-link-arg=-Wl,--symbol-ordering-file="))
            .unwrap();
        assert!(Path::new(emitted).is_absolute());
        assert_eq!(
            fs::canonicalize(emitted).unwrap(),
            fs::canonicalize(order).unwrap()
        );
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn link_script_names_the_order_file() {
        let script = link_script("libechora_bundle_3.so", "../../layout");
        assert!(script.contains("\"libechora_bundle_3.so.order\""));
        assert!(script.contains("\"../../layout\""));
        assert!(script.contains("max-page-size=0x200000"));
    }
}

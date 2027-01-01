#!/bin/sh
# Run from the checkout root. Each trial owns its save and report.
set -eu
umask 077
ulimit -c 0
preset=
case "${1:-}" in
    --room|--leave-room|--forest|--forest-approach|--forest-steady) preset=${1#--} ;;
esac
if [ -n "$preset" ]; then
    if [ "$#" -ne 3 ]; then
        echo "usage: $0 $1 GAME CHECKPOINT_DIRECTORY" >&2
        exit 2
    fi
    case "$preset" in
        room) set -- "$2" 4000 5600 "$3" ;;
        leave-room) set -- "$2" 6300 7100 "$3" ;;
        forest) set -- "$2" 3800 4600 "$3" ;;
        forest-approach) set -- "$2" 3800 3900 "$3" ;;
        forest-steady) set -- "$2" 3900 4600 "$3" ;;
    esac
    keys=$(python3 - "$preset" <<'PY'
import sys

preset = sys.argv[1]
buttons = ["A", "PLUS", "A", "PLUS", "A", "B", "A"]
keys = ["NONE"] * (475 if preset.startswith("forest") else 450)
keys[::15] = buttons + ["A"] * (len(keys[::15]) - len(buttons))
if preset == "room":
    keys += ["STICK_L_DOWN"] * 45 + ["STICK_L_UP"] * 25 + ["STICK_L_RIGHT"] * 45
elif preset == "leave-room":
    # Walk to the door, open it, advance dialogue and allow the autosave.
    keys += ["STICK_L_DOWN"] * 65 + ["A"] + ["NONE"] * 34 + ["PLUS"]
    keys += ["A" if i % 6 == 5 else "NONE" for i in range(275)]
    keys += ["STICK_L_UP"] * 30
else:
    keys += ["STICK_L_UP"] * 30
# Past the last entry, the input driver defaults to pressing A.
keys += ["NONE"] * ((1106 if preset == "leave-room" else 800) - len(keys))
print(",".join(keys))
PY
)
    unset ECHORA_AUTO_START ECHORA_AUTO_END ECHORA_AUTO_HOLD
    export ECHORA_AUTO_PRESS=8 ECHORA_AUTO_KEYS="$keys"
fi
if [ "$#" -ne 3 ] && [ "$#" -ne 4 ]; then
    echo "usage: $0 GAME FIRST LAST [CHECKPOINT_DIRECTORY]" >&2
    exit 2
fi
case "$2:$3" in
    *[!0-9:]*) exit 2 ;;
esac
if ! { [ "$2" -gt 0 ] && [ "$3" -gt "$2" ]; }; then
    echo "Expected two increasing positive present numbers" >&2
    exit 2
fi
test -x target/release/echora && test -x target/debug/examples/frame_times || {
    echo "Build echora and frame_times first (see docs/development.md)" >&2
    exit 1
}
mkdir -p work
trial=$(mktemp -d "$PWD/work/trial-XXXXXXXX")
echo "Trial directory: $trial"
if [ "${ECHORA_CHECK_PAGE_TABLE:-}" = 1 ]; then
    export ECHORA_GPU_FAULT_MAP="$trial/gpu-fault-map.txt"
fi
export ECHORA_SAVE_DIR="$trial/save"
mkdir "$ECHORA_SAVE_DIR"
if [ "$#" -eq 4 ]; then
    test -d "$4" || exit 2
    # A linked file could let writes escape the trial.
    checkpoint=$(realpath -- "$4")
    links=$(find "$checkpoint/" ! -type f ! -type d -print -quit)
    if [ -n "$links" ]; then
        echo "Checkpoint must contain only directories and regular files" >&2
        exit 2
    fi
    cp -R -- "$checkpoint/." "$ECHORA_SAVE_DIR/"
fi
unset ECHORA_RUN_REPORT ECHORA_WINDOW ECHORA_AUDIO
export ECHORA_GPU=1 ECHORA_PROFILE_FROM="$2" ECHORA_STOP_PRESENT="$3"
export ECHORA_PRESENT_INTERVALS=1 ECHORA_PRESENT_RATE=100
export ECHORA_AUTO_PRESS="${ECHORA_AUTO_PRESS:-120}"
export ECHORA_AUTO_KEYS="${ECHORA_AUTO_KEYS:-A,PLUS,A,PLUS,A,B,A}"
export ECHORA_CAPTURE_DIR="$trial/frames"
mkdir "$ECHORA_CAPTURE_DIR"
status=0
timeout -k 30s 30m target/release/echora run "$1" --budget 18446744073709551615 > "$trial/run.log" 2>&1 || status=$?
report=$(sed -n 's/^report: //p' "$trial/run.log" | head -1)
if [ "$status" -ne 0 ]; then
    # A device loss can still produce a useful stop report. Keep it
    # separate from complete trials and preserve the runner's status.
    if [ -f "$report" ] && cp -- "$report" "$trial/failed-report.json"; then
        echo "Failed run report: $trial/failed-report.json" >&2
    fi
    if [ -f "$trial/gpu-fault-map.txt" ]; then
        echo "GPU buffer map: $trial/gpu-fault-map.txt" >&2
        python3 - "$trial/run.log" "$trial/gpu-fault-map.txt" >&2 <<'PY' || echo 'Could not classify GPU fault' >&2
import re, sys

pattern = re.compile(r"GPUVM fault detected at address (0x[0-9a-fA-F]+)")
with open(sys.argv[1], errors="replace") as log:
    faults = sorted({int(m[1], 16) for line in log if (m := pattern.search(line))})
matched = set()
with open(sys.argv[2], errors="replace") as ranges:
    for line in ranges:
        fields = line.split()
        if len(fields) < 3 or fields[0].startswith("#"):
            continue
        try:
            base, size = int(fields[1], 16), int(fields[2])
        except ValueError:
            continue
        for index, address in enumerate(faults, 1):
            if base <= address < base + size:
                matched.add(index)
                print(f"GPU fault {index} matches {fields[0]} at offset {address-base:#x}")
for index in range(1, len(faults) + 1):
    if index not in matched:
        print(f"GPU fault {index} outside recorded buffer ranges")
PY
    fi
    tail -20 "$trial/run.log" >&2
    exit "$status"
fi
cp -- "$report" "$trial/report.json"
# Keep the full-window result first for tools reading pacing.txt.
if [ "$preset" = forest ]; then
    target/debug/examples/frame_times "$trial/report.json" "$2" "$3" "$2" 3900 3900 "$3" > "$trial/pacing.txt"
else
    target/debug/examples/frame_times "$trial/report.json" "$2" "$3" > "$trial/pacing.txt"
fi
cat "$trial/pacing.txt"
if [ -n "$preset" ]; then
    python3 - "$trial/report.json" "$preset" "$3" "$4" "$2" <<'PY'
import json
import os
import sys
from pathlib import Path

with open(sys.argv[1]) as report:
    data = json.load(report)
nvn = data["nvn"]
notes = nvn["gpu_notes"]
model = data.get("thread_model", {})
scheduler = model.get("scheduler", {})
lock = scheduler.get("parallel_lock", {})
# Select by guest execution time. Thread IDs can change across runs.
intervals = int(sys.argv[3]) - int(sys.argv[5])
times = scheduler.get("thread_time_us", {})
instructions = scheduler.get("thread_window_instructions", {})
def report_thread(thread, label):
    micros = times.get(thread, {}).get("guest", 0)
    if not micros:
        return
    print(f"{label} {thread} execution {micros / intervals / 1000:.3f} ms/frame")
    wait = times[thread].get("lock_wait")
    if wait is not None:
        print(f"{label} {thread} machine lock wait {wait / intervals / 1000:.3f} ms/frame")
    count = instructions.get(thread)
    if count:
        print(f"{label} {thread} ran {count:,} instructions in {micros / 1e6:.3f} s "
              f"({count / micros:.2f} instructions/µs)")

if times:
    busiest = max(times, key=lambda tid: times[tid].get("guest", 0))
    report_thread(busiest, "Guest thread")
    main = model.get("main_thread_id")
    if main is not None and str(main) != busiest:
        report_thread(str(main), "Main guest thread")
if lock.get("boundaries") and "held_us" in lock and "wait_us" in lock:
    print(f"Machine lock over {lock['boundaries']:,} boundaries "
          f"{lock['held_us'] / intervals / 1000:.3f} ms/frame held, "
          f"{lock['wait_us'] / intervals / 1000:.3f} ms/frame combined waits")
renderer = scheduler.get("locked_renderer", {})
if renderer.get("calls") and "held_us" in renderer:
    print(f"Machine lock during {renderer['calls']:,} renderer calls "
          f"{renderer['held_us'] / intervals / 1000:.3f} ms/frame")
streams = [row["timing"] for row in scheduler.get("zstd_profile") or []
           if row.get("decoder") == "stream" and row["timing"].get("parallel_calls")]
if streams:
    calls = sum(row["parallel_calls"] for row in streams)
    access = sum(row["guest_memory_held_ns"] for row in streams)
    wait = sum(row["machine_lock_wait_ns"] for row in streams)
    print(f"Parallel Zstd streams over {calls:,} calls "
          f"{access / intervals / 1e6:.3f} ms/frame holding the machine lock for guest memory, "
          f"{wait / intervals / 1e6:.3f} ms/frame waiting for the machine lock")
held = scheduler.get("boundary_held_us", {})
for kind, micros in sorted(held.items(), key=lambda pair: -pair[1])[:3]:
    if micros:
        print(f"Machine lock held during {kind} {micros / intervals / 1000:.3f} ms/frame")
# The guest calls below hold the NVN lock. Their durations can overlap
# the replay worker's acquisition timer and do not measure its wait.
prefix = "stat: nvn held us by "
holders = [(micros, name[len(prefix):]) for name, micros in notes.items()
           if name.startswith(prefix) and micros]
for micros, name in sorted(holders, reverse=True)[:3]:
    print(f"NVN lock held during {name} {micros / intervals / 1000:.3f} ms/frame")
sent = scheduler.get("worker_notifications", 0)
avoided = scheduler.get("worker_notifications_avoided", 0)
if sent + avoided:
    print(f"Targeted worker notifications {sent:,}, avoided {avoided:,} "
          f"({avoided / (sent + avoided):.1%} of requests)")
for source in ("binary", "SPIR-V"):
    key = f"stat: programs from {source}"
    if key in notes and f"{key} us" in notes:
        micros = notes[f"{key} us"]
        print(f"Programs from {source} {notes[key]:,} in {micros / 1e6:.3f} s")
draws = notes.get("stat: draws")
draw_time = notes.get("stat: draw microseconds")
if draws and draw_time is not None:
    print(f"Draw calls {draws:,} at {draw_time / draws:.3f} µs/draw")
    print(f"Draw calls {draw_time / intervals / 1000:.3f} ms/frame")
    for prefix, label in [("stat: draw ns ", "Draw"), ("stat: renderer ns ", "Renderer")]:
        phases = [(ns, key[len(prefix):]) for key, ns in notes.items() if key.startswith(prefix)]
        for ns, phase in sorted(phases, reverse=True):
            print(f"{label} phase {phase} {ns / intervals / 1e6:.3f} ms/frame")
checks = notes.get("stat: replay uniform checks", 0)
if checks:
    for phase in ("program", "dependencies"):
        ns = notes.get(f"stat: replay uniform {phase} ns")
        if ns is not None:
            print(f"Replay uniform {phase} {checks:,} checks at {ns / checks:.1f} ns/check, "
                  f"{ns / intervals / 1e6:.3f} ms/frame")
replay = notes.get("stat: replay thread us")
if replay is not None:
    print(f"GPU replay {replay / intervals / 1000:.3f} ms/frame (60 Hz budget {1000 / 60:.3f} ms)")
sampled = notes.get("stat: replay sampled pieces", 0)
if sampled:
    cpu = notes["stat: replay cpu ns"] / intervals / 1e6
    wall = notes["stat: replay sampled ns"] / intervals / 1e6
    print(f"Replay CPU over {sampled:,} pieces {cpu:.3f} CPU, {wall:.3f} elapsed ms/frame")
    switched = notes.get("stat: replay switched pieces", 0)
    switched_wall = notes.get("stat: replay switched ns", 0) / intervals / 1e6
    switched_cpu = notes.get("stat: replay switched cpu ns", 0) / intervals / 1e6
    print(f"Replay context switches {notes['stat: replay voluntary switches']:,} voluntary, "
          f"{notes['stat: replay involuntary switches']:,} involuntary across {switched:,} pieces "
          f"({switched_cpu:.3f} CPU, {switched_wall:.3f} elapsed ms/frame)")
hits = notes.get("stat: texture binding memo hits", 0)
misses = notes.get("stat: texture binding memo misses", 0)
if hits + misses:
    print(f"Texture bindings per frame {hits / intervals:,.2f} hits, "
          f"{misses / intervals:,.2f} misses ({hits / (hits + misses):.1%} hit rate)")
checks = notes.get("stat: texture checks")
check_time = notes.get("stat: texture check microseconds")
if checks and check_time is not None:
    print(f"Texture checks {checks:,} at {check_time / checks:.3f} µs/check")
resolved = nvn.get("texture_address_resolutions")
retained = nvn.get("texture_address_retained_hits")
if resolved is not None and retained is not None:
    print(f"Texture addresses resolved {resolved:,}, repeat resolutions avoided {retained:,}")
single = notes.get("stat: texture lookups covered by one virtual mapping")
if single is not None:
    print(f"Texture lookups covered by one virtual mapping {single:,}")
imported = notes.get("stat: dma-buf bytes imported", 0)
reused_bytes = notes.get("stat: dma-buf bytes reused after pool release", 0)
if imported or reused_bytes:
    print(f"DMA-BUF bytes imported {imported:,}, reused after pool release {reused_bytes:,}")
uploaded = notes.get("stat: ring upload bytes")
if uploaded is not None:
    reused_uniforms = notes.get("stat: uniform upload bytes reused", 0)
    print(f"Ring bytes uploaded {uploaded:,}, uniform bytes reused {reused_uniforms:,}")
lookups = notes.get("stat: shared span index lookups")
reused = notes.get("stat: draw input write lookups reused")
if lookups is not None and reused is not None:
    print(f"Shared span searches {lookups:,}, draw input write checks reused {reused:,}")
pieces = notes.get("stat: replay thread pieces")
if pieces is not None:
    print(f"Replay pieces {pieces:,}")
print(f"Shared buffer clears {notes.get('stat: shared buffer clears', 0):,}, bytes {notes.get('stat: shared buffer bytes cleared', 0):,}")
print(f"Shared uniform updates {notes.get('stat: shared uniform updates', 0):,}")
transfers = notes.get("stat: CPU reads waiting for shared transfers", notes.get("stat: CPU reads waiting for shared clears", 0))
print(f"CPU reads waiting for shared transfers {transfers:,}")
clears = notes.get("stat: replay deferred buffer clears", 0)
print(f"Deferred buffer clears {clears:,}")
updates = notes.get("stat: replay deferred uniform updates", 0)
print(f"Deferred uniform updates {updates:,}")
waits = notes.get("stat: CPU writes waiting for queued reads", 0)
wait_us = notes.get("stat: CPU writes waiting for queued reads us", 0)
print(f"CPU writes waiting for queued GPU reads {waits:,} in {wait_us / 1e6:.3f} s")
prefix = "stat: queued read waits before "
for name, count in sorted(notes.items()):
    if name.startswith(prefix):
        print(f"Queued read waits before {name[len(prefix):]} {count:,}")
print(f"Memory pool wait preemptions {notes.get('stat: pool wait preemptions', 0):,}")
# These timers overlap across threads. Keep them separate from frame times.
for label, micros in [
    ("GPU replay", notes.get("stat: replay thread us")),
    ("Replay lock wait", notes.get("stat: replay thread us waiting for the lock")),
    ("Memory pool wait", notes.get("stat: replay finished us for nvnMemoryPoolFinalize")),
    ("Texture finalization wait", notes.get("stat: replay finished us for nvnTextureFinalize")),
    ("Texture checks", check_time),
    ("Worker lock waits combined", lock.get("wait_us")),
]:
    if micros is not None:
        print(f"{label} {micros / 1_000_000:.3f} s over the measured window")
if "stat: replay thread ns waiting for inputs" in notes:
    seconds = notes["stat: replay thread ns waiting for inputs"] / 1e9
    print(f"Replay input wait {seconds:.3f} s over the measured window")
for kind in ("mapped read", "sync"):
    for target in ("marker", "submission"):
        key = f"stat: {kind} {target}"
        checks = notes.get(f"{key} checks")
        ns = notes.get(f"{key} ns")
        if checks and ns is not None:
            print(f"GPU pre-wait for {kind} {target} {checks:,} checks, "
                  f"{ns / intervals / 1e6:.3f} ms/frame")
submissions = notes.get("stat: submissions")
if submissions:
    print(f"GPU submissions {submissions:,}")
    print(f"GPU submissions per frame {submissions / intervals:.2f}")
    early = notes.get("stat: early CPU dependency submissions")
    if early is not None:
        print(f"Early GPU submissions for CPU dependencies {early:,} "
              f"({early / submissions:.1%} of submissions)")
    for label, counter in [
        ("GPU submissions at item limit", "stat: submissions at item limit"),
        ("Adaptive GPU submissions with 128-item limit",
         "stat: adaptive submissions at expanded limit"),
        ("Adaptive GPU submissions with 16-item dependency minimum",
         "stat: adaptive submissions at lower dependency minimum"),
    ]:
        if counter in notes:
            count = notes[counter]
            print(f"{label} {count:,} ({count / submissions:.1%} of submissions)")
    submit_ns = notes.get("stat: submit thread ns in vkQueueSubmit")
    if submit_ns is not None:
        print(f"Submission thread {submit_ns / 1e9:.3f} s at "
              f"{submit_ns / submissions / 1e3:.2f} µs/submit")
    spans = notes.get("stat: shared spans held at submissions")
    if spans is not None:
        print(f"Shared memory ranges {spans / submissions:.1f} per submission")
slot_ns = notes.get("stat: flush ns waiting for the other slot")
if slot_ns is not None:
    print(f"Submission slot reuse {slot_ns / 1e9:.3f} s over the measured window")
    handoff = notes.get("stat: slot reuse ns submitter")
    fence = notes.get("stat: slot reuse ns fence")
    if handoff is not None and fence is not None:
        other = slot_ns - handoff - fence
        print(f"Slot reuse breakdown {handoff / 1e9:.3f} s submitter, "
              f"{fence / 1e9:.3f} s fence, {other / 1e9:.3f} s other")
loading = notes.get("before profile: stat: images retained by later texture pool users")
if loading is not None:
    waits = notes.get("before profile: stat: texture pool waits for retired views", 0)
    print(f"Loading images retained by later texture pool users {loading:,}, waits {waits:,}")
retained = notes.get("stat: images retained by later texture pool users", 0)
retirement_waits = notes.get("stat: texture pool waits for retired views", 0)
print(f"Images retained by later texture pool users {retained:,}, waits {retirement_waits:,}")
if "stat: texture pool rewrite wait ns" in notes or "stat: texture pool rotations" in notes:
    rotations = notes.get("stat: texture pool rotations", 0)
    synchronized = notes.get("stat: texture pool descriptors synchronized", 0)
    print(f"Texture pool rotations {rotations:,}, descriptors synchronized {synchronized:,}")
    rewrite_ns = notes.get("stat: texture pool rewrite wait ns", 0)
    active = notes.get("stat: texture pool flushes for rewritten entries", 0)
    spare = notes.get("stat: texture pool waits for older spare", 0)
    print(f"Texture pool rewrite waits {rewrite_ns / 1e9:.3f} s "
          f"({active:,} active, {spare:,} older spare)")
copies = notes.get("stat: padded GPU uniform copies", 0)
if copies:
    print(f"Padded GPU uniform copies {copies:,}")
reads = notes.get("stat: replay deferred mapped uniform reads")
if reads is not None:
    print(f"Deferred uniform reads {reads}")
if os.environ.get("ECHORA_CHECK_PAGE_TABLE") == "1":
    checked = notes.get("stat: page tables checked", 0)
    built = notes.get("stat: page table builds", 0)
    print(f"GPU page tables checked {checked:,} of {built:,}")
    if not built or checked != built:
        sys.exit("Incomplete GPU page table diagnostics")
skips = sum(count for note, count in notes.items() if "skipped:" in note)
stale = nvn["stale_command_submissions"]
timeouts = sum(nvn["sync_timeouts"].values())
print(f"Skipped GPU operations {skips}, stale submissions {stale}, sync timeouts {timeouts}")
if skips or stale or timeouts or nvn["presented_frames"] != int(sys.argv[3]):
    sys.exit(f"{sys.argv[2].capitalize()} replay failed validation")
if sys.argv[2] == "leave-room":
    source = Path(sys.argv[4])
    save = Path(sys.argv[1]).parent / "save"
    for progress in save.rglob("progress.sav"):
        old = source / progress.relative_to(save)
        if progress.stat().st_size and (not old.exists() or old.read_bytes() != progress.read_bytes()):
            print(f"Updated progress in {progress.parent.name}. Verify the scene before reusing {save}")
            break
    else:
        sys.exit("No changed progress save after leaving the room")
PY
fi

#!/bin/sh
# Run from the checkout root. Each trial owns its save and report.
set -eu
umask 077
ulimit -c 0
room=false
if [ "${1:-}" = --room ]; then
    if [ "$#" -ne 3 ]; then
        echo "usage: $0 --room GAME CHECKPOINT_DIRECTORY" >&2
        exit 2
    fi
    room=true
    set -- "$2" 4000 5600 "$3"
    keys=$(python3 - <<'PY'
buttons = ["A", "PLUS", "A", "PLUS", "A", "B", "A"]
keys = ["NONE"] * 450
keys[::15] = buttons + ["A"] * (30 - len(buttons))
keys += ["STICK_L_DOWN"] * 45 + ["STICK_L_UP"] * 25 + ["STICK_L_RIGHT"] * 45
print(",".join(keys + ["NONE"] * 235))
PY
)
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
if ! timeout -k 30s 30m target/release/echora run "$1" --budget 18446744073709551615 > "$trial/run.log" 2>&1; then
    tail -20 "$trial/run.log" >&2
    exit 1
fi
report=$(sed -n 's/^report: //p' "$trial/run.log" | head -1)
cp -- "$report" "$trial/report.json"
target/debug/examples/frame_times "$trial/report.json" "$2" "$3" > "$trial/pacing.txt"
cat "$trial/pacing.txt"
if [ "$room" = true ]; then
    python3 - "$trial/report.json" <<'PY'
import json
import sys

with open(sys.argv[1]) as report:
    data = json.load(report)
nvn = data["nvn"]
notes = nvn["gpu_notes"]
lock = data.get("thread_model", {}).get("scheduler", {}).get("parallel_lock", {})
# These timers overlap across threads. Keep them separate from frame times.
for label, micros in [
    ("GPU replay", notes.get("stat: replay thread us")),
    ("Memory pool wait", notes.get("stat: replay finished us for nvnMemoryPoolFinalize")),
    ("Texture checks", notes.get("stat: texture check microseconds")),
    ("Worker lock waits combined", lock.get("wait_us")),
]:
    if micros is not None:
        print(f"{label} {micros / 1_000_000:.3f} s over the measured window")
skips = sum(count for note, count in notes.items() if "skipped:" in note)
stale = nvn["stale_command_submissions"]
timeouts = sum(nvn["sync_timeouts"].values())
print(f"Skipped GPU operations {skips}, stale submissions {stale}, sync timeouts {timeouts}")
if skips or stale or timeouts or nvn["presented_frames"] != 5600:
    sys.exit("Room replay failed validation")
PY
fi

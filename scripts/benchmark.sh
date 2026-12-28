#!/bin/sh
# Run from the checkout root. Each trial owns its save and report.
set -eu
umask 077
ulimit -c 0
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

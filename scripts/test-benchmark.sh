#!/bin/sh
# Exercise the benchmark with synthetic timestamps and a disposable save.
set -eu
root=$PWD
temp=$(mktemp -d)
trap 'rm -rf "$temp"' EXIT
cd "$temp"
mkdir -p target/release target/debug/examples "start save"
ln -s "$root/target/debug/examples/frame_times" target/debug/examples/frame_times
printf 'original\n' > "start save/progress"
cat > target/release/echora <<'RUN'
#!/bin/sh
set -eu
if [ "$ECHORA_PROFILE_FROM" = 4000 ]; then
    test "$ECHORA_STOP_PRESENT" = 5600
    test "$ECHORA_AUTO_PRESS" = 8
    grep -qx original "$ECHORA_SAVE_DIR/progress"
    echo 'report: synthetic report.json'
    python3 - "$2" <<'PY'
import json, os, sys

keys = os.environ["ECHORA_AUTO_KEYS"].split(",")
assert len(keys) == 800 and keys[449] == keys[565] == "NONE"
assert keys[450:565] == ["STICK_L_DOWN"]*45 + ["STICK_L_UP"]*25 + ["STICK_L_RIGHT"]*45
case = sys.argv[1]
nvn = dict(presented_frames=5600, present_timestamps_us=list(range(5600)),
           gpu_notes={"draw skipped: mip": 21} if case == "skip" else {"draw": 50},
           stale_command_submissions=int(case == "stale"),
           sync_timeouts={"0x1": 1} if case == "timeout" else {})
with open("synthetic report.json", "w") as f:
    data = {"nvn": nvn}
    if case == "clean":
        nvn["gpu_notes"].update({
            "stat: replay thread us": 34_500_000,
            "stat: replay finished us for nvnMemoryPoolFinalize": 0,
            "stat: texture check microseconds": 1_123_456,
        })
        data["thread_model"] = {"scheduler": {"parallel_lock": {"wait_us": 20_000_000}}}
    json.dump(data, f)
PY
    exit 0
fi
test "$ECHORA_PROFILE_FROM" = 1
test "$ECHORA_STOP_PRESENT" = 3
test "$ECHORA_PRESENT_INTERVALS" = 1
test "$ECHORA_GPU" = 1
test "$ECHORA_SAVE_DIR" != "$PWD/start save"
if [ "$2" = resume ]; then
    grep -qx original "$ECHORA_SAVE_DIR/progress"
else
    test ! -e "$ECHORA_SAVE_DIR/progress"
fi
echo updated > "$ECHORA_SAVE_DIR/progress"
echo 'report: synthetic report.json'
echo '{"nvn":{"presented_frames":3,"present_timestamps_us":[0,16667,33333]}}' > "synthetic report.json"
RUN
chmod +x target/release/echora
benchmark="$root/scripts/benchmark.sh"
"$benchmark" resume 1 3 "start save"
"$benchmark" fresh 1 3
grep -qx original "start save/progress"
test "$(find work -name pacing.txt -size +0c | wc -l)" -eq 2
test "$(find work -name progress | wc -l)" -eq 2
"$benchmark" --room clean "start save" > output
grep -Fxq 'GPU replay 34.500 s over the measured window' output
grep -Fxq 'Memory pool wait 0.000 s over the measured window' output
grep -Fxq 'Texture checks 1.123 s over the measured window' output
grep -Fxq 'Worker lock waits combined 20.000 s over the measured window' output
for case in skip stale timeout; do
    if "$benchmark" --room "$case" "start save" > output 2>&1; then exit 1; fi
    grep -q 'Room replay failed validation' output
done
ln -s "$PWD/start save/progress" "start save/link"
if "$benchmark" resume 1 3 "start save"; then exit 1; fi
if "$benchmark" fresh 3 1; then exit 1; fi

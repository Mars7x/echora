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
ln -s "$PWD/start save/progress" "start save/link"
if "$benchmark" resume 1 3 "start save"; then exit 1; fi
if "$benchmark" fresh 3 1; then exit 1; fi

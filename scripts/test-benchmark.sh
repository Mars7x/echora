#!/bin/sh
# Exercise the benchmark with synthetic timestamps and a disposable save.
set -eu
unset ECHORA_CHECK_PAGE_TABLE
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
if [ "$ECHORA_PROFILE_FROM" != 1 ]; then
    test "$ECHORA_AUTO_PRESS" = 8
    grep -qx original "$ECHORA_SAVE_DIR/progress"
    case "$2" in
        lost)
            echo 'radv: GPUVM fault detected at address 0x2000.'
            printf '%s\n' '# submitted 3 completed 1' 'resident 0x1000 4096' \
                'retired-import 0x2000 4096 2' 'packed 0x1ff0 48' > "$ECHORA_GPU_FAULT_MAP"
            echo 'report: stop report.json'
            echo '{"stop":{"kind":"InvalidState"},"nvn":{"presented_frames":3893}}' > "stop report.json"
            exit 7 ;;
        missing)
            echo 'radv: GPUVM fault detected at address 0x3000.'
            printf '%s\n' 'ring 0x2000 4096' 'table invalid bytes' > "$ECHORA_GPU_FAULT_MAP"
            echo 'report: missing report.json'
            exit 9 ;;
    esac
    echo 'report: synthetic report.json'
    python3 - "$2" <<'PY'
import json, os, sys

keys = os.environ["ECHORA_AUTO_KEYS"].split(",")
start = int(os.environ["ECHORA_PROFILE_FROM"])
stop = int(os.environ["ECHORA_STOP_PRESENT"])
assert (start, stop) in [(4000, 5600), (6300, 7100), (3800, 4600), (3800, 3900), (3900, 4600)]
assert keys[449] == "NONE"
assert not {"ECHORA_AUTO_START", "ECHORA_AUTO_END", "ECHORA_AUTO_HOLD"} & os.environ.keys()
if start == 4000:
    assert keys[450:565] == ["STICK_L_DOWN"]*45 + ["STICK_L_UP"]*25 + ["STICK_L_RIGHT"]*45
    assert keys[565:] == ["NONE"] * 235
elif start == 6300:
    assert keys[450:516] == ["STICK_L_DOWN"] * 65 + ["A"]
    assert keys[550] == "PLUS" and keys[556:826:6] == ["A"] * 45
    assert keys[826:856] == ["STICK_L_UP"] * 30
    assert keys[856:] == ["NONE"] * 250
    if sys.argv[1] == "clean":
        with open(os.path.join(os.environ["ECHORA_SAVE_DIR"], "progress.sav"), "w") as f:
            f.write("saved")
else:
    assert keys[475:505] == ["STICK_L_UP"] * 30
    assert keys[505:] == ["NONE"] * 295
case = sys.argv[1]
nvn = dict(presented_frames=stop, present_timestamps_us=list(range(stop)),
           gpu_notes={"draw skipped: mip": 21} if case == "skip" else {"draw": 50},
           stale_command_submissions=int(case == "stale"),
           sync_timeouts={"0x1": 1} if case == "timeout" else {})
if case in ("covered", "partial", "unchecked"):
    nvn["gpu_notes"]["stat: page table builds"] = 1_026
    if case != "unchecked":
        nvn["gpu_notes"]["stat: page tables checked"] = 1_026 - int(case == "partial")
with open("synthetic report.json", "w") as f:
    data = {"nvn": nvn}
    if case == "clean":
        nvn["texture_address_resolutions"] = 1_024
        nvn["texture_address_retained_hits"] = 3_072
        nvn["gpu_notes"].update({
            "stat: programs from binary": 1_001,
            "stat: programs from binary us": 125_000,
            "stat: programs from SPIR-V": 0,
            "stat: programs from SPIR-V us": 0,
            "stat: draws": 1_000,
            "stat: texture binding memo hits": 1_800_000,
            "stat: texture binding memo misses": 200_000,
            "stat: draw microseconds": 12_345,
            "stat: draw ns binding textures": 1_600_000_000,
            "stat: renderer ns commands": 800_000_000,
            "stat: replay uniform checks": 2_000_000,
            "stat: replay uniform program ns": 1_200_000_000,
            "stat: replay uniform dependencies ns": 400_000_000,
            "stat: replay deferred mapped uniform reads": 1817,
            "stat: replay thread us": 34_500_000,
            "stat: replay thread pieces": 279_328,
            "before profile: stat: nvn held us by old": 9_000_000,
            "stat: nvn held us by nvnTextureInitialize": 400_000,
            "stat: nvn held us by nvnTextureFinalize": 123,
            "stat: nvn held us by nvnSyncWait": 800_000,
            "stat: nvn held us by nvnMemoryPoolInvalidateMappedRange": 1_600_000,
            "stat: CPU reads waiting for shared transfers": 12,
            "stat: shared buffer clears": 800,
            "stat: shared uniform updates": 1_234,
            "stat: shared buffer bytes cleared": 3200,
            "stat: replay deferred buffer clears": 1_100,
            "stat: replay deferred uniform updates": 1_203,
            "stat: CPU writes waiting for queued reads": 1_024,
            "stat: CPU writes waiting for queued reads us": 1_752_148,
            "stat: queued read waits before uniform update": 1_000,
            "stat: queued read waits before counter report": 24,
            "stat: texture lookups covered by one virtual mapping": 123_456,
            "stat: ring upload bytes": 5_000_000_000,
            "stat: uniform upload bytes reused": 6_123_456_789,
            "stat: shared span index lookups": 8_300_000,
            "stat: draw input write lookups reused": 6_400_000,
            "stat: submissions": 2_000,
            "stat: early CPU dependency submissions": 615,
            "stat: submissions at item limit": 1_180,
            "stat: adaptive submissions at expanded limit": 1_600,
            "stat: adaptive submissions at lower dependency minimum": 300,
            "stat: submit thread ns in vkQueueSubmit": 629_520_000,
            "before profile: stat: images retained by later texture pool users": 345,
            "before profile: stat: texture pool waits for retired views": 3,
            "stat: images retained by later texture pool users": 1_200,
            "stat: texture pool waits for retired views": 8,
            "stat: shared spans held at submissions": 195_600,
            "stat: replay thread us waiting for the lock": 911_000,
            "stat: replay thread ns waiting for inputs": 1_875_000_000,
            "stat: mapped read marker checks": 2_050,
            "stat: mapped read marker ns": 6_000_000_000,
            "stat: mapped read submission checks": 1_500,
            "stat: mapped read submission ns": 2_000_000_000,
            "stat: sync marker checks": 2,
            "stat: sync marker ns": 0,
            "stat: sync submission checks": 5,
            "stat: sync submission ns": 1_600_000,
            "stat: flush ns waiting for the other slot": 1_803_452_056,
            "stat: slot reuse ns submitter": 0,
            "stat: slot reuse ns fence": 1_690_000_000,
            "stat: replay finished us for nvnMemoryPoolFinalize": 0,
            "stat: replay finished us for nvnTextureFinalize": 526022,
            "stat: pool wait preemptions": 12000,
            "stat: texture pool rewrite wait ns": 236_750_000,
            "stat: texture pool waits for older spare": 123,
            "stat: texture pool flushes for rewritten entries": 7,
            "stat: texture checks": 400_000,
            "stat: texture check microseconds": 1_123_456,
        })
        data["thread_model"] = {"main_thread_id": 42 if start == 4000 else 7, "scheduler": {
            "locked_renderer": {"calls": 1_200, "held_us": 80_000},
            "worker_notifications": 3_000,
            "worker_notifications_avoided": 7_000,
            "boundary_held_us": {"svc 0x10": 1, "svc 0x2d": 800_000,
                                 "host boundary": 240_000, "svc 0x21": 320_000},
            "parallel_lock": {"wait_us": 20_000_000, "held_us": 1_360_001, "boundaries": 500_000},
            "thread_time_us": {"7": {"guest": 1_200_000, "lock_wait": 160_000},
                               "42": {"guest": 2_500_000, "lock_wait": 400_000}},
            "thread_window_instructions": {"7": 6_000_000_000, "42": 4_000_000_000},
        }}
    if case == "rotated":
        nvn["gpu_notes"]["stat: submissions"] = 1_600
        nvn["gpu_notes"]["stat: texture pool rotations"] = 12
        nvn["gpu_notes"]["stat: texture pool descriptors synchronized"] = 1_045
    if case == "idle":
        nvn["gpu_notes"].update({"stat: submissions": 0,
                                 "stat: submit thread ns in vkQueueSubmit": 0,
                                 "stat: shared spans held at submissions": 0,
                                 "stat: texture binding memo hits": 0,
                                 "stat: texture binding memo misses": 0,
                                 "stat: draws": 0, "stat: draw microseconds": 0,
                                 "stat: texture checks": 0, "stat: texture check microseconds": 0})
        data["thread_model"] = {"scheduler": {
            "thread_time_us": {"42": {"guest": 0}},
            "thread_window_instructions": {"42": 10},
        }}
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
grep -Fxq 'Programs from binary 1,001 in 0.125 s' output
grep -Fxq 'Programs from SPIR-V 0 in 0.000 s' output
grep -Fxq 'Replay pieces 279,328' output
grep -Fxq 'CPU writes waiting for queued GPU reads 1,024 in 1.752 s' output
grep -Fxq 'CPU reads waiting for shared transfers 12' output
grep -Fxq 'Shared uniform updates 1,234' output
grep -Fxq 'Shared buffer clears 800, bytes 3,200' output
grep -Fxq 'Deferred buffer clears 1,100' output
grep -Fxq 'Deferred uniform updates 1,203' output
grep -Fxq 'Queued read waits before uniform update 1,000' output
grep -Fxq 'Queued read waits before counter report 24' output
grep -Fxq 'Targeted worker notifications 3,000, avoided 7,000 (70.0% of requests)' output
grep -Fxq 'GPU submissions 2,000' output
grep -Fxq 'GPU submissions per frame 1.25' output
grep -Fxq 'GPU submissions at item limit 1,180 (59.0% of submissions)' output
grep -Fxq 'Adaptive GPU submissions with 16-item dependency minimum 300 (15.0% of submissions)' output
grep -Fxq 'Adaptive GPU submissions with 128-item limit 1,600 (80.0% of submissions)' output
grep -Fxq 'Early GPU submissions for CPU dependencies 615 (30.8% of submissions)' output
grep -Fxq 'Submission thread 0.630 s at 314.76 µs/submit' output
grep -Fxq 'Loading images retained by later texture pool users 345, waits 3' output
grep -Fxq 'Images retained by later texture pool users 1,200, waits 8' output
grep -Fxq 'Shared memory ranges 97.8 per submission' output
test "$(grep '^NVN lock held during' output)" = "NVN lock held during nvnMemoryPoolInvalidateMappedRange 1.000 ms/frame
NVN lock held during nvnSyncWait 0.500 ms/frame
NVN lock held during nvnTextureInitialize 0.250 ms/frame"
grep -Fxq 'Replay lock wait 0.911 s over the measured window' output
grep -Fxq 'Replay input wait 1.875 s over the measured window' output
grep -Fxq 'GPU pre-wait for mapped read marker 2,050 checks, 3.750 ms/frame' output
grep -Fxq 'GPU pre-wait for mapped read submission 1,500 checks, 1.250 ms/frame' output
grep -Fxq 'GPU pre-wait for sync marker 2 checks, 0.000 ms/frame' output
grep -Fxq 'GPU pre-wait for sync submission 5 checks, 0.001 ms/frame' output
grep -Fxq 'GPU replay 34.500 s over the measured window' output
grep -Fxq 'GPU replay 21.562 ms/frame (60 Hz budget 16.667 ms)' output
grep -Fxq 'Texture bindings per frame 1,125.00 hits, 125.00 misses (90.0% hit rate)' output
test "$(grep -c 'thread 42 execution' output)" = 1
if grep -q '^Main guest thread' output; then exit 1; fi
grep -Fxq 'Draw phase binding textures 1.000 ms/frame' output
grep -Fxq 'Replay uniform program 2,000,000 checks at 600.0 ns/check, 0.750 ms/frame' output
grep -Fxq 'Replay uniform dependencies 2,000,000 checks at 200.0 ns/check, 0.250 ms/frame' output
grep -Fxq 'Renderer phase commands 0.500 ms/frame' output
grep -Fxq 'Submission slot reuse 1.803 s over the measured window' output
grep -Fxq 'Slot reuse breakdown 0.000 s submitter, 1.690 s fence, 0.113 s other' output
grep -Fxq 'Texture lookups covered by one virtual mapping 123,456' output
grep -Fxq 'Ring bytes uploaded 5,000,000,000, uniform bytes reused 6,123,456,789' output
grep -Fxq 'Shared span searches 8,300,000, draw input write checks reused 6,400,000' output
grep -Fxq 'Memory pool wait preemptions 12,000' output
grep -Fxq 'Memory pool wait 0.000 s over the measured window' output
grep -Fxq 'Texture finalization wait 0.526 s over the measured window' output
grep -Fxq 'Texture addresses resolved 1,024, repeat resolutions avoided 3,072' output
grep -Fxq 'Texture pool rewrite waits 0.237 s (7 active, 123 older spare)' output
grep -Fxq 'Texture checks 400,000 at 2.809 µs/check' output
grep -Fxq 'Texture checks 1.123 s over the measured window' output
grep -Fxq 'Worker lock waits combined 20.000 s over the measured window' output
grep -Fxq 'Machine lock during 1,200 renderer calls 0.050 ms/frame' output
grep -Fxq 'Machine lock over 500,000 boundaries 0.850 ms/frame held, 12.500 ms/frame combined waits' output
ECHORA_AUTO_START=100 ECHORA_AUTO_END=200 ECHORA_AUTO_HOLD=1 \
    "$benchmark" --forest clean "start save" > output
grep -Fxq 'Deferred uniform reads 1817' output
grep -Fxq 'GPU replay 43.125 ms/frame (60 Hz budget 16.667 ms)' output
grep -Fxq 'Machine lock during 1,200 renderer calls 0.100 ms/frame' output
grep -Fxq 'Guest thread 42 execution 3.125 ms/frame' output
grep -Fxq 'Texture bindings per frame 2,250.00 hits, 250.00 misses (90.0% hit rate)' output
grep -Fxq 'Guest thread 42 machine lock wait 0.500 ms/frame' output
grep -Fxq 'Main guest thread 7 execution 1.500 ms/frame' output
grep -Fxq 'Main guest thread 7 machine lock wait 0.200 ms/frame' output
grep -Fxq 'Main guest thread 7 ran 6,000,000,000 instructions in 1.200 s (5000.00 instructions/µs)' output
test "$(grep '^Machine lock held during' output)" = "Machine lock held during svc 0x2d 1.000 ms/frame
Machine lock held during svc 0x21 0.400 ms/frame
Machine lock held during host boundary 0.300 ms/frame"
grep -Fxq 'Draw calls 0.015 ms/frame' output
grep -Fxq 'GPU submissions per frame 2.50' output
grep -Fxq 'Guest thread 42 ran 4,000,000,000 instructions in 2.500 s (1600.00 instructions/µs)' output
grep -Fxq 'Draw calls 1,000 at 12.345 µs/draw' output
grep -q '^3800–4600 ' output
grep -q '^3800–3900 ' output
grep -q '^3900–4600 ' output
"$benchmark" --forest-approach clean "start save" > output
grep -q '^3800–3900 ' output
grep -Fxq 'GPU replay 345.000 ms/frame (60 Hz budget 16.667 ms)' output
if grep -Eq '^3800–4600 |^3900–4600 ' output; then exit 1; fi
"$benchmark" --forest-steady clean "start save" > output
grep -q '^3900–4600 ' output
grep -Fxq 'GPU replay 49.286 ms/frame (60 Hz budget 16.667 ms)' output
if grep -Eq '^3800–4600 |^3800–3900 ' output; then exit 1; fi
"$benchmark" --room rotated "start save" > output
grep -Fxq "GPU submissions per frame 1.00" output
if grep -Eq "^Targeted worker notifications|^Early GPU submissions|^GPU submissions at item limit|^Adaptive GPU submissions" output; then exit 1; fi
grep -Fxq 'Texture pool rotations 12, descriptors synchronized 1,045' output
grep -Fxq 'Texture pool rewrite waits 0.000 s (0 active, 0 older spare)' output
"$benchmark" --room idle "start save" > output
if grep -q '^Texture bindings per frame' output; then exit 1; fi
if grep -Eq 'Targeted worker notifications|GPU submissions per frame|Early GPU submissions|ms/frame|instructions/µs|µs/draw|µs/check|µs/submit|per submission|^3800–3900 ' output; then exit 1; fi
"$benchmark" --leave-room clean "start save" > output
grep -q 'Updated progress' output
if "$benchmark" --leave-room unchanged "start save" > output 2>&1; then exit 1; fi
grep -q 'No changed progress save' output
ECHORA_CHECK_PAGE_TABLE=1 "$benchmark" --forest covered "start save" > output
grep -Fxq 'GPU page tables checked 1,026 of 1,026' output
for case in partial unchecked idle; do
    if ECHORA_CHECK_PAGE_TABLE=1 "$benchmark" --room "$case" "start save" > output 2>&1; then exit 1; fi
    grep -Fxq 'Incomplete GPU page table diagnostics' output
done
for case in skip stale timeout; do
    if "$benchmark" --room "$case" "start save" > output 2>&1; then exit 1; fi
    grep -q 'Room replay failed validation' output
    if "$benchmark" --forest "$case" "start save" > output 2>&1; then exit 1; fi
    grep -q 'Forest replay failed validation' output
done
for failure in lost missing; do
    status=0
    ECHORA_CHECK_PAGE_TABLE=1 "$benchmark" --forest "$failure" "start save" > output 2>&1 || status=$?
    trial=$(sed -n 's/^Trial directory: //p' output)
    test -f "$trial/run.log"
    test ! -e "$trial/report.json"
    test ! -e "$trial/pacing.txt"
    if [ "$failure" = lost ]; then
        test "$status" -eq 7
        grep -qx 'GPU fault 1 matches retired-import at offset 0x0' output
        grep -qx 'GPU fault 1 matches packed at offset 0x10' output
        test "$(grep -c '^GPU fault' output)" -eq 2
        cmp "stop report.json" "$trial/failed-report.json"
    else
        test "$status" -eq 9
        grep -qx 'GPU fault 1 outside recorded buffer ranges' output
        test ! -e "$trial/failed-report.json"
    fi
done
ln -s "$PWD/start save/progress" "start save/link"
if "$benchmark" resume 1 3 "start save"; then exit 1; fi
if "$benchmark" fresh 3 1; then exit 1; fi

cat > frames.log <<'LOG'
unrelated runner output
frame-work 9 10 4 90 1 1 1 1 1 1 1
frame-work 10 100 4 100 0 0 0 0 0 0 0
frame-work 11 1100 4 1000100 200 30 400 10 50 1 10
frame-work 12 2100 4 2000100 400 60 800 20 50 1 20
frame-work 13 3100 4 3000100 600 90 1200 30 350 3 30
frame-work 14 4100 4 4000100 800 120 1600 40 400 4 40
LOG
python3 "$root/scripts/frame-work.py" frames.log 10 14 > output
awk '{$1=$1; print}' output | grep -qxF 'All 4 1.00 1.00 0.20 0.03 0.40 0.01 0.10 1.00 10.00'
grep -Eq '^Highest pool .* 0\.30 +2\.00 +10\.00$' output
for window in '9 14' '10 15'; do
    if python3 "$root/scripts/frame-work.py" frames.log $window 2>/dev/null; then exit 1; fi
done

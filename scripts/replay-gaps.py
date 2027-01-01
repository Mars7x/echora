"""Measure foreground activity between replay pieces in an ECHORA_TIMELINE."""

import argparse
from collections import Counter


def analyze(lines, foreground, minimum):
    events = []
    presents = []
    for line in lines:
        thread, name, start, end = line.split()
        start, end = int(start), int(end)
        if not 0 <= start <= end:
            raise ValueError("invalid timeline range")
        if name.startswith("present_"):
            presents.append((int(name[8:]), end))
            continue
        if start == end:
            continue
        if name in ("replay", "replay-lock-wait"):
            kind = "busy"
        elif int(thread) not in foreground:
            continue
        elif name in ("guest", "guest-with-recorder", "gpu-wait-before-call"):
            kind = name
        elif name.startswith("nvn") or name == "replay-observer":
            kind = "api"
        else:
            continue
        events.extend([(start, kind, 1), (end, kind, -1)])

    if not presents or any(j != i + 1 or b < a for (i, a), (j, b) in zip(presents, presents[1:])):
        raise ValueError("expected consecutive present markers")
    stop = presents[-1][1]
    active = Counter()
    totals = Counter()
    gap = Counter()
    previous = 0
    seen_replay = False
    # Guest runs on a worker do not overlap one another. Count simultaneous
    # runs across workers, but charge elapsed time only once per category.
    for at, kind, delta in sorted(events):
        if at > stop:
            break
        elapsed = at - previous
        if active["busy"]:
            totals["busy"] += elapsed
        elif seen_replay:
            gap["interior"] += elapsed
            if active["gpu-wait-before-call"]:
                gap["prewait"] += elapsed
            elif active["api"]:
                gap["other NVN"] += elapsed
            elif active["guest"] == 1:
                gap["solo"] += elapsed
                if active["guest-with-recorder"]:
                    gap["solo with recorder"] += elapsed
            elif active["guest"] > 1:
                gap["parallel"] += elapsed
            else:
                gap["no foreground run"] += elapsed
        if kind == "busy" and delta > 0:
            # A gap touching a trace boundary may be only partially visible.
            if gap["interior"] >= minimum and at < stop:
                totals.update(gap)
            gap.clear()
            seen_replay = True
        active[kind] += delta
        previous = at
    if not seen_replay:
        raise ValueError("no replay work recorded")
    if active["busy"]:
        totals["busy"] += stop - previous
    totals["all gaps"] = stop - totals["busy"]
    return len(presents), totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=argparse.FileType("r"))
    parser.add_argument("foreground", nargs="+", type=int, help="foreground guest thread IDs")
    parser.add_argument("--min-us", type=int, default=1000, help="minimum interior gap in µs")
    args = parser.parse_args()
    if args.min_us < 1:
        parser.error("--min-us must be positive")
    try:
        count, totals = analyze(args.trace, set(args.foreground), args.min_us)
    except ValueError as exc:
        parser.error(str(exc))
    print(f"{count} presents, mean ms/frame, interior gaps >= {args.min_us} µs")
    for key in ("all gaps", "interior", "prewait", "other NVN", "solo", "parallel",
                "no foreground run", "solo with recorder"):
        print(f"{key:22} {totals[key] / count / 1000:8.4f}")


if __name__ == "__main__":
    main()

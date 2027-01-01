"""Summarize ECHORA_FRAME_THREAD snapshots between two present boundaries."""

import argparse
from statistics import mean


def intervals(log, start, stop):
    previous = None
    expected = start
    for line in log:
        if not line.startswith("frame-work "):
            continue
        row = tuple(map(int, line.split()[1:]))
        if len(row) != 11:
            raise ValueError("expected 11 counters per frame-work row")
        if row[0] < start:
            continue
        if row[0] != expected:
            raise ValueError(f"expected present {expected}, got {row[0]}")
        if previous is not None:
            if row[2] != previous[2]:
                raise ValueError("guest thread changed within the window")
            delta = tuple(x - y for x, y in zip(row, previous))
            if min(delta) < 0:
                raise ValueError(f"counter reset at {expected}, start at or after the reset")
            yield delta[1:2] + delta[3:]
        if expected == stop:
            return
        previous = row
        expected += 1
    raise ValueError(f"missing present {expected}")


def summarize(label, rows):
    wall, steps, guest, lock, replay, wait, pool, preempt, draws = map(mean, zip(*rows))
    print(f"{label:12} {len(rows):6} {wall/1000:7.2f} {steps/1e6:8.2f} "
          f"{guest/1000:7.2f} {lock/1000:7.2f} {replay/1000:7.2f} {wait/1000:7.2f} "
          f"{pool/1000:7.2f} {preempt:8.2f} {draws:8.2f}")


def budget_groups(rows):
    """Classify late intervals by counters credited between their presents."""
    budget_us = 16_667  # Match frame_times at microsecond resolution.
    late = {"Both": [], "Replay only": [], "Guest only": [], "Neither": []}
    for row in rows:
        wall, _, guest, _, replay, *_ = row
        if wall > budget_us:
            if guest > budget_us:
                label = "Both" if replay > budget_us else "Guest only"
            else:
                label = "Replay only" if replay > budget_us else "Neither"
            late[label].append(row)
    return late


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=argparse.FileType("r", errors="replace"))
    parser.add_argument("start", type=int)
    parser.add_argument("stop", type=int)
    parser.add_argument("--budget", action="store_true",
                        help="group missed 60 Hz intervals by guest and replay time")
    args = parser.parse_args()
    if args.stop <= args.start:
        parser.error("stop must be greater than start")
    try:
        rows = list(intervals(args.log, args.start, args.stop))
    except ValueError as error:
        parser.error(str(error))
    print("Mean per interval, times in ms")
    print("Group             N    Wall  M steps   Guest    Lock  Replay   RLock    Pool  Preempt    Draws")
    summarize("All", rows)
    if args.budget:
        groups = budget_groups(rows)
        missed = sum(map(len, groups.values()))
        print(f"Over 16.667 ms wall: {missed}/{len(rows)}. Counters over 16.667 ms:")
        for label, group in groups.items():
            if group:
                summarize(label, group)
            else:
                print(f"{label:12} {0:6}")
    size = len(rows) // 4
    if size:
        rows.sort(key=lambda row: row[6])
        summarize("Lowest pool", rows[:size])
        summarize("Highest pool", rows[-size:])


if __name__ == "__main__":
    main()

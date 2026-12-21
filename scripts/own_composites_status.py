"""Progress of scripts/own_composites.py: a live bar, the rate and an ETA from scripts/own_composites.log,
and how many of the expected block files already exist on disk.

Usage:
    .venv/bin/python scripts/own_composites_status.py            one reading
    .venv/bin/python scripts/own_composites_status.py --watch    a bar that updates itself every 30 s
"""
import sys
import time

from mangrove import paths
from mangrove.dataset import input_blocks

YEARS = (2018, 2025)
GREEN, DIM, BOLD, RESET = "\033[32m", "\033[2m", "\033[1m", "\033[0m"
BAR_LEN = 40
RATE_WINDOW = 10  # blocks, for the rate/ETA: robust to job restarts, unlike the log's own counters


def status():
    blocks = input_blocks()
    total = len(blocks) * len(YEARS)
    paths_done = [paths.composite_path(f"own_{year}", b["block"].id)
                  for year in YEARS for b in blocks
                  if paths.composite_path(f"own_{year}", b["block"].id).exists()]
    done = len(paths_done)
    by_mtime = sorted(paths_done, key=lambda p: p.stat().st_mtime)

    rate = last = None
    if by_mtime:
        last = by_mtime[-1].parent.name + "/" + by_mtime[-1].stem
        window = by_mtime[-RATE_WINDOW:]
        if len(window) > 1:
            span_h = (window[-1].stat().st_mtime - window[0].stat().st_mtime) / 3600
            if span_h > 0:
                rate = (len(window) - 1) / span_h  # blocks/h over the last few completions

    filled = int(BAR_LEN * done / total)
    bar = GREEN + "#" * filled + RESET + DIM + "-" * (BAR_LEN - filled) + RESET
    pct = f"{done / total:.1%}"
    eta = f"{(total - done) / rate:.1f} h" if rate else "midiendo..."
    speed = f"{rate:.1f} bloques/h" if rate else "midiendo..."
    last_line = f"  último: {last}" if last else ""

    print(f"\033[2K\r{BOLD}[{bar}] {done}/{total} ({pct}){RESET}  ETA ~{eta}  |  {speed}{last_line}",
          end="", flush=True)


def main():
    if "--watch" in sys.argv:
        print("Ctrl+C para salir\n")
        try:
            while True:
                status()
                time.sleep(30)
        except KeyboardInterrupt:
            print()
    else:
        status()
        print()


if __name__ == "__main__":
    main()

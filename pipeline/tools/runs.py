"""Table of every run of one or more clips, from work/<id>/runs.jsonl (written by run.py). Standard library only.

    python pipeline/tools/runs.py work/<id> [work/<id2> ...]

Held-out scores (test_*) exist only for runs with --set S4.holdout=N; compare runs with the same holdout.
"""
import json
import sys
from pathlib import Path

COLS = ["finished", "commit", "preset", "set", "S4 min", "views", "psnr", "psnr_cc", "ssim", "lpips"]


def rows(work):
    for line in (Path(work) / "runs.jsonl").read_text().splitlines():
        r = json.loads(line)
        t, s4 = r.get("test") or {}, r["stages"].get("S4", {})
        yield [Path(work).name, r.get("finished", ""), r.get("commit") or "", r.get("preset") or "", " ".join(r["set"]),
               "skip" if s4.get("skipped") else f"{s4['seconds'] / 60:.0f}" if "seconds" in s4 else "",
               *(str(t.get(k, "")) for k in ("views", "psnr", "psnr_cc", "ssim", "lpips"))]


def main():
    table = [["id", *COLS]] + [row for work in sys.argv[1:] for row in rows(work)]
    widths = [max(len(r[i]) for r in table) for i in range(len(table[0]))]
    for r in table:
        print("  ".join(c.ljust(w) for c, w in zip(r, widths)))


if __name__ == "__main__":
    main()

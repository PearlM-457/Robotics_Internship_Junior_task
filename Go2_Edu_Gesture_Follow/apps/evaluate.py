"""Compute metrics and plots for recorded runs.

Example:
    python apps/evaluate.py experiments/2026-12-08_straight_behind
Writes metrics.md, trajectory.png, error.png and commands.png into each run folder.
"""

from __future__ import annotations

import argparse
from glob import glob
from pathlib import Path

from companion.eval.logger import load_run
from companion.eval.metrics import compute_metrics, metrics_markdown, save_plots


def expand(paths: list[Path]) -> list[Path]:
    """Expand wildcards ourselves: Windows PowerShell passes `experiments/*` literally."""
    out: list[Path] = []
    for p in paths:
        out += [Path(m) for m in sorted(glob(str(p)))] if any(c in str(p) for c in "*?[") else [p]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path, help="run folders (with log.csv + meta.json)")
    ap.add_argument("--skip", type=float, default=3.0, help="ignore the first N seconds (start-up)")
    args = ap.parse_args()
    for run in expand(args.runs):
        if not (run / "log.csv").is_file():
            continue
        cols, meta = load_run(run)
        m = compute_metrics(cols, meta, skip_s=args.skip)
        (run / "metrics.md").write_text(metrics_markdown(m), encoding="utf-8")
        save_plots(cols, meta, run)
        print(
            f"{run}: mean error {m['mean_error']:.3f} {m['error_unit']}, "
            f"in position {100 * m['time_in_position']:.0f} %, "
            f"min distance {m['min_distance_m']:.2f} m -> metrics.md + 3 plots"
        )


if __name__ == "__main__":
    main()

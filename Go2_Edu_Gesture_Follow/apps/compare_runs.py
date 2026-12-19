"""One table across recorded runs (from apps/run_sim2d.py / run_sim3d.py --record).

python apps/compare_runs.py experiments/*
python apps/compare_runs.py experiments/* --out docs/results_sim.md
"""

from __future__ import annotations

import argparse
from glob import glob
from pathlib import Path

from companion.eval.logger import load_run
from companion.eval.metrics import compute_metrics


def expand(paths: list[Path]) -> list[Path]:
    """Expand wildcards ourselves: Windows PowerShell passes `experiments/*` literally."""
    out: list[Path] = []
    for p in paths:
        out += [Path(m) for m in sorted(glob(str(p)))] if any(c in str(p) for c in "*?[") else [p]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--skip", type=float, default=3.0, help="ignore the first N seconds")
    ap.add_argument("--out", type=Path, default=None, help="also write the table to this file")
    args = ap.parse_args()
    head = "| Run | Robot | Scenario | Mode | Mean err | 95 % err | In position | Min dist | Seen |"
    rows = [head, "|---|---|---|---|---|---|---|---|---|"]
    for run in sorted(r for r in expand(args.runs) if (r / "log.csv").is_file()):
        cols, meta = load_run(run)
        m = compute_metrics(cols, meta, skip_s=args.skip)
        u = m["error_unit"]
        rows.append(
            f"| {run.name} | {meta.get('robot', 'sim2d')} | {m['scenario']} | {m['mode']} | "
            f"{m['mean_error']:.2f} {u} | {m['p95_error']:.2f} {u} | "
            f"{100 * m['time_in_position']:.0f} % | {m['min_distance_m']:.2f} m | "
            f"{100 * m['seen_fraction']:.0f} % |"
        )
    table = "\n".join(rows) + "\n"
    print(table)
    if args.out:
        args.out.write_text(table, encoding="utf-8")
        print(f"written to {args.out}")


if __name__ == "__main__":
    main()

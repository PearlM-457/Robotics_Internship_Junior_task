"""Train our hand-shape model from the recordings (stage V0, takes seconds, numpy only).

    python apps/train_hand_shapes.py

Reads data/hand_shapes/<label>/*.npz (from apps/record_hand_shapes.py), trains a small
classifier on both the hands and their mirror images (so left and right hands both work),
and tests it on takes it has NOT seen (the last take of each label). Prints how often it
is right, saves the model to models.hand_shapes in configs/default.yaml, and a report to
experiments/<date>_hand_shapes/report.txt.
"""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import numpy as np

from companion.config import load_all
from companion.gestures.hand_shapes import HandShapeClassifier, features

DATA = Path("data/hand_shapes")


def load_takes(labels: list[str]) -> dict[str, list[np.ndarray]]:
    takes = {}
    for lbl in labels:
        files = sorted((DATA / lbl).glob("*.npz"))
        takes[lbl] = [np.load(f)["hands"] for f in files]
    return takes


def to_xy(takes: dict[str, list[np.ndarray]], labels: list[str], mirror: bool):
    xs, ys = [], []
    for i, lbl in enumerate(labels):
        for take in takes[lbl]:
            for h in take:
                xs.append(features(h))
                ys.append(i)
                if mirror:
                    xs.append(features(h, mirror=True))
                    ys.append(i)
    return np.array(xs), np.array(ys, dtype=int)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--labels", nargs="+", default=["none", "forward"])
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    labels = args.labels
    takes = load_takes(labels)
    for lbl in labels:
        n = sum(len(t) for t in takes[lbl])
        print(f"{lbl:>10}: {len(takes[lbl])} takes, {n} samples")
        if n == 0:
            raise SystemExit(f"no recordings for {lbl!r}: python apps/record_hand_shapes.py")

    # test on unseen takes: the last take of each label (if a label has 2+ takes)
    train = {lbl: t[:-1] if len(t) > 1 else t for lbl, t in takes.items()}
    test = {lbl: t[-1:] if len(t) > 1 else [] for lbl, t in takes.items()}
    x, y = to_xy(train, labels, mirror=True)
    model = HandShapeClassifier.train(x, y, labels)

    lines = [f"hand-shape model, {dt.datetime.now():%Y-%m-%d %H:%M}", f"labels: {labels}"]
    xt, yt = to_xy(test, labels, mirror=False)
    if len(yt):
        p = np.array([model.probabilities(h) for lbl in labels for t in test[lbl] for h in t])
        pred = p.argmax(1)
        lines.append(
            f"\ntest on unseen takes: {np.mean(pred == yt) * 100:.1f} % right ({len(yt)} hands)"
        )
        lines.append("confusion (rows = true, columns = predicted):")
        lines.append("            " + "".join(f"{lbl:>10}" for lbl in labels))
        for i, lbl in enumerate(labels):
            row = [int(np.sum((yt == i) & (pred == j))) for j in range(len(labels))]
            lines.append(f"{lbl:>10}  " + "".join(f"{v:>10}" for v in row))
        if "forward" in labels:
            f = labels.index("forward")
            false_fwd = np.mean(p[yt != f, f] >= load_all().default.gestures.shape_min_prob)
            lines.append(f"'none' hands wrongly called forward (above shape_min_prob): "
                         f"{false_fwd * 100:.1f} %")  # fmt: skip
    else:
        lines.append("\n(only one take per label: record more takes to get a fair test)")

    # final model: train on everything
    xa, ya = to_xy(takes, labels, mirror=True)
    final = HandShapeClassifier.train(xa, ya, labels)
    out = Path(load_all().default.models.hand_shapes)
    final.save(out)
    lines.append(f"\nmodel saved -> {out}")
    report = "\n".join(lines)
    print(report)
    folder = Path("experiments") / f"{dt.date.today()}_hand_shapes"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "report.txt").write_text(report + "\n", encoding="utf-8")
    print(f"report -> {folder / 'report.txt'}")


if __name__ == "__main__":
    main()

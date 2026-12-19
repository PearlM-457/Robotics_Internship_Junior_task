"""Metrics for a follow run, from a run log (see eval/logger.py).

Position error = true distance between the robot and the mode's target point.
In track mode (turn only) the error is the angle between the robot's nose and the person.
"""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

IN_POSITION_M = 0.3  # position error below this counts as "in position" [m]
IN_POSITION_RAD = 0.2  # track mode: heading error below this counts as "on target" [rad]


def target_xy(cols: dict[str, list], dx: float, dy: float) -> tuple[np.ndarray, np.ndarray]:
    """True target point (world frame) for every row."""
    px, py, pyaw = (np.asarray(cols[k]) for k in ("person_x", "person_y", "person_yaw"))
    c, s = np.cos(pyaw), np.sin(pyaw)
    return px + c * dx - s * dy, py + s * dx + c * dy


def position_error(cols: dict[str, list], meta: dict[str, Any]) -> np.ndarray:
    """Per-row error: metres from the target point, or radians off the person in track mode."""
    rx, ry, ryaw = (np.asarray(cols[k]) for k in ("robot_x", "robot_y", "robot_yaw"))
    if not meta.get("translate", True):
        bearing = np.arctan2(np.asarray(cols["person_y"]) - ry, np.asarray(cols["person_x"]) - rx)
        return np.abs((bearing - ryaw + math.pi) % (2 * math.pi) - math.pi)
    tx, ty = target_xy(cols, meta["dx"], meta["dy"])
    return np.hypot(tx - rx, ty - ry)


def compute_metrics(
    cols: dict[str, list], meta: dict[str, Any], skip_s: float = 0.0
) -> dict[str, Any]:
    """Summary numbers for one run. Rows before skip_s (start-up) are left out of error stats."""
    t = np.asarray(cols["t"])
    err = position_error(cols, meta)
    use = t >= skip_s
    e = err[use] if use.any() else err
    translate = meta.get("translate", True)
    sent = np.stack([np.asarray(cols[k]) for k in ("sent_vx", "sent_vy", "sent_vyaw")], axis=1)
    dt = np.diff(t)
    jerk = np.abs(np.diff(sent, axis=0)).sum(axis=1) / np.where(dt > 0, dt, np.inf)
    stops = Counter(r for r, b in zip(cols["stop_reason"], cols["blocked"], strict=True) if b and r)
    return {
        "scenario": meta.get("scenario"),
        "mode": meta.get("mode"),
        "duration_s": float(t[-1]) if len(t) else 0.0,
        "error_unit": "m" if translate else "rad",
        "mean_error": float(np.mean(e)),
        "p95_error": float(np.percentile(e, 95)),
        "final_error": float(err[-1]),
        "time_in_position": float(np.mean(e < (IN_POSITION_M if translate else IN_POSITION_RAD))),
        "min_distance_m": float(np.min(cols["distance"])),
        "seen_fraction": float(np.mean(cols["seen"])),
        "smoothness": float(np.mean(jerk)) if len(jerk) else 0.0,
        "stops": dict(stops),
    }


def metrics_markdown(m: dict[str, Any]) -> str:
    """A small markdown table for experiments/<run>/metrics.md."""
    u = m["error_unit"]
    stops = ", ".join(f"{k}: {v}" for k, v in sorted(m["stops"].items())) or "none"
    rows = [
        ("Scenario / mode", f"{m['scenario']} / {m['mode']}"),
        ("Duration", f"{m['duration_s']:.1f} s"),
        (f"Mean error [{u}]", f"{m['mean_error']:.3f}"),
        (f"95 % error [{u}]", f"{m['p95_error']:.3f}"),
        (f"Final error [{u}]", f"{m['final_error']:.3f}"),
        ("Time in position", f"{100 * m['time_in_position']:.0f} %"),
        ("Min distance to person", f"{m['min_distance_m']:.2f} m"),
        ("Target seen by camera", f"{100 * m['seen_fraction']:.0f} %"),
        ("Smoothness (mean command change)", f"{m['smoothness']:.2f} per s (lower = smoother)"),
        ("Safety stops (control cycles)", stops),
    ]
    lines = ["| Metric | Value |", "|---|---|"] + [f"| {a} | {b} |" for a, b in rows]
    return "\n".join(lines) + "\n"


def save_plots(cols: dict[str, list], meta: dict[str, Any], folder: Path) -> list[Path]:
    """trajectory.png, error.png, commands.png into folder."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder = Path(folder)
    t = np.asarray(cols["t"])
    out = []

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(cols["person_x"], cols["person_y"], label="person", color="#246ec8")
    ax.plot(cols["robot_x"], cols["robot_y"], label="robot", color="#e1781e")
    if meta.get("translate", True):
        tx, ty = target_xy(cols, meta["dx"], meta["dy"])
        ax.plot(tx, ty, "--", label="target point", color="#28a050", lw=1)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(f"{meta.get('scenario')} / {meta.get('mode')}: top view")
    ax.legend()
    ax.grid(alpha=0.3)
    out.append(folder / "trajectory.png")
    fig.savefig(out[-1], dpi=120, bbox_inches="tight")
    plt.close(fig)

    err = position_error(cols, meta)
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.plot(t, err, label=f"error [{'m' if meta.get('translate', True) else 'rad'}]")
    ax.plot(t, cols["distance"], label="distance to person [m]", alpha=0.7)
    ax.axhline(meta.get("min_distance_m", 0.5), color="r", ls=":", label="safety min distance")
    unseen = np.asarray(cols["seen"]) < 0.5
    if unseen.any():
        ax.fill_between(
            t,
            0,
            1,
            where=unseen,
            transform=ax.get_xaxis_transform(),
            color="grey",
            alpha=0.2,
            label="target not visible",
        )
    ax.set_xlabel("t [s]")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    out.append(folder / "error.png")
    fig.savefig(out[-1], dpi=120, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(3, 1, figsize=(8, 6), sharex=True)
    for ax, k, unit in zip(axes, ("vx", "vy", "vyaw"), ("m/s", "m/s", "rad/s"), strict=True):
        ax.plot(t, cols[f"req_{k}"], label="asked by controller", alpha=0.6)
        ax.plot(t, cols[f"sent_{k}"], label="sent after safety")
        ax.set_ylabel(f"{k} [{unit}]")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    axes[-1].set_xlabel("t [s]")
    out.append(folder / "commands.png")
    fig.savefig(out[-1], dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out

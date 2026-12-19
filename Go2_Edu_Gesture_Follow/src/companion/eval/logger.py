"""Save and load run logs: experiments/<run>/log.csv + meta.json + a copy of configs/."""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path
from typing import Any

from companion.config import CONFIG_DIR

COLUMNS = [
    "t", "robot_x", "robot_y", "robot_yaw", "person_x", "person_y", "person_yaw",
    "seen", "req_vx", "req_vy", "req_vyaw", "sent_vx", "sent_vy", "sent_vyaw",
    "blocked", "stop_reason", "distance", "mode",
]  # fmt: skip


def _row(s) -> dict[str, Any]:
    req, sent = s.requested, s.sent
    return {
        "t": round(s.t, 4),
        "robot_x": s.robot.x, "robot_y": s.robot.y, "robot_yaw": s.robot.yaw,
        "person_x": s.person.x, "person_y": s.person.y, "person_yaw": s.person.yaw,
        "seen": int(s.seen),
        "req_vx": req.vx if req else "", "req_vy": req.vy if req else "",
        "req_vyaw": req.vyaw if req else "",
        "sent_vx": sent.vx if sent else 0.0, "sent_vy": sent.vy if sent else 0.0,
        "sent_vyaw": sent.vyaw if sent else 0.0,
        "blocked": int(sent is None), "stop_reason": s.stop_reason or "",
        "distance": s.distance, "mode": s.mode or "",
    }  # fmt: skip


def save_run(
    folder: Path, steps: list, meta: dict[str, Any], config_dir: Path | None = None
) -> Path:
    """Write log.csv, meta.json and configs/ into folder. Returns the folder."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "log.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(_row(s) for s in steps)
    (folder / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    shutil.copytree(config_dir or CONFIG_DIR, folder / "configs", dirs_exist_ok=True)
    return folder


def load_run(folder: Path) -> tuple[dict[str, list], dict[str, Any]]:
    """Read a run: columns as lists (numbers converted), plus the meta dict."""
    folder = Path(folder)
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    cols: dict[str, list] = {c: [] for c in COLUMNS}
    with (folder / "log.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            for c in COLUMNS:
                v = row[c]
                if c in ("stop_reason", "mode"):
                    cols[c].append(v)
                else:
                    cols[c].append(float(v) if v != "" else float("nan"))
    return cols, meta

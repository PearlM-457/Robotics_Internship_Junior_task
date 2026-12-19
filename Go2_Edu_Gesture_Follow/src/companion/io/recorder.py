"""Record a run: raw frames to frames.mp4 (+ their times) and events to events.jsonl.

Replay a recording with apps/replay.py; it feeds frames.mp4 through the same pipeline.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import cv2

from companion.interfaces import Frame

log = logging.getLogger(__name__)


class RecordingSource:
    """Wraps a frame source and saves every frame it returns."""

    def __init__(self, source, folder: Path, fps: float = 30.0) -> None:
        self.source, self.folder, self.fps = source, Path(folder), fps
        self.folder.mkdir(parents=True, exist_ok=True)
        self._writer: cv2.VideoWriter | None = None
        self._times = (self.folder / "frames.jsonl").open("w", encoding="utf-8")
        self._n = 0

    def read(self) -> Frame | None:
        frame = self.source.read()
        if frame is None:
            return None
        if self._writer is None:
            h, w = frame.image.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self._writer = cv2.VideoWriter(
                str(self.folder / "frames.mp4"), fourcc, self.fps, (w, h)
            )
        self._writer.write(frame.image)
        self._times.write(json.dumps({"i": self._n, "t": frame.t}) + "\n")
        self._n += 1
        return frame

    def close(self) -> None:
        if self._writer is not None:
            self._writer.release()
        self._times.close()
        self.source.close()


class EventLog:
    """One JSON object per line: whatever the main loop wants to remember."""

    def __init__(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._f = Path(path).open("w", encoding="utf-8")

    def write(self, **event: Any) -> None:
        self._f.write(json.dumps(event, default=float) + "\n")

    def close(self) -> None:
        self._f.close()

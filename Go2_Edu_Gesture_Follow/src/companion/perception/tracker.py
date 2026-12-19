"""Track people across frames (same person keeps the same ID) and lock one target.

A small IoU tracker: each new detection continues the existing track whose box
overlaps it most (above track_iou_min); unmatched detections start new tracks; tracks
that go unmatched for track_max_lost frames are dropped. Good enough for a few people;
re-identification after long occlusions is perception/reid.py.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

from companion.perception.detector import Detection

log = logging.getLogger(__name__)


def iou(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    """Intersection over union of two (x1, y1, x2, y2) boxes."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


@dataclass
class Track:
    """A person followed across frames."""

    track_id: int
    det: Detection
    t: float  # time of the last matched detection [s]
    hits: int = 1
    lost: int = 0
    history: list[tuple[float, float]] = field(default_factory=list)  # box centres


class Tracker:
    """IoU tracker with a locked target."""

    def __init__(self, iou_min: float = 0.25, max_lost: int = 15) -> None:
        self.iou_min, self.max_lost = iou_min, max_lost
        self.tracks: dict[int, Track] = {}
        self.target_id: int | None = None
        self._next_id = 1

    def update(self, dets: list[Detection], t: float) -> list[Track]:
        """Match this frame's detections to tracks. Returns the tracks seen in this frame."""
        pairs = sorted(
            ((iou(tr.det.box, d.box), tid, j) for tid, tr in self.tracks.items()
             for j, d in enumerate(dets)),
            reverse=True,
        )  # fmt: skip
        used_t, used_d, seen = set(), set(), []
        for score, tid, j in pairs:
            if score < self.iou_min:
                break
            if tid in used_t or j in used_d:
                continue
            tr = self.tracks[tid]
            tr.det, tr.t, tr.hits, tr.lost = dets[j], t, tr.hits + 1, 0
            tr.history = (tr.history + [dets[j].center])[-30:]
            used_t.add(tid)
            used_d.add(j)
            seen.append(tr)
        for j, d in enumerate(dets):
            if j not in used_d:
                tr = Track(self._next_id, d, t, history=[d.center])
                self.tracks[tr.track_id] = tr
                self._next_id += 1
                seen.append(tr)
        for tid in list(self.tracks):
            if tid not in used_t and self.tracks[tid].t != t:
                self.tracks[tid].lost += 1
                if self.tracks[tid].lost > self.max_lost:
                    if tid == self.target_id:
                        log.info("target track %d dropped", tid)
                    del self.tracks[tid]
        return seen

    # ------------------------------------------------------------------ target lock

    def nearest_center(self, image_width: int) -> Track | None:
        """The visible person nearest the image centre (largest box breaks ties), or None."""
        visible = [tr for tr in self.tracks.values() if tr.lost == 0]
        if not visible:
            return None
        cx = image_width / 2
        return min(visible, key=lambda tr: (abs(tr.det.center[0] - cx), -tr.det.height))

    def lock_nearest_center(self, image_width: int) -> int | None:
        """Lock the visible person nearest the image centre (largest box breaks ties)."""
        best = self.nearest_center(image_width)
        if best is None:
            return None
        self.target_id = best.track_id
        log.info("locked target %d", best.track_id)
        return self.target_id

    def lock(self, track_id: int) -> None:
        if track_id in self.tracks:
            self.target_id = track_id

    def unlock(self) -> None:
        self.target_id = None

    @property
    def target(self) -> Track | None:
        """The locked track if it was seen in the latest frame, else None."""
        tr = self.tracks.get(self.target_id) if self.target_id is not None else None
        return tr if tr is not None and tr.lost == 0 else None

    @property
    def target_exists(self) -> bool:
        """True while the locked track is alive (maybe briefly unseen)."""
        return self.target_id is not None and self.target_id in self.tracks


def box_array(tracks: list[Track]) -> np.ndarray:
    return np.array([tr.det.box for tr in tracks], dtype=float).reshape(-1, 4)

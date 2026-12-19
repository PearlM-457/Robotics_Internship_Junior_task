"""The photo gesture: a countdown to pose, then a short burst of photos.

Photos are saved ONLY on this computer (configs/default.yaml -> photos.folder, one
sub-folder per day, inside the git-ignored data/ folder). Nothing is uploaded or sent.
The saved photos are full, clean camera frames (no boxes or labels drawn on them).
With the real Go2, the frame comes over the cable straight into this program's memory
and is written only here: nothing is stored on the robot, so there is nothing to delete
there.
"""

from __future__ import annotations

import datetime as dt
import logging
import math
from pathlib import Path

import cv2
import numpy as np

from companion.config import CONFIG_DIR, PhotosConfig

log = logging.getLogger(__name__)
ROOT = CONFIG_DIR.parent  # the project folder


class PhotoTaker:
    """start(t) arms a countdown; feed every camera frame to update(t, image)."""

    def __init__(self, cfg: PhotosConfig, root: Path = ROOT) -> None:
        self.cfg = cfg
        self.folder = (root / cfg.folder / dt.date.today().isoformat()).resolve()
        self.taken = 0  # this run
        self._shots: list[float] = []  # times at which the next photos are due
        self._n = 0  # photos in the current burst
        self._done_msg: tuple[str, float] | None = None  # ("saved ...", show until t)
        self.saved: list[Path] = []

    @property
    def busy(self) -> bool:
        return bool(self._shots)

    def start(self, t: float) -> bool:
        """Begin a countdown. False (and nothing happens) if busy or the cap is reached."""
        if self.busy:
            return False
        left = self.cfg.max_per_session - self.taken
        if left <= 0:
            log.info("photo ignored: %d photos already taken this run (max_per_session)",
                     self.cfg.max_per_session)  # fmt: skip
            return False
        n = min(self.cfg.burst, left)
        t0 = t + self.cfg.countdown_s
        self._shots = [t0 + i * self.cfg.interval_s for i in range(n)]
        self._n = n
        log.info("photo: %d in %.0f s", n, self.cfg.countdown_s)
        return True

    def update(self, t: float, image: np.ndarray) -> str | None:
        """Save the photo(s) that are due; return the text to show on screen (or None)."""
        if not self._shots:
            if self._done_msg and t < self._done_msg[1]:
                return self._done_msg[0]
            return None
        while self._shots and t >= self._shots[0]:
            self._shots.pop(0)
            self._save(image)
        if not self._shots:
            msg = f"saved {self._n} photo(s) in {self.cfg.folder}/{self.folder.name}"
            self._done_msg = (msg, t + 2.5)
            return msg
        remaining = self._shots[0] - t
        n_left = len(self._shots)
        if n_left == self._n:  # first photo not taken yet: still counting down
            return f"photo in {max(1, math.ceil(remaining - 1e-6))}..."
        return f"photo! ({n_left} more)" if n_left > 1 else "photo!"

    def _save(self, image: np.ndarray) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        name = f"{dt.datetime.now():%H%M%S}_{self.taken + 1:03d}.jpg"  # never overwrites
        path = self.folder / name
        cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 92])
        self.taken += 1
        self.saved.append(path)
        log.info("photo saved: %s", path)

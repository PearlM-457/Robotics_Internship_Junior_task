"""Frame sources: WebcamSource, VideoSource, Go2CameraSource (gate V1, stub).

All give `read() -> Frame | None` (None = no frame / end of video) and `close()`.
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import cv2

from companion.interfaces import Frame

log = logging.getLogger(__name__)


def looks_like_colour_camera(img) -> bool:
    """False for a black picture or a black-and-white one (an infrared / face-login
    camera): those are never used. A normal colour camera passes even in dim light."""
    if img is None or img.ndim != 3 or img.shape[2] != 3:
        return False
    small = cv2.resize(img, (80, 60)).astype("int16")
    if small.mean() < 12:  # black
        return False
    b, g, r = small[..., 0], small[..., 1], small[..., 2]
    colour = (abs(r - g) + abs(g - b)).mean()
    return bool(colour >= 2.0)  # infrared pictures have R = G = B


class NotAColourCamera(RuntimeError):
    """The camera at this index is black or black-and-white (infrared): not used."""


class WebcamSource:
    """Laptop webcam through OpenCV (Windows: use .venv-win).

    Refuses black or black-and-white (infrared) cameras: after the first frames it
    checks the picture and raises NotAColourCamera, so open_source() can try another.
    """

    def __init__(self, index: int = 0, width: int = 640, height: int = 480) -> None:
        # On Windows, DirectShow is more reliable than the default (MSMF) driver.
        backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(index, backend)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if not self.cap.isOpened():
            raise RuntimeError(f"webcam {index} could not be opened")
        self.index = index
        img = None
        for _ in range(15):  # cameras need a few frames to adjust their exposure
            ok, img = self.cap.read()
            if ok and looks_like_colour_camera(img):
                return
            time.sleep(0.03)
        self.cap.release()
        raise NotAColourCamera(f"camera {index} is black or black-and-white (infrared): skipped")

    def read(self) -> Frame | None:
        ok, img = self.cap.read()
        return Frame(img, time.monotonic()) if ok else None

    def close(self) -> None:
        self.cap.release()


class VideoSource:
    """A video file. Frame times follow the file's frame rate, starting at 0, unless the
    video is one of our recordings: then the ORIGINAL capture times saved next to it
    (frames.jsonl) are used, so a replay lines up with the live run frame by frame.
    """

    def __init__(self, path: str | Path, loop: bool = False) -> None:
        self.path = Path(path)
        self.cap = cv2.VideoCapture(str(self.path))
        if not self.cap.isOpened():
            raise RuntimeError(f"video {self.path} could not be opened")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.loop = loop
        self._n = 0
        self.times: list[float] | None = None  # original capture times, if recorded
        stamps = self.path.with_name("frames.jsonl")
        if stamps.is_file() and not loop:
            import json

            with stamps.open(encoding="utf-8") as f:
                self.times = [float(json.loads(line)["t"]) for line in f if line.strip()]

    def read(self) -> Frame | None:
        ok, img = self.cap.read()
        if not ok and self.loop:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, img = self.cap.read()
        if not ok:
            return None
        if self.times is not None and self._n < len(self.times):
            frame = Frame(img, self.times[self._n])
        else:
            frame = Frame(img, self._n / self.fps)
        self._n += 1
        return frame

    def close(self) -> None:
        self.cap.release()


def webcam_index_of(spec: str, default: int) -> int | None:
    """'webcam' -> default (configs/default.yaml), 'webcam:2' -> 2, anything else -> None."""
    if spec == "webcam":
        return default
    if spec.startswith("webcam:"):
        try:
            return int(spec[len("webcam:") :])
        except ValueError:
            raise ValueError(f"{spec!r}: use webcam:<number>, e.g. webcam:2") from None
    return None


def open_source(
    spec: str,
    width: int = 640,
    height: int = 480,
    webcam_index: int = 0,
    go2_interface: str | None = None,
):
    """'webcam' | 'webcam:<n>' | 'video:<path>' | 'go2' | 'net:<port>' -> a source object.

    go2 is gate V1. net:<port> reads a Windows camera sent by apps/camera_bridge.py.

    webcam:<n> picks camera number n (apps/list_cameras.py shows them), e.g. a RealSense's
    colour camera, without editing configs/default.yaml.
    """
    idx = webcam_index_of(spec, webcam_index)
    if idx is not None and spec != "webcam":  # an explicit webcam:<n>
        return WebcamSource(idx, width, height)
    if idx is not None:  # "webcam": the configured one, else the first colour camera
        tried = []
        for i in [idx] + [n for n in range(6) if n != idx]:
            try:
                src = WebcamSource(i, width, height)
            except RuntimeError as e:  # not there, or infrared / black
                tried.append(f"{i}: {e}")
                continue
            if i != idx:
                print(f"camera {idx} is not a colour camera; using camera {i}. To make it the "
                      f"default: configs/default.yaml -> camera: webcam_index: {i}")  # fmt: skip
            return src
        raise RuntimeError("no colour camera found (" + "; ".join(tried) + ")")
    if spec.startswith("video:"):
        return VideoSource(spec[len("video:") :])
    if spec == "go2":
        if not go2_interface:
            raise ValueError("--source go2 needs --interface <network interface> (gate V1)")
        from companion.io.go2 import Go2CameraSource

        return Go2CameraSource(go2_interface)
    if spec.startswith("net:"):  # a Windows camera sent to WSL by apps/camera_bridge.py
        from companion.io.net_camera import NetCameraSource, parse_net_spec

        return NetCameraSource(*parse_net_spec(spec))
    raise ValueError(
        f"unknown source {spec!r}: use webcam, webcam:<n>, video:<path>, go2 or net:<port>"
    )

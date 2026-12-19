"""Send a Windows camera (webcam, RealSense) to WSL, so the robot program can use it.

Run this in Windows PowerShell (.venv-win), keep it open:
    python apps/camera_bridge.py --source webcam:3 --port 5005
Then in WSL (.venv-wsl):
    python apps/run_pipeline.py --source net:5005 --camera-name webcam:3 --robot mock --interface eth1

Only listens on this laptop (127.0.0.1). Sends nothing to the robot. Ctrl+C to stop.

If the camera stops (USB cable pulled, black or frozen pictures), the bridge says so and
reopens it by itself. Meanwhile the WSL program shows "NO CAMERA PICTURES" and, with nobody
visible, the robot stops.
"""

from __future__ import annotations

import argparse
import socket
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from companion.io.net_camera import encode  # noqa: E402
from companion.io.sources import open_source  # noqa: E402

BAD_FOR_S = 1.0  # black / frozen / missing pictures for this long: reopen the camera


class CameraWatch:
    """Notices a camera that stopped giving real pictures: none, black, or frozen."""

    def __init__(self) -> None:
        self.bad_since: float | None = None
        self.prev: np.ndarray | None = None
        self.why = ""

    def check(self, img: np.ndarray | None, t: float) -> bool:
        """True = this picture is fine. Call once per read."""
        why = ""
        if img is None:
            why = "no picture"
        else:
            small = img[::16, ::16].astype(np.int16)
            if small.mean() < 8:
                why = "black picture"
            elif self.prev is not None and small.shape == self.prev.shape and \
                    np.abs(small - self.prev).max() == 0:
                why = "frozen picture"
            self.prev = small
        if not why:
            self.bad_since = None
            return True
        if self.bad_since is None:
            self.bad_since = t
        self.why = why
        return False

    def broken(self, t: float) -> bool:
        return self.bad_since is not None and t - self.bad_since >= BAD_FOR_S


def open_camera(args):
    """Open the camera, retrying every second until it works (Ctrl+C to give up)."""
    tries = 0
    while True:
        tries += 1
        try:
            src = open_source(args.source, args.width, args.height)
            img = None
            for _ in range(10):
                f = src.read()
                if f is not None:
                    img = f.image
                    break
            if img is not None:
                print(f"camera {args.source} open: {img.shape[1]}x{img.shape[0]}")
            return src
        except (RuntimeError, ValueError) as e:
            print(f"camera {args.source} not available ({e}); trying again in 1 s...")
            if tries == 5 and args.source.startswith("webcam:"):
                print("  (after re-plugging, the camera number can change: in another window run "
                      "python apps/list_cameras.py, then restart with the new --source webcam:N)")
            time.sleep(1.0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--source", default="webcam:3", help="webcam | webcam:<n> | video:<path>")
    ap.add_argument("--port", type=int, default=5005)
    ap.add_argument("--width", type=int, default=1280, help="ask the camera for this size")
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--quality", type=int, default=90, help="JPEG quality 1-100")
    args = ap.parse_args()

    source = open_camera(args)
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("127.0.0.1", args.port))
    server.listen(1)
    server.settimeout(0.5)  # wake up twice a second, so Ctrl+C works at once on Windows
    print(f"camera {args.source} ready. Waiting for the WSL program on port {args.port}...")
    try:
        while True:
            try:
                conn, _ = server.accept()
            except socket.timeout:
                source.read()  # keep the camera awake while nobody is connected
                continue
            conn.settimeout(None)
            print("WSL program connected: sending pictures")
            n, t0, watch = 0, time.monotonic(), CameraWatch()
            try:
                while True:
                    frame = source.read()
                    now = time.monotonic()
                    if watch.check(None if frame is None else frame.image, now):
                        conn.sendall(encode(frame.image, args.quality))
                        n += 1
                        if n % 150 == 0:
                            print(f"{n} pictures sent ({n / (now - t0):.0f} per s)")
                        continue
                    if watch.broken(now):
                        print(f"CAMERA PROBLEM: {watch.why} for {BAD_FOR_S:.0f} s. Check the "
                              "USB cable. Reopening the camera...")
                        source.close()
                        source = open_camera(args)
                        watch = CameraWatch()
                    elif frame is None:
                        time.sleep(0.01)
            except OSError:
                print("WSL program disconnected. Waiting again (Ctrl+C to stop)...")
            finally:
                conn.close()
    except KeyboardInterrupt:
        print("stopped")
    finally:
        server.close()
        source.close()


if __name__ == "__main__":
    main()

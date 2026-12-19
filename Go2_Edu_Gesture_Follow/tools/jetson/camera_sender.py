#!/usr/bin/env python3
"""Camera sender for the Go2's Jetson: sends a USB camera (RealSense) to the laptop.

Runs ON THE JETSON (Ubuntu 20.04, Python 3.8). Needs only OpenCV + numpy, which JetPack
already has. Self-contained on purpose: copy just this one file. It does not touch the
robot, its services or its settings; it only reads the camera and sends pictures.

On the Jetson:
    python3 camera_sender.py --list              # which /dev/video numbers are colour cameras
    python3 camera_sender.py --device 4          # start sending (Ctrl+C to stop)
On the laptop, WSL (same Ethernet cable as the robot):
    python apps/run_pipeline.py --source net:192.168.123.18:5005 --camera-name webcam:3 ...

Same wire format as apps/camera_bridge.py: 4-byte big-endian length, then a JPEG.
No picture is saved on the Jetson (photos stay on the laptop only).
"""

import argparse
import socket
import struct
import time

import cv2
import numpy as np

HEADER = struct.Struct(">I")
BAD_FOR_S = 1.0


def looks_like_colour(img):
    if img is None or img.ndim != 3:
        return False
    small = cv2.resize(img, (80, 60)).astype("int16")
    if small.mean() < 12:
        return False
    b, g, r = small[..., 0], small[..., 1], small[..., 2]
    return (abs(r - g) + abs(g - b)).mean() >= 2.0  # infrared / depth: R = G = B


def open_camera(device, width, height):
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if not cap.isOpened():
        cap.release()
        return None
    for _ in range(20):  # let the exposure settle
        ok, img = cap.read()
        if ok and looks_like_colour(img):
            print("camera /dev/video%d open: %dx%d" % (device, img.shape[1], img.shape[0]))
            return cap
        time.sleep(0.03)
    cap.release()
    return None


def list_cameras():
    for i in range(12):
        cap = cv2.VideoCapture(i, cv2.CAP_V4L2)
        if not cap.isOpened():
            continue
        img = None
        for _ in range(15):
            ok, img = cap.read()
            if ok and looks_like_colour(img):
                break
        cap.release()
        kind = "COLOUR" if looks_like_colour(img) else "not colour (depth/infrared/none)"
        print("/dev/video%d: %s" % (i, kind))


class Watch:
    """Missing, black or frozen pictures for BAD_FOR_S -> reopen the camera."""

    def __init__(self):
        self.bad_since, self.prev, self.why = None, None, ""

    def check(self, img, t):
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

    def broken(self, t):
        return self.bad_since is not None and t - self.bad_since >= BAD_FOR_S


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--device", type=int, default=None, help="/dev/video number")
    ap.add_argument("--list", action="store_true", help="show which devices are colour cameras")
    ap.add_argument("--port", type=int, default=5005)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--quality", type=int, default=80)
    ap.add_argument("--fps", type=float, default=10.0,
                    help="pictures sent per second (the laptop uses ~3-5; Wi-Fi is limited)")
    args = ap.parse_args()
    if args.list or args.device is None:
        list_cameras()
        if args.device is None:
            print("then start with: python3 camera_sender.py --device <number>")
        return

    def reopen():
        while True:
            cap = open_camera(args.device, args.width, args.height)
            if cap is not None:
                return cap
            print("camera /dev/video%d not ready; trying again in 1 s..." % args.device)
            time.sleep(1.0)

    cap = reopen()
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("0.0.0.0", args.port))
    server.listen(1)
    server.settimeout(0.5)  # so Ctrl+C works at once
    print("waiting for the laptop on port %d ..." % args.port)
    try:
        while True:
            try:
                conn, addr = server.accept()
            except socket.timeout:
                cap.read()  # keep the camera awake while nobody is connected
                continue
            conn.settimeout(None)
            print("laptop %s connected: sending pictures" % addr[0])
            n, t0, watch, last_sent = 0, time.monotonic(), Watch(), 0.0
            try:
                while True:
                    ok, img = cap.read()
                    now = time.monotonic()
                    if watch.check(img if ok else None, now):
                        if now - last_sent < 1.0 / args.fps:
                            continue  # keep reading the camera (fresh pictures), send fewer
                        last_sent = now
                        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, args.quality])
                        data = buf.tobytes()
                        conn.sendall(HEADER.pack(len(data)) + data)
                        n += 1
                        if n % 50 == 0:
                            print("%d pictures sent (%.0f per s)" % (n, n / (now - t0)))
                    elif watch.broken(now):
                        print("CAMERA PROBLEM: %s. Reopening the camera..." % watch.why)
                        cap.release()
                        cap = reopen()
                        watch = Watch()
            except OSError:
                print("laptop disconnected. Waiting again (Ctrl+C to stop)...")
            finally:
                conn.close()
    except KeyboardInterrupt:
        print("stopped")
    finally:
        server.close()
        cap.release()


if __name__ == "__main__":
    main()

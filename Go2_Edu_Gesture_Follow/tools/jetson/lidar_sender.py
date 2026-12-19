#!/usr/bin/env python3
"""LiDAR sender for the Go2's Jetson: the robot's own L1 LiDAR, in robot coordinates, to
the laptop over Wi-Fi (read-only: nothing is sent to the robot).

Runs ON THE JETSON (Python 3.8, ~/companion/venv with unitree_sdk2py).
    source ~/companion/venv/bin/activate
    python3 lidar_sender.py
Laptop:  run_pipeline.py ... --lidar-net 192.168.50.170

Each message: 4-byte big-endian length, then a .npy float16 N x 3 array (x forward, y left,
z up from the robot's body centre, metres). Only points that can matter for following are
kept (0.3-8 m away, from just above the floor to head height), on a 5 cm grid, ~10x/s.
It reads rt/utlidar/cloud_deskewed, which is in the odom (world) frame; the robot's pose
from rt/sportmodestate is taken out here, so the laptop gets robot-frame points.
(rt/utlidar/cloud is in the sensor's own tilted frame 'utlidar_lidar': refused.)
"""

import argparse
import io
import math
import socket
import struct
import threading
import time

import numpy as np

HEADER = struct.Struct(">I")


def pointcloud2_xyz(msg):
    offsets = {f.name: f.offset for f in msg.fields}
    step = msg.point_step
    raw = np.frombuffer(bytes(msg.data), dtype=np.uint8)
    n = len(raw) // step
    rows = raw[: n * step].reshape(n, step)
    cols = [rows[:, offsets[k]: offsets[k] + 4].copy().view(np.float32)[:, 0] for k in "xyz"]
    pts = np.stack(cols, axis=1)
    return pts[np.isfinite(pts).all(axis=1)]


def to_robot(pts, pos, yaw):
    """odom-frame points -> robot frame (x forward, y left, z up from the body centre)."""
    rel = pts - np.asarray(pos, dtype=np.float32)
    c, s = math.cos(-yaw), math.sin(-yaw)
    x = c * rel[:, 0] - s * rel[:, 1]
    y = s * rel[:, 0] + c * rel[:, 1]
    return np.stack([x, y, rel[:, 2]], axis=1)


def keep_useful(pts, voxel=0.05):
    r = np.hypot(pts[:, 0], pts[:, 1])
    z = pts[:, 2]
    m = (r > 0.3) & (r < 8.0) & (z > -0.25) & (z < 1.6)  # body centre ~0.32 m above floor
    pts = pts[m]
    if len(pts) == 0:
        return pts
    _, idx = np.unique(np.floor(pts / voxel).astype(np.int32), axis=0, return_index=True)
    return pts[idx]


def encode(pts):
    buf = io.BytesIO()
    np.save(buf, pts.astype(np.float16))
    data = buf.getvalue()
    return HEADER.pack(len(data)) + data


class Lidar:
    def __init__(self, interface, topic):
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
        from unitree_sdk2py.idl.sensor_msgs.msg.dds_ import PointCloud2_
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_

        ChannelFactoryInitialize(0, interface)
        self.lock = threading.Lock()
        self.pose = None  # (position xyz, yaw)
        self.latest = None
        self.frame_id = None
        self.warned = False
        self.n = 0
        self._s = ChannelSubscriber("rt/sportmodestate", SportModeState_)
        self._s.Init(self.on_state, 10)
        self._c = ChannelSubscriber(topic, PointCloud2_)
        self._c.Init(self.on_cloud, 10)

    def on_state(self, msg):
        with self.lock:
            self.pose = (list(msg.position), float(msg.imu_state.rpy[2]))

    def on_cloud(self, msg):
        pts = pointcloud2_xyz(msg)
        frame = getattr(msg.header, "frame_id", "")
        with self.lock:
            pose = self.pose
            if self.frame_id is None:
                self.frame_id = frame
                print("LiDAR frame: %r" % frame)
        if "odom" not in frame:
            # e.g. 'utlidar_lidar' (rt/utlidar/cloud): the sensor's own tilted frame. Without
            # its exact mounting we'd send wrong positions, so send nothing instead.
            if not self.warned:
                self.warned = True
                print("REFUSED: frame %r is the LiDAR's own tilted frame. Use the odom-frame "
                      "topic: python3 lidar_sender.py --topic rt/utlidar/cloud_deskewed" % frame)
            return
        if pose is None:
            return  # no robot pose yet
        pts = to_robot(pts, pose[0], pose[1])
        pts = keep_useful(pts)
        with self.lock:
            self.latest = pts
            self.n += 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--interface", default="eth0")
    ap.add_argument("--topic", default="rt/utlidar/cloud_deskewed",
                    help="must be in the odom frame (cloud_deskewed is)")
    ap.add_argument("--port", type=int, default=5007)
    ap.add_argument("--hz", type=float, default=10.0)
    args = ap.parse_args()
    lidar = Lidar(args.interface, args.topic)
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("0.0.0.0", args.port))
    server.listen(1)
    server.settimeout(0.5)
    print("waiting for the laptop on port %d ..." % args.port)
    try:
        while True:
            try:
                conn, addr = server.accept()
            except socket.timeout:
                continue
            conn.settimeout(None)
            print("laptop %s connected: sending LiDAR" % addr[0])
            sent, last_n, t0 = 0, -1, time.monotonic()
            try:
                while True:
                    time.sleep(1.0 / args.hz)
                    with lidar.lock:
                        pts, n = lidar.latest, lidar.n
                    if pts is None or n == last_n:
                        continue
                    last_n = n
                    conn.sendall(encode(pts))
                    sent += 1
                    if sent % 100 == 0:
                        print("%d scans sent (%.0f per s, %d points in the last)"
                              % (sent, sent / (time.monotonic() - t0), len(pts)))
            except OSError:
                print("laptop disconnected. Waiting again (Ctrl+C to stop)...")
            finally:
                conn.close()
    except KeyboardInterrupt:
        print("stopped")
    finally:
        server.close()
        import os
        os._exit(0)


if __name__ == "__main__":
    main()

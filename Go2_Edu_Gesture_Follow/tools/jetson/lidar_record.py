#!/usr/bin/env python3
"""Record the Go2's own L1 LiDAR + robot state on the Jetson (read-only, nothing is sent).

Same files as apps/record_go2.py (state.npz + cloud_NNNNN.npz), so the laptop's
apps/lidar_check.py can read them. Runs ON THE JETSON (Python 3.8, ~/companion/venv).

    source ~/companion/venv/bin/activate
    python3 lidar_record.py --name with_box --seconds 5
    python3 lidar_record.py --name empty --seconds 5
Then copy the folders to the laptop (see the end of the output).
"""

import argparse
import os
import time

import numpy as np


def pointcloud2_xyz(msg):
    offsets = {f.name: f.offset for f in msg.fields}
    step = msg.point_step
    raw = np.frombuffer(bytes(msg.data), dtype=np.uint8)
    n = len(raw) // step
    rows = raw[: n * step].reshape(n, step)
    cols = [rows[:, offsets[k]: offsets[k] + 4].copy().view(np.float32)[:, 0] for k in "xyz"]
    pts = np.stack(cols, axis=1)
    return pts[np.isfinite(pts).all(axis=1)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--interface", default="eth0")
    ap.add_argument("--topic", default="rt/utlidar/cloud_deskewed",
                    help="odom frame (what apps/lidar_check.py expects); rt/utlidar/cloud is "
                    "the sensor's own tilted frame")
    args = ap.parse_args()

    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
    from unitree_sdk2py.idl.sensor_msgs.msg.dds_ import PointCloud2_
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_

    ChannelFactoryInitialize(0, args.interface)
    states, clouds = [], []
    frame = {}

    def on_state(msg):
        states.append((time.monotonic(), [*msg.position, *msg.velocity, msg.yaw_speed,
                                          *msg.imu_state.rpy]))

    def on_cloud(msg):
        frame["id"] = getattr(msg.header, "frame_id", "?")
        clouds.append((time.monotonic(), pointcloud2_xyz(msg)))

    s1 = ChannelSubscriber("rt/sportmodestate", SportModeState_)
    s1.Init(on_state, 10)
    s2 = ChannelSubscriber(args.topic, PointCloud2_)
    s2.Init(on_cloud, 10)
    print("recording %.0f s ..." % args.seconds)
    time.sleep(args.seconds)

    folder = os.path.expanduser("~/companion/recordings/" + args.name)
    os.makedirs(folder, exist_ok=True)
    if states:
        t, s = zip(*states)
        np.savez(os.path.join(folder, "state.npz"), t=np.array(t), state=np.array(s))
    for i, (t, pts) in enumerate(clouds):
        np.savez_compressed(os.path.join(folder, "cloud_%05d.npz" % i), t=t, xyz=pts)
    print("saved %d states, %d clouds to %s (cloud frame: %s)"
          % (len(states), len(clouds), folder, frame.get("id")))
    print("copy to the laptop (in a laptop WSL window, project folder):")
    print("  scp -r unitree@<jetson-ip>:%s data/recordings/" % folder)
    os._exit(0)  # DDS threads keep running otherwise


if __name__ == "__main__":
    main()

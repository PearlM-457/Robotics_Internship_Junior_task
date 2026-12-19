# LiDAR person tracking: notes and what to check in the first recording

*Code: `perception/lidar_people.py` (slices + clustering), `perception/fusion.py` (camera + LiDAR Kalman filter). Sim: `World2D.lidar_points()`, `--lidar` in `apps/run_sim2d.py`.*

## The plan

The camera (≈ 120°) says **who** the target is; the L1 LiDAR (360° × 90°) says **where** they are, also beside and behind the robot. The fusion filter takes the LiDAR blob nearest to the camera's estimate while the camera sees the person, and keeps following that blob alone when they step outside the camera view (side modes).

## Results in the 2D sim (fake 360° LiDAR at waist height, 2 cm noise)

| Scenario / mode | Camera only: mean err, target-lost stops | Camera + LiDAR |
|---|---|---|
| straight, side_left | 0.19 m, 3 | 0.17 m, 3 |
| stop_and_go, side_right | 0.21 m (95 %: 0.40) | 0.17 m (95 %: 0.28) |
| turn90, side_right | 0.69 m | 0.54 m |
| turn90, side_left | 1.32 m, **93** | 0.72 m, **3** |

The LiDAR only sees the near surface of a body, so blob centres are pushed 0.12 m (torso) / 0.05 m (legs) further away. Without that, everything was ~0.2 m too close.

## What to check in the first V1 recording (`cloud_*.npz`)

- [ ] Frame: which way is x/y/z in the cloud, and where is z = 0? Set `ground_z` in `detect_people` (default −0.32 m = base frame with ~0.32 m standing height).
- [ ] Topic: `rt/utlidar/cloud` vs a deskewed variant; rate (expect ~10 Hz).
- [ ] Density at leg height at 1, 2, 4 m: enough points per leg (≥ 3)? The L1 is a scanning LiDAR: a full 360° picture takes time to build up, so maybe accumulate 0.2–0.5 s.
- [ ] Blind zone close to the robot (the L1 sits on the head): from which distance are legs at the robot's side visible? This decides how close side modes can be.
- [ ] Walls, chair legs and table legs: false person candidates? Then use waist-height blobs + only blobs that move.

## Two LiDARs on our robot (9 Dec 2026)

The mentor says the robot has Unitree's **3D** L1 (at the chin) plus a separate **2D** scanner on top (added for SLAM). Switch with `lidar.kind` in `configs/default.yaml` (`3d` / `2d`), and set `plane_height_m` to the measured scan height.

| | 2D on top | 3D L1 at the chin |
|---|---|---|
| Sees | one flat slice at ~thigh/hip height, all around, nothing blocking it | many heights, but the robot's body blocks part of the view behind |
| Good for | distance to people all around, walls behind (back-off check), legs beside/behind the robot | obstacles in front at any height |
| Can't | see above/below its slice (low boxes, steps, table tops); tell a person from a pole by itself | see well behind the body |

In the 2D sim (`--lidar 2d`) both kinds give the same following results (crossing scenario: behind min 0.96 m both; side_left 1.19 m vs 1.29 m). Code: `scan_to_points()` turns a flat scan (like a ROS LaserScan) into points; `detect_people(..., plane=True)` and `rear_clearance(..., plane=True)` use it. **Model (10 Dec 2026, from its box): 3irobotix Delta-2A**, a low-cost triangulation 2D LiDAR: roughly 5 Hz, ~0.15–5 m (community figures, no official datasheet), data over UART through a USB adapter; the mentor connects it by USB. Plan: plug it into the laptop and pass the USB device into WSL with `usbipd` (works on Windows 10 and 11), read it with a small Python driver, feed `scan_to_points()`. Still to check on the robot: where it is mounted and how high (→ `lidar.plane_height_m`).

## Upgrade path

DR-SPAAM (a learned person detector for 2D scans, pretrained) on the leg slice: better than clustering in clutter, but needs PyTorch. Try it only if clustering struggles in the lab.

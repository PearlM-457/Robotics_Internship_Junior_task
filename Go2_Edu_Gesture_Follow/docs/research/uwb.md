# DIY alternative: UWB tag on the person (gate V5: research only, no ordering)

**Idea:** the same principle as Unitree's ISS, but open. Two or more UWB (ultra-wideband) anchors on the robot measure the distance to one tag the person carries. Distances to two anchors a known distance apart give the person's position. Accuracy is typically around 10 cm, it works in the dark, and it doesn't care who walks in between.

## Geometry

Two anchors on the robot's left and right (baseline b, e.g. 0.3 m) give two circles. They intersect in two points, mirror images **in front of and behind** the anchor line, so two anchors alone can't tell front from back. Fixes: a third anchor off the line (front or back of the robot), or the camera (if the camera sees the person, they're in front). With 3 anchors, plain trilateration works.

## Parts to look at (check current availability and prices before asking a mentor)

- Qorvo (Decawave) **DWM1001-DEV** boards: classic, well documented, many open projects; 3 anchors + 1 tag = 4 boards.
- Qorvo **DWM3001CDK**: newer UWB chip generation, same idea.
- Power: the anchors from the robot's USB / 5 V; the tag from a small power bank.
- Mounting: 3D-printed brackets on the Go2's back plate, anchors as far apart as possible.

## Software

Boards stream distances over USB serial. Read them in Python (pyserial), trilaterate, feed a `Person` (position only; heading from motion) into the same follow controller and fusion filter as the camera/LiDAR. Several ROS 2 drivers exist for DWM1001; we don't need ROS for this.

## Effort estimate

About 1 week: flashing and range tests (1–2 days), mounting (1 day), trilateration + fusion (1–2 days), tests (1–2 days). **Not worth it before the holidays** unless the camera + LiDAR side-follow fails on the real robot. It's a good "future work" item for the report.

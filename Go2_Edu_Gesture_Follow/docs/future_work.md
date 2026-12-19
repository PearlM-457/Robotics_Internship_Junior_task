# Future work: ideas to decide on later

Collected during the robot days (Dec 2026). Nothing here is built yet. Read, think, then
decide; every item that touches safety or control needs Marvarid's OK first.

## 1. Stop before obstacles in front (from the L1 LiDAR)

**Finding (2026-12-18, LiDAR box test with rt/utlidar/cloud_deskewed):** the Go2's own L1
sees obstacles in front very well (a table 0.6-1.0 m ahead: >5000 points per 5 s) but
nothing behind the robot (0 points in a robot-wide corridor behind the body, with and
without an obstacle 0.5 m behind).

**Idea:** while following, look at a corridor in front of the robot (robot-wide, from just
above the floor to ~0.7 m high). If something is closer than ~0.5 m, don't walk forward
(sideways and turning still allowed); show "obstacle ahead" in the window.

**Why it might help:** with Unitree's obstacle avoidance switched off, our program has no
idea about obstacles; a table between you and the robot would be walked into.

**Observation to keep in mind:** with Unitree's obstacle avoidance OFF, the robot made
small, unpredictable jumps/steps. Check whether that comes from our commands (relay log:
commanded vs real speed, apps/relay_report.py) or from the robot itself, before
deciding whether to keep avoidance off.

**Risks:** the person themself is "in front": the check must ignore the LiDAR object that
is the tracked person (fusion knows which one). Low obstacles (<10 cm) are not seen.

## 2. Rear LiDAR for back-up (👎)

The L1 is blind behind (see 1). Back-up stays refused until a rear view exists.
Plan: mount the Delta-2A (2D, 360 degrees) on the robot's back, stream it from the Jetson
like the L1 (tools/jetson/lidar_sender.py), feed perception/lidar_people.rear_clearance().

## 3. Wi-Fi drops of the Jetson's stick

The Jetson's Wi-Fi stick (Realtek RTL8188EU, 2.4 GHz) lost the lab Wi-Fi for 45-100 s
several times (dmesg: deauth / disassoc / assoc success). The robot stops safely (relay
watchdog), but tests are interrupted. Options (mentor's decision, robot/network setup):
`sudo iw dev wlan0 set power_save off`, test near the router or with a dedicated router,
a better dual-band stick.

## 4. Faster pictures

Pictures are ~0.3 s old when used, 3.5-4 per second. Options: smaller pictures
(960x540; needs a new distance calibration), gestures only every 2nd picture, run the
person detector on the Jetson's GPU.

## 5. Distance when the person is cut off in the picture

The camera sits low; up close the person's head or feet are cut off, so "how tall you
look" fails. Now: torso/shoulder fallback + LiDAR direction matching. Better: tilt the
camera up a little, or always trust the LiDAR distance once the person is matched.

## 6. Two-hand gestures (heart 🫶, greet 🙏, photo 🖼) at distance

Recognised only at ~1.5-2 m (the robot camera sees small hands). One-hand versions work
further away (🤟 = heart already). Later: retrain our hand-shape model with pictures from
the robot camera, or try a model trained for distance (HaGRID: people 0.5-4 m away).

## 7. Lying down puts the camera very low

While lying, the camera saw the person in only ~10 % of the pictures, so 👍 to stand up
needs ~3 m distance (or the T key). Option: stand up on a body gesture that is easy to see
from low (e.g. both arms up), or keep the T key as the official way.

## 8. Unitree obstacle avoidance on vs off

Compare two runs with the relay log (commanded vs real speed, smoothness) to decide.

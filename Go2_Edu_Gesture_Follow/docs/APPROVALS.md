# Approval stages (V0–V6)

*Named V0–V6 (9 Dec 2026, previously G0–G6) so they can't be confused with Unitree's G1 humanoid. We only use the Go2. V = version of how far we go with the real robot.*

Each gate unlocks a kind of work. Claude may only **run** things in V0. For higher gates it prepares code and a checklist, then asks Marvarid. Tick a gate here when it is opened, with the date and who was present.

| Gate | What it unlocks | Who must agree | Status |
|---|---|---|---|
| V0 | Offline work: webcam, recorded videos, 2D sim, mocks, tests, docs | Nobody (default) | Open |
| V1 | Connect to the real Go2 **read-only**: camera frames, robot state, LiDAR recording | Marvarid + robot booked | ☐ |
| V2 | Send motion commands with the robot **on its stand** (legs in the air) | Marvarid + mentor OK | ☐ |
| V3 | Floor tests at low speed (≤ 0.3 m/s), empty area, kill switch held by a second person | Marvarid + mentor OK | ☐ |
| V4 | Built-in ISS side-follow with the companion remote (belt), only if the lab has it (**9 Dec: not in the box, skipped**) | Marvarid | ☐ |
| V5 | Buying hardware (e.g. UWB boards) | Mentor | ☐ |
| V6 | Installing ROS 2 / SLAM stack on the lab machine or robot | Marvarid + mentor | ☐ |

**Status 2026-12-08:** everything for V1–V3 is prepared (`io/go2.py`, `apps/record_go2.py`, `apps/run_pipeline.py --robot go2`, `docs/robot-day.md`), nothing run. Ask in this order: V1 (record + dry-run), then V2, then V3. V4 needs the companion remote (`docs/iss-baseline.md`); V5 (UWB) is research only (`docs/research/uwb.md`).

## What Claude prepares before asking for a gate

- **V1:** `apps/record_go2.py` (camera + state + LiDAR to `data/recordings/`), a connection checklist (cable, network interface name, ping, DDS check), and expected outputs.
- **V2/V3:** the exact command to run, the active limits from `configs/safety.yaml`, the stop procedure, and what success looks like.
- **V4:** the ISS test protocol in `docs/test-protocol.md` (same course as our modes).
- **V5:** a parts list with links and why it's needed. No ordering.
- **V6:** install steps, disk space, and how to undo.

## Log

| Date | Gate | Who | Notes |
|---|---|---|---|
| | | | |

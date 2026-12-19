# Robot day: checklists per gate

*Nothing here has been run yet. Each gate needs Marvarid's approval in chat (and a mentor's for V2/V3); tick it in `docs/APPROVALS.md` with the date and who was present. Runs on the lab Ubuntu machine or in `.venv-wsl`, never `.venv-win`.*

## Order of approvals

| # | Gate | What runs | Prepared in |
|---|---|---|---|
| 1 | **V1** read-only | `apps/record_go2.py` (camera + state + LiDAR), then `run_pipeline --source go2 --robot mock` (commands only printed) | `io/go2.py`, `apps/record_go2.py` |
| 2 | **V1** | `run_pipeline --source go2 --robot go2 --dry-run`: connects SportClient, logs every command, sends no motion | `apps/run_pipeline.py` |
| 3 | **V2** on the stand | `GO2_ARMED=1 run_pipeline --source go2 --robot go2`: real Move with legs in the air | same + triple lock |
| 4 | **V3** floor | same, one mode at a time, ≤ 0.3 m/s, then the course in `docs/test-protocol.md` | same |
| 5 | **V4** | Unitree's own side-follow with the companion remote, same course | `docs/iss-baseline.md` |

## Before robot day: the robot computer (once)

On the lab Ubuntu machine, or in WSL on your laptop (`/mnt/c/Go2_side_follow_gestures`):

```bash
cd /mnt/c/Go2_side_follow_gestures            # or wherever the repo is on the lab machine
python3 -m venv .venv-wsl && source .venv-wsl/bin/activate
export CYCLONEDDS_HOME=$HOME/go2-sim2real/cyclonedds/install   # built in the sim2real task (T-09)
pip install -r requirements/robot.txt onnxruntime opencv-python
pip install -e ~/go2-sim2real/unitree_sdk2_python             # the SDK clone from sim2real
pip install -e .
python apps/check_robot_setup.py              # must end with ALL GOOD
```

`check_robot_setup.py` connects to nothing. It checks Python, cyclonedds, that every SDK function and message field our code uses exists, our package, the YOLO model, OpenCV, the limits and the arming lock.

## Every session, before anything runs

- [ ] **Unitree app: gesture recognition ("Lively pet" / gesture mode) OFF**, so only our code reacts to hands.

## Network (every session)

Reuse our sim2real notes instead of re-solving: **T-08** (DDS: "no rt/lowstate", multicast), **T-09** (`Could not locate cyclonedds`), **T-14** (sticks overriding commands; affects rl_sar, not sport mode, but the remote must be idle) in `go2-sim2real/04-troubleshooting.md`.

1. Ethernet cable laptop ↔ Go2. Set the laptop's wired interface to a static IP in the robot's subnet (Unitree default `192.168.123.x`, e.g. `192.168.123.222/24`; confirm with the mentor).
2. Find the interface name: `ip -br addr` → e.g. `enp3s0` / `eth0`. That's `--interface`.
3. `ping 192.168.123.161` (Go2's onboard computer; confirm the address with the mentor) → replies.
4. DDS check: `python -c "from unitree_sdk2py.core.channel import ChannelFactoryInitialize as I; I(0, 'enp3s0'); print('ok')"`.
5. WSL instead of Ubuntu: needs mirrored networking (`.wslconfig`: `networkingMode=mirrored`), see T-08. The lab Ubuntu machine is easier.

## How to stop the robot: four independent ways

| # | How | What happens | Who |
|---|---|---|---|
| 1 | **Open palm** gesture, or **SPACE** in the app | behaviour → STOPPED, zero speed | operator / target person |
| 2 | **K** in the app (kill switch) | SafeMove latches: `StopMove`, every command blocked until R | operator |
| 3 | **Ctrl+C** in the terminal | the app exits; `Go2Robot` sends `StopMove` on exit | operator |
| 4 | **Unitree remote**: hold **L2**, tap **B** = damping ("soft emergency stop": motors go soft, the robot sinks down). Hold **L2**, tap **A** = lock joints; again = lie down | Unitree's own stop, works even if our software hangs | remote in someone's hand the whole time (the operator's, if alone) |

Remote buttons are from the Go2 handheld-remote manual (V1.0); try L2+A (lie down) once at the start of the session with the robot standing still, so your fingers know it. Power: battery button = short press, then long press (on and off).

Also automatic: the SafeMove watchdog (no command for 0.5 s → stop), target lost 1 s → stop (only a slow search turn), person closer than 0.5 m → stop.

## V1: read-only (robot standing on its own, no commands)

- [ ] Robot booked, battery > 50 %, motors cool (sim2real: log temperatures; lie it down between runs)
- [ ] Network steps 1–4 above
- [ ] `python apps/record_go2.py --interface <if> --seconds 60` while two people walk in front of, beside and behind the robot (beside = what the camera can't see)
- [ ] Check: `frames.mp4` plays; `state.npz` has data; `cloud_*.npz` files exist (≈ 10 Hz)
- [ ] `python apps/demo_vision.py --source video:data/recordings/<…>/frames.mp4`: boxes OK? distances plausible?
- [ ] Gestures through the **Go2 camera** (the biggest open risk): `python apps/demo_gestures.py --source video:data/recordings/<…>/frames.mp4` on a clip where the boss shows every gesture from `docs/gestures.md` at 1.5, 2 and 3 m. Note which fire and from how far. Do the same while a second person waves in the background (their gestures must be ignored).
- [ ] `python apps/calibrate_distance.py --source go2 --interface <if> --name go2` (stand at 1, 2, 3 m)
- [ ] LiDAR: open a cloud and check the leg / waist slices (`docs/research/lidar.md` § first recording)
- [ ] The lab's 2D LiDAR on top: with the mentor, record its scan too (their SLAM tools: rosbag or similar) and note model, topic name and height above the floor → `lidar.plane_height_m`
- [ ] `run_pipeline --source go2 --robot mock --interface <if>`: printed commands make sense (walk away → positive vx)
- [ ] `--dry-run` with `--robot go2`: log shows `Move(...) [dry-run]`, robot does not move

## V2: on the stand (legs in the air)

- [ ] Mentor present and OK; robot on the stand, legs free
- [ ] Remote in the second person's hand; Ctrl+C and K ready
- [ ] `export GO2_ARMED=1`; run; read the printed limits aloud; type `ARM`
- [ ] Walk away from the camera → legs step forward; walk left → side-stepping left; stand still at 1.2 m → legs stop
- [ ] Each stop method 1–4 once; legs stop within ~0.5 s every time
- [ ] Hide from the camera → stop after 1 s, slow turn only
- [ ] Record everything (`--record experiments/<date>_V2`)

## V3: floor, low speed

- [ ] Empty area ≥ 6 × 4 m, tape course from `docs/test-protocol.md`, no bystanders inside
- [ ] Limits still ≤ 0.3–0.4 m/s (no raise without approval)
- [ ] Who stands where: **target person** in front; **kill-switch person** with the Unitree remote 2 m to the side, outside the path; **operator** at the laptop with K / Ctrl+C; **filmer** high up (chair / stairs) for the overhead video
- [ ] Order: behind straight ×3 → diagonal ×3 → side_left / side_right ×3 → track → full course → gesture-driven run
- [ ] After every run: lie the robot down (`9` habit from sim2real), note anything odd
- [ ] Copy `experiments/` and recordings off the robot laptop the same day

## Later (after V3 passes, owner's decision)

- [ ] Real dog sit / stand by gesture on the floor (✊ / 👍), robot stopped first
- [ ] Tricks: set `tricks_on_real_robot: true` in `configs/safety.yaml`, boss ≥ 1.5 m away, nobody else within 2 m

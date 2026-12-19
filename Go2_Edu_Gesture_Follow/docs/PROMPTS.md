# Prompt pack

Copy one prompt at a time into Claude (the Claude app with this folder connected, or Claude Code opened in this folder). Wait until it is done, run what it tells you, then tick it here.

Order matters: each prompt builds on the ones above it. Prompts 1–10 are gate **V0** (no robot needed) and can start today. Prompts 11–14 only **prepare** robot, LiDAR, belt and sim work and stop for your approval.

Who can take what if people join: A = vision (5, 6, 7), B = control (2, 3, 4), C = gestures + behaviour (6, 8), D = LiDAR + evaluation (10, 12). Prompt 1 is for everyone, together.

Tip: if a prompt's answer is too long, reply "one step at a time, wait for me after each step".

---

## Phase V0 — start today, no robot

### ☐ 1. Set up the repo (everyone, day 1)

```
Read CLAUDE.md, README.md and docs/APPROVALS.md in this folder first. Follow them for the whole session.

Task: create the project skeleton exactly as README.md § Structure describes, but only the empty package with placeholders — no real logic yet.
- pyproject.toml (package "companion" under src/, Python 3.11, ruff + pytest config), requirements/*.txt as listed, .gitignore (data/, third_party/, .venv*, experiments/*/raw), .gitattributes (* text=auto eol=lf).
- src/companion/interfaces.py: dataclasses Frame(image, t), Person(x, y, heading, confidence, track_id, t), Command(name, t), VelocityCmd(vx, vy, vyaw, t). Units in docstrings (metres, seconds, radians; robot frame x forward, y left).
- configs/default.yaml, modes.yaml, safety.yaml with sensible starting values and a comment on every value. safety.yaml: vx max 0.4, vy max 0.3, vyaw max 0.6, watchdog 0.5 s, min distance 0.5 m, lost-target stop 1.0 s.
- A config loader with validation, and one unit test that loads all configs.
- docs/DECISIONS.md with a first entry explaining the interface choice.

Then give me, one step at a time, the commands to create .venv-win in Windows PowerShell and install base + dev requirements, and to run pytest. Explain each command in one sentence. Stop after pytest passes.
```

### ☐ 2. Mock robot and the safety layer (owner writes safe_move)

```
Read CLAUDE.md. We are building src/companion/control/safe_move.py and src/companion/io/robots.py.

1. In robots.py write a Robot protocol (send(VelocityCmd), stop(), stand(), sit()) and MockRobot that just logs and stores commands with timestamps.
2. For safe_move.py: do NOT write it for me. Instead give me a short spec and the skeleton (class SafeMove with method names, docstrings, TODOs) for: clamping to safety.yaml limits, watchdog (no command for 0.5 s → stop), min-distance stop, lost-target stop, a kill() that latches until reset(). Then write the unit tests in tests/unit/test_safe_move.py first (test-driven), covering every rule and edge cases (negative speeds, NaN, burst of commands, watchdog timing with a fake clock).
3. Tell me how to run the tests, and wait. I will write the code until the tests pass. Then review my code and point out problems without rewriting it.
```

### ☐ 3. The 2D simulator

```
Read CLAUDE.md. Build src/companion/sim/world2d.py, src/companion/sim/scenarios.py, and apps/run_sim2d.py.

- World2D: a person (point + heading) and a Go2 modelled as a holonomic robot that accepts VelocityCmd (vx, vy, vyaw) with a first-order lag (time constant in config) and a small command delay, so it behaves a bit like a real robot. Fixed time step 0.02 s.
- Sim2DRobot in io/robots.py that implements the Robot protocol on top of World2D.
- The sim can also act as a fake perception source: it outputs Person messages in the robot frame, with configurable noise, delay, dropouts and a camera field of view of about 120° (person outside the FOV → no detection), so we can see why side-following needs LiDAR.
- Scenarios: straight walk, 90° turn, stop-and-go, U-turn, a second person crossing, a 2 s occlusion, walking faster than the robot's cap.
- Top-down live view (pygame or matplotlib) showing person, robot, FOV cone, target point, and the command arrows. Option --headless for tests.
Add tests/scenarios/ with one smoke test per scenario (runs headless, no crash). Explain how World2D works in 5 sentences when done.
```

### ☐ 4. Follow controller for every mode (owner writes the controller)

```
Read CLAUDE.md. The follow controller lives in src/companion/control/follow_controller.py and I write it myself.

1. Explain, with a small diagram in text, how a target offset (dx, dy in the person's frame from configs/modes.yaml) turns into vx, vy, vyaw for: track (turn only), behind, diagonal, side_left, side_right. Include how to handle the person's heading and why a deadband and rate limits help.
2. Give me the skeleton with TODOs and write the tests: unit tests for the math, and scenario tests in tests/scenarios/ that run each mode in the 2D sim and assert: mean distance error < 0.3 m on the straight walk, robot never closer than min distance, robot stops within 1 s of the target being lost.
3. Write src/companion/eval/metrics.py and apps/evaluate.py to compute distance error, time-in-position, min distance and command smoothness from a run log, and save plots into experiments/<run>/.
Wait for me to write the controller, then review it.
```

### ☐ 5. Vision: person detection, tracking and distance

```
Read CLAUDE.md. Build the perception chain for the camera, on webcam and video files only.

- perception/detector.py: ultralytics YOLO (start with a small pretrained model; also try the -pose variant and use shoulder/hip keypoints to estimate which way the person faces). Return person boxes + keypoints.
- perception/tracker.py: ByteTrack via ultralytics (or BoxMOT), plus target lock: the person nearest the image centre when lock() is called, or later the one who makes the "lock" gesture.
- perception/distance.py: distance from box height using a pinhole model, and apps/calibrate_distance.py that asks me to stand at 1, 2, 3 m and fits the constant. Bearing from the box centre and the camera horizontal FOV in config (Go2 front camera ≈ 120°, webcam different — keep both in config).
- Output Person messages in the robot frame.
- apps/demo_vision.py --source webcam|video:<path> showing boxes, IDs, the locked target, distance, bearing, and FPS.
- io/sources.py: WebcamSource, VideoSource. Go2CameraSource as a stub only that raises NotImplementedError with a note "gate V1".
- tests/integration/: run the chain on a short video in data/clips/ (tell me what clip to record with my phone: me walking towards/away/sideways, a friend crossing).
Report the FPS on my laptop and what model size you recommend.
```

### ☐ 6. Gestures

```
Read CLAUDE.md. Build gestures/recognizer.py, gestures/mapping.py and apps/demo_gestures.py with MediaPipe Gesture Recognizer (pretrained model, download it into data/models/ and document the source).

- Map gestures to Commands: Open_Palm → stop, Thumb_Up → follow, Closed_Fist → sit, Victory → stand, Pointing_Up → lock_target. Put the mapping in configs/default.yaml so we can change it.
- Debounce: a gesture must be held for 0.6 s (config) before a Command fires, and the same Command can't repeat for 2 s. "stop" fires fastest (0.3 s).
- Only accept gestures from the locked target person's box when a target exists (crop the hand search to that person).
- apps/demo_gestures.py shows landmarks, the raw gesture, hold progress bar, and the fired Command.
- apps/eval_gestures.py: runs on labelled clips in data/clips/gestures/<label>/*.mp4 and prints accuracy, false triggers per minute and latency per gesture. Tell me exactly how to record and name those clips.
- Unit tests for the debounce logic with a fake clock.
```

### ☐ 7. Re-identification

```
Read CLAUDE.md. Add perception/reid.py so the robot keeps the same person after occlusion or when someone crosses.

- Use a pretrained re-ID model through BoxMOT (or OSNet via torchreid). Store an appearance gallery of the locked target (update slowly, only on confident frames).
- When the target track is lost, match new tracks against the gallery; re-lock only above a threshold, otherwise stay in LOST.
- Add a crossing test: tests/integration/test_reid_crossing.py on a clip of two people crossing (tell me how to record it). Report ID-switch count with and without re-ID.
- Measure the FPS cost and tell me if we should run re-ID every frame or every N frames.
```

### ☐ 8. Behaviour manager

```
Read CLAUDE.md. Build behaviour/state_machine.py.

States: IDLE, LOCKING, FOLLOW (with sub-mode behind/diagonal/side_left/side_right/track), LOST, STOPPED, SITTING. Inputs: Commands from gestures, keyboard, and perception events (target lost/found). Output: current mode and side for the controller, plus stand/sit actions.
- Draw the state diagram as Mermaid in docs/state_machine.md.
- Keyboard fallback for every command (so we can test without gestures and as a backup on robot day).
- Pointing left/right switches side when in side mode (if MediaPipe pose can tell left vs right arm; otherwise use keyboard for now and note it).
- Unit tests for every transition, including "stop always wins".
```

### ☐ 9. First full combo: me + webcam → simulated dog  (the demo to show people)

```
Read CLAUDE.md. Build apps/run_pipeline.py that wires everything: --source webcam|video:<path>, --robot mock|sim2d, --mode, --record.

- Webcam → detector/tracker/distance → Person; gestures → Command → state machine → mode; follow_controller → safe_move → Sim2DRobot.
- Split window: camera view with overlays on the left, 2D sim top-down view on the right, where the "person" in the sim is driven by MY measured position from the webcam. So when I walk left/right and closer/further in front of the laptop, the sim dog follows me in the chosen mode, and my gestures switch modes.
- Run perception and control in separate threads with the latest-message pattern (never a growing queue). Log end-to-end latency (frame time → command time) for every command.
- --record saves frames + all messages, and apps/replay.py replays a recording through the same pipeline, so we can debug without me standing there.
Then write a 1-minute demo script I can follow to record a screen video for the team.
```

### ☐ 10. Evaluation and test protocol

```
Read CLAUDE.md. Write docs/test-protocol.md and finish the eval tools.

- One test course used for every mode and for Unitree's built-in ISS side-follow: straight 10 m, 90° turn, stop-and-go, doorway, second person crossing. Draw it as a simple ASCII map with tape marks.
- Metrics per run: success (no takeover, no lost target > 2 s), mean/95% distance error vs the mode's target offset, min distance, end-to-end latency, gesture accuracy and false triggers. How each is measured on the real robot (our logs + a phone video from above or a tape-measure method).
- apps/evaluate.py produces experiments/<run>/metrics.md and plots; apps/compare_runs.py makes one table across runs/modes.
- A results table template for the final report.
```

---

## Prepare only — stop for approval

### ☐ 11. Go2 adapters and robot-day kit  (prepare V1–V3, don't run)

```
Read CLAUDE.md and docs/APPROVALS.md. Prepare, but do NOT run, everything for the real robot. This code runs later in .venv-wsl or on the lab Ubuntu machine.

- io/sources.py Go2CameraSource using unitree_sdk2_python VideoClient (JPEG → numpy).
- io/robots.py Go2Robot using SportClient: Move, StopMove, StandUp, StandDown/Sit; respect the triple lock from CLAUDE.md §2 (--robot go2, GO2_ARMED=1, typed ARM). Add a --dry-run that connects and prints but never moves.
- apps/record_go2.py (V1): record camera frames, SportModeState and, if possible, the L1 point cloud to data/recordings/<date>/.
- docs/robot-day.md: checklist per gate (V1 read-only, V2 on stand, V3 floor), the network-interface setup, how to stop the robot three different ways, who stands where, what to record, and a test order that reuses the sim2d scenarios.
- Reference our existing sim2real notes on DDS problems (~/go2-sim2real docs, troubleshooting T-08, T-14) instead of re-solving them.
When done, list what needs my approval and in which order. Do not connect to any robot.
```

### ☐ 12. LiDAR side-follow  (prepare; needs V1 recordings)

```
Read CLAUDE.md. Prepare LiDAR person tracking for true side-following. No robot access: work with public data and synthetic clouds until we have our own V1 recording.

- perception/lidar_people.py: take a point cloud (N×3, robot frame), cut a horizontal slice at leg height and at waist height, convert to a 2D 360° scan, and detect person candidates: (a) simple clustering baseline, (b) DR-SPAAM pretrained (clone into third_party/, document setup).
- perception/fusion.py: associate LiDAR candidates with the camera's locked target while the person is in the camera FOV, then keep tracking them with LiDAR + a Kalman filter when they leave the FOV (beside the robot). Output Person with a source flag.
- Extend the 2D sim: a fake LiDAR that sees 360° with noise, so the side modes can be tested end-to-end in sim2d.
- tests: synthetic clouds with 1–3 people, the target walking from front to beside the robot.
- A short note docs/research/lidar.md: what we expect from the L1 at leg height and what to check in the first recording.
```

### ☐ 13. Belt (ISS) baseline and UWB plan  (prepare V4/V5)

```
Read CLAUDE.md. Prepare the comparison with Unitree's built-in ISS side-follow and a fallback plan.

- docs/iss-baseline.md: how to check if the lab has the Go2 companion remote, how to enable side-following in the Unitree Go app, how to wear it, its limits from the manual, and how to run our test course with it and measure the same metrics (phone video + tape, since we may not get its data through the SDK). Mark the open question: can the SDK read anything from ISS?
- docs/research/uwb.md: a DIY alternative (2+ DWM1001 anchors on the robot, 1 tag on the person), parts list with links, ROS 2 driver options, the geometry (why 2 anchors give a front/back ambiguity and how the camera resolves it), effort estimate. No ordering — gate V5.
```

### ☐ 14. Realistic simulation (optional, research first)

```
Read CLAUDE.md. Research only, no installs: how could we test the follower in a physics sim with a walking Go2 instead of our 2D sim?

Facts to start from: unitree_mujoco only simulates low-level messages (LowCmd/LowState/SportModeState), so SportClient high-level commands don't work there. We already have rl_sar running a Go2 walking policy in MuJoCo in WSL (~/go2-part-b/rl_sar), driven by keyboard velocity steps.

Compare options in docs/research/sim.md: (a) feed our VelocityCmd into rl_sar's command input instead of the keyboard, plus a moving "person" body and a rendered camera in MuJoCo; (b) the community Gazebo/CHAMP Go2 follow setups; (c) Isaac Sim. For each: what it adds over sim2d, setup effort, risks on my laptop. Recommend one or "not worth it before the holidays". Wait for my decision.
```

---

## Any time

### Unstick
```
Read CLAUDE.md. I'm stuck: <paste the error or describe what happens>. I ran: <command>. Expected: <what>. Go step by step: first explain what the error means, then the most likely cause, then one fix to try. Wait for my result before the next idea.
```

### Daily wrap-up
```
Read CLAUDE.md. Summarise today's work from git log and changed files: what works now, which rung of the testing ladder each module reached, open problems, and the next 3 tasks. Append it to docs/progress.md with today's date. Keep it under 15 lines.
```

### Teach me
```
Read CLAUDE.md. Explain <file or concept> to me like a teammate: what it does, why it's built this way, and one thing I could change to see the effect. Then ask me one question to check I understood.
```

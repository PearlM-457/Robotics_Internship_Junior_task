# Go2 Companion — gesture-controlled person following for the Unitree Go2

A Unitree **Go2 EDU** that follows a person (behind, diagonally or beside them) and reacts to
hand gestures, without a cable: a camera rides on the robot, the robot's onboard Jetson sends
pictures and LiDAR over Wi-Fi to a laptop, the laptop decides what to do, and the Jetson
passes high-level commands back to Unitree's own walking controller.

No low-level motor control, no custom walking policy, no firmware changes. Everything goes
through Unitree's sport mode (`Move`, `StopMove`, `StandUp`, `StandDown`, …), so the robot
keeps its own balance and fall protection the whole time.

> Built during a junior robotics internship (Nov–Dec 2026) and tested on a real Go2 EDU.
> It is a research prototype, not a product. Read [Safety](#safety) before running anything
> on a robot.

**How to read the code blocks.** Every block starts with a comment saying **where** to type
it:

| Label | Means |
|---|---|
| `# [Windows PowerShell]` | a PowerShell window on Windows, in the project folder, `(.venv-win)` active |
| `# [WSL]` | an Ubuntu (WSL2) terminal on Windows, in the project folder, `(.venv-wsl)` active |
| `# [Linux]` / `# [macOS]` | a normal terminal on that system, project venv active |
| `# [Laptop]` | whichever of the above you use for the main program |
| `# [Jetson]` | a terminal logged into the robot's Jetson with `ssh` |

---

## Contents

1. [What it does](#what-it-does)
2. [How it works](#how-it-works)
3. [Hardware](#hardware)
4. [Which computer setup? (Windows / Ubuntu / macOS)](#which-computer-setup)
5. [Software versions](#software-versions)
6. [Repository layout](#repository-layout)
7. [Install](#install)
8. [Try it without a robot](#try-it-without-a-robot)
9. [Run it on a real Go2](#run-it-on-a-real-go2)
10. [Gestures](#gestures)
11. [Follow modes](#follow-modes)
12. [Configuration](#configuration)
13. [Safety](#safety)
14. [Recording and analysis](#recording-and-analysis)
15. [Results so far](#results-so-far)
16. [Known limitations](#known-limitations)
17. [Troubleshooting](#troubleshooting)
18. [Roadmap](#roadmap)
19. [Credits and licence](#credits-and-licence)

---

## What it does

| You show | The robot |
|---|---|
| ☝️ index finger up (or Unitree's "Forward" bent hand) | locks onto you and follows 1.2 m behind |
| ✋ open palm | stops |
| ✌️ two fingers, left / right hand | follows diagonally on that side |
| left / right arm straight out | walks beside you on that side |
| ✊ fist | lies down |
| 👍 thumb up | stands up |
| 🤟 "I love you" sign | Unitree's heart move |
| 🙏 palms together | waves a paw (Unitree's "Hello") |
| 🖼 finger frame (two L-shapes) | takes 3 photos, saved on the laptop only |
| 👎 thumb down | walks back up to 1 m, **only if a LiDAR sees behind the robot** (refused otherwise) |

Also:

- **It follows *you*.** The first person who gives a follow gesture becomes "the boss"; other
  people's gestures are ignored, and it recognises the boss again after a short occlusion.
- **Camera + LiDAR fusion.** The camera decides *who* the target is; the Go2's built-in L1
  LiDAR says *exactly where* they are.
- **Layered safety.** Speed caps and watchdogs on both the laptop and the robot side, a
  two-step arming procedure, "stop if the target is lost", "never closer than 0.75 m".
- **Two simulators** for working without a robot: a fast 2D sim and a 3D MuJoCo Go2.
- **Every run can be recorded** (video, decisions, commands, robot speed) and turned into a
  captioned "story" video.

---

## How it works

```
 Go2 EDU                                             Laptop
 ┌──────────────────────────────────────┐            ┌───────────────────────────────────────────┐
 │ RealSense ─USB─► Jetson Orin NX      │            │ person detector (YOLO11n-pose, ONNX)       │
 │                  camera_sender.py ───┼── Wi-Fi ──►│ + tracker + re-ID + distance               │
 │ L1 LiDAR ──────► lidar_sender.py ────┼── Wi-Fi ──►│ fusion: camera = who, LiDAR = where         │
 │                                      │            │ gestures: MediaPipe + rules + own model     │
 │                  command_relay.py ◄──┼── Wi-Fi ───│ state machine → follow controller →         │
 │                     │  (watchdog)    │            │   safe_move (speed caps, watchdog)          │
 │                     ▼                │            └───────────────────────────────────────────┘
 │ Unitree sport mode (walking, balance)│
 └──────────────────────────────────────┘
```

**Why the Jetson relays.** Unitree's SDK talks DDS, and the Go2 only offers it on its
*wired* internal network (`192.168.123.x`); it does not come through the robot's Wi-Fi. The
Jetson sits on that internal network, so it can talk to the robot and to the laptop.

**Why the thinking runs on the laptop.** It keeps the Jetson untouched: it only needs its
preinstalled Python 3.8 + OpenCV and Unitree's Python SDK. (Moving the thinking onto the
Jetson is on the [roadmap](#roadmap).)

**One pipeline for everything.** All modules talk only through four small types in
`src/companion/interfaces.py` (`Frame`, `Person`, `Command`, `VelocityCmd`). The mock robot,
the 2D sim, the 3D sim and the real Go2 run exactly the same code.

There is also a **wired option** (laptop cable → robot), see
[Run it on a real Go2](#run-it-on-a-real-go2).

---

## Hardware

| Part | What we used | Notes / alternatives |
|---|---|---|
| Robot | Unitree **Go2 EDU**, with the expansion dock (Jetson Orin NX 16 GB, JetPack 5.1.1, Ubuntu 20.04) | Go2 AIR/PRO have no Jetson and no SDK: not supported |
| Camera | Intel **RealSense** (only its colour picture is used), on a bracket on the robot's head, USB into the dock | **No RealSense driver/librealsense needed**: the colour stream is a normal USB (UVC) camera. Any USB colour webcam works the same way. The Go2's built-in head camera is supported in code (`--source go2`) but gave only black pictures on our robot |
| Front LiDAR | the Go2's built-in **L1** | nothing to install; read through Unitree's SDK (`rt/utlidar/cloud_deskewed`) |
| Rear LiDAR | not yet; needed for 👎 back-up | e.g. a 2D 360° scanner (we plan a 3irobotix Delta-2A) on the robot's back |
| Jetson Wi-Fi | the USB Wi-Fi stick in the dock (Realtek RTL8188EU, 2.4 GHz) | it works but drops out sometimes, see [Troubleshooting](#troubleshooting) |
| Laptop | Windows 11, ordinary CPU, no GPU | Ubuntu and macOS also possible, see the next section |
| Cable option | USB-Ethernet adapter into the dock's RJ45 port | any Ethernet port |
| Remote control | the Go2 remote, always in someone's hand | see [Safety](#safety) for the stop buttons |

---

## Which computer setup?

What you need depends on **how** you connect to the robot.

| | Wi-Fi via the Jetson (recommended) | Cable to the robot |
|---|---|---|
| Laptop needs Unitree's SDK? | **No.** The laptop only exchanges pictures, LiDAR points and commands with the Jetson over plain network connections | **Yes** (`cyclonedds 0.10.2` + `unitree_sdk2py`, Linux only) |
| **Windows** | We ran the program in WSL; it should also run directly in Windows (`.venv-win`), because this path doesn't use the SDK (not yet tested on the robot) | WSL2 Ubuntu (`.venv-wsl`) with mirrored networking. Webcams only work in Windows, so a laptop camera needs `apps/camera_bridge.py` |
| **Ubuntu 22.04 / 24.04** | one venv for everything | one venv for everything; easiest setup of all |
| **macOS** | should work (Python 3.11/3.12, Apple Silicon fine); not tested | not supported (Unitree's SDK is Linux-only); use a Linux VM or the Wi-Fi option |

Simulators, webcam demos and tests run on all three systems. The `.venv-win` / `.venv-wsl`
split in this README only exists because Windows webcams aren't visible inside WSL.

---

## Software versions

The versions we actually ran (December 2026). Newer ones will most likely work.

**Laptop, Windows (`.venv-win`):** Python 3.12.10 · numpy 2.5.5 · opencv-python 5.1.0 ·
mediapipe 1.3.0 · onnxruntime 1.32.0 · mujoco 4.1.0 · pygame 2.6.1 · pyyaml 6.0.4 ·
pytest 9.2.0 · ruff 0.17.6 · matplotlib 3.11.2

**Laptop, WSL2 Ubuntu 24.04 (`.venv-wsl`):** Python 3.12.3 · **cyclonedds 0.10.2 (exactly
this version, Unitree's SDK needs it)** · unitree_sdk2py 1.0.1 (from
[GitHub](https://github.com/unitreerobotics/unitree_sdk2_python), not on PyPI) ·
mediapipe 1.4.0 · onnxruntime 1.32.0 · opencv-python 5.1.0 · pygame 2.6.1 · mujoco 4.2.0

**Jetson on the robot:** Ubuntu 20.04 · JetPack 5.1.1 · Python 3.8 · OpenCV 4.1.1
(preinstalled) · plus, in a private venv: cyclonedds 0.10.2 and unitree_sdk2py

**Models**

| File | Does | Where it comes from |
|---|---|---|
| `data/models/yolo11n-pose.onnx` | finds people + 17 body points | **in the repo** (Ultralytics YOLO11n-pose exported to ONNX, AGPL-3.0) |
| `data/models/hand_shapes.npz` | recognises Unitree's "Forward" hand | **in the repo** (our own small model, `apps/train_hand_shapes.py`) |
| `data/models/gesture_recognizer.task` | hand gestures | **downloaded automatically** by `python apps/setup_models.py` (Google MediaPipe) |

---

## Repository layout

```
├── apps/            everything you run (each has --help and examples at the top)
├── src/companion/
│   ├── interfaces.py   Frame, Person, Command, VelocityCmd: the contract between modules
│   ├── perception/     person detector, tracker, re-ID, distance, LiDAR people, fusion
│   ├── gestures/       MediaPipe wrapper, rule-based gestures, hand-shape model, debouncer
│   ├── behaviour/      state machine (IDLE, LOCKING, FOLLOW, STOPPED, LOST, SITTING, …)
│   ├── control/        follow_controller (where to walk), safe_move (limits, watchdog)
│   ├── io/             cameras, network camera/LiDAR, Go2 SDK and relay client, photos
│   ├── sim/            2D world, 3D MuJoCo world, scenarios
│   └── eval/           metrics, story captions
├── tools/jetson/    the 4 small programs that run ON the robot's Jetson (Python 3.8)
├── configs/         default.yaml, modes.yaml, safety.yaml, calibration.yaml
├── requirements/    base, vision, sim3d, robot, dev
├── tests/           ~270 unit, integration and scenario tests
├── docs/            gestures, safety, state machine, decisions, test protocol, future work
└── data/models/     the models (photos and recordings in data/ are never committed)
```

---

## Install

### Step 1. Get the code

```bash
# [Windows PowerShell] / [Linux] / [macOS]   (needs git: https://git-scm.com)
git clone https://github.com/PearlM-457/Robotics_Internship_Junior_task.git
cd Robotics_Internship_Junior_task/Go2_Edu_Gesture_Follow   # this project lives in this folder
```

On Windows, clone to a short path such as `C:\Robotics_Internship_Junior_task`. WSL then sees
the same folder as `/mnt/c/Robotics_Internship_Junior_task/Go2_Edu_Gesture_Follow`. All commands below are
run **inside `Go2_Edu_Gesture_Follow`**.

To get later updates: `git pull` in the same folder.

### Step 2a. Windows: the `.venv-win` environment

Install Python 3.12 from python.org (tick "Add to PATH"), then:

```powershell
# [Windows PowerShell], in the project folder
py -3.12 -m venv .venv-win                  # creates the environment
.\.venv-win\Scripts\Activate.ps1            # turns it on: (.venv-win) appears
pip install -r requirements/vision.txt -r requirements/sim3d.txt -r requirements/dev.txt
pip install -e .                            # makes our package importable
python apps/setup_models.py                 # downloads the gesture model, checks the others
python apps/setup_go2_sim.py                # 3D Go2 model + walking policy (~30 MB), once
pytest -q                                   # should end with "... passed"
python apps/preflight.py                    # checks everything; ends with ALL GOOD
```

If PowerShell refuses `Activate.ps1`: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then try again.

### Step 2b. Ubuntu or macOS: one environment

```bash
# [Linux] / [macOS], in the project folder   (Ubuntu: sudo apt install python3-venv first)
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements/vision.txt -r requirements/sim3d.txt -r requirements/dev.txt
pip install -e .
python apps/setup_models.py
python apps/setup_go2_sim.py
pytest -q
```

On Ubuntu, if you also want the **cable** option, add the robot packages (Step 2c) to the
same environment.

### Step 2c. Robot packages (cable option only; WSL or Ubuntu)

```bash
# [WSL] or [Linux], in the project folder
python3.12 -m venv .venv-wsl                # WSL only; on Ubuntu use the venv from 2b
source .venv-wsl/bin/activate
pip install -r requirements/robot.txt       # cyclonedds 0.10.2, mediapipe, pygame, onnxruntime
git clone https://github.com/unitreerobotics/unitree_sdk2_python.git third_party/unitree_sdk2_python
pip install -e third_party/unitree_sdk2_python
pip install -e .
python apps/check_robot_setup.py            # checks SDK, models, safety lock; sends nothing
```

WSL networking for the cable: create `C:\Users\<you>\.wslconfig` with

```ini
[wsl2]
networkingMode=mirrored
```

then run `wsl --shutdown` in PowerShell and open WSL again.

### Step 3. The Jetson (Wi-Fi option)

Once per robot. You need the Jetson's address and login (ask whoever looks after the robot;
on the cable it is usually `192.168.123.18`, user `unitree`).

**Find the Jetson on Wi-Fi** (the robot's Wi-Fi stick must already be connected to your
network). Replace `192.168.50` with the start of your own address:

```bash
# [WSL] / [Linux] / [macOS]: lists every address that accepts ssh
for i in $(seq 1 254); do (timeout 0.3 bash -c "</dev/tcp/192.168.50.$i/22" 2>/dev/null && echo "ssh open: 192.168.50.$i") & done 2>/dev/null; wait
```

**Prepare it:**

```bash
# [Jetson]   (log in first: ssh unitree@<jetson-ip>)
mkdir -p ~/companion && cd ~/companion
python3 -m venv --system-site-packages venv       # private env; keeps the Jetson's OpenCV
source venv/bin/activate                          # (venv) appears
pip install -U pip
pip install cyclonedds==0.10.2
pip install --no-deps git+https://github.com/unitreerobotics/unitree_sdk2_python.git
python3 -c "import unitree_sdk2py; print('SDK ok')"
```

**Copy our four Jetson programs** (from the laptop, project folder):

```bash
# [WSL] / [Linux] / [macOS]   (Windows PowerShell has scp too)
scp tools/jetson/*.py unitree@<jetson-ip>:~/companion/
```

> **Don't** run `apt upgrade`, `dist-upgrade` or reflash the Jetson: that can overwrite
> Unitree's preinstalled software. Everything above stays inside `~/companion`.

---

## Try it without a robot

Each of these is a separate small test. Start at the top: each one adds a piece.

```powershell
# [Windows PowerShell] / [Linux] / [macOS]
python apps/run_sim2d.py --scenario straight --mode behind
```
**2D sim:** a scripted person walks a fixed path and a dot-dog follows. No camera. Tests the
following logic alone. Keys 1–5 switch the follow mode.

```powershell
python apps/run_sim3d.py --scenario turn90 --mode diagonal
```
**3D sim:** the same scripted walk, but with a realistic 3D Go2 that really walks (MuJoCo).

```powershell
python apps/demo_vision.py --source webcam
```
**Camera only:** finds you, gives you an ID, estimates your distance. No robot, no gestures.

```powershell
python apps/demo_gestures.py
```
**Gestures only:** shows what each hand sign is read as and which command it would fire.

```powershell
python apps/run_pipeline.py --source webcam --robot sim3d --lidar --dog-start 1.5
```
**Everything together:** *you* (on the webcam) are the person; the 3D dog follows you and
obeys your gestures. `--lidar` gives the sim dog a LiDAR, `--dog-start 1.5` starts it 1.5 m
behind you so you can stay at your desk. This is the best rehearsal before a robot day.

Wrong camera? `python apps/list_cameras.py`, then `--source webcam:<number>`.
Infrared (face-login) cameras are skipped automatically.

---

## Run it on a real Go2

Go through the stages **in order**. Never skip the ones where nothing moves.

| Stage | What happens | Robot moves? |
|---|---|---|
| 1 | read-only: record camera / LiDAR / robot state | no |
| 2 | full program with `--robot mock`: commands are only printed | no |
| 3 | relay without `--arm`: commands reach the Jetson and are printed there | no |
| 4 | armed, slow (`--max-speed 0.15`, then 0.3), remote in someone's hand | **yes** |

### Option A: Wi-Fi via the Jetson (no cable, recommended)

You need **4 terminals**. Tip: rename the tabs (right-click → Rename) so you don't mix them up.

**Terminal 1, CAMERA:**

```bash
# [Jetson]
cd ~/companion
python3 camera_sender.py --list         # once: prints which /dev/videoN is the colour camera
python3 camera_sender.py --device 4     # use your number; leave it running
```

**Terminal 2, LIDAR:**

```bash
# [Jetson]
cd ~/companion && source venv/bin/activate
python3 lidar_sender.py                 # must print: LiDAR frame: '...odom...'; leave it running
```

**Terminal 3, RELAY** (the only path to the robot's legs):

```bash
# [Jetson]
cd ~/companion && source venv/bin/activate
python3 command_relay.py                # stage 3: DRY RUN, only prints
python3 command_relay.py --arm          # stage 4: asks you to type ARM
```

**Terminal 4, PROGRAM:**

```bash
# [Laptop]   stage 2: nothing reaches the robot
python apps/run_pipeline.py --source net:<jetson-ip>:5005 --camera-name webcam:3 \
    --robot mock --lidar-net <jetson-ip> --record experiments/test1

# [Laptop]   stages 3-4: the real robot. Type ARM when asked.
GO2_ARMED=1 python apps/run_pipeline.py --source net:<jetson-ip>:5005 --camera-name webcam:3 \
    --robot go2 --interface relay:<jetson-ip> --max-speed 0.3 \
    --lidar-net <jetson-ip> --record experiments/run1
```

In Windows PowerShell, write `$env:GO2_ARMED=1` on its own line first and leave
`GO2_ARMED=1` out of the command.

**Distance calibration.** Once per camera mounting, in **Terminal 4**, with CAMERA running,
the robot standing still and nothing armed:

```bash
# [Laptop]
python apps/calibrate_distance.py --source net:<jetson-ip>:5005 --name webcam:3 --distances 2 3 4
```

Stand at each distance (measured from the camera), whole body in view. It refuses samples
where your head or feet are cut off. It saves to `configs/calibration.yaml`.

`--camera-name webcam:3` only says *which calibration entry* to use. Keep the same name in
the calibration and in the program.

### Option B: cable (simplest, robot tethered)

Plug the laptop into the dock's RJ45 port. Give the laptop's Ethernet adapter the static
address `192.168.123.222`, mask `255.255.255.0` (Windows: Settings → Network → Ethernet →
IP assignment → Manual). In WSL, use mirrored networking (Install, Step 2c).

```bash
# [WSL] / [Linux]
ip -br addr                     # find the adapter with 192.168.123.222, e.g. eth1
ping -c 3 192.168.123.161       # the robot must answer
python apps/record_go2.py --interface eth1 --seconds 10                       # stage 1
python apps/run_pipeline.py --source go2 --robot mock --interface eth1        # stage 2
GO2_ARMED=1 python apps/run_pipeline.py --source go2 --robot go2 --interface eth1 --max-speed 0.15
```

With a USB camera on the laptop (because the Go2's own camera is black), run
`python apps/camera_bridge.py --source webcam:<n>` in **Windows PowerShell**, and use
`--source net:5005` in WSL.

### Ending a session

`Q` in the program window → `Ctrl+C` in RELAY (it stops the robot and prints its log path) →
`Ctrl+C` in CAMERA and LIDAR → remote **L2+A** (lies down) → power off.

---

## Gestures

Full cheat sheet with tips: [`docs/gestures.md`](docs/gestures.md).

- Hold a gesture still for about 1 s (stop: 0.3 s). Random movements don't trigger anything.
- Only **the boss's** gestures count.
- One-hand gestures work at 2–3 m; two-hand gestures (🙏 🖼) at ~1.5–2 m. Too close is as
  bad as too far. Tricks need ≥ 1.5 m.
- The window shows the hands found ("hands seen: 1/2") and why a gesture was ignored
  (e.g. "lying down – show thumb up first").
- **Keyboard backup**, click the program window first: `SPACE` stop · `T` stand · `S` lie down ·
  `F` follow · `L` lock · `Q` quit (all keys: [`docs/gestures.md`](docs/gestures.md)).

**Changing which gesture does what:** `configs/default.yaml` → `gestures.mapping`, one line
per gesture (`Thumb_Down: back_up` means 👎 = back up). Edit, save, restart the program.

---

## Follow modes

Where the robot stays, relative to you (`configs/modes.yaml`):

| Mode | Where the robot stays | Switch with |
|---|---|---|
| `behind` | 1.2 m behind you; it simply keeps that distance on the line to you | ☝️ or key 2 |
| `diagonal` | 0.9 m behind, 0.6 m to your right | ✌️ right hand, key 3 |
| `diagonal_left` | same, on your left | ✌️ left hand, key 6 |
| `side_left` / `side_right` | beside you | arm out, keys 4 / 5 |
| `track` | **doesn't walk**: stays on the spot and turns to keep facing you (like a camera on a tripod). Good for a first test | key 1 |

When you turn round to face the robot, it keeps its distance in front of you instead of
trying to walk around you.

---

## Configuration

| File | Contains | Change it? |
|---|---|---|
| `configs/safety.yaml` | speed caps (0.4 m/s), watchdog (0.5 s), minimum distance (0.5 m), tricks on/off | only deliberately, never to raise limits casually |
| `configs/modes.yaml` | follow positions, controller gains, smoothing | yes, try in the sim first |
| `configs/default.yaml` | camera, models, gesture mapping and thresholds, photos | yes |
| `configs/calibration.yaml` | distance calibration per camera | written by `calibrate_distance.py` |

---

## Safety

More detail: [`docs/safety.md`](docs/safety.md).

**The remote control is the real safety system.** Someone holds it during every moving test.

- **L2+A** makes the robot **lie down in a controlled way**. This is what we used to stop and
  park it.
- **L2+B** is **damping**: the motors go soft and the robot sinks to the floor. It is the
  emergency stop, but abrupt, so use it only when L2+A isn't enough.

What the software adds:

- **Arming, twice.** Laptop: `--robot go2` + `GO2_ARMED=1` + type `ARM`. Jetson: relay with
  `--arm` + type `ARM`. Anything less and nothing moves.
- **Speed caps, twice.** `safe_move` on the laptop (`safety.yaml`; `--max-speed` can only
  lower it) and a hard 0.3 m/s cap inside the relay.
- **Watchdogs, twice.** No new command for 0.5 s → the laptop sends stop. No heartbeat from
  the laptop for 0.5 s (Wi-Fi drop, crash) → the relay stops the robot by itself.
- **Person lost for 1 s → stop. Never closer than 0.75 m.** No camera pictures → the window
  says so and the robot stops.
- **Only high-level commands** reach the robot (Move, StopMove, StandUp, StandDown,
  BalanceStand, Heart, Hello). No joint or torque control is possible through this code.
- **No walking backwards without a rear LiDAR.** The Go2's L1 can't see behind the robot.
- **Unitree's own gesture mode off** in the app while our program runs.

---

## Recording and analysis

Add `--record experiments/<name>` to `run_pipeline.py` (Terminal 4 / the program terminal).
It writes, **on the laptop**:

| File | Contains |
|---|---|
| `frames.mp4` | the camera video the program saw |
| `frames.jsonl` | the time of every picture |
| `events.jsonl` | per picture: state, gesture, target position, command sent, picture age, LiDAR use. Text only |

An existing folder is never overwritten: `_2`, `_3`, … is used instead. Videos and photos are
in `.gitignore`, so they never end up on GitHub. The text logs of our own robot runs **are**
in the repo (`experiments/*/events.jsonl`, `frames.jsonl`, and the relay logs
`data/relay_*.csv`), so you can analyse them without a robot:
`python apps/relay_report.py data/relay_2026-12-18_225535.csv`.

```bash
# [Laptop], after a run
python apps/make_story.py experiments/run1            # story.mp4 + story.txt: the run with captions
python apps/replay.py experiments/run1 --robot sim2d  # replay a real run in the 2D sim
python apps/compare_commands.py experiments/a experiments/b   # compare two runs
python apps/evaluate.py experiments/<sim run>          # metrics + plots for sim runs

# the relay's own log (commanded vs measured robot speed), copied from the Jetson:
scp "unitree@<jetson-ip>:~/companion/logs/relay_*.csv" data/
python apps/relay_report.py data/relay_<date>.csv
```

---

## Results so far

Real Go2 EDU, small indoor lab, Wi-Fi setup, 18 Dec 2026 (one 22-minute run plus shorter ones):

| What | Result |
|---|---|
| Gestures that worked on the real robot | follow, stop, diagonal left/right, side, lie down, stand up, heart, hello, photo |
| Our "Forward" hand model | 99.3 % right on unseen recordings, 0 false "forward" |
| Pictures processed | 3.5–4 per second; a picture is ~0.3 s old when it is used |
| Speed limit for the run | 0.3 m/s |
| Speed asked while following | 0.28 m/s on average |
| Speed the robot actually walked | **0.10 m/s on average** (about ⅓; small room, many stops and turns; still being investigated) |
| Robot's reaction time to a command | 0.1–0.2 s |
| Wi-Fi drop | robot stopped within 0.5 s every time (relay watchdog) |
| L1 LiDAR | sees obstacles in front (a table at 0.6 m); sees nothing behind the robot's body |

Simulation results: [`docs/results_2d_vs_3d.md`](docs/results_2d_vs_3d.md).

---

## Known limitations

- **Walking backwards needs a rear LiDAR** (not mounted yet).
- **Two-hand gestures** only work up close (~1.5–2 m).
- **Distance from the camera** goes wrong when the person is cut off in the picture (low
  camera, person close). The LiDAR and a torso/shoulder fallback cover most of it.
- **While the robot lies down**, its camera is ~20 cm above the floor: wake it with 👍 from
  ~3 m away, or press `T`.
- **The robot walks only ~⅓ of the asked speed** in our small room; not yet understood.
- **No obstacle avoidance of our own.** With Unitree's obstacle avoidance off, the robot will
  walk into things.
- **The Jetson's Wi-Fi stick drops out** for 45–100 s at times.

Ideas and open questions: [`docs/future_work.md`](docs/future_work.md).

---

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `--source go2` gives only black pictures | our Go2's head camera delivered dark pictures | use a USB camera (RealSense or webcam) |
| `record_go2.py` over Wi-Fi: 0 states, 0 clouds | the SDK's DDS doesn't come through the robot's Wi-Fi | use the cable, or the Jetson Wi-Fi setup |
| `no camera bridge at …` | the camera sender/bridge isn't running, or an old program window still holds the stream | start it; close old program windows (one program per stream) |
| Red "NO CAMERA PICTURES" in the window | camera USB or Wi-Fi dropped | wait, it reconnects by itself; then check the Jetson's log (next row) |
| Jetson `sudo dmesg \| tail`: `deauth … disassoc … assoc success` | the Jetson's Wi-Fi stick lost the network | turn off its power saving (`sudo iw dev wlan0 set power_save off`), test closer to the router, or use a better stick |
| `No module named 'unitree_sdk2py'` on the Jetson | venv not active | `source ~/companion/venv/bin/activate`; the prompt shows `(venv)` |
| `not armed` straight after starting | a pasted extra Enter answered the ARM question | paste, press Enter once, wait for the question, type ARM |
| The robot ignores everything but the program shows commands | relay running without `--arm` (it prints `[dry run]`) | restart the relay with `--arm` and type ARM |
| Gestures recognised but never fire | low confidence from far away | 2–3 m away, whole upper body in the picture, good light |
| `LiDAR frame: 'utlidar_lidar'` → REFUSED | that topic is in the LiDAR's own tilted frame | keep the default topic `rt/utlidar/cloud_deskewed` |
| Ctrl+C doesn't close the program window cleanly | it interrupts mid-drawing | press `Q` in the window instead |
| `pip: command not found` in WSL | wrong folder, or venv not active | `cd` to the project, `source .venv-wsl/bin/activate` |
| WSL can't open a USB camera | WSL has no camera driver | run `apps/camera_bridge.py` in Windows |
| `Address already in use` | an old sender is still running | wait 10 s, or `pkill -f camera_sender.py` on the Jetson |

**Is it OK that addresses like `192.168.123.161` appear here?** Yes. These are private
addresses inside a local network (every Go2 uses the same ones); nobody on the internet can
reach them. What you should never publish is a password.

---

## Roadmap

1. **Rear LiDAR** on the back → the 👎 back-up gesture.
2. **Stop before obstacles in front**, using the L1 (it sees them well).
3. **Fresher pictures**: smaller pictures, gestures on every 2nd picture, the person detector
   on the Jetson's GPU.
4. **A gesture model trained on the robot's own camera view**, for longer range.
5. **Everything on the Jetson**: the laptop only watches.

---

## Credits and licence

- [Unitree SDK2 Python](https://github.com/unitreerobotics/unitree_sdk2_python): robot communication (BSD-3-Clause)
- [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics): person/pose model (AGPL-3.0)
- [Google MediaPipe](https://github.com/google-ai-edge/mediapipe): gesture recognizer (Apache-2.0)
- [MuJoCo](https://github.com/google-deepmind/mujoco): 3D simulation (Apache-2.0)
- Jetson access notes: [Go2onboardJetsonOrin](https://github.com/OzodbekAzimurodov/Go2onboardJetsonOrin)

**Licence: AGPL-3.0.** The repository ships Ultralytics' YOLO11 model, which is AGPL-3.0, so
the project uses the same licence: you may use, change and share it, but if you share a
changed version (or run it as a service) you must share your source code too.

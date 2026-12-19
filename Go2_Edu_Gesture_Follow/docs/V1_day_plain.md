# V1 day in plain words

*V1 = the first time our code meets the real Go2. It only **records**: the robot stands still the whole time and gets no movement commands. The full checklist is in `docs/robot-day.md`; this page is the gentle version.*

## Every new PowerShell window first

```
cd C:\Go2_side_follow_gestures
.\.venv-win\Scripts\Activate.ps1
```
The first line goes to the project; the second switches on its Python environment (your prompt then starts with `(.venv-win)`). Without it you get `No module named 'companion'`.

Then, once before asking for a slot: `python apps/preflight.py` → must end with **ALL GOOD**.

## Why nothing can move

Moving the robot needs **three** things at once: `--robot go2`, `GO2_ARMED=1`, and you typing `ARM`. On V1 day you use **none** of them. The worst case is a recording that doesn't save, and then you simply run it again.

## The sensors, simply

- **Camera**: a webcam on the robot's head. Same code as your laptop webcam; only the source changes (`--source go2` instead of `webcam`).
- **LiDAR**: a spinning laser that measures distances all around the robot about 10 times a second. It's the red dots from the 2D sim (`--lidar`). Our robot has two: Unitree's 3D one at the chin, and a flat 2D one on top (the lab's). On V1 day you only save them to files. You don't need to understand them there.
- **All of it comes through one Ethernet cable** to your laptop. The robot's IP address is how the laptop finds it on that cable.

## Rehearse at home first (laptop, no robot)

These are the same steps as on the day, with your webcam instead of the robot:

| # | Type | What it does | You should see |
|---|---|---|---|
| 1 | `python apps/run_pipeline.py --source webcam --robot mock --record experiments/rehearsal` | runs everything; the "robot" is fake and only **prints** the commands it would get; saves the video | show ☝️ (or press L, then F) so it locks onto you; then lines starting with `FOLLOW behind` scroll by. Walk away from the camera → the forward speed is positive. Q to quit. |
| 2 | `python apps/demo_vision.py --source video:experiments/rehearsal/frames.mp4` | plays your recording back with boxes and distances | your box, a distance that looks about right |
| 3 | `python apps/demo_gestures.py --source video:experiments/rehearsal/frames.mp4` | checks the gestures in the recording | the gestures you showed, firing |

If those three work, V1 day will feel familiar: it's the same thing with the robot's camera.

## Once, before the day: the robot computer

The robot talks over the network, which only works from Linux (the lab Ubuntu machine, or WSL on your laptop). Setting that up is the "Before robot day" box in `docs/robot-day.md`. **Do it together with Claude, step by step**, not alone. It ends with `python apps/check_robot_setup.py` printing **ALL GOOD**. That check connects to nothing.

## Ask the mentor before the day

1. Which computer we use (lab Ubuntu or my laptop) and which IP address to give it (`192.168.123.x`?).
2. The robot's address (usually `192.168.123.161`?).
3. **Which buttons on the Unitree remote stop the robot** (we write it into `docs/robot-day.md`).
4. Booking a slot, and that the battery is above 50 %.
5. The extra 2D LiDAR on top: which model, which computer runs its software, how do I get its data (ROS 2 topic name?), and how high is it above the floor?

*(Already answered: the cable and the IP are known; there's no belt / UWB remote, which is fine.)*

## On the day

| # | What | What it does | Normal result | If not |
|---|---|---|---|---|
| 1 | Cable laptop ↔ robot. Then in **Windows**: Settings → Network & internet → Ethernet → IP assignment → Edit → **Manual**, IPv4 on: IP `192.168.123.222`, subnet mask `255.255.255.0`, gateway empty → Save | gives your laptop an address on the robot's network | — | ask the mentor |
| 1b | In **WSL**: `ip -br addr` | WSL (mirrored mode, set up 12 Dec) sees the cable too | a new line with `192.168.123.222`; its name (e.g. `eth1`) is your `<name>` | — |
| 2 | `ping 192.168.123.161` | "are you there?" | replies with times in ms | wrong IP or cable: ask the mentor |
| 3 | `python apps/record_go2.py --interface <name> --seconds 60` (name from `ip -br addr`, e.g. `eth0`) | records camera, robot state and LiDAR for 60 s; **sends no commands** | a new folder in `data/recordings/` | copy the error message for Claude |
| 4 | While it records: walk in front of the robot, beside it, behind it; show every gesture at 1.5, 2 and 3 m; a friend waves in the background | gives us real test data | — | — |
| 5 | `python apps/demo_vision.py --source video:data/recordings/<folder>/frames.mp4` | plays the robot's video with boxes | you, with a box | fine: we fix it later |
| 6 | `python apps/run_pipeline.py --source go2 --robot mock --interface <name> --record experiments/robot_v1` and do the gestures + walk around | the full program on the robot's camera; commands are **only printed and saved**, the robot doesn't move | lines like `FOLLOW behind vx +0.20` | copy the error for Claude |
| 7 | Copy `data/recordings/` and `experiments/robot_v1/` to a USB stick or your laptop | so nothing is lost | — | — |

**At home, comparing robot and sim:** replay the robot's recording through the program, then compare the commands frame by frame:

```
python apps/replay.py experiments/robot_v1 --robot mock --record experiments/robot_v1_replay --headless
python apps/compare_commands.py experiments/robot_v1 experiments/robot_v1_replay
python apps/replay.py experiments/robot_v1 --robot sim3d
```
The first two check the program decides the same way at home as on the robot. The third shows the 3D sim dog reacting to what the real robot's camera saw.

**If `ping` works but the recording gets nothing** (no frames): Windows' firewall may block the robot's data from reaching WSL. In PowerShell **as administrator**, once:
`Set-NetFirewallHyperVVMSetting -Name '{40E0AC32-46A5-438A-A0B2-2B479E8F2E90}' -DefaultInboundAction Allow`
(lets incoming network data reach WSL; WSL only). Then try again.

That's enough for a first V1 day. The rest of the V1 list in `docs/robot-day.md` (calibration, mock and dry-run) can wait for the next visit.

## After

Open the recordings together with Claude, at your own pace: does vision work through the robot's camera, how far away do gestures still work, and what do the LiDAR dots look like. Nothing has to be understood at the robot.

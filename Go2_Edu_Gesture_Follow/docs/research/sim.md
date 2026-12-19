# Realistic simulation: findings and plan (prompt 14, brought forward)

*2026-12-08*

## Findings

- **Unitree's high-level walking (sport mode) can't be simulated.** `unitree_mujoco` has the real Go2 model but only takes low-level motor commands. `SportClient.Move` doesn't work there. So any 3D sim needs a trained walking policy to do the walking.
- **`unitree_rl_gym` (C:\Users\user\unitree_rl_gym) doesn't help for Go2.** Its MuJoCo deploy script and pretrained policies are only for the humanoids (V1, H1, H1-2). For Go2 it has only the URDF/meshes and a training config, with no trained policy and no MuJoCo model.
- **rl_sar's `go2/himloco` policy can be run from Python.** This is the policy our sim2real Part B used (md5 `80875bb1713e4d6bcd179da5d1842251`). Its full spec is public in rl_sar (`policy/go2/himloco/config.yaml`, `policy/go2/base.yaml`):
  - observations: commands, angular velocity, gravity vector, joint positions, joint velocities, last actions (45 values) × 6 history frames;
  - control: PD with kp 40, kd 1; action scale 0.125 (hip) / 0.25 (thigh, calf); sim dt 0.005 s with decimation 4 (50 Hz policy);
  - commands scale [2.0, 2.0, 0.25]; joint order mapping given in the config.
  The policy file (~1 MB) and the Go2 MJCF model are downloadable from GitHub.

## Built (8 Dec 2026): `apps/run_sim3d.py`

A Python MuJoCo world (`src/companion/sim/mujoco_go2/`) that runs himloco on the Go2 model. It takes our `VelocityCmd` directly, with no keyboard, and is wrapped as a fourth `Robot` backend behind `SafeMove`. Additions:
1. a walking "person" body on the same scripted paths as `sim/scenarios.py`;
2. a camera on the Go2's head rendering images, so YOLO (prompt 5) can run on simulated frames;
3. later, a fake L1 LiDAR from MuJoCo ray casts (prompt 12).

**Runs on:** Windows `.venv-win`, pip `mujoco` only. **No PyTorch:** `sim/mujoco_go2/torchscript_reader.py` reads the weights straight out of the TorchScript zip, and `policy.py` runs the two small networks (estimator 270→128→64→19, actor 64→512→256→128→12, ELU) in numpy. Assets: ~30 MB, downloaded by `apps/setup_go2_sim.py` from pinned commits, md5-checked.

The observation and output follow rl_sar @ 376d42c line by line: commands×[2, 2, 0.25], gyro×0.25, projected gravity, joint pos − default, joint vel×0.05, last actions; 6-frame history, newest first; actions×[0.125, 0.25, 0.25] + default; PD kp 40, kd 1, torque ≤ 23.5 N·m; 5 ms physics, policy every 4 steps; joint mapping [3,4,5,0,1,2,9,10,11,6,7,8].

**Measured walker behaviour in our 3D sim** (commands held 3 s):

| Asked | Got | Matches sim2real Part B? |
|---|---|---|
| forward 0.3 m/s | 0.27–0.28 | yes (report: −7 %) |
| backward −0.3 | −0.22 | same direction (report: −15 %) |
| turn while walking ±0.5 rad/s | ±0.21–0.26 | — |
| turn on the spot ±0.5…1.0 | ≈ 0 | yes, T-26 "turning on the spot barely works" |
| sideways 0.3 | 0.14–0.16 | — |

**Checked against Part B with the same L1 script** (`python apps/walker_check.py`, 8 Dec; metric as in protocol 02 § 4.2: segment mean after a 1 s settle window):

| Segment | Command | Our 3D sim | Part B run B (unitree_mujoco + rl_real_go2) |
|---|---|---|---|
| forward | vx 0.30 | 0.263 (88 %) | 0.228 (76 %) |
| backward | vx −0.30 | −0.218 (73 %) | −0.213 (71 %) |
| turn left on the spot | yaw 0.50 | 0.012 (2 %) | 0.021 (4 %) |
| turn right on the spot | yaw −0.50 | −0.130 (26 %) | −0.076 (15 %), runs varied 0.047–0.125 |
| arc speed / turn | 0.20 / 0.30 | 0.149 (74 %) / 0.089 (30 %) | 0.156 (78 %) / 0.123 (41 %) |

Backward, on-the-spot turns and arc speed match within Part B's run-to-run spread. **Forward is 12 points faster than rl_sar (88 % vs 76 %), still unexplained.** Ruled out:
- physics step 2 ms vs 5 ms (forward unchanged; on-the-spot turns become very sensitive);
- motor torque limit (now as in rl_sar: no 23.5 N·m clamp, MuJoCo ctrlrange instead; no change);
- quaternion order (rl_sar also uses w, x, y, z);
- a 20 ms action delay like rl_sar's separate threads (forward 86 %; the right turn then matches exactly: 15 %; 40 ms makes the walker fall).

Remaining suspects: how run B measured velocity (sport-mode state in unitree_mujoco vs our base velocity), and rl_sar's keyboard ramp and thread timing. **Effect on our results:** the real himloco (and maybe the real robot) walks forward slower than our 3D sim, so behind-mode lag in 3D is, if anything, optimistic.

**Follow results in 3D** (person 0.35 m/s, start in position): behind straight 0.32 m mean error, diagonal 0.20 m, stop-and-go 0.22 m; never closer than 0.76 m; never fell. Behind lags because 0.4 m/s cap × ~0.9 walker efficiency ≈ person speed.

**Head camera:** `World3D.render_head()` renders the Go2 front camera (120° horizontal FOV); people are simple stick figures (legs, body, arms, head). Whether YOLO detects them is checked in prompt 5.
**Caveat:** a learned policy, not Unitree's sport mode. On the real robot, sport mode turns on the spot and side-steps properly, so the 3D sim *under*-estimates turning and side motion. Treat it as a stress test. The 2D sim stays for fast tests.

## Rejected for now
- Gazebo + ROS 2 community Go2: several GB, wants Ubuntu 22.04 (our WSL is 24.04).
- Isaac Sim / Isaac Lab: needs an NVIDIA RTX GPU and 20–50 GB.
- Driving rl_sar by fake key presses: 0.1 steps only, clunky.

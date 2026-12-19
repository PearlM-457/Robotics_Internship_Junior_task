# Results: 2D sim vs 3D sim (Go2 + himloco)

*8 Dec 2026. Person walks at 0.35 m/s. Robot starts at its spot (`--start in_position`). Limits: vx ≤ 0.4, vy ≤ 0.3 m/s. Runs are in `experiments/2026-12-08_compare/` (log, config copy). Reproduce: commands at the bottom.*

| Run | Robot | Scenario | Mode | Mean err | 95 % err | In position | Min dist | Seen |
|---|---|---|---|---|---|---|---|---|
| 2d_crossing_behind | sim2d | crossing | behind | 0.15 m | 0.30 m | 96 % | 0.90 m | 97 % |
| 2d_crossing_diagonal | sim2d | crossing | diagonal | 0.12 m | 0.27 m | 100 % | 0.83 m | 98 % |
| 2d_stop_and_go_behind | sim2d | stop_and_go | behind | 0.16 m | 0.29 m | 98 % | 0.90 m | 100 % |
| 2d_stop_and_go_diagonal | sim2d | stop_and_go | diagonal | 0.16 m | 0.30 m | 96 % | 0.84 m | 100 % |
| 2d_straight_behind | sim2d | straight | behind | 0.13 m | 0.27 m | 99 % | 0.90 m | 100 % |
| 2d_straight_diagonal | sim2d | straight | diagonal | 0.12 m | 0.23 m | 100 % | 0.81 m | 100 % |
| 2d_straight_side_left_lidar | sim2d | straight | side_left | 0.16 m | 0.27 m | 97 % | 0.79 m | 100 % |
| 2d_straight_side_right_lidar | sim2d | straight | side_right | 0.15 m | 0.25 m | 100 % | 0.80 m | 100 % |
| 2d_turn90_behind | sim2d | turn90 | behind | 0.38 m | 0.97 m | 48 % | 0.86 m | 100 % |
| 2d_turn90_diagonal | sim2d | turn90 | diagonal | 0.22 m | 0.85 m | 86 % | 0.85 m | 100 % |
| 3d_crossing_behind | mujoco_himloco | crossing | behind | 0.38 m | 0.50 m | 28 % | 0.98 m | 97 % |
| 3d_crossing_diagonal | mujoco_himloco | crossing | diagonal | 0.18 m | 0.28 m | 98 % | 0.92 m | 98 % |
| 3d_stop_and_go_behind | mujoco_himloco | stop_and_go | behind | 0.23 m | 0.30 m | 92 % | 0.96 m | 100 % |
| 3d_stop_and_go_diagonal | mujoco_himloco | stop_and_go | diagonal | 0.18 m | 0.28 m | 100 % | 0.91 m | 100 % |
| 3d_straight_behind | mujoco_himloco | straight | behind | 0.30 m | 0.36 m | 53 % | 0.95 m | 100 % |
| 3d_straight_diagonal | mujoco_himloco | straight | diagonal | 0.15 m | 0.23 m | 100 % | 0.97 m | 100 % |
| 3d_straight_side_left_lidar | mujoco_himloco | straight | side_left | 0.33 m | 0.43 m | 28 % | 0.74 m | 100 % |
| 3d_straight_side_right_lidar | mujoco_himloco | straight | side_right | 0.19 m | 0.28 m | 99 % | 0.80 m | 100 % |
| 3d_turn90_behind | mujoco_himloco | turn90 | behind | 0.45 m | 1.07 m | 39 % | 0.96 m | 100 % |
| 3d_turn90_diagonal | mujoco_himloco | turn90 | diagonal | 0.35 m | 0.99 m | 61 % | 0.89 m | 100 % |

*Mean / 95 % err = distance from the mode's spot after the first 3 s. In position = share of time within 0.3 m. Min dist = closest to the person. Side modes run with the fake LiDAR.*

## What the numbers say

1. **Safety held everywhere.** Closest approach 0.74 m (3D side_left), all others ≥ 0.80 m; the safety stop is at 0.5 m. No falls in 3D.
2. **The 2D sim is optimistic, as expected.** Straight walking: 0.12–0.13 m in 2D vs 0.15–0.30 m in 3D. The 3D walker (himloco) is ~10 % slower than commanded and has real legs, delays and sway.
3. **Behind mode is speed-limited in 3D** (0.30 m mean, only ~50 % in position). The person walks at 0.35 m/s; the cap is 0.4 m/s; himloco delivers ~0.36. The robot can barely keep up, so it trails. This is the clearest argument for raising the limit step by step on the real robot (`docs/later-todo.md`).
4. **Diagonal beats behind in 3D** (0.15 vs 0.30 m). Speed caps are per axis (vx 0.4, vy 0.3), so moving diagonally reaches up to 0.5 m/s in total. Side effect: the robot's total speed can exceed 0.4 m/s. → Decide whether `safe_move` should also cap the *total* speed (owner's call; see below).
5. **3D side_left is worse than side_right** (0.33 vs 0.19 m). This matches the sim2real Part B finding that himloco turns left worse than right (T-26 and the left-turn failures in report 05). It's a walker issue, not a controller issue; we expect less of it with Unitree's sport mode.
6. **Turns are the hardest case** in both sims (behind: 0.38 m in 2D, 0.45 m in 3D; 95 % ≈ 1 m). The spot swings around when the person turns; the robot cuts the corner and catches up within a few seconds.
7. **Someone crossing** costs little: the target was briefly hidden (97–98 % seen), and the robot kept following the right person.

## Improve now (sim) vs on the real robot

| When | What | Why |
|---|---|---|
| done today | Smooth the deadband pause (DECISIONS 8 Dec) | removed stop-and-go lag: 2D behind 0.18 → 0.12 m |
| owner decides | Cap total speed in SafeMove (e.g. √(vx²+vy²) ≤ 0.4) | today diagonal motion can reach 0.5 m/s |
| owner decides | Stop further back (behind dx −1.2 → −1.5) or less overshoot (ki 0.6 → 0.4) | robot stops ~1.0 m behind a suddenly stopping person |
| sim, later | Tune turns (target smoothing during the person's turn) | turn90 errors up to ~1 m |
| real robot | Measure sport mode once (0.3 m/s for 3 s; left/right turns) | the 3D gaps come from himloco, not sport mode |
| real robot | Raise vx limit in steps (0.4 → ~0.8 → ~1.0–1.2 m/s) after slow tests | behind mode can't keep up with normal walking otherwise |
| real robot | Check LiDAR blind zone beside the body | decides how close side modes can be |

## Reproduce

```powershell
python apps/run_sim2d.py --scenario straight --mode behind --start in_position --headless --record experiments/x/2d_straight_behind
python apps/run_sim3d.py --scenario straight --mode behind --start in_position --headless --record experiments/x/3d_straight_behind
python apps/compare_runs.py experiments/x/*
```

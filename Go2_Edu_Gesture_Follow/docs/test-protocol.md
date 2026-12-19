# Test protocol: one course for every mode (and for Unitree's built-in follow)

*Same course in the 2D sim (`sim/scenarios.py`), the 3D sim, and on the floor. Floor tests are gate V3 (`docs/APPROVALS.md`): ≤ 0.3 m/s, empty area, a second person holding the kill switch.*

## The course (tape marks on the floor, about 12 × 5 m)

```
                         D (doorway: two chairs 1.0 m apart)
   S ─────── 4 m ─────── T1 ┐                         ┌──── 3 m ─── E2
   ▲                        │ 90° left turn           │
 robot start               3 m                         │
 (1.5 m behind S)           │                          │
                            T2 ──────── 4 m ──── P ────┘
                                                 ▲ stop-and-go mark (stand 3 s)
   X = crossing point: a second person walks across 1 m in front of the target, 2 m after T2
```

| Segment | Sim scenario | What it tests |
|---|---|---|
| S → T1, straight 4 m | `straight` | steady following, distance error |
| T1 left turn → T2 | `turn90` | the target point swinging, side modes on the outside/inside of a turn |
| stand 3 s at P | `stop_and_go` | stopping without bumping, "hold" when close |
| second person at X | `crossing` | occlusion, re-ID keeping the right person |
| doorway D | – | narrow passage: behind mode should pass, side modes must give way (open question) |
| walk out of view 2 s | `occlusion` | LOST → search turn → found again |

Walk at about 0.35 m/s (slow, the robot is capped at 0.4 m/s) for the first floor tests. Faster only after a limit raise (`docs/later-todo.md`).

## Metrics per run

| Metric | Definition | Sim | Real robot: how we measure it |
|---|---|---|---|
| **Success** | no human takeover, target never lost > 2 s | from the log | operator notes + our log (`blocked`, state) |
| **Distance error** mean / 95 % | robot position vs the mode's target point | exact (`apps/evaluate.py`) | phone video from above (2nd floor / tripod at 3 m height), tape grid every 0.5 m, read every second; or the tape-measure method below |
| **Time in position** | share of time with error < 0.3 m | from the log | from the video, same grid |
| **Min distance** | closest robot ↔ person distance | from the log | video + a 0.5 m tape mark on the person's heel line; also the lidar log once V1 is open |
| **End-to-end latency** | camera frame captured → command sent | `run_pipeline` prints median / 95 % | same, from our log on the robot computer |
| **Gesture accuracy / false triggers** | right command fired; commands per minute on "none" clips | `apps/eval_gestures.py` | same clips filmed from the Go2 camera (V1) |
| **Safety stops** | how often each SafeMove rule fired | from the log | from the log |

**Tape-measure method (no overhead camera):** a helper walks beside the robot with a 2 m folding ruler and calls out the robot–person distance at each tape mark; a second helper writes it down. Coarse (±10 cm), but enough to compare modes.

## Run order on a test day

1. Each mode alone, straight segment only, 3 runs each: behind, diagonal, side_left, side_right, track.
2. Full course, behind and diagonal, 3 runs each.
3. Full course, side modes (expect LOST at the turn with camera only; with LiDAR after prompt 12).
4. Gesture-driven: start in IDLE, lock and follow by gesture, switch side with an arm out at T2, stop with an open palm at P.
5. Unitree's built-in side-follow with the belt (gate V4), same course, if the lab has the remote (`docs/iss-baseline.md`).

## Results table (template for the report)

| Mode | Where | Runs | Success | Mean err [m] | 95 % err [m] | In position | Min dist [m] | Latency median [ms] | Notes |
|---|---|---|---|---|---|---|---|---|---|
| behind | 2D sim | | | | | | | – | |
| behind | 3D sim | | | | | | | – | |
| behind | real | | | | | | | | |
| diagonal | … | | | | | | | | |
| side_left | … | | | | | | | | |
| side_right | … | | | | | | | | |
| track | … | | | | | | | | error in rad |
| Unitree ISS | real | | | | | | | – | belt remote |

Fill the sim rows with `python apps/compare_runs.py experiments/* --out docs/results_sim.md`.

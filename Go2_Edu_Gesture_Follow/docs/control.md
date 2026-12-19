# How the follow controller works

*Code: `src/companion/control/follow_controller.py`. Settings: `configs/modes.yaml` → `controller`. Tests: `tests/unit/test_follow_controller.py`, `tests/scenarios/test_follow_modes.py`.*

## The idea in one picture

```
 person (x, y, facing)            each mode = a spot in the PERSON's frame
        │                         (dx forward of them, dy to their left)
        ▼
 ┌──────────────┐  target point   ┌─────────────┐  vx, vy, vyaw   ┌───────────┐
 │ where should │ ──────────────► │  PI + turn  │ ──────────────► │ SafeMove  │ ──► robot
 │ I stand?     │                 │  + limits   │                 │ (6 rules) │
 └──────────────┘                 └─────────────┘                 └───────────┘

 Modes, seen from above (person ● walking up the page, robot ■):

   behind        diagonal       side_left      side_right      track
     ●              ●            ■ ●              ● ■            ●
     │              │                                            ↑ turn only
     ■              │  ■
   1.2 m back    0.9 back,      0.8 m left     0.8 m right     stays where it is,
                 0.6 right                                     turns to face you
```

## Five steps, about 20 times a second

1. **Where should I stand?** Take the person's position and add the mode's offset, rotated by the way the person faces. Example: behind = 1.2 m behind *their back*, so when they turn, the spot swings with them. The facing direction from the camera is noisy, so it is smoothed first (`heading_filter_tau_s`).
2. **Walk towards that spot.** Speed = `kp_lin` × distance to the spot (P part), plus `ki_lin` × that distance summed over time (I part). The P part alone always lags a walking person (about 0.23 m at 0.35 m/s). The I part "remembers" a lasting gap and adds extra push until it closes; it is capped (`i_max`). Within `deadband_m` of the spot, the robot stays still instead of jittering.
3. **Never walk into the person.** The part of the motion that points *towards* the person is limited, and is zero at `approach_stop_m` (0.75 m). Closer than that it either **steps straight back** (≤ 0.2 m/s), if the LiDAR shows free space behind it and you're in front, or **holds** (stands still, turns to face you). This is `on_approach: back_off_if_clear`, the default; `hold` and `back_off` also exist. This is a second fence inside the safety layer's 0.5 m stop.
4. **Turn.** In behind, diagonal and track, the robot turns to face the person. In the side modes it faces the way the person walks, but turns just enough to keep them within `keep_in_view_deg` (40°) of its nose, because the camera only sees about ±60°.
5. **Smooth it.** Speeds grow by at most `accel_lin` / `accel_yaw` per second, so starts are gentle. Slowing down is never limited: braking is immediate.

**Lost you?** If the person hasn't been seen for `stale_s` (0.5 s), the robot stops walking and **turns on the spot towards where it last saw you** (0.3 rad/s), sweeping that way for up to 8 s. The safety layer allows only this pure turn once the target counts as lost (`docs/safety.md`).

## Results in the 2D sim (person at 0.35 m/s)

| | Straight walk: mean error | Never closer than |
|---|---|---|
| behind / diagonal / side | ~0.12–0.16 m (test: < 0.3 m) | 0.5 m in straight, stop-and-go, crossing, occlusion |
| track | ~0.00 rad | — |

## Known limitations (honest list)

- **The person walks straight at the robot** (e.g. `turn90` in side_left): the robot holds still and never moves towards them (tested), but the scripted sim person doesn't walk around it. A real person would; a "step aside" option can come with the LiDAR.
- **Side modes with only a camera**: when the person stops beside the robot they can leave the camera view; the search turn finds them again (tested). Smooth side-following still needs the LiDAR (prompt 12).
- **Slight weaving after sharp turns.** Gains are a first guess and are tuned in the sim (see `docs/later-todo.md`).

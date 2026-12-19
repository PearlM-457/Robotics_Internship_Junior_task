# Safety design — Go2 Companion

*Ready to copy into a task description or report. Code: `src/companion/control/safe_move.py`. Limits: `configs/safety.yaml`. Tests: `tests/unit/test_safe_move.py` (33 tests).*

## Principle

The follow controller works from camera estimates, and those can be wrong (a jumping box, a wrong distance, a frozen program). The robot weighs about 15 kg. So **no command reaches any robot directly**: every velocity command passes through one safety layer, `SafeMove`, that trusts nothing. The same layer guards the mock robot, the 2D simulator and the real Go2, so it is tested once and protects everywhere.

## The six rules

A command is checked in this order. If a rule blocks it, the robot is told to stop and the reason is recorded (`last_stop_reason`), so every stop can be explained from the logs.

| # | Rule | Default | What it prevents |
|---|---|---|---|
| 1 | **Kill switch latch**: after `kill()`, every command is blocked until a person calls `reset()` | — | Robot restarting by itself after an emergency stop |
| 2 | **Invalid numbers**: NaN or infinite speeds are blocked | — | Math bugs (e.g. divide by zero) turning into motion |
| 3 | **Target lost**: block if the person hasn't been seen for longer than the timeout. *Only exception:* a slow **search turn** on the spot (no walking), capped at 0.3 rad/s, for at most 8 s after the person was last seen | 1.0 s | Walking blind after the person goes behind a door or leaves the view |
| 4 | **Minimum distance**: block if the person is closer than the minimum (straight-line distance). *Only exception:* moving **straight away** from them (within ~25°), at most 0.2 m/s | 0.5 m | Bumping into the person after a sudden stop or a bad distance estimate |
| 5 | **Speed caps**: forward/back, sideways and turning speeds are each clamped, then the **total** walking speed is capped (direction kept) | 0.4 m/s, 0.3 m/s, 0.6 rad/s; total 0.4 m/s | A controller bug or noisy input asking for high speed; diagonal moves adding up to 0.5 m/s |
| 6 | **Watchdog**: if no valid command arrives for longer than the timeout, stop (once) | 0.5 s | A frozen or lagging program leaving the robot walking on its last command |

## Design choices

- **Search turn (added 8 Dec 2026, owner's OK).** When the person is lost, the robot may turn on the spot, slowly, to look for them. It may never walk. Turning in place keeps the robot within its own footprint, so it can't walk into anyone. It is capped at 0.3 rad/s (half the normal turn limit), stops after 8 s, is never allowed if nobody was seen yet, and the kill switch still blocks it.
- **Close person: back off only if it's clear behind (9 Dec 2026, owner's choice).** When a person comes closer than 0.75 m, the robot never moves towards them. It steps **straight back**, slowly (≤ 0.2 m/s), but only if the LiDAR shows at least 0.6 m of free space behind its body and the person is in front of it. Otherwise it **holds** (stands still, keeps facing them). Without a LiDAR it always holds. So people can walk up and pet it, it gently makes room if someone keeps coming, and it never backs blindly into a wall or another person. The safety layer allows only that: straight away, ≤ 0.2 m/s, slow turning.
- **Boss lock / owner protection (9 Dec 2026).** Only the locked person's gestures count. While the boss is out of view, nobody's gestures count, so a stranger can't take control. After the search turn the robot waits (STOPPED) instead of unlocking; the boss is only forgotten after 2 min unseen or the U key.
- **Pause (crossed arms).** The robot stands still and ignores every gesture until the arms are crossed again; then it stays stopped. A way to talk, carry something or wave at friends without giving commands by accident.
- **Tricks are limited (9 Dec 2026).** Heart and dance only run when the robot is already stopped and the boss is at least 1.5 m away (`tricks_min_distance_m`). The dance moves the body in place. On the real Go2, tricks are switched off (`tricks_on_real_robot: false`) until floor tests at V3 pass and the owner turns them on.
- **Back-up gesture (11 Dec 2026, owner's request).** Two open palms make the robot walk straight back at ≤ 0.2 m/s for at most 1 m (`back_up_max_m`), only with a locked boss, and only while the LiDAR shows ≥ 0.6 m free behind the body. No LiDAR reading or something behind: it doesn't move and says why. Any other command ends it; SafeMove checks every command as usual.
- **Photos stay local (11 Dec 2026).** The photo gesture saves clean camera frames only on the laptop (`data/photos/`, git-ignored), max 30 per run. The hand-shape recorder saves only hand points, never images.
- **Unitree's own gesture mode must be off** while our code runs, so two systems never react to the same hand.
- **Braking is never smoothed.** The controller ramps speeds up gently but slows down at once.
- **Measurement time, not arrival time.** The lost-target timer uses the time the camera *captured* the person. Late perception results count as old, so a slow vision thread can't hide a lost target.
- **"Too close" blocks all motion**, including backing away. This is cautious on purpose: the person steps back, then the robot continues.
- **Blocked commands don't reset the watchdog.** Only commands that actually went to the robot count as "alive".
- **Limits live in config, not code** (`configs/safety.yaml`). They can be changed without touching code, but only with the owner's approval.
- **Typo guard.** The config loader refuses to start if a limit is missing, negative, NaN, or above a hard ceiling (1.0 m/s, 0.6 m/s, 1.5 rad/s). It also refuses a watchdog shorter than two control periods.

## Real-robot locks (from CLAUDE.md §2)

Any code path that can reach the real Go2 needs **all three**:
1. the flag `--robot go2` (the default is always `mock` or `sim2d`),
2. the environment variable `GO2_ARMED=1`,
3. the operator typing `ARM` after the active speed limits are printed.

## Approval gates

Work moves up one gate at a time (`docs/APPROVALS.md`): V0 offline only → V1 robot read-only → V2 commands with the robot on its stand → V3 floor tests at ≤ 0.3 m/s in an empty area, with a second person holding the kill switch. Each gate is opened by the owner, and V2/V3 also need a mentor's OK.

## Testing

Every rule has unit tests with a controllable fake clock (e.g. "0.49 s → no stop, 0.51 s → exactly one stop"). The tests include edge cases: negative speeds, NaN/inf, 1000 random out-of-range commands, late perception results, and the order of rules when several apply.

# CLAUDE.md — rules for working in this repo

This repo is the **Go2 Companion project**: a Unitree Go2 EDU that follows a person (behind, diagonal, beside), obeys hand gestures, and switches modes safely. Owner: Marvarid. Plan doc: https://claude.ai/artifact/67TW7nuDX8KZiQQcbbJ3Ff

Read this file fully before doing anything. Then read `docs/APPROVALS.md` and `README.md`.

## 1. The owner stays in charge

- Marvarid is learning. Explain what you do in short plain sentences, one step at a time. When you give commands, say what each one does.
- The **safety and control code** (`src/companion/control/`) is hers. Since 2026-12-07 she may ask Claude to write it; then Claude writes it, runs the tests, and walks her through it in plain words. Any later change there: show her and explain it before it lands.
- Mechanical work (boilerplate, plotting, file moves, test scaffolding, docs formatting) you may just do, then summarise.
- Never draft messages to mentors or teammates unless she asks.

## 2. Approval gates (hard rules)

Work is split into gates V0–V6, defined in `docs/APPROVALS.md`.

- **V0 is the only gate you may work in without asking.** V0 = everything offline: webcam, recorded videos, the 2D simulator, mocks, unit tests, docs.
- For anything in V1 or above: **prepare** the code and a checklist, but **do not run it**. Stop and ask: "This needs stage Vx. Do you approve?" Only continue after she says yes in chat, for that step only.
- **Never send a command to a real robot.** Any code path that can reach a real Go2 must:
  1. require the flag `--robot go2` (default is always `mock` or `sim2d`),
  2. require the environment variable `GO2_ARMED=1`,
  3. print the active speed limits and wait for the operator to type `ARM` before the first command.
- Never disable or bypass `safe_move.py`. Every velocity command goes through it. Its limits live in `configs/safety.yaml`; never raise them without explicit approval.
- No purchases, no account sign-ups, no firmware or Unitree app setting changes.

## 3. Environment (Windows + WSL2)

- The repo lives on the Windows side so the Claude app can open it. The same folder is seen from WSL as `/mnt/c/Users/<user>/<this-folder>`.
- Two Python environments, never mixed:
  - `.venv-win` (Windows, Python 3.11 or 3.12): webcam, YOLO, MediaPipe, the 2D sim, tests. Live webcam only works here.
  - `.venv-wsl` (WSL Ubuntu 24.04, Python 3.11/3.12): `unitree_sdk2_python` (needs cyclonedds 0.10.2), robot adapters, ROS 2 tools. Robot and DDS work only here or on the lab Ubuntu machine.
- `.gitattributes` forces LF line endings. Keep it, or shell scripts break in WSL.
- Existing sim2real setup (rl_sar, unitree_mujoco) lives in WSL at `~/go2-sim2real` / `~/go2-part-b`. Do not modify it; reference it.

## 4. Where things go

See `README.md` § Structure. Short version:

| Put… | …in |
|---|---|
| Shared data types (Person, Command, VelocityCmd) | `src/companion/interfaces.py` — the contract; change only with approval |
| Reusable code | `src/companion/<module>/` |
| Anything you run | `apps/` (thin scripts, argparse, no logic) |
| Numbers that change (speeds, offsets, thresholds) | `configs/*.yaml`, never hard-coded |
| Tests | `tests/unit/`, `tests/integration/`, `tests/scenarios/` |
| Recordings, model weights | `data/` (git-ignored) |
| Results of a test run | `experiments/YYYY-MM-DD_<name>/` (config copy + metrics + plots) |
| Notes, decisions, research | `docs/` (append to `docs/DECISIONS.md` for every design choice) |
| Cloned outside repos | `third_party/` (git-ignored, never edited) |

## 5. Every app has the same switches

```
--source  webcam | video:<path> | go2          (where frames come from)
--robot   mock | sim2d | go2                   (where commands go)
--mode    track | behind | diagonal | side_left | side_right | gestures_only
--config  configs/default.yaml
--record  experiments/<name>                   (optional: save inputs + outputs)
```
`go2` values are gate V1+ (see §2).

## 6. Definition of done for any task

1. Code in the right folder, type hints, short docstrings.
2. Tests added or updated, and `pytest -q` passes.
3. A one-paragraph entry in `docs/DECISIONS.md` if you made a design choice.
4. `README.md` "How to run" updated if a new app appeared.
5. A short summary to Marvarid: what changed, how to run it, what to look at.

## 7. Style

- Python 3.11, `ruff` for lint/format, `pytest` for tests.
- Units: metres, seconds, radians. Robot frame: x forward, y left, yaw counter-clockwise.
- Log with `logging`, not print, in `src/`. Apps may print.
- Small commits with clear messages. One branch per person/module.

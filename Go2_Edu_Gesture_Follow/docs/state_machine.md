# Behaviour states

*Code: `src/companion/behaviour/state_machine.py`. Tests: `tests/unit/test_state_machine.py`.*

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> LOCKING: lock_target / any follow gesture
    LOCKING --> STOPPED: boss locked (after lock_target)
    LOCKING --> FOLLOW: boss locked (after a follow gesture)
    STOPPED --> FOLLOW: follow / follow_<mode>
    FOLLOW --> STOPPED: stop
    FOLLOW --> LOST: boss unseen 1 s
    LOST --> FOLLOW: boss seen again
    LOST --> STOPPED: unseen 8 s (waits, keeps the boss)
    LOST --> IDLE: perception gives up (2 min) / unlock
    LOST --> STOPPED: stop
    LOCKING --> STOPPED: stop
    IDLE --> SITTING: sit
    STOPPED --> SITTING: sit
    FOLLOW --> SITTING: sit
    LOST --> SITTING: sit
    SITTING --> STOPPED: stand (boss locked)
    SITTING --> IDLE: stand (no boss)
    STOPPED --> PAUSED: pause
    FOLLOW --> PAUSED: pause
    PAUSED --> STOPPED: pause again
    STOPPED --> BACKING: two palms
    FOLLOW --> BACKING: two palms
    BACKING --> STOPPED: 1 m done / no LiDAR / something behind / stop
    STOPPED --> IDLE: unlock / boss gone
```

| Command | Gesture | Key | Effect |
|---|---|---|---|
| stop | open palm (fires after 0.3 s) | SPACE | **always wins**: → STOPPED |
| follow_behind | one finger up | 2 then F | mode behind + start following (locks the person first if needed) |
| follow_diagonal_left / _right | two fingers, that hand | 6 / 3 then F | diagonal on that side + follow |
| follow_side_left / _right | arm straight out to that side | 4 / 5 then F | beside on that side + follow |
| follow | – | F | follow in the current mode |
| sit | fist | S | dog sit (from any state except PAUSED) |
| stand | thumb up | T | stand up (the only way out of SITTING) |
| pause | arms crossed | X | PAUSED: still, ignores every gesture; pause again → STOPPED |
| heart / dance | both-hand heart / hands up swaying | H / D | trick, only in IDLE/STOPPED and boss ≥ 1.5 m away |
| back_up | two open palms side by side | B | BACKING: straight back ≤ 0.2 m/s, ≤ 1 m, only if the LiDAR shows ≥ 0.6 m free behind; else cancelled with the reason |
| hello | palms pressed together | G | trick (stopped, boss ≥ 1.5 m) |
| photo | finger frame | P | 3 s countdown, 3 photos 3 s apart, saved only on the laptop |
| lock_target | – | L | lock the person nearest the image centre |
| unlock | – | U | forget the boss → IDLE |
| next_mode | – | N | behind → diagonal → diagonal_left → side left → side right → track |
| mode:… | – | 1–6 | 1 track, 2 behind, 3 diagonal, 6 diagonal_left, 4 side_left, 5 side_right |

The follow controller runs in FOLLOW and LOST (in LOST it does the slow search turn). In every other state (including PAUSED and during a trick), the robot gets zero speed, and SafeMove still checks everything.

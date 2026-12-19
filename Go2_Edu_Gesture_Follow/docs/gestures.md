# Gesture cheat sheet

*Hold each gesture still for about 1 second (stop: 0.3 s). Only the boss's gestures count
(the locked person). Updated 18 Dec 2026 after the real-robot runs.*

**Distance matters.** One-hand gestures work at 2–3 m. Two-hand gestures (🙏 🖼) need
~1.5–2 m and both hands clearly in front of your chest. Too close (< 1 m) is as bad as too
far: the camera then sees only part of you. The window shows "hands seen: 1/2".

## Moving

| | Gesture | The dog | Remember it as |
|---|---|---|---|
| ✋ | open palm | **stop** (always works, fastest) | "halt" |
| ☝️ | one finger up | **follow behind** you (and locks onto you) | 1 = right behind |
| 🫳 | Unitree's **Forward** (bent hand, as in the Go2 app) | **follow behind** (needs our hand-shape model) | "come along" |
| ✌️ | two fingers, left or right hand | **diagonal**, behind you on that hand's side | 2 = a step to the side |
| 🤚 | arm stretched out sideways, left or right | **beside** you, on that side | arm = right next to me |
| 👎 | thumb down | **back up**: straight back, slowly, up to 1 m. **Only with a LiDAR that sees behind the robot**; the Go2's own L1 can't, so today it is refused and the window says why | thumb **down** = go **back** |

One finger → two fingers → whole arm: the bigger the gesture, the further to the side.

## Body

| | Gesture | The dog |
|---|---|---|
| ✊ | fist | **lies down** (`StandDown`; saves battery) |
| 👍 | thumb up | **stands up** (`StandUp` + `BalanceStand`) |

While lying down **only 👍 (or key T) works**, so it never jumps up and walks off. The
camera is then ~20 cm above the floor: stand **~3 m away** so it sees your hand.
(Unitree's dog *sit* is one setting away: `REST_POSE = "sit"` in `src/companion/io/go2.py`;
we stopped using it because the head tilts up and the camera loses your hands.)

## Tricks (dog standing and stopped, you ≥ 1.5 m away)

| | Gesture | The dog |
|---|---|---|
| 🤟 | "I love you" sign: thumb, index and pinky out (one hand) | **Heart** |
| 🫶 | heart with both hands (index tips + thumb tips touching), close range only | **Heart** |
| 🙏 | palms pressed together, fingers up (Unitree's **Greet**) | **Hello** (waves a paw) |

On the real robot only **heart and hello** are allowed (`tricks_on_real_robot: true` in
`configs/safety.yaml`, `REAL_TRICKS` in `io/go2.py`). Dance stays off: it moves a lot more.

## Camera

| | Gesture | What happens |
|---|---|---|
| 🖼 | finger frame: two "L" hands at opposite corners (Unitree's **Photograph**) | countdown 3 s, then 3 photos 3 s apart. Saved **only on the laptop** in `data/photos/<date>/`, never on the robot, never uploaded. Key: **P** |

## Switched off

| Gesture | Why |
|---|---|
| 🙌 two open palms (was: back up) | fired by mistake during other two-hand gestures (473 times in one run); replaced by 👎 |
| ✖️ crossed arms (pause) | not needed, ✋ stop is enough; key **X** still pauses |

To switch one back on, remove the `#` in front of its line in `configs/default.yaml` →
`gestures.mapping`.

## Boss lock (owner protection)

The first person who locks the dog (☝️, ✌️, arm out, or key L) becomes **the boss**.

- Only the boss's gestures count. Other people are ignored.
- If the boss walks out of view, **nobody's** gestures count, so a stranger can't take over.
  The dog turns slowly to look for the boss, then waits, standing still.
- When the boss comes back, the dog recognises their clothes and listens again.
- The boss stays the boss for up to 2 minutes out of view, or until someone presses **U**.

## Keyboard backup (laptop, click the program window first)

SPACE stop · F follow · T stand · S lie down · L lock · U unlock · P photo · H heart ·
G hello · B back up · N next mode · 1 track · 2 behind · 3 diagonal right · 6 diagonal left ·
4 / 5 side left / right · X pause · K kill switch · R reset · Q quit

## Our own hand-shape model (for 🫳 Forward)

MediaPipe doesn't know Unitree's Forward hand, so we taught it ourselves (the model comes
with the repo: `data/models/hand_shapes.npz`). To train your own:

1. `python apps/record_hand_shapes.py`: records only hand points (numbers, no pictures).
   Label 1 = forward, label 2 = none (everything else, **including ✋**). 4–6 takes each,
   both hands, near and far.
2. `python apps/train_hand_shapes.py`: trains in seconds, tests on takes it hasn't seen.
3. `python apps/demo_gestures.py`: the top right shows "model: forward 0.93".

If MediaPipe says ✋, **stop wins** over forward, so an unsure hand can only ever stop the dog.

## Changing which gesture does what

Everything is in `configs/default.yaml` → `gestures.mapping`: one line per gesture,
`<gesture name>: <command>`. Example: to make 👎 mean "stop" instead of "back up", change
`Thumb_Down: back_up` to `Thumb_Down: stop`. Gesture names: MediaPipe's built-ins
(`Open_Palm`, `Closed_Fist`, `Thumb_Up`, `Thumb_Down`, `Pointing_Up`, `Victory`, `ILoveYou`)
and ours (`forward`, `Victory_left/right`, `arm_out_left/right`, `heart`, `greet`,
`photograph`, `two_palms`, `crossed_arms`, `dance`).

## Unitree's own gesture mode: OFF while our code runs

The Go2 app has its own gesture recognition. If it is on at the same time as ours, both react
to your hands. Switch it off in the app before every session.

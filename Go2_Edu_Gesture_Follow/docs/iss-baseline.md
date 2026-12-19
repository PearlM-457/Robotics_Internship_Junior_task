# Baseline: Unitree's built-in side-follow (ISS 2.0)

*Gate V4. Compare our modes with Unitree's own feature on the same course (`docs/test-protocol.md`).*

> **Status 9 Dec 2026: not available.** The mentor hasn't seen a companion remote (belt) in the robot's box, so V4 is skipped unless one turns up. Nothing in our system depends on it.

## What we know (Unitree product pages and the Go2 manual)

- ISS 2.0 ("Intelligent Side-follow System") follows a **companion remote / tracking module** the person carries, using Unitree's "wireless vector positioning". It does **not** follow a person seen by the camera.
- Listed for Go2 PRO and EDU, not AIR. Unitree claims better positioning accuracy than ISS 1.0 and a range beyond 30 m.
- Its own obstacle avoidance is active at the same time.

## To check in the lab (open questions)

- [ ] Does our Go2 EDU have the **companion remote** (belt / handle tracking module)? It is a different device from the normal handheld controller.
- [ ] How to switch side-follow on (Unitree Go app or remote button): write the exact steps here.
- [ ] Which side does it keep, at what distance, and can that be changed?
- [ ] **Can the SDK read anything from ISS** (remote position, mode active)? If not, we measure it only from outside (video + tape), like our runs on the real robot.
- [ ] Does it stop when the person stops? What happens in a doorway?

## How we test it

Same course, same walking speed (~0.35 m/s first, then normal speed: ISS isn't limited by our safety.yaml), same overhead video + tape grid, same metrics: success, distance to the person's side, min distance, behaviour at the turn, the crossing and the doorway. Fill the "Unitree ISS" row in the results table.

**Why it matters for the report:** ISS needs a radio tag but no camera; ours needs no tag but has to see the person. The comparison shows what each costs: accuracy and robustness (ISS) versus "works with anyone, plus gestures" (ours).

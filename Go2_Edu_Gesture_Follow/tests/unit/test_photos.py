"""Photo gesture: countdown, burst, cap, local folder."""

import numpy as np

from companion.config import load_default
from companion.io.photos import PhotoTaker


def run(taker, t0, t1, dt=0.1):
    msgs, t = [], t0
    img = np.full((48, 64, 3), 128, np.uint8)
    while t <= t1 + 1e-9:
        m = taker.update(t, img)
        if m:
            msgs.append(m)
        t += dt
    return msgs


def test_countdown_then_burst(tmp_path):
    cfg = load_default().photos  # 3 s countdown, 3 photos, 3 s apart
    taker = PhotoTaker(cfg, root=tmp_path)
    assert taker.start(0.0)
    msgs = run(taker, 0.0, cfg.countdown_s - 0.1)
    assert taker.taken == 0 and msgs[0] == "photo in 3..." and "photo in 1..." in msgs
    end = cfg.countdown_s + (cfg.burst - 1) * cfg.interval_s
    run(taker, cfg.countdown_s, end + 0.5)
    assert taker.taken == 3 and not taker.busy
    assert len(list(taker.folder.glob("*.jpg"))) == 3
    assert str(taker.folder).startswith(str(tmp_path))  # stays inside the project folder


def test_busy_and_cap(tmp_path):
    cfg = load_default().photos
    taker = PhotoTaker(cfg, root=tmp_path)
    assert taker.start(0.0) and not taker.start(0.5)  # one burst at a time
    run(taker, 0.0, 20.0)
    taker.taken = cfg.max_per_session - 1  # pretend we're nearly at the cap
    assert taker.start(21.0)
    run(taker, 21.0, 40.0)
    assert taker.taken == cfg.max_per_session  # only 1 of the 3 was allowed
    assert not taker.start(41.0)  # cap reached

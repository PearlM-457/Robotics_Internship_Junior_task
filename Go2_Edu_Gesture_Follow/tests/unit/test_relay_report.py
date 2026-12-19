"""apps/relay_report.py: commanded vs real speed."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "apps"))


def test_report_compares_commanded_and_real_speed(tmp_path):
    from relay_report import load, report

    rows = ["t,kind,name,vx,vy,vyaw,body_height,mode"]
    for i in range(40):  # 2 s of Move 0.2 m/s; the robot reaches 0.1 m/s after 0.5 s
        t = i * 0.05
        rows.append(f"{t:.3f},cmd,Move,0.2,0,0,,")
        real = 0.1 if t >= 0.5 else 0.0
        rows.append(f"{t + 0.01:.3f},state,,{real},0,0,0.32,1")
    p = tmp_path / "relay.csv"
    p.write_text("\n".join(rows) + "\n")
    r = report(*load(p))
    assert abs(r["commanded_mean"] - 0.2) < 1e-6
    assert 0.06 < r["measured_mean"] < 0.1
    assert abs(r["start_delay_s"] - 0.51) < 0.06

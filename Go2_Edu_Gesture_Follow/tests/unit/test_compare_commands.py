"""compare_commands: recordings line up by frame time and differences are measured."""

import importlib.util
import json
import sys
from pathlib import Path

APP = Path(__file__).resolve().parents[2] / "apps" / "compare_commands.py"


def load_app():
    spec = importlib.util.spec_from_file_location("compare_commands", APP)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def write(folder: Path, t0: float, vx: float) -> None:
    folder.mkdir()
    with (folder / "events.jsonl").open("w") as f:
        for i in range(20):
            e = {"t": t0 + i / 15, "state": "FOLLOW", "gesture": None, "sent": [vx, 0.0, 0.0]}
            f.write(json.dumps(e) + "\n")


def test_matches_by_relative_time_and_reports(tmp_path, monkeypatch, capsys):
    a, b = tmp_path / "real", tmp_path / "sim"
    write(a, 1000.0, 0.30)
    write(b, 5.0, 0.25)  # different clock, same frames
    app = load_app()
    assert len(app.match(app.load(a), app.load(b))) == 20
    monkeypatch.setattr(sys, "argv", ["x", str(a), str(b)])
    app.main()
    out = capsys.readouterr().out
    assert "matched: 20" in out and "mean difference 0.050 m/s" in out
    assert (a / "comparison.csv").is_file()


def test_replay_on_the_same_clock_matches_frame_by_frame(tmp_path):
    a, b = tmp_path / "live", tmp_path / "replay"
    write(a, 1000.0, 0.30)
    b.mkdir()
    with (b / "events.jsonl").open("w") as f:  # replay processed only every other frame
        for i in range(1, 20, 2):
            e = {"t": 1000.0 + i / 15, "state": "FOLLOW", "gesture": None, "sent": [0.3, 0, 0]}
            f.write(json.dumps(e) + "\n")
    app = load_app()
    pairs = app.match(app.load(a), app.load(b))
    assert len(pairs) == 10 and all(x["t"] == y["t"] for x, y in pairs)

"""Run log save/load, metrics and plots."""

from companion.config import load_all
from companion.control.follow_controller import FollowController
from companion.eval.logger import load_run, save_run
from companion.eval.metrics import compute_metrics, metrics_markdown, save_plots
from companion.sim.runner import SimRunner
from companion.sim.scenarios import make_scenario


def test_record_evaluate_roundtrip(tmp_path):
    cfg = load_all()
    runner = SimRunner(
        make_scenario("stop_and_go", 0.35), cfg, FollowController(cfg.modes, "behind")
    )
    for _ in range(300):
        runner.step()
    meta = {"scenario": "stop_and_go", "mode": "behind", "dx": -1.2, "dy": 0.0,
            "translate": True, "min_distance_m": 0.5}  # fmt: skip
    folder = save_run(tmp_path / "run", runner.log, meta)
    assert (folder / "configs" / "safety.yaml").is_file()

    cols, meta2 = load_run(folder)
    assert meta2 == meta
    assert len(cols["t"]) == len(runner.log)

    m = compute_metrics(cols, meta2)
    assert m["min_distance_m"] > 0.5 and 0 <= m["time_in_position"] <= 1
    assert "Mean error" in metrics_markdown(m)
    for png in save_plots(cols, meta2, folder):
        assert png.is_file() and png.stat().st_size > 1000

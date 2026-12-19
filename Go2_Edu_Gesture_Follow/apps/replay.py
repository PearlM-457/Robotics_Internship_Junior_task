"""Replay a recording (made with --record) through the same pipeline.

    python apps/replay.py experiments/demo1 --robot sim2d
    python apps/replay.py experiments/demo1 --robot sim2d --headless

Any extra options are passed to run_pipeline.py.
"""

import sys
from pathlib import Path

if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    folder = Path(sys.argv[1])
    sys.argv = [sys.argv[0], "--source", f"video:{folder / 'frames.mp4'}", *sys.argv[2:]]
    sys.path.insert(0, str(Path(__file__).parent))
    import run_pipeline

    run_pipeline.main()

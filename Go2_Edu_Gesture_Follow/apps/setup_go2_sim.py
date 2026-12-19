"""One-time setup for the 3D Go2 sim: downloads the Go2 model and the himloco walker
(about 30 MB, pinned versions, md5-checked) into data/go2_sim/.

    python apps/setup_go2_sim.py
"""

import logging

from companion.sim.mujoco_go2.assets import fetch

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    print(f"ready: {fetch()}")

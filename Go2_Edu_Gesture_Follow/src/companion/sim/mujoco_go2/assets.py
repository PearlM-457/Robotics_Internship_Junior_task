"""Download the Go2 MuJoCo model and the himloco policy (once), pinned to fixed versions.

Sources (public GitHub, Apache-2.0):
  * rl_sar_zoo @ 7dd30bd: go2_description/mjcf/go2.xml + meshes
  * rl_sar     @ 376d42c: policy/go2/himloco/himloco.pt (same commit as our sim2real work)
"""

from __future__ import annotations

import hashlib
import logging
import urllib.request
from pathlib import Path

import numpy as np

from companion.sim.mujoco_go2.torchscript_reader import read_weights

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[4]
ASSET_DIR = ROOT / "data" / "go2_sim"
ZOO = "https://raw.githubusercontent.com/fan-ziqi/rl_sar_zoo/7dd30bdc7806898950b354260655d5a7f0ce844e/go2_description/mjcf"
RL_SAR = (
    "https://raw.githubusercontent.com/fan-ziqi/rl_sar/376d42c9b128f963ab08579762d5a216a976ce39"
)
HIMLOCO_MD5 = "80875bb1713e4d6bcd179da5d1842251"  # agreed in the sim2real task
MESHES = [
    "base_0.obj", "base_1.obj", "base_2.obj", "base_3.obj", "base_4.obj",
    "calf_0.obj", "calf_1.obj", "calf_mirror_0.obj", "calf_mirror_1.obj", "foot.obj",
    "hip_0.obj", "hip_1.obj", "thigh_0.obj", "thigh_1.obj", "thigh_mirror_0.obj",
    "thigh_mirror_1.obj",
]  # fmt: skip


def model_xml(asset_dir: Path = ASSET_DIR) -> Path:
    return asset_dir / "go2.xml"


def policy_npz(asset_dir: Path = ASSET_DIR) -> Path:
    return asset_dir / "himloco.npz"


def is_ready(asset_dir: Path = ASSET_DIR) -> bool:
    return model_xml(asset_dir).is_file() and policy_npz(asset_dir).is_file()


def _download(url: str, dst: Path) -> None:
    if dst.is_file() and dst.stat().st_size > 0:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    log.info("downloading %s", url)
    with urllib.request.urlopen(url, timeout=60) as r:
        dst.write_bytes(r.read())


def fetch(asset_dir: Path = ASSET_DIR) -> Path:
    """Download everything (skips files already there) and convert the policy to .npz."""
    _download(f"{ZOO}/go2.xml", model_xml(asset_dir))
    for name in MESHES:
        _download(f"{ZOO}/assets/{name}", asset_dir / "assets" / name)
    pt = asset_dir / "himloco.pt"
    _download(f"{RL_SAR}/policy/go2/himloco/himloco.pt", pt)
    md5 = hashlib.md5(pt.read_bytes()).hexdigest()
    if md5 != HIMLOCO_MD5:
        raise RuntimeError(f"himloco.pt md5 {md5} != agreed {HIMLOCO_MD5}")
    np.savez(policy_npz(asset_dir), **read_weights(pt))
    return asset_dir

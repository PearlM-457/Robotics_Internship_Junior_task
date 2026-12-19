"""People from a LiDAR point cloud: cut a horizontal slice, cluster, keep person-sized blobs.

Input: N x 3 points in the robot frame [m] (x forward, y left, z up from the body centre).
Two slices are used: leg height (legs show as two small blobs) and waist height (one
wider blob). A 2D clustering baseline is enough to start; DR-SPAAM (a learned 2D-scan
person detector) is the upgrade path, see docs/research/lidar.md.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Candidate:
    """A person candidate in the robot frame."""

    x: float
    y: float
    width: float  # extent of the blob [m]
    n: int  # number of points


def horizontal_slice(
    points: np.ndarray, z_min: float, z_max: float, r_min: float = 0.15, r_max: float = 8.0
) -> np.ndarray:
    """2D points (x, y) of the cloud between two heights and within a range band."""
    if len(points) == 0:
        return np.zeros((0, 2))
    keep = (points[:, 2] >= z_min) & (points[:, 2] <= z_max)
    xy = points[keep, :2]
    r = np.hypot(xy[:, 0], xy[:, 1])
    return xy[(r >= r_min) & (r <= r_max)]


def cluster(xy: np.ndarray, eps: float = 0.15, min_points: int = 3) -> list[np.ndarray]:
    """Euclidean clustering: points closer than eps belong together (grid + flood fill)."""
    if len(xy) == 0:
        return []
    cells: dict[tuple[int, int], list[int]] = {}
    keys = np.floor(xy / eps).astype(int)
    for i, (a, b) in enumerate(keys):
        cells.setdefault((a, b), []).append(i)
    seen = np.zeros(len(xy), bool)
    out = []
    for start in range(len(xy)):
        if seen[start]:
            continue
        stack, members = [start], []
        seen[start] = True
        while stack:
            i = stack.pop()
            members.append(i)
            a, b = keys[i]
            for da in (-1, 0, 1):
                for db in (-1, 0, 1):
                    for j in cells.get((a + da, b + db), ()):
                        if not seen[j] and np.hypot(*(xy[i] - xy[j])) <= eps:
                            seen[j] = True
                            stack.append(j)
        if len(members) >= min_points:
            out.append(xy[members])
    return out


def _blob(c: np.ndarray) -> Candidate:
    w = float(np.max(np.ptp(c, axis=0)))
    m = c.mean(axis=0)
    return Candidate(float(m[0]), float(m[1]), w, len(c))


def people_from_slice(
    xy: np.ndarray,
    min_w: float = 0.08,
    max_w: float = 0.7,
    merge_m: float = 0.45,
    surface_m: float = 0.0,
) -> list[Candidate]:
    """Person-sized blobs; blobs closer than merge_m (two legs) are merged into one.

    surface_m: the LiDAR only sees the near side of a body, so the blob's centre is
    moved this far further away (along the line of sight) to approximate the body centre.
    """
    blobs = [_blob(c) for c in cluster(xy)]
    blobs = [b for b in blobs if min_w <= b.width <= max_w]
    merged: list[Candidate] = []
    used = set()
    for i, a in enumerate(blobs):
        if i in used:
            continue
        group = [a]
        for j in range(i + 1, len(blobs)):
            if j not in used and np.hypot(a.x - blobs[j].x, a.y - blobs[j].y) < merge_m:
                group.append(blobs[j])
                used.add(j)
        n = sum(g.n for g in group)
        x = sum(g.x * g.n for g in group) / n
        y = sum(g.y * g.n for g in group) / n
        r = max(float(np.hypot(x, y)), 1e-6)
        x, y = x * (1 + surface_m / r), y * (1 + surface_m / r)
        width = max(g.width for g in group) if len(group) == 1 else merge_m
        merged.append(Candidate(x, y, width, n))
    return merged


def scan_to_points(
    ranges: np.ndarray,
    angle_min: float,
    angle_increment: float,
    z: float,
    range_min: float = 0.05,
    range_max: float = 20.0,
) -> np.ndarray:
    """A flat 2D scan (like a ROS LaserScan) as N x 3 points in the robot frame at height z.

    z is the scan plane in the robot frame (= scan height above ground + ground_z).
    Assumes the scanner sits on the robot's centre line facing forward; if it doesn't,
    shift/rotate the points before calling the detector.
    """
    r = np.asarray(ranges, dtype=float)
    a = angle_min + angle_increment * np.arange(len(r))
    ok = np.isfinite(r) & (r >= range_min) & (r <= range_max)
    r, a = r[ok], a[ok]
    return np.column_stack([r * np.cos(a), r * np.sin(a), np.full(len(r), z)])


def detect_people(
    points: np.ndarray, ground_z: float = -0.32, plane: bool = False
) -> list[Candidate]:
    """Person candidates from the LiDAR.

    3D cloud (plane=False): waist slice first, leg slice as backup.
    2D scan (plane=True): every point is one slice at thigh/hip height (people show as
    one or two blobs). A flat scan can't tell a person from a pole of the same width;
    the camera decides who is who (perception/fusion.py).
    """
    if plane:
        xy = points[:, :2] if len(points) else np.zeros((0, 2))
        return people_from_slice(xy, surface_m=0.07)
    waist_xy = horizontal_slice(points, ground_z + 0.8, ground_z + 1.2)
    legs_xy = horizontal_slice(points, ground_z + 0.15, ground_z + 0.5)
    waist = people_from_slice(waist_xy, surface_m=0.12)  # torso: ~0.15 m from surface to centre
    legs = people_from_slice(legs_xy, surface_m=0.05)
    out = list(waist)
    for c in legs:  # add leg candidates that no waist candidate explains
        if all(np.hypot(c.x - w.x, c.y - w.y) > 0.4 for w in waist):
            out.append(c)
    return out


def rear_clearance(
    points: np.ndarray,
    body_half_length: float = 0.35,
    half_width: float = 0.3,
    ground_z: float = -0.32,
    plane: bool = False,
) -> float:
    """Free space behind the robot's body [m], from the LiDAR (inf if nothing is there).

    With a flat 2D scan (plane=True) only things at the scan height are seen: a low box
    behind the robot is invisible to it.

    Looks in a corridor as wide as the robot (+-half_width) straight behind it, between
    10 cm and 1 m above the ground, and returns the distance from the rear of the body to
    the nearest point. Used to decide whether backing away is safe.
    """
    if len(points) == 0:
        return float("inf")
    z = points[:, 2]
    keep = (z >= ground_z + 0.1) & (z <= ground_z + 1.0)
    if plane:  # a flat scan only has one height: use all of it
        keep = np.ones(len(points), dtype=bool)
    keep &= (points[:, 0] < -body_half_length) & (np.abs(points[:, 1]) <= half_width)
    if not keep.any():
        return float("inf")
    return float(np.min(-points[keep, 0]) - body_half_length)

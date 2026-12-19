"""LiDAR people-finder with a flat 2D scan."""

import numpy as np


def test_flat_scan_finds_a_person_and_clearance():
    """2D scanner on top: a person 2 m ahead (two leg-sized arcs), a wall 0.9 m behind."""
    import math

    from companion.perception.lidar_people import detect_people, rear_clearance, scan_to_points

    n = 720
    inc = 2 * math.pi / n
    ranges = np.full(n, np.inf)
    for k in range(n):
        a = -math.pi + k * inc
        if abs(math.atan2(math.sin(a), math.cos(a))) < 0.07:  # person 2 m ahead
            ranges[k] = 2.0
        if abs(abs(a) - math.pi) < 0.3:  # wall behind
            ranges[k] = 0.9 / max(abs(math.cos(a)), 1e-6)
    pts = scan_to_points(ranges, -math.pi, inc, z=0.23)
    people = detect_people(pts, plane=True)
    assert any(abs(c.x - 2.07) < 0.15 and abs(c.y) < 0.15 for c in people)
    gap = rear_clearance(pts, plane=True)
    assert 0.5 < gap < 0.6  # 0.9 m wall minus 0.35 m half body

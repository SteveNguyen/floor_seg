"""Footprint labels: floor geometry round trip and the swept path in a synthetic run (pinhole camera, no
distortion)."""
import math

import cv2
import numpy as np

from floor_seg.footprint import FLOOR, UNKNOWN, Run, floor_coords, footprint_labels, future_path, pixel_rays

W, H = 160, 90
K = np.array([[80.0, 0, 80], [0, 80.0, 45], [0, 0, 1]])
D = np.zeros(5)


def up_pitched(pitch_deg):
    p = math.radians(pitch_deg)
    return np.array([0.0, -math.cos(p), -math.sin(p)])


def make_run(xy, heading_deg=0.0, driving=None, cam_h=0.27, pitch=20.0):
    n = len(xy)
    return Run(dir="", K=K, D=D, size=(W, H), frame=np.arange(n), t=np.arange(n) * 0.1,
               xy=np.asarray(xy, float), heading=np.full(n, math.radians(heading_deg)),
               cam_h=np.full(n, cam_h), up=np.tile(up_pitched(pitch), (n, 1)),
               driving=np.ones(n, bool) if driving is None else np.asarray(driving))


def test_floor_coords_round_trip():
    """A floor point (forward, left) projected into the camera comes back to the same floor coordinates."""
    up, h = up_pitched(20.0), 0.27
    f = np.array([0, 0, 1.0]) - up[2] * up
    f /= np.linalg.norm(f)
    l = np.cross(up, f)
    for fwd, left in [(1.0, 0.0), (0.8, 0.3), (2.0, -0.5)]:
        P = fwd * f + left * l - h * up
        px = cv2.projectPoints(P[None], np.zeros(3), np.zeros(3), K, D)[0].ravel()
        u, v = int(round(px[0])), int(round(px[1]))
        rays = pixel_rays(K, D, (W, H))
        a, b, ok = floor_coords(rays[v * W + u][None], up, h)
        assert ok[0]
        assert abs(a[0] - fwd) < 0.05 * fwd and abs(b[0] - left) < 0.05 * fwd


def test_straight_path_labels_the_bottom_centre_only():
    """Driving 2 m straight ahead: floor under the image centre column, nothing at the sides or above the horizon."""
    run = make_run([(0.02 * k, 0.0) for k in range(101)])
    lab = footprint_labels(run, 0)
    assert lab.shape == (H, W)
    assert lab[80, W // 2] == FLOOR
    assert lab[80, 5] == UNKNOWN and lab[80, W - 5] == UNKNOWN
    assert (lab[:20] == UNKNOWN).all()  # above the horizon (20 deg down, 45 px centre: horizon near row 16)


def test_path_turning_left_shows_on_the_left():
    """A path that goes forward then left, seen from a camera facing +x: floor appears left of centre."""
    pts = [(0.02 * k, 0.0) for k in range(50)] + [(1.0, 0.02 * k) for k in range(50)]
    lab = footprint_labels(make_run(pts), 0)
    cols = np.nonzero((lab == FLOOR).any(0))[0]
    assert cols.min() < W // 2 - 20  # reaches well left of centre
    # to the right only the disc's half-width near the camera (0.10 m at ~0.3 m spans ~25 px)
    assert W // 2 - cols.min() > 2 * (cols.max() - W // 2)


def test_heading_rotates_the_path_into_the_camera_frame():
    """Same world path, camera heading +90 deg (facing +y): a path along +y is straight ahead."""
    pts = [(0.0, 0.02 * k) for k in range(101)]
    assert future_path(make_run(pts, heading_deg=90.0), 0)[-1, 0] > 1.9


def test_path_stops_at_idle_and_idle_rows_get_no_labels():
    pts = [(0.02 * k, 0.0) for k in range(101)]
    driving = [True] * 30 + [False] + [True] * 70
    run = make_run(pts, driving=driving)
    assert future_path(run, 0)[-1, 0] < 0.6  # cut at row 30 (0.6 m)
    assert (footprint_labels(run, 30) == UNKNOWN).all()

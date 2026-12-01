"""Depth labels: floor plane fit and height labels on a synthetic point map (no MoGe): a floor seen by a camera
pitched 20 deg down, with a 10 cm box on it, the whole point map at the wrong scale (x 1.5)."""
import math

import numpy as np

from floor_seg.depth_labels import FLOOR, OBSTACLE, UNKNOWN, fit_floor, height_labels

H, W, F = 90, 160, 80.0
CAM_H = 0.27


def scene(scale=1.5, tilt_deg=0.0):
    """Point map (H, W, 3) and the IMU 'up' (off by tilt_deg from the true one). Floor everywhere below the
    horizon, a 10 cm tall box face 1.0-1.2 m ahead in the middle columns; sky rows invalid."""
    p = math.radians(20.0)
    up_true = np.array([0.0, -math.cos(p), -math.sin(p)])
    f = np.array([0, 0, 1.0]) - up_true[2] * up_true
    f /= np.linalg.norm(f)
    v, u = np.mgrid[0:H, 0:W].astype(float)
    rays = np.stack([(u - W / 2) / F, (v - H / 2) / F, np.ones_like(u)], -1)
    du = rays @ up_true
    valid = du < -1e-3
    s = np.where(valid, -CAM_H / np.where(valid, du, -1), 0)
    P = rays * s[..., None]
    fwd = P @ f
    # a vertical box face at 1.0 m forward, 0 to 0.10 m high: rays hitting the floor beyond it hit the face
    box = valid & (fwd > 1.0) & (np.abs(u - W / 2) < 15)
    t = 1.0 / np.maximum(rays @ f, 1e-6)  # ray parameter reaching the face's plane
    face = rays * t[..., None]
    hgt = face @ up_true + CAM_H
    on_face = box & (hgt < 0.10)
    P[on_face] = face[on_face]
    a = math.radians(tilt_deg)
    up_imu = up_true + np.array([math.sin(a), 0.0, 0.0])  # IMU 'up' tilted sideways by ~tilt_deg
    return P * scale, valid, up_imu / np.linalg.norm(up_imu), on_face


def test_fit_floor_recovers_the_plane_despite_scale_and_imu_tilt():
    P, valid, up, _ = scene(scale=1.5, tilt_deg=3.0)
    n, d, k = fit_floor(P, valid, up)
    p = math.radians(20.0)
    up_true = np.array([0.0, -math.cos(p), -math.sin(p)])
    assert math.degrees(math.acos(n @ up_true)) < 0.5
    assert abs(-d - 1.5 * CAM_H) < 0.01


def test_height_labels_floor_and_box():
    P, valid, up, on_face = scene()
    n, d, _ = fit_floor(P, valid, up)
    lab = height_labels(P, valid, n, d, CAM_H)
    assert (lab[~valid] == UNKNOWN).all()
    floor_px = valid & ~on_face
    assert (lab[floor_px] != OBSTACLE).all()
    near = floor_px & (np.linalg.norm(P, axis=-1) < 4.5)  # beyond max_range (5 m): unknown
    assert (lab[near] == FLOOR).mean() > 0.95
    # the box face: points above 3 cm + 2 cm/m at ~1.1 m are obstacles; none is called floor above 2 cm
    hgt = (P @ n - d) * CAM_H / -d
    assert (lab[on_face & (hgt > 0.06)] == OBSTACLE).all()
    assert (lab[on_face & (hgt > 0.03)] != FLOOR).all()

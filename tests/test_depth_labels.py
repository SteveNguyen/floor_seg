"""Teacher labels without the models: floor plane fit and normal labels on a synthetic point map (a floor seen by
a camera pitched 20 deg down, with a 10 cm box face on it, the whole point map at the wrong scale x 1.5), and
the SAM-region obstacle vote."""
import math

import numpy as np

from floor_seg.depth_labels import FLOOR, OBSTACLE, UNKNOWN, fit_floor, normal_labels, region_obstacles

H, W, F = 90, 160, 80.0
CAM_H = 0.27


def scene(scale=1.5, tilt_deg=0.0):
    """Point map (H, W, 3), normals, the IMU 'up' (off by tilt_deg from the true one) and the box face mask.
    Floor everywhere below the horizon, a 10 cm tall box face 1.0-1.2 m ahead in the middle columns; sky rows
    invalid."""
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
    normals = np.broadcast_to(up_true, P.shape).copy()
    normals[on_face] = -f  # the face looks back at the camera
    a = math.radians(tilt_deg)
    up_imu = up_true + np.array([math.sin(a), 0.0, 0.0])  # IMU 'up' tilted sideways by ~tilt_deg
    return P * scale, valid, normals, up_imu / np.linalg.norm(up_imu), on_face


def test_fit_floor_recovers_the_plane_despite_scale_and_imu_tilt():
    P, valid, _, up, _ = scene(scale=1.5, tilt_deg=3.0)
    n, d, k = fit_floor(P, valid, up)
    p = math.radians(20.0)
    up_true = np.array([0.0, -math.cos(p), -math.sin(p)])
    assert math.degrees(math.acos(n @ up_true)) < 0.5
    assert abs(-d - 1.5 * CAM_H) < 0.01


def test_normal_labels_floor_and_box_face():
    P, valid, normals, up, on_face = scene()
    n, d, _ = fit_floor(P, valid, up)
    lab = normal_labels(P, valid, normals, n, d, CAM_H, margin_px=0)
    assert (lab[~valid] == UNKNOWN).all()
    floor_px = valid & ~on_face
    assert (lab[floor_px] != OBSTACLE).all()
    near = floor_px & (np.linalg.norm(P, axis=-1) < 4.5 * 1.5)  # beyond max_range (5 m): unknown
    assert (lab[near] == FLOOR).mean() > 0.95
    # the whole face is an obstacle, down to its contact with the floor (its normal is horizontal)
    assert (lab[on_face] == OBSTACLE).all()


def test_region_obstacles_fill_unknown_only_and_never_add_floor():
    regions = np.array([[1, 1, 1, 1, 2, 2, 2, 2]])
    lab = np.array([[OBSTACLE, OBSTACLE, UNKNOWN, FLOOR, FLOOR, FLOOR, UNKNOWN, UNKNOWN]], np.uint8)
    # region 1: 2 of 3 labelled pixels obstacle (< 90 %): unchanged
    assert (region_obstacles(regions, lab) == lab).all()
    lab[0, 3] = UNKNOWN  # region 1 now all-obstacle where labelled; region 2 all floor
    out = region_obstacles(regions, lab)
    assert out[0, :4].tolist() == [OBSTACLE] * 4
    assert out[0, 4:].tolist() == [FLOOR, FLOOR, UNKNOWN, UNKNOWN]

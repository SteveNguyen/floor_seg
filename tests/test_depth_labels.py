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


def wall_scene(soft=0.04):
    """Floor and a wall 1.5 m ahead (camera frame, pitched 20 deg down, metric). The point map is 'soft' at the
    contact: points within `soft` m of the corner are pulled to the corner, as a monocular point map smears it."""
    p = math.radians(20.0)
    up = np.array([0.0, -math.cos(p), -math.sin(p)])
    f = np.array([0, 0, 1.0]) - up[2] * up
    f /= np.linalg.norm(f)
    v, u = np.mgrid[0:H, 0:W].astype(float)
    rays = np.stack([(u - W / 2) / F, (v - H / 2) / F, np.ones_like(u)], -1)
    du, df = rays @ up, rays @ f
    t_floor = np.where(du < -1e-3, -CAM_H / np.where(du < -1e-3, du, -1), np.inf)
    t_wall = 1.5 / np.maximum(df, 1e-6)
    t = np.minimum(t_floor, t_wall)
    P = rays * t[..., None]
    is_wall = t_wall < t_floor
    hgt, fwd = P @ up + CAM_H, P @ f
    # smear: near the corner, floor points rise and wall points come forward
    corner = (np.abs(fwd - 1.5) < soft) & (hgt < soft)
    P[corner] = P[corner] + up * ((soft - np.abs(fwd[corner] - 1.5)) * 0.5)[:, None]
    return P, np.isfinite(P).all(-1), up, rays, is_wall


def test_walls_give_an_exact_floor_edge_despite_a_soft_contact():
    P, valid, up, rays, is_wall = wall_scene()
    n, d, _ = fit_floor(P, valid, up)
    plain = height_labels(P, valid, n, d, CAM_H, floor_tol=(0.006, 0.006), obst_min=(0.03, 0.03))
    lab = height_labels(P, valid, n, d, CAM_H, floor_tol=(0.006, 0.006), obst_min=(0.03, 0.03), rays=rays,
                        walls=True)
    # true heights (the scene before the smear) of the wall's pixels
    p = math.radians(20.0)
    up_true = np.array([0.0, -math.cos(p), -math.sin(p)])
    f = np.array([0, 0, 1.0]) - up_true[2] * up_true
    f /= np.linalg.norm(f)
    h_true = rays * (1.5 / np.maximum(rays @ (f / np.linalg.norm(f)), 1e-6))[..., None] @ up_true + CAM_H
    low_wall = is_wall & (h_true < 0.05)  # the wall's bottom 5 cm: the 'plinth'
    assert (plain[low_wall] == OBSTACLE).mean() < 0.5  # height alone leaves most of it unknown
    above_1cm = low_wall & (h_true > 0.015)  # below ~1 cm the wall is floor by the labels' own rule
    assert (lab[above_1cm] == OBSTACLE).mean() > 0.95
    # the plane's grounded span ends up to one 5 cm bin short of the image edge: a few edge pixels stay floor
    assert ((lab == FLOOR) & is_wall & (h_true > 0.015)).sum() <= 0.03 * above_1cm.sum()
    assert not ((lab == OBSTACLE) & ~is_wall).any()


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

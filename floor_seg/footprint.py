"""Footprint labels: floor the robot drove over later, projected back into an earlier frame of a Navette run.

Self-supervised floor labels on real frames (the idea of Watson et al., "Footprints and Free Space From a Single
Color Image", CVPR 2020): where the robot's base went in the next seconds was floor. Only floor is labelled;
everything else is left unknown (255).

Inputs, all in the run folder written by Navette: frames/<idx:06d>.jpg, steps.csv (one row per frame the loop
used: odometry pose x, y, the camera's heading, its height cam_h and its 'up' in the camera frame) and meta.json
(camera intrinsics K, D at the saved size; the run's [camera] body_z).

Geometry, as in Navette's scan: the camera is taken above the base centre (Navette ignores its few cm of
horizontal offset), at height cam_h above the floor, oriented by 'up' (camera frame: x right, y down, z optical
axis). A pixel's ray meets the floor plane at P = s d with s = -cam_h / (d . up). Its floor coordinates relative
to the camera are (forward, left) = (P . f, P . l), f the optical axis made horizontal, l = up x f.

    labels = footprint_labels(load_run(run_dir), row)   # uint8 H x W: 1 floor, 255 unknown
"""
import csv
import json
import math
import os
from dataclasses import dataclass

import cv2
import numpy as np

FLOOR, UNKNOWN = 1, 255
# the current [camera] body_z (robots/reachy_poussah.toml in navette). Runs up to 2026-11-19 were recorded with a
# guessed 0.325: their logged cam_h is shifted by the difference
BODY_Z = 0.217
GRID_M = 0.01      # top-down grid cell (m) on which the swept footprint is drawn
GRID_BACK_M = 1.0  # grid extent behind the camera (the path can start behind it after a turn)


@dataclass
class Run:
    """A Navette run's per-frame camera poses (arrays, one entry per steps.csv row) and its camera model."""
    dir: str
    K: np.ndarray
    D: np.ndarray
    size: tuple        # (W, H) of the saved frames
    frame: np.ndarray  # frame index (frames/<idx:06d>.jpg)
    t: np.ndarray      # s
    xy: np.ndarray     # (N, 2) odometry position of the base (m)
    heading: np.ndarray  # camera heading (rad), the base's plus the camera's in the base frame
    cam_h: np.ndarray  # camera height above the floor (m), corrected to BODY_Z
    up: np.ndarray     # (N, 3) unit 'up' in the camera frame
    driving: np.ndarray  # bool: the controller was not IDLE (True for runs that did not log it)


def _up_from_pitch(pitch_deg):
    """'up' in the camera frame for a camera pitched down by pitch_deg with no roll (runs that did not log up)."""
    p = math.radians(pitch_deg)
    return np.array([0.0, -math.cos(p), -math.sin(p)])


def load_run(run_dir):
    """The run's camera poses and model. Raises ValueError for a run without a recorded body_z (the first,
    pre-Navette runs: their camera height is unknown)."""
    meta = json.load(open(os.path.join(run_dir, "meta.json")))
    body_z = meta.get("config", {}).get("camera", {}).get("body_z")
    if body_z is None:
        raise ValueError(f"{run_dir}: no [camera] body_z in meta.json, camera height unknown")
    rb = meta["robot"]
    rows = list(csv.DictReader(open(os.path.join(run_dir, "steps.csv"))))
    up = np.array([[float(r[k]) for k in ("up_x", "up_y", "up_z")] if r.get("up_x") else
                   _up_from_pitch(float(r["pitch_down_deg"])) for r in rows])
    return Run(
        dir=run_dir, K=np.array(rb["K"], float), D=np.array(rb["D"], float), size=tuple(rb["image_resolution"]),
        frame=np.array([int(r["frame"]) for r in rows]),
        t=np.array([float(r["t"]) for r in rows]),
        xy=np.array([[float(r["x"]), float(r["y"])] for r in rows]),
        heading=np.radians([float(r["heading_deg"]) for r in rows]),
        cam_h=np.array([float(r["cam_h"]) for r in rows]) + BODY_Z - body_z,
        up=up / np.linalg.norm(up, axis=1, keepdims=True),
        driving=np.array([r.get("ctrl", "DRIVING") != "IDLE" for r in rows]))


def pixel_rays(K, D, size):
    """(H*W, 3) camera-frame ray of every pixel centre, row-major (undistorted with OpenCV's model K, D)."""
    W, H = size
    u, v = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    px = np.stack([u.ravel(), v.ravel()], 1)
    n = cv2.undistortPoints(px.reshape(-1, 1, 2), K, D).reshape(-1, 2)
    # OpenCV's few fixed iterations stay off near the edges of a wide-angle lens: refine by reprojecting
    # (fixed point n += (observed - projected) / focal)
    f = np.array([K[0, 0], K[1, 1]])
    for _ in range(20):
        P = np.concatenate([n, np.ones((len(n), 1))], 1)
        proj = cv2.projectPoints(P, np.zeros(3), np.zeros(3), K, D)[0].reshape(-1, 2)
        n = n + (px - proj) / f
    return np.concatenate([n, np.ones((len(n), 1))], 1)


def floor_coords(rays, up, cam_h, max_range=4.0):
    """(forward, left) floor coordinates (m) relative to the camera of each ray's floor point, and a bool mask of
    the rays that hit the floor within max_range (forward). up: unit 'up' in the camera frame."""
    f = np.array([0.0, 0.0, 1.0]) - up[2] * up  # optical axis, made horizontal
    f /= np.linalg.norm(f)
    l = np.cross(up, f)
    du = rays @ up
    ok = du < -1e-6  # pointing below the horizon
    s = np.where(ok, -cam_h / np.where(ok, du, -1.0), 0.0)
    P = rays * s[:, None]
    fwd, left = P @ f, P @ l
    return fwd, left, ok & (fwd < max_range)


def future_path(run, i, horizon_s=10.0, max_path_m=3.0, step_m=0.02):
    """The base's positions after row i, relative to the camera at row i as (forward, left) (m), resampled every
    step_m: rows up to horizon_s later and max_path_m of path. The path stops at the first row where the
    controller is IDLE (the robot may be carried then: odometry would not follow). None if row i is IDLE."""
    if not run.driving[i]:
        return None
    j = i + 1
    while j < len(run.t) and run.t[j] - run.t[i] <= horizon_s and run.driving[j]:
        j += 1
    pts = run.xy[i:j]
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    keep = cum <= max_path_m
    pts, cum = pts[keep], cum[keep]
    if cum[-1] > 0:  # resample along the path so the swept disc has no gaps
        s = np.arange(0.0, cum[-1] + 1e-9, step_m)
        pts = np.stack([np.interp(s, cum, pts[:, 0]), np.interp(s, cum, pts[:, 1])], 1)
    d = pts - run.xy[i]
    c, sn = math.cos(run.heading[i]), math.sin(run.heading[i])
    return np.stack([c * d[:, 0] + sn * d[:, 1], -sn * d[:, 0] + c * d[:, 1]], 1)


def footprint_labels(run, i, rays=None, radius=0.10, horizon_s=10.0, max_path_m=3.0, max_range=4.0):
    """uint8 (H, W) labels for the frame of steps row i: FLOOR where the floor point lies within radius of the
    base's future path, UNKNOWN elsewhere. radius: below the footprint's 0.13 m, a margin for odometry and
    calibration errors. rays: pixel_rays(run.K, run.D, run.size), passed to reuse it across frames."""
    W, H = run.size
    out = np.full(H * W, UNKNOWN, np.uint8)
    path = future_path(run, i, horizon_s, max_path_m)
    if path is None or len(path) < 2:
        return out.reshape(H, W)
    if rays is None:
        rays = pixel_rays(run.K, run.D, run.size)
    fwd, left, ok = floor_coords(rays, run.up[i], run.cam_h[i], max_range)
    # swept disc drawn on a top-down grid: rows = forward from -GRID_BACK_M, cols = left from -max_range
    n_f, n_l = int((max_range + GRID_BACK_M) / GRID_M), int(2 * max_range / GRID_M)
    grid = np.zeros((n_f, n_l), np.uint8)
    r_cells = int(round(radius / GRID_M))
    for a, b in path:
        cv2.circle(grid, (int((b + max_range) / GRID_M), int((a + GRID_BACK_M) / GRID_M)), r_cells, 1, -1)
    gi = ((fwd + GRID_BACK_M) / GRID_M).astype(int)
    gj = ((left + max_range) / GRID_M).astype(int)
    ok &= (gi >= 0) & (gi < n_f) & (gj >= 0) & (gj < n_l)
    hit = np.zeros_like(ok)
    hit[ok] = grid[gi[ok], gj[ok]] > 0
    out[hit] = FLOOR
    return out.reshape(H, W)

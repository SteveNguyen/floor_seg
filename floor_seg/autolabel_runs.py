"""Auto-label frames of recorded Navette runs into a training set (real frames, partial labels).

Labels: depth labels (floor_seg.depth_labels: MoGe-2 point map, floor plane, walls extended to the floor) merged
with footprint labels (floor_seg.footprint: where the robot drove next). A footprint floor fills an unknown
pixel; a footprint floor against a depth obstacle makes it unknown. Frames taken while the controller is
IDLE, frames whose floor plane is rejected, and frames with too few labelled pixels are skipped.

Output, the layout of the render sets so floor_seg.train reads it: <out>/<name>.jpg, <out>/<name>_label.png
(0 obstacle, 1 floor, 255 unknown) and <out>/stats.jsonl (name, house: the run's index, pitch, roll, h,
real: true). Names: <run folder>_<frame index:06d>.

    python -m floor_seg.autolabel_runs --runs ../hb_nav/logs/live_runs/robot2-* --every 12 --out data/real/auto_office
"""
import argparse
import json
import math
import os
import time

import cv2
import numpy as np

from floor_seg.depth_labels import FLOOR, OBSTACLE, UNKNOWN, DepthLabeller, fit_floor, height_labels
from floor_seg.footprint import footprint_labels, load_run, pixel_rays

# the setting chosen on the hand-labelled test frames (2026-12-01): floor precision 99.85 %
LABEL_KW = dict(floor_tol=(0.006, 0.006), obst_min=(0.03, 0.03), margin_px=6, walls=True)


def merge(dep, fp):
    """Depth labels with the footprint's floor: fills unknown pixels; against a depth obstacle -> unknown."""
    out = dep.copy()
    out[(fp == FLOOR) & (dep == OBSTACLE)] = UNKNOWN
    out[(fp == FLOOR) & (dep == UNKNOWN)] = FLOOR
    return out


def label_run(run_dir, house, out, every, min_labelled, labeller=None):
    """Label every `every`-th steps row of a run into out; returns (labeller, frames written, frames seen)."""
    run = load_run(run_dir)
    rays = pixel_rays(run.K, run.D, run.size)
    if labeller is None or not (np.allclose(labeller.kd[0], run.K) and np.allclose(labeller.kd[1], run.D)):
        old = labeller  # same MoGe model, new camera
        labeller = DepthLabeller(run.K, run.D, run.size)
        labeller.kd = (run.K, run.D)
        if old is not None:
            labeller.model, labeller.device = old.model, old.device
    name0 = os.path.basename(os.path.normpath(run_dir))
    stats = open(os.path.join(out, "stats.jsonl"), "a")
    n = seen = 0
    for i in range(0, len(run.frame), every):
        path = os.path.join(run_dir, "frames", f"{run.frame[i]:06d}.jpg")
        # IDLE: the robot sits with its head level (little floor in view) and may be on a desk or carried, so
        # the floor is not where cam_h says (the home runs' IDLE frames labelled a laptop keyboard as floor)
        if not run.driving[i] or not os.path.exists(path):
            continue
        seen += 1
        img = cv2.imread(path)
        und = cv2.remap(img, labeller.m1, labeller.m2, cv2.INTER_LINEAR)
        points, valid, normals = labeller.run_moge(cv2.cvtColor(und, cv2.COLOR_BGR2RGB))
        valid &= np.isfinite(points).all(-1)
        plane = fit_floor(points, valid, run.up[i])
        if plane is None:
            continue
        dep = labeller.to_frame(height_labels(points, valid, plane[0], plane[1], run.cam_h[i], normals,
                                              rays=labeller.rays2, **LABEL_KW))
        lab = merge(dep, footprint_labels(run, i, rays))
        if (lab != UNKNOWN).mean() < min_labelled:
            continue
        name = f"{name0}_{run.frame[i]:06d}"
        cv2.imwrite(os.path.join(out, name + ".jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(os.path.join(out, name + "_label.png"), lab)
        up = run.up[i]
        stats.write(json.dumps({"name": name, "house": house, "real": True, "h": float(run.cam_h[i]),
                                "pitch": math.degrees(math.asin(float(np.clip(-up[2], -1, 1)))),
                                "roll": math.degrees(math.atan2(-float(up[0]), -float(up[1])))}) + "\n")
        n += 1
    return labeller, n, seen


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="Navette run folders (frames/, steps.csv, meta.json)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--every", type=int, default=12, help="label one steps row in this many (8 per s: 12 = 1.5 s)")
    ap.add_argument("--min-labelled", type=float, default=0.2, help="skip frames with fewer labelled pixels")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    labeller, t0 = None, time.time()
    for k, d in enumerate(sorted(args.runs)):
        if not os.path.isdir(os.path.join(d, "frames")):
            continue
        try:
            labeller, n, seen = label_run(d, k + 1, args.out, args.every, args.min_labelled, labeller)
        except ValueError as e:  # no body_z: camera height unknown
            print(f"skip {d}: {e}", flush=True)
            continue
        print(f"{os.path.basename(d)}: {n} / {seen} frames labelled  ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()

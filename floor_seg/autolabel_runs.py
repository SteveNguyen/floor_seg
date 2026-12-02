"""Auto-label frames of recorded Navette runs into a training set (real frames, partial labels).

Labels (floor_seg.depth_labels.Teacher): MoGe-2 normals and floor plane, merged with footprint labels
(floor_seg.footprint: where the robot drove next), then SAM2 regions voted obstacle fill the unknown pixels. A
footprint floor fills an unknown pixel; a footprint floor against an obstacle makes it unknown. Frames taken
while the controller is IDLE, frames whose floor plane is rejected, and frames with too few labelled pixels are
skipped.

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

from floor_seg.depth_labels import FLOOR, OBSTACLE, UNKNOWN, Teacher, region_obstacles
from floor_seg.footprint import footprint_labels, load_run, pixel_rays


def merge(dep, fp):
    """Teacher labels with the footprint's floor: fills unknown pixels; against an obstacle -> unknown."""
    out = dep.copy()
    out[(fp == FLOOR) & (dep == OBSTACLE)] = UNKNOWN
    out[(fp == FLOOR) & (dep == UNKNOWN)] = FLOOR
    return out


def label_run(run_dir, house, out, every, min_labelled, teacher):
    """Label every `every`-th steps row of a run into out; returns (frames written, frames seen)."""
    run = load_run(run_dir)
    rays = pixel_rays(run.K, run.D, run.size)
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
        lab, regions = teacher(img, run.up[i], run.cam_h[i])
        if lab is None:
            continue
        lab = region_obstacles(regions, merge(lab, footprint_labels(run, i, rays)))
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
    return n, seen


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="Navette run folders (frames/, steps.csv, meta.json)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--every", type=int, default=12, help="label one steps row in this many (8 per s: 12 = 1.5 s)")
    ap.add_argument("--min-labelled", type=float, default=0.2, help="skip frames with fewer labelled pixels")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    teacher, t0 = Teacher(), time.time()
    for k, d in enumerate(sorted(args.runs)):
        if not os.path.isdir(os.path.join(d, "frames")):
            continue
        try:
            n, seen = label_run(d, k + 1, args.out, args.every, args.min_labelled, teacher)
        except ValueError as e:  # no body_z: camera height unknown
            print(f"skip {d}: {e}", flush=True)
            continue
        print(f"{os.path.basename(os.path.normpath(d))}: {n} / {seen} frames labelled  ({time.time() - t0:.0f} s)",
              flush=True)


if __name__ == "__main__":
    main()

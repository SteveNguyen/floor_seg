"""Teacher labels for real robot frames: floor / obstacle from MoGe-2 surface normals and floor plane, plus SAM2
regions for obstacle edges.

Steps, for one frame (Teacher):
  1. MoGe-2 (Microsoft, MIT: code and weights) on the raw frame, field of view left to MoGe. Feeding it an
     undistorted pinhole view instead (larger than the frame, with a black border, field of view given) bent the
     floor into a bowl: 5 % of the true floor came out more than 3 cm high (false obstacles on carpets) against
     0.1 % on the raw frame (108 hand-labelled frames, 2026-12-02);
  2. floor plane (fit_floor): heights along the IMU 'up' -> the most common height below the camera is the
     floor; then a least-squares plane on the points near it, twice. The point map is rescaled so the camera
     sits at the logged camera height above that plane (MoGe's metric scale is approximate);
  3. labels from the surface normals (normal_labels): floor = faces up and lies near the plane; obstacle = faces
     sideways (walls, plinths, furniture fronts) or stands clearly above the plane. Normals are local, so a
     slow warp of the point map barely moves them, and they flip sharply at a plinth where depth only bends;
  4. SAM2 regions (facebook/sam2.1-hiera-large, Apache-2.0) voted by those labels: a region whose labelled
     pixels are >= 90 % obstacle makes its unknown pixels obstacle (region_obstacles). Regions never add floor:
     on synthetic views a region mixing floor and a flat object, voted floor, doubled the false floor.

Scored on 200 ProcTHOR views (exact floor mask) and 108 hand-labelled real frames (2026-12-02), floor precision /
coverage: synthetic 98.8 % / 90 % (exact depth with the old height rule: 99.0 % / 91 %; the rest is flat objects
on the floor, a rug or a racket, which the masks call obstacle); real 99.8 % / 94 % with the footprint. Plinth /
wall base band labelled obstacle: 59 % synthetic, 73 % real.

    teacher = Teacher()
    lab, regions = teacher(bgr, up, cam_h)   # lab uint8 H x W: 1 floor, 0 obstacle, 255 unknown (None: no plane)
    lab = region_obstacles(regions, lab)     # after merging other floor evidence (the footprint) into lab
"""
import math

import cv2
import numpy as np

FLOOR, OBSTACLE, UNKNOWN = 1, 0, 255
MOGE_MODEL = "Ruicheng/moge-2-vitl-normal"
SAM_MODEL = "facebook/sam2.1-hiera-large"


def fit_floor(points, valid, up, max_range=3.0, band=0.03, iters=2, max_tilt_deg=4.0):
    """Floor plane (unit normal n pointing up, offset d: height = P . n - d) from a camera-frame point map.
    up: the IMU's unit 'up' in the camera frame, the first guess of n. Returns (n, d, n_inliers), or None
    when fewer than 500 points support a floor or the plane is more than max_tilt_deg from 'up' (a wrong
    plane, or a warped point map: a frame blurred by a fast turn; 2 of the 108 test frames)."""
    P = points[valid & np.isfinite(points).all(-1)]
    P = P[np.linalg.norm(P, axis=1) < max_range]
    if len(P) < 500:
        return None
    h = P @ up
    below = h[h < -0.05]  # the floor is below the camera
    if len(below) < 500:
        return None
    hist, edges = np.histogram(below, bins=200)
    k = np.argmax(hist)
    n, d = up.astype(np.float64), 0.5 * (edges[k] + edges[k + 1])
    for _ in range(iters):
        near = P[np.abs(P @ n - d) < band]
        if len(near) < 500:
            return None
        c = near.mean(0)
        n = np.linalg.svd(near - c, full_matrices=False)[2][-1]
        if n @ up < 0:
            n = -n
        if math.degrees(math.acos(min(1.0, float(n @ up)))) > max_tilt_deg:
            return None
        d = float(c @ n)
    return n, d, len(near)


def normal_labels(points, valid, normals, n, d, cam_h, floor_deg=10.0, floor_tol=(0.05, 0.03), side_deg=60.0,
                  obst_h=0.10, max_range=5.0, obst_max_range=2.5, margin_px=3):
    """uint8 labels from unit surface normals (camera frame, either sign) and the height above the plane (n, d),
    after rescaling so the camera is cam_h above it.
    floor: faces up (within floor_deg of n) and |height| < a + b r (r: distance; loose, only to keep table tops
    and beds out); obstacle, within obst_max_range: faces sideways (more than side_deg from n) or higher than
    obst_h; unknown otherwise (slopes, far points, invalid). Each class is eroded by margin_px (normals are
    smoothed over a few pixels at an edge)."""
    s = cam_h / max(-d, 1e-6)  # the camera is at height -d above the plane in MoGe's units
    P = points * s
    h = P @ n - d * s
    r = np.linalg.norm(P, axis=-1)
    c = np.abs(normals @ n)  # |cos| of the angle between the surface normal and up
    ok = valid & (r < max_range)
    floor = ok & (c > math.cos(math.radians(floor_deg))) & (np.abs(h) < floor_tol[0] + floor_tol[1] * r)
    obst = ok & (r < obst_max_range) & ((c < math.cos(math.radians(side_deg))) | (h > obst_h))
    if margin_px > 0:
        k = np.ones((2 * margin_px + 1, 2 * margin_px + 1), np.uint8)
        floor = cv2.erode(floor.astype(np.uint8), k) > 0
        obst = cv2.erode(obst.astype(np.uint8), k) > 0
    out = np.full(points.shape[:2], UNKNOWN, np.uint8)
    out[floor] = FLOOR
    out[obst & ~floor] = OBSTACLE
    return out


def region_obstacles(regions, lab, agree=0.9, min_labelled=0.3):
    """lab with the unknown pixels of obstacle regions made obstacle. regions: int map (0 = no region). A region
    is an obstacle when >= min_labelled of its pixels are labelled and >= agree of those are obstacle. Labelled
    pixels never change, and no pixel becomes floor."""
    ids = regions.ravel().astype(np.int64)
    lb = lab.ravel()
    nreg = int(ids.max()) + 1
    total = np.bincount(ids, minlength=nreg)
    n_obst = np.bincount(ids, weights=lb == OBSTACLE, minlength=nreg)
    n_lab = n_obst + np.bincount(ids, weights=lb == FLOOR, minlength=nreg)
    is_obst = (n_lab > 0) & (n_lab >= min_labelled * total) & (n_obst >= agree * n_lab)
    is_obst[0] = False
    out = lab.copy()
    out[(lab == UNKNOWN) & is_obst[regions]] = OBSTACLE
    return out


class Teacher:
    """MoGe-2 normals + floor plane, and SAM2 regions, for frames of any camera (MoGe estimates the field of
    view). Both models load on first use (GPU if any)."""

    def __init__(self, device=None):
        self.device, self.moge, self.sam = device, None, None

    def run_moge(self, rgb):
        """(points (H, W, 3) camera frame x right y down z forward, valid mask, unit normals) of an RGB frame."""
        import torch
        from moge.model.v2 import MoGeModel
        if self.moge is None:
            self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
            self.moge = MoGeModel.from_pretrained(MOGE_MODEL).to(self.device).eval()
        x = torch.tensor(rgb, dtype=torch.float32, device=self.device).permute(2, 0, 1) / 255
        with torch.no_grad():
            out = self.moge.infer(x)  # no fov_x: estimated from the image
        points = out["points"].float().cpu().numpy()
        valid = out["mask"].cpu().numpy().astype(bool) & np.isfinite(points).all(-1)
        return points, valid, out["normal"].float().cpu().numpy()

    def regions(self, rgb):
        """SAM2 automatic masks painted into one region map (floor_seg.label_real.region_map; 640 x 360)."""
        from PIL import Image
        from transformers import pipeline

        from floor_seg.label_real import region_map
        if self.sam is None:
            self.sam = pipeline("mask-generation", model=SAM_MODEL,
                                device=0 if self.device in (None, "cuda") else -1)
        # the settings of label_real (more, finer masks) but a 16 x 16 grid of prompt points instead of 32 x 32:
        # 3x faster (1.3 s instead of 3.8 s per frame on the laptop GPU), the same labels on the 308 scored frames
        # (2026-12-02); 32 points per batch fits next to MoGe in 8 GB
        out = self.sam(Image.fromarray(rgb), points_per_batch=32, points_per_crop=16, pred_iou_thresh=0.6,
                       stability_score_thresh=0.85)
        return region_map([np.asarray(m, bool) for m in out["masks"]])

    def __call__(self, bgr, up, cam_h):
        """(normal labels or None when no floor plane is found, SAM2 region map) of a BGR frame."""
        rgb = np.ascontiguousarray(bgr[:, :, ::-1])
        points, valid, normals = self.run_moge(rgb)
        plane = fit_floor(points, valid, up)
        if plane is None:
            return None, None
        return normal_labels(points, valid, normals, plane[0], plane[1], cam_h), self.regions(rgb)

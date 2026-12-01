"""Depth labels: floor / obstacle from a monocular point map (MoGe-2) and the floor plane, on real robot frames.

The same rule as the Infinigen labels: a pixel is floor when what it sees is less than ~1 cm above the floor,
an obstacle when it is clearly above it. Here the 3D points come from MoGe-2 (Microsoft, MIT licence: code and
weights) run on the frame, and the floor plane from the robot's IMU 'up' and camera height, refined on the
point map itself.

Steps, for one frame:
  1. undistort the wide-angle frame to a pinhole view (MoGe expects one), larger than the frame so its edges stay
     in view (undistort_maps);
  2. MoGe-2 point map in that view, field of view given (run_moge);
  3. floor plane (fit_floor): heights along the IMU 'up' -> the most common height below the camera is the
     floor; then a least-squares plane on the points near it, twice. The point map is rescaled so the camera
     sits at the logged camera height above that plane (MoGe's metric scale is approximate);
  4. labels from the height above the plane (height_labels), with tolerances that grow with distance (the point
     map's error does); in between, and below the floor (reflections on shiny floors), unknown;
  5. back to the original frame's pixels, nearest neighbour (to_frame).

    lab = DepthLabeller(run.K, run.D, run.size)(bgr, up, cam_h)   # uint8 H x W: 1 floor, 0 obstacle, 255 unknown
"""
import math

import cv2
import numpy as np

from floor_seg.footprint import pixel_rays

FLOOR, OBSTACLE, UNKNOWN = 1, 0, 255
MOGE_MODEL = "Ruicheng/moge-2-vitl-normal"


def undistort_maps(K, D, size, scale=1.5):
    """(K_new, map1, map2, new size): remap maps from the frame (K, D, size (W, H)) to a pinhole view with the
    same focal length, scale times larger, centred on the same point."""
    W, H = size
    W2, H2 = int(W * scale), int(H * scale)
    K_new = K.copy()
    K_new[0, 2] += (W2 - W) / 2
    K_new[1, 2] += (H2 - H) / 2
    m1, m2 = cv2.initUndistortRectifyMap(K, D, None, K_new, (W2, H2), cv2.CV_32FC1)
    return K_new, m1, m2, (W2, H2)


def fit_floor(points, valid, up, max_range=3.0, band=0.03, iters=2, max_tilt_deg=8.0):
    """Floor plane (unit normal n pointing up, offset d: height = P . n - d) from a camera-frame point map.
    up: the IMU's unit 'up' in the camera frame, the first guess of n. Returns (n, d, n_inliers), or None
    when fewer than 500 points support a floor or the plane is more than max_tilt_deg from 'up' (a wrong
    plane, or a frame blurred by a fast turn where the point map is unreliable)."""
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


def height_labels(points, valid, n, d, cam_h, normals=None, floor_tol=(0.01, 0.01), obst_min=(0.03, 0.02),
                  max_range=5.0, low_flat_m=0.15, flat_deg=20.0, margin_px=0):
    """uint8 labels from the height above the floor plane (n, d), after rescaling so the camera is cam_h above
    it. Tolerances (a, b) in metres grow with the distance r: floor when |height| < a + b r, obstacle when
    height > a + b r; unknown otherwise, beyond max_range and on invalid points.
    normals (optional, camera frame): a surface facing up (within flat_deg) lower than low_flat_m is left unknown
    rather than called an obstacle: a floor seen at the wrong height far away (the point map bends), a step, a
    low platform. margin_px: each class is eroded by that many pixels, the rest unknown (the point map is soft
    where an obstacle meets the floor)."""
    s = cam_h / max(-d, 1e-6)  # the camera is at height -d above the plane in MoGe's units
    P = points * s
    hgt = P @ n - d * s
    r = np.linalg.norm(P, axis=-1)
    ok = valid & (r < max_range)
    floor = ok & (np.abs(hgt) < floor_tol[0] + floor_tol[1] * r)
    obst = ok & (hgt > obst_min[0] + obst_min[1] * r)
    if normals is not None:
        flat = np.abs(normals @ n) > math.cos(math.radians(flat_deg))
        obst &= ~(flat & (hgt < low_flat_m))
    if margin_px > 0:
        k = np.ones((2 * margin_px + 1, 2 * margin_px + 1), np.uint8)
        floor = cv2.erode(floor.astype(np.uint8), k) > 0
        obst = cv2.erode(obst.astype(np.uint8), k) > 0
    out = np.full(points.shape[:2], UNKNOWN, np.uint8)
    out[floor] = FLOOR
    out[obst] = OBSTACLE
    return out


class DepthLabeller:
    """Depth labels for one camera (K, D, size of the saved frames). Loads MoGe-2 on first use (GPU if any)."""

    def __init__(self, K, D, size, scale=1.5, device=None, **label_kw):
        self.size, self.label_kw = size, label_kw
        self.K_new, self.m1, self.m2, self.size2 = undistort_maps(K, D, size, scale)
        # frame pixel -> pixel of the undistorted view (nearest), for mapping labels back
        rays = pixel_rays(K, D, size)
        u = self.K_new[0, 0] * rays[:, 0] / rays[:, 2] + self.K_new[0, 2]
        v = self.K_new[1, 1] * rays[:, 1] / rays[:, 2] + self.K_new[1, 2]
        self.back = (np.rint(u).astype(int), np.rint(v).astype(int))
        self.fov_x = math.degrees(2 * math.atan(self.size2[0] / 2 / self.K_new[0, 0]))
        self.device, self.model = device, None

    def run_moge(self, rgb):
        """(points (H2, W2, 3) camera frame x right y down z forward, valid mask, unit normals (H2, W2, 3)) of an
        RGB undistorted view."""
        import torch
        from moge.model.v2 import MoGeModel
        if self.model is None:
            self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
            self.model = MoGeModel.from_pretrained(MOGE_MODEL).to(self.device).eval()
        x = torch.tensor(rgb, dtype=torch.float32, device=self.device).permute(2, 0, 1) / 255
        with torch.no_grad():
            out = self.model.infer(x, fov_x=self.fov_x)
        return (out["points"].float().cpu().numpy(), out["mask"].cpu().numpy().astype(bool),
                out["normal"].float().cpu().numpy())

    def to_frame(self, lab2):
        """Labels of the undistorted view -> labels of the frame's pixels (nearest; outside the view: unknown)."""
        W, H = self.size
        u, v = self.back
        ok = (u >= 0) & (u < self.size2[0]) & (v >= 0) & (v < self.size2[1])
        out = np.full(W * H, UNKNOWN, np.uint8)
        out[ok] = lab2[v[ok], u[ok]]
        return out.reshape(H, W)

    def __call__(self, bgr, up, cam_h):
        und = cv2.remap(bgr, self.m1, self.m2, cv2.INTER_LINEAR)
        points, valid, normals = self.run_moge(cv2.cvtColor(und, cv2.COLOR_BGR2RGB))
        valid &= np.isfinite(points).all(-1)
        plane = fit_floor(points, valid, np.asarray(up, float))
        if plane is None:
            return np.full(self.size[::-1], UNKNOWN, np.uint8)
        n, d, _ = plane
        return self.to_frame(height_labels(points, valid, n, d, cam_h, normals, **self.label_kw))

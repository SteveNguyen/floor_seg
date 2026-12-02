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


def fit_floor(points, valid, up, max_range=3.0, band=0.03, iters=2, max_tilt_deg=4.0):
    """Floor plane (unit normal n pointing up, offset d: height = P . n - d) from a camera-frame point map.
    up: the IMU's unit 'up' in the camera frame, the first guess of n. Returns (n, d, n_inliers), or None
    when fewer than 500 points support a floor or the plane is more than max_tilt_deg from 'up' (a wrong
    plane, or a warped point map: a frame blurred by a fast turn, a far carpet bending up; good frames are within
    ~2 deg, 4 removes the office carpet frames labelled obstacle without losing the test frames' coverage)."""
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


def wall_planes(P, valid, n, cam_h, h_range=(0.05, 0.8), max_range=4.0, tol=0.03, min_pts=300, max_planes=8,
                bin_m=0.05, grounded_m=0.15, min_span_m=0.2, iters=300, seed=0):
    """Vertical planes standing on the floor (walls, plinths with what is above them, cabinet fronts, door
    frames), from a metric camera-frame point map P whose floor plane is P . n = -cam_h.

    A vertical plane is a line in the horizontal plane: sequential RANSAC on the points 5-80 cm above the floor
    (where the point map is reliable, unlike at the contact with the floor), projected on the floor. Each plane
    keeps only the stretches along it where it reaches down to the floor: 5 cm bins with an inlier lower than
    grounded_m. So a table's apron (no points down low) and a doorway (no points at all) are not extended down.
    Returns [(m, c, a, spans, seen)]: unit horizontal normal m, offset c (plane: P . m = c), unit direction a
    along the plane, spans [(t0, t1)] of grounded stretches along a (P . a), and seen: bool image of the pixels
    on the plane (within tol, 5-80 cm up, in a span)."""
    h = P @ n + cam_h
    r = np.linalg.norm(P, axis=-1)
    sel = valid & np.isfinite(h) & (h > h_range[0]) & (h < h_range[1]) & (r < max_range)
    if sel.sum() < min_pts:
        return []
    e1 = np.cross(n, [1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.cross(n, [0.0, 0.0, 1.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    xy_all = np.stack([P @ e1, P @ e2], -1)  # horizontal coordinates of every pixel's point
    rng = np.random.default_rng(seed)
    sel_idx = np.flatnonzero(sel)
    if len(sel_idx) > 40000:
        sel_idx = rng.choice(sel_idx, 40000, replace=False)
    xy, H = xy_all.reshape(-1, 2)[sel_idx], h.ravel()[sel_idx]
    planes, left = [], np.ones(len(xy), bool)
    for _ in range(max_planes):
        idx = np.nonzero(left)[0]
        if len(idx) < min_pts:
            break
        best = None
        for _ in range(iters):
            i, j = rng.choice(idx, 2, replace=False)
            dvec = xy[j] - xy[i]
            L = np.linalg.norm(dvec)
            if L < 0.1:
                continue
            nrm = np.array([-dvec[1], dvec[0]]) / L
            inl = idx[np.abs((xy[idx] - xy[i]) @ nrm) < tol]
            if best is None or len(inl) > len(best):
                best = inl
        if best is None or len(best) < min_pts:
            break
        c0 = xy[best].mean(0)  # least-squares line through the inliers
        dir2 = np.linalg.svd(xy[best] - c0, full_matrices=False)[2][0]
        nrm2 = np.array([-dir2[1], dir2[0]])
        inl = idx[np.abs((xy[idx] - c0) @ nrm2) < tol]
        left[inl] = False
        t = xy[inl] @ dir2
        lo = t.min()
        bins = ((t - lo) / bin_m).astype(int)
        grounded = np.zeros(bins.max() + 1, bool)
        grounded[bins[H[inl] < grounded_m]] = True
        spans, k = [], 0
        while k < len(grounded):  # runs of grounded bins
            if grounded[k]:
                k0 = k
                while k < len(grounded) and grounded[k]:
                    k += 1
                if (k - k0) * bin_m >= min_span_m:  # shorter: chair legs, clutter lined up by chance
                    spans.append((lo + k0 * bin_m, lo + k * bin_m))
            k += 1
        if spans:
            # the plane's pixels in the image (all selected points, not only the RANSAC sample), in a span
            along_all = xy_all @ dir2
            in_span = np.zeros(sel.shape, bool)
            for t0, t1 in spans:
                in_span |= (along_all >= t0) & (along_all <= t1)
            seen = sel & (np.abs((xy_all - c0) @ nrm2) < tol) & in_span
            m = nrm2[0] * e1 + nrm2[1] * e2
            a = dir2[0] * e1 + dir2[1] * e2
            planes.append((m, float(c0 @ nrm2), a, spans, seen))
    return planes


def cast_walls(rays, n, cam_h, planes, extend_px=40):
    """For camera rays (H, W, 3): True where the ray meets one of the vertical planes (inside a grounded span,
    between the floor and 1 m up) before it meets the floor, only below where the plane is seen: in the image
    columns of its pixels, from its lowest pixel down by at most extend_px. The plane is extended to the floor
    where it was seen, not across the image (planes fitted on clutter would otherwise paint floor)."""
    dn = rays @ n
    t_floor = np.where(dn < -1e-6, -cam_h / np.where(dn < -1e-6, dn, -1.0), np.inf)
    hit = np.zeros(rays.shape[:-1], bool)
    rows = np.arange(rays.shape[0])[:, None]
    for m, c, a, spans, seen in planes:
        dm = rays @ m
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(np.abs(dm) > 1e-6, c / dm, np.inf)
        ok = (t > 0) & (t < t_floor)
        Pw = rays * np.where(ok, t, 0.0)[..., None]
        hw = Pw @ n + cam_h
        along = Pw @ a
        inside = np.zeros_like(ok)
        for t0, t1 in spans:
            inside |= (along >= t0) & (along <= t1)
        low = np.where(seen.any(0), rays.shape[0] - 1 - np.argmax(seen[::-1], 0), -1)  # lowest seen row per column
        below = (rows > low) & (rows <= low + extend_px) & (low >= 0)
        hit |= ok & inside & (hw >= 0) & (hw < 1.0) & (below | seen)
    return hit


def height_labels(points, valid, n, d, cam_h, normals=None, floor_tol=(0.01, 0.01), obst_min=(0.03, 0.02),
                  max_range=5.0, obst_max_range=2.5, low_flat_m=0.15, flat_deg=20.0, margin_px=0, rays=None,
                  walls=False):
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
    # obstacles by height only within obst_max_range: farther, the point map bends the floor up (a far room
    # seen through a doorway came out 10+ cm high)
    obst = ok & (r < obst_max_range) & (hgt > obst_min[0] + obst_min[1] * r)
    if normals is not None:
        flat = np.abs(normals @ n) > math.cos(math.radians(flat_deg))
        obst &= ~(flat & (hgt < low_flat_m))
    wall = np.zeros_like(ok)
    if walls and rays is not None:
        # vertical planes (walls with their plinths, cabinet fronts) ray-cast down to the floor below where they
        # are seen: their bottom edge is the planes' intersection line, not the point map's soft contact
        # The planes come out a few cm off, which moves their floor line by tens of pixels on a wall seen at a
        # grazing angle: where the cast and the point map disagree (cast wall, point map floor) the pixel is
        # unknown; the cast alone decides only where the point map is unsure
        cast = valid & cast_walls(rays, n, cam_h, wall_planes(P, ok, n, cam_h))
        wall = cast & ~floor
        floor &= ~cast
    if margin_px > 0:
        # the margin is not needed against a wall edge (exact): the wall counts as floor when eroding the floor,
        # and is added back whole to the obstacles
        k = np.ones((2 * margin_px + 1, 2 * margin_px + 1), np.uint8)
        floor = (cv2.erode((floor | wall).astype(np.uint8), k) > 0) & floor
        obst = cv2.erode(obst.astype(np.uint8), k) > 0
    obst |= wall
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
        W2, H2 = self.size2  # rays of the undistorted (pinhole) view, for the wall ray-cast
        u2, v2 = np.meshgrid(np.arange(W2, dtype=float), np.arange(H2, dtype=float))
        self.rays2 = np.stack([(u2 - self.K_new[0, 2]) / self.K_new[0, 0], (v2 - self.K_new[1, 2]) / self.K_new[1, 1],
                               np.ones_like(u2)], -1)
        # the undistorted view is larger than the frame (for its field of view): MoGe also returns points on its
        # black border, which fitted fake walls cast across the floor. Pixels of the view inside the frame, eroded
        # by the interpolation's edge blur
        inside = cv2.remap(np.ones(size[::-1], np.uint8), self.m1, self.m2, cv2.INTER_NEAREST, borderValue=0)
        self.inview = cv2.erode(inside, np.ones((5, 5), np.uint8)) > 0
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
        return (out["points"].float().cpu().numpy(), out["mask"].cpu().numpy().astype(bool) & self.inview,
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
        return self.to_frame(height_labels(points, valid, n, d, cam_h, normals, rays=self.rays2, **self.label_kw))

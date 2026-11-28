"""Match pieces against the box art and decide where they go."""
from dataclasses import dataclass, field

import cv2
import numpy as np

from .features import sift_features
from .reference import Reference


@dataclass
class Placement:
    blob_index: int             # which blob (piece or group of touching pieces) in the photo
    contour: np.ndarray = field(repr=False)   # outline in the photo this placement covers
    status: str = "too-few-matches"            # placed | off-puzzle | wrong-size | too-few-matches
    in_group: bool = False      # True when cut out of a group of touching pieces
    matches: int = 0            # feature matches that fell on this outline
    inliers: int = 0            # matches that agree on one position
    M: np.ndarray = field(default=None, repr=False)   # 2x3: photo px -> box-art px
    scale: float = 0.0
    rotation_deg: float = 0.0   # positive = the piece must be turned clockwise
    on_puzzle: float = 0.0      # share of the placed outline that lands on the puzzle area
    points: np.ndarray = field(default=None, repr=False)   # photo positions of the agreeing matches

    @property
    def confidence(self) -> str:
        return "high" if self.inliers >= 12 else "medium"


def turn_hint(rotation_deg: float) -> str:
    a = ((rotation_deg + 180) % 360) - 180
    r = int(round(a / 15.0) * 15)
    if abs(r) < 15:
        return "already the right way up"
    if abs(r) == 180:
        return "turn it around (180°)"
    return f"turn {abs(r)}° {'clockwise' if r > 0 else 'counterclockwise'}"


def _fit(src, dst):
    M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=5,
                                         maxIters=10000, confidence=0.999)
    if M is None:
        return None, np.zeros(len(src), bool)
    return M, inl.ravel().astype(bool)


def _region_around(points, blob_mask, radius):
    """Outline of the part of a group that the given keypoints cover."""
    m = np.zeros_like(blob_mask)
    for x, y in points.astype(int):
        cv2.circle(m, (int(x), int(y)), radius, 255, -1)
    m = cv2.bitwise_and(m, blob_mask)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return max(cs, key=cv2.contourArea) if cs else None


def locate(ref: Reference, photo_bgr: np.ndarray, photo_mask: np.ndarray, contours,
           ratio: float = 0.85, min_inliers: int = 6, min_on_puzzle: float = 0.7,
           max_scale_ratio: float = 1.4, group_factor: float = 3.0, upscale: float = 2.0):
    """Return a list of Placements.

    A blob up to `group_factor` x the typical piece area is treated as one piece.
    Bigger blobs are groups of touching pieces: placements are peeled off one at a
    time (each RANSAC fit takes its inliers out of the pool), so every part of the
    group that matches a different spot gets its own outline.
    """
    if not contours:
        return []
    feats = sift_features(photo_bgr, photo_mask, upscale)
    areas = np.array([cv2.contourArea(c) for c in contours])
    typical = float(np.median(areas))
    radius = max(4, int(0.6 * np.sqrt(typical)))

    # 1. Match every photo keypoint to its nearest box-art keypoint (Lowe ratio test).
    src = dst = np.zeros((0, 2), np.float32)
    if len(feats.points) and len(ref.features.points) >= 2:
        flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=128))
        knn = flann.knnMatch(feats.descriptors, ref.features.descriptors, k=2)
        good = [p[0] for p in knn if len(p) == 2 and p[0].distance < ratio * p[1].distance]
        if good:
            src = feats.points[[m.queryIdx for m in good]]
            dst = ref.features.points[[m.trainIdx for m in good]]

    # 2. Which blob does each matched keypoint sit on?
    labels = np.zeros(photo_mask.shape, np.int32)
    for i, c in enumerate(contours):
        cv2.drawContours(labels, [c], -1, i + 1, -1)
    xs = np.clip(src[:, 0].astype(int), 0, labels.shape[1] - 1)
    ys = np.clip(src[:, 1].astype(int), 0, labels.shape[0] - 1)
    owner = labels[ys, xs]

    # 3. Fit position/rotation/size per piece, or several per group.
    out = []
    for i, c in enumerate(contours):
        idx = np.flatnonzero(owner == i + 1)
        if areas[i] <= group_factor * typical:
            p = Placement(i, c, matches=len(idx))
            if len(idx) >= 3:
                M, inl = _fit(src[idx], dst[idx])
                if M is not None:
                    p.M, p.inliers, p.points = M, int(inl.sum()), src[idx[inl]]
                    p.status = "candidate" if p.inliers >= min_inliers else p.status
            out.append(p)
            continue
        blob = np.zeros(photo_mask.shape, np.uint8)
        cv2.drawContours(blob, [c], -1, 255, -1)
        found = 0
        need = min_inliers + 2   # matches pooled from many pieces agree by chance more often
        while len(idx) >= need and found < 25:
            M, inl = _fit(src[idx], dst[idx])
            if M is None or inl.sum() < need:
                break
            region = _region_around(src[idx[inl]], blob, radius)
            if region is None:
                break
            out.append(Placement(i, region, "candidate", True, int(inl.sum()), int(inl.sum()), M,
                                 points=src[idx[inl]]))
            # Drop this placement's inliers and anything else that sits on the same part.
            inside = np.array([cv2.pointPolygonTest(region, (float(x), float(y)), False) >= 0
                               for x, y in src[idx]])
            idx = idx[~(inl | inside)]
            found += 1
        if not found:
            out.append(Placement(i, c, in_group=True, matches=int((owner == i + 1).sum())))

    # 4. The placed outline has to land on the puzzle, not on the box background.
    river = cv2.dilate(ref.mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    for p in out:
        if p.status != "candidate":
            continue
        p.scale = float(np.sqrt(abs(np.linalg.det(p.M[:, :2]))))
        p.rotation_deg = float(np.degrees(np.arctan2(p.M[1, 0], p.M[0, 0])))
        filled = np.zeros(photo_mask.shape, np.uint8)
        cv2.drawContours(filled, [p.contour], -1, 255, -1)
        warped = cv2.warpAffine(filled, p.M, (river.shape[1], river.shape[0]), flags=cv2.INTER_NEAREST)
        expected = cv2.contourArea(p.contour) * p.scale ** 2
        p.on_puzzle = float(np.count_nonzero(cv2.bitwise_and(warped, river))) / max(expected, 1.0)
        p.status = "placed" if p.on_puzzle >= min_on_puzzle else "off-puzzle"

    # 5. Pieces in one photo are all about the same size relative to the box:
    #    drop placements whose size disagrees with the confident ones.
    strong = [p.scale for p in out if p.status == "placed" and p.inliers >= 8]
    if len(strong) >= 3:
        med = float(np.median(strong))
        for p in out:
            if p.status == "placed" and abs(np.log(p.scale / med)) > np.log(max_scale_ratio):
                p.status = "wrong-size"
    return out

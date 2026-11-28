"""Draw results: numbered pieces in the photo next to where they go on the box art."""
import cv2
import numpy as np

COLORS = [(0, 0, 255), (0, 200, 255), (255, 0, 255), (0, 220, 0), (255, 140, 0), (255, 255, 0)]


def numbered(placements):
    """Placed pieces sorted by confidence, numbered from 1."""
    placed = sorted((p for p in placements if p.status == "placed"), key=lambda p: -p.inliers)
    return list(enumerate(placed, start=1))


def draw(ref, photo_bgr, contours, placements, height: int = 1400, show_rejected: bool = False):
    vp, va = photo_bgr.copy(), ref.art.copy()
    lw = max(2, photo_bgr.shape[1] // 400)
    if show_rejected:
        for p in placements:
            if p.status != "placed":
                cv2.drawContours(vp, [p.contour], -1, (90, 90, 90), lw)
    for n, p in numbered(placements):
        col = COLORS[(n - 1) % len(COLORS)]
        c = p.contour
        cv2.drawContours(vp, [c], -1, col, lw * 2)
        x, y, _, _ = cv2.boundingRect(c)
        cv2.putText(vp, str(n), (x, max(y - 6, 20)), cv2.FONT_HERSHEY_SIMPLEX, 1.2, col, 3)
        ca = cv2.transform(c.astype(np.float32), p.M).astype(np.int32)
        cv2.drawContours(va, [ca], -1, col, 3)
        mx, my = ca.reshape(-1, 2).mean(0).astype(int)
        for thick, color in ((5, (255, 255, 255)), (2, col)):
            cv2.putText(va, str(n), (mx - 10, my + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, thick)

    left = cv2.resize(vp, (int(vp.shape[1] * height / vp.shape[0]), height))
    rw = int(va.shape[1] * height / va.shape[0])
    right = cv2.resize(va, (rw, height))
    if rw > left.shape[1] * 1.6:   # wide art: scale to a sensible width instead
        right = cv2.resize(va, (int(left.shape[1] * 1.6), int(va.shape[0] * left.shape[1] * 1.6 / va.shape[1])))
        right = cv2.copyMakeBorder(right, 0, height - right.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(30, 30, 30))
    return np.hstack([left, np.full((height, 12, 3), 30, np.uint8), right])

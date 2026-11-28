"""The box picture: find the puzzle artwork on the box photo and the area pieces can sit on."""
from dataclasses import dataclass

import cv2
import numpy as np

from .features import Features, sift_features


@dataclass
class Reference:
    art: np.ndarray          # BGR crop of the puzzle artwork
    mask: np.ndarray         # 255 where the puzzle is (the river), 0 on the box background
    offset: tuple            # (x, y) of the crop inside the original box photo
    features: Features


def puzzle_area_mask(box_bgr: np.ndarray) -> np.ndarray:
    """Mask of the printed puzzle on the box.

    The artwork is bright and colorful; the box background is dark. The largest
    bright connected region is the puzzle. Works for this puzzle's maze shape and
    for ordinary rectangular puzzles alike.
    """
    hsv = cv2.cvtColor(box_bgr, cv2.COLOR_BGR2HSV)
    _, s, v = cv2.split(hsv)
    m = (((s > 60) & (v > 90)) | (v > 170)).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return np.full(m.shape, 255, np.uint8)
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (labels == biggest).astype(np.uint8) * 255


def load_reference(box_bgr: np.ndarray, crop=None, upscale: float = 2.0) -> Reference:
    """Crop the artwork (automatically unless `crop=(x0, y0, x1, y1)` is given) and compute its features."""
    mask = puzzle_area_mask(box_bgr)
    if crop is None:
        x, y, w, h = cv2.boundingRect(mask)
        pad = int(0.02 * max(w, h))
        x0, y0 = max(x - pad, 0), max(y - pad, 0)
        x1, y1 = min(x + w + pad, box_bgr.shape[1]), min(y + h + pad, box_bgr.shape[0])
    else:
        x0, y0, x1, y1 = crop
    art = box_bgr[y0:y1, x0:x1].copy()
    art_mask = mask[y0:y1, x0:x1].copy()
    return Reference(art=art, mask=art_mask, offset=(x0, y0), features=sift_features(art, None, upscale))

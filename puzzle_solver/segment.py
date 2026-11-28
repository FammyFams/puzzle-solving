"""Cut puzzle pieces out of a photo of pieces lying on a plain dark surface."""
import cv2
import numpy as np


def piece_mask(bgr: np.ndarray) -> np.ndarray:
    """255 on pieces, 0 on the table.

    Pieces are colorful or bright; a dark table is neither. Glare from a ceiling
    light is bright too, so avoid it when taking the photo.
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    _, s, v = cv2.split(hsv)
    m = (((s > 70) & (v > 70)) | (v > 170)).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2)
    return m


def find_pieces(bgr: np.ndarray, min_area_frac: float = 0.0004, max_area_frac: float = 0.25):
    """Return (mask, contours) for every blob big enough to be a piece.

    Touching pieces come back as one blob; matching still works on them, the
    outline just covers more than one piece.
    """
    mask = piece_mask(bgr)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    total = mask.shape[0] * mask.shape[1]
    keep = [c for c in contours if min_area_frac * total < cv2.contourArea(c) < max_area_frac * total]
    clean = np.zeros_like(mask)
    cv2.drawContours(clean, keep, -1, 255, -1)
    return cv2.bitwise_and(mask, clean), keep

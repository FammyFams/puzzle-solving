"""SIFT keypoints + descriptors, tuned for small puzzle pieces."""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Features:
    points: np.ndarray       # (N, 2) float32, in original-image pixels
    descriptors: np.ndarray  # (N, 128) float32, RootSIFT


def sift_features(bgr: np.ndarray, mask=None, upscale: float = 2.0) -> Features:
    """Detect SIFT features.

    - CLAHE evens out lighting differences between the printed box and the pieces.
    - Upscaling 2x finds many more keypoints on small pieces (6 -> ~20 placed pieces in the first test).
    - RootSIFT descriptors match a bit more reliably than plain SIFT.
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    if upscale != 1:
        gray = cv2.resize(gray, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_CUBIC)
        if mask is not None:
            mask = cv2.resize(mask, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_NEAREST)
    sift = cv2.SIFT_create(contrastThreshold=0.015, edgeThreshold=15)
    kps, desc = sift.detectAndCompute(gray, mask)
    if desc is None:
        return Features(np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32))
    desc = desc / (desc.sum(axis=1, keepdims=True) + 1e-7)
    desc = np.sqrt(desc).astype(np.float32)
    pts = np.array([k.pt for k in kps], np.float32) / upscale
    return Features(pts, desc)

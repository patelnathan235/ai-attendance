"""Colour-texture features for face anti-spoofing.

Printed photos and screen replays lose fine skin texture and shift the
chrominance distribution (paper/ink gamut, screen moiré, glare). Following
Boulkenafet, Komulainen & Hadid, "Face Spoofing Detection Using Colour Texture
Analysis" (IEEE TIFS 2016), we compute uniform LBP histograms on each channel
of the HSV and YCbCr colour spaces at two radii and concatenate them.

Feature vector: 2 colour spaces x 3 channels x 2 radii x 59 bins = 708 dims.
"""
from __future__ import annotations

import cv2
import numpy as np
from skimage.feature import local_binary_pattern

FEATURE_VERSION = "colour_lbp_v1"
FACE_SIZE = 64
LBP_CONFIG = ((8, 1), (8, 2))
N_BINS = 59  # non-rotation-invariant uniform LBP with P=8


def colour_lbp(face_rgb: np.ndarray) -> np.ndarray:
    if face_rgb is None or face_rgb.size == 0 or min(face_rgb.shape[:2]) < 16:
        raise ValueError("face crop too small")
    face = cv2.resize(face_rgb, (FACE_SIZE, FACE_SIZE), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(face, cv2.COLOR_RGB2HSV)
    ycc = cv2.cvtColor(face, cv2.COLOR_RGB2YCrCb)
    feats = []
    for space in (hsv, ycc):
        for c in range(3):
            channel = space[..., c]
            for p, r in LBP_CONFIG:
                codes = local_binary_pattern(channel, p, r, method="nri_uniform")
                hist, _ = np.histogram(codes, bins=N_BINS, range=(0, N_BINS))
                feats.append(hist.astype(np.float32) / max(1, hist.sum()))
    return np.concatenate(feats)


FEATURE_DIM = 2 * 3 * len(LBP_CONFIG) * N_BINS

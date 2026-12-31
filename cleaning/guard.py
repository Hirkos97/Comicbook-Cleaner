"""The guard at the end: is the cleaned page still the same picture as the scan?"""
from __future__ import annotations

import math

import cv2
import numpy as np

# ==== the code ====


FIDELITY_EDGE_MIN = 0.80     # line/lettering structure agreement
FIDELITY_TONE_MIN = 0.85     # overall light/dark layout agreement (tone fixes legitimately change this)
FIDELITY_EDGE_STRONG = 0.93  # when lines and lettering agree this well nothing has moved, ...
FIDELITY_TONE_FLOOR = 0.60   # ... and the tone check only has to rule out a gross change: white balance can reverse which of paper and a tinted panel is lighter
FIDELITY_EMPTY_LINES = 0.02   # v0.36.93: a page with less than this share of lines (strong edges; a blank endpaper 0.0001, a page with a short inscription 0.008, every golden
                              # page 0.136 and more) has no light/dark layout to compare: what the tone check saw there was the stain the cleaning removed, and it put the
                              # page back unchanged ('this image is not whitening at all', Nast 0002). Only the line check is made on such a page.
FIDELITY_LINE_STEP = 60.0     # (the edge strength, on the 1000 px grey page, that counts as a line)


# --------------------------------------------------------------------------- #
# Fidelity guard: the result must be the same picture as the original
# --------------------------------------------------------------------------- #


def fidelity_ok(e: float, t: float, lines: float | None = None) -> bool:
    """Is the cleaned page convincingly the same picture as the original (see fidelity()). `lines` (v0.36.93): the original's share of lines
    (page_line_share); on a page with almost none the tone comparison is not made."""
    if e < FIDELITY_EDGE_MIN:
        return False
    if lines is not None and lines < FIDELITY_EMPTY_LINES:
        return True
    return t >= FIDELITY_TONE_MIN or (e >= FIDELITY_EDGE_STRONG and t >= FIDELITY_TONE_FLOOR)


def page_line_share(ref: np.ndarray) -> float:
    """v0.36.93: share of the page (outer 4% left out, as in fidelity()) with a strong edge: a line, lettering, a picture's outline."""
    y = cv2.cvtColor(ref, cv2.COLOR_RGB2GRAY)
    k = min(1.0, 1000.0 / max(y.shape))
    if k < 1:
        y = cv2.resize(y, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(y.astype(np.float32) * (255.0 if y.dtype != np.uint8 and float(y.max()) <= 1.01 else 1.0), (0, 0), 1.2)      # (v0.37.65: pure white is 1.0000001 here, and every such page counted as almost empty)
    m = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
    my, mx = int(0.04 * m.shape[0]), int(0.04 * m.shape[1])
    if m.shape[0] - 2 * my >= 32 and m.shape[1] - 2 * mx >= 32:
        m = m[my:m.shape[0] - my, mx:m.shape[1] - mx]
    return float((m > FIDELITY_LINE_STEP).mean())


def _pearson(a, b):
    a, b = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    a -= a.mean(); b -= b.mean()
    d = math.sqrt(float((a * a).sum() * (b * b).sum()))
    return 1.0 if d < 1e-9 else float((a * b).sum() / d)


def fidelity(ref: np.ndarray, out: np.ndarray):
    """Compare the cleaned page with the original (geometrically aligned).
    Returns (edge_corr, tone_corr). Cleaning may change tone, noise and edge
    crispness but must not add, move or remove anything."""
    def gray(a):
        y = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
        k = min(1.0, 1000.0 / max(y.shape))
        return cv2.resize(y, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else y

    a, b = gray(ref), gray(out)

    def grad(y):
        g = cv2.GaussianBlur(y, (0, 0), 1.2)
        return cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))

    edge = _pearson(grad(a), grad(b))
    # Band-pass: remove page-wide lighting (stain / shadow removal legitimately changes it) and compare only
    # the layout of light and dark shapes, so moved or missing content is still caught.
    def band(y):
        y = y.astype(np.float32)
        return cv2.GaussianBlur(y, (0, 0), 6) - cv2.GaussianBlur(y, (0, 0), 60)

    # The outer 4% of the page is left out of the tone comparison: scan shading and the dark rim along a scanned edge are
    # exactly what cleaning is meant to remove, and on a page with a coloured panel on tinted paper, the white balance also
    # changes how light that border is against the panel. Lines and lettering are still compared everywhere (edge above).
    A, B = band(a), band(b)
    my, mx = int(0.04 * A.shape[0]), int(0.04 * A.shape[1])
    if A.shape[0] - 2 * my >= 32 and A.shape[1] - 2 * mx >= 32:
        A, B = A[my:A.shape[0] - my, mx:A.shape[1] - mx], B[my:B.shape[0] - my, mx:B.shape[1] - mx]
    tone = _pearson(A, B)
    return edge, tone

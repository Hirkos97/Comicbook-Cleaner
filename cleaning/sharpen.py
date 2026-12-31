"""Noise and blur: measuring them and taking them out."""
from __future__ import annotations

import math

import cv2
import numpy as np

from cleaning.basics import Options, to_u8

# ==== the code ====


# --------------------------------------------------------------------------- #
# 3. Denoise
# --------------------------------------------------------------------------- #
def estimate_noise(rgb: np.ndarray, info):
    """Luminance noise sigma on a 0..255 scale, measured on flat paper if possible."""
    Y = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    H, W = Y.shape
    if info is not None:
        m = cv2.resize(info["mask"].astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
        m = cv2.erode(m, np.ones((7, 7), np.uint8))
        if int(m.sum()) > 5000:
            res = Y - cv2.GaussianBlur(Y, (0, 0), 2.0)
            v = res[m > 0]
            return float(1.4826 * np.median(np.abs(v - np.median(v))) * 255.0), "paper"
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)   # Immerkaer fallback
    r = cv2.filter2D(Y, cv2.CV_32F, k)[1:-1, 1:-1]
    return float(1.4826 * np.median(np.abs(r)) / 6.0 * 255.0), "global"


FORCE_MIN_NOISE = 2.0          # a forced Reduce noise works as if the page had at least this much noise (sigma, 0-255)


def forced(opts, key):
    """v0.36.97: True when the step `key` was forced on by hand for this page (Options.force)."""
    return key in (getattr(opts, "force", None) or ())


def denoise(rgb: np.ndarray, sigma255: float, lum_gain: float, opts: Options):
    """Non-local-means denoise applied ONLY to flat areas. Anything with structure
    (linework, lettering, halftone dots, hatching) is left exactly as it was."""
    s = sigma255 * lum_gain
    if forced(opts, "denoise") and opts.denoise > 0:
        s = max(s, FORCE_MIN_NOISE)                          # v0.36.97: forced on: denoise even a page measured as clean
    if opts.denoise <= 0 or s < 1.5:
        return rgb, None
    h = float(np.clip(1.0 * s * opts.denoise, 1.0, 12.0))
    hc = float(np.clip(1.5 * h + 2.0, 3.0, 18.0))
    bgr = np.ascontiguousarray(to_u8(rgb)[..., ::-1])
    nl = cv2.fastNlMeansDenoisingColored(bgr, None, h, hc, 7, 21)
    nl = np.ascontiguousarray(nl[..., ::-1]).astype(np.float32) / 255.0
    Y = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    g = cv2.GaussianBlur(Y, (0, 0), 1.0)
    gm = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3),
                       cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)) / 8.0
    gm = cv2.dilate(gm, np.ones((5, 5), np.uint8))
    lo = 0.02 + 0.6 * (s / 255.0)
    protect = np.clip((gm - lo) / 0.05, 0.0, 1.0)
    protect = cv2.GaussianBlur(protect, (0, 0), 1.0)[..., None]
    return rgb * protect + nl * (1.0 - protect), h


# --------------------------------------------------------------------------- #
# 4. Deblur
# --------------------------------------------------------------------------- #
def estimate_blur_sigma(Y: np.ndarray):
    """Estimate the Gaussian blur sigma (px) from the sharpest strong edges.
    For a step edge of height A blurred by sigma, the peak slope is A/(sigma*sqrt(2*pi))."""
    pre = 0.7
    g = cv2.GaussianBlur(Y, (0, 0), pre)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    gm = cv2.magnitude(gx, gy)
    A = cv2.dilate(g, np.ones((11, 11), np.uint8)) - cv2.erode(g, np.ones((11, 11), np.uint8))
    peak = gm >= cv2.dilate(gm, np.ones((5, 5), np.uint8)) - 1e-7
    sel = peak & (A > 0.4) & (gm > 0.01)
    n = int(sel.sum())
    if n < 300:
        return None, n
    sig = A[sel] / (2.5066 * gm[sel])
    s_total = float(np.percentile(sig, 25))
    return math.sqrt(max(s_total ** 2 - pre ** 2, 0.0)), n


def deblur(rgb: np.ndarray, sigma: float, strength: float, iters: int) -> np.ndarray:
    """Richardson-Lucy on luminance with a Gaussian PSF, halo-clamped and blended
    in only near edges so flat areas / noise are not amplified."""
    ycc = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    Y = np.ascontiguousarray(ycc[..., 0])
    eps = 0.02
    obs = Y + eps
    est = obs.copy()
    for _ in range(iters):
        bl = cv2.GaussianBlur(est, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)
        ratio = obs / np.maximum(bl, 1e-4)
        est *= cv2.GaussianBlur(ratio, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)
    sharp = est - eps
    r = max(1, int(math.ceil(sigma)))
    k = np.ones((2 * r + 1, 2 * r + 1), np.uint8)
    sharp = np.clip(sharp, cv2.erode(Y, k), cv2.dilate(Y, k))      # no overshoot / halos
    g = cv2.GaussianBlur(Y, (0, 0), 0.8)
    gm = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3),
                       cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)) / 8.0
    gm = cv2.dilate(gm, np.ones((5, 5), np.uint8))
    w = np.clip((gm - 0.012) / 0.04, 0.0, 1.0)
    w = cv2.GaussianBlur(w, (0, 0), 1.0) * min(1.0, strength)
    ycc[..., 0] = Y + (sharp - Y) * w
    return np.clip(cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB), 0, 1)

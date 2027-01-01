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


DENOISE_INK = (0.05, 0.10)     # v0.37.75 (pale tan paper): brightness steps from this on are linework or strong dots
DENOISE_EDGE = (2.0, 4.0)      # ... and colour steps (Lab units per pixel) from this on are the edge of a colour; what lies between is flat colour
DENOISE_FLAT_PX = 1750         # ... on scans up to this high only
DENOISE_DOTS = (12.5, 14.0)    # ... and only where the printing dots are this faint (Lab L, spread round their mean; light skin, sky and grass 8 - 12, a floor or shaded cloth 14 - 17)
LINE_LENGTH = 11               # ... a thin faint line: this long at least (px on a page 1400 px high) ...
LINE_STANDS_OUT = (2.5, 4.5)   # ... and this much darker (Lab L) along it than across it
DENOISE_FLAT_L = (58.0, 66.0)  # ... evened only where it is this light (skin, sky, grass, yellow; dark hair and clothes keep their dots)
DENOISE_FLAT_SIGMA = 20.0      # ... at this scale (px on a page 1400 px high)
DENOISE_FLAT_DE = (13.0, 20.0) # ... a pixel this far (Lab) from the colour round it is drawing and stays


def faint_lines(rgb: np.ndarray, k: float = 1.0) -> np.ndarray:
    """0..1: thin faint drawn lines (the outline of a tear, floor boards), told from printing dots: along a line every pixel is darker than what is round it, along a row of
    dots only some are. The darkness is averaged along short strokes in 16 directions; a line stands out in ONE of them, dots and grain in all alike."""
    L = cv2.cvtColor(np.ascontiguousarray(rgb, np.float32), cv2.COLOR_RGB2LAB)[..., 0]
    dark = np.clip(cv2.GaussianBlur(L, (0, 0), 5.0 * k) - cv2.GaussianBlur(L, (0, 0), 0.8 * k), -10.0, 30.0)
    n = max(7, int(round(LINE_LENGTH * k)) | 1)
    best = np.full(L.shape, -1e3, np.float32)
    total = np.zeros(L.shape, np.float32)
    for i in range(16):
        t = np.pi * i / 16.0
        ker = np.zeros((n, n), np.float32)
        c, dx, dy = n // 2, np.cos(t) * (n // 2), np.sin(t) * (n // 2)
        cv2.line(ker, (int(round((c - dx) * 16)), int(round((c - dy) * 16))), (int(round((c + dx) * 16)), int(round((c + dy) * 16))), 1.0, 1, cv2.LINE_AA, 4)
        m = cv2.filter2D(dark, cv2.CV_32F, ker / ker.sum())
        best = np.maximum(best, m)
        total += m
    return np.clip((best - total / 16.0 - LINE_STANDS_OUT[0]) / (LINE_STANDS_OUT[1] - LINE_STANDS_OUT[0]), 0.0, 1.0)


def brightness_steps(rgb: np.ndarray) -> np.ndarray:
    g = cv2.GaussianBlur(cv2.cvtColor(np.ascontiguousarray(rgb, np.float32), cv2.COLOR_RGB2GRAY), (0, 0), 1.0)
    return cv2.dilate(cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)) / 8.0, np.ones((5, 5), np.uint8))


def even_light_flats(rgb: np.ndarray, gm: np.ndarray, raw: np.ndarray):
    """v0.37.75 'Colour washed out or lost' (Girls' Love Stories 75, page 16): the faint printing dots of light skin and sky were smoothed in one spot and left in the next, and
    the colour steps made blotches of it. Every area of light flat colour between lines and colour edges is evened within itself: its colour goes to the colour of the area
    round it (never across a line). Lines, dark colour and anything that clearly differs from its area stay. `gm`: the page's brightness steps; `raw`: the page before any smoothing. -> (image, 0..1 how far evened)"""
    H, W = rgb.shape[:2]
    if max(H, W) > DENOISE_FLAT_PX:                         # a big scan shows its dots and fine hatching clearly (they do not mottle): nothing to even, and hatching to lose
        return rgb, np.zeros((H, W), np.float32)
    k = max(1.0, max(H, W) / 1400.0)
    lines = faint_lines(raw, k)
    f = np.ascontiguousarray(rgb, np.float32)
    lab = cv2.cvtColor(f, cv2.COLOR_RGB2LAB)
    sm = cv2.GaussianBlur(lab, (0, 0), 1.6 * k)
    ge = np.sqrt(sum(cv2.Sobel(sm[..., i], cv2.CV_32F, 1, 0, ksize=3) ** 2 + cv2.Sobel(sm[..., i], cv2.CV_32F, 0, 1, ksize=3) ** 2 for i in range(3))) / 8.0 * k
    flat = ((gm < DENOISE_INK[1]) & (ge < DENOISE_EDGE[1]) & (sm[..., 0] > DENOISE_FLAT_L[0]) & (cv2.dilate(lines, np.ones((3, 3), np.uint8)) < 0.5)).astype(np.uint8)
    flat = cv2.erode(flat, np.ones((3, 3), np.uint8))
    n, lbl, st, _c = cv2.connectedComponentsWithStats(flat, connectivity=4)
    sg = DENOISE_FLAT_SIGMA * k
    pad, rim = int(np.ceil(2.5 * sg)), int(np.ceil(5.0 * k))
    target, wgt = lab.copy(), np.zeros((H, W), np.float32)
    kr = np.ones((2 * rim + 1, 2 * rim + 1), np.uint8)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < 120 * k * k:
            continue
        x, y, bw, bh = (int(v) for v in st[i, :4])
        x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(W, x + bw + pad), min(H, y + bh + pad)
        m = (lbl[y0:y1, x0:x1] == i).astype(np.float32)
        px, s1 = lab[y0:y1, x0:x1], sm[y0:y1, x0:x1]
        w, t = m, None
        for _ in range(2):                                   # (the second time without what differs from the first answer: a blush, a drawn shadow)
            den = cv2.GaussianBlur(w, (0, 0), sg)
            t = cv2.GaussianBlur(px * w[..., None], (0, 0), sg) / np.maximum(den, 1e-4)[..., None]
            w = m * np.clip((DENOISE_FLAT_DE[1] - np.linalg.norm(s1 - t, axis=-1)) / (DENOISE_FLAT_DE[1] - DENOISE_FLAT_DE[0]), 0.0, 1.0)
        near = cv2.dilate(m, kr) * (den > 1e-3)             # the area and the few pixels up to its lines
        d = np.linalg.norm(np.where((m > 0)[..., None], s1, px) - t, axis=-1)       # (inside the area the spot counts, not the single dot; at its rim every pixel: a line stays)
        a = near * np.clip((DENOISE_FLAT_DE[1] - d) / (DENOISE_FLAT_DE[1] - DENOISE_FLAT_DE[0]), 0.0, 1.0)
        a = a * np.clip((t[..., 0] - DENOISE_FLAT_L[0]) / (DENOISE_FLAT_L[1] - DENOISE_FLAT_L[0]), 0.0, 1.0)
        a = a * (1.0 - lines[y0:y1, x0:x1])
        a = np.where((lbl[y0:y1, x0:x1] > 0) & (m == 0), 0.0, a)              # (another area's pixels are its own)
        up = a > wgt[y0:y1, x0:x1]
        target[y0:y1, x0:x1][up] = t[up]
        wgt[y0:y1, x0:x1][up] = a[up]
    # wholly or not at all: strong dots (a floor, a shaded cheek) are taken for lines in one spot and not in the next; evened in part they made a worm-eaten pattern
    L0 = cv2.cvtColor(np.ascontiguousarray(raw, np.float32), cv2.COLOR_RGB2LAB)[..., 0]
    room = cv2.erode((cv2.GaussianBlur(L0, (0, 0), 2.5 * k) > 55.0).astype(np.float32), np.ones((3, 3), np.uint8))
    d2 = np.minimum((L0 - cv2.GaussianBlur(L0, (0, 0), 2.0 * k)) ** 2, 400.0)
    dots = np.sqrt(cv2.GaussianBlur(d2 * room, (0, 0), 12.0 * k) / np.maximum(cv2.GaussianBlur(room, (0, 0), 12.0 * k), 0.02))
    wgt = wgt * np.clip((DENOISE_DOTS[1] - dots) / (DENOISE_DOTS[1] - DENOISE_DOTS[0]), 0.0, 1.0)
    out = cv2.cvtColor((lab + (target - lab) * wgt[..., None]).astype(np.float32), cv2.COLOR_LAB2RGB)
    return np.where((wgt > 0)[..., None], np.clip(out, 0, 1), f).astype(np.float32), wgt


def denoise(rgb: np.ndarray, sigma255: float, lum_gain: float, opts: Options, tan: bool = False):
    """Non-local-means denoise applied ONLY to flat areas. Anything with structure
    (linework, lettering, halftone dots, hatching) is left exactly as it was.
    `tan` (v0.37.75): the faint dots of light skin lie right at the limit of 'structure': smoothed in one spot, kept in the next, a face came out mottled. There, only what is
    near real linework or strong dots is kept; the faint dots of a flat colour are smoothed all alike."""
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
    if tan:                                                  # (the smoothing leaves the dots standing wherever they repeat: they look like a pattern to it)
        nl, evened = even_light_flats(nl, gm, rgb)
        protect = protect * (1.0 - evened)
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

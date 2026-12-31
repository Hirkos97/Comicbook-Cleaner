"""Straightening a page, cutting blank edges, centring, trim and rotate by hand."""
from __future__ import annotations

import math
import threading

import cv2
import numpy as np

from cleaning.basics import WEDGE_INK_DE, WEDGE_MIN_PAPER, _as_float, _edge_profiles, _page_paper_lab, to_u8
from cleaning.paper import analyze_paper

# ==== the code ====


# --------------------------------------------------------------------------- #
# 1. Deskew
# --------------------------------------------------------------------------- #
def _refine_skew(edges: np.ndarray, coarse: float, span: float = 0.7, step: float = 0.05):
    """Fine-tune the angle by maximising row/column edge-projection sharpness."""
    h, w = edges.shape
    e = cv2.dilate(edges, np.ones((2, 2), np.uint8)).astype(np.float32) / 255.0
    centre = (w / 2.0, h / 2.0)
    angles = np.arange(coarse - span, coarse + span + 1e-9, step)
    scores = []
    for a in angles:
        M = cv2.getRotationMatrix2D(centre, float(a), 1.0)
        r = cv2.warpAffine(e, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
        scores.append(float((r.sum(1) ** 2).sum() + (r.sum(0) ** 2).sum()))
    scores = np.array(scores)
    i = int(scores.argmax())
    if i in (0, len(scores) - 1):
        return None  # no interior peak: the evidence is not clean enough
    y0, y1, y2 = scores[i - 1], scores[i], scores[i + 1]
    denom = y0 - 2 * y1 + y2
    off = 0.5 * (y0 - y2) / denom if denom != 0 else 0.0
    return float(angles[i] + np.clip(off, -1, 1) * step)


def _profile_skew(gray: np.ndarray, max_angle: float):
    """Second opinion on the page's tilt for pages whose straight lines are hand-drawn and wobbly: rotate the dark
    printing through a range of small angles and take the angle at which panel borders and gutters line up best
    (sharpest row / column projections). Returns (angle_deg, gain) where gain is how much sharper the best angle is
    than no rotation (1.0 = no better); the angle uses the same sign as estimate_skew."""
    H, W = gray.shape
    s = min(1.0, 900.0 / max(H, W))
    g = cv2.resize(gray, (max(8, round(W * s)), max(8, round(H * s))), interpolation=cv2.INTER_AREA) if s < 1 else gray
    dark = (g < 0.35).astype(np.float32)
    h, w = dark.shape
    angs = np.arange(-max_angle, max_angle + 1e-6, 0.1)
    score = np.zeros(len(angs))
    for i, a in enumerate(angs):
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), float(a), 1.0)
        r = cv2.warpAffine(dark, M, (w, h), flags=cv2.INTER_LINEAR)
        r = r[int(0.04 * h):h - int(0.04 * h), int(0.04 * w):w - int(0.04 * w)]       # ignore the rotated border
        score[i] = float((np.diff(r.sum(1)) ** 2).sum() + (np.diff(r.sum(0)) ** 2).sum())
    score = np.convolve(score, np.ones(3) / 3.0, mode="same")
    k = int(np.argmax(score[1:-1])) + 1 if len(score) > 2 else int(np.argmax(score))
    at0 = score[int(np.argmin(np.abs(angs)))]
    return float(angs[k]), float(score[k] / max(at0, 1e-9))


_CANNY_LOCK = threading.Lock()


def canny_same_everywhere(img8: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """cv2.Canny that gives the same edges on every computer. OpenCV cuts the picture into one strip per thread and the strip
    borders change which weak edges are kept, so one page gave a slightly different edge map - and so a slightly different
    straightening angle and a sub-pixel different page - on a 2-core and on a 16-core PC. Here it runs on one thread (a few ms);
    the lock keeps two workers from changing the thread count under each other."""
    with _CANNY_LOCK:
        try:
            n = int(cv2.getNumThreads())
        except Exception:
            n = 0
        try:
            cv2.setNumThreads(1)
            return cv2.Canny(img8, lo, hi, L2gradient=True)
        finally:
            if n > 0:
                cv2.setNumThreads(n)


SKEW_PROFILE_STRONG = 2.0     # the projection method's angle is taken on its own when it beats 'no rotation' by this much (1.06 when the straight lines agree; Willie Williams 27: 2.6; the usfaf016 cover, 1.6, is left as 0.36.81 had it)


def estimate_skew(rgb: np.ndarray, max_angle: float):
    """Return (angle_deg, confidence, n_lines). Positive = rotate counter-clockwise
    (OpenCV convention) to straighten the page."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    H, W = gray.shape
    s = min(1.0, 1600.0 / max(H, W))
    if s < 1.0:
        gray = cv2.resize(gray, (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA)
    g8 = to_u8(cv2.GaussianBlur(gray, (0, 0), 1.0))
    sh, sw = g8.shape
    mag = cv2.magnitude(cv2.Sobel(g8, cv2.CV_32F, 1, 0, ksize=3),
                        cv2.Sobel(g8, cv2.CV_32F, 0, 1, ksize=3))
    hi = float(np.percentile(mag, 93))
    if hi < 40:
        return 0.0, 0.0, 0
    edges = canny_same_everywhere(g8, 0.5 * hi, hi)

    m = min(sh, sw)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 1800, threshold=int(0.10 * m),
                            minLineLength=int(0.18 * m), maxLineGap=int(0.02 * max(sh, sw)))
    if lines is None:
        return 0.0, 0.0, 0

    lim = max_angle + 2.0
    devs, wts = [], []
    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
        dx, dy = float(x2 - x1), float(y2 - y1)
        a = math.degrees(math.atan2(dy, dx))
        if a > 90:
            a -= 180
        elif a <= -90:
            a += 180
        if abs(a) <= lim:                    # roughly horizontal
            dev = a
        elif abs(a) >= 90 - lim:             # roughly vertical
            dev = a - math.copysign(90.0, a)
        else:
            continue                         # intentionally angled art
        devs.append(dev)
        wts.append(math.hypot(dx, dy))
    if len(devs) < 3:
        return 0.0, 0.0, len(devs)

    devs, wts = np.array(devs), np.array(wts)
    order = np.argsort(devs)
    cum = np.cumsum(wts[order])
    med = float(devs[order][np.searchsorted(cum, cum[-1] / 2.0)])
    agree = np.abs(devs - med) <= 0.4
    conf = float(wts[agree].sum() / wts.sum())
    n = int(agree.sum())
    if n < 3 or conf < 0.55:
        # hand-drawn panel borders are rarely dead straight: ask the projection method, and accept its angle only if it
        # clearly beats "no rotation" and agrees with where the (scattered) straight lines are centred
        try:
            pa, gain = _profile_skew(gray, max_angle)
        except Exception:
            return 0.0, conf, n
        if abs(pa - med) <= 0.5 and gain >= 1.06 and abs(pa) >= 0.15:
            return float(pa), max(conf, 0.56), n
        if gain >= SKEW_PROFILE_STRONG and abs(pa) >= 0.15:
            # v0.36.82 ('page crooked', Willie Williams 27: 0.8 deg): where the long straight lines are mostly drawn art at many angles their centre says little,
            # and the rows of the page lining up this much better is evidence enough on its own
            return float(pa), max(conf, 0.56), n
        return 0.0, conf, n

    refined = _refine_skew(edges, med)
    angle = refined if (refined is not None and abs(refined - med) <= 0.7) else med
    return float(angle), conf, n


def rotate_inset(W: int, H: int, angle: float):
    """Margins (x, y) that rotation leaves without real image data."""
    t = math.radians(abs(angle))
    sn, cs = math.sin(t), math.cos(t)
    return (int(math.ceil(H / 2.0 * sn + W / 2.0 * (1 - cs))) + 4,
            int(math.ceil(W / 2.0 * sn + H / 2.0 * (1 - cs))) + 4)


def _paper_edge_profiles(rgb: np.ndarray):
    """v0.36.39: 'there is a smudge added on the right near the top.' The empty corner wedges that straightening leaves are filled from the page's own edge colour, but where
    the picture runs to the page edge (a panel border, dark art) that colour is INK, and it was smeared across the wedge. Edge positions that are not paper (more than
    WEDGE_INK_DE from the page's paper colour, or clearly darker) are replaced by the paper colour found along the same side (interpolated between the paper positions
    around them); a page whose edge is mostly not paper (a cover printed to the edge) keeps the plain edge colour as before."""
    pr = _edge_profiles(rgb)
    allp = np.concatenate([pr[k] for k in pr]).astype(np.float32)
    lab = cv2.cvtColor(np.clip(allp, 0, 1).reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3)
    pale = (lab[:, 0] >= np.percentile(lab[:, 0], 55)) & (np.hypot(lab[:, 1], lab[:, 2]) <= 48.0)
    if pale.sum() < 20:
        return pr
    P = np.median(lab[pale], axis=0)
    isp = (np.linalg.norm(lab - P, axis=1) <= WEDGE_INK_DE) & (lab[:, 0] >= P[0] - 7.0)
    if float(isp.mean()) < WEDGE_MIN_PAPER:
        return pr
    Pm = np.median(allp[isp], axis=0)
    out, i0 = {}, 0
    for k in pr:
        n = len(pr[k]); ok = isp[i0:i0 + n]; i0 += n
        if ok.all():
            out[k] = pr[k]
            continue
        if not ok.any():
            out[k] = np.tile(Pm, (n, 1)).astype(np.float32)
            continue
        idx = np.nonzero(ok)[0]
        v = np.stack([np.interp(np.arange(n), idx, pr[k][idx, c]) for c in range(3)], 1).astype(np.float32)
        out[k] = cv2.GaussianBlur(v.reshape(-1, 1, 3), (1, 0), 0, sigmaY=14.0).reshape(-1, 3)
    return out


def rotated_page_cuts(W: int, H: int, angle: float):
    """Straightening by `angle` on the padded canvas leaves empty corner wedges that are filled from the page's edge colour. The cuts
    (left, top, right, bottom) in canvas pixels that remove every filled pixel by keeping the biggest axis-aligned rectangle of real
    picture (found side by side, so it need not be centred). A cover is cut back to this, so nothing invented stays on it."""
    th = math.radians(abs(angle))
    sn, cs = math.sin(th), math.cos(th)
    nW, nH = int(math.ceil(W * cs + H * sn)), int(math.ceil(W * sn + H * cs))
    M = cv2.getRotationMatrix2D((W / 2.0, H / 2.0), angle, 1.0)
    M[0, 2] += (nW - W) / 2.0
    M[1, 2] += (nH - H) / 2.0
    valid = cv2.warpAffine(np.ones((H, W), np.float32), M, (nW, nH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    bad = cv2.dilate((valid < 0.999).astype(np.uint8), np.ones((3, 3), np.uint8))      # (a pixel of margin: the resampled edge is blended)
    if not bad.any():
        return (0, 0, 0, 0)
    ii = cv2.integral(bad)                                   # sum of invalid pixels in any rectangle, in O(1)
    def cnt(y0, y1, x0, x1):
        return int(ii[y1, x1] - ii[y0, x1] - ii[y1, x0] + ii[y0, x0])
    l, t, r, b = 0, 0, nW, nH                                # the rectangle is [t:b, l:r]
    while r - l > 64 and b - t > 64:
        sides = {"l": cnt(t, b, l, l + 1), "r": cnt(t, b, r - 1, r), "t": cnt(t, t + 1, l, r), "b": cnt(b - 1, b, l, r)}
        k, n = max(sides.items(), key=lambda kv: kv[1])
        if n == 0:
            break
        if k == "l": l += 1
        elif k == "r": r -= 1
        elif k == "t": t += 1
        else: b -= 1
    if r - l <= 64 or b - t <= 64:
        return (0, 0, 0, 0)
    return (l, t, nW - r, nH - b)


TRIM_INK_DE = 7.0        # a real pixel this far (Lab) from the page's paper colour is ink / art, not blank paper
TRIM_INK_STRONG = 45.0   # a piece of ink with a pixel this far (Lab) from the paper is real print (black ink, strong colour), not a faint speck of dirt
TRIM_BIG_AREA = 300      # ... and a pale piece at least this big (and TRIM_SPECK long) is a part of the picture too
TRIM_SPECK = 14
TRIM_PIECE_AREA = 120    # a dark piece at least this big counts as art wherever it is (a page number); smaller ones only beside big art
TRIM_NEAR_FRAC = 0.03    # 'beside' = within this share of the short side
TRIM_KEEP_FRAC = 0.020   # paper kept clear of the art (share of the short side, at least TRIM_KEEP_MIN px): a trim never leaves less margin than this
TRIM_KEEP_MIN = 6
TRIM_MIN = 3             # a trim smaller than this is not worth making
TRIM_EDGE_STAIN = 20.0   # a piece that touches the page's outer edge and is no stronger than this (Lab) is edge staining or a scan shadow, not art: it never decides where the art is
TRIM_MAX_FRAC = 0.12     # never trim more than this share of a side (v0.36.41: back to 0.12; 0.36.40 had 0.15, which cut too much of a worn edge)


def rotation_wedge_depths(W: int, H: int, angle: float):
    """How far (left, top, right, bottom, in canvas pixels) each side of a padded straightening has to be cut to remove every filled wedge (the biggest rectangle of
    real picture, see rotated_page_cuts), and the mask of real picture (True) / filled wedge (False) on that canvas. Returns (cuts, real)."""
    th = math.radians(abs(angle))
    sn, cs = math.sin(th), math.cos(th)
    nW, nH = int(math.ceil(W * cs + H * sn)), int(math.ceil(W * sn + H * cs))
    M = cv2.getRotationMatrix2D((W / 2.0, H / 2.0), angle, 1.0)
    M[0, 2] += (nW - W) / 2.0
    M[1, 2] += (nH - H) / 2.0
    valid = cv2.warpAffine(np.ones((H, W), np.float32), M, (nW, nH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    good = cv2.erode((valid >= 0.999).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0      # (the resampled edge is blended: a pixel of margin)
    return rotated_page_cuts(W, H, angle), good


def trim_blank_edges(img: np.ndarray, W: int, H: int, angle: float, rim=None, centre: bool = True, legacy: bool = False):
    """v0.36.39: 'the inside pages: you fixed the skew and there is a thin white section down the left side that is not part of the page. This is the part I want to
    trim. If a page is deskewed, we should try to maintain the original page size and trim down the empty space if possible.' Straightening on a padded canvas leaves
    empty corner wedges (filled with paper) and the damaged rim of a scan (rebuilt as paper) is not part of the page either. Step 1: for each side, the rim / wedge zone is
    cut off as far as it is EMPTY: the cut never goes past the deepest wedge or rebuilt rim of that side, and stops short of the first art (ink, lettering, a panel border),
    so no picture is ever cut; where art reaches the edge the border stays (a badly skewed page keeps the border it needs).
    Step 2 ('try to put the art centered with equal white space to the left and to the right or top and bottom'): the wider of two opposite margins is trimmed down to
    the narrower one (never below a small clear margin), so the art sits in the middle of the page. Only empty paper is ever removed.
    `img` is the finished padded page (W x H = the scan before straightening), `rim` the {side: px} the page-side rebuild painted. Returns (l, t, r, b) pixels to cut."""
    h, w = img.shape[:2]
    depths, good = rotation_wedge_depths(W, H, angle)
    if good.shape != (h, w):
        return (0, 0, 0, 0)
    ext = _art_margins(img, good, legacy=legacy)
    if ext is None:
        return (0, 0, 0, 0)
    m, keep = ext
    rim = rim or {}
    limit = {"left": max(depths[0], int(rim.get("left", 0))), "top": max(depths[1], int(rim.get("top", 0))),
             "right": max(depths[2], int(rim.get("right", 0))), "bottom": max(depths[3], int(rim.get("bottom", 0)))}
    cap = int(TRIM_MAX_FRAC * min(h, w))
    # step 1: a side's wedge / rim zone is cut only when that takes ALL of it and leaves a clear margin (a partial cut would only eat the page's real margin and leave the wedge)
    cut = {}
    for side in m:
        full = min(limit[side], cap)
        cut[side] = full if (full >= TRIM_MIN and m[side] - full >= keep) else 0
    # step 2: equal white space left / right and top / bottom (the wider margin is trimmed down to the narrower one, never below the clear margin)
    if centre:
        for a_, b_ in (("left", "right"), ("top", "bottom")):
            ra, rb = m[a_] - cut[a_], m[b_] - cut[b_]
            M = max(min(ra, rb), keep)
            if abs(ra - rb) >= 2 * TRIM_MIN:
                for s_, rem in ((a_, ra), (b_, rb)):
                    if rem > M:
                        cut[s_] += rem - M
    return (cut["left"], cut["top"], cut["right"], cut["bottom"])


def _art_margins(img: np.ndarray, good=None, small_near: bool = True, legacy: bool = False):
    """The empty paper between the art and each side of a finished page: ({side: px}, clear margin px) or None (no paper to judge by, or no art found).
    What counts as art: a big piece of ink (a panel border, lettering, even a pale one), a dark or strongly coloured piece of some size (a page number), or a small dark piece
    right beside big art (a full stop, a letter's dot). The specks and hair lines of dirt that are left in a margin are not, so one speck does not decide where the art is.
    `good` (optional) is the mask of real picture (not the filled corner wedges of a straightened page). `small_near` False leaves out the third kind (small dark pieces beside big art): used
    to centre the art, where a few dark specks of dirt near the frame must not decide where the art is."""
    h, w = img.shape[:2]
    P = _page_paper_lab(img)
    if P is None:
        return None
    keep = max(TRIM_KEEP_MIN, int(round(TRIM_KEEP_FRAC * min(h, w))))
    lab = cv2.cvtColor(cv2.GaussianBlur(np.ascontiguousarray(img, dtype=np.float32), (0, 0), 0.8), cv2.COLOR_RGB2LAB)
    de = np.linalg.norm(lab - P[None, None, :], axis=2)
    ink = (de > TRIM_INK_DE)
    if good is not None:
        ink &= good                                                  # only real picture counts: the filled wedge is not art
    ink = ink.astype(np.uint8)
    n, _lbl, st, _c = cv2.connectedComponentsWithStats(ink, connectivity=8)
    if n < 2:
        return None
    bw, bh, ar = st[1:, cv2.CC_STAT_WIDTH], st[1:, cv2.CC_STAT_HEIGHT], st[1:, cv2.CC_STAT_AREA]
    peak = np.zeros(n, np.float32)                                      # the darkest / most coloured pixel of each piece of ink
    sel = ink > 0
    np.maximum.at(peak, _lbl[sel], de[sel])
    peak = peak[1:]
    big = (ar >= TRIM_BIG_AREA) & (np.maximum(bw, bh) >= TRIM_SPECK)
    strong = peak >= TRIM_INK_STRONG
    isbig = np.zeros(n, bool)
    isbig[1:] = big
    r_ = max(30, int(TRIM_NEAR_FRAC * min(h, w)))
    near = cv2.dilate(isbig[_lbl].astype(np.uint8), np.ones((2 * r_ + 1, 2 * r_ + 1), np.uint8)) > 0
    cx = np.clip(np.round(_c[1:, 0]).astype(int), 0, w - 1)
    cy = np.clip(np.round(_c[1:, 1]).astype(int), 0, h - 1)
    art = big | (strong & (ar >= TRIM_PIECE_AREA))
    if small_near:
        art = art | (strong & (ar >= 12) & near[cy, cx])
    x0, y0 = st[1:, cv2.CC_STAT_LEFT], st[1:, cv2.CC_STAT_TOP]
    x1, y1 = x0 + bw, y0 + bh
    on_edge = (x0 <= 1) | (y0 <= 1) | (x1 >= w - 1) | (y1 >= h - 1)
    if not legacy:                                                  # (legacy: the 0.36.39 rule, which had no edge-stain exception: used only to work out the size 0.36.39 would have given the page)
        art = art & ~(on_edge & (peak < TRIM_EDGE_STAIN))           # a faint stain along the page's edge is not art
    if not art.any():
        return None
    x0, y0, x1, y1 = x0[art], y0[art], x1[art], y1[art]
    return {"left": int(x0.min()), "top": int(y0.min()), "right": int(w - x1.max()), "bottom": int(h - y1.max())}, keep


SMUDGE_PROFILE_DRIFT = 0.005   # v0.37.24: a followed frame line stays within this share of the side's length of its outermost point (a straightened page leans < 0.3 deg); further in is art
SMUDGE_BLACK = 26.0       # Lab lightness below which a pixel is black ink


def _art_core(lab: np.ndarray, de: np.ndarray):
    """Black ink and strongly coloured print (never a grey smudge): the pixels that say where the art is."""
    L = lab[..., 0]
    C = np.hypot(lab[..., 1], lab[..., 2])
    return (L < SMUDGE_BLACK) | ((C >= 25.0) & (de >= 25.0))


def _frame_profile(lm: np.ndarray, side: str, g: int):
    """Where a long straight frame line really is, row by row (left / right frame) or column by column (top / bottom): a scanned page is slightly turned, so a frame line drifts by
    several pixels along its length and one fixed edge would leave a streak hugging the line's far end inside the art. Takes the mask of long straight runs `lm`, the side and the
    line's overall position `g`; looks for the line within a few pixels of it. Gaps are filled from the rows that have the line and the profile is median-smoothed. Returns an int
    array (one position per row / column; exclusive edge for right / bottom) or None."""
    m = lm if side in ("left", "right") else lm.T
    n, span = m.shape
    far = side in ("right", "bottom")
    lo, hi = (max(0, g - 40), min(span, g + 12)) if far else (max(0, g - 12), min(span, g + 40))
    if hi - lo < 2:
        return None
    sub = m[:, lo:hi]
    have = sub.any(1)
    if int(have.sum()) < 0.3 * n:
        return None
    if far:
        pos = lo + (sub.shape[1] - 1 - np.argmax(sub[:, ::-1], axis=1)) + 1
    else:
        pos = lo + np.argmax(sub, axis=1)
    # v0.37.24 ('this is getting cropped weird on the sides'): where the frame line breaks off (a balloon over it, a faint line) the first long run further in was taken for it - a
    # tree trunk, a leg 20-40 px inside the panel - and everything outside that was painted as paper. A frame line only leans a little: a row whose run lies further than that from
    # the line's outermost point does not have the line; it is filled in from the rows that do.
    drift = max(6, int(np.ceil(SMUDGE_PROFILE_DRIFT * n)))
    have = have & ((pos >= g - drift) if far else (pos <= g + drift))
    if int(have.sum()) < 0.3 * n:
        return None
    k = np.arange(n)
    prof = np.interp(k, k[have], pos[have].astype(np.float64))
    pad = 20
    prof = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(prof, pad, mode="edge"), 2 * pad + 1), axis=1)
    return prof.astype(np.int32)


ART_FLAG_SHARE = 0.10          # more than this share of the printed art changed by more than ART_FLAG_DE by the stronger steps (blend, smudges) ...
ART_FLAG_MEAN = 3.0            # ... or its mean change is more than this (Lab units): the page is flagged for a look
ART_FLAG_DE = 10.0


def art_change(before: np.ndarray, after: np.ndarray, box=None):
    """How much the printed art was changed between two states of the page (by the stronger steps of v0.36.40): the share of the printed pixels (not paper) that moved by more than
    ART_FLAG_DE (Lab), and the mean move, with `flag` True when either is past ART_FLAG_SHARE / ART_FLAG_MEAN. `box` (x0, y0, x1, y1) limits it to the art, else the page less its outer 3%."""
    h, w = before.shape[:2]
    if after.shape != before.shape or min(h, w) < 64:
        return {"share": 0.0, "mean": 0.0, "flag": False}
    lb = cv2.cvtColor(np.ascontiguousarray(before, dtype=np.float32), cv2.COLOR_RGB2LAB)
    la = cv2.cvtColor(np.ascontiguousarray(after, dtype=np.float32), cv2.COLOR_RGB2LAB)
    de = np.linalg.norm(la - lb, axis=2)
    P = _page_paper_lab(before)
    if P is None:
        return {"share": 0.0, "mean": 0.0, "flag": False}
    printed = np.linalg.norm(lb - P[None, None, :], axis=2) > TRIM_INK_DE
    region = np.zeros((h, w), bool)
    if box is not None:
        bx0, by0, bx1, by1 = [int(v) for v in box]
        region[max(0, by0):min(h, by1), max(0, bx0):min(w, bx1)] = True
    else:
        mx, my = int(0.03 * w), int(0.03 * h)
        region[my:h - my, mx:w - mx] = True
    sel = printed & region
    n = int(sel.sum())
    if n < 500:
        return {"share": 0.0, "mean": 0.0, "flag": False}
    share = float(((de > ART_FLAG_DE) & sel).sum() / n)
    mean = float(de[sel].mean())
    return {"share": round(share, 4), "mean": round(mean, 3), "flag": bool(share > ART_FLAG_SHARE or mean > ART_FLAG_MEAN)}


CENTRE_MAX_FRAC = 0.12     # the art is never centred by cutting more than this share of the page's side from one margin


def centre_blank_margins(img: np.ndarray, cap=None):
    """v0.36.41 (was: shift the art and add paper in 0.36.40; 'Do not make inside pages larger than in 0.36.39 just to center by padding / shifting'): 'The art is not centered. It is too far
    right' / 'the art is shifted more to the left' / 'The white space on the left is much shorter than in the right. The art should be more centralized on older comics.' Where the empty
    paper on two opposite sides of the art is unequal, the WIDER margin is trimmed down to the narrower one (never below a small clear margin, never more than CENTRE_MAX_FRAC of that
    side), so the art sits in the middle of the page. No paper is ever added. `cap` (width, height) is the size 0.36.39 would have given the page: a page that is still larger than that is
    trimmed evenly on both sides (the margins stay equal; never below the clear margin), so an inside page is never larger than it was in 0.36.39. Only empty paper is cut. An axis is left
    alone when the art reaches one of its edges (nothing to centre on). Returns (cut, add), each (left, top, right, bottom) pixels; `add` is kept for the reports and older callers and is
    always zeros."""
    h, w = img.shape[:2]
    cut = [0, 0, 0, 0]
    ext = _art_margins(img, small_near=False)
    if ext is None:
        return tuple(cut), (0, 0, 0, 0)
    m, keep = ext
    mm = dict(m)
    for ia, ib, a_, b_, size in ((0, 2, "left", "right", w), (1, 3, "top", "bottom", h)):
        ra, rb = m[a_], m[b_]
        if min(ra, rb) < TRIM_MIN or abs(ra - rb) < 2 * TRIM_MIN:
            continue
        M = max(min(ra, rb), keep)
        wide, wi, ws = (ra, ia, a_) if ra > rb else (rb, ib, b_)
        d = min(int(wide - M), int(CENTRE_MAX_FRAC * size))
        if d >= TRIM_MIN:
            cut[wi] = d
            mm[ws] = wide - d
    if cap is not None:
        for ia, ib, a_, b_, size, lim in ((0, 2, "left", "right", w, int(cap[0])), (1, 3, "top", "bottom", h, int(cap[1]))):
            extra = size - cut[ia] - cut[ib] - lim
            if extra <= 0 or min(mm[a_], mm[b_]) < TRIM_MIN:
                continue
            room_a, room_b = max(0, mm[a_] - keep), max(0, mm[b_] - keep)
            ta = min(room_a, (extra + 1) // 2)
            tb = min(room_b, extra - ta)
            ta = min(room_a, extra - tb)                       # what one side cannot give the other side takes, as far as it can
            cut[ia] += int(ta)
            cut[ib] += int(tb)
    return tuple(cut), (0, 0, 0, 0)


def shift_page(a: np.ndarray, cut, add) -> np.ndarray:
    """Cut (left, top, right, bottom) pixels from a page and add plain paper (taken from the page's own edge) on the other sides: the same page size, the art moved."""
    l, t, r, b = [int(v) for v in cut]
    h, w = a.shape[:2]
    c = np.ascontiguousarray(a[t:h - b, l:w - r]) if (l or t or r or b) else a
    return extend_page(c, add) if any(add) else c


def rotate_image(rgb: np.ndarray, angle: float, mode="pad") -> np.ndarray:
    """Rotate by `angle` degrees without losing any of the page.
    mode "pad"  (default): the canvas grows so every original pixel is kept; the new corner wedges are filled
                           with the colour of the page's own outer edge (a plain border, no invented artwork).
    mode "same": the canvas keeps its size (corners of the page may be clipped), wedges filled the same way.
    mode "crop": the empty wedges are cropped away (loses a thin strip of the real page edge).
    (True / False are accepted for older callers: True = crop, False = same.)"""
    if mode is True:
        mode = "crop"
    elif mode is False:
        mode = "same"
    H, W = rgb.shape[:2]
    if mode == "crop":
        M = cv2.getRotationMatrix2D((W / 2.0, H / 2.0), angle, 1.0)
        out = np.clip(cv2.warpAffine(rgb, M, (W, H), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE), 0, 1)
        ix, iy = rotate_inset(W, H, angle)
        if W - 2 * ix > 64 and H - 2 * iy > 64:
            out = np.ascontiguousarray(out[iy:H - iy, ix:W - ix])
        return out
    th = math.radians(abs(angle))
    sn, cs = math.sin(th), math.cos(th)
    nW, nH = (int(math.ceil(W * cs + H * sn)), int(math.ceil(W * sn + H * cs))) if mode == "pad" else (W, H)
    M = cv2.getRotationMatrix2D((W / 2.0, H / 2.0), angle, 1.0)
    M[0, 2] += (nW - W) / 2.0
    M[1, 2] += (nH - H) / 2.0
    warped = np.clip(cv2.warpAffine(rgb, M, (nW, nH), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE), 0, 1)
    cover = cv2.warpAffine(np.ones((H, W), np.float32), M, (nW, nH), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    if float(cover.min()) >= 0.999:
        return warped
    # fill outside the page from the nearest side's edge colour
    yy, xx = np.nonzero(cover < 0.999)
    Mi = cv2.invertAffineTransform(M)
    sx = Mi[0, 0] * xx + Mi[0, 1] * yy + Mi[0, 2]
    sy = Mi[1, 0] * xx + Mi[1, 1] * yy + Mi[1, 2]
    dx = np.maximum(np.maximum(-sx, sx - (W - 1)), 0)
    dy = np.maximum(np.maximum(-sy, sy - (H - 1)), 0)
    pr = _paper_edge_profiles(rgb)
    cx = np.clip(np.round(sx), 0, W - 1).astype(int)
    cy = np.clip(np.round(sy), 0, H - 1).astype(int)
    horiz = dy >= dx                                        # nearest to the top / bottom edge
    col = np.where(horiz[:, None],
                   np.where((sy < 0)[:, None], pr["top"][cx], pr["bottom"][cx]),
                   np.where((sx < 0)[:, None], pr["left"][cy], pr["right"][cy]))
    fill = warped.copy()
    fill[yy, xx] = col
    m = cover[..., None]
    return np.clip(m * warped + (1.0 - m) * fill, 0, 1).astype(np.float32)


def page_paper_colour(rgb: np.ndarray) -> np.ndarray:
    """v0.37.72: THE paper colour of a page, one colour (r, g, b, 0..1): what its bare paper is (balloons, gutters, margins), read from the margin when the margin shows
    it, so that paper added beside it matches. White when the page shows no paper at all (printed to the edges, no gutters)."""
    f, _back = _as_float(rgb)
    if f is None:
        return np.ones(3, np.float32)
    info = analyze_paper(f)
    paper = np.array([info["L0"], info["a0"], info["b0"]], np.float32) if info is not None else _page_paper_lab(f)
    if paper is None:
        return np.ones(3, np.float32)
    H, W = f.shape[:2]
    b = max(2, min(12, H // 8, W // 8))
    rim = np.concatenate([x.reshape(-1, 3) for x in (f[:b], f[H - b:], f[:, :b], f[:, W - b:])])
    lab = cv2.cvtColor(np.ascontiguousarray(rim[None]), cv2.COLOR_RGB2LAB)[0]
    own = np.linalg.norm(lab - paper, axis=1) <= PAPER_RIM[0]
    if float(own.mean()) >= PAPER_RIM[1]:
        paper = np.median(lab[own], axis=0)
    return np.clip(cv2.cvtColor(np.asarray(paper, np.float32).reshape(1, 1, 3), cv2.COLOR_LAB2RGB), 0, 1).reshape(3)


PAPER_RIM = (8.0, 0.05)       # page_paper_colour: the margin counts where it is this close (Lab) to the page's paper, when that is at least this share of the outermost 12 px


def geometry_edit(rgb, e, fill=None):
    """Apply one hand geometry edit to a page (float or 8-bit RGB) and return the new picture, or None when it cannot be done.
      {"kind": "rotate", "quarter": k, "angle": degrees, "mode": "pad" | "same" | "crop"}   k quarter turns (counter-clockwise), then a
          fine straighten by `angle` (about the centre; the empty wedges take the page's own edge colour, nothing is invented);
      {"kind": "trim", "frac": (left, top, right, bottom), "keep": bool}   each side as a share of that side's length; the strip is cut
          off. With `keep` the page keeps its size: plain paper is added where the strip was. v0.37.72: whatever is added is ONE colour, the
          page's paper (page_paper_colour), or `fill` (r, g, b in the numbers of `rgb`) when that is given.
    Never takes more than 40% of the page across, and never leaves less than 64 px."""
    f, back = _as_float(rgb)
    if f is None or not isinstance(e, dict):
        return None
    k = e.get("kind")
    H, W = f.shape[:2]
    if k == "rotate":
        try:
            q = int(e.get("quarter", 0)) % 4
            ang = float(e.get("angle", 0.0))
        except Exception:
            return None
        if not math.isfinite(ang) or abs(ang) > 45.0:
            return None
        out = np.ascontiguousarray(np.rot90(f, q)) if q else f
        if abs(ang) >= 0.01:
            mode = e.get("mode") if e.get("mode") in ("pad", "same", "crop") else "pad"
            out = rotate_image(out, ang, mode)
        elif not q:
            return None
        return back(np.ascontiguousarray(out))
    if k == "trim":
        try:
            fr = [float(v) for v in e.get("frac", (0, 0, 0, 0))]
            assert len(fr) == 4 and all(math.isfinite(v) and v >= -TRIM_ADD_MAX for v in fr)
        except Exception:
            return None
        cut = [max(v, 0.0) for v in fr]                      # v0.37.29: a negative side ADDS a strip of plain paper that wide
        add = [max(-v, 0.0) for v in fr]
        l, t, r, b = int(round(cut[0] * W)), int(round(cut[1] * H)), int(round(cut[2] * W)), int(round(cut[3] * H))
        al, at, ar, ab = int(round(add[0] * W)), int(round(add[1] * H)), int(round(add[2] * W)), int(round(add[3] * H))
        if l + r > 0.4 * W or t + b > 0.4 * H or W - l - r < 64 or H - t - b < 64 or not (l or t or r or b or al or at or ar or ab):
            return None
        out = np.ascontiguousarray(f[t:H - b, l:W - r])
        if e.get("keep"):
            al, at, ar, ab = al + l, at + t, ar + r, ab + b
        if al or at or ar or ab:
            # v0.37.72 ('it often pulls colors into the edge'): the strip was filled row by row from the page's edge, so art that touches the edge ran on into it
            paper = page_paper_colour(out) if fill is None else _as_float(np.asarray(fill, rgb.dtype).reshape(1, 1, 3))[0].reshape(3)
            out = cv2.copyMakeBorder(out, at, ab, al, ar, cv2.BORDER_CONSTANT, value=[float(v) for v in paper])
        return back(np.ascontiguousarray(out))
    return None


TRIM_ADD_MAX = 0.30   # v0.37.29: Trim / rotate - a negative side adds at most this share of the side's length as plain paper


def extend_page(rgb: np.ndarray, trim) -> np.ndarray:
    """Give back the margin a trim took off: add (left, top, right, bottom) pixels of plain paper colour, taken
    from the page's own outer edge (smoothed along each side, so no speckles or art are copied)."""
    l, t, r, b = [int(v) for v in trim]
    if not (l or t or r or b):
        return rgb
    H, W = rgb.shape[:2]
    m = 4 if min(H, W) > 64 else 0                      # sample a little inside the page: the very edge can still be shaded
    pr = _edge_profiles(rgb[m:H - m, m:W - m])
    pr = {k: np.pad(v, ((m, m), (0, 0)), mode="edge") for k, v in pr.items()}
    out = cv2.copyMakeBorder(rgb, t, b, l, r, cv2.BORDER_REPLICATE)
    NH, NW = out.shape[:2]
    ys = np.clip(np.arange(NH) - t, 0, H - 1)
    xs = np.clip(np.arange(NW) - l, 0, W - 1)
    if l:
        out[:, :l] = pr["left"][ys][:, None, :]
    if r:
        out[:, NW - r:] = pr["right"][ys][:, None, :]
    if t:
        out[:t] = pr["top"][xs][None, :, :]
    if b:
        out[NH - b:] = pr["bottom"][xs][None, :, :]
    return np.clip(out, 0, 1).astype(rgb.dtype)

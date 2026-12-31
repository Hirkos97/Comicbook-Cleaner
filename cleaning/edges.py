"""The edges of a scan: smears, the scanner's bed, frame lines that run into the edge."""
from __future__ import annotations

import math

import cv2
import numpy as np

# ==== the code ====


EDGE_SMEAR_RATIO = 0.60        # v0.36.48: a page edge rebuilt from the picture's own edge (padded, or painted over) is a SMEAR: every column of its outer band is the same all the way in, yet the columns
EDGE_SMEAR_HF = 0.004          # differ sharply from their neighbours (lettering, art edges). Measured as (sharp change along the side) / (change across the band): 0.00-0.28 on the 49 test pages
                               # as cleaned (smooth gradients and real edges included), 1.26-6.2 on the pages 0.36.46 smeared (Deadpool 050, 052); and the sharp change must be at least HF


def edge_smear_stats(out: np.ndarray):
    """v0.36.48 safety net, independent of how the edge got there: for each side, how much the outer 4% band of the result looks like a SMEAR (see EDGE_SMEAR_RATIO). Returns
    {side: (std along the side of the band's mean, mean sharp change along it, mean std across the band, sharp / across)}. A smooth gradient (a shaded wall) is not a smear: its change
    along the side is slow. The first two rows are left out (a scanned edge or a frame line sits there)."""
    f = np.ascontiguousarray(out, np.float32)
    H, W = f.shape[:2]
    k = min(1.0, 1000.0 / max(H, W))
    Y = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
    if k < 1:
        Y = cv2.resize(Y, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    Y = cv2.GaussianBlur(Y, (0, 0), 0.8)
    views = {"top": Y, "bottom": Y[::-1], "left": Y.T, "right": Y.T[::-1]}
    res = {}
    for side, V in views.items():
        d = max(6, int(0.04 * V.shape[0]))
        band = V[2:2 + d]
        prof = band.mean(axis=0)
        along = float(np.std(prof))
        hf = float(np.mean(np.abs(np.diff(prof))))
        across = float(np.mean(np.std(band, axis=0)))
        res[side] = (round(along, 4), round(hf, 4), round(across, 4), round(hf / (across + 0.004), 2))
    return res


def edge_smear_sides(stats):
    """The sides of an edge_smear_stats() result that look smeared: {side: sharp / across}."""
    return {sd: v[3] for sd, v in (stats or {}).items() if v[3] >= EDGE_SMEAR_RATIO and v[1] >= EDGE_SMEAR_HF}


def _edge_luma(rgb: np.ndarray, sigma: float = 1.0, with_chroma: bool = False):
    """Luminance used to find black scan edges. A scan edge is neutral black; dark but coloured printing (a red
    band with black lettering that runs to the edge, a dark blue sky) is artwork, so coloured pixels are lifted to
    mid-grey and are never taken for black frame."""
    f = np.ascontiguousarray(rgb, dtype=np.float32)
    Y = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
    lab = cv2.cvtColor(f, cv2.COLOR_RGB2Lab)
    chroma = cv2.GaussianBlur(np.hypot(lab[..., 1], lab[..., 2]), (0, 0), 2.0)
    Y = np.where(chroma > 28.0, np.maximum(Y, 0.45), Y)
    Y = cv2.GaussianBlur(Y, (0, 0), sigma)
    return (Y, chroma) if with_chroma else Y


EDGE_GROUND_DEEP = 0.20        # v0.36.47: a side where the dark run from the edge is deeper than a scan-edge strip can be (the cap, max_frac of the page) at this share of positions or more is a
                               # BLACK GROUND (a black end page with a panel on it, 'TO BE CONTINUED' in white on black), not a strip: nothing is a scan edge there. On the real scans the share is 0.00-0.01,
                               # on the Deadpool end page 0.32-0.46 on every side; its black margins were cut, its lettering clipped and the gap padded back with a smear of the panel's edge
EDGE_GROUND_BAND = 0.65        # v0.36.47: ... and a side whose whole edge band (the cap, max_frac of the page) is at least this dark ...
EDGE_GROUND_BEHIND = 0.30      # ... AND whose 'paper' behind the dark run is itself mostly dark (at least this share of the `max_frac` page depth behind it, median over the positions that would be
                               # cut) is a black ground with white lettering on it, not a strip in front of paper. The Deadpool end page has a ~90 px black margin and a line of white
                               # lettering right behind it: band 0.85, behind 0.70; real strips measure band 0.06-0.45, behind 0.00-0.24 (one scan, Funny Pages 0033 top, is 0.73 / 0.81 and is held)
EDGE_RUN_MAX_CHROMA = 18.0     # a scanner's black edge is grey: dark coloured print at the page border (dark green art up to a white title) is not a scan edge (v0.36.36)


def _edge_runs(Y: np.ndarray, thr: float = 0.30, max_frac: float = 0.08, look: int = 8, C=None):
    """For each side: view of the image (depth runs away from that side), the length of the dark run that starts
    at the image edge, and whether blank paper lies directly behind it (so it is a scan edge, not artwork)."""
    views = {"top": Y, "bottom": Y[::-1], "left": Y.T, "right": Y.T[::-1]}
    cviews = None if C is None else {"top": C, "bottom": C[::-1], "left": C.T, "right": C.T[::-1]}
    out = {}
    for side, A in views.items():
        L, n = A.shape
        lim = int(max_frac * L)
        dark = A[:lim + look] < thr
        run = np.minimum(np.where(dark.all(0), lim + look, dark.argmin(0)), lim)
        ok = np.zeros(n, bool)
        for p in np.nonzero((run >= 1) & (run < lim))[0]:
            k = int(run[p])
            ok[p] = float(np.median(A[k + 1:k + 1 + look, p])) > 0.55
            if ok[p] and cviews is not None:        # what lies behind a scan edge is blank paper; strongly coloured print (yellow lettering) is art
                ok[p] = float(np.median(cviews[side][k + 1:k + 1 + look, p])) < 40.0
                if ok[p] and k >= 2:                # ... and the scan edge itself is black / grey: a dark GREEN or BLUE run in front of white lettering is art (v0.36.36)
                    ok[p] = float(np.median(cviews[side][:k, p])) < EDGE_RUN_MAX_CHROMA
        if float((run >= lim).mean()) >= EDGE_GROUND_DEEP:      # black ground, not a strip (v0.36.47)
            ok[:] = False
        else:
            use = ok & (run >= 2)
            if use.any() and float(dark[:lim].mean()) >= EDGE_GROUND_BAND:
                cs = (A[:2 * lim + look] < thr).cumsum(0, dtype=np.int32)    # per position: the share of dark rows in the `lim` rows right behind the dark run
                ks = np.minimum(run[use].astype(np.int64), cs.shape[0] - 2)
                ends = np.minimum(ks + lim, cs.shape[0] - 1)
                behind = (cs[ends, np.nonzero(use)[0]] - cs[ks, np.nonzero(use)[0]]) / np.maximum(ends - ks, 1)
                if float(np.median(behind)) >= EDGE_GROUND_BEHIND:  # lettering on a black ground (v0.36.47)
                    ok[:] = False
        out[side] = (A, run.astype(np.int32), ok)
    return out


def edge_run_mask(rgb: np.ndarray, sides=None):
    """Mask of the black scan-edge pixels (dark runs from the image edge with paper right behind them). `sides`, if given,
    limits it to those sides."""
    H, W = rgb.shape[:2]
    Y, C = _edge_luma(rgb, 1.0, True)
    m = np.zeros((H, W), np.uint8)
    for side, (A, run, ok) in _edge_runs(Y, C=C).items():
        if sides is not None and side not in sides:
            continue
        mm = np.zeros(A.shape, np.uint8)
        for p in np.nonzero(ok & (run >= 2))[0]:
            mm[:run[p] + 1, p] = 1
        if side == "top": m |= mm
        elif side == "bottom": m |= mm[::-1]
        elif side == "left": m |= mm.T
        else: m |= mm[::-1].T
    return m


SHADOW_MIN_GRADIENT = 0.03      # ... and must fade: its last peeled row is at least this much lighter than its first (a flat ground does not fade)
SHADOW_EDGE_MAX = 0.58          # ... and its outermost rows must be at least this dark (luma 0..1)
SHADOW_MAX_CHROMA = 16.0        # ... and must be grey (median Lab chroma at most this): dark green / blue printed art at the page edge is not a shadow (v0.36.36)
SHADOW_MIN_STEP = 0.04          # the soft-shadow rows at a scan edge must be at least this much darker (luma 0..1) than the rows right behind them
HOLD_ART = "art/masthead guardrail"


def trim_scan_edges(rgb: np.ndarray, min_cover: float = 0.50, cover: bool = False, info: dict = None):
    """Black strips left by the scanner or slide mount along a side of the page are not part of the page: crop
    them away. A side is trimmed only if a dark run starting at the image edge, with blank paper just inside it,
    runs along at least half of that side. The cut is the strip's typical depth (a deep torn corner is left to be
    filled with paper instead) and is reduced until the band removed holds nothing but black and blank paper, so
    no artwork is ever cut. Returns (image, (left, top, right, bottom) pixels cut, {side: slope degrees}).
    On a cover (printed to the edge) the soft-shadow peel below only runs on a side where a scan edge was really found,
    so dark printed art at the border is never peeled away. `info`, if given, receives {side: guardrail name} for a side
    where something dark at the edge was found but held back."""
    H, W = rgb.shape[:2]
    Y, C = _edge_luma(rgb, 1.0, True)
    cut, slopes = {}, {}
    held = {}
    for side, (A, run, ok) in _edge_runs(Y, C=C).items():
        n = A.shape[1]
        use = ok & (run >= 2)
        if use.sum() < min_cover * n:
            if (run >= 2).mean() >= 0.25:                  # a lot of dark at this edge, but not a scan edge with paper behind it
                held[side] = HOLD_ART
            continue
        depth = int(math.ceil(float(np.percentile(run[use], 50)))) + 2
        while depth > 0:                                   # the band removed must hold no ink
            band = A[:depth]
            ink = (band >= 0.30) & (band < 0.62)           # neither black scan edge nor blank paper
            if float(ink.mean()) <= 0.004:
                break
            depth -= 1
        if depth < 2:
            held[side] = HOLD_ART
            continue
        cut[side] = depth
        pts = np.stack([np.nonzero(use)[0], run[use]], 1).astype(np.float32)
        vx, vy, _a, _b = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        slopes[side] = math.degrees(math.atan2(vy, vx))
    l, t, r, b = cut.get("left", 0), cut.get("top", 0), cut.get("right", 0), cut.get("bottom", 0)
    if W - l - r < 0.6 * W or H - t - b < 0.6 * H:
        if info is not None:
            info.update({k: HOLD_ART for k in cut})
        return rgb, (0, 0, 0, 0), {}
    out = rgb[t:H - b, l:W - r]
    # soft shadow rows: the last rows of a scan edge fade from black to paper; peel off outer rows that are
    # dark / shaded along most of their length
    h2, w2 = out.shape[:2]
    Y2 = cv2.cvtColor(out, cv2.COLOR_RGB2GRAY)
    lab2 = cv2.cvtColor(np.ascontiguousarray(out, dtype=np.float32), cv2.COLOR_RGB2Lab)
    C2 = cv2.GaussianBlur(np.hypot(lab2[..., 1], lab2[..., 2]), (0, 0), 2.0)
    YR = Y2                                                 # (the luma as it is, for judging what lies behind a shadow)
    Y2 = np.where(C2 > 28.0, 1.0, Y2)                       # coloured print is art, not shadow
    soft = {}
    for side, A, CA, YA in (("top", Y2, C2, YR), ("bottom", Y2[::-1], C2[::-1], YR[::-1]), ("left", Y2.T, C2.T, YR.T), ("right", Y2.T[::-1], C2.T[::-1], YR.T[::-1])):
        def peel(limit):
            k = 0
            while k < limit and float((A[k] < 0.65).mean()) > 0.6:
                k += 1
            return k
        k = peel(int(0.03 * max(h2, w2)) + 2)
        if k > int(0.012 * max(h2, w2)) + 2 and float(np.median(A[k:k + 8])) < 0.6:
            k = peel(int(0.012 * max(h2, w2)) + 2)          # a wide dark band with no paper behind it: not a scan edge
        if k and (float(np.median(A[:k])) > float(np.median(A[k:k + 8])) - SHADOW_MIN_STEP or float(np.median(A[:min(k, 3)])) > SHADOW_EDGE_MAX
                  or (k > 4 and float(np.median(A[k - 1])) - float(np.median(A[0])) < SHADOW_MIN_GRADIENT)):
            k = 0                                           # a shadow is darker than what lies behind it and really dark at the very edge: a flat grey ground (a graphic's background) is neither
        if k > 0 and side not in cut and float(np.median(CA[:k])) > SHADOW_MAX_CHROMA:
            # v0.36.36: a scanner's shadow is grey, or on TINTED paper as tinted as that paper. Dark COLOURED rows in front of anything else (dark green / blue art printed to the
            # page edge, the coloured print behind them counted as bright paper) are art: 78 px of a full-bleed page were cut and painted over (2000 AD 'Night Zoom').
            _bc, _bl = float(np.median(CA[k:k + 8])), float(np.median(YA[k:k + 8]))
            if not (_bl > 0.55 and SHADOW_MAX_CHROMA <= _bc < 40.0 and float(np.median(CA[:k])) <= _bc + 3.0):
                held[side] = HOLD_ART
                k = 0
        if cover and side not in cut and k > 0:             # printed to the edge: dark rows are art unless the edge is uniform scanner black
            if float((A[0] < 0.09).mean()) < 0.85 or float((A[min(1, len(A) - 1)] < 0.09).mean()) < 0.85:
                held[side] = HOLD_ART
                k = 0
        soft[side] = k
    if any(soft.values()):
        l += soft["left"]; r += soft["right"]; t += soft["top"]; b += soft["bottom"]
        out = rgb[t:H - b, l:W - r]
    if info is not None:
        info.update({k: v for k, v in held.items() if not {"left": l, "top": t, "right": r, "bottom": b}[k]})
    if not any((l, t, r, b)):
        return rgb, (0, 0, 0, 0), {}
    return np.ascontiguousarray(out), (l, t, r, b), slopes


def _paper_rows(z2m: np.ndarray, ok2: np.ndarray, tol: float = 10.0) -> np.ndarray:
    """Rows (along a page side) whose colour just behind a cut can stand in for paper: the row must be uniform AND close in lightness to
    the typical paper there. A staple, a dark hinge remnant or a stain that happens to sit right behind the cut is uniform too, but it is
    not paper, and used as the reference it paints a grey smear over the whole strip."""
    if int(ok2.sum()) < 8:
        return ok2
    Lm = float(np.median(z2m[ok2, 0]))
    return ok2 & (np.abs(z2m[:, 0] - Lm) < tol)


BED_INSIDE_MIN_L = 52.0       # v0.36.45: what lies just inside a pale strip must be light enough to be PAPER (Lab L). Dark art there (a night-sky panel starting 10 px
                              # from the page edge: L 33-40) means the pale strip is the page's own paper margin, and cutting it took 2 px of picture and padded the gap
                              # with a smear of the picture's edge ('left side of the image is garbled', BSG Special Edition 05)


def trim_bed_edges(rgb: np.ndarray, max_frac: float = 0.035, min_cover: float = 0.5, info=None):
    """A strip of pale, neutral scanner bed (white or blue-grey, not black) along a side of a toned page is not part of the page:
    crop it away. The black-edge trim does not see it, and once the paper is whitened the bed matches the paper and only a thin dark /
    blue fringe is left, so it has to be cut on the scan. A side is cut only when ALL of these hold: a bright, neutral run starts at the
    image edge on at least half of the side, it is thin (the cut never exceeds `max_frac` of the page), and the toned paper just
    inside it differs clearly from the bed AND is itself light enough to be paper, not dark picture (a pale margin next to a white bed, or next to a dark panel, is left alone: that is just paper). The cut is the
    85th-percentile depth of the bed (never more than 8 px beyond its median, so a missing corner does not decide it) plus 2 px,
    so no printed page is ever cut.
    Returns (image, (left, top, right, bottom) pixels cut)."""
    H, W = rgb.shape[:2]
    if min(H, W) < 200 or rgb.ndim != 3 or rgb.shape[2] != 3:
        return rgb, (0, 0, 0, 0)
    cap = max(4, int(max_frac * min(H, W)))
    D = cap + 20
    f = np.ascontiguousarray(rgb, dtype=np.float32)
    views = {"left": lambda a: a[:, :D].transpose(1, 0, 2), "right": lambda a: a[:, W - D:][:, ::-1].transpose(1, 0, 2),
             "top": lambda a: a[:D], "bottom": lambda a: a[H - D:][::-1]}
    cut = {}
    for side, view in views.items():
        strip = np.ascontiguousarray(view(f))
        lab = cv2.cvtColor(strip, cv2.COLOR_RGB2Lab)
        n = lab.shape[1]
        win = 15
        L = cv2.blur(lab[..., 0], (win, 1))
        C = cv2.blur(np.hypot(lab[..., 1], lab[..., 2]), (win, 1))
        bed = (L >= 80.0) & (C <= 14.0)
        first_not = np.argmin(bed, axis=0)                       # first depth that is not bed, per line
        first_not = np.where(bed.all(axis=0), D, first_not)
        has = first_not >= 2
        if has.mean() < min_cover:
            continue
        depth = first_not[has]
        if float(np.median(depth)) > 0.6 * cap or float(np.percentile(depth, 90)) >= D - 2:   # bright all the way in: a white margin, not a bed
            continue
        c = int(math.ceil(min(float(np.percentile(depth, 85)), float(np.median(depth)) + 8.0))) + 2      # (a missing corner is not the edge)
        if c > cap:
            continue
        inside = lab[c:c + 16]                                    # the page just behind the cut
        if inside.shape[0] < 8:
            continue
        mi = np.median(inside.reshape(-1, 3), axis=0)
        mb = np.median(lab[0:2].reshape(-1, 3), axis=0)
        dE = float(np.sqrt(((mi - mb) ** 2).sum()))
        art = float(np.mean(np.hypot(inside[..., 1], inside[..., 2]) > 58.0))
        if dE < 18.0 or mi[0] > 82.0 or mi[0] < BED_INSIDE_MIN_L or art > 0.05 or float(np.std(inside[..., 0])) > 22.0:
            if info is not None and mi[0] < BED_INSIDE_MIN_L and dE >= 18.0 and mi[0] <= 82.0 and art <= 0.05 and float(np.std(inside[..., 0])) <= 22.0:
                info["floor"] = info.get("floor", []) + [side]        # a pale strip that would have been cut but for the floor: paper margin in front of dark art
            continue
        cut[side] = c
    l, t, r, b = cut.get("left", 0), cut.get("top", 0), cut.get("right", 0), cut.get("bottom", 0)
    if not (l or t or r or b) or W - l - r < 0.6 * W or H - t - b < 0.6 * H:
        return rgb, (0, 0, 0, 0)
    return np.ascontiguousarray(rgb[t:H - b, l:W - r]), (l, t, r, b)


def _paint_strip(Lv, Ov, cut, along, feather=3):
    """Paint the strip [0, cut) of one side with the paper colour found right behind it. `cut` is one depth (px) or, v0.36.43, an array with one depth per position along the
    side (a slanted line is cut only where it is). Returns False when no paper reference could be found (nothing is painted)."""
    cutv = np.asarray(cut)
    cmax = int(cutv.max()) if cutv.ndim else int(cutv)
    if cmax < 1:
        return False
    z2 = Lv[cmax:cmax + 10]
    z2m = np.median(z2, axis=0)
    uni = (z2[..., 0].std(axis=0) < 5.0) & (np.hypot(z2m[:, 1], z2m[:, 2]) < 42.0)
    ok2 = _paper_rows(z2m, uni)
    if uni.mean() < 0.5 or ok2.mean() < 0.3:            # (rows that are uniform but dark are filled in from the paper rows around them)
        return False
    Pr = cv2.cvtColor(along(z2m, ok2, 40).reshape(-1, 1, 3).astype(np.float32), cv2.COLOR_Lab2RGB).reshape(-1, 3)
    dd = np.arange(cmax + feather, dtype=np.float32)[:, None]
    cv = cutv.astype(np.float32)[None, :] if cutv.ndim else float(cutv)
    a = np.clip((cv + feather - dd) / float(feather), 0, 1)
    seg = Ov[:cmax + feather]
    seg[...] = seg * (1 - a[..., None]) + Pr[None, :, :] * a[..., None]
    return True


LINE_MIN_SHARE = 0.30         # a thin dark line beyond the damaged rim must run along at least this share of the side
LINE_MIN_DL = 8.0             # ... be at least this much darker (Lab L) than the paper on both its sides
LINE_MAX_REACH = 0.045        # ... and lie no farther than this share of the page from the edge


def _line_beyond(Lv: np.ndarray, cut: int, D: int, m: int):
    """v0.36.39: 'there is a line down the left side. This could have been used to trim the image.' A damaged rim is cut at its own depth, but a thin dark line (a crease, the
    page's edge) just beyond it, with plain paper behind it, belongs to the rim too: it is the line where the page really ends. Returns the cut (px) that takes in such a
    line, or 0. `Lv` is the Lab view (depth, along the side, 3), `cut` the rim's depth, `D` the depth measured. Never a coloured line, never one that has art in front of it."""
    reach = min(int(LINE_MAX_REACH * m), D - 6)
    if reach <= cut + 3:
        return 0
    L = Lv[:reach + 6, :, 0]
    n = L.shape[1]
    best, bd = 0.0, 0
    for d in range(cut + 1, reach):
        a, b = L[d - 4], L[d + 4]
        dark = L[d] < np.minimum(a, b) - LINE_MIN_DL
        sc = float(dark.mean())
        if sc > best:
            best, bd = sc, d
    if best < LINE_MIN_SHARE:
        return 0
    zone = Lv[cut:bd + 3]
    if float((np.hypot(zone[..., 1], zone[..., 2]) > 55).mean()) > 0.02:      # coloured print in front of the line: art
        return 0
    beyond = Lv[bd + 4:bd + 12, :, 0]
    if beyond.shape[0] < 4 or float(np.median(beyond.std(axis=0))) > 4.5:     # paper must follow it
        return 0
    return bd + 3


SLANT_MIN_SHARE = 0.30        # v0.36.43: a slanted edge line must be seen along at least this share of the side ...
SLANT_GAIN = 1.5              # ... and be this many times more of the side than any straight line at the same depth (a printed frame is straight)
SLANT_MAX_REACH = 0.06        # ... and lie no farther than this share of the page from the edge at its deepest
SLANT_MIN_DL = 6.0            # (a faded stretch of the line still counts down to this contrast)
SLANT_PAPER_STD = 2.5         # ... and the page behind it (the 8 rows beyond) must be plain paper: its spread along the side no more than this (the 0.36.43 first limit, 4.5, let the printed frame of s04 through: art with flat colour is 4.4)


def _slant_line(Lv: np.ndarray, D: int, m: int, tan_a: float):
    """v0.36.43: 'when rotated, left an artifact line in the top left'. The dark line at the edge of a scan (the page's own edge, a crease, the scanner lid) is turned with the page
    when it is straightened, so it ends up SLANTED by the rotation angle: no single cut depth reaches all of it and a straight cut leaves its far end behind. The strip is sheared
    by tan(angle) (a little more and less, both ways) and the line is looked for again; it must run along at least SLANT_MIN_SHARE of the side, be clearly more of the side than a
    straight line is, have plain paper behind it and no ink or coloured print in front of it. Returns (cut per position along the side in px or 0, first row, last row) or None."""
    n = Lv.shape[1]
    reach = min(int(SLANT_MAX_REACH * m), D - 6)
    if abs(tan_a) < 0.004 or reach < 14 or n < 200:
        return None
    L0 = np.ascontiguousarray(Lv[:D + int(abs(tan_a) * n) + 8].astype(np.float32))

    def shear(k):
        M = np.array([[1.0, 0.0, 0.0], [k, 1.0, 0.0]], np.float32)
        return cv2.warpAffine(L0, M, (n, D), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)

    def best_line(S, lo, hi):
        L = S[..., 0]
        best, bd = 0.0, 0
        for d in range(lo, hi):
            dark = L[d] < np.minimum(L[d - 4], L[d + 4]) - LINE_MIN_DL
            sc = float(dark.mean())
            if sc > best:
                best, bd = sc, d
        return best, bd

    lo, hi = 5, reach
    base_best, _ = best_line(L0[:D], lo, hi)
    cands = []
    for sgn in (1.0, -1.0):
        for sc_ in (0.9, 0.95, 1.0, 1.05, 1.1):
            k = sgn * sc_ * abs(tan_a)
            S = shear(k)
            b, d = best_line(S, lo, hi)
            cands.append((b, d, k, S))
    if not cands:
        return None
    b, bd, k, S = max(cands, key=lambda t: t[0])
    if b < SLANT_MIN_SHARE or b < SLANT_GAIN * base_best:
        return None
    L = S[..., 0]
    front = S[:max(1, bd - 3)]
    if float((np.hypot(front[..., 1], front[..., 2]) > 55).mean()) > 0.02 or float((front[..., 0] < 40).mean()) > 0.03:     # print / ink in front of the line: art
        return None
    beyond = L[bd + 4:bd + 12]
    if beyond.shape[0] < 4 or float(np.median(beyond.std(axis=0))) > SLANT_PAPER_STD or float(np.median(beyond)) < 55.0:       # paper must follow it
        return None
    seg = L[bd:bd + 4].min(axis=0) < np.minimum(L[bd - 4], L[bd + 8]) - SLANT_MIN_DL
    blk = 32
    nb = (n + blk - 1) // blk
    share = np.array([seg[i * blk:(i + 1) * blk].mean() for i in range(nb)])
    on = share >= 0.5
    if on.sum() * blk < SLANT_MIN_SHARE * 0.6 * n:
        return None
    on = on | np.r_[on[1:], False] & np.r_[False, on[:-1]]                       # (a single missing block inside the line is part of it)
    on = np.repeat(on, blk)[:n]
    ext = cv2.dilate(on.astype(np.uint8).reshape(1, -1), np.ones((1, 2 * (blk // 2) + 1), np.uint8)).reshape(-1).astype(bool)
    prof = np.median(L[:, on], axis=1)
    c = bd - 2 + int(np.argmin(prof[bd - 2:bd + 6]))                              # the line's own centre (the first depth that passed may be its upper edge)
    cut = np.where(ext, np.rint(c + k * np.arange(n) + 5), 0).astype(np.int32)
    cut = np.clip(cut, 0, D - 4)
    idx = np.nonzero(cut > 0)[0]
    if idx.size == 0:
        return None
    if int(cut.max()) > reach + 4:                                                 # the far end of a slanted line must also be within reach (s04: the printed frame, 6 - 7% in, ran 82 -> 95 px)
        return None
    return cut, int(idx[0]), int(idx[-1])


def _frame_line_depth(Lv: np.ndarray, maxd: int, light_run: int = 12, dark_L: float = 45.0, light_L: float = 62.0, art_de: float = 10.0) -> np.ndarray:
    """v0.37.24: for each position along a side (Lv: depth x positions x Lab, depth 0 at the page edge), the depth of the first dark printed line that comes after at least
    `light_run` px of light paper AND has something else than that paper right behind it (art: a pale sky, a wall) - a panel frame. A dark scan edge has no paper before it; a
    spine fold or a crease has the same paper behind it, so neither counts. Positions with none get a large value. Judged on a 9-position average along the side, so lettering and
    specks do not count."""
    d = min(int(maxd) + 14, Lv.shape[0])
    Lab = cv2.blur(np.ascontiguousarray(Lv[:d], dtype=np.float32), (9, 1))
    L = Lab[..., 0]
    light, dark = L > light_L, L < dark_L
    n = L.shape[1]
    big = 10 ** 6
    out = np.full(n, big, np.int32)
    run = np.zeros(n, np.int32)
    seen = np.zeros(n, bool)
    for r in range(min(int(maxd), d)):
        run = np.where(light[r], run + 1, 0)
        seen |= run >= light_run
        hit = seen & dark[r] & (out == big)
        out[hit] = r
    k = np.nonzero(out < big)[0]
    if k.size:
        cs = np.concatenate([np.zeros((1, n, 3), np.float32), np.cumsum(Lab, axis=0)], 0)
        r = out[k]
        b0, b1 = np.maximum(0, r - light_run), np.maximum(1, r - 2)
        a0, a1 = np.minimum(d - 1, r + 4), np.minimum(d, r + 12)
        before = (cs[b1, k] - cs[b0, k]) / np.maximum(1, b1 - b0)[:, None]
        after = (cs[a1, k] - cs[a0, k]) / np.maximum(1, a1 - a0)[:, None]
        same = (np.hypot(after[:, 1] - before[:, 1], after[:, 2] - before[:, 2]) < art_de) | (a1 - a0 < 4)   # (colour, not lightness: a worn edge is lighter)
        out[k[same]] = big                                  # the same paper behind the line: a fold or a crease, not a frame
    return out

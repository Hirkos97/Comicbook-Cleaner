"""Lettering: finding and measuring it, making it stronger or thinner, redrawing it from typed text."""
from __future__ import annotations

import math

import cv2
import numpy as np

from cleaning.basics import _as_float, _box_px, _odd
from cleaning.paper import LUMA

# ==== the code ====


def thin_strokes(rgb: np.ndarray, strength: float = 0.4, width: int = 9, lo: float = 0.25, hi: float = 0.65):
    """Thin blobbed lettering. Slide scans and soft prints fatten and fill in small lettering. For NARROW dark
    strokes that sit on light paper, pull each stroke's edge in by a fraction of a pixel and lighten its soft grey
    fringe. Stroke positions, shapes and words are unchanged; wide dark areas, colour fills and the middles of
    solid black shapes are left alone, and only luminance changes. Returns (image, fraction of page affected)."""
    if strength <= 0:
        return rgb, 0.0
    strength = float(np.clip(strength, 0.0, 1.0))
    ycc = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    Y = ycc[..., 0]
    k = np.ones((width, width), np.uint8)
    paper = cv2.dilate(Y, k)                                    # light level next to the stroke
    narrow = cv2.morphologyEx(Y, cv2.MORPH_CLOSE, k) - Y         # black top-hat: narrow dark structure only
    ok = np.clip((paper - 0.72) / 0.10, 0, 1)                    # only where the paper beside it is light
    wt = np.clip((narrow - 0.12) / 0.25, 0, 1) * ok
    t = np.clip((Y - lo) / (hi - lo), 0, 1)
    t = t * t * (3 - 2 * t)                                      # grey fringe tones, not the dark cores
    wb = cv2.GaussianBlur(wt, (0, 0), 0.7)
    near = cv2.dilate(Y, cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)))
    Y2 = Y + (near - Y) * wb * strength
    ycc[..., 0] = Y2 + (paper - Y2) * wb * t * strength
    return np.clip(cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB), 0, 1), float((wt > 0.3).mean())


LETTER_INK = 0.62          # v0.37.25 Strengthen text: a pixel is lettering ink when it is darker than this share of the light ground behind it
LETTER_GROUND = 0.55       # ... and that ground is at least this light (a balloon, a caption, paper - not a dark panel)
LETTER_ROW = 3             # a letter has at least this many pieces of its height beside it, tops and bottoms on one line (words, not art)
LETTER_MIN = 6             # fewer letters than this in the box: it holds no lettering, nothing is changed
LETTER_DARKEN = 0.55       # how much of its lightness the ink loses at Strength 1 (it is darkened, never lightened)
LETTER_GROW = 0.6          # how far toward the ink the 1 px rim round each stroke is filled at Strength 1 (thicker strokes)


def _letter_pieces(st, h, w):
    """v0.37.25: which dark pieces (connectedComponentsWithStats rows; 0 is the ground) are lettering. A letter is one of a row: at least
    LETTER_ROW other pieces of its height (within a third) sit on its line (tops and bottoms within a quarter of its height) and close by (a gap
    under 2 heights). The typical letter height is the median of those; letters 0.6 - 1.5 times it are kept, and then everything else on a kept
    letter's line right beside it (narrow letters, words whose letters touch, full stops, dashes, the dot of a '!') joins them. Panel edges, balloon outlines and drawn art are not in rows of
    letter-sized pieces, so they stay as they are."""
    n = st.shape[0]
    keep = np.zeros(n, bool)
    if n <= 1:
        return keep
    X, Y_, Wd, Ht, A = (st[:, cv2.CC_STAT_LEFT].astype(np.float64), st[:, cv2.CC_STAT_TOP].astype(np.float64), st[:, cv2.CC_STAT_WIDTH].astype(np.float64),
                        st[:, cv2.CC_STAT_HEIGHT].astype(np.float64), st[:, cv2.CC_STAT_AREA])
    idx = np.nonzero((np.arange(n) > 0) & (A >= 4) & (Ht >= 3) & (Ht <= 0.5 * h) & (Wd <= 0.6 * w))[0]
    if idx.size < LETTER_ROW + 1 or idx.size > 6000:
        return keep
    cy, x0, x1, hh = Y_[idx] + Ht[idx] / 2.0, X[idx], X[idx] + Wd[idx], Ht[idx]
    mh = np.maximum(hh[:, None], hh[None, :])
    gap = np.maximum(0.0, np.maximum(x0[None, :] - x1[:, None], x0[:, None] - x1[None, :]))
    top, bot = Y_[idx], Y_[idx] + hh
    near = ((np.abs(top[:, None] - top[None, :]) < 0.25 * mh) & (np.abs(bot[:, None] - bot[None, :]) < 0.25 * mh)   # tops AND bottoms on one line
            & (np.abs(hh[:, None] - hh[None, :]) < 0.35 * mh) & (gap < 2.0 * mh))
    np.fill_diagonal(near, False)
    rowlike = near.sum(1) >= LETTER_ROW
    if not rowlike.any():
        return keep
    hl = float(np.median(hh[rowlike]))
    sel = rowlike & (hh >= 0.6 * hl) & (hh <= 1.5 * hl)
    if not sel.any():
        return keep
    # the rest of each line: any piece no taller than a letter, on the line of a kept letter (top and bottom inside its band) and close beside
    # it, joins - narrow letters (I, 1), words whose letters touch, full stops, dashes, the dot of a '!'. Repeated until nothing more joins.
    cand = (~sel) & (hh <= 1.5 * hl) & ((x1 - x0) <= 14 * hl)
    for _ in range(12):
        k_ = np.nonzero(sel)[0]
        c_ = np.nonzero(cand & ~sel)[0]
        if not k_.size or not c_.size:
            break
        on_line = ((top[c_][:, None] >= top[k_][None, :] - 0.35 * hl) & (bot[c_][:, None] <= bot[k_][None, :] + 0.35 * hl))
        g = np.maximum(0.0, np.maximum(x0[k_][None, :] - x1[c_][:, None], x0[c_][:, None] - x1[k_][None, :]))
        add = np.any(on_line & (g < 2.0 * hl), axis=1)
        if not add.any():
            break
        sel[c_[add]] = True
    if int(sel.sum()) < LETTER_MIN:
        return keep
    keep[idx[sel]] = True
    return keep


def strengthen_lettering(out: np.ndarray, box, strength: float = 1.0, info_out: dict = None):
    """v0.37.25 (#10 'Text-strengthen option in the Lettering tool: darken / thicken letters only; undo / reset'): inside `box` (fractions
    x0, y0, x1, y1 of the page) the strokes of the lettering are made darker and a little thicker. Only ink that lies on a light ground (a
    balloon, a caption box, paper) counts as lettering, and a dark piece as big and tall as a figure or a panel edge is left out; the ground
    itself, colour away from the letters and everything outside the box are not touched. Ink keeps its hue (a red title stays red, only
    deeper). `strength` 0.3 - 1.7 (1 = as made). Returns (image, changed pixel count); the box is undone with the rest of the hand fixes."""
    H, W = out.shape[:2]
    x0, y0, x1, y1 = int(box[0] * W), int(box[1] * H), int(round(box[2] * W)), int(round(box[3] * H))
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    s = float(np.clip(strength, 0.0, 2.0))
    if x1 - x0 < 16 or y1 - y0 < 16 or s <= 0.0:
        return out, 0
    sub = np.ascontiguousarray(out[y0:y1, x0:x1], dtype=np.float32)
    h, w = sub.shape[:2]
    Y = sub @ np.array([0.299, 0.587, 0.114], np.float32)
    kk = max(9, int(19 * max(W, 900) / 1500.0) | 1)                     # wider than a stroke: the closing takes the letters out of the ground
    B = cv2.morphologyEx(Y, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kk, kk)))
    B = np.maximum(cv2.GaussianBlur(B, (0, 0), kk / 3.0), Y)
    if float(np.percentile(B, 90)) < LETTER_GROUND:
        return out, 0                                                   # no light ground in the box: no lettering to strengthen
    flat = Y / np.maximum(B, 0.05)
    ink = ((flat < LETTER_INK) & (B >= LETTER_GROUND)).astype(np.uint8)
    n, lab, st, _c = cv2.connectedComponentsWithStats(ink, connectivity=8)
    if n <= 1:
        return out, 0
    keep = _letter_pieces(st, h, w)
    letters = keep[lab]
    if not letters.any():
        return out, 0
    res = sub.copy()
    # thicker: the 1 px rim round each stroke (on the light ground only) is filled toward the stroke's own colour
    grow = min(1.0, LETTER_GROW * s)
    k3 = np.ones((3, 3), np.uint8)
    rim = (cv2.dilate(letters.astype(np.uint8), k3) > 0) & ~letters & (B >= LETTER_GROUND)
    if grow > 0 and rim.any():
        lo = np.stack([cv2.erode(sub[..., c], k3) for c in range(3)], -1)  # the darkest neighbour, channel by channel: the stroke beside it
        res[rim] = sub[rim] + grow * (lo[rim] - sub[rim])
    # darker: the strokes themselves lose part of their lightness; fully dark ink a lot, the soft edge of a stroke in proportion
    wgt = np.clip((LETTER_INK - flat) / 0.3, 0.0, 1.0) * letters
    k_ = 1.0 - min(0.9, LETTER_DARKEN * s) * wgt
    res = np.where(letters[..., None], res * k_[..., None], res)
    res = np.minimum(res, sub)                                          # never lighter anywhere
    changed = np.abs(res - sub).max(-1) > 0.02
    o = out.copy()
    o[y0:y1, x0:x1] = np.clip(res, 0.0, 1.0).astype(out.dtype)
    if info_out is not None:
        info_out.update({"letters_px": int(letters.sum()), "rim_px": int(rim.sum()), "changed": int(changed.sum()), "strength": round(s, 2)})
    return o, int(changed.sum())


def clean_text_box(out: np.ndarray, box, k: int = 19, lo: float = 0.25, hi: float = 0.55, feather: float = 6.0,
                   sharpen: bool = True, info_out: dict = None, protect_faint: bool = True):
    """Clean a caption / lettering box: smudges, stains and show-through from the other side of the page that lie
    BEHIND the lettering are lifted to paper white. The letters are never touched or redrawn: thin dark strokes are
    kept exactly as they are (they are what a morphological closing removes, so they are excluded from the background
    estimate), only the wide grey background and faint grey ghosts are lifted. `box` = fractions x0,y0,x1,y1 of the
    page. Returns (image, changed pixel count)."""
    H, W = out.shape[:2]
    x0, y0, x1, y1 = int(box[0] * W), int(box[1] * H), int(round(box[2] * W)), int(round(box[3] * H))
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    if x1 - x0 < 24 or y1 - y0 < 24:
        return out, 0
    sub = out[y0:y1, x0:x1].astype(np.float32)
    Y = sub @ np.array([0.299, 0.587, 0.114], np.float32)
    if sharpen:
        # Letters first: soft letters are too wide for the background estimate below to tell them from smudge, so they
        # would be wiped out. Same lettering step as the automatic pass, run on this box only (a page-sized blank
        # sheet with the box pasted in, because the finder is tuned to page scale).
        try:
            canvas = np.empty(out.shape, np.float32)
            canvas[:] = float(np.percentile(Y, 90))
            canvas[y0:y1, x0:x1] = sub
            rmask = np.zeros(out.shape[:2], np.uint8)
            rmask[y0 + 4:y1 - 4, x0 + 4:x1 - 4] = 1
            enh, linfo = enhance_lettering(canvas, 1.0, region_override=rmask)
            sub = np.clip(enh[y0:y1, x0:x1], 0, 1).astype(np.float32)
            Y = sub @ np.array([0.299, 0.587, 0.114], np.float32)
            if info_out is not None:
                info_out.update(linfo)
        except Exception:
            pass
    kk = max(9, int(k * max(W, 900) / 1500.0) | 1)                      # stroke-width scale: bigger scans, bigger kernel
    B = cv2.morphologyEx(Y, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kk, kk)))
    B = np.maximum(cv2.GaussianBlur(B, (0, 0), kk / 3.0), Y)
    paper = float(np.percentile(B, 90))
    if paper < 0.5:
        return out, 0                                                   # not a light box: leave it alone
    flat = np.clip(Y / np.maximum(B, 0.05), 0, 1)                       # smudge divided out; ink stays dark
    t = np.clip((flat - lo) / (hi - lo), 0, 1)
    t = t * t * (3 - 2 * t)
    if protect_faint:
        # Faint but real letters: a narrow stroke (what the closing removed) that is still clearly darker than the
        # paper is kept. Only the palest narrow marks (show-through ghosts, about 80%+ of paper brightness) are lifted.
        narrow = np.clip((B - Y) / np.maximum(B, 0.05), 0, 1)
        stroke = cv2.dilate((narrow > 0.20).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)
        stroke = cv2.GaussianBlur(stroke, (0, 0), 1.0)
        t2 = np.clip((flat - 0.40) / (0.82 - 0.40), 0, 1)
        t2 = t2 * t2 * (3 - 2 * t2)
        t = t * (1 - stroke) + np.minimum(t, t2) * stroke
    target = (flat + (1 - flat) * t) * paper                            # faint grey -> paper white, ink kept
    new = np.clip(sub / np.maximum(Y, 1e-3)[..., None] * target[..., None], 0, 1)
    new = np.minimum(new, np.maximum(sub, 0) + 1.0)                     # safety
    f = max(2, int(feather))
    m = np.zeros(Y.shape, np.float32)
    m[f:-f, f:-f] = 1.0
    m = cv2.GaussianBlur(m, (0, 0), f / 2.0)
    res = out.copy()
    res[y0:y1, x0:x1] = (sub + (new - sub) * m[..., None]).astype(out.dtype)
    return res, int((m > 0.5).sum())


def remove_specks(out: np.ndarray, box, sens: float = 1.0):
    """Remove dust specks inside the box. A speck is a tiny dark or light dot that sits in a FLAT surround (flat
    colour or blank paper) - it is replaced by the colour around it. Anything near lettering, linework, halftone
    dots or other detail has an unflat surround and is left alone, so periods, dots and texture are never removed.
    v0.36.83: `sens` (1 = as before) is the toolbar's Strength: higher takes fainter and bigger specks, lower only the clearest small ones.
    Returns (image, specks removed)."""
    sens = float(np.clip(sens, 0.3, 3.0))
    H, W = out.shape[:2]
    x0, y0, x1, y1 = int(box[0] * W), int(box[1] * H), int(round(box[2] * W)), int(round(box[3] * H))
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    if x1 - x0 < 12 or y1 - y0 < 12:
        return out, 0
    sc = max(H, W) / 1500.0
    img8 = (np.clip(out, 0, 1) * 255).astype(np.uint8)
    Y = (out @ LUMA).astype(np.float32)
    k = _odd(max(9, 13 * sc))
    med = cv2.medianBlur((Y * 255).astype(np.uint8), k).astype(np.float32) / 255.0
    diff = Y - med
    cand = np.zeros((H, W), np.uint8)
    cand[y0:y1, x0:x1] = (np.abs(diff[y0:y1, x0:x1]) > 0.10 / sens).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    amax, smax = 90 * sc * sc * sens, 11 * sc * math.sqrt(sens)
    r1, r2 = int(round(3 * sc)) + 1, int(round(10 * sc)) + 2
    mask = np.zeros((H, W), np.uint8)
    cnt = 0
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < 2 or a > amax or max(w, h) > smax:
            continue
        xa, ya, xb, yb = max(x - r2, 0), max(y - r2, 0), min(x + w + r2, W), min(y + h + r2, H)
        comp = (lab[ya:yb, xa:xb] == i).astype(np.uint8)
        d1 = cv2.dilate(comp, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r1 + 1, 2 * r1 + 1)))
        d2 = cv2.dilate(comp, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r2 + 1, 2 * r2 + 1)))
        ring = (d2 > 0) & (d1 == 0)                       # everything around it, other specks / strokes included
        if ring.sum() < 20:
            continue
        ys_ = Y[ya:yb, xa:xb][ring]
        rgb_ = out[ya:yb, xa:xb][ring]
        # flat surround: little brightness and colour variation, and no other speck / stroke right next to it
        if ys_.std() > 0.035 or rgb_.std(axis=0).max() > 0.05:
            continue
        if cand[ya:yb, xa:xb][ring].mean() > 0.01:
            continue
        mask[ya:yb, xa:xb] |= d1
        cnt += 1
    if cnt == 0:
        return out, 0
    res8 = cv2.inpaint(img8, mask, 3, cv2.INPAINT_TELEA)
    return (res8.astype(np.float32) / 255.0).astype(out.dtype), cnt


def find_lettering(rgb: np.ndarray):
    """Locate lettering: groups of small, narrow dark strokes on light ground, arranged in lines (balloon text,
    captions, sound effects). Linework, fills, hatching and page edges are not lettering. Returns
    (region mask uint8, stroke weight 0..1 inside the region, luminance, scale)."""
    H, W = rgb.shape[:2]
    sc = max(H, W) / 1250.0
    Y = (rgb @ LUMA).astype(np.float32)
    k = np.ones((_odd(max(5, 9 * sc)),) * 2, np.uint8)
    paper = cv2.dilate(Y, k)
    narrow = cv2.morphologyEx(Y, cv2.MORPH_CLOSE, k) - Y          # black top-hat: narrow dark strokes only
    ok = paper > 0.72
    cand = ((narrow > 0.12) & ok).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    boxes = np.zeros((H, W), np.uint8)
    comp = []
    for i in range(1, n):
        x, y, bw, bh, a = st[i]
        if a < 4 or max(bw, bh) < 4 * sc or max(bw, bh) > 60 * sc or bh > 42 * sc:
            continue                                                # specks, long linework, big shapes
        comp.append(i)
        boxes[y:y + bh, x:x + bw] = 1
    region = np.zeros((H, W), np.uint8)
    if len(comp) >= 8:
        blocks = cv2.dilate(boxes, cv2.getStructuringElement(cv2.MORPH_RECT, (_odd(16 * sc), _odd(6 * sc))))
        nb, blab, bst, _ = cv2.connectedComponentsWithStats(blocks, connectivity=8)
        cx = np.array([st[i][0] + st[i][2] // 2 for i in comp])
        cy = np.array([st[i][1] + st[i][3] // 2 for i in comp])
        hs = np.array([st[i][3] for i in comp])
        bl = blab[cy, cx]
        for b in range(1, nb):
            m = bl == b
            if m.sum() < 8:
                continue
            x, y, bw, bh, _ = bst[b]
            if x <= 0.02 * W or y <= 0.02 * H or x + bw >= 0.98 * W or y + bh >= 0.98 * H:
                continue                                            # page edge, not lettering
            h = hs[m]
            mh = float(np.median(h))
            if not (6 * sc <= mh <= 30 * sc) or float(np.std(h)) / mh > 0.6 or bw < 0.72 * bh:
                continue
            rows = [[v] for v in [np.sort(cy[m])[0]]]
            for v in np.sort(cy[m])[1:]:                            # letters of a line share a baseline
                (rows[-1].append(v) if v - rows[-1][-1] <= 0.5 * mh else rows.append([v]))
            r2 = sum(1 for r in rows if len(r) >= 2)
            if sum(len(r) for r in rows if len(r) >= 2) / int(m.sum()) < 0.6 or not (r2 >= 2 or (r2 == 1 and m.sum() >= 10)):
                continue
            sub = (blab[y:y + bh, x:x + bw] == b) & (cand[y:y + bh, x:x + bw] == 0)
            if sub.any() and float(np.median(Y[y:y + bh, x:x + bw][sub])) < 0.80:
                continue                                            # not on light ground
            region[blab == b] = 1
    wt = np.clip((narrow - 0.08) / 0.22, 0, 1) * ok * region
    return region, wt.astype(np.float32), Y, sc


def measure_lettering(region, wt, Y, sc):
    """Numbers describing the lettering: ink darkness (core), paper, stroke fill (high = bled / filled in) and
    edge steepness (low = blurred). None when no lettering is found."""
    ink = wt > 0.5
    if int(ink.sum()) < 150:
        return None
    core = float(np.percentile(Y[ink], 15))
    pap = float(np.median(Y[(region > 0) & (wt < 0.05)]))
    con = max(pap - core, 1e-3)
    bm = ((Y < pap - 0.5 * con) & (region > 0)).astype(np.uint8)
    n, _lab, st, _ = cv2.connectedComponentsWithStats(bm, connectivity=8)
    area = box = 0
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if 6 * sc <= h <= 40 * sc and w <= 60 * sc:
            area += int(a)
            box += int(w * h)
    g = np.hypot(cv2.Sobel(Y, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(Y, cv2.CV_32F, 0, 1, ksize=3)) / 8.0
    edge = (region > 0) & (Y < pap - 0.25 * con) & (Y > core + 0.25 * con)
    steep = float(np.percentile(g[edge], 90)) / con if int(edge.sum()) > 20 else 0.5
    return {"core": core, "paper": pap, "contrast": con, "fill": area / max(box, 1), "steep": steep}


LETTER_CORE_TARGET = 0.08       # printed black ink reads about this dark; fainter lettering is darkened to it
LETTER_FILL_OK = 0.44           # stroke fill above this = letters bled / filled in
LETTER_STEEP_OK = 0.46          # edge steepness (as a fraction of the contrast per pixel) below this = soft letters


# --------------------------------------------------------------------------- #
# Redraw lettering from typed text (the person says what the words are; the letter shapes come from the same page)
# --------------------------------------------------------------------------- #
def _letter_bands(ink: np.ndarray, want: int):
    """Split an ink mask into text lines. Returns [(y0, y1)] top to bottom."""
    proj = ink.sum(1).astype(np.float32)
    mx = float(proj.max()) if proj.size else 0.0
    if mx <= 0:
        return []
    best = []
    for frac in (0.08, 0.04, 0.15, 0.02, 0.25):
        gap = proj < frac * mx
        bands, y = [], 0
        n = len(proj)
        while y < n:
            if not gap[y]:
                y0 = y
                while y < n and not gap[y]:
                    y += 1
                bands.append((y0, y))
            else:
                y += 1
        if bands:
            hs = np.array([b[1] - b[0] for b in bands], np.float32)
            med = float(np.median(hs))
            bands = [b for b, h in zip(bands, hs) if h >= 0.45 * med]      # dots / underlines are not lines
        if len(bands) == want:
            return bands
        if not best:
            best = bands
    return best


def _band_letters(ink: np.ndarray, Y: np.ndarray, y0: int, y1: int):
    """Letter-sized pieces of one line, left to right: [(x0, y0, x1, y1, mask)] (dots / accents attached)."""
    sub = ink[y0:y1]
    n, lab, st, _ = cv2.connectedComponentsWithStats(sub.astype(np.uint8), connectivity=8)
    comps = [(int(st[i][0]), int(st[i][1]), int(st[i][0] + st[i][2]), int(st[i][1] + st[i][3]), int(st[i][4]), i) for i in range(1, n)]
    if not comps:
        return [], 0.0
    areas = np.array([c[4] for c in comps], np.float32)
    big = float(np.median(areas[areas >= 0.3 * areas.max()]))
    letters = [c for c in comps if c[4] >= 0.30 * big]
    small = [c for c in comps if c[4] < 0.30 * big]
    out = []
    for c in sorted(letters, key=lambda c: c[0]):
        m = lab == c[5]
        x0, ya, x1, yb = c[0], c[1], c[2], c[3]
        for d in small:                                          # i-dots, ! and ? dots, accents
            if d[0] < x1 + 1 and d[2] > x0 - 1 and abs((d[1] + d[3]) / 2 - (ya + yb) / 2) < 1.2 * (yb - ya):
                m = m | (lab == d[5])
                x0, ya, x1, yb = min(x0, d[0]), min(ya, d[1]), max(x1, d[2]), max(yb, d[3])
        out.append((x0, ya, x1, yb, m))
    return out, big


def redraw_lettering(out: np.ndarray, box, text: str, info_out: dict = None):
    """Redraw damaged lettering from typed text. `box` = fractions x0,y0,x1,y1 round a caption / balloon; `text` = the
    WHOLE lettering in the box as it should read, one line per line. Lines whose letters match the typed text one for
    one are kept exactly as scanned and become the letter library. A line that does not match (letters missing or
    hidden) is wiped and redrawn from the typed words using the letter shapes of that same page. Nothing is
    drawn that was not typed; a letter with no example on the page is reported and the line is left alone.
    Returns (image, list of redrawn line numbers (1-based))."""
    info = info_out if info_out is not None else {}
    info.update({"redrawn": [], "kept": [], "missing": [], "message": ""})
    out0 = out
    out, back = _as_float(out)
    if out is None:
        info["message"] = "This page cannot be used for redrawing."
        return out0, []
    H, W = out.shape[:2]
    bx = _box_px(box, H, W)
    if bx is None:
        info["message"] = "Drag a box round the caption and type its words."
        return out0, []
    x0, y0, x1, y1 = bx
    text = text if isinstance(text, str) else ""
    typed = [ln.rstrip() for ln in text.replace("\r", "").split("\n")]
    typed = [ln for ln in typed if ln.strip()]
    if x1 - x0 < 24 or y1 - y0 < 24 or not typed:
        info["message"] = "Drag a box round the caption and type its words."
        return out0, []
    sub = out[y0:y1, x0:x1].astype(np.float32)
    Y = sub @ np.array([0.299, 0.587, 0.114], np.float32)
    paper = float(np.percentile(Y, 90))
    ink = (Y < paper * 0.45)                          # real ink only: grey stain and ghosts do not count
    ink = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)).astype(bool)
    n_, lab_, st_, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    if n_ > 2:                                           # caption frame / long lines are not letters: take them out
        hh = np.array([st_[i][3] for i in range(1, n_) if st_[i][4] >= 20], np.float32)
        mh0 = float(np.median(hh)) if hh.size else 0.0
        for i in range(1, n_):
            if mh0 and max(st_[i][2], st_[i][3]) > 3.0 * mh0:
                ink[lab_ == i] = False
    bands = _letter_bands(ink, len(typed))
    if len(bands) != len(typed):
        info["message"] = ("The box shows %d line(s) of lettering but you typed %d. Type one line per line of the caption "
                           "(a line that is completely missing cannot be placed)." % (len(bands), len(typed)))
        return out0, []
    alnum = lambda ln: [ch for ch in ln if ch.isalnum()]
    per = []
    for (ya, yb), ln in zip(bands, typed):
        letters, big = _band_letters(ink, Y, ya, yb)
        want = len(alnum(ln))
        extra = len(letters) - want
        if extra > 0:                                    # commas, periods, hyphens and specks are pieces too: drop only
            hs = [l[3] - l[1] for l in letters]          # clearly small ones (never a full-height letter such as I)
            mh = float(np.median(hs))
            small = sorted((i for i, h in enumerate(hs) if h < 0.6 * mh), key=lambda i: int(letters[i][4].sum()))
            if len(small) >= extra:
                drop = set(small[:extra])
                letters = [l for i, l in enumerate(letters) if i not in drop]
        per.append((letters, ya, yb, ln, len(letters) == want))
    if not any(p[4] for p in per):
        info["message"] = "No line matched the typed words letter for letter, so there are no letter shapes to copy from."
        return out0, []
    # letter library from intact lines
    ink_rgb_px = sub.reshape(-1, 3)
    if ink.any():                                      # the darkest fifth of the ink (<=, not <: flat black ink has one value, and '<' left nothing)
        darkest = ink & (Y <= np.percentile(Y[ink], 20))
        ink_rgb_px = sub[darkest] if darkest.any() else sub[ink]
    ink_col = np.median(ink_rgb_px, axis=0)
    lib, heights, gaps, lefts, rights = {}, [], [], [], []
    for letters, ya, yb, ln, okl in per:
        if not okl:
            continue
        chars = alnum(ln)
        lefts.append(letters[0][0]); rights.append(letters[-1][2])
        line_base = float(np.median([l[3] for l in letters]))
        for k, ((a, b, c, d, m), ch) in enumerate(zip(letters, chars)):
            cov = np.clip((paper - Y[ya + b:ya + d, a:c]) / max(paper - float(ink_col.mean()), 1e-3), 0, 1)
            cov = cov * cv2.dilate(m[b:d, a:c].astype(np.uint8), np.ones((3, 3), np.uint8))
            lib.setdefault(ch.upper(), []).append((cov.astype(np.float32), d - b, c - a, int(round(line_base - d))))
            heights.append(d - b)
            if k:
                gaps.append(a - letters[k - 1][2])
    cap = float(np.median(heights))
    gap = float(np.clip(np.median([g for g in gaps if g <= 0.5 * cap] or [0.08 * cap]), 1, 0.4 * cap))
    wg = [g for g in gaps if g > 0.5 * cap]
    word_gap = float(np.median(wg)) if wg else 0.55 * cap
    stroke = float(np.clip(np.median([min(v[0].shape) * 0.18 for vs in lib.values() for v in vs]), 1.5, 8.0))
    flush_left = (float(np.median(lefts)) - float(np.min(lefts))) <= 0.05 * (x1 - x0)      # indented first lines do not count
    gl_left, gl_right = int(min(lefts)) - 2, int(max(rights)) + 2          # letters only; the caption frame is left alone
    ends = [b[0] for b in bands] + [sub.shape[0]]
    starts = [0] + [b[1] for b in bands]
    wipe_rows = []
    for i, (ya_, yb_) in enumerate(bands):
        pad = int(0.25 * (yb_ - ya_))
        wipe_rows.append((max(ya_ - pad, (starts[i] + ya_) // 2 if i else ya_ - pad), min(yb_ + pad, (yb_ + ends[i + 1]) // 2 if i + 1 < len(bands) else yb_ + pad)))
    res = out.copy()
    bg = np.median(sub[(Y > paper * 0.93)], axis=0) if (Y > paper * 0.93).any() else np.array([paper] * 3)
    counters = {}
    for ch, vs in list(lib.items()):                      # a piece that was a split or merged letter is not a good example
        if len(vs) >= 3:
            mw = float(np.median([v[2] for v in vs]))
            good = [v for v in vs if 0.7 * mw <= v[2] <= 1.4 * mw]
            lib[ch] = good or vs
    medw = {ch: float(np.median([v[2] for v in vs])) for ch, vs in lib.items()}
    for idx, (letters, ya, yb, ln, okl) in enumerate(per, 1):
        if okl:
            info["kept"].append(idx)
            continue
        # A line is only redrawn when letters are really MISSING: fewer pieces than letters AND clearly less ink width
        # than the typed word needs. Touching letters (fewer pieces, same width) and stray extra pieces stay as scanned.
        need = sum(medw.get(ch.upper(), cap * 0.6) for ch in alnum(ln))
        have = sum(l[2] - l[0] for l in letters)
        wide = sum(1 for a_, b_ in zip(letters, letters[1:]) if b_[0] - a_[2] > 0.45 * cap)
        big_gap = any(b_[0] - a_[2] > 1.6 * max(word_gap, 0.5 * cap) for a_, b_ in zip(letters, letters[1:]))   # a gap far wider than any word space on this page
        hole = have < 0.72 * need or wide > max(len(ln.split()) - 1, 0) or big_gap   # much less ink than the words need / unexplained gap
        span_short = False
        if len(letters) >= len(alnum(ln)) or not (hole or span_short):
            info["kept"].append(idx)
            continue
        missing = sorted({ch.upper() for ch in alnum(ln) if ch.upper() not in lib})
        if missing:
            info["missing"] += [m for m in missing if m not in info["missing"]]
            continue
        glyphs, x = [], 0.0
        words = ln.split()
        for wi, word in enumerate(words):
            if wi:
                x += word_gap
            for ch in word:
                if ch.isalnum():
                    vs = lib[ch.upper()]
                    vs2 = sorted(vs, key=lambda v: abs(v[1] - cap))[:max(1, (len(vs) + 1) // 2)]   # normal-size examples, not a drop cap
                    k = counters.get(ch.upper(), 0); counters[ch.upper()] = k + 1
                    g = vs2[k % len(vs2)]
                    glyphs.append((x, g)); x += g[2] + gap
                elif ch == ".":
                    d = max(2, int(round(stroke * 1.6)))
                    gl = np.zeros((d, d), np.float32); cv2.circle(gl, ((d - 1) // 2, (d - 1) // 2), d // 2, 1.0, -1)
                    glyphs.append((x, (gl, d, d, 0))); x += d + gap
                elif ch == "-":
                    w_ = int(0.55 * cap); h_ = max(2, int(round(stroke * 1.3)))
                    glyphs.append((x, (np.ones((h_, w_), np.float32), h_, w_, int(0.4 * cap)))); x += w_ + gap
        if not glyphs:
            continue
        total = x - gap
        l0, r0 = (letters[0][0], letters[-1][2]) if letters else (None, None)
        spread = lambda v: float(np.percentile(v, 75) - np.percentile(v, 25))
        justified = len(lefts) > 3 and spread(rights) < 0.04 * (x1 - x0) and spread(lefts) < 0.04 * (x1 - x0)
        if justified:
            left = float(np.median(lefts))
        elif flush_left:
            left = float(l0) if (l0 is not None and abs(l0 - np.median(lefts)) < 0.12 * (x1 - x0)) else float(np.median(lefts))
        else:
            left = float(np.median([(l + r) / 2 for l, r in zip(lefts, rights)]) - total / 2)
        target = float(np.median(rights) - np.median(lefts)) if justified else min(total, gl_right - left)
        k = target / max(total, 1.0)                           # hand lettering is squeezed / stretched to fit its line
        if not (0.68 <= k <= 1.32):
            info["message"] = "Line %d: the typed words do not fit the space the original line used (check the spelling)." % idx
            continue
        glyphs = [(gx * k, (cv2.resize(g[0], (max(1, int(round(g[2] * k))), g[1]), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR),
                            g[1], max(1, int(round(g[2] * k))), g[3])) for gx, g in glyphs]
        baseline = ya + (float(np.median([l[3] for l in letters])) if letters else (yb - ya))   # this line's own baseline
        wy0 = int(max(baseline - 1.0 * cap - 1, starts[idx - 1] if idx > 1 else 0))        # only this line's own rows
        wy1 = int(min(baseline + 5, ends[idx] if idx < len(bands) else sub.shape[0]))
        wy0 = int(max(min(wy0, ya - 2), starts[idx - 1] if idx > 1 else 0))        # ... including the tops / tails of its own old letters
        wy1 = int(min(max(wy1, yb + 2), ends[idx] if idx < len(bands) else sub.shape[0]))
        hmax = max(g[1][1] for g in glyphs)
        r0, r1 = min(wy0, int(baseline - hmax) - 4), max(wy1, int(baseline) + 10)
        r0, r1 = max(r0, 0), min(r1, sub.shape[0])
        wipe = res[y0 + r0:y0 + r1, x0 + gl_left:x0 + gl_right]
        wipe[wy0 - r0:wy1 - r0] = bg.astype(res.dtype)                      # old remains of this line go
        alpha = np.zeros((r1 - r0, gl_right - gl_left), np.float32)
        for gx, (cov, h, w_, boff) in glyphs:
            px, py = int(round(left + gx)) - gl_left, int(round(baseline - r0)) - h - boff
            if px < 0 or px + w_ > alpha.shape[1] or py < 0 or py + h > alpha.shape[0]:
                info.setdefault("skipped", []).append((px, py, w_, h))
                continue
            alpha[py:py + h, px:px + w_] = np.maximum(alpha[py:py + h, px:px + w_], cov)
        a3 = alpha[..., None]
        wipe[:] = (wipe * (1 - a3) + ink_col * a3).astype(res.dtype)
        info["redrawn"].append(idx)
    if not info["redrawn"]:
        info["message"] = ("No line needed redrawing - every line already matches the typed words." if not info["missing"] else
                           "No letter shape on the page to copy for: %s. Nothing was drawn." % ", ".join(info["missing"]))
    return (back(res) if info["redrawn"] else out0), list(info["redrawn"])


def enhance_lettering(rgb: np.ndarray, strength: float = 1.0, region_override=None):
    """Make lettering readable without touching anything else. Works only inside detected lettering blocks:
    (1) blurred letters are sharpened (halo-limited), (2) letters that have bled or filled in are thinned,
    (3) letters that are too faint are darkened toward printed-ink black. Words, shapes and positions are unchanged.
    Returns (image, info dict with 'sharpen', 'thin', 'darken' amounts and the measurements)."""
    info = {"sharpen": 0.0, "thin": 0.0, "darken": 0.0}
    if strength <= 0:
        return rgb, info
    region, wt, Y, sc = find_lettering(rgb)
    if region_override is not None:                  # the person marked the caption: no need to detect it
        k_ = np.ones((_odd(max(5, 9 * sc)),) * 2, np.uint8)
        narrow = cv2.morphologyEx(Y, cv2.MORPH_CLOSE, k_) - Y
        region = region_override.astype(np.uint8)
        wt = (np.clip((narrow - 0.08) / 0.22, 0, 1) * (cv2.dilate(Y, k_) > 0.72) * region).astype(np.float32)
    ms = measure_lettering(region, wt, Y, sc) if region.any() else None
    if ms is None:
        return rgb, info
    info.update({k: round(v, 3) for k, v in ms.items()})
    soft = cv2.GaussianBlur(region.astype(np.float32), (0, 0), 2.0 * sc)[..., None]
    out = rgb
    # 1. blurred letters -> sharpen
    amt = float(np.clip((LETTER_STEEP_OK + 0.04 - ms["steep"]) / 0.14, 0, 1)) * 0.9 * strength
    if amt > 0.05:
        sig = max(0.7, 0.9 * sc)
        k3 = np.ones((3, 3), np.uint8)
        sharp = np.clip(out + amt * (out - cv2.GaussianBlur(out, (0, 0), sig)), cv2.erode(out, k3), cv2.dilate(out, k3))
        out = out + (sharp - out) * soft
        info["sharpen"] = round(amt, 2)
    # 2. bled / filled-in letters -> thin
    th = float(np.clip((ms["fill"] - LETTER_FILL_OK) / 0.15, 0, 1)) * 0.7 * strength
    if th > 0.08:
        thin, _ = thin_strokes(out, th)
        out = out + (thin - out) * soft
        info["thin"] = round(th, 2)
    # 3. faint letters -> darken the ink (the darkest pixels most, so strokes do not get wider)
    if ms["core"] > LETTER_CORE_TARGET + 0.04:
        kk = float(np.clip(LETTER_CORE_TARGET / ms["core"], 0.22, 1.0))
        kk = 1.0 - (1.0 - kk) * min(strength, 1.0)
        Y2 = (out @ LUMA).astype(np.float32)
        t = np.clip((ms["paper"] - Y2) / max(ms["paper"] - ms["core"], 1e-3), 0, 1)
        m = cv2.GaussianBlur(wt, (0, 0), 0.6) * t * t * soft[..., 0]
        out = out * (1.0 - m * (1.0 - kk))[..., None]
        info["darken"] = round(1.0 - kk, 2)
    return np.clip(out, 0, 1).astype(rgb.dtype), info

"""Damage: creases, corners, stain spots, tape, white dots, pen marks, folds."""
from __future__ import annotations

import math
import time

import cv2
import numpy as np

from cleaning.basics import _as_float, _box_px, _cmax, _page_paper_lab
from cleaning.colour import ENRICH_SKIN_AREA_L, FACE_SKIN_C
from cleaning.straighten import _art_margins
from cleaning.stains import _stain_line_mask, fix_spot

# ==== the code ====


PEN_FIND = dict(
    reach=0.005,       # a pen line is at most about this share of the page's short side wide (the closing that covers it is 2x + 1)
    dark=7.0,          # Lab L a line pixel is darker than the colour the closing finds round it ...
    grey_dark=4.0,     # ... or, when it is also greyer (or a different hue: ballpoint blue) than that colour by grey (chroma), this much darker
    grey=4.0,
    ink_L=20.0,        # Lab L under which a pixel is printed black ink: it, and a ring round it (ink_ring px), are never taken
    ink_ring=2,
    ink_over=14.0,     # ... or the page's own darkest print (1st percentile of L) plus this, when that is higher, up to ink_L_max
    ink_L_max=40.0,
    ink_core_max=28.0, # ... only when that darkest print is itself dark (a page with no dark print keeps ink_L)
    past_box=0.06,     # strict: at most this share of a mark may lie past the box (more: the line goes on, it is printed)
    clutter=0.03,      # at most this share of the ring round a mark may be other line pixels: more is a texture (x3 when painted)
    min_px=0.00012,    # a mark smaller than this share of the page's short side squared is a speck, not handwriting (Spots does those)
    max_share=0.35,    # more than this share of the box found means the box is on drawn art, not a pen mark: nothing is done
    grow=2,            # the found line is widened by this (px) so its soft edge goes too
)


def _pen_ink_level(f: np.ndarray) -> float:
    """Lab L under which a pixel of this page counts as printed ink for the pen tool: PEN_FIND ink_L, raised on a page whose darkest
    print is not black (old brown or grey ink: its lines must stay too), up to ink_L_max; a page with no dark print at all keeps ink_L."""
    P = PEN_FIND
    H, W = f.shape[:2]
    sc = 256.0 / max(H, W)
    small = cv2.resize(np.ascontiguousarray(np.clip(f[..., :3], 0, 1).astype(np.float32)), (max(1, int(W * sc)), max(1, int(H * sc))),
                       interpolation=cv2.INTER_AREA) if sc < 1 else np.clip(f[..., :3], 0, 1).astype(np.float32)
    core = float(np.percentile(cv2.cvtColor(np.ascontiguousarray(small), cv2.COLOR_RGB2LAB)[..., 0], 1.0))
    if core > P["ink_core_max"]:                                      # nothing on the page is dark enough to be ink: no print to raise it for
        return float(P["ink_L"])
    return float(np.clip(core + P["ink_over"], P["ink_L"], P["ink_L_max"]))


def find_pen_mask(f: np.ndarray, box, sens: float = 1.0, strict: bool = True):
    """v0.37.37 ('we need a new repair tool... to remove pen and pencil marks. Someone drew a cursive A to the left of the T in Toons'): the pen
    and pencil strokes inside `box` (fractions x0, y0, x1, y1 of the page), as a uint8 mask 0 / 255 (page size). A stroke is a THIN line that is
    darker than the printed colour right round it, or a little darker and greyer / of another hue (graphite, ballpoint). Printed black ink, and a
    ring round it, is never taken, so linework and lettering stay. With `strict` (a box or Fill area) a line that runs into printed black is
    taken for printed art (a whisker, fur, the thin end of a line) and left; painted with the brush, the person has shown the mark, so it is
    taken up to the black, and a line that goes on past the box (a panel border) is left too: the box must hold the whole mark. `sens` (1 = as
    made; the toolbar's Sensitivity) takes fainter marks when higher. Returns (mask, share of the box)."""
    P = PEN_FIND
    sens = float(np.clip(sens, 0.3, 3.0))
    H, W = f.shape[:2]
    mask = np.zeros((H, W), np.uint8)
    bx = _box_px(box, H, W)
    if bx is None:
        return mask, 0.0
    x0, y0, x1, y1 = bx
    if x1 - x0 < 4 or y1 - y0 < 4:
        return mask, 0.0
    s = min(H, W)
    r = max(3, int(round(P["reach"] * s)))
    X0, Y0, X1, Y1 = max(x0 - 2 * r, 0), max(y0 - 2 * r, 0), min(x1 + 2 * r, W), min(y1 + 2 * r, H)
    c = np.ascontiguousarray(np.clip(f[Y0:Y1, X0:X1, :3], 0, 1).astype(np.float32))
    lab = cv2.cvtColor(c, cv2.COLOR_RGB2LAB)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    L = lab[..., 0]
    bgL = cv2.morphologyEx(L, cv2.MORPH_CLOSE, k)                     # the colour round a thin dark line: the line closed over
    bga = cv2.morphologyEx(lab[..., 1], cv2.MORPH_CLOSE, k)
    bgb = cv2.morphologyEx(lab[..., 2], cv2.MORPH_CLOSE, k)
    dark = bgL - L
    grey = np.hypot(bga, bgb) - np.hypot(lab[..., 1], lab[..., 2])
    hue = np.hypot(bga - lab[..., 1], bgb - lab[..., 2])              # a blue line on red has no less chroma, but another hue
    q = math.sqrt(sens)                                               # (gentler than 1 / sens: at 300% the grain of the paper is not a mark)
    cand = (dark > P["dark"] / q) | ((dark > P["grey_dark"] / q) & ((grey > P["grey"] / q) | (hue > 2 * P["grey"] / q)))
    ink = (L < _pen_ink_level(f)).astype(np.uint8)
    ink = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * P["ink_ring"] + 1,) * 2)) > 0
    inside = np.zeros_like(cand)
    inside[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] = True
    cand &= ~ink if strict else (inside & ~ink)                       # strict: seen past the box too, to tell a mark the box holds whole ...
    n, lab_, st, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=8)
    min_px = max(8, int(round(P["min_px"] * s * s / q)))
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] >= min_px
    ring_k = np.ones((4 * r + 1, 4 * r + 1), np.uint8)
    for i in np.nonzero(keep)[0]:                                     # a mark on clean ground, not one line of a texture (fur, shading, grain)
        xa, ya, wa, ha = st[i, 0], st[i, 1], st[i, 2], st[i, 3]
        qa, qb = max(ya - 2 * r, 0), max(xa - 2 * r, 0)
        sub = lab_[qa:ya + ha + 2 * r, qb:xa + wa + 2 * r]
        comp = (sub == i).astype(np.uint8)
        ring = (cv2.dilate(comp, ring_k) > 0) & (comp == 0)
        if ring.any() and float(cand[qa:ya + ha + 2 * r, qb:xa + wa + 2 * r][ring].mean()) > P["clutter"] * (1.0 if strict else 3.0):
            keep[i] = False
    if strict and n > 1:
        near = cv2.dilate(ink.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        keep[np.unique(lab_[near & (lab_ > 0)])] = False
        outside = np.bincount(lab_[~inside].ravel(), minlength=n)          # ... from a line that goes on past it (a panel border, a printed
        keep[1:] &= outside[1:] <= P["past_box"] * st[1:, cv2.CC_STAT_AREA]   # line); a box drawn tight that clips the mark's edge is fine
    m = keep[lab_].astype(np.uint8)
    if P["grow"]:
        m = cv2.dilate(m, np.ones((3, 3), np.uint8), iterations=int(P["grow"]))
    m &= (inside & ~ink).astype(np.uint8)
    found = int(m.sum())
    share = found / float(max(1, (x1 - x0) * (y1 - y0)))
    mask[Y0:Y1, X0:X1] = m * 255
    return mask, share


def remove_pen_marks(out: np.ndarray, box, sens: float = 1.0, info_out: dict = None, strict: bool = True):
    """v0.37.37, Repair > Pen / pencil mark: the strokes find_pen_mask finds inside `box` are filled in from the printed colour round them
    (cv2.inpaint); everything else stays. Nothing is done when the box is mostly 'mark' (PEN_FIND max_share: the box is on drawn art).
    Returns (image float32, pixels filled); info_out['message'] says why when nothing was done."""
    info = info_out if info_out is not None else {}
    info["message"] = ""
    f, _back = _as_float(out)
    if f is None:
        return out, 0
    H, W = f.shape[:2]
    mask, share = find_pen_mask(f, box, sens, strict)
    n = int((mask > 0).sum())
    if n == 0:
        info["message"] = ("No pen or pencil mark found in that box. Raise Sensitivity for a fainter mark" +
                           (", or paint over a mark that runs into a black line (Brush)." if strict else "."))
        return f, 0
    if share > PEN_FIND["max_share"]:
        info["message"] = "Too much of that box looks like a line to be a pen mark (it is probably drawn art). Draw a closer box round the mark."
        return f, 0
    ys, xs = np.nonzero(mask)
    pad = 12
    y0, y1, x0, x1 = max(int(ys.min()) - pad, 0), min(int(ys.max()) + pad + 1, H), max(int(xs.min()) - pad, 0), min(int(xs.max()) + pad + 1, W)
    img8 = (np.clip(f[y0:y1, x0:x1, :3], 0, 1) * 255 + 0.5).astype(np.uint8)
    res8 = cv2.inpaint(img8, mask[y0:y1, x0:x1], 4, cv2.INPAINT_TELEA)
    soft = cv2.GaussianBlur((mask[y0:y1, x0:x1] > 0).astype(np.float32), (0, 0), 0.8)[..., None]
    soft = np.maximum(soft, (mask[y0:y1, x0:x1] > 0).astype(np.float32)[..., None])   # the stroke itself is replaced in full
    res = f.copy()
    res[y0:y1, x0:x1, :3] = f[y0:y1, x0:x1, :3] + (res8.astype(np.float32) / 255.0 - f[y0:y1, x0:x1, :3]) * soft
    return res.astype(np.float32), n


FIND_DAMAGE = dict(
    flat=0.02,       # a pen mark suggested on its own must lie on flat ground: at most this share of edge pixels in the ring round it
    ring=10,         # ... the ring reaches this many pen widths (PEN_FIND reach) out from the mark
    margin=3,        # the suggested box is the mark's, widened by this many pen widths
    most=12,         # at most this many suggestions per page (the biggest first)
)


def find_damage(img, info_out: dict = None) -> list:
    """v0.37.41 (the five-features list: 'Auto-find damage, you confirm'): pen and pencil marks this page may have, found without a box -
    the strokes find_pen_mask finds on the whole page that lie on flat ground (a line next to drawn edges is taken for art), each with a box
    round it that Repair > Pen / pencil takes on its own. Nothing is changed here: each is a suggestion for the person to fix or skip.
    Returns [{'kind': 'pen', 'box': (x0, y0, x1, y1) fractions, 'px': pixels}], the biggest first."""
    P = FIND_DAMAGE
    f, _b = _as_float(img)
    if f is None:
        return []
    H, W = f.shape[:2]
    mask, _share = find_pen_mask(f, (0.0, 0.0, 1.0, 1.0), 1.0, strict=True)
    if not mask.any():
        return []
    r = max(3, int(round(PEN_FIND["reach"] * min(H, W))))
    L8 = np.clip(cv2.cvtColor(np.ascontiguousarray(f[..., :3]), cv2.COLOR_RGB2LAB)[..., 0] * 2.55, 0, 255).astype(np.uint8)
    edges = cv2.Canny(cv2.GaussianBlur(L8, (0, 0), 1.0), 30, 80) > 0
    n, lab_, st, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)
    R = P["ring"] * r
    out = []
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in st[i])
        y0, y1, x0, x1 = max(0, y - R), min(H, y + h + R), max(0, x - R), min(W, x + w + R)
        comp = (lab_[y0:y1, x0:x1] == i).astype(np.uint8)
        outer = cv2.dilate(comp, np.ones((2 * R + 1, 2 * R + 1), np.uint8)) > 0
        inner = cv2.dilate(comp, np.ones((4 * r + 1, 4 * r + 1), np.uint8)) > 0
        ring = outer & ~inner
        if not ring.any() or float(edges[y0:y1, x0:x1][ring].mean()) > P["flat"]:
            continue
        m_ = P["margin"] * r
        box = (max(0, x - m_) / W, max(0, y - m_) / H, min(W, x + w + m_) / W, min(H, y + h + m_) / H)
        out.append({"kind": "pen", "box": tuple(round(v, 5) for v in box), "px": area})
    out.sort(key=lambda d: -d["px"])
    if info_out is not None:
        info_out["found"] = len(out)
    return out[:P["most"]]


STAIN_FIND = dict(px=1100, area=(0.0004, 0.10), drop=(4.5, 36.0), paper=0.55, ink=0.52, solid=0.3, thin=0.016, text=0.36, hard=2.6, fine=9.0, edge=0.03, most=4)
FOLD_FIND = dict(px=1400, strips=16, hit=0.68, score=0.5, alike=0.5, up=0.6, edge=0.03, band=0.012, most=2)


def _page_paper(lab, line):
    """The Lab colour of the page's bare paper (yellowed or white), from its lighter, paler part without lines; None when there is hardly any."""
    ok = (line == 0) & (np.hypot(lab[..., 1], lab[..., 2]) < 32) & (lab[..., 0] > 60)
    if float(ok.mean()) < 0.08:
        return None
    p = lab[ok]
    top = p[:, 0] > np.percentile(p[:, 0], 40)
    hist, xe, ye = np.histogram2d(p[top, 1], p[top, 2], bins=(np.arange(-12, 26, 2.0), np.arange(-6, 34, 2.0)))
    hist = cv2.GaussianBlur(hist.astype(np.float32), (0, 0), 1)
    i, j = np.unravel_index(int(hist.argmax()), hist.shape)
    near = np.hypot(p[:, 1] - xe[i] - 1, p[:, 2] - ye[j] - 1) < 5
    return np.median(p[near], axis=0) if near.any() else None


def find_stains(img) -> list:
    """v0.37.63 (Find damage): brown or yellow stains on the bare paper: places darker and browner than the paper round them (so evenly yellowed paper is none),
    without lettering in them, soft at the edge. Long straight ones are 'tape'. Only suggestions: a pale brown printed figure can look the same. Returns
    [{"kind": "stain" | "tape", "box", "score"}], the clearest first."""
    P = STAIN_FIND
    f, _b = _as_float(img)
    if f is None:
        return []
    H, W = f.shape[:2]
    k = min(1.0, P["px"] / float(max(H, W)))
    s = cv2.resize(np.ascontiguousarray(f[..., :3], np.float32), (max(16, int(W * k)), max(16, int(H * k))), interpolation=cv2.INTER_AREA)
    h, w = s.shape[:2]
    line = cv2.dilate(_stain_line_mask(s, w), np.ones((3, 3), np.uint8))
    lab = cv2.cvtColor(s, cv2.COLOR_RGB2LAB)
    paper = _page_paper(lab, line)
    if paper is None:
        return []
    free = (line == 0).astype(np.float32)
    even = cv2.GaussianBlur(lab * free[..., None], (0, 0), 2.2) / np.maximum(cv2.GaussianBlur(free, (0, 0), 2.2), 1e-3)[..., None]
    like = ((np.abs(even[..., 0] - paper[0]) < 9) & (np.hypot(even[..., 1] - paper[1], even[..., 2] - paper[2]) < 7) & (line == 0)).astype(np.float32)
    wide = cv2.GaussianBlur(like, (0, 0), 0.05 * max(h, w))
    base = cv2.GaussianBlur(even * like[..., None], (0, 0), 0.05 * max(h, w)) / np.maximum(wide, 1e-3)[..., None]       # (the paper as it is round here)
    base[wide < 0.03] = paper
    drop, da, db = base[..., 0] - even[..., 0], even[..., 1] - base[..., 1], even[..., 2] - base[..., 2]
    brown = ((drop > 3.0) & (drop < P["drop"][1]) & (db > -1.0) & (da > -2.5) & (np.hypot(da, db) < 36) & ((db + 0.6 * np.maximum(da, 0)) > 0.12 * drop)
             & (da < 1.1 * np.maximum(db, 0) + 3.5) & (line == 0))                                        # (redder than brown: red print)
    m = cv2.morphologyEx(brown.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    n, lbl, st, _c = cv2.connectedComponentsWithStats(m, connectivity=8)
    slope = cv2.magnitude(cv2.Sobel(even[..., 0], cv2.CV_32F, 0, 1), cv2.Sobel(even[..., 0], cv2.CV_32F, 1, 0)) / 8.0
    busy, fine = cv2.blur(line.astype(np.float32), (15, 15)), np.abs(lab[..., 0] - even[..., 0])
    out = []
    for i in range(1, n):
        x, y, bw, bh, a = (int(v) for v in st[i])
        if not P["area"][0] * h * w <= a <= P["area"][1] * h * w or min(bw / w, bh / h) < P["thin"] or a < P["solid"] * bw * bh:
            continue
        if (y + bh) / h < P["edge"] or y / h > 1 - P["edge"] or (x + bw) / w < P["edge"] or x / w > 1 - P["edge"]:
            continue
        r = 8
        reg = (slice(max(0, y - r), y + bh + r), slice(max(0, x - r), x + bw + r))
        c, ln = (lbl[reg] == i).astype(np.uint8), line[reg] > 0
        ring = (cv2.dilate(c, np.ones((13, 13), np.uint8)) > 0) & (cv2.dilate(c, np.ones((5, 5), np.uint8)) == 0)
        rim = (cv2.dilate(c, np.ones((3, 3), np.uint8)) > 0) & (cv2.erode(c, np.ones((3, 3), np.uint8)) == 0) & ~ln
        on = ring & ~ln
        if int(on.sum()) < 20 or not rim.any():
            continue
        dr = float(np.median(drop[reg][c > 0]))
        if (dr < P["drop"][0] or float(like[reg][on].mean()) < P["paper"] or float(ln[ring].mean()) > P["ink"] or float(busy[reg][c > 0].mean()) > P["text"]
                or float(np.median(slope[reg][rim])) > P["hard"] or float(fine[reg][c > 0].mean()) > P["fine"]):
            continue
        (rw, rh), full = cv2.minAreaRect(cv2.findNonZero(c))[1], a
        tape = min(rw, rh) > 0 and max(rw, rh) > 2.0 * min(rw, rh) and full > 0.82 * rw * rh and max(rw, rh) > 0.10 * w
        px, py = 0.008, 0.008 * w / h
        out.append({"kind": "tape" if tape else "stain", "score": dr * math.sqrt(a / float(h * w)),
                    "box": tuple(round(float(v), 5) for v in (max(0.0, x / w - px), max(0.0, y / h - py), min(1.0, (x + bw) / w + px), min(1.0, (y + bh) / h + py)))})
    out.sort(key=lambda d: -d["score"])
    return out[:P["most"]]


def find_folds(img) -> list:
    """v0.37.63 (Find damage): a fold right across the page: a thin LIGHT line that runs straight from side to side (or top to bottom, up to about 12 degrees off)
    whatever is printed there. (Dark lines are nearly always panel frames.) Returns [{"kind": "crease", "poly": a narrow band along it, "box"}]."""
    P = FOLD_FIND
    f, _b = _as_float(img)
    if f is None:
        return []
    H, W = f.shape[:2]
    k = min(1.0, P["px"] / float(max(H, W)))
    s = cv2.resize(np.ascontiguousarray(f[..., :3], np.float32), (max(64, int(W * k)), max(64, int(H * k))), interpolation=cv2.INTER_AREA)
    L0, ns, out = cv2.cvtColor(s, cv2.COLOR_RGB2LAB)[..., 0], P["strips"], []
    for turned in (False, True):
        L = np.ascontiguousarray(L0.T) if turned else L0
        h, w = L.shape
        line = (cv2.morphologyEx(L, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 7))) > 4).astype(np.float32)
        line = cv2.dilate(line, np.ones((3, 1), np.uint8))
        e, col = np.linspace(0, w, ns + 1).astype(int), np.arange(ns)
        prof = cv2.dilate(np.stack([line[:, e[i]:e[i + 1]].mean(1) for i in col], 1), np.ones((3, 1), np.uint8))       # how much of each strip has the line, row by row
        lite = np.stack([L[:, e[i]:e[i + 1]].mean(1) for i in col], 1)
        at, ys, best = (col + 0.5) / ns - 0.5, np.arange(h), []
        for sl in np.arange(-0.22, 0.2201, 0.0025) * w:
            yy = np.rint(ys[:, None] + sl * at[None]).astype(int)
            ok = (yy >= 12) & (yy < h - 12)
            v = np.where(ok, prof[np.clip(yy, 0, h - 1), col], 0)
            hit, sc = (v > 0.45).mean(1), v.mean(1) * (ok.mean(1) > 0.85)
            y = int(np.argmax(sc + 0.5 * hit))
            best.append((float(hit[y]), float(sc[y]), y, float(sl)))
        best.sort(key=lambda b_: -(b_[0] + b_[1]))
        seen = []
        for hit, sc, y, sl in best:
            if len(seen) >= 12 or hit < P["hit"] or sc < P["score"]:
                break
            if any(abs(y - q) < 0.02 * h for q in seen):
                continue
            seen.append(y)
            yy = np.clip(np.rint(y + sl * at).astype(int), 12, h - 13)
            a, b, mid = lite[yy - 9, col], lite[yy + 9, col], np.max([lite[yy + d, col] for d in (-1, 0, 1)], axis=0)
            if float((np.abs(a - b) < 9).mean()) < P["alike"] or float((mid > np.maximum(a, b) + 1.5).mean()) < P["up"]:
                continue                                                # (another colour above than below: an edge of the print, not a fold)
            p0, p1 = (y - sl / 2.0) / h, (y + sl / 2.0) / h
            if max(p0, p1) < P["edge"] or min(p0, p1) > 1 - P["edge"]:
                continue
            band = [(0.0, p0 - P["band"]), (1.0, p1 - P["band"]), (1.0, p1 + P["band"]), (0.0, p0 + P["band"])]
            band = [(min(max(q, 0.0), 1.0), r) if turned else (r, min(max(q, 0.0), 1.0)) for r, q in band]
            band = [(round(float(q), 5), round(float(r), 5)) for q, r in band]
            out.append({"kind": "crease", "poly": band, "score": hit + sc, "box": (min(q[0] for q in band), min(q[1] for q in band), max(q[0] for q in band), max(q[1] for q in band))})
    out.sort(key=lambda d: -d["score"])
    return out[:P["most"]]


# Every number that decides what counts as smudge / dot is here, so a sample page can be tried and tuned without touching code
# (tape_test.py in the source folder runs the tool on a picture and a box and writes before / mask / after).
TAPE_PARAMS = dict(
    soft=2.0,        # blur (px at any size) that averages halftone dots before colours are compared
    dark_L=40.0,     # lightness below which a pixel is ink / linework and is never touched
    dL=6.0,          # darker than the clean colour around the box by this much (Lab L) counts as smudge ... (v0.36.41: back to 6; 0.36.40 had 4)
    db=3.0,          # ... or yellower / browner by this much (Lab b) (v0.36.41: back to 3; 0.36.40 had 2)
    red_max=5.0,     # a smudge is not redder than the clean colour (Lab a), so red hatching / lips are left alone
    open=5,          # a smudge is a broad patch: lines and hatching narrower than this (px) are not smudge
    grow=4,          # the smudge mask is grown by this much (px): the edge of the stain is softer than its core
    feather=2.0,     # soft edge of the repair (px)
    tile=0.012,      # size of one rebuilt tile, as a share of the page's short side
    margin=0.6,      # context around a tile that must match its surroundings, as a share of the tile
    search=0.6,      # how far (share of the page) to look for clean artwork to copy from
    far=30.0,        # a source colour this far (Lab) from the clean colour around the box is a different colour: never copied (v0.36.41: back to 30; 0.36.40 had 40)
    max_off=6.0,     # most the copied colour may be shifted (Lab units) to match its new surroundings (v0.36.41: back to 6; 0.36.40 had 10)
    min_share=0.02,  # less smudge than this share of the box = nothing to remove
    min_box=12,      # smallest box side (px)
    max_page=0.25,   # largest box, as a share of the page (a smudge is a patch, not a page) (v0.36.41: back to 25%; 0.36.40 had 40%)
    one_dE=12.0, one_share=0.7,   # v0.37.54: the rebuild is for even ground: at least this share of what is round the box within this (Lab) of its middle colour
    budget=10.0,     # seconds the rebuild may take; what is left after that is smoothed in instead (the window never hangs)
)


# --------------------------------------------------------------------------- #
# Tape smudge removal (Page area tool) and white dot fill (Colour tool)
# --------------------------------------------------------------------------- #


def remove_tape_smudge(out: np.ndarray, box, params: dict = None, info_out: dict = None):
    """Remove a tape smudge (brown / yellow glue stain, often mottled) inside `box` (fractions x0,y0,x1,y1 of the page) and
    rebuild the area from the surrounding artwork or paper. The smudge is found as the part of the box that is darker and / or
    browner than the clean colour just outside it (halftone dots are averaged first); ink and linework are never touched, so a
    line that crosses the smudge stays. The area is then rebuilt tile by tile, edge inwards, by copying the best-matching clean
    texture (halftone dots included, so the dot pattern carries on) from elsewhere on the page, never from the smudge, ink or a
    different colour, with its colour nudged to fit; anything that cannot be matched is smoothed in from its surroundings.
    Returns (image, share of the box that was smudge); (out, 0.0) with info_out['message'] saying why when nothing was done
    (box too small or too large, nothing smudge-coloured found, no clean colour around the box)."""
    P = dict(TAPE_PARAMS, **(params or {}))
    info = info_out if info_out is not None else {}
    info.update({"message": "", "mask": None})
    out0 = out
    out, back = _as_float(out)
    if out is None:
        return out0, 0.0
    H, W = out.shape[:2]
    bx = _box_px(box, H, W)
    if bx is None:
        info["message"] = "That box is not valid. Drag a box round the smudge."
        return out0, 0.0
    x0, y0, x1, y1 = bx
    if x1 - x0 < P["min_box"] or y1 - y0 < P["min_box"] or min(H, W) < 96:
        info["message"] = "Drag a bigger box round the smudge."
        return out0, 0.0
    if (x1 - x0) * (y1 - y0) > P["max_page"] * H * W:
        info["message"] = "That box is very large. Drag it just round the smudge."
        return out0, 0.0
    lab = cv2.cvtColor(np.ascontiguousarray(out, dtype=np.float32), cv2.COLOR_RGB2LAB)
    m = cv2.GaussianBlur(lab, (0, 0), P["soft"])
    ink = cv2.dilate((cv2.GaussianBlur(lab[..., 0], (0, 0), 0.8) < P["dark_L"]).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    pad = int(0.012 * min(H, W)) + 8
    ring = np.zeros((H, W), bool)
    ring[max(y0 - pad, 0):y1 + pad, max(x0 - pad, 0):x1 + pad] = True
    ring[y0:y1, x0:x1] = False
    ok = ring & ~ink & (m[..., 0] > 55)
    if int(ok.sum()) < 50:
        info["message"] = "No clean paper or colour around the box to copy from."
        return out0, 0.0
    ref = np.median(m[ok], axis=0)                                   # the clean colour next to the smudge
    if float((np.linalg.norm(m[ok] - ref, axis=-1) < P["one_dE"]).mean()) < P["one_share"]:
        # v0.37.54: several colours round the box (a brick wall, a figure): copying texture that fits ONE of them made patches of the wrong colour (worse than the
        # smudge in 12 of 23 tries). There the brown is lifted off the drawing instead, as the Stain tool does.
        lifted = fix_spot(out, box)
        info["lifted"] = True
        if not lifted[1]["fixed_area"]:
            info["message"] = "No smudge found in the box that could be told from the drawing round it. Try Clean > Stain and click a spot with the right colour."
            return out0, 0.0
        return back(lifted[0]), float(lifted[1]["fixed_area"])
    dL, db, da = ref[0] - m[..., 0], m[..., 2] - ref[2], m[..., 1] - ref[1]
    score = np.maximum(np.clip((dL - P["dL"]) / 8.0, 0, 1), np.clip((db - P["db"]) / 6.0, 0, 1))
    score = score * ((m[..., 1] > -6) & (m[..., 2] > -2) & (da < P["red_max"]) & (db > 1.0))
    box_m = np.zeros((H, W), bool)
    box_m[y0:y1, x0:x1] = True
    M = ((score > 0.5) & box_m & ~ink).astype(np.uint8)
    k = int(P["open"]) | 1
    M = cv2.morphologyEx(M, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    M = cv2.morphologyEx(M, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    n, lb, st, _ = cv2.connectedComponentsWithStats(M, connectivity=8)
    keep = np.zeros(M.shape, bool)
    for i in range(1, n):
        if st[i, 4] >= 30:
            keep |= (lb == i)
    g = int(P["grow"])
    M = cv2.dilate(keep.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * g + 1, 2 * g + 1))).astype(bool) & box_m & ~ink
    share = float(M.sum()) / max(1, (x1 - x0) * (y1 - y0))
    info["mask"] = M
    if share < P["min_share"]:
        info["message"] = "No smudge-coloured area found in the box (it must be browner or darker than the page around it)."
        return out0, 0.0
    cur, remaining = lab.copy(), M.copy()
    far = np.linalg.norm(m - ref, axis=-1) > P["far"]
    bad = (cv2.dilate(M.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
           | cv2.dilate((ink | far).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool))
    t = max(10, int(P["tile"] * min(H, W)))
    mg = max(4, int(P["margin"] * t))
    win = t + 2 * mg
    r_cap = max(int(P["search"] * max(H, W)), 3 * win)
    r_first = min(4 * win, r_cap)                                    # look close by first: the best match is usually right beside the smudge
    integ = cv2.integral(bad.astype(np.uint8))                       # how much of any window is unusable, in O(1) per position
    ry0, ry1, rx0, rx1 = y0, y1, x0, x1                              # the smudge lies inside the box: only this part is ever searched for gaps
    t_start = time.time()
    timed_out = False
    for _ in range(1500):
        rem = remaining[ry0:ry1, rx0:rx1]
        if not rem.any():
            break
        if time.time() - t_start > P["budget"]:
            timed_out = True                                         # never hold the window for long: the rest is smoothed in below
            break
        dist = cv2.distanceTransform(rem.astype(np.uint8), cv2.DIST_L2, 3)
        d_pos = np.where(rem, dist, 1e9)
        cy, cx = np.unravel_index(int(np.argmin(d_pos)), d_pos.shape)
        cy, cx = cy + ry0, cx + rx0
        # put the tile where it covers the most gap (it still touches the known edge): far fewer tiles than centring on the edge point
        best_n, h2 = -1, t // 2
        for dy in (-h2, 0, h2):
            for dx in (-h2, 0, h2):
                qy, qx = min(max(cy + dy, 0), H - 1), min(max(cx + dx, 0), W - 1)
                cnt = int(remaining[max(qy - h2, 0):qy + h2 + 1, max(qx - h2, 0):qx + h2 + 1].sum())
                if cnt > best_n:
                    best_n, by_, bx_ = cnt, qy, qx
        ok_tile = False
        for ccy, ccx in ((by_, bx_), (cy, cx)):                      # the better-placed tile first; the edge-centred one if it has too little context
            ty0, tx0 = max(ccy - t // 2 - mg, 0), max(ccx - t // 2 - mg, 0)
            ty1, tx1 = min(ty0 + win, H), min(tx0 + win, W)
            ty0, tx0 = max(ty1 - win, 0), max(tx1 - win, 0)
            wh, ww = ty1 - ty0, tx1 - tx0
            kn = (~remaining[ty0:ty1, tx0:tx1]).astype(np.float32)
            if kn.sum() >= 0.15 * kn.size:
                ok_tile = True
                cy, cx = ccy, ccx
                break
        if not ok_tile:
            break                                                    # too little known around this spot to match against
        yy, xx = np.mgrid[ty0:ty1, tx0:tx1]
        tgt = remaining[ty0:ty1, tx0:tx1] & (np.abs(yy - cy) <= t // 2 + 1) & (np.abs(xx - cx) <= t // 2 + 1)
        templ = cur[ty0:ty1, tx0:tx1].copy()
        knsum = max(float(kn.sum()), 1.0)
        mask3 = np.repeat(kn[..., None], 3, 2)
        found = None
        r = r_first
        while True:                                                  # widen the search only when nothing clean is found close by
            sy0, sy1, sx0, sx1 = max(cy - r, 0), min(cy + r, H), max(cx - r, 0), min(cx + r, W)
            src = cur[sy0:sy1, sx0:sx1]
            if src.shape[0] >= wh and src.shape[1] >= ww:
                # coarse: lightness only (a third of the work), then the best few candidates are checked on all three channels
                res = cv2.matchTemplate(np.ascontiguousarray(src[..., 0]), np.ascontiguousarray(templ[..., 0]), cv2.TM_SQDIFF, mask=kn) / knsum
                ny, nx = res.shape
                # share of each candidate window that is smudge / ink / a different colour (summed-area table of `bad`)
                A = integ[sy0 + 0:sy0 + ny, sx0 + 0:sx0 + nx]
                B = integ[sy0 + wh:sy0 + wh + ny, sx0 + 0:sx0 + nx]
                Cc = integ[sy0 + 0:sy0 + ny, sx0 + ww:sx0 + ww + nx]
                D = integ[sy0 + wh:sy0 + wh + ny, sx0 + ww:sx0 + ww + nx]
                res = np.where((D - B - Cc + A) > 0.001 * wh * ww, 1e9, res)
                ly, lx = ty0 - sy0, tx0 - sx0
                if 0 <= ly < ny and 0 <= lx < nx:
                    res[max(ly - 1, 0):ly + 2, max(lx - 1, 0):lx + 2] = 1e9
                kk = min(12, res.size)
                top = np.argpartition(res.ravel(), kk - 1)[:kk]
                best = None
                for ix in top:
                    qy, qx = divmod(int(ix), nx)
                    if res[qy, qx] >= 1e8:
                        continue
                    cand_w = src[qy:qy + wh, qx:qx + ww]
                    sc = float((((cand_w - templ) ** 2) * mask3).sum())
                    if best is None or sc < best[0]:
                        best = (sc, qy, qx)
                if best is not None:
                    found = src[best[1]:best[1] + wh, best[2]:best[2] + ww]
                    break
            if r >= r_cap:
                break
            r = min(int(r * 2.5), r_cap)
        if found is None:
            break                                                    # no clean source anywhere
        sw = found
        off = ((templ - sw) * kn[..., None]).sum((0, 1)) / max(float(kn.sum()), 1.0)
        off[0] *= 0.5
        sw = sw + np.clip(off, -P["max_off"], P["max_off"])
        cur[ty0:ty1, tx0:tx1][tgt] = sw[tgt]
        remaining[ty0:ty1, tx0:tx1][tgt] = False
    info["timed_out"] = timed_out
    left = int(remaining.sum())
    if left:                                                         # whatever could not be matched: smooth it in from the surroundings
        u8 = np.clip(cv2.cvtColor(cur, cv2.COLOR_LAB2RGB) * 255, 0, 255).astype(np.uint8)
        ip = cv2.inpaint(u8, remaining.astype(np.uint8) * 255, 3, cv2.INPAINT_TELEA)
        cur[remaining] = cv2.cvtColor(ip.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)[remaining]
    alpha = np.clip(cv2.GaussianBlur(M.astype(np.float32), (0, 0), P["feather"]) * 1.3, 0, 1) * (~ink)
    new = lab * (1 - alpha[..., None]) + cur * alpha[..., None]
    info["smoothed_px"] = left
    return back(np.clip(cv2.cvtColor(new.astype(np.float32), cv2.COLOR_LAB2RGB), 0, 1)), share


WHITE_DOT_INK_C = 30.0    # (fill_white_dots) a dark ring pixel is black ink only under this chroma; a deep red around a white dot is print, the dot is filled
WHITE_DOT_PARAMS = dict(
    max_diam=0.0065,   # biggest dot, as a share of the page's short side (at least 3 px): bigger white shapes are highlights / lettering (v0.36.41: back to 0.65%; 0.36.40 had 0.9%)
    min_diam=1,        # px
    white_L=84.0,      # a pixel this light and ...
    white_C=20.0,      # ... this colourless (Lab chroma) is 'white paper'
    ring_cover=0.80,   # at least this share of the ring around a dot must be coloured print (not white): the dot is inside colour (v0.36.41: back to 80%; 0.36.40 had 70%)
    ring_chroma=14.0,  # ... and that print must really be coloured (mean Lab chroma), so grey / black areas and lettering are skipped
    ink_max=0.12,      # at most this share of the ring may be black ink: a dot beside linework or inside a letter is left alone (v0.36.41: back to 12%; 0.36.40 had 18%)
    crowd=0.05,        # more white than this share of the neighbourhood (a 7-dot-wide window) = halftone / texture / paper, not a stray dot: left alone (v0.36.41: back to 5%; 0.36.40 had 7%)
    margin=0.03,       # on a whole page, the outer 3 % (paper margin, scan edge) is never touched
    gap_fill=True,     # v0.36.98: a white gap between black ink and colour (the colour plate printed off the line) takes the colour it touches
    touch_colour=0.25, # ... when at least this share of its one-pixel border is coloured print (an eye white or a letter's counter touches only ink: kept)
    gap_closed=0.85,   # ... and at least this share of that border is ink or colour (a gap opening into white paper or a balloon is kept)
    gap_len=15.0,      # ... a sliver along a line may be this many times the biggest dot long ...
    gap_width=0.5,     # ... when it is no wider than this share of the biggest dot (measured inside it: a long curved gap too) ...
    gap_area=12.0,     # ... and covers at most this many biggest-dot squares
    gap_ink=0.10,      # a gap touches black ink for at least this share of its border: a white streak inside colour with no line (a highlight) is kept
)


def fill_white_dots(out: np.ndarray, box=None, params: dict = None, info_out: dict = None):
    """Fill small isolated white dots (paper showing through the ink) with the colour printed around them. Inside `box`
    (fractions x0,y0,x1,y1; the whole page when None). A dot is a tiny, compact, white (light and colourless) pixel group
    that is completely surrounded by coloured print. Guardrails, each reported in info_out['skipped']: a white shape
    bigger than max_diam (a highlight, a balloon, lettering) is kept; a ring that is not mostly coloured (paper margin,
    white lettering on colour, the white between halftone dots) is kept; black ink in the ring (a letter's counter, a
    gap in linework) is kept; where white dots are crowded (halftone / texture) nothing is filled; the page margin is
    never touched. The fill is the median colour of the print around the dot, blended in softly (one pixel).
    Returns (image, number of dots filled)."""
    P = dict(WHITE_DOT_PARAMS, **(params or {}))
    info = info_out if info_out is not None else {}
    info.update({"filled": 0, "found": 0, "gaps": 0, "skipped": {"too big": 0, "not in colour": 0, "beside ink": 0, "crowded": 0, "margin": 0, "thin": 0}})
    out0 = out
    out, back = _as_float(out)
    if out is None or min(out.shape[:2]) < 64:
        return out0, 0
    H, W = out.shape[:2]
    x0, y0, x1, y1 = 0, 0, W, H
    if box is not None:
        bx = _box_px(box, H, W)
        if bx is None:
            return out0, 0
        x0, y0, x1, y1 = bx
        if x1 - x0 < 8 or y1 - y0 < 8:
            return out0, 0
    f = np.ascontiguousarray(out, dtype=np.float32)
    lab = cv2.cvtColor(f, cv2.COLOR_RGB2LAB)
    L, C = lab[..., 0], np.hypot(lab[..., 1], lab[..., 2])
    white = (L >= P["white_L"]) & (C <= P["white_C"])
    d_max = max(3.0, P["max_diam"] * min(H, W))
    n, lb, st, cent = cv2.connectedComponentsWithStats(white.astype(np.uint8), connectivity=8)
    area_max = math.pi * (d_max / 2.0) ** 2 * 1.6
    cand = []
    big = 0
    sliver = set()                                                 # v0.36.98: long thin white along a line (judged as a possible gap only)
    dist = None
    for i in range(1, n):
        x, y, w, h, a = (int(v) for v in st[i])
        if not (x0 <= x and y0 <= y and x + w <= x1 and y + h <= y1):
            continue
        thin = max(w, h) > 2.2 * min(w, h) + 1                      # a thin white line, not a dot (v0.36.98: kept unless it is a gap between ink and colour)
        if a > area_max or max(w, h) > 1.8 * d_max:
            ok = False
            if P["gap_fill"] and a <= P["gap_area"] * d_max * d_max and max(w, h) <= P["gap_len"] * d_max:
                if dist is None:
                    dist = cv2.distanceTransform(white.astype(np.uint8), cv2.DIST_L2, 3)
                r_in = float(dist[y:y + h, x:x + w][lb[y:y + h, x:x + w] == i].max())
                ok = 2.0 * r_in <= max(2.0, P["gap_width"] * d_max)
            if not ok:
                if a > 0.2 * area_max:
                    big += 1
                continue
            sliver.add(i)
        elif thin and not P["gap_fill"]:
            continue
        elif thin:
            sliver.add(i)
        cand.append(i)
    info["found"] = len(cand)
    info["skipped"]["too big"] = big
    if not cand:
        return out0, 0
    # crowding: white dots everywhere (halftone gaps, paper texture) are not stray dots
    win = max(15, int(round(7 * d_max)))
    dens = cv2.blur(white.astype(np.float32), (win, win))              # how much of the neighbourhood is white at all
    _small = white & (st[:, 4][lb] <= area_max) if P["gap_fill"] else None
    dens_s = cv2.blur(_small.astype(np.float32), (win, win)) if _small is not None else dens   # v0.36.98: for a gap, only small white counts (open paper past the line does not)
    rr = max(2, int(round(0.6 * d_max)))
    k_ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rr + 1, 2 * rr + 1))
    if len(cand) > 400:                                                # halftone / texture: thousands of white gaps. Settle the crowded ones in one go
        ci = np.asarray(cand)
        cyy = np.clip(cent[ci, 1].round().astype(int), 0, H - 1)
        cxx = np.clip(cent[ci, 0].round().astype(int), 0, W - 1)
        crowded = (dens[cyy, cxx] - st[ci, 4] / float(win * win)) > P["crowd"]
        if P["gap_fill"]:                                              # v0.36.98: open paper past a line is not texture: a gap is crowded only by small white
            crowded &= (dens_s[cyy, cxx] - st[ci, 4] / float(win * win)) > P["crowd"]
        info["skipped"]["crowded"] += int(crowded.sum())
        cand = [int(c) for c in ci[~crowded]]
    res = f.copy()
    filled = 0
    edge = int(P["margin"] * min(H, W)) if box is None else 0
    for i in cand:
        x, y, w, h = (int(v) for v in st[i][:4])
        if edge and (x < edge or y < edge or x + w > W - edge or y + h > H - edge):
            info["skipped"]["margin"] += 1
            continue
        ya, yb, xa, xb = max(y - rr - 1, 0), min(y + h + rr + 1, H), max(x - rr - 1, 0), min(x + w + rr + 1, W)
        comp = (lb[ya:yb, xa:xb] == i).astype(np.uint8)
        ringm = (cv2.dilate(comp, k_ring) > 0) & (comp == 0)
        if not ringm.any():
            continue
        lw, lcc, lwh = L[ya:yb, xa:xb][ringm], C[ya:yb, xa:xb][ringm], white[ya:yb, xa:xb][ringm]
        ink = (lw < 35.0) & (lcc < WHITE_DOT_INK_C)                    # v0.36.82: black ink is dark AND nearly colourless: a deep red (Ink density on a Golden Age page) is print
        coloured = ~lwh & ~ink
        thin = i in sliver
        gap_col = None
        if float(ink.mean()) > P["ink_max"] or thin:
            # v0.36.98 ('what if the white is between a black line and a color? I think it should take on the color rather than ignore it'):
            # judged on the pixels the white touches. Touching coloured print (and closed in by ink and colour): it takes that colour.
            touch = (cv2.dilate(comp, np.ones((3, 3), np.uint8)) > 0) & (comp == 0)
            tl, tcc, tw = L[ya:yb, xa:xb][touch], C[ya:yb, xa:xb][touch], white[ya:yb, xa:xb][touch]
            tink = (tl < 35.0) & (tcc < WHITE_DOT_INK_C)
            tcol = ~tw & ~tink & (tcc >= P["ring_chroma"])
            if (P["gap_fill"] and tcol.size and float(tcol.mean()) >= P["touch_colour"] and float((tink | tcol).mean()) >= P["gap_closed"]
                    and float(tink.mean()) >= P["gap_ink"]):
                gap_col = np.median(lab[ya:yb, xa:xb][touch][tcol], axis=0)
            else:
                info["skipped"]["thin" if (thin and float(ink.mean()) <= P["ink_max"]) else "beside ink"] += 1
                continue
        elif float((~lwh).mean()) < P["ring_cover"] or not coloured.any() or float(lcc[coloured].mean()) < P["ring_chroma"]:
            info["skipped"]["not in colour"] += 1
            continue
        if float((dens if gap_col is None else dens_s)[y:y + h, x:x + w].mean()) - float(comp.sum()) / float(win * win) > P["crowd"]:
            info["skipped"]["crowded"] += 1
            continue
        _rl = lab[ya:yb, xa:xb][ringm]
        med = np.median(_rl[coloured], axis=0) if gap_col is None else gap_col   # the print round the dot (0.36.82: a deep red under L 35 counts; black ink does not)
        if gap_col is not None:
            info["gaps"] += 1
        rgb = cv2.cvtColor(med.reshape(1, 1, 3).astype(np.float32), cv2.COLOR_LAB2RGB).reshape(3)
        grown = cv2.dilate(comp, np.ones((3, 3), np.uint8)).astype(np.float32)           # one pixel more: the dot's soft fringe
        if gap_col is not None:                                                          # v0.36.98: a gap's fringe never tints the black line beside it
            grown *= ~((L[ya:yb, xa:xb] < 35.0) & (C[ya:yb, xa:xb] < WHITE_DOT_INK_C))
        a_ = cv2.GaussianBlur(grown, (0, 0), 0.6)[..., None]
        a_ = np.clip(a_ * 1.15, 0, 1) * (grown[..., None] > 0)
        res[ya:yb, xa:xb] = res[ya:yb, xa:xb] * (1 - a_) + rgb[None, None, :] * a_
        filled += 1
    info["filled"] = filled
    return (back(np.clip(res, 0, 1)) if filled else out0), filled


CREASE_WORK = 1600            # px: the longer side of the picture the crease is looked for on (a fold is only a few pixels wide: a smaller picture would wash it out)
CREASE_ZONE = 0.18            # the chord's ends lie within this share of the page's width / height of the corner
CREASE_LEG_MIN = 0.03         # ... and not closer than this (a crease shorter than 3% is not a fold)
CREASE_ANGLE = (20.0, 70.0)   # the chord's angle to the page edge (degrees): a line within 8 degrees of 0 / 90 is a frame or a scanner edge, never a corner fold
CREASE_HALF = 7               # px (work size) sampled each side of the chord
CREASE_MIN = {"ridge": 1.8, "pair": 2.6, "flap": 3.2}    # the least Lab L contrast a narrow ridge, a shadow + highlight pair, or a folded-flap step must show along the chord
CREASE_CONSIST = 0.80         # ... along at least this share of its length, always with the same sign
CREASE_INK_MAX = 0.08         # at most this share of the chord may touch ink (the ends are never repaired where there is ink)
CREASE_ART_MAX = 0.15         # at most this share of the chord may lie inside the box of the art
CREASE_INK_DL, CREASE_INK_DC = 22.0, 14.0   # ink: darker than the paper by this (Lab L) or this far from the paper's own colour (Lab a, b)


# --------------------------------------------------------------------------- #
# v0.36.44: three guarded repair passes (all OFF by default; a page they find nothing on is returned exactly as it was)
#   1. corner crease (fix_corner_crease): a fold line cutting off a page corner through blank paper
#   2. stain spot (fix_stain_spots): a small grey-brown blotch inside a flesh area
#   3. cool fringe (soften_cool_fringe): the blue cast left on thin-line fringes, halftone greys and paper
# --------------------------------------------------------------------------- #


def _crease_ends(w: int, h: int, corner: str, a: float, b: float):
    """End points of the chord that cuts the corner off: a along the horizontal edge, b along the vertical one (pixels)."""
    if corner == "br":
        return (w - 1 - a, h - 1.0), (w - 1.0, h - 1 - b)
    if corner == "bl":
        return (a, h - 1.0), (0.0, h - 1 - b)
    if corner == "tr":
        return (w - 1 - a, 0.0), (w - 1.0, b)
    return (a, 0.0), (0.0, b)


def _chord_maps(p1, p2, half: int):
    d = np.array(p2, np.float32) - np.array(p1, np.float32)
    n = float(np.hypot(d[0], d[1]))
    nt = max(8, int(n / 1.5))
    t = np.linspace(0.0, 1.0, nt, dtype=np.float32)
    cx, cy = p1[0] + t * d[0], p1[1] + t * d[1]
    nx, ny = -d[1] / n, d[0] / n
    offs = np.arange(-half, half + 1, dtype=np.float32)
    X = (cx[None, :] + offs[:, None] * nx).astype(np.float32)
    Y = (cy[None, :] + offs[:, None] * ny).astype(np.float32)
    return X, Y, offs, cx, cy, n


def _crease_score(Ls, dcm, ink_l, X, Y, offs, cx, cy, box):
    """Score one candidate chord: (score, kind, ridge size, consistency, ink share, art share) or None when it fails a guard."""
    P = cv2.remap(Ls, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    Dc = cv2.remap(dcm, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    near = np.abs(offs) <= 3
    ink = (P[near].min(0) < ink_l) | (Dc[near].max(0) > CREASE_INK_DC)
    if float(ink.mean()) > CREASE_INK_MAX:
        return None                                              # the line crosses ink (a frame, lettering, linework): not a crease in blank paper
    x0, y0, x1, y1 = box
    inside = (cx >= x0) & (cx <= x1) & (cy >= y0) & (cy <= y1)
    if float(inside.mean()) > CREASE_ART_MAX:
        return None                                              # most of it lies in the art, not in the outer margin
    side_l = P[(offs >= -7) & (offs <= -4)].mean(0)
    side_r = P[(offs >= 4) & (offs <= 7)].mean(0)
    c = P[np.abs(offs) <= 1].mean(0)
    sig = {"ridge": c - 0.5 * (side_l + side_r),
           "pair": P[(offs >= 1) & (offs <= 3)].mean(0) - P[(offs >= -3) & (offs <= -1)].mean(0),
           "flap": side_r - side_l}
    ok = ~ink
    if int(ok.sum()) < 8:
        return None
    best = None
    for kind, v in sig.items():
        vv = v[ok]
        m = float(np.median(vv))
        if abs(m) < CREASE_MIN[kind]:
            continue
        cons = float(np.mean((np.sign(vv) == np.sign(m)) & (np.abs(vv) >= 0.45 * CREASE_MIN[kind])))
        if cons < CREASE_CONSIST:
            continue
        sc = abs(m) * cons
        if best is None or sc > best[0]:
            best = (sc, kind, round(abs(m), 2), round(cons, 3), round(float(ink.mean()), 3), round(float(inside.mean()), 3))
    return best


def detect_corner_creases(img: np.ndarray):
    """v0.36.44 (s01-style defect): a fold or dog-ear that cuts a corner of the page. Found only when ALL of these hold: the line is a CHORD between two perpendicular page edges, both ends
    within CREASE_ZONE of the corner, its angle to the edge between 20 and 70 degrees (a line within 8 degrees of an edge is a frame or a scanner edge: never looked at); the paper across it
    shows a narrow ridge, a shadow + highlight pair or a step (a folded flap), consistently along its length (never black ink, never a saturated colour); it lies in the outer margin paper (at
    most CREASE_ART_MAX of it inside the art's box, at most CREASE_INK_MAX touching ink) - so a printed frame, lettering or linework in the way means no crease. Needs paper to compare with
    (a page printed to its edge has none: nothing is found). Returns a list of {"corner", "p1", "p2" (fractions of the page), "angle", "kind", "ridge", "consist", "half"}."""
    if img.ndim != 3 or min(img.shape[:2]) < 300:
        return []
    H0, W0 = img.shape[:2]
    k = min(1.0, CREASE_WORK / float(max(H0, W0)))
    f = np.ascontiguousarray(img, np.float32)
    sm = cv2.resize(f, (max(8, int(round(W0 * k))), max(8, int(round(H0 * k)))), interpolation=cv2.INTER_AREA) if k < 1.0 else f
    h, w = sm.shape[:2]
    ext = _art_margins(sm)
    pl = _page_paper_lab(sm)
    if ext is None or pl is None:
        return []
    m, _keep = ext
    box = (float(m["left"]), float(m["top"]), float(w - 1 - m["right"]), float(h - 1 - m["bottom"]))
    lab = cv2.cvtColor(sm, cv2.COLOR_RGB2LAB)
    Ls = cv2.GaussianBlur(lab[..., 0], (0, 0), 0.8)
    dcm = cv2.GaussianBlur(np.hypot(lab[..., 1] - float(pl[1]), lab[..., 2] - float(pl[2])).astype(np.float32), (0, 0), 0.8)
    ink_l = float(pl[0]) - CREASE_INK_DL
    resp = np.abs(cv2.GaussianBlur(lab[..., 0], (0, 0), 1.0) - cv2.GaussianBlur(lab[..., 0], (0, 0), 3.0))
    resp = cv2.GaussianBlur(resp.astype(np.float32), (0, 0), 1.6)                  # where the paper has a narrow line or a step in it (blurred, so a shadow + highlight pair counts as one line at its own centre)
    steps = np.arange(CREASE_LEG_MIN, CREASE_ZONE + 1e-6, 0.0025)
    out = []
    for corner in ("tl", "tr", "bl", "br"):
        cand = []
        for af in steps:
            for bf in steps:
                if CREASE_ANGLE[0] <= math.degrees(math.atan2(bf * h, af * w)) <= CREASE_ANGLE[1]:
                    cand.append((af, bf))
        if not cand:
            continue
        tt = np.linspace(0.0, 1.0, 64, dtype=np.float32)
        ends = [_crease_ends(w, h, corner, af * w, bf * h) for af, bf in cand]
        Xs = np.array([[e[0][0] + t * (e[1][0] - e[0][0]) for t in tt] for e in ends], np.float32)
        Ys = np.array([[e[0][1] + t * (e[1][1] - e[0][1]) for t in tt] for e in ends], np.float32)
        line = cv2.remap(resp, Xs, Ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        line = np.median(line, axis=1)                                      # the line signal along every candidate chord, in one go (the median: a few crossings of ink cannot make a chord look like a crease)
        best = None
        for j in np.argsort(-line)[:60]:                                    # the strongest candidates (a ridge of two lobes is weakest at its own centre, so its neighbours rank first) get the full set of tests
            af, bf = cand[int(j)]
            p1, p2 = ends[int(j)]
            X, Y, offs, cx, cy, _n = _chord_maps(p1, p2, CREASE_HALF)
            r = _crease_score(Ls, dcm, ink_l, X, Y, offs, cx, cy, box)
            if r is not None and (best is None or r[0] > best[0][0]):
                best = (r, af, bf)
        if best is None:
            continue
        r, af, bf = best
        p1, p2 = _crease_ends(w, h, corner, af * w, bf * h)
        out.append({"corner": corner, "p1": [round(p1[0] / w, 5), round(p1[1] / h, 5)], "p2": [round(p2[0] / w, 5), round(p2[1] / h, 5)],
                    "angle": round(math.degrees(math.atan2(bf * h, af * w)), 1), "kind": r[1], "ridge": r[2], "consist": r[3], "half": 3.0 / k,
                    "paper": [float(pl[0]), float(pl[1]), float(pl[2])]})
    return out


def repair_crease(img: np.ndarray, cr: dict) -> np.ndarray:
    """Blend a detected crease away: the pixels within a few pixels of the chord are given the paper tone interpolated across it from the paper on either side (smoothed along the line), plus
    the grain of the paper next to it (taken from a parallel strip, so the paper keeps its texture; never a flat fill). Only paper-like pixels are touched: ink and colour under the line stay. A folded flap (a step in tone across the fold) is also brought to the page's tone, by a smooth offset that keeps its own grain."""
    H, W = img.shape[:2]
    p1 = np.array([cr["p1"][0] * W, cr["p1"][1] * H], np.float32)
    p2 = np.array([cr["p2"][0] * W, cr["p2"][1] * H], np.float32)
    half = float(max(2.0, cr.get("half", 3.0)))
    reach = half + 3.0
    d = p2 - p1
    n = float(np.hypot(d[0], d[1]))
    if n < 8:
        return img
    ux, uy = d / n
    nx, ny = -uy, ux
    pad = int(reach + 4 + 3 * half)
    x0, x1 = int(max(0, min(p1[0], p2[0]) - pad)), int(min(W, max(p1[0], p2[0]) + pad + 1))
    y0, y1 = int(max(0, min(p1[1], p2[1]) - pad)), int(min(H, max(p1[1], p2[1]) + pad + 1))
    sub = np.ascontiguousarray(img[y0:y1, x0:x1], np.float32)
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dist = (xx - p1[0]) * nx + (yy - p1[1]) * ny                   # signed distance from the chord
    tpar = ((xx - p1[0]) * ux + (yy - p1[1]) * uy) / n              # position along it (0 .. 1)
    band = np.abs(dist) <= reach
    nt = max(16, int(n / 2))
    tt = np.linspace(0, 1, nt, dtype=np.float32)
    cx, cy = p1[0] + tt * d[0] - x0, p1[1] + tt * d[1] - y0

    def side(off):                                                   # the paper tone `off` pixels to one side of the line, all along it
        X = (cx + off * nx).astype(np.float32)[None, :]
        Y = (cy + off * ny).astype(np.float32)[None, :]
        return cv2.remap(cv2.GaussianBlur(sub, (0, 0), 1.2), X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0]

    offs = (half + 3.0, half + 5.0, half + 7.0)
    tl = np.mean([side(-o) for o in offs], axis=0)
    tr = np.mean([side(o) for o in offs], axis=0)
    ks = max(3, (nt // 10) | 1)
    tl = cv2.blur(tl.reshape(-1, 1, 3), (1, ks)).reshape(-1, 3)      # smoothed along the line: one stray speck on either side does not leave a mark
    tr = cv2.blur(tr.reshape(-1, 1, 3), (1, ks)).reshape(-1, 3)
    ti = np.clip(tpar * (nt - 1), 0, nt - 1)
    t0 = np.floor(ti).astype(int)
    t1 = np.minimum(t0 + 1, nt - 1)
    fr = (ti - t0)[..., None]
    TL = tl[t0] * (1 - fr) + tl[t1] * fr
    TR = tr[t0] * (1 - fr) + tr[t1] * fr
    s = np.clip((dist + half) / (2.0 * half), 0.0, 1.0)[..., None]
    base = TL * (1 - s) + TR * s
    hp = sub - cv2.GaussianBlur(sub, (0, 0), 2.5)                     # grain of the paper: from a strip beside the line (the side with less ink), shifted over it
    sh = 2.0 * reach + 6.0
    best = None
    for sg in (-1.0, 1.0):
        Xs, Ys = (xx - sg * sh * nx).astype(np.float32), (yy - sg * sh * ny).astype(np.float32)
        g = cv2.remap(hp, Xs, Ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        e = float(np.abs(g[band]).mean()) if band.any() else 0.0
        if best is None or e < best[0]:
            best = (e, g)
    grain = best[1]
    labs = cv2.cvtColor(sub, cv2.COLOR_RGB2LAB)
    pl = cr.get("paper")
    if pl is not None:
        dcp = np.hypot(labs[..., 1] - pl[1], labs[..., 2] - pl[2])
        paperlike = np.clip((CREASE_INK_DC - dcp) / 6.0, 0, 1) * np.clip((labs[..., 0] - (pl[0] - CREASE_INK_DL)) / 6.0, 0, 1)
    else:
        paperlike = np.ones(sub.shape[:2], np.float32)
    alpha = np.clip((reach + 1.0 - np.abs(dist)) / 3.0, 0.0, 1.0) * band
    alpha = (cv2.GaussianBlur(alpha.astype(np.float32), (0, 0), 0.7) * paperlike)[..., None]      # (the paper-like weight comes after the softening, so ink's own pixels get none of the repair)
    res = sub * (1 - alpha) + (base + grain) * alpha
    if cr.get("kind") == "flap" and cr.get("corner") in ("tl", "tr", "bl", "br"):
        # A folded flap: the corner beyond the fold shows the back of the paper, a little lighter or darker than the page. Besides the edge, that step is taken out: the flap's paper is moved to the
        # page's tone by a smooth offset measured all along the fold (so the flap keeps its own grain, and only paper-like pixels move: ink and colour on the flap stay as they are).
        cxc = 0.0 if cr["corner"] in ("tl", "bl") else W - 1.0
        cyc = 0.0 if cr["corner"] in ("tl", "tr") else H - 1.0
        sg = 1.0 if ((cxc - p1[0]) * nx + (cyc - p1[1]) * ny) > 0 else -1.0       # which side of the fold the corner (the flap) is on
        off_t = (tl - tr) if sg > 0 else (tr - tl)                                 # page tone - flap tone, along the fold
        OFF = off_t[t0] * (1 - fr) + off_t[t1] * fr
        wf = np.clip((sg * dist + half) / (2.0 * half), 0.0, 1.0) * ((tpar > -0.02) & (tpar < 1.02))
        wf = (cv2.GaussianBlur(wf.astype(np.float32), (0, 0), 0.7) * paperlike)[..., None]
        res = res + OFF * wf
    res = np.clip(res, 0, 1)
    out = np.array(img, copy=True)
    out[y0:y1, x0:x1] = res.astype(out.dtype)
    return out


def fix_corner_crease(img: np.ndarray, strength: float = 1.0):
    """The corner-crease pass: (image, info) - info is None when no crease was found (the image is then returned as it is), else {"creases": [...], "share"}; the found creases are also what
    `repair_crease` replays on the other versions of the page."""
    if strength <= 0:
        return img, None
    cs = detect_corner_creases(img)
    if not cs:
        return img, None
    out = img
    for cr in cs:
        out = repair_crease(out, cr)
    share = float((np.abs(out.astype(np.float32) - img.astype(np.float32)).max(-1) > 0.01).mean())
    return out, {"creases": cs, "share": round(share, 5)}


# ---- stain spot ----
STAIN_WORK = 1000
STAIN_MIN_AREA, STAIN_MAX_AREA = 0.00006, 0.0030   # share of the page: a small blotch (about 80 - 4000 px on a 1000 x 1400 view)
STAIN_MIN_SOLID = 0.70         # how filled its outline is (a hair, a smear along a line, a ragged ink mark are not)
STAIN_MAX_ASPECT = 3.2         # longest / shortest side of its bounding rectangle
STAIN_MIN_THICK = 3.0          # its thickest part (pixels at the work size): a strand of hair or an ink line is thinner
STAIN_RING = (7, 14)            # px (work size) from the blotch's edge: the ring that has to be flesh (it starts past the blotch's soft edge)
STAIN_RING_RAW = 0.60           # ... of which at least this share is flesh-coloured without the closing (a ring of thin ink lines closed into the area is not flesh)
STAIN_RING_SKIN = 0.88         # the ring around it must be this much flesh: it lies INSIDE a flesh area, not at its edge or at a feature
STAIN_DL, STAIN_DC = -6.0, -3.0   # darker AND greyer than the flesh around it (a shadow or a blush is darker or redder, not greyer)
STAIN_CLOSE = 9                # px (work size): the flesh area is closed over gaps up to this wide (halftone dots, grain, a thin outline); a blotch must be wider to be an island of its own
STAIN_INK_L = 28.0             # a pixel darker than this is ink and is never painted over, and a blotch with a black core is not a stain
STAIN_MAX_FRAC_INK = 0.06


def _skin_mask(L, C, hue):
    return (np.clip(np.minimum((hue + 5.0) / 30.0, (75.0 - hue) / 20.0), 0, 1) * np.clip((L - ENRICH_SKIN_AREA_L) / 8.0, 0, 1)
            * np.clip((FACE_SKIN_C - C) / 6.0, 0, 1) * np.clip((C - 10.0) / 6.0, 0, 1)) > 0.5


def detect_stain_spots(img: np.ndarray):
    """v0.36.44 (s03-style defect: 'the woman's chin has a stain'): a small compact blotch that lies wholly INSIDE a flesh area, is darker and greyer than the flesh around it, has no ink in it, is
    not a thin strand or a ragged mark, and is ringed by flesh on every side. Skin shading is not a blotch (it is smooth, no darker-and-greyer island), lips and blush are redder, hair and linework
    are thin or dark. Anything ambiguous is skipped. Returns [{"x", "y" (fractions), "r" (fraction of the page's longer side), "dL", "dC", "area"}]."""
    if img.ndim != 3 or min(img.shape[:2]) < 300:
        return []
    H0, W0 = img.shape[:2]
    k = min(1.0, STAIN_WORK / float(max(H0, W0)))
    f = np.ascontiguousarray(img, np.float32)
    sm = cv2.resize(f, (max(8, int(round(W0 * k))), max(8, int(round(H0 * k)))), interpolation=cv2.INTER_AREA) if k < 1.0 else f
    h, w = sm.shape[:2]
    lab = cv2.cvtColor(cv2.GaussianBlur(sm, (0, 0), 1.2), cv2.COLOR_RGB2Lab)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    C = np.hypot(a, b)
    hue = np.degrees(np.arctan2(b, a))
    skin = _skin_mask(L, C, hue).astype(np.uint8)
    skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    big = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (STAIN_CLOSE, STAIN_CLOSE)))
    # fill the holes of the flesh area: the islands inside it that are not flesh-coloured (candidates: a stain, an eye, a nostril, lips, an ink mark). The closing is small (STAIN_CLOSE): it
    # joins the halftone's dots and the grain of the flesh into one area, but a blotch wider than that stays a hole (a larger kernel swallowed every blotch narrower than itself).
    ff = big.copy()
    msk = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(ff, msk, (0, 0), 2)
    holes = ((ff != 2) & (big == 0)).astype(np.uint8)
    holes = holes & (skin == 0)
    n, lb, st, cen = cv2.connectedComponentsWithStats(holes, connectivity=8)
    out = []
    page = float(h * w)
    for i in range(1, n):
        ar = float(st[i, cv2.CC_STAT_AREA])
        if not (STAIN_MIN_AREA * page <= ar <= STAIN_MAX_AREA * page):
            continue
        m = (lb == i).astype(np.uint8)
        x, y, bw, bh = int(st[i, 0]), int(st[i, 1]), int(st[i, 2]), int(st[i, 3])
        if x < 6 or y < 6 or x + bw > w - 6 or y + bh > h - 6:
            continue
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        cnt = max(cnts, key=cv2.contourArea)
        hull = cv2.contourArea(cv2.convexHull(cnt))
        if hull <= 0 or cv2.contourArea(cnt) / hull < STAIN_MIN_SOLID:
            continue
        (_cx, _cy), (rw, rh), _ang = cv2.minAreaRect(cnt)
        if min(rw, rh) < 1 or max(rw, rh) / min(rw, rh) > STAIN_MAX_ASPECT:
            continue
        if float(cv2.distanceTransform(m, cv2.DIST_L2, 3).max()) < STAIN_MIN_THICK:
            continue
        # the ring lies beyond the blotch's own soft edge (a few pixels of mixed colour that belong to the stain, not to the flesh around it) and must be flesh on every side
        ring = (cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * STAIN_RING[1] + 1,) * 2)) > 0) & (cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * STAIN_RING[0] + 1,) * 2)) == 0)
        if int(ring.sum()) < 30 or float((big[ring] > 0).mean()) < STAIN_RING_SKIN or float((skin[ring] > 0).mean()) < STAIN_RING_RAW:
            continue       # (the ring counts as flesh where the flesh area is closed over its own halftone dots / grain, but at least STAIN_RING_RAW of it must be flesh-coloured as it is)
        core = m > 0
        rl, rc = float(np.median(L[ring & (skin > 0)])), float(np.median(C[ring & (skin > 0)]))
        dl, dc = float(np.median(L[core])) - rl, float(np.median(C[core])) - rc
        if dl > STAIN_DL or dc > STAIN_DC:
            continue
        raw = cv2.cvtColor(sm, cv2.COLOR_RGB2Lab)[..., 0]
        if float((raw[core] < STAIN_INK_L).mean()) > STAIN_MAX_FRAC_INK:
            continue
        out.append({"x": round((x + bw / 2.0) / w, 5), "y": round((y + bh / 2.0) / h, 5), "r": round(0.5 * math.hypot(bw, bh) / max(h, w), 5),
                    "dL": round(dl, 1), "dC": round(dc, 1), "area": round(ar / page, 6)})
    return out


def repair_stain(img: np.ndarray, sp: dict) -> np.ndarray:
    """Blend one blotch away: its pixels (and a little beyond, feathered) take the smooth flesh tone around it (a masked, wide blur of the flesh ring) plus the texture of the flesh next to it
    (copied from the neighbouring spot with the most flesh and no ink, so a halftone face keeps its dots). Ink inside the blotch (dark pixels) is never painted over."""
    H, W = img.shape[:2]
    R = max(6.0, sp["r"] * max(H, W) * 1.15)
    cx, cy = sp["x"] * W, sp["y"] * H
    pad = int(R * 4 + 8)
    x0, x1, y0, y1 = int(max(0, cx - pad)), int(min(W, cx + pad)), int(max(0, cy - pad)), int(min(H, cy + pad))
    sub = np.ascontiguousarray(img[y0:y1, x0:x1], np.float32)
    lab = cv2.cvtColor(sub, cv2.COLOR_RGB2Lab)
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dist = np.hypot(xx - cx, yy - cy)
    ink = lab[..., 0] < STAIN_INK_L
    C = np.hypot(lab[..., 1], lab[..., 2])
    hue = np.degrees(np.arctan2(lab[..., 2], lab[..., 1]))
    flesh = _skin_mask(lab[..., 0], C, hue) & ~ink & (dist > R * 1.15) & (dist < R * 3.2)
    if int(flesh.sum()) < 40:
        return img
    wv = flesh.astype(np.float32)
    sg = max(3.0, R * 1.2)
    tone = cv2.GaussianBlur(sub * wv[..., None], (0, 0), sg) / np.maximum(cv2.GaussianBlur(wv, (0, 0), sg), 1e-3)[..., None]
    hp = sub - cv2.GaussianBlur(sub, (0, 0), 2.0)
    best = None
    for ang in range(0, 360, 45):
        sx, sy = 2.6 * R * math.cos(math.radians(ang)), 2.6 * R * math.sin(math.radians(ang))
        Xs, Ys = (xx - x0 - sx).astype(np.float32), (yy - y0 - sy).astype(np.float32)
        g = cv2.remap(hp, Xs, Ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        fl = cv2.remap(flesh.astype(np.float32), Xs, Ys, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
        sc = float((fl * (dist < R * 1.3)).sum())
        if best is None or sc > best[0]:
            best = (sc, g)
    alpha = np.clip((R * 1.1 - dist) / (0.45 * R + 1.0), 0.0, 1.0) * (1.0 - ink.astype(np.float32))
    alpha = cv2.GaussianBlur(alpha.astype(np.float32), (0, 0), 0.8)[..., None]
    res = np.clip(sub * (1 - alpha) + (tone + best[1]) * alpha, 0, 1)
    out = np.array(img, copy=True)
    out[y0:y1, x0:x1] = res.astype(out.dtype)
    return out


def fix_stain_spots(img: np.ndarray, strength: float = 1.0):
    """The stain-spot pass: (image, info); info None when no blotch passed every test (the image is then returned as it is)."""
    if strength <= 0:
        return img, None
    sp = detect_stain_spots(img)
    if not sp:
        return img, None
    out = img
    for s_ in sp:
        out = repair_stain(out, s_)
    share = float((np.abs(out.astype(np.float32) - img.astype(np.float32)).max(-1) > 0.01).mean())
    return out, {"spots": sp, "share": round(share, 5)}


# ---- cool fringe ----
COOL_B_MAX = -1.5               # a pixel is 'cool' when its b* is at most this (a cast; a real blue is far lower)
COOL_C_MAX = 15.0               # ... and it is hardly coloured (a blue ink is stronger)
COOL_A_BAND = 7.0               # ... and its a* is within +-this (green is lower, purple / plum higher)
COOL_L = (48.0, 94.0)           # lightness range: below it the neutral-black step works, above it is white paper
COOL_ORIG_B = -1.0              # the ORIGINAL scan's colour there was not a blue ink (b* at least this: a yellowed scan has b* > 0)
COOL_ORIG_A = (-7.0, 9.0)       # ... nor green (a* below this) nor purple / plum / maroon (a* above this)
COOL_TAKE = 0.6                 # at most this share of the cast is taken out
COOL_TEXTURE = 5.0              # in a halftone or on a line's fringe the lightness varies this much (local std) - a flat tint far from any ink is a printed colour and stays
COOL_FLAT_C = 6.0               # ... except the faint cast on paper-like pixels, which has no colour of its own


def soften_cool_fringe(rgb: np.ndarray, ref: np.ndarray, strength: float = 1.0, paper_b: float = None):
    """v0.36.44 (s02-style defect: a blue tint lingers on grey print after the neutral-black step): the paper step divides the yellow out of EVERY pixel, which leaves a cool cast on the
    antialiased fringe of black lines, on the greys of halftone and on the paper. A pixel in the light to mid range that is only slightly cool (b* <= -1.5, chroma <= 15, a* within +-7), whose ORIGINAL
    colour was not a blue, green or purple ink, and that lies in a halftone / next to a dark line / on paper, gives back up to 60% of its cast (b* moves toward 0, a* a little; lightness is not
    touched). Real blue, green, purple and plum inks, warm and flesh colours (b* >= 0), and a flat printed tint far from any ink are left as they are. Returns (image, share of the page changed)."""
    if strength <= 0 or rgb.ndim != 3 or ref is None or ref.shape[:2] != rgb.shape[:2] or min(rgb.shape[:2]) < 96:
        return rgb, 0.0
    H, W = rgb.shape[:2]
    sc = max(H, W) / 1800.0
    f = np.ascontiguousarray(rgb, np.float32)
    lab = cv2.cvtColor(f, cv2.COLOR_RGB2LAB)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    cb = cv2.cvtColor(cv2.GaussianBlur(f, (0, 0), max(0.8, 1.0 * sc)), cv2.COLOR_RGB2LAB)
    C = np.hypot(cb[..., 1], cb[..., 2])
    r0 = cv2.cvtColor(cv2.GaussianBlur(np.ascontiguousarray(ref, np.float32), (0, 0), max(0.9, 1.0 * sc)), cv2.COLOR_RGB2LAB)
    cool = np.clip((COOL_B_MAX - cb[..., 2]) / 1.5, 0, 1) * np.clip((COOL_C_MAX - C) / 5.0, 0, 1) * np.clip((COOL_A_BAND - np.abs(cb[..., 1])) / 3.0, 0, 1)
    cool *= np.clip((L - COOL_L[0]) / 6.0, 0, 1) * np.clip((COOL_L[1] + 4.0 - L) / 4.0, 0, 1)
    ko = np.ones((max(3, 2 * int(round(2.5 * sc)) + 1),) * 2, np.uint8)       # (the ORIGINAL's bluest / greenest / purplest value within a pixel or two counts: a real ink beside the pixel keeps it as it is)
    cool *= np.clip((cv2.erode(r0[..., 2], ko) - (COOL_ORIG_B - 3.0)) / 3.0, 0, 1) * np.clip((cv2.erode(r0[..., 1], ko) - COOL_ORIG_A[0]) / 3.0, 0, 1) * np.clip((COOL_ORIG_A[1] - cv2.dilate(r0[..., 1], ko)) / 3.0, 0, 1)
    if float(cool.max()) < 0.05:
        return rgb, 0.0
    dark = (L < 38.0).astype(np.uint8)
    near = cv2.dilate(dark, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(round(4 * sc)) + 1,) * 2)) > 0
    lm = cv2.GaussianBlur(L, (0, 0), 2.0)
    lsd = np.sqrt(np.maximum(cv2.GaussianBlur(L * L, (0, 0), 2.0) - lm * lm, 0.0))
    texture = np.clip((lsd - COOL_TEXTURE + 2.0) / 3.0, 0, 1)
    # a flat printed tint (every pixel of a small window within 3 L of each other, hardly coloured but not paper): its border looks like 'texture' (a step), so the tint and a margin round it are not texture
    kf = max(5, 2 * int(round(3 * sc)) + 1)
    kk = np.ones((kf, kf), np.uint8)
    tint = (((cv2.dilate(L, kk) - cv2.erode(L, kk)) < 3.0) & (C > COOL_FLAT_C) & (L < 86.0)).astype(np.uint8)
    rr = max(4, int(round(4 * sc)) + 2)
    tint_zone = cv2.dilate(tint, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rr + 1, 2 * rr + 1))).astype(np.float32)
    paperlike = np.clip((L - 86.0) / 4.0, 0, 1) * np.clip((COOL_FLAT_C - C) / 2.0, 0, 1)
    ctx = np.maximum(np.maximum(near.astype(np.float32), texture * (1.0 - tint_zone)), paperlike)
    own = np.clip((COOL_C_MAX + 4.0 - np.hypot(a, b)) / 4.0, 0, 1) * np.clip(-b, 0, 1)         # the pixel's OWN colour (not its blurred neighbourhood): a real ink's pixel next to a cool one is never moved by the softening below
    w = cv2.GaussianBlur(cool * ctx * min(float(strength), 1.0) * COOL_TAKE, (0, 0), 1.0) * own * ctx          # (softened, then limited again to the pixels that are themselves a fringe / halftone / paper: the softening cannot spill onto a flat tint or an ink beside them)
    if float(w.max()) < 0.02:
        return rgb, 0.0
    out = cv2.cvtColor(np.stack([L, a * (1.0 - 0.5 * w), b * (1.0 - w)], -1).astype(np.float32), cv2.COLOR_LAB2RGB)
    out = np.clip(out, 0, 1).astype(rgb.dtype)
    changed = float((_cmax(np.abs(out.astype(np.float32) - f)) > 0.01).mean())
    return out, changed

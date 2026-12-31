"""Covers: strips, chips and bindings at the edge, the sides rebuilt, the ground colour, the frame."""
from __future__ import annotations

import math

import cv2
import numpy as np

from cleaning.basics import _cmax
from cleaning.paper import LUMA
from cleaning.edges import HOLD_ART, _edge_luma, _frame_line_depth, _line_beyond, _paint_strip, _paper_rows, _slant_line
from cleaning.typing import _letters_of

# ==== the code ====


GROUND_FINE, GROUND_BIG = 4.0, 28.0              # v0.36.39 even_cover_ground: sigma (at 1800 px) of the fine chroma smoothing / of the large-scale colour field of a pale printed ground
GROUND_DB_MAX, GROUND_DA_MAX = 14.0, 6.0         # most b* (yellow stain only) / a* (either way) the large-scale correction may move
GROUND_WARM_B0, GROUND_WARM_RAMP = 2.0, 4.0     # the ground is warm (and evened) from large-scale b* 2, fully from 6; bluer ground (a real blue sky) is not touched
GROUND_MIN_AREA = 0.01                           # a pale ground region counts when it covers at least this share of the page


def even_cover_ground(img: np.ndarray, whitened: bool = False):
    """v0.36.39 (the Air Force cover's 'base blue'): the large pale ground of a full-bleed cover (a halftone sky: pale, low in chroma, the biggest area on the page) is
    patchy in COLOUR (yellow wash, green blotches, ring-shaped yellow-green halos round the dots) while its lightness and dots are fine. Only CHROMA is evened, so no dot, edge
    or line is softened: (1) ground pixels get the local ground chroma (sigma GROUND_FINE) in place of their own, which removes the halos; (2) the large-scale colour of the
    ground (sigma GROUND_BIG) is brought to its cleanest part: yellow (+b*) above the 20th percentile is taken off (up to GROUND_DB_MAX; a stain is never bluer than clean ground)
    and a* is levelled to its median (up to GROUND_DA_MAX). Only regions that are pale, low in chroma, not reddish (flesh is a* 8 and up) and big are touched; lightness is not
    changed. Only WARM ground is evened (GROUND_WARM_*), so the pale blue sky of a blue cover is not touched.
    `whitened` (v0.37.64): the bare paper of this cover was just made white; that white is not part of the ground (it pulled a pale sky beside it to pink). Returns (image, share of the page corrected)."""
    if img.ndim != 3 or min(img.shape[:2]) < 200:
        return img, 0.0
    H, W = img.shape[:2]
    sc = max(H, W) / 1800.0
    gb = lambda x, sg: cv2.GaussianBlur(x, (0, 0), max(sg, 0.5))
    lab = cv2.cvtColor(np.ascontiguousarray(img, np.float32), cv2.COLOR_RGB2LAB)
    L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]
    C = np.hypot(A, B)
    Ls = gb(L, 3 * sc); As = gb(A, 3 * sc); Cs = np.hypot(As, gb(B, 3 * sc))
    r0 = np.clip((Ls - 58) / 8, 0, 1) * np.clip((40 - Cs) / 6, 0, 1) * np.clip((7 - As) / 4, 0, 1)
    if whitened:
        r0 = r0 * (cv2.dilate(((Ls > 90) & (Cs < 6)).astype(np.uint8), np.ones((9, 9), np.uint8)) == 0)
    m = (r0 > 0.5).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
    n, lbl, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] >= GROUND_MIN_AREA * H * W
    if not keep.any():
        return img, 0.0
    R = gb(keep[lbl].astype(np.float32), 2.0)
    g = np.clip((L - 52) / 8, 0, 1) * np.clip((34 - C) / 6, 0, 1) * R                          # strict: the pixels that are ground
    gl = np.clip((L - 52) / 8, 0, 1) * np.clip((52 - C) / 8, 0, 1) * np.clip((8 - A) / 4, 0, 1) * R   # loose: the field estimate (a yellow wash is chromatic)
    wsh = R * np.clip((L - 48) / 8, 0, 1)
    sel = gl > 0.9
    if float(sel.mean()) < 0.01:
        return img, 0.0
    s1, s2 = GROUND_FINE * sc, GROUND_BIG * sc
    den = gb(g, s1) + 1e-4
    Fa, Fb = gb(g * A, s1) / den, gb(g * B, s1) / den
    den2 = gb(gl, s2) + 1e-4
    Ga, Gb = gb(gl * A, s2) / den2, gb(gl * B, s2) / den2
    b_ref, a_ref = max(float(np.percentile(Gb[sel], 20)), GROUND_WARM_B0 + GROUND_WARM_RAMP), float(np.median(Ga[sel]))
    dB = np.clip(Gb - b_ref, 0, GROUND_DB_MAX)
    dA = np.clip(Ga - a_ref, -GROUND_DA_MAX, GROUND_DA_MAX)
    wy = np.clip((Gb - GROUND_WARM_B0) / GROUND_WARM_RAMP, 0, 1)           # only a WARM ground (yellow wash, yellow-green halos) is evened: a real blue sky is printed colour
    g = g * wy
    wsh = wsh * wy
    A1 = A * (1 - g) + Fa * g - wsh * dA
    B1 = B * (1 - g) + Fb * g - wsh * dB
    out = cv2.cvtColor(np.stack([L, A1, B1], -1).astype(np.float32), cv2.COLOR_LAB2RGB)
    return np.clip(out, 0, 1).astype(img.dtype), float((R > 0.5).mean())


GROUND_MIN_SHARE = 0.06       # a ground (the flat colour a cover is printed on) must cover at least this share of the page to be levelled (v0.36.35)
GROUND_MAX_LIFT = 9.0         # the most a stained patch is lightened (Lab L) towards the clean ground around it
GROUND_NEIGHBOURHOOD = 100.0  # the clean level of a patch is read from the ground within about this many pixels of it (at 1000 px page size)
GROUND_ENVELOPE_PASSES = 3    # how many times the clean level is re-averaged over only the patches that are not darker than it
GROUND_STRENGTH = 0.85        # share of the stain that is taken out (the rest stays: this is cleaning, not repainting)
GROUND_MIN_SPREAD = 3.5       # a ground whose patches differ by less than this (Lab L, 10th to 90th percentile) is clean: nothing is done


def level_cover_ground(out: np.ndarray, ref=None):
    """v0.36.35: a worn cover's big flat ground (the yellow behind the title lines) is blotched by stains, foxing and creases: patches that are darker,
    duller and browner than the clean print around them. The paper steps cannot see them (a full-bleed cover has no paper margin), and the
    enrichment only made them stronger ('the yellow makes it look muddy; staining between the title rows'). Here the ground is found as the
    page's biggest flat light colour; for every patch the clean level of its own neighbourhood is estimated (the upper envelope of the
    ground around it, by iterated averaging that ignores everything darker), and the patch is lightened and given back its colour toward that level
    (never darkened, never beyond GROUND_MAX_LIFT, never more than GROUND_STRENGTH of the difference). Only slowly varying patches change: the
    grain, halftone dots, lettering, lines and everything that is not that flat ground are left exactly as they are, and a smooth gradient is
    not flattened (it is the neighbourhood's own level). A clean ground, or a cover with no big flat ground, is returned unchanged.
    Returns (image, share of the page changed)."""
    if out.ndim != 3:
        return out, 0.0
    H, W = out.shape[:2]
    if min(H, W) < 160:
        return out, 0.0
    s = min(1.0, 1000.0 / max(H, W))
    sm = cv2.resize(np.ascontiguousarray(out, np.float32), (max(8, int(W * s)), max(8, int(H * s))), interpolation=cv2.INTER_AREA) if s < 1.0 else np.ascontiguousarray(out, np.float32)
    h, w = sm.shape[:2]
    lab = cv2.cvtColor(sm, cv2.COLOR_RGB2LAB)
    L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]
    C = np.hypot(A, B)
    hue = np.degrees(np.arctan2(B, A)) % 360.0
    cand = (L >= 58.0) & (C >= 38.0)
    if float(cand.mean()) < GROUND_MIN_SHARE:
        return out, 0.0
    hist = np.bincount(np.clip((hue[cand] // 10).astype(int), 0, 35), minlength=36).astype(np.float32)
    hist = hist + np.roll(hist, 1) * 0.5 + np.roll(hist, -1) * 0.5
    h0 = (int(np.argmax(hist)) * 10 + 5.0)
    dh = np.abs((hue - h0 + 180.0) % 360.0 - 180.0)
    fam = cand & (dh <= 24.0)
    sd = np.sqrt(np.maximum(cv2.GaussianBlur(L * L, (0, 0), 2.5) - cv2.GaussianBlur(L, (0, 0), 2.5) ** 2, 0))
    flat = fam & (sd <= 7.0)                                              # flat colour, not shaded or hatched art
    flat = cv2.morphologyEx(flat.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lbl, st, _ = cv2.connectedComponentsWithStats(flat, connectivity=4)
    keep = np.zeros(n, bool)
    for i in range(1, n):
        keep[i] = st[i][4] >= 0.012 * h * w                               # a patch of colour in the art is not the ground
    m0 = keep[lbl]
    if float(m0.mean()) < GROUND_MIN_SHARE:
        return out, 0.0
    m = cv2.erode(m0.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)            # stay off the edges of the lettering and lines
    if float(m.mean()) < 0.5 * GROUND_MIN_SHARE:
        return out, 0.0
    blur = lambda x, sg: cv2.GaussianBlur(x, (0, 0), sg)
    ml = np.maximum(blur(m, 4.0), 1e-3)
    ML, MA, MB = blur(L * m, 4.0) / ml, blur(A * m, 4.0) / ml, blur(B * m, 4.0) / ml                # the ground's own colour, patch by patch (not the grain)
    spread = float(np.percentile(ML[m > 0], 90) - np.percentile(ML[m > 0], 10))
    if spread < GROUND_MIN_SPREAD:
        return out, 0.0
    sg = GROUND_NEIGHBOURHOOD * max(h, w) / 1000.0                                                # the neighbourhood: a few % of the page (blotches up to ~100 px are lifted)
    cap = float(np.percentile(ML[m > 0], 92))                                                      # a few bright specks (a chip, a pale edge) are not the clean level
    wgt = m * (ML <= cap + 0.5).astype(np.float32)
    for _ in range(GROUND_ENVELOPE_PASSES):                                                        # upper envelope: average again over what is not darker than the average
        bl = np.maximum(blur(wgt, sg), 1e-3)
        env = blur(ML * wgt, sg) / bl
        nxt = m * ((ML >= env) & (ML <= cap + 0.5)).astype(np.float32)
        if float(nxt.sum()) < 0.02 * float(m.sum()):                                               # (too few left to average: stop at the last good level)
            break
        wgt = nxt
    bl = np.maximum(blur(wgt, sg), 1e-3)
    env_l, env_a, env_b = (blur(x * wgt, sg) / bl for x in (ML, MA, MB))
    lack = np.clip(env_l - ML - 0.5, 0.0, GROUND_MAX_LIFT / GROUND_STRENGTH) * GROUND_STRENGTH
    pull = np.clip(lack / 3.0, 0.0, 1.0)
    dA = np.clip(env_a - MA, -9.0, 9.0) * pull * GROUND_STRENGTH
    dB = np.clip(env_b - MB, -9.0, 9.0) * pull * GROUND_STRENGTH
    chroma_up = ((np.hypot(env_a, env_b) - np.hypot(MA, MB)) > 0).astype(np.float32)               # colour is only ever given back, never taken away
    dA, dB = dA * chroma_up, dB * chroma_up
    wf = blur(m, 1.5)
    up = lambda x: cv2.resize((x * wf).astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR) if (h, w) != (H, W) else (x * wf).astype(np.float32)
    dL_f, dA_f, dB_f = up(lack), up(dA), up(dB)
    share = float((dL_f > 0.5).mean())
    if share < 0.005:
        return out, 0.0
    lf = cv2.cvtColor(np.ascontiguousarray(out, np.float32), cv2.COLOR_RGB2LAB)

    def build(t):
        return cv2.cvtColor(np.stack([np.clip(lf[..., 0] + dL_f * t, 0, 100), lf[..., 1] + dA_f * t, lf[..., 2] + dB_f * t], -1).astype(np.float32), cv2.COLOR_LAB2RGB)

    full = build(1.0)
    ok = (full.min(-1) >= -0.002) & (full.max(-1) <= 1.002)
    if not ok.all():                                                                              # a strong yellow that cannot get lighter at its strength: as far as it fits
        lo_t, hi_t = np.zeros((H, W), np.float32), np.ones((H, W), np.float32)
        for _ in range(5):
            mid = (lo_t + hi_t) / 2
            g = build(mid)
            good = (g.min(-1) >= -0.002) & (g.max(-1) <= 1.002)
            lo_t, hi_t = np.where(good, mid, lo_t), np.where(good, hi_t, mid)
        t = np.where(ok, 1.0, lo_t)
        full = cv2.cvtColor(np.stack([np.clip(lf[..., 0] + dL_f * t, 0, 100), lf[..., 1] + dA_f * t, lf[..., 2] + dB_f * t], -1).astype(np.float32), cv2.COLOR_LAB2RGB)
    return np.clip(full, 0, 1).astype(out.dtype), share


COVER_LIGHT_SLACK = 3.0       # a colour (or grey) on a cover may end up at most this much darker (Lab L) than the scan had it (v0.36.35)
COVER_LIGHT_MIN_L = 42.0      # only above this lightness: black ink, dark lines and the deepest colour are meant to get deeper
COVER_LIGHT_MIN_C = 6.0       # ... and only colour or grey, not paper white


def keep_cover_light(out: np.ndarray, ref: np.ndarray):
    """v0.36.35: on a cover the newsstand colour and the colour enrichment each deepen light printed colour (a yellow ground, skin) a little, and
    together they made covers 'darker and muddy' (Secret Romances: yellow ground L 73.3 -> 68.8 in the 0.36.34 cleaned file; My Secret Marriage: 87.8 -> 83.7). A
    cover keeps its colour close to the original, so a light colour is not allowed to end up more than COVER_LIGHT_SLACK darker than the
    scan had it. Where it is, its lightness (only) is brought back up to that limit, as a smooth change that follows the average lightness of the
    area, so no texture, dot or line changes. Black ink, dark lines and deep colour are not touched, and nothing is ever made darker.
    Returns (image, share of the page raised)."""
    if ref is None or ref.shape != out.shape or out.ndim != 3:
        return out, 0.0
    H, W = out.shape[:2]
    if min(H, W) < 96:
        return out, 0.0
    f = np.ascontiguousarray(out, np.float32)
    lo = cv2.cvtColor(np.ascontiguousarray(ref, np.float32), cv2.COLOR_RGB2LAB)
    ln = cv2.cvtColor(f, cv2.COLOR_RGB2LAB)
    sg = max(2.5, 3.0 * max(H, W) / 1800.0)
    blur = lambda x: cv2.GaussianBlur(x, (0, 0), sg)
    w = np.clip((lo[..., 0] - 40.0) / 10.0, 0, 1) * np.clip((ln[..., 0] - 40.0) / 10.0, 0, 1)      # black ink and dark lines take no part in the averages
    ws = np.maximum(blur(w), 1e-3)
    mLo, mLn = blur(lo[..., 0] * w) / ws, blur(ln[..., 0] * w) / ws
    mCo = blur(np.hypot(lo[..., 1], lo[..., 2]) * w) / ws
    lack = np.clip(mLo - COVER_LIGHT_SLACK - mLn, 0.0, 14.0)
    area = np.clip((mLo - COVER_LIGHT_MIN_L) / 8.0, 0, 1) * np.clip((mCo - COVER_LIGHT_MIN_C) / 6.0, 0, 1) * np.clip((ws - 0.3) / 0.3, 0, 1)
    px = np.clip((ln[..., 0] - (COVER_LIGHT_MIN_L - 8.0)) / 12.0, 0, 1) * np.clip((np.hypot(ln[..., 1], ln[..., 2]) - 3.0) / 8.0, 0, 1)     # only coloured or grey pixels carry the raise: not black ink, not paper white
    dL = (lack * area * px).astype(np.float32)
    share = float((dL > 0.5).mean())
    if share < 0.001:
        return out, 0.0

    def build(t):
        return cv2.cvtColor(np.stack([np.clip(ln[..., 0] + dL * t, 0, 100), ln[..., 1], ln[..., 2]], -1).astype(np.float32), cv2.COLOR_Lab2RGB)

    full = build(1.0)
    ok = (full.min(-1) >= -0.002) & (full.max(-1) <= 1.002)
    if not ok.all():                                       # a very strong colour cannot be made lighter at the same hue and strength: raise it as far as it fits
        lo_t, hi_t = np.zeros((H, W), np.float32), np.ones((H, W), np.float32)
        for _ in range(5):
            mid = (lo_t + hi_t) / 2
            g = build(mid)
            good = (g.min(-1) >= -0.002) & (g.max(-1) <= 1.002)
            lo_t, hi_t = np.where(good, mid, lo_t), np.where(good, hi_t, mid)
        t = np.where(ok, 1.0, lo_t)[..., None]
        full = cv2.cvtColor(np.stack([np.clip(ln[..., 0] + dL * t[..., 0], 0, 100), ln[..., 1], ln[..., 2]], -1).astype(np.float32), cv2.COLOR_Lab2RGB)
    return np.clip(full, 0, 1).astype(out.dtype), share


HOLD_CAP = "max trim cap"
HOLD_BORDER = "border/contrast guardrail"
HOLD_LINE = "no demarcation line guardrail"
STRIP_EDGE_MIN = 0.50            # v0.36.41: back to 0.50 (0.36.40 had 0.42, which cut a pale strip with no clear line to go by); v0.36.39: a margin that is only 'pale strip' (no line, no dark edge) is cut only if the picture starts along ONE straight line: at least this share of
                                 # positions along the side meet the first printed / inked pixel within a few px of the cut (a printed border, a masthead band, the page edge itself)


REBUILD_REF_MAX_DROP = 32.0   # v0.36.47: the 'paper' behind a side's rim must be no more than this much darker (Lab L) than the lightest side's paper. Real pages: every side within 25 (the lowest,
                              # a splash page's bottom, is 25 below its right margin). Deadpool 124: the tan wall and brown floor along the right and bottom (L 52 / 48) against the tan margin at the left (L 90):
                              # 38 and 42 below. That art was painted over as a 'damaged rim', clipping 'ME.' and 'THE END'


REBUILD_FRAME_SHARE = 0.30      # v0.37.24: a cut that would reach a printed frame line (a dark line after clean paper) along this share of the side: the side is left alone


ART_CROSS_MIN, ART_CROSS_SHARE = 3, 0.30     # v0.37.48: at least this many drawn marks, along this share of a side, run from its edge strip into the page: art printed to the edge


def art_crosses(Lv: np.ndarray, cut: int):
    """v0.37.48: (number, share of the side's 24 stretches) of drawn marks that run unbroken from inside the strip of `cut` pixels to well past it. A torn,
    shaded or stained strip ends where the paper begins; a drawing goes on. `Lv` is the page in Lab with this side on top."""
    d = max(10, cut // 2)
    if cut < 3 or Lv.shape[0] < cut + d + 4:
        return 0, 0.0
    b = Lv[:cut + d]
    g = cv2.GaussianBlur(b, (0, 0), 12)
    m = ((b[..., 0] - g[..., 0] < -4) | (np.hypot(b[..., 1] - g[..., 1], b[..., 2] - g[..., 2]) > 5)).astype(np.uint8)[max(0, cut - d):]
    n, l, st, _c = cv2.connectedComponentsWithStats(m, connectivity=8)
    h, w = l.shape
    k, hit = 0, np.zeros(24, bool)
    for i in range(1, n):
        x, y, ww, hh, _a = st[i]
        if y == 0 and hh >= h:
            k += 1
            xs = np.nonzero((l[:, x:x + ww] == i).any(axis=0))[0] + x
            hit[np.unique(xs * 24 // w)] = True
    return k, float(hit.mean())


def lettering_at_sides(lab: np.ndarray, depth: int) -> dict:
    """v0.37.48: {side: pixels from that edge to the nearest printed lettering}, for the sides whose outer `depth` pixels hold any. Lettering = dark, even strokes standing on a line."""
    H, W = lab.shape[:2]
    near = ((lab[..., 0] < 45) & (np.hypot(lab[..., 1], lab[..., 2]) < 25)).astype(np.uint8)
    _l, st, ids, _rows = _letters_of(near, max(7, int(0.004 * H)), max(12, int(0.05 * H)))
    out = {}
    for i in ids:
        x, y, w, h = (int(v) for v in st[i][:4])
        for side, a in (("left", x), ("top", y), ("right", W - x - w), ("bottom", H - y - h)):
            if a < depth:
                out[side] = min(a, out.get(side, depth))
    return out


def rebuild_sides(rgb: np.ndarray, fracs=(0.07, 0.05, 0.035, 0.025), max_px: int = 110, dL_tol: float = 6.0,
                  dab_tol: float = 8.0, win: int = 31, dens_min: float = 0.4, cuts_in=None, angle=None, lines_out=None, lines_in=None, kept_out=None):
    """Rebuild a damaged outer rim of the page as plain paper. Torn, shaded or hinge / staple strips, a dark edge line or
    a sliver of scanner bed along a side are not part of the printed page, and left in they turn into black or rust
    lines when the paper is whitened. For each side the strip along the page edge that differs from the blank paper just
    inside it is measured (in Lab, over windows of `win` pixels, so stains and specks do not count); when it runs along
    at least 10% of the side, ONE straight cut is made at its 95th-percentile depth and the strip is replaced by the
    paper colour found right behind the cut (smoothed along the side, 3 px feather). Never touched: anything deeper than
    the strip, a side whose margin is not blank paper (art or lettering close to the edge), and strongly coloured print.
    `cuts_in` ({side: pixels}, from an earlier call on the finished page) skips the measuring and cuts the same strips,
    so the pictures kept beside the page (before enrichment, before deep black) get the same edge.
    v0.36.43: `angle` (degrees the page was straightened by) lets a SLANTED edge line be found and cut along its own track (`_slant_line`); the cut it made, one depth per position
    along the side, is put in `lines_out` ({side: array}) and handed back as `lines_in` for the pictures kept beside the page.
    v0.37.48: a side where the drawing goes on past the strip is left alone (its name goes in the list `kept_out`), and a cut stops short of printed lettering.
    Returns (image, share of the page replaced, {side: cut pixels}); the pixels of a side with a slanted line are the deepest cut made on it."""
    f = np.ascontiguousarray(rgb, dtype=np.float32)
    H, W = f.shape[:2]
    if min(H, W) < 200:
        return rgb, 0.0, {}
    lab = cv2.cvtColor(cv2.GaussianBlur(f, (0, 0), 1.0), cv2.COLOR_RGB2Lab)
    out = f.copy()
    cuts = {}
    views = {"left": lambda a: a.transpose(1, 0, 2), "right": lambda a: a.transpose(1, 0, 2)[::-1],
             "top": lambda a: a, "bottom": lambda a: a[::-1]}

    def paper_ref(Lv, d, r):
        zone = Lv[d:d + r]
        zmed = np.median(zone, axis=0)
        ok = (zone[..., 0].std(axis=0) < 4.0) & (np.hypot(zmed[:, 1], zmed[:, 2]) < 42.0) & (zmed[:, 0] > 35.0)
        return zmed, ok

    def along(vals, ok, sigma):                           # fill the gaps along the side, then smooth
        idx = np.nonzero(ok)[0]
        n = len(ok)
        v = np.stack([np.interp(np.arange(n), idx, vals[idx, c]) for c in range(3)], 1).astype(np.float32)
        return cv2.GaussianBlur(v.reshape(-1, 1, 3), (1, 0), 0, sigmaY=sigma).reshape(-1, 3)

    slants = {}                                           # v0.36.43: {side: (cut per position, first, last)} for a slanted edge line
    ref_L = {}                                            # v0.36.47: {side: lightness of the paper reference behind it}
    tasks = []                                            # (side, Lv, Ov, cut): painted after every side is measured (a printed frame is told from a damaged edge by the opposite side)
    lines = {}
    for side, view in views.items():
        Lv, Ov = view(lab), view(out)
        depth_len, n = Lv.shape[:2]
        if cuts_in is not None:
            cut = int(cuts_in.get(side, 0))
            arr = (lines_in or {}).get(side)
            if arr is not None and len(arr) == n:                    # the slanted cut of the page itself
                if depth_len < int(np.max(arr)) + 12 or int(np.max(arr)) < 3:
                    continue
                if _paint_strip(Lv, Ov, arr, along):
                    cuts[side] = int(np.max(arr))
                continue
            if cut < 3 or depth_len < cut + 12:
                continue
            if _paint_strip(Lv, Ov, cut, along):
                cuts[side] = cut
            continue
        if angle is not None and abs(angle) >= 0.3:       # v0.36.43: a slanted line at the page edge (found whether or not the strip next to it is damaged)
            try:
                sl = _slant_line(Lv, int(min(max_px, max(8, round(fracs[0] * min(H, W))))), min(H, W), math.tan(math.radians(angle)))
            except Exception:
                sl = None
            if sl is not None:
                slants[side] = sl
        D = None
        for fr in fracs:                                  # the margin may be narrow on one side: try shallower bands
            d_try = int(min(max_px, max(8, round(fr * min(H, W)))))
            r_try = max(12, d_try // 3)
            if depth_len < d_try + r_try + 8:
                continue
            zmed, ok = paper_ref(Lv, d_try, r_try)
            if ok.mean() >= 0.6:
                D, R = d_try, r_try
                break
        if D is None:
            continue
        ref_L[side] = float(np.median(zmed[ok, 0]))
        P = along(zmed, ok, 18)
        band = Lv[:D]
        dL = band[..., 0] - P[None, :, 0]
        dab = np.hypot(band[..., 1] - P[None, :, 1], band[..., 2] - P[None, :, 2])
        dev = ((np.abs(dL) > dL_tol) | (dab > dab_tol)).astype(np.float32)
        dens = cv2.blur(dev, (win, 1))                    # share of deviating pixels around each position, per depth
        art = cv2.blur((np.hypot(band[..., 1], band[..., 2]) > 55).astype(np.float32), (win, 1))
        low = dens < dens_min
        # v0.36.39: a rotation wedge is now filled with paper (not the old tan / grey), so the damaged strip of a straightened page may START a little in from the edge:
        # the leading paper rows (up to 3% of the short side) are skipped for a column when the strip begins right after them.
        lead_max = min(max(4, int(0.03 * min(H, W))), D - 8)
        hi = dens[:lead_max] >= 0.5
        lead = np.where(hi.any(axis=0), hi.argmax(axis=0), 0)
        low = low & (np.arange(D)[:, None] >= lead[None, :])
        run = low[:-3] & low[1:-2] & low[2:-1] & low[3:]  # first depth where the strip has clearly ended (4 px in a row)
        k = np.argmax(run, axis=0)
        valid = run.any(axis=0) & (k < D - 3) & (hi.any(axis=0) | (dens[0] >= 0.5))
        k = np.where(valid, k, 0)
        cum = np.maximum.accumulate(art, axis=0)          # strongly coloured print inside the strip: that is art
        valid &= cum[np.minimum(k, D - 1), np.arange(n)] <= 0.15
        pos = k[valid]
        if pos.size < 0.10 * n:                           # hardly any of the side is damaged: leave it
            continue
        cut = int(np.ceil(np.percentile(pos, 95))) + 3
        if cut >= D - 2 or cut < 3:
            continue
        cut_hi = int(np.ceil(np.percentile(pos, 99.5))) + 3      # a staple / hinge remnant a little deeper than the strip is part of it:
        if cut < cut_hi <= cut + max(20, int(0.4 * cut)) and cut_hi < D - 2:   # reach it too (only a little further, and only if paper follows)
            z2h = Lv[cut_hi:cut_hi + 10]
            z2hm = np.median(z2h, axis=0)
            uni_h = (z2h[..., 0].std(axis=0) < 5.0) & (np.hypot(z2hm[:, 1], z2hm[:, 2]) < 42.0)
            if uni_h.mean() >= 0.6 and _paper_rows(z2hm, uni_h).mean() >= 0.35:
                cut = cut_hi
        fl = _frame_line_depth(Lv, cut + 4)                 # v0.37.24 (sample 16: a cream margin measured against the pale sky inside the frame was all 'damaged'):
        if (fl < cut + 4).mean() >= REBUILD_FRAME_SHARE:   # a cut that reaches a printed frame line after clean paper was measured against the art, not the
            continue                                       # paper: the side is left as it is (its paper reference lay inside the frame)
        ln = _line_beyond(Lv, cut, D, min(H, W))
        if ln:
            lines[side] = ln
        tasks.append((side, Lv, Ov, cut))
    opp = {"left": "right", "right": "left", "top": "bottom", "bottom": "top"}
    tried = set()
    words = {}
    if tasks:
        try:
            words = lettering_at_sides(lab, max(t[3] for t in tasks) + 2 * max_px)
        except Exception:
            words = {}
    dark_ground = {sd for sd, v in ref_L.items() if v < max(ref_L.values()) - REBUILD_REF_MAX_DROP}     # not paper: a printed wall / floor (v0.36.47)
    tried |= dark_ground
    todo, art_ = [], set()
    for side, Lv, Ov, cut in tasks:
        if side in dark_ground:
            continue
        if side in lines and opp[side] not in lines:      # a line on both opposite sides is a printed frame: kept
            cut = max(cut, lines[side])
        k_, share_ = art_crosses(Lv, int(cut))
        if k_ >= ART_CROSS_MIN and share_ >= ART_CROSS_SHARE:       # v0.37.48: not damage: the picture is printed to the edge here
            art_.add(side)
            continue
        todo.append((side, Lv, Ov, cut))
    if len(art_) >= 2:                                    # v0.37.48: ... on two sides or more: it is printed to the edge all round, so no side is taken for damage
        todo = []
        art_all = set(opp)
    else:
        art_all = art_
    tried |= art_all
    if kept_out is not None:
        kept_out.extend(sorted(art_))
    for side, Lv, Ov, cut in todo:
        cutv = cut
        if side in slants:                                # v0.36.43: ... and the slanted line of the page edge, cut where it is
            cutv = np.maximum(int(cut), slants[side][0])
        tried.add(side)
        room = words.get(side)
        if room is not None and room - 4 < int(np.max(cutv)):       # v0.37.48: never over printed words: the cut ends just before them
            cutv = np.minimum(cutv, room - 4)
            if np.ndim(cutv) == 0:
                cutv = int(cutv)
            if int(np.min(cutv)) < 3:
                continue
        if not _paint_strip(Lv, Ov, cutv, along):
            continue
        cuts[side] = int(np.max(cutv))
        if side in slants and lines_out is not None:
            lines_out[side] = np.asarray(cutv, np.int32)
    for side, (sc, _a0, _a1) in slants.items():           # (a slanted line on a side that had no damaged strip of its own)
        if side in tried:
            continue
        Lv, Ov = views[side](lab), views[side](out)
        if _paint_strip(Lv, Ov, sc, along):
            cuts[side] = int(np.max(sc))
            if lines_out is not None:
                lines_out[side] = np.asarray(sc, np.int32)
    if not cuts:
        return rgb, 0.0, {}
    share = float((_cmax(np.abs(out - f)) > 0.01).mean())
    return np.clip(out, 0, 1).astype(rgb.dtype), share, cuts


def trim_cover_edges(rgb: np.ndarray, max_frac: float = 0.08, outer_frac: float = 0.012, paper_chroma: float = 14.0):
    """Per-edge trim of a cover's scan margin. A cover is printed to the edge, so along each side, going inwards, whatever
    comes before the artwork is not part of it: plain pale paper, a thin or worn line, or dark edging right at the page
    edge. Each side is decided on its own, by the same rules (all on the page before the colour steps):
      * artwork starts at the first row with coloured print (inked in >= 6% of the row, or in a few places for 3 rows in a
        row - the tips of a masthead's letters) or with thick dark ink; the cut stops 2 px before it, so nothing printed
        is ever cut;
      * a thin dark line (<= 0.25% of the page, up to 2 px more for a ragged one) within the outer 1.2% of the page is
        margin when blank paper lies behind it, or when it is worn / ragged right at the page edge; a crisp line hugging
        the artwork is a printed border and is kept; dark edging (neutral black, <= 1.2% of the page) counts as margin
        when blank paper lies behind it; thick dark ink is art;
      * the margin must be bright paper (a tinted / low-contrast strip may be art) and no more than `max_frac` of the page
        is cut from a side.
    Returns (left, top, right, bottom) pixels to cut and {side: {"cut": px, "parts": [...], "held": guardrail or None}};
    a side that had something to trim but was held back (or was cut only up to a limit) is named with its guardrail:
    'art/masthead guardrail', 'border/contrast guardrail' or 'max trim cap'."""
    H, W = rgb.shape[:2]
    f = np.ascontiguousarray(rgb, dtype=np.float32)
    Y = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
    lab = cv2.cvtColor(f, cv2.COLOR_RGB2Lab)
    C = np.hypot(lab[..., 1], lab[..., 2])
    col = (C > 30) & (Y >= 0.45) & (Y < 0.97)         # coloured print
    dk = (Y < 0.62) & (C <= 40)                       # dark ink / line (neutral or brownish)
    bright = (Y > 0.80) & (C < paper_chroma)          # plain white-ish paper, not cream or tinted art (`paper_chroma` is 14; a cover whose paper colour
                                                      # could not be measured is judged with more tolerance for aged, tan paper - v0.36.35)
    black = (Y < 0.30) & (C < 22)                     # scanner black
    m = min(H, W)
    lim = int(max_frac * m)
    outer = max(6, int(outer_frac * m))
    line_max = max(3, int(round(0.0025 * m)))
    gap_min = max(4, line_max + 1)
    edge_zone = max(4, int(0.004 * m))                # 'right at the page edge'
    cuts, info = {}, {}
    views = {"left": [a.T for a in (col, dk, bright, black, C)], "right": [a[:, ::-1].T for a in (col, dk, bright, black, C)],
             "top": [col, dk, bright, black, C], "bottom": [a[::-1] for a in (col, dk, bright, black, C)]}
    for side, (K, D, B, Bk, Cc) in views.items():
        R = min(K.shape[0], lim + gap_min + 6)
        if R < 8:
            continue
        ksh = K[:R].mean(1)
        ksol = np.zeros(R, np.float32)
        ksol[:R - 2] = (K[:R - 2] & K[1:R - 1] & K[2:R]).mean(1)
        col_row = (ksh >= 0.06) | (ksol >= 0.015)
        dsh = D[:R].mean(1)
        dk_row = dsh >= 0.04
        s_col = int(np.argmax(col_row)) if col_row.any() else R
        end, parts, why = min(s_col, lim), [], None
        r = 0
        while r < end:                                              # dark runs before the artwork
            if not dk_row[r]:
                r += 1
                continue
            L = 1
            while r + L < R and dk_row[r + L]:
                L += 1
            nxt = min(r + L + 0, R)
            while nxt < R and not (col_row[nxt] or dk_row[nxt]):
                nxt += 1
            G = nxt - (r + L)                                        # blank rows behind this run
            gap_ok = G >= gap_min and float(B[r + L:r + L + min(G, gap_min + 4)].mean()) > 0.5
            sh = D[r:r + L]
            has = sh.any(0)
            thick = sh.sum(0)[has]
            crisp = float(has.mean()) >= 0.9 and (not thick.size or float(thick.std() / max(thick.mean(), 1e-6)) <= 0.45)
            chroma_run = float(Cc[r:r + L][sh].mean()) if sh.any() else 0.0
            thin = L <= line_max + 2 and chroma_run < 35.0
            edge_dark = L <= outer and float(Bk[r:r + L].mean()) >= 0.6
            if r < outer and thin and (gap_ok or (not crisp and r <= edge_zone)):
                parts.append("outer line")
            elif r < outer and edge_dark and gap_ok:
                parts.append("dark edge")
            else:
                end = r                                              # artwork, or a printed border hugging it
                if r < outer and (thin or r >= 3):                   # something at the page edge held the cut (not just art further in,
                    why = HOLD_BORDER if thin else HOLD_ART          # and not dark print with nothing outside it to trim)
                elif thin and r < lim:                               # a thin line deeper in than the outer zone: may be a printed keyline
                    why = HOLD_BORDER
                break
            r += L
        stopped = end < min(s_col, lim) or s_col < lim
        cut = end - 2
        entry = {"cut": 0, "parts": [], "held": None}
        if cut >= 2:
            pale = ~(D[:cut].any(1) | K[:cut].any(1))
            if pale.any() and float(B[:cut][pale].mean()) <= 0.6:
                cut, why = 0, HOLD_BORDER                           # not clean paper: tinted / low-contrast, may be art
        if cut >= 2 and not parts and float((B[:cut].mean(1) >= 0.5).mean()) < 0.6:
            cut, why = 0, HOLD_BORDER                               # only a 'pale strip' is being cut, so it must really BE bright paper along its whole width: the
                                                                    # dark blue margin of a blue cover (with a logo in the corner) is printed colour, not scan margin (v0.36.30)
        if cut >= 2 and not parts:                                  # v0.36.39: 'The top of the page should not have cropped. You should look for a line or demarcation in order to crop.'
            _A = (K[:R] | D[:R])                                    # (a pale sky above a title is picture, not margin: there the picture does not start along one line)
            _first = np.where(_A.any(0), _A.argmax(0), R)
            _near = float(((_first >= cut - 3) & (_first <= cut + max(6, int(0.004 * m)))).mean())
            if _near < STRIP_EDGE_MIN:
                cut, why = 0, HOLD_LINE
        if cut >= 2:
            kinds = list(dict.fromkeys(parts))
            pale_n = int((~(D[:cut].any(1))).sum())
            if pale_n > 0.3 * cut or not kinds:
                kinds.append("pale strip")
            if not stopped and s_col >= lim:
                why = HOLD_CAP                                       # pale all the way to the per-side limit
            cuts[side] = cut
            entry.update(cut=cut, parts=kinds, held=why)
            info[side] = entry
        else:
            if not why:                                              # margin at most positions, but art touches the edge at some (a taper / skew)
                depth = np.where(K[:lim].any(0), K[:lim].argmax(0), lim)
                if lim >= 4 and float(np.median(depth)) >= 4:
                    why = HOLD_ART
            if why:
                entry["held"] = why
                info[side] = entry
    l, t, r_, b = cuts.get("left", 0), cuts.get("top", 0), cuts.get("right", 0), cuts.get("bottom", 0)
    if W - l - r_ < 0.6 * W or H - t - b < 0.6 * H:
        return (0, 0, 0, 0), {k: dict(v, cut=0, parts=[], held=v["held"] or HOLD_ART) for k, v in info.items()}
    return (l, t, r_, b), info


STRIP_MAX = 0.03         # v0.36.80: a cover's scan strip is at most this share of the side's length deep ...
STRIP_DE = 15.0          # ... the cover starts where the colour is this far (Lab) from the strip's colour for 3 px in a row ...
STRIP_ROWS = 0.90        # ... on at least this share of the side ...
STRIP_TAPER = 0.012      # ... along a nearly straight line (10th to 90th percentile of where it starts within this share of the page's width: a cover scanned a little crooked) ...
STRIP_EVEN = 6.0         # ... and the strip is one even colour (median distance from its colour at most this) ...
STRIP_SAME_DE, STRIP_INSIDE = 8.0, 0.03   # ... that is not the cover's own: at most 3% of the inside of the page is within 8 (Lab) of it


def W_ok(img, cuts) -> bool:
    """v0.36.80: cuts (left, top, right, bottom) leave at least 60% of the page each way (the cover trim's own limit)."""
    H, W = img.shape[:2]
    l, t, r, b = cuts
    return W - l - r >= 0.6 * W and H - t - b >= 0.6 * H


def cover_strip_cut(rgb: np.ndarray) -> dict:
    """v0.36.80 ('I would expect the white border trim to have been cropped off', US Fighting Air Force 11 cover). On a cover scanned with the edge of the
    sheet showing, trim_cover_edges cut nothing: the left strip was tan aged paper (chroma 29, read as printed colour, so 'artwork' started at the very edge)
    and the right strip was the scanner's white lid beside a cover scanned a little crooked (the art reached the edge on a few rows, so the art guardrail held
    the side). Both strips are paper-coloured (tan / cream newsprint, or a white / black lid; not print), ONE even colour along the whole side (STRIP_EVEN),
    and the cover starts along a nearly straight line (STRIP_TAPER) within STRIP_MAX of the edge on STRIP_ROWS of the side. Such a strip is cut up to where
    the cover starts on nine rows in ten (+1 px): at a crooked edge a few pixels of the cover's very edge go with it. Returns {side: px} for the sides
    that have one (left, top, right, bottom); pale print (a light sky, a cream band) is not paper-coloured, or not one even colour, or does not end
    along a straight line. A paper-coloured ground printed to the edge (a cream sky) is found inside the cover too (STRIP_INSIDE) and is not cut."""
    f = np.ascontiguousarray(rgb, np.float32)
    if f.ndim != 3 or min(f.shape[:2]) < 200:
        return {}
    lab = cv2.cvtColor(f, cv2.COLOR_RGB2LAB)
    H, W = f.shape[:2]
    m = min(H, W)
    out = {}
    for side in ("left", "right", "top", "bottom"):
        if side in ("left", "right"):
            A = lab[int(0.04 * H):int(0.96 * H)]
            A = A if side == "left" else A[:, ::-1]
            n_ = W
        else:
            A = lab[:, int(0.04 * W):int(0.96 * W)].transpose(1, 0, 2)
            A = A if side == "top" else A[:, ::-1]
            n_ = H
        Z = int(STRIP_MAX * n_)
        if Z < 6:
            continue
        ref = np.median(A[:, :3].reshape(-1, 3), axis=0)
        C = float(np.hypot(ref[1], ref[2]))
        hue = float(np.degrees(np.arctan2(ref[2], ref[1])) % 360.0)
        lid = C < 12.0 and (ref[0] > 85.0 or ref[0] < 25.0)                  # a white or black scanner lid / white paper
        aged = ref[0] > 55.0 and 12.0 <= C < 36.0 and 40.0 <= hue <= 110.0     # tan / cream newsprint
        if not (lid or aged):
            continue
        d = np.linalg.norm(A[:, :Z + 8] - ref, axis=-1)
        off = d > STRIP_DE
        run = off[:, :-2] & off[:, 1:-1] & off[:, 2:]
        first = np.where(run.any(1), run.argmax(1), Z + 8)
        if float((first <= Z).mean()) < STRIP_ROWS:
            continue
        p10, p90 = np.percentile(first, [10, 90])
        if p10 < 2 or p90 > Z or p90 - p10 > max(3.0, STRIP_TAPER * m):
            continue
        rows = np.arange(0, d.shape[0], 5)
        even = np.array([float(d[r, :max(1, min(first[r], Z))].mean()) for r in rows])
        if float(np.median(even)) > STRIP_EVEN:
            continue
        inner = lab[int(0.08 * H):int(0.92 * H):3, int(0.08 * W):int(0.92 * W):3]     # the strip's colour must not be the cover's own ground: a cream
        if float((np.linalg.norm(inner - ref, axis=-1) < STRIP_SAME_DE).mean()) > STRIP_INSIDE:     # sky printed to the edge goes on inside (US Fighting Air Force 17)
            continue
        out[side] = int(p90) + 1
    return out


HOLD_GROUND = "grey ground guardrail"
GROUND_PAPER_L, GROUND_MAX_CHROMA = 80.0, 8.0     # a margin that is neutral grey (chroma <= 8) and darker than L 80 in the ORIGINAL is a ground, not paper


def keep_grey_ground(cuts, info, orig):
    """A cover's pale-strip trim is judged on the paper-corrected page, where a flat mid-grey ground (a graphic's background, not a
    scan) has been whitened and looks like blank paper. The strip that would be cut is therefore looked at again in the ORIGINAL: if it
    is neutral grey and not bright (aged paper is white, cream or tan - warm - never dead-neutral mid-grey), the cut is dropped.
    `cuts` is (left, top, right, bottom); returns (cuts, info) with those sides set to 0 and marked HOLD_GROUND."""
    l, t, r, b = [int(v) for v in cuts]
    if not (l or t or r or b) or orig is None:
        return cuts, info
    H, W = orig.shape[:2]
    lab = cv2.cvtColor(np.ascontiguousarray(orig, dtype=np.float32), cv2.COLOR_RGB2Lab)
    strips = {"left": lab[:, :l] if l else None, "top": lab[:t] if t else None,
              "right": lab[:, W - r:] if r else None, "bottom": lab[H - b:] if b else None}
    new = {"left": l, "top": t, "right": r, "bottom": b}
    info = {k: dict(v) for k, v in info.items()}
    for side, strip in strips.items():
        if strip is None or strip.size == 0:
            continue
        px = strip.reshape(-1, 3)
        L0 = float(np.median(px[:, 0]))
        C0 = float(np.hypot(np.median(px[:, 1]), np.median(px[:, 2])))
        if L0 < GROUND_PAPER_L and C0 <= GROUND_MAX_CHROMA:
            new[side] = 0
            e = info.get(side) or {"cut": 0, "parts": [], "held": None}
            info[side] = dict(e, cut=0, parts=[], held=HOLD_GROUND)
    return (new["left"], new["top"], new["right"], new["bottom"]), info


def cover_binding_cut(rgb: np.ndarray, max_frac: float = 0.06):
    """A cover scanned with its spine edge shows a strip of plain paper, then a soft dark crease (the fold / staples), then the cover:
    that strip, the crease and the worn fold beside it are not artwork. Looks in the outer `max_frac` of the left and right sides for
    such a crease (a soft darker band, several pixels wide, running down most of the page, never a thin crisp printed line and
    never dark print at the very edge) and returns {"left": px, "right": px}: how far to cut so the cover starts where the crease
    ends. Only sides that have one are in the answer."""
    H, W = rgb.shape[:2]
    Z = int(max_frac * W)
    if Z < 24 or H < 120:
        return {}
    Y = cv2.cvtColor(np.ascontiguousarray(rgb, dtype=np.float32), cv2.COLOR_RGB2GRAY)
    y0, y1 = int(0.08 * H), int(0.92 * H)
    out = {}
    for side in ("left", "right"):
        Ys = Y[y0:y1, :Z + Z // 2] if side == "left" else Y[y0:y1, W - Z - Z // 2:][:, ::-1]
        prof = np.median(Ys, axis=0)
        ref = float(np.median(prof[Z:]))                         # the cover's own brightness just inside the zone
        zone = prof[:Z]
        idx = int(np.argmin(zone))
        depth = ref - float(zone[idx])
        if idx < 4 or depth < 0.10:
            continue                                             # no crease (or dark print right at the edge)
        half = float(zone[idx]) + depth / 2.0
        a = idx
        while a > 0 and zone[a - 1] < half:
            a -= 1
        b = idx
        while b < Z - 1 and zone[b + 1] < half:
            b += 1
        width = b - a + 1
        if width < max(5, int(0.0035 * W)) or width > int(0.03 * W):
            continue                                             # a thin crisp line is printed; a wide band is art
        if a < 4:
            continue                                             # nothing outside the crease
        strip = (rgb[y0:y1, :a - 1] if side == "left" else rgb[y0:y1, W - a + 1:])
        sy = Y[y0:y1, :a - 1] if side == "left" else Y[y0:y1, W - a + 1:]
        mx, mn = strip.max(-1), strip.min(-1)
        if float(np.median((mx - mn) / np.maximum(mx, 1e-3))) > 0.6 or float(np.median(sy.std(0))) > 0.12:
            continue                                             # what lies outside is print or ragged (varies down the page), not a plain paper strip
        lo, hi = max(idx - 12, 0), min(idx + 13, Z)                # (a crease is rarely exactly parallel to the page side)
        band = cv2.blur(Ys[:, lo:hi].min(1).reshape(-1, 1), (1, 9)).ravel()
        inside = Ys[:, Z:].mean(1)
        if float((band < inside - 0.4 * depth).mean()) < 0.75:
            continue                                             # not along most of the side: a patch, not a crease
        x = idx
        while x < Z + Z // 2 - 1 and prof[x] < float(zone[idx]) + 0.85 * depth:
            x += 1
        cut = x + 2 + int(round(0.017 * W))                       # plus the worn, torn fold that sits beside the crease
        if cut <= Z + Z // 4:
            out[side] = int(cut)
    return out


CHIP_MIN_AREA, CHIP_MAX_AREA = 0.00012, 0.006    # a chip is 0.012% to 0.6% of the page (smaller is a speck, bigger is art such as a caption box)
CHIP_EDGE_BAND = 0.075                            # ... and sits within this share of the page's width / height from an edge (wear is at the edges and the spine)


def fill_cover_chips(out: np.ndarray):
    """v0.36.35: where the printed colour of a cover has flaked off at an edge or the staples, the bare paper shows as a pale spot in the colour
    (the My Secret Marriage cover: a cream chip around the staple, which the old cleaning even whitened). It is damage, not art: the colour
    is filled back in from the ground all around it. Found conservatively: a pale, weakly coloured, irregular patch (not a round dot, not a
    rectangle), of a limited size, close to the page edge, whose whole surround is one strongly coloured ground with no dark outline (a white
    balloon, a caption box or a highlight in the art is outlined or lies inside shading, and is left alone). Returns (image, share filled, number of chips)."""
    if out.ndim != 3:
        return out, 0.0, 0
    H, W = out.shape[:2]
    if min(H, W) < 200:
        return out, 0.0, 0
    s = min(1.0, 1000.0 / max(H, W))
    sm = cv2.resize(np.ascontiguousarray(out, np.float32), (max(8, int(W * s)), max(8, int(H * s))), interpolation=cv2.INTER_AREA) if s < 1.0 else np.ascontiguousarray(out, np.float32)
    h, w = sm.shape[:2]
    lab = cv2.cvtColor(sm, cv2.COLOR_RGB2LAB)
    L, C = lab[..., 0], np.hypot(lab[..., 1], lab[..., 2])
    ground = (C >= 42.0) & (L >= 55.0)
    if float(ground.mean()) < 0.10:                                               # a page that is not printed on a strong colour has no ground to fill from
        return out, 0.0, 0
    cand = ((L >= 68.0) & (C <= 36.0) & ~ground).astype(np.uint8)
    cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    n, lbl, st, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    mask = np.zeros((h, w), np.uint8)
    found = 0
    rin = max(6, int(0.012 * min(h, w)))
    for i in range(1, n):
        x, y, bw, bh, area = (int(v) for v in st[i])
        if not (CHIP_MIN_AREA * h * w <= area <= CHIP_MAX_AREA * h * w):
            continue
        if not (x <= CHIP_EDGE_BAND * w or x + bw >= (1 - CHIP_EDGE_BAND) * w or y <= CHIP_EDGE_BAND * h or y + bh >= (1 - CHIP_EDGE_BAND) * h):
            continue
        if area / float(bw * bh) > 0.78:                                          # a rectangle (a stripe, a box) is art
            continue
        comp = (lbl == i).astype(np.uint8)
        cnts, _h = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hull = cv2.contourArea(cv2.convexHull(max(cnts, key=cv2.contourArea))) if cnts else 0.0
        if hull <= 0 or area / hull > 0.90:                                       # a round dot or a plain shape is art; a chip is ragged
            continue
        big = cv2.dilate(comp, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rin + 1, 2 * rin + 1)))
        near = cv2.dilate(comp, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        ring = (big > 0) & (near == 0) & (cand == 0)
        if int(ring.sum()) < 40:
            continue
        if float(ground[ring].mean()) < 0.70 or float((L[ring] < 40.0).mean()) > 0.12:       # all around: strong colour, and no black outline
            continue
        gl = L[ring & ground]
        if gl.size < 30 or float(gl.std()) > 9.0:                                                    # one flat ground, not shading
            continue
        mask |= cv2.dilate(comp, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        found += 1
    if not found:
        return out, 0.0, 0
    if (h, w) != (H, W):
        mask = cv2.resize(mask, (W, H), interpolation=cv2.INTER_NEAREST)
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)
    u8 = np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8)
    filled = cv2.inpaint(u8, mask, 7, cv2.INPAINT_TELEA).astype(np.float32) / 255.0
    m3 = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 1.2)[..., None]
    res = np.clip(filled * m3 + out * (1.0 - m3), 0, 1).astype(out.dtype)
    return res, float(mask.mean()), found


def fill_cover_slivers(out: np.ndarray, judge: np.ndarray, max_frac: float = 0.015, max_share: float = 0.012, ramp_frac: float = 0.022):
    """A cover that was cut crooked leaves a thin sliver of bright scanner bed along one side, thickest at one end, that no
    rectangle can cut off without cutting printed art on the other. Find it on `judge` (the page before the colour steps): bright, nearly
    colourless pixels that run in from the page edge for at most `max_frac` of the page, with print right behind them. They are filled
    from the picture around them (smooth continuation, no copied art). Anything thick, or more than `max_share` of the page, is
    art (a white balloon or collar at the edge) and is left alone. v0.36.35: a sliver that slopes (the bed's straight edge, thickest in one corner)
    may run on up to `ramp_frac` where it keeps going from a column that is within `max_frac`, by at most 1 px from one column to the next - an
    abrupt step (a balloon's side) never continues it. The worn strip just under the bed is filled too. Returns (image, share filled, [sides])."""
    H, W = judge.shape[:2]
    if out.shape[:2] != (H, W) or min(H, W) < 120:
        return out, 0.0, []
    f = np.ascontiguousarray(judge, dtype=np.float32)
    Y = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
    lab = cv2.cvtColor(f, cv2.COLOR_RGB2Lab)
    bed = (Y > 0.62) & (np.hypot(lab[..., 1], lab[..., 2]) < 18)       # (the sliver shades off towards the print: not only its bright core)
    mask = np.zeros((H, W), bool)
    core = np.zeros((H, W), bool)
    sides = []
    for side, view, lim in (("top", bed, max_frac * H), ("bottom", bed[::-1], max_frac * H),
                            ("left", bed.T, max_frac * W), ("right", bed[:, ::-1].T, max_frac * W)):
        run = np.argmin(view, axis=0)                        # bright rows in from the edge, per column
        run = np.where(view.all(axis=0), view.shape[0], run)
        ok = (run >= 1) & (run <= int(lim))
        if int(ok.sum()) < 0.03 * view.shape[1]:
            continue                                         # (a few specks, not a sliver along the side)
        far = (run >= 1) & (run <= int(lim * ramp_frac / max_frac)) & ~ok
        if far.any():                                        # a sloping bed edge continues past the limit from a page corner, a pixel or less per column
            r_ = run.astype(int)
            n_ = len(r_)
            idx = np.arange(n_)
            gentle = (np.abs(r_ - r_[np.clip(idx - 12, 0, n_ - 1)]) <= 6) & (np.abs(r_[np.clip(idx + 12, 0, n_ - 1)] - r_) <= 6)      # a scan edge is a straight, gentle slope; the top of a letter or a balloon is not
            seed = np.zeros(n_, bool)                        # the slope must start at a corner of the page (the bed's edge runs out of the picture there)
            seed[:4], seed[-4:] = far[:4], far[-4:]
            for seq, st_ in ((range(1, n_), -1), (range(n_ - 2, -1, -1), 1)):
                for x in seq:
                    if far[x] and gentle[x] and (seed[x + st_]) and abs(r_[x] - r_[x + st_]) <= 1:
                        seed[x] = True
            ok |= seed
        m = np.zeros(view.shape, bool)
        cols = np.nonzero(ok)[0]
        for x in cols:
            m[:run[x], x] = True
        m_core = m.copy()
        try:                                                  # v0.36.35: the worn, paler strip of the cover just under the bed is filled with the bed (it was copied into the fill: a pale band)
            labv = {"top": lab, "bottom": lab[::-1], "left": lab.transpose(1, 0, 2), "right": lab[:, ::-1].transpose(1, 0, 2)}[side]
            ext = int(max(6, round(0.006 * view.shape[0])))
            rr = run[cols]
            ys = np.minimum(rr[:, None] + np.arange(ext)[None, :], view.shape[0] - 1)
            vals = labv[ys, cols[:, None]]                                            # (columns, ext, 3): the rows just under the bed
            ys2 = np.minimum(rr[:, None] + ext + 8 + np.arange(32)[None, :], view.shape[0] - 1)
            rv = labv[ys2, cols[:, None]]                                             # (columns, 32, 3): the ground a little further in
            refc = np.median(rv, axis=1)
            cv_, cr_ = np.hypot(vals[..., 1], vals[..., 2]), np.hypot(refc[:, 1], refc[:, 2])
            flat = (rv[..., 0].std(1) <= 5.0) & (np.hypot(rv[..., 1], rv[..., 2]).std(1) <= 8.0)      # a flat colour behind it, not lettering or art
            same_hue = ((vals[..., 1] * refc[:, None, 1] + vals[..., 2] * refc[:, None, 2]) >= 0.9 * cv_ * cr_[:, None])    # the strip is a paler version of that colour (within ~25 degrees)
            lead = (np.arange(ext) < 4)[None, :]                                      # (the first rows are the bed's soft shading: whitish, hue not yet readable)
            pale = ((cv_ <= 0.92 * cr_[:, None]) & ((cv_ >= 0.35 * cr_[:, None]) | lead) & (same_hue | lead) & (vals[..., 0] >= refc[:, None, 0] - 6.0)
                    & (cr_[:, None] >= 30.0) & flat[:, None])
            n_ext = np.logical_and.accumulate(pale, axis=1).sum(axis=1)                # contiguous from the bed inwards
            n_ext = np.where(n_ext >= 6, n_ext, 0)                                     # a worn strip is several pixels deep; the soft edge of a letter or line is 1 - 3 px
            if cols.size >= 61:                                                        # one even depth along the side (a running median), not a streaky one
                n_ext = cv2.medianBlur(n_ext.astype(np.uint8).reshape(1, -1), 61).reshape(-1)
            elif cols.size >= 15:
                n_ext = cv2.medianBlur(n_ext.astype(np.uint8).reshape(1, -1), 15).reshape(-1)
            for x, r_, e_ in zip(cols, rr, n_ext):
                if e_:
                    m[r_:r_ + int(e_), x] = True
        except Exception:
            pass
        orient = lambda a: (lambda b: (lambda c: c[:, ::-1] if side == "right" else c)(b[::-1] if side == "bottom" else b))(a.T if side in ("left", "right") else a)
        mask |= orient(m)
        core |= orient(m_core)
        sides.append(side)
    share = float(core.mean())                               # (the share limit is for the bed itself, not the strip filled under it)
    if not mask.any() or share > max_share:
        return out, 0.0, []
    mask = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=2)
    u8 = np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8)
    filled = cv2.inpaint(u8, mask, 4, cv2.INPAINT_TELEA).astype(np.float32) / 255.0
    m3 = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 0.8)[..., None]
    res = np.clip(filled * m3 + out * (1.0 - m3), 0, 1).astype(out.dtype)
    return res, share, sides


BAND_MAX_FRAC = 0.03      # the pale band is looked for in the outer 3% of the cover's width
BAND_MIN_SHARE = 0.15     # ... and has to run along at least this share of the left edge
BAND_FLAT = 1.8           # a band this flat (no halftone dots, no ink) is unprinted paper
BAND_MIN_PX = 4
BAND_LINE_SHARE = 0.60     # ... and the band's rows need the cover's dark edge line right outside it, on at least this share of them
BAND_CUT_FRAC = 0.007      # the cut is never deeper than this share of the cover's width (the rows without a band lose a little of their edge)
BAND_CHOP = 4             # pixels of real ink the cut may take (the nose of a plane that points into the band)


def cover_pale_band_cut(img: np.ndarray):
    """v0.36.39: 'For the Air Force Cover, when it is cleaned the left side becomes solid white touching up to the image. This is not part of the image and should be trimmed.'
    Along the spine side of an old cover there can be a band of UNPRINTED paper (no halftone dots, no ink: flat, pale, low colour) between the cover's edge line and the
    picture; once the paper is cleaned it is solid white. It is slanted against the picture (the print is not square to the cover), so one straight cut cannot take all of
    it without cutting picture. The cut is the band's usual width (75th percentile along the side), but never further in than BAND_CHOP px beyond the first real ink
    (dark or strongly coloured print) found in the outer strip on any stretch of the side (the edge line itself is not counted), so next to no picture is cut.
    Returns the pixels to cut from the left (0 when there is no such band)."""
    H, W = img.shape[:2]
    if min(H, W) < 300:
        return 0
    D = max(16, int(BAND_MAX_FRAC * W)) + 8
    f = np.ascontiguousarray(img, dtype=np.float32)
    lab = cv2.cvtColor(f[:, :D + 12], cv2.COLOR_RGB2LAB)
    L, C = lab[..., 0], np.hypot(lab[..., 1], lab[..., 2])
    hp = cv2.blur(np.abs(L - cv2.GaussianBlur(L, (0, 0), 2.0)), (5, 5))[:, :D]
    L, C = L[:, :D], C[:, :D]
    rows = np.arange(H)
    idx = np.arange(D)[None, :]
    # the cover's edge line: a thin dark run that starts within the first 6 px (and is at most 9 px wide); `lend` = first pixel after it (0 when there is none)
    dark = L < 40.0
    has_d = dark[:, :6].any(axis=1)
    xd = np.where(has_d, dark[:, :6].argmax(axis=1), 0)
    after = ~dark & (idx >= xd[:, None])
    lend = np.where(has_d, np.where(after.any(axis=1), after.argmax(axis=1), D), 0)
    lend = np.where(lend <= 9, lend, 0)
    flat = (L >= 58.0) & (C <= 26.0) & (hp <= BAND_FLAT)
    fl = flat & (idx >= lend[:, None] + 3)                              # (the edge line's own blur is not flat: look from 3 px after it)
    s0 = np.where(fl[:, :lend.max() + 14].any(axis=1) if lend.max() + 14 <= D else fl.any(axis=1), fl.argmax(axis=1), D)
    near = s0 <= lend + 10                                              # the flat paper must start right after the line
    nf = ~flat & (idx >= s0[:, None])
    end = np.where(nf.any(axis=1), nf.argmax(axis=1), D)
    end = np.where(near, end, 0)
    has = near & (end - lend >= BAND_MIN_PX)
    if float(has.mean()) < BAND_MIN_SHARE:
        return 0
    if float((lend[has] > 0).mean()) < BAND_LINE_SHARE:                 # an unprinted band lies right inside the cover's edge line: a flat pale part of the picture (a sky) does not
        return 0
    width = int(np.ceil(np.percentile(end[has], 75)))
    ink = ((L < 45.0) | (C > 45.0)) & (idx >= lend[:, None] + 1)
    first = np.where(ink.any(axis=1), ink.argmax(axis=1), D).astype(float)
    win = max(9, H // 150)
    step = max(1, win // 2)
    meds = [float(np.median(first[y:y + win])) for y in range(0, H - win + 1, step) if float(has[y:y + win].mean()) >= 0.5]      # (where the band is)
    limit = (int(min(meds)) + BAND_CHOP) if meds else 0
    cap = max(BAND_MIN_PX, int(round(BAND_CUT_FRAC * W)))              # one straight cut also takes a little of the rows that have no band (the spine strip's edge): never much
    cut = min(width, limit, cap)
    return int(cut) if cut >= 3 else 0


def cover_edge_text(info: dict) -> str:
    """One short phrase per touched side, e.g. 'top trimmed 22 px (outer line + pale strip); bottom held back
    (art/masthead guardrail)'. Nothing numeric beyond the pixels cut; empty when no edge was touched."""
    out = []
    for side in ("top", "bottom", "left", "right"):
        e = (info or {}).get(side)
        if not e:
            continue
        if e.get("cut"):
            what = " + ".join(e.get("parts") or ["pale strip"])
            out.append("%s trimmed %d px (%s)%s" % (side, e["cut"], what,
                                                    ", stopped by %s" % e["held"] if e.get("held") else ""))
        elif e.get("held"):
            out.append("%s held back (%s)" % (side, e["held"]))
        elif e.get("parts"):
            out.append("%s %s" % (side, " + ".join(e["parts"])))
    return "; ".join(out)


def _frame_ring_is_paper(rgb: np.ndarray, comp: np.ndarray) -> bool:
    """The pixels just round a dark piece at the page border (not counting the border itself) are at least 90% blank paper (light, not strongly coloured)."""
    ring = (cv2.dilate(comp, np.ones((11, 11), np.uint8)) > 0) & (comp == 0)
    rv = rgb[ring]
    if len(rv) < 30:
        return False
    ry = rv @ LUMA
    rlab = cv2.cvtColor(rv.reshape(-1, 1, 3).astype(np.float32), cv2.COLOR_RGB2LAB).reshape(-1, 3)
    return float(((ry > 0.60) & (np.hypot(rlab[:, 1], rlab[:, 2]) < 32)).mean()) >= 0.90


def fill_frame(rgb: np.ndarray, band_frac: float = 0.10, thr: float = 0.37, max_thick: float = 0.06, extra=None):
    """Slide scans show the black edge of the film / slide mount cutting into the paper corners and sides as
    angled wedges. Find dark regions that touch the image border, are thin and lie in the outer band, and replace
    them with the page's own paper-margin colour (smoothly continued from the nearby margin). Art is never touched:
    a region must touch the border, stay inside the outer band and be thin (big dark blocks are art, not frame).
    Returns (image, fraction of the page replaced)."""
    H, W = rgb.shape[:2]
    Y = _edge_luma(rgb, 1.2)
    bx, by = max(4, int(W * band_frac)), max(4, int(H * band_frac))
    band = np.zeros((H, W), np.uint8)
    band[:by] = 1; band[H - by:] = 1; band[:, :bx] = 1; band[:, W - bx:] = 1
    dark = ((Y < thr) & (band > 0)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(dark, connectivity=4)
    mask = np.zeros((H, W), np.uint8)
    lim = max_thick * min(H, W)
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < 12 or not (x == 0 or y == 0 or x + w == W or y + h == H):
            continue
        comp = (lab == i).astype(np.uint8)
        if float(cv2.distanceTransform(comp, cv2.DIST_L2, 3).max()) > lim:
            continue                                  # a thick dark block: artwork, not the slide frame
        # the slide frame is a smooth solid wedge with blank paper just inside it; artwork is spiky or has
        # other colours next to it (full-bleed art that runs off the page must never be mistaken for it)
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        pts = np.vstack(cnts)
        hull = cv2.contourArea(cv2.convexHull(pts))
        if hull <= 0 or float(a) / hull < 0.80:
            continue
        if not _frame_ring_is_paper(rgb, comp):
            continue
        mask |= comp
    if extra is not None:                              # dark edge runs found along the sides: each piece must have blank paper all round it, as a slide frame does.
        ex = extra.astype(np.uint8)                    # A black ink line that runs off the page to a white letter is a run too, and was painted white (v0.36.36)
        ne, el, est, _e = cv2.connectedComponentsWithStats(ex, connectivity=4)
        for i in range(1, ne):
            comp = (el == i).astype(np.uint8)
            if int(est[i][4]) < 12 or _frame_ring_is_paper(rgb, comp):
                mask |= comp
    frac = float(mask.mean())
    if frac < 0.0004 or frac > 0.08:
        return rgb, 0.0
    grow = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))   # include the soft dark halo
    # paper margin colour: bright, unsaturated-ish pixels near the border that are not frame
    valid = ((Y > 0.55) & (band > 0) & (grow == 0)).astype(np.float32)
    num = np.zeros_like(rgb); den = np.zeros((H, W), np.float32)
    for sg in (12.0, 40.0, 120.0):                    # widen until every wedge pixel has paper nearby
        d = cv2.GaussianBlur(valid, (0, 0), sg)
        nm = cv2.GaussianBlur(rgb * valid[..., None], (0, 0), sg)
        take = (den < 1e-3) & (d > 1e-3)
        num[take] = nm[take] / d[take][:, None]
        den[take] = d[take]
    fill = np.where(den[..., None] > 1e-3, num, np.median(rgb[valid > 0], axis=0) if valid.any() else rgb)
    alpha = np.clip(cv2.GaussianBlur(grow.astype(np.float32), (0, 0), 1.3), 0, 1)[..., None]
    out = rgb * (1 - alpha) + fill * alpha
    return np.clip(out, 0, 1).astype(rgb.dtype), float(grow.mean())

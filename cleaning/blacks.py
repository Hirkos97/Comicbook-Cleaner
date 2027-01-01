"""Black ink: taking black from the lettering, deep black, neutral darks."""
from __future__ import annotations

import cv2
import numpy as np

from cleaning.basics import _cmax
from cleaning.paper import LUMA
from cleaning.colour import _relaxed
from cleaning.lettering import find_lettering, measure_lettering

# ==== the code ====


BLACK_ANCHOR_MAX_STRICT, BLACK_ANCHOR_FAINT_STRICT = 0.22, 0.55      # the 0.36.39 black-point limits (BLACK_ANCHOR_MAX / _FAINT are the 0.36.40 ones)


BLACK_ANCHOR_TARGET = 0.04       # black ink reads about this dark on a new copy
BLACK_ANCHOR_MAX = 0.26          # never shift the black point further than this (a smudgy scan must not be crushed)
BLACK_ANCHOR_FAINT = 0.60        # black ink that reads lighter than this is not believed to be black ink
BLACK_ANCHOR_CHROMA_MAX = 24.0    # Lab chroma above which the 'black' read from balloon outlines / lettering is not believed (the sample pages read 4-14;
                                 # the blue around the white title letters of a blue cover read 55 and was taken for balloon outlines, v0.36.30)


def _balloon_rings(rgb: np.ndarray, Y: np.ndarray):
    """Pixels of the black outlines of word balloons and caption boxes: the dark band just outside each compact,
    light (paper-white) blob. Returns a bool mask (empty when there are no balloons)."""
    H, W = Y.shape
    light = (Y > 0.88).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(light, connectivity=4)
    bal = np.zeros((H, W), np.uint8)
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if 0.0015 * H * W <= a < 0.06 * H * W and w < 0.6 * W and h < 0.4 * H and a > 0.40 * w * h:
            bal[lab == i] = 1
    if not bal.any():
        return np.zeros((H, W), bool)
    s = max(1, int(round(max(H, W) / 900.0)))
    ring = cv2.dilate(bal, np.ones((6 * s + 1,) * 2, np.uint8)) - cv2.dilate(bal, np.ones((2 * s + 1,) * 2, np.uint8))
    return ring > 0


def black_ink_core(rgb: np.ndarray, relax: float = 1.0):
    """The page's own black: lettering and the black outlines of word balloons are always black ink, so the darkest
    part of them (the darkest 15% of their pixels, per colour channel) is what black reads as on THIS scan. Lettering
    that is too small or soft to reach its true black (thin strokes in a low-resolution copy) is not used; the
    thicker balloon outlines still are. Measure it BEFORE the lettering step, which darkens faint letters and would
    hide how much the scan lifted its blacks. Returns {"core": [r, g, b], "from": [...]} or None."""
    if rgb.ndim != 3:
        return None
    f = np.ascontiguousarray(rgb, np.float32)
    Y = f @ LUMA
    pool, src = [], []
    try:
        region, wt, Yl, sc = find_lettering(f)
        m = measure_lettering(region, wt, Yl, sc)
        ink = wt > 0.5
        if m is not None and m["contrast"] >= 0.5 and m["steep"] >= 0.30 and m["core"] <= 0.30 and int(ink.sum()) >= 400:
            pool.append(f[ink])
            src.append("lettering")
    except Exception:
        pass
    ring = _balloon_rings(f, Y)
    if int(ring.sum()) >= 1500:
        pool.append(f[ring])
        src.append("balloon outlines")
    if not pool:
        return None
    px = np.concatenate(pool, 0)
    lum = px @ LUMA
    dark = px[lum <= np.percentile(lum, 15)]
    core = np.median(dark, axis=0)
    if float(core @ LUMA) > _relaxed(BLACK_ANCHOR_FAINT_STRICT, BLACK_ANCHOR_FAINT, relax):
        return None
    l0 = cv2.cvtColor(np.asarray(core, np.float32).reshape(1, 1, 3), cv2.COLOR_RGB2LAB)[0, 0]
    if float(np.hypot(l0[1], l0[2])) > BLACK_ANCHOR_CHROMA_MAX:
        return {"core": [float(v) for v in core], "from": src, "coloured": True}   # black ink is lifted evenly by a scan; a 'black' this coloured is printed colour: not a black point
    return {"core": [float(v) for v in core], "from": src}


def apply_black_anchor(rgb: np.ndarray, info, strength: float = 1.0, relax: float = 1.0):
    """Move the page's black point (per colour channel, so a tint in the ink goes too) to the measured black: every
    printed colour deepens by the amount the scan lifted it, the same way on every page whatever the scan's exposure.
    Paper white stays white; shapes, lettering and hues are not moved, only tones. Returns (image, info dict)."""
    if strength <= 0 or rgb.ndim != 3 or not info:
        return rgb, None
    core = np.array(info["core"], np.float32)
    bp = np.clip(core - BLACK_ANCHOR_TARGET, 0.0, _relaxed(BLACK_ANCHOR_MAX_STRICT, BLACK_ANCHOR_MAX, relax)) * min(float(strength), 1.0)
    if float(bp.max()) < 0.02:
        return rgb, {"bp": [0, 0, 0], "from": info["from"], "black": [round(float(v), 4) for v in core]}
    f = np.ascontiguousarray(rgb, np.float32)
    out = np.clip((f - bp) / (1.0 - bp), 0.0, 1.0).astype(rgb.dtype)
    core_after = np.clip((core - bp) / (1.0 - bp), 0.0, 1.0)              # what the page's black reads as after the move (its remaining tint)
    return out, {"bp": [round(float(v), 3) for v in bp], "from": info["from"], "black": [round(float(v), 4) for v in core_after]}


DEEP_BLACK_TINT_MIN = 12.0       # the page's own black counts as 'tinted' from this chroma
DEEP_NEUTRAL_FULL, DEEP_NEUTRAL_NONE = 14.0, 26.0   # a page whose own black is neutral: chroma where a dark pixel still counts as black / stops counting
DEEP_BLACK_TINT_FULL, DEEP_BLACK_TINT_NONE = 6.0, 18.0   # distance from the page's black tint: full effect below, none above


PAPER_TINT_KEPT = 0.02      # v0.36.75: a paper correction whose channel gains differ by no more than this (2 %) only brightened the paper: it put no tint into the darks


def paper_tint_kept(before, after) -> bool:
    """v0.36.75 (The Shadow and Doc Savage 2 p.11: a neutral grey-white paper #F3F4F3 brightened to #F9FAFA): True when the paper correction changed the paper's brightness but not its
    tint (each channel was multiplied by about the same amount). Such a correction cannot have turned dark ink navy or brown, so a dark colour of real chroma is the art's own (the
    muted purples and browns of that page lost all their colour to Deep black ink). `before` / `after`: the paper colours as '#RRGGBB'."""
    try:
        bb = np.array([int(str(before)[i:i + 2], 16) for i in (1, 3, 5)], np.float32)
        aa = np.array([int(str(after)[i:i + 2], 16) for i in (1, 3, 5)], np.float32)
    except (ValueError, TypeError):
        return False
    if float(bb.min()) < 60:
        return False
    g = aa / bb
    return float(g.max() / max(float(g.min()), 1e-3)) - 1.0 <= PAPER_TINT_KEPT


NEUTRAL_PRINT_PAPER_Y = 0.85   # (its paper read at least this light before cleaning: it was only a little dim)


def neutral_print_page(rep: dict) -> bool:
    """v0.36.76 (The Shadow and Doc Savage 1 and 2: 'the colours come out stronger and darker than the scan'): the paper was near-white and neutral before cleaning
    and the paper step only brightened it a little (paper_tint_kept). Such a page is not faded newsprint: its colours are as printed (muted by design, a 1989
    prestige-format book), so lifting them as faded colour made them half again as strong (x1.5), and the black point from its lettering made it 11-14 L darker.
    A page whose paper colour did not change at all is left to the rules that already cover clean pages (vivid_clean_scale)."""
    pb, pa = rep.get("paper_before"), rep.get("paper_after")
    if not pb or not pa or pb == pa or not paper_tint_kept(pb, pa):
        return False
    try:
        y = float(np.array([int(pb[i:i + 2], 16) for i in (1, 3, 5)], np.float32) @ LUMA) / 255.0
    except (ValueError, TypeError):
        return False
    return y >= NEUTRAL_PRINT_PAPER_Y


DEEP_DETAIL_KEEP = 0.90     # (v0.36.39) share of the contrast above a black area's floor that deepening leaves (0 = flat black as before, 1 = none squashed)
DEEP_CLEAN_FULL, DEEP_CLEAN_NONE = 4.0, 9.0   # (v0.36.60) paper already clean (the paper step changed nothing): only a really neutral dark counts as black ink; a dark navy of chroma 10 or more is the art's colour
DEEP_PRINT_FULL, DEEP_PRINT_NONE = 2.0, 4.5   # (v0.36.76) a page printed on clean neutral paper (neutral_print_page): its black ink reads neutral, so only a dark of chroma under ~4 is black ink; a muted brown (6) is the art's
DEEP_COLOURED_FULL, DEEP_COLOURED_NONE = 7.0, 14.0   # a page whose dark outlines are coloured print: chroma where a dark pixel still counts as black / stops counting (v0.36.30)


def deepen_black(rgb: np.ndarray, strength: float = 1.0, black=None, paper_found: bool = True, coloured_print: bool = False, paper_clean: bool = False, neutral_print: bool = False):
    """Black ink as it looked on the newsstand: a deep, neutral black. After the paper's tint is divided out, black ink is
    often a dark navy or brown (the correction multiplies noise and a slight tint in the darkest tones), and aged ink is
    greyer than fresh ink. Dark, nearly neutral pixels lose their tint; those inside LARGE black areas (a musical note, a
    shadow, a head of black hair) are also made deeper. Thin lines and lettering keep their lightness (only the tint goes),
    so no stroke gets heavier and no word changes; dark colours that really are coloured (dark blue hair, a navy suit)
    and everything lighter are left alone (`paper_found` False - no paper was measured, so no correction tinted the darks - also leaves any dark colour with real chroma alone). strength 0 = off, 1 = full. `black` is the page's own black ink (RGB, read from
    its lettering / balloon outlines): when it carries a visible tint (a copy whose dark tones the paper correction turned
    navy), only dark areas within a margin of THAT tint are taken for black ink; darker areas that are clearly more
    coloured (a navy jacket) keep their hue. Returns (image, share of the page changed)."""
    if strength <= 0 or rgb.ndim != 3:
        return rgb, 0.0
    H, W = rgb.shape[:2]
    if H < 96 or W < 96:
        return rgb, 0.0
    f = np.ascontiguousarray(rgb, np.float32)
    lab = cv2.cvtColor(f, cv2.COLOR_RGB2LAB)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    C = np.hypot(a, b)
    s = min(float(strength), 1.0)
    sc = max(H, W) / 1800.0
    r = max(2.0, 3.0 * sc)
    dark = np.clip((48.0 - L) / 16.0, 0, 1)                               # dark pixel: full below L 32, none above 48
    neutral = np.clip((48.0 - C) / 14.0, 0, 1)                            # nearly neutral: full below chroma 34, none above 48 (aged black ink drifts to navy)
    inkish = (L < 46).astype(np.float32)
    big = cv2.GaussianBlur(inkish, (0, 0), r)                              # share of dark pixels around (strokes thinner than ~2r stay low)
    big = np.clip((big - 0.45) / 0.30, 0, 1)
    # grain inside a black area (paper texture, halftone dots) must not leave pixels light: also judge by the local average
    lm = cv2.GaussianBlur(np.where(inkish > 0, L, 60.0).astype(np.float32), (0, 0), r)
    avg_dark = np.clip((46.0 - lm) / 12.0, 0, 1)
    big = big * avg_dark
    l0 = cv2.cvtColor(np.array(black, np.float32).reshape(1, 1, 3), cv2.COLOR_RGB2LAB)[0, 0] if black is not None else None
    if l0 is not None and float(np.hypot(l0[1], l0[2])) >= DEEP_BLACK_TINT_MIN:
        ex = np.hypot(a - l0[1], b - l0[2])                                # how far this pixel's colour is from the page's own black
        neutral = np.clip((DEEP_BLACK_TINT_NONE - ex) / (DEEP_BLACK_TINT_NONE - DEEP_BLACK_TINT_FULL), 0, 1)
    elif coloured_print or (not paper_found and black is None):            # v0.36.33: no paper was measured AND no black ink could be read from lettering or balloon outlines (a full-bleed cover): nothing on the page is known to be black ink, so a dark brown horse is not crushed to black. v0.36.30: the page's dark outlines are coloured print (a blue cover), so no dark colour on it is known to be black ink: only a dark that is really neutral counts. A brown fur or hat (chroma ~19) is print.
        neutral = np.clip((DEEP_COLOURED_NONE - C) / (DEEP_COLOURED_NONE - DEEP_COLOURED_FULL), 0, 1)
    elif neutral_print:                                                    # v0.36.76: printed on clean neutral paper (The Shadow and Doc Savage): a muted brown jacket or a warm face in shadow is not black ink
        neutral = np.clip((DEEP_PRINT_NONE - C) / (DEEP_PRINT_NONE - DEEP_PRINT_FULL), 0, 1)
    elif paper_clean:                                                      # v0.36.60: the paper was measured and was already clean: no correction tinted the darks, so a dark colour with any real chroma is the art's own (a navy night sky, a burgundy hand)
        neutral = np.clip((DEEP_CLEAN_NONE - C) / (DEEP_CLEAN_NONE - DEEP_CLEAN_FULL), 0, 1)
    elif not paper_found:                                                  # no paper was measured, so no paper correction tinted the darks: a dark BLUE of real chroma (a frame, a night sky) or a dark BROWN (fur, a hat) is print, not black ink
        neutral = np.clip((DEEP_NEUTRAL_NONE - C) / (DEEP_NEUTRAL_NONE - DEEP_NEUTRAL_FULL), 0, 1)
    wt = s * dark * neutral                                                # tint removal: any dark neutral pixel
    wl = wt * big                                                          # deepening: only inside big black areas
    target = 6.0                                                           # deep black: L about 6, and what is darker already stays
    # v0.36.39: 'the bodies of the planes have lost some of their detail'. The black LEVEL of an area is deepened (its local floor goes to about L 6) but the detail
    # standing above that floor (a dot-screened engine cowling, shading, panel lines) keeps most of its contrast instead of being squashed flat.
    sc2 = max(H, W) / 1800.0
    kk = max(3, int(round(40 * sc2)) | 1)
    floor = cv2.erode(cv2.GaussianBlur(L, (0, 0), max(1.0, 1.2 * sc2)), np.ones((kk, kk), np.uint8))
    floor = cv2.GaussianBlur(floor, (0, 0), max(2.0, 14 * sc2))
    base = np.minimum(floor, target + 0.15 * (floor - target))
    cab = np.maximum(L - floor, 0.0)
    keep = NEUTRAL_GRAIN_KEEP + (DEEP_DETAIL_KEEP - NEUTRAL_GRAIN_KEEP) * np.clip(cab / NEUTRAL_GRAIN_C, 0, 1)      # v0.36.43: grain in a black area (a bump of a few L) is pulled down, real detail stays
    deep = np.minimum(L, base + keep * cab)
    Ln = L * (1.0 - wl) + deep * wl
    an, bn = a * (1.0 - wt), b * (1.0 - wt)
    out = cv2.cvtColor(np.stack([Ln, an, bn], -1).astype(np.float32), cv2.COLOR_LAB2RGB)
    out = np.clip(out, 0, 1).astype(rgb.dtype)
    changed = float((_cmax(np.abs(out.astype(np.float32) - f)) > 0.02).mean())
    return out, changed


NEUTRAL_L_FULL, NEUTRAL_L_NONE = 42.0, 58.0     # v0.36.43 'Black colors were washed out' / 'blue tint instead of black': a dark pixel counts as black ink up to this lightness (full) ... (none)
NEUTRAL_OUT_FULL, NEUTRAL_OUT_NONE = 12.0, 26.0  # ... when what is left of its colour is only a cast (chroma this low in the result: full; a real colour this high: none) ...
NEUTRAL_ORIG_C = 15.0                            # ... and the ORIGINAL scan's pixel was a near-neutral dark (black ink scans with chroma 6 - 10 even on aged paper; a dark plum or maroon coat scans at 12 - 21), never a blue / green / purple ink
NEUTRAL_ORIG_PAPER = 2.0                         # ... (the most that a yellowed paper adds to that limit; first 15 and 10 - the plum coats of n8_s24 were greyed) ...
NEUTRAL_ORIG_W = 6.0                             # ... fading out over this many chroma units below the limit
NEUTRAL_GRAIN_KEEP = 0.72                        # v0.36.43: grain (contrast up to NEUTRAL_GRAIN_C above a black area's floor) keeps this share of its contrast, the detail above it DEEP_DETAIL_KEEP
NEUTRAL_GRAIN_C = 25.0


NEUTRAL_DEEP_PAPER = (25.0, 30.0)                # v0.37.57: paper this strongly coloured (Lab chroma; ordinary aged paper is 12 - 22): from here ... fully
NEUTRAL_INK_PCT, NEUTRAL_MIX_NEAR = 3.0, 9.0     # ... the page's black ink is its darkest pixels (percent); a pixel that scanned this near (Lab a / b) to a mix of ink and paper is one


def neutralise_darks(rgb: np.ndarray, ref: np.ndarray, strength: float = 1.0, paper_chroma=None):
    """v0.36.43: 'How can you tell the print images are blue tint instead of black?' and 'Black colors were washed out'. It cannot be told from the print: the paper step divides the yellow of the
    paper out of every pixel, which is right for light ink but turns the dark, warm-neutral ink of an aged page BLUE (the ink is opaque and is not yellowed like the paper under it), and the
    later black steps only part-way undo it. Here a dark pixel whose ORIGINAL colour was a warm or neutral dark (chroma <= NEUTRAL_ORIG_C, a little more on yellowed paper; never a blue, green or purple
    hue, so dark blue hair, a navy suit or a brown horse are not touched) and that is left with only a cast (chroma <= NEUTRAL_OUT_NONE) loses that cast, in proportion to how dark it is
    (full up to L NEUTRAL_L_FULL, none at NEUTRAL_L_NONE). Lightness is not changed. `ref` is the original scan in the result's geometry. Returns (image, share of the page changed)."""
    if strength <= 0 or rgb.ndim != 3 or ref is None or ref.shape[:2] != rgb.shape[:2]:
        return rgb, 0.0
    H, W = rgb.shape[:2]
    if H < 96 or W < 96:
        return rgb, 0.0
    s = min(float(strength), 1.0)
    f = np.ascontiguousarray(rgb, np.float32)
    lab = cv2.cvtColor(f, cv2.COLOR_RGB2LAB)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    sc = max(H, W) / 1800.0
    cb = cv2.cvtColor(cv2.GaussianBlur(f, (0, 0), max(0.7, 0.7 * sc)), cv2.COLOR_RGB2LAB)
    c_out = np.hypot(cb[..., 1], cb[..., 2])
    r0 = cv2.cvtColor(cv2.GaussianBlur(np.ascontiguousarray(ref, np.float32), (0, 0), max(0.8, 0.9 * sc)), cv2.COLOR_RGB2LAB)
    a0, b0 = r0[..., 1], r0[..., 2]
    c0 = np.hypot(a0, b0)
    thr = NEUTRAL_ORIG_C + (min(NEUTRAL_ORIG_PAPER, 0.5 * max(0.0, float(paper_chroma) - 20.0)) if paper_chroma else 0.0)
    conf = np.clip((thr - c0) / NEUTRAL_ORIG_W, 0, 1)
    hue_ok = np.clip((a0 + 6.0) / 4.0, 0, 1) * np.clip((b0 + 4.0) / 4.0, 0, 1)          # not a green / blue / purple ink ...
    conf *= np.maximum(hue_ok, np.clip((6.0 - c0) / 3.0, 0, 1))                          # ... unless it is hardly coloured at all (a slightly cool scanner black)
    conf *= np.clip((NEUTRAL_OUT_NONE - c_out) / (NEUTRAL_OUT_NONE - NEUTRAL_OUT_FULL), 0, 1)
    conf *= np.clip((NEUTRAL_L_NONE - L) / (NEUTRAL_L_NONE - NEUTRAL_L_FULL), 0, 1)
    deep = np.clip((float(paper_chroma) - NEUTRAL_DEEP_PAPER[0]) / (NEUTRAL_DEEP_PAPER[1] - NEUTRAL_DEEP_PAPER[0]), 0, 1) if paper_chroma else 0.0
    if deep > 0:                                     # v0.37.57: on deep orange / tan paper the cast is as strong as a printed blue (navy blotches in black letters, blue rims round
        L0 = r0[..., 0]                              # them). There a pixel that scanned as the page's black ink, as its paper, or as a mix of the two (the soft edge of a letter)
        small = r0[::4, ::4].reshape(-1, 3)          # has no blue print in it, however blue it came out
        ink = np.median(small[small[:, 0] <= np.percentile(small[:, 0], NEUTRAL_INK_PCT)], axis=0)
        pap = np.median(small[small[:, 0] >= np.percentile(small[:, 0], 60)], axis=0)
        t = np.clip((L0 - ink[0]) / max(float(pap[0] - ink[0]), 10.0), 0, 1)
        off = np.hypot(a0 - (ink[1] + t * (pap[1] - ink[1])), b0 - (ink[2] + t * (pap[2] - ink[2])))
        mix = np.clip((NEUTRAL_MIX_NEAR - off) / 4.0, 0, 1) * np.clip(-np.minimum(cb[..., 2], b) / 3.0, 0, 1)
        near = cv2.dilate(((mix > 0.5) & (t < 0.35)).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(round(3 * sc)) + 1,) * 2)).astype(np.float32)
        own = np.clip((ink[1] + 6.0) / 4.0, 0, 1) * np.clip((ink[2] + 4.0) / 4.0, 0, 1) * np.clip((NEUTRAL_OUT_NONE - np.hypot(ink[1], ink[2])) / 8.0, 0, 1)
        conf = np.maximum(conf, deep * own * mix * cv2.GaussianBlur(near, (0, 0), max(0.7, 0.7 * sc)))       # (only in and right beside black ink - a pale blue
        #                                                                                                       tint stays - and only when that ink scanned black)
    w = cv2.GaussianBlur(conf * s, (0, 0), 1.0)
    if float(w.max()) < 0.02:
        return rgb, 0.0
    out = cv2.cvtColor(np.stack([L, a * (1.0 - w), b * (1.0 - w)], -1).astype(np.float32), cv2.COLOR_LAB2RGB)
    out = np.clip(out, 0, 1).astype(rgb.dtype)
    changed = float((_cmax(np.abs(out.astype(np.float32) - f)) > 0.02).mean())
    return out, changed


GRAIN_PAGE = (20.0, 0.05)                        # v0.37.80: a page printed in colour: more than this share of the cleaned page has at least this much colour (Lab chroma); colour pages have 0.2 and up, an engraving or a grey wash drawing 0.01
GRAIN_CUT = 0.38                                 # v0.37.80: how far from the scan's ink (0) to its paper (1), in Lab L, a pixel still counts as ink
GRAIN_SPECK = 24.0                               # ... a light mark inside black that is shorter than this (px on an 1800 px page) is a speck of bare paper; a longer one is drawn (a strand of hair, a fold)
GRAIN_DARK = (0.28, 0.33)                        # ... how light a black area is as a whole, on the same scale: surely solid ... a dot screen, too much paper between its dots
GRAIN_NEAR = 0.33                                # ... and how light the surroundings of a spot in it may be (the edge of a dark coat beside a black one is not filled)
GRAIN_COLOUR = 10.0                              # ... a spot whose surroundings still have this much colour in the RESULT (Lab chroma) is a dark blue dress or a purple coat, not black ink
GRAIN_AREA = 600.0                               # ... the smallest black area looked at (px on an 1800 px page)
GRAIN_SOLID = 0.12                               # ... the blackest areas of the page, which show how warm its own black ink scanned
GRAIN_KEEP = 0.25                                # ... share of its lightness above the black that a speck keeps (some grain stays: it is print, not paint)
GRAIN_WARM = (3.5, 5.0)                          # ... this much yellower in the scan (Lab b) than a quarter of its paper's own yellow: still black ink ... surely printed brown
BROWN_RED = (1.0, 3.0)                           # ... printed brown is red as well (Lab a): less is a black beside green or an olive ... surely
BROWN_DARK = (0.42, 0.52)                        # ... dark brown print as a whole, on the scale above ... too light (lettering on tan paper, a screen of brown dots)
BROWN_GAIN = 0.55                                # ... share of its scanned colour it gets back (the colour steps after this one strengthen it)


def fill_black_grain(rgb: np.ndarray, ref: np.ndarray, strength: float = 1.0):
    """v0.37.80 (Girls' Love Stories 75, page 15: 'Colour washed out', the black suits came out a speckled grey and the brown hair plain grey). Dry printing leaves specks of bare paper in solid
    black ink. In the scan they are dim; taking the paper's tint out lights them up, and Deep black ink passes over them because each speck by itself is not dark. The solid black areas are found
    in the SCAN (`ref`, in the result's geometry) and judged one by one, each as a whole; the specks in them are taken down close to the black around them. Marks longer than a speck, dot
    screens, dark colours and thin lines are left alone. Dark print that scanned brown gets some of the brown back that went out with the paper's tint. Asked on pale tan paper only: there black ink
    scans without any yellow, so brown can be told from black, and only on a page printed in colour: in an engraving or a wash drawing the light between the black is shading (yellowed newsprint has even_black_level). Nothing gets lighter. Returns (image, share of the page filled, share given its brown back)."""
    if strength <= 0 or rgb.ndim != 3 or ref is None or ref.shape[:2] != rgb.shape[:2] or min(rgb.shape[:2]) < 300:
        return rgb, 0.0, 0.0
    small = cv2.cvtColor(np.ascontiguousarray(rgb[::4, ::4], np.float32), cv2.COLOR_RGB2LAB)
    if float((cv2.blur(np.hypot(small[..., 1], small[..., 2]), (3, 3)) > GRAIN_PAGE[0]).mean()) < GRAIN_PAGE[1]:
        return rgb, 0.0, 0.0                                                                  # (black and white: what is between its black is shading, not specks)
    sc = max(rgb.shape[:2]) / 1800.0
    s = min(float(strength), 1.0)
    ell = lambda d: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(2, int(round(d * sc))) + 1,) * 2)
    ramp = lambda v, lo_hi: np.clip((v - lo_hi[0]) / (lo_hi[1] - lo_hi[0]), 0, 1)
    r0 = cv2.cvtColor(np.ascontiguousarray(ref, np.float32), cv2.COLOR_RGB2LAB)
    L0 = cv2.GaussianBlur(r0[..., 0], (0, 0), max(0.7, 1.0 * sc))
    ink, paper = (float(v) for v in np.percentile(L0[::3, ::3], (3, 80)))
    if ink > 45 or paper - ink < 25:
        return rgb, 0.0, 0.0
    warm0 = 0.25 * float(np.median(r0[::3, ::3, 2][L0[::3, ::3] >= paper]))                  # (the little of the paper's yellow that shows through black ink)
    cs = cv2.GaussianBlur(r0, (0, 0), max(2.0, 4.0 * sc))
    light = (cs[..., 0] - ink) / (paper - ink)
    solid = light[::3, ::3] < GRAIN_SOLID
    if solid.any():
        warm0 = max(warm0, float(np.median(cs[::3, ::3, 2][solid])))                          # (a scan whose blackest ink is warm itself: brown is what is warmer than that)
    dark = (L0 < ink + GRAIN_CUT * (paper - ink)).astype(np.uint8)
    dark0 = dark.astype(np.float32)
    _n, marks, st, _c = cv2.connectedComponentsWithStats(1 - dark, connectivity=8)
    small = np.maximum(st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_HEIGHT]) <= max(6.0, GRAIN_SPECK * sc)
    small[0] = False
    filled = (small[marks] | (dark > 0)).astype(np.uint8) & cv2.dilate((light <= GRAIN_NEAR).astype(np.uint8), ell(5))
    f = np.ascontiguousarray(rgb, np.float32)
    lab = cv2.cvtColor(f, cv2.COLOR_RGB2LAB)
    L = lab[..., 0]
    tint = cv2.GaussianBlur(lab[..., 1:], (0, 0), max(2.0, 4.0 * sc))
    filled &= (np.hypot(tint[..., 0], tint[..., 1]) < GRAIN_COLOUR).astype(np.uint8)
    filled &= (cs[..., 2] - warm0 < GRAIN_WARM[1]).astype(np.uint8)                           # (brown hair in front of a black bridge: two areas)
    area = cv2.morphologyEx(filled, cv2.MORPH_OPEN, ell(4.5))                                 # (each area up to its own edge, without thin lines)
    n, which, st, _c = cv2.connectedComponentsWithStats(area, connectivity=4)
    fill = np.zeros(n, np.float32)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < GRAIN_AREA * sc * sc:
            continue
        x, y, w_, h_ = st[i, :4]
        box = (slice(y, y + h_), slice(x, x + w_))
        here = which[box] == i
        fill[i] = (1.0 - ramp(float(np.median(light[box][here])), GRAIN_DARK)) * (1.0 - ramp(float(np.median(cs[box][..., 2][here])) - warm0, GRAIN_WARM))
    w = cv2.GaussianBlur(fill[which], (0, 0), 0.6) * filled * s
    share = cv2.GaussianBlur(dark0, (0, 0), max(2.0, 4.0 * sc)) + 1e-3
    own = [cv2.GaussianBlur(r0[..., i] * dark0, (0, 0), max(2.0, 4.0 * sc)) / share for i in (1, 2)]   # (the colour of the dark print by itself: a black line beside an orange table is black)
    bw = ramp(own[1] - warm0, GRAIN_WARM) * ramp(own[0], BROWN_RED) * (1.0 - ramp(light, BROWN_DARK)) * (1.0 - ramp(L, (60.0, 80.0))) * (1.0 - w) * s
    bw = cv2.GaussianBlur(bw.astype(np.float32), (0, 0), max(0.7, 1.0 * sc))
    L1 = L + (np.minimum(L, 8.0 + GRAIN_KEEP * np.maximum(L - 8.0, 0.0)) - L) * w
    k = 1.0 - 0.7 * w
    a1, b1 = (lab[..., i] * k + np.maximum(BROWN_GAIN * np.maximum(cs[..., i], 0.0) - lab[..., i] * k, 0.0) * bw for i in (1, 2))
    out = np.clip(cv2.cvtColor(np.stack([L1, a1, b1], -1).astype(np.float32), cv2.COLOR_LAB2RGB), 0, 1).astype(rgb.dtype)
    moved = _cmax(np.abs(out.astype(np.float32) - f)) > 0.02
    return out, float((moved & (w > bw)).mean()), float((moved & (bw >= w)).mean())

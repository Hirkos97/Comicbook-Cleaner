"""Evening out: colours inside one outline, a tinted block, black, pale areas, and the density of the ink."""
from __future__ import annotations

import cv2
import numpy as np

from cleaning.basics import _page_paper_lab
from cleaning.paper import PAPER_AGED_C

# ==== the code ====


# v0.36.40 'loosened art rule': what was relaxed (name, strict value, now) - one list so the tests, the README and the report all say the same thing.
FREEDOM_LOG = (
    ("colour blend", "none: ageing blotches inside an outlined area stayed", "the part of a blotch BEYOND soft shading (4 L / 1.2 colour units, kept as printed; v0.36.41) is evened inside each smooth area, at most 16 Lab units, not within 6 px of an outline; black ink / paper / white balloons untouched"),
    ("smudge removal", "none: dotted streaks and balloon smears stayed", "grey smudges outside the art and smears in white balloons painted as paper / balloon white; v0.36.41: also tiny dirt specks (black / grey / brown, 48 px or less at 2048 px) outside the art, never page numbers, full stops, small print, printed colour or anything joined to the art"),
    ("centring", "none: the art stayed where the scan had it", "the wider empty margin is trimmed down to the narrower one so the art sits in the middle; the page only ever gets smaller (v0.36.41: no padding, no shifting)"),
    ("restored colour headroom", "+2 Lab chroma above the original", "+8 Lab chroma above the original on inside pages with a clean scan (noise 3.5 or less); a noisy scan (6 or more) keeps +2, in between a smooth mix (v0.36.41); a cover keeps +2: the approved Parade cover must not change"),
    ("flesh-area protection (enrich_colour)", "a flesh tone got half the lift only where a single pixel was flesh-coloured (halftone faces went red)", "a flesh-coloured AREA (halftone face) gets 85% less lift and deepening: inside pages only, a cover keeps the old enrichment"),
    ("tape smudge", "dL 6, db 3, far 30, max_off 6, max box 25% of the page", "UNCHANGED (0.36.40 loosened it to dL 4, db 2, far 40, max_off 10, 40% of the page; put back in 0.36.41: it over-filled)"),
    ("white-dot fill", "dot 0.65% of the page, ring 80% coloured, ink 12%, crowd 5%", "UNCHANGED (0.36.40 loosened it to dot 0.9%, ring 70%, ink 18%, crowd 7%; put back in 0.36.41: it filled stray highlights)"),
    ("enrichment on vivid pages (vivid_scale)", "cut to 10% once 30-45% of the page is strong colour", "inside pages: cut to 30% once 35-55% of the page is strong colour (a cover keeps 10% / 30-45%: the clean, vivid Round-Up cover must stay as scanned)"),
    ("colour chroma cap (RECOVER_CHROMA_CAP)", "75 Lab chroma", "85 Lab chroma"),
    ("black point (BLACK_ANCHOR_MAX / _FAINT)", "shift at most 0.22, lettering believed black up to 0.55", "shift at most 0.26, believed black up to 0.60 on a clean scan; a noisy scan keeps 0.22 / 0.55, in between a smooth mix (v0.36.41: a deeper black point lifts grain too)"),
    ("already-clean page (clean_page)", "black core <= 0.12 and own black <= 0.012 counted as clean", "black core <= 0.10 and own black <= 0.010 (slightly lifted blacks now get the tonal steps)"),
    ("trim depth (TRIM_MAX_FRAC)", "12% of a side", "UNCHANGED (0.36.40 allowed 15%; put back in 0.36.41: it cut into worn edges)"),
    ("pale-strip trim (STRIP_EDGE_MIN / HOLD_LINE)", "the picture must start along one line at 50% of the side", "UNCHANGED (0.36.40 allowed 42%; put back in 0.36.41)"),
    ("printed tint block", "none: ageing left some of a yellow tint block lime and some cream", "evened to the block's own tint, read from the original (pale yellowish paper only)"),
    ("face tone (balance_faces; v0.36.43)", "none: one face on a page could come out redder than the others", "a face more than 5 chroma units above the page's typical flesh gives back 60% of the excess (at most 12, never below chroma 14); chroma only (hue, lightness, shading, linework and black stay); fewer than 3 faces or a differently lit face: untouched; inside pages with the blend on, never a cover"),
    ("neutral black (neutralise_darks; v0.36.43)", "none: the dark, warm-neutral ink of an aged page came out blue after the paper step", "the cast comes out of dark ink whose ORIGINAL was a warm or neutral dark (chroma 24 or less, more on yellowed paper); lightness unchanged; blue / green / purple / brown inks, light colours and covers untouched"),
    ("small print (smudge step; v0.36.43)", "0.36.40 / 0.36.41 painted grey small print outside the art out as dirt", "a LINE of at least 5 letter-sized pieces of clear ink, long and low, is protected; dotted streaks, diagonal streaks of dots and blots are still removed"),
    ("slanted edge line (_slant_line; v0.36.43)", "a straight cut left the far end of a line that the straightening had turned", "a line along at least 30% of a side, 1.5x more of the side than any straight line, within 6% of the page from the edge, with paper behind it and no ink or colour in front of it, is cut along its own track; a printed frame is straight and is left alone"),
)
# What was NOT relaxed (the safety floor): the fidelity check (lines and lettering must still match the original), black ink / lettering are never recoloured by the blend or the smudge
# steps, the page is never made larger (centring only trims empty paper), no new art is drawn (only fills from the colour around), colour never clips, and a page whose art changed a lot is flagged for review.
SAFETY_FLOOR = (
    "fidelity check: lettering and line structure must still match the original (edge correlation >= 0.80)",
    "black ink, lettering and strong colour are never repainted by the blend or smudge steps",
    "no colour moves by more than 16 Lab units in the blend; chroma never past the ink cap",
    "no new art is drawn: fills come from the colour or paper around the mark",
    "an inside page is never larger than 0.36.39 made it: centring only trims empty paper, never pads or shifts (v0.36.41)",
    "a page where the stronger steps moved more than 10% of the printed art clearly (or 3 Lab units on average) is flagged 'Check this page'",
    "a face is only ever moved in chroma (never in lightness, hue, shading or linework), by at most 12 units, never below chroma 14, and never when the page has fewer than 3 faces or the face is lit differently (v0.36.43)",
)
BLEND_SEG_SIGMA = 4.0          # v0.36.40: the page is cut into smooth areas of flat colour (printed fills, faces, skies) on a lightly blurred copy ...
BLEND_EDGE = 1.1               # ... a step in colour steeper than this (Lab units per pixel) or black ink is the edge of an area
BLEND_MIN_AREA = 0.0005        # an area smaller than this share of the page is left as printed (hatching gaps, specks)
BLEND_FIELD_SIGMA = 6.0        # the colour is judged at this scale (px at 2048 px): above the halftone dots, below a blotch of ageing
BLEND_TARGET_SIGMA = 60.0      # ... and pulled toward the area's colour at this (much larger) scale: ageing gradients and blotches go, printed edges and halftone stay
BLEND_MAX_DL = 16.0            # no colour is moved by more than this (Lab L) or this (Lab a / b): a hard limit on how far the art can change
BLEND_MAX_DAB = 16.0
BLEND_BLACK_L = 34.0           # black ink (and its soft edge) is never touched
BLEND_PAPER_DE = 7.0           # an area whose colour is this close (Lab) to the page's paper is paper or a white balloon: the paper / smudge steps handle it, not this one
BLEND_WHITE = (90.0, 14.0)     # (when the paper colour cannot be read: an area this light and colourless is taken for paper)
BLEND_MAX_AREAS = 90           # the largest areas only
BLEND_KEEP_L = 4.0             # v0.36.41 'do not flatten soft shading inside outlined areas': a difference of up to this (Lab L) between the colour at the scale of a blotch and at the scale of the
                               # whole area is soft shading (an airbrushed fade, a shaded cheek, a fold) and is left exactly as printed; only what lies BEYOND it (a stain, a face paler on one side) is evened
BLEND_KEEP_AB = 1.2            # ... and the same for the colour itself (Lab a / b): hue and richness shading is kept, an off-colour patch is not
BLEND_EDGE_FADE = 6.0          # ... and the evening fades in over this many px (at 2048 px) from the edge of an area: the shading beside an outline belongs to the drawing


def blend_colour(img: np.ndarray, amount: float = 1.0):
    """v0.36.40: 'Can you also better blend colors (for example the face issue)'. Old comics print FLAT colour inside black outlines, so a patch that is lighter, darker or
    off-hue inside ONE outlined area (a face paler on one side, a blotch of ageing in a sky) is the page's age, not the artist's drawing. Each smooth area of colour (bounded by black ink
    and by steep colour edges) is evened out: its colour at the scale of a blotch is pulled toward its colour at the scale of the whole area, while the halftone dots, the linework and the
    edges between areas (all finer or sharper) are kept. Black ink, paper and white balloons are not touched, and nothing moves by more than BLEND_MAX_DL / BLEND_MAX_DAB.
    `amount` scales the change (0 = nothing). Returns (image, info) with info {areas, share (of the page moved by more than 2 Lab units), mean (Lab units, over those areas)}."""
    info = {"areas": 0, "share": 0.0, "mean": 0.0}
    h, w = img.shape[:2]
    if amount <= 0.0 or min(h, w) < 200:
        return img, info
    f = np.ascontiguousarray(img, dtype=np.float32)
    sc = max(h, w) / 2048.0
    lab = cv2.cvtColor(f, cv2.COLOR_RGB2LAB)
    low = cv2.GaussianBlur(lab, (0, 0), BLEND_SEG_SIGMA * max(sc, 0.5))
    gx = cv2.Sobel(low, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(low, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    grad = np.sqrt((gx * gx + gy * gy).sum(-1))
    black = cv2.dilate((cv2.GaussianBlur(lab[..., 0], (0, 0), 1.0) < BLEND_BLACK_L).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    ok = ((grad < BLEND_EDGE) & ~black).astype(np.uint8)
    ok = cv2.morphologyEx(ok, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lbl, st, _c = cv2.connectedComponentsWithStats(ok, connectivity=4)
    if n < 2:
        return img, info
    min_area = max(400, int(BLEND_MIN_AREA * h * w))
    order = [i for i in np.argsort(-st[1:, cv2.CC_STAT_AREA]) + 1 if st[i, cv2.CC_STAT_AREA] >= min_area][:BLEND_MAX_AREAS]
    if not order:
        return img, info
    P = _page_paper_lab(f)
    fs, ts = BLEND_FIELD_SIGMA * sc, BLEND_TARGET_SIGMA * sc
    pad = int(ts * 2)
    shift = np.zeros_like(lab)
    wgt = np.zeros((h, w), np.float32)
    used = 0
    for i in order:
        x, y, bw, bh = int(st[i, 0]), int(st[i, 1]), int(st[i, 2]), int(st[i, 3])
        x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(w, x + bw + pad), min(h, y + bh + pad)
        m = (lbl[y0:y1, x0:x1] == i).astype(np.float32)
        sub = lab[y0:y1, x0:x1]
        mp = m > 0
        medL, medC = float(np.median(sub[..., 0][mp])), float(np.median(np.hypot(sub[..., 1][mp], sub[..., 2][mp])))
        if P is not None:
            if float(np.linalg.norm(np.array([medL, float(np.median(sub[..., 1][mp])), float(np.median(sub[..., 2][mp]))], np.float32) - P)) < BLEND_PAPER_DE:
                continue                                                   # paper or a white balloon: the paper / smudge steps handle it
        elif medL >= BLEND_WHITE[0] and medC <= BLEND_WHITE[1]:
            continue

        def mblur(sg):
            den = cv2.GaussianBlur(m, (0, 0), sg)
            num = np.stack([cv2.GaussianBlur(sub[..., c] * m, (0, 0), sg) for c in range(3)], -1)
            return num / np.maximum(den, 1e-3)[..., None], den

        F, den = mblur(fs)
        T, _d2 = mblur(ts)
        d = T - F
        for ci, keep in enumerate((BLEND_KEEP_L, BLEND_KEEP_AB, BLEND_KEEP_AB)):          # soft shading stays: only the part of a difference beyond the keep-band is evened
            dc = d[..., ci]
            d[..., ci] = np.sign(dc) * np.maximum(np.abs(dc) - keep, 0.0)
        d[..., 0] = np.clip(d[..., 0], -BLEND_MAX_DL, BLEND_MAX_DL)
        d[..., 1] = np.clip(d[..., 1], -BLEND_MAX_DAB, BLEND_MAX_DAB)
        d[..., 2] = np.clip(d[..., 2], -BLEND_MAX_DAB, BLEND_MAX_DAB)
        fade = np.clip(cv2.distanceTransform(mp.astype(np.uint8), cv2.DIST_L2, 3) / max(BLEND_EDGE_FADE * sc, 1.0), 0.0, 1.0)
        conf = np.clip(den / 0.25, 0.0, 1.0) * fade
        shift[y0:y1, x0:x1] += d * (conf * m)[..., None]
        wgt[y0:y1, x0:x1] += m
        used += 1
    if used == 0:
        return img, info
    shift /= np.maximum(wgt, 1.0)[..., None]
    shift *= float(amount)
    out = np.clip(cv2.cvtColor(lab + shift, cv2.COLOR_LAB2RGB), 0.0, 1.0)
    mag = np.sqrt((shift * shift).sum(-1))
    moved = mag > 2.0
    info["areas"] = used
    info["share"] = float(moved.mean())
    info["mean"] = float(mag[moved].mean()) if moved.any() else 0.0
    return out.astype(img.dtype), info


TINT_MIN_SHARE = 0.06          # v0.36.40: a printed tint block (the yellow behind a letters column) must cover at least this share of the page ...
TINT_MAX_SHARE = 0.85          # ... and not more than this (that is the whole paper, not a block)
TINT_DIST = 3.5                # its colour (Lab a, b, in the ORIGINAL, judged at a large scale) must differ from the page margin's by more than this
TINT_SIGMA = 25.0              # px at 2048: the scale at which the original's tint is read
TINT_MAX_SHIFT = 30.0          # most any colour moves (Lab units): pale tinted paper only, so a big move is a lime patch back to the block's own tint
TINT_CORE = 0.8                # ... and only the part at least this share of the block's median colour distance counts as the block
TINT_GAIN_A = 0.3              # (the a channel of the original's block-minus-margin is mostly the ageing of the paper under the tint, so it counts for less)
TINT_GAIN = 3.4                # the tint the original shows (block minus margin) is a little stronger in the result: ageing faded it
TINT_MIN_DB = 1.0              # the block must be YELLOWER (Lab b) than the page margin by at least this in the original: a bluish or neutral block is a picture, not a tint on paper


TINT_RAGGED = 0.85             # v0.37.57: a block that fills less than this share of the rectangle round it is only a part of the printed block ...
TINT_WHOLE = 0.90              # ... when the weaker tint joined to it makes a rectangle filled at least this well


def _whole_tint_block(core, weak, sc):
    """v0.37.57 'The page color is incorrect' (Crime Must Pay the Penalty 040, a text page): the tint had faded a little toward the top right, so only the strongly
    tinted part counted as the block: that became yellow and the rest of it cream. A tint block is printed with straight sides: when the strong part is
    ragged and the weaker tint of the same page, joined to it, is a clean rectangle, that is the block. (A strong part that is a clean shape already is
    kept: what is joined to it then is a fringe, a banner above it or paper beside it.)"""
    def sides(m):                                                      # the rectangle: the rows and columns the shape fills for the most part
        ys, xs = np.flatnonzero(m.any(axis=1)), np.flatnonzero(m.any(axis=0))
        if not len(ys):
            return (0, 0, 0, 0), 0.0
        m = m[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1]
        r, c = np.flatnonzero(m.mean(axis=1) > 0.5), np.flatnonzero(m.mean(axis=0) > 0.5)
        if not len(r) or not len(c):
            return (0, 0, 0, 0), 0.0
        box = (ys[0] + r[0], ys[0] + r[-1] + 1, xs[0] + c[0], xs[0] + c[-1] + 1)
        return box, float(m[r[0]:r[-1] + 1, c[0]:c[-1] + 1].mean())
    ys, xs = np.flatnonzero(core.any(axis=1)), np.flatnonzero(core.any(axis=0))
    if not len(ys) or float(core[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1].mean()) >= TINT_RAGGED:
        return core
    k = int(15 * sc) | 1
    m = cv2.morphologyEx((weak | (core > 0)).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2 * k + 1, 2 * k + 1), np.uint8))
    _n, lbl = cv2.connectedComponents(m, connectivity=4)
    hit = lbl[(core > 0) & (lbl > 0)]
    if not hit.size:
        return core
    shape = lbl == int(np.bincount(hit).argmax())
    (y0, y1, x0, x1), full = sides(shape)
    if full < TINT_WHOLE or float(core[y0:y1, x0:x1].sum()) < 0.9 * float(core.sum()):
        return core
    ch, cw = max(1, (y1 - y0) // 10), max(1, (x1 - x0) // 10)          # a rectangle has its corners, at most one of them too faint to see (a round balloon or a sun has none)
    if sorted(float(shape[ys_, xs_].mean()) for ys_ in (slice(y0, y0 + ch), slice(y1 - ch, y1)) for xs_ in (slice(x0, x0 + cw), slice(x1 - cw, x1)))[1] < 0.5:
        return core
    whole = np.zeros_like(core)
    whole[y0:y1, x0:x1] = 1                                            # (its sides are straight, also where the tint is too faint to follow)
    return whole


def even_tint_block(out: np.ndarray, ref: np.ndarray, amount: float = 1.0):
    """v0.36.40: 'The yellow is partially removed with the aging stains' (a letters column printed on a yellow tint: the ORIGINAL shows one even yellow block, the cleaned page had lime in
    some patches and cream in others because the ageing under the tint was uneven). The block is found in the ORIGINAL (paper-coloured pixels whose a / b, read at a large scale, differ from the
    page margin's), and inside it the cleaned page's pale yellow-green paper colour is evened to the block's own median colour. Ink, lettering and any colour that is not pale yellowish paper are
    not touched. Returns (image, share of the page evened)."""
    h, w = out.shape[:2]
    if amount <= 0.0 or ref is None or ref.shape != out.shape or min(h, w) < 300:
        return out, 0.0
    sc = max(h, w) / 2048.0
    lo = cv2.cvtColor(np.ascontiguousarray(ref, dtype=np.float32), cv2.COLOR_RGB2LAB)
    Lo, Co = lo[..., 0], np.hypot(lo[..., 1], lo[..., 2])
    paper = ((Lo > np.percentile(Lo, 45)) & (Co < 45.0)).astype(np.float32)
    sg = TINT_SIGMA * sc
    den = cv2.GaussianBlur(paper, (0, 0), sg)
    ab = np.stack([cv2.GaussianBlur(lo[..., c] * paper, (0, 0), sg) for c in (1, 2)], -1) / np.maximum(den, 1e-3)[..., None]
    mx, my = max(4, int(0.04 * w)), max(4, int(0.04 * h))
    rim = np.zeros((h, w), bool)
    rim[:my, :] = rim[-my:, :] = True
    rim[:, :mx] = rim[:, -mx:] = True
    rim &= den > 0.2
    if int(rim.sum()) < 500:
        return out, 0.0
    marg = np.median(ab[rim], axis=0)
    dist = np.linalg.norm(ab - marg[None, None, :], axis=-1)
    blk = ((dist > TINT_DIST) & (den > 0.2)).astype(np.uint8)
    if int(blk.sum()) > 0:                                                  # a block is its strongly tinted core: the fringe (a banner above it, paper beside it) is not
        blk = ((dist > max(TINT_DIST, TINT_CORE * float(np.median(dist[blk > 0])))) & (den > 0.2)).astype(np.uint8)
    blk = cv2.morphologyEx(blk, cv2.MORPH_OPEN, np.ones((int(15 * sc) | 1, int(15 * sc) | 1), np.uint8))
    n, lbl, st, _c = cv2.connectedComponentsWithStats(blk, connectivity=8)
    if n < 2:
        return out, 0.0
    big = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    share = float(st[big, cv2.CC_STAT_AREA]) / float(h * w)
    if not (TINT_MIN_SHARE <= share <= TINT_MAX_SHARE):
        return out, 0.0
    mask = _whole_tint_block((lbl == big).astype(np.uint8), (dist > TINT_DIST) & (den > 0.2) & (ab[..., 1] - marg[1] > TINT_MIN_DB), sc)
    if not float(mask.mean()) <= TINT_MAX_SHARE:
        mask = (lbl == big).astype(np.uint8)
    cnts, _h = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, cnts, -1, 1, thickness=-1)
    wblk = cv2.GaussianBlur(filled.astype(np.float32), (0, 0), 12.0 * sc)
    lc = cv2.cvtColor(np.ascontiguousarray(out, dtype=np.float32), cv2.COLOR_RGB2LAB)
    L, a, b = lc[..., 0], lc[..., 1], lc[..., 2]
    C = np.hypot(a, b)
    hue = np.degrees(np.arctan2(b, a)) % 360.0
    pale = np.clip((L - 60.0) / 20.0, 0.0, 1.0) * (C < 40.0) * ((hue >= 70.0) & (hue <= 135.0))        # pale yellowish paper only (soft toward ink)
    sel = (pale > 0.99) & (filled > 0)
    if int(sel.sum()) < 2000:
        return out, 0.0
    # The block's colour is the page's own paper colour plus what the ORIGINAL's tint added to its aged paper (block minus margin, read at a large scale), a little stronger (it is faded):
    # not the median of what the cleaning left, which is half cream where ageing had taken the tint away.
    P = _page_paper_lab(out)
    bm = filled > 0
    blk_ab = np.median(ab[bm & (den > 0.2)], axis=0)
    if float(blk_ab[1] - marg[1]) < TINT_MIN_DB:
        return out, 0.0                                                      # (a bluish / neutral area, e.g. the pale blue ground of a blue-ink ad, is not a yellow tint block)
    blk_L = float(np.median(cv2.GaussianBlur(Lo * paper, (0, 0), sg)[bm] / np.maximum(den[bm], 1e-3)))
    rim_L = float(np.median((cv2.GaussianBlur(Lo * paper, (0, 0), sg) / np.maximum(den, 1e-3))[rim]))
    if P is None:
        P = np.array([np.median(L[sel]), np.median(a[sel]), np.median(b[sel])], np.float32)
    target = np.array([float(P[0]) + 0.5 * TINT_GAIN * (blk_L - rim_L), float(P[1]) + TINT_GAIN_A * (blk_ab[0] - marg[0]), float(P[2]) + TINT_GAIN * (blk_ab[1] - marg[1])], np.float32)
    target[0] = float(np.clip(target[0], P[0] - 6.0, P[0] + 2.0))
    pm = pale.astype(np.float32)
    f1 = max(2.0, 6.0 * sc)
    dn = cv2.GaussianBlur(pm, (0, 0), f1)
    F = np.stack([cv2.GaussianBlur(lc[..., c] * pm, (0, 0), f1) for c in range(3)], -1) / np.maximum(dn, 1e-3)[..., None]
    d = target[None, None, :] - F
    d[..., 0] = np.clip(d[..., 0], -TINT_MAX_SHIFT, TINT_MAX_SHIFT)
    d[..., 1] = np.clip(d[..., 1], -TINT_MAX_SHIFT, TINT_MAX_SHIFT)
    d[..., 2] = np.clip(d[..., 2], -TINT_MAX_SHIFT, TINT_MAX_SHIFT)
    wgt = (wblk * pm * np.clip(dn / 0.3, 0.0, 1.0)) * float(amount)
    res = lc + d * wgt[..., None]
    out2 = np.clip(cv2.cvtColor(res, cv2.COLOR_LAB2RGB), 0.0, 1.0).astype(out.dtype)
    return out2, float((wgt > 0.3).mean())


PALE_WORK = 1000               # v0.36.82 'skin colours are splotchy and inconsistent' (Willie Williams): outlined areas are found at this size (px, long side) ...
PALE_SEG_SIGMA = 1.5          # ... on the ORIGINAL blurred this much (merges the halftone of a face into one smooth area)
PALE_EDGE = 2.2               # a step in the original's colour steeper than this (Lab per work px) or black ink is the edge of an area
PALE_INK_L = 22.0             # ink: this much darker (Lab L) than the paper
PALE_MIN_AREA = 0.0003        # an area from this share of the page ...
PALE_MAX_AREA = 0.12          # ... to this (larger: a ground the paper steps handle)
PALE_PAPER_DE = 2.5           # an area this close (Lab, in the original) to the paper is bare paper: left to the paper steps
PALE_MAX_DE = 24.0            # an area further from the paper than this (in the original) is strong colour: printed clearly, not at risk
PALE_MAX_L_DROP = 28.0        # ... and so is one this much darker than the paper
PALE_FIELD_SIGMA = 2.5        # the cleaned colour is read at this scale (work px: above the halftone, below a blotch) ...
PALE_THIN_INK = 2             # (work px) a dark line this thin is hatching inside an area, not its outline ...
PALE_JOIN_DE = 5.0            # ... and the cells on either side of it are one area when their original colours are this close (Lab)
PALE_SHADE_SIGMA = 60.0       # (work px) a pale tint that is not skin keeps its colour at this scale (the artist's shading, a glow): only blotches smaller than that are evened
PALE_KEEP_INK_L = 40.0        # at full size, ink (outlines, eyes, lettering) is what is darker than this (Lab L); it is never moved
PALE_SKIN_DETAIL = 0.35       # (late pass) the fine variation left inside skin, as a share of what it was (the face's line work is ink and kept whole)
PALE_SKIN_DETAIL_MAX = 2.0    # ... and never more than this (Lab): blended shading, no lines or dots
PALE_SKIN_INK_L = (22.0, 40.0)  # (late, skin) a pixel this dark (L) is ink and kept; from the upper value it goes with the face (between: partly)
PALE_FLD_MIN_DEN = 0.1        # v0.36.89 (late, skin) a pixel's surrounding colour is read without ink only where at least this share of its surroundings is not ink; with less
                              # (halftone dots the ink step made dark, beside hair) the plain surrounding colour is used: read without ink there it came out near black
                              # (L 7 in a face at 65) and the face got dark brown blotches ('Her face has weird red splotches', Willie Williams 03)
FLAT_MAX_AREA = 0.25          # (late pass, 'colour between the lines like a coloring book') areas up to this share of the page are made flat ...
FLAT_BLACK_DROP = 32.0        # ... except black ink (in the original this much darker than the paper, Lab L)
FLAT_DETAIL = 0.35            # a coloured area's low-contrast mottle is softened to this share of itself ...
FLAT_MAX_SHIFT = 8.0          # (late) a colour area's colour moves at most this far (Lab) toward its area-scale colour: mottle goes, a pale cloud in a green sky is not recoloured (goldenage_050)
FLAT_KEEP_DE = 12.0           # ... fully below half this contrast (Lab), not at all above it (a printed pattern stays)
FLAT_PAPER_KEEP_DE = 18.0     # a balloon's grain goes to the flat paper colour; anything this much darker or more (faint lettering) stays
PALE_BALLOON_NOW_DE = 8.0     # (late) a 'balloon' (paper-coloured in the scan) whose cleaned colour is further than this (Lab) from the cleaned paper is printed colour
PALE_EDGE_PX = 2               # (late) an area within this many work px of the page's edge is left alone
PALE_SMALL_REACH = 10         # (late) a pixel in no area within this many work px of a face, whose colour in the original was within PALE_SMALL_DE of the face's
PALE_SMALL_STEPS = 4          # ... repeated this many times, each step reaching on from the pixels the last one filled
PALE_SMALL_RATIO = 0.7        # ... and was clearly nearer the face's colour than the paper's (a white collar or window frame beside a face stays white)
PALE_SMALL_PAPER_DE = 3.5     # and not the paper's (within this), takes the face's skin colour, keeping its own lightness difference (the shading inside an ear)
PALE_SMALL_DE = 10.0
PALE_SMALL_MAX_SHIFT = 40.0   # ... and may move this far (Lab): the paper step left such a cell paper-white, about 30 L above the face
PALE_MAX_SHIFT = 18.0         # ... and moved to the area's own median colour, never by more than this (Lab units per channel)
PALE_PX_DE = 7.0              # a pixel takes part in full when its ORIGINAL colour is within this of the area's (more: it fades out by PALE_PX_DE again)
PALE_MIN_PATCHY = 2.0         # an area is evened only where its cleaned colour is uneven by more than this (Lab, median distance from its median)
PALE_GAIN_L = 1.0             # its target: the cleaned paper plus the area's own difference from the paper in the ORIGINAL, lightness x this ...
PALE_GAIN_AB = 2.0            # ... and colour x this (ageing faded the tint along with the paper)
PALE_SKIN_DL = (-16.0, -0.5)  # skin, in the ORIGINAL against the paper: a little darker (Lab L) ...
PALE_SKIN_DA = (-1.5, 14.0)   # ... not greener, at most a little redder (Lab a) ...
PALE_SKIN_DB = (-1.0, 8.0)    # ... and not much yellower (Lab b; a pale yellow wall or blonde hair is +12 and more)
PALE_SKIN_DB_LATE = -2.5      # v0.36.89 (late pass) a tint a shade LESS yellow than the yellowed paper, down to this (Lab b), is skin too ... (her arm was -1.2 and kept a pinker,
                              # dotted colour beside her evened face, Willie Williams 03)
PALE_SKIN_EXT_C = 30.0        # ... when its cleaned colour is no stronger than this (Lab chroma): khaki (a soldier's cap and uniform, secrom022_013) measures like faded skin in
                              # the scan but comes out of the colour steps stronger (32 and more; skin 28 and less), and flattened to the flesh colour it lost its khaki
PALE_SKIN_EXT_A = 4.0         # ... and when it is clearly PINKER than the paper (Lab a, in the scan): the skin found this way was +4.7 to +10; a khaki shirt (usfaf011_013) and
                              # pale tan ground (usfaf010_013) a shade less yellow than the paper were +0.1 / -0.2 and turned peach
PALE_SKIN_WARM = 2.5          # ... and warmer than the paper (Lab a + b) by at least this, unless clearly darker (3 L units)
PALE_FLESH_HUE = 62.0         # after the colour steps (late pass) a skin area gets the flesh hue of the Golden Age inks (peach: the page the owner called right had 60 - 63) ...
PALE_FLESH_C = (22.0, 38.0)   # ... at a chroma held between these (its own lightness and shading stay)
PALE_MAX_LIGHTER = 0.5         # a printed tint is ink on the paper, so never lighter than it: an area lighter than the paper by more than this (Lab L) is a word balloon (it aged less)
PALE_BALLOON_AB = 6.0         # ... (a balloon is the paper's own colour, give or take this much Lab a / b; a pale wall lighter than the stained edge paper but clearly greener is a tint)
PALE_MIN_WARM = 1.5           # a pale tint is darker or warmer than the paper: an area bluer than the paper by this (Lab b) and not darker is a word balloon (it yellowed less): left alone


BLACKLEVEL_GRID = (8, 6)       # v0.36.82 'washed out / non-black in key areas': the darkest ink is read in this many regions (rows, columns) ...
BLACKLEVEL_DARK_L = 62.0       # ... from its dark pixels (Lab L under this) ...
BLACKLEVEL_PCT = 5.0           # ... as their 5th percentile, where at least BLACKLEVEL_MIN_SHARE of the region is dark
BLACKLEVEL_MIN_SHARE = 0.01
BLACKLEVEL_REF_PCT = 25.0      # the page's black level: the darker quarter of the regions (the side the scanner lit right)
BLACKLEVEL_MIN_GAP = 2.5       # a region is darkened only where its ink is this much lighter (Lab L) than that ...
BLACKLEVEL_MAX_GAP = 14.0      # ... and never by more than this
BLACKLEVEL_LIGHT = 30.0        # the darkening fades out over this many L units above the region's ink: paper and pale colour are never touched


def even_black_level(rgb: np.ndarray, strength: float = 1.0):
    """v0.36.82 'Page is crooked. Colors on left are washed out including black at the top' / 'images still seem washed out or non-black in key areas' (Willie Williams).
    The scanner's light falls unevenly on the INK as well as on the paper: on page 27 the darkest ink read L 47 down the left side and L 40 on the right (page 13: 51 in
    one column, 41 in another). Lighting evens the paper; the ink kept the difference, so Deep black ink (which takes ink as darker than L 46) left the black on the lit
    side a mottled grey and the colour there looked faded. Here the darkest ink is read region by region, smoothed into a map, and each region's darks are taken down
    to the page's black level (its darker quarter): the full amount at the region's ink, fading to nothing BLACKLEVEL_LIGHT above it, so paper, pale colour and the
    lettering's balloons do not change. Only ever darkens. Returns (image, info {"max": largest move, "share": share of the page moved by more than 2 L})."""
    info = {"max": 0.0, "share": 0.0}
    H, W = rgb.shape[:2]
    if strength <= 0 or rgb.ndim != 3 or min(H, W) < 300:
        return rgb, info
    f = np.ascontiguousarray(rgb, np.float32)
    k = min(1.0, 800.0 / max(H, W))
    sm = cv2.resize(f, (max(8, int(W * k)), max(8, int(H * k))), interpolation=cv2.INTER_AREA)
    Ls = cv2.cvtColor(sm, cv2.COLOR_RGB2LAB)[..., 0]
    h, w = Ls.shape
    R, C = BLACKLEVEL_GRID
    g = np.full((R, C), np.nan, np.float32)
    for r in range(R):
        for c in range(C):
            t = Ls[r * h // R:(r + 1) * h // R, c * w // C:(c + 1) * w // C]
            d = t[t < BLACKLEVEL_DARK_L]
            if d.size >= BLACKLEVEL_MIN_SHARE * t.size and d.size >= 20:
                g[r, c] = np.percentile(d, BLACKLEVEL_PCT)
    ok = ~np.isnan(g)
    if ok.sum() < max(6, 0.35 * R * C):
        return rgb, info
    ref = float(np.percentile(g[ok], BLACKLEVEL_REF_PCT))
    gap = np.where(ok, np.clip(g - ref - BLACKLEVEL_MIN_GAP, 0.0, BLACKLEVEL_MAX_GAP), np.nan)
    if float(np.nanmax(gap)) <= 0.0:
        return rgb, info
    # regions without enough ink take their neighbours' value (a region of paper has no ink to read)
    fill = gap.copy()
    for _ in range(R + C):
        if not np.isnan(fill).any():
            break
        pad = np.pad(fill, 1, constant_values=np.nan)
        nb = np.stack([pad[:-2, 1:-1], pad[2:, 1:-1], pad[1:-1, :-2], pad[1:-1, 2:]], 0)
        with np.errstate(all="ignore"):
            mean_nb = np.nanmean(nb, 0)
        fill = np.where(np.isnan(fill), mean_nb, fill)
    fill = np.nan_to_num(fill, nan=0.0).astype(np.float32)
    flo = np.where(ok, g, ref + fill).astype(np.float32)
    gmap = cv2.GaussianBlur(cv2.resize(fill, (W, H), interpolation=cv2.INTER_CUBIC), (0, 0), max(W, H) / 40.0)
    fmap = cv2.GaussianBlur(cv2.resize(flo, (W, H), interpolation=cv2.INTER_CUBIC), (0, 0), max(W, H) / 40.0)
    lab = cv2.cvtColor(f, cv2.COLOR_RGB2LAB)
    L = lab[..., 0]
    wgt = np.clip((fmap + BLACKLEVEL_LIGHT - L) / BLACKLEVEL_LIGHT, 0.0, 1.0)      # 1 at (and below) the region's ink, 0 from BLACKLEVEL_LIGHT above it
    dL = np.maximum(gmap, 0.0) * wgt * float(min(strength, 1.0))
    newL = np.maximum(L - dL, 0.0)
    sc = np.where(L > 1e-3, newL / np.maximum(L, 1e-3), 1.0)                       # colour scaled with the lightness: a darkened colour keeps its hue
    lab[..., 0] = newL
    lab[..., 1] *= np.clip(0.5 + 0.5 * sc, 0.0, 1.0)
    lab[..., 2] *= np.clip(0.5 + 0.5 * sc, 0.0, 1.0)
    out = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1).astype(rgb.dtype)
    info = {"max": round(float(np.max(gap[ok])), 1), "share": round(float((dL > 2.0).mean()), 4)}
    return out, info


PAPER_TAN_C = 12.0             # v0.37.75: paper with at least this much tint, but less than aged newsprint (PAPER_AGED_C), is pale tan paper

PAPER_TAN_BOOK = 8.0           # ... a page whose tint is within this of its book's typical paper is judged by the book


def _tan_page(rep, profile=None) -> bool:
    """v0.37.75 'Colour washed out or lost' (Girls' Love Stories 75): the page's paper was pale tan before cleaning: tinted, but not yellowed newsprint. Cleaned as part of a book
    (`profile`), the book's typical paper decides, so that pages just either side of a limit do not come out in two looks; a page far from it is judged alone."""
    lab = _hex_lab(rep.get("paper_before")) if rep else None
    if lab is None:
        return False
    c = float(np.hypot(lab[1], lab[2]))
    book = (profile or {}).get("ref")
    if book is not None:
        b = cv2.cvtColor(np.asarray(book, np.float32).reshape(1, 1, 3), cv2.COLOR_RGB2LAB)[0, 0]
        cb = float(np.hypot(b[1], b[2]))
        if abs(cb - c) <= PAPER_TAN_BOOK:
            c = cb
    return PAPER_TAN_C <= c < PAPER_AGED_C


INK_DENSITY_GAIN = 1.22        # v0.36.82 'page 13 still looks washed out' / 'page 08 also looks faded': on yellowed paper the printed colour's distance from the paper (Lab L) x this ...
INK_DENSITY_PAPER_L = 95.0     # ... measured from this (the cleaned paper; the cream is laid on after) ...
INK_DENSITY_C = (8.0, 18.0)    # ... for printed colour (chroma from the first, full from the second: paper, greys and black ink are not touched) ...
INK_DENSITY_L = (22.0, 36.0)   # ... that is not black ink (lightness from the first, full from the second)
INK_DENSITY_SKIN = 0.5         # skin takes this share (light flesh stays light)


def _aged_page(rep) -> bool:
    """The page's paper was yellowed (aged newsprint) before cleaning: its colour chroma at least PAPER_AGED_C."""
    lab = _hex_lab(rep.get("paper_before")) if rep else None
    return lab is not None and float(np.hypot(lab[1], lab[2])) >= PAPER_AGED_C


COLOUR_COVER_SIGMA = 0.006    # v0.36.82 (share of the page's short side): Ink density acts where print covers ...
COLOUR_COVER_DL, COLOUR_COVER_C = 8.0, 14.0   # (print = this much darker than the paper (Lab L), or this much chroma)
COLOUR_COVER_MIN = 0.25       # ... at least this share of the surroundings (fully from twice this). A lone speck of dirt in the margin that it deepened read as
                              # art to the 0.36.39 trim rule, and the page came out a few px larger than 0.36.39 made it (usfaf017_013, usfaf016_013)


def _colour_cover(lab: np.ndarray, paper_L: float) -> np.ndarray:
    """0..1: how much of a pixel's surroundings is print (anything but bare paper: colour, ink lines; `lab` the page in Lab). 1 in the art, 0 for a lone speck on the paper."""
    pr = (((paper_L - lab[..., 0]) > COLOUR_COVER_DL) | (np.hypot(lab[..., 1], lab[..., 2]) > COLOUR_COVER_C)).astype(np.float32)
    sg = max(3.0, COLOUR_COVER_SIGMA * min(lab.shape[:2]))
    cov = cv2.GaussianBlur(pr, (0, 0), sg)
    return np.clip((cov - COLOUR_COVER_MIN) / COLOUR_COVER_MIN, 0.0, 1.0)


def restore_ink_density(rgb: np.ndarray, gain: float = INK_DENSITY_GAIN, skin=None):
    """v0.36.82 'page 13 still looks washed out' (Willie Williams 08, 13). Ageing faded the inks; the paper step only whitened the paper. The colour steps moved the
    page's printed colour back and forth (Lighting's levels deepened it, Newsstand colour lightened it toward its reference inks) and it ended about where it started:
    the colours of page 13 sat at L 65 against L 61 in 0.36.80, which already looked washed out. Here printed colour is made denser: its distance from the paper in
    lightness grows by `gain` (a pale tint a little, a mid-tone more), its colour coordinates are kept, so it reads as more ink, not as a different colour. Paper, greys,
    black ink and lettering (no chroma, or already black) do not change; skin (`skin`: weight 0..1) takes INK_DENSITY_SKIN of it. Returns (image, share moved by 2 L)."""
    if gain <= 1.0 or rgb.ndim != 3:
        return rgb, 0.0
    lab = cv2.cvtColor(np.ascontiguousarray(rgb, np.float32), cv2.COLOR_RGB2LAB)
    L = lab[..., 0]
    C = np.hypot(lab[..., 1], lab[..., 2])
    w = np.clip((C - INK_DENSITY_C[0]) / (INK_DENSITY_C[1] - INK_DENSITY_C[0]), 0, 1) * np.clip((L - INK_DENSITY_L[0]) / (INK_DENSITY_L[1] - INK_DENSITY_L[0]), 0, 1)
    w = cv2.GaussianBlur(w, (0, 0), 1.0)
    if skin is not None:
        w = w * (1.0 - (1.0 - INK_DENSITY_SKIN) * skin)
    w = w * _colour_cover(lab, INK_DENSITY_PAPER_L)                         # in the art only: a lone speck of dirt on the paper stays as it is
    d = np.maximum(INK_DENSITY_PAPER_L - L, 0.0)
    newL = np.clip(L - d * (gain - 1.0) * w, 4.0, 100.0)
    lab[..., 0] = newL
    out = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1).astype(rgb.dtype)
    return out, float(((L - newL) > 2.0).mean())


def _hex_lab(hx):
    """'#D6AF7B' -> Lab (float32), or None."""
    try:
        hx = str(hx).lstrip("#")
        rgb_ = np.array([[[int(hx[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]]], np.float32)
        return cv2.cvtColor(rgb_, cv2.COLOR_RGB2LAB)[0, 0].astype(np.float32)
    except Exception:
        return None


def _join_hatched_cells(lbl, n, st, lo, ink):
    """v0.36.82 ('pant leg lower right is particularly bad'): a hatched area (khaki trousers drawn with fine lines) is cut by its hatching into many small cells, each too
    small to be evened. Cells that touch across a THIN line (PALE_THIN_INK work px or less: hatching, not an outline) and had the same colour in the original (within
    PALE_JOIN_DE) are one area again. A face and its hair, or two different colours, are never joined. Returns (n, labels, stats) like connectedComponentsWithStats."""
    thin = ink & ~(cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_OPEN, np.ones((PALE_THIN_INK + 1, PALE_THIN_INK + 1), np.uint8)) > 0)
    if not thin.any():
        return n, lbl, st
    lf = lbl.astype(np.float32)
    kk = np.ones((2 * PALE_THIN_INK + 1, 2 * PALE_THIN_INK + 1), np.uint8)
    hi = cv2.dilate(lf, kk)
    lo_l = cv2.erode(np.where(lbl > 0, lf, np.float32(1e9)), kk)
    pick = thin & (hi > 0) & (lo_l < 1e9) & (hi != lo_l)
    pairs = np.unique(np.stack([lo_l[pick], hi[pick]], -1).astype(np.int64), axis=0)
    if not len(pairs):
        return n, lbl, st
    cnt = np.bincount(lbl.ravel(), minlength=n).astype(np.float64)
    med = np.zeros((n, 3), np.float32)
    for q in range(3):
        med[:, q] = np.bincount(lbl.ravel(), weights=lo[..., q].ravel().astype(np.float64), minlength=n) / np.maximum(cnt, 1)
    par = np.arange(n)

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    for a_, b_ in pairs:
        if a_ <= 0 or b_ <= 0 or a_ >= n or b_ >= n:
            continue
        if float(np.linalg.norm(med[a_] - med[b_])) <= PALE_JOIN_DE:
            ra, rb = find(a_), find(b_)
            if ra != rb:
                par[max(ra, rb)] = min(ra, rb)
    roots = np.array([find(i) for i in range(n)])
    uniq, newid = np.unique(roots, return_inverse=True)        # (root 0 = background stays 0: label 0's root is 0, the smallest)
    lbl2 = newid[lbl].astype(np.int32)
    n2 = len(uniq)
    st2 = np.zeros((n2, 5), np.int64)
    ys, xs = np.nonzero(lbl2 > 0)
    if len(ys):
        ids = lbl2[ys, xs]
        st2[:, 4] = np.bincount(ids, minlength=n2)
        for col, arr, fn in ((0, xs, np.minimum), (1, ys, np.minimum)):
            v = np.full(n2, 1 << 30, np.int64); fn.at(v, ids, arr); st2[:, col] = v
        x1 = np.full(n2, -1, np.int64); np.maximum.at(x1, ids, xs)
        y1 = np.full(n2, -1, np.int64); np.maximum.at(y1, ids, ys)
        st2[:, 2] = x1 - st2[:, 0] + 1
        st2[:, 3] = y1 - st2[:, 1] + 1
    return n2, lbl2, st2


def even_pale_areas(out: np.ndarray, ref: np.ndarray, amount: float = 1.0, late: bool = False, paper=None, paper_now=None):
    """v0.36.82 'Skin colors are splotchy and inconsistent' / 'washed out' (Willie Williams 04, 08, 10, 13, 15, 27, 28). On yellowed paper a pale printed tint (light
    skin, a pale wall) is barely darker or redder than the paper: in the ORIGINAL a face is one smooth tan area a few Lab units from the paper. The paper step decides paper
    or colour pixel by pixel, so part of a face went white and the rest kept a little tint, and the colour steps after it multiplied that difference into white and
    orange blotches. Here each outlined area is found in the ORIGINAL (black ink and colour steps are its edge; there it is smooth), and an area that is a pale
    tint there (further from the paper than PALE_PAPER_DE, not strong colour) gets ONE colour in the cleaned page: each pixel's colour at the blotch scale is moved to
    the area's median colour, so later steps treat the whole area alike. Halftone and linework (finer than the blotch scale) stay; a pixel whose original colour differs
    from its area's (a highlight, a shadow drawn in) is left as it is. `late` (after the colour steps): the colour steps multiply what grain is left in a pale area
    into blotches again, so the same areas are evened once more, each to its own median colour as it now stands (no target from the original).
    Returns (image, info) with info {"areas", "share"}."""
    info = {"areas": 0, "share": 0.0}
    H, W = out.shape[:2]
    if amount <= 0.0 or ref is None or ref.shape != out.shape or min(H, W) < 300:
        return out, info
    k = min(1.0, PALE_WORK / float(max(H, W)))
    h, w = max(8, int(round(H * k))), max(8, int(round(W * k)))
    rs = lambda x: cv2.resize(np.ascontiguousarray(x, np.float32), (w, h), interpolation=cv2.INTER_AREA)
    lo = cv2.cvtColor(cv2.GaussianBlur(rs(ref), (0, 0), PALE_SEG_SIGMA), cv2.COLOR_RGB2LAB)
    lc = cv2.cvtColor(rs(out), cv2.COLOR_RGB2LAB)
    P = _page_paper_lab(np.ascontiguousarray(ref, np.float32))
    Pc = _page_paper_lab(np.ascontiguousarray(out, np.float32))           # the paper as the cleaned page has it
    if P is None:                                                        # (a page whose edge is damaged or printed: the paper colour the paper step measured)
        P = _hex_lab(paper)
    if Pc is None:
        Pc = _hex_lab(paper_now)
    if P is None or Pc is None:
        return out, info
    gx = cv2.Sobel(lo, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(lo, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    grad = np.sqrt((gx * gx + gy * gy).sum(-1))
    ink = cv2.dilate((lo[..., 0] < P[0] - PALE_INK_L).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    ok = ((grad < PALE_EDGE) & ~ink).astype(np.uint8)
    n, lbl, st, _c = cv2.connectedComponentsWithStats(ok, connectivity=4)
    if n < 2:
        return out, info
    n, lbl, st = _join_hatched_cells(lbl, n, st, lo, ink)
    lo_c = cv2.GaussianBlur(lc, (0, 0), PALE_FIELD_SIGMA)                 # the cleaned colour at the blotch scale (for the area's median)
    shift = np.zeros((h, w, 3), np.float32)
    wgt = np.zeros((h, w), np.float32)
    skinw = np.zeros((h, w), np.float32)
    lim = np.full((h, w), PALE_MAX_SHIFT, np.float32)                       # (late) how far a pixel may move
    colw = np.zeros((h, w), np.float32)                                      # (late) printed colour areas: low-contrast mottle softened
    papw = np.zeros((h, w), np.float32)                                      # (late) balloons and other paper-coloured areas: made one flat paper colour
    Pn = _page_paper_lab(np.ascontiguousarray(out, np.float32)) if late else None
    Pn = Pc if Pn is None else Pn
    used = skins = 0
    for i in range(1, n):
        area = int(st[i, cv2.CC_STAT_AREA])
        if not (PALE_MIN_AREA * h * w <= area <= (FLAT_MAX_AREA if late else PALE_MAX_AREA) * h * w):
            continue
        x, y, bw, bh = (int(v) for v in st[i, :4])
        if late and (x <= PALE_EDGE_PX or y <= PALE_EDGE_PX or x + bw >= w - PALE_EDGE_PX or y + bh >= h - PALE_EDGE_PX):
            continue        # an area reaching the page's edge (the margin, a torn or stained edge) is the paper and edge steps' (a fold there is Corner crease's to find;
                            # evened here, Page sides read the edge as damaged and the page came out trimmed differently, usfaf010_025)
        m = lbl[y:y + bh, x:x + bw] == i
        o = lo[y:y + bh, x:x + bw][m]
        om = np.median(o, axis=0)
        de = float(np.linalg.norm(om - P))
        dd = om - P
        balloon = de < PALE_PAPER_DE or (float(dd[0]) > PALE_MAX_LIGHTER and float(np.hypot(dd[1], dd[2])) < PALE_BALLOON_AB) or (
            float(dd[2]) < -PALE_MIN_WARM and float(dd[0]) > -3.0 and float(np.hypot(dd[1], dd[2])) < PALE_BALLOON_AB)
        c = lo_c[y:y + bh, x:x + bw]
        po = np.linalg.norm(lo[y:y + bh, x:x + bw] - om, axis=-1)
        pw = np.clip((2.0 * PALE_PX_DE - po) / PALE_PX_DE, 0.0, 1.0) * m       # the pixels that belong to the area's colour in the original
        if late and balloon and float(np.linalg.norm(np.median(c[m], axis=0) - Pn)) > PALE_BALLOON_NOW_DE:
            balloon = False                                                  # paper-coloured in the scan, but the colour steps found colour in it (a face printed so faintly it
                                                                             # reads as the paper, goldenage_047): a balloon is still near the paper's colour after them
        if late and (balloon or de > PALE_MAX_DE or float(om[0]) < float(P[0]) - PALE_MAX_L_DROP):
            # v0.36.82 'Word balloons are typically white with letters in it. Other items that have color typically will have color between the lines like a coloring book.'
            if float(om[0]) < float(P[0]) - FLAT_BLACK_DROP:
                continue                                                     # black ink (Deep black ink has it)
            if balloon:
                shift[y:y + bh, x:x + bw][m] = Pn                             # a balloon (or other paper-coloured shape): one flat paper colour
                papw[y:y + bh, x:x + bw] = np.maximum(papw[y:y + bh, x:x + bw], pw)
            else:                                                            # strong printed colour: its own colour at the area scale; the mottle in it is softened below
                mf = m.astype(np.float32)
                den_ = np.maximum(cv2.GaussianBlur(mf, (0, 0), PALE_SHADE_SIGMA), 1e-3)
                T = np.stack([cv2.GaussianBlur(c[..., q] * mf, (0, 0), PALE_SHADE_SIGMA) for q in range(3)], -1) / den_[..., None]
                shift[y:y + bh, x:x + bw][m] = T[m]
                colw[y:y + bh, x:x + bw] = np.maximum(colw[y:y + bh, x:x + bw], pw)
                lim[y:y + bh, x:x + bw][m] = FLAT_MAX_SHIFT
            wgt[y:y + bh, x:x + bw] = np.maximum(wgt[y:y + bh, x:x + bw], pw)
            used += 1
            continue
        if balloon or de > PALE_MAX_DE or float(om[0]) < float(P[0]) - PALE_MAX_L_DROP:
            continue                                                         # (early pass) bare paper, a balloon, or strong colour: not a pale tint
        cm = np.median(c[m], axis=0)
        skin_rest = (PALE_SKIN_DL[0] <= float(dd[0]) <= PALE_SKIN_DL[1] and PALE_SKIN_DA[0] <= float(dd[1]) <= PALE_SKIN_DA[1]
                     and float(dd[2]) <= PALE_SKIN_DB[1] and (float(dd[1] + dd[2]) >= PALE_SKIN_WARM or float(dd[0]) <= -3.0))
        skin = skin_rest and float(dd[2]) >= PALE_SKIN_DB[0]
        if (late and not skin and skin_rest and float(dd[2]) >= PALE_SKIN_DB_LATE and float(dd[1]) >= PALE_SKIN_EXT_A
                and float(np.hypot(cm[1], cm[2])) <= PALE_SKIN_EXT_C):
            skin = True                                                      # (v0.36.89) a shade less yellow than the paper, and not as strong as khaki: skin
        if not late and not skin:
            continue                                                         # the early pass is for skin only (other pale tints are evened after the colour steps; touched early they
                                                                             # changed what the lettering step took for letters beside them)
        if late and skin:                                                    # yellowed newsprint pulled the flesh toward its own yellow: back to the flesh ink's hue
            cc_ = float(np.clip(np.hypot(cm[1], cm[2]), PALE_FLESH_C[0], PALE_FLESH_C[1]))
            hr = np.radians(PALE_FLESH_HUE)
            cm = np.array([cm[0], cc_ * np.cos(hr), cc_ * np.sin(hr)], np.float32)
        tgt = cm if late else Pc + dd * np.array([PALE_GAIN_L, PALE_GAIN_AB, PALE_GAIN_AB], np.float32)   # early: the tint as the original shows it, on the cleaned paper
        if float(np.median(np.linalg.norm(c[m] - np.median(c[m], axis=0), axis=1))) < PALE_MIN_PATCHY and (not skin or float(np.linalg.norm(np.median(c[m], axis=0) - tgt)) < 2.0 * PALE_MIN_PATCHY):
            continue                                                         # already even (and, for skin, already the right colour)
        cm = tgt
        if skin:
            shift[y:y + bh, x:x + bw][m] = cm                                  # skin: ONE colour (applied at full size below)
            if late:
                skinw[y:y + bh, x:x + bw] = np.maximum(skinw[y:y + bh, x:x + bw], pw)
        else:
            # any other pale tint (a wall, a lamp's glow) keeps the shading the artist gave it: its colour at the scale of the whole area (a gradient) is the target, only
            # the blotches go. Flattened to one colour, a glow lost its gradient (and the palm fronds over it changed enough that a balloon beside them lost its lettering).
            mf = m.astype(np.float32)
            den_ = np.maximum(cv2.GaussianBlur(mf, (0, 0), PALE_SHADE_SIGMA), 1e-3)
            # (its own cleaned colour, in both passes: a target from the original made a pale yellow glow paler than the paper step had left it - washed out, the
            # opposite of what was asked)
            T = np.stack([cv2.GaussianBlur(c[..., q] * mf, (0, 0), PALE_SHADE_SIGMA) for q in range(3)], -1) / den_[..., None]
            if float(np.median(np.linalg.norm(c[m] - T[m], axis=1))) < PALE_MIN_PATCHY and not late:
                continue                                                     # smooth (a gradient is not a blotch): left exactly as it is
            shift[y:y + bh, x:x + bw][m] = T[m]
            if late:
                colw[y:y + bh, x:x + bw] = np.maximum(colw[y:y + bh, x:x + bw], pw)
                lim[y:y + bh, x:x + bw][m] = FLAT_MAX_SHIFT
        wgt[y:y + bh, x:x + bw] = np.maximum(wgt[y:y + bh, x:x + bw], pw)
        used += 1
        skins += int(skin)
    if late and skins:
        # v0.36.82 ('the ear in the upper right of page 10'): parts of a face drawn with many lines (an ear, a nostril, the gap between a line and the colour) are not an area
        # of their own (too small, or every pixel is near a line) and kept the paper step's white. A pixel there, within PALE_SMALL_REACH work px of a face, that in the original
        # had about the face's colour (PALE_SMALL_DE) and was not the paper itself (an eye's white, a highlight left unprinted: PALE_SMALL_PAPER_DE) takes the face's skin
        # colour, keeping its own lightness difference from the face (the shading inside an ear).
        small = (st[:, cv2.CC_STAT_AREA] < PALE_MIN_AREA * h * w)
        small[0] = True
        owner = np.where(skinw > 0.5, lbl, 0).astype(np.float32)              # which face a pixel's colour comes from (grows step by step: an ear's rim is farther off)
        omj = np.zeros((n, 3), np.float32)
        tjs = np.zeros((n, 3), np.float32)
        for j in np.unique(owner.astype(np.int64)):
            if j > 0:
                mj = lbl == j
                omj[j] = np.median(lo[mj], axis=0)
                tjs[j] = np.median(shift[mj], axis=0)
        # a small cell is judged by its own median colour (read pixel by pixel, the blur of the outline around a small white collar made its edge pixels look like skin);
        # only pixels in no cell (between lines) by their own
        # (and a cell that stays white - nearer the paper than the face - keeps the thin ring between it and its outline out as well: blurred with the line, that ring read
        # as skin and leaked the face's colour into the collar)
        lo_j = lo.copy()
        reach_all = cv2.dilate(owner, np.ones((2 * PALE_SMALL_REACH * PALE_SMALL_STEPS + 1,) * 2, np.uint8)).astype(np.int64)
        rej = np.zeros((h, w), np.uint8)
        for i in np.unique(lbl[small[lbl] & (lbl > 0) & (reach_all > 0)]):
            x, y, bw, bh = (int(v) for v in st[i, :4])
            m = lbl[y:y + bh, x:x + bw] == i
            med = np.median(lo[y:y + bh, x:x + bw][m], axis=0)
            lo_j[y:y + bh, x:x + bw][m] = med
            j = int(np.bincount(reach_all[y:y + bh, x:x + bw][m]).argmax())
            if j > 0 and (float(np.linalg.norm(med - P)) <= PALE_SMALL_PAPER_DE
                          or float(np.linalg.norm(med - omj[j])) >= PALE_SMALL_RATIO * float(np.linalg.norm(med - P))):
                rej[y:y + bh, x:x + bw][m] = 1
        rej = cv2.dilate(rej, np.ones((5, 5), np.uint8)) > 0
        for _step in range(PALE_SMALL_STEPS):
            near = cv2.dilate(owner, np.ones((2 * PALE_SMALL_REACH + 1,) * 2, np.uint8)).astype(np.int64)
            free = small[lbl] & (wgt <= 0) & (near > 0) & ~rej
            if not free.any():
                break
            jj = near[free]
            lf = lo_j[free]
            dl = lo[free][:, 0] - omj[jj, 0]
            ok_ = ((np.abs(dl) <= PALE_SMALL_DE) & (np.linalg.norm(lf[:, 1:] - omj[jj, 1:], axis=1) <= PALE_SMALL_DE)
                   & (np.linalg.norm(lf - P[None, :], axis=1) > PALE_SMALL_PAPER_DE)
                   & (np.linalg.norm(lf - omj[jj], axis=1) < PALE_SMALL_RATIO * np.linalg.norm(lf - P[None, :], axis=1)))
            if not ok_.any():
                break
            t_ = tjs[jj].copy()
            t_[:, 0] += dl
            ys, xs = np.nonzero(free)
            ys, xs, t_, jj = ys[ok_], xs[ok_], t_[ok_], jj[ok_]
            shift[ys, xs] = t_
            wgt[ys, xs] = 1.0
            skinw[ys, xs] = 1.0
            lim[ys, xs] = PALE_SMALL_MAX_SHIFT
            owner[ys, xs] = jj
    if not used:
        return out, info
    # at FULL size: each pixel's colour at the blotch scale moves to its area's target, so the sharp edge of a blotch goes too (a field worked out at the work size and
    # scaled up left the blotches' outlines); finer detail (halftone dots, linework) rides along unchanged
    wb = cv2.GaussianBlur(wgt, (0, 0), 1.0)
    w_full = np.clip(cv2.resize(wb, (W, H), interpolation=cv2.INTER_LINEAR), 0.0, 1.0)
    t_full = cv2.resize(shift, (W, H), interpolation=cv2.INTER_NEAREST)
    lim_f = cv2.resize(cv2.dilate(lim, np.ones((3, 3), np.uint8)), (W, H), interpolation=cv2.INTER_NEAREST)[..., None]
    labf = cv2.cvtColor(np.ascontiguousarray(out, np.float32), cv2.COLOR_RGB2LAB)
    # ink (lettering, outlines, a face's eyes) is never moved and does not count in the colour it sits in: averaged in, a balloon's letters made its colour read too dark,
    # and the move lightened the letters with it
    r_ = max(1, int(round(1.0 / k)))
    keep = (cv2.dilate((labf[..., 0] < PALE_KEEP_INK_L).astype(np.uint8), np.ones((2 * r_ + 1, 2 * r_ + 1), np.uint8)) == 0).astype(np.float32)   # (dark linework only: once the ink density step deepened the colours, skin at L 63 read as 'ink' against the paper and was left blotchy)
    sg = PALE_FIELD_SIGMA / k
    den = cv2.GaussianBlur(keep, (0, 0), sg)
    fld = np.stack([cv2.GaussianBlur(labf[..., c] * keep, (0, 0), sg) for c in range(3)], -1) / np.maximum(den, 1e-3)[..., None]
    d = np.clip(t_full - fld, -lim_f, lim_f) * (w_full * keep * np.clip(den * 2.0, 0.0, 1.0) * float(amount))[..., None]
    if late and float(skinw.max()) > 0:
        # skin (late pass): the fine variation inside a face (the sharpened edges of old blotches, grain) is softened to PALE_SKIN_DETAIL of itself: 'people do not have
        # splotchy colors on their face. There may be shading but it is blended'. The shading at the area scale stays (it is in the target), ink is never touched.
        sw0 = np.clip(cv2.resize(cv2.GaussianBlur(skinw, (0, 0), 1.0), (W, H), interpolation=cv2.INTER_LINEAR), 0, 1)
        # at the edge of a face's lines the 'keep' ring left a rim of the old yellowed colour ('the ear'): in skin, only the line itself is kept (fully at L 30 and darker,
        # not at all from L 60); the soft edge pixels go with the face
        # v0.36.82 ('smooth them'): only real ink (L PALE_SKIN_INK_L[0] and darker) is kept; a brown speck of dirt or a leftover blotch edge (L 40-50 in a face at 62) goes
        gk = np.clip((labf[..., 0] - PALE_SKIN_INK_L[0]) / float(PALE_SKIN_INK_L[1] - PALE_SKIN_INK_L[0]), 0.0, 1.0)
        sw = sw0 * gk * float(amount)
        # (v0.36.89) where almost everything around is ink, the colour read without ink is not to be trusted (divided by next to nothing): the plain one is used there
        conf = np.clip(den / PALE_FLD_MIN_DEN, 0.0, 1.0)[..., None]
        fld_s = fld * conf + np.stack([cv2.GaussianBlur(labf[..., c], (0, 0), sg) for c in range(3)], -1) * (1.0 - conf)
        d = d * (1.0 - sw0)[..., None] + (np.clip(t_full - fld_s, -lim_f, lim_f) * (w_full * float(amount))[..., None]) * (sw0 * gk)[..., None]
        # what is left of the fine variation is also capped at PALE_SKIN_DETAIL_MAX (Lab): the steps between old blotches showed as wavy lines in a neck, and dirt specks as dots
        dv = labf - fld_s
        dvm = np.sqrt((dv * dv).sum(-1, keepdims=True))
        keep_dv = dv * PALE_SKIN_DETAIL * np.minimum(1.0, PALE_SKIN_DETAIL_MAX / np.maximum(dvm * PALE_SKIN_DETAIL, 1e-3))
        d = d + (keep_dv - dv) * sw[..., None]
    if late and (float(colw.max()) > 0 or float(papw.max()) > 0):
        # colour areas: LOW-contrast variation (ageing mottle, grain) is softened to FLAT_DETAIL of itself; a printed pattern of real contrast (plaid, hatching in colour)
        # is kept. Balloons and paper shapes: what is not ink and not clearly darker (faint letters) goes to the flat paper colour.
        dev = labf - fld
        mag = np.sqrt((dev * dev).sum(-1))
        up = lambda m_: np.clip(cv2.resize(cv2.GaussianBlur(m_, (0, 0), 1.0), (W, H), interpolation=cv2.INTER_LINEAR), 0, 1) * keep * float(amount)
        if float(colw.max()) > 0:
            dmp = (1.0 - FLAT_DETAIL) * np.clip((FLAT_KEEP_DE - mag) / (FLAT_KEEP_DE / 2.0), 0.0, 1.0)
            d = d - dev * (dmp * up(colw))[..., None]
        if float(papw.max()) > 0:
            dmp = np.clip((FLAT_PAPER_KEEP_DE - mag) / (FLAT_PAPER_KEEP_DE / 3.0), 0.0, 1.0)
            d = d - dev * (dmp * up(papw))[..., None]
    res = np.clip(cv2.cvtColor(labf + d, cv2.COLOR_LAB2RGB), 0, 1).astype(out.dtype)
    info = dict(info, areas=used, skin=skins, share=round(float((wb > 0.5).mean()), 4))
    return res, info

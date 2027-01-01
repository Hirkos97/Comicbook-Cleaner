"""Printed colour: bringing back what faded, the inks of a Golden / Silver Age comic, richer colour, skin, highlights, paper tone."""
from __future__ import annotations

import math

import cv2
import numpy as np

from cleaning.basics import _as_float, _box_px, _cmax, _cmin, _hex_to_rgb01
from cleaning.paper import LUMA, PAPER_AGED_C, PAPER_CREAM, hold_photo, paper_field_grid, paper_network, photo_mask
from cleaning.pagekind import PAPER_MODERN_MIN, page_kinds_of

# ==== the code ====


BOOK_TONE_MIN = 3             # v0.37.33 Book match: at least this many of the measured pages are plain paper pages (paper margin, not full bleed / printed ground / digital / cover)
BOOK_TONE_SHARE = 0.6         # ... and at least this share of them agree (vintage paper -> cream, or white stock -> white); otherwise the book is mixed and each page decides
BOOK_TONE_BAND = (0.86, 0.97)  # ... a page follows the book only when its own paper (darkest channel, before cleaning) is in this band: near the line PAPER_MODERN_MIN where a
                               # page's own reading tips either way. Clearly yellowed paper always goes cream, clearly white coated stock (an insert) stays white.


def book_tone_vote(stats: list):
    """v0.37.33 ('I like item 1 but only for books with white pages... some modern books have art that bleeds to the edge'; old paper too: 'Yes, any paper
    border'; 'On automatically'): Shadow 1 came out with pages 9 and 13 white and 4, 18 and 22 cream, because each page's paper read just above or just below
    PAPER_MODERN_MIN (#EFF1EE white, #EFEEEA cream). The book's measured pages vote: 'cream', 'white', or None (too few plain paper pages, or no clear majority)."""
    votes = []
    for st in stats or []:
        pb = _hex_to_rgb01((st or {}).get("pb"))
        if pb is None or list((st or {}).get("kinds") or ["paper"]) != ["paper"]:
            continue
        votes.append(min(pb) < PAPER_MODERN_MIN)
    if len(votes) < BOOK_TONE_MIN:
        return None
    share = sum(votes) / float(len(votes))
    if share >= BOOK_TONE_SHARE:
        return "cream"
    if share <= 1.0 - BOOK_TONE_SHARE:
        return "white"
    return None


def book_tone_for_page(rep: dict, profile, cover: bool = False):
    """v0.37.33: the book's paper tone for this page ('cream' / 'white'), or None when the page decides for itself: no book vote, the page is not a plain paper
    page, or its own paper is clearly yellowed or clearly white (outside BOOK_TONE_BAND)."""
    tone = (profile or {}).get("tone")
    if tone not in ("cream", "white") or cover:
        return None
    pb = _hex_to_rgb01((rep or {}).get("paper_before"))
    if pb is None or page_kinds_of(rep, cover) != ["paper"]:
        return None
    lo, hi = BOOK_TONE_BAND
    return tone if lo <= min(pb) < hi else None


PAPER_AB_DEV = 25.0     # v0.36.78: on AGED paper, a 'paper' cell further than this (Lab a / b) from the page's own paper colour is art, not paper (the comet: 29-31; aged paper on the golden pages strays up to 24) ...


# --------------------------------------------------------------------------- #
# Colour restoration: strengthen printed colour that cleaning faded
# --------------------------------------------------------------------------- #


def _paper_grid_checked(img: np.ndarray):
    """The paper's own colour on a coarse grid (paper_field_grid on the paper network), or None without usable paper. v0.36.78 ('the item inside the circle ... was turned yellow
    whereas the original had more of a bluish white hue', Golden Age page 50): the blue-grey sky round a comet was taken for paper, so the paper's colour there read L 50, a -3, b 0 on a
    page whose paper is tan (a 8, b 27). Against that, the cream comet looked like printed yellow: Colour strength put yellow back into it and Newsstand colour matched it to a yellow ink
    (four colour steps later it was lemon, chroma 74). Paper ages unevenly, but not into another colour: a paper cell further than PAPER_AB_DEV from the page's own paper colour is dropped
    and the paper there is read from the paper around it. Returns (small, mask, F, wts)."""
    small, net, wm = paper_network(img)
    mask = net | wm
    if mask.mean() < 0.03 or net.mean() < 0.01:
        return None
    F, wts = paper_field_grid(small, mask)
    if (wts > 0).mean() < 0.10:
        return None
    ok = wts > 0
    ab = cv2.cvtColor(np.clip(F, 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)[..., 1:3]
    med = np.median(ab[ok], axis=0)
    bad = ok & (np.linalg.norm(ab - med, axis=-1) > PAPER_AB_DEV) & (float(np.hypot(*med)) >= PAPER_AGED_C)
    if bad.any() and (ok & ~bad).mean() >= 0.10:
        drop = cv2.resize(bad.astype(np.uint8), (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        mask = mask & ~drop
        F, wts = paper_field_grid(small, mask)
    return small, mask, F, wts


def _paper_ab(img: np.ndarray):
    """Smooth full-size map of the paper's own colour (Lab a, b) around every pixel, or None without usable paper."""
    H, W = img.shape[:2]
    g = _paper_grid_checked(img)
    if g is None:
        return None
    ab = cv2.cvtColor(g[2].astype(np.float32), cv2.COLOR_RGB2LAB)[..., 1:3]
    return cv2.resize(ab, (W, H), interpolation=cv2.INTER_CUBIC)


ENRICH_DEEP_FLOOR = 3.5        # v0.37.27: above amount 1.0 the weak-colour floor comes down toward this (a pale wash counts)
PAL_LIGHT_L = (62.0, 80.0)     # v0.37.75 (pale tan paper): Newsstand colour takes no lightness from an ink this light (fully from the second), ...
PAL_LIGHT_EC = (2.0, 5.0)      # ... and takes part from this much colour on (pink only; was 5 to 11: light skin lies right in that range, so one face was moved in part and blotched)
ENRICH_TAN = 0.325             # ... of Colour enrichment above its normal level (1.0) only this share counts, ...
ENRICH_TAN_DEPTH = 0.35        # ... and light inks deepen by this share only (a light yellow by a tenth)
ENRICH_TAN_SKIN_C = (22.0, 30.0)   # ... and skin is what has less colour than this (none from the second on)
ENRICH_DEPTH = 10.0              # lightness units a strongly coloured area deepens at amount 1.0 (fresh ink is denser than faded ink)
ENRICH_BLUE_DEPTH = 6.0           # extra lightness units a printed blue deepens (a fresh blue ink is deep, not bright; v0.36.39)
ENRICH_SKIN_KEEP = 0.5            # share of the lift and deepening a flesh-coloured pixel does NOT get
ENRICH_SKIN_AREA_KEEP = 0.85      # ... and a flesh-coloured AREA (v0.36.40: a halftone face is pale flesh with red dots; each dot alone is 'red' and went crimson)
ENRICH_SKIN_AREA_C = 44.0         # an area is flesh while its average chroma is below this (a salmon-red ground is above it)
ENRICH_SKIN_AREA_L = 44.0         # ... and its average lightness above this (ramp of 8)
ENRICH_PINK_SKIN_HUE = (-35.0, -20.0, 25.0, 40.0)   # v0.37.70: skin printed in PINK dots (magenta with little yellow; Lab hue about -26 to 5 on Girls' Love Stories 21): from, full from, full to, to
ENRICH_PINK_SKIN_C = (28.0, 50.0)  # ... average chroma: full protection up to the first, none from the second (wide on purpose: a pink sky at 33 - 45 would come out in blotches at a sharp limit)
ENRICH_BLUE_LIFT_KEEP = 0.30     # share of the chroma lift a blue does NOT get (the lift made blues electric; v0.36.39)
VIVID_CHROMA = 55.0              # a printed colour this strong (Lab chroma) is already as rich as fresh ink (v0.36.33)
VIVID_SHARE_NONE, VIVID_SHARE_FULL = 0.35, 0.55   # share of the page in such colour: below the first the enrichment is untouched, from the second it is cut to VIVID_KEEP (v0.36.34: was 0.20 / 0.35, which also caught a worn cover)
VIVID_KEEP = 0.30                # enrichment that is left on a page whose colour is already vivid and which has no stain or fading to put right
VIVID_COVER_SHARE_NONE, VIVID_COVER_SHARE_FULL, VIVID_COVER_KEEP = 0.30, 0.45, 0.10   # a COVER keeps the pre-0.36.40 limits: a clean, vivid cover (the Round-Up cover) stays almost as scanned


def vivid_clean_scale(ref: np.ndarray, rep: dict, cover: bool = False) -> float:
    """How much of the colour enrichment a page still needs, 1.0 = all of it. A page that is already richly coloured (a large
    share of it in strong, fresh-looking ink) and on which nothing was found to put right (no paper stain, no stain on the
    printed colour, no faded colour brought back, no paper colour corrected) is not flat: lifting its colour again only deepens
    the yellows and reds to the edge of what a screen can show and makes the paper grain look blotchy (a yellow cover, v0.36.33).
    A worn cover is not clean however vivid it is: it needs at least half of the page in strong colour and nothing found to put right (v0.36.34).
    It keeps VIVID_KEEP of the level, so the Enrich colour choice still does something."""
    try:
        if (rep.get("stain") or 0) > 0.001 or (rep.get("colour_restored") or 0) > 0.001 or (rep.get("edge_paper") or 0) > 0.005:
            return 1.0
        pb, pa = rep.get("paper_before"), rep.get("paper_after")
        if pb and pa and pb != pa:
            return 1.0                                       # the paper's colour was corrected: the page was not clean
        if rep.get("denoise_h"):
            return 1.0                                       # grain / wear heavy enough that noise reduction was applied: something was found to put right (v0.36.34)
        if ref is None or ref.ndim != 3 or min(ref.shape[:2]) < 32:
            return 1.0
        k = min(1.0, 500.0 / float(max(ref.shape[:2])))
        sm = cv2.resize(np.ascontiguousarray(ref, np.float32), None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1.0 else np.ascontiguousarray(ref, np.float32)
        lab = cv2.cvtColor(sm, cv2.COLOR_RGB2LAB)
        L, C = lab[..., 0], np.hypot(lab[..., 1], lab[..., 2])
        share = float(((C >= VIVID_CHROMA) & (L > 15.0) & (L < 92.0)).mean())
        s_none, s_full, keep = (VIVID_COVER_SHARE_NONE, VIVID_COVER_SHARE_FULL, VIVID_COVER_KEEP) if cover else (VIVID_SHARE_NONE, VIVID_SHARE_FULL, VIVID_KEEP)
        t = float(np.clip((share - s_none) / (s_full - s_none), 0.0, 1.0))
        return 1.0 - (1.0 - keep) * t
    except Exception:
        return 1.0


PAPER_TONE_L0, PAPER_TONE_LRAMP = 80.0, 10.0       # paper-like = light (Lab L from 80, full at 90) ...
PAPER_TONE_TINTS = True       # v0.36.82: light printed tints take the cream as well, by lightness ...
PAPER_TONE_TINT_L = (50.0, 88.0)   # ... none at Lab L 50 and darker, all of it from L 88 (with a soft curve between) ...
PAPER_TONE_MIN_SHARE = 0.01   # fewer paper-like pixels than this (1% of the page): nothing worth toning
PAPER_TONE_C0, PAPER_TONE_CRAMP = 11.0, 7.0        # ... and neutral (full up to chroma 4, none from 11): printed colour, including a pale 25% tint (chroma ~13), is not paper
PAPER_COOL_K, PAPER_COOL_FLOOR, PAPER_COOL_MAX, PAPER_COOL_A = 7.0, 0.8, 8.0, 0.7
PAPER_COOL_C0, PAPER_COOL_CRAMP = 20.0, 8.0         # pale and low in chroma: full up to chroma 12, none from 20   # v0.36.39: a printed pale-blue sky that the paper steps whitened keeps its cool tint (the paper step kept only ~40% of it)


def paper_weight(out: np.ndarray) -> np.ndarray:
    """Smooth 'paper-like' weight 0..1: light AND neutral (see PAPER_TONE_*). Printed colour (even pale), black ink and lettering weigh 0."""
    lab = cv2.cvtColor(np.ascontiguousarray(out, np.float32), cv2.COLOR_RGB2LAB)
    C = np.hypot(lab[..., 1], lab[..., 2])
    return np.clip((lab[..., 0] - PAPER_TONE_L0) / PAPER_TONE_LRAMP, 0, 1) * np.clip((PAPER_TONE_C0 - C) / PAPER_TONE_CRAMP, 0, 1)


SPREAD_ASPECT = 1.25          # v0.37.34: a page this much wider than tall (width / height) is a two-page spread
SPREAD_GAP = 0.012            # the halves are compared row by row on narrow bands this share of the width each side of the fold (past the binding's shadow) ...
SPREAD_BAND = 0.006           # ... each band this share of the width wide (rows averaged over 9 px of an 800 px high copy)
SPREAD_MIN_STEP = 0.04        # the halves differ when, row by row, the right band is brighter or darker than the left by at least this much (log of the ratio, about 6%) in a channel ...
SPREAD_FLAT = 0.06            # ... measured only on the rows where the art is even on each side (bands 3x the gap out differ by less than this): a ground, a sky ...
SPREAD_ROWS = 0.08            # ... at least this share of the rows, or nothing is done (the fold runs through busy art or a gutter)
SPREAD_STEP_X = 2.0           # ... and the step is this many times what it varies from row to row (one even step: one exposure or tint, not the picture changing)
SPREAD_EVEN = 0.35            # ... and the same at the top, middle and bottom of the page (the even rows in three parts differ by no more than this share of it): two different
                              # pictures that meet at the fold (one sky darkening faster than the other) differ by more in some rows than in others
SPREAD_MAX = 0.25             # a larger difference (more than about 28%) is not a scan step: nothing is done
SPREAD_RAMP = 0.02            # the correction changes from one half to the other over this share of the width at the fold (no visible line)


def match_spread_halves(img: np.ndarray, paper=None, use=None):
    """v0.37.34 ('Item 5 I want to keep the double spread whole but agree the two sides should match or blend in quality'): a spread scanned as two pages (or
    from a curled book) can come out with one half darker or tinted against the other: a step where the art runs across the fold. Row by row, the art just left
    and just right of the fold is the same picture, so the bands there should match: the median over the rows of right / left, per colour channel, is the
    step, read on the rows where the art is even on both sides (SPREAD_FLAT). When it is clear (SPREAD_MIN_STEP) and even (SPREAD_STEP_X), each half is moved half
    the way toward the other (a gain per channel), meeting at the fold over a short ramp. Paper (`paper`: weight 0..1, paper_weight) keeps its colour: the paper
    steps already evened it. `use` (an info returned before) applies the same gains to another copy of the page (Keep colour). Returns (image, info) - info None
    when nothing was done (not a spread, no step, or the picture changes there)."""
    if img.ndim != 3 or img.shape[1] < SPREAD_ASPECT * img.shape[0] or img.shape[0] < 200:
        return img, None
    H, W = img.shape[:2]
    if use is not None:
        gl, gr, info = np.asarray(use["gain_left"], np.float32), np.asarray(use["gain_right"], np.float32), use
        return _spread_apply(img, gl, gr, paper), info
    k = min(1.0, 800.0 / H)
    sm = cv2.resize(np.ascontiguousarray(img, np.float32), (max(8, round(W * k)), max(8, round(H * k))), interpolation=cv2.INTER_AREA) if k < 1 else np.ascontiguousarray(img, np.float32)
    sm = cv2.blur(sm, (1, 9))
    w = sm.shape[1]
    c, g, b = w / 2.0, SPREAD_GAP * w, max(2.0, SPREAD_BAND * w)
    band = lambda x0: np.maximum(sm[:, int(round(x0)):int(round(x0)) + int(round(b))].mean(axis=1), 0.02)
    L1, R1, L2, R2 = band(c - g - b), band(c + g), band(c - 3 * g - b), band(c + 3 * g)
    dl, dr, d = np.log(L1 / L2), np.log(R2 / R1), np.log(R1 / L1)
    flat = (np.abs(dl).max(axis=1) < SPREAD_FLAT) & (np.abs(dr).max(axis=1) < SPREAD_FLAT)   # rows where the art is even on both sides of the fold (a ground, a sky)
    info = {"rows": round(float(flat.mean()), 3)}
    if flat.mean() < SPREAD_ROWS or flat.sum() < 20:
        return img, None
    s_ch = np.median(d[flat], axis=0)                                     # the step per channel (right vs left) on those rows
    spread_ = np.median(np.abs(d[flat] - s_ch[None, :]), axis=0)          # how much it varies from row to row
    size = float(np.abs(s_ch).max())
    info.update(step=[round(float(v), 4) for v in s_ch], var=[round(float(v), 4) for v in spread_])
    if size < SPREAD_MIN_STEP or size > np.log(1.0 + SPREAD_MAX):
        return img, None
    if size < SPREAD_STEP_X * float(spread_.max()):
        return img, None
    rows = np.flatnonzero(flat)                                           # one exposure / tint: the same step at the top, middle and bottom of the page
    parts = [np.median(d[r], axis=0) for r in np.array_split(rows, 3) if len(r) >= 5]
    if len(parts) < 2 or float(np.ptp(np.array(parts), axis=0).max()) > SPREAD_EVEN * size + 0.01:
        return img, None
    gl, gr = np.exp(s_ch / 2.0), np.exp(-s_ch / 2.0)                   # left brightened toward the right by half, right toward the left by half
    info["gain_left"] = [round(float(v), 4) for v in gl]
    info["gain_right"] = [round(float(v), 4) for v in gr]
    return _spread_apply(img, gl, gr, paper), info


def _spread_apply(img, gl, gr, paper=None):
    H, W = img.shape[:2]
    x = (np.arange(W, dtype=np.float32) - W / 2.0) / max(1.0, SPREAD_RAMP * W)
    t = (1.0 / (1.0 + np.exp(-np.clip(x * 4.0, -40.0, 40.0))))[None, :, None]                 # 0 on the left, 1 on the right
    gain = gl[None, None, :] * (1 - t) + gr[None, None, :] * t
    new = np.asarray(img, np.float32) * gain
    if paper is not None:
        pw = paper[..., None] if paper.shape == img.shape[:2] else cv2.resize(paper, (W, H), interpolation=cv2.INTER_LINEAR)[..., None]
        new = new * (1 - pw) + np.asarray(img, np.float32) * pw
    return np.clip(new, 0, 1).astype(img.dtype)


def cool_tint_carry(img: np.ndarray, amount: float = 1.0) -> np.ndarray:
    """v0.36.39: a vintage page's pale printed SKY (a light blue-grey tint) is whitened by the paper steps because clean paper and a pale tint are colour-indistinguishable
    (the Parade cover: the original sky is about 6 b* cooler than its paper, the cleaned one only 2.5). Here the large-scale coolness of the pale ground (how far its
    local colour sits on the blue side of the page's own paper, the warmest large pale area, in b*) is multiplied back up (PAPER_COOL_K, capped at PAPER_COOL_MAX), with a
    matching small shift on a*. Only pale low-chroma pixels move (a wider ramp than the paper weight: the sky is slightly chromatic) and only by their area's large-scale
    value, so dots, edges, lettering and printed colour are untouched; paper itself (the reference) and warm or neutral areas get nothing."""
    if img.ndim != 3 or amount <= 0:
        return img
    lab = cv2.cvtColor(np.ascontiguousarray(img, np.float32), cv2.COLOR_RGB2LAB)
    C = np.hypot(lab[..., 1], lab[..., 2])
    w = (np.clip((lab[..., 0] - PAPER_TONE_L0) / PAPER_TONE_LRAMP, 0, 1) * np.clip((PAPER_COOL_C0 - C) / PAPER_COOL_CRAMP, 0, 1)).astype(np.float32)
    if float((w > 0.5).mean()) < PAPER_TONE_MIN_SHARE:
        return img
    sc = max(img.shape[:2]) / 1800.0
    sg = max(2.0, 25.0 * sc)
    den = cv2.GaussianBlur(w, (0, 0), sg) + 1e-4
    Gb = cv2.GaussianBlur((w * lab[..., 2]).astype(np.float32), (0, 0), sg) / den
    bp = float(np.percentile(Gb[w > 0.9], 85)) if float((w > 0.9).mean()) > 0.005 else float(np.median(lab[..., 2][w > 0.5]))
    cool = np.minimum(np.clip(bp - Gb - PAPER_COOL_FLOOR, 0, None) * (PAPER_COOL_K - 1.0), PAPER_COOL_MAX) * float(min(amount, 1.0))
    if float(cool.max()) < 0.2:
        return img
    lab[..., 2] -= w * cool
    lab[..., 1] -= w * cool * PAPER_COOL_A
    out = cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_LAB2RGB)
    return np.clip(out, 0, 1).astype(img.dtype)


def apply_paper_tone(out: np.ndarray, amount: float = 1.0, gain=None, cool: bool = False, no_cool=None, tints: bool = False):
    """v0.36.38: 'Fresh Uncoated Newsprint #F2EBD9 ... Avoid pure #FFFFFF except for modern coated stock' (the user's palette sheet; 'lets go cream for vintage').
    The paper steps whiten a vintage page's paper (and the white of its balloons, which is paper too) to about #FAFAFA; here that paper is toned to cream newsprint.
    The gain is read from the page itself (its paper-like pixels' median -> #F2EBD9, never above 1, so paper that is already as cream or darker than the target
    is left alone). Only paper-like pixels move, by a smooth weight, so edges and halftone dots keep their shape and printed colour, black ink and lettering are
    not touched. `gain` (3 values) re-applies a gain measured on another copy of the same page. `cool` (a cover): the pale printed sky keeps its cool tint (cool_tint_carry, v0.36.39). Returns (image, share of the page that is paper, gain)."""
    if out.ndim != 3 or amount <= 0:
        return out, 0.0, None
    w = paper_weight(out)
    sel_w = w
    if PAPER_TONE_TINTS and tints and not cool:                         # (aged pages only: `tints`)
        # v0.36.82 'The result should be paper colored... just de-aged': a pale printed tint is mostly paper showing between the dots, so it takes the cream too (skin,
        # a pale wall, a light sky); the cream fades out through the mid-tones, and strong colour and black ink keep exactly their colour (ink is not see-through).
        _L = cv2.GaussianBlur(cv2.cvtColor(np.ascontiguousarray(out, np.float32), cv2.COLOR_RGB2LAB)[..., 0], (0, 0), max(2.0, 6.0 * max(out.shape[:2]) / 2048.0))   # (read over a small area: a face takes the cream evenly, not pixel by pixel)
        w = np.maximum(w, np.clip((_L - PAPER_TONE_TINT_L[0]) / (PAPER_TONE_TINT_L[1] - PAPER_TONE_TINT_L[0]), 0.0, 1.0) ** 1.5)
    if gain is None:
        sel = sel_w > 0.5
        if float(sel.mean()) < PAPER_TONE_MIN_SHARE:
            return out, 0.0, None
        med = np.median(out[sel], axis=0).astype(np.float32)
        gain = np.minimum(1.0, np.array(PAPER_CREAM, np.float32) / np.maximum(med, 1e-3))
    gain = np.asarray(gain, np.float32)
    share = float((sel_w > 0.5).mean())
    if float(gain.min()) > 0.9985:                                           # already cream (or darker): nothing to do
        return out, 0.0, gain
    w = w * float(min(amount, 1.0))
    new = out * (1.0 + w[..., None] * (gain[None, None, :] - 1.0))
    new = np.clip(new, 0, 1).astype(out.dtype)
    if cool:
        try:
            cooled = cool_tint_carry(new, amount)
            if no_cool is not None:                                              # v0.36.45: a pale graphic behind running text keeps the scan's hue (the cool tint turned its lavender cyan)
                m = (no_cool if no_cool.shape == cooled.shape[:2] else cv2.resize(no_cool, (cooled.shape[1], cooled.shape[0]), interpolation=cv2.INTER_LINEAR))[..., None]
                cooled = cooled * (1.0 - m) + new * m
            new = cooled.astype(new.dtype)
        except Exception:
            pass
    pm = photo_mask(out)                                                     # v0.36.45: a photograph is not toned (its pale greys are not paper)
    if pm is not None:
        new = hold_photo(new, out, pm)
    return new, share, gain


HL_MAX_AREA = 0.002        # a highlight patch is at most this share of the page (bigger is a balloon / a white wall / a pale wall)
HL_LETTER_SIBLINGS = 4         # v0.36.43: a pale patch with this many others of its size in the same row is a letter of reversed-out lettering, not a highlight
HL_MIN_AREA = 0.00003      # ... and at least this (smaller is halftone dots)
HL_LEAD_MULT = 0.3         # a SMALL highlight (a blotch in a face) may keep this share of the lightness lead it had in the original over the colour around it
HL_LEAD_MIN, HL_LEAD_CAP = 1.0, 4.0
HL_BIG_MULT, HL_BIG_CAP = 1.0, 12.0        # ... a larger pale shape (a collar, a sleeve) keeps all of the lead it had (only what the colour steps added is taken back)
HL_SMALL_AREA, HL_BIG_AREA = 0.0002, 0.0006   # patch size (share of the page) where the small rule ends / the large rule is fully in force
HL_CHROMA_PULL = 1.0
HL_REAL_LEAD = 10.0        # from this original lead (Lab L units) a pale patch is treated as a real light shape and keeps its lead (full at +6)
HL_RING_CHROMA = 18.0      # the colour round a patch must be at least this strong (Lab chroma)


def tame_colour_highlights(out: np.ndarray, ref: np.ndarray, work: int = 1000, _dbg=None, letters: bool = True):
    """A pale unprinted highlight inside printed colour (a light cheek in a face, a gleam on a sleeve) has the paper's colour, so the
    paper correction makes it white; the later colour steps then bring the colour AROUND it back to its original lightness but have
    no colour in the highlight to bring back, and the page looks splotched (the lead of the highlight over its surroundings grows
    several times). Each such patch - small, nearly colourless, bright, enclosed by printed colour (not by paper, not by black
    outlines, and not a balloon or white wall) - is moved into the colour around it: its tint fully, its lightness down to a small part (HL_LEAD_MULT) of the
    lead it had in the ORIGINAL (1-4 units), so it reads as a soft gleam, not a pale blotch. The patch keeps its own texture (a shift, not a fill).
    `letters` (v0.36.43, inside pages only; a cover keeps the older rule, the approved Parade cover must not change): a row of pale patches is lettering and left alone.
    Returns (image, share of the page changed)."""
    H, W = out.shape[:2]
    if ref is None or ref.shape != out.shape or min(H, W) < 200:
        return out, 0.0
    k = min(1.0, work / float(max(H, W)))
    h, w = max(8, int(round(H * k))), max(8, int(round(W * k)))
    so = cv2.resize(np.ascontiguousarray(out, dtype=np.float32), (w, h), interpolation=cv2.INTER_AREA)
    sr = cv2.resize(np.ascontiguousarray(ref, dtype=np.float32), (w, h), interpolation=cv2.INTER_AREA)
    so, sr = cv2.GaussianBlur(so, (0, 0), 1.8), cv2.GaussianBlur(sr, (0, 0), 1.8)           # (a halftone highlight is a field of dots: judge its mean colour)
    lo, lr = cv2.cvtColor(so, cv2.COLOR_RGB2Lab), cv2.cvtColor(sr, cv2.COLOR_RGB2Lab)
    co = np.hypot(lo[..., 1], lo[..., 2])
    try:
        _s, net, wm = paper_network(ref)
        net = cv2.resize(net.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        wm = cv2.resize(wm.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    except Exception:
        return out, 0.0
    cand = ((co < 24.0) & (lo[..., 0] > 78.0) & ~net & ~wm).astype(np.uint8)
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lb, st, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    if n <= 1:
        return out, 0.0
    shift = np.zeros((h, w, 3), np.float32)
    wmask = np.zeros((h, w), np.float32)
    kd = max(3, int(0.012 * max(h, w)))
    done = 0
    order = sorted(range(1, n), key=lambda i: -st[i][4])[:300]
    # v0.36.43: 'The words at the top have red bleed into the letters that I do not see in the original.' Reversed-out lettering (cream letters on a red panel) is paper too, and the step below
    # would 'tame' every letter into the red around it. A patch with several siblings of its own size standing in the same row is a letter of a line of lettering, not a highlight: left alone.
    cand_i = [i for i in order if HL_MIN_AREA * h * w <= st[i][4] <= HL_MAX_AREA * h * w]
    lettering = set()
    if letters and len(cand_i) >= HL_LETTER_SIBLINGS + 1:
        cxs = np.array([st[i][0] + st[i][2] / 2.0 for i in cand_i])
        cys = np.array([st[i][1] + st[i][3] / 2.0 for i in cand_i])
        hs_ = np.array([max(st[i][3], 1) for i in cand_i], np.float32)
        for q, i in enumerate(cand_i):
            near_row = (np.abs(cys - cys[q]) <= 0.75 * hs_[q]) & (np.abs(cxs - cxs[q]) <= 14.0 * hs_[q]) & (hs_ >= 0.4 * hs_[q]) & (hs_ <= 2.5 * hs_[q])
            if int(near_row.sum()) - 1 >= HL_LETTER_SIBLINGS:
                lettering.add(i)
    for i in order:
        area = st[i][4]
        if area < HL_MIN_AREA * h * w or area > HL_MAX_AREA * h * w:
            continue
        if i in lettering:
            continue
        x, y, bw, bh = st[i][:4]
        y0, y1, x0, x1 = max(0, y - 3 * kd), min(h, y + bh + 3 * kd), max(0, x - 3 * kd), min(w, x + bw + 3 * kd)
        comp = (lb[y0:y1, x0:x1] == i)
        big = cv2.dilate(comp.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * kd + 1, 2 * kd + 1))) > 0
        near = cv2.dilate(comp.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        ring0 = big & ~near & (lb[y0:y1, x0:x1] == 0)
        if ring0.sum() < 60:
            continue
        lo_w, lr_w, co_w, net_w = lo[y0:y1, x0:x1], lr[y0:y1, x0:x1], co[y0:y1, x0:x1], net[y0:y1, x0:x1]
        dark = float((lo_w[..., 0][ring0] < 40.0).mean())
        ring = ring0 & (lo_w[..., 0] >= 40.0)             # (the colour around the patch: black outline next to it does not count)
        if _dbg is not None:
            _dbg.append((int(x + bw / 2), int(y + bh / 2), int(area), round(dark, 2), round(float(net_w[ring0].mean()), 2),
                         round(float(np.median(co_w[ring])), 1) if ring.sum() else None))
        if dark > 0.35 or ring.sum() < 40 or float(net_w[ring0].mean()) > 0.15:
            continue                                  # mostly outlined (an eye white, a tooth) or lying on paper: not a highlight in colour
        if float(np.median(co_w[ring])) < HL_RING_CHROMA:
            continue                                  # the surroundings are not strongly coloured (skin, hair, a sleeve): nothing to match
        lead_r = max(0.0, float(np.median(lr_w[..., 0][comp]) - np.median(lr_w[..., 0][ring])))
        lead_o = float(np.median(lo_w[..., 0][comp]) - np.median(lo_w[..., 0][ring]))
        t = float(np.clip((area / float(h * w) - HL_SMALL_AREA) / (HL_BIG_AREA - HL_SMALL_AREA), 0.0, 1.0))   # 0 = a blotch, 1 = a shape
        mult, cap = HL_LEAD_MULT + t * (HL_BIG_MULT - HL_LEAD_MULT), HL_LEAD_CAP + t * (HL_BIG_CAP - HL_LEAD_CAP)
        allowed = float(np.clip(lead_r * mult, HL_LEAD_MIN + t * 2.0, cap))
        tb = float(np.clip((lead_r - HL_REAL_LEAD) / 6.0, 0.0, 1.0))      # a patch that was clearly lighter than its surroundings in the original is a real light thing
        allowed = max(allowed, lead_r * tb)                               # (white spray, a white wall, a collar), not a bleached highlight: it keeps the lead it had
        if _dbg is not None:
            _dbg.append(("lead", int(x + bw / 2), int(y + bh / 2), round(lead_r, 1), round(lead_o, 1), round(allowed, 1)))
        if lead_o <= allowed + 2.0 + t:
            continue
        f = 1.0 - allowed / lead_o                    # the share of its lead the patch gives up
        tgt = np.array([np.median(lo_w[..., 0][ring]) + allowed, np.median(lo_w[..., 1][ring]), np.median(lo_w[..., 2][ring])], np.float32)
        cur = np.array([np.median(lo_w[..., 0][comp]), np.median(lo_w[..., 1][comp]), np.median(lo_w[..., 2][comp])], np.float32)
        cf = (1.0 - t) * HL_CHROMA_PULL + t * f          # a blotch's pale tint is pulled fully into the colour around it; a larger shape only as far as its lightness
        d = (tgt - cur) * np.array([f, cf, cf], np.float32)
        sub = shift[y0:y1, x0:x1]
        sub[comp] = d
        wmask[y0:y1, x0:x1][comp] = 1.0
        done += 1
    if not done:
        return out, 0.0
    wb = cv2.GaussianBlur(wmask, (0, 0), 1.5)
    shift = cv2.GaussianBlur(shift, (0, 0), 1.5) / np.maximum(wb, 1e-3)[..., None]   # (the patch's own shift, not diluted by the blur: a small patch keeps all of it)
    wmask = np.clip(wb * 2.0, 0.0, 1.0)                                              # (feathered only at the patch edge)
    sh_full = cv2.resize(shift * wmask[..., None], (W, H), interpolation=cv2.INTER_LINEAR)
    w_full = cv2.resize(wmask, (W, H), interpolation=cv2.INTER_LINEAR)
    lab = cv2.cvtColor(np.ascontiguousarray(out, dtype=np.float32), cv2.COLOR_RGB2Lab)
    lab = lab + sh_full
    res = np.clip(cv2.cvtColor(lab, cv2.COLOR_Lab2RGB), 0, 1).astype(out.dtype)
    return res, float((w_full > 0.5).mean())


FACE_MIN_AREA = 0.0012        # v0.36.43 face tone: a flesh area is a face, hand or limb from this share of the page (at the 1000 px work size) ...
FACE_MAX_AREA = 0.20          # ... to this (a larger 'flesh' area is a ground, not a face)
FACE_MIN_PEERS = 3            # at least this many flesh areas on the page, or there is nothing to compare a face with
FACE_MARGIN_C = 5.0           # a face this much more chromatic (Lab) than the page's typical flesh is over-red ...
FACE_PULL = 0.6               # ... and gives back this share of the excess, ...
FACE_MAX_DC = 12.0            # ... never more than this many chroma units, ...
FACE_FLOOR_C = 14.0           # ... and never below this chroma (a face is never greyed or flattened)
FACE_LIGHT_TOL = 14.0         # a face whose lightness differs from the typical flesh by more than this is lit differently (a shadow, a night scene): left as it is
FACE_SKIN_C = 44.0            # flesh is judged like enrich_colour does: hue -5 .. 75, light, chroma 10 .. 44


def balance_faces(out: np.ndarray, strength: float = 1.0, work: int = 1000):
    """v0.36.43 'page-level face / skin consistency': after the colour steps one face on a page can come out redder than the others (halftone faces were the case). The flesh areas of the page
    (hue pink to tan, light, not strongly coloured, judged on the blurred picture so a halftone face is one area) are compared with each other; a face whose average chroma is more than
    FACE_MARGIN_C above the typical flesh chroma of the page gives back FACE_PULL of the excess (at most FACE_MAX_DC, never below FACE_FLOOR_C). Only the chroma moves (hue, lightness, shading,
    linework and black ink stay; black has no chroma to lose, red dots of a halftone are scaled with the rest, nothing goes flat or grey). Guardrails: fewer than FACE_MIN_PEERS flesh areas = nothing to
    compare; a face lit differently from the others (lightness more than FACE_LIGHT_TOL away) is left alone. Returns (image, info) with info {"faces", "pulled": [{"x", "y", "area", "chroma",
    "typical", "pull"}], "share", "skipped"}; (out, None) when nothing was changed."""
    if strength <= 0 or out.ndim != 3:
        return out, None
    H, W = out.shape[:2]
    if min(H, W) < 200:
        return out, None
    k = min(1.0, work / float(max(H, W)))
    h, w = max(8, int(round(H * k))), max(8, int(round(W * k)))
    sm = cv2.GaussianBlur(cv2.resize(np.ascontiguousarray(out, np.float32), (w, h), interpolation=cv2.INTER_AREA), (0, 0), 2.0)
    lab = cv2.cvtColor(sm, cv2.COLOR_RGB2Lab)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    C = np.hypot(a, b)
    hue = np.degrees(np.arctan2(b, a))
    skin = (np.clip(np.minimum((hue + 5.0) / 30.0, (75.0 - hue) / 20.0), 0, 1) * np.clip((L - ENRICH_SKIN_AREA_L) / 8.0, 0, 1)
            * np.clip((FACE_SKIN_C - C) / 6.0, 0, 1) * np.clip((C - 10.0) / 6.0, 0, 1)) > 0.5
    skin = cv2.morphologyEx(skin.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lb, st, cen = cv2.connectedComponentsWithStats(skin, connectivity=8)
    comps = [i for i in range(1, n) if FACE_MIN_AREA * h * w <= st[i, cv2.CC_STAT_AREA] <= FACE_MAX_AREA * h * w]
    info = {"faces": len(comps), "pulled": [], "share": 0.0, "skipped": None}
    if len(comps) < FACE_MIN_PEERS:
        info["skipped"] = "fewer than %d flesh areas to compare" % FACE_MIN_PEERS
        return out, None
    cc_ = np.array([float(np.median(C[lb == i])) for i in comps])
    ll_ = np.array([float(np.median(L[lb == i])) for i in comps])
    ar_ = np.array([float(st[i, cv2.CC_STAT_AREA]) for i in comps])
    order = np.argsort(cc_)
    cum = np.cumsum(np.sqrt(ar_[order]))
    typical = float(cc_[order][int(np.searchsorted(cum, 0.5 * cum[-1]))])              # the area-weighted (square root) median chroma
    typ_l = float(np.median(ll_))
    fac = np.ones((h, w), np.float32)
    wm = np.zeros((h, w), np.float32)
    for q, i in enumerate(comps):
        exc = float(cc_[q]) - (typical + FACE_MARGIN_C)
        if exc <= 0:
            continue
        if abs(float(ll_[q]) - typ_l) > FACE_LIGHT_TOL:
            info["skipped"] = "a face lit differently from the rest was left as it is"
            continue
        pull = min(FACE_PULL * exc * min(float(strength), 1.0), FACE_MAX_DC, max(0.0, float(cc_[q]) - FACE_FLOOR_C))
        if pull < 0.5:
            continue
        m = lb == i
        fac[m] = (float(cc_[q]) - pull) / float(cc_[q])
        wm[m] = 1.0
        info["pulled"].append({"x": int(round(cen[i, 0] / k)), "y": int(round(cen[i, 1] / k)), "area": round(float(ar_[q]) / (h * w), 4),
                               "chroma": round(float(cc_[q]), 1), "typical": round(typical, 1), "pull": round(pull, 1)})
    if not info["pulled"]:
        return out, None
    wb = cv2.GaussianBlur(wm, (0, 0), 2.0)
    fb = cv2.GaussianBlur(fac * wm, (0, 0), 2.0) / np.maximum(wb, 1e-3)               # (the face's own factor, not diluted at its edge)
    ww = np.clip(wb * 1.5, 0, 1)
    f_full = cv2.resize(1.0 - ww * (1.0 - fb), (W, H), interpolation=cv2.INTER_LINEAR)
    w_full = cv2.resize(ww, (W, H), interpolation=cv2.INTER_LINEAR)
    labf = cv2.cvtColor(np.ascontiguousarray(out, np.float32), cv2.COLOR_RGB2Lab)
    labf[..., 1] *= f_full
    labf[..., 2] *= f_full
    res = np.clip(cv2.cvtColor(labf, cv2.COLOR_Lab2RGB), 0, 1).astype(out.dtype)
    info["share"] = round(float((w_full > 0.5).mean()), 4)
    return res, info


def enrich_colour(rgb: np.ndarray, amount: float = 0.7, yellow_keep: float = 0.0, weak_floor: float = 6.0, flesh_areas: bool = True, tan: bool = False):
    """Colour-only vibrance for pages that are clean but look flat next to how the book looked when new. Printed colour
    gets more chroma in its own hue: weak colours are lifted more than strong ones and flesh tones get half the lift.
    Pale colours cannot become more colourful without leaving the colour range at the same lightness, so coloured
    areas deepen too (ENRICH_DEPTH lightness units at the richest setting; as fresh ink is denser than faded ink),
    and where the lift still does not fit they may deepen a little more (never more than 9 lightness units); the rest of the lift is backed off where it would still not fit. Paper, black ink and
    lettering (neutral pixels) are not touched, so no stain or remnant is brought back. amount 0 = off, ~0.4 gentle,
    0.7 medium, 1.0 rich. `yellow_keep` (0..1): the share of the deepening a LIGHT YELLOW does not get (v0.36.34; used for a cover whose yellow ground is
    printed colour). Returns (image, share of the page lifted)."""
    if amount <= 0 or rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 2:
        return rgb, 0.0
    f = np.ascontiguousarray(rgb, dtype=np.float32)
    lab = cv2.cvtColor(f, cv2.COLOR_RGB2Lab)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    C = np.hypot(a, b)
    # A NEAR-WHITE TINT is not printed colour (v0.36.30): in a white cloud or a pale halftone sky the grain's chroma crosses the per-pixel
    # threshold dot by dot and came out as green / pink speckle. Where a near-white pixel has little chroma of its own AND the area
    # around it is low in chroma too, it counts as paper tint / grain and is not lifted. Anything clearly coloured (a pale yellow, a
    # cream, a flesh highlight: chroma 12 and up) is judged exactly as before.
    tint = np.zeros_like(C)
    pw = np.clip((L - 84.0) / 4.0, 0, 1)
    if float(pw.max()) > 0:
        Cs = cv2.GaussianBlur(C, (0, 0), max(2.0, 2.5 * max(rgb.shape[:2]) / 1800.0))
        tint = pw * np.clip((10.5 - Cs) / 3.0, 0, 1) * np.clip((12.0 - C) / 3.0, 0, 1)
    hue = np.degrees(np.arctan2(b, a)) % 360
    # v0.36.39: a PALE WARM tint (cream, buff; Lab hue 60 - 125, chroma under ~22, light) that the paper steps left in a patch (edge stain residue) is paper tint as well: lifted and
    # deepened it turned into olive blotches along the Parade cover's edge. It is left alone (printed pale yellow art is at least chroma 25 and judged as before).
    if float(np.max(L)) > 80.0:
        Csw = cv2.GaussianBlur(C, (0, 0), max(2.0, 2.5 * max(rgb.shape[:2]) / 1800.0))
        tint = np.maximum(tint, np.clip((L - 76.0) / 6.0, 0, 1) * np.clip((24.0 - Csw) / 4.0, 0, 1) * np.clip((22.0 - C) / 4.0, 0, 1)
                          * np.clip(1.0 - np.maximum(0.0, np.abs(hue - 92.0) - 32.0) / 12.0, 0, 1))
    # v0.36.35: `weak_floor` (above the default 6) applies to WARM weak colour only (orange to yellow-green, hue 30 - 130): on a cover the faint yellow cast of
    # a grey (aged ink, a stained carriage) was doubled by the lift, which is what made the yellow "muddy"; a faint blue (a sky) is printed colour and keeps the old rule.
    warm = np.clip(1.0 - np.abs(hue - 80.0) / 50.0, 0, 1)
    c0 = 6.0 + (float(weak_floor) - 6.0) * warm if float(weak_floor) != 6.0 else float(weak_floor)
    if amount > 1.0:                                                     # v0.37.27 ('I want the highest value to be a much deeper color enrichment'; the
        c0 = np.maximum(ENRICH_DEEP_FLOOR, c0 - 3.0 * (float(amount) - 1.0))   # pale left side was left out): above 1.0 paler washes are lifted too
    cw = 8.0 + 1.5 * np.maximum(0.0, c0 - 6.0)                           # width of the ramp that brings the lift in (8 at the default floor)
    Cg = np.where(tint > 0, C * (1.0 - tint) + 0.0, C)                 # (the chroma that counts for the gate and the deepening)
    gate = np.clip((Cg - c0) / cw, 0, 1) * np.clip((L - 12.0) / 14.0, 0, 1) * np.clip((99.0 - L) / 6.0, 0, 1)
    skin = (np.clip(1 - np.abs(hue - 52.0) / 30.0, 0, 1) * np.clip((L - 50.0) / 10.0, 0, 1)
            * np.clip((55.0 - C) / 10.0, 0, 1))
    # v0.36.40 'The woman standing has too much red in her face': judged on the AREA's average colour (blurred over the halftone), flesh is pink / salmon / tan (Lab hue 0 - 75),
    # light and not strongly coloured. Every pixel of such an area - the red dots of a halftone face too - gets (almost) no lift and no deepening.
    sg = max(3.0, 4.0 * max(rgb.shape[:2]) / 1800.0)
    La, aa, ba = (cv2.GaussianBlur(x, (0, 0), sg) for x in (L, a, b))
    Ca = np.hypot(aa, ba)
    ha = np.degrees(np.arctan2(ba, aa))
    skin_area = (np.clip(np.minimum((ha + 5.0) / 30.0, (75.0 - ha) / 20.0), 0, 1) * np.clip((La - ENRICH_SKIN_AREA_L) / 8.0, 0, 1)
                 * np.clip((ENRICH_SKIN_AREA_C - Ca) / 6.0, 0, 1) * np.clip((Ca - 10.0) / 6.0, 0, 1))
    # v0.37.70 'skin is turning much too red': old romance comics print skin in pink dots with hardly any yellow (hue about -26 to 5), which the hue range above does not reach, so it got the
    # full lift (chroma 20 -> 40). Pale pink areas are flesh as well. The larger of the two counts: what was protected before is protected as before.
    h0, h1, h2, h3 = ENRICH_PINK_SKIN_HUE
    c1, c2 = ENRICH_PINK_SKIN_C
    pink = (np.clip(np.minimum((ha - h0) / (h1 - h0), (h3 - ha) / (h3 - h2)), 0, 1) * np.clip((La - ENRICH_SKIN_AREA_L) / 8.0, 0, 1)
            * np.clip((c2 - Ca) / (c2 - c1), 0, 1) * np.clip((Ca - 10.0) / 6.0, 0, 1))
    skin_area = np.maximum(skin_area, pink)
    if tan:                                                              # v0.37.75: here skin is pale (chroma 8 - 20) and a faded red only 35 - 40: under the usual limit (44) half of a red
        C2 = np.hypot(*(cv2.GaussianBlur(x, (0, 0), max(1.5, 0.55 * sg)) for x in (a, b)))      # letter was held back as skin, its rim most: bright middle, dull edge
        skin_area = skin_area * np.clip((ENRICH_TAN_SKIN_C[1] - C2) / (ENRICH_TAN_SKIN_C[1] - ENRICH_TAN_SKIN_C[0]), 0, 1)
    prot = np.maximum(ENRICH_SKIN_KEEP * skin, (ENRICH_SKIN_AREA_KEEP if flesh_areas else 0.0) * skin_area)       # (flesh_areas False: a cover keeps the enrichment it was approved with, flesh included)
    gain = 1.0 + amount * 1.3 * (1.0 - np.clip(C / 95.0, 0, 1)) * (1.0 - prot) * gate
    gain = np.minimum(gain, 1.0 + 1.1 * amount)
    wblue = (np.clip(1.0 - np.abs(hue - 265.0) / 45.0, 0, 1) * np.clip((Cg - 26.0) / 12.0, 0, 1)
             * np.clip((L - 34.0) / 8.0, 0, 1))                      # a printed MID-tone, clearly coloured blue (Lab hue about 220 - 310, chroma 26 and up, light 34 and up): a dark blue ground or a pale sky is left as it was
    gain = 1.0 + (gain - 1.0) * (1.0 - ENRICH_BLUE_LIFT_KEEP * wblue)
    # A light yellow GROUND that goes deeper turns olive / mustard, which is what an aged cover looks like; a fresh yellow ink is bright. On a cover whose
    # ground is printed yellow (no paper to measure) the 'ink density' deepening is mostly left off light yellows (v0.36.34); reds, blues and darker colours
    # deepen as before, and so does every page with paper.
    ylw = np.clip(1.0 - np.abs(hue - 85.0) / 28.0, 0, 1) * np.clip((L - 52.0) / 10.0, 0, 1) if yellow_keep > 0 else 0.0
    if tan:
        light = np.clip((L - PAL_LIGHT_L[0]) / (PAL_LIGHT_L[1] - PAL_LIGHT_L[0]), 0, 1)
        yel = np.clip(1.0 - np.abs(hue - 95.0) / 30.0, 0, 1) * np.clip((L - 52.0) / 10.0, 0, 1)
        prot = 1.0 - (1.0 - prot) * (1.0 - (1.0 - ENRICH_TAN_DEPTH) * light) * (1.0 - 0.9 * yel)      # (the lift is settled: from here on `prot` holds back the deepening only)
    L = L - ENRICH_DEPTH * amount * np.clip((Cg - c0) / 14.0, 0, 1) * np.clip((92.0 - L) / 20.0, 0, 1) * (1.0 - prot) * (1.0 - float(yellow_keep) * ylw) - ENRICH_BLUE_DEPTH * amount * wblue * np.clip((Cg - c0) / 14.0, 0, 1) * np.clip((92.0 - L) / 20.0, 0, 1)   # ink density: coloured areas also go deeper, not only stronger

    def fits(Lx, k):
        t = cv2.cvtColor(np.stack([Lx, a * k, b * k], -1).astype(np.float32), cv2.COLOR_Lab2RGB)
        return (_cmin(t) >= -0.002) & (_cmax(t) <= 1.002)

    dl_max = 9.0 * amount * np.clip((Cg - c0) / 14.0, 0, 1) * ((1.0 - 0.9 * yel) if tan else 1.0)        # how far this pixel may deepen
    Lnew = L.copy()
    done = fits(L, gain)                                            # fits at its own lightness: nothing to give up
    for step in (0.25, 0.5, 0.75, 1.0):
        Lt = L - step * dl_max
        ok = (~done) & fits(Lt, gain)
        Lnew = np.where(ok, Lt, Lnew)
        done |= ok
    Lnew = np.where(done, Lnew, L - dl_max)                         # still too much: deepen fully, then back the lift off
    lo, hi = np.zeros_like(C), np.ones_like(C)
    for _ in range(5):
        mid = (lo + hi) / 2
        ok = fits(Lnew, 1.0 + (gain - 1.0) * mid)
        lo = np.where(ok, mid, lo)
        hi = np.where(ok, hi, mid)
    k = np.where(done, 1.0, 1.0 + (gain - 1.0) * lo)
    k = np.where(done, gain, k)
    new = cv2.cvtColor(np.stack([Lnew, a * k, b * k], -1).astype(np.float32), cv2.COLOR_Lab2RGB)
    return np.clip(new, 0, 1).astype(rgb.dtype), float(((k - 1.0) > 0.02).mean())


def _family_colour(d_o: np.ndarray, mlo: float) -> np.ndarray:
    """Stain on the printed colour shows up as patchy variation inside one colour. Replace each pixel's original
    colour (a, b minus the paper's) by the typical (median) colour of its colour family, so only the family's
    true strength is measured / restored."""
    m0 = np.linalg.norm(d_o, axis=-1)
    sel = m0 > mlo
    if int(sel.sum()) <= 500:
        return d_o
    ys, xs = np.nonzero(sel)
    step = max(1, len(ys) // 20000)
    pts = d_o[ys[::step], xs[::step]].astype(np.float32)
    k = int(min(10, max(2, len(pts) // 200)))
    _, _, cen = cv2.kmeans(pts, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5), 2, cv2.KMEANS_PP_CENTERS)
    lab = np.argmin(((d_o[ys, xs][:, None, :] - cen[None]) ** 2).sum(-1), axis=1)
    d_fam = d_o.copy()
    for j in range(k):
        mem = lab == j
        if mem.any():
            d_fam[ys[mem], xs[mem]] = np.median(d_o[ys[mem], xs[mem]], axis=0)
    return np.where(sel[..., None], d_fam, d_o)


def colour_retention(ref: np.ndarray, out: np.ndarray):
    """How much of the colour printed on the original is still in the cleaned page: the median, over clearly coloured
    flat areas away from the page edge, of (cleaned chroma along the original's hue) / (original family chroma).
    1.0 = all of it kept. None when the page has too little printed colour to tell."""
    if ref.shape != out.shape:
        return None
    po, pc = _paper_ab(ref), _paper_ab(out)
    if po is None or pc is None:
        return None
    lo = cv2.cvtColor(ref.astype(np.float32), cv2.COLOR_RGB2LAB)
    lc = cv2.cvtColor(out.astype(np.float32), cv2.COLOR_RGB2LAB)
    sm = lambda a: cv2.GaussianBlur(a, (0, 0), 1.5)
    d_o = _family_colour(sm(lo[..., 1:3]) - po, 8.0)
    d_c = sm(lc[..., 1:3]) - pc
    mag = np.linalg.norm(d_o, axis=-1)
    unit = d_o / np.maximum(mag, 1e-3)[..., None]
    L = sm(lc[..., 0])
    gx, gy = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3)
    H, W = mag.shape
    inner = np.zeros((H, W), bool)
    inner[int(0.04 * H):H - int(0.04 * H), int(0.04 * W):W - int(0.04 * W)] = True
    sel = (mag > 12) & (L > 35) & (np.hypot(gx, gy) < 8.0) & inner
    if int(sel.sum()) < 0.01 * H * W:
        return None
    kept = ((d_c * unit).sum(-1) / np.maximum(mag, 1e-3))[sel]
    return float(np.clip(np.median(kept), 0.0, 1.2))


def restore_colour(ref: np.ndarray, out: np.ndarray, strength: float = 1.0, box=None, reach: float = 1.0, headroom: float = None, paper=None, page_px: int = None):
    """Cleaning removes the paper's tint, and with it some of the colour printed on that paper. For every
    printed-colour pixel compare the colour that stands out from the local paper in the ORIGINAL (a, b minus
    the paper's own a, b) with what is left in the cleaned page. Where the cleaned colour is weaker, add the
    difference back in the original's hue. Lightness is never changed, paper and black linework are untouched,
    and a colour is never pushed beyond what the original showed. Returns (image, fraction of page strengthened).
    With `box` (fractions x0,y0,x1,y1 of the page) only that area is worked on, and fainter colours count: this is
    the manual 'Strengthen colour' tool (pale flesh, sky) - still never past what the original showed.
    v0.37.54: `paper` (the two _paper_ab maps) and `page_px` (the page's size): `ref` and `out` are only the part of the page round the box."""
    if strength <= 0 or ref.shape != out.shape:
        return out, 0.0
    if box is not None:
        cv2.setRNGSeed(0)                                # v0.36.51: the hand tool (Strengthen colour in a box) is repeatable too
    po, pc = paper if paper is not None else (_paper_ab(ref), _paper_ab(out))
    if po is None or pc is None:
        return out, 0.0
    lo = cv2.cvtColor(ref.astype(np.float32), cv2.COLOR_RGB2LAB)
    lc = cv2.cvtColor(out.astype(np.float32), cv2.COLOR_RGB2LAB)
    sm = lambda a: cv2.GaussianBlur(a, (0, 0), 1.5)
    d_o = sm(lo[..., 1:3]) - po                          # printed colour in the original, paper tint removed
    d_c = sm(lc[..., 1:3]) - pc                          # printed colour left in the cleaned page
    mlo = (8.0 if box is None else 3.0) / max(reach, 1.0)       # `reach` > 1 also catches paler colours (colour matching)
    d_o = _family_colour(d_o, mlo)
    mag = np.linalg.norm(d_o, axis=-1)
    unit = d_o / np.maximum(mag, 1e-3)[..., None]
    deficit = np.maximum(mag * strength - (d_c * unit).sum(-1), 0.0)       # chroma lost along the original's hue
    L = sm(lc[..., 0])
    gx, gy = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3)
    flat = np.clip(1.0 - np.hypot(gx, gy) / 8.0 / 6.0, 0, 1)               # not at edges / linework
    w = (np.clip((mag - mlo) / (4.0 if box is None else 2.0), 0, 1) * np.clip((L - 28.0) / 15.0, 0, 1)
         * np.clip((deficit - 1.5 / max(reach, 1.0)) / 3.0, 0, 1) * flat)
    # never near the page edge: that is margin / scan-edge fade, not printed colour
    H, W = w.shape
    mx, my = max(8, int(0.04 * W)), max(8, int(0.04 * H))
    ex = np.clip((np.minimum(np.arange(W), W - 1 - np.arange(W)) - mx) / mx, 0, 1)
    ey = np.clip((np.minimum(np.arange(H), H - 1 - np.arange(H)) - my) / my, 0, 1)
    if box is None:
        w = w * ey[:, None] * ex[None, :]
    else:                                                               # only inside the marked box (soft edge)
        bm = np.zeros((H, W), np.float32)
        bm[max(int(box[1] * H), 0):int(round(box[3] * H)), max(int(box[0] * W), 0):int(round(box[2] * W))] = 1.0
        w = w * cv2.GaussianBlur(bm, (0, 0), 4.0)
    shift = np.minimum(deficit, 26.0)[..., None] * unit * w[..., None]
    if float((w > 0.2).sum()) / (page_px or w.size) < (0.001 if box is None else 0.0001):
        return out, 0.0
    shift = cv2.GaussianBlur(shift.astype(np.float32), (0, 0), 2.0)
    ab0 = lc[..., 1:3].copy()
    lc[..., 1:3] += shift
    cur = np.linalg.norm(lc[..., 1:3], axis=-1)
    lim = np.linalg.norm(lo[..., 1:3], axis=-1) + (RESTORE_HEADROOM if headroom is None else float(headroom))       # v0.36.40: not much more colour than the original showed (was +2: a faded colour came back no richer than the scan)
    lc[..., 1:3] *= np.where(cur > np.maximum(lim, np.linalg.norm(ab0, axis=-1)), np.maximum(lim, np.linalg.norm(ab0, axis=-1)) / np.maximum(cur, 1e-3), 1.0)[..., None]
    res = np.clip(cv2.cvtColor(lc, cv2.COLOR_LAB2RGB), 0, 1).astype(out.dtype)
    return res, float((w > 0.2).mean())


RESTORE_HEADROOM = 8.0       # v0.36.40 (loosened art rule): Lab chroma a restored colour may be richer than the ORIGINAL showed it (was 2.0)
NOISE_RELAX_FULL, NOISE_RELAX_NONE = 3.5, 6.0   # v0.36.41 'do not leave noisy scans grainier': the stronger 0.36.40 enhancement limits (colour headroom, black point) are used in full on a scan whose
                                                # measured noise (sigma on the 0..255 scale, flat paper) is at most the first; from the second up the 0.36.39 limits; in between, a smooth mix


def noise_relax(noise) -> float:
    """1.0 = a clean scan (the stronger 0.36.40 enhancement limits apply in full), 0.0 = a noisy scan (the 0.36.39 limits), smoothly in between. More colour headroom and a deeper black
    point lift the whole tonal range, so they also lift the grain of a noisy scan: the noisier the scan, the less of that extra is allowed."""
    try:
        n = float(noise)
    except (TypeError, ValueError):
        return 1.0
    if not math.isfinite(n):
        return 0.0
    return float(min(1.0, max(0.0, (NOISE_RELAX_NONE - n) / max(NOISE_RELAX_NONE - NOISE_RELAX_FULL, 1e-6))))


def _relaxed(strict: float, loose: float, rel: float) -> float:
    return float(strict + (loose - strict) * min(1.0, max(0.0, rel)))


RECOVER_MAX_GAIN = 2.6      # most a faded colour's chroma is multiplied by (at strength 1; ~4x at strength 2.5)
RECOVER_CHROMA_CAP = 85.0   # no colour is ever pushed past this chroma (Lab units): printed ink does not get more vivid
RECOVER_MIN_SHARE = 0.02    # less than this share of the box lifted = nothing faded was found


BLACK_PARAMS = {"patch": 0.012,        # click patch radius, as a share of the page width (at least 3 px)
                "luma_max": 0.32,      # the clicked spot must be this dark (0..1) or it is not black ink at all: nothing is changed
                "cap": 0.25,           # lifted-black mode: the black level is never taken higher than this per channel
                "dark_share": 0.35,    # the darkest share of the patch is the black (the rest may be a halftone dot, a highlight, paper)
                "lo": 0.28, "hi": 0.55,  # lifted-black mode: brightest-channel band over which the correction fades out
                "min_shift": 0.006,    # lifted-black mode: a black that is already this close to 0 needs no change
                "tint_chroma": 10.0,   # a clicked colour with at least this much colour (Lab chroma) is a TINTED black: that ink becomes black
                "hue0": 28.0, "hue1": 55.0,  # tinted mode: inks within hue0 degrees of the clicked hue turn fully black, none beyond hue1
                "bridge": 0.02,        # ... and areas split by lettering or rays (gaps up to 2% of the page width) count as one
                "light_up": 18.0,      # ... and never anything lighter than the click by more than this (Lab L)
                "max_share": 0.5}      # ... and the ink may not cover more than this share of the page


def _smooth(x, a, b):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def set_black_point(rgb, pt=None, box=None):
    """Click-to-set true black. The spot the person clicked (a small patch round `pt`, or the dragged `box`) is what the page's black ink
    should be. Its colour is measured (the darkest part of the patch, so a halftone dot or a highlight in the patch does not count), then:
      * a LIFTED / grey black (little colour): the page's darks are shifted so that colour becomes true black, per colour channel,
        (x - black) / (1 - black), fading out with the brightest channel of each pixel so paper, highlights and bright colours are untouched;
      * a TINTED black (a blue, purple or brown cast that is clearly colour, chroma 10 or more): that ink is turned into neutral black. Every
        pixel of the connected area round the click of the clicked hue (hue within 28 degrees fully, fading out by 55)
        and not lighter than it (by more than 18 L) goes to black: colour removed, lightness taken down, in proportion, so the texture and anti-aliased
        edges of lettering and halftone inside it stay. Other areas of the same colour elsewhere on the page are not touched.
    Guardrails: a spot that is not dark (lightness above 32%) is not black ink: nothing changes; lifted mode shifts at most 25% per channel and
    only ever darkens; a tinted colour that covers more than half the page is refused; a spot that is already black changes nothing.
    Returns (image, info) with info = {"applied", "black", "mode", "reason", "share"}; the input is never modified."""
    f, back = _as_float(rgb)
    info = {"applied": False, "black": None, "mode": "", "reason": "", "share": 0.0}
    if f is None:
        info["reason"] = "not a picture"
        return rgb, info
    H, W = f.shape[:2]
    if box is not None:
        bp = _box_px(box, H, W)
        if bp is None or bp[2] - bp[0] < 2 or bp[3] - bp[1] < 2:
            info["reason"] = "that box is empty"
            return rgb, info
        x0, y0, x1, y1 = bp
    else:
        try:
            cx, cy = float(pt[0]) * W, float(pt[1]) * H
        except Exception:
            info["reason"] = "no spot given"
            return rgb, info
        if not (math.isfinite(cx) and math.isfinite(cy)):
            info["reason"] = "no spot given"
            return rgb, info
        r = max(3, int(round(BLACK_PARAMS["patch"] * W)))
        x0, x1 = int(max(cx - r, 0)), int(min(cx + r + 1, W))
        y0, y1 = int(max(cy - r, 0)), int(min(cy + r + 1, H))
        if x1 - x0 < 2 or y1 - y0 < 2:
            info["reason"] = "that spot is off the page"
            return rgb, info
    patch = f[y0:y1, x0:x1].reshape(-1, 3)
    wl = np.array([0.299, 0.587, 0.114], np.float32)
    lum = patch @ wl
    n = max(12, int(len(lum) * BLACK_PARAMS["dark_share"]))
    idx = np.argsort(lum)[:min(n, len(lum))]
    b = np.median(patch[idx], axis=0).astype(np.float32)
    blum = float(b @ wl)
    info["black"] = tuple(round(float(v), 4) for v in b)
    if blum > BLACK_PARAMS["luma_max"]:
        info["reason"] = "that spot is not dark enough to be black ink (it is %d%% light)" % round(100 * blum)
        return rgb, info
    labb = cv2.cvtColor(b.reshape(1, 1, 3), cv2.COLOR_RGB2Lab).reshape(3)
    chroma = float(np.hypot(labb[1], labb[2]))
    if chroma >= BLACK_PARAMS["tint_chroma"]:
        return _black_tinted(f, back, (x0, y0, x1, y1), labb, info)
    b = np.clip(b, 0.0, BLACK_PARAMS["cap"])
    if float(b.max()) < BLACK_PARAMS["min_shift"]:
        info["reason"] = "that spot is already black"
        return rgb, info
    lin = np.clip((f - b[None, None, :]) / np.maximum(1.0 - b, 0.5)[None, None, :], 0.0, 1.0)
    V = _cmax(f)                                                   # the brightest channel: a saturated red or blue is not a dark
    w = (1.0 - _smooth(V, BLACK_PARAMS["lo"], BLACK_PARAMS["hi"]))[..., None]
    out = f + (lin - f) * w
    if float(np.abs(out - f).max()) < 0.002:
        info["reason"] = "that spot is already black"
        return rgb, info
    info["applied"], info["mode"] = True, "lifted"
    return back(np.clip(out, 0.0, 1.0)), info


def _black_tinted(f, back, patch_box, labb, info):
    """Tinted mode of set_black_point: turn the connected area of the clicked INK (same hue, as dark or darker) into neutral black.
    The area is picked by hue and darkness, not by an exact colour, because a printed dark blue varies a lot from deep navy to brighter blue."""
    P = BLACK_PARAMS
    H, W = f.shape[:2]
    x0, y0, x1, y1 = patch_box
    lab = cv2.cvtColor(np.ascontiguousarray(f), cv2.COLOR_RGB2Lab)
    L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]
    chroma = np.hypot(A, B)
    c0 = float(np.hypot(labb[1], labb[2]))
    dh = np.abs(np.degrees(np.arctan2(B, A) - np.arctan2(labb[2], labb[1])))
    dh = np.minimum(dh, 360.0 - dh)
    m = (1.0 - _smooth(dh, P["hue0"], P["hue1"]))                                          # the same hue
    m *= _smooth(chroma, 0.12 * c0, 0.3 * c0)                                              # that is clearly coloured (grey is black enough already)
    m *= 1.0 - _smooth(L - labb[0], P["light_up"] - 6.0, P["light_up"] + 8.0)              # and not lighter than the click (paper, light blue)
    core = (m > 0.3).astype(np.uint8)
    if not core[y0:y1, x0:x1].any():
        info["reason"] = "that spot is too varied to tell what colour to make black; click inside a solid area"
        return f, info
    k = int(max(3, round(P["bridge"] * W))) | 1                                            # lettering and rays cut a solid area into pieces: bridge them
    joined = cv2.morphologyEx(core, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    nlab, lbl = cv2.connectedComponents(joined, connectivity=8)
    keep = np.unique(lbl[y0:y1, x0:x1])
    keep = keep[keep > 0]
    comp = (np.isin(lbl, keep) & (core > 0)).astype(np.uint8)
    share = float(comp.mean())
    info["share"] = round(share, 4)
    if share > P["max_share"]:
        info["reason"] = "that colour covers %d%% of the page, which is too much to turn black" % round(100 * share)
        return f, info
    reach = cv2.GaussianBlur(cv2.dilate(comp, np.ones((5, 5), np.uint8)).astype(np.float32), (0, 0), 1.2)     # the anti-aliased rim joins in
    mm = np.clip(m * reach, 0.0, 1.0)
    out_lab = lab.copy()
    out_lab[..., 0] = L * (1.0 - 0.94 * mm)
    out_lab[..., 1] = A * (1.0 - mm)
    out_lab[..., 2] = B * (1.0 - mm)
    out = np.clip(cv2.cvtColor(out_lab.astype(np.float32), cv2.COLOR_Lab2RGB), 0.0, 1.0)
    out = np.where((mm > 1e-3)[..., None], out, f)                  # pixels the change does not reach are returned exactly as they were
    if float(np.abs(out - f).max()) < 0.01:
        info["reason"] = "that spot is already black"
        return f, info
    info["applied"], info["mode"] = True, "tinted"
    return back(out), info


def _good_strength(strength):
    """The strength as a finite positive float, or None (NaN, inf, text, zero and negatives do nothing)."""
    try:
        v = float(strength)
    except Exception:
        return None
    return v if math.isfinite(v) and v > 0 else None


def _lift_chroma(lc: np.ndarray, pc: np.ndarray, gain: np.ndarray, dtype=np.float32):
    """Multiply each pixel's chroma (relative to the paper tint `pc`) by `gain` (>= 1) in Lab `lc`, lightness untouched. The gain
    is smoothed (no patchwork), never takes a dot past RECOVER_CHROMA_CAP, and is backed off pixel by pixel to the largest value
    that still fits the RGB range, so a lifted colour is never clipped flat. Returns (RGB image, the gain actually used)."""
    gain = cv2.GaussianBlur(gain.astype(np.float32), (0, 0), 2.0)
    a, b = lc[..., 1] - pc[..., 0], lc[..., 2] - pc[..., 1]            # chroma vector relative to the paper tint
    gain = np.maximum(gain, 1.0)
    gain = np.minimum(gain, np.maximum(RECOVER_CHROMA_CAP / np.maximum(np.hypot(a, b), 1e-3), 1.0))
    Lx = lc[..., 0]

    def fits(k):
        t = cv2.cvtColor(np.stack([Lx, pc[..., 0] + a * k, pc[..., 1] + b * k], -1).astype(np.float32), cv2.COLOR_Lab2RGB)
        return (_cmin(t) >= 0.006) & (_cmax(t) <= 0.988)            # headroom: a lifted colour stops just short of flat 0 / 1 channels

    lo_k, hi_k = np.zeros_like(gain), np.ones_like(gain)
    full = fits(gain)
    for _ in range(5):
        mid = (lo_k + hi_k) / 2
        ok = fits(1.0 + (gain - 1.0) * mid)
        lo_k = np.where(ok, mid, lo_k)
        hi_k = np.where(ok, hi_k, mid)
    k = np.where(full, gain, 1.0 + (gain - 1.0) * lo_k)
    new = cv2.cvtColor(np.stack([Lx, pc[..., 0] + a * k, pc[..., 1] + b * k], -1).astype(np.float32), cv2.COLOR_Lab2RGB)
    return np.clip(new, 0, 1).astype(dtype), k


def _lift_region(f, lc, pc, gain, bx, pad=24):
    """_lift_chroma only where the gain can be above 1: the box plus a margin wider than the soft edge. The rest of the picture is
    returned exactly as it was (no colour-space round trip), and the work is a fraction of the page for a small box.
    Returns (RGB image, the gain actually used inside the box)."""
    H, W = f.shape[:2]
    x0, y0, x1, y1 = bx
    ya, yb, xa, xb = max(y0 - pad, 0), min(y1 + pad, H), max(x0 - pad, 0), min(x1 + pad, W)
    sub, k = _lift_chroma(lc[ya:yb, xa:xb], pc[ya:yb, xa:xb], gain[ya:yb, xa:xb], np.float32)
    res = f.astype(np.float32, copy=True)
    res[ya:yb, xa:xb] = sub
    return res, k[y0 - ya:y1 - ya, x0 - xa:x1 - xa]


def _hue_targets(dab: np.ndarray, sel: np.ndarray):
    """Typical rich chroma for each of 12 hue families of the page (80th percentile of the chroma of the clearly
    coloured, flat pixels in `sel`). Returns a length-12 float array, NaN where the page has too little of that hue."""
    C = np.hypot(dab[..., 0], dab[..., 1])
    hue = np.degrees(np.arctan2(dab[..., 1], dab[..., 0])) % 360
    bins = (hue // 30).astype(np.int32) % 12
    need = max(300, int(0.0005 * C.size))
    t = np.full(12, np.nan, np.float32)
    for i in range(12):
        m = sel & (bins == i)
        if int(m.sum()) >= need:
            t[i] = float(np.percentile(C[m], 80))
    return t


def recover_faded_colour(ref: np.ndarray, out: np.ndarray, box, strength: float = 1.0):
    """Manual 'Recover faded colour': inside `box` (fractions x0,y0,x1,y1 of the page) printed ink that looks washed out
    (it has its colour's hue but too little chroma) gets its chroma raised toward what the SAME hue shows in the clearly
    coloured, flat areas of the rest of the page (80th percentile, never above RECOVER_CHROMA_CAP, never more than
    RECOVER_MAX_GAIN times what is there). Where the page has too little of that hue to judge, the lift is a gentle
    1.5x. Colour only: lightness is never changed (so linework and shading do not get muddier), and the lift is backed
    off where it would not fit the colour range. Protected: paper, highlights and white (neutral or very light pixels),
    black ink and dark areas, edges / linework (flat areas only), pixels that had no colour in the ORIGINAL (`ref`), and
    anything outside the box (soft edge). Returns (image, share of the box that was lifted); (out, 0.0) when `ref` is
    missing or a different size, the box is too small, or nothing faded was found."""
    strength = _good_strength(strength)
    if strength is None or ref is None or out is None or not isinstance(ref, np.ndarray) or ref.shape != getattr(out, "shape", None):
        return out, 0.0
    out0 = out
    out, back = _as_float(out)
    ref, _b = _as_float(ref)
    if out is None or ref is None:
        return out0, 0.0
    H, W = out.shape[:2]
    bx = _box_px(box, H, W)
    if bx is None:
        return out0, 0.0
    x0, y0, x1, y1 = bx
    if x1 - x0 < 6 or y1 - y0 < 6 or H < 96 or W < 96:
        return out0, 0.0
    f = np.ascontiguousarray(out, dtype=np.float32)
    lc = cv2.cvtColor(f, cv2.COLOR_RGB2LAB)
    lo = cv2.cvtColor(np.ascontiguousarray(ref, dtype=np.float32), cv2.COLOR_RGB2LAB)
    pc, po = _paper_ab(out), _paper_ab(ref)
    zero = np.zeros((H, W, 2), np.float32)
    pc = zero if pc is None else pc
    po = zero if po is None else po
    # Printed colour is often halftone (Ben-Day dots): every measurement is taken on the dots' AVERAGE (blur wider than
    # the dot pitch), so a dotted area reads as one even, faded colour instead of as "edges everywhere".
    sg = max(2.5, 3.5 * max(H, W) / 1800.0)
    sm = lambda a: cv2.GaussianBlur(a, (0, 0), sg)
    dab = sm(lc[..., 1:3]) - pc                                        # printed colour left on the page, paper tint removed
    dref = sm(lo[..., 1:3]) - po                                       # ... and what the original showed
    C = np.hypot(dab[..., 0], dab[..., 1])
    Cref = np.hypot(dref[..., 0], dref[..., 1])
    L = cv2.GaussianBlur(lc[..., 0], (0, 0), 1.5)                      # lightness stays fine-grained: black dots / lines show
    Ls = sm(lc[..., 0])
    gx, gy = cv2.Sobel(Ls, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(Ls, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy) / 8.0
    flat = np.clip(1.0 - grad / 3.0, 0, 1)                             # not on real edges / linework (dots average out)
    # what this page's colours look like when rich: from clearly coloured, flat pixels OUTSIDE the box
    inside = np.zeros((H, W), bool)
    inside[y0:y1, x0:x1] = True
    inner = np.zeros((H, W), bool)
    inner[int(0.04 * H):H - int(0.04 * H), int(0.04 * W):W - int(0.04 * W)] = True
    ctx = (~inside) & inner & (C > 14.0) & (Ls > 30.0) & (Ls < 95.0) & (grad < 1.0)
    tgt = _hue_targets(dab, ctx)
    hue = np.degrees(np.arctan2(dab[..., 1], dab[..., 0])) % 360
    p = hue / 30.0 - 0.5
    i0 = np.floor(p).astype(np.int32)
    fr = (p - i0).astype(np.float32)
    t0, t1 = tgt[i0 % 12], tgt[(i0 + 1) % 12]
    fallback = np.minimum(C * 1.5, 60.0)
    both = np.where(np.isnan(t0), t1, np.where(np.isnan(t1), t0, t0 * (1 - fr) + t1 * fr))
    target = np.where(np.isnan(both), fallback, both)
    target = np.maximum(target, np.minimum(Cref * 1.0, RECOVER_CHROMA_CAP))   # cleaning took this colour off: at least what the original showed here
    target = np.minimum(target, RECOVER_CHROMA_CAP)
    sg_ = min(max(float(strength), 0.1), 2.5)                          # 1.0 = gentle; 2.5 = strongest the slider offers
    want = np.minimum(target, C * (1.0 + (RECOVER_MAX_GAIN - 1.0) * sg_))      # never more than the gain limit (2x at 1.0, 3x at 2.0)
    deficit = np.maximum(want - C, 0.0) * min(sg_, 2.0)
    # protections
    has_colour = np.clip((C - 4.0) / 6.0, 0, 1)                        # neutral paper / grey / black ink: nothing to lift
    not_light = np.clip((97.0 - Ls) / 5.0, 0, 1)                       # highlights and white
    not_dark = np.clip((Ls - 30.0) / 12.0, 0, 1)                       # black ink and deep shadow
    was_coloured = np.clip((Cref - 2.0) / 4.0, 0, 1)                   # no colour in the original = nothing to recover
    bm = np.zeros((H, W), np.float32)
    bm[y0:y1, x0:x1] = 1.0
    w = (cv2.GaussianBlur(bm, (0, 0), 4.0) * has_colour * not_light * not_dark * was_coloured * flat
         * np.clip((deficit - 1.0) / 3.0, 0, 1))
    area = float((y1 - y0) * (x1 - x0))
    if float((w > 0.2).sum()) / area < RECOVER_MIN_SHARE:
        return out0, 0.0
    gain = 1.0 + w * deficit / np.maximum(C, 1e-3)
    res, k = _lift_region(f, lc, pc, gain, (x0, y0, x1, y1))
    share = float(((k - 1.0) > 0.02).mean())
    if share < RECOVER_MIN_SHARE:
        return out0, 0.0
    return back(res), share


STRENGTHEN_STEP = 0.40     # chroma added per 1.0 of strength by the manual 'Strengthen colour' tool (strength 1.5 = +60 %)


TOOL_PAD = 0.03            # v0.37.54: the part of the page a colour tool works on is the box widened by this share of the page (at least 48 px)


def strengthen_colour(ref, out: np.ndarray, box, strength: float = 1.0):
    """Manual 'Strengthen colour' (a drag box, fractions x0,y0,x1,y1 of the page): the printed colour inside the box is made
    clearly stronger. Two parts, both colour only (lightness never changes):
      1. whatever cleaning took off compared with the ORIGINAL is put back (`restore_colour`, now also on halftone areas), then
      2. every coloured pixel's chroma is raised by STRENGTHEN_STEP x strength (so a visible change even when the page is
         already as rich as the original, which the colour steps often make it), never above RECOVER_CHROMA_CAP and always
         backed off to what fits the RGB range with headroom, so nothing is clipped flat or blown out.
    Protected: paper, white and highlights, black ink and deep shadow, edges / linework (halftone dots are measured on their
    average), neutral greys, and everything outside the box (soft edge). Returns (image, share of the box that changed);
    (out, 0.0) when the box is too small or nothing coloured is in it."""
    strength = _good_strength(strength)
    if strength is None:
        return out, 0.0
    out0 = out
    out, back = _as_float(out)
    if out is None:
        return out0, 0.0
    H, W = out.shape[:2]
    bx = _box_px(box, H, W)
    if bx is None:
        return out0, 0.0
    x0, y0, x1, y1 = bx
    if x1 - x0 < 6 or y1 - y0 < 6 or H < 96 or W < 96:
        return out0, 0.0
    if ref is not None:
        ref, _b = _as_float(ref)
    # v0.37.54 (a small box took as long as the whole page: several seconds): only the paper's own colour is read off the page; the rest is done on the part
    # round the box (TOOL_PAD of the page: wider than every blur below)
    pc = _paper_ab(out)
    pad = max(48, int(TOOL_PAD * max(H, W)))
    qx0, qy0, qx1, qy1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)
    part = (slice(qy0, qy1), slice(qx0, qx1))
    page, out = out, np.ascontiguousarray(out[part])
    cur = out
    if ref is not None and ref.shape == page.shape and pc is not None:
        try:
            hq, wq = out.shape[:2]
            cur, _f = restore_colour(np.ascontiguousarray(ref[part]), out, 1.0, box=((x0 - qx0) / wq, (y0 - qy0) / hq, (x1 - qx0) / wq, (y1 - qy0) / hq),
                                     paper=(_paper_ab(ref)[part], pc[part]), page_px=H * W)
        except Exception:
            cur = out
    f = np.ascontiguousarray(cur, dtype=np.float32)
    lc = cv2.cvtColor(f, cv2.COLOR_RGB2LAB)
    pc = np.zeros(out.shape[:2] + (2,), np.float32) if pc is None else pc[part]
    x0, y0, x1, y1 = x0 - qx0, y0 - qy0, x1 - qx0, y1 - qy0
    sg = max(2.5, 3.5 * max(H, W) / 1800.0)                            # halftone: measure on the dots' average
    sm = lambda a: cv2.GaussianBlur(a, (0, 0), sg)
    dab = sm(lc[..., 1:3]) - pc
    C = np.hypot(dab[..., 0], dab[..., 1])
    Ls = sm(lc[..., 0])
    gx, gy = cv2.Sobel(Ls, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(Ls, cv2.CV_32F, 0, 1, ksize=3)
    flat = np.clip(1.0 - (np.hypot(gx, gy) / 8.0) / 3.0, 0, 1)
    bm = np.zeros(out.shape[:2], np.float32)
    bm[y0:y1, x0:x1] = 1.0
    w = (cv2.GaussianBlur(bm, (0, 0), 4.0) * np.clip((C - 5.0) / 6.0, 0, 1) * np.clip((97.0 - Ls) / 5.0, 0, 1)
         * np.clip((Ls - 28.0) / 12.0, 0, 1) * flat)
    want = np.minimum(C * (1.0 + STRENGTHEN_STEP * min(strength, 2.5)), RECOVER_CHROMA_CAP)
    gain = 1.0 + w * np.maximum(want - C, 0.0) / np.maximum(C, 1e-3)
    res, k = _lift_region(f, lc, pc, gain, (x0, y0, x1, y1))
    share = float(((k - 1.0) > 0.02).mean())
    if share < RECOVER_MIN_SHARE and cur is out:
        return out0, 0.0
    done = page.astype(np.float32, copy=True)
    done[part] = res
    return back(done), max(share, RECOVER_MIN_SHARE)


# The inks a Golden / Silver Age comic could print: yellow, red and blue at 0, 25, 50, 75 and 100 % (halftone dots), 125 colours as
# Lab (L, a, b) with the paper white. The 64 combinations of 0 / 25 / 50 / 100 % are measured from a reference colour chart (a clean
# digital table that matches the Chemical Color Plate Corp. chart and the Golden Age colour chart); the 61 that use the 75 % step
# (silver-age guides) come from a subtractive ink-mixing model fitted to those swatches (fit error about 3 % in linear light).
COMIC_PALETTE = {
    "Y0 R0 B0": (98.6, 0.0, 0.0),
    "Y0 R0 B25": (87.6, -9.6, -13.7),
    "Y0 R0 B50": (77.6, -17.0, -28.2),
    "Y0 R0 B75": (73.5, -10.5, -34.2),
    "Y0 R0 B100": (65.5, -13.4, -42.8),
    "Y0 R25 B0": (84.8, 18.8, -3.7),
    "Y0 R25 B25": (74.8, 9.1, -17.0),
    "Y0 R25 B50": (66.5, -1.2, -29.4),
    "Y0 R25 B75": (61.2, 0.5, -35.3),
    "Y0 R25 B100": (55.5, -5.3, -45.2),
    "Y0 R50 B0": (72.3, 39.3, -5.5),
    "Y0 R50 B25": (63.2, 26.9, -19.4),
    "Y0 R50 B50": (56.0, 16.0, -31.3),
    "Y0 R50 B75": (51.7, 10.8, -37.1),
    "Y0 R50 B100": (45.5, 0.7, -44.9),
    "Y0 R75 B0": (64.7, 53.8, -6.6),
    "Y0 R75 B25": (53.8, 42.0, -21.8),
    "Y0 R75 B50": (47.4, 34.3, -31.5),
    "Y0 R75 B75": (41.1, 25.6, -40.8),
    "Y0 R75 B100": (34.4, 14.1, -51.2),
    "Y0 R100 B0": (50.7, 80.4, -8.0),
    "Y0 R100 B25": (42.3, 67.9, -21.5),
    "Y0 R100 B50": (35.5, 55.3, -33.5),
    "Y0 R100 B75": (26.2, 54.4, -50.4),
    "Y0 R100 B100": (25.4, 31.9, -53.4),
    "Y25 R0 B0": (96.6, -5.8, 22.1),
    "Y25 R0 B25": (85.6, -15.4, 7.8),
    "Y25 R0 B50": (75.8, -26.0, -4.8),
    "Y25 R0 B75": (70.8, -22.4, -12.0),
    "Y25 R0 B100": (63.0, -25.6, -24.9),
    "Y25 R25 B0": (83.4, 15.4, 17.5),
    "Y25 R25 B25": (73.5, 4.3, 1.5),
    "Y25 R25 B50": (64.6, -8.4, -9.3),
    "Y25 R25 B75": (58.8, -10.2, -15.1),
    "Y25 R25 B100": (53.1, -19.2, -26.1),
    "Y25 R50 B0": (71.0, 35.6, 12.4),
    "Y25 R50 B25": (62.1, 23.8, -1.7),
    "Y25 R50 B50": (54.6, 10.7, -14.0),
    "Y25 R50 B75": (49.5, 1.2, -18.5),
    "Y25 R50 B100": (43.6, -10.5, -30.3),
    "Y25 R75 B0": (63.4, 50.7, 11.5),
    "Y25 R75 B25": (52.2, 37.7, -4.3),
    "Y25 R75 B50": (45.5, 28.5, -14.0),
    "Y25 R75 B75": (39.0, 17.2, -23.8),
    "Y25 R75 B100": (31.5, 1.3, -35.6),
    "Y25 R100 B0": (50.0, 77.7, 5.2),
    "Y25 R100 B25": (41.8, 64.5, -8.5),
    "Y25 R100 B50": (35.6, 52.6, -19.2),
    "Y25 R100 B75": (23.8, 48.7, -35.7),
    "Y25 R100 B100": (23.7, 22.7, -41.0),
    "Y50 R0 B0": (94.7, -9.9, 46.4),
    "Y50 R0 B25": (84.1, -20.3, 30.7),
    "Y50 R0 B50": (74.6, -32.0, 15.5),
    "Y50 R0 B75": (69.2, -30.3, 5.4),
    "Y50 R0 B100": (61.0, -37.7, -5.0),
    "Y50 R25 B0": (82.0, 14.2, 36.1),
    "Y50 R25 B25": (72.1, -1.0, 22.9),
    "Y50 R25 B50": (63.6, -14.0, 10.0),
    "Y50 R25 B75": (57.4, -17.3, 0.7),
    "Y50 R25 B100": (51.8, -30.8, -8.4),
    "Y50 R50 B0": (70.3, 33.1, 32.0),
    "Y50 R50 B25": (61.3, 20.4, 16.1),
    "Y50 R50 B50": (53.8, 6.5, 3.0),
    "Y50 R50 B75": (48.1, -5.1, -3.9),
    "Y50 R50 B100": (41.7, -20.4, -15.8),
    "Y50 R75 B0": (62.6, 49.1, 25.1),
    "Y50 R75 B25": (51.3, 35.0, 9.5),
    "Y50 R75 B50": (44.4, 24.8, -0.5),
    "Y50 R75 B75": (37.7, 11.9, -10.5),
    "Y50 R75 B100": (30.0, -8.8, -22.5),
    "Y50 R100 B0": (50.0, 75.5, 19.2),
    "Y50 R100 B25": (41.4, 61.4, 5.8),
    "Y50 R100 B50": (35.1, 47.5, -6.8),
    "Y50 R100 B75": (22.3, 44.9, -23.9),
    "Y50 R100 B100": (23.0, 13.1, -27.2),
    "Y75 R0 B0": (94.0, -12.0, 58.1),
    "Y75 R0 B25": (81.6, -21.7, 43.2),
    "Y75 R0 B50": (74.5, -29.0, 34.2),
    "Y75 R0 B75": (67.9, -37.7, 25.7),
    "Y75 R0 B100": (61.5, -49.6, 16.8),
    "Y75 R25 B0": (81.0, 9.2, 51.0),
    "Y75 R25 B25": (69.3, -3.1, 36.3),
    "Y75 R25 B50": (62.4, -12.3, 27.4),
    "Y75 R25 B75": (56.1, -23.7, 19.0),
    "Y75 R25 B100": (49.6, -39.9, 9.8),
    "Y75 R50 B0": (71.7, 26.5, 46.0),
    "Y75 R50 B25": (60.2, 12.9, 31.1),
    "Y75 R50 B50": (53.4, 2.3, 22.1),
    "Y75 R50 B75": (47.0, -10.9, 13.1),
    "Y75 R50 B100": (40.0, -31.3, 3.2),
    "Y75 R75 B0": (61.9, 47.6, 40.3),
    "Y75 R75 B25": (50.5, 32.7, 25.4),
    "Y75 R75 B50": (43.5, 21.4, 15.5),
    "Y75 R75 B75": (36.5, 7.0, 5.2),
    "Y75 R75 B100": (28.4, -19.1, -7.0),
    "Y75 R100 B0": (50.5, 75.6, 34.0),
    "Y75 R100 B25": (38.5, 61.7, 17.2),
    "Y75 R100 B50": (30.5, 52.5, 5.2),
    "Y75 R100 B75": (21.0, 41.5, -9.4),
    "Y75 R100 B100": (5.2, 19.8, -35.1),
    "Y100 R0 B0": (92.4, -15.5, 90.8),
    "Y100 R0 B25": (82.3, -25.6, 75.6),
    "Y100 R0 B50": (72.4, -38.3, 58.0),
    "Y100 R0 B75": (66.7, -45.0, 54.8),
    "Y100 R0 B100": (57.7, -54.5, 33.9),
    "Y100 R25 B0": (80.2, 9.0, 81.0),
    "Y100 R25 B25": (70.9, -5.8, 63.2),
    "Y100 R25 B50": (62.4, -20.2, 48.2),
    "Y100 R25 B75": (55.0, -30.2, 46.1),
    "Y100 R25 B100": (48.9, -46.0, 24.4),
    "Y100 R50 B0": (68.6, 30.8, 69.1),
    "Y100 R50 B25": (60.5, 13.8, 53.6),
    "Y100 R50 B50": (52.6, 0.2, 39.5),
    "Y100 R50 B75": (45.9, -16.8, 39.1),
    "Y100 R50 B100": (39.6, -37.2, 15.5),
    "Y100 R75 B0": (61.3, 46.3, 61.3),
    "Y100 R75 B25": (49.8, 30.3, 48.4),
    "Y100 R75 B50": (42.6, 18.3, 39.8),
    "Y100 R75 B75": (35.5, 1.7, 30.7),
    "Y100 R75 B100": (27.0, -31.7, 19.4),
    "Y100 R100 B0": (49.8, 72.5, 52.3),
    "Y100 R100 B25": (41.8, 58.9, 36.4),
    "Y100 R100 B50": (34.4, 44.2, 22.1),
    "Y100 R100 B75": (19.8, 38.0, 16.2),
    "Y100 R100 B100": (21.2, 1.6, -2.6),
}


_PAL_LAB = np.array(list(COMIC_PALETTE.values()), np.float32)
PAL_INKONLY = (0.0005, 0.003)  # v0.36.40: share of the page that is printed colour (chroma 18+, away from the ink) below which a page is ink-only (the pull is off) and above which it is full
PAL_INKCOLOUR = (0.008, 0.020) # ... or share of the page whose DARK ink itself is coloured (a blue or red ink, chroma 25+, not the tan of aged paper): the same two limits
PAL_NEAR, PAL_NEAR_FADE = 52.0, 20.0     # palette colours within this distance (Lab) pull fully; the pull fades out over the next PAL_NEAR_FADE
PAL_INK_KEEP = 0.5       # share of the paper's own tint that printed ink keeps (ink layers mask the paper: they are not as tinted as bare paper)
PAL_LIGHTER = (1.08, 1.15)   # v0.36.78: a pixel this much lighter than its paper (linear light) starts to lose PAL_INK_KEEP, and has none of it from the second value on
PAL_WHITE = 0.985       # the neutral paper white the palette was whitened to (about #FBFBFB, OWL "10")


# --------------------------------------------------------------------------- #
# Newsstand colour: pull printed colour toward the Golden / Silver Age comic ink palette (once the paper is white)
# --------------------------------------------------------------------------- #


def _srgb_to_lin(c):
    return np.where(c <= 0.04045, c / 12.92, ((np.clip(c, 0, None) + 0.055) / 1.055) ** 2.4)


def _lin_to_srgb(c):
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.clip(c, 0, None) ** (1 / 2.4) - 0.055)


PAPER_ART_BAND = 0.06     # v0.37.3: inside the picture the paper colour the original is whitened by (Newsstand colour) stays within this of the page's typical paper (log; 0 = off)


def _paper_rgb(img: np.ndarray, art_band: bool = True):
    """Smooth full-size map of the paper's own colour (RGB) around every pixel, or None without usable paper (v0.36.78: art far from the paper's colour is not paper, see _paper_grid_checked)."""
    H, W = img.shape[:2]
    g = _paper_grid_checked(img)
    if g is None:
        return None
    F, wts = g[2].astype(np.float32), g[3]
    if art_band and PAPER_ART_BAND > 0.0 and (wts > 0).any():
        # v0.37.3 (Willie Williams 27: 'it lightened the image down that side ... the T in Torance'): the paper map is spread from the paper into the
        # picture, so beside a browned outer margin the 'paper under the art' read dark brown. Newsstand colour whitens the original by it to judge
        # each ink: the T (beside the margin) was whitened far harder than the R, read pink, and was moved to pink ink while the R stayed red. Away
        # from paper the map may differ from the page's typical paper by PAPER_ART_BAND at most (log, per channel; soft): an ink is judged alike
        # across the page.
        ok = wts > 0
        typ = np.median(F[ok], axis=0)
        near = np.clip(cv2.GaussianBlur(ok.astype(np.float32), (0, 0), 2.0) * 3.0, 0.0, 1.0)[..., None]   # (a card dense with text, paper all round it, is paper)
        lf, lt = np.log(np.maximum(F, 1e-3)), np.log(np.maximum(typ, 1e-3))
        dv = np.minimum(lf - lt, 0.0)                                    # only paper DARKER (more stained) than typical is limited, never lighter
        capped = lf - dv + PAPER_ART_BAND * np.tanh(dv / PAPER_ART_BAND)
        F = np.exp(lf * near + capped * (1.0 - near)).astype(np.float32)
    return cv2.resize(F, (W, H), interpolation=cv2.INTER_CUBIC)


def whiten_like_chart(ref: np.ndarray, keep: float = PAL_INK_KEEP, art_band: bool = True):
    """The original with its paper made white the way the palette chart's paper was (each colour divided by the local paper
    colour in linear light), except that printed ink keeps `keep` of the paper's tint: an ink layer is not see-through
    paper, so dividing the whole tint out of it (keep 0) turns orange-red titles pink and skin and yellows pale and cool.
    None when the paper cannot be found."""
    pr = _paper_rgb(ref, art_band)
    if pr is None:
        return None
    rl, pl = _srgb_to_lin(np.clip(ref.astype(np.float32), 0, 1)), np.maximum(_srgb_to_lin(np.clip(pr, 0.02, 1)), 0.02)
    # v0.36.78 (the comet of Golden Age page 50): ink darkens the paper it is printed on, so a pixel clearly LIGHTER than its paper is not ink on it (it is paper that aged less, or a
    # pale area) and keeps none of the paper's tint: with half of it kept, a cream comet 17% lighter than the tan paper read as pale yellow ink. Pixels up to PAL_LIGHTER[0] (8%) lighter
    # than their paper (paper itself, with its grain) and everything darker are whitened as before; at PAL_LIGHTER[1] lighter and beyond, none of the tint is kept.
    # Only on aged paper (PAPER_AGED_C): on whiter paper the paper's tint is small and the golden pages must stay as they were.
    yr = (rl @ LUMA) / np.maximum(pl @ LUMA, 1e-4)
    _pab = cv2.cvtColor(np.clip(pr[::8, ::8], 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)[..., 1:3]
    aged = float(np.hypot(*np.median(_pab.reshape(-1, 2), axis=0))) >= PAPER_AGED_C
    kp = float(keep) * (np.clip((PAL_LIGHTER[1] - yr) / (PAL_LIGHTER[1] - PAL_LIGHTER[0]), 0.0, 1.0) if aged else np.ones_like(yr))[..., None]
    ex = 1.0 - kp
    lin = rl / pl ** ex * _srgb_to_lin(np.float32(PAL_WHITE)) ** ex
    return np.clip(_lin_to_srgb(lin), 0, 1).astype(np.float32)


PAL_LOOKUP_CHUNK = 2_500_000      # pixels x palette inks per piece: the 125-ink distance table is never built for the whole page (it was 4 GB at 2.5 MP)
PAL_LOOKUP_DOWN_MP = 1.2          # above this many megapixels the lookup runs on a smaller copy of the (already blurred) averages


def _palette_lookup(eL, ea, eb):
    """Soft nearest palette ink for every pixel of the average-colour maps: returns (tL, ta, tb, d2min), the colour of the soft
    ink match and the squared distance to the nearest ink. A soft match: a colour between two inks moves to a mix, never flips
    between them. Done piece by piece (bounded memory), and on a half / third size copy for big pages - the maps are Gaussian
    averages (sigma >= 2.5 px), so they are smooth and the result is scaled back up without visible change."""
    H, W = eL.shape
    P = _PAL_LAB
    ds = 1 if H * W <= PAL_LOOKUP_DOWN_MP * 1e6 else (2 if H * W <= 6e6 else 3)
    if ds > 1:
        sh = (max(1, W // ds), max(1, H // ds))
        eL, ea, eb = (cv2.resize(x, sh, interpolation=cv2.INTER_AREA) for x in (eL, ea, eb))
    h, w = eL.shape
    out = [np.empty((h, w), np.float32) for _ in range(4)]
    rows = max(8, int(PAL_LOOKUP_CHUNK // (max(w, 1) * len(P))))
    for y0 in range(0, h, rows):
        sl = slice(y0, min(h, y0 + rows))
        d2 = 0.5 * (eL[sl, :, None] - P[:, 0]) ** 2 + (ea[sl, :, None] - P[:, 1]) ** 2 + (eb[sl, :, None] - P[:, 2]) ** 2
        d2min = d2.min(-1, keepdims=True)
        wt = np.exp(-(d2 - d2min) / (2 * 9.0 ** 2))
        wt /= wt.sum(-1, keepdims=True)
        out[0][sl], out[1][sl], out[2][sl] = (wt * P[:, 0]).sum(-1), (wt * P[:, 1]).sum(-1), (wt * P[:, 2]).sum(-1)
        out[3][sl] = d2min[..., 0]
    if ds > 1:
        out = [cv2.resize(x, (W, H), interpolation=cv2.INTER_LINEAR) for x in out]
    return out[0], out[1], out[2], out[3]


def match_palette(rgb: np.ndarray, strength: float = 1.0, ref: np.ndarray = None, art_band: bool = True, tan: bool = False):
    """'Newsstand colour': printed colour that is plausibly one of the Golden Age ink colours (COMIC_PALETTE) is moved
    toward it, so a cleaned page reads like the copy that stood on the newsstand, not like a scan of an aged one.
    Which palette colour a patch should be is judged from the ORIGINAL scan with its own paper made white (`ref`; falls
    back to the cleaned page), because cleaning can turn pale yellows pink or grey. The move is made on the dots'
    AVERAGE colour (halftone stays halftone: no dot is moved or blurred) as a small shift of colour and lightness that
    each coloured pixel carries in proportion to how coloured it is, so paper gaps and black ink / linework are not
    touched. A colour that is not near any palette ink is left alone. Colour only: nothing is drawn, no edge moves.
    strength 0 = off, 1 = full pull. `tan` (v0.37.75): pale tan paper; the original read against it with half its tint kept looks darker than its inks are, so
    light inks keep their lightness and only their hue is moved, and light skin is moved whole. Returns (image, share of the page changed noticeably)."""
    if strength <= 0 or rgb.ndim != 3:
        return rgb, 0.0
    H, W = rgb.shape[:2]
    if H < 96 or W < 96:
        return rgb, 0.0
    f = np.ascontiguousarray(rgb, np.float32)
    lab = cv2.cvtColor(f, cv2.COLOR_RGB2LAB)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    C = np.hypot(a, b)
    # v0.36.40 'The original is heavily aged. The cleaned version left much of this as yellow tint around the letters.': on a page with no printed colour (black ink on aged
    # paper) the dark-tan blend at every letter's edge was taken for a pale ink and pulled to yellow. Printed colour is judged AWAY from the ink (the edge blends do not count).
    r_ = max(3, int(round(max(H, W) / 450.0)))
    near_ink = cv2.dilate((L < 45.0).astype(np.uint8), np.ones((2 * r_ + 1, 2 * r_ + 1), np.uint8)) > 0
    share = float((((C >= 18.0) & (L >= 45.0) & (L < 95.0)) & ~near_ink).mean())
    lo_, hi_ = PAL_INKONLY
    page_gate = float(np.clip((share - lo_) / (hi_ - lo_), 0.0, 1.0))
    if page_gate < 1.0:                                                 # a page printed in ONE coloured ink (a blue-ink ad) has its colour in the dark ink itself
        hue_ = np.degrees(np.arctan2(b, a)) % 360.0
        ink_col = float((((L > 8.0) & (L < 45.0) & (C >= 25.0)) & ~((hue_ >= 35.0) & (hue_ <= 115.0))).mean())
        lo2, hi2 = PAL_INKCOLOUR
        page_gate = max(page_gate, float(np.clip((ink_col - lo2) / (hi2 - lo2), 0.0, 1.0)))
    if page_gate <= 0.0:
        return rgb, 0.0
    strength = float(strength) * page_gate
    pm = (L > 88) & (C < 12)                                            # the paper's own tint (it should already be near neutral)
    pa, pb = (float(np.median(a[pm])), float(np.median(b[pm]))) if int(pm.sum()) > 0.02 * H * W else (0.0, 0.0)
    va, vb = a - pa, b - pb
    ev = None                                                           # colour evidence: the whitened original, else the page itself
    if ref is not None and ref.shape == rgb.shape:
        try:
            wr = whiten_like_chart(ref, art_band=art_band)
            ev = None if wr is None else cv2.cvtColor(wr, cv2.COLOR_RGB2LAB)
        except Exception:
            ev = None
    if ev is None:
        ev = lab
    sg = max(2.5, 3.5 * max(H, W) / 1800.0)
    blur = lambda x, s=sg: cv2.GaussianBlur(x, (0, 0), s)
    w = np.clip((L - 35.0) / 10.0, 0, 1) * np.clip((ev[..., 0] - 35.0) / 10.0, 0, 1)      # black ink does not take part in the averages
    ws = np.maximum(blur(w), 1e-3)
    avg = lambda x: blur(x * w) / ws
    mL, ma, mb = avg(L), avg(va), avg(vb)                               # the cleaned page's average colour
    eL, ea, eb = avg(ev[..., 0]), avg(ev[..., 1]), avg(ev[..., 2])      # the evidence's average colour
    eC = np.hypot(ea, eb)
    Ls = blur(L)
    pink = np.clip((ma - 1.5) / 2.0, 0.0, 1.0) if tan else 0.0          # (light skin only: a yellow this faint is what the paper kept of its stain)
    grad = np.hypot(cv2.Sobel(Ls, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(Ls, cv2.CV_32F, 0, 1, ksize=3)) / 8.0
    paperlike = blur(((L > 92.0) & (C < (7.0 - 3.0 * pink if tan else 7.0))).astype(np.float32), 1.5 * sg)              # blank paper (and pale cream) is never recoloured
    reliable = np.clip(1.0 - grad / 5.0, 0, 1) * np.clip(1.0 - 2.0 * paperlike, 0, 1) * np.clip((np.maximum(eC, np.hypot(ma, mb)) - 5.0 + pink * (5.0 - PAL_LIGHT_EC[0])) / (6.0 - pink * (6.0 - PAL_LIGHT_EC[1] + PAL_LIGHT_EC[0])), 0, 1) * np.clip((ws - 0.3) / 0.3, 0, 1)
    tL, ta, tb, d2min = _palette_lookup(eL, ea, eb)
    near = np.clip((PAL_NEAR + PAL_NEAR_FADE - np.sqrt(d2min)) / PAL_NEAR_FADE, 0, 1)        # only colours that are plausibly one of the palette inks
    near = blur(near * reliable, 2 * sg) / np.maximum(blur(reliable, 2 * sg), 1e-3)      # the same judgement across a whole area (no patches)
    pull = min(float(strength), 1.0) * near * reliable
    dA, dB = np.clip(ta - ma, -30, 30) * pull, np.clip(tb - mb, -30, 30) * pull      # average-level move, in colour ...
    dL = np.clip(tL - mL, -10.0, 10.0) * pull                                           # ... and lightness
    if tan:
        dL = np.where(dL < 0, dL * (1.0 - np.clip((mL - PAL_LIGHT_L[0]) / (PAL_LIGHT_L[1] - PAL_LIGHT_L[0]), 0, 1)), dL)
    sgp = 1.2 * sg
    rel = blur(reliable, sgp)
    ext = lambda x: blur(x * reliable, sgp) / np.maximum(rel, 1e-3)                  # carry the move out to edge pixels
    fa, fb, fl = ext(dA / np.maximum(pull, 1e-3)), ext(dB / np.maximum(pull, 1e-3)), ext(dL / np.maximum(pull, 1e-3))
    amount = np.clip(ext(pull) / 1.0, 0, 1) * np.clip(rel / 0.15, 0, 1)
    pc = np.hypot(va, vb)
    carry = np.clip(pc / np.maximum(np.hypot(ma, mb), 3.0), 0, 4.0)                  # a dot carries the move of its whole neighbourhood
    gate = np.clip((pc - 3.0 + 1.5 * pink) / (6.0 - 3.0 * pink) if tan else (pc - 3.0) / 6.0, 0, 1) * np.clip((L - 30.0) / 12.0, 0, 1)
    k = amount * gate
    sa, sb_, sl = fa * k * carry, fb * k * carry, fl * k * np.minimum(carry, 2.0)

    def build(t):
        return cv2.cvtColor(np.stack([np.clip(L + sl * t, 0, 100), a + sa * t, b + sb_ * t], -1).astype(np.float32), cv2.COLOR_LAB2RGB)

    def fits(img):
        return (img.min(-1) >= -0.002) & (img.max(-1) <= 1.002)

    full = build(1.0)
    ok = fits(full)
    if not ok.all():                                                    # back the move off where it would leave the colour range
        lo, hi = np.zeros((H, W), np.float32), np.ones((H, W), np.float32)
        for _ in range(5):
            mid = (lo + hi) / 2
            good = fits(build(mid))
            lo, hi = np.where(good, mid, lo), np.where(good, hi, mid)
        t = np.where(ok, 1.0, lo)
        full = cv2.cvtColor(np.stack([np.clip(L + sl * t, 0, 100), a + sa * t, b + sb_ * t], -1).astype(np.float32), cv2.COLOR_LAB2RGB)
    out = np.clip(full, 0, 1).astype(rgb.dtype)
    changed = float((_cmax(np.abs(out.astype(np.float32) - f)) > 0.02).mean())
    return out, changed

"""Stains: on printed colour, at the edges of the paper, on a black page, and the Spot tool's stain fix."""
from __future__ import annotations

import math

import cv2
import numpy as np

from cleaning.basics import Options, _cmax, _page_paper_lab
from cleaning.paper import BARE_WHITE, INK_MAX_GAIN, LUMA, _gain_ok, _ink_layer, bare_paper, paper_network, whiten_bare_paper
from cleaning.specks import _lines_run_on, glyph_keep

# ==== the code ====


INK_MIN_REF = 0.006       # an ink (colour group) must cover >= 0.6% of the page to count as evidence
INK_CLEAN_VOTE = 0.3      # weight of a clean ink's 'no change' vote against a stained ink's vote
INK_MIN_DEPTH = 0.06      # the paper must show an uneven stain at least this deep (log gain, ~6%)
INK_DEPTH_K = 1.0         # ink may be corrected up to this multiple of the paper's own stain depth at that spot
INK_MIN_AREA = 0.004      # fraction of the page that must actually change, otherwise do nothing


DEFAULT_STAIN_DIR = np.array([0.14, 0.38, 0.91], np.float32)    # typical aged-paper tint: blue absorbed most


INK_FIX_DARK_L, INK_FIX_NEUTRAL_C = 68.0, 16.0   # v0.36.82: ... nor a pixel darker than this (Lab L, fully from 10 below) that is about colourless (chroma under this, fully 6 below)
INK_FIX_BLACK_Y = 0.22          # v0.36.82: Stain on printed colour never lightens a pixel darker than this (luma): black ink, also as the paper step lifted it


def correct_ink_residual(rgb: np.ndarray, opts: Options, notes: list, width: int = 900, K: int = 24,
                         cell: int = 50, stain_dir=None, depth_map=None, _dbg=None, aged: bool = False):
    """Undo smooth brown/yellow stains that sit on printed colour, using the SAME ink elsewhere on the page.

    Colours are grouped into the page's inks. A group that looks like a stained version of a cleaner
    group (darker, yellower, blue absorbed most) votes for the gain that would match it. Votes from every
    ink are pooled into one *smooth* gain field, so a stain is removed only where it is page-scale and
    consistent; small local shading, hard edges and linework are never touched. Only colour changes.
    Returns (rgb, stats) or None when nothing needs doing."""
    if depth_map is None or float(np.max(depth_map)) < INK_MIN_DEPTH:
        return None            # no uneven paper stain on this page: nothing ties a colour drift to a stain
    H, W = rgb.shape[:2]
    _, lab, flat, paperlike = _ink_layer(rgb, width)
    h, w = lab.shape[:2]
    page = float(h * w)
    if flat.sum() < 0.03 * page:
        return None
    ys, xs = np.nonzero(flat)
    rng = np.random.default_rng(1234)
    pick = rng.choice(len(ys), size=min(len(ys), 40000), replace=False)
    kk = int(min(K, max(4, len(pick) // 400)))
    cv2.setRNGSeed(1234)
    _, _, cen = cv2.kmeans(lab[ys[pick], xs[pick]].astype(np.float32), kk, None,
                           (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5), 3, cv2.KMEANS_PP_CENTERS)
    pts = lab[flat]
    best = np.full(len(pts), np.inf, np.float32)
    idx = np.zeros(len(pts), np.int32)
    for c in range(kk):
        d = ((pts - cen[c]) ** 2).sum(1)
        m = d < best
        best[m], idx[m] = d[m], c
    sizes = np.bincount(idx, minlength=kk)
    big = [c for c in range(kk) if sizes[c] >= INK_MIN_REF * page]
    if len(big) < 2:
        return None
    cen_rgb = cv2.cvtColor(cen.reshape(1, -1, 3).astype(np.float32), cv2.COLOR_LAB2RGB).reshape(-1, 3)
    d = np.asarray(stain_dir if stain_dir is not None else DEFAULT_STAIN_DIR, np.float32)
    d = d / max(float(np.linalg.norm(d)), 1e-6)

    # each ink: which cleaner ink is it a stained version of? (cheapest believable correction)
    target, gain_to = {}, {}
    for s in big:
        cands = []
        for t_ in big:
            if t_ == s:
                continue
            g = cen_rgb[t_] / np.maximum(cen_rgb[s], 0.02)
            if _gain_ok(g, cen[s], cen[t_], d, opts.ink_relax):
                cands.append((float(np.linalg.norm(np.log(np.maximum(g, 1e-3)))), t_, g))
        if cands:
            _, t_, g = min(cands, key=lambda x: x[0])
            target[s], gain_to[s] = t_, g
    gain_of = {}
    for s in target:                                           # follow to the cleanest ink (max 8 steps)
        cur, g, steps = s, np.ones(3, np.float32), 0
        while cur in target and steps < 8:
            g = g * gain_to[cur]
            cur = target[cur]
            steps += 1
        if float(g.max()) > INK_MAX_GAIN * 1.15:
            continue
        gain_of[s] = np.clip(g, 1.0, INK_MAX_GAIN).astype(np.float32)
    if _dbg is not None:
        _dbg.append(("inks", [(int(c), int(sizes[c]), [round(float(v), 1) for v in cen[c]],
                               None if c not in gain_of else [round(float(v), 2) for v in gain_of[c]]) for c in big]))
    if not gain_of:
        return None

    # pooled votes: corrected inks vote their gain, clean big inks vote 1 (everything else abstains)
    big_arr = np.zeros(kk, bool)
    big_arr[big] = True
    vote_log = np.zeros((kk, 3), np.float32)
    for c, g in gain_of.items():
        vote_log[c] = np.log(g)
    wmap = np.zeros((h, w), np.float32)
    lmap = np.zeros((h, w, 3), np.float32)
    ok = big_arr[idx]
    stained_ink = np.zeros(kk, np.float32)
    for c in gain_of:
        stained_ink[c] = 1.0
    # inks that look clean may be stained too (just unrecognised), so their 'no change' vote counts for less
    wmap[flat] = np.where(ok, np.where(stained_ink[idx] > 0, 1.0, INK_CLEAN_VOTE), 0.0)
    lmap[flat] = np.where(ok[:, None], vote_log[idx], 0.0)
    gh, gw = max(4, h // cell), max(4, w // cell)
    wc = cv2.resize(wmap, (gw, gh), interpolation=cv2.INTER_AREA)
    lc = cv2.resize(lmap * wmap[..., None], (gw, gh), interpolation=cv2.INTER_AREA) / np.maximum(wc[..., None], 1e-4)
    wt = np.where(wc >= 0.15, wc, 0).astype(np.float32)
    num = cv2.GaussianBlur(lc * wt[..., None], (0, 0), 1.5)
    den = cv2.GaussianBlur(wt, (0, 0), 1.5)
    F = np.where((den > 0.02)[..., None], num / np.maximum(den[..., None], 1e-4), 0.0)
    F = np.clip(F, 0.0, np.log(INK_MAX_GAIN)).astype(np.float32)
    Fs = cv2.resize(F, (w, h), interpolation=cv2.INTER_CUBIC)
    # a stain on ink goes with the stain on the paper at the same place: never correct more than the paper shows
    dm = cv2.resize(np.asarray(depth_map, np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    proj = Fs @ d
    scale = np.where(proj > 1e-4, np.minimum(1.0, opts.ink_k * INK_DEPTH_K * np.maximum(dm, 0.0) / np.maximum(proj, 1e-4)), 1.0)
    Fs = Fs * scale[..., None]
    Fs = Fs * (1.0 - cv2.GaussianBlur(paperlike.astype(np.float32), (0, 0), 2.0))[..., None]   # blank paper is done
    area = float((_cmax(Fs) > 0.03).mean())
    if area < INK_MIN_AREA:
        return None
    Gf = np.exp(cv2.resize(Fs, (W, H), interpolation=cv2.INTER_CUBIC))
    Y = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    # leave black ink alone. v0.36.82: from Y 0.22 (was 0.12): on yellowed paper the paper step has already lifted black ink to L 45 - 55 (Y ~0.15 - 0.23), and the
    # night sky behind Willie Williams 27's title (a brown-black touching the page edge) took a third of the stain gain and went to a mottled grey
    # (aged pages only: on a 1989 page the grey-blue walls are printed colour with a stain, and leaving them out left the stain on them, shadow1_022)
    wgt = np.clip((Y - (INK_FIX_BLACK_Y if aged else 0.12)) / 0.30, 0.0, 1.0)
    if aged:
        # ... and a darkish, nearly colourless area is black ink the paper step lifted (that sky read L 55 - 64, chroma 10), not stained printed colour (which has a colour)
        _lb = cv2.cvtColor(np.ascontiguousarray(rgb, np.float32), cv2.COLOR_RGB2LAB)
        _dn = np.clip((INK_FIX_DARK_L - _lb[..., 0]) / 10.0, 0.0, 1.0) * np.clip((INK_FIX_NEUTRAL_C - np.hypot(_lb[..., 1], _lb[..., 2])) / 6.0, 0.0, 1.0)
        wgt = wgt * (1.0 - cv2.GaussianBlur(_dn, (0, 0), 2.0))
    wgt = wgt[..., None]
    out = np.clip(rgb * (1.0 + (Gf - 1.0) * wgt), 0, 1)
    return out, {"ink_area": round(area, 3), "ink_max_gain": round(float(np.exp(np.percentile(_cmax(Fs), 99.5))), 2)}


EDGE_PAPER_MIN_NET = 0.5      # an edge stain must be at least this much paper (the paper network) to be cleaned as paper


def clean_edge_paper(img: np.ndarray, zone_px: float, ref: np.ndarray = None):
    """Stain on the blank paper along the page edges (the margin outside the art, and the paper right up to the edge):
    brown / yellow / pink fade that the page-wide paper model does not reach. Pixels that look like warm-tinted paper
    AND are joined to the page edge through paper-like pixels, within zone_px of the edge, are brought to the colour
    of the clean paper inside the page (a smooth gain, so grain and texture stay). Ink, linework and anything that
    is not paper-like (the art frame, printed colour) stops the reach; a patch that is mostly NOT paper (skin or a road running off
    the page edge, judged on `ref`, the original) is printed colour and is left alone, and in a patch that is mostly paper only the
    paper pixels are cleaned (pale hair joined to the margin keeps its colour). Returns (image, fraction of the page changed)."""
    H, W = img.shape[:2]
    small, net, wm = paper_network(img)
    sh, sw = small.shape[:2]
    yy, xx = np.mgrid[0:sh, 0:sw]
    sedge = np.minimum(np.minimum(xx, sw - 1 - xx), np.minimum(yy, sh - 1 - yy)).astype(np.float32)
    zone_s = zone_px * sw / W
    inner = net & (sedge > max(zone_s, 4))
    if inner.sum() < 0.02 * sh * sw:
        inner = net & (sedge > 6)
    if inner.sum() < 0.01 * sh * sw:
        return img, 0.0
    target = np.median(small[inner].reshape(-1, 3), axis=0).astype(np.float32)          # clean paper colour (RGB)
    lab_t = cv2.cvtColor(target.reshape(1, 1, 3), cv2.COLOR_RGB2LAB)[0, 0]
    ls = cv2.GaussianBlur(small, (0, 0), 1.5)
    lab = cv2.cvtColor(ls.astype(np.float32), cv2.COLOR_RGB2LAB)
    dab = lab[..., 1:3] - lab_t[1:3]
    warm = (dab[..., 0] > -3.0) & (dab[..., 1] > -2.0)
    dev = np.linalg.norm(dab, axis=-1)
    gx, gy = cv2.Sobel(lab[..., 0], cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(lab[..., 0], cv2.CV_32F, 0, 1, ksize=3)
    smooth = np.hypot(gx, gy) < 40.0
    cand = warm & (dev > 1.5) & (dev < 42.0) & (lab[..., 0] > 38.0) & smooth & (sedge < zone_s)
    cand = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lb, _st, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    keep = np.zeros((sh, sw), np.float32)
    net0 = net
    if ref is not None and ref.shape == img.shape:        # what was paper is judged on the ORIGINAL (a skin tone, once lightened, looks like paper)
        try:
            net0 = paper_network(ref)[1]
        except Exception:
            net0 = net
    netd = cv2.dilate(net0.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    for i in range(1, n):
        m = lb == i
        if float(sedge[m].min()) <= 3 and m.sum() > 0.0005 * sh * sw:                  # joined to the page edge
            if float(netd[m].mean()) < EDGE_PAPER_MIN_NET:
                continue                  # printed colour that runs off the page (skin, a road): it is not paper, whatever its tint
            keep[m & netd] = 1.0          # ... and inside a patch that is mostly paper, only the paper part (pale hair joined to the margin)
    if not keep.any():
        return img, 0.0
    keep = cv2.GaussianBlur(keep, (0, 0), 2.0)
    gain = np.clip(target / np.maximum(cv2.GaussianBlur(small, (0, 0), 2.5), 0.25), 1.0, 2.2)
    # paper darker than the clean paper is only lifted as far as the target; paper already lighter is left alone
    g = 1.0 + (gain - 1.0) * keep[..., None]
    g = cv2.resize(g, (W, H), interpolation=cv2.INTER_CUBIC)
    g = cv2.GaussianBlur(g, (0, 0), 2.0)
    res = np.clip(img * g, 0, 1).astype(img.dtype)
    return res, float((keep > 0.5).mean())


def edge_started_only(before: np.ndarray, after: np.ndarray, zone_px: float):
    """Keep a stain correction only where the stain STARTS within zone_px of a page edge (it touches the edge or
    begins in the edge zone, and may bleed in past it). A correction patch that starts further in - a stain floating
    inside the page - is dropped, so it can be fixed by hand. Returns (image, kept fraction of the page)."""
    H, W = after.shape[:2]
    d = np.abs(after.astype(np.float32) - before.astype(np.float32)).sum(-1)
    d = cv2.GaussianBlur(d, (0, 0), 2.0)
    ch = (d > 0.03).astype(np.uint8)
    if not ch.any():
        return before, 0.0
    ch = cv2.morphologyEx(ch, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    n, lab, _st, _ = cv2.connectedComponentsWithStats(ch, connectivity=8)
    yy, xx = np.mgrid[0:H, 0:W]
    edge_dist = np.minimum(np.minimum(xx, W - 1 - xx), np.minimum(yy, H - 1 - yy)).astype(np.float32)
    keep = np.zeros((H, W), np.float32)
    for i in range(1, n):
        m = lab == i
        if m.sum() < 0.0004 * H * W:
            continue
        if float(edge_dist[m].min()) < zone_px:
            keep[m] = 1.0
    if not keep.any():
        return before, 0.0
    keep = cv2.GaussianBlur(keep, (0, 0), 6.0)
    res = before + (after - before) * keep[..., None]
    return res.astype(after.dtype), float((keep > 0.5).mean())


STAIN_TOOL = dict(
    tints=((0.14, 0.38, 0.91), (0.22, 0.48, 0.85), (0.38, 0.55, 0.74)),   # how a stain darkens red / green / blue: yellow, brown, nearly grey (the best fit is used)
    step=0.06, most=0.84,     # the strengths tried (logarithm of the darkening): 0, 0.06 ... 0.84 (blue down to 46%)
    work=420, blur=1.3,       # the area is judged at most this many px across, its printing dots averaged (sigma, px on a 900 px wide page)
    inks=10, share=0.012,     # colours read from the ring round the box: at most this many, each at least this share of it
    page_inks=14, page_cost=0.35,   # ... and the page's other colours, a little less likely
    noise=0.05, fit=0.07,     # how well a colour must fit (logarithm); a dark ink is noisier
    worst=6.0,                # a pixel nothing explains counts at most this much
    other=1.0, other_loose=2.0,   # ... and as 'just another colour, not stained' at most this much (loose: only when nothing was found otherwise)
    calm=3.0, prior=0.10, strong=0.8,   # the strength changes smoothly (sigma, px); no stain, then a weak one, is the first guess
    near=1.0, same=7.0, alike=0.05, alike_more=0.25, rarer=1.5, here=0.5,   # when a colour beside the mark is the stain itself: see _drop_stained_inks
    reach=14,                 # the stain found for certain is followed this far (px) to its faint edge
)


def _stain_line_mask(rgb: np.ndarray, page_w: int) -> np.ndarray:
    """Black linework for the Stain tool: nearly black, or a THIN dark stroke. (Dark blue, purple or red print is colour: _ink_layer, made for the automatic
    step, leaves out everything darker than a mid grey, so the tool could not see a stain on those inks at all.)"""
    Y = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    k = max(5, int(round(0.006 * page_w)) | 1)
    thin = cv2.morphologyEx(Y, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) - Y
    return ((Y < 0.09) | ((Y < 0.45) & (thin > 0.10))).astype(np.uint8)


def _ink_medians(rgb_pts: np.ndarray, lab_pts: np.ndarray, k: int, least: float):
    """The typical colours among some pixels (k-means in Lab, the median of each group); groups under `least` of them are left out."""
    k = int(min(k, max(1, len(lab_pts) // 40)))
    _c, lb, _cen = cv2.kmeans(lab_pts.astype(np.float32), k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 25, 0.5), 2, cv2.KMEANS_PP_CENTERS)
    lb = lb.ravel()
    return [np.median(rgb_pts[lb == i], axis=0) for i in range(k) if (lb == i).mean() >= least]


def _drop_stained_inks(inks, small, box):
    """v0.37.57 ('The stain remover is barely working'): with the mark ON the stain (a brush stroke, Fill area, a small box) the stain goes on past the mark, and
    its colour was read there as one more clean ink: nothing to lift. A colour found round the mark but hardly anywhere else on the page, that is a more common
    colour darkened the way a stain does it, is the stain, not an ink. `small`: the page made small, `box`: the mark on it (px)."""
    P = STAIN_TOOL
    h, w = small.shape[:2]
    x0, y0, x1, y1 = box
    g = max(P["near"] * max(x1 - x0, y1 - y0), 0.03 * w)
    near = np.zeros((h, w), bool)
    near[max(0, int(y0 - g)):int(y1 + g) + 1, max(0, int(x0 - g)):int(x1 + g) + 1] = True
    if int((~near).sum()) < 400 or len(inks) < 2:
        return inks
    lab = cv2.cvtColor(np.maximum(small, 0.004), cv2.COLOR_RGB2LAB)
    cols = np.array([c for c, _x in inks], np.float32)
    clab = cv2.cvtColor(cols.reshape(1, -1, 3), cv2.COLOR_RGB2LAB)[0]
    here, page = (np.array([float((np.linalg.norm(lab[m] - c, axis=1) < P["same"]).mean()) for c in clab]) for m in (near, ~near))
    v = np.log(np.maximum(cols, 0.004))
    stained = np.zeros(len(inks), bool)
    for t in P["tints"]:
        d = np.array(t, np.float32)
        d /= np.linalg.norm(d)
        g_ = v[None, :, :] - v[:, None, :]                                 # [a, b]: from colour a up to colour b
        p = g_ @ d
        off = np.linalg.norm(g_ - p[..., None] * d, axis=-1)
        like = (p > P["step"]) & (p < P["most"]) & (off < P["alike"] + P["alike_more"] * p)
        stained |= (like & (page[None, :] > P["rarer"] * page[:, None] + 0.004)).any(1) & (page < P["here"] * here)
    return [i for i, bad in zip(inks, stained) if not bad]


def _whiten_marked(rgb, orig, box):
    """v0.37.58 ('the tool is not doing anything at all when I use it on the True Cases'): the mark is on bare paper of a cover (or of a page that is nearly all
    picture) that is yellow. There is no stain beside a clean spot there - all of it has yellowed - so the stain search found nothing. The letters or balloon
    touched are made white, whole; on a page whose other bare paper is already lighter they get its colour. Returns (picture, share of the box) or None."""
    if orig is None or orig.shape[:2] != rgb.shape[:2]:
        return None
    w, col = bare_paper(orig)
    if w is None:
        return None
    H, W = rgb.shape[:2]
    X0, X1 = sorted(int(min(max(float(v), 0.0), 1.0) * W) for v in (box[0], box[2]))
    Y0, Y1 = sorted(int(min(max(float(v), 0.0), 1.0) * H) for v in (box[1], box[3]))
    mark = np.zeros((H, W), np.uint8)
    mark[Y0:Y1 + 1, X0:X1 + 1] = 1
    here, rest = (w > 0.8) & (mark > 0), (w > 0.8) & (mark == 0)
    share = float(here.sum()) / max(1, int(mark.sum()))
    if share < 0.05 or int(here.sum()) < 60:
        return None
    med = lambda m: np.median(rgb[m][::max(1, int(m.sum()) // 20000), :3], axis=0).astype(np.float32)
    lab = lambda c: cv2.cvtColor(np.asarray(c, np.float32).reshape(1, 1, 3), cv2.COLOR_RGB2LAB)[0, 0]
    now, white = lab(med(here)), None
    if int(rest.sum()) > 2000:
        o = lab(med(rest))
        if o[0] > 85 and float(np.hypot(o[1], o[2])) <= 12.0:              # (the rest of the page's bare paper has been cleaned: the same colour as that)
            white = med(rest)
    goal = np.array(BARE_WHITE) if white is None else lab(white)
    if float(np.hypot(now[1], now[2])) < float(np.hypot(goal[1], goal[2])) + 4.0 and now[0] > goal[0] - 6.0:
        return None
    out, done = whiten_bare_paper(rgb, orig, only=mark, white=white, found=(w, col))
    return (out, round(max(share, 0.001), 3)) if done > 0 else None


BLACK_PAGE = {"chroma": 45.0, "green": -6.0, "red": 13.0, "blue": -7.0, "solid": 0.03, "light": 0.35, "uneven": 0.02}


def black_ink_page(rgb: np.ndarray) -> bool:
    """v0.37.65 (Love Tales 51, page 35: 'The Stain Tool is not removing any of this'): a page printed with black ink only (the adverts inside the covers): solid
    black, no blue, green or strong colour anywhere. What colour there is on it is the paper's: yellowing, and the yellow and pink print of the other side showing
    through. Made for the ORIGINAL scan. A story page on a printed yellow panel has no solid black and does not count."""
    P = BLACK_PAGE
    H, W = rgb.shape[:2]
    k = 700.0 / W
    small = np.ascontiguousarray(cv2.resize(rgb[..., :3], (700, max(8, int(round(H * k)))), interpolation=cv2.INTER_AREA), np.float32)
    lab = cv2.cvtColor(cv2.GaussianBlur(small, (0, 0), 2.0), cv2.COLOR_RGB2LAB)
    L = lab[..., 0]
    light = L > 65
    if float(light.mean()) < P["light"]:
        return False
    if float(cv2.erode((L < 30).astype(np.uint8), np.ones((5, 5), np.uint8)).mean()) < P["solid"]:
        return False
    a = lab[..., 1] - float(np.median(lab[..., 1][light]))
    return bool(np.percentile(np.hypot(lab[..., 1], lab[..., 2]), 99.8) < P["chroma"] and np.percentile(a, 1) > P["green"] and np.percentile(a, 99) < P["red"]
                and np.percentile(lab[..., 2][L > 45], 1) > P["blue"])


def _paper_only(rgb: np.ndarray, paper=(1.0, 1.0, 1.0), level=None) -> np.ndarray:
    """v0.37.65: a page (or a part of one) in black ink on paper of one colour. Yellow and pink on white paper leave the strongest of the three colours nearly as bright as
    the paper, so that one is the page without them; what is left of a darker patch of paper is levelled up to `level` (default: the clean paper of the picture)."""
    f = np.ascontiguousarray(rgb[..., :3], np.float32)
    H, W = f.shape[:2]
    Y = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
    b = cv2.GaussianBlur(f, (0, 0), max(1.0, W / 1100.0))                  # (the colour of one grainy pixel says little)
    v = np.clip(Y * (b.max(-1) / np.maximum(cv2.cvtColor(b, cv2.COLOR_RGB2GRAY), 0.02)), 0, 1)
    k = min(1.0, 500.0 / max(H, W))
    s = cv2.resize(v, (max(8, int(W * k)), max(8, int(H * k))), interpolation=cv2.INTER_AREA)
    n = max(5, int(round(0.018 * max(s.shape))) | 1)
    top = cv2.GaussianBlur(cv2.dilate(cv2.GaussianBlur(s, (0, 0), 0.8), np.ones((n, n), np.uint8)), (0, 0), 0.6 * n)      # the paper round each place
    if level is None:
        level = float(np.percentile(top[top > 0.7], 80)) if (top > 0.7).any() else 1.0
    m = np.clip((top - 0.70) / 0.10, 0, 1)                                 # (a grey printed ground has no paper in it: left as it is)
    gain = 1.0 + m * (np.clip(level / np.maximum(top, 0.05), 1.0, 1.25) - 1.0)
    v = v * cv2.resize(gain.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    paper = np.asarray(paper, np.float32)
    return np.clip(v[..., None] * (paper / max(float(paper.max()), 0.05)), 0, 1).astype(np.float32)


def _clean_paper_colour(rgb: np.ndarray):
    """The colour of the cleanest paper on a page in black ink (float RGB)."""
    H, W = rgb.shape[:2]
    k = 400.0 / W
    small = np.ascontiguousarray(cv2.resize(rgb[..., :3], (400, max(8, int(H * k))), interpolation=cv2.INTER_NEAREST), np.float32)
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB)
    ok = lab[..., 0] > max(70.0, float(np.percentile(lab[..., 0], 60)) - 4.0)
    if int(ok.sum()) < 200:
        return None
    c = np.hypot(lab[..., 1], lab[..., 2])
    ok &= c <= np.percentile(c[ok], 30)
    return np.median(small[ok], axis=0)


def _stain_on_black_page(rgb, orig, box, ref_xy=None):
    """v0.37.65: the Stain tool on a page printed in black only: ALL the colour in the box is stain or print showing through from the other side. (The stain search asks which
    clean ink beside the mark was darkened; here nearly all of the paper is stained, yellow and pink mixed, and it found next to nothing.) (picture, share) or None."""
    if not black_ink_page(rgb if orig is None else orig):
        return None
    H, W = rgb.shape[:2]
    X0, X1 = sorted(int(min(max(float(v), 0.0), 1.0) * W) for v in (box[0], box[2]))
    Y0, Y1 = sorted(int(min(max(float(v), 0.0), 1.0) * H) for v in (box[1], box[3]))
    if X1 - X0 < 4 or Y1 - Y0 < 4:
        return None
    paper = _clean_paper_colour(rgb)
    if ref_xy is not None:                                                 # the colour the person clicked, when that is paper
        r, rx, ry = max(4, int(0.006 * W)), int(min(max(ref_xy[0], 0.0), 1.0) * (W - 1)), int(min(max(ref_xy[1], 0.0), 1.0) * (H - 1))
        spot = rgb[max(0, ry - r):ry + r + 1, max(0, rx - r):rx + r + 1, :3].reshape(-1, 3)
        spot = np.median(spot[spot @ LUMA >= np.percentile(spot @ LUMA, 40)], axis=0)
        if float(spot @ LUMA) > 0.45:
            paper = spot
    if paper is None:
        return None
    pad = int(0.03 * W)
    x0, y0, x1, y1 = max(0, X0 - pad), max(0, Y0 - pad), min(W, X1 + pad), min(H, Y1 + pad)
    pic = np.ascontiguousarray(rgb[y0:y1, x0:x1, :3], np.float32)
    new = _paper_only(pic, paper, level=float(np.max(paper)))
    m = np.zeros(pic.shape[:2], np.float32)
    m[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0] = 1.0
    m = np.clip(2.0 * cv2.GaussianBlur(m, (0, 0), 2.0) - 1.0, 0, 1)[..., None]                               # a soft edge, never past the box
    res = pic * (1.0 - m) + new * m
    moved = float((np.abs(res - pic).max(-1)[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0] > 0.03).mean())
    if moved < 0.01:
        return None
    out = rgb.copy()
    out[y0:y1, x0:x1, :3] = res
    return out, round(moved, 3)


STAIN_PAPER = dict(
    clean_l=80.0, clean_c=15.0,      # clean paper on the page as it is now: at least this light (Lab), at most this much colour
    yellow=(2.5, 6.0),               # paper this much yellower than the clean paper is stained (not at all, for certain)
    most=(26.0, 36.0),               # ... in the scan; still stronger is ink (or too brown a stain to be read as paper)
    most_now=0.62,                   # ... on the page as it is now: less than this share of the way to the page's yellow ink
    green=(0.02, 0.14),              # printed yellow goes toward green as it gets stronger, old paper toward red (a per b, in the scan)
    red=(1.0, 0.18, 2.0),            # ... but not as far as printed flesh or tan: a up to 1 + 0.18 b, gone 2 further
    dark=(22.0, 32.0),               # paper is not darker than this below the clean paper
    grey=(4.0, 0.9, 5.0),            # a stain yellows as it darkens: darker by more than 4 + 0.9 x the yellowing is grey print (gone 5 further)
    deep=(0.03, 0.10, 1.6),          # paper that went clearly toward red in the scan is stained, not printed: the first `most` limit is up to this much higher
    share=0.01,                      # less of the box than this: no stained paper there
)


def _page_paper_now(rgb, box=None, pad=0.0):
    """The clean paper of a page (or of a part of it) as it is now, Lab, or None: light, nearly colourless, not blue."""
    P = STAIN_PAPER
    H, W = rgb.shape[:2]
    pic = rgb[..., :3]
    if box is not None:
        x0, x1 = sorted((box[0], box[2])); y0, y1 = sorted((box[1], box[3]))
        pic = pic[max(0, int((y0 - pad) * H)):max(1, int((y1 + pad) * H)), max(0, int((x0 - pad) * W)):max(1, int((x1 + pad) * W))]
    k = min(1.0, 800.0 / max(pic.shape[:2]))
    small = cv2.resize(np.ascontiguousarray(pic, np.float32), (max(8, int(pic.shape[1] * k)), max(8, int(pic.shape[0] * k))), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).reshape(-1, 3)
    ok = (lab[:, 0] > P["clean_l"]) & (np.hypot(lab[:, 1], lab[:, 2]) < P["clean_c"]) & (lab[:, 2] > -1.0) & (np.abs(lab[:, 1]) < 6.0)
    if int(ok.sum()) < max(150, 0.01 * len(lab)):
        return None
    q = lab[ok]
    q = q[q[:, 0] >= np.percentile(q[:, 0], 40)]
    return np.median(q, axis=0)


def _stain_off_paper(rgb, orig, box, ref_xy=None):
    """v0.37.66 ('It barely removes anything whereas earlier versions did a great job ... The goal is to restore the image to its original state'): the PAPER in the
    marked area - balloons, blank ground, gutters - goes all the way back to the page's own clean paper. What is paper is read from the ORIGINAL scan: the
    cleaning has made old yellowed paper and pale printed yellow look alike, but in the scan paper goes a little toward red as it yellows and yellow ink toward
    green. The brown and olive flecks in it go too; ink, linework and printed colour stay. (picture, share of the box) or None."""
    P = STAIN_PAPER
    H, W = rgb.shape[:2]
    X0, X1 = sorted(int(min(max(float(v), 0.0), 1.0) * W) for v in (box[0], box[2]))
    Y0, Y1 = sorted(int(min(max(float(v), 0.0), 1.0) * H) for v in (box[1], box[3]))
    if X1 - X0 < 6 or Y1 - Y0 < 6 or orig is None or orig.shape[:2] != (H, W):      # (without the scan old paper and printed tan look the same)
        return None
    goal = None
    if ref_xy is not None:                                                 # the colour the person clicked: only when that is paper
        r, rx, ry = max(4, int(0.006 * W)), int(min(max(ref_xy[0], 0.0), 1.0) * (W - 1)), int(min(max(ref_xy[1], 0.0), 1.0) * (H - 1))
        spot = rgb[max(0, ry - r):ry + r + 1, max(0, rx - r):rx + r + 1, :3].reshape(-1, 3)
        spot = np.median(spot[spot @ LUMA >= np.percentile(spot @ LUMA, 40)], axis=0).astype(np.float32)
        goal = cv2.cvtColor(spot.reshape(1, 1, 3), cv2.COLOR_RGB2LAB)[0, 0]
        if goal[0] < 75 or np.hypot(goal[1], goal[2]) > 20:
            return None
    else:
        for pad in (0.08, 0.25, None):
            goal = _page_paper_now(rgb, None if pad is None else box, pad or 0.0)
            if goal is not None:
                break
        if goal is None:
            return None
    pad = max(6, int(0.012 * W))
    x0, y0, x1, y1 = max(0, X0 - pad), max(0, Y0 - pad), min(W, X1 + pad), min(H, Y1 + pad)
    pic = np.ascontiguousarray(rgb[y0:y1, x0:x1, :3], np.float32)
    line = cv2.dilate(_stain_line_mask(pic, W), np.ones((3, 3), np.uint8)).astype(np.float32)
    sig = max(1.2, 0.0022 * W)

    def ground(im):                                                        # the colours with linework and lettering left out
        free = 1.0 - line
        den = cv2.GaussianBlur(free, (0, 0), sig)
        g = cv2.GaussianBlur(im * free[..., None], (0, 0), sig) / np.maximum(den, 1e-3)[..., None]
        return cv2.cvtColor(np.clip(g, 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB), den

    up = lambda v, lim: np.clip((v - lim[0]) / (lim[1] - lim[0]), 0, 1)
    now, den = ground(pic)
    d = now - goal
    # the page as it is now: how far the yellow ink of the page is, so that hair and other yellow print stay
    # (what the scan shows as yellow ink, green-going: a wide strong stain must not count as the page's yellow)
    base = _page_paper_scan(orig)
    if base is None:
        return None
    kk = 500.0 / max(H, W)
    tiny = lambda im: cv2.cvtColor(cv2.resize(np.ascontiguousarray(im[..., :3], np.float32), (max(8, int(W * kk)), max(8, int(H * kk))), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2LAB)
    sm, so = tiny(rgb), tiny(orig) - base
    yel = (sm[..., 0] > 70) & (sm[..., 2] > goal[2] + 30) & (np.abs(sm[..., 1]) < 25) & (-so[..., 1] > 2.0 + P["green"][0] * np.maximum(so[..., 2], 0.0))
    ink_b = float(np.median(sm[..., 2][yel])) - goal[2] if int(yel.sum()) > 60 else 60.0
    lim = P["most_now"] * max(ink_b, 45.0)
    e = ground(np.ascontiguousarray(orig[y0:y1, x0:x1, :3], np.float32))[0] - base
    deep = 1.0 + (P["deep"][2] - 1.0) * up(e[..., 1] / np.maximum(e[..., 2], 4.0), P["deep"][:2]) * up(e[..., 2], (6.0, 12.0))
    grey = up(-d[..., 0] - P["grey"][0] - P["grey"][1] * np.maximum(d[..., 2], 0.0), (0.0, P["grey"][2]))
    w = (1 - up(d[..., 2], (lim, 1.25 * lim))) * (1 - grey) * (1 - up(-d[..., 0], P["dark"])) * (1 - up(d[..., 1], (4.0, 7.0))) * (1 - up(-d[..., 1], (13.0, 19.0)))
    w *= up(d[..., 2], (-6.0, -3.0))                                       # (pale blue is print)
    strong = np.maximum(e[..., 2], 0.0)
    w = w * (1 - up(e[..., 2] / deep, P["most"])) * (1 - up(-e[..., 1] - 1.5, (P["green"][0] * strong + 0.5, P["green"][1] * strong + 2.5)))
    w = w * (1 - up(e[..., 1], (P["red"][0] + P["red"][1] * strong, P["red"][0] + P["red"][1] * strong + P["red"][2]))) * (1 - up(-e[..., 0], P["dark"]))
    w = w * np.clip(den / 0.15, 0, 1)
    in_box = np.zeros(w.shape, bool)
    in_box[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0] = True
    stained = (w > 0.5) & (np.maximum(d[..., 2] - P["yellow"][0], -d[..., 0] - 3.0) > 0) & in_box & (line == 0)
    if float(stained[in_box].mean()) < P["share"]:
        return None
    # flecks: small brown / olive specks inside paper are paper too
    n = max(5, int(round(0.007 * W)) | 1)
    el = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))
    w = np.maximum(w, cv2.morphologyEx(w.astype(np.float32), cv2.MORPH_CLOSE, el))
    w = cv2.GaussianBlur(w.astype(np.float32), (0, 0), max(0.8, 0.0008 * W))
    m = np.zeros(w.shape, np.float32)
    m[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0] = 1.0
    w = w * np.clip(2.0 * cv2.GaussianBlur(m, (0, 0), max(2.0, 0.0025 * W)) - 1.0, 0, 1)
    lab = cv2.cvtColor(pic, cv2.COLOR_RGB2LAB)
    even = cv2.GaussianBlur(lab, (0, 0), 0.9)
    lift = np.clip(goal[0] - now[..., 0], -4.0, 34.0)
    light = up(lab[..., 0], (18.0, 55.0))                                  # black ink and lettering keep their weight
    new = lab.copy()
    new[..., 0] = lab[..., 0] + lift * light
    fleck = up(even[..., 2] - goal[2], (8.0, 18.0)) * up(even[..., 0], (30.0, 48.0)) * up(goal[0] - even[..., 0], (3.0, 9.0))
    new[..., 0] = new[..., 0] + fleck * np.maximum(goal[0] - new[..., 0], 0.0) * 0.9
    new[..., 1] = goal[1] + 0.25 * (lab[..., 1] - now[..., 1])
    new[..., 2] = goal[2] + 0.25 * (lab[..., 2] - now[..., 2])
    ink = 1.0 - light                                                      # (dark ink: its colour is taken toward grey only as far as the paper round it was stained)
    new[..., 1:] = new[..., 1:] * (1 - ink[..., None]) + np.stack([lab[..., 1], lab[..., 2]], -1) * ink[..., None]
    over = np.maximum(new[..., 0] - goal[0] - 2.0, 0.0)                    # (the pale rims sharpening left round the flecks)
    new[..., 0] = np.minimum(new[..., 0] - 0.75 * over, 100.0)
    res = np.clip(cv2.cvtColor(new.astype(np.float32), cv2.COLOR_LAB2RGB), 0, 1)
    out = rgb.copy()
    out[y0:y1, x0:x1, :3] = pic + (res - pic) * w[..., None]
    return out, round(float(stained[in_box].mean()), 3)


def _page_paper_scan(orig):
    """The clean paper of the original scan (Lab): its lightest, least yellow ground."""
    H, W = orig.shape[:2]
    k = 500.0 / max(H, W)
    lab = cv2.cvtColor(cv2.resize(np.ascontiguousarray(orig[..., :3], np.float32), (max(8, int(W * k)), max(8, int(H * k))), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2LAB).reshape(-1, 3)
    ok = (lab[:, 0] > 70) & (np.abs(lab[:, 1]) < 9) & (lab[:, 2] > -2) & (lab[:, 2] < 38)
    if int(ok.sum()) < 300:
        return None
    q = lab[ok]
    q = q[q[:, 0] >= np.percentile(q[:, 0], 60)]
    q = q[q[:, 2] <= np.percentile(q[:, 2], 40)]
    return np.median(q, axis=0)


def fix_spot(rgb: np.ndarray, box, ref_xy=None, orig=None):
    """Remove a stain the person has pointed out: `box` = (x0, y0, x1, y1) as fractions of the page. `ref_xy` = (x, y) fractions of a spot with the CORRECT
    colour of the stained ink (then that colour is preferred). `orig` = the original scan, same size (yellowed bare paper is read from it). Returns (rgb, stats); stats['fixed_area'] is 0 when nothing could be fixed.
    v0.37.54: made anew. Before, ONE clean colour was picked and everything in the box that could be a browned version of it was pulled to it: a wall
    of tan bricks went white with the paper, and nothing was found on dark blue, purple or red. Now the inks round the box (and the page's others) are
    read first, and at each place the tool asks which of them, darkened by how strong a stain, looks like what is there. The strength may only change
    smoothly, so a stain that crosses several colours is lifted off all of them, and a colour that is simply another ink stays as it is."""
    found = _stain_on_black_page(rgb, orig, box, ref_xy)
    if found is not None:
        return found[0], {"fixed_area": found[1], "auto": ref_xy is None, "paper": True}
    paper = _stain_off_paper(rgb, orig, box, ref_xy)                       # v0.37.66: the paper first, all the way; then the stain on the inks
    if paper is not None:
        inks = _fix_stain(paper[0], box, None, STAIN_TOOL["other"])
        out = inks[0] if inks is not None else paper[0]
        return out, {"fixed_area": round(min(1.0, paper[1] + (inks[1] if inks is not None else 0.0)), 3), "auto": ref_xy is None, "paper": True}
    if ref_xy is None:
        found = _whiten_marked(rgb, orig, box)
        if found is not None:
            return found[0], {"fixed_area": found[1], "auto": True, "white": True}
    found = _fix_stain(rgb, box, ref_xy, STAIN_TOOL["other"])
    if found is None and ref_xy is None:
        found = _fix_stain(rgb, box, None, STAIN_TOOL["other_loose"])
    if ref_xy is not None:
        found = _match_ground(rgb, found, box, ref_xy)
    elif found is not None:
        found = _lift_paper(rgb, found, box)
    if found is not None:                                                  # v0.37.58: a change nobody can see was reported as a fix
        X0, X1 = sorted(int(min(max(float(v), 0.0), 1.0) * rgb.shape[1]) for v in (box[0], box[2]))
        Y0, Y1 = sorted(int(min(max(float(v), 0.0), 1.0) * rgb.shape[0]) for v in (box[1], box[3]))
        moved = np.abs(found[0][Y0:Y1 + 1, X0:X1 + 1, :3] - rgb[Y0:Y1 + 1, X0:X1 + 1, :3]).max(-1) > 0.015
        if float(moved.mean()) < 0.003:
            found = None
    if found is None:
        return rgb, {"fixed_area": 0.0, "auto": ref_xy is None}
    return found[0], {"fixed_area": found[1], "auto": ref_xy is None}


PATCH_DE, PATCH_DL, PATCH_TINY, PATCH_KEEP = (20.0, 27.0), (11.0, 16.0), 2.5, 0.15   # v0.37.57: a ground this near (Lab a / b; L) to the clicked colour is a wrong-coloured patch of it (whole, not at all); under PATCH_TINY it is right; a stain found in more than PATCH_KEEP of the box is a stain


def _match_ground(rgb, found, box, ref_xy):
    """v0.37.57 ('I don't think the cleaning buttons are working properly'): the paper or flat colour in the box is brought to the colour the person clicked, also
    when it is PALER or just tinted differently: a stain only darkens, so on a cream patch in a yellow page (or yellow left on cream) the Stain tool did
    nothing. `found` is what the stain search made of it, or None: kept when it found a real stain. Ink and other colours stay."""
    H, W = rgb.shape[:2]
    X0, X1 = sorted(int(min(max(float(v), 0.0), 1.0) * W) for v in (box[0], box[2]))
    Y0, Y1 = sorted(int(min(max(float(v), 0.0), 1.0) * H) for v in (box[1], box[3]))
    r = max(4, int(0.006 * W))
    rx, ry = int(min(max(ref_xy[0], 0.0), 1.0) * (W - 1)), int(min(max(ref_xy[1], 0.0), 1.0) * (H - 1))
    if X1 - X0 < 8 or Y1 - Y0 < 8:
        return found
    spot = rgb[max(0, ry - r):ry + r + 1, max(0, rx - r):rx + r + 1, :3].reshape(-1, 3)
    want = np.median(spot[spot @ LUMA >= np.percentile(spot @ LUMA, 40)], axis=0).astype(np.float32)       # (a letter touched by the click does not darken it)
    lab = lambda c: cv2.cvtColor(np.asarray(c, np.float32).reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3)
    goal = lab(want)[0]
    if goal[0] < 40:
        return found
    pic = np.ascontiguousarray(rgb[Y0:Y1, X0:X1, :3], np.float32)
    k = min(1.0, 500.0 / max(pic.shape[:2]))
    h, w = max(8, int(round(pic.shape[0] * k))), max(8, int(round(pic.shape[1] * k)))
    free = 1.0 - cv2.dilate(_stain_line_mask(pic, W), np.ones((5, 5), np.uint8)).astype(np.float32)      # the ground, linework and lettering left out
    sig = max(1.5, 0.008 * W * k)
    den = cv2.GaussianBlur(cv2.resize(free, (w, h), interpolation=cv2.INTER_AREA), (0, 0), sig)
    num = cv2.GaussianBlur(cv2.resize(pic * free[..., None], (w, h), interpolation=cv2.INTER_AREA), (0, 0), sig)
    field = np.clip(num / np.maximum(den, 1e-3)[..., None], 0.02, 1.0).astype(np.float32)
    ease = lambda v, lim: np.clip((lim[1] - v) / (lim[1] - lim[0]), 0, 1)
    d = lab(field) - goal
    ab, dl = np.hypot(d[:, 1], d[:, 2]).reshape(h, w), np.abs(d[:, 0]).reshape(h, w)
    m = (ease(ab, PATCH_DE) * ease(dl, PATCH_DL) * (den > 0.1)).astype(np.float32)          # how much each place is a wrong-coloured patch
    todo = (m > 0.5) & (np.hypot(ab, dl) > PATCH_TINY)
    if float(todo.mean()) < 0.02:
        return found
    if found is not None and (found[1] > PATCH_KEEP or float(todo.mean()) < 0.5):
        return found                                                       # a real stain was lifted: the shading of the art under it is not a wrong colour
    edge = np.zeros((h + 2, w + 2), np.uint8)
    edge[1:-1, 1:-1] = 1
    m *= np.clip(cv2.distanceTransform(edge, cv2.DIST_L2, 3)[1:-1, 1:-1] / max(1.5, 0.02 * min(h, w)), 0, 1)
    gain = np.exp(cv2.GaussianBlur(m, (0, 0), 1.0)[..., None] * np.log(np.maximum(want, 0.02) / field))
    out = rgb.copy()
    out[Y0:Y1, X0:X1, :3] = np.clip(pic * cv2.resize(gain.astype(np.float32), (X1 - X0, Y1 - Y0), interpolation=cv2.INTER_LINEAR), 0, 1)
    return out, round(max(float(todo.mean()), 0.001), 3)


def _lift_paper(rgb, found, box):
    """v0.37.57: a stain on the page's plain paper: what the stain search left of it is lifted the rest of the way, to the colour of the paper. (With the mark on
    the stain itself there is little clean paper beside it to go by, and about a third stayed.) Only what is still darker than that paper in every colour,
    and only where the search did find a stain. Ink, colours and lighter paper stay."""
    H, W = rgb.shape[:2]
    X0, X1 = sorted(int(min(max(float(v), 0.0), 1.0) * W) for v in (box[0], box[2]))
    Y0, Y1 = sorted(int(min(max(float(v), 0.0), 1.0) * H) for v in (box[1], box[3]))
    if X1 - X0 < 8 or Y1 - Y0 < 8:
        return found
    kk = 260.0 / max(H, W)
    small = np.ascontiguousarray(cv2.resize(rgb[..., :3], (max(8, int(W * kk)), max(8, int(H * kk))), interpolation=cv2.INTER_NEAREST), np.float32)
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB)
    g = max(X1 - X0, Y1 - Y0) * kk
    far = np.ones(small.shape[:2], bool)
    far[max(0, int(Y0 * kk - g)):int(Y1 * kk + g) + 1, max(0, int(X0 * kk - g)):int(X1 * kk + g) + 1] = False
    far &= lab[..., 0] > 70
    if int(far.sum()) < 0.25 * far.size:
        return found
    want = np.median(small[far], axis=0)
    wl = np.median(lab[far], axis=0)
    if float((np.linalg.norm(lab - wl, axis=-1)[far] < 8.0).sum()) < 0.25 * far.size:      # (no one paper colour on this page)
        return found
    before, after = (np.ascontiguousarray(v[Y0:Y1, X0:X1, :3], np.float32) for v in (rgb, found[0]))
    k = min(1.0, 500.0 / max(before.shape[:2]))
    h, w = max(8, int(round(before.shape[0] * k))), max(8, int(round(before.shape[1] * k)))
    free = 1.0 - cv2.dilate(_stain_line_mask(before, W), np.ones((5, 5), np.uint8)).astype(np.float32)
    sig = max(1.5, 0.004 * W * k)
    den = cv2.GaussianBlur(cv2.resize(free, (w, h), interpolation=cv2.INTER_AREA), (0, 0), sig)
    mean = lambda v: np.clip(cv2.GaussianBlur(cv2.resize(v * free[..., None], (w, h), interpolation=cv2.INTER_AREA), (0, 0), sig) / np.maximum(den, 1e-3)[..., None], 0.02, 1.0).astype(np.float32)
    was, now = mean(before), mean(after)
    lift = np.log(np.maximum(want, 0.02) / now)
    d = cv2.cvtColor(now, cv2.COLOR_RGB2LAB) - wl
    m = (np.clip((24.0 - np.hypot(d[..., 1], d[..., 2])) / 8.0, 0, 1) * np.clip((14.0 + d[..., 0]) / 5.0, 0, 1) * (lift.min(-1) > -0.01) * (den > 0.1)
         * np.clip((now - was).max(-1) / 0.012, 0, 1)).astype(np.float32)
    m = cv2.GaussianBlur(m, (0, 0), 1.0)
    if float((m > 0.5).mean()) < 0.01:
        return found
    gain = np.exp(np.maximum(lift, 0) * m[..., None]).astype(np.float32)
    out = found[0].copy()
    out[Y0:Y1, X0:X1, :3] = np.clip(after * cv2.resize(gain, (X1 - X0, Y1 - Y0), interpolation=cv2.INTER_LINEAR), 0, 1)
    return out, found[1]


def _fix_stain(rgb, box, ref_xy, other):
    """fix_spot's work: (picture, share of the box that was stained), or None when no stain is found."""
    P = STAIN_TOOL
    H, W = rgb.shape[:2]
    b = [min(max(float(v), 0.0), 1.0) for v in box]
    X0, X1 = int(min(b[0], b[2]) * W), min(W, int(max(b[0], b[2]) * W) + 1)
    Y0, Y1 = int(min(b[1], b[3]) * H), min(H, int(max(b[1], b[3]) * H) + 1)
    if X1 - X0 < 3 or Y1 - Y0 < 3:
        return None
    pad = int(max(0.45 * max(X1 - X0, Y1 - Y0), 0.02 * W, 8))
    cx0, cy0, cx1, cy1 = max(0, X0 - pad), max(0, Y0 - pad), min(W, X1 + pad), min(H, Y1 + pad)
    crop = np.ascontiguousarray(rgb[cy0:cy1, cx0:cx1, :3], np.float32)
    k = min(1.0, 900.0 / W, P["work"] / float(max(crop.shape[:2])))
    h, w = max(8, int(round(crop.shape[0] * k))), max(8, int(round(crop.shape[1] * k)))
    paper = 1.0 - cv2.dilate(_stain_line_mask(crop, W), np.ones((3, 3), np.uint8)).astype(np.float32)
    s = max(1.0, P["blur"] * k * W / 900.0)
    den = cv2.GaussianBlur(cv2.resize(paper, (w, h), interpolation=cv2.INTER_AREA), (0, 0), s)
    num = cv2.GaussianBlur(cv2.resize(crop * paper[..., None], (w, h), interpolation=cv2.INTER_AREA), (0, 0), s)
    lay = np.clip(num / np.maximum(den, 1e-3)[..., None], 0.004, 1.0).astype(np.float32)          # the colours, linework left out
    seen = den > 0.15
    sl = (slice(int((Y0 - cy0) * k), max(int((Y0 - cy0) * k) + 2, min(h, int(math.ceil((Y1 - cy0) * k))))),
          slice(int((X0 - cx0) * k), max(int((X0 - cx0) * k) + 2, min(w, int(math.ceil((X1 - cx0) * k))))))
    inbox = np.zeros((h, w), bool)
    inbox[sl] = True
    ring = seen & ~inbox
    if int(ring.sum()) < 30 or not seen[sl].any():
        return None
    cv2.setRNGSeed(7)                                                      # (the same box gives the same result, now and when the page is cleaned again)
    rgb_pts, lab_pts = lay[ring], cv2.cvtColor(lay, cv2.COLOR_RGB2LAB)[ring]
    if len(rgb_pts) > 12000:
        q = np.random.default_rng(1).choice(len(rgb_pts), 12000, replace=False)
        rgb_pts, lab_pts = rgb_pts[q], lab_pts[q]
    inks = [(c, 0.0) for c in _ink_medians(rgb_pts, lab_pts, P["inks"], P["share"])]
    kk = 260.0 / max(H, W)
    small = cv2.resize(rgb[..., :3], (max(8, int(W * kk)), max(8, int(H * kk))), interpolation=cv2.INTER_AREA).astype(np.float32)
    rest = np.ones(small.shape[:2], bool)
    rest[int(Y0 * kk):int(Y1 * kk) + 1, int(X0 * kk):int(X1 * kk) + 1] = False
    if int(rest.sum()) > 200:
        pp = np.maximum(small[rest], 0.004)
        inks += [(c, P["page_cost"]) for c in _ink_medians(pp, cv2.cvtColor(pp.reshape(1, -1, 3), cv2.COLOR_RGB2LAB)[0], P["page_inks"], 20.0 / len(pp))]
    inks = _drop_stained_inks(inks, small, (X0 * kk, Y0 * kk, X1 * kk, Y1 * kk))
    if ref_xy is not None:                                                 # the colour the person clicked goes before all the others
        rx, ry, r = int(ref_xy[0] * W), int(ref_xy[1] * H), max(4, int(0.006 * W))
        patch = rgb[max(0, ry - r):ry + r + 1, max(0, rx - r):rx + r + 1, :3].reshape(-1, 3)
        if len(patch):
            inks = [(c, cost + 2.0) for c, cost in inks] + [(np.median(patch, axis=0), 0.0)]
    v, ok = np.log(lay[sl]), seen[sl].astype(np.float32)
    levels = np.arange(0.0, P["most"] + 1e-6, P["step"], dtype=np.float32)
    noise = P["noise"] + 0.012 / np.maximum(lay[sl] @ LUMA, 0.03)
    wsum = cv2.GaussianBlur(ok, (0, 0), P["calm"]) + 1e-3

    def calm(cost):
        a = np.stack([cv2.GaussianBlur(cost[..., q] * ok, (0, 0), P["calm"]) for q in range(len(levels))], -1) / wsum[..., None]
        return a + P["prior"] * (levels > 0) + P["strong"] * levels ** 2                                # (a very strong stain is the less likely answer)

    def strength(a):                                                       # the cheapest strength, read between two levels
        q = a.argmin(-1)
        qi = np.clip(q, 1, len(levels) - 2)
        yy, xx = np.indices(q.shape)
        lo, mid, hi = a[yy, xx, qi - 1], a[yy, xx, qi], a[yy, xx, qi + 1]
        bend = lo - 2 * mid + hi
        off = np.clip(0.5 * (lo - hi) / np.maximum(bend, 1e-6), -0.5, 0.5) * P["step"]
        return cv2.GaussianBlur(np.where((q > 0) & (q < len(levels) - 1) & (bend > 1e-6), levels[q] + off, levels[q]).astype(np.float32), (0, 0), 1.2)

    best = None
    for t in P["tints"]:
        d = np.array(t, np.float32)
        d /= np.linalg.norm(d)
        cost = np.full(v.shape[:2] + (len(levels),), P["worst"], np.float32)
        for ink, extra in inks:
            g = np.log(np.maximum(np.asarray(ink, np.float32), 0.004)) - v
            p = g @ d
            miss = ((g - p[..., None] * d) ** 2).sum(-1) / noise ** 2 + extra
            cost = np.minimum(cost, miss[..., None] + ((p[..., None] - levels) / (P["fit"] + noise - P["noise"])[..., None]) ** 2)
        free = calm(cost)
        if ref_xy is None:
            cost[..., 0] = np.minimum(cost[..., 0], other)
        sure = calm(cost)
        total = float((sure.min(-1) * ok).sum())
        if best is None or total < 0.97 * best[0]:
            best = (total, d, free, sure)
    _total, d, free, sure = best
    seed, S = strength(sure) > 0.05, strength(free)                        # where a stain is certain; how strong it is (also at its faint edge)
    near = cv2.dilate(seed.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * P["reach"] + 1,) * 2)) > 0
    _n, lbl = cv2.connectedComponents(((S > 0.04) & near).astype(np.uint8), connectivity=4)
    S = S * np.clip(cv2.GaussianBlur((np.isin(lbl, np.unique(lbl[seed & (lbl > 0)])) & (lbl > 0)).astype(np.float32), (0, 0), 1.5) * 1.6, 0, 1)
    n, lbl, st, _c = cv2.connectedComponentsWithStats((S > 0.05).astype(np.uint8), connectivity=8)
    for i in range(1, n):                                                  # (a crumb is not a stain)
        if st[i, cv2.CC_STAT_AREA] < 0.004 * S.size:
            S[lbl == i] = 0
    share = float((S > 0.05).mean())
    if share < 0.004:
        return None
    full = np.zeros((h, w), np.float32)
    full[sl] = S
    dist = cv2.distanceTransform(np.pad(inbox.astype(np.uint8), 1), cv2.DIST_L2, 3)[1:-1, 1:-1]          # it fades out at the box, never past it
    full *= np.clip(dist / max(2.0, 0.035 * min(S.shape)), 0, 1)
    G = cv2.resize(full, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_LINEAR)
    G = G * np.clip((cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY) - 0.03) / 0.09, 0, 1)                          # black ink stays black
    res = np.clip(crop * np.exp(np.minimum(G, 1.1)[..., None] * d), 0, 1)
    out = rgb.copy()
    out[cy0:cy1, cx0:cx1, :3] = np.where((G > 0)[..., None], res, crop)
    return out, round(max(share, 0.001), 3)


EDGE_RES_FULL, EDGE_RES_END = 0.032, 0.050      # v0.36.39: edge residue is cleaned within 3.2% of the page's short side from an edge, fading out by 5%
EDGE_RES_TEXTURE = 0.30                          # share of the pixel's own fine lightness texture (halftone dots) that is kept


def clean_edge_residue(img: np.ndarray, amount: float = 1.0):
    """v0.36.39: the paper steps leave a band of greenish / olive halftone residue along some edges (the Parade cover's right edge) and the colour steps then turn it into
    olive blotches that are not in the scan. Within a few percent of a page edge, pale pixels that are warm / olive (Lab hue 55 - 135, chroma under ~46, light) AND darker or
    more coloured than the clean paper next to them are brought to that paper (its lightness and colour, found from the clean paper-like pixels around, never from art),
    keeping EDGE_RES_TEXTURE of their own fine lightness texture. Cool tints (a pale sky), printed colour (chroma 46 and up), ink and anything with no clean paper nearby
    are left alone. Returns (image, share of the page changed)."""
    if img.ndim != 3 or amount <= 0 or min(img.shape[:2]) < 200:
        return img, 0.0
    H, W = img.shape[:2]
    sc = max(H, W) / 1800.0
    lab = cv2.cvtColor(np.ascontiguousarray(img, np.float32), cv2.COLOR_RGB2LAB)
    sg = max(1.5, 2.5 * sc)
    Ls = cv2.GaussianBlur(lab, (0, 0), sg)
    Cs = np.hypot(Ls[..., 1], Ls[..., 2])
    yy, xx = np.mgrid[0:H, 0:W]
    d = np.minimum(np.minimum(xx, W - 1 - xx), np.minimum(yy, H - 1 - yy)).astype(np.float32) / float(min(H, W))
    E = np.clip((EDGE_RES_END - d) / (EDGE_RES_END - EDGE_RES_FULL), 0, 1)
    if float(E.max()) <= 0:
        return img, 0.0
    wp = ((Ls[..., 0] > 86.0) & (Cs < 14.0)).astype(np.float32)               # clean paper-like pixels (the reference)
    sr = max(8.0, 40.0 * sc)
    den = cv2.GaussianBlur(wp, (0, 0), sr)
    ok = den > 0.08
    if not ok.any():
        return img, 0.0
    ref = np.stack([cv2.GaussianBlur(wp * Ls[..., k], (0, 0), sr) / np.maximum(den, 1e-4) for k in range(3)], -1)
    hue = np.degrees(np.arctan2(Ls[..., 2], Ls[..., 1])) % 360
    dl = ref[..., 0] - Ls[..., 0]
    dc = np.hypot(Ls[..., 1] - ref[..., 1], Ls[..., 2] - ref[..., 2])
    gate_h = np.clip(1.0 - np.maximum(0.0, np.abs(hue - 95.0) - 40.0) / 15.0, 0, 1)
    r = (E * ok * np.clip(np.maximum((dl - 4.0) / 6.0, (dc - 6.0) / 6.0), 0, 1) * gate_h
         * np.clip((Ls[..., 0] - 66.0) / 6.0, 0, 1) * np.clip((46.0 - Cs) / 6.0, 0, 1))
    r = cv2.GaussianBlur(r.astype(np.float32), (0, 0), max(2.0, 4.0 * sc))
    r = np.clip(r * 1.6, 0, 1) * float(min(amount, 1.0))                        # (a soft mask, grown a little so the whole blotch is covered)
    try:                                                                        # v0.36.78: a page number alone on the paper near the edge is ink, not residue: its grey edge stays
        gk = glyph_keep(lab, _page_paper_lab(img), alone=True, near=(r > 0.02))
    except Exception:
        gk = None
    if gk is not None and gk.any():
        r = r * (1.0 - cv2.GaussianBlur(gk.astype(np.float32), (0, 0), 1.0))
    try:                                                                        # v0.37.49: nor are the first / last letters of a column of words (blurred, small grey letters look like residue)
        P_, e_ = _page_paper_lab(img), int(EDGE_RES_END * min(H, W))
        wk = None if P_ is None else _lines_run_on(np.linalg.norm(lab - np.asarray(P_, np.float32)[None, None, :], axis=2), (e_, 0, W - e_, H), ("left", "right"))
    except Exception:
        wk = None
    if wk is not None and wk.any():
        wk = wk.astype(np.float32)
        r = r * (1.0 - np.maximum(wk, cv2.GaussianBlur(wk, (0, 0), 1.0)))
    if float(r.max()) < 0.05:
        return img, 0.0
    new = lab.copy()
    new[..., 0] = lab[..., 0] * (1 - r) + (ref[..., 0] + EDGE_RES_TEXTURE * (lab[..., 0] - Ls[..., 0])) * r
    new[..., 1] = lab[..., 1] * (1 - r) + ref[..., 1] * r
    new[..., 2] = lab[..., 2] * (1 - r) + ref[..., 2] * r
    out = np.clip(cv2.cvtColor(new.astype(np.float32), cv2.COLOR_LAB2RGB), 0, 1).astype(img.dtype)
    return out, float((r > 0.5).mean())

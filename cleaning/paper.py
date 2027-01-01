"""The paper of a page: finding it, its colour, light that is uneven, bare paper, photos and dark grounds that only look like paper."""
from __future__ import annotations

import hashlib
import math
import threading

import cv2
import numpy as np

from cleaning.basics import Options, _hex_to_rgb01, _odd, hexcol

# ==== the code ====


LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)
PAPER_MIN_A, PAPER_MAX_B = -2.5, 41.0      # Lab a / b of the brightest flat colour: below / above these it is a printed yellow, not paper (a title panel, a yellow sky)


# --------------------------------------------------------------------------- #
# 2. Paper detection and colour / illumination correction
# --------------------------------------------------------------------------- #


def analyze_paper(rgb: np.ndarray, l_tol: float = 22.0):
    """Find unprinted paper (balloons, gutters, margins). Returns None if the page
    has no recognisable paper (e.g. full-bleed art)."""
    H, W = rgb.shape[:2]
    s = min(1.0, 800.0 / max(H, W))
    if s < 1.0:
        small = cv2.resize(rgb, (max(8, round(W * s)), max(8, round(H * s))), interpolation=cv2.INTER_AREA)
    else:
        small = rgb.copy()
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    chroma = np.hypot(a, b)
    Lref = float(np.percentile(L, 98))
    if Lref < 55:
        return None
    core = (L >= Lref - 6) & (chroma <= 50)
    if core.mean() < 0.01:
        return None
    a0, b0, L0 = (float(np.median(v[core])) for v in (a, b, L))
    if abs(a0) > 12 or not (-6 <= b0 <= 45):       # not a plausible paper tint
        return None
    if a0 < PAPER_MIN_A or b0 > PAPER_MAX_B:       # aged paper is cream / tan (red-yellow), never green-yellow or lemon: that is a printed yellow panel
        return None
    mask = (np.hypot(a - a0, b - b0) <= 12) & (L >= L0 - l_tol) & (L <= L0 + 8)
    mask = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    if mask.mean() < 0.02:
        return None

    h, w = mask.shape
    gh, gw, cells = 6, 8, 0
    for i in range(gh):
        for j in range(gw):
            if mask[i * h // gh:(i + 1) * h // gh, j * w // gw:(j + 1) * w // gw].mean() >= 0.02:
                cells += 1
    cov = cells / float(gh * gw)
    deg = 2 if cov >= 0.55 else (1 if cov >= 0.30 else 0)
    return dict(small=small, mask=mask, coverage=cov, deg=deg, L0=L0, a0=a0, b0=b0)


def _design(x, y, deg):
    cols = [np.ones_like(x)]
    if deg >= 1:
        cols += [x, y]
    if deg >= 2:
        cols += [x * x, x * y, y * y]
    return np.stack(cols, axis=-1)


def fit_paper_field(info):
    """Robustly fit a smooth per-channel surface to the paper pixels.
    Returns (field[h,w,3], mask) at the analysis resolution, or None."""
    small, mask, deg = info["small"], info["mask"], info["deg"]
    h, w = mask.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xn, yn = xx / max(w - 1, 1) * 2 - 1, yy / max(h - 1, 1) * 2 - 1
    grid = _design(xn, yn, deg)
    rng = np.random.default_rng(0)

    field = None
    for it in range(2):
        idx = np.flatnonzero(mask.ravel())
        if idx.size < 300:
            return None
        if idx.size > 40000:
            idx = rng.choice(idx, 40000, replace=False)
        A = grid.reshape(-1, grid.shape[-1])[idx]
        ch = small.reshape(-1, 3)[idx]
        Y = ch @ LUMA
        keep = np.ones(idx.size, bool)
        for _ in range(5):                               # asymmetric trimming: converge to the
            c = np.linalg.lstsq(A[keep], Y[keep], rcond=None)[0]   # bright paper envelope
            res = Y - A @ c
            mad = 1.4826 * np.median(np.abs(res[keep] - np.median(res[keep]))) + 1e-4
            nk = (res > -2.0 * mad) & (res < 3.0 * mad)
            if nk.sum() < 200 or (nk == keep).all():
                break
            keep = nk
        coefs = np.linalg.lstsq(A[keep], ch[keep], rcond=None)[0]
        field = np.clip(grid @ coefs, 0.25, 1.5).astype(np.float32)
        if it == 0:                                      # re-select paper relative to local field
            ls = cv2.cvtColor(small, cv2.COLOR_RGB2LAB)
            lf = cv2.cvtColor(np.clip(field, 0, 1), cv2.COLOR_RGB2LAB)
            dL = ls[..., 0] - lf[..., 0]
            dab = np.hypot(ls[..., 1] - lf[..., 1], ls[..., 2] - lf[..., 2])
            m2 = (dL >= -16) & (dL <= 6) & (dab <= 10)
            mask = cv2.erode(m2.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    return field, mask


PROFILE_DE = 8.0          # pages whose clean paper differs more than this are not matched to the batch
PROFILE_BP_TOL = 0.06     # ...and likewise for black points
WHITE_STRETCH_CLIP_PCT = 99.0   # the white-point stretch of a page with no paper stops before this share of its brightest colour channel reaches white (v0.36.33)


# --------------------------------------------------------------------------- #
# Stain-aware paper model: margins and gutters (blank paper reaching the page edge) plus
# clean white areas define how the paper's colour and brightness vary across THIS page.
# --------------------------------------------------------------------------- #


def color_de(a, b) -> float:
    """CIE dE76 between two RGB colours given as 0..1 triples."""
    lab = cv2.cvtColor(np.array([[a, b]], np.float32).reshape(1, 2, 3), cv2.COLOR_RGB2LAB)[0]
    return float(np.linalg.norm(lab[0] - lab[1]))


def _drop_printed_tints(ls: np.ndarray, net: np.ndarray, grad_thr: float = 2.0, min_dc: float = 7.0):
    """A pale printed background (cream caption box, pale blue sky, pink panel) looks like paper but is ink:
    whitening it would remove real colour. A stain fades smoothly into the paper around it, whereas a printed
    tint is bounded by a sharp edge and differs in colour from the paper just across that edge. Split the paper
    network along sharp colour edges and drop regions that are clearly more (or differently) coloured than the
    neighbouring paper. Stains, which have no such edge, stay in."""
    if not net.any():
        return net
    lab = cv2.GaussianBlur(ls, (0, 0), 1.0)
    gx, gy = cv2.Sobel(lab, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(lab, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt((gx ** 2 + gy ** 2).sum(-1)) / 8.0
    edge = cv2.dilate((grad > grad_thr).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    seg = (net & ~edge).astype(np.uint8)
    n, lbl, st, _ = cv2.connectedComponentsWithStats(seg, connectivity=4)
    h, w = net.shape
    out = net.copy()
    ab = lab[..., 1:3]
    bm = max(3, int(0.03 * min(h, w)))
    band = np.zeros((h, w), bool)
    band[:bm] = band[-bm:] = True
    band[:, :bm] = band[:, -bm:] = True
    touch = np.bincount(lbl[band], minlength=n)         # the paper that reaches the page edge most is the reference
    order = sorted((i for i in range(1, n) if st[i][4] >= 0.0008 * h * w), key=lambda i: (-touch[i], -st[i][4]))
    kept = np.zeros((h, w), bool)                 # paper accepted so far; the first (edge-touching) region is the reference
    for rank, i in enumerate(order):
        comp = lbl == i
        if rank > 0:
            near = (cv2.dilate(comp.astype(np.uint8), np.ones((41, 41), np.uint8)) > 0) & kept
            if near.sum() >= 40:
                dc = float(np.linalg.norm(np.median(ab[comp], axis=0) - np.median(ab[near], axis=0)))
                dL = float(np.median(lab[..., 0][comp]) - np.median(lab[..., 0][near]))
                db = float(np.median(ab[comp][:, 1]) - np.median(ab[near][:, 1]))
                stain_like = dL <= -12.0 and db >= 3.0        # a stain is darker AND yellower than the paper beside it
                if dc >= min_dc and not stain_like:
                    out &= ~(cv2.dilate(comp.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
                    continue
        kept |= comp
    # everything else in the network (small or ragged bits, the cut lines themselves): keep a pixel only if its
    # colour is close to the accepted paper nearby, so textured printed areas cannot sneak in piece by piece
    _lut = np.zeros(n, bool)
    _lut[order] = True
    processed = _lut[lbl]
    rest = net & ~processed
    if rest.any() and kept.any():
        kf = kept.astype(np.float32)
        den = cv2.GaussianBlur(kf, (0, 0), 25.0)
        num = cv2.GaussianBlur(ab * kf[..., None], (0, 0), 25.0)
        glob = np.median(ab[kept], axis=0)
        ref = np.where((den > 1e-3)[..., None], num / np.maximum(den[..., None], 1e-3), glob)
        diff = np.linalg.norm(ab - ref, axis=-1)
        Lk = lab[..., 0]
        Lref = np.where(den > 1e-3, cv2.GaussianBlur(Lk * kf, (0, 0), 25.0) / np.maximum(den, 1e-3), float(np.median(Lk[kept])))
        stain_px = ((Lk - Lref) <= -12.0) & ((ab[..., 1] - ref[..., 1]) >= 3.0)
        out = (out & processed & kept) | (rest & ((diff < min_dc) | stain_px))
    return out


# --- v0.36.45: a printed PHOTOGRAPH (a black-and-white portrait on a letters page) is neither paper nor stained print ---------------------------------------------------
# The paper steps take a pale grey neutral area for stained paper and level it (bleached), the colour steps take its grey for faded print (saturated, speckled) and the
# black steps stretch it (blocked up): the picture is washed out and lost. A photo block is found by what it IS: a big, solid RECTANGLE of neutral continuous tone (not line
# art, not a flat fill, not mostly paper white), with a frame line or a clear edge against the page. It is kept as scanned (see hold_photo) and is left out of every paper
# measurement (paper_network).
PHOTO_WIDTH = 800                      # the page is looked at at this width
PHOTO_C_MAX = 9.0                      # neutral: Lab chroma under this
PHOTO_BLOCK = 16                       # px (at PHOTO_WIDTH): the page is cut into blocks of this size
PHOTO_MID_MIN = 0.55                   # a photo block: neutral, and more than this share of it is mid-tone (Lab L 22 to 78: not paper white, not solid ink)
PHOTO_DENS_MIN = 0.50                  # the core: photo blocks with at least this share of photo blocks round them (7 x 7 blocks)
PHOTO_AREA_MIN, PHOTO_AREA_MAX = 0.05, 0.50    # share of the page: a small picture is not worth it, and half the page or more is a black-and-white PAGE, not a photo on one
PHOTO_FILL_MIN = 0.65                  # the core fills at least this much of its own bounding box (a rectangle)
PHOTO_ENT_MIN = 3.0                    # bits of lightness entropy (32 bins): continuous tone; a flat fill or a two-tone block has less
PHOTO_EDGE_MAX = 0.20                  # share of the block with strong edges: line art and halftone shading have a lot, a photo little
PHOTO_LIGHT_MAX = 0.50                 # at most this share of the block is lighter than L 70 (a pale block of blank paper is not a photo)
PHOTO_FRAME_L, PHOTO_FRAME_MIN = 62.0, 0.90    # a frame line: a row / column that is darker than L 62 along 90% of the photo's width / height
PHOTO_SNAP = 0.06                      # each side of the box is moved to the photo's edge within this share of the page size
PHOTO_STEP_MIN = 10.0                  # no frame line: the edge is the strongest step in lightness (at least this many L) along the side
PHOTO_FEATHER = 1.0                    # sigma, px, of the soft rim of the photo mask


def _photo_snap(L: np.ndarray, box):
    """Move each side of a candidate box to the OUTER edge of the photo: the outermost row / column near it that is dark (a frame line) along nearly its whole length, else
    the strongest step in lightness across the side. None when a side has neither (then it is not a photo block we can cut out cleanly)."""
    h, w = L.shape
    x0, y0, x1, y1 = box
    dark = L < PHOTO_FRAME_L
    sx, sy = max(2, int(PHOTO_SNAP * w)), max(2, int(PHOTO_SNAP * h))
    ys, ye = y0 + (y1 - y0) // 8, y1 - (y1 - y0) // 8
    xs, xe = x0 + (x1 - x0) // 8, x1 - (x1 - x0) // 8
    if ye <= ys or xe <= xs:
        return None
    colf, rowf = dark[ys:ye].mean(0), dark[:, xs:xe].mean(1)
    colL, rowL = L[ys:ye].mean(0), L[:, xs:xe].mean(1)

    def find(frac, mean, lo, hi, lead):
        lo, hi = max(1, lo), min(len(frac) - 1, hi)
        if hi <= lo:
            return None
        idx = range(lo, hi) if lead else range(hi - 1, lo - 1, -1)
        for i in idx:
            if frac[i] >= PHOTO_FRAME_MIN:
                return i if lead else i + 1
        best, bi = 0.0, None                                      # no frame line: the biggest step from the page into the picture
        for i in range(lo, hi):
            a, b = mean[max(0, i - 3):i].mean() if i >= 1 else mean[0], mean[i:i + 3].mean()
            d = abs(b - a) if lead else abs(a - b)
            if d > best:
                best, bi = d, i
        return bi if best >= PHOTO_STEP_MIN else None

    nx0 = find(colf, colL, x0 - sx, x0 + sx, True)
    nx1 = find(colf, colL, x1 - sx, x1 + sx, False)
    ny0 = find(rowf, rowL, y0 - sy, y0 + sy, True)
    ny1 = find(rowf, rowL, y1 - sy, y1 + sy, False)
    if None in (nx0, nx1, ny0, ny1) or nx1 - nx0 < 0.05 * w or ny1 - ny0 < 0.05 * h:
        return None
    return int(nx0), int(ny0), int(nx1), int(ny1)


def photo_blocks(rgb: np.ndarray):
    """The photographs on a page: a list of (x0, y0, x1, y1) boxes as fractions of the width / height (see PHOTO_*). [] when there is none."""
    try:
        H, W = rgb.shape[:2]
        if rgb.ndim != 3 or min(H, W) < 200:
            return []
        k = min(1.0, PHOTO_WIDTH / float(W))
        a = np.ascontiguousarray(rgb, np.float32)
        small = cv2.resize(a, (max(32, round(W * k)), max(32, round(H * k))), interpolation=cv2.INTER_AREA) if k < 1.0 else a
        h, w = small.shape[:2]
        lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB)
        L, C = lab[..., 0], np.hypot(lab[..., 1], lab[..., 2])
        g = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY) * 100.0
        mag = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)) / 4.0
        B = PHOTO_BLOCK
        gh, gw = h // B, w // B
        if gh < 6 or gw < 6:
            return []
        Lb = L[:gh * B, :gw * B].reshape(gh, B, gw, B)
        Cb = C[:gh * B, :gw * B].reshape(gh, B, gw, B)
        cand = ((Cb.mean((1, 3)) < PHOTO_C_MAX) & (((Lb >= 22) & (Lb <= 78)).mean((1, 3)) > PHOTO_MID_MIN)).astype(np.float32)      # a block of neutral MID-TONES: not paper, not ink
        core = ((cv2.blur(cand, (7, 7)) >= PHOTO_DENS_MIN) & (cand > 0)).astype(np.uint8)
        core = cv2.morphologyEx(core, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        n, _lbl, st, _c = cv2.connectedComponentsWithStats(core, connectivity=8)
        out = []
        for i in range(1, n):
            x, y, bw, bh, ar = [int(v) for v in st[i]]
            if not (PHOTO_AREA_MIN * gh * gw <= ar <= PHOTO_AREA_MAX * gh * gw) or ar < PHOTO_FILL_MIN * bw * bh:
                continue
            x0, y0, x1, y1 = x * B, y * B, (x + bw) * B, (y + bh) * B
            Lr, Cr, er = L[y0:y1, x0:x1].ravel(), C[y0:y1, x0:x1].ravel(), mag[y0:y1, x0:x1].ravel()
            hist = np.histogram(Lr, bins=32, range=(0, 100))[0] / float(Lr.size)
            ent = float(-(hist * np.log2(hist + 1e-9)).sum())
            if float(Cr.mean()) > PHOTO_C_MAX or ent < PHOTO_ENT_MIN or float((er > 6).mean()) > PHOTO_EDGE_MAX or float((Lr >= 70).mean()) > PHOTO_LIGHT_MAX:
                continue
            b = _photo_snap(L, (x0, y0, x1, y1))
            if b is not None:
                out.append((b[0] / float(w), b[1] / float(h), b[2] / float(w), b[3] / float(h)))
        return out
    except Exception:
        return []


def photo_mask(rgb: np.ndarray):
    """A soft 0..1 mask (the size of `rgb`) of its photographs, or None when it has none."""
    boxes = photo_blocks(rgb)
    if not boxes:
        return None
    H, W = rgb.shape[:2]
    m = np.zeros((H, W), np.float32)
    for fx0, fy0, fx1, fy1 in boxes:
        m[max(0, int(round(fy0 * H))):min(H, int(round(fy1 * H))), max(0, int(round(fx0 * W))):min(W, int(round(fx1 * W)))] = 1.0
    return np.clip(cv2.GaussianBlur(m, (0, 0), PHOTO_FEATHER), 0, 1) if PHOTO_FEATHER > 0 else m


def hold_photo(img: np.ndarray, ref: np.ndarray, pm):
    """The photograph(s) of `ref` (the scan in the geometry of `img`) put back into `img`: a photo is kept as scanned."""
    if pm is None or img.shape != ref.shape or pm.shape != img.shape[:2]:
        return img
    return (img * (1.0 - pm[..., None]) + ref * pm[..., None]).astype(img.dtype)


# --- v0.36.45: a PALE GRAPHIC BEHIND RUNNING TEXT (a faded ship drawing under a letters column) may be cleaned or lightly enhanced, but never overtakes the lettering ------------
# 'If the imagery is behind text, you do not need to strengthen it. Keep it faded so that the lettering is readable.' / 'The image behind text can be cleaned or lightly enhanced, but
# it should not overtake the text.' The colour steps strengthen every pale colour, so the washed-blue streaks behind a column of text turned saturated cyan and the letters had to
# fight them. A block of running text (many small dark glyph shapes, closed into a block) whose ground is white paper with a very pale tint on it is such a place; there the
# colour of the scan plus a small allowance is the ceiling and the scan's lightness the floor (keep_faded_behind_text).
TEXT_GROUND_WIDTH = 1250               # the page is looked at at this width (sc = 1)
TEXT_GROUND_AREA = 0.012               # a block of text is at least this share of the page
TEXT_GROUND_GLYPH = 0.30               # share of the block that its glyph boxes fill
TEXT_GROUND_GLYPH_PRINTED = 0.20       # ... on a page whose whole ground is printed (the text there is set wider apart)
TEXT_GROUND_COL_MIN, TEXT_GROUND_PAP_MIN = 0.15, 0.15   # share of the block that is pale colour (chroma 8 and up, L 70 and up) / is white paper (neutral, L 85 and up)
TEXT_GROUND_CHROMA_MAX = 14.5          # the pale colour is very pale: its mean chroma is at most this (a pale tint, not a printed colour)
TEXT_GROUND_GAIN, TEXT_GROUND_ADD = 0.25, 1.5   # behind the text a pale colour may be made this much stronger than the scan has it (a quarter, and 1.5 chroma) - cleaned or lightly enhanced, never overtaking the lettering
TEXT_GROUND_DL = 5.0                   # ... and may not be made darker than the scan by more than this (Lab L)


def text_ground_mask(rgb: np.ndarray, skip=None, printed: bool = False):
    """A soft 0..1 mask (the size of `rgb`) of the blocks of running text that sit on white paper with a very pale printed graphic behind them, or None. `skip` (a mask) leaves
    a photograph out of the measurements. `printed` (the page's whole ground is a printed picture, see printed_ground_page): every block of running text counts, there is no paper in it to look for."""
    try:
        H, W = rgb.shape[:2]
        if rgb.ndim != 3 or min(H, W) < 200:
            return None
        k = min(1.0, TEXT_GROUND_WIDTH / float(max(H, W)))
        a = np.ascontiguousarray(rgb, np.float32)
        s = cv2.resize(a, (max(32, round(W * k)), max(32, round(H * k))), interpolation=cv2.INTER_AREA) if k < 1.0 else a
        h, w = s.shape[:2]
        sc = max(h, w) / float(TEXT_GROUND_WIDTH)
        Y = (s @ LUMA).astype(np.float32)
        lab = cv2.cvtColor(s, cv2.COLOR_RGB2LAB)
        L, C = lab[..., 0], np.hypot(lab[..., 1], lab[..., 2])
        ke = np.ones((_odd(max(5, 9 * sc)),) * 2, np.uint8)
        paper = cv2.dilate(Y, ke)
        narrow = cv2.morphologyEx(Y, cv2.MORPH_CLOSE, ke) - Y            # narrow dark strokes (as find_lettering)
        cand = ((narrow > 0.12) & (paper > (0.40 if printed else 0.72))).astype(np.uint8)         # (text on a dim printed ground is judged against that ground)
        n, _lb, st, _c = cv2.connectedComponentsWithStats(cand, connectivity=8)
        glyph = np.zeros((h, w), np.uint8)
        for i in range(1, n):
            x, y, bw, bh, ar = [int(v) for v in st[i]]
            if ar < 4 or max(bw, bh) < 3 * sc or bh > 24 * sc or bw > 120 * sc:
                continue                                                   # specks, long linework, big shapes
            glyph[y:y + bh, x:x + bw] = 1
        if int(glyph.sum()) < 0.002 * h * w:
            return None
        blk = cv2.morphologyEx(glyph, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (_odd(40 * sc), _odd(26 * sc))))
        blk = cv2.morphologyEx(blk, cv2.MORPH_OPEN, np.ones((_odd(30 * sc), _odd(60 * sc)), np.uint8))
        n2, l2, s2, _c = cv2.connectedComponentsWithStats(blk, connectivity=8)
        sk = None
        if skip is not None:
            sk = cv2.resize(skip, (w, h), interpolation=cv2.INTER_AREA) > 0.01
        keep = np.zeros((h, w), np.float32)
        for i in range(1, n2):
            x, y, bw, bh, ar = [int(v) for v in s2[i]]
            if ar < TEXT_GROUND_AREA * h * w:
                continue
            m = l2[y:y + bh, x:x + bw] == i
            if sk is not None:
                m = m & ~sk[y:y + bh, x:x + bw]
            if int(m.sum()) < TEXT_GROUND_AREA * h * w:
                continue
            gd = float(glyph[y:y + bh, x:x + bw][m].mean())
            Lr, Cr = L[y:y + bh, x:x + bw][m], C[y:y + bh, x:x + bw][m]
            pale = (Lr >= 70) & (Cr >= 8)
            col, pap = float(pale.sum()) / Lr.size, float(((Lr >= 85) & (Cr < 8)).sum()) / Lr.size
            cm = float(Cr[pale].mean()) if pale.any() else 0.0
            if (gd >= TEXT_GROUND_GLYPH_PRINTED) if printed else (gd >= TEXT_GROUND_GLYPH and col >= TEXT_GROUND_COL_MIN and pap >= TEXT_GROUND_PAP_MIN and cm <= TEXT_GROUND_CHROMA_MAX):
                keep[y:y + bh, x:x + bw][m] = 1.0
        if not keep.any():
            return None
        keep = cv2.GaussianBlur(keep, (0, 0), max(1.0, 3.0 * sc))
        return np.clip(cv2.resize(keep, (W, H), interpolation=cv2.INTER_LINEAR), 0, 1)
    except Exception:
        return None


def keep_faded_behind_text(img: np.ndarray, ref: np.ndarray, tm, lmin: float = 40.0):
    """Inside the text-ground mask `tm` a pale printed colour may be cleaned or LIGHTLY enhanced, but it never overtakes the lettering: its chroma is at most the scan's (`ref`, the
    original in the geometry of `img`) plus TEXT_GROUND_GAIN and TEXT_GROUND_ADD, it keeps the scan's hue (the colour steps move a washed lavender streak toward saturated cyan), and it is
    not darker than the scan by more than TEXT_GROUND_DL (a darker ground costs the lettering its contrast). White paper (chroma under 8 in the scan; the paper tone warms it) and black
    ink are not touched, and a colour the steps made fainter or lighter stays so. Returns the image."""
    if tm is None or img.shape != ref.shape or tm.shape != img.shape[:2]:
        return img
    lo = cv2.cvtColor(np.ascontiguousarray(img, np.float32), cv2.COLOR_RGB2LAB)
    lr = cv2.cvtColor(np.ascontiguousarray(ref, np.float32), cv2.COLOR_RGB2LAB)
    co, cr = np.hypot(lo[..., 1], lo[..., 2]), np.hypot(lr[..., 1], lr[..., 2])
    over = (co > cr) & (lr[..., 0] >= lmin)
    dark = (lr[..., 0] - lo[..., 0] > TEXT_GROUND_DL) & (lr[..., 0] >= lmin)
    if not (over.any() or dark.any()):
        return img
    ramp = tm * np.clip((cr - 6.0) / 4.0, 0.0, 1.0)
    w = (ramp * over).astype(np.float32)
    wl = (ramp * dark).astype(np.float32)
    if float(max(w.max(), wl.max())) < 0.01:
        return img
    cap = cr * (1.0 + TEXT_GROUND_GAIN) + TEXT_GROUND_ADD
    t = np.minimum(co, cap) / np.maximum(cr, 1e-3)                    # the scan's hue, at the chroma the result has - or the allowed one when that is more
    lo[..., 1] = lo[..., 1] * (1.0 - w) + lr[..., 1] * t * w
    lo[..., 2] = lo[..., 2] * (1.0 - w) + lr[..., 2] * t * w
    lo[..., 0] = lo[..., 0] * (1.0 - wl) + (lr[..., 0] - TEXT_GROUND_DL) * wl
    new = np.clip(cv2.cvtColor(lo, cv2.COLOR_LAB2RGB), 0, 1).astype(img.dtype)
    return np.where((np.maximum(w, wl) > 0.002)[..., None], new, img)         # (a pixel the rule does not reach is exactly as it was: no colour-space round trip)


_PN_CACHE = []                  # (key, result): the last few paper networks, so the same picture is never analysed twice in one cleaning
_PN_LOCK = threading.Lock()


PAPER_GROUND_DROP = 28.0       # v0.36.47: paper that is darker than the page's clean paper by more than this (Lab L; the 90th percentile of the network is taken as clean paper) ...
PAPER_GROUND_SHARE = 0.30      # ... and makes up at least this share of the network is not paper but a printed ground (a shaded wall and floor), and leaves the network. Real pages: at most 0.20 of
PAPER_GROUND_MIN_NET = 0.12    # the network lies that far below (aged, stained, shaded paper stays within it); Deadpool 124: 0.37 (the paper network was 22% of the page, L 46-92, 'stain depth' 0.52). Only
                               # when the network is at least this much of the page: a small one is a margin, and a margin is all paper


def _dark_ground_split(ls: np.ndarray, net: np.ndarray):
    """(network without the dark ground, share of the network that was dark ground). The share is 0.0 when the rule does not apply."""
    if not net.any() or float(net.mean()) < PAPER_GROUND_MIN_NET:
        return net, 0.0
    L = ls[..., 0]
    ref = float(np.percentile(L[net], 90))
    dark = net & (L < ref - PAPER_GROUND_DROP)
    share = float(dark.sum()) / float(net.sum())
    if share < PAPER_GROUND_SHARE:
        return net, 0.0
    return net & ~dark, share


PAPER_LEAK_MIN = 0.002      # v0.36.75: a dark part of the paper network this big (share of the page) or bigger is looked at ...
PAPER_LEAK_SOFT = 0.25      # ... and is art, not a stain, when fewer than this share of the network pixels just round it are in between (a stain fades into the paper; art has an edge)
PAPER_LEAK_FADE = 10.0      # (in between: darker than clean paper by more than this many L, but not by PAPER_GROUND_DROP)


def _drop_art_leaks(ls: np.ndarray, net: np.ndarray):
    """v0.36.75 ('Lower right image of the face turned white. The character is a golden color.', The Shadow and Doc Savage 2 p.11): the network flowed from the page margin through a faint
    panel border into a big pale face of a muted palette (Lab L 56, nearly neutral), far darker than the paper (L 97). It was 7% of the network, too little for the dark-ground rule, so the
    face was 'levelled' as stained paper and turned white. A stain darkens the paper gradually: right round it there are pixels of every shade between it and the clean paper. Art reached
    through a gap has an edge: round it, the network is clean paper. Each dark part (darker than clean paper by PAPER_GROUND_DROP) of at least PAPER_LEAK_MIN of the page, with fewer than
    PAPER_LEAK_SOFT of the network pixels in a ring round it in between (or no network pixels round it at all), leaves the network. Returns (network, share of the network taken out)."""
    if not net.any():
        return net, 0.0
    L = ls[..., 0]
    h, w = net.shape
    ref = float(np.percentile(L[net], 90))
    dark = (net & (L < ref - PAPER_GROUND_DROP)).astype(np.uint8)
    if int(dark.sum()) < PAPER_LEAK_MIN * h * w:
        return net, 0.0
    fade = net & (L < ref - PAPER_LEAK_FADE) & (L >= ref - PAPER_GROUND_DROP)
    n, lbl, st, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    k = max(3, int(round(0.008 * min(h, w))) | 1)
    out, gone = net.copy(), 0
    for i in range(1, n):
        x, y, bw, bh, ar = st[i]
        if ar < PAPER_LEAK_MIN * h * w:
            continue
        y0, y1, x0, x1 = max(y - k, 0), min(y + bh + k, h), max(x - k, 0), min(x + bw + k, w)
        comp = (lbl[y0:y1, x0:x1] == i).astype(np.uint8)
        ring = (cv2.dilate(comp, np.ones((k, k), np.uint8)) > 0) & (comp == 0) & net[y0:y1, x0:x1]
        nr = int(ring.sum())
        if nr == 0 or float(fade[y0:y1, x0:x1][ring].sum()) / nr < PAPER_LEAK_SOFT:      # (no paper round it at all: it is walled in by the art's own lines)
            out[y0:y1, x0:x1] &= comp == 0
            gone += int(ar)
    return out, (gone / float(net.sum()))


def _drop_dark_ground(ls: np.ndarray, net: np.ndarray):
    """v0.36.47 ('The bottom of the page lost the ground. It must have treated it like a stain.', Deadpool - Suicide Kings 124): a page whose printed background runs round the figures
    to the page edge (a tan wall that darkens to a brown floor) is all 'paper-coloured and connected to the edge', so the whole of it was taken for stained paper and levelled to
    cream. Real paper, stained or aged, is within about 25 L of its own cleanest part; where a big share of the network is much darker than that, the dark part is the picture's ground.
    v0.36.75: a smaller dark part with a sharp edge (art reached through a faint panel border) leaves too (_drop_art_leaks)."""
    net2, share = _dark_ground_split(ls, net)
    if share:
        return net2
    return _drop_art_leaks(ls, net)[0]


def paper_network(rgb: np.ndarray, width: int = 900, ink_y: float = 0.40):
    """paper_network_uncached with a small memory: the original is looked at by several steps (paper colour, colour restore,
    newsstand colour) and the answer for identical pixels is identical, so it is worked out once. Copies are returned."""
    try:
        a = np.ascontiguousarray(rgb)
        key = (a.shape, str(a.dtype), width, ink_y, hashlib.blake2b(a.data, digest_size=16).digest())
    except Exception:
        return paper_network_uncached(rgb, width, ink_y)
    with _PN_LOCK:
        for k, v in _PN_CACHE:
            if k == key:
                return v[0].copy(), v[1].copy(), v[2].copy()
    res = paper_network_uncached(rgb, width, ink_y)
    with _PN_LOCK:
        _PN_CACHE.append((key, (res[0].copy(), res[1].copy(), res[2].copy())))
        del _PN_CACHE[:-6]
    return res


def paper_network_uncached(rgb: np.ndarray, width: int = 900, ink_y: float = 0.40):
    """Find unprinted paper. Returns (small_rgb, network_mask, white_mask) at ~`width` px:
    - network: paper-coloured regions connected to the page edge (margins, gutters). Panel
      borders and linework are used as barriers, so panel interiors are not swept in.
    - white: large near-neutral bright areas (balloons, white walls) - blank paper inside panels."""
    small, ls, net = _paper_network_core(rgb, width, ink_y)
    h, w = net.shape
    net = _drop_dark_ground(ls, net)
    white = cv2.erode(((ls[..., 0] >= 90) & (np.hypot(ls[..., 1], ls[..., 2]) <= 5)).astype(np.uint8),
                      np.ones((3, 3), np.uint8))
    n2, l2, s2, _ = cv2.connectedComponentsWithStats(white, connectivity=4)
    wm = np.zeros((h, w), bool)
    for i in range(1, n2):
        if s2[i][4] >= 0.0003 * h * w:
            wm |= (l2 == i)
    pm = photo_mask(rgb)                                   # v0.36.45: a photograph is not paper (its pale grey backdrop looked like stained paper and was bleached)
    if pm is not None:
        ph = cv2.resize(pm, (w, h), interpolation=cv2.INTER_AREA) > 0.01
        net &= ~ph
        wm &= ~ph
    return small, net, wm


def dark_ground_page(rgb: np.ndarray) -> float:
    """v0.36.47: the share of the paper network that is a printed dark ground (see _drop_dark_ground), 0.0 when the page has none."""
    _small, ls, net = _paper_network_core(rgb, 900, 0.40)
    return _dark_ground_split(ls, net)[1]


def _paper_network_core(rgb: np.ndarray, width: int = 900, ink_y: float = 0.40):
    """The first half of the paper network: (small_rgb, small_lab, network_mask) before the printed dark ground is taken out."""
    H, W = rgb.shape[:2]
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    Y = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    dark = cv2.dilate((Y < ink_y).astype(np.uint8), np.ones((3, 3), np.uint8))
    P = (L >= 45) & (a >= -9) & (a <= 22) & (b >= -9) & (b <= 52) & (dark == 0)
    k = min(1.0, width / float(W))
    h, w = max(8, round(H * k)), max(8, round(W * k))
    Ps = (cv2.resize(P.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) >= 0.8).astype(np.uint8)
    n, lbl, st, _ = cv2.connectedComponentsWithStats(Ps, connectivity=4)
    m = int(0.03 * min(h, w))
    net = np.zeros((h, w), bool)
    for i in range(1, n):
        x, y, bw, bh, ar = st[i]
        if ar >= 0.0006 * h * w and (x <= m or y <= m or x + bw >= w - m or y + bh >= h - m):
            net |= (lbl == i)
    small = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
    ls = cv2.cvtColor(small, cv2.COLOR_RGB2LAB)
    net = _drop_printed_tints(ls, net)
    return small, ls, net


def paper_field_grid(small: np.ndarray, mask: np.ndarray, cell: int = 12, sigma: float = 1.0, islands: bool = False):
    """Smooth per-channel paper colour on a coarse grid, measured on `mask` pixels only and
    interpolated (normalised convolution) where there is no paper. Returns (field[gh,gw,3], weights)."""
    h, w = mask.shape
    gh, gw = max(8, h // cell), max(8, w // cell)
    m = mask.astype(np.float32)
    frac = cv2.resize(m, (gw, gh), interpolation=cv2.INTER_AREA)
    mean = cv2.resize(small * m[..., None], (gw, gh), interpolation=cv2.INTER_AREA) / np.maximum(frac[..., None], 1e-4)
    wts = np.where(frac >= 0.25, frac, 0).astype(np.float32)
    if islands and PAPER_ISLAND_DARK > 0.0 and (wts > 0).any():           # (the paper step only: Newsstand colour's paper map is left as it was)
        # v0.37.3 (Willie Williams 8 and 13: 'the man running in front of the explosion got extremely washed out', 'part of his hat and face missing'):
        # a tan face or a brown hat is close to aged paper in colour, so bits of it passed as paper. Being far darker than the paper round them, each
        # such bit read as a deep stain and the correction there went to its limit (x3.2): the art was bleached in a patch. A paper cell is dropped
        # when it is darker than the page's broad paper level there by PAPER_ISLAND_DARK AND few cells round it are paper (an island in the picture);
        # a stain on a margin or in a balloon has paper all round it and stays.
        ym = mean @ LUMA
        cover = cv2.blur(frac, (5, 5))
        firm = wts * (cover >= PAPER_ISLAND_COVER)                       # the broad level is read from paper with paper round it only
        if float(firm.sum()) > 0.0:
            den_ = cv2.GaussianBlur(firm, (0, 0), 6.0)
            yb = np.where(den_ > 1e-3, cv2.GaussianBlur(ym * firm, (0, 0), 6.0) / np.maximum(den_, 1e-4), float(np.median(ym[firm > 0])))
        else:
            yb = np.full_like(ym, float(np.median(ym[wts > 0])))
        island = ((wts > 0) & (ym < yb * (1.0 - PAPER_ISLAND_DARK)) & (ym >= yb * (1.0 - PAPER_ISLAND_MAX)) & (cover < PAPER_ISLAND_COVER))
        # (the full golden set: text-dense paper reads 11-18 % darker (Calling All Girls 6 p.20 - dropping it moved the whole page and its size) and
        #  dark uniforms 48 % darker (Shadow 1 p.22 - its window light turned cream); the skin and hat of Willie Williams 8 / 13 are 25-33 %)
        if island.any() and island.sum() < 0.5 * (wts > 0).sum():
            wts = np.where(island, 0, wts).astype(np.float32)

    def nconv(sg):
        num = cv2.GaussianBlur(mean * wts[..., None], (0, 0), sg)
        den = cv2.GaussianBlur(wts, (0, 0), sg)
        return num / np.maximum(den[..., None], 1e-4), den

    f1, d1 = nconv(sigma)
    f2, d2 = nconv(6.0)
    F = np.where((d1 > 0.03)[..., None], f1, f2)
    glob = np.median(mean[wts > 0], axis=0)
    F = np.where((d2 > 0.002)[..., None], F, glob)
    return cv2.GaussianBlur(F.astype(np.float32), (0, 0), 0.8), wts


PAPER_ISLAND_DARK = 0.20    # v0.37.3: a 'paper' cell this much darker than the broad paper level there ...
PAPER_ISLAND_MAX = 0.40     # ... but not more than this (darker still is dark ink, where the old map was right) ...
PAPER_ISLAND_COVER = 0.45   # ... with less than this share of paper in the 5 x 5 cells round it is art, not paper (0 = off)
TINT_MIN_DE = 6.0          # a pale printed area (lemon-yellow text panel, cream box, pale sky) differs from the paper beside it by at least this (Lab a*b*)
TINT_MIN_LIGHTER = 4.0     # ...and is lighter than that paper by at least this much (Lab L)
TINT_MIN_CHROMA = 22.0     # ...and is clearly coloured (a near-neutral cream is paper, not print)
TINT_MIN_AREA = 0.10       # ...and covers at least this share of the page: a printed background (text panel, splash page), not a speck of colour in the art
TINT_KEEP_CHROMA = 1.0     # how much of the paper's colour correction is withheld inside a printed area (1 = none is applied)
TINT_KEEP_LUM = 0.5        # ...and of its lightening (the area is brightened as the paper is, so it does not look dull beside it)


def printed_tint_weight(small: np.ndarray, field: np.ndarray, size=None):
    """Where does a large pale PRINTED colour sit (a yellow text panel, a cream caption box)? Returns a 0..1 weight map at `size`
    (h, w), or None when there is none. The paper correction is worked out from the blank paper (margins, gutters) and
    spread over the page, so a printed tint close in colour to aged paper would be whitened with it, in patches wherever the print
    is a little weaker - and that colour was never a stain. Such an area is told from paper by its colour (it differs from the paper
    field beside it) and it is lighter than that paper (see below); it must also be big. Pixels of dark
    ink are left out of the colour measurement, and the weaker patches of the print are bridged so the whole area is treated alike."""
    h, w = small.shape[:2]
    ls = cv2.cvtColor(np.clip(small, 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)
    fs = cv2.cvtColor(np.clip(cv2.resize(field, (w, h), interpolation=cv2.INTER_CUBIC), 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)
    lit = (ls[..., 0] >= 45).astype(np.float32)
    den = cv2.GaussianBlur(lit, (0, 0), 3.0)
    col = cv2.GaussianBlur(ls * lit[..., None], (0, 0), 3.0) / np.maximum(den[..., None], 1e-3)
    de = np.linalg.norm(col[..., 1:3] - fs[..., 1:3], axis=-1)
    dL = col[..., 0] - fs[..., 0]
    chroma = np.hypot(col[..., 1], col[..., 2])
    # ink cannot be lighter than the paper it is printed on: a coloured area LIGHTER than the paper field is on paper that is cleaner
    # than the margins, so the margins' correction would overshoot there. (Ink that is as dark or darker than the paper, like grey
    # art on aged paper, is exactly what the correction is for: it is not touched.)
    cand = ((de >= TINT_MIN_DE) & (dL >= TINT_MIN_LIGHTER) & (chroma >= TINT_MIN_CHROMA) & (den >= 0.25)).astype(np.uint8)
    if not cand.any():
        return None
    k = max(3, int(0.016 * min(h, w)) | 1)
    cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, lbl, st, _ = cv2.connectedComponentsWithStats(cand, connectivity=4)
    keep = np.zeros(n, bool)
    for i in range(1, n):
        if st[i][4] >= TINT_MIN_AREA * h * w:
            keep[i] = True
    if not keep.any():
        return None
    reg = keep[lbl].astype(np.uint8)
    cnt, lb2, _s, _c = cv2.connectedComponentsWithStats(1 - reg, connectivity=4)      # holes (text, small gaps inside the area) are part of it
    holes = np.zeros(cnt, bool)
    for i in range(1, cnt):
        if _s[i][4] <= 0.004 * h * w:
            holes[i] = True
    reg = (reg > 0) | holes[lb2]
    wgt = cv2.GaussianBlur(reg.astype(np.float32), (0, 0), 1.5)
    if size is not None and (size[0], size[1]) != (h, w):
        wgt = cv2.resize(wgt, (size[1], size[0]), interpolation=cv2.INTER_AREA)
    return wgt


FULLBLEED_SECOND_MAX = 0.60   # v0.36.45: a page is full-bleed art when FEWER THAN TWO of its sides have paper along at least this share of their edge band. A page with margins has paper along
                              # two or more sides (0.88-1.0 for the second best on every real page measured); pale art touching the edge (a sky glow, pale rock) fills one side at most
                              # (the splash page that prompted this: 0.66, then 0.43)


def full_bleed_page(rgb: np.ndarray):
    """v0.36.45 ('Cleaned looks the same as the original yet this page is faded', BSG WoE 3 p.15): is this a full-bleed picture, with no paper margin along its sides?
    Then the 'paper' the paper network finds is pale ART (the sky glow, pale rock, a silver ship) that happens to touch the page edge, and levelling it as stained paper bleaches the page.
    Returns (True / False, [left, right, top, bottom] share of each side's edge band that is paper). Covers have their own rules and are not asked."""
    small, net, wm = paper_network(rgb)
    h, w = net.shape
    b = max(3, int(0.03 * min(h, w)))
    reach = [float(net[:, :b].mean()), float(net[:, -b:].mean()), float(net[:b].mean()), float(net[-b:].mean())]
    return bool(sorted(reach)[-2] < FULLBLEED_SECOND_MAX), [round(r, 3) for r in reach]


PRINTED_GROUND_L_MAX, PRINTED_GROUND_B_MAX = 75.0, -4.0     # a 'paper' darker than Lab L 75 AND bluer than b* -4 is a printed ground (real paper is warm or neutral, and light)


def printed_ground_page(rgb: np.ndarray):
    """v0.36.45 ('No changes?', BSG Alternate Joe's letters page 2: a column of text over a printed violet starfield): the paper network takes a page-wide printed background for paper
    (it reaches every edge), the paper step 'levels' it to white and the picture is gone; the safety check throws that away and returns the ORIGINAL. Paper is warm or neutral and light;
    a dim ground (median Lab L under 75) that is distinctly blue / violet (b* under -4) is print. Returns (True / False, {'L': .., 'b': ..})."""
    small, net, wm = paper_network(rgb)
    sel = net if float(net.mean()) >= 0.02 else (net | wm)
    if float(sel.mean()) < 0.02:
        return False, None
    lab = cv2.cvtColor(np.ascontiguousarray(small, np.float32), cv2.COLOR_RGB2LAB)
    Lm, bm = float(np.median(lab[..., 0][sel])), float(np.median(lab[..., 2][sel]))
    return bool(Lm < PRINTED_GROUND_L_MAX and bm <= PRINTED_GROUND_B_MAX), {"L": round(Lm, 1), "b": round(bm, 1)}


ART_GAIN_BAND = 0.15       # v0.36.66: inside the PICTURE the paper correction may differ from the page's typical correction by about this much (log gain, 15 %) and no more ...
ART_GAIN_TRIGGER = 0.38    # ... but only on a page where it differs by more than this over the picture (the largest channel's excess, 95th percentile: Willie Williams 33 0.40; every other real page
                           # in the tests 0.45 or less, and the one above 0.38 is a full-bleed page, which is left alone; most pages are below 0.25)


def limit_art_gain(gain: np.ndarray, sel: np.ndarray, allow: bool = True):
    """v0.36.66 (Willie Williams 33: 'an odd colour wash down the middle of the left panels'): the correction is measured on the blank paper and spread over the page. A margin that is far more
    toned than the rest of the paper (a spine, a stained edge) makes a smooth lobe of extra correction that reaches into the first panels: their blues, greys and tans are pushed far
    further than the same inks on the other side of the page, so the page looks washed in patches. On the paper the full correction stays; where there is no paper (inside the picture) it
    may differ from the page's median by no more than ART_GAIN_BAND (soft limit), on a page where that difference is extreme (ART_GAIN_TRIGGER). Returns (gain, share of the picture area that
    was limited, 0 when nothing was)."""
    try:
        if not allow or not sel.any():
            return gain, 0.0
        paper = cv2.GaussianBlur(sel.astype(np.float32), (0, 0), 1.0)
        art = np.clip(1.0 - paper, 0.0, 1.0)[..., None]
        lg = np.log(np.maximum(gain, 1.0))
        med = np.median(lg[sel], axis=0)
        ex = lg - med
        in_art = art[..., 0] > 0.5
        if not in_art.any() or float(np.percentile(ex.max(axis=-1)[in_art], 95)) <= ART_GAIN_TRIGGER:
            return gain, 0.0
        capped = med + ART_GAIN_BAND * np.tanh(ex / ART_GAIN_BAND)
        share = float(((np.abs(ex).max(axis=-1) > ART_GAIN_BAND * 1.5) & in_art).sum()) / float(in_art.sum())
        lg2 = lg * (1.0 - art) + capped * art
        return np.exp(lg2).astype(np.float32), round(share, 3)
    except Exception:
        return gain, 0.0


PAPER_CREAM_EARLY = False     # v0.36.82: tried and set aside: taking aged paper to cream IN the paper step multiplied every printed colour by the cream (blue suits went
                              # teal, greens drab: 'still washed out'). The cream is laid on at the end instead (apply_paper_tone, by lightness: paper and pale tints)


def paper_target(opts: Options, paper_rgb) -> np.ndarray:
    """v0.36.82 'Part of the issue may be that the golden age books are being overly whitened. The result should be paper colored... just de-aged.' The colour the
    paper step takes the paper to (RGB 0..1, per channel). White paper (a modern or digital page) goes to white (white_target) as before; AGED paper (chroma
    PAPER_AGED_C and up: yellowed newsprint) goes to fresh newsprint, PAPER_CREAM, in the share opts.paper_tone (1 = full cream). Bleached to white first and toned
    cream only at the end (apply_paper_tone, paper pixels only), the pale printed colour on it (skin, khaki, a pale wall) went toward white with the paper and came
    out in blotches."""
    w = np.full(3, opts.white_target / 255.0, np.float32)
    try:
        pr = np.clip(np.asarray(paper_rgb, np.float32).reshape(3), 0, 1)
        lab = cv2.cvtColor(pr.reshape(1, 1, 3), cv2.COLOR_RGB2LAB)[0, 0]
        aged = float(np.hypot(lab[1], lab[2])) >= PAPER_AGED_C
    except Exception:
        aged = False
    t = float(np.clip(opts.paper_tone, 0.0, 1.0)) if (aged and PAPER_CREAM_EARLY) else 0.0
    if t <= 0.0 or opts.cover:
        return w
    return (w * (1.0 - t) + np.asarray(PAPER_CREAM, np.float32) * t * (opts.white_target / 250.0)).astype(np.float32)


PAPER_DARK_KEEP = 0.0         # v0.36.82: black ink keeps its lightness through the paper step (only its colour cast is taken out) ...
PAPER_DARK_Y = (0.32, 0.55)   # ... fully at scan luma 0.32 and darker (sRGB values: black ink on these scans reads 0.33 - 0.42), not at all from 0.55 up (paper ~0.75 and light colour get the full gain as before)


def correct_paper_field(rgb: np.ndarray, opts: Options, notes: list, profile=None):
    """Level out stains / toning and neutralise the paper tint using the local paper colour.
    Returns (rgb, stats) or None when this page has no usable blank paper."""
    small, net, wm = paper_network(rgb)
    mask = net | wm
    if net.mean() < 0.02 or mask.mean() < 0.03:
        return None
    # printed pale colour (flesh, sky) can look like paper to the network: keep only pixels whose tint is
    # close to the page's typical paper tint, so the paper estimate follows the paper and not the picture
    sab = cv2.cvtColor(small.astype(np.float32), cv2.COLOR_RGB2LAB)[..., 1:3]
    med = np.median(sab[net], axis=0) if net.any() else np.median(sab[mask], axis=0)
    mask = mask & (np.linalg.norm(sab - med, axis=-1) < 5.0)
    if mask.mean() < 0.03:
        return None
    try:                                                                     # v0.37.3: the island rule is for AGED paper (a tan face looks like
        _pl = cv2.cvtColor(np.median(small[mask], axis=0).reshape(1, 1, 3).astype(np.float32), cv2.COLOR_RGB2LAB)[0, 0]   # yellowed paper there; on white
        _aged_paper = float(np.hypot(_pl[1], _pl[2])) >= PAPER_AGED_C   # paper a grey picture is not paper either way: Shadow 1 p.18's newspaper went cream)
    except Exception:
        _aged_paper = False
    F, wts = paper_field_grid(small, mask, islands=_aged_paper and not opts.cover)   # (inside pages only - a cover's pale art moved, Valhalla 3)
    sel = wts > 0
    if sel.mean() < 0.10:
        return None
    Yf = F @ LUMA
    ref = np.median(F[sel & (Yf >= np.percentile(Yf[sel], 65))], axis=0)     # this page's clean paper
    stats = {"paper_ref": hexcol(ref)}
    if opts.consistency and profile and profile.get("ref") is not None:
        pr = np.array(profile["ref"], np.float32)
        if color_de(ref, pr) <= PROFILE_DE:
            F = F * (pr / np.maximum(ref, 1e-3))                             # same clean-paper reference as the batch
            stats["matched"] = True
        else:
            notes.append("paper differs from the rest of the batch: corrected on its own")
    T = paper_target(opts, ref)                                              # v0.36.82: aged paper goes to cream newsprint, not white
    gain = np.clip(T / np.maximum(F, 0.25), 1.0, opts.max_gain)
    if opts.color_strength != 1.0:
        gain = gain ** float(opts.color_strength)
    stats["ref"] = [float(x) for x in ref]
    lg = np.log(np.maximum(gain, 1.0))
    mag = np.linalg.norm(lg, axis=-1)
    top = sel & (mag >= np.percentile(mag[sel], 70))
    v = lg[top].mean(axis=0)
    stats["stain_dir"] = (v / np.linalg.norm(v)).tolist() if np.linalg.norm(v) > 0.03 else None
    if stats["stain_dir"] is not None:
        proj = lg @ np.asarray(stats["stain_dir"], np.float32)
        stats["depth_map"] = np.maximum(proj - np.percentile(proj[sel], 10), 0.0).astype(np.float32)
    before = np.median(small[mask], axis=0)
    if float(gain.max()) < 1.02:
        notes.append("paper already clean")
        stats.update(paper_before=hexcol(before), paper_after=hexcol(before), lum_gain=1.0)
        return rgb, stats
    pw = printed_tint_weight(small, F, size=gain.shape[:2])
    if pw is not None:                                                       # (the stain statistics above are of the paper as measured)
        lg0 = np.log(np.maximum(gain, 1.0))
        lum = (lg0 @ LUMA)[..., None]
        keep = pw[..., None]
        lg1 = lum * (1.0 - keep * TINT_KEEP_LUM) + (lg0 - lum) * (1.0 - keep * TINT_KEEP_CHROMA)
        gain = np.exp(lg1).astype(np.float32)
        stats["printed_tint"] = round(float((pw > 0.5).mean()), 3)
        stats["tint_w"] = pw
    try:
        _reach = [float(net[:, :max(3, int(0.03 * net.shape[1]))].mean()), float(net[:, -max(3, int(0.03 * net.shape[1])):].mean()),
                  float(net[:max(3, int(0.03 * net.shape[0]))].mean()), float(net[-max(3, int(0.03 * net.shape[0])):].mean())]
        _margins = sorted(_reach)[-2] >= FULLBLEED_SECOND_MAX                  # a page with paper along at least two sides (not a full-bleed picture)
    except Exception:
        _margins = False
    gain, art_cap = limit_art_gain(gain, sel, _margins)
    if art_cap:
        stats["art_gain_capped"] = art_cap
    H, W = rgb.shape[:2]
    G = cv2.resize(gain, (W, H), interpolation=cv2.INTER_CUBIC)
    if PAPER_DARK_KEEP > 0.0:
        # v0.36.82 'washed out or non-black in key areas': the gain that turns yellowed paper white lifted BLACK INK by the same 50%: Willie Williams 27's night sky went
        # from L 39 to 59 here and never got back to black. Ink is not dimmed by the paper's yellowing, so a dark pixel keeps the gain's colour balance (the cast goes)
        # but not its brightening; it fades in from PAPER_DARK_Y[1] down to PAPER_DARK_Y[0] (luma of the scan).
        gl = np.maximum(G @ LUMA, 1e-3)[..., None]
        Yo = (np.ascontiguousarray(rgb, np.float32) @ LUMA)[..., None]
        dk = np.clip((PAPER_DARK_Y[1] - Yo) / (PAPER_DARK_Y[1] - PAPER_DARK_Y[0]), 0.0, 1.0) * PAPER_DARK_KEEP
        G = G * (1.0 - dk) + (G / gl) * dk
    out = np.clip(rgb * G, 0, 1)
    gs = cv2.resize(gain, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_CUBIC)
    after = np.median(np.clip(small * gs, 0, 1)[mask], axis=0)
    depth = 1.0 - float(np.percentile(Yf[sel], 8)) / max(float(np.percentile(Yf[sel], 92)), 1e-3)
    if depth >= 0.12:
        notes.append("stain/toning levelled (darkest paper was %d%% darker than the cleanest)" % round(depth * 100))
    stats.update(paper_before=hexcol(before), paper_after=hexcol(after), stain=round(depth, 3),
                 lum_gain=float(np.median(gain[sel], axis=0) @ LUMA))
    return out, stats


INK_MAX_GAIN = 1.9
INK_MIN_DB = 3.0          # a stained shade is also yellower (b*) than the clean one; merely darker shades are art


# --------------------------------------------------------------------------- #
# Same-page ink matching: undo stains that sit on printed colour
# --------------------------------------------------------------------------- #


def _gain_ok(g, cs, ct, d, relax=0.0):
    """Is `g` (= clean/stained, per channel) a believable stain? It must lie along the stain colour of this
    page (a tint that removes blue most) - a change of hue is art, never a stain."""
    v = np.log(np.maximum(g, 1e-3))
    proj = float(v @ d)
    resid = float(np.linalg.norm(v - proj * d))
    tol = 0.04 + 0.12 * proj + relax * (0.06 + 0.45 * proj)      # relax > 0 also accepts grey-brown grime / darkening
    return bool(proj >= 0.05 + 0.07 * relax and resid <= tol and float(g.max()) <= INK_MAX_GAIN * 1.15
                and ct[0] >= cs[0] - 1.0 and cs[2] - ct[2] >= INK_MIN_DB)


def _ink_layer(rgb: np.ndarray, width: int = 900):
    """Printed colour with the black linework masked out, so dense strokes (waves, hatching) do not hide the
    colour underneath. Returns (small_rgb, colour_layer, lab, flat, paperlike) at ~`width` px."""
    H, W = rgb.shape[:2]
    k = min(1.0, width / float(W))
    h, w = max(16, round(H * k)), max(16, round(W * k))
    Y = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    line = cv2.dilate((Y < 0.42).astype(np.uint8), np.ones((3, 3), np.uint8))
    nm = (1 - line).astype(np.float32)
    cov = cv2.resize(nm, (w, h), interpolation=cv2.INTER_AREA)
    small = cv2.resize(rgb * nm[..., None], (w, h), interpolation=cv2.INTER_AREA)
    num = cv2.GaussianBlur(small, (0, 0), 2.5)
    den = cv2.GaussianBlur(cov, (0, 0), 2.5)
    layer = num / np.maximum(den[..., None], 1e-3)
    lab = cv2.cvtColor(np.clip(layer, 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    gx, gy = cv2.Sobel(lab, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(lab, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt((gx ** 2 + gy ** 2).sum(-1)) / 8.0
    paperlike = (L >= 88) & (np.hypot(a, b) <= 8)
    flat = (grad <= 1.0) & (den >= 0.25) & (L >= 30) & ~paperlike
    return layer, lab, flat, paperlike


def paper_reaches_edges(info, ring_frac: float = 0.06) -> float:
    """How much of the page's outer ring is blank paper? A scan of a real page has margins / gutters running to the edge (0.3 - 0.9 on the
    sample pages). A full-bleed cover's pale pixels are printed (a cream caption box, a white collar) or bare chips: they sit inside the
    art (0.03 on the My Secret Marriage cover, where a 'paper' measured from them whitened the whole page with channel gains of
    R 1.05 / G 1.14 / B 1.32 and turned its yellow ground and skin green)."""
    m = info["mask"]
    h, w = m.shape
    b = max(4, int(ring_frac * min(h, w)))
    ring = np.zeros_like(m, bool)
    ring[:b], ring[-b:], ring[:, :b], ring[:, -b:] = True, True, True, True
    return float((m & ring).sum()) / float(ring.sum())


PB_MIN_CHROMA, PB_MIN_GAP, PB_FLAT, PB_WHITE_SHARE = 28.0, 18.0, 7.0, 0.02


def printed_border(rgb: np.ndarray):
    """v0.36.35: is the coloured margin of a cover PRINTED colour (a yellow border the artist drew) rather than aged paper? Aged paper tints the whole
    sheet: the unprinted white inside the picture (a shirt, a balloon, a white wall) is as yellow as the margin. A printed border is yellow where the
    inside whites are not (Do-It Family 'Uses Up Space': margin chroma 43, inside whites chroma 7). It must also be one flat colour (paper toning
    darkens towards the edge) and run round at least three sides. Returns {"margin": chroma, "white": chroma, "gap": ..} or None.
    Used only for a page the person marked as a cover: the margin is then not whitened and not trimmed as blank paper."""
    if rgb.ndim != 3 or min(rgb.shape[:2]) < 200:
        return None
    H, W = rgb.shape[:2]
    s = min(1.0, 800.0 / max(H, W))
    sm = cv2.resize(np.ascontiguousarray(rgb, np.float32), (max(8, int(W * s)), max(8, int(H * s))), interpolation=cv2.INTER_AREA) if s < 1.0 else np.ascontiguousarray(rgb, np.float32)
    h, w = sm.shape[:2]
    lab = cv2.cvtColor(sm, cv2.COLOR_RGB2LAB)
    C = np.hypot(lab[..., 1], lab[..., 2])
    m = min(h, w)
    r1, r2a, r2b = max(2, int(0.015 * m)), max(3, int(0.025 * m)), max(5, int(0.035 * m))
    sides_out = {"top": lab[:r1], "bottom": lab[-r1:], "left": lab[:, :r1], "right": lab[:, -r1:]}
    sides_in = {"top": lab[r2a:r2b], "bottom": lab[-r2b:-r2a], "left": lab[:, r2a:r2b], "right": lab[:, -r2b:-r2a]}
    good, ch = 0, []
    for k in sides_out:
        a = sides_out[k].reshape(-1, 3); b = sides_in[k].reshape(-1, 3)
        ca, cb = np.hypot(*np.median(a[:, 1:], axis=0)), np.hypot(*np.median(b[:, 1:], axis=0))
        if ca >= PB_MIN_CHROMA and abs(ca - cb) <= PB_FLAT and float(np.median(a[:, 0])) >= 60.0:
            good += 1
            ch.append(ca)
    if good < 3:
        return None
    y0, y1, x0, x1 = int(0.12 * h), int(0.88 * h), int(0.12 * w), int(0.88 * w)
    inner = np.zeros((h, w), bool); inner[y0:y1, x0:x1] = True
    wh = inner & (lab[..., 0] > 84.0) & (C < 18.0)
    if float(wh.mean()) < PB_WHITE_SHARE:
        return None                                   # no unprinted white to compare with: cannot tell, so the margin is treated as before
    cw = float(np.median(C[wh]))
    cm = float(np.median(ch))
    if cm - cw < PB_MIN_GAP:
        return None
    return {"margin": round(cm, 1), "white": round(cw, 1), "gap": round(cm - cw, 1)}


PL_MIN_CHROMA, PL_MIN_GAP, PL_WHITE_SHARE, PL_DARKER = 28.0, 18.0, 0.02, 6.0


def printed_light(rgb: np.ndarray):
    """v0.37.80 (Girls' Love Stories 99, 'My Buried Heart': its pale yellow sky was bleached white and the whole cover turned pink and blue). On a cover without a margin the largest light area can
    be printed: a yellow sky, a yellow title band. Aged paper tints the whole sheet, so nothing on it is as light as the paper and much less yellow; beside a printed yellow the white of a box, a
    balloon or the publisher's badge is. Same limits as printed_border, which looks at the margin. Returns {"light": chroma, "white": chroma, "share": share of that white} or None. Covers only."""
    small, net, wm = paper_network(rgb)
    sel = net if float(net.mean()) >= 0.02 else (net | wm)
    if float(sel.mean()) < 0.02:
        return None
    lab = cv2.cvtColor(np.ascontiguousarray(small, np.float32), cv2.COLOR_RGB2LAB)
    L, a, b = (float(v) for v in np.median(lab[sel], axis=0))
    c = float(np.hypot(a, b))
    if c < PL_MIN_CHROMA or b < abs(a):                   # (a printed yellow; a pale pink or blue ground has its own rules)
        return None
    C = np.hypot(lab[..., 1], lab[..., 2])
    white = (lab[..., 0] >= L - PL_DARKER) & (C <= c - PL_MIN_GAP)
    white = cv2.erode(white.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)          # (not the pale rims of lines and letters)
    share = float(white.mean())
    return {"light": round(c, 1), "white": round(float(np.median(C[white])), 1), "share": round(share, 3)} if share >= PL_WHITE_SHARE else None


def correct_paper(rgb: np.ndarray, info, opts: Options, notes: list):
    """Neutralise tint and even out tone. Returns (rgb, stats) ; stats may be {}."""
    fit = fit_paper_field(info)
    if fit is None:
        notes.append("paper fit failed; colour untouched")
        return rgb, {}
    field, mask = fit
    small = info["small"]
    T = paper_target(opts, np.median(small[mask], axis=0))                  # v0.36.82: aged paper goes to cream newsprint, not white
    gain = np.clip(T / field, 1.0, opts.max_gain)        # only ever brighten
    if opts.color_strength != 1.0:
        gain = gain ** float(opts.color_strength)
    if float(gain[mask].max(initial=1.0)) < 1.02 and float(gain.max()) < 1.04:
        notes.append("paper already clean")
        return rgb, {"paper_before": hexcol(np.median(small[mask], axis=0)),
                     "paper_after": hexcol(np.median(small[mask], axis=0)), "lum_gain": 1.0}
    H, W = rgb.shape[:2]
    gain_full = cv2.resize(gain, (W, H), interpolation=cv2.INTER_CUBIC) if gain.shape[:2] != (H, W) else gain
    out = np.clip(rgb * gain_full, 0, 1)
    before = np.median(small[mask], axis=0)
    after = np.median(np.clip(small * gain, 0, 1)[mask], axis=0)
    lum_gain = float(np.median(gain[mask], axis=0) @ LUMA)
    return out, {"paper_before": hexcol(before), "paper_after": hexcol(after), "lum_gain": lum_gain}


def _luma_small(rgb: np.ndarray, n: int = 900) -> np.ndarray:
    y = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    k = min(1.0, n / float(max(y.shape)))
    return cv2.resize(y, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else y


LIGHT_PAPER_AB = 5.0       # v0.36.78: the brightening for uneven light is not given to a pixel further than this (Lab a / b) from the page's paper ...
LIGHT_SKIN_RAMP = 2.0      # ... (fading in over this many more units) ...
LIGHT_SKIN_SIGMA = 12.0    # ... judged on the colour round the pixel at this scale (px at 2048 px; dark lines left out) ...
LIGHT_SKIN_L = 84.0        # ... that colour pale (L this or more) ...
LIGHT_SKIN_MAXC = 22.0     # ... and only lightly off the paper (less than this; printed pink or red is stronger) ...
LIGHT_SKIN_STRONG = 35.0   # ... and no colour this strong (Lab chroma) nearby (red ink beside a pale fringe)
LIGHT_SKIN_HUE = (330.0, 55.0)    # ... toward skin: the hue of that offset (degrees) from 330 round to 55 (pink, red, orange-pink; a pale face sits at about 35-45). Other offsets (shadow, stain) count


def flatten_uneven_light(rgb: np.ndarray, strength: float, light: list) -> np.ndarray:
    """Even out slow brightness changes across the page (a shadow along the spine, an
    unevenly lit scan). Measured only on bare paper (margins, gutters, balloons) and applied
    as a smooth brightening of luminance, so drawn lines and colours are not altered locally."""
    info = analyze_paper(rgb)                    # strict paper detection: never mistake pale artwork for shadowed paper
    if info is None:
        return rgb
    Y = info["small"] @ LUMA
    mask = info["mask"]
    h, w = Y.shape
    gh, gw = 18, 24
    vals = np.full((gh, gw), np.nan, np.float32)
    for i in range(gh):
        for j in range(gw):
            sl = (slice(i * h // gh, (i + 1) * h // gh), slice(j * w // gw, (j + 1) * w // gw))
            m = mask[sl]
            if int(m.sum()) >= 40 and float(m.mean()) >= 0.40:   # a cell must be mostly bare paper, so small
                vals[i, j] = np.median(Y[sl][m])                  # paper-coloured objects in the art don't count
    ok = np.isfinite(vals)
    if int(ok.sum()) < max(10, int(0.2 * gh * gw)):
        return rgb
    ref = float(np.percentile(vals[ok], 75))
    ratio = np.ones((gh, gw), np.float32)
    ratio[ok] = np.clip(ref / np.maximum(vals[ok], 0.2), 1.0, 1.4)       # only ever brighten
    if float(ratio[ok].max()) < 1.04:
        return rgb
    wts = ok.astype(np.float32)
    num = cv2.GaussianBlur(ratio * wts, (0, 0), 1.2)
    den = cv2.GaussianBlur(wts, (0, 0), 1.2)
    g = np.where(den > 0.05, num / np.maximum(den, 1e-3), 1.0).astype(np.float32)
    g = np.maximum(g, 1.0) ** float(min(strength, 1.5))
    H, W = rgb.shape[:2]
    G = cv2.resize(g, (W, H), interpolation=cv2.INTER_CUBIC)
    # v0.36.78 ('The faces lost their skin tone hues', Golden Age pages 47 and 50): analyze_paper takes anything within 12 colour units of the paper for paper. After the paper step a big
    # pale face on yellowed newsprint (a light pink, 7 units from white) read as paper in shadow (L 92.6 against 98) and was brightened to white: the skin went. The light is still
    # measured exactly as before (leaving the face out of the measurement changed the whole light map, and the golden pages with it), but a pixel further than LIGHT_PAPER_AB from the
    # paper's colour toward skin (the offset's hue within LIGHT_SKIN_HUE: pink, red, orange-pink) does not take the brightening; it fades in over LIGHT_SKIN_RAMP.
    # A face is judged as an AREA (its colour round each pixel, dark lines left out, at LIGHT_SKIN_SIGMA): pale (L of LIGHT_SKIN_L or more) and only lightly coloured; and not beside strong
    # colour (the golden pages found the pink fringe of red title letters on an 1890 cover taken for skin: kept darker, it became pink blotches).
    lab = cv2.cvtColor(np.ascontiguousarray(rgb, np.float32), cv2.COLOR_RGB2LAB)
    sg = LIGHT_SKIN_SIGMA * max(H, W) / 2048.0
    lit = (lab[..., 0] >= 60.0).astype(np.float32)
    den = np.maximum(cv2.GaussianBlur(lit, (0, 0), sg), 1e-3)
    al = [cv2.GaussianBlur(lab[..., k] * lit, (0, 0), sg) / den for k in range(3)]
    da, db = al[1] - info["a0"], al[2] - info["b0"]
    off = np.hypot(da, db)
    hue = np.degrees(np.arctan2(db, da)) % 360.0
    strong = cv2.dilate(((np.hypot(lab[..., 1], lab[..., 2]) >= LIGHT_SKIN_STRONG) & (lab[..., 0] < 85.0)).astype(np.uint8), np.ones((2 * int(sg) + 1, 2 * int(sg) + 1), np.uint8)) > 0
    skin = (((hue >= LIGHT_SKIN_HUE[0]) | (hue <= LIGHT_SKIN_HUE[1])) * np.clip((off - LIGHT_PAPER_AB) / LIGHT_SKIN_RAMP, 0, 1)
            * np.clip((al[0] - LIGHT_SKIN_L) / 4.0, 0, 1) * np.clip((LIGHT_SKIN_MAXC - off) / 4.0, 0, 1) * (lit > 0) * ~strong)
    G = 1.0 + (G - 1.0) * (1.0 - skin.astype(np.float32))
    light.append("uneven light evened out (up to +%d%%)" % round((float(g.max()) - 1) * 100))
    return np.clip(rgb * G[..., None], 0, 1)


def auto_levels(rgb: np.ndarray, strength: float, whites_done: bool, light: list,
                profile=None, rep=None, dark_is_print: bool = False) -> np.ndarray:
    """Black point (faded blacks) and, when the paper-white step did not run, white point. `dark_is_print`: the page's
    dark outlines are coloured print (a blue cover), so its darkest tones are not faded black ink and no black point is
    taken (it would only darken every brown and blue on the page; v0.36.30)."""
    Y = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)[::2, ::2]      # real pixels, not an averaged thumbnail:
    lo, hi = float(np.percentile(Y, 0.1)), float(np.percentile(Y, 99.7))   # thin ink lines must count
    k = min(strength, 1.5)
    bp, wp = 0.0, 1.0
    if rep is not None:
        rep["own_black_lo"] = round(lo, 4)                  # how dark this page's own darkest 0.1% is (before any black point)
    if dark_is_print and 0.02 < lo <= 0.25:
        light.append("no black point (the dark tones are coloured print)")
    elif 0.02 < lo <= 0.25:                                 # faded blacks -> black, never crush
        own = min(lo, 0.18)
        if rep is not None:
            rep["bp"] = round(own, 4)
        bp = own
        if profile and profile.get("bp") is not None and abs(own - profile["bp"]) <= PROFILE_BP_TOL:
            bp = profile["bp"]                              # same black point as the rest of the batch
            light.append("matched to batch")
        bp *= k
    if not whites_done and 0.55 < hi < 0.94:                # dull page with no paper to measure
        wp = 1.0 - (1.0 - hi / 0.97) * k
        # A full-bleed cover with a yellow or red ground has no white to find: its brightest tone IS the ground. Stretching
        # until that ground reaches white clips its red channel and turns an orange-gold yellow into lemon (v0.36.33), so
        # the stretch stops where the ground's brightest colour channel would reach white.
        hm = float(np.percentile(rgb[::2, ::2].max(axis=-1), WHITE_STRETCH_CLIP_PCT))
        if hm > wp:
            wp = min(hm, 1.0)
        if wp > 0.985:
            wp = 1.0                                        # too small a stretch to matter
    if bp > 0 or wp < 1.0:
        rgb = np.clip((rgb - bp) / (wp - bp), 0, 1)
        if bp > 0:
            light.append("black point %d" % round(bp * 255))
        if wp < 1.0:
            light.append("white point %d" % round(wp * 255))
    return rgb


def auto_midtones(rgb: np.ndarray, strength: float, light: list) -> np.ndarray:
    """Lift or lower the midtones ONLY when the page is clearly too dark or too bright.
    Anything in the normal range (0.45-0.82 median luminance of the coloured areas) is untouched,
    so deliberately dark or bright artwork keeps its look."""
    Y = _luma_small(rgb)
    sel = (Y > 0.12) & (Y < 0.93)                           # ignore pure ink and paper white
    if sel.mean() < 0.10:
        return rgb
    m = float(np.median(Y[sel]))
    lo_b, hi_b = 0.45, 0.82
    if lo_b <= m <= hi_b or m <= 0.02:
        return rgb
    target = lo_b if m < lo_b else hi_b
    gamma = float(np.clip(math.log(target) / math.log(m), 0.8, 1.25)) ** min(strength, 1.5)
    if abs(gamma - 1.0) < 0.02:
        return rgb
    light.append("midtones %s (gamma %.2f)" % ("lifted" if gamma < 1 else "lowered", gamma))
    return np.power(rgb, gamma)


def tone(rgb: np.ndarray, opts: Options, notes: list, whites_done: bool = True, light=None,
         profile=None, rep=None, dark_is_print: bool = False) -> np.ndarray:
    light = [] if light is None else light
    if opts.levels and opts.light_strength > 0:
        _clean = bool(rep is not None and opts.light_strength <= 1.0 and page_already_clean(rep, whites_only=True))     # white paper, nothing found to put right (v0.36.36)
        if rep is not None and _clean:
            rep["clean_light"] = True
        if not _clean:
            rgb = flatten_uneven_light(rgb, opts.light_strength, light)
        rgb = auto_levels(rgb, opts.light_strength, whites_done, light, profile, rep, dark_is_print)
        if not _clean:
            rgb = auto_midtones(rgb, opts.light_strength, light)
    if abs(opts.saturation - 1.0) > 1e-3:
        Y = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)[..., None]
        rgb = np.clip(Y + (rgb - Y) * opts.saturation, 0, 1)
    return rgb


PAPER_AGED_C = 22.0     # ... aged paper: its colour's chroma is at least this (the Golden Age samples: 27-28). On whiter paper (digital pages, covers) coloured art often joins the paper network and nothing was changed


PAPER_CREAM = (0xF2 / 255.0, 0xEB / 255.0, 0xD9 / 255.0)   # fresh uncoated newsprint, #F2EBD9 (the press-accurate paper target for Golden / Silver / Bronze Age scans)


CLEAN_PAPER_MIN = 0.965       # the paper, as measured, is at least this white in every channel both before and after the paper step (nothing to correct)
CLEAN_BLACK_CORE_MAX = 0.10   # ... the black ink read from the lettering is already this dark or darker (0..1)
CLEAN_OWN_BLACK_MAX = 0.010   # ... and the page's own darkest tones are already black


def page_already_clean(rep: dict, black_core=None, whites_only: bool = False) -> bool:
    """v0.36.36: 'The last image was fine and did not need cleaning. I want to make sure the system isn't making enhancements to images that do not need it.'
    A page that is already clean - white paper that needed no correction, no stain, no faded colour to bring back, no grain heavy enough to need noise
    reduction, and black ink that is already black - is left as scanned: no light or colour steps are applied to it (a digitally published page was
    being re-coloured, its dark greens turned black and its blues saturated). Pages with tinted paper, covers with no paper to measure and anything
    with something found to put right are never clean, so their cleaning is unchanged. `whites_only` (used before the later evidence exists)
    judges only the paper and the stains. `rep` is the cleaning report so far."""
    try:
        pb, pa = _hex_to_rgb01(rep.get("paper_before")), _hex_to_rgb01(rep.get("paper_after"))
        if pb is None or pa is None or min(pb) < CLEAN_PAPER_MIN or min(pa) < CLEAN_PAPER_MIN:
            return False
        if (rep.get("stain") or 0) > 0.001 or (rep.get("edge_paper") or 0) > 0.005 or rep.get("printed_border"):
            return False
        if whites_only:
            return True
        if (rep.get("colour_restored") or 0) > 0.001 or rep.get("denoise_h"):
            return False
        if black_core is not None and max(black_core) > CLEAN_BLACK_CORE_MAX:
            return False
        ob = rep.get("own_black_lo")
        return not (ob is not None and ob > CLEAN_OWN_BLACK_MAX)
    except Exception:
        return False


BARE_WHITE = (97.0, 0.0, 2.0)                    # v0.37.58: bare paper on a cover (white letters, balloons) comes out this white (Lab)
BARE_L, BARE_AB = (8.0, 13.0), (6.5, 11.0)       # ... a place this near to the paper's own scanned colour is bare paper (whole, not at all)
BARE_AGED_L = 92.0                               # ... aged paper scans darker than this
BARE_SHARE = (0.002, 0.30)                       # ... it covers this much of the page; more is a printed ground
BARE_TINT = 3.5                                  # v0.37.64: an area this much greener than the paper (Lab a), and no paler in colour, is a printed tint
BARE_SHADE = (17.0, 5.0)                         # ... paper goes on into its own shade (by the spine): down to this much darker, its colour (Lab a, b) this near


def bare_paper(ref: np.ndarray):
    """v0.37.58 ('True cases should be white as should the word balloon'): where the unprinted paper of a cover shows, read from the ORIGINAL scan: the lightest
    thing on the page, only faintly yellow (yellow and flesh ink are far stronger there; after the colour steps they no longer are). Returns (weight 0..1, its Lab
    colour), or (None, None) when there is no such paper."""
    H, W = ref.shape[:2]
    k = min(1.0, 1400.0 / max(H, W))
    f = np.ascontiguousarray(ref[..., :3], np.float32)
    lab = cv2.cvtColor(cv2.GaussianBlur(cv2.resize(f, (max(8, int(W * k)), max(8, int(H * k))), interpolation=cv2.INTER_AREA), (0, 0), 0.8), cv2.COLOR_RGB2LAB)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    C = np.hypot(a, b)
    top = float(np.percentile(L, 97.0))
    cand = (L > top - 7.0) & (L > 55.0) & (C > 3.0) & (C < 24.0) & (b > 2.0) & (a > -3.0) & (a < b)
    if float(cand.mean()) < BARE_SHARE[0]:
        return None, None
    pts = lab[cand]
    hist, xe, ye = np.histogram2d(pts[:, 1], pts[:, 2], bins=(np.arange(-4.0, 24.1, 1.5), np.arange(0.0, 27.1, 1.5)))
    hist = cv2.GaussianBlur(hist.astype(np.float32), (0, 0), 1.0)
    i, j = np.unravel_index(int(hist.argmax()), hist.shape)
    near = np.hypot(pts[:, 1] - (xe[i] + 0.75), pts[:, 2] - (ye[j] + 0.75)) < 4.0
    if int(near.sum()) < 50:
        return None, None
    col = np.median(pts[near], axis=0)
    my, mx = int(0.04 * L.shape[0]) + 1, int(0.04 * L.shape[1]) + 1       # (not at the sides: a strip of scanner lid is white too)
    if col[0] > BARE_AGED_L or float(((L > col[0] + 4.0) & (C < 6.0))[my:-my, mx:-mx].mean()) > 0.003:
        return None, None                                                  # (a clean page, or one with a real white on it: this pale cream is printed)
    ease = lambda v, lim: np.clip((lim[1] - v) / (lim[1] - lim[0]), 0, 1)
    w = (ease(np.maximum(col[0] - L, 0), BARE_L) * ease(np.hypot(a - col[1], b - col[2]), BARE_AB)).astype(np.float32)
    solid = cv2.morphologyEx((w > 0.5).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))          # (specks of light halftone are not paper)
    n, lbl, st, _c = cv2.connectedComponentsWithStats(solid, connectivity=8)                                   # (nor is the worn rim of the page, where the colour is gone)
    mx, my = 0.02 * w.shape[1], 0.02 * w.shape[0]
    x0, y0, x1, y1 = st[:, 0], st[:, 1], st[:, 0] + st[:, 2], st[:, 1] + st[:, 3]
    worn = (x1 <= mx) | (y1 <= my) | (x0 >= w.shape[1] - mx) | (y0 >= w.shape[0] - my)
    worn |= ((x0 <= 1) | (y0 <= 1) | (x1 >= w.shape[1] - 1) | (y1 >= w.shape[0] - 1)) & (st[:, 4] < 0.01 * w.size)
    # v0.37.64 (Secret Romances 22: a printed pale green oval came out white with ragged grey patches): an area is paper or print as a whole. Ink adds colour, so an
    # area that is greener than the paper and not paler is a printed tint; paper that is yellower or redder has only aged more.
    tint = np.zeros(n, bool)
    for c in range(1, n):
        if not worn[c] and st[c, 4] >= 30:
            ys, xs = slice(y0[c], y1[c]), slice(x0[c], x1[c])
            here = lbl[ys, xs] == c
            ma, mb = float(np.median(a[ys, xs][here])), float(np.median(b[ys, xs][here]))
            tint[c] = col[1] - ma > BARE_TINT and np.hypot(ma, mb) > np.hypot(col[1], col[2]) - 1.0
    d = 2 * int(round(0.012 * w.shape[1])) + 1                                                                # small gaps inside lettering belong to the paper round them
    gaps = lambda s: w * cv2.dilate(s, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d))).astype(np.float32)
    worn[0] = True
    if float((gaps((~worn[lbl]).astype(np.uint8)) > 0.5).mean()) > BARE_SHARE[1]:                             # (a printed ground, whatever part of it is tinted)
        return None, None
    if tint.any():                                                                                             # (a scrap with no line between it and a printed tint belongs to it)
        nl, loose = cv2.connectedComponents((w > 0.1).astype(np.uint8), connectivity=8)
        on = lbl > 0
        printed = np.bincount(loose[on & tint[lbl]], minlength=nl)
        whole = np.bincount(loose[on], minlength=nl)
        near_tint = printed[loose] > 0.8 * np.maximum(whole[loose], 1)
        share = np.bincount(lbl[near_tint], minlength=n) / np.maximum(st[:, 4], 1)
        worn |= tint | (share > 0.5)
    solid = (~worn[lbl]).astype(np.uint8)
    # ... and paper does not end where the shade of the spine falls on it (Secret Romances 21: a ragged tan strip was left beside the white)
    shade = ((L > col[0] - BARE_SHADE[0]) & (np.hypot(a - col[1], b - col[2]) < BARE_SHADE[1])).astype(np.uint8) | solid
    shade = cv2.morphologyEx(shade, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) | solid
    grown = solid
    for _ in range(int(round(0.04 * w.shape[1]))):
        more = cv2.dilate(grown, np.ones((3, 3), np.uint8)) & shade
        if int(more.sum()) == int(grown.sum()):
            break
        grown = more
    w = np.maximum(w, np.minimum(cv2.GaussianBlur(grown.astype(np.float32), (0, 0), 0.8), cv2.dilate(grown, np.ones((3, 3), np.uint8)).astype(np.float32)) * (grown > solid))
    solid = grown
    w = gaps(solid)
    if float((w > 0.5).mean()) < BARE_SHARE[0]:
        return None, None
    return cv2.resize(w, (W, H), interpolation=cv2.INTER_LINEAR), col


def whiten_bare_paper(out: np.ndarray, ref: np.ndarray, only=None, white=None, found=None):
    """v0.37.58: the bare paper of a cover (bare_paper) made white in the cleaned page `out`; print and black lettering stay. `only`: a 0/1 mask, the pieces of
    paper that touch it (Stain's mark), whole. `white`: another goal colour (rgb). `found`: what bare_paper said, when it is known. Returns (image, share of
    the page whitened)."""
    if ref is None or ref.shape[:2] != out.shape[:2] or min(out.shape[:2]) < 100:
        return out, 0.0
    w, col = found or bare_paper(ref)
    if w is None:
        return out, 0.0
    H, W = out.shape[:2]
    if only is not None:
        n, lbl, st, _c = cv2.connectedComponentsWithStats((w > 0.3).astype(np.uint8), connectivity=8)
        hit = np.bincount(lbl[(only > 0) & (lbl > 0)], minlength=n)
        take = (hit > np.maximum(30, 0.02 * st[:, cv2.CC_STAT_AREA])) & (np.arange(n) > 0)
        if not take.any():
            return out, 0.0
        w = w * cv2.dilate(take[lbl].astype(np.uint8), np.ones((5, 5), np.uint8))
    white = cv2.cvtColor(np.array([[BARE_WHITE]], np.float32), cv2.COLOR_LAB2RGB)[0, 0] if white is None else np.asarray(white, np.float32)
    paper = np.maximum(cv2.cvtColor(col.reshape(1, 1, 3).astype(np.float32), cv2.COLOR_LAB2RGB)[0, 0], 0.05)
    f, r0 = np.ascontiguousarray(out[..., :3], np.float32), np.ascontiguousarray(ref[..., :3], np.float32)
    sc = max(H, W) / 2048.0
    k = 0.25                                                               # how light the paper is there (ageing is uneven): taken out, its grain stays
    sm = lambda v: cv2.resize(v, (max(8, int(W * k)), max(8, int(H * k))), interpolation=cv2.INTER_AREA)
    ws, sg = sm(w), 14.0 * sc * k
    den = cv2.GaussianBlur(ws, (0, 0), sg)
    local = cv2.GaussianBlur(sm(r0) * ws[..., None], (0, 0), sg) / np.maximum(den, 1e-3)[..., None]
    local = np.where((den > 0.02)[..., None], np.clip(local, 0.55 * paper, 1.2 * paper), paper).astype(np.float32)
    local = cv2.resize(local, (W, H), interpolation=cv2.INTER_LINEAR)
    done = np.clip(r0 * (white / local), 0, 1)
    # The soft edge of a letter is paper and ink mixed. How much of it is paper is read in the scan, between the paper and the ink beside it there; the finished
    # page gets the same mix of white and its own ink (so no tan rim stays round black lettering, no yellow one round white letters on red).
    e = max(2, int(round(2.0 * sc)))
    core = (w > 0.5).astype(np.uint8)
    zone = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * e + 1, 2 * e + 1)))
    ink = (cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * e + 3, 2 * e + 3))) == 0).astype(np.float32)
    s_ink = 1.6 * e
    den = cv2.GaussianBlur(ink, (0, 0), s_ink)
    ink_r, ink_o = (cv2.GaussianBlur(v * ink[..., None], (0, 0), s_ink) / np.maximum(den, 1e-3)[..., None] for v in (r0, f))
    span = paper - ink_r
    t = np.clip(((r0 - ink_r) * span).sum(-1) / np.maximum((span ** 2).sum(-1), 0.02), 0, 1)
    known = np.clip(den / 0.02, 0, 1)
    t = np.where(known > 0.5, t, np.clip((r0 @ LUMA) / float(paper @ LUMA), 0, 1) ** 2)[..., None]      # (thin strokes: no ink core to read)
    t = np.clip((t - 0.15) / 0.7, 0, 1)
    ink_o = np.where(known[..., None] > 0.5, ink_o, f * 0.0 + 0.04)
    mixed = t * white + (1 - t) * ink_o
    rim = np.clip(cv2.GaussianBlur(zone.astype(np.float32), (0, 0), max(0.6, 0.5 * sc)), 0, 1)[..., None]
    full = np.clip((w - 0.35) / 0.5, 0, 1)[..., None] * np.clip(((r0 @ LUMA) / np.minimum(local @ LUMA, float(paper @ LUMA)) - 0.72) / 0.18, 0, 1)[..., None]
    res = np.clip(f * (1 - rim) + rim * (mixed * (1 - full) + done * full), 0, 1).astype(out.dtype)
    if out.shape[2] > 3:
        res = np.dstack([res, out[..., 3:]])
    return res, float((w > 0.5).mean())

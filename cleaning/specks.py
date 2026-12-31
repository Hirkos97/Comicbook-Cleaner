"""Smudges and specks in the margins and on balloons, telling them apart from print."""
from __future__ import annotations

import cv2
import numpy as np

from cleaning.basics import _page_paper_lab
from cleaning.straighten import SMUDGE_BLACK, TRIM_INK_DE, _art_core, _frame_profile

# ==== the code ====


SMUDGE_PAD = 4            # v0.36.40: a mark must be at least this far outside the art to count as a mark in the margin
SMUDGE_FRAME_PAD = 2      # beyond a frame line that was followed along its length, a mark must be this far from the line to count
SMUDGE_MARGIN_DE = 5.0    # in the margin, anything this far (Lab) from the paper's colour that is not black ink or strong colour is dirt
SMUDGE_BAND = 45          # px beyond a side frame line in which small black bits are dirt
SMUDGE_BLACK_AREA = 600   # ... if smaller than this (px)
SMUDGE_GREY_C = 20.0      # a margin mark is a grey smudge (not coloured print) below this chroma
SMUDGE_BALLOON_TOL = 9.0  # in a white balloon, a pixel this far (Lab) from the balloon's white that is not ink is smear
SMUDGE_BALLOON_FADE = 8.0
SMUDGE_FRAME = 0.05       # a black line this long (share of the page's side) at the edge of the art is a panel frame
SMUDGE_ATTACH_BAND = 30   # on a side with no frame line, ink chained to the art within this distance beyond the box is the art's own fading edge
SMUDGE_ATTACH_DE = 8.0    # ... ink = this far (Lab) from the paper
SMUDGE_ATTACH_GAP = 9     # ... and chained = dots no more than about this far apart (px)
SMUDGE_MAX_SHARE = 0.06   # a margin / balloon repair that would repaint more than this share of the page is not believed (it is art, not a smudge)
SMUDGE_PROTECT_THICK = 0.012  # v0.36.45: solid ink joined to the picture is art, not margin, when a piece of it beyond the frame profile is at least this thick (share of the page's short side) ...
SMUDGE_PROTECT_MIN = 7.0      # ... and at least this many px
SPECK_DE = 9.0            # v0.36.41 dirt specks: a mark outside the art is any pixel this far (Lab) from the paper ...
SPECK_AREA = 48           # ... a SPECK is a piece of at most this many px (at 2048 px; page numbers and letters are bigger) ...
SPECK_SIDE = 20           # ... and at most this long / high (px at 2048 px)
SPECK_NEAR = 8            # a mark this close (px) to a bigger piece is that piece's own full stop / dot / edge, not a speck
SPECK_ROW_DX, SPECK_ROW_DY, SPECK_ROW_MIN = 50, 7, 2   # two or more other marks in the same row (within this reach, px) make it a line of small print, not a speck
SPECK_COLOUR = 45.0       # a mark whose chroma reaches this is printed colour (a registration dot), not dirt
PRINT_DE = 26.0           # v0.36.43 lines of small print outside the art (a credit line, the publisher's notice): strokes this far (Lab) from the paper are ink ...
PRINT_PEAK = 38.0         # ... a piece of ink is a letter when its darkest part is this far from the paper (pale dots of a smudge never get there) ...
PRINT_MIN_COMPS = 5       # ... a LINE has at least this many separate letter-sized pieces ...
PRINT_MIN_W = 40          # ... runs at least this far (px at 2048 px) ...
PRINT_MAX_H = 140         # ... is no taller than this (tightly set lines touch, so a paragraph reads as one block) ...
PRINT_ASPECT = 3.0        # ... its ink is at least this many times wider than high (a vertical streak of dots, a patch of dirt, are not a line of print) ...
PRINT_MIN_INK_W = 60      # ... and at least this wide (px at 2048 px)
PRINT_MAX_FILL = 0.45     # ... and is no more than this inked (print is thin strokes; a dense blot is not print)
PRINT_MIN_SMALL = 3       # v0.36.66 ... of which at least this many are small letters (bold letters run together are bigger; they count once a few small ones show the line)
PRINT_PIECE_MAX = 60      # ... and none of its pieces is longer than this (a long streak is not a letter)


def _margin_specks(lab: np.ndarray, de: np.ndarray, outside: np.ndarray, keep=None):
    """v0.36.41: 'Do not leave black dirt specks uncleaned or let specks skew centering.' The black (or grey, or brown) specks of dirt that lie in the paper OUTSIDE the art: tiny pieces
    (SPECK_AREA px or less) with no bigger piece within SPECK_NEAR px (a full stop, a letter's dot and the art's own edge are never specks), that are not part of a line of small print (two or more
    marks in one row), not printed colour, and not on the fading edge of art (`keep`, optional mask). A mark is judged WHOLE: one that is joined to anything inside the art (the overshoot of a
    frame corner, a nub of a frame line) is part of the art and is never a speck, however small the piece outside the art is. Returns the mask of the specks (a little grown, so their
    soft edge goes too) or None."""
    h, w = de.shape
    sc = max(h, w) / 2048.0
    mark = (de > SPECK_DE).astype(np.uint8)                                  # every mark on the page, inside the art or not
    n, lbl, st, cen = cv2.connectedComponentsWithStats(mark, connectivity=8)
    if n < 2:
        return None
    in_art = np.zeros(n, bool)
    in_art[np.unique(lbl[(~outside) & (mark > 0)])] = True                   # a piece that reaches into the art belongs to it
    ar, bw, bh = st[1:, cv2.CC_STAT_AREA], st[1:, cv2.CC_STAT_WIDTH], st[1:, cv2.CC_STAT_HEIGHT]
    x0, y0 = st[1:, cv2.CC_STAT_LEFT], st[1:, cv2.CC_STAT_TOP]
    big = (ar > SPECK_AREA * sc * sc) | (np.maximum(bw, bh) > SPECK_SIDE * sc)
    cand = ~big & (ar >= 3) & ~in_art[1:]
    if not cand.any():
        return None
    cx, cy = cen[1:, 0], cen[1:, 1]
    cidx = np.nonzero(cand)[0]
    # near a bigger piece: its bounding box grown by SPECK_NEAR
    pad = max(3, int(round(SPECK_NEAR * sc)))
    nb = np.zeros((h, w), np.uint8)
    for i in np.nonzero(big)[0]:
        nb[max(0, y0[i] - pad):y0[i] + bh[i] + pad, max(0, x0[i] - pad):x0[i] + bw[i] + pad] = 1
    ix, iy = np.clip(np.round(cx).astype(int), 0, w - 1), np.clip(np.round(cy).astype(int), 0, h - 1)
    near_big = nb[iy, ix] > 0
    # a line of small print: other marks outside the art in the same row (counted in chunks: a dirty page has many marks)
    rx, ry = SPECK_ROW_DX * sc, SPECK_ROW_DY * sc
    oi = np.nonzero(~in_art[1:])[0]
    ox, oy = cx[oi], cy[oi]
    nbrs = np.zeros(len(cx), np.int32)
    for k in range(0, len(cidx), 1500):
        ch = cidx[k:k + 1500]
        nbrs[ch] = ((np.abs(cx[ch][:, None] - ox[None, :]) <= rx) & (np.abs(cy[ch][:, None] - oy[None, :]) <= ry)).sum(1) - 1
    textlike = nbrs >= SPECK_ROW_MIN
    sel = mark > 0
    ok = cand & ~near_big & ~textlike
    if not ok.any():
        return None
    # printed colour is not dirt: only the pieces still in the running are measured
    isok = np.zeros(n, bool)
    isok[1:] = ok
    C = np.hypot(lab[..., 1], lab[..., 2])
    peak_c = np.zeros(n, np.float32)
    pix = isok[lbl] & sel
    np.maximum.at(peak_c, lbl[pix], C[pix])
    ok &= peak_c[1:] < SPECK_COLOUR
    if keep is not None:
        kb = np.zeros(n, bool)
        kb[np.unique(lbl[(keep > 0) & pix])] = True
        ok &= ~kb[1:]
    if not ok.any():
        return None
    isok[:] = False
    isok[1:] = ok
    return cv2.dilate((isok[lbl] & sel).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0


GLYPH_DE = 26.0           # v0.36.78 page numbers and other single letters / digits outside the art: a piece of ink is this far (Lab) from the paper ...
GLYPH_PEAK = 45.0         # ... its darkest part this far (a dark core: the pale dots of a smudge never get there) ...
GLYPH_MIN_H, GLYPH_MAX_SIDE = 12, 90   # ... it is at least this high and no longer than this (px at 2048 px: a digit or a letter, not a frame line or a panel) ...
GLYPH_MAX_FILL = 0.70     # ... and it is strokes, not a solid blot (share of its box that is inked)
GLYPH_EDGE_DE = 10.0      # its soft edge (pixels this far from the paper, within GLYPH_GROW px of it) belongs to it too
GLYPH_GROW = 4
GLYPH_EDGE_GAP = 0.012    # ... and it lies at least this far (share of the page's short side) from the page's edge
GLYPH_ALONE_GROW = 1.0    # (edge-residue step) a piece stands alone when, in a box this many of its heights round it, ...
GLYPH_ALONE_INK = 0.06    # ... no more than this share is other ink that is not black (lighter than GLYPH_ALONE_L: colour, halftone; a panel's frame line is black)
GLYPH_ALONE_L = 40.0


def glyph_keep(lab: np.ndarray, P, alone: bool = False, near=None) -> np.ndarray:
    """v0.36.78: 'The numbering in the lower right got partially removed rather than strengthened.' A page number is a few digits of clear ink in the margin. The smudge step kept black ink
    and 2 px round it, but a scanned digit is a dark core with a grey edge 3-6 px wide: that edge was painted out as dirt, the digit got thinner, and Centre art then trimmed what was left as empty paper (Golden Age pages 47, 50 and 57). The edge-residue step lightened the same grey edge. A piece of clear ink (GLYPH_DE from the paper) with a dark core
    (GLYPH_PEAK), digit- or letter-sized (GLYPH_MIN_H .. GLYPH_MAX_SIDE px at 2048 px, bigger than a dirt speck) and made of strokes (GLYPH_MAX_FILL) is kept WHOLE, with its soft
    edge. Returns the mask of what is kept (all False when there is no such piece). Specks (smaller) and long streaks or frame lines (longer) are judged as before.
    `alone` (the edge-residue step, which has no art box): only a piece that stands alone on the paper is kept: of the four strips round it (GLYPH_ALONE_GROW of its height wide), at
    least three hold no coloured or grey ink but other such pieces (the digits of one number; a black frame line may pass), so the art may lie on one side (a page number just below it); letters of the art near the page's edge have art round them (a golden page was trimmed differently when they were kept). `near`
    (optional mask): only pieces that touch it are looked at."""
    h, w = lab.shape[:2]
    keep = np.zeros((h, w), bool)
    if P is None:
        return keep
    sc = max(h, w) / 2048.0
    de = np.linalg.norm(lab - np.asarray(P, np.float32)[None, None, :], axis=2)
    ink = (de > GLYPH_DE).astype(np.uint8)
    n, lbl, st, _c = cv2.connectedComponentsWithStats(ink, connectivity=8)
    if n < 2:
        return keep
    bw, bh, ar = st[1:, cv2.CC_STAT_WIDTH], st[1:, cv2.CC_STAT_HEIGHT], st[1:, cv2.CC_STAT_AREA]
    peak = np.zeros(n, np.float32)
    on = ink > 0
    np.maximum.at(peak, lbl[on], de[on])
    x0, y0 = st[1:, cv2.CC_STAT_LEFT], st[1:, cv2.CC_STAT_TOP]
    gap = GLYPH_EDGE_GAP * min(h, w)                         # a page number sits in the margin, never against the page's edge (dark bits there are scan edge and residue)
    away = (x0 >= gap) & (y0 >= gap) & (x0 + bw <= w - gap) & (y0 + bh <= h - gap)
    good = ((bh >= GLYPH_MIN_H * sc) & (np.maximum(bw, bh) <= GLYPH_MAX_SIDE * sc) & (ar > SPECK_AREA * sc * sc)
            & (ar <= GLYPH_MAX_FILL * bw * bh) & (peak[1:] >= GLYPH_PEAK) & away)
    if not good.any():
        return keep
    sel = np.zeros(n, bool)
    sel[1:] = good
    if near is not None:
        hit = np.zeros(n, bool)
        hit[np.unique(lbl[near & on])] = True
        sel &= hit
    if alone and sel.any():
        inked = (de > GLYPH_EDGE_DE) & (lab[..., 0] >= GLYPH_ALONE_L)            # colour and halftone round it (art); a black frame line above a page number does not count
        for i in np.nonzero(sel)[0]:
            gx, gy, gw_, gh_ = st[i, cv2.CC_STAT_LEFT], st[i, cv2.CC_STAT_TOP], st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT]
            m_ = int(round(GLYPH_ALONE_GROW * gh_))
            ys, xs = slice(max(0, gy - m_), min(h, gy + gh_ + m_)), slice(max(0, gx - m_), min(w, gx + gw_ + m_))
            own = cv2.dilate(np.isin(lbl[ys, xs], np.nonzero(sel)[0]).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
            other = inked[ys, xs] & ~own
            oy, ox = gy - ys.start, gx - xs.start                                   # the piece's place in the box: four side strips round it
            sides = (other[:oy, :], other[oy + gh_:, :], other[oy:oy + gh_, :ox], other[oy:oy + gh_, ox + gw_:])     # (beside it: only its own rows)
            clear = sum(1 for sd in sides if sd.size == 0 or float(sd.mean()) <= GLYPH_ALONE_INK)
            if clear < 3:                                                             # a page number has the art on one side at most; a letter of the art has it all round
                sel[i] = False
    if not sel.any():
        return keep
    g = max(2, int(round(GLYPH_GROW * sc)))
    core = sel[lbl].astype(np.uint8)
    return (cv2.dilate(core, np.ones((2 * g + 1, 2 * g + 1), np.uint8)) > 0) & (de > GLYPH_EDGE_DE)


LINE_ON_DE, LINE_ON_MIN = 14.0, 3   # v0.37.49 lines of words that run on past the art box: their letters are this far (Lab) from the paper (pale ones too), and at least this many lines do it


def _lines_run_on(de: np.ndarray, box, sides) -> np.ndarray:
    """v0.37.49 ('go for' came out as 'g  f r'): the art box starts at nearly black ink, so on a page of words whose edge is faded it began 220 px inside the first column, and the pale letters
    left of it were painted out as dirt. A line of clear letters (see _print_lines) that reaches over a side of the box goes on out there: the letters in its rows, one word gap after the
    other, are kept, however pale. Only on `sides` with no frame line, and only when at least LINE_ON_MIN lines do it (a column of words). Returns the mask of what is kept."""
    h, w = de.shape
    sc = max(h, w) / 2048.0
    keep = np.zeros((h, w), bool)
    x0, _y0, x1, _y1 = box
    n, lbl, st, _c = cv2.connectedComponentsWithStats((de > LINE_ON_DE).astype(np.uint8), connectivity=8)
    if n < PRINT_MIN_COMPS + 1:
        return keep
    peak = np.zeros(n, np.float32)
    on = lbl > 0
    np.maximum.at(peak, lbl[on], de[on])
    X, Y, bw, bh, ar = (st[:, k].astype(np.int64) for k in range(5))
    letter = (np.maximum(bw, bh) <= PRINT_PIECE_MAX * sc) & (bh >= 9 * sc) & (bh >= 0.35 * bw) & (ar >= 12) & ((ar <= 0.88 * bw * bh) | (bw <= 0.5 * bh))      # (an i or an l is a plain stroke)
    letter[0] = False
    clear = letter & (peak >= PRINT_PEAK)
    part = (np.maximum(bw, bh) <= 2.2 * PRINT_PIECE_MAX * sc) & (bh <= PRINT_PIECE_MAX * sc) & (ar >= 3) & (peak >= 1.5 * LINE_ON_DE)      # letters run together, dots, commas
    part[0] = False
    gap = 51 * sc
    for side in sides:
        if side not in ("left", "right"):
            continue
        edge = x0 if side == "left" else x1
        out_ = (X + bw <= edge) if side == "left" else (X >= edge)
        in_ = (X >= edge) & (X < edge + 0.3 * w) if side == "left" else (X + bw <= edge) & (X + bw > edge - 0.3 * w)
        ks = np.nonzero(clear & in_)[0]
        used = np.zeros(n, bool)
        lines = []
        for k in ks[np.argsort(X[ks] if side == "left" else -(X[ks] + bw[ks]))]:                # from the box's side inwards
            if used[k]:
                continue
            hk = bh[k]
            base = Y[k] + hk
            row = clear & in_ & (np.abs(Y + bh - base) <= 0.35 * hk) & (bh >= 0.5 * hk) & (bh <= 2.0 * hk)      # letters standing on the same line
            used |= row
            idx = np.nonzero(row)[0]
            if idx.size < PRINT_MIN_COMPS:
                continue
            idx = idx[np.argsort(X[idx])]
            jump = X[idx][1:] - (X + bw)[idx][:-1]
            near = idx[:PRINT_MIN_COMPS] if side == "left" else idx[-PRINT_MIN_COMPS:]
            if np.max(jump[:PRINT_MIN_COMPS - 1] if side == "left" else jump[-(PRINT_MIN_COMPS - 1):]) > gap:
                continue
            tall = float(np.percentile(bh[idx], 80))
            lines.append((base - 1.15 * tall, base + 0.45 * tall, float(X[near].min()) if side == "left" else float((X + bw)[near].max())))
        kept = []
        for ya, yb, at in lines:
            inrow = part & (Y >= ya - 2) & (Y + bh <= yb + 2)
            take = np.zeros(n, bool)
            for _round in range(60):                                       # word by word outwards
                new = inrow & ~take & ((X + bw >= at - gap) & (X < at) if side == "left" else (X <= at + gap) & (X + bw > at))
                if not new.any():
                    break
                take |= new
                at = float(X[new].min()) if side == "left" else float((X + bw)[new].max())
            take &= out_ | ((X < edge) & (X + bw > edge))
            if take.any():
                kept.append(take)
        if len(kept) >= LINE_ON_MIN:
            keep |= np.any(kept, axis=0)[lbl]
    if keep.any():
        keep = (cv2.dilate(keep.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & (de > SMUDGE_MARGIN_DE)
    return keep


def _print_lines(de: np.ndarray, outside: np.ndarray):
    """v0.36.43: lines of small print outside the art are not dirt. The 0.36.40 / 0.36.41 smudge step painted out any grey mark in the margin, and thin print is grey, not black, once the page
    is whitened: the publisher's notice at the foot of a page came out as broken dashes ('US FIGHTING AIR FORCE, March 1953' lost most of its letters). A LINE of print is a row of at least
    PRINT_MIN_COMPS letter-sized pieces of clear ink (PRINT_DE from the paper) run together by a sideways close, PRINT_MIN_W wide and no taller than PRINT_MAX_H. Returns the mask of the ink of
    such lines (grown a little, so the soft edge of each stroke stays) or None. A dotted streak is pale dots, not clear ink, and is not a line of print."""
    h, w = de.shape
    sc = max(h, w) / 2048.0
    ink = ((de > PRINT_DE) & outside).astype(np.uint8)
    n, lbl, st, _c = cv2.connectedComponentsWithStats(ink, connectivity=8)
    if n < PRINT_MIN_COMPS + 1:
        return None
    bw, bh, ar = st[1:, cv2.CC_STAT_WIDTH], st[1:, cv2.CC_STAT_HEIGHT], st[1:, cv2.CC_STAT_AREA]
    peak = np.zeros(n, np.float32)
    sel_ = ink > 0
    np.maximum.at(peak, lbl[sel_], de[sel_])
    piece = (np.maximum(bw, bh) <= PRINT_PIECE_MAX * sc) & (ar >= 3) & (peak[1:] >= PRINT_PEAK)
    if int(piece.sum()) < PRINT_MIN_SMALL:
        return None
    keep = np.zeros(n, bool)
    keep[1:] = piece
    # v0.36.66: bold letters set tight run into each other (a piece 1 to 2 letters wide); they count as ink of a line when they lie in a run that also has small letters
    wide_ok = np.zeros(n, bool)
    wide_ok[1:] = (bw > PRINT_PIECE_MAX * sc) & (bw <= 2.2 * PRINT_PIECE_MAX * sc) & (bh <= PRINT_PIECE_MAX * sc) & (bh >= 8 * sc) & (bh >= 0.2 * bw) & (ar >= 0.25 * bw * bh) & (peak[1:] >= PRINT_PEAK)
    keep_small = keep.copy()
    keep = keep | wide_ok
    pm_small = keep_small[lbl].astype(np.uint8)
    pm = keep[lbl].astype(np.uint8)
    kx = max(5, int(round(51 * sc)) | 1)                                                  # (a justified line has wide gaps between its words)
    run = cv2.dilate(pm, cv2.getStructuringElement(cv2.MORPH_RECT, (kx, 1)))           # (sideways only: tightly set lines stay separate lines)
    m, rl, rst, _rc = cv2.connectedComponentsWithStats(run, connectivity=8)
    if m < 2:
        return None
    good = np.zeros(m, bool)
    for j in range(1, m):
        if rst[j, cv2.CC_STAT_WIDTH] < PRINT_MIN_W * sc or rst[j, cv2.CC_STAT_HEIGHT] > PRINT_MAX_H * sc:
            continue
        sel = rl == j
        if int(np.unique(lbl[sel & (pm > 0)]).size) < PRINT_MIN_COMPS:
            continue
        if int(np.unique(lbl[sel & (pm_small > 0)]).size) < PRINT_MIN_SMALL:
            continue
        yy, xx = np.nonzero(sel & (pm > 0))                  # the ink itself (not the sideways-grown run): a line of print is long and low, a patch or a streak of dots is not
        if (xx.max() - xx.min() + 1) < PRINT_ASPECT * (yy.max() - yy.min() + 1) or (xx.max() - xx.min() + 1) < PRINT_MIN_INK_W * sc:
            continue
        if float(pm_small[sel].sum()) > PRINT_MAX_FILL * float(sel.sum()):                     # (fill is judged on the small letters, as before; bold pieces are solid by nature)
            continue
        good[j] = True
    if not good.any():
        return None
    core = (good[rl] & (pm > 0)).astype(np.uint8)
    # v0.36.66 (Willie Williams 11: 'U.S. FIGHTING AIR FORCE' came out as 'U.S. FIGH.. AIR ..ORCE'): bold letters set tight run into each other ('TING' is one piece 66 px wide on a 2000 px page), so they
    # were bigger than a "letter-sized piece" and only the first letters of a line that WAS recognised were kept; the rest was painted out as dirt. Beside a recognised line, a solid piece up to twice
    # the letter width that lies within the rows of the line's letters and no further than one word gap from them is a few letters of the same line: it is kept too. (A piece beside no line is judged as before.)
    if wide_ok.any():
        left_, top_, wid_, hei_ = st[:, cv2.CC_STAT_LEFT], st[:, cv2.CC_STAT_TOP], st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_HEIGHT]
        cand = (wide_ok | keep) & (np.arange(n) > 0)
        for j in np.nonzero(good)[0]:
            yy_, xx_ = np.nonzero((rl == j) & (pm > 0))
            if not yy_.size:
                continue
            ya, yb, xa, xb = int(yy_.min()), int(yy_.max()), int(xx_.min()), int(xx_.max())
            taken = np.zeros(n, bool)
            for _round in range(30):                                       # word by word, along the line, while something new joins
                near = cand & ~taken & (top_ >= ya - 2) & (top_ + hei_ <= yb + 3) & (left_ + wid_ >= xa - kx) & (left_ <= xb + kx)
                near_idx = np.nonzero(near)[0]
                if not near_idx.size:
                    break
                taken[near_idx] = True
                xa = min(xa, int(left_[near_idx].min()))
                xb = max(xb, int((left_ + wid_)[near_idx].max()))
            for i_ in np.nonzero(taken & wide_ok)[0]:
                core |= (lbl == i_).astype(np.uint8)
            for i_ in np.nonzero(taken & keep)[0]:
                core |= (lbl == i_).astype(np.uint8)
    return (cv2.dilate(core, np.ones((9, 9), np.uint8)) > 0) & (de > 10.0)                    # the strokes and their soft edge (paper beside them is left to the other rules)


def margin_smudge_mask(img: np.ndarray, P=None, info=None, panel_edge: bool = False):
    """v0.36.40: 'Take care of the dotted streaks' (the grey dotted offset marks along the edge of the art). The art is where there is black ink or strong colour; outside it
    (a few pixels beyond) the page is paper, so any grey mark there (a smudge, a streak of dots, a shadow) is dirt. Black marks are not touched (a page number or a line of small
    print outside the panels is black), nor the soft edges of black ink or colour. Returns (mask of the dirt, art box (x0, y0, x1, y1)) or None."""
    h, w = img.shape[:2]
    if P is None:
        P = _page_paper_lab(img)
    if P is None or min(h, w) < 200:
        return None
    lab = cv2.cvtColor(cv2.GaussianBlur(np.ascontiguousarray(img, dtype=np.float32), (0, 0), 0.6), cv2.COLOR_RGB2LAB)
    de = np.linalg.norm(lab - P[None, None, :], axis=2)
    core = _art_core(lab, de).astype(np.uint8)
    n, _l, st, _c = cv2.connectedComponentsWithStats(core, connectivity=8)
    if n < 2:
        return None
    sel = st[1:, cv2.CC_STAT_AREA] >= 100
    if not sel.any():
        return None
    cx0 = int(st[1:, cv2.CC_STAT_LEFT][sel].min())
    cy0 = int(st[1:, cv2.CC_STAT_TOP][sel].min())
    cx1 = int((st[1:, cv2.CC_STAT_LEFT] + st[1:, cv2.CC_STAT_WIDTH])[sel].max())
    cy1 = int((st[1:, cv2.CC_STAT_TOP] + st[1:, cv2.CC_STAT_HEIGHT])[sel].max())
    # A side with a long straight black frame line (a panel border) ends there: whatever lies beyond the line is outside the picture. On a side without one (a borderless ad, a
    # pale picture) a SOLID piece of ink of any colour (its halftone dots closed up first, so no grey streak of dots counts) is art as well and moves the edge out.
    lv = max(40, int(round(SMUDGE_FRAME * h)))
    lh = max(40, int(round(SMUDGE_FRAME * w)))
    vl = cv2.morphologyEx(core, cv2.MORPH_OPEN, np.ones((lv, 1), np.uint8)) > 0                # long vertical black runs (not a row of lettering)
    hl = cv2.morphologyEx(core, cv2.MORPH_OPEN, np.ones((1, lh), np.uint8)) > 0
    fr = {"left": bool(vl[:, cx0:cx0 + 7].any()), "right": bool(vl[:, max(0, cx1 - 7):cx1].any()),
          "top": bool(hl[cy0:cy0 + 7, :].any()), "bottom": bool(hl[max(0, cy1 - 7):cy1, :].any())}
    ink = (de > TRIM_INK_DE).astype(np.uint8)
    k = max(15, int(round(0.035 * min(h, w))) | 1)
    solid = cv2.morphologyEx(cv2.morphologyEx(ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))), cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    x0, y0, x1, y1 = cx0, cy0, cx1, cy1
    fx = {}
    if fr["right"]:
        cols = np.nonzero(vl[:, max(0, cx1 - 12):cx1].any(0))[0]
        if cols.size:
            x1 = max(0, cx1 - 12) + int(cols.max()) + 1                                  # the box ends at the frame line itself, not at a mark stuck to its outside
            fx["right"] = x1
    if fr["left"]:
        cols = np.nonzero(vl[:, cx0:cx0 + 12].any(0))[0]
        if cols.size:
            x0 = cx0 + int(cols.min())
            fx["left"] = x0
    if solid.any():
        ys_, xs_ = np.nonzero(solid)
        if not fr["left"]:
            x0 = min(x0, int(xs_.min()))
        if not fr["top"]:
            y0 = min(y0, int(ys_.min()))
        if not fr["right"]:
            x1 = max(x1, int(xs_.max()) + 1)
        if not fr["bottom"]:
            y1 = max(y1, int(ys_.max()) + 1)
    outside = np.ones((h, w), bool)
    outside[max(0, y0 - SMUDGE_PAD):min(h, y1 + SMUDGE_PAD), max(0, x0 - SMUDGE_PAD):min(w, x1 + SMUDGE_PAD)] = False
    # A frame line that is a little slanted is followed along its length: beyond the line AT THAT ROW (or column) is outside, even where the box (set by the far end of the line) is wider.
    xx = np.arange(w)[None, :]
    yy = np.arange(h)[:, None]
    edge_r = edge_l = None
    if "right" in fx:
        edge_r = _frame_profile(vl, "right", fx["right"])
        if edge_r is not None:
            outside |= xx >= (edge_r + SMUDGE_FRAME_PAD)[:, None]
    if "left" in fx:
        edge_l = _frame_profile(vl, "left", fx["left"])
        if edge_l is not None:
            outside |= xx < (edge_l - SMUDGE_FRAME_PAD)[:, None]
    if fr["top"]:
        rows_ = np.nonzero(hl[cy0:cy0 + 12, :].any(1))[0]
        if rows_.size:
            et = _frame_profile(hl, "top", cy0 + int(rows_.min()))
            if et is not None:
                outside |= yy < (et - SMUDGE_FRAME_PAD)[None, :]
    if fr["bottom"]:
        rows_ = np.nonzero(hl[max(0, cy1 - 12):cy1, :].any(1))[0]
        if rows_.size:
            eb = _frame_profile(hl, "bottom", max(0, cy1 - 12) + int(rows_.max()) + 1)
            if eb is not None:
                outside |= yy >= (eb + SMUDGE_FRAME_PAD)[None, :]
    if panel_edge and solid.any():
        # v0.36.45: ('left side of the image is garbled', BSG Special Edition 05.) A frame profile follows the first long run of dark ink it finds near the art's edge. In a panel with no
        # frame line of its own that run is dark art 20-37 px INSIDE the panel, so the rows of that panel were declared 'outside' and the olive edge of a galaxy was painted as paper.
        # A SOLID piece of ink (the same blocks that move the box edge above) that is joined to the picture inside the box is art, wherever a profile puts the edge. Only on a page whose pale paper
        # margin was kept in front of dark art (`panel_edge`, set by clean_array from trim_bed_edges): on the golden pages the same rule kept the ragged fringe along frame lines (12 pages changed)
        # and nothing in the scan tells the two cases apart, so everywhere else this pass is exactly the 0.36.44 one.
        _ns, _ls = cv2.connectedComponents(solid, connectivity=8)
        _in_box = np.zeros((h, w), bool)
        _in_box[max(0, y0 + SMUDGE_PAD):max(0, y1 - SMUDGE_PAD), max(0, x0 + SMUDGE_PAD):max(0, x1 - SMUDGE_PAD)] = True
        _touch = np.unique(_ls[_in_box & (solid > 0)])
        _touch = _touch[_touch > 0]
        if _touch.size:
            # ... but only a piece of it that is THICK somewhere. The ragged fringe a frame line leaves a few px beyond itself is joined to the same solid ink and is exactly what this pass is
            # meant to remove (the golden pages found it: 12 of them changed). A wandering frame profile leaves a band of art 12-40 px deep, a fringe is under 1% of the page's short side.
            _beyond = (outside & np.isin(_ls, _touch)).astype(np.uint8)
            _nb, _lb = cv2.connectedComponents(_beyond, connectivity=8)
            if _nb > 1:
                _dt = cv2.distanceTransform(_beyond, cv2.DIST_L2, 5)
                _mx = np.zeros(_nb, np.float32)
                _on = _beyond > 0
                np.maximum.at(_mx, _lb[_on], _dt[_on])
                _need = max(SMUDGE_PROTECT_MIN, SMUDGE_PROTECT_THICK * min(h, w))
                _keep = np.nonzero(2.0 * _mx >= _need)[0]
                _keep = _keep[_keep > 0]
                if _keep.size:
                    outside &= ~np.isin(_lb, _keep)
    C = np.hypot(lab[..., 1], lab[..., 2])
    hue = np.degrees(np.arctan2(lab[..., 2], lab[..., 1])) % 360.0
    blackc = (lab[..., 0] < SMUDGE_BLACK).astype(np.uint8)
    prot = cv2.dilate(blackc, np.ones((5, 5), np.uint8)) > 0                                  # black ink keeps its soft edge
    prot |= cv2.dilate(((core > 0) & (blackc == 0) & ~((hue >= 40.0) & (hue <= 125.0))).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0    # ... and so does strong colour (not the yellow-brown of dirt)
    # On a side with no frame line the art fades out into the paper (the tips of hatching, the dots of a halftone that thins out): dots that chain on to the art within a few pixels of
    # each other, a short way beyond the box, are the art's own edge, not dirt. (A side with a frame line ends at the line, so streaks beyond it are not protected.)
    att_keep = None
    free_reg = np.zeros((h, w), bool)
    if not fr["top"]:
        free_reg[max(0, y0 - SMUDGE_ATTACH_BAND):y0, :] = True
    if not fr["bottom"]:
        free_reg[y1:min(h, y1 + SMUDGE_ATTACH_BAND), :] = True
    if not fr["left"]:
        free_reg[:, max(0, x0 - SMUDGE_ATTACH_BAND):x0] = True
    if not fr["right"]:
        free_reg[:, x1:min(w, x1 + SMUDGE_ATTACH_BAND)] = True
    if free_reg.any():
        inkm = (de > SMUDGE_ATTACH_DE).astype(np.uint8)
        br = cv2.dilate(inkm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (SMUDGE_ATTACH_GAP, SMUDGE_ATTACH_GAP)))
        _na, la = cv2.connectedComponents(br, connectivity=8)
        touch = np.unique(la[~outside & (br > 0)])
        touch = touch[touch > 0]
        att = np.isin(la, touch) & (inkm > 0) & free_reg
        att_keep = att
        prot |= cv2.dilate(att.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    try:                                                                                          # v0.36.43: a line of small print outside the art is print, not dirt
        pl = _print_lines(de, outside)
    except Exception:
        pl = None
    if pl is not None:
        prot |= pl
        att_keep = pl if att_keep is None else (att_keep | pl)
    try:                                                                                          # v0.36.78: a digit or letter outside the art is kept whole (a page number)
        gk = glyph_keep(lab, P) & outside
    except Exception:
        gk = None
    if gk is not None and gk.any():
        prot |= gk
        att_keep = gk if att_keep is None else (att_keep | gk)
    try:                                                                                          # v0.37.49: a column of words that runs on past the box: its pale letters are print
        lo = _lines_run_on(de, (x0, y0, x1, y1), [sd for sd in ("left", "right") if not fr[sd]]) & outside
    except Exception:
        lo = None
    if lo is not None and lo.any():
        prot |= lo
        att_keep = lo if att_keep is None else (att_keep | lo)
        if info is not None:
            info["lines_run_on"] = True
    warm = (hue >= 40.0) & (hue <= 125.0) & (C < 45.0)                                        # the yellow / brown / olive specks of dirt on paper
    dirt = outside & (de > SMUDGE_MARGIN_DE) & ((C < SMUDGE_GREY_C) | warm) & ~prot
    # Black bits stuck to the OUTSIDE of a side frame (the dots of an offset streak that came out dark) are dirt too: small black pieces in a narrow band beyond the frame line.
    band = np.zeros((h, w), bool)
    bits = np.zeros((h, w), bool)
    if "right" in fx:
        er = edge_r if edge_r is not None else np.full(h, fx["right"], np.int32)
        band |= (xx >= (er + SMUDGE_FRAME_PAD + 2)[:, None]) & (xx < (er + SMUDGE_BAND)[:, None])
    if "left" in fx:
        el = edge_l if edge_l is not None else np.full(h, fx["left"], np.int32)
        band |= (xx < (el - SMUDGE_FRAME_PAD - 2)[:, None]) & (xx >= (el - SMUDGE_BAND)[:, None])
    if band.any():
        nb, _lb, stb, _cb = cv2.connectedComponentsWithStats(((blackc > 0) & band).astype(np.uint8), connectivity=8)
        if nb > 1:
            small = np.zeros(nb, bool)
            small[1:] = stb[1:, cv2.CC_STAT_AREA] < SMUDGE_BLACK_AREA
            bits = small[_lb] & (_lb > 0)
    specks = None
    try:
        specks = _margin_specks(lab, de, outside, att_keep)
    except Exception:
        specks = None
    if not dirt.any() and specks is None:
        return None
    dirt = cv2.dilate(dirt.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    dirt &= outside & ~prot
    if bits.any():
        dirt |= cv2.dilate(bits.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & band & outside       # (v0.36.45: & outside - black art inside a solid panel is never a bit stuck to a frame)
    if specks is not None:
        dirt |= specks & outside
        if info is not None:
            info["specks"] = int(cv2.connectedComponents(specks.astype(np.uint8), connectivity=8)[0] - 1)
    paper_ok = outside & (de < SMUDGE_MARGIN_DE - 1.0) & ~cv2.dilate(dirt.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    return dirt, (x0, y0, x1, y1), paper_ok


def balloon_smear(img: np.ndarray):
    """v0.36.40: 'Upper-left the word balloon is stained.' A white word balloon holds only its white paper, black lettering and (rarely) strong colour; a grey or pink smear in it
    is repainted the balloon's own white. A balloon is a hole in the black ink with the outline of a balloon (rounded, not a box, compact, a small part of the page), mostly white, with
    little colour in it. Black ink (with its soft edge) and strong colour are never touched. Returns (new image, share of the page repainted) or (img, 0.0)."""
    h, w = img.shape[:2]
    if min(h, w) < 200:
        return img, 0.0
    lab = cv2.cvtColor(np.ascontiguousarray(img, dtype=np.float32), cv2.COLOR_RGB2LAB)
    L = lab[..., 0]
    C = np.hypot(lab[..., 1], lab[..., 2])
    blk = (L < SMUDGE_BLACK).astype(np.uint8)
    blk = cv2.morphologyEx(blk, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    cnts, hier = cv2.findContours(blk, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None:
        return img, 0.0
    hier = hier[0]
    wmap = np.zeros((h, w), np.float32)
    newlab = lab.copy()
    page = float(h * w)
    s = max(1, int(round(max(h, w) / 900.0)))
    for i, c in enumerate(cnts):
        if hier[i][3] < 0:
            continue                                                      # an outer boundary, not a hole
        a = cv2.contourArea(c)
        if not (0.0008 * page <= a < 0.06 * page):
            continue
        bx, by, bw, bh = cv2.boundingRect(c)
        if bw >= 0.6 * w or bh >= 0.4 * h or not (0.40 * bw * bh < a < 0.88 * bw * bh):
            continue                                                      # too big, or a box (a panel) rather than a rounded balloon
        peri = cv2.arcLength(c, True)
        if len(cv2.approxPolyDP(c, 0.012 * peri, True)) < 9:
            continue
        m = np.zeros((h, w), np.uint8)
        cv2.drawContours(m, [c], -1, 1, thickness=-1)
        m = cv2.erode(m, np.ones((2 * s + 1, 2 * s + 1), np.uint8))
        inner = (m > 0) & (L >= SMUDGE_BLACK)
        n_in = int(inner.sum())
        if n_in < 400:
            continue
        ys, xs = np.nonzero(inner)
        Lb, Cb = L[inner], C[inner]
        if float((Cb >= 25.0).mean()) > 0.15:
            continue                                                      # coloured picture inside: not a white balloon
        bright = Lb >= max(80.0, float(np.percentile(Lb, 70)) - 6.0)
        if int(bright.sum()) < 0.30 * n_in:
            continue                                                      # not mostly white
        ref = np.median(lab[inner][bright], axis=0)
        if ref[0] < 82.0 or float(np.hypot(ref[1], ref[2])) > 16.0:
            continue
        nl, _ll, stl, _cl = cv2.connectedComponentsWithStats(((L < SMUDGE_BLACK) & (m > 0)).astype(np.uint8), connectivity=8)
        letters = int(((stl[1:, cv2.CC_STAT_AREA] >= 8) & (stl[1:, cv2.CC_STAT_AREA] <= 600) & (stl[1:, cv2.CC_STAT_HEIGHT] >= 4 * s) & (stl[1:, cv2.CC_STAT_HEIGHT] <= 60 * s)).sum())
        if letters < 6:
            continue                                                      # no lettering in it: a white cloud or a blank shape, whose grey lines are art
        d = np.linalg.norm(lab - ref[None, None, :], axis=2)
        prot = cv2.dilate((L < 12.0).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        wgt = np.clip((d - SMUDGE_BALLOON_TOL) / SMUDGE_BALLOON_FADE, 0.0, 1.0) * inner * (~prot) * (C < 30.0)
        blob = cv2.morphologyEx((wgt > 0.3).astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * s - 1, 2 * s - 1)))      # smears are blotches: thin grey lines are drawing
        blob = cv2.dilate(blob, np.ones((3, 3), np.uint8))
        wgt = wgt * blob
        if float(wgt.sum()) < 20:
            continue
        wmap = np.maximum(wmap, wgt.astype(np.float32))
        newlab = np.where((wgt > 0)[..., None], lab * (1.0 - wgt[..., None]) + ref[None, None, :] * wgt[..., None], newlab)
    if not (wmap > 0).any():
        return img, 0.0
    share = float((wmap > 0.2).mean())
    if share > SMUDGE_MAX_SHARE:
        return img, 0.0
    out = cv2.cvtColor(newlab.astype(np.float32), cv2.COLOR_LAB2RGB)
    return np.clip(out, 0, 1).astype(img.dtype), share


def mix_back(before: np.ndarray, after: np.ndarray, keep: float) -> np.ndarray:
    """v0.36.46: keep only `keep` of what a step changed. keep >= 1 returns `after` itself (the default: byte for byte what the step made), keep <= 0 returns `before`,
    in between each pixel is blended linearly, so it can never leave the range spanned by the two pictures."""
    if keep >= 1.0 or before is after or before.shape != after.shape:
        return after
    if keep <= 0.0:
        return before
    k = float(keep)
    return (before + (after - before) * k).astype(after.dtype)


WRITING_GAIN = 2.0            # v0.36.93 ('the handwriting can be darkened'): on an almost empty page (see FIDELITY_EMPTY_LINES) a mark's darkness below the paper is made this
                              # many times deeper (Lab L) ...
WRITING_MIN_DL = 5.0          # ... from this much below the paper (fully from twice this): paper grain and the paper step's own unevenness stay as they are
WRITING_MIN_L = 14.0          # ... never darker than this


def darken_writing(img: np.ndarray):
    """v0.36.93: the paper step turns handwriting in pencil or faded ink pale grey on a whitened page. On an almost empty page (an inscription, a signature) every mark below the
    paper's own lightness is made WRITING_GAIN times deeper (hue kept, colour a little stronger with it). Returns (image, share of the page darkened)."""
    f = np.ascontiguousarray(img, dtype=np.float32)
    P = _page_paper_lab(f)
    if P is None:
        return img, 0.0
    lab = cv2.cvtColor(f, cv2.COLOR_RGB2LAB)
    d = float(P[0]) - lab[..., 0]
    w = np.clip((d - WRITING_MIN_DL) / WRITING_MIN_DL, 0.0, 1.0)
    if not (w > 0).any():
        return img, 0.0
    newL = np.maximum(lab[..., 0] - w * (WRITING_GAIN - 1.0) * np.maximum(d, 0.0), WRITING_MIN_L)
    k = 1.0 + 0.5 * w
    out = lab.copy()
    out[..., 0] = np.minimum(lab[..., 0], newL)
    out[..., 1] = float(P[1]) + (lab[..., 1] - float(P[1])) * k
    out[..., 2] = float(P[2]) + (lab[..., 2] - float(P[2])) * k
    res = np.clip(cv2.cvtColor(out, cv2.COLOR_LAB2RGB), 0, 1).astype(img.dtype)
    return res, float((w > 0.5).mean())


def remove_smudges(img: np.ndarray, margins: bool = True, balloons: bool = True, panel_edge: bool = False):
    """Grey smudges outside the art (streaks of dots in the margin) and smears in white word balloons, painted as the paper / balloon white around them. Returns (image, info)."""
    info = {"margin": 0.0, "balloon": 0.0, "specks": 0}
    out = img
    if balloons:
        try:
            out, info["balloon"] = balloon_smear(out)
        except Exception:
            info["balloon"] = 0.0
    if margins:
        try:
            _ti = {}
            r = margin_smudge_mask(out, info=_ti, panel_edge=panel_edge)
        except Exception:
            r = None
            _ti = {}
        if r is not None:
            dirt, box, paper_ok = r
            share = float(dirt.mean())
            if 0.0 < share <= SMUDGE_MAX_SHARE:
                # painted with the PAPER around the mark (paper pixels only, so the black frame beside a streak does not bleed in), by a normalised blur of the clean paper
                f = np.ascontiguousarray(out, dtype=np.float32)
                wgt = paper_ok.astype(np.float32)
                sg = max(6.0, 0.012 * max(f.shape[:2]))
                den = cv2.GaussianBlur(wgt, (0, 0), sg)
                num = np.stack([cv2.GaussianBlur(f[..., i] * wgt, (0, 0), sg) for i in range(3)], -1)
                mw = cv2.GaussianBlur(dirt.astype(np.float32), (0, 0), 1.2)
                mw = np.where(dirt, np.maximum(mw, 0.9), mw)[..., None]
                fill = num / np.maximum(den, 1e-4)[..., None]
                far_use = (den <= 0.02) & (mw[..., 0] > 0)                  # v0.36.55: the wide fallback fill (sigma 3x) is only worked out when some mark has no paper near it (it was always worked out: 3 s of a page)
                if far_use.any():
                    far = cv2.GaussianBlur(wgt, (0, 0), 3.0 * sg)
                    den2 = np.maximum(far, 1e-4)
                    num2 = np.stack([cv2.GaussianBlur(f[..., i] * wgt, (0, 0), 3.0 * sg) for i in range(3)], -1)
                    fill = np.where((den > 0.02)[..., None], fill, num2 / den2[..., None])
                out = np.clip(f * (1.0 - mw) + fill * mw, 0, 1).astype(img.dtype)
                info["margin"] = share
                info["specks"] = int(_ti.get("specks", 0))
                info["box"] = [int(v) for v in box]
    return out, info

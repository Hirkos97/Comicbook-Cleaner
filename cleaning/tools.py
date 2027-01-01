"""What the fix tools do in the marked area: tint, fill, repair, strokes, ink weight, keep."""
from __future__ import annotations

import math

import cv2
import numpy as np

from cleaning.sharpen import faint_lines
from cleaning.basics import _as_float, _box_px, to_u8
from cleaning.paper import BARE_WHITE, LUMA
from cleaning.stains import _page_paper_now, _stain_line_mask, fix_spot
from cleaning.lettering import clean_text_box, remove_specks, strengthen_lettering
from cleaning.damage import WHITE_DOT_PARAMS, fill_white_dots, remove_pen_marks

# ==== the code ====


# --------------------------------------------------------------------------- #
# v0.37.59: a fix tool does what it was pointed at
# --------------------------------------------------------------------------- #
def seen(before: np.ndarray, after, area=None, share: float = 0.0) -> bool:
    """A change that can be seen: some pixels moved by more than 3 of 255; with `area` (what was marked, a mask) at least `share` of it."""
    if after is None or after.shape != before.shape:
        return False
    moved = np.abs(np.asarray(after[..., :3], np.float32) - np.asarray(before[..., :3], np.float32)).max(-1) > 3.0 / 255.0
    if area is not None:
        moved &= area > 0
        return int(moved.sum()) >= max(8, share * int((area > 0).sum()))
    return int(moved.sum()) >= 8


TINT_NEUTRAL = 4.0            # Remove tint: a picked colour with less colour in it than this (Lab chroma) has no tint to take out


TINT = dict(
    off=(3.5, 6.0),         # how far (Lab) a place's colour may lie beside the line from the page's paper to the tint: still the tint, no longer the tint
    off_more=0.05,          # ... and this much more per unit of tint (a tint turns a little as it gets stronger)
    off_all=0.35,           # ... with Keep strong colour off: that hue (some 20 degrees to either side) at any strength
    dark=(9.0, 17.0),       # ... and how much darker than paper with that much tint
    weak=(1.5, 3.5),        # less colour than this beyond the paper's own: nothing to take out
    strong=(1.15, 3.0, 0.25, 4.0),      # clearly stronger than the tint: more than 1.15 x + 3, wholly so 0.25 x + 4 further on
    brown=(0.6, 1.06, 1.0, 0.10, 1.5),  # a page with no clean paper at all is that tint all over: the first limit x 0.6, and closer limits for `strong`
    pale=(62.0, 48.0),      # found in a mark by itself: a tint is at least this light, with at most this much colour
)


def _tint_ground(rgb, W):
    """The flat colours (Lab) with linework and lettering left out, and how sure they are (0..1)."""
    pic = np.ascontiguousarray(rgb[..., :3], np.float32)
    free = 1.0 - cv2.dilate(_stain_line_mask(pic, W), np.ones((3, 3), np.uint8)).astype(np.float32)
    sg = max(1.2, 0.0022 * W)
    den = cv2.GaussianBlur(free, (0, 0), sg)
    g = cv2.GaussianBlur(pic * free[..., None], (0, 0), sg) / np.maximum(den, 1e-3)[..., None]
    return cv2.cvtColor(np.clip(g, 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB), den


def _tint_paper(f):
    """(the page's own clean paper (Lab), or plain white paper when the page shows none; does it show any?)"""
    own = _page_paper_now(f)
    return (np.array([95.0, 0.0, 0.0], np.float32), False) if own is None else (np.asarray(own, np.float32), True)


def find_tint(f, box=None, area=None):
    """v0.37.67 ('remove the color tint predominantly captured in the box but nothing else'): the tint that covers most of the mark, (r, g, b) 0..255, or None. Pale, coloured
    and flat: lines, lettering, clean paper and strong printed colour do not count. `area` (a page-size mask): the stroke or outline inside the box."""
    f = np.ascontiguousarray(_as_float(f)[0], np.float32)
    H, W = f.shape[:2]
    x0, y0, x1, y1 = (0, 0, W, H) if box is None else (_box_px(box, H, W) or (0, 0, 0, 0))
    if x1 - x0 < 3 or y1 - y0 < 3:
        return None
    paper = _tint_paper(f)[0]
    lab, den = _tint_ground(f[y0:y1, x0:x1], W)
    k = max(1, int(np.sqrt(lab.shape[0] * lab.shape[1] / 60000.0)))
    use = den[::k, ::k] > 0.3
    if area is not None:
        use &= np.asarray(area)[y0:y1, x0:x1][::k, ::k] > 0
    q = lab[::k, ::k][use]
    n_all = len(q)
    c = np.hypot(q[:, 1], q[:, 2])
    q = q[(q[:, 0] > TINT["pale"][0]) & (c < TINT["pale"][1]) & (c >= TINT_NEUTRAL) & (np.hypot(q[:, 1] - paper[1], q[:, 2] - paper[2]) > 4.0)]
    if len(q) < max(12, 0.02 * n_all):
        return None
    # the hue most of it has, then the strength of that
    d = q[:, 1:] - paper[1:]
    r = np.hypot(d[:, 0], d[:, 1])
    ang = np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 360.0
    hist = np.bincount((ang / 5.0).astype(int) % 72, minlength=72).astype(np.float32)
    hist = sum(np.roll(hist, n) for n in (-2, -1, 0, 1, 2))
    mid = 5.0 * int(np.argmax(hist)) + 2.5
    near = np.abs((ang - mid + 180.0) % 360.0 - 180.0) < 15.0
    s = q[near][r[near] >= np.percentile(r[near], 50)]                       # (its stronger half: the weaker places lie on the way to it)
    rgb = cv2.cvtColor(np.median(s, axis=0).astype(np.float32).reshape(1, 1, 3), cv2.COLOR_LAB2RGB)[0, 0]
    return tuple(int(round(float(v) * 255)) for v in np.clip(rgb, 0, 1))


def remove_tint(f, rgb=None, box=None, amount=1.0, keep_strong=True):
    """v0.37.60 ('would we benefit from a color removal option? For example, something like removal of yellow tint'): a tint is taken out inside `box` (page fractions; None = the
    whole page): the picked colour (`rgb`, 0..255), or with None the one that covers most of the box (find_tint). `amount` (0..1): how much of it.
    v0.37.67 ('remove the color tint predominantly captured in the box but nothing else'): only a place that IS that tint on paper changes: its colour lies on the way from
    the page's own paper to the tint and it is as light as paper with that much tint. It goes back to the paper, the darkness of the tint too. (Before, every colour within
    some 50 degrees of hue lost its share: skin, gold and yellow-green as well; and the paper stayed grey.) `keep_strong`: colour clearly stronger than the tint is print
    and stays; off: that hue goes at any strength. Returns (image float32, share of the marked place that changed, why nothing did)."""
    f = np.ascontiguousarray(_as_float(f)[0], np.float32)
    H, W = f.shape[:2]
    x0, y0, x1, y1 = (0, 0, W, H) if box is None else (_box_px(box, H, W) or (0, 0, 0, 0))
    if x1 - x0 < 3 or y1 - y0 < 3:
        return f, 0.0, "Mark a little more than that."
    if rgb is None:
        rgb = find_tint(f, box)
        if rgb is None:
            return f, 0.0, "No pale tint stands out there. Hold Alt and click the colour to take out, then mark again."
    c = cv2.cvtColor((np.array([[rgb[:3]]], np.float32) / 255.0), cv2.COLOR_RGB2LAB)[0, 0]
    if float(np.hypot(c[1], c[2])) < TINT_NEUTRAL:
        return f, 0.0, "That colour is grey, black or white: there is no tint in it. Pick a spot where the tint shows."
    paper, clean = _tint_paper(f)
    way = c[1:] - paper[1:]
    ct = float(np.hypot(way[0], way[1]))
    if ct < TINT_NEUTRAL:                                                                    # the page's own cream was picked: down to neutral
        paper = np.array([paper[0], 0.0, 0.0], np.float32)
        way = c[1:]
        ct = float(np.hypot(way[0], way[1]))
    u = way / ct
    pad = int(max(8, 0.01 * W))
    X0, Y0, X1, Y1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)
    pic = np.ascontiguousarray(f[Y0:Y1, X0:X1, :3])
    lab = cv2.cvtColor(pic, cv2.COLOR_RGB2LAB)
    ground, den = _tint_ground(pic, W)
    even = cv2.GaussianBlur(lab, (0, 0), max(0.8, 1.2 * max(H, W) / 1800.0))         # (the hue of a single grainy pixel says little)
    drop = float(np.clip((paper[0] - c[0]) / ct, 0.0, 1.0))                                  # how much darker the tint is, per unit of its colour

    B = TINT["brown"]
    near, st = (1.0, TINT["strong"]) if clean else (B[0], B[1:])

    def is_tint(g, loose, more_strong=1.0):
        """How surely these colours are paper with that tint on it."""
        a, b = g[..., 1] - paper[1], g[..., 2] - paper[2]
        t, off = a * u[0] + b * u[1], np.abs(a * u[1] - b * u[0])
        more = (TINT["off_more"] if keep_strong else TINT["off_all"]) * np.maximum(t, 0.0)
        w = 1.0 - np.clip((off - near * loose * TINT["off"][0] - more) / (near * (TINT["off"][1] - TINT["off"][0])), 0, 1)
        if keep_strong:
            w = w * np.clip(1.0 - (t - more_strong * (st[0] * ct + st[1])) / (st[2] * ct + st[3]), 0, 1)
        return t, w

    t, w = is_tint(ground, 1.0)
    under = paper[0] - drop * np.maximum(t, 0.0) - ground[..., 0]                            # darker than paper with that much tint: print
    w = w * (1.0 - np.clip((under - TINT["dark"][0]) / (TINT["dark"][1] - TINT["dark"][0]), 0, 1)) if keep_strong else w
    w = w * np.clip((t - TINT["weak"][0]) / (TINT["weak"][1] - TINT["weak"][0]), 0, 1) * np.clip(den / 0.15, 0, 1)
    w = w * np.clip(is_tint(even, 2.0, 1.25)[1] + np.clip((45.0 - even[..., 0]) / 15.0, 0, 1), 0, 1)     # (a spot of another colour in it stays; grey rims of the lettering go along)
    light = np.clip((lab[..., 0] - 14.0) / 40.0, 0, 1)                                        # black ink keeps its weight
    w = w * float(np.clip(amount, 0.0, 1.0))
    if box is not None:                                                                      # a soft edge, never past the box
        m = np.zeros(w.shape, np.float32)
        m[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] = 1.0
        w = w * cv2.GaussianBlur(m, (0, 0), 1.5) * m
    along = np.maximum((lab[..., 1] - paper[1]) * u[0] + (lab[..., 2] - paper[2]) * u[1], 0.0)
    new = lab.copy()
    new[..., 1] -= along * w * u[0]
    new[..., 2] -= along * w * u[1]
    new[..., 0] = np.maximum(lab[..., 0], np.minimum(lab[..., 0] + drop * np.maximum(t, 0.0) * w * light, 100.0))
    new = np.clip(cv2.cvtColor(new, cv2.COLOR_LAB2RGB), 0, 1)
    res = f.copy()
    part = res[Y0:Y1, X0:X1]
    part[..., :3] = np.where((w > 0.01)[..., None], new, part[..., :3])
    moved = np.abs(res[y0:y1, x0:x1, :3] - f[y0:y1, x0:x1, :3]).max(-1) > 3.0 / 255.0
    share = float(moved.mean())
    return res, share, "" if share > 0 else ("There is none of that colour there" + (", or it is much stronger than the picked one: untick 'Keep strong colour'." if keep_strong else "."))


def _soft_box(H, W, box, soft=4.0):
    bx = _box_px(box, H, W)
    if bx is None:
        return None, None
    x0, y0, x1, y1 = bx
    m = np.zeros((H, W), np.float32)
    m[y0:y1, x0:x1] = 1.0
    return cv2.GaussianBlur(m, (0, 0), soft) * m, bx                       # (never past the box)


def _grounds(pic, W, groups=5):
    """The flat colours of a piece of a page, linework and lettering left out: (Lab colours, their shares largest first, the smoothed colours, how sure)."""
    k = min(1.0, 420.0 / max(pic.shape[:2]))
    h, w = max(8, int(round(pic.shape[0] * k))), max(8, int(round(pic.shape[1] * k)))
    free = 1.0 - cv2.dilate(_stain_line_mask(pic, W), np.ones((3, 3), np.uint8)).astype(np.float32)
    sg = max(1.2, 0.004 * W * k)
    den = cv2.GaussianBlur(cv2.resize(free, (w, h), interpolation=cv2.INTER_AREA), (0, 0), sg)
    num = cv2.GaussianBlur(cv2.resize(pic * free[..., None], (w, h), interpolation=cv2.INTER_AREA), (0, 0), sg)
    field = np.clip(num / np.maximum(den, 1e-3)[..., None], 0.004, 1.0).astype(np.float32)
    return field, den > 0.12, groups


def _group(lab, groups):
    cv2.setRNGSeed(7)
    k = int(min(groups, max(1, len(lab) // 30)))
    _c, lb, _cen = cv2.kmeans(lab.astype(np.float32), k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 25, 0.5), 2, cv2.KMEANS_PP_CENTERS)
    lb = lb.ravel()
    got = sorted(((float((lb == i).mean()), np.median(lab[lb == i], axis=0)) for i in range(k) if (lb == i).any()), key=lambda v: -v[0])
    return got


def _insist_ground(f, box):
    """The main flat colour of the mark is brought to the colour round it; where that is the same already, pale paper goes to the page's paper or white."""
    H, W = f.shape[:2]
    bx = _box_px(box, H, W)
    if bx is None or bx[2] - bx[0] < 6 or bx[3] - bx[1] < 6:
        return None, "Mark a little more than that."
    x0, y0, x1, y1 = bx
    pad = int(max(0.4 * max(x1 - x0, y1 - y0), 0.02 * W, 10))
    X0, Y0, X1, Y1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)
    pic = np.ascontiguousarray(f[Y0:Y1, X0:X1, :3], np.float32)
    field, ok, _n = _grounds(pic, W)
    h, w = field.shape[:2]
    sy, sx = h / float(pic.shape[0]), w / float(pic.shape[1])
    inbox = np.zeros((h, w), bool)
    inbox[int((y0 - Y0) * sy):int(math.ceil((y1 - Y0) * sy)), int((x0 - X0) * sx):int(math.ceil((x1 - X0) * sx))] = True
    lab = cv2.cvtColor(field, cv2.COLOR_RGB2LAB)
    if int((ok & inbox).sum()) < 30:
        return None, "There are only black lines there."
    have = _group(lab[ok & inbox], 5)[0][1]
    near = [(sh, c) for sh, c in (_group(lab[ok & ~inbox], 6) if int((ok & ~inbox).sum()) >= 60 else [])
            if sh >= 0.12 and np.linalg.norm(c - have) >= 3.0 and np.hypot(*(c - have)[1:]) <= 32.0 and -4.0 <= c[0] - have[0] <= 30.0]
    want, how = (max(near, key=lambda v: v[0])[1], "the colour round it") if near else (None, "")
    if want is None and have[0] >= 58.0 and np.hypot(have[1], have[2]) <= 48.0:
        want, how = np.array(BARE_WHITE, np.float32), "white"
        if np.linalg.norm(want - have) < 3.0:
            want = None
    if want is None:
        return None, "That is the same colour as everything round it."
    rgb1 = lambda c: cv2.cvtColor(np.asarray(c, np.float32).reshape(1, 1, 3), cv2.COLOR_LAB2RGB)[0, 0]
    d = lab - have
    ease = lambda v, lim: np.clip((lim[1] - v) / (lim[1] - lim[0]), 0, 1)
    m = (ease(np.hypot(d[..., 1], d[..., 2]), (12.0, 18.0)) * ease(np.abs(d[..., 0]), (13.0, 19.0)) * ok * inbox).astype(np.float32)
    edge = cv2.distanceTransform(np.pad(inbox.astype(np.uint8), 1), cv2.DIST_L2, 3)[1:-1, 1:-1]
    m = cv2.GaussianBlur(m, (0, 0), 1.0) * np.clip(edge / max(1.5, 0.02 * min(h, w)), 0, 1)
    gain = np.exp(m[..., None] * np.log(np.maximum(rgb1(want), 0.02) / np.maximum(field, 0.02))).astype(np.float32)
    gain = cv2.resize(gain, (pic.shape[1], pic.shape[0]), interpolation=cv2.INTER_LINEAR)
    res = f.copy()
    sl = (slice(y0, y1), slice(x0, x1))
    inner = (slice(y0 - Y0, y1 - Y0), slice(x0 - X0, x1 - X0))
    dark = np.clip((pic[inner] @ LUMA - 0.06) / 0.12, 0, 1)[..., None]     # black ink stays black
    res[sl][..., :3] = np.clip(pic[inner] * (1.0 + (gain[inner] - 1.0) * dark), 0, 1)
    return res, "Nothing there looked like a stain, so the marked colour was brought to %s." % how


def _on_any_ground(fn, f, box):
    """`fn` (a lettering tool made for a light box) on lettering that stands on a mid or dark ground: the ground is made light for it, and back after."""
    H, W = f.shape[:2]
    bx = _box_px(box, H, W)
    if bx is None:
        return None
    x0, y0, x1, y1 = bx
    part = np.ascontiguousarray(f[y0:y1, x0:x1, :3], np.float32)
    ground = np.maximum(np.percentile(part.reshape(-1, 3), 75, axis=0), 0.02).astype(np.float32)
    mid = float(np.median(part @ LUMA))
    tries = []
    if mid > 0.12:                                                        # dark letters on a colour
        tries.append((lambda v: np.clip(v / ground * 0.96, 0, 1), lambda v: np.clip(v / 0.96 * ground, 0, 1)))
    if mid < 0.6:                                                         # light letters on a dark colour: as its negative
        lo = np.percentile(part.reshape(-1, 3), 25, axis=0).astype(np.float32)
        tries.append((lambda v: np.clip(1 - (v - lo) / np.maximum(1 - lo, 0.05), 0, 1), lambda v: np.clip((1 - v) * np.maximum(1 - lo, 0.05) + lo, 0, 1)))
    if mid < 0.35:
        tries.reverse()
    for to, back in tries:
        g = f.copy()
        g[..., :3] = 0.96
        g[y0:y1, x0:x1, :3] = to(part)
        out, n = fn(g)
        if n and seen(g, out):
            res = f.copy()
            moved = np.abs(out[y0:y1, x0:x1, :3] - g[y0:y1, x0:x1, :3]).max(-1) > 0.002
            res[y0:y1, x0:x1, :3] = np.where(moved[..., None], back(np.asarray(out[y0:y1, x0:x1, :3], np.float32)), part)
            if seen(f, res):
                return res
    return None


def _bolder(f, box, s):
    """Every stroke in the box that stands out from the ground round it, dark on light or light on dark, made stronger and a little thicker."""
    m, bx = _soft_box(f.shape[0], f.shape[1], box, 1.5)
    if m is None:
        return None
    y, x = slice(bx[1], bx[3]), slice(bx[0], bx[2])
    part = np.ascontiguousarray(f[y, x, :3])
    Y = part @ LUMA
    k = max(15, int(0.05 * f.shape[1])) | 1
    k = min(k, max(3, (min(Y.shape) - 1) | 1))
    ground = cv2.medianBlur(to_u8(Y), min(k, 255)).astype(np.float32) / 255.0
    dark, light = np.clip((ground - Y - 0.12) / 0.15, 0, 1), np.clip((Y - ground - 0.12) / 0.15, 0, 1)
    if max(float((dark > 0.5).mean()), float((light > 0.5).mean())) < 0.004:
        return None
    up = float((light > 0.5).mean()) > float((dark > 0.5).mean())
    k3 = np.ones((3, 3), np.uint8)
    w = cv2.GaussianBlur(cv2.dilate(light if up else dark, k3), (0, 0), 0.6)[..., None] * m[y, x][..., None] * min(1.0, 0.75 * s)
    grown = np.stack([(cv2.dilate if up else cv2.erode)(part[..., c], k3) for c in range(3)], -1)
    goal = grown + (1.0 - grown) * 0.35 if up else grown * 0.55
    res = f.copy()
    res[y, x, :3] = np.clip(part * (1 - w) + goal * w, 0, 1)
    return res if seen(f, res) else None


def insist(kind, f, box=None, ref=None, strength=1.0, pt=None, mask=None, tone=(0, 0), paper=None):
    """v0.37.59 ('The fix tools are used to further enhance the image'): each fix tool first works with the care it always had. When that changes nothing one can
    see, the person has still pointed at something: this does the plain version of what the tool is for, there. The care (is it really a stain, is the colour rich
    enough already) belongs to the automatic cleaning. `mask`: the brush stroke or area marked. Returns (image float32, what was done) or (None, why not)."""
    f, _b = _as_float(f)
    if f is None:
        return None, "There is no picture."
    f = np.ascontiguousarray(f, np.float32)
    H, W = f.shape[:2]
    s = float(np.clip(strength, 0.1, 3.0))
    if kind in ("fix", "tape"):
        if kind == "tape":
            out, st = fix_spot(f, box, None, orig=ref)
            if st.get("fixed_area") and seen(f, out):
                return out, "No tape line found there, so its brown colour was lifted as a stain."
        return _insist_ground(f, box)
    if kind in ("colour", "recover"):
        m, bx = _soft_box(H, W, box)
        if m is None:
            return None, "Mark a little more than that."
        y, x = slice(bx[1], bx[3]), slice(bx[0], bx[2])
        lab = cv2.cvtColor(np.ascontiguousarray(f[y, x, :3]), cv2.COLOR_RGB2LAB)
        ab = cv2.GaussianBlur(lab[..., 1:3], (0, 0), max(1.0, 1.5 * max(H, W) / 1800.0))
        C = np.hypot(ab[..., 0], ab[..., 1])
        if float((C > 4.0).mean()) < 0.01:
            return None, "There is only black, white or grey there, so there is no colour to strengthen. Add colour paints one in."
        up = np.maximum(0.30 * s * C, np.minimum(4.0 * s, C)) * np.clip((C - 3.0) / 3.0, 0, 1)
        g = (1.0 + up / np.maximum(C, 1.0) * m[y, x])[..., None]
        lab2 = lab.copy()
        lab2[..., 1:3] = lab[..., 1:3] * g
        res = f.copy()
        res[y, x, :3] = np.clip(cv2.cvtColor(lab2, cv2.COLOR_LAB2RGB), 0, 1)
        return (res, "The colour there was rich already; it was made stronger still.") if seen(f, res) else (None, "The colour there cannot get any stronger.")
    if kind == "pen":
        for k in (1.7, 2.6):
            out, n = remove_pen_marks(f, box, s * k, strict=False)
            if n and seen(f, out):
                return out, "A faint mark was found there and filled in from round it."
        if mask is not None and 0 < int((mask > 0).sum()) <= 0.08 * H * W:
            res8 = cv2.inpaint(to_u8(f), (mask > 0).astype(np.uint8), 3, cv2.INPAINT_TELEA)
            return res8.astype(np.float32) / 255.0, "What you painted over was filled in from round it."
        return None, "There is no line there that stands out. Paint over the mark itself with the brush."
    if kind in ("spots", "whitedots"):
        for k in (1.7, 3.0):
            out, n = (f, 0) if kind == "whitedots" else remove_specks(f, box, min(3.0, s * k))
            out, n2 = fill_white_dots(out, box, {"max_diam": WHITE_DOT_PARAMS["max_diam"] * s * k})
            if (n or n2) and seen(f, out):
                return out, "%d fainter or bigger spot(s) taken out." % (int(n) + int(n2))
        return None, "Nothing there stands out as a spot."
    if kind in ("bold", "text"):
        fn = (lambda g: strengthen_lettering(g, box, max(s, 0.6))) if kind == "bold" else (lambda g: clean_text_box(g, box))
        out = _on_any_ground(fn, f, box)
        if out is None and kind == "bold":
            out = _bolder(f, box, s)
        return (out, "Lettering made bolder, whatever its size or ground." if kind == "bold" else "Lettering on a coloured ground cleaned; the ground kept its colour.") if out is not None else (
            None, "No lettering found there. Mark whole lines of words.")
    if kind == "keepcol":
        if ref is None or ref.shape != f.shape:
            return None, "The original scan of this page is not at hand."
        out, n = keep_region(_as_float(ref)[0], f, box)
        return (out, "The colour of the original scan was put back there.") if n and seen(f, out) else (None, "It has the colour of the original scan already.")
    if kind == "setblack":
        lab = cv2.cvtColor(np.ascontiguousarray(cv2.GaussianBlur(f[..., :3], (0, 0), 1.0)), cv2.COLOR_RGB2LAB)
        if box is not None:
            pt = ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)
        cx, cy = int(np.clip(pt[0], 0, 1) * (W - 1)), int(np.clip(pt[1], 0, 1) * (H - 1))
        c = np.median(lab[max(0, cy - 3):cy + 4, max(0, cx - 3):cx + 4].reshape(-1, 3), axis=0)
        if c[0] < 5.0:
            return None, "That spot is black already."
        d = np.linalg.norm((lab - c) * (0.7, 1.0, 1.0), axis=-1)
        like = (d < 15.0).astype(np.uint8)
        like[max(0, cy - 3):cy + 4, max(0, cx - 3):cx + 4] = 1
        _n, lbl = cv2.connectedComponents(like, connectivity=4)
        m = cv2.GaussianBlur(cv2.dilate((lbl == lbl[cy, cx]).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32), (0, 0), 0.8)[..., None]
        res = f.copy()
        res[..., :3] = f[..., :3] * (1.0 - 0.97 * m)
        return res, "That spot was not dark; the whole patch of that colour was turned black."
    if kind == "tone":
        c, l = float(tone[0]) / 100.0, float(tone[1]) / 100.0
        lab = cv2.cvtColor(np.ascontiguousarray(f[..., :3]), cv2.COLOR_RGB2LAB)
        L = lab[..., 0]
        want = np.clip(L + 60.0 * l + 1.6 * c * (L - 50.0), 0, 100)
        w = 1.0 if mask is None else cv2.GaussianBlur((mask > 0).astype(np.float32), (0, 0), 1.5)
        lab[..., 0] = L + (want - L) * w
        res = f.copy()
        res[..., :3] = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1)
        res = np.where(np.abs(lab[..., 0:1] - L[..., None]) > 1e-3, res, f) if f.shape[2] == 3 else res
        return (res, "There is only paper or black there; it was changed too.") if seen(f, res) else (None, "It is as light or dark as it can get.")
    if kind == "eraser":
        out, n, _p = erase_strokes(f, [], 0.0, paper=paper, guard=False, mask=mask)
        if n:
            w = ink_weight(f)[..., None]
            out = out * (1 - w) + f * w
        return (out, "Printed colour erased to the paper colour; the black lines stay.") if n and seen(f, out) else (
            None, "There are only black lines there. Untick 'Leave black lines alone' to erase them too." if n and seen(f, erase_strokes(
                f, [], 0.0, paper=paper, guard=False, mask=mask)[0]) else "That is the paper colour already.")
    if kind == "repair":
        return None, "No crease or tear line there. Switch to Brush and paint over it."
    return None, ""


def repair_strokes(out: np.ndarray, strokes, width: float):
    """Standard repair of a crease, scratch, tear line or small hole: only the pixels under the marked stroke are
    replaced, filled in from the colours and lines right around them (nothing is drawn that is not already there).
    `strokes` = list of polylines of (x, y) fractions of the page; `width` = brush width as a fraction of the page
    width. Returns (image, repaired pixel count)."""
    H, W = out.shape[:2]
    mask = np.zeros((H, W), np.uint8)
    wpx = max(3, int(round(width * W)))
    for pts in strokes:
        p = np.array([[x * W, y * H] for x, y in pts], np.float32)
        if len(p) == 1:
            cv2.circle(mask, (int(p[0][0]), int(p[0][1])), wpx // 2, 255, -1)
        else:
            cv2.polylines(mask, [p.astype(np.int32).reshape(-1, 1, 2)], False, 255, wpx, cv2.LINE_AA)
    area = int((mask > 0).sum())
    if area == 0 or area > 0.08 * H * W:
        return out, 0                                                   # too much to fill in without inventing art
    img8 = (np.clip(out, 0, 1) * 255).astype(np.uint8)
    res8 = cv2.inpaint(img8, mask, 2, cv2.INPAINT_NS)
    soft = cv2.GaussianBlur((mask > 0).astype(np.float32), (0, 0), 1.0)[..., None]
    res = out + (res8.astype(np.float32) / 255.0 - out) * soft
    return res.astype(out.dtype), area


POLY_SOFT = 1.5          # the edge of a free-form area is softened by this (px), so no seam shows
POLY_PAD = 0.15          # a box tool used with a free-form area works on the box round it, widened by this share of its size (at least 8 px)


# --------------------------------------------------------------------------- #
# v0.36.83: the new toolbar - free-form areas, strength, crease finding, contrast / light
# --------------------------------------------------------------------------- #


def poly_rings(poly):
    """v0.37.27: an area is one outline ((x, y) points) or, from Fill area, a list of outlines - the area's edge and its holes. Returns the list."""
    if not poly:
        return []
    if isinstance(poly[0][0], (list, tuple)):
        return [r for r in poly if len(r) >= 3]
    return [poly]


def poly_first(poly):
    """The first point of an area's outline (one outline or Fill area's list of them)."""
    r = poly_rings(poly)
    return tuple(r[0][0]) if r else (0.0, 0.0)


def poly_centre(poly):
    """The middle of an area's (outer) outline."""
    r = poly_rings(poly)
    if not r:
        return (0.5, 0.5)
    return (sum(float(p[0]) for p in r[0]) / len(r[0]), sum(float(p[1]) for p in r[0]) / len(r[0]))


def poly_mask(shape, poly):
    """The pixels inside a free-form outline (`poly`: (x, y) page fractions, closed). Returns a uint8 mask 0 / 255 (all 0 when it has
    fewer than 3 points). v0.37.27: `poly` may also be Fill area's list of outlines; they are filled together, so its holes stay out."""
    H, W = shape[:2]
    mask = np.zeros((H, W), np.uint8)
    ps = []
    for ring in poly_rings(poly):
        p = np.array([[float(x) * W, float(y) * H] for x, y in ring], np.float32)
        if len(p) >= 3:
            ps.append(np.round(p).astype(np.int32).reshape(-1, 1, 2))
    if ps:
        cv2.fillPoly(mask, ps, 255, cv2.LINE_AA)
    return mask


FILL_INK = 110         # v0.37.27 Fill area: grey (0..255) below this is black ink - a wall the area stops at ...
FILL_INK_CHROMA = 28   # ... when it is nearly grey (a dark red, blue or green is a colour) ...
FILL_BLACK = 40        # ... or when it is darker than this whatever its colour
FILL_GAP = 2           # ... thickened by this (px) first, so breaks in a line up to about twice this wide are closed
FILL_SMOOTH = 1.6      # the printing dots are blurred away (sigma, px) before colours are compared
FILL_SPECK = 40        # a hole in the area with at most this many dark pixels (a speck, dust, a stain) is part of the area; more is drawn art
FILL_TOL = 12.0        # how far (Lab units) a colour may be from the clicked one and still count as the same area (the Colour match slider)


def fill_area_any(rgb, x: float, y: float, tol: float, cache=None):
    """v0.37.59: Fill area as a person means it. On printed dots the one dot (or the gap between dots) under the click was the whole area; on solid black, or a
    hair beside the area on its outline, there was none. Dots are looked at as the colour they make; a solid black shape is an area; a click on a thin line
    takes the area next to it. Returns fill_area's mask, or None."""
    m = fill_area(rgb, x, y, tol=tol, cache=cache)
    H, W = rgb.shape[:2]
    small = max(150, int(0.0004 * H * W))
    if m is not None and int((m > 0).sum()) >= small:
        return m
    f = np.asarray(rgb[..., :3], np.float32) / (255.0 if rgb.dtype == np.uint8 else 1.0)
    cx, cy = int(np.clip(x, 0, 1) * (W - 1)), int(np.clip(y, 0, 1) * (H - 1))
    u8 = np.ascontiguousarray(to_u8(f))
    g, lab8 = cv2.cvtColor(u8, cv2.COLOR_RGB2GRAY), cv2.cvtColor(u8, cv2.COLOR_RGB2LAB).astype(np.int16)
    dark = (((g < FILL_INK) & (np.hypot(lab8[..., 1] - 128, lab8[..., 2] - 128) < FILL_INK_CHROMA)) | (g < FILL_BLACK)).astype(np.uint8)       # (black ink as fill_area sees it)
    if dark[cy, cx]:
        thick = max(6.0, 0.006 * W)
        solid = (cv2.distanceTransform(np.pad(dark, 1), cv2.DIST_L2, 3)[1:-1, 1:-1] >= thick).astype(np.uint8)
        r = int(2 * thick)
        if solid[max(0, cy - r):cy + r + 1, max(0, cx - r):cx + r + 1].any():      # a black shape, not a line
            k = 2 * int(thick) + 1
            shape = cv2.dilate(solid, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) & dark
            _n, lbl = cv2.connectedComponents(shape, connectivity=4)
            near = lbl[max(0, cy - r):cy + r + 1, max(0, cx - r):cx + r + 1]
            if near.any():
                return (lbl == np.bincount(near[near > 0]).argmax()).astype(np.uint8) * 255
        r = max(3, int(0.012 * W))                                         # a thin line: the open spot nearest to the click
        win = dark[max(0, cy - r):cy + r + 1, max(0, cx - r):cx + r + 1]
        ys, xs = np.nonzero(win == 0)
        if not len(ys):
            return m
        i = int(np.argmin((ys + max(0, cy - r) - cy) ** 2 + (xs + max(0, cx - r) - cx) ** 2))
        cy, cx = int(ys[i]) + max(0, cy - r), int(xs[i]) + max(0, cx - r)
        m2 = fill_area(rgb, cx / float(W - 1), cy / float(H - 1), tol=tol)
        if m2 is not None and (m is None or int((m2 > 0).sum()) > int((m > 0).sum())):
            m = m2
        if m is not None and int((m > 0).sum()) >= small:
            return m
    evens = cache.setdefault("evens", {}) if cache is not None and cache.get("of") is rgb else {}      # (kept with the rest for the next place)
    sg = max(2.0, 0.0035 * max(H, W))
    for k in (1.0, 2.0, 3.5):                                              # (coarse dots need more)
        if k not in evens:
            if "line" not in evens:
                line = _stain_line_mask(f, W) > 0
                line &= cv2.morphologyEx(line.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
                free = (~line).astype(np.float32)
                evens["line"], evens["sums"] = line, np.dstack([f * free[..., None], free])
            line = evens["line"]
            q = max(1, int(sg * k / 4.0))                                  # v0.37.62: a wide blur is made on a smaller picture (it took 15 s on a big scan)
            small_ = cv2.resize(evens["sums"], (max(1, W // q), max(1, H // q)), interpolation=cv2.INTER_AREA) if q > 1 else evens["sums"]
            small_ = cv2.GaussianBlur(small_, (0, 0), sg * k / q)
            small_ = small_[..., :3] / np.maximum(small_[..., 3:], 1e-3)
            even = cv2.resize(small_, (W, H), interpolation=cv2.INTER_LINEAR) if q > 1 else small_
            even[line] = f[line]
            evens[k] = to_u8(even)
        m2 = fill_area(evens[k], cx / float(W - 1), cy / float(H - 1), tol=tol)
        if m2 is not None and (m is None or int((m2 > 0).sum()) > int((m > 0).sum())):
            m = m2
        if m is not None and int((m > 0).sum()) >= small:
            break
    return m


def fill_area(rgb, x: float, y: float, tol: float = FILL_TOL, gap: int = FILL_GAP, not_ink=None, cache=None):
    """v0.37.27 ('perform the cleaning item within the section that is contained by black ink or is all the same contiguous color set'): the area
    round the clicked point (`x`, `y`: page fractions) like a colouring book's - it stops at black ink (with small gaps in the ink closed) and
    where the colour changes by more than `tol`. Returns a uint8 mask 0 / 255, or None when the click is on black ink.
    v0.37.29: `not_ink` (a bool mask, optional) marks pixels that are never a wall whatever their darkness (Keep colour: what Deep black ink made
    black - the dark jacket itself - is the area, not its outline).
    v0.37.62: `cache` (a dict, optional) keeps what does not depend on the click for the next one on the same picture (the area is shown before the click)."""
    a = np.asarray(rgb)
    if a.dtype != np.uint8:
        a = to_u8(a)
    a = np.ascontiguousarray(a[..., :3])
    H, W = a.shape[:2]
    px, py = int(min(max(round(x * W), 0), W - 1)), int(min(max(round(y * H), 0), H - 1))
    gap = int(max(0, gap))
    kept = cache if cache is not None and cache.get("of") is rgb and cache.get("gap") == gap and not_ink is None else None
    if kept is not None:
        ink0, ink, lab = kept["got"]
    else:
        g = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
        lab8 = cv2.cvtColor(a, cv2.COLOR_RGB2LAB).astype(np.float32)
        chroma = cv2.magnitude(lab8[..., 1] - 128, lab8[..., 2] - 128)
        ink0 = (((g < FILL_INK) & (chroma < FILL_INK_CHROMA)) | (g < FILL_BLACK)).astype(np.uint8)   # (a dark red or blue is colour, not ink)
        if not_ink is not None:
            ink0[np.asarray(not_ink, dtype=bool)] = 0
        ink = cv2.dilate(ink0, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * gap + 1, 2 * gap + 1))) if gap else ink0
        lab = None
    r = 8                                                    # a click on a line or on its thickened edge: the nearest open pixel
    y0, y1, x0, x1 = max(py - r, 0), min(py + r + 1, H), max(px - r, 0), min(px + r + 1, W)
    ys, xs = np.nonzero(ink[y0:y1, x0:x1] == 0)
    if not len(ys):
        return None
    k = int(np.argmin((ys + y0 - py) ** 2 + (xs + x0 - px) ** 2))
    sy, sx = int(ys[k] + y0), int(xs[k] + x0)
    if lab is None:
        lab = cv2.cvtColor(cv2.GaussianBlur(a, (0, 0), FILL_SMOOTH).astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
        if cache is not None and not_ink is None:
            cache.clear()
            cache.update({"of": rgb, "gap": gap, "got": (ink0, ink, lab)})
    win = lab[max(sy - 3, 0):sy + 4, max(sx - 3, 0):sx + 4].reshape(-1, 3)
    ok_win = (ink[max(sy - 3, 0):sy + 4, max(sx - 3, 0):sx + 4] == 0).reshape(-1)
    ref = np.median(win[ok_win] if ok_win.any() else win, axis=0)
    l_, a_, b_ = (cv2.subtract(p_, float(r_)) for p_, r_ in zip(cv2.split(lab), ref))
    d = cv2.magnitude(cv2.magnitude(l_, a_), b_)
    same = (d <= float(tol)) & (ink == 0)
    n, cc_ = cv2.connectedComponents(same.astype(np.uint8), connectivity=4)
    if not same[sy, sx]:
        return None
    reg = (cc_ == cc_[sy, sx]).astype(np.uint8)
    if gap:                                                  # back over the thickened rim, up to the ink itself
        grow = cv2.dilate(reg, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * gap + 3, 2 * gap + 3)))
        reg = reg | (grow & (ink0 == 0) & (d <= float(tol) * 1.5)).astype(np.uint8)
    reg = cv2.morphologyEx(reg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    # what the area surrounds and has no drawn lines in it - a stain, a speck, dust - belongs to it (the tool is meant for it); what has
    # ink in it (a character standing in the sky, the words in a balloon) stays out
    n2, lab2, st2, _c2 = cv2.connectedComponentsWithStats((reg == 0).astype(np.uint8), connectivity=4)
    if n2 > 1:
        inkn = np.bincount(lab2.ravel(), weights=ink0.ravel().astype(np.float64), minlength=n2)
        x_, y_, w_, h_ = st2[:, 0], st2[:, 1], st2[:, 2], st2[:, 3]
        inside = (x_ > 0) & (y_ > 0) & (x_ + w_ < W) & (y_ + h_ < H)
        take = inside & (inkn <= FILL_SPECK)
        take[0] = take[0] and inside[0]
        if take.any():
            reg = (reg | take[lab2].astype(np.uint8)).astype(np.uint8)
    return reg * 255


KEEPCOL_FILL_CHANGED = 12   # v0.37.29 Keep colour, Fill area: a pixel Deep black ink moved by more than this (0..255) is part of an area, not a wall


def keepcol_fill_area(before, clean, x: float, y: float, tol: float = FILL_TOL, gap: int = FILL_GAP):
    """v0.37.29 ('Keep Color ... should also have a pick tool that behaves like add color but instead restores colors within the black outlined
    border. Same rules'): Fill area for Keep colour. A dark jacket that Deep black ink turned black is black ink to the ordinary Fill area, so the
    area is found on the page as it was before that step (`before`), where it still has its colour; and whatever that step darkened is never a
    wall, so only the lines that were black already (the outlines) stop it. Returns a uint8 mask 0 / 255 or None, like fill_area."""
    b, c = np.asarray(before), np.asarray(clean)
    if b.dtype != np.uint8:
        b = to_u8(b)
    if c.dtype != np.uint8:
        c = to_u8(c)
    changed = np.abs(b[..., :3].astype(np.int16) - c[..., :3].astype(np.int16)).max(axis=-1) > KEEPCOL_FILL_CHANGED
    return fill_area(b, x, y, tol=tol, gap=gap, not_ink=changed)


def fill_rings(mask, min_area: float = 6.0):
    """Fill area's mask as outlines (page fractions): its edge and its holes (a character inside a sky), for poly_mask and the saved edit."""
    if mask is None:
        return []
    H, W = mask.shape[:2]
    cs, _h = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    rings = []
    for c in cs:
        if abs(cv2.contourArea(c)) < min_area:
            continue
        c = cv2.approxPolyDP(c, 0.7, True).reshape(-1, 2)
        if len(c) >= 3:
            rings.append([(round(float(px_) / W, 5), round(float(py_) / H, 5)) for px_, py_ in c])
    return rings


def poly_box(shape, poly):
    """The box (page fractions x0, y0, x1, y1) a box tool works on for a free-form outline: round it, widened by POLY_PAD of its size (the tool
    needs the clean colour around the area). None when the outline marks nothing."""
    mask = poly_mask(shape, poly)
    ys, xs = np.nonzero(mask)
    if not len(ys):
        return None
    H, W = shape[:2]
    pad = max(8, int(round(POLY_PAD * max(int(ys.max()) - int(ys.min()), int(xs.max()) - int(xs.min())))))
    return (max(int(xs.min()) - pad, 0) / W, max(int(ys.min()) - pad, 0) / H, min(int(xs.max()) + pad + 1, W) / W, min(int(ys.max()) + pad + 1, H) / H)


def limit_to_poly(before: np.ndarray, after: np.ndarray, poly):
    """v0.36.83 ('When using free form it will be hard to be exact. It should take it to mean we are doing work in the selected area'): a tool has
    worked on the box round a free-form outline (`after`); the page takes its result inside the outline only (a fence, not a stencil: inside it the
    tool itself decides what to change), with a soft edge (POLY_SOFT). Returns (image, pixels inside; 0 when nothing inside changed)."""
    if after is None or after.shape != before.shape:
        return before, 0
    mask = poly_mask(before.shape, poly)
    area = int((mask > 0).sum())
    if not area:
        return before, 0
    w = np.clip(cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), POLY_SOFT), 0.0, 1.0)
    before = np.asarray(before, np.float32)
    out = before + (np.asarray(after, np.float32) - before) * w[..., None]
    changed = int((np.abs(out - before).max(axis=-1) > 0.002).sum())
    return out.astype(np.float32), (area if changed else 0)


def blend_amount(before: np.ndarray, after: np.ndarray, pct: float):
    """v0.36.83, the toolbar's Strength on a tool whose result is all or nothing (Stain, Keep colour, True black, Clean text): `pct` (100 = the
    tool's full result, as before) of the change is kept. Returns the image (float32)."""
    k = float(np.clip(pct, 0.0, 100.0)) / 100.0
    before = np.asarray(before, np.float32)
    return (before + (np.asarray(after, np.float32) - before) * k).astype(np.float32)


CREASE_FIND = dict(
    light=0.07,      # a crack lighter than the colour around it by this much (luma, 0..1) ...
    dark=0.05,       # ... or a fold shadow darker by this much ...
    shadow_max=0.20, # ... but not by more than this (that is drawn ink)
    ink_luma=0.30,   # a pixel this dark is ink, never a crease
    reach=0.006,     # the crease is thinner than this share of the page's short side (the 'around' is read this far)
    min_len=0.012,   # a crease is a line at least this long (share of the short side); a dot or a blob is not
    elong=3.0,       # ... and this many times longer than wide
)


def find_crease_mask(f: np.ndarray, area, sens: float = 1.0):
    """v0.36.83 ('For tear/crease, I would like to use the free-form selector and basically tell it to fix the tear/crease in the area I selected'):
    the crease and tear lines inside `area` (uint8 mask 0 / 255, page size). A crease is a thin LINE that is lighter than the colour on either side of
    it (ink cracked off: the paper shows) or a little darker (a fold's shadow) - not black (drawn ink is never taken) and not a dot or a blob.
    `sens` (1 = as made; the toolbar's Strength) takes fainter lines when higher. Returns a uint8 mask 0 / 255 (page size)."""
    P = CREASE_FIND
    sens = float(np.clip(sens, 0.3, 3.0))
    H, W = f.shape[:2]
    area = (np.asarray(area) > 0).astype(np.uint8)
    out_mask = np.zeros((H, W), np.uint8)
    ys, xs = np.nonzero(area)
    if not len(ys):
        return out_mask
    s = min(H, W)
    r = max(2, int(round(P["reach"] * s)))
    y0, y1, x0, x1 = max(int(ys.min()) - 2 * r, 0), min(int(ys.max()) + 2 * r + 1, H), max(int(xs.min()) - 2 * r, 0), min(int(xs.max()) + 2 * r + 1, W)
    Y = (np.asarray(f[y0:y1, x0:x1, :3], np.float32) @ _LUMW).astype(np.float32)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    light = Y - cv2.morphologyEx(Y, cv2.MORPH_OPEN, k)              # thin and lighter than around it (white top-hat)
    dark = cv2.morphologyEx(Y, cv2.MORPH_CLOSE, k) - Y               # thin and darker than around it (black top-hat)
    cand = (light > P["light"] / sens) | ((dark > P["dark"] / sens) & (dark < P["shadow_max"]) & (Y > P["ink_luma"]))
    cand &= area[y0:y1, x0:x1] > 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=8)
    min_len = max(6, int(round(P["min_len"] * s / math.sqrt(sens))))
    keep = np.zeros(n, bool)
    for i in range(1, n):
        comp = (lab == i).astype(np.uint8)
        cnts, _h = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            continue
        (_cx, _cy), (rw, rh), _a = cv2.minAreaRect(max(cnts, key=len))
        ln, wd = max(rw, rh), max(min(rw, rh), 1.0)
        keep[i] = ln >= min_len and ln / wd >= P["elong"]
    m = keep[lab]
    out_mask[y0:y1, x0:x1] = cv2.dilate(m.astype(np.uint8) * 255, np.ones((3, 3), np.uint8))
    return out_mask


def repair_area(out: np.ndarray, poly, sens: float = 1.0):
    """v0.36.83, Repair > Tear / crease with a free-form outline: the crease and tear lines found inside it (find_crease_mask) are filled in from
    the colour and lines on either side, as a painted repair is (cv2.inpaint); everything else stays. Returns (image, repaired pixel count)."""
    H, W = out.shape[:2]
    area = poly_mask(out.shape, poly)
    if not area.any() or (area > 0).sum() > 0.5 * H * W:
        return out, 0
    f = np.asarray(out, np.float32)
    if out.dtype == np.uint8:
        f = f / 255.0
    mask = find_crease_mask(f, area, sens)
    n = int((mask > 0).sum())
    if n == 0 or n > 0.08 * H * W:
        return out, 0
    ys, xs = np.nonzero(mask)
    pad = 12
    y0, y1, x0, x1 = max(int(ys.min()) - pad, 0), min(int(ys.max()) + pad + 1, H), max(int(xs.min()) - pad, 0), min(int(xs.max()) + pad + 1, W)
    img8 = (np.clip(f[y0:y1, x0:x1, :3], 0, 1) * 255).astype(np.uint8)
    res8 = cv2.inpaint(img8, mask[y0:y1, x0:x1], 3, cv2.INPAINT_NS)
    soft = cv2.GaussianBlur((mask[y0:y1, x0:x1] > 0).astype(np.float32), (0, 0), 1.0)[..., None]
    res = f.copy()
    res[y0:y1, x0:x1, :3] = f[y0:y1, x0:x1, :3] + (res8.astype(np.float32) / 255.0 - f[y0:y1, x0:x1, :3]) * soft
    return res.astype(np.float32), n


TONE_BLACK_L = 8.0       # Contrast / light: Lab L at and under which a pixel is black ink (stays black) ...
TONE_FEATHER = 0.006     # ... an area's edge fades over this share of the page's short side


def adjust_tone(out: np.ndarray, contrast: float = 0.0, light: float = 0.0, area=None, paper_L=None):
    """v0.36.83 ('Please add contrast / lightening'), Colour > Contrast / light: `contrast` and `light` from -50 to +50 (0 = no change) on the
    lightness of the page (`area` None) or inside `area` (uint8 mask 0 / 255, page size; faded in at its edge). The lightness between black ink
    (TONE_BLACK_L) and the paper (`paper_L`, else read off the page) is curved: Contrast with an S-curve (deeper darks and cleaner lights, or the
    reverse), Light with a gamma (lighter or darker overall). Both keep the two ends where they are, so the paper stays paper colour and black stays
    black; colour (Lab a, b) is kept. Returns (image float32, share of the page changed)."""
    c = float(np.clip(contrast, -50.0, 50.0)) / 100.0
    l = float(np.clip(light, -50.0, 50.0)) / 100.0
    f = np.asarray(out, np.float32)
    if out.dtype == np.uint8:
        f = f / 255.0
    if abs(c) < 1e-6 and abs(l) < 1e-6:
        return f, 0.0
    lab = cv2.cvtColor(np.ascontiguousarray(f[..., :3]), cv2.COLOR_RGB2LAB)
    L = lab[..., 0]
    if paper_L is None:
        paper_L = float(np.percentile(L[::4, ::4], 95))
    pL = max(float(paper_L), TONE_BLACK_L + 20.0)
    t = np.clip((L - TONE_BLACK_L) / (pL - TONE_BLACK_L), 0.0, 1.0)
    t2 = t + 2.0 * c * t * (1.0 - t) * (2.0 * t - 1.0)               # S-curve; 0 and 1 stay where they are
    t2 = np.clip(t2, 0.0, 1.0) ** (2.0 ** (-2.0 * l))                 # gamma: + lighter, - darker; 0 and 1 stay
    inside = (L > TONE_BLACK_L) & (L < pL)
    newL = np.where(inside, TONE_BLACK_L + t2 * (pL - TONE_BLACK_L), L)
    if area is not None:
        H, W = f.shape[:2]
        w = cv2.GaussianBlur((np.asarray(area) > 0).astype(np.float32), (0, 0), max(1.0, TONE_FEATHER * min(H, W)))
        newL = L + (newL - L) * w
    lab2 = lab.copy()
    lab2[..., 0] = newL
    res = f.copy()
    moved = newL != L                                                # v0.37.54: a pixel that keeps its lightness keeps its exact colour (the way there and back moved
    res[..., :3] = np.where(moved[..., None], np.clip(cv2.cvtColor(lab2, cv2.COLOR_LAB2RGB), 0, 1), res[..., :3])   # some by 1 of 255, also outside the area)
    return res.astype(np.float32), float((np.abs(newL - L) > 0.5).mean())


_LUMW = np.array([0.299, 0.587, 0.114], np.float32)
BRUSH_MAX_SHARE = 0.90          # one pencil / eraser stroke or area may cover at most this share of the page (v0.37.59: was a quarter: a big area did nothing)


def stroke_mask(shape, strokes, width: float):
    """The pixels under brush strokes (polylines of (x, y) page fractions, `width` = brush width as a fraction of the page width).
    Returns (uint8 mask 0 / 255, brush width in px)."""
    H, W = shape[:2]
    mask = np.zeros((H, W), np.uint8)
    wpx = max(3, int(round(width * W)))
    for pts in strokes:
        p = np.array([[x * W, y * H] for x, y in pts], np.float32)
        if len(p) == 0:
            continue
        if len(p) == 1:
            cv2.circle(mask, (int(p[0][0]), int(p[0][1])), wpx // 2, 255, -1, cv2.LINE_AA)
        else:
            cv2.polylines(mask, [p.astype(np.int32).reshape(-1, 1, 2)], False, 255, wpx, cv2.LINE_AA)
    return mask, wpx


def _mask_box(mask, pad):
    """The box round the marked pixels, widened by `pad` px (None when nothing is marked)."""
    ys, xs = np.nonzero(mask)
    if not len(ys):
        return None
    H, W = mask.shape
    return max(int(ys.min()) - pad, 0), min(int(ys.max()) + pad + 1, H), max(int(xs.min()) - pad, 0), min(int(xs.max()) + pad + 1, W)


PAINT_PAD = 1.0      # v0.36.79: a box tool painted with the brush works on the box round the stroke, widened by this many brush widths (room for the colour round it)
PAINT_SOFT = 0.7     # ... and its result is kept under the stroke only, with an edge softened by this (px)


def stroke_box(shape, strokes, width: float):
    """v0.36.79: the box (page fractions x0, y0, x1, y1) that a box tool works on when it is painted with the brush: round the strokes, widened by
    PAINT_PAD brush widths. None when the strokes mark nothing."""
    mask, wpx = stroke_mask(shape, strokes, width)
    b = _mask_box(mask, int(round(PAINT_PAD * wpx)))
    if b is None:
        return None
    H, W = shape[:2]
    y0, y1, x0, x1 = b
    return (x0 / W, y0 / H, x1 / W, y1 / H)


def limit_to_strokes(before: np.ndarray, after: np.ndarray, strokes, width: float, guard: bool = True):
    """v0.36.79 ('the editing switch': box tools painted on with the brush). A box tool has worked on the box round the strokes (`after`); only the
    painted pixels take its result, with a soft edge (PAINT_SOFT); the rest of the box stays as `before`. `guard` ('Leave black lines alone'):
    black linework under the stroke keeps its pixels too. Returns (image, painted pixel count; 0 when nothing was painted or nothing changed)."""
    if after is None or after.shape != before.shape:
        return before, 0
    mask, _wpx = stroke_mask(before.shape, strokes, width)
    area = int((mask > 0).sum())
    if not area:
        return before, 0
    w = np.clip(cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), PAINT_SOFT), 0.0, 1.0)
    if guard:
        w = w * (1.0 - ink_weight(before))
    out = before + (after - before) * w[..., None]
    changed = int((np.abs(out - before).max(axis=-1) > 0.002).sum())
    return out.astype(np.float32), (area if changed else 0)


def ink_weight(f: np.ndarray) -> np.ndarray:
    """1 on black linework (very dark pixels), fading to 0 by a mid-dark grey: what 'Leave black lines alone' keeps."""
    lum = f[..., :3] @ _LUMW
    return np.clip((0.32 - lum) / 0.12, 0.0, 1.0)


def colour_weight(f: np.ndarray) -> np.ndarray:
    """1 on printed colour (clearly saturated), 0 on paper, grey smudges and black: what the eraser leaves alone."""
    mx, mn = f[..., :3].max(axis=-1), f[..., :3].min(axis=-1)
    sat = (mx - mn) / np.maximum(mx, 1e-4)
    return np.clip((sat - 0.30) / 0.15, 0.0, 1.0) * np.clip((mx - 0.18) / 0.12, 0.0, 1.0)


def pick_colour(img: np.ndarray, pt, radius=None):
    """The colour a person sees at `pt` (x, y page fractions): the mean of a small patch, so the dots of the printing average out the
    way the eye mixes them. Very dark pixels (ink lines) in the patch are left out unless they are most of it. `img` uint8 or 0..1.
    Returns (r, g, b) 0..255."""
    H, W = img.shape[:2]
    r = int(radius) if radius else max(3, int(round(0.004 * W)))
    x, y = min(max(int(pt[0] * W), 0), W - 1), min(max(int(pt[1] * H), 0), H - 1)
    patch = img[max(y - r, 0):y + r + 1, max(x - r, 0):x + r + 1, :3].reshape(-1, 3).astype(np.float32)
    if img.dtype == np.uint8:
        patch = patch / 255.0
    light = (patch @ _LUMW) > 0.22
    if light.sum() >= 0.4 * len(patch):
        patch = patch[light]
    m = patch.mean(axis=0)
    return tuple(int(round(float(v) * 255)) for v in np.clip(m, 0, 1))


TEXTURE_DE = 9.0            # the texture at a picked spot reaches as far as its average colour stays this close (Lab)
TEXTURE_REACH = 0.12        # ... and no further from the spot than this (share of the page's long side)
TEXTURE_MIN, TEXTURE_MAX = 5, 56      # half the side of the square of it that is taken: at least, at most (px)
TEXTURE_TILE = 288          # a sheet of this size (px) is made of it, and laid over the page mirrored, so that it meets itself without a seam


def texture_patch(out: np.ndarray, pt, _stripes: bool = False):
    """v0.37.75: the largest clean square of printing texture at the picked spot (0..1 floats), without lines or another colour; None when there is no room for one.
    (`_stripes`: thin lines lie so close together that they belong to the texture, a pin-striped jacket.)"""
    H, W = out.shape[:2]
    scale = 255.0 if out.dtype == np.uint8 else 1.0
    x, y = min(max(int(pt[0] * W), 0), W - 1), min(max(int(pt[1] * H), 0), H - 1)
    sg = max(1.8, 0.0022 * max(H, W))
    r = int(max(60, TEXTURE_REACH * max(H, W)))
    X0, Y0, X1, Y1 = max(0, x - r), max(0, y - r), min(W, x + r + 1), min(H, y + r + 1)
    win = np.ascontiguousarray(out[Y0:Y1, X0:X1, :3]).astype(np.float32) / scale
    lab = cv2.cvtColor(win, cv2.COLOR_RGB2LAB)
    avg = cv2.GaussianBlur(lab, (0, 0), sg)                                                  # (the average over the dots: a line or another colour shows in it, a dot does not)
    px, py = x - X0, y - Y0
    q = int(np.ceil(sg))
    near = avg[max(0, py - q):py + q + 1, max(0, px - q):px + q + 1].reshape(-1, 3)
    same = (np.linalg.norm(avg - np.median(near, axis=0), axis=-1) < TEXTURE_DE).astype(np.uint8)
    dots = lab[..., 0] - avg[..., 0]
    spread = float(np.median(np.abs(dots[max(0, py - 3 * q):py + 3 * q + 1, max(0, px - 3 * q):px + 3 * q + 1])))
    same[cv2.GaussianBlur((dots < -max(14.0, 5.0 * spread)).astype(np.float32), (0, 0), sg) > 0.12] = 0      # (a thin line, darker than the dots are)
    if not _stripes:
        same[cv2.dilate(faint_lines(win, max(1.0, max(H, W) / 1400.0)), np.ones((3, 3), np.uint8)) > 0.5] = 0              # (a floor board, a pin stripe)
    _n, lbl = cv2.connectedComponents(same, connectivity=4)
    here = lbl[max(0, py - 2 * q):py + 2 * q + 1, max(0, px - 2 * q):px + 2 * q + 1]
    ids = np.bincount(here[here > 0]) if (here > 0).any() else None
    if ids is None:
        return None if _stripes else texture_patch(out, pt, True)
    area = np.pad((lbl == int(np.argmax(ids))).astype(np.uint8), 1)
    room = cv2.distanceTransform(area, cv2.DIST_C, 3)[1:-1, 1:-1]
    yy, xx = np.mgrid[0:room.shape[0], 0:room.shape[1]]
    score = np.minimum(room, TEXTURE_MAX) - 0.05 * np.hypot(xx - px, yy - py)                 # big, and near the spot
    cy, cx = np.unravel_index(int(np.argmax(score)), score.shape)
    h = int(min(room[cy, cx], TEXTURE_MAX)) - 1
    if h < TEXTURE_MIN:
        return None if _stripes else texture_patch(out, pt, True)
    p = win[cy - h:cy + h + 1, cx - h:cx + h + 1].copy()
    low = cv2.GaussianBlur(p, (0, 0), max(sg * 1.5, h / 3.0), borderType=cv2.BORDER_REFLECT)    # (no light or dark side: repeated it would show as tiles)
    return np.clip(p - low + p.reshape(-1, 3).mean(axis=0), 0, 1)


def texture_sheet(patch: np.ndarray, size: int = TEXTURE_TILE) -> np.ndarray:
    """A sheet (size x size) of the patch's texture: small pieces of it side by side, each chosen so that it continues its neighbours. The same patch gives the same sheet."""
    n = patch.shape[0]
    b = max(6, int(round(0.55 * n)))                                                          # a piece ...
    ov = max(2, b // 3)                                                                        # ... lies this far over the ones before it
    step = b - ov
    m = int(np.ceil((size - ov) / step)) * step + ov
    sheet = np.zeros((m, m, 3), np.float32)
    done = np.zeros((m, m), np.float32)
    fade = np.linspace(0.0, 1.0, ov + 2)[1:-1].astype(np.float32)
    for y in range(0, m - b + 1, step):
        for x in range(0, m - b + 1, step):
            if x == 0 and y == 0:
                i = j = (n - b) // 2
            else:
                mk = np.repeat(done[y:y + b, x:x + b, None], 3, axis=2)
                e = cv2.matchTemplate(patch, sheet[y:y + b, x:x + b] * mk, cv2.TM_SQDIFF, mask=mk)
                j, i = np.unravel_index(int(np.argmin(np.where(np.isfinite(e), e, np.inf))), e.shape)
            w = np.ones((b, b), np.float32)
            if x:
                w[:, :ov] *= fade[None, :]
            if y:
                w[:ov, :] *= fade[:, None]
            w = np.where(done[y:y + b, x:x + b] > 0, w, 1.0)[..., None]
            sheet[y:y + b, x:x + b] = sheet[y:y + b, x:x + b] * (1.0 - w) + patch[j:j + b, i:i + b] * w
            done[y:y + b, x:x + b] = 1.0
    return sheet[:size, :size]


def pencil_strokes(out: np.ndarray, strokes, width: float, rgb=None, src=None, guard: bool = True, mask=None, amount: float = 1.0, tex=None):
    """Pencil: paint the marked pixels. Flat (`rgb`, 0..255): one colour. Texture (`tex` = (x, y) page fractions, v0.37.75): filled with the printing texture at that
    spot and nothing else of the page. (`src` = (dx, dy): fixes made before v0.37.75; each pixel takes the pixel that far away, a clone stamp, which brought the
    drawing beside the spot along.)
    `guard`: black linework under the stroke is kept. v0.36.83 (Colour > Add colour): `mask` (uint8 0 / 255, page size) in place of strokes fills
    a box or free-form area; `amount` (0..1, the toolbar's Coverage) lays the colour on partly. Returns (image, painted pixel count)."""
    H, W = out.shape[:2]
    if mask is None:
        mask, wpx = stroke_mask(out.shape, strokes, width)
    else:
        mask = (np.asarray(mask) > 0).astype(np.uint8) * 255
    area = int((mask > 0).sum())
    if area == 0 or area > BRUSH_MAX_SHARE * H * W or (rgb is None and src is None and tex is None):
        return out, 0
    patch = texture_patch(out, tex) if tex is not None else None
    if tex is not None and patch is None:
        return out, 0
    scale = 255.0 if out.dtype == np.uint8 else 1.0
    y0, y1, x0, x1 = _mask_box(mask, 2)
    soft = cv2.GaussianBlur(mask[y0:y1, x0:x1], (0, 0), 0.7)
    ys, xs = np.nonzero(soft)
    m = soft[ys, xs].astype(np.float32) / 255.0                        # only the pixels the brush touches are worked on
    reg = out[y0:y1, x0:x1][ys, xs].astype(np.float32) / scale
    if patch is not None:
        sheet = texture_sheet(patch)
        n = sheet.shape[0]
        at = lambda v: np.where(v % (2 * n) < n, v % (2 * n), 2 * n - 1 - v % (2 * n))         # (by the place on the page: strokes side by side continue each other)
        fill = sheet[at(ys + y0), at(xs + x0)]
    elif src is not None:
        dx, dy = int(round(src[0] * W)), int(round(src[1] * H))
        fill = out[np.clip(ys + y0 + dy, 0, H - 1), np.clip(xs + x0 + dx, 0, W - 1)].astype(np.float32) / scale
    else:
        fill = np.broadcast_to(np.array(rgb[:3], np.float32) / 255.0, reg.shape)
    if guard:
        m = m * (1.0 - ink_weight(reg))
    m = m * float(np.clip(amount, 0.0, 1.0))
    new = reg + (fill - reg) * m[:, None]
    res = out.copy()
    res[y0:y1, x0:x1][ys, xs] = (new * 255.0 + 0.5).astype(np.uint8) if out.dtype == np.uint8 else new.astype(out.dtype)
    return res, area


def paper_near(f: np.ndarray, mask: np.ndarray, wpx: int, page=None):
    """The paper colour right round a stroke: the median of the light, unsaturated pixels of `f` (0..1) away from the marked ones;
    the paper of `page` (a small 0..1 copy of the page) when too little paper is near; white when there is none. Returns (r, g, b) 0..255."""
    def paper_of(img, keep=None):
        px = img.reshape(-1, 3).astype(np.float32)
        if keep is not None:
            px = px[keep.reshape(-1)]
        if not len(px):
            return None
        lum = px @ _LUMW
        mx, mn = px.max(axis=1), px.min(axis=1)
        ok = (lum > 0.6) & ((mx - mn) / np.maximum(mx, 1e-4) < 0.25)
        return np.median(px[ok], axis=0) if ok.sum() >= 50 else None
    got = paper_of(f[..., :3], cv2.dilate(mask, np.ones((5, 5), np.uint8)) == 0)
    if got is None and page is not None:
        got = paper_of(page[..., :3])
    if got is None:
        got = np.array([1.0, 1.0, 1.0], np.float32)
    return tuple(int(round(float(v) * 255)) for v in np.clip(got, 0, 1))


def erase_strokes(out: np.ndarray, strokes, width: float, paper=None, guard: bool = True, mask=None):
    """Eraser: the marked pixels go back to the paper colour (`paper` (r, g, b) 0..255; worked out from round the stroke when None).
    `guard`: black linework and printed colour under the stroke are kept, so only smudges and marks on the paper go.
    Returns (image, erased pixel count, the paper colour used). Only the area round the stroke is read or changed.
    v0.36.83: `mask` (uint8 0 / 255, page size) in place of strokes: a free-form area (Clean > Eraser)."""
    H, W = out.shape[:2]
    if mask is None:
        mask, wpx = stroke_mask(out.shape, strokes, width)
    else:
        mask, wpx = (np.asarray(mask) > 0).astype(np.uint8) * 255, 8
    box = _mask_box(mask, 6 * wpx)
    if box is None or int((mask > 0).sum()) > BRUSH_MAX_SHARE * H * W:
        return out, 0, paper
    Y0, Y1, X0, X1 = box
    scale = 255.0 if out.dtype == np.uint8 else 1.0
    if paper is None:
        k = max(1, int(np.sqrt((Y1 - Y0) * (X1 - X0) / 400000.0)))        # (a long stroke: its surroundings are sampled, not all read)
        near = out[Y0:Y1:k, X0:X1:k].astype(np.float32) / scale
        paper = paper_near(near, mask[Y0:Y1:k, X0:X1:k], max(1, wpx // k), page=out[::8, ::8].astype(np.float32) / scale)
    y0, y1, x0, x1 = _mask_box(mask, 2)
    soft = cv2.GaussianBlur(mask[y0:y1, x0:x1], (0, 0), 0.7)
    ys, xs = np.nonzero(soft)
    m = soft[ys, xs].astype(np.float32) / 255.0                        # only the pixels the brush touches are worked on
    reg = out[y0:y1, x0:x1][ys, xs].astype(np.float32) / scale
    if guard:
        m = m * (1.0 - ink_weight(reg)) * (1.0 - colour_weight(reg))
    tgt = np.array(paper[:3], np.float32) / 255.0
    new = reg + (tgt - reg) * m[:, None]
    res = out.copy()
    res[y0:y1, x0:x1][ys, xs] = (new * 255.0 + 0.5).astype(np.uint8) if out.dtype == np.uint8 else new.astype(out.dtype)
    return res, int((m > 0.02).sum()), paper


def keep_region(ref: np.ndarray, out: np.ndarray, box, feather: float = 8.0):
    """'Keep as is': inside the box (fractions x0,y0,x1,y1 of the page) the page shows the ORIGINAL again, with a soft
    edge so no seam shows. Use it where cleaning lightened or changed art. Returns (image, changed pixels)."""
    if ref.shape != out.shape:
        return out, 0
    H, W = out.shape[:2]
    x0, y0, x1, y1 = int(box[0] * W), int(box[1] * H), int(round(box[2] * W)), int(round(box[3] * H))
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    if x1 - x0 < 3 or y1 - y0 < 3:
        return out, 0
    m = np.zeros((H, W), np.float32)
    m[y0:y1, x0:x1] = 1.0
    if feather > 0:
        m = cv2.GaussianBlur(m, (0, 0), feather / 2.0)
        m = np.clip(m * 1.0, 0, 1)
        m[y0 + int(feather):y1 - int(feather), x0 + int(feather):x1 - int(feather)] = 1.0
    res = out + (ref.astype(out.dtype) - out) * m[..., None]
    return res, int((m > 0.5).sum())

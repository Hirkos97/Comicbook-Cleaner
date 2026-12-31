"""Writing that was put over a scan: typing, a website's banner, the Internet Archive logo."""
from __future__ import annotations

import collections
import math
import warnings
import threading
import zlib

import cv2
import numpy as np
from PIL import Image

from cleaning.basics import to_u8
from cleaning.files import load_rgb

# ==== the code ====


BANNER_EDGE = 0.05             # v0.37.24 website footer banner: this share of the width at each end of every banner row is black ...
BANNER_MIN = 0.012             # ... the banner is this share of the page height at least ...
BANNER_MAX = 0.08              # ... and at most this
BANNER_EDGE_TIGHT = 0.015      # v0.37.26: ... or this share, when the row is black and white only (BANNER_BW of it) - the writing can run close to the ends
BANNER_BW = 0.75
BANNER_ROW_DARK = 0.20         # v0.37.45: this share of a row with writing in it is black at least (was 0.35: big bold letters fill 65% of the row through their middle)
BANNER_DARK = 45               # 'black' (grey 0..255)
BANNER_PURE = 12               # the banner's black is a computer's black (0..12), not printed ink (a scanned black is 15 or more)
BANNER_SKIP = 2                # v0.37.30: up to this many rows in a row that are greyer (the soft bottom edge of JPEG letters) do not end the banner
TYPING_TOL = 20                 # how far (0-255, any channel) a letter's core may be from the typing's one colour
TYPING_MAX_PATCHES = 60000      # past this the rest is filled plainly (a box drawn round a whole page of text must not run for ever)
IA_GREY = 125.0                 # the Internet Archive's grey (its letters are solid, its building is a tint of about 10 %)
_UNTYPE_CACHE = collections.OrderedDict()      # the last few pages' results: a page cleaned again does not find and fill the same letters again
_UNTYPE_LOCK = threading.Lock()


# --------------------------------------------------------------------------- #
# v0.37.47: typing put over a scan (a library's or website's lines), and the Internet Archive's see-through building
# --------------------------------------------------------------------------- #


def parse_untype(spec) -> list:
    """Options.untype as a list: "ia" and ("box", (x0, y0, x1, y1), colour or None). Anything that cannot be read is left out."""
    out = []
    for part in str(spec or "").split(";"):
        part = part.strip()
        if part == "ia":
            if "ia" not in out:
                out.append("ia")
        elif part.startswith("box:"):
            try:
                v = part[4:].split(",")
                b = [min(max(float(q), 0.0), 1.0) for q in v[:4]]
                if len(b) < 4 or not all(math.isfinite(q) for q in b) or b[2] - b[0] < 1e-4 or b[3] - b[1] < 1e-4:
                    continue
                c = v[4].strip().lstrip("#") if len(v) > 4 else ""
                out.append(("box", tuple(b), tuple(int(c[i:i + 2], 16) for i in (0, 2, 4)) if len(c) == 6 else None))
            except (ValueError, IndexError):
                continue
    return out


def format_untype(items) -> str:
    bits = []
    for it in items:
        if it == "ia":
            bits.append("ia")
        else:
            _k, b, c = it
            bits.append("box:" + ",".join("%.5f" % q for q in b) + (",#%02x%02x%02x" % tuple(int(q) for q in c) if c is not None else ""))
    return ";".join(bits)


def _letters_of(near: np.ndarray, hmin: int, hmax: int):
    """The parts of a yes / no picture that look like typed letters standing in a row: (label picture, stats, their numbers, rows).
    Rows are (x0, y0, x1, y1, letter height). Art, halftone dots and solid areas are left out by size, thickness and by having no row."""
    n, lab, st, _c = cv2.connectedComponentsWithStats(near, connectivity=8)
    if n < 2:
        return lab, st, [], []
    thick = np.zeros(n, np.float32)
    dist = cv2.distanceTransform(near, cv2.DIST_L2, 3)
    np.maximum.at(thick, lab.ravel(), dist.ravel())
    cand = [i for i in range(1, n) if hmin <= st[i, 3] <= hmax and st[i, 2] <= 6 * st[i, 3] and st[i, 4] >= 0.07 * st[i, 2] * st[i, 3]
            and 1.0 <= thick[i] <= 0.2 * st[i, 3] + 1.5]
    left, rows = sorted(cand, key=lambda i: -int(st[i, 3])), []
    while left:
        a = left[0]
        h, y0, y1 = int(st[a, 3]), int(st[a, 1]), int(st[a, 1] + st[a, 3])
        line = sorted((i for i in left if st[i, 1] >= y0 - 0.45 * h and st[i, 1] + st[i, 3] <= y1 + 0.45 * h and st[i, 3] >= 0.4 * h),
                      key=lambda i: int(st[i, 0]))
        k = line.index(a)                                       # the run of neighbours round this letter: gaps of at most 1.6 letter heights
        lo = hi = k
        while lo > 0 and st[line[lo], 0] - (st[line[lo - 1], 0] + st[line[lo - 1], 2]) <= 1.6 * h:
            lo -= 1
        while hi + 1 < len(line) and st[line[hi + 1], 0] - (st[line[hi], 0] + st[line[hi], 2]) <= 1.6 * h:
            hi += 1
        run = line[lo:hi + 1]
        foot = np.array([st[i, 1] + st[i, 3] for i in run], np.float32)       # typing stands on one line and its strokes are of one thickness
        even = np.array([thick[i] for i in run], np.float32)
        if len(run) >= 3 and float((np.abs(foot - np.median(foot)) <= max(1.5, 0.07 * h)).mean()) >= 0.55 \
                and float((np.abs(even - np.median(even)) <= max(1.0, 0.3 * float(np.median(even)))).mean()) >= 0.7:
            rows.append((min(int(st[i, 0]) for i in run), min(int(st[i, 1]) for i in run), max(int(st[i, 0] + st[i, 2]) for i in run),
                         max(int(st[i, 1] + st[i, 3]) for i in run), h, run))
            gone = set(run)
            left = [i for i in left if i not in gone]
        else:
            left.pop(0)
    return lab, st, [i for r in rows for i in r[5]], [r[:5] for r in rows]


def find_typing(rgb8: np.ndarray, box=None, colour=None):
    """Typing in one even colour inside `box` (fractions of the page; None = the whole page). `colour` (r, g, b) or None = found: of the colours
    that are common in the box, the one whose spots stand in rows like letters. Returns (mask of the page, info {letters, rows, colour})."""
    H, W = rgb8.shape[:2]
    mask = np.zeros((H, W), np.uint8)
    none = {"letters": 0, "rows": 0, "colour": None}
    b = box or (0.0, 0.0, 1.0, 1.0)
    x0, y0, x1, y1 = int(b[0] * W), int(b[1] * H), int(math.ceil(b[2] * W)), int(math.ceil(b[3] * H))
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if x1 - x0 < 12 or y1 - y0 < 8:
        return mask, none
    a = rgb8[y0:y1, x0:x1]
    hmin, hmax = max(7, int(0.004 * H)), max(12, int(min(0.09 * H, 1.0 * (y1 - y0))))
    if colour is not None:
        tries = [tuple(int(q) for q in colour)]
    else:
        flat = cv2.absdiff(cv2.dilate(a, np.ones((3, 3), np.uint8)), cv2.erode(a, np.ones((3, 3), np.uint8))).max(axis=2) <= 14
        px = a[flat]
        if len(px) < 40:
            return mask, none
        q = (px >> 4).astype(np.int32)
        code = q[:, 0] * 256 + q[:, 1] * 16 + q[:, 2]
        cnt = np.bincount(code, minlength=4096)
        tries = []
        for c in np.argsort(-cnt, kind="stable")[:60]:
            if cnt[c] < 30 or len(tries) >= 14:
                break
            m = tuple(int(v) for v in np.median(px[code == c], axis=0))
            if all(max(abs(m[i] - t[i]) for i in range(3)) > 14 for t in tries):
                tries.append(m)
    best = None
    for c in tries:
        near = (np.abs(a.astype(np.int16) - np.array(c, np.int16)).max(axis=2) <= TYPING_TOL).astype(np.uint8)
        lab, st, ids, rows = _letters_of(near, hmin, hmax)
        if not ids:
            continue
        ink = float(st[ids, 4].sum())
        yes = np.zeros(len(st), np.uint8)
        yes[ids] = 1
        on = yes[lab]
        ring = (cv2.dilate(on, np.ones((9, 9), np.uint8)) > 0) & (cv2.dilate(on, np.ones((5, 5), np.uint8)) == 0)
        # printing dots and paper shades hardly differ from what is round them, letters do; pale typing on dark must stand out clearly (gaps of bare paper do not)
        far = a[ring].astype(np.float32) - np.array(c, np.float32)
        apart = float(np.abs(far).max(axis=1).mean()) if ring.any() else 0.0
        if colour is None and apart < (80 if sum(c) >= 3 * 170 and far.mean() < 0 else 32):
            continue
        score = ink * min(len(ids), 30) * apart ** 2
        if best is None or score > best[0]:
            best = (score, c, near, lab, st, ids, rows)
    if best is None:
        return mask, none
    _s, c, near, lab, st, ids, rows = best
    keep = np.zeros(len(st), np.uint8)
    keep[ids] = 1
    core = np.median(a[keep[lab] > 0], axis=0)
    take = keep[lab]
    # the dots, slashes and thin parts of the same lines, and each letter's soft rim
    wide = np.abs(a.astype(np.float32) - core).max(axis=2) <= 2.6 * TYPING_TOL
    for rx0, ry0, rx1, ry1, h in rows:
        gx, gy = int(1.2 * h), int(0.3 * h)
        zx0, zy0, zx1, zy1 = max(0, rx0 - gx), max(0, ry0 - gy), min(a.shape[1], rx1 + gx), min(a.shape[0], ry1 + gy)
        for i in np.unique(lab[zy0:zy1, zx0:zx1]):
            if i and not keep[i] and st[i, 0] >= zx0 and st[i, 1] >= zy0 and st[i, 0] + st[i, 2] <= zx1 and st[i, 1] + st[i, 3] <= zy1 and st[i, 4] >= 4:
                keep[i] = 1
    take = keep[lab]
    h = float(np.median([r[4] for r in rows]))
    r1 = max(3, int(round(h * 0.09)) | 1)
    rim = cv2.dilate(take, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r1 + 2, r1 + 2))) & wide.astype(np.uint8)
    k2 = 5 if h < 28 else 7
    mask[y0:y1, x0:x1] = cv2.dilate(take | rim, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k2, k2)))
    return mask, {"letters": int(len(ids)), "rows": len(rows), "colour": tuple(int(round(float(v))) for v in core)}


def fill_from_near(rgb8: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Fill the hidden pixels (mask > 0) from the outside in with the best matching small pieces of the page round them, so printing dots and
    lines go on; nothing outside the mask changes. The same page always gives the same result."""
    out = rgb8.copy()
    todo = mask > 0
    if not todo.any():
        return out
    H, W = todo.shape
    r, s, win = 7, 3, 70
    P = 2 * r + 1
    if min(H, W) <= 2 * P + 2:
        return cv2.inpaint(rgb8, mask, 5, cv2.INPAINT_TELEA)
    base = cv2.inpaint(rgb8, mask, 5, cv2.INPAINT_TELEA)
    f = out.astype(np.float32)
    good = cv2.erode((cv2.dilate(mask, np.ones((3, 3), np.uint8)) == 0).astype(np.uint8), np.ones((P, P), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    n = 0
    ys, xs = np.where(todo)
    # each line of letters is worked on by itself (a full page of arithmetic for every ring would be slow)
    blob = cv2.dilate(mask, np.ones((25, 61), np.uint8))
    _k, _lab, boxes, _c = cv2.connectedComponentsWithStats((blob > 0).astype(np.uint8), connectivity=8)
    for bx in range(1, _k):
        X0, Y0 = max(0, boxes[bx, 0] - r), max(0, boxes[bx, 1] - r)
        X1, Y1 = min(W, boxes[bx, 0] + boxes[bx, 2] + r), min(H, boxes[bx, 1] + boxes[bx, 3] + r)
        Z = (slice(Y0, Y1), slice(X0, X1))
        while todo[Z].any():
            t = todo[Z]
            rim = t & (cv2.erode(t.astype(np.uint8), np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=1) == 0)
            if not rim.any():
                rim = t
            g = cv2.cvtColor(np.where(t[..., None], base[Z], out[Z]).astype(np.uint8), cv2.COLOR_RGB2GRAY)
            grad = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)) * (~t)
            pr = cv2.blur((~t).astype(np.float32), (P, P)) * (1.0 + cv2.blur(grad.astype(np.float32), (P, P)) / 40.0)
            ry, rx = np.where(rim)
            for k in np.argsort(-pr[ry, rx], kind="stable"):                  # lines first, so they go on across the gap
                y, x = int(ry[k]) + Y0, int(rx[k]) + X0
                if not todo[y, x]:
                    continue
                A = (slice(max(0, y - s), min(H, y + s + 1)), slice(max(0, x - s), min(W, x + s + 1)))
                hit = None
                if n < TYPING_MAX_PATCHES and r <= y < H - r and r <= x < W - r:
                    a0, a1, b0, b1 = max(0, y - win), min(H, y + win + 1), max(0, x - win), min(W, x + win + 1)
                    T = f[y - r:y + r + 1, x - r:x + r + 1]
                    kn = (~todo[y - r:y + r + 1, x - r:x + r + 1]).astype(np.float32)
                    ok = good[a0 + r:a1 - r, b0 + r:b1 - r] > 0
                    if ok.any() and kn.sum() >= 12:
                        d = cv2.matchTemplate(f[a0:a1, b0:b1], T, cv2.TM_SQDIFF, mask=np.repeat(kn[..., None], 3, 2))
                        d = np.where(ok & np.isfinite(d), d, np.inf)
                        j = int(np.argmin(d))
                        if np.isfinite(d.flat[j]):
                            hit = (j // d.shape[1] + a0 + r, j % d.shape[1] + b0 + r)
                n += 1
                qm = todo[A]
                if hit is None:
                    new = base[A].astype(np.float32)
                else:
                    sy, sx = hit
                    S = f[sy - r:sy + r + 1, sx - r:sx + r + 1]
                    off = np.clip(((T - S) * kn[..., None]).sum((0, 1)) / max(1.0, float(kn.sum())), -7, 7)     # the light changes a little over a page
                    new = np.clip(f[sy - s:sy + s + 1, sx - s:sx + s + 1] + off, 0, 255)
                f[A][qm] = new[qm]
                out[A][qm] = np.round(new[qm]).astype(np.uint8)
                todo[A] = False
    return out


_IA_BARS = ((-742.0, -627.5, 718.0, -469.0), (-731.0, 659.5, 740.0, 770.5), (-798.0, 814.5, 799.0, 897.0))      # from the page's middle, on a page 2194 px wide
_IA_ROOF = ((-1.0, -898.5), (753.0, -729.5), (722.0, -670.5), (-734.0, -670.5), (-775.0, -719.5))
_IA_COLUMNS = (-627.0, -224.5, 232.5, 622.0)
_IA_COL_Y = (1135, 1180, 1240, 1300, 1360, 1420, 1480, 1570, 1780, 1840, 1900, 1960, 2020, 2080, 2140, 2185)
_IA_COL_HALF = (72, 74.5, 78, 82, 83.5, 85, 86, 86, 86, 86, 85.5, 84.5, 83, 79, 75, 72)


def _ia_polys():
    ys = np.arange(1135, 2186, 6)
    h = np.interp(ys, _IA_COL_Y, _IA_COL_HALF)
    out = [np.array(((a, b), (c, b), (c, d), (a, d)), np.float32) for a, b, c, d in _IA_BARS] + [np.array(_IA_ROOF, np.float32)]
    for c in _IA_COLUMNS:
        arc = np.linspace(-0.96, 0.96, 13)                                              # (a column's ends are slightly round)
        top = [(c + 72.0 * t, 1135 + 11.0 * t * t - 1572.5) for t in arc[::-1]]
        foot = [(c + 72.0 * t, 2185 - 10.0 * t * t - 1572.5) for t in arc]
        in_ = (ys >= 1147) & (ys <= 2174)
        out.append(np.array(top + [(c - q, y - 1572.5) for q, y in zip(h[in_], ys[in_])] + foot
                            + [(c + q, y - 1572.5) for q, y in zip(h[in_][::-1], ys[in_][::-1])], np.float32))
    return out


def ia_logo_fit(rgb8: np.ndarray):
    """Where the Internet Archive's building lies on this page: (scale, x, y of its middle, strength of the tint), or None when it is not
    clearly there (every side of the drawing must show the same small step to grey)."""
    H, W = rgb8.shape[:2]
    if min(H, W) < 500:
        return None
    pts, nrm = [], []
    for p in _ia_polys():
        q = np.roll(p, -1, axis=0) - p
        area = float((p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]).sum())
        for a, d in zip(p, q):
            L = float(np.hypot(*d))
            if L < 1e-3:
                continue
            k = max(1, int(L / 24.0))
            for t in (np.arange(k) + 0.5) / k:
                pts.append(a + d * t)
                nrm.append(np.array((d[1], -d[0])) / L * (1.0 if area > 0 else -1.0))
    pts, nrm = np.array(pts, np.float32), np.array(nrm, np.float32)                      # (the normal points out of the drawing)

    def level(k):
        g = rgb8 if k == 1.0 else cv2.resize(rgb8, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        v = g.astype(np.float32).max(axis=2)
        return np.log(np.clip(cv2.GaussianBlur(v, (0, 0), 2.0 if k == 1.0 else 1.0) - IA_GREY, 8.0, None))

    def steps(R, k, sc, cx, cy, d):
        x, y = pts[:, 0] * sc + cx, pts[:, 1] * sc + cy
        ax, ay, bx, by = (x + nrm[:, 0] * d) * k, (y + nrm[:, 1] * d) * k, (x - nrm[:, 0] * d) * k, (y - nrm[:, 1] * d) * k
        h, w = R.shape
        inside = (np.minimum(ax, bx) >= 0) & (np.minimum(ay, by) >= 0) & (np.maximum(ax, bx) < w - 1) & (np.maximum(ay, by) < h - 1)
        v = R[np.clip(ay, 0, h - 1).astype(int), np.clip(ax, 0, w - 1).astype(int)] - R[np.clip(by, 0, h - 1).astype(int), np.clip(bx, 0, w - 1).astype(int)]
        return np.where(inside, v, 0.0)

    def score(R, k, sc, cx, cy, d):
        return float(np.clip(steps(R, k, sc, cx, cy, d), -0.2, 0.2).mean())
    k = min(1.0, 560.0 / W)
    R = level(k)
    best = max((score(R, k, sc, W / 2.0 + dx * W, H / 2.0 + dy * H, 3.0 / k), sc, W / 2.0 + dx * W, H / 2.0 + dy * H)
               for sc in [min(W / 2194.0, H / 3145.0) * q for q in np.arange(0.6, 1.62, 0.02)]
               for dx in (-0.01, -0.005, 0.0, 0.005, 0.01) for dy in (-0.012, -0.008, -0.004, 0.0, 0.004, 0.008, 0.012))
    R = level(1.0)
    _s, sc, cx, cy = best
    for d, da, dp in ((8.0, 0.008, 6.0), (6.0, 0.003, 2.5), (5.0, 0.001, 1.0)):
        for _i in range(3):
            c = max((score(R, 1.0, sc * (1 + a * da), cx + u * dp, cy + v * dp, d), sc * (1 + a * da), cx + u * dp, cy + v * dp)
                    for a in (-2, -1, 0, 1, 2) for u in (-1, 0, 1) for v in (-1, 0, 1))
            if (c[1], c[2], c[3]) == (sc, cx, cy):
                break
            _s, sc, cx, cy = c
    v = steps(R, 1.0, sc, cx, cy, 6.0)
    med = float(np.median(v))
    if not (0.05 <= med <= 0.17) or float((v > 0.025).mean()) < 0.7:
        return None
    side = [v[(nrm[:, 0] * a + nrm[:, 1] * b) > 0.7] for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1))]
    if min(float(np.median(q)) for q in side) < 0.03:
        return None
    core = v[(v > 0.03) & (v < 0.18)]
    return float(sc), float(cx), float(cy), float(min(max(1.0 - math.exp(-float(np.median(core))), 0.05), 0.16))


def ia_logo_mask(shape, fit) -> np.ndarray:
    """How much of each pixel the building covers (0..1), for a page of `shape` and a place found by ia_logo_fit."""
    H, W = shape[:2]
    sc, cx, cy = fit[:3]
    m = np.zeros((H, W), np.uint8)
    for p in _ia_polys():
        q = np.round((p * sc + (cx, cy)) * 16.0).astype(np.int32)
        cv2.fillPoly(m, [q], 255, lineType=cv2.LINE_AA, shift=4)
    return m.astype(np.float32) / 255.0


def find_ia(rgb8: np.ndarray):
    """The Internet Archive's lines and building on this page: (mask of the letters, info, place of the building or None). Its lines are a neutral
    grey of one value and many letters long; anything less is not taken for them (an empty mask)."""
    fit = ia_logo_fit(rgb8)
    m, i = find_typing(rgb8, None, (IA_GREY,) * 3)
    c = i["colour"]
    if c is None or i["letters"] < (12 if fit is not None else 30) or max(c) - min(c) > 12 or abs(sum(c) / 3.0 - IA_GREY) > 10:
        m, i = np.zeros(rgb8.shape[:2], np.uint8), {"letters": 0, "rows": 0, "colour": None}
    return m, i, fit


def untype_page(rgb: np.ndarray, spec: str, info: dict = None) -> np.ndarray:
    """v0.37.47: take the typing (and the Internet Archive's building) that `spec` (Options.untype) names off the scan, before anything is
    measured on it. The building is a see-through tint, so what is under it comes back; the letters are solid, so they are filled in from the
    page round them. Only those pixels change. Nothing found: the page as it came."""
    items = parse_untype(spec)
    info = {} if info is None else info
    info.update({"letters": 0, "boxes": 0, "empty": 0, "logo": False})
    if not items or min(rgb.shape[:2]) < 96:
        return rgb
    was_float = rgb.dtype != np.uint8
    a = to_u8(rgb) if was_float else rgb
    key = (a.shape, zlib.crc32(np.ascontiguousarray(a).tobytes()), str(spec))
    with _UNTYPE_LOCK:
        hit = _UNTYPE_CACHE.get(key)
        if hit is not None:
            _UNTYPE_CACHE.move_to_end(key)
    if hit is None:
        got = {"letters": 0, "boxes": 0, "empty": 0, "logo": False}
        mask = np.zeros(a.shape[:2], np.uint8)
        b = a
        for it in items:
            if it == "ia":
                m, i, fit = find_ia(a)
                if fit is not None:
                    q = (ia_logo_mask(a.shape, fit) * fit[3])[..., None]
                    b = np.clip(np.round((b.astype(np.float32) - q * IA_GREY) / (1.0 - q)), 0, 255).astype(np.uint8)
                    got["logo"] = True
            else:
                m, i = find_typing(a, it[1], it[2])
                got["boxes" if i["letters"] else "empty"] += 1
            got["letters"] += i["letters"]
            mask |= m
        b = fill_from_near(b, mask)
        at = np.flatnonzero((b != a).any(axis=2).ravel())
        hit = (at, b.reshape(-1, 3)[at], got)
        with _UNTYPE_LOCK:
            _UNTYPE_CACHE[key] = hit
            while len(_UNTYPE_CACHE) > 4:
                _UNTYPE_CACHE.popitem(last=False)
    at, val, got = hit
    info.update(got)
    if not len(at):
        return rgb
    out = rgb.copy()
    out.reshape(-1, 3)[at] = val.astype(np.float32) / 255.0 if was_float else val
    return out


def find_footer_banner(rgb: np.ndarray) -> int:
    """v0.37.24 ('Auto-crop the black footer banner "Read more FREE comics on ReadComicOnline", with false-positive guards'): the rows of a website's banner along the bottom of a
    page, or 0. A banner is a band from the bottom edge up whose rows are black at both ends (BANNER_EDGE of the width), BANNER_MIN - BANNER_MAX of the page high, with at least 3
    all-black rows, black and white only (no colour), pure black (a scanned black is never that dark), white writing roughly in the middle and nowhere near the ends. Dark art running into the foot of a page goes on upward past BANNER_MAX: that is the page, not a banner."""
    a = np.asarray(rgb)
    if a.dtype != np.uint8:
        a = np.clip(a * (255.0 if float(a.max()) <= 1.5 else 1.0), 0, 255).astype(np.uint8)
    if a.ndim != 3 or a.shape[2] < 3:
        return 0
    h, w = a.shape[:2]
    if h < 300 or w < 200:
        return 0
    g = cv2.cvtColor(np.ascontiguousarray(a[..., :3]), cv2.COLOR_RGB2GRAY).astype(np.int16)
    e = max(8, int(round(BANNER_EDGE * w)))
    es = max(6, int(round(BANNER_EDGE_TIGHT * w)))         # v0.37.26 (sample 22: 'This should be removed 100% of the time'): the writing can start 3% from the
    lim = int(BANNER_MAX * h) + 2                          # edge; such a row still counts when only the outer 1.5% is black and the row is black and white only
    t, miss = h, 0
    for r in range(h - 1, max(-1, h - 1 - lim), -1):
        if (g[r, :e] < BANNER_DARK).mean() >= 0.95 and (g[r, -e:] < BANNER_DARK).mean() >= 0.95:
            t, miss = r, 0
        elif ((g[r, :es] < BANNER_DARK).mean() >= 0.95 and (g[r, -es:] < BANNER_DARK).mean() >= 0.95
              and (g[r] < BANNER_DARK).mean() >= BANNER_ROW_DARK and ((g[r] < BANNER_DARK) | (g[r] > 170)).mean() >= BANNER_BW):
            t, miss = r, 0
        elif (miss < BANNER_SKIP and (g[r, :es] < BANNER_DARK).mean() >= 0.95 and (g[r, -es:] < BANNER_DARK).mean() >= 0.95
              and (g[r] < BANNER_DARK).mean() >= BANNER_ROW_DARK):
            miss += 1                                      # v0.37.30 (sample 19, 'Did not remove bottom as it should have'): the bottom of the writing,
        else:                                              # greyed by JPEG (63% black or white), ended the banner there; a row or two like it is skipped
            break
    hb = h - t
    if hb < BANNER_MIN * h or hb > BANNER_MAX * h:
        return 0
    gb = g[t:]
    dark = gb < BANNER_DARK
    if int(((dark.mean(1)) >= 0.98).sum()) < 3 or float(np.median(gb[dark])) > BANNER_PURE:
        return 0
    lab = cv2.cvtColor(np.ascontiguousarray(a[t:, :, :3]), cv2.COLOR_RGB2LAB).astype(np.float32)
    if (np.hypot(lab[..., 1] - 128.0, lab[..., 2] - 128.0) > 25.0).mean() > 0.02:
        return 0
    white = gb > 170
    if not (0.003 <= float(white.mean()) <= 0.30):
        return 0
    cols = np.nonzero(white.any(0))[0]
    if cols.min() < es or cols.max() > w - es or not (0.35 <= cols.mean() / float(w) <= 0.65):
        return 0
    return int(hb)


def drop_footer_banner(rgb: np.ndarray):
    """(the page without a website's banner along its bottom, rows cut off)"""
    try:
        n = int(find_footer_banner(rgb))
    except Exception:
        n = 0
    return (rgb[:-n], n) if 0 < n < rgb.shape[0] // 2 else (rgb, 0)


def footer_banner_px(path) -> int:
    """v0.37.66 ('If I convert an issue, it should still check if the "Read Comics Online" banner is at the bottom and needs to be removed'): the rows of such a banner in
    a page's file, 0 when there is none. Most pages have none, so a small grey picture of the page (a JPG gives one quickly) is looked at first: without a
    black strip along the bottom the page is not read in full."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            with Image.open(path) as im:
                w, h = im.size
                turned = (im.getexif().get(274) or 1) not in (0, 1)
                if not turned:
                    if im.format == "JPEG":
                        im.draft("L", (max(1, w // 4), max(1, h // 4)))
                    g = np.asarray(im.convert("L"))
        if not turned:
            rows = g[-max(2, int(round(0.6 * BANNER_MIN * g.shape[0]))):]
            e = max(2, int(round(BANNER_EDGE_TIGHT * g.shape[1])))
            if float((np.concatenate([rows[:, :e], rows[:, -e:]], axis=1) < 90).mean()) < 0.6:
                return 0
        return drop_footer_banner(load_rgb(path)[0])[1]
    except Exception:
        return 0

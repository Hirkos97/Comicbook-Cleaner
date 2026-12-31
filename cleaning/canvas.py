"""The standard page sizes by age of comic (an extra step when saving; off by default)."""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

from cleaning.basics import _hex_to_rgb01, _page_paper_lab
from cleaning.files import load_rgb
from cleaning.pagekind import CANVAS_ERAS, PAPER_MODERN_MIN, digital_original
from cleaning.straighten import _art_margins
from cleaning.book import pick_samples

# ==== the code ====


CANVAS_DPI = 300
CANVAS_CHOICES = ("off", "auto") + tuple(CANVAS_ERAS)
CANVAS_CREAM, CANVAS_WHITE = (0xF2, 0xEB, 0xD9), (0xFA, 0xFA, 0xFA)       # the two paper grounds: fresh newsprint, and modern coated stock
CANVAS_SAFE = 0.035        # inside pages: share of each canvas side kept clear of art (the 'safe margin'); a cover is fitted to the whole canvas
CANVAS_PAD = 0.006         # a little of the page's own paper is carried round the art so soft edges are not cut (share of the art's longer side)
CANVAS_MAX_UP = 3.0        # a page is never enlarged by more than this (a tiny scan would only be blown up into a blur)
CANVAS_ASPECT_SIGMA = 0.018      # how far a page's width / height may be from an era's before the era stops fitting (scans carry a little margin)
CANVAS_MIN_SHARE = 0.5     # a batch's era vote is used only when the winning era has at least this share of the votes
CANVAS_LANDSCAPE = 1.02    # wider than this (width / height): a spread, left as it is (it would have to be distorted or shrunk to a sliver)


# --------------------------------------------------------------------------- #
# Batch runner
# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
# v0.36.44: standardized 300 DPI comic-age canvases (an EXPORT step; off by default)
# --------------------------------------------------------------------------- #


def canvas_choice(value) -> str:
    """A setting from the window / command line / settings file -> one of CANVAS_CHOICES ('off' for anything else)."""
    v = str(value or "off").strip().lower()
    return v if v in CANVAS_CHOICES else "off"


def era_scores(w: int, h: int, paper_b: float = None, white_paper: bool = False, digital: bool = False, clean: bool = False) -> dict:
    """{era: probability} from the page's proportions (width / height) and its print / paper cues. The proportions settle the Golden Age (a fatter
    page, 0.738) well; Silver, Bronze and Modern are within 1.5% of each other (0.655 / 0.647 / 0.650), so for those the paper decides, and
    only weakly: a digitally published or white-stock page is Modern; a vintage page is Silver (older, browner paper) or Bronze (paler)."""
    a = float(w) / float(max(1, h))
    sc = {e: math.exp(-0.5 * ((a - cw / float(ch)) / CANVAS_ASPECT_SIGMA) ** 2) for e, (cw, ch) in CANVAS_ERAS.items()}
    modern = bool(digital or clean or white_paper)
    sc["modern"] *= 4.0 if modern else 0.25
    for e in ("golden", "silver", "bronze"):
        sc[e] *= 0.15 if modern else 1.0
    if not modern and paper_b is not None:
        if paper_b >= 18.0:                      # deep yellow-brown paper: the oldest stock
            sc["golden"] *= 1.3
            sc["silver"] *= 1.2
            sc["bronze"] *= 0.7
        elif paper_b >= 6.0:                     # a middling tone: later newsprint
            sc["bronze"] *= 1.3
    tot = sum(sc.values()) or 1.0
    return {e: v / tot for e, v in sc.items()}


def _era_pick(sc: dict):
    e = max(sc, key=lambda k: sc[k])
    return e, float(sc[e])


def assess_era(img: np.ndarray, rep: dict = None) -> dict:
    """The era a finished (trimmed, straightened) page looks like: {"era", "conf", "scores", "cues"}; era is None for a landscape page (a spread).
    `rep` (the cleaning report) adds the paper as it was before cleaning, the digital-original and clean-page verdicts."""
    rep = rep or {}
    h, w = img.shape[:2]
    if w > CANVAS_LANDSCAPE * h:
        return {"era": None, "conf": 0.0, "scores": {}, "cues": ["landscape page (a spread)"]}
    f = img.astype(np.float32) / 255.0 if img.dtype == np.uint8 else img
    cues, pb = [], None
    p = _hex_to_rgb01(rep.get("paper_before"))
    if p is not None:
        pb = float(cv2.cvtColor(np.array([[p]], np.float32), cv2.COLOR_RGB2LAB)[0, 0, 2])
        white = min(p) >= PAPER_MODERN_MIN
        cues.append("paper before cleaning %s (b* %.0f)" % (rep.get("paper_before"), pb))
    else:
        try:
            pl = _page_paper_lab(f)
        except Exception:
            pl = None
        white = pl is not None and float(pl[2]) < 4.0 and float(pl[0]) >= 92.0
        pb = None if pl is None else float(pl[2]) * 1.5
        cues.append("paper of the finished page %s" % ("not found" if pl is None else "b* %.0f" % pl[2]))
    dig = bool(rep.get("digital_original"))
    cln = bool(rep.get("clean_page"))
    if dig:
        cues.append("digitally published page")
    if cln:
        cues.append("clean white page")
    sc = era_scores(w, h, pb, white, dig, cln)
    e, c = _era_pick(sc)
    cues.append("proportions %.3f" % (w / float(h)))
    return {"era": e, "conf": round(c, 3), "scores": {k: round(v, 3) for k, v in sc.items()}, "cues": cues}


def consensus_era(assessments) -> dict:
    """One era for a batch: the probabilities of every page are added up. {"era", "share", "n"}; era is None with no usable page, and `share` is the winner's part of the total
    (a batch the pages disagree about has a low share and is not used)."""
    tot, n = {e: 0.0 for e in CANVAS_ERAS}, 0
    for a in assessments or ():
        sc = (a or {}).get("scores") or {}
        if not sc:
            continue
        n += 1
        for e in CANVAS_ERAS:
            tot[e] += float(sc.get(e, 0.0))
    s = sum(tot.values())
    if n == 0 or s <= 0:
        return {"era": None, "share": 0.0, "n": 0}
    e = max(tot, key=lambda k: tot[k])
    return {"era": e, "share": round(tot[e] / s, 3), "n": n}


def batch_era(paths, workers: int = 1) -> dict:
    """The era of a whole folder: up to 6 evenly spaced scans are looked at (proportions, paper, digital origin) and their votes are added up. Reads the scans only
    (no cleaning), so it is quick and works whatever the other settings are. A page that cannot be read casts no vote."""
    paths = list(paths)
    out = []
    for i in pick_samples(len(paths)):
        try:
            rgb, _ = load_rgb(Path(paths[i]))
            k = min(1.0, 900.0 / max(rgb.shape[:2]))
            sm = cv2.resize(np.ascontiguousarray(rgb, np.float32), None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1.0 else rgb
            out.append(assess_era(sm, {"digital_original": digital_original(rgb) > 0}))
        except Exception:
            continue
    return consensus_era(out)


def resolve_era(choice, assessment: dict = None, consensus: dict = None):
    """(era or None, where it came from) for a canvas setting. A named era is used as it is; 'auto' uses the batch's era when the pages agree on one
    (CANVAS_MIN_SHARE) and the page's own era otherwise."""
    c = canvas_choice(choice)
    if c in CANVAS_ERAS:
        return c, "chosen"
    if c != "auto":
        return None, "off"
    if consensus and consensus.get("era") and int(consensus.get("n", 0)) >= 2 and float(consensus.get("share", 0.0)) >= CANVAS_MIN_SHARE:
        return consensus["era"], "batch"
    if assessment and assessment.get("era"):
        return assessment["era"], "page"
    return None, "none"


def _canvas_ground(img: np.ndarray, era: str):
    """The paper ground of the canvas: the one of the two (cream newsprint, modern white) nearest to the page's own paper; with no paper to measure, cream for the vintage eras and white for Modern."""
    f = img.astype(np.float32) / 255.0 if img.dtype == np.uint8 else img
    try:
        pl = _page_paper_lab(f)
    except Exception:
        pl = None
    if pl is None:
        return (CANVAS_WHITE if era == "modern" else CANVAS_CREAM), False
    cand = []
    for col in (CANVAS_CREAM, CANVAS_WHITE):
        lab = cv2.cvtColor(np.array([[np.array(col, np.float32) / 255.0]], np.float32), cv2.COLOR_RGB2LAB)[0, 0]
        cand.append((float(np.linalg.norm(lab - np.asarray(pl, np.float32))), col))
    return min(cand, key=lambda t: t[0])[1], True


def place_on_canvas(img: np.ndarray, era: str, cover: bool = False):
    """v0.36.44: the finished page, with its art taken out and centred, in proportion, on the era's 300 DPI canvas (Golden 2325x3150, Silver 2063x3150, Bronze 1988x3075,
    Modern 1988x3056) on a paper-matched ground (#F2EBD9 or #FAFAFA). An inside page's art keeps a safe margin (CANVAS_SAFE) on every side; a cover is fitted to the whole canvas
    (it is printed to the edge, so nothing is cut and the paper ground only shows where the proportions differ). Never stretched, never enlarged more than CANVAS_MAX_UP, and a
    landscape page (a spread) is returned as it is. `img` is uint8 RGB. Returns (uint8 array of exactly the canvas size, info) - or (img, info) with info["skipped"] set."""
    h, w = img.shape[:2]
    if era not in CANVAS_ERAS:
        return img, {"skipped": "unknown era %r" % (era,)}
    if w > CANVAS_LANDSCAPE * h:
        return img, {"skipped": "landscape page (a spread) left as it is", "era": era}
    CW, CH = CANVAS_ERAS[era]
    ground, measured = _canvas_ground(img, era)
    x0, y0, x1, y1 = 0, 0, w, h
    if not cover:
        try:
            ext = _art_margins(img.astype(np.float32) / 255.0)
        except Exception:
            ext = None
        if ext is not None:
            m, _keep = ext
            pad = max(2, int(round(CANVAS_PAD * max(w, h))))
            x0, y0 = max(0, int(m["left"]) - pad), max(0, int(m["top"]) - pad)
            x1, y1 = min(w, w - int(m["right"]) + pad), min(h, h - int(m["bottom"]) + pad)
            if x1 - x0 < 8 or y1 - y0 < 8:
                x0, y0, x1, y1 = 0, 0, w, h
    art = img[y0:y1, x0:x1]
    ah, aw = art.shape[:2]
    mx, my = (0, 0) if cover else (int(round(CANVAS_SAFE * CW)), int(round(CANVAS_SAFE * CH)))
    s = min((CW - 2 * mx) / float(aw), (CH - 2 * my) / float(ah))
    clamped = s > CANVAS_MAX_UP
    s = min(s, CANVAS_MAX_UP)
    nw, nh = max(1, min(CW, int(round(aw * s)))), max(1, min(CH, int(round(ah * s))))
    if (nw, nh) != (aw, ah):
        art = cv2.resize(np.ascontiguousarray(art), (nw, nh), interpolation=cv2.INTER_AREA if s < 1.0 else cv2.INTER_LANCZOS4)
    canvas = np.empty((CH, CW, 3), np.uint8)
    canvas[:] = np.array(ground, np.uint8)
    ox, oy = (CW - nw) // 2, (CH - nh) // 2
    if not cover and (x0 or y0 or x1 < w or y1 < h):
        # the carried paper blends into the ground over its outer part, so a slightly different paper tone leaves no frame round the art
        f = max(2, int(round(CANVAS_PAD * max(nw, nh) * 0.8)))
        ramp = np.ones((nh, nw), np.float32)
        yy = np.minimum(np.arange(nh), np.arange(nh)[::-1]).astype(np.float32)
        xx = np.minimum(np.arange(nw), np.arange(nw)[::-1]).astype(np.float32)
        edge = np.minimum(yy[:, None], xx[None, :])
        ramp = np.clip(edge / float(f), 0.0, 1.0)[..., None]
        reg = canvas[oy:oy + nh, ox:ox + nw].astype(np.float32)
        canvas[oy:oy + nh, ox:ox + nw] = np.clip(reg * (1 - ramp) + art.astype(np.float32) * ramp + 0.5, 0, 255).astype(np.uint8)
    else:
        canvas[oy:oy + nh, ox:ox + nw] = art
    info = {"era": era, "canvas": [CW, CH], "dpi": CANVAS_DPI, "scale": round(float(s), 4), "scale_clamped": bool(clamped),
            "art_box": [int(x0), int(y0), int(x1), int(y1)], "placed": [int(ox), int(oy), int(nw), int(nh)],
            "ground": "#%02X%02X%02X" % tuple(int(v) for v in ground), "ground_from_page": bool(measured), "cover": bool(cover)}
    return canvas, info


def apply_canvas(out_u8: np.ndarray, choice, rep: dict = None, consensus: dict = None, cover: bool = False):
    """The canvas step for one finished page: (array to save, info or None). Never raises: any failure leaves the page as it is, with the reason in info["skipped"].
    `choice` is one of CANVAS_CHOICES; the result is recorded in rep["canvas"] by the caller."""
    c = canvas_choice(choice)
    if c == "off":
        return out_u8, None
    try:
        a = assess_era(out_u8, rep) if c == "auto" else None
        era, how = resolve_era(c, a, consensus)
        if era is None:
            return out_u8, {"skipped": "no era could be told (%s)" % ("; ".join(a["cues"]) if a else "off"), "choice": c, "assessed": a}
        arr, info = place_on_canvas(out_u8, era, cover=cover)
        info.update({"choice": c, "source": how})
        if a is not None:
            info["assessed"] = {"era": a["era"], "conf": a["conf"], "cues": a["cues"]}
            info["uncertain"] = bool(how == "page" and a["conf"] < 0.5)
        return arr, info
    except Exception as e:
        return out_u8, {"skipped": "canvas failed: %s: %s" % (type(e).__name__, e), "choice": c}


def canvas_meta(meta: dict) -> dict:
    """The file meta for a page on a canvas: 300 x 300 DPI (JPEG / PNG take it directly; WebP carries it in its EXIF block, see save_image)."""
    m = dict(meta or {})
    m["dpi"] = (CANVAS_DPI, CANVAS_DPI)
    m["canvas_dpi"] = CANVAS_DPI
    return m

"""What kind of page this is: paper, printed to the edge, a printed ground, digital, a modern release."""
from __future__ import annotations

import cv2
import numpy as np

from cleaning.paper import paper_network

# ==== the code ====


PAPER_MODERN_MIN = 0.93       # a page whose paper measured at least this white in every channel before cleaning is modern coated stock: it keeps its white


DIGITAL_WHITE_MIN = 0.0025    # a modern digital page: pure white (every channel at least 0.985) shapes INSIDE the picture (balloons, lettering, a logo) cover at least this share of it
DIGITAL_WHITE_PIX = 150       # ... each at least this many pixels after shrinking the page to 1000 px and shaving 2 px off its rim


def digital_original(rgb: np.ndarray) -> float:
    """v0.36.36: 'These are modern era comics and only need to be converted to WebP.' A page published digitally has PURE white balloons, lettering and logos, because
    its whites were never paper; a scan of a printed comic has paper-coloured ones (cream, grey), and where it has pure white (a tear, a chip where the ink flaked off) it
    touches the edge of the page or the damage. So pure white shapes that lie wholly inside the picture, in some number, mean the page needs no cleaning: nothing is
    done to it but the conversion. Returns the share of the page they cover (0.0 when it is not such a page)."""
    try:
        if rgb is None or rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 200:
            return 0.0
        k = min(1.0, 1000.0 / max(rgb.shape[:2]))
        sm = cv2.resize(np.ascontiguousarray(rgb, np.float32), None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1.0 else np.ascontiguousarray(rgb, np.float32)
        core = cv2.erode((sm.min(-1) >= 0.985).astype(np.uint8), np.ones((5, 5), np.uint8))
        n, _lab, st, _c = cv2.connectedComponentsWithStats(core, connectivity=4)
        h, w = core.shape
        inner = [int(st[i][4]) for i in range(1, n)
                 if st[i][4] >= DIGITAL_WHITE_PIX and st[i][0] > 0 and st[i][1] > 0 and st[i][0] + st[i][2] < w and st[i][1] + st[i][3] < h]
        share = float(sum(inner)) / core.size
        return share if (share >= DIGITAL_WHITE_MIN and len(inner) >= 2) else 0.0
    except Exception:
        return 0.0


DESIGNED_GROUND_SHARE = 0.40  # the paper-like ground must cover at least this share of the page
DESIGNED_GROUND_WARM = 0.15   # ... and its red channel is at least this much above its blue (parchment 0.29; a grey 0.01)
DESIGNED_GREY_SHARE = 0.35    # v0.36.67: a grey-wash page (printed to the edge on black, no colour at all): its ground covers at least this share of the page ...
DESIGNED_GREY_NEUTRAL = 0.02  # ... in every channel alike (a colourless page: chroma no more than this) ...
DESIGNED_GREY_RIM = 0.30      # ... and its rim is dark on all four sides (the page has no paper margin at all)
DESIGNED_GROUND_MAX = 0.80    # v0.36.61: a page whose paper is this tinted in some channel (and white coated stock in the rest of the batch) is a designed ground (parchment), not a stained page


def designed_ground_page(rgb: np.ndarray, profile) -> bool:
    """v0.36.61 (Starfish 36 and 37, 'a modern age image, set to look like parchment, washed out in the cleaning'): the rest of the batch is white coated stock (the batch profile's clean-paper
    reference is at least PAPER_MODERN_MIN in every channel) and this one page has a strongly coloured, mottled ground behind the whole page. A stained old page does not turn up in a modern white book, so
    this is the page's design and the page is only converted. Needs a batch profile; never raises."""
    try:
        if not profile or profile.get("ref") is None or rgb is None or rgb.ndim != 3:
            return False
        if float(np.min(np.array(profile["ref"], np.float32))) < PAPER_MODERN_MIN:
            return False
        small, net, wm = paper_network(rgb)
        sel = net if float(net.mean()) >= 0.02 else (net | wm)
        if float(sel.mean()) < min(DESIGNED_GREY_SHARE, DESIGNED_GROUND_SHARE):
            return False
        c = np.median(small[sel], axis=0)
        if float(sel.mean()) >= DESIGNED_GROUND_SHARE and float(np.min(c)) < DESIGNED_GROUND_MAX and float(c[0] - c[2]) >= DESIGNED_GROUND_WARM:     # a strongly coloured AND warm ground: a grey graphic (the Do-it checklist, golden) is not parchment
            return True
        # v0.36.67 (Crypt of Dawn 5 to 7, 'washed out ... really didn't need anything changed'): a grey wash is the whole picture, printed to the page edge on a black ground, in a book on white stock.
        # Its 'paper' is not paper: no strong colour, every channel equal, a dark rim on all four sides. Only converted, like the pages of the same book that carry pure white balloons.
        if float(np.max(c) - np.min(c)) < DESIGNED_GREY_NEUTRAL and float(np.max(c)) < DESIGNED_GROUND_MAX:
            lum = small.mean(-1)
            n_ = max(4, int(round(0.01 * min(lum.shape))))
            rim = [float(np.median(a_)) for a_ in (lum[:n_], lum[-n_:], lum[:, :n_], lum[:, -n_:])]
            if max(rim) < DESIGNED_GREY_RIM and float(np.percentile(small.max(-1) - small.min(-1), 95)) < DESIGNED_GREY_NEUTRAL:
                return True
        return False
    except Exception:
        return False


MODERN_RELEASE_TOL = 2       # v0.36.47: a page whose size is the Modern 300 DPI canvas (1988 x 3056) to within this many pixels


def modern_release_page(w: int, h: int) -> bool:
    """v0.36.47: 'Modern comics are least likely to require a crop or trim.' A page that is exactly the size of the Modern 300 DPI canvas (CANVAS_ERAS['modern'], 1988 x 3056 px)
    is a digital release: the publisher's own file, already at its final size and square to its edges. A raw scan comes out at whatever size the scanner and the crop gave it.
    Such a page is never cropped, trimmed, straightened or centred by the cleaner (its black or dark margin, its lettering at the edge, its art to the edge are the page); the
    hand Trim / Rotate tools still work. Three Deadpool pages of this size (050, 052, 124) had a printed margin or the art itself cut, painted over or stretched as a 'scan edge'."""
    cw, ch = CANVAS_ERAS["modern"]
    return abs(int(w) - cw) <= MODERN_RELEASE_TOL and abs(int(h) - ch) <= MODERN_RELEASE_TOL


PAGE_KINDS = {
    "auto": "Automatic (the program decides)",
    "paper": "Scanned paper page (nothing special: no printed ground, no digital shortcuts)",
    "full_bleed": "Full-bleed art (the pale pixels are the picture, there is no paper margin)",
    "printed_ground": "Printed background (a printed wall, floor or tint, not paper)",
    "digital": "Digital page (only converted, nothing cleaned)",
    "modern": "Modern release (never cropped, trimmed, straightened or centred)",
}


def normalise_page_kind(k) -> str:
    """v0.36.49: a page-kind choice from a setting, a saved file or the command line; anything that is not one of PAGE_KINDS is 'auto'."""
    k = str(k or "auto").strip().lower().replace("-", "_").replace(" ", "_")
    return k if k in PAGE_KINDS else "auto"


def page_kinds_of(rep: dict, cover: bool = False) -> list:
    """v0.36.49: every kind that applies to a cleaned page, read from what the cleaner decided, most important first: digital, full_bleed, printed_ground, modern, cover,
    and 'paper' when none of these applies. rep['page_kind'] is the first one; the later ones are what else was true (a modern release page can also have a printed ground)."""
    ks = []
    if rep.get("digital_original"):
        ks.append("digital")
    if rep.get("full_bleed"):
        ks.append("full_bleed")
    if rep.get("printed_ground"):
        ks.append("printed_ground")
    if rep.get("modern_release"):
        ks.append("modern")
    if cover or rep.get("printed_border"):
        ks.append("cover")
    return ks or ["paper"]


CANVAS_ERAS = {"golden": (2325, 3150), "silver": (2063, 3150), "bronze": (1988, 3075), "modern": (1988, 3056)}   # width x height at 300 DPI

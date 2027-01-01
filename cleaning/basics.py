"""The choices for a page (Options), small sums on pictures and colours that every part uses, and the version."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

# ==== the code ====


__version__ = "0.37.80"   # bump on every iteration; add a line to CHANGELOG.txt


def _cmax(x):
    """x.max(-1) for a picture (..., 3): elementwise over the three channels, about 10x faster than numpy's reduce over a size-3 axis."""
    if x.ndim >= 2 and x.shape[-1] == 3:
        return np.maximum(np.maximum(x[..., 0], x[..., 1]), x[..., 2])
    return x.max(-1)


def _cmin(x):
    """x.min(-1) for a picture (..., 3), see _cmax."""
    if x.ndim >= 2 and x.shape[-1] == 3:
        return np.minimum(np.minimum(x[..., 0], x[..., 1]), x[..., 2])
    return x.min(-1)


# --------------------------------------------------------------------------- #
# Options
# --------------------------------------------------------------------------- #
@dataclass
class Options:
    # steps (denoise / deblur: 0 = off, 1 = normal, >1 = stronger)
    deskew: bool = True
    color: bool = True
    levels: bool = True          # auto lighting: shadows, black/white point, midtones
    light_strength: float = 1.0  # 0 = off, 1 = normal, >1 = stronger
    denoise: float = 1.0
    deblur: float = 1.0
    # tuning
    max_angle: float = 3.0       # never rotate by more than this (degrees)
    min_angle: float = 0.15      # smaller skews are not worth the resampling
    white_target: int = 250      # paper brightness after correction (0-255)
    spread_match: bool = True    # v0.37.34: a two-page spread whose halves were scanned differently (one darker or tinted) gets both halves matched where they meet
    paper_tone: float = 1.0      # v0.36.37: paper of a VINTAGE page (aged paper that was corrected) ends cream newsprint #F2EBD9 instead of white: 1 = full cream, 0 = white. Modern pages with white paper are never toned
    max_gain: float = 3.2        # cap on per-channel paper correction (stains can need a lot)
    consistency: bool = True     # match pages of one batch to each other (paper reference, black point)
    ink_k: float = 1.0           # how far ink stain correction may exceed the paper's own stain (raised by 'Clean more')
    ink_relax: float = 0.0       # 0 = only the paper's own brown tint; 1 = also grey-brown grime ('Clean more')
    edge_paper: bool = True      # clean stain on the blank paper along the page edges / margins
    edge_ink_fix: bool = True    # automatically remove stain on printed colour that STARTS within `edge_zone_in` of a page edge
    edge_zone_in: float = 1.4    # inches from the page edge; a stain starting further in is left for the manual 'Fix stain on art'
    page_width_in: float = 6.625 # assumed page width in inches (standard US comic) to turn inches into pixels
    ink_fix: bool = False        # automatic stain removal on printed colour (a guess: off by default - mark the stain with 'Fix stain on art' instead)
    vibrance: float = 0.7         # colour-only enrichment of printed colour after cleaning: 0 off, 0.7 gentle (the default), 1.0 medium, 1.8 rich (v0.37.27) (on at 0.7: a new copy's inks are deeper and richer than a scan's)
    black_anchor: float = 1.0     # set the page's tones from its lettering (lettering is black ink): the lettering's black point becomes the page's (0 = off)
    deep_black: float = 1.0       # make large black-ink areas a deep neutral black (0 = off); removes the blue / brown cast the paper correction leaves in them
    colour_reach: float = 1.0     # > 1 (set by 'Match colour') also strengthens paler faded colours; still never past the original
    palette: float = 1.0          # 'Newsstand colour': pull printed colour toward the Golden / Silver Age ink palette (0 = off, 1 = full)
    restore_colour: float = 1.0   # strengthen printed colour that cleaning faded, back to what the original showed (0 = off)
    lettering: float = 1.0        # make lettering readable: sharpen if blurred, thin if bled, darken if faint (0 = off)
    thin_text: float = 0.0        # thin blobbed lettering / narrow lines: 0 = off, ~0.4 = gentle, 0.7 = strong
    fix_frame: bool = True        # replace the black slide-mount / film edge at the page border with the page's own paper margin
    extend_page: bool = True      # after trimming black scan edges, add paper-coloured margin back so the page keeps its size
    cover: bool = False           # this page is a cover (set by the program for the first page of a folder)
    crop_cover: bool = True       # on a cover, crop off the plain pale paper strip along the sides (covers are printed to the edge)
    trim_edges: bool = True       # cut off black scanner / slide-mount strips along the page sides (before straightening)
    rotate_edges: str = "pad"     # after straightening: "pad" = nothing cut off (blank edges trimmed again on inside pages, border only where the tilt needs one), "crop" = trim the empty wedges, "same" = keep size
    footer_banner: bool = True    # v0.37.24: a website's black banner along the bottom ('Read more FREE comics on ...') is cut off before cleaning
    untype: str = ""              # v0.37.47: typing put over the scan that is taken off first: "ia" (the Internet Archive's lines and building) and / or "box:x0,y0,x1,y1[,#rrggbb]" (Remove typing), split by ;
    remove_smudges: bool = True   # v0.36.40: older inside pages: grey smudges outside the art (dotted streaks) and smears in white word balloons are painted out
    smudge_mix: float = 1.0       # v0.36.46: how much of the smudge clean-up is kept (1 = all of it, the default and exactly as before; below 1 = blended back toward the page before it; 0 = none). Set by the step list's Balloon & Box Fill row.
    crease_fix: float = 0.0       # v0.36.44 (off by default): a fold cutting a page corner through blank paper is blended away (0 = off, 1 = on); see fix_corner_crease
    stain_spot: float = 0.0       # v0.36.44 (off by default): a small grey-brown blotch inside a flesh area is blended away (0 = off, 1 = on); see fix_stain_spots
    cool_fringe: float = 0.0      # v0.36.44 (off by default): the blue cast left on line fringes, halftone greys and paper is eased back (0 = off, 1 = on); see soften_cool_fringe
    centre_art: bool = True       # older inside pages: move the art to the middle of the page (equal empty paper left / right and top / bottom), same page size
    force: tuple = ()             # v0.36.97: steps forced on by hand ('I want to be able to choose to override it'): each runs even where its own check says the page does not need it (FORCE_KEYS)
    record: bool = False          # v0.36.56: write a small <page>.cleaning.json next to each cleaned page (what was done, why it was flagged); off unless asked for (--record / Settings)
    page_kind: str = "auto"       # v0.36.49: what kind of page this is. "auto" = the program decides (as in every earlier version); or set by hand: "paper" (an ordinary scanned page on paper), "full_bleed", "printed_ground", "digital", "modern"; see PAGE_KINDS
    blend_colour: float = 1.0     # v0.36.40: older inside pages: even out the colour inside each outlined area (ageing blotches, a face paler on one side); 0 = off, 1 = full
    color_strength: float = 1.0  # 0 = keep paper tint, 1 = fully neutral
    saturation: float = 1.0
    convert_only: bool = False    # v0.36.69: pass through: nothing is cleaned, the page is only written as the chosen file type (--convert-only / the 'Convert only' tick box)
    # output
    fmt: str = "webp"
    quality: int = 0


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def natural_key(p: Path):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(p))]


def to_u8(x: np.ndarray) -> np.ndarray:
    return np.clip(x * 255.0 + 0.5, 0, 255).astype(np.uint8)


def hexcol(rgb01) -> str:
    return "#%02X%02X%02X" % tuple(int(round(float(c) * 255)) for c in rgb01)


def _edge_profiles(rgb: np.ndarray, band: int = 6, smooth: float = 14.0):
    """Colour of the page's own outer edge along each side (median of a thin strip, smoothed along the side)."""
    H, W = rgb.shape[:2]
    b = max(2, min(band, H // 8, W // 8))

    def prof(strip, axis):
        m = np.median(strip, axis=axis).astype(np.float32)          # (len, 3)
        return cv2.GaussianBlur(m.reshape(-1, 1, 3), (1, 0), 0, sigmaY=smooth).reshape(-1, 3) if smooth else m

    return {"top": prof(rgb[:b], 0), "bottom": prof(rgb[H - b:], 0),
            "left": prof(rgb[:, :b], 1), "right": prof(rgb[:, W - b:], 1)}


WEDGE_INK_DE = 9.0           # an edge position this far (Lab) from the page's paper colour is ink / art, not paper
WEDGE_MIN_PAPER = 0.40        # ... and the edge profiles are made paper-like only when at least this share of the page's edge is paper (a full-bleed cover's is not)


def _page_paper_lab(img: np.ndarray):
    """Paper colour (Lab) of a finished page from its own outer edge, or None when the edge is mostly picture (a page printed to the edge)."""
    pr = _edge_profiles(img)
    allp = np.concatenate([pr[k] for k in pr]).astype(np.float32)
    lab = cv2.cvtColor(np.clip(allp, 0, 1).reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3)
    pale = (lab[:, 0] >= np.percentile(lab[:, 0], 55)) & (np.hypot(lab[:, 1], lab[:, 2]) <= 48.0)
    if pale.sum() < 20:
        return None
    P = np.median(lab[pale], axis=0)
    if P[0] < 70.0 or float(np.hypot(P[1], P[2])) > 40.0:
        return None
    isp = (np.linalg.norm(lab - P, axis=1) <= WEDGE_INK_DE) & (lab[:, 0] >= P[0] - 7.0)
    if float(isp.mean()) < WEDGE_MIN_PAPER:
        return None
    return np.median(lab[isp], axis=0)


def _hex_to_rgb01(h):
    try:
        h = str(h).lstrip("#")
        return [int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]
    except Exception:
        return None


def _as_float(a):
    """The hand tools work on float RGB 0..1. Returns (float32 array, convert-back function) so an 8-bit picture also works, and a
    picture with NaN / inf in it (a corrupt page) is made finite instead of spreading NaN through every blur. (None, identity) for
    anything that is not an H x W x 3 picture."""
    if not isinstance(a, np.ndarray) or a.ndim != 3 or a.shape[2] != 3 or a.size == 0:
        return None, (lambda x: x)
    if a.dtype == np.uint8:
        return a.astype(np.float32) / 255.0, (lambda x: np.clip(x * 255.0 + 0.5, 0, 255).astype(np.uint8))
    if a.dtype.kind != "f":
        return None, (lambda x: x)
    dt = a.dtype
    if dt != np.float32:                                               # float64 / float16 -> float32 (what OpenCV's colour maths takes)
        a = a.astype(np.float32)
    if not bool(np.isfinite(a).all()):
        a = np.nan_to_num(a, nan=0.0, posinf=1.0, neginf=0.0)
    return a, (lambda x: x.astype(dt, copy=False))


def _box_px(box, H, W):
    """A drag box (fractions x0, y0, x1, y1 of the page) as pixels (x0, y0, x1, y1) inside the page, or None when it is not four
    finite numbers. A box that is back to front or off the page simply comes out empty."""
    try:
        v = [float(b) for b in box]
    except Exception:
        return None
    if len(v) != 4 or not all(math.isfinite(x) for x in v):
        return None
    x0, y0 = min(max(int(v[0] * W), 0), W), min(max(int(v[1] * H), 0), H)
    x1, y1 = min(max(int(round(v[2] * W)), 0), W), min(max(int(round(v[3] * H)), 0), H)
    return x0, y0, x1, y1


# --------------------------------------------------------------------------- #
# Lettering: find it, measure it, make it readable (sharpen if blurred, thin if bled, darken if faint)
# --------------------------------------------------------------------------- #
def _odd(n: float) -> int:
    n = int(round(n))
    return n + 1 - n % 2


def program_folder() -> Path:
    """The folder comic_cleaner.py is in (golden and regress_pages are beside it)."""
    here = Path(__file__).resolve().parent
    return here.parent if here.name == "cleaning" else here

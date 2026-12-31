#!/usr/bin/env python3
"""
comic_cleaner.py - batch-clean scanned / aged comic page images.

Takes a folder of page images and writes cleaned copies to a new place:
<output location>/<name of the original folder>/  (originals are never modified).
The output location is configurable and remembered (see --set-output-root). Each page goes through these steps, each of
which measures the page first and only acts when there is something to fix:

  1. Deskew      small rotations (default max 3 deg) found from panel borders
                 and lettering; skipped when the evidence is weak.
  2. Paper/color yellowed or grey paper is measured from the unprinted areas
                 (balloons, gutters, margins) and neutralised; uneven tone
                 (vignetting, darker edges) is flattened with a smooth fit.
                 Pages with no recognisable paper (full-bleed art) are left alone.
  3. Levels      faded blacks are pulled back to black (never crushed).
  4. Denoise     strength is chosen from noise measured on flat paper; clean
                 pages are skipped. Colour noise is smoothed more than detail.
  5. Deblur      blur is measured from edge profiles; a gentle Richardson-Lucy
                 deconvolution restores only the excess blur, with halo
                 suppression and edge-only blending so noise is not amplified.

Requires: Python 3.9+, numpy, opencv-python, Pillow.

Examples
  python comic_cleaner.py "D:\\Comics\\Issue 01"             # -> D:\\Comics\\Cleaned\\Issue 01\\
  python comic_cleaner.py p01.jpg p05.jpg p09.jpg        # several chosen files, one at a time
  python comic_cleaner.py "Issue 01" -o out --compare    # also write before/after sheets
  python comic_cleaner.py "Issue 01" --analyze           # report only, write nothing
  python comic_cleaner.py "Issue 01" --preset light --format png --cbz
  python comic_cleaner.py "Series" -r --no-deblur        # recurse into sub-folders
"""
from __future__ import annotations

__version__ = "0.37.67"   # bump on every iteration; add a line to CHANGELOG.txt

import argparse
import collections
import csv
import hashlib
import json
import math
import multiprocessing
import os
import warnings
import queue
import re
import shutil
import sys
import threading
import time
import zipfile
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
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


LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)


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


PRESETS = {
    "light": dict(denoise=0.6, deblur=0.6, color_strength=0.8, light_strength=0.6),
    "normal": dict(),
    "strong": dict(denoise=1.5, deblur=1.5, max_angle=4.0, max_gain=3.6, light_strength=1.3),
}


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def natural_key(p: Path):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(p))]


def to_u8(x: np.ndarray) -> np.ndarray:
    return np.clip(x * 255.0 + 0.5, 0, 255).astype(np.uint8)


def hexcol(rgb01) -> str:
    return "#%02X%02X%02X" % tuple(int(round(float(c) * 255)) for c in rgb01)


# --------------------------------------------------------------------------- #
# I/O
# --------------------------------------------------------------------------- #
class PageError(Exception):
    """v0.37.35 (harden): a page that cannot be cleaned, said in plain words (too big for this computer, ...)."""


PAGE_GB_PER_MPX = 0.36        # v0.37.35: memory one cleaning needs, measured: 6.3 Mpx -> 2.2 GB at its peak (a 24 Mpx page ran a 7 GB machine out of memory)
PAGE_GB_BASE = 0.3            # ... plus this for the program itself
PAGE_RAM_SHARE = 0.75         # a page is refused when it would need more than this share of the computer's memory on its own


def ram_gb():
    """The computer's memory (GB), or None when it cannot be read."""
    try:
        if sys.platform == "win32":
            import ctypes

            class _MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                            ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong), ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
            ms = _MS()
            ms.dwLength = ctypes.sizeof(_MS)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
                return ms.ullTotalPhys / 2 ** 30
            return None
        total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30
        try:                                               # a container's own limit, when lower (Linux cgroups)
            for f in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
                if os.path.exists(f):
                    v = open(f).read().strip()
                    if v.isdigit() and int(v) < total * 2 ** 30:
                        total = int(v) / 2 ** 30
                    break
        except Exception:
            pass
        return total
    except Exception:
        return None


def page_gb(mpx: float) -> float:
    """About how much memory cleaning a page of `mpx` megapixels needs at its peak (GB)."""
    return PAGE_GB_BASE + PAGE_GB_PER_MPX * max(0.0, float(mpx))


def page_size(path):
    """(width, height) from the file's header, without decoding the picture; None when it is not a readable picture."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)   # (only the size is read here; check_page_fits decides)
            with Image.open(path) as im:
                return im.size
    except Exception:
        return None


def check_page_fits(path, ram=None):
    """v0.37.35: refuse, before it is decoded, a page too big to clean on this computer (a 9000 x 14000 scan needed ~46 GB and stopped
    the whole run when the computer ran out of memory). Raises PageError."""
    sz = page_size(path)
    if not sz:
        return
    mpx = sz[0] * sz[1] / 1e6
    ram = ram_gb() if ram is None else ram
    need = page_gb(mpx)
    if ram and need > PAGE_RAM_SHARE * ram:
        raise PageError("too big to clean on this computer: %d x %d pixels (%.0f megapixels) would need about %.0f GB of memory, and this computer "
                        "has %.0f GB. Scan it smaller (600 dpi or less: about %.0f megapixels fit)"
                        % (sz[0], sz[1], mpx, need, ram, max(1.0, (PAGE_RAM_SHARE * ram - PAGE_GB_BASE) / PAGE_GB_PER_MPX)))


def output_whole(path) -> bool:
    """v0.37.35: True when a page already in the output folder is a whole picture file (not empty, not cut off)."""
    try:
        if Path(path).stat().st_size == 0:
            return False
        readable_quick(path)
        return True
    except Exception:
        return False


def max_mpx(paths, ram=None) -> float:
    """The biggest page's megapixels (pages too big to be cleaned at all are left out: they are refused)."""
    ram = ram_gb() if ram is None else ram
    m = 0.0
    for p in paths:
        sz = page_size(p)
        if sz:
            mp = sz[0] * sz[1] / 1e6
            if not ram or page_gb(mp) <= PAGE_RAM_SHARE * ram:
                m = max(m, mp)
    return m


def memory_workers(paths, wanted: int, ram=None) -> int:
    """v0.37.35: how many pages may be cleaned at once so that `wanted` of the biggest ones fit in memory together (at least 1)."""
    ram = ram_gb() if ram is None else ram
    if not ram:
        return wanted
    need = page_gb(max_mpx(paths, ram))
    return max(1, min(wanted, int((0.85 * ram - 1.0) // max(need, 0.5))))


def friendly_error(e) -> str:
    """v0.37.35 (harden): what went wrong with a page, in plain words, with the technical message after it in brackets."""
    tech = "%s: %s" % (type(e).__name__, e)
    msg = "%s" % e
    if isinstance(e, PageError):
        return msg
    if isinstance(e, MemoryError):
        return "not enough memory to clean this page - close other programs, or clean fewer pages at once (%s)" % tech
    if isinstance(e, FileNotFoundError):
        return "the file is gone - it was moved, renamed or deleted after it was chosen (%s)" % tech
    if isinstance(e, PermissionError):
        return "Windows did not allow the file to be read or written - it may be open in another program, read-only, or in a protected folder (%s)" % tech
    if isinstance(e, OSError) and getattr(e, "errno", None) == 28 or "No space left" in msg:
        return "the disk is full (%s)" % tech
    if type(e).__name__ == "UnidentifiedImageError":
        try:
            fn = getattr(e, "filename", None) or msg.split("'")[1]
            if Path(fn).is_file() and Path(fn).stat().st_size == 0:
                return "the file is empty (0 bytes) - it was not copied or downloaded fully (%s)" % tech
        except Exception:
            pass
        return "not a picture file, or the file is damaged (%s)" % tech
    if "truncated" in msg or "broken data stream" in msg or "image file is truncated" in msg:
        return "the file is cut off or damaged: part of the picture is missing. Copy or download it again (%s)" % tech
    if type(e).__name__ == "DecompressionBombError":
        return "the picture is far too big to open (%s)" % tech
    return tech


def load_rgb(path: Path):
    """Return (float32 RGB in 0..1, meta dict). v0.37.35: a page too big for this computer's memory is refused first (PageError)."""
    check_page_fits(path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", Image.DecompressionBombWarning)      # (the size was checked just above against this computer's memory)
        im0 = Image.open(path)
    with im0 as im:
        im.load()
        meta = dict(
            dpi=im.info.get("dpi"),
            icc=im.info.get("icc_profile") if im.mode in ("RGB", "L") else None,
            gray=im.mode in ("L", "1", "I;16", "I;16L", "I;16B", "I"),
        )
        im = ImageOps.exif_transpose(im)
        if im.mode in ("I;16", "I;16L", "I;16B", "I"):
            arr = np.asarray(im).astype(np.float32)
            arr /= 65535.0 if arr.max() > 255 else 255.0
            rgb = np.repeat(np.clip(arr, 0, 1)[..., None], 3, axis=2)
        else:
            if im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info):
                im = im.convert("RGBA")
                bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
                im = Image.alpha_composite(bg, im)
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8).astype(np.float32) / 255.0
    return np.ascontiguousarray(rgb), meta


# --------------------------------------------------------------------------- #
# WebP (small files): one save, and a look at the result (webp_small)
# --------------------------------------------------------------------------- #
WEBP_LOSSLESS_CHECK = 1.5  # v0.37.10: the real lossless file is made (to keep the smaller) only when a fast lossless pass is within 1.5x of the lossy file


def replace_file(tmp, dst, tries=40):
    """Give a finished file its real name (one step: the old file stays whole until then). Windows does not replace a file another program
    has open: wait a moment and try again (about 2 s)."""
    for left in range(tries, -1, -1):
        try:
            os.replace(tmp, dst)
            return
        except PermissionError:
            if not left:
                raise
            time.sleep(0.05)


# v0.37.52 ('I think the webp compression could go lower without losing image quality. The files are pretty big still'): one save at 85; only when the
# check below sees a difference, one more at 92, then 97; exact (lossless) when that differs too. Cleaned pages went through a search with stricter limits
# (v0.37.10) that half of them failed at every quality: those were written lossless, 4 to 11 MB a page. 24 real pages: every one passes at 85, 14 at 80.
QUICK_QS = (85, 92, 97)
QUICK_LIGHT = 12                   # brightness (0-255) in the worst 0.1% of the page. 30 pages of 10 of the owner's books: 7 at most at q92, 11 at q85, 16 at q75
QUICK_BLOCK = 5.0                  # ... on average in the worst 16 px block (4 at most at q92)
QUICK_COLOUR = 20                  # colour, at the half resolution WebP keeps, in the worst 0.1% (10 at most; thin pure red letters on pure blue: 55)


def is_jpeg(path) -> bool:
    """A JPG by its content, whatever its name says."""
    try:
        with open(path, "rb") as f:
            return f.read(3) == b"\xff\xd8\xff"
    except OSError:
        return False


def quick_workers() -> int:
    """How many JPG pages are converted at once: each takes one core and about 0.2 GB. Two are left for the window."""
    n = max(1, min(12, (os.cpu_count() or 1) - 2))
    ram = ram_gb()
    return max(1, min(n, int(ram * 0.25 / 0.2))) if ram else min(n, 4)


def quick_difference(a: np.ndarray, b: np.ndarray):
    """(brightness, worst block, colour) between two RGB uint8 pictures of one size, in under 0.1 s: see QUICK_LIGHT, QUICK_BLOCK, QUICK_COLOUR."""
    def worst(x):
        h = cv2.calcHist([x], [0], None, [256], [0, 256]).ravel()[::-1]
        return 255 - int(np.searchsorted(np.cumsum(h), 0.001 * x.size))
    h, w = a.shape[:2]
    d = cv2.absdiff(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), cv2.cvtColor(b, cv2.COLOR_RGB2GRAY))
    block = float(cv2.resize(d, (max(1, w // 16), max(1, h // 16)), interpolation=cv2.INTER_AREA).max())
    half = (max(1, w // 2), max(1, h // 2))
    c = cv2.absdiff(*(cv2.cvtColor(cv2.resize(x, half, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2LAB) for x in (a, b)))
    return worst(d), block, worst(cv2.max(cv2.extractChannel(c, 1), cv2.extractChannel(c, 2)))


def _quick_same(d) -> bool:
    return d[0] <= QUICK_LIGHT and d[1] <= QUICK_BLOCK and d[2] <= QUICK_COLOUR


def webp_small(im: Image.Image, kw: dict, method: int):
    """v0.37.52: the page as a small WebP that looks like the original: (bytes, quality), or (None, None) when WebP cannot hold it (it halves the
    colour detail: thin pure red on pure blue)."""
    import io
    ref = np.asarray(im.convert("RGB"))
    for q in QUICK_QS:
        buf = io.BytesIO()
        im.save(buf, "WEBP", quality=q, method=method, **kw)
        if _quick_same(quick_difference(ref, np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB")))):
            return buf.getvalue(), q
    return None, None


def jpeg_to_webp(src, dst, cut=0) -> str:
    """v0.37.51 ('It should be quicker'; 'Could it do one pass ... and if that creates issue than slightly bump it up and try again?'): a JPG page
    saved as WebP without the search for the smallest file (save_image tried about 6 qualities, 11 s of work a page, and when none passed its
    strict test wrote a lossless file, often bigger than the JPG). See webp_small; exact (lossless) when that finds no lossy one. Written like
    save_image: the file gets its name when it is whole. `cut` (v0.37.66): rows left off the bottom (a website's banner)."""
    import io
    check_page_fits(src)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", Image.DecompressionBombWarning)
        im0 = Image.open(src)
    with im0 as im:
        im.load()
        kw = {"icc_profile": im.info["icc_profile"]} if im.mode in ("RGB", "L") and im.info.get("icc_profile") else {}
        im = ImageOps.exif_transpose(im)
        im = im if im.mode in ("RGB", "L") else im.convert("RGB")
        im = im.crop((0, 0, im.width, im.height - cut)) if cut else im
    data, q = webp_small(im, kw, 2)
    msg = "webp q%s" % q
    if data is None:
        buf = io.BytesIO()
        im.save(buf, "WEBP", lossless=True, quality=50, method=2, exact=True, **kw)
        data, msg = buf.getvalue(), "webp lossless (lossy was visibly different)"
    dst = Path(dst)
    tmp = dst.with_name(dst.name + ".tmp")
    try:
        tmp.write_bytes(data)
        replace_file(tmp, dst)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    return msg


def save_image(rgb_u8: np.ndarray, dst: Path, meta: dict, quality: int) -> str:
    """Write the image. For WebP: quality 0 = a small file that looks the same
    (see webp_small), 100 = lossless, 1-99 = fixed lossy quality.
    Returns a short description of what was written (e.g. 'webp q92').
    v0.37.35 (harden: 'never lose work'): written to <name>.tmp and only then given its name, so a crash, a power cut or a full disk while
    it is written never leaves a half file - and never spoils the earlier good one it replaces. The .tmp is removed when writing fails."""
    dst = Path(dst)
    tmp = dst.with_name(dst.name + ".tmp")
    try:
        msg = _save_image(rgb_u8, dst, meta, quality, tmp)
        replace_file(tmp, dst)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    return msg


def _save_image(rgb_u8: np.ndarray, dst: Path, meta: dict, quality: int, into: Path) -> str:
    """save_image's writing: the file type comes from `dst`, the bytes go to `into`."""
    im = Image.fromarray(rgb_u8, "RGB")
    if meta.get("gray"):
        im = im.convert("L")
    kw = {}
    if meta.get("dpi"):
        kw["dpi"] = meta["dpi"]
    ext = dst.suffix.lower()
    if ext in (".jpg", ".jpeg"):
        if meta.get("icc"):
            kw["icc_profile"] = meta["icc"]
        im.save(into, "JPEG", quality=quality, subsampling=0, optimize=True, **kw)
        return "jpg q%d" % quality
    elif ext == ".png":
        if meta.get("icc"):
            kw["icc_profile"] = meta["icc"]
        im.save(into, "PNG", compress_level=6, **kw)
        return "png"
    elif ext == ".webp":
        if meta.get("icc"):
            kw["icc_profile"] = meta["icc"]
        kw.pop("dpi", None)
        if meta.get("canvas_dpi"):               # v0.36.44: WebP has no dpi argument: the 300 x 300 DPI of a canvas page goes in its EXIF block (XResolution, YResolution, unit inch)
            try:
                ex = im.getexif()
                ex[282], ex[283], ex[296] = float(meta["canvas_dpi"]), float(meta["canvas_dpi"]), 2
                kw["exif"] = ex.tobytes()
            except Exception:
                pass
        if quality >= 100:                       # lossless: pixel-exact
            im.save(into, "WEBP", lossless=True, quality=100, method=4, exact=True, **kw)
            return "webp lossless"
        if quality <= 0:                         # automatic: small, and looks the same
            data, q = webp_small(im, kw, 4)
            if data is None:                     # nothing lossy is good enough -> lossless
                im.save(into, "WEBP", lossless=True, quality=100, method=4, exact=True, **kw)
                return "webp lossless (lossy was visibly different)"
            import io                            # v0.37.10 ('sometimes small is bigger'): never larger than lossless - flat (digital) art
            quick = io.BytesIO()                 # can be smaller lossless than lossy at a high quality; then the exact file is written.
            im.save(quick, "WEBP", lossless=True, quality=0, method=1, exact=True)   # a fast lossless pass (about 2 s for a big scan; at most ~20%
            buf = io.BytesIO()                                                           # larger than the real one - method 0 is far off on flat art)
            if quick.tell() <= WEBP_LOSSLESS_CHECK * len(data):
                im.save(buf, "WEBP", lossless=True, quality=100, method=4, exact=True, **kw)
            if buf.tell() and buf.tell() <= len(data):
                into.write_bytes(buf.getvalue())
                return "webp lossless (smaller than lossy q%d)" % q
            into.write_bytes(data)
            return "webp q%d" % q
        im.save(into, "WEBP", quality=quality, method=4, **kw)
        return "webp q%d" % quality
    else:
        im.save(into, format=Image.registered_extensions().get(ext) or ext.lstrip(".").upper(), **kw)
        return ext.lstrip(".")
    return ""


def same_file_type(a, b) -> bool:
    """True when two file names are of the same picture type (.jpg and .jpeg are one type)."""
    norm = {".jpeg": ".jpg", ".tiff": ".tif"}
    a, b = Path(a).suffix.lower(), Path(b).suffix.lower()
    return norm.get(a, a) == norm.get(b, b)


def readable_quick(src):
    """v0.37.20 ('if the original image that is being converted is already the file type it is being converted to... simply copy it ... without
    any processing'): a light check that a page's file is whole before it is copied byte for byte - a JPEG is read through at 1/8 size (a cut-off
    file still fails), other types by their own check (PNG CRCs, ...). Raises like load_rgb when it is not readable."""
    with Image.open(src) as im:
        if im.format == "JPEG":
            im.draft("RGB", (max(1, im.width // 8), max(1, im.height // 8)))
            im.load()
        else:
            im.verify()


def copy_page(src, dst) -> str:
    """Copy a page's file byte for byte (nothing is encoded again); the copy only takes its name once it is complete."""
    dst = Path(dst)
    tmp = dst.with_name(dst.name + ".tmp")
    try:
        shutil.copyfile(src, tmp)
        replace_file(tmp, dst)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    return "copied as it is"


def _same_name(path):
    """The files beside `path` (itself not included) with the same name and another picture ending: page_01.png -> page_01.webp, page_01.JPG ..."""
    path, out = Path(path), []
    for ext in sorted(IMAGE_EXTS):
        for e in (ext, ext.upper()):
            q = path.with_suffix(e)
            if q.name == path.name or not q.is_file():
                continue
            if any(os.path.samefile(q, o) for o in [path] + out if o.exists()):      # Windows: page_01.PNG and page_01.png are one file
                continue
            out.append(q)
    return out


def old_copies(src, dst):
    """v0.36.70: the copies of this page an earlier run left in the output folder under another file type. None when the originals' folder holds two pages of this name (a.jpg and
    a.png: the other file may be the other page's) or when `dst` is in the originals' folder."""
    src, dst = Path(src), Path(dst)
    if src.resolve().parent == dst.resolve().parent or _same_name(src):
        return []
    return [q for q in _same_name(dst) if not os.path.samefile(q, src)]


def remove_old_copies(src, dst):
    """v0.36.70: once the page is safely written as `dst`, take away its older copies of another file type, so a page is in the output folder once. Returns (names removed, names that
    could not be removed). Never raises, and removes nothing when `dst` is not there."""
    gone, left = [], []
    try:
        dst = Path(dst)
        if dst.is_file() and dst.stat().st_size > 0:
            for q in old_copies(src, dst):
                try:
                    q.unlink()
                    gone.append(q.name)
                except OSError:                          # open in another program, read-only
                    left.append(q.name)
    except Exception:
        pass
    return gone, left


def write_working(rgb_u8, dst) -> str:
    """v0.36.71: a processed page as the window keeps it until Finalize: exact (PNG, lightly packed, so it is quick). It takes its name only when it is complete; a moment is
    allowed for a reader that still has the older one open (Windows does not replace an open file)."""
    dst = Path(dst)
    tmp = dst.with_name(dst.name + ".tmp")
    Image.fromarray(rgb_u8, "RGB").save(tmp, "PNG", compress_level=1)
    for left in range(40, -1, -1):
        try:
            os.replace(tmp, dst)
            break
        except PermissionError:
            if not left:
                raise
            time.sleep(0.05)
    return "processed"


def read_working(path):
    """The page write_working kept, as an array (exactly the pixels that were written)."""
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def make_compare(before: np.ndarray, after: np.ndarray, dst: Path, max_h: int = 1100):
    """Side-by-side sheet. The two images may differ slightly in size (straightening
    crops a few pixels), so each is scaled to the same display height."""
    h = min(before.shape[0], max_h)

    def prep(a):
        a = to_u8(a) if a.dtype != np.uint8 else a
        return cv2.resize(a, (max(1, round(a.shape[1] * h / a.shape[0])), h), interpolation=cv2.INTER_AREA)

    a, b = prep(before), prep(after)
    sep = np.full((a.shape[0], 10, 3), 90, np.uint8)
    sheet = Image.fromarray(np.hstack([a, sep, b]), "RGB")
    d = ImageDraw.Draw(sheet)
    for x, label in ((8, "BEFORE"), (a.shape[1] + 18, "AFTER")):
        d.rectangle([x - 4, 6, x + 62, 22], fill=(0, 0, 0))
        d.text((x, 8), label, fill=(255, 255, 255))
    dst.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(dst, "JPEG", quality=88)


# --------------------------------------------------------------------------- #
# 1. Deskew
# --------------------------------------------------------------------------- #
def _refine_skew(edges: np.ndarray, coarse: float, span: float = 0.7, step: float = 0.05):
    """Fine-tune the angle by maximising row/column edge-projection sharpness."""
    h, w = edges.shape
    e = cv2.dilate(edges, np.ones((2, 2), np.uint8)).astype(np.float32) / 255.0
    centre = (w / 2.0, h / 2.0)
    angles = np.arange(coarse - span, coarse + span + 1e-9, step)
    scores = []
    for a in angles:
        M = cv2.getRotationMatrix2D(centre, float(a), 1.0)
        r = cv2.warpAffine(e, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
        scores.append(float((r.sum(1) ** 2).sum() + (r.sum(0) ** 2).sum()))
    scores = np.array(scores)
    i = int(scores.argmax())
    if i in (0, len(scores) - 1):
        return None  # no interior peak: the evidence is not clean enough
    y0, y1, y2 = scores[i - 1], scores[i], scores[i + 1]
    denom = y0 - 2 * y1 + y2
    off = 0.5 * (y0 - y2) / denom if denom != 0 else 0.0
    return float(angles[i] + np.clip(off, -1, 1) * step)


def _profile_skew(gray: np.ndarray, max_angle: float):
    """Second opinion on the page's tilt for pages whose straight lines are hand-drawn and wobbly: rotate the dark
    printing through a range of small angles and take the angle at which panel borders and gutters line up best
    (sharpest row / column projections). Returns (angle_deg, gain) where gain is how much sharper the best angle is
    than no rotation (1.0 = no better); the angle uses the same sign as estimate_skew."""
    H, W = gray.shape
    s = min(1.0, 900.0 / max(H, W))
    g = cv2.resize(gray, (max(8, round(W * s)), max(8, round(H * s))), interpolation=cv2.INTER_AREA) if s < 1 else gray
    dark = (g < 0.35).astype(np.float32)
    h, w = dark.shape
    angs = np.arange(-max_angle, max_angle + 1e-6, 0.1)
    score = np.zeros(len(angs))
    for i, a in enumerate(angs):
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), float(a), 1.0)
        r = cv2.warpAffine(dark, M, (w, h), flags=cv2.INTER_LINEAR)
        r = r[int(0.04 * h):h - int(0.04 * h), int(0.04 * w):w - int(0.04 * w)]       # ignore the rotated border
        score[i] = float((np.diff(r.sum(1)) ** 2).sum() + (np.diff(r.sum(0)) ** 2).sum())
    score = np.convolve(score, np.ones(3) / 3.0, mode="same")
    k = int(np.argmax(score[1:-1])) + 1 if len(score) > 2 else int(np.argmax(score))
    at0 = score[int(np.argmin(np.abs(angs)))]
    return float(angs[k]), float(score[k] / max(at0, 1e-9))


_CANNY_LOCK = threading.Lock()


def canny_same_everywhere(img8: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """cv2.Canny that gives the same edges on every computer. OpenCV cuts the picture into one strip per thread and the strip
    borders change which weak edges are kept, so one page gave a slightly different edge map - and so a slightly different
    straightening angle and a sub-pixel different page - on a 2-core and on a 16-core PC. Here it runs on one thread (a few ms);
    the lock keeps two workers from changing the thread count under each other."""
    with _CANNY_LOCK:
        try:
            n = int(cv2.getNumThreads())
        except Exception:
            n = 0
        try:
            cv2.setNumThreads(1)
            return cv2.Canny(img8, lo, hi, L2gradient=True)
        finally:
            if n > 0:
                cv2.setNumThreads(n)


SKEW_PROFILE_STRONG = 2.0     # the projection method's angle is taken on its own when it beats 'no rotation' by this much (1.06 when the straight lines agree; Willie Williams 27: 2.6; the usfaf016 cover, 1.6, is left as 0.36.81 had it)


def estimate_skew(rgb: np.ndarray, max_angle: float):
    """Return (angle_deg, confidence, n_lines). Positive = rotate counter-clockwise
    (OpenCV convention) to straighten the page."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    H, W = gray.shape
    s = min(1.0, 1600.0 / max(H, W))
    if s < 1.0:
        gray = cv2.resize(gray, (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA)
    g8 = to_u8(cv2.GaussianBlur(gray, (0, 0), 1.0))
    sh, sw = g8.shape
    mag = cv2.magnitude(cv2.Sobel(g8, cv2.CV_32F, 1, 0, ksize=3),
                        cv2.Sobel(g8, cv2.CV_32F, 0, 1, ksize=3))
    hi = float(np.percentile(mag, 93))
    if hi < 40:
        return 0.0, 0.0, 0
    edges = canny_same_everywhere(g8, 0.5 * hi, hi)

    m = min(sh, sw)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 1800, threshold=int(0.10 * m),
                            minLineLength=int(0.18 * m), maxLineGap=int(0.02 * max(sh, sw)))
    if lines is None:
        return 0.0, 0.0, 0

    lim = max_angle + 2.0
    devs, wts = [], []
    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
        dx, dy = float(x2 - x1), float(y2 - y1)
        a = math.degrees(math.atan2(dy, dx))
        if a > 90:
            a -= 180
        elif a <= -90:
            a += 180
        if abs(a) <= lim:                    # roughly horizontal
            dev = a
        elif abs(a) >= 90 - lim:             # roughly vertical
            dev = a - math.copysign(90.0, a)
        else:
            continue                         # intentionally angled art
        devs.append(dev)
        wts.append(math.hypot(dx, dy))
    if len(devs) < 3:
        return 0.0, 0.0, len(devs)

    devs, wts = np.array(devs), np.array(wts)
    order = np.argsort(devs)
    cum = np.cumsum(wts[order])
    med = float(devs[order][np.searchsorted(cum, cum[-1] / 2.0)])
    agree = np.abs(devs - med) <= 0.4
    conf = float(wts[agree].sum() / wts.sum())
    n = int(agree.sum())
    if n < 3 or conf < 0.55:
        # hand-drawn panel borders are rarely dead straight: ask the projection method, and accept its angle only if it
        # clearly beats "no rotation" and agrees with where the (scattered) straight lines are centred
        try:
            pa, gain = _profile_skew(gray, max_angle)
        except Exception:
            return 0.0, conf, n
        if abs(pa - med) <= 0.5 and gain >= 1.06 and abs(pa) >= 0.15:
            return float(pa), max(conf, 0.56), n
        if gain >= SKEW_PROFILE_STRONG and abs(pa) >= 0.15:
            # v0.36.82 ('page crooked', Willie Williams 27: 0.8 deg): where the long straight lines are mostly drawn art at many angles their centre says little,
            # and the rows of the page lining up this much better is evidence enough on its own
            return float(pa), max(conf, 0.56), n
        return 0.0, conf, n

    refined = _refine_skew(edges, med)
    angle = refined if (refined is not None and abs(refined - med) <= 0.7) else med
    return float(angle), conf, n


def rotate_inset(W: int, H: int, angle: float):
    """Margins (x, y) that rotation leaves without real image data."""
    t = math.radians(abs(angle))
    sn, cs = math.sin(t), math.cos(t)
    return (int(math.ceil(H / 2.0 * sn + W / 2.0 * (1 - cs))) + 4,
            int(math.ceil(W / 2.0 * sn + H / 2.0 * (1 - cs))) + 4)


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


def _paper_edge_profiles(rgb: np.ndarray):
    """v0.36.39: 'there is a smudge added on the right near the top.' The empty corner wedges that straightening leaves are filled from the page's own edge colour, but where
    the picture runs to the page edge (a panel border, dark art) that colour is INK, and it was smeared across the wedge. Edge positions that are not paper (more than
    WEDGE_INK_DE from the page's paper colour, or clearly darker) are replaced by the paper colour found along the same side (interpolated between the paper positions
    around them); a page whose edge is mostly not paper (a cover printed to the edge) keeps the plain edge colour as before."""
    pr = _edge_profiles(rgb)
    allp = np.concatenate([pr[k] for k in pr]).astype(np.float32)
    lab = cv2.cvtColor(np.clip(allp, 0, 1).reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3)
    pale = (lab[:, 0] >= np.percentile(lab[:, 0], 55)) & (np.hypot(lab[:, 1], lab[:, 2]) <= 48.0)
    if pale.sum() < 20:
        return pr
    P = np.median(lab[pale], axis=0)
    isp = (np.linalg.norm(lab - P, axis=1) <= WEDGE_INK_DE) & (lab[:, 0] >= P[0] - 7.0)
    if float(isp.mean()) < WEDGE_MIN_PAPER:
        return pr
    Pm = np.median(allp[isp], axis=0)
    out, i0 = {}, 0
    for k in pr:
        n = len(pr[k]); ok = isp[i0:i0 + n]; i0 += n
        if ok.all():
            out[k] = pr[k]
            continue
        if not ok.any():
            out[k] = np.tile(Pm, (n, 1)).astype(np.float32)
            continue
        idx = np.nonzero(ok)[0]
        v = np.stack([np.interp(np.arange(n), idx, pr[k][idx, c]) for c in range(3)], 1).astype(np.float32)
        out[k] = cv2.GaussianBlur(v.reshape(-1, 1, 3), (1, 0), 0, sigmaY=14.0).reshape(-1, 3)
    return out


def rotated_page_cuts(W: int, H: int, angle: float):
    """Straightening by `angle` on the padded canvas leaves empty corner wedges that are filled from the page's edge colour. The cuts
    (left, top, right, bottom) in canvas pixels that remove every filled pixel by keeping the biggest axis-aligned rectangle of real
    picture (found side by side, so it need not be centred). A cover is cut back to this, so nothing invented stays on it."""
    th = math.radians(abs(angle))
    sn, cs = math.sin(th), math.cos(th)
    nW, nH = int(math.ceil(W * cs + H * sn)), int(math.ceil(W * sn + H * cs))
    M = cv2.getRotationMatrix2D((W / 2.0, H / 2.0), angle, 1.0)
    M[0, 2] += (nW - W) / 2.0
    M[1, 2] += (nH - H) / 2.0
    valid = cv2.warpAffine(np.ones((H, W), np.float32), M, (nW, nH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    bad = cv2.dilate((valid < 0.999).astype(np.uint8), np.ones((3, 3), np.uint8))      # (a pixel of margin: the resampled edge is blended)
    if not bad.any():
        return (0, 0, 0, 0)
    ii = cv2.integral(bad)                                   # sum of invalid pixels in any rectangle, in O(1)
    def cnt(y0, y1, x0, x1):
        return int(ii[y1, x1] - ii[y0, x1] - ii[y1, x0] + ii[y0, x0])
    l, t, r, b = 0, 0, nW, nH                                # the rectangle is [t:b, l:r]
    while r - l > 64 and b - t > 64:
        sides = {"l": cnt(t, b, l, l + 1), "r": cnt(t, b, r - 1, r), "t": cnt(t, t + 1, l, r), "b": cnt(b - 1, b, l, r)}
        k, n = max(sides.items(), key=lambda kv: kv[1])
        if n == 0:
            break
        if k == "l": l += 1
        elif k == "r": r -= 1
        elif k == "t": t += 1
        else: b -= 1
    if r - l <= 64 or b - t <= 64:
        return (0, 0, 0, 0)
    return (l, t, nW - r, nH - b)


TRIM_INK_DE = 7.0        # a real pixel this far (Lab) from the page's paper colour is ink / art, not blank paper
TRIM_INK_STRONG = 45.0   # a piece of ink with a pixel this far (Lab) from the paper is real print (black ink, strong colour), not a faint speck of dirt
TRIM_BIG_AREA = 300      # ... and a pale piece at least this big (and TRIM_SPECK long) is a part of the picture too
TRIM_SPECK = 14
TRIM_PIECE_AREA = 120    # a dark piece at least this big counts as art wherever it is (a page number); smaller ones only beside big art
TRIM_NEAR_FRAC = 0.03    # 'beside' = within this share of the short side
TRIM_KEEP_FRAC = 0.020   # paper kept clear of the art (share of the short side, at least TRIM_KEEP_MIN px): a trim never leaves less margin than this
TRIM_KEEP_MIN = 6
TRIM_MIN = 3             # a trim smaller than this is not worth making
TRIM_EDGE_STAIN = 20.0   # a piece that touches the page's outer edge and is no stronger than this (Lab) is edge staining or a scan shadow, not art: it never decides where the art is
TRIM_MAX_FRAC = 0.12     # never trim more than this share of a side (v0.36.41: back to 0.12; 0.36.40 had 0.15, which cut too much of a worn edge)


def rotation_wedge_depths(W: int, H: int, angle: float):
    """How far (left, top, right, bottom, in canvas pixels) each side of a padded straightening has to be cut to remove every filled wedge (the biggest rectangle of
    real picture, see rotated_page_cuts), and the mask of real picture (True) / filled wedge (False) on that canvas. Returns (cuts, real)."""
    th = math.radians(abs(angle))
    sn, cs = math.sin(th), math.cos(th)
    nW, nH = int(math.ceil(W * cs + H * sn)), int(math.ceil(W * sn + H * cs))
    M = cv2.getRotationMatrix2D((W / 2.0, H / 2.0), angle, 1.0)
    M[0, 2] += (nW - W) / 2.0
    M[1, 2] += (nH - H) / 2.0
    valid = cv2.warpAffine(np.ones((H, W), np.float32), M, (nW, nH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    good = cv2.erode((valid >= 0.999).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0      # (the resampled edge is blended: a pixel of margin)
    return rotated_page_cuts(W, H, angle), good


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


def trim_blank_edges(img: np.ndarray, W: int, H: int, angle: float, rim=None, centre: bool = True, legacy: bool = False):
    """v0.36.39: 'the inside pages: you fixed the skew and there is a thin white section down the left side that is not part of the page. This is the part I want to
    trim. If a page is deskewed, we should try to maintain the original page size and trim down the empty space if possible.' Straightening on a padded canvas leaves
    empty corner wedges (filled with paper) and the damaged rim of a scan (rebuilt as paper) is not part of the page either. Step 1: for each side, the rim / wedge zone is
    cut off as far as it is EMPTY: the cut never goes past the deepest wedge or rebuilt rim of that side, and stops short of the first art (ink, lettering, a panel border),
    so no picture is ever cut; where art reaches the edge the border stays (a badly skewed page keeps the border it needs).
    Step 2 ('try to put the art centered with equal white space to the left and to the right or top and bottom'): the wider of two opposite margins is trimmed down to
    the narrower one (never below a small clear margin), so the art sits in the middle of the page. Only empty paper is ever removed.
    `img` is the finished padded page (W x H = the scan before straightening), `rim` the {side: px} the page-side rebuild painted. Returns (l, t, r, b) pixels to cut."""
    h, w = img.shape[:2]
    depths, good = rotation_wedge_depths(W, H, angle)
    if good.shape != (h, w):
        return (0, 0, 0, 0)
    ext = _art_margins(img, good, legacy=legacy)
    if ext is None:
        return (0, 0, 0, 0)
    m, keep = ext
    rim = rim or {}
    limit = {"left": max(depths[0], int(rim.get("left", 0))), "top": max(depths[1], int(rim.get("top", 0))),
             "right": max(depths[2], int(rim.get("right", 0))), "bottom": max(depths[3], int(rim.get("bottom", 0)))}
    cap = int(TRIM_MAX_FRAC * min(h, w))
    # step 1: a side's wedge / rim zone is cut only when that takes ALL of it and leaves a clear margin (a partial cut would only eat the page's real margin and leave the wedge)
    cut = {}
    for side in m:
        full = min(limit[side], cap)
        cut[side] = full if (full >= TRIM_MIN and m[side] - full >= keep) else 0
    # step 2: equal white space left / right and top / bottom (the wider margin is trimmed down to the narrower one, never below the clear margin)
    if centre:
        for a_, b_ in (("left", "right"), ("top", "bottom")):
            ra, rb = m[a_] - cut[a_], m[b_] - cut[b_]
            M = max(min(ra, rb), keep)
            if abs(ra - rb) >= 2 * TRIM_MIN:
                for s_, rem in ((a_, ra), (b_, rb)):
                    if rem > M:
                        cut[s_] += rem - M
    return (cut["left"], cut["top"], cut["right"], cut["bottom"])


def _art_margins(img: np.ndarray, good=None, small_near: bool = True, legacy: bool = False):
    """The empty paper between the art and each side of a finished page: ({side: px}, clear margin px) or None (no paper to judge by, or no art found).
    What counts as art: a big piece of ink (a panel border, lettering, even a pale one), a dark or strongly coloured piece of some size (a page number), or a small dark piece
    right beside big art (a full stop, a letter's dot). The specks and hair lines of dirt that are left in a margin are not, so one speck does not decide where the art is.
    `good` (optional) is the mask of real picture (not the filled corner wedges of a straightened page). `small_near` False leaves out the third kind (small dark pieces beside big art): used
    to centre the art, where a few dark specks of dirt near the frame must not decide where the art is."""
    h, w = img.shape[:2]
    P = _page_paper_lab(img)
    if P is None:
        return None
    keep = max(TRIM_KEEP_MIN, int(round(TRIM_KEEP_FRAC * min(h, w))))
    lab = cv2.cvtColor(cv2.GaussianBlur(np.ascontiguousarray(img, dtype=np.float32), (0, 0), 0.8), cv2.COLOR_RGB2LAB)
    de = np.linalg.norm(lab - P[None, None, :], axis=2)
    ink = (de > TRIM_INK_DE)
    if good is not None:
        ink &= good                                                  # only real picture counts: the filled wedge is not art
    ink = ink.astype(np.uint8)
    n, _lbl, st, _c = cv2.connectedComponentsWithStats(ink, connectivity=8)
    if n < 2:
        return None
    bw, bh, ar = st[1:, cv2.CC_STAT_WIDTH], st[1:, cv2.CC_STAT_HEIGHT], st[1:, cv2.CC_STAT_AREA]
    peak = np.zeros(n, np.float32)                                      # the darkest / most coloured pixel of each piece of ink
    sel = ink > 0
    np.maximum.at(peak, _lbl[sel], de[sel])
    peak = peak[1:]
    big = (ar >= TRIM_BIG_AREA) & (np.maximum(bw, bh) >= TRIM_SPECK)
    strong = peak >= TRIM_INK_STRONG
    isbig = np.zeros(n, bool)
    isbig[1:] = big
    r_ = max(30, int(TRIM_NEAR_FRAC * min(h, w)))
    near = cv2.dilate(isbig[_lbl].astype(np.uint8), np.ones((2 * r_ + 1, 2 * r_ + 1), np.uint8)) > 0
    cx = np.clip(np.round(_c[1:, 0]).astype(int), 0, w - 1)
    cy = np.clip(np.round(_c[1:, 1]).astype(int), 0, h - 1)
    art = big | (strong & (ar >= TRIM_PIECE_AREA))
    if small_near:
        art = art | (strong & (ar >= 12) & near[cy, cx])
    x0, y0 = st[1:, cv2.CC_STAT_LEFT], st[1:, cv2.CC_STAT_TOP]
    x1, y1 = x0 + bw, y0 + bh
    on_edge = (x0 <= 1) | (y0 <= 1) | (x1 >= w - 1) | (y1 >= h - 1)
    if not legacy:                                                  # (legacy: the 0.36.39 rule, which had no edge-stain exception: used only to work out the size 0.36.39 would have given the page)
        art = art & ~(on_edge & (peak < TRIM_EDGE_STAIN))           # a faint stain along the page's edge is not art
    if not art.any():
        return None
    x0, y0, x1, y1 = x0[art], y0[art], x1[art], y1[art]
    return {"left": int(x0.min()), "top": int(y0.min()), "right": int(w - x1.max()), "bottom": int(h - y1.max())}, keep


SMUDGE_PAD = 4            # v0.36.40: a mark must be at least this far outside the art to count as a mark in the margin
SMUDGE_FRAME_PAD = 2      # beyond a frame line that was followed along its length, a mark must be this far from the line to count
SMUDGE_PROFILE_DRIFT = 0.005   # v0.37.24: a followed frame line stays within this share of the side's length of its outermost point (a straightened page leans < 0.3 deg); further in is art
SMUDGE_BLACK = 26.0       # Lab lightness below which a pixel is black ink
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


def _art_core(lab: np.ndarray, de: np.ndarray):
    """Black ink and strongly coloured print (never a grey smudge): the pixels that say where the art is."""
    L = lab[..., 0]
    C = np.hypot(lab[..., 1], lab[..., 2])
    return (L < SMUDGE_BLACK) | ((C >= 25.0) & (de >= 25.0))


def _frame_profile(lm: np.ndarray, side: str, g: int):
    """Where a long straight frame line really is, row by row (left / right frame) or column by column (top / bottom): a scanned page is slightly turned, so a frame line drifts by
    several pixels along its length and one fixed edge would leave a streak hugging the line's far end inside the art. Takes the mask of long straight runs `lm`, the side and the
    line's overall position `g`; looks for the line within a few pixels of it. Gaps are filled from the rows that have the line and the profile is median-smoothed. Returns an int
    array (one position per row / column; exclusive edge for right / bottom) or None."""
    m = lm if side in ("left", "right") else lm.T
    n, span = m.shape
    far = side in ("right", "bottom")
    lo, hi = (max(0, g - 40), min(span, g + 12)) if far else (max(0, g - 12), min(span, g + 40))
    if hi - lo < 2:
        return None
    sub = m[:, lo:hi]
    have = sub.any(1)
    if int(have.sum()) < 0.3 * n:
        return None
    if far:
        pos = lo + (sub.shape[1] - 1 - np.argmax(sub[:, ::-1], axis=1)) + 1
    else:
        pos = lo + np.argmax(sub, axis=1)
    # v0.37.24 ('this is getting cropped weird on the sides'): where the frame line breaks off (a balloon over it, a faint line) the first long run further in was taken for it - a
    # tree trunk, a leg 20-40 px inside the panel - and everything outside that was painted as paper. A frame line only leans a little: a row whose run lies further than that from
    # the line's outermost point does not have the line; it is filled in from the rows that do.
    drift = max(6, int(np.ceil(SMUDGE_PROFILE_DRIFT * n)))
    have = have & ((pos >= g - drift) if far else (pos <= g + drift))
    if int(have.sum()) < 0.3 * n:
        return None
    k = np.arange(n)
    prof = np.interp(k, k[have], pos[have].astype(np.float64))
    pad = 20
    prof = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(prof, pad, mode="edge"), 2 * pad + 1), axis=1)
    return prof.astype(np.int32)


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
ART_FLAG_SHARE = 0.10          # more than this share of the printed art changed by more than ART_FLAG_DE by the stronger steps (blend, smudges) ...
ART_FLAG_MEAN = 3.0            # ... or its mean change is more than this (Lab units): the page is flagged for a look
ART_FLAG_DE = 10.0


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


def art_change(before: np.ndarray, after: np.ndarray, box=None):
    """How much the printed art was changed between two states of the page (by the stronger steps of v0.36.40): the share of the printed pixels (not paper) that moved by more than
    ART_FLAG_DE (Lab), and the mean move, with `flag` True when either is past ART_FLAG_SHARE / ART_FLAG_MEAN. `box` (x0, y0, x1, y1) limits it to the art, else the page less its outer 3%."""
    h, w = before.shape[:2]
    if after.shape != before.shape or min(h, w) < 64:
        return {"share": 0.0, "mean": 0.0, "flag": False}
    lb = cv2.cvtColor(np.ascontiguousarray(before, dtype=np.float32), cv2.COLOR_RGB2LAB)
    la = cv2.cvtColor(np.ascontiguousarray(after, dtype=np.float32), cv2.COLOR_RGB2LAB)
    de = np.linalg.norm(la - lb, axis=2)
    P = _page_paper_lab(before)
    if P is None:
        return {"share": 0.0, "mean": 0.0, "flag": False}
    printed = np.linalg.norm(lb - P[None, None, :], axis=2) > TRIM_INK_DE
    region = np.zeros((h, w), bool)
    if box is not None:
        bx0, by0, bx1, by1 = [int(v) for v in box]
        region[max(0, by0):min(h, by1), max(0, bx0):min(w, bx1)] = True
    else:
        mx, my = int(0.03 * w), int(0.03 * h)
        region[my:h - my, mx:w - mx] = True
    sel = printed & region
    n = int(sel.sum())
    if n < 500:
        return {"share": 0.0, "mean": 0.0, "flag": False}
    share = float(((de > ART_FLAG_DE) & sel).sum() / n)
    mean = float(de[sel].mean())
    return {"share": round(share, 4), "mean": round(mean, 3), "flag": bool(share > ART_FLAG_SHARE or mean > ART_FLAG_MEAN)}


CENTRE_MAX_FRAC = 0.12     # the art is never centred by cutting more than this share of the page's side from one margin


def centre_blank_margins(img: np.ndarray, cap=None):
    """v0.36.41 (was: shift the art and add paper in 0.36.40; 'Do not make inside pages larger than in 0.36.39 just to center by padding / shifting'): 'The art is not centered. It is too far
    right' / 'the art is shifted more to the left' / 'The white space on the left is much shorter than in the right. The art should be more centralized on older comics.' Where the empty
    paper on two opposite sides of the art is unequal, the WIDER margin is trimmed down to the narrower one (never below a small clear margin, never more than CENTRE_MAX_FRAC of that
    side), so the art sits in the middle of the page. No paper is ever added. `cap` (width, height) is the size 0.36.39 would have given the page: a page that is still larger than that is
    trimmed evenly on both sides (the margins stay equal; never below the clear margin), so an inside page is never larger than it was in 0.36.39. Only empty paper is cut. An axis is left
    alone when the art reaches one of its edges (nothing to centre on). Returns (cut, add), each (left, top, right, bottom) pixels; `add` is kept for the reports and older callers and is
    always zeros."""
    h, w = img.shape[:2]
    cut = [0, 0, 0, 0]
    ext = _art_margins(img, small_near=False)
    if ext is None:
        return tuple(cut), (0, 0, 0, 0)
    m, keep = ext
    mm = dict(m)
    for ia, ib, a_, b_, size in ((0, 2, "left", "right", w), (1, 3, "top", "bottom", h)):
        ra, rb = m[a_], m[b_]
        if min(ra, rb) < TRIM_MIN or abs(ra - rb) < 2 * TRIM_MIN:
            continue
        M = max(min(ra, rb), keep)
        wide, wi, ws = (ra, ia, a_) if ra > rb else (rb, ib, b_)
        d = min(int(wide - M), int(CENTRE_MAX_FRAC * size))
        if d >= TRIM_MIN:
            cut[wi] = d
            mm[ws] = wide - d
    if cap is not None:
        for ia, ib, a_, b_, size, lim in ((0, 2, "left", "right", w, int(cap[0])), (1, 3, "top", "bottom", h, int(cap[1]))):
            extra = size - cut[ia] - cut[ib] - lim
            if extra <= 0 or min(mm[a_], mm[b_]) < TRIM_MIN:
                continue
            room_a, room_b = max(0, mm[a_] - keep), max(0, mm[b_] - keep)
            ta = min(room_a, (extra + 1) // 2)
            tb = min(room_b, extra - ta)
            ta = min(room_a, extra - tb)                       # what one side cannot give the other side takes, as far as it can
            cut[ia] += int(ta)
            cut[ib] += int(tb)
    return tuple(cut), (0, 0, 0, 0)


def shift_page(a: np.ndarray, cut, add) -> np.ndarray:
    """Cut (left, top, right, bottom) pixels from a page and add plain paper (taken from the page's own edge) on the other sides: the same page size, the art moved."""
    l, t, r, b = [int(v) for v in cut]
    h, w = a.shape[:2]
    c = np.ascontiguousarray(a[t:h - b, l:w - r]) if (l or t or r or b) else a
    return extend_page(c, add) if any(add) else c


def rotate_image(rgb: np.ndarray, angle: float, mode="pad") -> np.ndarray:
    """Rotate by `angle` degrees without losing any of the page.
    mode "pad"  (default): the canvas grows so every original pixel is kept; the new corner wedges are filled
                           with the colour of the page's own outer edge (a plain border, no invented artwork).
    mode "same": the canvas keeps its size (corners of the page may be clipped), wedges filled the same way.
    mode "crop": the empty wedges are cropped away (loses a thin strip of the real page edge).
    (True / False are accepted for older callers: True = crop, False = same.)"""
    if mode is True:
        mode = "crop"
    elif mode is False:
        mode = "same"
    H, W = rgb.shape[:2]
    if mode == "crop":
        M = cv2.getRotationMatrix2D((W / 2.0, H / 2.0), angle, 1.0)
        out = np.clip(cv2.warpAffine(rgb, M, (W, H), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE), 0, 1)
        ix, iy = rotate_inset(W, H, angle)
        if W - 2 * ix > 64 and H - 2 * iy > 64:
            out = np.ascontiguousarray(out[iy:H - iy, ix:W - ix])
        return out
    th = math.radians(abs(angle))
    sn, cs = math.sin(th), math.cos(th)
    nW, nH = (int(math.ceil(W * cs + H * sn)), int(math.ceil(W * sn + H * cs))) if mode == "pad" else (W, H)
    M = cv2.getRotationMatrix2D((W / 2.0, H / 2.0), angle, 1.0)
    M[0, 2] += (nW - W) / 2.0
    M[1, 2] += (nH - H) / 2.0
    warped = np.clip(cv2.warpAffine(rgb, M, (nW, nH), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE), 0, 1)
    cover = cv2.warpAffine(np.ones((H, W), np.float32), M, (nW, nH), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    if float(cover.min()) >= 0.999:
        return warped
    # fill outside the page from the nearest side's edge colour
    yy, xx = np.nonzero(cover < 0.999)
    Mi = cv2.invertAffineTransform(M)
    sx = Mi[0, 0] * xx + Mi[0, 1] * yy + Mi[0, 2]
    sy = Mi[1, 0] * xx + Mi[1, 1] * yy + Mi[1, 2]
    dx = np.maximum(np.maximum(-sx, sx - (W - 1)), 0)
    dy = np.maximum(np.maximum(-sy, sy - (H - 1)), 0)
    pr = _paper_edge_profiles(rgb)
    cx = np.clip(np.round(sx), 0, W - 1).astype(int)
    cy = np.clip(np.round(sy), 0, H - 1).astype(int)
    horiz = dy >= dx                                        # nearest to the top / bottom edge
    col = np.where(horiz[:, None],
                   np.where((sy < 0)[:, None], pr["top"][cx], pr["bottom"][cx]),
                   np.where((sx < 0)[:, None], pr["left"][cy], pr["right"][cy]))
    fill = warped.copy()
    fill[yy, xx] = col
    m = cover[..., None]
    return np.clip(m * warped + (1.0 - m) * fill, 0, 1).astype(np.float32)


# --------------------------------------------------------------------------- #
# 2. Paper detection and colour / illumination correction
# --------------------------------------------------------------------------- #
PAPER_MIN_A, PAPER_MAX_B = -2.5, 41.0      # Lab a / b of the brightest flat colour: below / above these it is a printed yellow, not paper (a title panel, a yellow sky)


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


# --------------------------------------------------------------------------- #
# Stain-aware paper model: margins and gutters (blank paper reaching the page edge) plus
# clean white areas define how the paper's colour and brightness vary across THIS page.
# --------------------------------------------------------------------------- #
PROFILE_DE = 8.0          # pages whose clean paper differs more than this are not matched to the batch
PROFILE_BLACK_TOL = 0.06    # a page whose own black is this close (every channel) to the batch's takes the batch's, so pages match
PROFILE_BP_TOL = 0.06     # ...and likewise for black points
WHITE_STRETCH_CLIP_PCT = 99.0   # the white-point stretch of a page with no paper stops before this share of its brightest colour channel reaches white (v0.36.33)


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


# --------------------------------------------------------------------------- #
# Same-page ink matching: undo stains that sit on printed colour
# --------------------------------------------------------------------------- #
INK_MAX_GAIN = 1.9
INK_MIN_REF = 0.006       # an ink (colour group) must cover >= 0.6% of the page to count as evidence
INK_MIN_DB = 3.0          # a stained shade is also yellower (b*) than the clean one; merely darker shades are art
INK_CLEAN_VOTE = 0.3      # weight of a clean ink's 'no change' vote against a stained ink's vote
INK_MIN_DEPTH = 0.06      # the paper must show an uneven stain at least this deep (log gain, ~6%)
INK_DEPTH_K = 1.0         # ink may be corrected up to this multiple of the paper's own stain depth at that spot
# A page is flagged only when it is genuinely in question whether cleaning improved it. An old comic's paper is normally stained
# 10-20% and uneven by about that much, and cleaning handles it, so those alone are no reason to ask for a look (earlier versions
# flagged nearly every page for them). What is left: the safety check rejecting the clean, or truly extreme staining.
REVIEW_STAIN = 0.35         # flag pages whose paper stain was at least this deep (very heavy: the repair is a big change)
REVIEW_STAIN_PRINTED = 0.45  # v0.36.48: ... and from this depth the flag says it may be a printed ground, not a stain (real pages: up to about 0.4; Deadpool 124 0.52)
REVIEW_INK_GAIN = 1.35      # ...by at least this much
REVIEW_INK_AREA = 0.25      # ...or where stain was removed from printed colour over this much of the page...
REVIEW_PAPER_DEPTH = 0.30   # ...or whose paper is still this uneven after cleaning (the cleaning did not level it)
FIX_FAMILY_DE = 30.0        # 'fix this spot' only touches colours within this dE of the sample ink
INK_MIN_AREA = 0.004      # fraction of the page that must actually change, otherwise do nothing


DEFAULT_STAIN_DIR = np.array([0.14, 0.38, 0.91], np.float32)    # typical aged-paper tint: blue absorbed most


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


def review_reason(rep: dict, out: np.ndarray):
    """Why a page deserves a second look (or None). Flags use evidence that is reliable - how heavy the staining
    was, whether the paper is still uneven, whether colour had to be matched - NOT a guess about artwork."""
    reasons = []
    notes = rep.get("notes") or ""
    if "UNCHANGED" in notes:
        reasons.append("the safety check kept the original, so any stain is still there")
    stain = rep.get("stain") or 0.0
    if stain >= REVIEW_STAIN_PRINTED:                        # v0.36.48: deeper than any real stain measured: more likely a printed background that was levelled (Deadpool 124: 52%)
        reasons.append("the paper was levelled from %d%% darker in places, deeper than the stains measured on real pages (up to about 40%%): this may be a printed background or ground, not a stain - compare with the original" % round(stain * 100))
    elif stain >= REVIEW_STAIN:
        reasons.append("heavy staining was removed (paper was %d%% darker in places) - check the colour near the stained edge" % round(stain * 100))
    ink = rep.get("ink_area") or 0.0
    if ink >= REVIEW_INK_AREA and (rep.get("ink_gain") or 1.0) >= REVIEW_INK_GAIN:
        reasons.append("stain was removed from printed colour (about %d%% of the page) - check it looks right" % round(ink * 100))
    ac = rep.get("art_changed") or {}
    if ac.get("flag"):
        reasons.append("the art was changed a lot by the stronger colour blending / smudge removal (%d%% of the picture moved clearly) - compare with the original" % round(100 * float(ac.get("share") or 0.0)))
    sm = rep.get("edge_smear") or {}
    if sm:                                                  # v0.36.48: a page edge that was padded or painted from the picture's own edge looks stretched
        reasons.append("the %s edge%s of the page look%s rebuilt from the picture's own edge (stretched): compare with the original, and switch off the Page edge step for this page if it is wrong"
                       % (" and ".join(sorted(sm)), "s" if len(sm) > 1 else "", "" if len(sm) > 1 else "s"))
    small, net, wm = paper_network(out)
    mask = net | wm
    if mask.mean() >= 0.03 and not rep.get("full_bleed") and not rep.get("printed_ground"):         # (v0.36.45: on a full-bleed page the 'paper' is pale art: its unevenness is the picture's, not a stain)
        F, wts = paper_field_grid(small, mask)
        sel = wts > 0
        if sel.mean() >= 0.10:
            Yf = F @ LUMA
            depth = 1.0 - float(np.percentile(Yf[sel], 8)) / max(float(np.percentile(Yf[sel], 92)), 1e-3)
            if depth >= REVIEW_PAPER_DEPTH:
                reasons.append("the paper is still uneven (%d%% darker in places)" % round(depth * 100))
    return "; ".join(reasons) if reasons else None


def make_profile(stats: list) -> dict:
    """Combine per-page measurements into what the pages of a batch should share."""
    prof = {"n": len(stats), "ref": None, "bp": None, "black": None}
    refs = [np.array(s["ref"], np.float32) for s in stats if s.get("ref")]
    if len(refs) >= 2:
        med = np.median(refs, axis=0)
        close = [r for r in refs if color_de(r, med) <= PROFILE_DE]
        if len(close) >= 2:
            prof["ref"] = [float(x) for x in np.median(close, axis=0)]
    bps = [s["bp"] for s in stats if s.get("bp")]
    if len(bps) >= 2:
        prof["bp"] = float(np.median(bps))
    cores = [np.array(s["black"]["core"], np.float32) for s in stats if s.get("black")]
    if len(cores) >= 2:                                     # the batch's black ink: pages with no readable lettering / balloons borrow it
        med = np.median(cores, axis=0)
        close = [c for c in cores if float(np.abs(c - med).max()) <= 2 * PROFILE_BLACK_TOL]
        if len(close) >= 2:
            prof["black"] = {"core": [float(x) for x in np.median(close, axis=0)], "n": len(close)}
    prof["tone"] = book_tone_vote(stats)
    return prof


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


def pick_samples(n: int, k: int = 6):
    if n <= k:
        return list(range(n))
    return sorted({round(i * (n - 1) / (k - 1)) for i in range(k)})


def build_profile(paths, opts: Options, progress=None, workers: int = 1) -> dict:
    """Measure up to 6 evenly spaced pages of the batch (clean-paper colour, black point). With workers > 1 the pages are measured at the
    same time (the answer is the same: the measurements are combined in page order)."""
    if not opts.consistency or len(paths) < 2:
        return {}
    idx = pick_samples(len(paths))
    popts = replace(opts, consistency=False)

    def one(i):
        try:
            rgb, _ = load_rgb(Path(paths[i]))
            _, r = clean_array(rgb, popts, _guard=False, _profile_only=True)
            return {"ref": r.get("ref_paper_rgb"), "bp": r.get("bp"), "black": r.get("black_core"),
                    "pb": r.get("paper_before"), "kinds": page_kinds_of(r)}          # (v0.37.33: for the book's paper tone)
        except Exception:
            return None

    results = [None] * len(idx)
    if workers > 1 and len(idx) > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=min(int(workers), len(idx))) as ex:
            futs = [ex.submit(one, i) for i in idx]
            for j, f in enumerate(futs):
                results[j] = f.result()
                if progress:
                    progress(j + 1, len(idx))
    else:
        for j, i in enumerate(idx):
            if progress:
                progress(j + 1, len(idx))
            results[j] = one(i)
    return make_profile([r for r in results if r is not None])


COVER_PAPER_EDGE_MIN = 0.10   # a cover's 'paper' must cover at least this share of the page's outer ring (6% wide) to be believed to be paper (v0.36.35)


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


# --------------------------------------------------------------------------- #
# 3. Denoise
# --------------------------------------------------------------------------- #
def estimate_noise(rgb: np.ndarray, info):
    """Luminance noise sigma on a 0..255 scale, measured on flat paper if possible."""
    Y = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    H, W = Y.shape
    if info is not None:
        m = cv2.resize(info["mask"].astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
        m = cv2.erode(m, np.ones((7, 7), np.uint8))
        if int(m.sum()) > 5000:
            res = Y - cv2.GaussianBlur(Y, (0, 0), 2.0)
            v = res[m > 0]
            return float(1.4826 * np.median(np.abs(v - np.median(v))) * 255.0), "paper"
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)   # Immerkaer fallback
    r = cv2.filter2D(Y, cv2.CV_32F, k)[1:-1, 1:-1]
    return float(1.4826 * np.median(np.abs(r)) / 6.0 * 255.0), "global"


FORCE_KEYS = ("deskew", "fix_frame", "crop_cover", "color", "edge_paper", "ink_fix", "levels", "denoise", "deblur", "palette", "black_anchor",
              "deep_black", "enrich", "paper_tone", "remove_smudges", "blend_colour", "centre_art")   # v0.36.97: the steps a hand tick can force on
FORCE_MIN_NOISE = 2.0          # a forced Reduce noise works as if the page had at least this much noise (sigma, 0-255)
FORCE_MIN_BLUR = 0.6           # a forced Sharpen / deblur sharpens at least this much (sigma, px)
FORCE_MIN_ANGLE = 0.05         # a forced Straighten turns the page from this tilt on (degrees)


def forced(opts, key):
    """v0.36.97: True when the step `key` was forced on by hand for this page (Options.force)."""
    return key in (getattr(opts, "force", None) or ())


def denoise(rgb: np.ndarray, sigma255: float, lum_gain: float, opts: Options):
    """Non-local-means denoise applied ONLY to flat areas. Anything with structure
    (linework, lettering, halftone dots, hatching) is left exactly as it was."""
    s = sigma255 * lum_gain
    if forced(opts, "denoise") and opts.denoise > 0:
        s = max(s, FORCE_MIN_NOISE)                          # v0.36.97: forced on: denoise even a page measured as clean
    if opts.denoise <= 0 or s < 1.5:
        return rgb, None
    h = float(np.clip(1.0 * s * opts.denoise, 1.0, 12.0))
    hc = float(np.clip(1.5 * h + 2.0, 3.0, 18.0))
    bgr = np.ascontiguousarray(to_u8(rgb)[..., ::-1])
    nl = cv2.fastNlMeansDenoisingColored(bgr, None, h, hc, 7, 21)
    nl = np.ascontiguousarray(nl[..., ::-1]).astype(np.float32) / 255.0
    Y = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    g = cv2.GaussianBlur(Y, (0, 0), 1.0)
    gm = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3),
                       cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)) / 8.0
    gm = cv2.dilate(gm, np.ones((5, 5), np.uint8))
    lo = 0.02 + 0.6 * (s / 255.0)
    protect = np.clip((gm - lo) / 0.05, 0.0, 1.0)
    protect = cv2.GaussianBlur(protect, (0, 0), 1.0)[..., None]
    return rgb * protect + nl * (1.0 - protect), h


# --------------------------------------------------------------------------- #
# 4. Deblur
# --------------------------------------------------------------------------- #
def estimate_blur_sigma(Y: np.ndarray):
    """Estimate the Gaussian blur sigma (px) from the sharpest strong edges.
    For a step edge of height A blurred by sigma, the peak slope is A/(sigma*sqrt(2*pi))."""
    pre = 0.7
    g = cv2.GaussianBlur(Y, (0, 0), pre)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    gm = cv2.magnitude(gx, gy)
    A = cv2.dilate(g, np.ones((11, 11), np.uint8)) - cv2.erode(g, np.ones((11, 11), np.uint8))
    peak = gm >= cv2.dilate(gm, np.ones((5, 5), np.uint8)) - 1e-7
    sel = peak & (A > 0.4) & (gm > 0.01)
    n = int(sel.sum())
    if n < 300:
        return None, n
    sig = A[sel] / (2.5066 * gm[sel])
    s_total = float(np.percentile(sig, 25))
    return math.sqrt(max(s_total ** 2 - pre ** 2, 0.0)), n


def deblur(rgb: np.ndarray, sigma: float, strength: float, iters: int) -> np.ndarray:
    """Richardson-Lucy on luminance with a Gaussian PSF, halo-clamped and blended
    in only near edges so flat areas / noise are not amplified."""
    ycc = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    Y = np.ascontiguousarray(ycc[..., 0])
    eps = 0.02
    obs = Y + eps
    est = obs.copy()
    for _ in range(iters):
        bl = cv2.GaussianBlur(est, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)
        ratio = obs / np.maximum(bl, 1e-4)
        est *= cv2.GaussianBlur(ratio, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)
    sharp = est - eps
    r = max(1, int(math.ceil(sigma)))
    k = np.ones((2 * r + 1, 2 * r + 1), np.uint8)
    sharp = np.clip(sharp, cv2.erode(Y, k), cv2.dilate(Y, k))      # no overshoot / halos
    g = cv2.GaussianBlur(Y, (0, 0), 0.8)
    gm = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3),
                       cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)) / 8.0
    gm = cv2.dilate(gm, np.ones((5, 5), np.uint8))
    w = np.clip((gm - 0.012) / 0.04, 0.0, 1.0)
    w = cv2.GaussianBlur(w, (0, 0), 1.0) * min(1.0, strength)
    ycc[..., 0] = Y + (sharp - Y) * w
    return np.clip(cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB), 0, 1)


def thin_strokes(rgb: np.ndarray, strength: float = 0.4, width: int = 9, lo: float = 0.25, hi: float = 0.65):
    """Thin blobbed lettering. Slide scans and soft prints fatten and fill in small lettering. For NARROW dark
    strokes that sit on light paper, pull each stroke's edge in by a fraction of a pixel and lighten its soft grey
    fringe. Stroke positions, shapes and words are unchanged; wide dark areas, colour fills and the middles of
    solid black shapes are left alone, and only luminance changes. Returns (image, fraction of page affected)."""
    if strength <= 0:
        return rgb, 0.0
    strength = float(np.clip(strength, 0.0, 1.0))
    ycc = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    Y = ycc[..., 0]
    k = np.ones((width, width), np.uint8)
    paper = cv2.dilate(Y, k)                                    # light level next to the stroke
    narrow = cv2.morphologyEx(Y, cv2.MORPH_CLOSE, k) - Y         # black top-hat: narrow dark structure only
    ok = np.clip((paper - 0.72) / 0.10, 0, 1)                    # only where the paper beside it is light
    wt = np.clip((narrow - 0.12) / 0.25, 0, 1) * ok
    t = np.clip((Y - lo) / (hi - lo), 0, 1)
    t = t * t * (3 - 2 * t)                                      # grey fringe tones, not the dark cores
    wb = cv2.GaussianBlur(wt, (0, 0), 0.7)
    near = cv2.dilate(Y, cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)))
    Y2 = Y + (near - Y) * wb * strength
    ycc[..., 0] = Y2 + (paper - Y2) * wb * t * strength
    return np.clip(cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB), 0, 1), float((wt > 0.3).mean())


LETTER_INK = 0.62          # v0.37.25 Strengthen text: a pixel is lettering ink when it is darker than this share of the light ground behind it
LETTER_GROUND = 0.55       # ... and that ground is at least this light (a balloon, a caption, paper - not a dark panel)
LETTER_ROW = 3             # a letter has at least this many pieces of its height beside it, tops and bottoms on one line (words, not art)
LETTER_MIN = 6             # fewer letters than this in the box: it holds no lettering, nothing is changed
LETTER_DARKEN = 0.55       # how much of its lightness the ink loses at Strength 1 (it is darkened, never lightened)
LETTER_GROW = 0.6          # how far toward the ink the 1 px rim round each stroke is filled at Strength 1 (thicker strokes)


def _letter_pieces(st, h, w):
    """v0.37.25: which dark pieces (connectedComponentsWithStats rows; 0 is the ground) are lettering. A letter is one of a row: at least
    LETTER_ROW other pieces of its height (within a third) sit on its line (tops and bottoms within a quarter of its height) and close by (a gap
    under 2 heights). The typical letter height is the median of those; letters 0.6 - 1.5 times it are kept, and then everything else on a kept
    letter's line right beside it (narrow letters, words whose letters touch, full stops, dashes, the dot of a '!') joins them. Panel edges, balloon outlines and drawn art are not in rows of
    letter-sized pieces, so they stay as they are."""
    n = st.shape[0]
    keep = np.zeros(n, bool)
    if n <= 1:
        return keep
    X, Y_, Wd, Ht, A = (st[:, cv2.CC_STAT_LEFT].astype(np.float64), st[:, cv2.CC_STAT_TOP].astype(np.float64), st[:, cv2.CC_STAT_WIDTH].astype(np.float64),
                        st[:, cv2.CC_STAT_HEIGHT].astype(np.float64), st[:, cv2.CC_STAT_AREA])
    idx = np.nonzero((np.arange(n) > 0) & (A >= 4) & (Ht >= 3) & (Ht <= 0.5 * h) & (Wd <= 0.6 * w))[0]
    if idx.size < LETTER_ROW + 1 or idx.size > 6000:
        return keep
    cy, x0, x1, hh = Y_[idx] + Ht[idx] / 2.0, X[idx], X[idx] + Wd[idx], Ht[idx]
    mh = np.maximum(hh[:, None], hh[None, :])
    gap = np.maximum(0.0, np.maximum(x0[None, :] - x1[:, None], x0[:, None] - x1[None, :]))
    top, bot = Y_[idx], Y_[idx] + hh
    near = ((np.abs(top[:, None] - top[None, :]) < 0.25 * mh) & (np.abs(bot[:, None] - bot[None, :]) < 0.25 * mh)   # tops AND bottoms on one line
            & (np.abs(hh[:, None] - hh[None, :]) < 0.35 * mh) & (gap < 2.0 * mh))
    np.fill_diagonal(near, False)
    rowlike = near.sum(1) >= LETTER_ROW
    if not rowlike.any():
        return keep
    hl = float(np.median(hh[rowlike]))
    sel = rowlike & (hh >= 0.6 * hl) & (hh <= 1.5 * hl)
    if not sel.any():
        return keep
    # the rest of each line: any piece no taller than a letter, on the line of a kept letter (top and bottom inside its band) and close beside
    # it, joins - narrow letters (I, 1), words whose letters touch, full stops, dashes, the dot of a '!'. Repeated until nothing more joins.
    cand = (~sel) & (hh <= 1.5 * hl) & ((x1 - x0) <= 14 * hl)
    for _ in range(12):
        k_ = np.nonzero(sel)[0]
        c_ = np.nonzero(cand & ~sel)[0]
        if not k_.size or not c_.size:
            break
        on_line = ((top[c_][:, None] >= top[k_][None, :] - 0.35 * hl) & (bot[c_][:, None] <= bot[k_][None, :] + 0.35 * hl))
        g = np.maximum(0.0, np.maximum(x0[k_][None, :] - x1[c_][:, None], x0[c_][:, None] - x1[k_][None, :]))
        add = np.any(on_line & (g < 2.0 * hl), axis=1)
        if not add.any():
            break
        sel[c_[add]] = True
    if int(sel.sum()) < LETTER_MIN:
        return keep
    keep[idx[sel]] = True
    return keep


def strengthen_lettering(out: np.ndarray, box, strength: float = 1.0, info_out: dict = None):
    """v0.37.25 (#10 'Text-strengthen option in the Lettering tool: darken / thicken letters only; undo / reset'): inside `box` (fractions
    x0, y0, x1, y1 of the page) the strokes of the lettering are made darker and a little thicker. Only ink that lies on a light ground (a
    balloon, a caption box, paper) counts as lettering, and a dark piece as big and tall as a figure or a panel edge is left out; the ground
    itself, colour away from the letters and everything outside the box are not touched. Ink keeps its hue (a red title stays red, only
    deeper). `strength` 0.3 - 1.7 (1 = as made). Returns (image, changed pixel count); the box is undone with the rest of the hand fixes."""
    H, W = out.shape[:2]
    x0, y0, x1, y1 = int(box[0] * W), int(box[1] * H), int(round(box[2] * W)), int(round(box[3] * H))
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    s = float(np.clip(strength, 0.0, 2.0))
    if x1 - x0 < 16 or y1 - y0 < 16 or s <= 0.0:
        return out, 0
    sub = np.ascontiguousarray(out[y0:y1, x0:x1], dtype=np.float32)
    h, w = sub.shape[:2]
    Y = sub @ np.array([0.299, 0.587, 0.114], np.float32)
    kk = max(9, int(19 * max(W, 900) / 1500.0) | 1)                     # wider than a stroke: the closing takes the letters out of the ground
    B = cv2.morphologyEx(Y, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kk, kk)))
    B = np.maximum(cv2.GaussianBlur(B, (0, 0), kk / 3.0), Y)
    if float(np.percentile(B, 90)) < LETTER_GROUND:
        return out, 0                                                   # no light ground in the box: no lettering to strengthen
    flat = Y / np.maximum(B, 0.05)
    ink = ((flat < LETTER_INK) & (B >= LETTER_GROUND)).astype(np.uint8)
    n, lab, st, _c = cv2.connectedComponentsWithStats(ink, connectivity=8)
    if n <= 1:
        return out, 0
    keep = _letter_pieces(st, h, w)
    letters = keep[lab]
    if not letters.any():
        return out, 0
    res = sub.copy()
    # thicker: the 1 px rim round each stroke (on the light ground only) is filled toward the stroke's own colour
    grow = min(1.0, LETTER_GROW * s)
    k3 = np.ones((3, 3), np.uint8)
    rim = (cv2.dilate(letters.astype(np.uint8), k3) > 0) & ~letters & (B >= LETTER_GROUND)
    if grow > 0 and rim.any():
        lo = np.stack([cv2.erode(sub[..., c], k3) for c in range(3)], -1)  # the darkest neighbour, channel by channel: the stroke beside it
        res[rim] = sub[rim] + grow * (lo[rim] - sub[rim])
    # darker: the strokes themselves lose part of their lightness; fully dark ink a lot, the soft edge of a stroke in proportion
    wgt = np.clip((LETTER_INK - flat) / 0.3, 0.0, 1.0) * letters
    k_ = 1.0 - min(0.9, LETTER_DARKEN * s) * wgt
    res = np.where(letters[..., None], res * k_[..., None], res)
    res = np.minimum(res, sub)                                          # never lighter anywhere
    changed = np.abs(res - sub).max(-1) > 0.02
    o = out.copy()
    o[y0:y1, x0:x1] = np.clip(res, 0.0, 1.0).astype(out.dtype)
    if info_out is not None:
        info_out.update({"letters_px": int(letters.sum()), "rim_px": int(rim.sum()), "changed": int(changed.sum()), "strength": round(s, 2)})
    return o, int(changed.sum())


def clean_text_box(out: np.ndarray, box, k: int = 19, lo: float = 0.25, hi: float = 0.55, feather: float = 6.0,
                   sharpen: bool = True, info_out: dict = None, protect_faint: bool = True):
    """Clean a caption / lettering box: smudges, stains and show-through from the other side of the page that lie
    BEHIND the lettering are lifted to paper white. The letters are never touched or redrawn: thin dark strokes are
    kept exactly as they are (they are what a morphological closing removes, so they are excluded from the background
    estimate), only the wide grey background and faint grey ghosts are lifted. `box` = fractions x0,y0,x1,y1 of the
    page. Returns (image, changed pixel count)."""
    H, W = out.shape[:2]
    x0, y0, x1, y1 = int(box[0] * W), int(box[1] * H), int(round(box[2] * W)), int(round(box[3] * H))
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    if x1 - x0 < 24 or y1 - y0 < 24:
        return out, 0
    sub = out[y0:y1, x0:x1].astype(np.float32)
    Y = sub @ np.array([0.299, 0.587, 0.114], np.float32)
    if sharpen:
        # Letters first: soft letters are too wide for the background estimate below to tell them from smudge, so they
        # would be wiped out. Same lettering step as the automatic pass, run on this box only (a page-sized blank
        # sheet with the box pasted in, because the finder is tuned to page scale).
        try:
            canvas = np.empty(out.shape, np.float32)
            canvas[:] = float(np.percentile(Y, 90))
            canvas[y0:y1, x0:x1] = sub
            rmask = np.zeros(out.shape[:2], np.uint8)
            rmask[y0 + 4:y1 - 4, x0 + 4:x1 - 4] = 1
            enh, linfo = enhance_lettering(canvas, 1.0, region_override=rmask)
            sub = np.clip(enh[y0:y1, x0:x1], 0, 1).astype(np.float32)
            Y = sub @ np.array([0.299, 0.587, 0.114], np.float32)
            if info_out is not None:
                info_out.update(linfo)
        except Exception:
            pass
    kk = max(9, int(k * max(W, 900) / 1500.0) | 1)                      # stroke-width scale: bigger scans, bigger kernel
    B = cv2.morphologyEx(Y, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kk, kk)))
    B = np.maximum(cv2.GaussianBlur(B, (0, 0), kk / 3.0), Y)
    paper = float(np.percentile(B, 90))
    if paper < 0.5:
        return out, 0                                                   # not a light box: leave it alone
    flat = np.clip(Y / np.maximum(B, 0.05), 0, 1)                       # smudge divided out; ink stays dark
    t = np.clip((flat - lo) / (hi - lo), 0, 1)
    t = t * t * (3 - 2 * t)
    if protect_faint:
        # Faint but real letters: a narrow stroke (what the closing removed) that is still clearly darker than the
        # paper is kept. Only the palest narrow marks (show-through ghosts, about 80%+ of paper brightness) are lifted.
        narrow = np.clip((B - Y) / np.maximum(B, 0.05), 0, 1)
        stroke = cv2.dilate((narrow > 0.20).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)
        stroke = cv2.GaussianBlur(stroke, (0, 0), 1.0)
        t2 = np.clip((flat - 0.40) / (0.82 - 0.40), 0, 1)
        t2 = t2 * t2 * (3 - 2 * t2)
        t = t * (1 - stroke) + np.minimum(t, t2) * stroke
    target = (flat + (1 - flat) * t) * paper                            # faint grey -> paper white, ink kept
    new = np.clip(sub / np.maximum(Y, 1e-3)[..., None] * target[..., None], 0, 1)
    new = np.minimum(new, np.maximum(sub, 0) + 1.0)                     # safety
    f = max(2, int(feather))
    m = np.zeros(Y.shape, np.float32)
    m[f:-f, f:-f] = 1.0
    m = cv2.GaussianBlur(m, (0, 0), f / 2.0)
    res = out.copy()
    res[y0:y1, x0:x1] = (sub + (new - sub) * m[..., None]).astype(out.dtype)
    return res, int((m > 0.5).sum())


def remove_specks(out: np.ndarray, box, sens: float = 1.0):
    """Remove dust specks inside the box. A speck is a tiny dark or light dot that sits in a FLAT surround (flat
    colour or blank paper) - it is replaced by the colour around it. Anything near lettering, linework, halftone
    dots or other detail has an unflat surround and is left alone, so periods, dots and texture are never removed.
    v0.36.83: `sens` (1 = as before) is the toolbar's Strength: higher takes fainter and bigger specks, lower only the clearest small ones.
    Returns (image, specks removed)."""
    sens = float(np.clip(sens, 0.3, 3.0))
    H, W = out.shape[:2]
    x0, y0, x1, y1 = int(box[0] * W), int(box[1] * H), int(round(box[2] * W)), int(round(box[3] * H))
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    if x1 - x0 < 12 or y1 - y0 < 12:
        return out, 0
    sc = max(H, W) / 1500.0
    img8 = (np.clip(out, 0, 1) * 255).astype(np.uint8)
    Y = (out @ LUMA).astype(np.float32)
    k = _odd(max(9, 13 * sc))
    med = cv2.medianBlur((Y * 255).astype(np.uint8), k).astype(np.float32) / 255.0
    diff = Y - med
    cand = np.zeros((H, W), np.uint8)
    cand[y0:y1, x0:x1] = (np.abs(diff[y0:y1, x0:x1]) > 0.10 / sens).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    amax, smax = 90 * sc * sc * sens, 11 * sc * math.sqrt(sens)
    r1, r2 = int(round(3 * sc)) + 1, int(round(10 * sc)) + 2
    mask = np.zeros((H, W), np.uint8)
    cnt = 0
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < 2 or a > amax or max(w, h) > smax:
            continue
        xa, ya, xb, yb = max(x - r2, 0), max(y - r2, 0), min(x + w + r2, W), min(y + h + r2, H)
        comp = (lab[ya:yb, xa:xb] == i).astype(np.uint8)
        d1 = cv2.dilate(comp, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r1 + 1, 2 * r1 + 1)))
        d2 = cv2.dilate(comp, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r2 + 1, 2 * r2 + 1)))
        ring = (d2 > 0) & (d1 == 0)                       # everything around it, other specks / strokes included
        if ring.sum() < 20:
            continue
        ys_ = Y[ya:yb, xa:xb][ring]
        rgb_ = out[ya:yb, xa:xb][ring]
        # flat surround: little brightness and colour variation, and no other speck / stroke right next to it
        if ys_.std() > 0.035 or rgb_.std(axis=0).max() > 0.05:
            continue
        if cand[ya:yb, xa:xb][ring].mean() > 0.01:
            continue
        mask[ya:yb, xa:xb] |= d1
        cnt += 1
    if cnt == 0:
        return out, 0
    res8 = cv2.inpaint(img8, mask, 3, cv2.INPAINT_TELEA)
    return (res8.astype(np.float32) / 255.0).astype(out.dtype), cnt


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



# --------------------------------------------------------------------------- #
# v0.36.83: the new toolbar - free-form areas, strength, crease finding, contrast / light
# --------------------------------------------------------------------------- #
POLY_SOFT = 1.5          # the edge of a free-form area is softened by this (px), so no seam shows
POLY_PAD = 0.15          # a box tool used with a free-form area works on the box round it, widened by this share of its size (at least 8 px)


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


PEN_FIND = dict(
    reach=0.005,       # a pen line is at most about this share of the page's short side wide (the closing that covers it is 2x + 1)
    dark=7.0,          # Lab L a line pixel is darker than the colour the closing finds round it ...
    grey_dark=4.0,     # ... or, when it is also greyer (or a different hue: ballpoint blue) than that colour by grey (chroma), this much darker
    grey=4.0,
    ink_L=20.0,        # Lab L under which a pixel is printed black ink: it, and a ring round it (ink_ring px), are never taken
    ink_ring=2,
    ink_over=14.0,     # ... or the page's own darkest print (1st percentile of L) plus this, when that is higher, up to ink_L_max
    ink_L_max=40.0,
    ink_core_max=28.0, # ... only when that darkest print is itself dark (a page with no dark print keeps ink_L)
    past_box=0.06,     # strict: at most this share of a mark may lie past the box (more: the line goes on, it is printed)
    clutter=0.03,      # at most this share of the ring round a mark may be other line pixels: more is a texture (x3 when painted)
    min_px=0.00012,    # a mark smaller than this share of the page's short side squared is a speck, not handwriting (Spots does those)
    max_share=0.35,    # more than this share of the box found means the box is on drawn art, not a pen mark: nothing is done
    grow=2,            # the found line is widened by this (px) so its soft edge goes too
)


def _pen_ink_level(f: np.ndarray) -> float:
    """Lab L under which a pixel of this page counts as printed ink for the pen tool: PEN_FIND ink_L, raised on a page whose darkest
    print is not black (old brown or grey ink: its lines must stay too), up to ink_L_max; a page with no dark print at all keeps ink_L."""
    P = PEN_FIND
    H, W = f.shape[:2]
    sc = 256.0 / max(H, W)
    small = cv2.resize(np.ascontiguousarray(np.clip(f[..., :3], 0, 1).astype(np.float32)), (max(1, int(W * sc)), max(1, int(H * sc))),
                       interpolation=cv2.INTER_AREA) if sc < 1 else np.clip(f[..., :3], 0, 1).astype(np.float32)
    core = float(np.percentile(cv2.cvtColor(np.ascontiguousarray(small), cv2.COLOR_RGB2LAB)[..., 0], 1.0))
    if core > P["ink_core_max"]:                                      # nothing on the page is dark enough to be ink: no print to raise it for
        return float(P["ink_L"])
    return float(np.clip(core + P["ink_over"], P["ink_L"], P["ink_L_max"]))


def find_pen_mask(f: np.ndarray, box, sens: float = 1.0, strict: bool = True):
    """v0.37.37 ('we need a new repair tool... to remove pen and pencil marks. Someone drew a cursive A to the left of the T in Toons'): the pen
    and pencil strokes inside `box` (fractions x0, y0, x1, y1 of the page), as a uint8 mask 0 / 255 (page size). A stroke is a THIN line that is
    darker than the printed colour right round it, or a little darker and greyer / of another hue (graphite, ballpoint). Printed black ink, and a
    ring round it, is never taken, so linework and lettering stay. With `strict` (a box or Fill area) a line that runs into printed black is
    taken for printed art (a whisker, fur, the thin end of a line) and left; painted with the brush, the person has shown the mark, so it is
    taken up to the black, and a line that goes on past the box (a panel border) is left too: the box must hold the whole mark. `sens` (1 = as
    made; the toolbar's Sensitivity) takes fainter marks when higher. Returns (mask, share of the box)."""
    P = PEN_FIND
    sens = float(np.clip(sens, 0.3, 3.0))
    H, W = f.shape[:2]
    mask = np.zeros((H, W), np.uint8)
    bx = _box_px(box, H, W)
    if bx is None:
        return mask, 0.0
    x0, y0, x1, y1 = bx
    if x1 - x0 < 4 or y1 - y0 < 4:
        return mask, 0.0
    s = min(H, W)
    r = max(3, int(round(P["reach"] * s)))
    X0, Y0, X1, Y1 = max(x0 - 2 * r, 0), max(y0 - 2 * r, 0), min(x1 + 2 * r, W), min(y1 + 2 * r, H)
    c = np.ascontiguousarray(np.clip(f[Y0:Y1, X0:X1, :3], 0, 1).astype(np.float32))
    lab = cv2.cvtColor(c, cv2.COLOR_RGB2LAB)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    L = lab[..., 0]
    bgL = cv2.morphologyEx(L, cv2.MORPH_CLOSE, k)                     # the colour round a thin dark line: the line closed over
    bga = cv2.morphologyEx(lab[..., 1], cv2.MORPH_CLOSE, k)
    bgb = cv2.morphologyEx(lab[..., 2], cv2.MORPH_CLOSE, k)
    dark = bgL - L
    grey = np.hypot(bga, bgb) - np.hypot(lab[..., 1], lab[..., 2])
    hue = np.hypot(bga - lab[..., 1], bgb - lab[..., 2])              # a blue line on red has no less chroma, but another hue
    q = math.sqrt(sens)                                               # (gentler than 1 / sens: at 300% the grain of the paper is not a mark)
    cand = (dark > P["dark"] / q) | ((dark > P["grey_dark"] / q) & ((grey > P["grey"] / q) | (hue > 2 * P["grey"] / q)))
    ink = (L < _pen_ink_level(f)).astype(np.uint8)
    ink = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * P["ink_ring"] + 1,) * 2)) > 0
    inside = np.zeros_like(cand)
    inside[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] = True
    cand &= ~ink if strict else (inside & ~ink)                       # strict: seen past the box too, to tell a mark the box holds whole ...
    n, lab_, st, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=8)
    min_px = max(8, int(round(P["min_px"] * s * s / q)))
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] >= min_px
    ring_k = np.ones((4 * r + 1, 4 * r + 1), np.uint8)
    for i in np.nonzero(keep)[0]:                                     # a mark on clean ground, not one line of a texture (fur, shading, grain)
        xa, ya, wa, ha = st[i, 0], st[i, 1], st[i, 2], st[i, 3]
        qa, qb = max(ya - 2 * r, 0), max(xa - 2 * r, 0)
        sub = lab_[qa:ya + ha + 2 * r, qb:xa + wa + 2 * r]
        comp = (sub == i).astype(np.uint8)
        ring = (cv2.dilate(comp, ring_k) > 0) & (comp == 0)
        if ring.any() and float(cand[qa:ya + ha + 2 * r, qb:xa + wa + 2 * r][ring].mean()) > P["clutter"] * (1.0 if strict else 3.0):
            keep[i] = False
    if strict and n > 1:
        near = cv2.dilate(ink.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        keep[np.unique(lab_[near & (lab_ > 0)])] = False
        outside = np.bincount(lab_[~inside].ravel(), minlength=n)          # ... from a line that goes on past it (a panel border, a printed
        keep[1:] &= outside[1:] <= P["past_box"] * st[1:, cv2.CC_STAT_AREA]   # line); a box drawn tight that clips the mark's edge is fine
    m = keep[lab_].astype(np.uint8)
    if P["grow"]:
        m = cv2.dilate(m, np.ones((3, 3), np.uint8), iterations=int(P["grow"]))
    m &= (inside & ~ink).astype(np.uint8)
    found = int(m.sum())
    share = found / float(max(1, (x1 - x0) * (y1 - y0)))
    mask[Y0:Y1, X0:X1] = m * 255
    return mask, share


def remove_pen_marks(out: np.ndarray, box, sens: float = 1.0, info_out: dict = None, strict: bool = True):
    """v0.37.37, Repair > Pen / pencil mark: the strokes find_pen_mask finds inside `box` are filled in from the printed colour round them
    (cv2.inpaint); everything else stays. Nothing is done when the box is mostly 'mark' (PEN_FIND max_share: the box is on drawn art).
    Returns (image float32, pixels filled); info_out['message'] says why when nothing was done."""
    info = info_out if info_out is not None else {}
    info["message"] = ""
    f, _back = _as_float(out)
    if f is None:
        return out, 0
    H, W = f.shape[:2]
    mask, share = find_pen_mask(f, box, sens, strict)
    n = int((mask > 0).sum())
    if n == 0:
        info["message"] = ("No pen or pencil mark found in that box. Raise Sensitivity for a fainter mark" +
                           (", or paint over a mark that runs into a black line (Brush)." if strict else "."))
        return f, 0
    if share > PEN_FIND["max_share"]:
        info["message"] = "Too much of that box looks like a line to be a pen mark (it is probably drawn art). Draw a closer box round the mark."
        return f, 0
    ys, xs = np.nonzero(mask)
    pad = 12
    y0, y1, x0, x1 = max(int(ys.min()) - pad, 0), min(int(ys.max()) + pad + 1, H), max(int(xs.min()) - pad, 0), min(int(xs.max()) + pad + 1, W)
    img8 = (np.clip(f[y0:y1, x0:x1, :3], 0, 1) * 255 + 0.5).astype(np.uint8)
    res8 = cv2.inpaint(img8, mask[y0:y1, x0:x1], 4, cv2.INPAINT_TELEA)
    soft = cv2.GaussianBlur((mask[y0:y1, x0:x1] > 0).astype(np.float32), (0, 0), 0.8)[..., None]
    soft = np.maximum(soft, (mask[y0:y1, x0:x1] > 0).astype(np.float32)[..., None])   # the stroke itself is replaced in full
    res = f.copy()
    res[y0:y1, x0:x1, :3] = f[y0:y1, x0:x1, :3] + (res8.astype(np.float32) / 255.0 - f[y0:y1, x0:x1, :3]) * soft
    return res.astype(np.float32), n


FIND_DAMAGE = dict(
    flat=0.02,       # a pen mark suggested on its own must lie on flat ground: at most this share of edge pixels in the ring round it
    ring=10,         # ... the ring reaches this many pen widths (PEN_FIND reach) out from the mark
    margin=3,        # the suggested box is the mark's, widened by this many pen widths
    most=12,         # at most this many suggestions per page (the biggest first)
)


def find_damage(img, info_out: dict = None) -> list:
    """v0.37.41 (the five-features list: 'Auto-find damage, you confirm'): pen and pencil marks this page may have, found without a box -
    the strokes find_pen_mask finds on the whole page that lie on flat ground (a line next to drawn edges is taken for art), each with a box
    round it that Repair > Pen / pencil takes on its own. Nothing is changed here: each is a suggestion for the person to fix or skip.
    Returns [{'kind': 'pen', 'box': (x0, y0, x1, y1) fractions, 'px': pixels}], the biggest first."""
    P = FIND_DAMAGE
    f, _b = _as_float(img)
    if f is None:
        return []
    H, W = f.shape[:2]
    mask, _share = find_pen_mask(f, (0.0, 0.0, 1.0, 1.0), 1.0, strict=True)
    if not mask.any():
        return []
    r = max(3, int(round(PEN_FIND["reach"] * min(H, W))))
    L8 = np.clip(cv2.cvtColor(np.ascontiguousarray(f[..., :3]), cv2.COLOR_RGB2LAB)[..., 0] * 2.55, 0, 255).astype(np.uint8)
    edges = cv2.Canny(cv2.GaussianBlur(L8, (0, 0), 1.0), 30, 80) > 0
    n, lab_, st, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)
    R = P["ring"] * r
    out = []
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in st[i])
        y0, y1, x0, x1 = max(0, y - R), min(H, y + h + R), max(0, x - R), min(W, x + w + R)
        comp = (lab_[y0:y1, x0:x1] == i).astype(np.uint8)
        outer = cv2.dilate(comp, np.ones((2 * R + 1, 2 * R + 1), np.uint8)) > 0
        inner = cv2.dilate(comp, np.ones((4 * r + 1, 4 * r + 1), np.uint8)) > 0
        ring = outer & ~inner
        if not ring.any() or float(edges[y0:y1, x0:x1][ring].mean()) > P["flat"]:
            continue
        m_ = P["margin"] * r
        box = (max(0, x - m_) / W, max(0, y - m_) / H, min(W, x + w + m_) / W, min(H, y + h + m_) / H)
        out.append({"kind": "pen", "box": tuple(round(v, 5) for v in box), "px": area})
    out.sort(key=lambda d: -d["px"])
    if info_out is not None:
        info_out["found"] = len(out)
    return out[:P["most"]]


STAIN_FIND = dict(px=1100, area=(0.0004, 0.10), drop=(4.5, 36.0), paper=0.55, ink=0.52, solid=0.3, thin=0.016, text=0.36, hard=2.6, fine=9.0, edge=0.03, most=4)
FOLD_FIND = dict(px=1400, strips=16, hit=0.68, score=0.5, alike=0.5, up=0.6, edge=0.03, band=0.012, most=2)


def _page_paper(lab, line):
    """The Lab colour of the page's bare paper (yellowed or white), from its lighter, paler part without lines; None when there is hardly any."""
    ok = (line == 0) & (np.hypot(lab[..., 1], lab[..., 2]) < 32) & (lab[..., 0] > 60)
    if float(ok.mean()) < 0.08:
        return None
    p = lab[ok]
    top = p[:, 0] > np.percentile(p[:, 0], 40)
    hist, xe, ye = np.histogram2d(p[top, 1], p[top, 2], bins=(np.arange(-12, 26, 2.0), np.arange(-6, 34, 2.0)))
    hist = cv2.GaussianBlur(hist.astype(np.float32), (0, 0), 1)
    i, j = np.unravel_index(int(hist.argmax()), hist.shape)
    near = np.hypot(p[:, 1] - xe[i] - 1, p[:, 2] - ye[j] - 1) < 5
    return np.median(p[near], axis=0) if near.any() else None


def find_stains(img) -> list:
    """v0.37.63 (Find damage): brown or yellow stains on the bare paper: places darker and browner than the paper round them (so evenly yellowed paper is none),
    without lettering in them, soft at the edge. Long straight ones are 'tape'. Only suggestions: a pale brown printed figure can look the same. Returns
    [{"kind": "stain" | "tape", "box", "score"}], the clearest first."""
    P = STAIN_FIND
    f, _b = _as_float(img)
    if f is None:
        return []
    H, W = f.shape[:2]
    k = min(1.0, P["px"] / float(max(H, W)))
    s = cv2.resize(np.ascontiguousarray(f[..., :3], np.float32), (max(16, int(W * k)), max(16, int(H * k))), interpolation=cv2.INTER_AREA)
    h, w = s.shape[:2]
    line = cv2.dilate(_stain_line_mask(s, w), np.ones((3, 3), np.uint8))
    lab = cv2.cvtColor(s, cv2.COLOR_RGB2LAB)
    paper = _page_paper(lab, line)
    if paper is None:
        return []
    free = (line == 0).astype(np.float32)
    even = cv2.GaussianBlur(lab * free[..., None], (0, 0), 2.2) / np.maximum(cv2.GaussianBlur(free, (0, 0), 2.2), 1e-3)[..., None]
    like = ((np.abs(even[..., 0] - paper[0]) < 9) & (np.hypot(even[..., 1] - paper[1], even[..., 2] - paper[2]) < 7) & (line == 0)).astype(np.float32)
    wide = cv2.GaussianBlur(like, (0, 0), 0.05 * max(h, w))
    base = cv2.GaussianBlur(even * like[..., None], (0, 0), 0.05 * max(h, w)) / np.maximum(wide, 1e-3)[..., None]       # (the paper as it is round here)
    base[wide < 0.03] = paper
    drop, da, db = base[..., 0] - even[..., 0], even[..., 1] - base[..., 1], even[..., 2] - base[..., 2]
    brown = ((drop > 3.0) & (drop < P["drop"][1]) & (db > -1.0) & (da > -2.5) & (np.hypot(da, db) < 36) & ((db + 0.6 * np.maximum(da, 0)) > 0.12 * drop)
             & (da < 1.1 * np.maximum(db, 0) + 3.5) & (line == 0))                                        # (redder than brown: red print)
    m = cv2.morphologyEx(brown.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    n, lbl, st, _c = cv2.connectedComponentsWithStats(m, connectivity=8)
    slope = cv2.magnitude(cv2.Sobel(even[..., 0], cv2.CV_32F, 0, 1), cv2.Sobel(even[..., 0], cv2.CV_32F, 1, 0)) / 8.0
    busy, fine = cv2.blur(line.astype(np.float32), (15, 15)), np.abs(lab[..., 0] - even[..., 0])
    out = []
    for i in range(1, n):
        x, y, bw, bh, a = (int(v) for v in st[i])
        if not P["area"][0] * h * w <= a <= P["area"][1] * h * w or min(bw / w, bh / h) < P["thin"] or a < P["solid"] * bw * bh:
            continue
        if (y + bh) / h < P["edge"] or y / h > 1 - P["edge"] or (x + bw) / w < P["edge"] or x / w > 1 - P["edge"]:
            continue
        r = 8
        reg = (slice(max(0, y - r), y + bh + r), slice(max(0, x - r), x + bw + r))
        c, ln = (lbl[reg] == i).astype(np.uint8), line[reg] > 0
        ring = (cv2.dilate(c, np.ones((13, 13), np.uint8)) > 0) & (cv2.dilate(c, np.ones((5, 5), np.uint8)) == 0)
        rim = (cv2.dilate(c, np.ones((3, 3), np.uint8)) > 0) & (cv2.erode(c, np.ones((3, 3), np.uint8)) == 0) & ~ln
        on = ring & ~ln
        if int(on.sum()) < 20 or not rim.any():
            continue
        dr = float(np.median(drop[reg][c > 0]))
        if (dr < P["drop"][0] or float(like[reg][on].mean()) < P["paper"] or float(ln[ring].mean()) > P["ink"] or float(busy[reg][c > 0].mean()) > P["text"]
                or float(np.median(slope[reg][rim])) > P["hard"] or float(fine[reg][c > 0].mean()) > P["fine"]):
            continue
        (rw, rh), full = cv2.minAreaRect(cv2.findNonZero(c))[1], a
        tape = min(rw, rh) > 0 and max(rw, rh) > 2.0 * min(rw, rh) and full > 0.82 * rw * rh and max(rw, rh) > 0.10 * w
        px, py = 0.008, 0.008 * w / h
        out.append({"kind": "tape" if tape else "stain", "score": dr * math.sqrt(a / float(h * w)),
                    "box": tuple(round(float(v), 5) for v in (max(0.0, x / w - px), max(0.0, y / h - py), min(1.0, (x + bw) / w + px), min(1.0, (y + bh) / h + py)))})
    out.sort(key=lambda d: -d["score"])
    return out[:P["most"]]


def find_folds(img) -> list:
    """v0.37.63 (Find damage): a fold right across the page: a thin LIGHT line that runs straight from side to side (or top to bottom, up to about 12 degrees off)
    whatever is printed there. (Dark lines are nearly always panel frames.) Returns [{"kind": "crease", "poly": a narrow band along it, "box"}]."""
    P = FOLD_FIND
    f, _b = _as_float(img)
    if f is None:
        return []
    H, W = f.shape[:2]
    k = min(1.0, P["px"] / float(max(H, W)))
    s = cv2.resize(np.ascontiguousarray(f[..., :3], np.float32), (max(64, int(W * k)), max(64, int(H * k))), interpolation=cv2.INTER_AREA)
    L0, ns, out = cv2.cvtColor(s, cv2.COLOR_RGB2LAB)[..., 0], P["strips"], []
    for turned in (False, True):
        L = np.ascontiguousarray(L0.T) if turned else L0
        h, w = L.shape
        line = (cv2.morphologyEx(L, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 7))) > 4).astype(np.float32)
        line = cv2.dilate(line, np.ones((3, 1), np.uint8))
        e, col = np.linspace(0, w, ns + 1).astype(int), np.arange(ns)
        prof = cv2.dilate(np.stack([line[:, e[i]:e[i + 1]].mean(1) for i in col], 1), np.ones((3, 1), np.uint8))       # how much of each strip has the line, row by row
        lite = np.stack([L[:, e[i]:e[i + 1]].mean(1) for i in col], 1)
        at, ys, best = (col + 0.5) / ns - 0.5, np.arange(h), []
        for sl in np.arange(-0.22, 0.2201, 0.0025) * w:
            yy = np.rint(ys[:, None] + sl * at[None]).astype(int)
            ok = (yy >= 12) & (yy < h - 12)
            v = np.where(ok, prof[np.clip(yy, 0, h - 1), col], 0)
            hit, sc = (v > 0.45).mean(1), v.mean(1) * (ok.mean(1) > 0.85)
            y = int(np.argmax(sc + 0.5 * hit))
            best.append((float(hit[y]), float(sc[y]), y, float(sl)))
        best.sort(key=lambda b_: -(b_[0] + b_[1]))
        seen = []
        for hit, sc, y, sl in best:
            if len(seen) >= 12 or hit < P["hit"] or sc < P["score"]:
                break
            if any(abs(y - q) < 0.02 * h for q in seen):
                continue
            seen.append(y)
            yy = np.clip(np.rint(y + sl * at).astype(int), 12, h - 13)
            a, b, mid = lite[yy - 9, col], lite[yy + 9, col], np.max([lite[yy + d, col] for d in (-1, 0, 1)], axis=0)
            if float((np.abs(a - b) < 9).mean()) < P["alike"] or float((mid > np.maximum(a, b) + 1.5).mean()) < P["up"]:
                continue                                                # (another colour above than below: an edge of the print, not a fold)
            p0, p1 = (y - sl / 2.0) / h, (y + sl / 2.0) / h
            if max(p0, p1) < P["edge"] or min(p0, p1) > 1 - P["edge"]:
                continue
            band = [(0.0, p0 - P["band"]), (1.0, p1 - P["band"]), (1.0, p1 + P["band"]), (0.0, p0 + P["band"])]
            band = [(min(max(q, 0.0), 1.0), r) if turned else (r, min(max(q, 0.0), 1.0)) for r, q in band]
            band = [(round(float(q), 5), round(float(r), 5)) for q, r in band]
            out.append({"kind": "crease", "poly": band, "score": hit + sc, "box": (min(q[0] for q in band), min(q[1] for q in band), max(q[0] for q in band), max(q[1] for q in band))})
    out.sort(key=lambda d: -d["score"])
    return out[:P["most"]]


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


def pencil_strokes(out: np.ndarray, strokes, width: float, rgb=None, src=None, guard: bool = True, mask=None, amount: float = 1.0):
    """Pencil: paint the marked pixels. Flat (`rgb`, 0..255): one colour. Texture (`src` = (dx, dy) page fractions): each pixel takes the
    pixel that far away, as the page was before the stroke (a clone stamp: the dots of the printing come along, so the fill blends in).
    `guard`: black linework under the stroke is kept. v0.36.83 (Colour > Add colour): `mask` (uint8 0 / 255, page size) in place of strokes fills
    a box or free-form area; `amount` (0..1, the toolbar's Coverage) lays the colour on partly. Returns (image, painted pixel count)."""
    H, W = out.shape[:2]
    if mask is None:
        mask, wpx = stroke_mask(out.shape, strokes, width)
    else:
        mask = (np.asarray(mask) > 0).astype(np.uint8) * 255
    area = int((mask > 0).sum())
    if area == 0 or area > BRUSH_MAX_SHARE * H * W or (rgb is None and src is None):
        return out, 0
    scale = 255.0 if out.dtype == np.uint8 else 1.0
    y0, y1, x0, x1 = _mask_box(mask, 2)
    soft = cv2.GaussianBlur(mask[y0:y1, x0:x1], (0, 0), 0.7)
    ys, xs = np.nonzero(soft)
    m = soft[ys, xs].astype(np.float32) / 255.0                        # only the pixels the brush touches are worked on
    reg = out[y0:y1, x0:x1][ys, xs].astype(np.float32) / scale
    if src is not None:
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


# --------------------------------------------------------------------------- #
# Colour restoration: strengthen printed colour that cleaning faded
# --------------------------------------------------------------------------- #
PAPER_AB_DEV = 25.0     # v0.36.78: on AGED paper, a 'paper' cell further than this (Lab a / b) from the page's own paper colour is art, not paper (the comet: 29-31; aged paper on the golden pages strays up to 24) ...
PAPER_AGED_C = 22.0     # ... aged paper: its colour's chroma is at least this (the Golden Age samples: 27-28). On whiter paper (digital pages, covers) coloured art often joins the paper network and nothing was changed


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
ENRICH_DEPTH = 10.0              # lightness units a strongly coloured area deepens at amount 1.0 (fresh ink is denser than faded ink)
ENRICH_COVER_FLOOR = 12.0       # on a page with no paper to measure, colour weaker than this (Lab chroma) is not lifted: an aged grey's faint yellow is a stain (v0.36.35)
ENRICH_BLUE_DEPTH = 6.0           # extra lightness units a printed blue deepens (a fresh blue ink is deep, not bright; v0.36.39)
ENRICH_SKIN_KEEP = 0.5            # share of the lift and deepening a flesh-coloured pixel does NOT get
ENRICH_SKIN_AREA_KEEP = 0.85      # ... and a flesh-coloured AREA (v0.36.40: a halftone face is pale flesh with red dots; each dot alone is 'red' and went crimson)
ENRICH_SKIN_AREA_C = 44.0         # an area is flesh while its average chroma is below this (a salmon-red ground is above it)
ENRICH_SKIN_AREA_L = 44.0         # ... and its average lightness above this (ramp of 8)
ENRICH_BLUE_LIFT_KEEP = 0.30     # share of the chroma lift a blue does NOT get (the lift made blues electric; v0.36.39)
ENRICH_YELLOW_KEEP = 0.75        # share of the deepening a light yellow does NOT get (v0.36.34)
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


PAPER_CREAM = (0xF2 / 255.0, 0xEB / 255.0, 0xD9 / 255.0)   # fresh uncoated newsprint, #F2EBD9 (the press-accurate paper target for Golden / Silver / Bronze Age scans)
PAPER_MODERN_MIN = 0.93       # a page whose paper measured at least this white in every channel before cleaning is modern coated stock: it keeps its white
PAPER_TONE_L0, PAPER_TONE_LRAMP = 80.0, 10.0       # paper-like = light (Lab L from 80, full at 90) ...
PAPER_TONE_TINTS = True       # v0.36.82: light printed tints take the cream as well, by lightness ...
PAPER_TONE_TINT_L = (50.0, 88.0)   # ... none at Lab L 50 and darker, all of it from L 88 (with a soft curve between) ...
PAPER_TONE_MIN_SHARE = 0.01   # fewer paper-like pixels than this (1% of the page): nothing worth toning
PAPER_TONE_C0, PAPER_TONE_CRAMP = 11.0, 7.0        # ... and neutral (full up to chroma 4, none from 11): printed colour, including a pale 25% tint (chroma ~13), is not paper
PAPER_COOL_K, PAPER_COOL_FLOOR, PAPER_COOL_MAX, PAPER_COOL_A = 7.0, 0.8, 8.0, 0.7
PAPER_COOL_C0, PAPER_COOL_CRAMP = 20.0, 8.0         # pale and low in chroma: full up to chroma 12, none from 20   # v0.36.39: a printed pale-blue sky that the paper steps whitened keeps its cool tint (the paper step kept only ~40% of it)
GROUND_FINE, GROUND_BIG = 4.0, 28.0              # v0.36.39 even_cover_ground: sigma (at 1800 px) of the fine chroma smoothing / of the large-scale colour field of a pale printed ground
GROUND_DB_MAX, GROUND_DA_MAX = 14.0, 6.0         # most b* (yellow stain only) / a* (either way) the large-scale correction may move
GROUND_WARM_B0, GROUND_WARM_RAMP = 2.0, 4.0     # the ground is warm (and evened) from large-scale b* 2, fully from 6; bluer ground (a real blue sky) is not touched
GROUND_MIN_AREA = 0.01                           # a pale ground region counts when it covers at least this share of the page
EDGE_RES_FULL, EDGE_RES_END = 0.032, 0.050      # v0.36.39: edge residue is cleaned within 3.2% of the page's short side from an edge, fading out by 5%
EDGE_RES_TEXTURE = 0.30                          # share of the pixel's own fine lightness texture (halftone dots) that is kept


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


def even_cover_ground(img: np.ndarray, whitened: bool = False):
    """v0.36.39 (the Air Force cover's 'base blue'): the large pale ground of a full-bleed cover (a halftone sky: pale, low in chroma, the biggest area on the page) is
    patchy in COLOUR (yellow wash, green blotches, ring-shaped yellow-green halos round the dots) while its lightness and dots are fine. Only CHROMA is evened, so no dot, edge
    or line is softened: (1) ground pixels get the local ground chroma (sigma GROUND_FINE) in place of their own, which removes the halos; (2) the large-scale colour of the
    ground (sigma GROUND_BIG) is brought to its cleanest part: yellow (+b*) above the 20th percentile is taken off (up to GROUND_DB_MAX; a stain is never bluer than clean ground)
    and a* is levelled to its median (up to GROUND_DA_MAX). Only regions that are pale, low in chroma, not reddish (flesh is a* 8 and up) and big are touched; lightness is not
    changed. Only WARM ground is evened (GROUND_WARM_*), so the pale blue sky of a blue cover is not touched.
    `whitened` (v0.37.64): the bare paper of this cover was just made white; that white is not part of the ground (it pulled a pale sky beside it to pink). Returns (image, share of the page corrected)."""
    if img.ndim != 3 or min(img.shape[:2]) < 200:
        return img, 0.0
    H, W = img.shape[:2]
    sc = max(H, W) / 1800.0
    gb = lambda x, sg: cv2.GaussianBlur(x, (0, 0), max(sg, 0.5))
    lab = cv2.cvtColor(np.ascontiguousarray(img, np.float32), cv2.COLOR_RGB2LAB)
    L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]
    C = np.hypot(A, B)
    Ls = gb(L, 3 * sc); As = gb(A, 3 * sc); Cs = np.hypot(As, gb(B, 3 * sc))
    r0 = np.clip((Ls - 58) / 8, 0, 1) * np.clip((40 - Cs) / 6, 0, 1) * np.clip((7 - As) / 4, 0, 1)
    if whitened:
        r0 = r0 * (cv2.dilate(((Ls > 90) & (Cs < 6)).astype(np.uint8), np.ones((9, 9), np.uint8)) == 0)
    m = (r0 > 0.5).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
    n, lbl, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] >= GROUND_MIN_AREA * H * W
    if not keep.any():
        return img, 0.0
    R = gb(keep[lbl].astype(np.float32), 2.0)
    g = np.clip((L - 52) / 8, 0, 1) * np.clip((34 - C) / 6, 0, 1) * R                          # strict: the pixels that are ground
    gl = np.clip((L - 52) / 8, 0, 1) * np.clip((52 - C) / 8, 0, 1) * np.clip((8 - A) / 4, 0, 1) * R   # loose: the field estimate (a yellow wash is chromatic)
    wsh = R * np.clip((L - 48) / 8, 0, 1)
    sel = gl > 0.9
    if float(sel.mean()) < 0.01:
        return img, 0.0
    s1, s2 = GROUND_FINE * sc, GROUND_BIG * sc
    den = gb(g, s1) + 1e-4
    Fa, Fb = gb(g * A, s1) / den, gb(g * B, s1) / den
    den2 = gb(gl, s2) + 1e-4
    Ga, Gb = gb(gl * A, s2) / den2, gb(gl * B, s2) / den2
    b_ref, a_ref = max(float(np.percentile(Gb[sel], 20)), GROUND_WARM_B0 + GROUND_WARM_RAMP), float(np.median(Ga[sel]))
    dB = np.clip(Gb - b_ref, 0, GROUND_DB_MAX)
    dA = np.clip(Ga - a_ref, -GROUND_DA_MAX, GROUND_DA_MAX)
    wy = np.clip((Gb - GROUND_WARM_B0) / GROUND_WARM_RAMP, 0, 1)           # only a WARM ground (yellow wash, yellow-green halos) is evened: a real blue sky is printed colour
    g = g * wy
    wsh = wsh * wy
    A1 = A * (1 - g) + Fa * g - wsh * dA
    B1 = B * (1 - g) + Fb * g - wsh * dB
    out = cv2.cvtColor(np.stack([L, A1, B1], -1).astype(np.float32), cv2.COLOR_LAB2RGB)
    return np.clip(out, 0, 1).astype(img.dtype), float((R > 0.5).mean())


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


MODERN_VIBRANCE_SCALE = 0.25  # v0.36.50: on a modern release page the colour-enrichment level is this share of what it is on an old scan (and the Golden Age ink palette is not applied)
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


BOOK_MIN_PAGES = 6            # v0.36.52: a book check needs at least this many ordinary pages (covers and spreads left out)
BOOK_SIZE_TOL = 0.15          # ... a page whose area is this far (fraction) from the book's median area is the odd one out
BOOK_ASPECT_TOL = 0.12        # ... or whose width/height ratio is this far from the median ratio
BOOK_PAPER_DE = 16.0          # ... or whose paper (as scanned) is this many Lab units from the median paper
BOOK_ODD_SHARE = 0.20         # ... a kind (digital or not) counts as odd only when at most this share of the book has it


def _paper_lab(h):
    c = _hex_to_rgb01(h)
    if not c:
        return None
    c = np.array([((v + 0.055) / 1.055) ** 2.4 if v > 0.04045 else v / 12.92 for v in c])
    xyz = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]]) @ c
    t = xyz / np.array([0.95047, 1.0, 1.08883])
    f = np.where(t > 0.008856, np.cbrt(t), 7.787 * t + 16 / 116)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


def book_outliers(reps) -> dict:
    """v0.36.52: pages of one book (reports in reading order) that differ from their neighbours: {index: reason}. Only a look-again hint, never a change:
    a size or shape unlike the book's, a paper colour unlike the book's, or a lone digital (or lone scanned) page. Needs BOOK_MIN_PAGES ordinary pages;
    covers, errors, pages that were only converted and pages without the numbers are left out, and a book with a mixed kind (about half digital) is not judged on kind at all."""
    use = []
    for i, r in enumerate(reps or []):
        try:
            if not r or r.get("error") or r.get("convert_only") or "cover" in (r.get("page_kinds") or []) or "full_bleed" in (r.get("page_kinds") or []):
                continue
            w, h = float(r.get("width") or 0), float(r.get("height") or 0)
            if w > 0 and h > 0:
                use.append((i, r, w, h))
        except Exception:
            continue
    if len(use) < BOOK_MIN_PAGES:
        return {}
    out = {}

    def add(i, why):
        out.setdefault(i, []).append(why)
    area = np.median([w * h for _, _, w, h in use])
    asp = np.median([w / h for _, _, w, h in use])
    for i, r, w, h in use:
        if abs(w * h / area - 1) > BOOK_SIZE_TOL or abs((w / h) / asp - 1) > BOOK_ASPECT_TOL:
            add(i, "its size (%dx%d) is unlike the rest of the book (about %dx%d)" % (w, h, round((area * asp) ** 0.5), round((area / asp) ** 0.5)))
    labs = [(i, _paper_lab(r.get("paper_before"))) for i, r, _, _ in use]
    labs = [(i, l) for i, l in labs if l is not None]
    if len(labs) >= BOOK_MIN_PAGES:
        med = np.median(np.array([l for _, l in labs]), axis=0)
        for i, l in labs:
            if float(np.linalg.norm(l - med)) > BOOK_PAPER_DE:
                add(i, "its paper colour differs from the rest of the book")
    dig = [bool(r.get("digital_original")) for _, r, _, _ in use]
    share = sum(dig) / len(dig)
    for (i, r, _, _), d in zip(use, dig):
        if d and share <= BOOK_ODD_SHARE:
            add(i, "it reads as a digital original in a book of scanned pages")
        elif (not d) and share >= 1 - BOOK_ODD_SHARE:
            add(i, "it reads as scanned in a book of digital originals")
    return {i: "; ".join(v) for i, v in out.items()}


def apply_book_check(reps) -> int:
    """Adds book_outliers() reasons to each report's 'review' (keeping any reason it already has). Returns how many pages were newly flagged."""
    n = 0
    for i, why in book_outliers(reps).items():
        r = reps[i]
        r["review"] = (r["review"] + "; " if r.get("review") else "") + "book check: " + why
        n += 1
    return n


CLEAN_PAPER_MIN = 0.965       # the paper, as measured, is at least this white in every channel both before and after the paper step (nothing to correct)
CLEAN_BLACK_CORE_MAX = 0.10   # ... the black ink read from the lettering is already this dark or darker (0..1)
CLEAN_OWN_BLACK_MAX = 0.010   # ... and the page's own darkest tones are already black


def _hex_to_rgb01(h):
    try:
        h = str(h).lstrip("#")
        return [int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]
    except Exception:
        return None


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


GROUND_MIN_SHARE = 0.06       # a ground (the flat colour a cover is printed on) must cover at least this share of the page to be levelled (v0.36.35)
GROUND_MAX_LIFT = 9.0         # the most a stained patch is lightened (Lab L) towards the clean ground around it
GROUND_NEIGHBOURHOOD = 100.0  # the clean level of a patch is read from the ground within about this many pixels of it (at 1000 px page size)
GROUND_ENVELOPE_PASSES = 3    # how many times the clean level is re-averaged over only the patches that are not darker than it
GROUND_STRENGTH = 0.85        # share of the stain that is taken out (the rest stays: this is cleaning, not repainting)
GROUND_MIN_SPREAD = 3.5       # a ground whose patches differ by less than this (Lab L, 10th to 90th percentile) is clean: nothing is done


def level_cover_ground(out: np.ndarray, ref=None):
    """v0.36.35: a worn cover's big flat ground (the yellow behind the title lines) is blotched by stains, foxing and creases: patches that are darker,
    duller and browner than the clean print around them. The paper steps cannot see them (a full-bleed cover has no paper margin), and the
    enrichment only made them stronger ('the yellow makes it look muddy; staining between the title rows'). Here the ground is found as the
    page's biggest flat light colour; for every patch the clean level of its own neighbourhood is estimated (the upper envelope of the
    ground around it, by iterated averaging that ignores everything darker), and the patch is lightened and given back its colour toward that level
    (never darkened, never beyond GROUND_MAX_LIFT, never more than GROUND_STRENGTH of the difference). Only slowly varying patches change: the
    grain, halftone dots, lettering, lines and everything that is not that flat ground are left exactly as they are, and a smooth gradient is
    not flattened (it is the neighbourhood's own level). A clean ground, or a cover with no big flat ground, is returned unchanged.
    Returns (image, share of the page changed)."""
    if out.ndim != 3:
        return out, 0.0
    H, W = out.shape[:2]
    if min(H, W) < 160:
        return out, 0.0
    s = min(1.0, 1000.0 / max(H, W))
    sm = cv2.resize(np.ascontiguousarray(out, np.float32), (max(8, int(W * s)), max(8, int(H * s))), interpolation=cv2.INTER_AREA) if s < 1.0 else np.ascontiguousarray(out, np.float32)
    h, w = sm.shape[:2]
    lab = cv2.cvtColor(sm, cv2.COLOR_RGB2LAB)
    L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]
    C = np.hypot(A, B)
    hue = np.degrees(np.arctan2(B, A)) % 360.0
    cand = (L >= 58.0) & (C >= 38.0)
    if float(cand.mean()) < GROUND_MIN_SHARE:
        return out, 0.0
    hist = np.bincount(np.clip((hue[cand] // 10).astype(int), 0, 35), minlength=36).astype(np.float32)
    hist = hist + np.roll(hist, 1) * 0.5 + np.roll(hist, -1) * 0.5
    h0 = (int(np.argmax(hist)) * 10 + 5.0)
    dh = np.abs((hue - h0 + 180.0) % 360.0 - 180.0)
    fam = cand & (dh <= 24.0)
    sd = np.sqrt(np.maximum(cv2.GaussianBlur(L * L, (0, 0), 2.5) - cv2.GaussianBlur(L, (0, 0), 2.5) ** 2, 0))
    flat = fam & (sd <= 7.0)                                              # flat colour, not shaded or hatched art
    flat = cv2.morphologyEx(flat.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lbl, st, _ = cv2.connectedComponentsWithStats(flat, connectivity=4)
    keep = np.zeros(n, bool)
    for i in range(1, n):
        keep[i] = st[i][4] >= 0.012 * h * w                               # a patch of colour in the art is not the ground
    m0 = keep[lbl]
    if float(m0.mean()) < GROUND_MIN_SHARE:
        return out, 0.0
    m = cv2.erode(m0.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)            # stay off the edges of the lettering and lines
    if float(m.mean()) < 0.5 * GROUND_MIN_SHARE:
        return out, 0.0
    blur = lambda x, sg: cv2.GaussianBlur(x, (0, 0), sg)
    ml = np.maximum(blur(m, 4.0), 1e-3)
    ML, MA, MB = blur(L * m, 4.0) / ml, blur(A * m, 4.0) / ml, blur(B * m, 4.0) / ml                # the ground's own colour, patch by patch (not the grain)
    spread = float(np.percentile(ML[m > 0], 90) - np.percentile(ML[m > 0], 10))
    if spread < GROUND_MIN_SPREAD:
        return out, 0.0
    sg = GROUND_NEIGHBOURHOOD * max(h, w) / 1000.0                                                # the neighbourhood: a few % of the page (blotches up to ~100 px are lifted)
    cap = float(np.percentile(ML[m > 0], 92))                                                      # a few bright specks (a chip, a pale edge) are not the clean level
    wgt = m * (ML <= cap + 0.5).astype(np.float32)
    for _ in range(GROUND_ENVELOPE_PASSES):                                                        # upper envelope: average again over what is not darker than the average
        bl = np.maximum(blur(wgt, sg), 1e-3)
        env = blur(ML * wgt, sg) / bl
        nxt = m * ((ML >= env) & (ML <= cap + 0.5)).astype(np.float32)
        if float(nxt.sum()) < 0.02 * float(m.sum()):                                               # (too few left to average: stop at the last good level)
            break
        wgt = nxt
    bl = np.maximum(blur(wgt, sg), 1e-3)
    env_l, env_a, env_b = (blur(x * wgt, sg) / bl for x in (ML, MA, MB))
    lack = np.clip(env_l - ML - 0.5, 0.0, GROUND_MAX_LIFT / GROUND_STRENGTH) * GROUND_STRENGTH
    pull = np.clip(lack / 3.0, 0.0, 1.0)
    dA = np.clip(env_a - MA, -9.0, 9.0) * pull * GROUND_STRENGTH
    dB = np.clip(env_b - MB, -9.0, 9.0) * pull * GROUND_STRENGTH
    chroma_up = ((np.hypot(env_a, env_b) - np.hypot(MA, MB)) > 0).astype(np.float32)               # colour is only ever given back, never taken away
    dA, dB = dA * chroma_up, dB * chroma_up
    wf = blur(m, 1.5)
    up = lambda x: cv2.resize((x * wf).astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR) if (h, w) != (H, W) else (x * wf).astype(np.float32)
    dL_f, dA_f, dB_f = up(lack), up(dA), up(dB)
    share = float((dL_f > 0.5).mean())
    if share < 0.005:
        return out, 0.0
    lf = cv2.cvtColor(np.ascontiguousarray(out, np.float32), cv2.COLOR_RGB2LAB)

    def build(t):
        return cv2.cvtColor(np.stack([np.clip(lf[..., 0] + dL_f * t, 0, 100), lf[..., 1] + dA_f * t, lf[..., 2] + dB_f * t], -1).astype(np.float32), cv2.COLOR_LAB2RGB)

    full = build(1.0)
    ok = (full.min(-1) >= -0.002) & (full.max(-1) <= 1.002)
    if not ok.all():                                                                              # a strong yellow that cannot get lighter at its strength: as far as it fits
        lo_t, hi_t = np.zeros((H, W), np.float32), np.ones((H, W), np.float32)
        for _ in range(5):
            mid = (lo_t + hi_t) / 2
            g = build(mid)
            good = (g.min(-1) >= -0.002) & (g.max(-1) <= 1.002)
            lo_t, hi_t = np.where(good, mid, lo_t), np.where(good, hi_t, mid)
        t = np.where(ok, 1.0, lo_t)
        full = cv2.cvtColor(np.stack([np.clip(lf[..., 0] + dL_f * t, 0, 100), lf[..., 1] + dA_f * t, lf[..., 2] + dB_f * t], -1).astype(np.float32), cv2.COLOR_LAB2RGB)
    return np.clip(full, 0, 1).astype(out.dtype), share


COVER_LIGHT_SLACK = 3.0       # a colour (or grey) on a cover may end up at most this much darker (Lab L) than the scan had it (v0.36.35)
COVER_LIGHT_MIN_L = 42.0      # only above this lightness: black ink, dark lines and the deepest colour are meant to get deeper
COVER_LIGHT_MIN_C = 6.0       # ... and only colour or grey, not paper white


BARE_WHITE = (97.0, 0.0, 2.0)                    # v0.37.58: bare paper on a cover (white letters, balloons) comes out this white (Lab)
BARE_L, BARE_AB = (8.0, 13.0), (6.5, 11.0)       # ... a place this near to the paper's own scanned colour is bare paper (whole, not at all)
BARE_YELLOW = 9.0                                # ... whitened when the finished page shows it yellower than this (Lab chroma)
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


def keep_cover_light(out: np.ndarray, ref: np.ndarray):
    """v0.36.35: on a cover the newsstand colour and the colour enrichment each deepen light printed colour (a yellow ground, skin) a little, and
    together they made covers 'darker and muddy' (Secret Romances: yellow ground L 73.3 -> 68.8 in the 0.36.34 cleaned file; My Secret Marriage: 87.8 -> 83.7). A
    cover keeps its colour close to the original, so a light colour is not allowed to end up more than COVER_LIGHT_SLACK darker than the
    scan had it. Where it is, its lightness (only) is brought back up to that limit, as a smooth change that follows the average lightness of the
    area, so no texture, dot or line changes. Black ink, dark lines and deep colour are not touched, and nothing is ever made darker.
    Returns (image, share of the page raised)."""
    if ref is None or ref.shape != out.shape or out.ndim != 3:
        return out, 0.0
    H, W = out.shape[:2]
    if min(H, W) < 96:
        return out, 0.0
    f = np.ascontiguousarray(out, np.float32)
    lo = cv2.cvtColor(np.ascontiguousarray(ref, np.float32), cv2.COLOR_RGB2LAB)
    ln = cv2.cvtColor(f, cv2.COLOR_RGB2LAB)
    sg = max(2.5, 3.0 * max(H, W) / 1800.0)
    blur = lambda x: cv2.GaussianBlur(x, (0, 0), sg)
    w = np.clip((lo[..., 0] - 40.0) / 10.0, 0, 1) * np.clip((ln[..., 0] - 40.0) / 10.0, 0, 1)      # black ink and dark lines take no part in the averages
    ws = np.maximum(blur(w), 1e-3)
    mLo, mLn = blur(lo[..., 0] * w) / ws, blur(ln[..., 0] * w) / ws
    mCo = blur(np.hypot(lo[..., 1], lo[..., 2]) * w) / ws
    lack = np.clip(mLo - COVER_LIGHT_SLACK - mLn, 0.0, 14.0)
    area = np.clip((mLo - COVER_LIGHT_MIN_L) / 8.0, 0, 1) * np.clip((mCo - COVER_LIGHT_MIN_C) / 6.0, 0, 1) * np.clip((ws - 0.3) / 0.3, 0, 1)
    px = np.clip((ln[..., 0] - (COVER_LIGHT_MIN_L - 8.0)) / 12.0, 0, 1) * np.clip((np.hypot(ln[..., 1], ln[..., 2]) - 3.0) / 8.0, 0, 1)     # only coloured or grey pixels carry the raise: not black ink, not paper white
    dL = (lack * area * px).astype(np.float32)
    share = float((dL > 0.5).mean())
    if share < 0.001:
        return out, 0.0

    def build(t):
        return cv2.cvtColor(np.stack([np.clip(ln[..., 0] + dL * t, 0, 100), ln[..., 1], ln[..., 2]], -1).astype(np.float32), cv2.COLOR_Lab2RGB)

    full = build(1.0)
    ok = (full.min(-1) >= -0.002) & (full.max(-1) <= 1.002)
    if not ok.all():                                       # a very strong colour cannot be made lighter at the same hue and strength: raise it as far as it fits
        lo_t, hi_t = np.zeros((H, W), np.float32), np.ones((H, W), np.float32)
        for _ in range(5):
            mid = (lo_t + hi_t) / 2
            g = build(mid)
            good = (g.min(-1) >= -0.002) & (g.max(-1) <= 1.002)
            lo_t, hi_t = np.where(good, mid, lo_t), np.where(good, hi_t, mid)
        t = np.where(ok, 1.0, lo_t)[..., None]
        full = cv2.cvtColor(np.stack([np.clip(ln[..., 0] + dL * t[..., 0], 0, 100), ln[..., 1], ln[..., 2]], -1).astype(np.float32), cv2.COLOR_Lab2RGB)
    return np.clip(full, 0, 1).astype(out.dtype), share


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


def enrich_colour(rgb: np.ndarray, amount: float = 0.7, yellow_keep: float = 0.0, weak_floor: float = 6.0, flesh_areas: bool = True):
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
    L = L - ENRICH_DEPTH * amount * np.clip((Cg - c0) / 14.0, 0, 1) * np.clip((92.0 - L) / 20.0, 0, 1) * (1.0 - prot) * (1.0 - float(yellow_keep) * ylw) - ENRICH_BLUE_DEPTH * amount * wblue * np.clip((Cg - c0) / 14.0, 0, 1) * np.clip((92.0 - L) / 20.0, 0, 1)   # ink density: coloured areas also go deeper, not only stronger

    def fits(Lx, k):
        t = cv2.cvtColor(np.stack([Lx, a * k, b * k], -1).astype(np.float32), cv2.COLOR_Lab2RGB)
        return (_cmin(t) >= -0.002) & (_cmax(t) <= 1.002)

    dl_max = 9.0 * amount * np.clip((Cg - c0) / 14.0, 0, 1)        # how far this pixel may deepen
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
RESTORE_HEADROOM_COVER = 2.0 # ... but a COVER keeps the old +2: the approved Parade cover (and the other golden covers) must come out as they were
NOISE_RELAX_FULL, NOISE_RELAX_NONE = 3.5, 6.0   # v0.36.41 'do not leave noisy scans grainier': the stronger 0.36.40 enhancement limits (colour headroom, black point) are used in full on a scan whose
                                                # measured noise (sigma on the 0..255 scale, flat paper) is at most the first; from the second up the 0.36.39 limits; in between, a smooth mix
BLACK_ANCHOR_MAX_STRICT, BLACK_ANCHOR_FAINT_STRICT = 0.22, 0.55      # the 0.36.39 black-point limits (BLACK_ANCHOR_MAX / _FAINT are the 0.36.40 ones)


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


def geometry_edit(rgb, e):
    """Apply one hand geometry edit to a page (float or 8-bit RGB) and return the new picture, or None when it cannot be done.
      {"kind": "rotate", "quarter": k, "angle": degrees, "mode": "pad" | "same" | "crop"}   k quarter turns (counter-clockwise), then a
          fine straighten by `angle` (about the centre; the empty wedges take the page's own edge colour, nothing is invented);
      {"kind": "trim", "frac": (left, top, right, bottom), "keep": bool}   each side as a share of that side's length; the strip is cut
          off. With `keep` the page keeps its size: paper colour taken from the page's own edge is added where the strip was.
    Never takes more than 40% of the page across, and never leaves less than 64 px."""
    f, back = _as_float(rgb)
    if f is None or not isinstance(e, dict):
        return None
    k = e.get("kind")
    H, W = f.shape[:2]
    if k == "rotate":
        try:
            q = int(e.get("quarter", 0)) % 4
            ang = float(e.get("angle", 0.0))
        except Exception:
            return None
        if not math.isfinite(ang) or abs(ang) > 45.0:
            return None
        out = np.ascontiguousarray(np.rot90(f, q)) if q else f
        if abs(ang) >= 0.01:
            mode = e.get("mode") if e.get("mode") in ("pad", "same", "crop") else "pad"
            out = rotate_image(out, ang, mode)
        elif not q:
            return None
        return back(np.ascontiguousarray(out))
    if k == "trim":
        try:
            fr = [float(v) for v in e.get("frac", (0, 0, 0, 0))]
            assert len(fr) == 4 and all(math.isfinite(v) and v >= -TRIM_ADD_MAX for v in fr)
        except Exception:
            return None
        cut = [max(v, 0.0) for v in fr]                      # v0.37.29: a negative side ADDS a strip of plain paper that wide
        add = [max(-v, 0.0) for v in fr]
        l, t, r, b = int(round(cut[0] * W)), int(round(cut[1] * H)), int(round(cut[2] * W)), int(round(cut[3] * H))
        al, at, ar, ab = int(round(add[0] * W)), int(round(add[1] * H)), int(round(add[2] * W)), int(round(add[3] * H))
        if l + r > 0.4 * W or t + b > 0.4 * H or W - l - r < 64 or H - t - b < 64 or not (l or t or r or b or al or at or ar or ab):
            return None
        out = np.ascontiguousarray(f[t:H - b, l:W - r])
        if e.get("keep"):
            out = extend_page(out, (l, t, r, b))
        if al or at or ar or ab:
            out = extend_page(out, (al, at, ar, ab))
        return back(np.ascontiguousarray(out))
    return None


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


# --------------------------------------------------------------------------- #
# Tape smudge removal (Page area tool) and white dot fill (Colour tool)
# --------------------------------------------------------------------------- #
# Every number that decides what counts as smudge / dot is here, so a sample page can be tried and tuned without touching code
# (tape_test.py in the source folder runs the tool on a picture and a box and writes before / mask / after).
TAPE_PARAMS = dict(
    soft=2.0,        # blur (px at any size) that averages halftone dots before colours are compared
    dark_L=40.0,     # lightness below which a pixel is ink / linework and is never touched
    dL=6.0,          # darker than the clean colour around the box by this much (Lab L) counts as smudge ... (v0.36.41: back to 6; 0.36.40 had 4)
    db=3.0,          # ... or yellower / browner by this much (Lab b) (v0.36.41: back to 3; 0.36.40 had 2)
    red_max=5.0,     # a smudge is not redder than the clean colour (Lab a), so red hatching / lips are left alone
    open=5,          # a smudge is a broad patch: lines and hatching narrower than this (px) are not smudge
    grow=4,          # the smudge mask is grown by this much (px): the edge of the stain is softer than its core
    feather=2.0,     # soft edge of the repair (px)
    tile=0.012,      # size of one rebuilt tile, as a share of the page's short side
    margin=0.6,      # context around a tile that must match its surroundings, as a share of the tile
    search=0.6,      # how far (share of the page) to look for clean artwork to copy from
    far=30.0,        # a source colour this far (Lab) from the clean colour around the box is a different colour: never copied (v0.36.41: back to 30; 0.36.40 had 40)
    max_off=6.0,     # most the copied colour may be shifted (Lab units) to match its new surroundings (v0.36.41: back to 6; 0.36.40 had 10)
    min_share=0.02,  # less smudge than this share of the box = nothing to remove
    min_box=12,      # smallest box side (px)
    max_page=0.25,   # largest box, as a share of the page (a smudge is a patch, not a page) (v0.36.41: back to 25%; 0.36.40 had 40%)
    one_dE=12.0, one_share=0.7,   # v0.37.54: the rebuild is for even ground: at least this share of what is round the box within this (Lab) of its middle colour
    budget=10.0,     # seconds the rebuild may take; what is left after that is smoothed in instead (the window never hangs)
)


def remove_tape_smudge(out: np.ndarray, box, params: dict = None, info_out: dict = None):
    """Remove a tape smudge (brown / yellow glue stain, often mottled) inside `box` (fractions x0,y0,x1,y1 of the page) and
    rebuild the area from the surrounding artwork or paper. The smudge is found as the part of the box that is darker and / or
    browner than the clean colour just outside it (halftone dots are averaged first); ink and linework are never touched, so a
    line that crosses the smudge stays. The area is then rebuilt tile by tile, edge inwards, by copying the best-matching clean
    texture (halftone dots included, so the dot pattern carries on) from elsewhere on the page, never from the smudge, ink or a
    different colour, with its colour nudged to fit; anything that cannot be matched is smoothed in from its surroundings.
    Returns (image, share of the box that was smudge); (out, 0.0) with info_out['message'] saying why when nothing was done
    (box too small or too large, nothing smudge-coloured found, no clean colour around the box)."""
    P = dict(TAPE_PARAMS, **(params or {}))
    info = info_out if info_out is not None else {}
    info.update({"message": "", "mask": None})
    out0 = out
    out, back = _as_float(out)
    if out is None:
        return out0, 0.0
    H, W = out.shape[:2]
    bx = _box_px(box, H, W)
    if bx is None:
        info["message"] = "That box is not valid. Drag a box round the smudge."
        return out0, 0.0
    x0, y0, x1, y1 = bx
    if x1 - x0 < P["min_box"] or y1 - y0 < P["min_box"] or min(H, W) < 96:
        info["message"] = "Drag a bigger box round the smudge."
        return out0, 0.0
    if (x1 - x0) * (y1 - y0) > P["max_page"] * H * W:
        info["message"] = "That box is very large. Drag it just round the smudge."
        return out0, 0.0
    lab = cv2.cvtColor(np.ascontiguousarray(out, dtype=np.float32), cv2.COLOR_RGB2LAB)
    m = cv2.GaussianBlur(lab, (0, 0), P["soft"])
    ink = cv2.dilate((cv2.GaussianBlur(lab[..., 0], (0, 0), 0.8) < P["dark_L"]).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    pad = int(0.012 * min(H, W)) + 8
    ring = np.zeros((H, W), bool)
    ring[max(y0 - pad, 0):y1 + pad, max(x0 - pad, 0):x1 + pad] = True
    ring[y0:y1, x0:x1] = False
    ok = ring & ~ink & (m[..., 0] > 55)
    if int(ok.sum()) < 50:
        info["message"] = "No clean paper or colour around the box to copy from."
        return out0, 0.0
    ref = np.median(m[ok], axis=0)                                   # the clean colour next to the smudge
    if float((np.linalg.norm(m[ok] - ref, axis=-1) < P["one_dE"]).mean()) < P["one_share"]:
        # v0.37.54: several colours round the box (a brick wall, a figure): copying texture that fits ONE of them made patches of the wrong colour (worse than the
        # smudge in 12 of 23 tries). There the brown is lifted off the drawing instead, as the Stain tool does.
        lifted = fix_spot(out, box)
        info["lifted"] = True
        if not lifted[1]["fixed_area"]:
            info["message"] = "No smudge found in the box that could be told from the drawing round it. Try Clean > Stain and click a spot with the right colour."
            return out0, 0.0
        return back(lifted[0]), float(lifted[1]["fixed_area"])
    dL, db, da = ref[0] - m[..., 0], m[..., 2] - ref[2], m[..., 1] - ref[1]
    score = np.maximum(np.clip((dL - P["dL"]) / 8.0, 0, 1), np.clip((db - P["db"]) / 6.0, 0, 1))
    score = score * ((m[..., 1] > -6) & (m[..., 2] > -2) & (da < P["red_max"]) & (db > 1.0))
    box_m = np.zeros((H, W), bool)
    box_m[y0:y1, x0:x1] = True
    M = ((score > 0.5) & box_m & ~ink).astype(np.uint8)
    k = int(P["open"]) | 1
    M = cv2.morphologyEx(M, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    M = cv2.morphologyEx(M, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    n, lb, st, _ = cv2.connectedComponentsWithStats(M, connectivity=8)
    keep = np.zeros(M.shape, bool)
    for i in range(1, n):
        if st[i, 4] >= 30:
            keep |= (lb == i)
    g = int(P["grow"])
    M = cv2.dilate(keep.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * g + 1, 2 * g + 1))).astype(bool) & box_m & ~ink
    share = float(M.sum()) / max(1, (x1 - x0) * (y1 - y0))
    info["mask"] = M
    if share < P["min_share"]:
        info["message"] = "No smudge-coloured area found in the box (it must be browner or darker than the page around it)."
        return out0, 0.0
    cur, remaining = lab.copy(), M.copy()
    far = np.linalg.norm(m - ref, axis=-1) > P["far"]
    bad = (cv2.dilate(M.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
           | cv2.dilate((ink | far).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool))
    t = max(10, int(P["tile"] * min(H, W)))
    mg = max(4, int(P["margin"] * t))
    win = t + 2 * mg
    r_cap = max(int(P["search"] * max(H, W)), 3 * win)
    r_first = min(4 * win, r_cap)                                    # look close by first: the best match is usually right beside the smudge
    integ = cv2.integral(bad.astype(np.uint8))                       # how much of any window is unusable, in O(1) per position
    ry0, ry1, rx0, rx1 = y0, y1, x0, x1                              # the smudge lies inside the box: only this part is ever searched for gaps
    t_start = time.time()
    timed_out = False
    for _ in range(1500):
        rem = remaining[ry0:ry1, rx0:rx1]
        if not rem.any():
            break
        if time.time() - t_start > P["budget"]:
            timed_out = True                                         # never hold the window for long: the rest is smoothed in below
            break
        dist = cv2.distanceTransform(rem.astype(np.uint8), cv2.DIST_L2, 3)
        d_pos = np.where(rem, dist, 1e9)
        cy, cx = np.unravel_index(int(np.argmin(d_pos)), d_pos.shape)
        cy, cx = cy + ry0, cx + rx0
        # put the tile where it covers the most gap (it still touches the known edge): far fewer tiles than centring on the edge point
        best_n, h2 = -1, t // 2
        for dy in (-h2, 0, h2):
            for dx in (-h2, 0, h2):
                qy, qx = min(max(cy + dy, 0), H - 1), min(max(cx + dx, 0), W - 1)
                cnt = int(remaining[max(qy - h2, 0):qy + h2 + 1, max(qx - h2, 0):qx + h2 + 1].sum())
                if cnt > best_n:
                    best_n, by_, bx_ = cnt, qy, qx
        ok_tile = False
        for ccy, ccx in ((by_, bx_), (cy, cx)):                      # the better-placed tile first; the edge-centred one if it has too little context
            ty0, tx0 = max(ccy - t // 2 - mg, 0), max(ccx - t // 2 - mg, 0)
            ty1, tx1 = min(ty0 + win, H), min(tx0 + win, W)
            ty0, tx0 = max(ty1 - win, 0), max(tx1 - win, 0)
            wh, ww = ty1 - ty0, tx1 - tx0
            kn = (~remaining[ty0:ty1, tx0:tx1]).astype(np.float32)
            if kn.sum() >= 0.15 * kn.size:
                ok_tile = True
                cy, cx = ccy, ccx
                break
        if not ok_tile:
            break                                                    # too little known around this spot to match against
        yy, xx = np.mgrid[ty0:ty1, tx0:tx1]
        tgt = remaining[ty0:ty1, tx0:tx1] & (np.abs(yy - cy) <= t // 2 + 1) & (np.abs(xx - cx) <= t // 2 + 1)
        templ = cur[ty0:ty1, tx0:tx1].copy()
        knsum = max(float(kn.sum()), 1.0)
        mask3 = np.repeat(kn[..., None], 3, 2)
        found = None
        r = r_first
        while True:                                                  # widen the search only when nothing clean is found close by
            sy0, sy1, sx0, sx1 = max(cy - r, 0), min(cy + r, H), max(cx - r, 0), min(cx + r, W)
            src = cur[sy0:sy1, sx0:sx1]
            if src.shape[0] >= wh and src.shape[1] >= ww:
                # coarse: lightness only (a third of the work), then the best few candidates are checked on all three channels
                res = cv2.matchTemplate(np.ascontiguousarray(src[..., 0]), np.ascontiguousarray(templ[..., 0]), cv2.TM_SQDIFF, mask=kn) / knsum
                ny, nx = res.shape
                # share of each candidate window that is smudge / ink / a different colour (summed-area table of `bad`)
                A = integ[sy0 + 0:sy0 + ny, sx0 + 0:sx0 + nx]
                B = integ[sy0 + wh:sy0 + wh + ny, sx0 + 0:sx0 + nx]
                Cc = integ[sy0 + 0:sy0 + ny, sx0 + ww:sx0 + ww + nx]
                D = integ[sy0 + wh:sy0 + wh + ny, sx0 + ww:sx0 + ww + nx]
                res = np.where((D - B - Cc + A) > 0.001 * wh * ww, 1e9, res)
                ly, lx = ty0 - sy0, tx0 - sx0
                if 0 <= ly < ny and 0 <= lx < nx:
                    res[max(ly - 1, 0):ly + 2, max(lx - 1, 0):lx + 2] = 1e9
                kk = min(12, res.size)
                top = np.argpartition(res.ravel(), kk - 1)[:kk]
                best = None
                for ix in top:
                    qy, qx = divmod(int(ix), nx)
                    if res[qy, qx] >= 1e8:
                        continue
                    cand_w = src[qy:qy + wh, qx:qx + ww]
                    sc = float((((cand_w - templ) ** 2) * mask3).sum())
                    if best is None or sc < best[0]:
                        best = (sc, qy, qx)
                if best is not None:
                    found = src[best[1]:best[1] + wh, best[2]:best[2] + ww]
                    break
            if r >= r_cap:
                break
            r = min(int(r * 2.5), r_cap)
        if found is None:
            break                                                    # no clean source anywhere
        sw = found
        off = ((templ - sw) * kn[..., None]).sum((0, 1)) / max(float(kn.sum()), 1.0)
        off[0] *= 0.5
        sw = sw + np.clip(off, -P["max_off"], P["max_off"])
        cur[ty0:ty1, tx0:tx1][tgt] = sw[tgt]
        remaining[ty0:ty1, tx0:tx1][tgt] = False
    info["timed_out"] = timed_out
    left = int(remaining.sum())
    if left:                                                         # whatever could not be matched: smooth it in from the surroundings
        u8 = np.clip(cv2.cvtColor(cur, cv2.COLOR_LAB2RGB) * 255, 0, 255).astype(np.uint8)
        ip = cv2.inpaint(u8, remaining.astype(np.uint8) * 255, 3, cv2.INPAINT_TELEA)
        cur[remaining] = cv2.cvtColor(ip.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)[remaining]
    alpha = np.clip(cv2.GaussianBlur(M.astype(np.float32), (0, 0), P["feather"]) * 1.3, 0, 1) * (~ink)
    new = lab * (1 - alpha[..., None]) + cur * alpha[..., None]
    info["smoothed_px"] = left
    return back(np.clip(cv2.cvtColor(new.astype(np.float32), cv2.COLOR_LAB2RGB), 0, 1)), share


WHITE_DOT_INK_C = 30.0    # (fill_white_dots) a dark ring pixel is black ink only under this chroma; a deep red around a white dot is print, the dot is filled
WHITE_DOT_PARAMS = dict(
    max_diam=0.0065,   # biggest dot, as a share of the page's short side (at least 3 px): bigger white shapes are highlights / lettering (v0.36.41: back to 0.65%; 0.36.40 had 0.9%)
    min_diam=1,        # px
    white_L=84.0,      # a pixel this light and ...
    white_C=20.0,      # ... this colourless (Lab chroma) is 'white paper'
    ring_cover=0.80,   # at least this share of the ring around a dot must be coloured print (not white): the dot is inside colour (v0.36.41: back to 80%; 0.36.40 had 70%)
    ring_chroma=14.0,  # ... and that print must really be coloured (mean Lab chroma), so grey / black areas and lettering are skipped
    ink_max=0.12,      # at most this share of the ring may be black ink: a dot beside linework or inside a letter is left alone (v0.36.41: back to 12%; 0.36.40 had 18%)
    crowd=0.05,        # more white than this share of the neighbourhood (a 7-dot-wide window) = halftone / texture / paper, not a stray dot: left alone (v0.36.41: back to 5%; 0.36.40 had 7%)
    margin=0.03,       # on a whole page, the outer 3 % (paper margin, scan edge) is never touched
    gap_fill=True,     # v0.36.98: a white gap between black ink and colour (the colour plate printed off the line) takes the colour it touches
    touch_colour=0.25, # ... when at least this share of its one-pixel border is coloured print (an eye white or a letter's counter touches only ink: kept)
    gap_closed=0.85,   # ... and at least this share of that border is ink or colour (a gap opening into white paper or a balloon is kept)
    gap_len=15.0,      # ... a sliver along a line may be this many times the biggest dot long ...
    gap_width=0.5,     # ... when it is no wider than this share of the biggest dot (measured inside it: a long curved gap too) ...
    gap_area=12.0,     # ... and covers at most this many biggest-dot squares
    gap_ink=0.10,      # a gap touches black ink for at least this share of its border: a white streak inside colour with no line (a highlight) is kept
)


def fill_white_dots(out: np.ndarray, box=None, params: dict = None, info_out: dict = None):
    """Fill small isolated white dots (paper showing through the ink) with the colour printed around them. Inside `box`
    (fractions x0,y0,x1,y1; the whole page when None). A dot is a tiny, compact, white (light and colourless) pixel group
    that is completely surrounded by coloured print. Guardrails, each reported in info_out['skipped']: a white shape
    bigger than max_diam (a highlight, a balloon, lettering) is kept; a ring that is not mostly coloured (paper margin,
    white lettering on colour, the white between halftone dots) is kept; black ink in the ring (a letter's counter, a
    gap in linework) is kept; where white dots are crowded (halftone / texture) nothing is filled; the page margin is
    never touched. The fill is the median colour of the print around the dot, blended in softly (one pixel).
    Returns (image, number of dots filled)."""
    P = dict(WHITE_DOT_PARAMS, **(params or {}))
    info = info_out if info_out is not None else {}
    info.update({"filled": 0, "found": 0, "gaps": 0, "skipped": {"too big": 0, "not in colour": 0, "beside ink": 0, "crowded": 0, "margin": 0, "thin": 0}})
    out0 = out
    out, back = _as_float(out)
    if out is None or min(out.shape[:2]) < 64:
        return out0, 0
    H, W = out.shape[:2]
    x0, y0, x1, y1 = 0, 0, W, H
    if box is not None:
        bx = _box_px(box, H, W)
        if bx is None:
            return out0, 0
        x0, y0, x1, y1 = bx
        if x1 - x0 < 8 or y1 - y0 < 8:
            return out0, 0
    f = np.ascontiguousarray(out, dtype=np.float32)
    lab = cv2.cvtColor(f, cv2.COLOR_RGB2LAB)
    L, C = lab[..., 0], np.hypot(lab[..., 1], lab[..., 2])
    white = (L >= P["white_L"]) & (C <= P["white_C"])
    d_max = max(3.0, P["max_diam"] * min(H, W))
    n, lb, st, cent = cv2.connectedComponentsWithStats(white.astype(np.uint8), connectivity=8)
    area_max = math.pi * (d_max / 2.0) ** 2 * 1.6
    cand = []
    big = 0
    sliver = set()                                                 # v0.36.98: long thin white along a line (judged as a possible gap only)
    dist = None
    for i in range(1, n):
        x, y, w, h, a = (int(v) for v in st[i])
        if not (x0 <= x and y0 <= y and x + w <= x1 and y + h <= y1):
            continue
        thin = max(w, h) > 2.2 * min(w, h) + 1                      # a thin white line, not a dot (v0.36.98: kept unless it is a gap between ink and colour)
        if a > area_max or max(w, h) > 1.8 * d_max:
            ok = False
            if P["gap_fill"] and a <= P["gap_area"] * d_max * d_max and max(w, h) <= P["gap_len"] * d_max:
                if dist is None:
                    dist = cv2.distanceTransform(white.astype(np.uint8), cv2.DIST_L2, 3)
                r_in = float(dist[y:y + h, x:x + w][lb[y:y + h, x:x + w] == i].max())
                ok = 2.0 * r_in <= max(2.0, P["gap_width"] * d_max)
            if not ok:
                if a > 0.2 * area_max:
                    big += 1
                continue
            sliver.add(i)
        elif thin and not P["gap_fill"]:
            continue
        elif thin:
            sliver.add(i)
        cand.append(i)
    info["found"] = len(cand)
    info["skipped"]["too big"] = big
    if not cand:
        return out0, 0
    # crowding: white dots everywhere (halftone gaps, paper texture) are not stray dots
    win = max(15, int(round(7 * d_max)))
    dens = cv2.blur(white.astype(np.float32), (win, win))              # how much of the neighbourhood is white at all
    _small = white & (st[:, 4][lb] <= area_max) if P["gap_fill"] else None
    dens_s = cv2.blur(_small.astype(np.float32), (win, win)) if _small is not None else dens   # v0.36.98: for a gap, only small white counts (open paper past the line does not)
    rr = max(2, int(round(0.6 * d_max)))
    k_ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rr + 1, 2 * rr + 1))
    if len(cand) > 400:                                                # halftone / texture: thousands of white gaps. Settle the crowded ones in one go
        ci = np.asarray(cand)
        cyy = np.clip(cent[ci, 1].round().astype(int), 0, H - 1)
        cxx = np.clip(cent[ci, 0].round().astype(int), 0, W - 1)
        crowded = (dens[cyy, cxx] - st[ci, 4] / float(win * win)) > P["crowd"]
        if P["gap_fill"]:                                              # v0.36.98: open paper past a line is not texture: a gap is crowded only by small white
            crowded &= (dens_s[cyy, cxx] - st[ci, 4] / float(win * win)) > P["crowd"]
        info["skipped"]["crowded"] += int(crowded.sum())
        cand = [int(c) for c in ci[~crowded]]
    res = f.copy()
    filled = 0
    edge = int(P["margin"] * min(H, W)) if box is None else 0
    for i in cand:
        x, y, w, h = (int(v) for v in st[i][:4])
        if edge and (x < edge or y < edge or x + w > W - edge or y + h > H - edge):
            info["skipped"]["margin"] += 1
            continue
        ya, yb, xa, xb = max(y - rr - 1, 0), min(y + h + rr + 1, H), max(x - rr - 1, 0), min(x + w + rr + 1, W)
        comp = (lb[ya:yb, xa:xb] == i).astype(np.uint8)
        ringm = (cv2.dilate(comp, k_ring) > 0) & (comp == 0)
        if not ringm.any():
            continue
        lw, lcc, lwh = L[ya:yb, xa:xb][ringm], C[ya:yb, xa:xb][ringm], white[ya:yb, xa:xb][ringm]
        ink = (lw < 35.0) & (lcc < WHITE_DOT_INK_C)                    # v0.36.82: black ink is dark AND nearly colourless: a deep red (Ink density on a Golden Age page) is print
        coloured = ~lwh & ~ink
        thin = i in sliver
        gap_col = None
        if float(ink.mean()) > P["ink_max"] or thin:
            # v0.36.98 ('what if the white is between a black line and a color? I think it should take on the color rather than ignore it'):
            # judged on the pixels the white touches. Touching coloured print (and closed in by ink and colour): it takes that colour.
            touch = (cv2.dilate(comp, np.ones((3, 3), np.uint8)) > 0) & (comp == 0)
            tl, tcc, tw = L[ya:yb, xa:xb][touch], C[ya:yb, xa:xb][touch], white[ya:yb, xa:xb][touch]
            tink = (tl < 35.0) & (tcc < WHITE_DOT_INK_C)
            tcol = ~tw & ~tink & (tcc >= P["ring_chroma"])
            if (P["gap_fill"] and tcol.size and float(tcol.mean()) >= P["touch_colour"] and float((tink | tcol).mean()) >= P["gap_closed"]
                    and float(tink.mean()) >= P["gap_ink"]):
                gap_col = np.median(lab[ya:yb, xa:xb][touch][tcol], axis=0)
            else:
                info["skipped"]["thin" if (thin and float(ink.mean()) <= P["ink_max"]) else "beside ink"] += 1
                continue
        elif float((~lwh).mean()) < P["ring_cover"] or not coloured.any() or float(lcc[coloured].mean()) < P["ring_chroma"]:
            info["skipped"]["not in colour"] += 1
            continue
        if float((dens if gap_col is None else dens_s)[y:y + h, x:x + w].mean()) - float(comp.sum()) / float(win * win) > P["crowd"]:
            info["skipped"]["crowded"] += 1
            continue
        _rl = lab[ya:yb, xa:xb][ringm]
        med = np.median(_rl[coloured], axis=0) if gap_col is None else gap_col   # the print round the dot (0.36.82: a deep red under L 35 counts; black ink does not)
        if gap_col is not None:
            info["gaps"] += 1
        rgb = cv2.cvtColor(med.reshape(1, 1, 3).astype(np.float32), cv2.COLOR_LAB2RGB).reshape(3)
        grown = cv2.dilate(comp, np.ones((3, 3), np.uint8)).astype(np.float32)           # one pixel more: the dot's soft fringe
        if gap_col is not None:                                                          # v0.36.98: a gap's fringe never tints the black line beside it
            grown *= ~((L[ya:yb, xa:xb] < 35.0) & (C[ya:yb, xa:xb] < WHITE_DOT_INK_C))
        a_ = cv2.GaussianBlur(grown, (0, 0), 0.6)[..., None]
        a_ = np.clip(a_ * 1.15, 0, 1) * (grown[..., None] > 0)
        res[ya:yb, xa:xb] = res[ya:yb, xa:xb] * (1 - a_) + rgb[None, None, :] * a_
        filled += 1
    info["filled"] = filled
    return (back(np.clip(res, 0, 1)) if filled else out0), filled


# --------------------------------------------------------------------------- #
# Newsstand colour: pull printed colour toward the Golden / Silver Age comic ink palette (once the paper is white)
# --------------------------------------------------------------------------- #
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
GOLDEN_PALETTE = COMIC_PALETTE      # earlier name


_PAL_LAB = np.array(list(COMIC_PALETTE.values()), np.float32)
PAL_INKONLY = (0.0005, 0.003)  # v0.36.40: share of the page that is printed colour (chroma 18+, away from the ink) below which a page is ink-only (the pull is off) and above which it is full
PAL_INKCOLOUR = (0.008, 0.020) # ... or share of the page whose DARK ink itself is coloured (a blue or red ink, chroma 25+, not the tan of aged paper): the same two limits
PAL_NEAR, PAL_NEAR_FADE = 52.0, 20.0     # palette colours within this distance (Lab) pull fully; the pull fades out over the next PAL_NEAR_FADE
PAL_INK_KEEP = 0.5       # share of the paper's own tint that printed ink keeps (ink layers mask the paper: they are not as tinted as bare paper)
PAL_LIGHTER = (1.08, 1.15)   # v0.36.78: a pixel this much lighter than its paper (linear light) starts to lose PAL_INK_KEEP, and has none of it from the second value on
PAL_WHITE = 0.985       # the neutral paper white the palette was whitened to (about #FBFBFB, OWL "10")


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


def match_palette(rgb: np.ndarray, strength: float = 1.0, ref: np.ndarray = None, art_band: bool = True):
    """'Newsstand colour': printed colour that is plausibly one of the Golden Age ink colours (COMIC_PALETTE) is moved
    toward it, so a cleaned page reads like the copy that stood on the newsstand, not like a scan of an aged one.
    Which palette colour a patch should be is judged from the ORIGINAL scan with its own paper made white (`ref`; falls
    back to the cleaned page), because cleaning can turn pale yellows pink or grey. The move is made on the dots'
    AVERAGE colour (halftone stays halftone: no dot is moved or blurred) as a small shift of colour and lightness that
    each coloured pixel carries in proportion to how coloured it is, so paper gaps and black ink / linework are not
    touched. A colour that is not near any palette ink is left alone. Colour only: nothing is drawn, no edge moves.
    strength 0 = off, 1 = full pull. Returns (image, share of the page changed noticeably)."""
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
    grad = np.hypot(cv2.Sobel(Ls, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(Ls, cv2.CV_32F, 0, 1, ksize=3)) / 8.0
    paperlike = blur(((L > 92.0) & (C < 7.0)).astype(np.float32), 1.5 * sg)              # blank paper (and pale cream) is never recoloured
    reliable = np.clip(1.0 - grad / 5.0, 0, 1) * np.clip(1.0 - 2.0 * paperlike, 0, 1) * np.clip((np.maximum(eC, np.hypot(ma, mb)) - 5.0) / 6.0, 0, 1) * np.clip((ws - 0.3) / 0.3, 0, 1)
    tL, ta, tb, d2min = _palette_lookup(eL, ea, eb)
    near = np.clip((PAL_NEAR + PAL_NEAR_FADE - np.sqrt(d2min)) / PAL_NEAR_FADE, 0, 1)        # only colours that are plausibly one of the palette inks
    near = blur(near * reliable, 2 * sg) / np.maximum(blur(reliable, 2 * sg), 1e-3)      # the same judgement across a whole area (no patches)
    pull = min(float(strength), 1.0) * near * reliable
    dA, dB = np.clip(ta - ma, -30, 30) * pull, np.clip(tb - mb, -30, 30) * pull      # average-level move, in colour ...
    dL = np.clip(tL - mL, -10.0, 10.0) * pull                                           # ... and lightness
    sgp = 1.2 * sg
    rel = blur(reliable, sgp)
    ext = lambda x: blur(x * reliable, sgp) / np.maximum(rel, 1e-3)                  # carry the move out to edge pixels
    fa, fb, fl = ext(dA / np.maximum(pull, 1e-3)), ext(dB / np.maximum(pull, 1e-3)), ext(dL / np.maximum(pull, 1e-3))
    amount = np.clip(ext(pull) / 1.0, 0, 1) * np.clip(rel / 0.15, 0, 1)
    pc = np.hypot(va, vb)
    carry = np.clip(pc / np.maximum(np.hypot(ma, mb), 3.0), 0, 4.0)                  # a dot carries the move of its whole neighbourhood
    gate = np.clip((pc - 3.0) / 6.0, 0, 1) * np.clip((L - 30.0) / 12.0, 0, 1)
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


BLACK_ANCHOR_TARGET = 0.04       # black ink reads about this dark on a new copy
BLACK_ANCHOR_MAX = 0.26          # never shift the black point further than this (a smudgy scan must not be crushed)
BLACK_ANCHOR_FAINT = 0.60        # black ink that reads lighter than this is not believed to be black ink
BLACK_ALREADY_DEEP = 0.04         # a page whose own darkest 0.1% is already this dark (luma) has no lifted black to put right: it does not borrow the batch's black (v0.36.34)
BLACK_COLOURED_SKIP = "the dark outlines on this page are coloured print, not black ink: no black point taken"
BLACK_ANCHOR_CHROMA_MAX = 24.0    # Lab chroma above which the 'black' read from balloon outlines / lettering is not believed (the sample pages read 4-14;
                                 # the blue around the white title letters of a blue cover read 55 and was taken for balloon outlines, v0.36.30)


def _balloon_rings(rgb: np.ndarray, Y: np.ndarray):
    """Pixels of the black outlines of word balloons and caption boxes: the dark band just outside each compact,
    light (paper-white) blob. Returns a bool mask (empty when there are no balloons)."""
    H, W = Y.shape
    light = (Y > 0.88).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(light, connectivity=4)
    bal = np.zeros((H, W), np.uint8)
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if 0.0015 * H * W <= a < 0.06 * H * W and w < 0.6 * W and h < 0.4 * H and a > 0.40 * w * h:
            bal[lab == i] = 1
    if not bal.any():
        return np.zeros((H, W), bool)
    s = max(1, int(round(max(H, W) / 900.0)))
    ring = cv2.dilate(bal, np.ones((6 * s + 1,) * 2, np.uint8)) - cv2.dilate(bal, np.ones((2 * s + 1,) * 2, np.uint8))
    return ring > 0


def black_ink_core(rgb: np.ndarray, relax: float = 1.0):
    """The page's own black: lettering and the black outlines of word balloons are always black ink, so the darkest
    part of them (the darkest 15% of their pixels, per colour channel) is what black reads as on THIS scan. Lettering
    that is too small or soft to reach its true black (thin strokes in a low-resolution copy) is not used; the
    thicker balloon outlines still are. Measure it BEFORE the lettering step, which darkens faint letters and would
    hide how much the scan lifted its blacks. Returns {"core": [r, g, b], "from": [...]} or None."""
    if rgb.ndim != 3:
        return None
    f = np.ascontiguousarray(rgb, np.float32)
    Y = f @ LUMA
    pool, src = [], []
    try:
        region, wt, Yl, sc = find_lettering(f)
        m = measure_lettering(region, wt, Yl, sc)
        ink = wt > 0.5
        if m is not None and m["contrast"] >= 0.5 and m["steep"] >= 0.30 and m["core"] <= 0.30 and int(ink.sum()) >= 400:
            pool.append(f[ink])
            src.append("lettering")
    except Exception:
        pass
    ring = _balloon_rings(f, Y)
    if int(ring.sum()) >= 1500:
        pool.append(f[ring])
        src.append("balloon outlines")
    if not pool:
        return None
    px = np.concatenate(pool, 0)
    lum = px @ LUMA
    dark = px[lum <= np.percentile(lum, 15)]
    core = np.median(dark, axis=0)
    if float(core @ LUMA) > _relaxed(BLACK_ANCHOR_FAINT_STRICT, BLACK_ANCHOR_FAINT, relax):
        return None
    l0 = cv2.cvtColor(np.asarray(core, np.float32).reshape(1, 1, 3), cv2.COLOR_RGB2LAB)[0, 0]
    if float(np.hypot(l0[1], l0[2])) > BLACK_ANCHOR_CHROMA_MAX:
        return {"core": [float(v) for v in core], "from": src, "coloured": True}   # black ink is lifted evenly by a scan; a 'black' this coloured is printed colour: not a black point
    return {"core": [float(v) for v in core], "from": src}


def apply_black_anchor(rgb: np.ndarray, info, strength: float = 1.0, relax: float = 1.0):
    """Move the page's black point (per colour channel, so a tint in the ink goes too) to the measured black: every
    printed colour deepens by the amount the scan lifted it, the same way on every page whatever the scan's exposure.
    Paper white stays white; shapes, lettering and hues are not moved, only tones. Returns (image, info dict)."""
    if strength <= 0 or rgb.ndim != 3 or not info:
        return rgb, None
    core = np.array(info["core"], np.float32)
    bp = np.clip(core - BLACK_ANCHOR_TARGET, 0.0, _relaxed(BLACK_ANCHOR_MAX_STRICT, BLACK_ANCHOR_MAX, relax)) * min(float(strength), 1.0)
    if float(bp.max()) < 0.02:
        return rgb, {"bp": [0, 0, 0], "from": info["from"], "black": [round(float(v), 4) for v in core]}
    f = np.ascontiguousarray(rgb, np.float32)
    out = np.clip((f - bp) / (1.0 - bp), 0.0, 1.0).astype(rgb.dtype)
    core_after = np.clip((core - bp) / (1.0 - bp), 0.0, 1.0)              # what the page's black reads as after the move (its remaining tint)
    return out, {"bp": [round(float(v), 3) for v in bp], "from": info["from"], "black": [round(float(v), 4) for v in core_after]}


def lettering_black_anchor(rgb: np.ndarray, strength: float = 1.0):
    """Measure the page's black (lettering + balloon outlines) and set the black point to it in one go."""
    if strength <= 0 or rgb.ndim != 3:
        return rgb, None
    info = black_ink_core(rgb)
    if info is None or info.get("coloured"):
        return rgb, {"skipped": "no lettering or balloon outline dark enough to read the page's black from" if info is None else BLACK_COLOURED_SKIP}
    return apply_black_anchor(rgb, info, strength)


DEEP_BLACK_TINT_MIN = 12.0       # the page's own black counts as 'tinted' from this chroma
DEEP_NEUTRAL_FULL, DEEP_NEUTRAL_NONE = 14.0, 26.0   # a page whose own black is neutral: chroma where a dark pixel still counts as black / stops counting
DEEP_BLACK_TINT_FULL, DEEP_BLACK_TINT_NONE = 6.0, 18.0   # distance from the page's black tint: full effect below, none above


PAPER_TINT_KEPT = 0.02      # v0.36.75: a paper correction whose channel gains differ by no more than this (2 %) only brightened the paper: it put no tint into the darks


def paper_tint_kept(before, after) -> bool:
    """v0.36.75 (The Shadow and Doc Savage 2 p.11: a neutral grey-white paper #F3F4F3 brightened to #F9FAFA): True when the paper correction changed the paper's brightness but not its
    tint (each channel was multiplied by about the same amount). Such a correction cannot have turned dark ink navy or brown, so a dark colour of real chroma is the art's own (the
    muted purples and browns of that page lost all their colour to Deep black ink). `before` / `after`: the paper colours as '#RRGGBB'."""
    try:
        bb = np.array([int(str(before)[i:i + 2], 16) for i in (1, 3, 5)], np.float32)
        aa = np.array([int(str(after)[i:i + 2], 16) for i in (1, 3, 5)], np.float32)
    except (ValueError, TypeError):
        return False
    if float(bb.min()) < 60:
        return False
    g = aa / bb
    return float(g.max() / max(float(g.min()), 1e-3)) - 1.0 <= PAPER_TINT_KEPT


NEUTRAL_PRINT_ENRICH = 0.15    # v0.36.76: a page printed on clean, neutral white paper (neutral_print_page) keeps this share of the colour enrichment ...
NEUTRAL_PRINT_BLACK = 0.50     # ... and of the black point taken from its lettering
NEUTRAL_PRINT_PAPER_Y = 0.85   # (its paper read at least this light before cleaning: it was only a little dim)


def neutral_print_page(rep: dict) -> bool:
    """v0.36.76 (The Shadow and Doc Savage 1 and 2: 'the colours come out stronger and darker than the scan'): the paper was near-white and neutral before cleaning
    and the paper step only brightened it a little (paper_tint_kept). Such a page is not faded newsprint: its colours are as printed (muted by design, a 1989
    prestige-format book), so lifting them as faded colour made them half again as strong (x1.5), and the black point from its lettering made it 11-14 L darker.
    A page whose paper colour did not change at all is left to the rules that already cover clean pages (vivid_clean_scale)."""
    pb, pa = rep.get("paper_before"), rep.get("paper_after")
    if not pb or not pa or pb == pa or not paper_tint_kept(pb, pa):
        return False
    try:
        y = float(np.array([int(pb[i:i + 2], 16) for i in (1, 3, 5)], np.float32) @ LUMA) / 255.0
    except (ValueError, TypeError):
        return False
    return y >= NEUTRAL_PRINT_PAPER_Y


DEEP_DETAIL_KEEP = 0.90     # (v0.36.39) share of the contrast above a black area's floor that deepening leaves (0 = flat black as before, 1 = none squashed)
DEEP_CLEAN_FULL, DEEP_CLEAN_NONE = 4.0, 9.0   # (v0.36.60) paper already clean (the paper step changed nothing): only a really neutral dark counts as black ink; a dark navy of chroma 10 or more is the art's colour
DEEP_PRINT_FULL, DEEP_PRINT_NONE = 2.0, 4.5   # (v0.36.76) a page printed on clean neutral paper (neutral_print_page): its black ink reads neutral, so only a dark of chroma under ~4 is black ink; a muted brown (6) is the art's
DEEP_COLOURED_FULL, DEEP_COLOURED_NONE = 7.0, 14.0   # a page whose dark outlines are coloured print: chroma where a dark pixel still counts as black / stops counting (v0.36.30)


def deepen_black(rgb: np.ndarray, strength: float = 1.0, black=None, paper_found: bool = True, coloured_print: bool = False, paper_clean: bool = False, neutral_print: bool = False):
    """Black ink as it looked on the newsstand: a deep, neutral black. After the paper's tint is divided out, black ink is
    often a dark navy or brown (the correction multiplies noise and a slight tint in the darkest tones), and aged ink is
    greyer than fresh ink. Dark, nearly neutral pixels lose their tint; those inside LARGE black areas (a musical note, a
    shadow, a head of black hair) are also made deeper. Thin lines and lettering keep their lightness (only the tint goes),
    so no stroke gets heavier and no word changes; dark colours that really are coloured (dark blue hair, a navy suit)
    and everything lighter are left alone (`paper_found` False - no paper was measured, so no correction tinted the darks - also leaves any dark colour with real chroma alone). strength 0 = off, 1 = full. `black` is the page's own black ink (RGB, read from
    its lettering / balloon outlines): when it carries a visible tint (a copy whose dark tones the paper correction turned
    navy), only dark areas within a margin of THAT tint are taken for black ink; darker areas that are clearly more
    coloured (a navy jacket) keep their hue. Returns (image, share of the page changed)."""
    if strength <= 0 or rgb.ndim != 3:
        return rgb, 0.0
    H, W = rgb.shape[:2]
    if H < 96 or W < 96:
        return rgb, 0.0
    f = np.ascontiguousarray(rgb, np.float32)
    lab = cv2.cvtColor(f, cv2.COLOR_RGB2LAB)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    C = np.hypot(a, b)
    s = min(float(strength), 1.0)
    sc = max(H, W) / 1800.0
    r = max(2.0, 3.0 * sc)
    dark = np.clip((48.0 - L) / 16.0, 0, 1)                               # dark pixel: full below L 32, none above 48
    neutral = np.clip((48.0 - C) / 14.0, 0, 1)                            # nearly neutral: full below chroma 34, none above 48 (aged black ink drifts to navy)
    inkish = (L < 46).astype(np.float32)
    big = cv2.GaussianBlur(inkish, (0, 0), r)                              # share of dark pixels around (strokes thinner than ~2r stay low)
    big = np.clip((big - 0.45) / 0.30, 0, 1)
    # grain inside a black area (paper texture, halftone dots) must not leave pixels light: also judge by the local average
    lm = cv2.GaussianBlur(np.where(inkish > 0, L, 60.0).astype(np.float32), (0, 0), r)
    avg_dark = np.clip((46.0 - lm) / 12.0, 0, 1)
    big = big * avg_dark
    l0 = cv2.cvtColor(np.array(black, np.float32).reshape(1, 1, 3), cv2.COLOR_RGB2LAB)[0, 0] if black is not None else None
    if l0 is not None and float(np.hypot(l0[1], l0[2])) >= DEEP_BLACK_TINT_MIN:
        ex = np.hypot(a - l0[1], b - l0[2])                                # how far this pixel's colour is from the page's own black
        neutral = np.clip((DEEP_BLACK_TINT_NONE - ex) / (DEEP_BLACK_TINT_NONE - DEEP_BLACK_TINT_FULL), 0, 1)
    elif coloured_print or (not paper_found and black is None):            # v0.36.33: no paper was measured AND no black ink could be read from lettering or balloon outlines (a full-bleed cover): nothing on the page is known to be black ink, so a dark brown horse is not crushed to black. v0.36.30: the page's dark outlines are coloured print (a blue cover), so no dark colour on it is known to be black ink: only a dark that is really neutral counts. A brown fur or hat (chroma ~19) is print.
        neutral = np.clip((DEEP_COLOURED_NONE - C) / (DEEP_COLOURED_NONE - DEEP_COLOURED_FULL), 0, 1)
    elif neutral_print:                                                    # v0.36.76: printed on clean neutral paper (The Shadow and Doc Savage): a muted brown jacket or a warm face in shadow is not black ink
        neutral = np.clip((DEEP_PRINT_NONE - C) / (DEEP_PRINT_NONE - DEEP_PRINT_FULL), 0, 1)
    elif paper_clean:                                                      # v0.36.60: the paper was measured and was already clean: no correction tinted the darks, so a dark colour with any real chroma is the art's own (a navy night sky, a burgundy hand)
        neutral = np.clip((DEEP_CLEAN_NONE - C) / (DEEP_CLEAN_NONE - DEEP_CLEAN_FULL), 0, 1)
    elif not paper_found:                                                  # no paper was measured, so no paper correction tinted the darks: a dark BLUE of real chroma (a frame, a night sky) or a dark BROWN (fur, a hat) is print, not black ink
        neutral = np.clip((DEEP_NEUTRAL_NONE - C) / (DEEP_NEUTRAL_NONE - DEEP_NEUTRAL_FULL), 0, 1)
    wt = s * dark * neutral                                                # tint removal: any dark neutral pixel
    wl = wt * big                                                          # deepening: only inside big black areas
    target = 6.0                                                           # deep black: L about 6, and what is darker already stays
    # v0.36.39: 'the bodies of the planes have lost some of their detail'. The black LEVEL of an area is deepened (its local floor goes to about L 6) but the detail
    # standing above that floor (a dot-screened engine cowling, shading, panel lines) keeps most of its contrast instead of being squashed flat.
    sc2 = max(H, W) / 1800.0
    kk = max(3, int(round(40 * sc2)) | 1)
    floor = cv2.erode(cv2.GaussianBlur(L, (0, 0), max(1.0, 1.2 * sc2)), np.ones((kk, kk), np.uint8))
    floor = cv2.GaussianBlur(floor, (0, 0), max(2.0, 14 * sc2))
    base = np.minimum(floor, target + 0.15 * (floor - target))
    cab = np.maximum(L - floor, 0.0)
    keep = NEUTRAL_GRAIN_KEEP + (DEEP_DETAIL_KEEP - NEUTRAL_GRAIN_KEEP) * np.clip(cab / NEUTRAL_GRAIN_C, 0, 1)      # v0.36.43: grain in a black area (a bump of a few L) is pulled down, real detail stays
    deep = np.minimum(L, base + keep * cab)
    Ln = L * (1.0 - wl) + deep * wl
    an, bn = a * (1.0 - wt), b * (1.0 - wt)
    out = cv2.cvtColor(np.stack([Ln, an, bn], -1).astype(np.float32), cv2.COLOR_LAB2RGB)
    out = np.clip(out, 0, 1).astype(rgb.dtype)
    changed = float((_cmax(np.abs(out.astype(np.float32) - f)) > 0.02).mean())
    return out, changed


# --------------------------------------------------------------------------- #
# v0.36.44: three guarded repair passes (all OFF by default; a page they find nothing on is returned exactly as it was)
#   1. corner crease (fix_corner_crease): a fold line cutting off a page corner through blank paper
#   2. stain spot (fix_stain_spots): a small grey-brown blotch inside a flesh area
#   3. cool fringe (soften_cool_fringe): the blue cast left on thin-line fringes, halftone greys and paper
# --------------------------------------------------------------------------- #
CREASE_WORK = 1600            # px: the longer side of the picture the crease is looked for on (a fold is only a few pixels wide: a smaller picture would wash it out)
CREASE_ZONE = 0.18            # the chord's ends lie within this share of the page's width / height of the corner
CREASE_LEG_MIN = 0.03         # ... and not closer than this (a crease shorter than 3% is not a fold)
CREASE_ANGLE = (20.0, 70.0)   # the chord's angle to the page edge (degrees): a line within 8 degrees of 0 / 90 is a frame or a scanner edge, never a corner fold
CREASE_HALF = 7               # px (work size) sampled each side of the chord
CREASE_MIN = {"ridge": 1.8, "pair": 2.6, "flap": 3.2}    # the least Lab L contrast a narrow ridge, a shadow + highlight pair, or a folded-flap step must show along the chord
CREASE_CONSIST = 0.80         # ... along at least this share of its length, always with the same sign
CREASE_INK_MAX = 0.08         # at most this share of the chord may touch ink (the ends are never repaired where there is ink)
CREASE_ART_MAX = 0.15         # at most this share of the chord may lie inside the box of the art
CREASE_INK_DL, CREASE_INK_DC = 22.0, 14.0   # ink: darker than the paper by this (Lab L) or this far from the paper's own colour (Lab a, b)


def _crease_ends(w: int, h: int, corner: str, a: float, b: float):
    """End points of the chord that cuts the corner off: a along the horizontal edge, b along the vertical one (pixels)."""
    if corner == "br":
        return (w - 1 - a, h - 1.0), (w - 1.0, h - 1 - b)
    if corner == "bl":
        return (a, h - 1.0), (0.0, h - 1 - b)
    if corner == "tr":
        return (w - 1 - a, 0.0), (w - 1.0, b)
    return (a, 0.0), (0.0, b)


def _chord_maps(p1, p2, half: int):
    d = np.array(p2, np.float32) - np.array(p1, np.float32)
    n = float(np.hypot(d[0], d[1]))
    nt = max(8, int(n / 1.5))
    t = np.linspace(0.0, 1.0, nt, dtype=np.float32)
    cx, cy = p1[0] + t * d[0], p1[1] + t * d[1]
    nx, ny = -d[1] / n, d[0] / n
    offs = np.arange(-half, half + 1, dtype=np.float32)
    X = (cx[None, :] + offs[:, None] * nx).astype(np.float32)
    Y = (cy[None, :] + offs[:, None] * ny).astype(np.float32)
    return X, Y, offs, cx, cy, n


def _crease_score(Ls, dcm, ink_l, X, Y, offs, cx, cy, box):
    """Score one candidate chord: (score, kind, ridge size, consistency, ink share, art share) or None when it fails a guard."""
    P = cv2.remap(Ls, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    Dc = cv2.remap(dcm, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    near = np.abs(offs) <= 3
    ink = (P[near].min(0) < ink_l) | (Dc[near].max(0) > CREASE_INK_DC)
    if float(ink.mean()) > CREASE_INK_MAX:
        return None                                              # the line crosses ink (a frame, lettering, linework): not a crease in blank paper
    x0, y0, x1, y1 = box
    inside = (cx >= x0) & (cx <= x1) & (cy >= y0) & (cy <= y1)
    if float(inside.mean()) > CREASE_ART_MAX:
        return None                                              # most of it lies in the art, not in the outer margin
    side_l = P[(offs >= -7) & (offs <= -4)].mean(0)
    side_r = P[(offs >= 4) & (offs <= 7)].mean(0)
    c = P[np.abs(offs) <= 1].mean(0)
    sig = {"ridge": c - 0.5 * (side_l + side_r),
           "pair": P[(offs >= 1) & (offs <= 3)].mean(0) - P[(offs >= -3) & (offs <= -1)].mean(0),
           "flap": side_r - side_l}
    ok = ~ink
    if int(ok.sum()) < 8:
        return None
    best = None
    for kind, v in sig.items():
        vv = v[ok]
        m = float(np.median(vv))
        if abs(m) < CREASE_MIN[kind]:
            continue
        cons = float(np.mean((np.sign(vv) == np.sign(m)) & (np.abs(vv) >= 0.45 * CREASE_MIN[kind])))
        if cons < CREASE_CONSIST:
            continue
        sc = abs(m) * cons
        if best is None or sc > best[0]:
            best = (sc, kind, round(abs(m), 2), round(cons, 3), round(float(ink.mean()), 3), round(float(inside.mean()), 3))
    return best


def detect_corner_creases(img: np.ndarray):
    """v0.36.44 (s01-style defect): a fold or dog-ear that cuts a corner of the page. Found only when ALL of these hold: the line is a CHORD between two perpendicular page edges, both ends
    within CREASE_ZONE of the corner, its angle to the edge between 20 and 70 degrees (a line within 8 degrees of an edge is a frame or a scanner edge: never looked at); the paper across it
    shows a narrow ridge, a shadow + highlight pair or a step (a folded flap), consistently along its length (never black ink, never a saturated colour); it lies in the outer margin paper (at
    most CREASE_ART_MAX of it inside the art's box, at most CREASE_INK_MAX touching ink) - so a printed frame, lettering or linework in the way means no crease. Needs paper to compare with
    (a page printed to its edge has none: nothing is found). Returns a list of {"corner", "p1", "p2" (fractions of the page), "angle", "kind", "ridge", "consist", "half"}."""
    if img.ndim != 3 or min(img.shape[:2]) < 300:
        return []
    H0, W0 = img.shape[:2]
    k = min(1.0, CREASE_WORK / float(max(H0, W0)))
    f = np.ascontiguousarray(img, np.float32)
    sm = cv2.resize(f, (max(8, int(round(W0 * k))), max(8, int(round(H0 * k)))), interpolation=cv2.INTER_AREA) if k < 1.0 else f
    h, w = sm.shape[:2]
    ext = _art_margins(sm)
    pl = _page_paper_lab(sm)
    if ext is None or pl is None:
        return []
    m, _keep = ext
    box = (float(m["left"]), float(m["top"]), float(w - 1 - m["right"]), float(h - 1 - m["bottom"]))
    lab = cv2.cvtColor(sm, cv2.COLOR_RGB2LAB)
    Ls = cv2.GaussianBlur(lab[..., 0], (0, 0), 0.8)
    dcm = cv2.GaussianBlur(np.hypot(lab[..., 1] - float(pl[1]), lab[..., 2] - float(pl[2])).astype(np.float32), (0, 0), 0.8)
    ink_l = float(pl[0]) - CREASE_INK_DL
    resp = np.abs(cv2.GaussianBlur(lab[..., 0], (0, 0), 1.0) - cv2.GaussianBlur(lab[..., 0], (0, 0), 3.0))
    resp = cv2.GaussianBlur(resp.astype(np.float32), (0, 0), 1.6)                  # where the paper has a narrow line or a step in it (blurred, so a shadow + highlight pair counts as one line at its own centre)
    steps = np.arange(CREASE_LEG_MIN, CREASE_ZONE + 1e-6, 0.0025)
    out = []
    for corner in ("tl", "tr", "bl", "br"):
        cand = []
        for af in steps:
            for bf in steps:
                if CREASE_ANGLE[0] <= math.degrees(math.atan2(bf * h, af * w)) <= CREASE_ANGLE[1]:
                    cand.append((af, bf))
        if not cand:
            continue
        tt = np.linspace(0.0, 1.0, 64, dtype=np.float32)
        ends = [_crease_ends(w, h, corner, af * w, bf * h) for af, bf in cand]
        Xs = np.array([[e[0][0] + t * (e[1][0] - e[0][0]) for t in tt] for e in ends], np.float32)
        Ys = np.array([[e[0][1] + t * (e[1][1] - e[0][1]) for t in tt] for e in ends], np.float32)
        line = cv2.remap(resp, Xs, Ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        line = np.median(line, axis=1)                                      # the line signal along every candidate chord, in one go (the median: a few crossings of ink cannot make a chord look like a crease)
        best = None
        for j in np.argsort(-line)[:60]:                                    # the strongest candidates (a ridge of two lobes is weakest at its own centre, so its neighbours rank first) get the full set of tests
            af, bf = cand[int(j)]
            p1, p2 = ends[int(j)]
            X, Y, offs, cx, cy, _n = _chord_maps(p1, p2, CREASE_HALF)
            r = _crease_score(Ls, dcm, ink_l, X, Y, offs, cx, cy, box)
            if r is not None and (best is None or r[0] > best[0][0]):
                best = (r, af, bf)
        if best is None:
            continue
        r, af, bf = best
        p1, p2 = _crease_ends(w, h, corner, af * w, bf * h)
        out.append({"corner": corner, "p1": [round(p1[0] / w, 5), round(p1[1] / h, 5)], "p2": [round(p2[0] / w, 5), round(p2[1] / h, 5)],
                    "angle": round(math.degrees(math.atan2(bf * h, af * w)), 1), "kind": r[1], "ridge": r[2], "consist": r[3], "half": 3.0 / k,
                    "paper": [float(pl[0]), float(pl[1]), float(pl[2])]})
    return out


def repair_crease(img: np.ndarray, cr: dict) -> np.ndarray:
    """Blend a detected crease away: the pixels within a few pixels of the chord are given the paper tone interpolated across it from the paper on either side (smoothed along the line), plus
    the grain of the paper next to it (taken from a parallel strip, so the paper keeps its texture; never a flat fill). Only paper-like pixels are touched: ink and colour under the line stay. A folded flap (a step in tone across the fold) is also brought to the page's tone, by a smooth offset that keeps its own grain."""
    H, W = img.shape[:2]
    p1 = np.array([cr["p1"][0] * W, cr["p1"][1] * H], np.float32)
    p2 = np.array([cr["p2"][0] * W, cr["p2"][1] * H], np.float32)
    half = float(max(2.0, cr.get("half", 3.0)))
    reach = half + 3.0
    d = p2 - p1
    n = float(np.hypot(d[0], d[1]))
    if n < 8:
        return img
    ux, uy = d / n
    nx, ny = -uy, ux
    pad = int(reach + 4 + 3 * half)
    x0, x1 = int(max(0, min(p1[0], p2[0]) - pad)), int(min(W, max(p1[0], p2[0]) + pad + 1))
    y0, y1 = int(max(0, min(p1[1], p2[1]) - pad)), int(min(H, max(p1[1], p2[1]) + pad + 1))
    sub = np.ascontiguousarray(img[y0:y1, x0:x1], np.float32)
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dist = (xx - p1[0]) * nx + (yy - p1[1]) * ny                   # signed distance from the chord
    tpar = ((xx - p1[0]) * ux + (yy - p1[1]) * uy) / n              # position along it (0 .. 1)
    band = np.abs(dist) <= reach
    nt = max(16, int(n / 2))
    tt = np.linspace(0, 1, nt, dtype=np.float32)
    cx, cy = p1[0] + tt * d[0] - x0, p1[1] + tt * d[1] - y0

    def side(off):                                                   # the paper tone `off` pixels to one side of the line, all along it
        X = (cx + off * nx).astype(np.float32)[None, :]
        Y = (cy + off * ny).astype(np.float32)[None, :]
        return cv2.remap(cv2.GaussianBlur(sub, (0, 0), 1.2), X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0]

    offs = (half + 3.0, half + 5.0, half + 7.0)
    tl = np.mean([side(-o) for o in offs], axis=0)
    tr = np.mean([side(o) for o in offs], axis=0)
    ks = max(3, (nt // 10) | 1)
    tl = cv2.blur(tl.reshape(-1, 1, 3), (1, ks)).reshape(-1, 3)      # smoothed along the line: one stray speck on either side does not leave a mark
    tr = cv2.blur(tr.reshape(-1, 1, 3), (1, ks)).reshape(-1, 3)
    ti = np.clip(tpar * (nt - 1), 0, nt - 1)
    t0 = np.floor(ti).astype(int)
    t1 = np.minimum(t0 + 1, nt - 1)
    fr = (ti - t0)[..., None]
    TL = tl[t0] * (1 - fr) + tl[t1] * fr
    TR = tr[t0] * (1 - fr) + tr[t1] * fr
    s = np.clip((dist + half) / (2.0 * half), 0.0, 1.0)[..., None]
    base = TL * (1 - s) + TR * s
    hp = sub - cv2.GaussianBlur(sub, (0, 0), 2.5)                     # grain of the paper: from a strip beside the line (the side with less ink), shifted over it
    sh = 2.0 * reach + 6.0
    best = None
    for sg in (-1.0, 1.0):
        Xs, Ys = (xx - sg * sh * nx).astype(np.float32), (yy - sg * sh * ny).astype(np.float32)
        g = cv2.remap(hp, Xs, Ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        e = float(np.abs(g[band]).mean()) if band.any() else 0.0
        if best is None or e < best[0]:
            best = (e, g)
    grain = best[1]
    labs = cv2.cvtColor(sub, cv2.COLOR_RGB2LAB)
    pl = cr.get("paper")
    if pl is not None:
        dcp = np.hypot(labs[..., 1] - pl[1], labs[..., 2] - pl[2])
        paperlike = np.clip((CREASE_INK_DC - dcp) / 6.0, 0, 1) * np.clip((labs[..., 0] - (pl[0] - CREASE_INK_DL)) / 6.0, 0, 1)
    else:
        paperlike = np.ones(sub.shape[:2], np.float32)
    alpha = np.clip((reach + 1.0 - np.abs(dist)) / 3.0, 0.0, 1.0) * band
    alpha = (cv2.GaussianBlur(alpha.astype(np.float32), (0, 0), 0.7) * paperlike)[..., None]      # (the paper-like weight comes after the softening, so ink's own pixels get none of the repair)
    res = sub * (1 - alpha) + (base + grain) * alpha
    if cr.get("kind") == "flap" and cr.get("corner") in ("tl", "tr", "bl", "br"):
        # A folded flap: the corner beyond the fold shows the back of the paper, a little lighter or darker than the page. Besides the edge, that step is taken out: the flap's paper is moved to the
        # page's tone by a smooth offset measured all along the fold (so the flap keeps its own grain, and only paper-like pixels move: ink and colour on the flap stay as they are).
        cxc = 0.0 if cr["corner"] in ("tl", "bl") else W - 1.0
        cyc = 0.0 if cr["corner"] in ("tl", "tr") else H - 1.0
        sg = 1.0 if ((cxc - p1[0]) * nx + (cyc - p1[1]) * ny) > 0 else -1.0       # which side of the fold the corner (the flap) is on
        off_t = (tl - tr) if sg > 0 else (tr - tl)                                 # page tone - flap tone, along the fold
        OFF = off_t[t0] * (1 - fr) + off_t[t1] * fr
        wf = np.clip((sg * dist + half) / (2.0 * half), 0.0, 1.0) * ((tpar > -0.02) & (tpar < 1.02))
        wf = (cv2.GaussianBlur(wf.astype(np.float32), (0, 0), 0.7) * paperlike)[..., None]
        res = res + OFF * wf
    res = np.clip(res, 0, 1)
    out = np.array(img, copy=True)
    out[y0:y1, x0:x1] = res.astype(out.dtype)
    return out


def fix_corner_crease(img: np.ndarray, strength: float = 1.0):
    """The corner-crease pass: (image, info) - info is None when no crease was found (the image is then returned as it is), else {"creases": [...], "share"}; the found creases are also what
    `repair_crease` replays on the other versions of the page."""
    if strength <= 0:
        return img, None
    cs = detect_corner_creases(img)
    if not cs:
        return img, None
    out = img
    for cr in cs:
        out = repair_crease(out, cr)
    share = float((np.abs(out.astype(np.float32) - img.astype(np.float32)).max(-1) > 0.01).mean())
    return out, {"creases": cs, "share": round(share, 5)}


# ---- stain spot ----
STAIN_WORK = 1000
STAIN_MIN_AREA, STAIN_MAX_AREA = 0.00006, 0.0030   # share of the page: a small blotch (about 80 - 4000 px on a 1000 x 1400 view)
STAIN_MIN_SOLID = 0.70         # how filled its outline is (a hair, a smear along a line, a ragged ink mark are not)
STAIN_MAX_ASPECT = 3.2         # longest / shortest side of its bounding rectangle
STAIN_MIN_THICK = 3.0          # its thickest part (pixels at the work size): a strand of hair or an ink line is thinner
STAIN_RING = (7, 14)            # px (work size) from the blotch's edge: the ring that has to be flesh (it starts past the blotch's soft edge)
STAIN_RING_RAW = 0.60           # ... of which at least this share is flesh-coloured without the closing (a ring of thin ink lines closed into the area is not flesh)
STAIN_RING_SKIN = 0.88         # the ring around it must be this much flesh: it lies INSIDE a flesh area, not at its edge or at a feature
STAIN_DL, STAIN_DC = -6.0, -3.0   # darker AND greyer than the flesh around it (a shadow or a blush is darker or redder, not greyer)
STAIN_CLOSE = 9                # px (work size): the flesh area is closed over gaps up to this wide (halftone dots, grain, a thin outline); a blotch must be wider to be an island of its own
STAIN_INK_L = 28.0             # a pixel darker than this is ink and is never painted over, and a blotch with a black core is not a stain
STAIN_MAX_FRAC_INK = 0.06


def _skin_mask(L, C, hue):
    return (np.clip(np.minimum((hue + 5.0) / 30.0, (75.0 - hue) / 20.0), 0, 1) * np.clip((L - ENRICH_SKIN_AREA_L) / 8.0, 0, 1)
            * np.clip((FACE_SKIN_C - C) / 6.0, 0, 1) * np.clip((C - 10.0) / 6.0, 0, 1)) > 0.5


def detect_stain_spots(img: np.ndarray):
    """v0.36.44 (s03-style defect: 'the woman's chin has a stain'): a small compact blotch that lies wholly INSIDE a flesh area, is darker and greyer than the flesh around it, has no ink in it, is
    not a thin strand or a ragged mark, and is ringed by flesh on every side. Skin shading is not a blotch (it is smooth, no darker-and-greyer island), lips and blush are redder, hair and linework
    are thin or dark. Anything ambiguous is skipped. Returns [{"x", "y" (fractions), "r" (fraction of the page's longer side), "dL", "dC", "area"}]."""
    if img.ndim != 3 or min(img.shape[:2]) < 300:
        return []
    H0, W0 = img.shape[:2]
    k = min(1.0, STAIN_WORK / float(max(H0, W0)))
    f = np.ascontiguousarray(img, np.float32)
    sm = cv2.resize(f, (max(8, int(round(W0 * k))), max(8, int(round(H0 * k)))), interpolation=cv2.INTER_AREA) if k < 1.0 else f
    h, w = sm.shape[:2]
    lab = cv2.cvtColor(cv2.GaussianBlur(sm, (0, 0), 1.2), cv2.COLOR_RGB2Lab)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    C = np.hypot(a, b)
    hue = np.degrees(np.arctan2(b, a))
    skin = _skin_mask(L, C, hue).astype(np.uint8)
    skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    big = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (STAIN_CLOSE, STAIN_CLOSE)))
    # fill the holes of the flesh area: the islands inside it that are not flesh-coloured (candidates: a stain, an eye, a nostril, lips, an ink mark). The closing is small (STAIN_CLOSE): it
    # joins the halftone's dots and the grain of the flesh into one area, but a blotch wider than that stays a hole (a larger kernel swallowed every blotch narrower than itself).
    ff = big.copy()
    msk = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(ff, msk, (0, 0), 2)
    holes = ((ff != 2) & (big == 0)).astype(np.uint8)
    holes = holes & (skin == 0)
    n, lb, st, cen = cv2.connectedComponentsWithStats(holes, connectivity=8)
    out = []
    page = float(h * w)
    for i in range(1, n):
        ar = float(st[i, cv2.CC_STAT_AREA])
        if not (STAIN_MIN_AREA * page <= ar <= STAIN_MAX_AREA * page):
            continue
        m = (lb == i).astype(np.uint8)
        x, y, bw, bh = int(st[i, 0]), int(st[i, 1]), int(st[i, 2]), int(st[i, 3])
        if x < 6 or y < 6 or x + bw > w - 6 or y + bh > h - 6:
            continue
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        cnt = max(cnts, key=cv2.contourArea)
        hull = cv2.contourArea(cv2.convexHull(cnt))
        if hull <= 0 or cv2.contourArea(cnt) / hull < STAIN_MIN_SOLID:
            continue
        (_cx, _cy), (rw, rh), _ang = cv2.minAreaRect(cnt)
        if min(rw, rh) < 1 or max(rw, rh) / min(rw, rh) > STAIN_MAX_ASPECT:
            continue
        if float(cv2.distanceTransform(m, cv2.DIST_L2, 3).max()) < STAIN_MIN_THICK:
            continue
        # the ring lies beyond the blotch's own soft edge (a few pixels of mixed colour that belong to the stain, not to the flesh around it) and must be flesh on every side
        ring = (cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * STAIN_RING[1] + 1,) * 2)) > 0) & (cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * STAIN_RING[0] + 1,) * 2)) == 0)
        if int(ring.sum()) < 30 or float((big[ring] > 0).mean()) < STAIN_RING_SKIN or float((skin[ring] > 0).mean()) < STAIN_RING_RAW:
            continue       # (the ring counts as flesh where the flesh area is closed over its own halftone dots / grain, but at least STAIN_RING_RAW of it must be flesh-coloured as it is)
        core = m > 0
        rl, rc = float(np.median(L[ring & (skin > 0)])), float(np.median(C[ring & (skin > 0)]))
        dl, dc = float(np.median(L[core])) - rl, float(np.median(C[core])) - rc
        if dl > STAIN_DL or dc > STAIN_DC:
            continue
        raw = cv2.cvtColor(sm, cv2.COLOR_RGB2Lab)[..., 0]
        if float((raw[core] < STAIN_INK_L).mean()) > STAIN_MAX_FRAC_INK:
            continue
        out.append({"x": round((x + bw / 2.0) / w, 5), "y": round((y + bh / 2.0) / h, 5), "r": round(0.5 * math.hypot(bw, bh) / max(h, w), 5),
                    "dL": round(dl, 1), "dC": round(dc, 1), "area": round(ar / page, 6)})
    return out


def repair_stain(img: np.ndarray, sp: dict) -> np.ndarray:
    """Blend one blotch away: its pixels (and a little beyond, feathered) take the smooth flesh tone around it (a masked, wide blur of the flesh ring) plus the texture of the flesh next to it
    (copied from the neighbouring spot with the most flesh and no ink, so a halftone face keeps its dots). Ink inside the blotch (dark pixels) is never painted over."""
    H, W = img.shape[:2]
    R = max(6.0, sp["r"] * max(H, W) * 1.15)
    cx, cy = sp["x"] * W, sp["y"] * H
    pad = int(R * 4 + 8)
    x0, x1, y0, y1 = int(max(0, cx - pad)), int(min(W, cx + pad)), int(max(0, cy - pad)), int(min(H, cy + pad))
    sub = np.ascontiguousarray(img[y0:y1, x0:x1], np.float32)
    lab = cv2.cvtColor(sub, cv2.COLOR_RGB2Lab)
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dist = np.hypot(xx - cx, yy - cy)
    ink = lab[..., 0] < STAIN_INK_L
    C = np.hypot(lab[..., 1], lab[..., 2])
    hue = np.degrees(np.arctan2(lab[..., 2], lab[..., 1]))
    flesh = _skin_mask(lab[..., 0], C, hue) & ~ink & (dist > R * 1.15) & (dist < R * 3.2)
    if int(flesh.sum()) < 40:
        return img
    wv = flesh.astype(np.float32)
    sg = max(3.0, R * 1.2)
    tone = cv2.GaussianBlur(sub * wv[..., None], (0, 0), sg) / np.maximum(cv2.GaussianBlur(wv, (0, 0), sg), 1e-3)[..., None]
    hp = sub - cv2.GaussianBlur(sub, (0, 0), 2.0)
    best = None
    for ang in range(0, 360, 45):
        sx, sy = 2.6 * R * math.cos(math.radians(ang)), 2.6 * R * math.sin(math.radians(ang))
        Xs, Ys = (xx - x0 - sx).astype(np.float32), (yy - y0 - sy).astype(np.float32)
        g = cv2.remap(hp, Xs, Ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        fl = cv2.remap(flesh.astype(np.float32), Xs, Ys, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
        sc = float((fl * (dist < R * 1.3)).sum())
        if best is None or sc > best[0]:
            best = (sc, g)
    alpha = np.clip((R * 1.1 - dist) / (0.45 * R + 1.0), 0.0, 1.0) * (1.0 - ink.astype(np.float32))
    alpha = cv2.GaussianBlur(alpha.astype(np.float32), (0, 0), 0.8)[..., None]
    res = np.clip(sub * (1 - alpha) + (tone + best[1]) * alpha, 0, 1)
    out = np.array(img, copy=True)
    out[y0:y1, x0:x1] = res.astype(out.dtype)
    return out


def fix_stain_spots(img: np.ndarray, strength: float = 1.0):
    """The stain-spot pass: (image, info); info None when no blotch passed every test (the image is then returned as it is)."""
    if strength <= 0:
        return img, None
    sp = detect_stain_spots(img)
    if not sp:
        return img, None
    out = img
    for s_ in sp:
        out = repair_stain(out, s_)
    share = float((np.abs(out.astype(np.float32) - img.astype(np.float32)).max(-1) > 0.01).mean())
    return out, {"spots": sp, "share": round(share, 5)}


# ---- cool fringe ----
COOL_B_MAX = -1.5               # a pixel is 'cool' when its b* is at most this (a cast; a real blue is far lower)
COOL_C_MAX = 15.0               # ... and it is hardly coloured (a blue ink is stronger)
COOL_A_BAND = 7.0               # ... and its a* is within +-this (green is lower, purple / plum higher)
COOL_L = (48.0, 94.0)           # lightness range: below it the neutral-black step works, above it is white paper
COOL_ORIG_B = -1.0              # the ORIGINAL scan's colour there was not a blue ink (b* at least this: a yellowed scan has b* > 0)
COOL_ORIG_A = (-7.0, 9.0)       # ... nor green (a* below this) nor purple / plum / maroon (a* above this)
COOL_TAKE = 0.6                 # at most this share of the cast is taken out
COOL_TEXTURE = 5.0              # in a halftone or on a line's fringe the lightness varies this much (local std) - a flat tint far from any ink is a printed colour and stays
COOL_FLAT_C = 6.0               # ... except the faint cast on paper-like pixels, which has no colour of its own


def soften_cool_fringe(rgb: np.ndarray, ref: np.ndarray, strength: float = 1.0, paper_b: float = None):
    """v0.36.44 (s02-style defect: a blue tint lingers on grey print after the neutral-black step): the paper step divides the yellow out of EVERY pixel, which leaves a cool cast on the
    antialiased fringe of black lines, on the greys of halftone and on the paper. A pixel in the light to mid range that is only slightly cool (b* <= -1.5, chroma <= 15, a* within +-7), whose ORIGINAL
    colour was not a blue, green or purple ink, and that lies in a halftone / next to a dark line / on paper, gives back up to 60% of its cast (b* moves toward 0, a* a little; lightness is not
    touched). Real blue, green, purple and plum inks, warm and flesh colours (b* >= 0), and a flat printed tint far from any ink are left as they are. Returns (image, share of the page changed)."""
    if strength <= 0 or rgb.ndim != 3 or ref is None or ref.shape[:2] != rgb.shape[:2] or min(rgb.shape[:2]) < 96:
        return rgb, 0.0
    H, W = rgb.shape[:2]
    sc = max(H, W) / 1800.0
    f = np.ascontiguousarray(rgb, np.float32)
    lab = cv2.cvtColor(f, cv2.COLOR_RGB2LAB)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    cb = cv2.cvtColor(cv2.GaussianBlur(f, (0, 0), max(0.8, 1.0 * sc)), cv2.COLOR_RGB2LAB)
    C = np.hypot(cb[..., 1], cb[..., 2])
    r0 = cv2.cvtColor(cv2.GaussianBlur(np.ascontiguousarray(ref, np.float32), (0, 0), max(0.9, 1.0 * sc)), cv2.COLOR_RGB2LAB)
    cool = np.clip((COOL_B_MAX - cb[..., 2]) / 1.5, 0, 1) * np.clip((COOL_C_MAX - C) / 5.0, 0, 1) * np.clip((COOL_A_BAND - np.abs(cb[..., 1])) / 3.0, 0, 1)
    cool *= np.clip((L - COOL_L[0]) / 6.0, 0, 1) * np.clip((COOL_L[1] + 4.0 - L) / 4.0, 0, 1)
    ko = np.ones((max(3, 2 * int(round(2.5 * sc)) + 1),) * 2, np.uint8)       # (the ORIGINAL's bluest / greenest / purplest value within a pixel or two counts: a real ink beside the pixel keeps it as it is)
    cool *= np.clip((cv2.erode(r0[..., 2], ko) - (COOL_ORIG_B - 3.0)) / 3.0, 0, 1) * np.clip((cv2.erode(r0[..., 1], ko) - COOL_ORIG_A[0]) / 3.0, 0, 1) * np.clip((COOL_ORIG_A[1] - cv2.dilate(r0[..., 1], ko)) / 3.0, 0, 1)
    if float(cool.max()) < 0.05:
        return rgb, 0.0
    dark = (L < 38.0).astype(np.uint8)
    near = cv2.dilate(dark, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(round(4 * sc)) + 1,) * 2)) > 0
    lm = cv2.GaussianBlur(L, (0, 0), 2.0)
    lsd = np.sqrt(np.maximum(cv2.GaussianBlur(L * L, (0, 0), 2.0) - lm * lm, 0.0))
    texture = np.clip((lsd - COOL_TEXTURE + 2.0) / 3.0, 0, 1)
    # a flat printed tint (every pixel of a small window within 3 L of each other, hardly coloured but not paper): its border looks like 'texture' (a step), so the tint and a margin round it are not texture
    kf = max(5, 2 * int(round(3 * sc)) + 1)
    kk = np.ones((kf, kf), np.uint8)
    tint = (((cv2.dilate(L, kk) - cv2.erode(L, kk)) < 3.0) & (C > COOL_FLAT_C) & (L < 86.0)).astype(np.uint8)
    rr = max(4, int(round(4 * sc)) + 2)
    tint_zone = cv2.dilate(tint, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rr + 1, 2 * rr + 1))).astype(np.float32)
    paperlike = np.clip((L - 86.0) / 4.0, 0, 1) * np.clip((COOL_FLAT_C - C) / 2.0, 0, 1)
    ctx = np.maximum(np.maximum(near.astype(np.float32), texture * (1.0 - tint_zone)), paperlike)
    own = np.clip((COOL_C_MAX + 4.0 - np.hypot(a, b)) / 4.0, 0, 1) * np.clip(-b, 0, 1)         # the pixel's OWN colour (not its blurred neighbourhood): a real ink's pixel next to a cool one is never moved by the softening below
    w = cv2.GaussianBlur(cool * ctx * min(float(strength), 1.0) * COOL_TAKE, (0, 0), 1.0) * own * ctx          # (softened, then limited again to the pixels that are themselves a fringe / halftone / paper: the softening cannot spill onto a flat tint or an ink beside them)
    if float(w.max()) < 0.02:
        return rgb, 0.0
    out = cv2.cvtColor(np.stack([L, a * (1.0 - 0.5 * w), b * (1.0 - w)], -1).astype(np.float32), cv2.COLOR_LAB2RGB)
    out = np.clip(out, 0, 1).astype(rgb.dtype)
    changed = float((_cmax(np.abs(out.astype(np.float32) - f)) > 0.01).mean())
    return out, changed


NEUTRAL_L_FULL, NEUTRAL_L_NONE = 42.0, 58.0     # v0.36.43 'Black colors were washed out' / 'blue tint instead of black': a dark pixel counts as black ink up to this lightness (full) ... (none)
NEUTRAL_OUT_FULL, NEUTRAL_OUT_NONE = 12.0, 26.0  # ... when what is left of its colour is only a cast (chroma this low in the result: full; a real colour this high: none) ...
NEUTRAL_ORIG_C = 15.0                            # ... and the ORIGINAL scan's pixel was a near-neutral dark (black ink scans with chroma 6 - 10 even on aged paper; a dark plum or maroon coat scans at 12 - 21), never a blue / green / purple ink
NEUTRAL_ORIG_PAPER = 2.0                         # ... (the most that a yellowed paper adds to that limit; first 15 and 10 - the plum coats of n8_s24 were greyed) ...
NEUTRAL_ORIG_W = 6.0                             # ... fading out over this many chroma units below the limit
NEUTRAL_GRAIN_KEEP = 0.72                        # v0.36.43: grain (contrast up to NEUTRAL_GRAIN_C above a black area's floor) keeps this share of its contrast, the detail above it DEEP_DETAIL_KEEP
NEUTRAL_GRAIN_C = 25.0


NEUTRAL_DEEP_PAPER = (25.0, 30.0)                # v0.37.57: paper this strongly coloured (Lab chroma; ordinary aged paper is 12 - 22): from here ... fully
NEUTRAL_INK_PCT, NEUTRAL_MIX_NEAR = 3.0, 9.0     # ... the page's black ink is its darkest pixels (percent); a pixel that scanned this near (Lab a / b) to a mix of ink and paper is one


def neutralise_darks(rgb: np.ndarray, ref: np.ndarray, strength: float = 1.0, paper_chroma=None):
    """v0.36.43: 'How can you tell the print images are blue tint instead of black?' and 'Black colors were washed out'. It cannot be told from the print: the paper step divides the yellow of the
    paper out of every pixel, which is right for light ink but turns the dark, warm-neutral ink of an aged page BLUE (the ink is opaque and is not yellowed like the paper under it), and the
    later black steps only part-way undo it. Here a dark pixel whose ORIGINAL colour was a warm or neutral dark (chroma <= NEUTRAL_ORIG_C, a little more on yellowed paper; never a blue, green or purple
    hue, so dark blue hair, a navy suit or a brown horse are not touched) and that is left with only a cast (chroma <= NEUTRAL_OUT_NONE) loses that cast, in proportion to how dark it is
    (full up to L NEUTRAL_L_FULL, none at NEUTRAL_L_NONE). Lightness is not changed. `ref` is the original scan in the result's geometry. Returns (image, share of the page changed)."""
    if strength <= 0 or rgb.ndim != 3 or ref is None or ref.shape[:2] != rgb.shape[:2]:
        return rgb, 0.0
    H, W = rgb.shape[:2]
    if H < 96 or W < 96:
        return rgb, 0.0
    s = min(float(strength), 1.0)
    f = np.ascontiguousarray(rgb, np.float32)
    lab = cv2.cvtColor(f, cv2.COLOR_RGB2LAB)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    sc = max(H, W) / 1800.0
    cb = cv2.cvtColor(cv2.GaussianBlur(f, (0, 0), max(0.7, 0.7 * sc)), cv2.COLOR_RGB2LAB)
    c_out = np.hypot(cb[..., 1], cb[..., 2])
    r0 = cv2.cvtColor(cv2.GaussianBlur(np.ascontiguousarray(ref, np.float32), (0, 0), max(0.8, 0.9 * sc)), cv2.COLOR_RGB2LAB)
    a0, b0 = r0[..., 1], r0[..., 2]
    c0 = np.hypot(a0, b0)
    thr = NEUTRAL_ORIG_C + (min(NEUTRAL_ORIG_PAPER, 0.5 * max(0.0, float(paper_chroma) - 20.0)) if paper_chroma else 0.0)
    conf = np.clip((thr - c0) / NEUTRAL_ORIG_W, 0, 1)
    hue_ok = np.clip((a0 + 6.0) / 4.0, 0, 1) * np.clip((b0 + 4.0) / 4.0, 0, 1)          # not a green / blue / purple ink ...
    conf *= np.maximum(hue_ok, np.clip((6.0 - c0) / 3.0, 0, 1))                          # ... unless it is hardly coloured at all (a slightly cool scanner black)
    conf *= np.clip((NEUTRAL_OUT_NONE - c_out) / (NEUTRAL_OUT_NONE - NEUTRAL_OUT_FULL), 0, 1)
    conf *= np.clip((NEUTRAL_L_NONE - L) / (NEUTRAL_L_NONE - NEUTRAL_L_FULL), 0, 1)
    deep = np.clip((float(paper_chroma) - NEUTRAL_DEEP_PAPER[0]) / (NEUTRAL_DEEP_PAPER[1] - NEUTRAL_DEEP_PAPER[0]), 0, 1) if paper_chroma else 0.0
    if deep > 0:                                     # v0.37.57: on deep orange / tan paper the cast is as strong as a printed blue (navy blotches in black letters, blue rims round
        L0 = r0[..., 0]                              # them). There a pixel that scanned as the page's black ink, as its paper, or as a mix of the two (the soft edge of a letter)
        small = r0[::4, ::4].reshape(-1, 3)          # has no blue print in it, however blue it came out
        ink = np.median(small[small[:, 0] <= np.percentile(small[:, 0], NEUTRAL_INK_PCT)], axis=0)
        pap = np.median(small[small[:, 0] >= np.percentile(small[:, 0], 60)], axis=0)
        t = np.clip((L0 - ink[0]) / max(float(pap[0] - ink[0]), 10.0), 0, 1)
        off = np.hypot(a0 - (ink[1] + t * (pap[1] - ink[1])), b0 - (ink[2] + t * (pap[2] - ink[2])))
        mix = np.clip((NEUTRAL_MIX_NEAR - off) / 4.0, 0, 1) * np.clip(-np.minimum(cb[..., 2], b) / 3.0, 0, 1)
        near = cv2.dilate(((mix > 0.5) & (t < 0.35)).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(round(3 * sc)) + 1,) * 2)).astype(np.float32)
        own = np.clip((ink[1] + 6.0) / 4.0, 0, 1) * np.clip((ink[2] + 4.0) / 4.0, 0, 1) * np.clip((NEUTRAL_OUT_NONE - np.hypot(ink[1], ink[2])) / 8.0, 0, 1)
        conf = np.maximum(conf, deep * own * mix * cv2.GaussianBlur(near, (0, 0), max(0.7, 0.7 * sc)))       # (only in and right beside black ink - a pale blue
        #                                                                                                       tint stays - and only when that ink scanned black)
    w = cv2.GaussianBlur(conf * s, (0, 0), 1.0)
    if float(w.max()) < 0.02:
        return rgb, 0.0
    out = cv2.cvtColor(np.stack([L, a * (1.0 - w), b * (1.0 - w)], -1).astype(np.float32), cv2.COLOR_LAB2RGB)
    out = np.clip(out, 0, 1).astype(rgb.dtype)
    changed = float((_cmax(np.abs(out.astype(np.float32) - f)) > 0.02).mean())
    return out, changed


# --------------------------------------------------------------------------- #
# Lettering: find it, measure it, make it readable (sharpen if blurred, thin if bled, darken if faint)
# --------------------------------------------------------------------------- #
def _odd(n: float) -> int:
    n = int(round(n))
    return n + 1 - n % 2


def find_lettering(rgb: np.ndarray):
    """Locate lettering: groups of small, narrow dark strokes on light ground, arranged in lines (balloon text,
    captions, sound effects). Linework, fills, hatching and page edges are not lettering. Returns
    (region mask uint8, stroke weight 0..1 inside the region, luminance, scale)."""
    H, W = rgb.shape[:2]
    sc = max(H, W) / 1250.0
    Y = (rgb @ LUMA).astype(np.float32)
    k = np.ones((_odd(max(5, 9 * sc)),) * 2, np.uint8)
    paper = cv2.dilate(Y, k)
    narrow = cv2.morphologyEx(Y, cv2.MORPH_CLOSE, k) - Y          # black top-hat: narrow dark strokes only
    ok = paper > 0.72
    cand = ((narrow > 0.12) & ok).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    boxes = np.zeros((H, W), np.uint8)
    comp = []
    for i in range(1, n):
        x, y, bw, bh, a = st[i]
        if a < 4 or max(bw, bh) < 4 * sc or max(bw, bh) > 60 * sc or bh > 42 * sc:
            continue                                                # specks, long linework, big shapes
        comp.append(i)
        boxes[y:y + bh, x:x + bw] = 1
    region = np.zeros((H, W), np.uint8)
    if len(comp) >= 8:
        blocks = cv2.dilate(boxes, cv2.getStructuringElement(cv2.MORPH_RECT, (_odd(16 * sc), _odd(6 * sc))))
        nb, blab, bst, _ = cv2.connectedComponentsWithStats(blocks, connectivity=8)
        cx = np.array([st[i][0] + st[i][2] // 2 for i in comp])
        cy = np.array([st[i][1] + st[i][3] // 2 for i in comp])
        hs = np.array([st[i][3] for i in comp])
        bl = blab[cy, cx]
        for b in range(1, nb):
            m = bl == b
            if m.sum() < 8:
                continue
            x, y, bw, bh, _ = bst[b]
            if x <= 0.02 * W or y <= 0.02 * H or x + bw >= 0.98 * W or y + bh >= 0.98 * H:
                continue                                            # page edge, not lettering
            h = hs[m]
            mh = float(np.median(h))
            if not (6 * sc <= mh <= 30 * sc) or float(np.std(h)) / mh > 0.6 or bw < 0.72 * bh:
                continue
            rows = [[v] for v in [np.sort(cy[m])[0]]]
            for v in np.sort(cy[m])[1:]:                            # letters of a line share a baseline
                (rows[-1].append(v) if v - rows[-1][-1] <= 0.5 * mh else rows.append([v]))
            r2 = sum(1 for r in rows if len(r) >= 2)
            if sum(len(r) for r in rows if len(r) >= 2) / int(m.sum()) < 0.6 or not (r2 >= 2 or (r2 == 1 and m.sum() >= 10)):
                continue
            sub = (blab[y:y + bh, x:x + bw] == b) & (cand[y:y + bh, x:x + bw] == 0)
            if sub.any() and float(np.median(Y[y:y + bh, x:x + bw][sub])) < 0.80:
                continue                                            # not on light ground
            region[blab == b] = 1
    wt = np.clip((narrow - 0.08) / 0.22, 0, 1) * ok * region
    return region, wt.astype(np.float32), Y, sc


def measure_lettering(region, wt, Y, sc):
    """Numbers describing the lettering: ink darkness (core), paper, stroke fill (high = bled / filled in) and
    edge steepness (low = blurred). None when no lettering is found."""
    ink = wt > 0.5
    if int(ink.sum()) < 150:
        return None
    core = float(np.percentile(Y[ink], 15))
    pap = float(np.median(Y[(region > 0) & (wt < 0.05)]))
    con = max(pap - core, 1e-3)
    bm = ((Y < pap - 0.5 * con) & (region > 0)).astype(np.uint8)
    n, _lab, st, _ = cv2.connectedComponentsWithStats(bm, connectivity=8)
    area = box = 0
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if 6 * sc <= h <= 40 * sc and w <= 60 * sc:
            area += int(a)
            box += int(w * h)
    g = np.hypot(cv2.Sobel(Y, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(Y, cv2.CV_32F, 0, 1, ksize=3)) / 8.0
    edge = (region > 0) & (Y < pap - 0.25 * con) & (Y > core + 0.25 * con)
    steep = float(np.percentile(g[edge], 90)) / con if int(edge.sum()) > 20 else 0.5
    return {"core": core, "paper": pap, "contrast": con, "fill": area / max(box, 1), "steep": steep}


LETTER_CORE_TARGET = 0.08       # printed black ink reads about this dark; fainter lettering is darkened to it
LETTER_FILL_OK = 0.44           # stroke fill above this = letters bled / filled in
LETTER_STEEP_OK = 0.46          # edge steepness (as a fraction of the contrast per pixel) below this = soft letters


# --------------------------------------------------------------------------- #
# Redraw lettering from typed text (the person says what the words are; the letter shapes come from the same page)
# --------------------------------------------------------------------------- #
def _letter_bands(ink: np.ndarray, want: int):
    """Split an ink mask into text lines. Returns [(y0, y1)] top to bottom."""
    proj = ink.sum(1).astype(np.float32)
    mx = float(proj.max()) if proj.size else 0.0
    if mx <= 0:
        return []
    best = []
    for frac in (0.08, 0.04, 0.15, 0.02, 0.25):
        gap = proj < frac * mx
        bands, y = [], 0
        n = len(proj)
        while y < n:
            if not gap[y]:
                y0 = y
                while y < n and not gap[y]:
                    y += 1
                bands.append((y0, y))
            else:
                y += 1
        if bands:
            hs = np.array([b[1] - b[0] for b in bands], np.float32)
            med = float(np.median(hs))
            bands = [b for b, h in zip(bands, hs) if h >= 0.45 * med]      # dots / underlines are not lines
        if len(bands) == want:
            return bands
        if not best:
            best = bands
    return best


def _band_letters(ink: np.ndarray, Y: np.ndarray, y0: int, y1: int):
    """Letter-sized pieces of one line, left to right: [(x0, y0, x1, y1, mask)] (dots / accents attached)."""
    sub = ink[y0:y1]
    n, lab, st, _ = cv2.connectedComponentsWithStats(sub.astype(np.uint8), connectivity=8)
    comps = [(int(st[i][0]), int(st[i][1]), int(st[i][0] + st[i][2]), int(st[i][1] + st[i][3]), int(st[i][4]), i) for i in range(1, n)]
    if not comps:
        return [], 0.0
    areas = np.array([c[4] for c in comps], np.float32)
    big = float(np.median(areas[areas >= 0.3 * areas.max()]))
    letters = [c for c in comps if c[4] >= 0.30 * big]
    small = [c for c in comps if c[4] < 0.30 * big]
    out = []
    for c in sorted(letters, key=lambda c: c[0]):
        m = lab == c[5]
        x0, ya, x1, yb = c[0], c[1], c[2], c[3]
        for d in small:                                          # i-dots, ! and ? dots, accents
            if d[0] < x1 + 1 and d[2] > x0 - 1 and abs((d[1] + d[3]) / 2 - (ya + yb) / 2) < 1.2 * (yb - ya):
                m = m | (lab == d[5])
                x0, ya, x1, yb = min(x0, d[0]), min(ya, d[1]), max(x1, d[2]), max(yb, d[3])
        out.append((x0, ya, x1, yb, m))
    return out, big


def redraw_lettering(out: np.ndarray, box, text: str, info_out: dict = None):
    """Redraw damaged lettering from typed text. `box` = fractions x0,y0,x1,y1 round a caption / balloon; `text` = the
    WHOLE lettering in the box as it should read, one line per line. Lines whose letters match the typed text one for
    one are kept exactly as scanned and become the letter library. A line that does not match (letters missing or
    hidden) is wiped and redrawn from the typed words using the letter shapes of that same page. Nothing is
    drawn that was not typed; a letter with no example on the page is reported and the line is left alone.
    Returns (image, list of redrawn line numbers (1-based))."""
    info = info_out if info_out is not None else {}
    info.update({"redrawn": [], "kept": [], "missing": [], "message": ""})
    out0 = out
    out, back = _as_float(out)
    if out is None:
        info["message"] = "This page cannot be used for redrawing."
        return out0, []
    H, W = out.shape[:2]
    bx = _box_px(box, H, W)
    if bx is None:
        info["message"] = "Drag a box round the caption and type its words."
        return out0, []
    x0, y0, x1, y1 = bx
    text = text if isinstance(text, str) else ""
    typed = [ln.rstrip() for ln in text.replace("\r", "").split("\n")]
    typed = [ln for ln in typed if ln.strip()]
    if x1 - x0 < 24 or y1 - y0 < 24 or not typed:
        info["message"] = "Drag a box round the caption and type its words."
        return out0, []
    sub = out[y0:y1, x0:x1].astype(np.float32)
    Y = sub @ np.array([0.299, 0.587, 0.114], np.float32)
    paper = float(np.percentile(Y, 90))
    ink = (Y < paper * 0.45)                          # real ink only: grey stain and ghosts do not count
    ink = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)).astype(bool)
    n_, lab_, st_, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    if n_ > 2:                                           # caption frame / long lines are not letters: take them out
        hh = np.array([st_[i][3] for i in range(1, n_) if st_[i][4] >= 20], np.float32)
        mh0 = float(np.median(hh)) if hh.size else 0.0
        for i in range(1, n_):
            if mh0 and max(st_[i][2], st_[i][3]) > 3.0 * mh0:
                ink[lab_ == i] = False
    bands = _letter_bands(ink, len(typed))
    if len(bands) != len(typed):
        info["message"] = ("The box shows %d line(s) of lettering but you typed %d. Type one line per line of the caption "
                           "(a line that is completely missing cannot be placed)." % (len(bands), len(typed)))
        return out0, []
    alnum = lambda ln: [ch for ch in ln if ch.isalnum()]
    per = []
    for (ya, yb), ln in zip(bands, typed):
        letters, big = _band_letters(ink, Y, ya, yb)
        want = len(alnum(ln))
        extra = len(letters) - want
        if extra > 0:                                    # commas, periods, hyphens and specks are pieces too: drop only
            hs = [l[3] - l[1] for l in letters]          # clearly small ones (never a full-height letter such as I)
            mh = float(np.median(hs))
            small = sorted((i for i, h in enumerate(hs) if h < 0.6 * mh), key=lambda i: int(letters[i][4].sum()))
            if len(small) >= extra:
                drop = set(small[:extra])
                letters = [l for i, l in enumerate(letters) if i not in drop]
        per.append((letters, ya, yb, ln, len(letters) == want))
    if not any(p[4] for p in per):
        info["message"] = "No line matched the typed words letter for letter, so there are no letter shapes to copy from."
        return out0, []
    # letter library from intact lines
    ink_rgb_px = sub.reshape(-1, 3)
    if ink.any():                                      # the darkest fifth of the ink (<=, not <: flat black ink has one value, and '<' left nothing)
        darkest = ink & (Y <= np.percentile(Y[ink], 20))
        ink_rgb_px = sub[darkest] if darkest.any() else sub[ink]
    ink_col = np.median(ink_rgb_px, axis=0)
    lib, heights, gaps, lefts, rights = {}, [], [], [], []
    for letters, ya, yb, ln, okl in per:
        if not okl:
            continue
        chars = alnum(ln)
        lefts.append(letters[0][0]); rights.append(letters[-1][2])
        line_base = float(np.median([l[3] for l in letters]))
        for k, ((a, b, c, d, m), ch) in enumerate(zip(letters, chars)):
            cov = np.clip((paper - Y[ya + b:ya + d, a:c]) / max(paper - float(ink_col.mean()), 1e-3), 0, 1)
            cov = cov * cv2.dilate(m[b:d, a:c].astype(np.uint8), np.ones((3, 3), np.uint8))
            lib.setdefault(ch.upper(), []).append((cov.astype(np.float32), d - b, c - a, int(round(line_base - d))))
            heights.append(d - b)
            if k:
                gaps.append(a - letters[k - 1][2])
    cap = float(np.median(heights))
    gap = float(np.clip(np.median([g for g in gaps if g <= 0.5 * cap] or [0.08 * cap]), 1, 0.4 * cap))
    wg = [g for g in gaps if g > 0.5 * cap]
    word_gap = float(np.median(wg)) if wg else 0.55 * cap
    stroke = float(np.clip(np.median([min(v[0].shape) * 0.18 for vs in lib.values() for v in vs]), 1.5, 8.0))
    flush_left = (float(np.median(lefts)) - float(np.min(lefts))) <= 0.05 * (x1 - x0)      # indented first lines do not count
    gl_left, gl_right = int(min(lefts)) - 2, int(max(rights)) + 2          # letters only; the caption frame is left alone
    ends = [b[0] for b in bands] + [sub.shape[0]]
    starts = [0] + [b[1] for b in bands]
    wipe_rows = []
    for i, (ya_, yb_) in enumerate(bands):
        pad = int(0.25 * (yb_ - ya_))
        wipe_rows.append((max(ya_ - pad, (starts[i] + ya_) // 2 if i else ya_ - pad), min(yb_ + pad, (yb_ + ends[i + 1]) // 2 if i + 1 < len(bands) else yb_ + pad)))
    res = out.copy()
    bg = np.median(sub[(Y > paper * 0.93)], axis=0) if (Y > paper * 0.93).any() else np.array([paper] * 3)
    counters = {}
    for ch, vs in list(lib.items()):                      # a piece that was a split or merged letter is not a good example
        if len(vs) >= 3:
            mw = float(np.median([v[2] for v in vs]))
            good = [v for v in vs if 0.7 * mw <= v[2] <= 1.4 * mw]
            lib[ch] = good or vs
    medw = {ch: float(np.median([v[2] for v in vs])) for ch, vs in lib.items()}
    for idx, (letters, ya, yb, ln, okl) in enumerate(per, 1):
        if okl:
            info["kept"].append(idx)
            continue
        # A line is only redrawn when letters are really MISSING: fewer pieces than letters AND clearly less ink width
        # than the typed word needs. Touching letters (fewer pieces, same width) and stray extra pieces stay as scanned.
        need = sum(medw.get(ch.upper(), cap * 0.6) for ch in alnum(ln))
        have = sum(l[2] - l[0] for l in letters)
        wide = sum(1 for a_, b_ in zip(letters, letters[1:]) if b_[0] - a_[2] > 0.45 * cap)
        big_gap = any(b_[0] - a_[2] > 1.6 * max(word_gap, 0.5 * cap) for a_, b_ in zip(letters, letters[1:]))   # a gap far wider than any word space on this page
        hole = have < 0.72 * need or wide > max(len(ln.split()) - 1, 0) or big_gap   # much less ink than the words need / unexplained gap
        span_short = False
        if len(letters) >= len(alnum(ln)) or not (hole or span_short):
            info["kept"].append(idx)
            continue
        missing = sorted({ch.upper() for ch in alnum(ln) if ch.upper() not in lib})
        if missing:
            info["missing"] += [m for m in missing if m not in info["missing"]]
            continue
        glyphs, x = [], 0.0
        words = ln.split()
        for wi, word in enumerate(words):
            if wi:
                x += word_gap
            for ch in word:
                if ch.isalnum():
                    vs = lib[ch.upper()]
                    vs2 = sorted(vs, key=lambda v: abs(v[1] - cap))[:max(1, (len(vs) + 1) // 2)]   # normal-size examples, not a drop cap
                    k = counters.get(ch.upper(), 0); counters[ch.upper()] = k + 1
                    g = vs2[k % len(vs2)]
                    glyphs.append((x, g)); x += g[2] + gap
                elif ch == ".":
                    d = max(2, int(round(stroke * 1.6)))
                    gl = np.zeros((d, d), np.float32); cv2.circle(gl, ((d - 1) // 2, (d - 1) // 2), d // 2, 1.0, -1)
                    glyphs.append((x, (gl, d, d, 0))); x += d + gap
                elif ch == "-":
                    w_ = int(0.55 * cap); h_ = max(2, int(round(stroke * 1.3)))
                    glyphs.append((x, (np.ones((h_, w_), np.float32), h_, w_, int(0.4 * cap)))); x += w_ + gap
        if not glyphs:
            continue
        total = x - gap
        l0, r0 = (letters[0][0], letters[-1][2]) if letters else (None, None)
        spread = lambda v: float(np.percentile(v, 75) - np.percentile(v, 25))
        justified = len(lefts) > 3 and spread(rights) < 0.04 * (x1 - x0) and spread(lefts) < 0.04 * (x1 - x0)
        if justified:
            left = float(np.median(lefts))
        elif flush_left:
            left = float(l0) if (l0 is not None and abs(l0 - np.median(lefts)) < 0.12 * (x1 - x0)) else float(np.median(lefts))
        else:
            left = float(np.median([(l + r) / 2 for l, r in zip(lefts, rights)]) - total / 2)
        target = float(np.median(rights) - np.median(lefts)) if justified else min(total, gl_right - left)
        k = target / max(total, 1.0)                           # hand lettering is squeezed / stretched to fit its line
        if not (0.68 <= k <= 1.32):
            info["message"] = "Line %d: the typed words do not fit the space the original line used (check the spelling)." % idx
            continue
        glyphs = [(gx * k, (cv2.resize(g[0], (max(1, int(round(g[2] * k))), g[1]), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR),
                            g[1], max(1, int(round(g[2] * k))), g[3])) for gx, g in glyphs]
        baseline = ya + (float(np.median([l[3] for l in letters])) if letters else (yb - ya))   # this line's own baseline
        wy0 = int(max(baseline - 1.0 * cap - 1, starts[idx - 1] if idx > 1 else 0))        # only this line's own rows
        wy1 = int(min(baseline + 5, ends[idx] if idx < len(bands) else sub.shape[0]))
        wy0 = int(max(min(wy0, ya - 2), starts[idx - 1] if idx > 1 else 0))        # ... including the tops / tails of its own old letters
        wy1 = int(min(max(wy1, yb + 2), ends[idx] if idx < len(bands) else sub.shape[0]))
        hmax = max(g[1][1] for g in glyphs)
        r0, r1 = min(wy0, int(baseline - hmax) - 4), max(wy1, int(baseline) + 10)
        r0, r1 = max(r0, 0), min(r1, sub.shape[0])
        wipe = res[y0 + r0:y0 + r1, x0 + gl_left:x0 + gl_right]
        wipe[wy0 - r0:wy1 - r0] = bg.astype(res.dtype)                      # old remains of this line go
        alpha = np.zeros((r1 - r0, gl_right - gl_left), np.float32)
        for gx, (cov, h, w_, boff) in glyphs:
            px, py = int(round(left + gx)) - gl_left, int(round(baseline - r0)) - h - boff
            if px < 0 or px + w_ > alpha.shape[1] or py < 0 or py + h > alpha.shape[0]:
                info.setdefault("skipped", []).append((px, py, w_, h))
                continue
            alpha[py:py + h, px:px + w_] = np.maximum(alpha[py:py + h, px:px + w_], cov)
        a3 = alpha[..., None]
        wipe[:] = (wipe * (1 - a3) + ink_col * a3).astype(res.dtype)
        info["redrawn"].append(idx)
    if not info["redrawn"]:
        info["message"] = ("No line needed redrawing - every line already matches the typed words." if not info["missing"] else
                           "No letter shape on the page to copy for: %s. Nothing was drawn." % ", ".join(info["missing"]))
    return (back(res) if info["redrawn"] else out0), list(info["redrawn"])


def enhance_lettering(rgb: np.ndarray, strength: float = 1.0, region_override=None):
    """Make lettering readable without touching anything else. Works only inside detected lettering blocks:
    (1) blurred letters are sharpened (halo-limited), (2) letters that have bled or filled in are thinned,
    (3) letters that are too faint are darkened toward printed-ink black. Words, shapes and positions are unchanged.
    Returns (image, info dict with 'sharpen', 'thin', 'darken' amounts and the measurements)."""
    info = {"sharpen": 0.0, "thin": 0.0, "darken": 0.0}
    if strength <= 0:
        return rgb, info
    region, wt, Y, sc = find_lettering(rgb)
    if region_override is not None:                  # the person marked the caption: no need to detect it
        k_ = np.ones((_odd(max(5, 9 * sc)),) * 2, np.uint8)
        narrow = cv2.morphologyEx(Y, cv2.MORPH_CLOSE, k_) - Y
        region = region_override.astype(np.uint8)
        wt = (np.clip((narrow - 0.08) / 0.22, 0, 1) * (cv2.dilate(Y, k_) > 0.72) * region).astype(np.float32)
    ms = measure_lettering(region, wt, Y, sc) if region.any() else None
    if ms is None:
        return rgb, info
    info.update({k: round(v, 3) for k, v in ms.items()})
    soft = cv2.GaussianBlur(region.astype(np.float32), (0, 0), 2.0 * sc)[..., None]
    out = rgb
    # 1. blurred letters -> sharpen
    amt = float(np.clip((LETTER_STEEP_OK + 0.04 - ms["steep"]) / 0.14, 0, 1)) * 0.9 * strength
    if amt > 0.05:
        sig = max(0.7, 0.9 * sc)
        k3 = np.ones((3, 3), np.uint8)
        sharp = np.clip(out + amt * (out - cv2.GaussianBlur(out, (0, 0), sig)), cv2.erode(out, k3), cv2.dilate(out, k3))
        out = out + (sharp - out) * soft
        info["sharpen"] = round(amt, 2)
    # 2. bled / filled-in letters -> thin
    th = float(np.clip((ms["fill"] - LETTER_FILL_OK) / 0.15, 0, 1)) * 0.7 * strength
    if th > 0.08:
        thin, _ = thin_strokes(out, th)
        out = out + (thin - out) * soft
        info["thin"] = round(th, 2)
    # 3. faint letters -> darken the ink (the darkest pixels most, so strokes do not get wider)
    if ms["core"] > LETTER_CORE_TARGET + 0.04:
        kk = float(np.clip(LETTER_CORE_TARGET / ms["core"], 0.22, 1.0))
        kk = 1.0 - (1.0 - kk) * min(strength, 1.0)
        Y2 = (out @ LUMA).astype(np.float32)
        t = np.clip((ms["paper"] - Y2) / max(ms["paper"] - ms["core"], 1e-3), 0, 1)
        m = cv2.GaussianBlur(wt, (0, 0), 0.6) * t * t * soft[..., 0]
        out = out * (1.0 - m * (1.0 - kk))[..., None]
        info["darken"] = round(1.0 - kk, 2)
    return np.clip(out, 0, 1).astype(rgb.dtype), info


# --------------------------------------------------------------------------- #
# Fidelity guard: the result must be the same picture as the original
# --------------------------------------------------------------------------- #
FIDELITY_EDGE_MIN = 0.80     # line/lettering structure agreement
FIDELITY_TONE_MIN = 0.85     # overall light/dark layout agreement (tone fixes legitimately change this)
FIDELITY_EDGE_STRONG = 0.93  # when lines and lettering agree this well nothing has moved, ...
FIDELITY_TONE_FLOOR = 0.60   # ... and the tone check only has to rule out a gross change: white balance can reverse which of paper and a tinted panel is lighter
FIDELITY_EMPTY_LINES = 0.02   # v0.36.93: a page with less than this share of lines (strong edges; a blank endpaper 0.0001, a page with a short inscription 0.008, every golden
                              # page 0.136 and more) has no light/dark layout to compare: what the tone check saw there was the stain the cleaning removed, and it put the
                              # page back unchanged ('this image is not whitening at all', Nast 0002). Only the line check is made on such a page.
FIDELITY_LINE_STEP = 60.0     # (the edge strength, on the 1000 px grey page, that counts as a line)


def fidelity_ok(e: float, t: float, lines: float | None = None) -> bool:
    """Is the cleaned page convincingly the same picture as the original (see fidelity()). `lines` (v0.36.93): the original's share of lines
    (page_line_share); on a page with almost none the tone comparison is not made."""
    if e < FIDELITY_EDGE_MIN:
        return False
    if lines is not None and lines < FIDELITY_EMPTY_LINES:
        return True
    return t >= FIDELITY_TONE_MIN or (e >= FIDELITY_EDGE_STRONG and t >= FIDELITY_TONE_FLOOR)


def page_line_share(ref: np.ndarray) -> float:
    """v0.36.93: share of the page (outer 4% left out, as in fidelity()) with a strong edge: a line, lettering, a picture's outline."""
    y = cv2.cvtColor(ref, cv2.COLOR_RGB2GRAY)
    k = min(1.0, 1000.0 / max(y.shape))
    if k < 1:
        y = cv2.resize(y, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(y.astype(np.float32) * (255.0 if y.dtype != np.uint8 and float(y.max()) <= 1.01 else 1.0), (0, 0), 1.2)      # (v0.37.65: pure white is 1.0000001 here, and every such page counted as almost empty)
    m = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
    my, mx = int(0.04 * m.shape[0]), int(0.04 * m.shape[1])
    if m.shape[0] - 2 * my >= 32 and m.shape[1] - 2 * mx >= 32:
        m = m[my:m.shape[0] - my, mx:m.shape[1] - mx]
    return float((m > FIDELITY_LINE_STEP).mean())


def _pearson(a, b):
    a, b = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    a -= a.mean(); b -= b.mean()
    d = math.sqrt(float((a * a).sum() * (b * b).sum()))
    return 1.0 if d < 1e-9 else float((a * b).sum() / d)


def fidelity(ref: np.ndarray, out: np.ndarray):
    """Compare the cleaned page with the original (geometrically aligned).
    Returns (edge_corr, tone_corr). Cleaning may change tone, noise and edge
    crispness but must not add, move or remove anything."""
    def gray(a):
        y = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
        k = min(1.0, 1000.0 / max(y.shape))
        return cv2.resize(y, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else y

    a, b = gray(ref), gray(out)

    def grad(y):
        g = cv2.GaussianBlur(y, (0, 0), 1.2)
        return cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))

    edge = _pearson(grad(a), grad(b))
    # Band-pass: remove page-wide lighting (stain / shadow removal legitimately changes it) and compare only
    # the layout of light and dark shapes, so moved or missing content is still caught.
    def band(y):
        y = y.astype(np.float32)
        return cv2.GaussianBlur(y, (0, 0), 6) - cv2.GaussianBlur(y, (0, 0), 60)

    # The outer 4% of the page is left out of the tone comparison: scan shading and the dark rim along a scanned edge are
    # exactly what cleaning is meant to remove, and on a page with a coloured panel on tinted paper, the white balance also
    # changes how light that border is against the panel. Lines and lettering are still compared everywhere (edge above).
    A, B = band(a), band(b)
    my, mx = int(0.04 * A.shape[0]), int(0.04 * A.shape[1])
    if A.shape[0] - 2 * my >= 32 and A.shape[1] - 2 * mx >= 32:
        A, B = A[my:A.shape[0] - my, mx:A.shape[1] - mx], B[my:B.shape[0] - my, mx:B.shape[1] - mx]
    tone = _pearson(A, B)
    return edge, tone


EDGE_SMEAR_RATIO = 0.60        # v0.36.48: a page edge rebuilt from the picture's own edge (padded, or painted over) is a SMEAR: every column of its outer band is the same all the way in, yet the columns
EDGE_SMEAR_HF = 0.004          # differ sharply from their neighbours (lettering, art edges). Measured as (sharp change along the side) / (change across the band): 0.00-0.28 on the 49 test pages
                               # as cleaned (smooth gradients and real edges included), 1.26-6.2 on the pages 0.36.46 smeared (Deadpool 050, 052); and the sharp change must be at least HF


def edge_smear_stats(out: np.ndarray):
    """v0.36.48 safety net, independent of how the edge got there: for each side, how much the outer 4% band of the result looks like a SMEAR (see EDGE_SMEAR_RATIO). Returns
    {side: (std along the side of the band's mean, mean sharp change along it, mean std across the band, sharp / across)}. A smooth gradient (a shaded wall) is not a smear: its change
    along the side is slow. The first two rows are left out (a scanned edge or a frame line sits there)."""
    f = np.ascontiguousarray(out, np.float32)
    H, W = f.shape[:2]
    k = min(1.0, 1000.0 / max(H, W))
    Y = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
    if k < 1:
        Y = cv2.resize(Y, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    Y = cv2.GaussianBlur(Y, (0, 0), 0.8)
    views = {"top": Y, "bottom": Y[::-1], "left": Y.T, "right": Y.T[::-1]}
    res = {}
    for side, V in views.items():
        d = max(6, int(0.04 * V.shape[0]))
        band = V[2:2 + d]
        prof = band.mean(axis=0)
        along = float(np.std(prof))
        hf = float(np.mean(np.abs(np.diff(prof))))
        across = float(np.mean(np.std(band, axis=0)))
        res[side] = (round(along, 4), round(hf, 4), round(across, 4), round(hf / (across + 0.004), 2))
    return res


def edge_smear_sides(stats):
    """The sides of an edge_smear_stats() result that look smeared: {side: sharp / across}."""
    return {sd: v[3] for sd, v in (stats or {}).items() if v[3] >= EDGE_SMEAR_RATIO and v[1] >= EDGE_SMEAR_HF}


def _edge_luma(rgb: np.ndarray, sigma: float = 1.0, with_chroma: bool = False):
    """Luminance used to find black scan edges. A scan edge is neutral black; dark but coloured printing (a red
    band with black lettering that runs to the edge, a dark blue sky) is artwork, so coloured pixels are lifted to
    mid-grey and are never taken for black frame."""
    f = np.ascontiguousarray(rgb, dtype=np.float32)
    Y = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
    lab = cv2.cvtColor(f, cv2.COLOR_RGB2Lab)
    chroma = cv2.GaussianBlur(np.hypot(lab[..., 1], lab[..., 2]), (0, 0), 2.0)
    Y = np.where(chroma > 28.0, np.maximum(Y, 0.45), Y)
    Y = cv2.GaussianBlur(Y, (0, 0), sigma)
    return (Y, chroma) if with_chroma else Y


EDGE_GROUND_DEEP = 0.20        # v0.36.47: a side where the dark run from the edge is deeper than a scan-edge strip can be (the cap, max_frac of the page) at this share of positions or more is a
                               # BLACK GROUND (a black end page with a panel on it, 'TO BE CONTINUED' in white on black), not a strip: nothing is a scan edge there. On the real scans the share is 0.00-0.01,
                               # on the Deadpool end page 0.32-0.46 on every side; its black margins were cut, its lettering clipped and the gap padded back with a smear of the panel's edge
EDGE_GROUND_BAND = 0.65        # v0.36.47: ... and a side whose whole edge band (the cap, max_frac of the page) is at least this dark ...
EDGE_GROUND_BEHIND = 0.30      # ... AND whose 'paper' behind the dark run is itself mostly dark (at least this share of the `max_frac` page depth behind it, median over the positions that would be
                               # cut) is a black ground with white lettering on it, not a strip in front of paper. The Deadpool end page has a ~90 px black margin and a line of white
                               # lettering right behind it: band 0.85, behind 0.70; real strips measure band 0.06-0.45, behind 0.00-0.24 (one scan, Funny Pages 0033 top, is 0.73 / 0.81 and is held)
EDGE_RUN_MAX_CHROMA = 18.0     # a scanner's black edge is grey: dark coloured print at the page border (dark green art up to a white title) is not a scan edge (v0.36.36)


def _edge_runs(Y: np.ndarray, thr: float = 0.30, max_frac: float = 0.08, look: int = 8, C=None):
    """For each side: view of the image (depth runs away from that side), the length of the dark run that starts
    at the image edge, and whether blank paper lies directly behind it (so it is a scan edge, not artwork)."""
    views = {"top": Y, "bottom": Y[::-1], "left": Y.T, "right": Y.T[::-1]}
    cviews = None if C is None else {"top": C, "bottom": C[::-1], "left": C.T, "right": C.T[::-1]}
    out = {}
    for side, A in views.items():
        L, n = A.shape
        lim = int(max_frac * L)
        dark = A[:lim + look] < thr
        run = np.minimum(np.where(dark.all(0), lim + look, dark.argmin(0)), lim)
        ok = np.zeros(n, bool)
        for p in np.nonzero((run >= 1) & (run < lim))[0]:
            k = int(run[p])
            ok[p] = float(np.median(A[k + 1:k + 1 + look, p])) > 0.55
            if ok[p] and cviews is not None:        # what lies behind a scan edge is blank paper; strongly coloured print (yellow lettering) is art
                ok[p] = float(np.median(cviews[side][k + 1:k + 1 + look, p])) < 40.0
                if ok[p] and k >= 2:                # ... and the scan edge itself is black / grey: a dark GREEN or BLUE run in front of white lettering is art (v0.36.36)
                    ok[p] = float(np.median(cviews[side][:k, p])) < EDGE_RUN_MAX_CHROMA
        if float((run >= lim).mean()) >= EDGE_GROUND_DEEP:      # black ground, not a strip (v0.36.47)
            ok[:] = False
        else:
            use = ok & (run >= 2)
            if use.any() and float(dark[:lim].mean()) >= EDGE_GROUND_BAND:
                cs = (A[:2 * lim + look] < thr).cumsum(0, dtype=np.int32)    # per position: the share of dark rows in the `lim` rows right behind the dark run
                ks = np.minimum(run[use].astype(np.int64), cs.shape[0] - 2)
                ends = np.minimum(ks + lim, cs.shape[0] - 1)
                behind = (cs[ends, np.nonzero(use)[0]] - cs[ks, np.nonzero(use)[0]]) / np.maximum(ends - ks, 1)
                if float(np.median(behind)) >= EDGE_GROUND_BEHIND:  # lettering on a black ground (v0.36.47)
                    ok[:] = False
        out[side] = (A, run.astype(np.int32), ok)
    return out


def edge_run_mask(rgb: np.ndarray, sides=None):
    """Mask of the black scan-edge pixels (dark runs from the image edge with paper right behind them). `sides`, if given,
    limits it to those sides."""
    H, W = rgb.shape[:2]
    Y, C = _edge_luma(rgb, 1.0, True)
    m = np.zeros((H, W), np.uint8)
    for side, (A, run, ok) in _edge_runs(Y, C=C).items():
        if sides is not None and side not in sides:
            continue
        mm = np.zeros(A.shape, np.uint8)
        for p in np.nonzero(ok & (run >= 2))[0]:
            mm[:run[p] + 1, p] = 1
        if side == "top": m |= mm
        elif side == "bottom": m |= mm[::-1]
        elif side == "left": m |= mm.T
        else: m |= mm[::-1].T
    return m


SHADOW_MIN_GRADIENT = 0.03      # ... and must fade: its last peeled row is at least this much lighter than its first (a flat ground does not fade)
SHADOW_EDGE_MAX = 0.58          # ... and its outermost rows must be at least this dark (luma 0..1)
SHADOW_MAX_CHROMA = 16.0        # ... and must be grey (median Lab chroma at most this): dark green / blue printed art at the page edge is not a shadow (v0.36.36)
SHADOW_MIN_STEP = 0.04          # the soft-shadow rows at a scan edge must be at least this much darker (luma 0..1) than the rows right behind them
HOLD_ART = "art/masthead guardrail"
HOLD_CAP = "max trim cap"
HOLD_BORDER = "border/contrast guardrail"
HOLD_LINE = "no demarcation line guardrail"
STRIP_EDGE_MIN = 0.50            # v0.36.41: back to 0.50 (0.36.40 had 0.42, which cut a pale strip with no clear line to go by); v0.36.39: a margin that is only 'pale strip' (no line, no dark edge) is cut only if the picture starts along ONE straight line: at least this share of
                                 # positions along the side meet the first printed / inked pixel within a few px of the cut (a printed border, a masthead band, the page edge itself)


def trim_scan_edges(rgb: np.ndarray, min_cover: float = 0.50, cover: bool = False, info: dict = None):
    """Black strips left by the scanner or slide mount along a side of the page are not part of the page: crop
    them away. A side is trimmed only if a dark run starting at the image edge, with blank paper just inside it,
    runs along at least half of that side. The cut is the strip's typical depth (a deep torn corner is left to be
    filled with paper instead) and is reduced until the band removed holds nothing but black and blank paper, so
    no artwork is ever cut. Returns (image, (left, top, right, bottom) pixels cut, {side: slope degrees}).
    On a cover (printed to the edge) the soft-shadow peel below only runs on a side where a scan edge was really found,
    so dark printed art at the border is never peeled away. `info`, if given, receives {side: guardrail name} for a side
    where something dark at the edge was found but held back."""
    H, W = rgb.shape[:2]
    Y, C = _edge_luma(rgb, 1.0, True)
    cut, slopes = {}, {}
    held = {}
    for side, (A, run, ok) in _edge_runs(Y, C=C).items():
        n = A.shape[1]
        use = ok & (run >= 2)
        if use.sum() < min_cover * n:
            if (run >= 2).mean() >= 0.25:                  # a lot of dark at this edge, but not a scan edge with paper behind it
                held[side] = HOLD_ART
            continue
        depth = int(math.ceil(float(np.percentile(run[use], 50)))) + 2
        while depth > 0:                                   # the band removed must hold no ink
            band = A[:depth]
            ink = (band >= 0.30) & (band < 0.62)           # neither black scan edge nor blank paper
            if float(ink.mean()) <= 0.004:
                break
            depth -= 1
        if depth < 2:
            held[side] = HOLD_ART
            continue
        cut[side] = depth
        pts = np.stack([np.nonzero(use)[0], run[use]], 1).astype(np.float32)
        vx, vy, _a, _b = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        slopes[side] = math.degrees(math.atan2(vy, vx))
    l, t, r, b = cut.get("left", 0), cut.get("top", 0), cut.get("right", 0), cut.get("bottom", 0)
    if W - l - r < 0.6 * W or H - t - b < 0.6 * H:
        if info is not None:
            info.update({k: HOLD_ART for k in cut})
        return rgb, (0, 0, 0, 0), {}
    out = rgb[t:H - b, l:W - r]
    # soft shadow rows: the last rows of a scan edge fade from black to paper; peel off outer rows that are
    # dark / shaded along most of their length
    h2, w2 = out.shape[:2]
    Y2 = cv2.cvtColor(out, cv2.COLOR_RGB2GRAY)
    lab2 = cv2.cvtColor(np.ascontiguousarray(out, dtype=np.float32), cv2.COLOR_RGB2Lab)
    C2 = cv2.GaussianBlur(np.hypot(lab2[..., 1], lab2[..., 2]), (0, 0), 2.0)
    YR = Y2                                                 # (the luma as it is, for judging what lies behind a shadow)
    Y2 = np.where(C2 > 28.0, 1.0, Y2)                       # coloured print is art, not shadow
    soft = {}
    for side, A, CA, YA in (("top", Y2, C2, YR), ("bottom", Y2[::-1], C2[::-1], YR[::-1]), ("left", Y2.T, C2.T, YR.T), ("right", Y2.T[::-1], C2.T[::-1], YR.T[::-1])):
        def peel(limit):
            k = 0
            while k < limit and float((A[k] < 0.65).mean()) > 0.6:
                k += 1
            return k
        k = peel(int(0.03 * max(h2, w2)) + 2)
        if k > int(0.012 * max(h2, w2)) + 2 and float(np.median(A[k:k + 8])) < 0.6:
            k = peel(int(0.012 * max(h2, w2)) + 2)          # a wide dark band with no paper behind it: not a scan edge
        if k and (float(np.median(A[:k])) > float(np.median(A[k:k + 8])) - SHADOW_MIN_STEP or float(np.median(A[:min(k, 3)])) > SHADOW_EDGE_MAX
                  or (k > 4 and float(np.median(A[k - 1])) - float(np.median(A[0])) < SHADOW_MIN_GRADIENT)):
            k = 0                                           # a shadow is darker than what lies behind it and really dark at the very edge: a flat grey ground (a graphic's background) is neither
        if k > 0 and side not in cut and float(np.median(CA[:k])) > SHADOW_MAX_CHROMA:
            # v0.36.36: a scanner's shadow is grey, or on TINTED paper as tinted as that paper. Dark COLOURED rows in front of anything else (dark green / blue art printed to the
            # page edge, the coloured print behind them counted as bright paper) are art: 78 px of a full-bleed page were cut and painted over (2000 AD 'Night Zoom').
            _bc, _bl = float(np.median(CA[k:k + 8])), float(np.median(YA[k:k + 8]))
            if not (_bl > 0.55 and SHADOW_MAX_CHROMA <= _bc < 40.0 and float(np.median(CA[:k])) <= _bc + 3.0):
                held[side] = HOLD_ART
                k = 0
        if cover and side not in cut and k > 0:             # printed to the edge: dark rows are art unless the edge is uniform scanner black
            if float((A[0] < 0.09).mean()) < 0.85 or float((A[min(1, len(A) - 1)] < 0.09).mean()) < 0.85:
                held[side] = HOLD_ART
                k = 0
        soft[side] = k
    if any(soft.values()):
        l += soft["left"]; r += soft["right"]; t += soft["top"]; b += soft["bottom"]
        out = rgb[t:H - b, l:W - r]
    if info is not None:
        info.update({k: v for k, v in held.items() if not {"left": l, "top": t, "right": r, "bottom": b}[k]})
    if not any((l, t, r, b)):
        return rgb, (0, 0, 0, 0), {}
    return np.ascontiguousarray(out), (l, t, r, b), slopes


def _paper_rows(z2m: np.ndarray, ok2: np.ndarray, tol: float = 10.0) -> np.ndarray:
    """Rows (along a page side) whose colour just behind a cut can stand in for paper: the row must be uniform AND close in lightness to
    the typical paper there. A staple, a dark hinge remnant or a stain that happens to sit right behind the cut is uniform too, but it is
    not paper, and used as the reference it paints a grey smear over the whole strip."""
    if int(ok2.sum()) < 8:
        return ok2
    Lm = float(np.median(z2m[ok2, 0]))
    return ok2 & (np.abs(z2m[:, 0] - Lm) < tol)


BED_INSIDE_MIN_L = 52.0       # v0.36.45: what lies just inside a pale strip must be light enough to be PAPER (Lab L). Dark art there (a night-sky panel starting 10 px
                              # from the page edge: L 33-40) means the pale strip is the page's own paper margin, and cutting it took 2 px of picture and padded the gap
                              # with a smear of the picture's edge ('left side of the image is garbled', BSG Special Edition 05)


def trim_bed_edges(rgb: np.ndarray, max_frac: float = 0.035, min_cover: float = 0.5, info=None):
    """A strip of pale, neutral scanner bed (white or blue-grey, not black) along a side of a toned page is not part of the page:
    crop it away. The black-edge trim does not see it, and once the paper is whitened the bed matches the paper and only a thin dark /
    blue fringe is left, so it has to be cut on the scan. A side is cut only when ALL of these hold: a bright, neutral run starts at the
    image edge on at least half of the side, it is thin (the cut never exceeds `max_frac` of the page), and the toned paper just
    inside it differs clearly from the bed AND is itself light enough to be paper, not dark picture (a pale margin next to a white bed, or next to a dark panel, is left alone: that is just paper). The cut is the
    85th-percentile depth of the bed (never more than 8 px beyond its median, so a missing corner does not decide it) plus 2 px,
    so no printed page is ever cut.
    Returns (image, (left, top, right, bottom) pixels cut)."""
    H, W = rgb.shape[:2]
    if min(H, W) < 200 or rgb.ndim != 3 or rgb.shape[2] != 3:
        return rgb, (0, 0, 0, 0)
    cap = max(4, int(max_frac * min(H, W)))
    D = cap + 20
    f = np.ascontiguousarray(rgb, dtype=np.float32)
    views = {"left": lambda a: a[:, :D].transpose(1, 0, 2), "right": lambda a: a[:, W - D:][:, ::-1].transpose(1, 0, 2),
             "top": lambda a: a[:D], "bottom": lambda a: a[H - D:][::-1]}
    cut = {}
    for side, view in views.items():
        strip = np.ascontiguousarray(view(f))
        lab = cv2.cvtColor(strip, cv2.COLOR_RGB2Lab)
        n = lab.shape[1]
        win = 15
        L = cv2.blur(lab[..., 0], (win, 1))
        C = cv2.blur(np.hypot(lab[..., 1], lab[..., 2]), (win, 1))
        bed = (L >= 80.0) & (C <= 14.0)
        first_not = np.argmin(bed, axis=0)                       # first depth that is not bed, per line
        first_not = np.where(bed.all(axis=0), D, first_not)
        has = first_not >= 2
        if has.mean() < min_cover:
            continue
        depth = first_not[has]
        if float(np.median(depth)) > 0.6 * cap or float(np.percentile(depth, 90)) >= D - 2:   # bright all the way in: a white margin, not a bed
            continue
        c = int(math.ceil(min(float(np.percentile(depth, 85)), float(np.median(depth)) + 8.0))) + 2      # (a missing corner is not the edge)
        if c > cap:
            continue
        inside = lab[c:c + 16]                                    # the page just behind the cut
        if inside.shape[0] < 8:
            continue
        mi = np.median(inside.reshape(-1, 3), axis=0)
        mb = np.median(lab[0:2].reshape(-1, 3), axis=0)
        dE = float(np.sqrt(((mi - mb) ** 2).sum()))
        art = float(np.mean(np.hypot(inside[..., 1], inside[..., 2]) > 58.0))
        if dE < 18.0 or mi[0] > 82.0 or mi[0] < BED_INSIDE_MIN_L or art > 0.05 or float(np.std(inside[..., 0])) > 22.0:
            if info is not None and mi[0] < BED_INSIDE_MIN_L and dE >= 18.0 and mi[0] <= 82.0 and art <= 0.05 and float(np.std(inside[..., 0])) <= 22.0:
                info["floor"] = info.get("floor", []) + [side]        # a pale strip that would have been cut but for the floor: paper margin in front of dark art
            continue
        cut[side] = c
    l, t, r, b = cut.get("left", 0), cut.get("top", 0), cut.get("right", 0), cut.get("bottom", 0)
    if not (l or t or r or b) or W - l - r < 0.6 * W or H - t - b < 0.6 * H:
        return rgb, (0, 0, 0, 0)
    return np.ascontiguousarray(rgb[t:H - b, l:W - r]), (l, t, r, b)


def _paint_strip(Lv, Ov, cut, along, feather=3):
    """Paint the strip [0, cut) of one side with the paper colour found right behind it. `cut` is one depth (px) or, v0.36.43, an array with one depth per position along the
    side (a slanted line is cut only where it is). Returns False when no paper reference could be found (nothing is painted)."""
    cutv = np.asarray(cut)
    cmax = int(cutv.max()) if cutv.ndim else int(cutv)
    if cmax < 1:
        return False
    z2 = Lv[cmax:cmax + 10]
    z2m = np.median(z2, axis=0)
    uni = (z2[..., 0].std(axis=0) < 5.0) & (np.hypot(z2m[:, 1], z2m[:, 2]) < 42.0)
    ok2 = _paper_rows(z2m, uni)
    if uni.mean() < 0.5 or ok2.mean() < 0.3:            # (rows that are uniform but dark are filled in from the paper rows around them)
        return False
    Pr = cv2.cvtColor(along(z2m, ok2, 40).reshape(-1, 1, 3).astype(np.float32), cv2.COLOR_Lab2RGB).reshape(-1, 3)
    dd = np.arange(cmax + feather, dtype=np.float32)[:, None]
    cv = cutv.astype(np.float32)[None, :] if cutv.ndim else float(cutv)
    a = np.clip((cv + feather - dd) / float(feather), 0, 1)
    seg = Ov[:cmax + feather]
    seg[...] = seg * (1 - a[..., None]) + Pr[None, :, :] * a[..., None]
    return True


LINE_MIN_SHARE = 0.30         # a thin dark line beyond the damaged rim must run along at least this share of the side
LINE_MIN_DL = 8.0             # ... be at least this much darker (Lab L) than the paper on both its sides
LINE_MAX_REACH = 0.045        # ... and lie no farther than this share of the page from the edge


def _line_beyond(Lv: np.ndarray, cut: int, D: int, m: int):
    """v0.36.39: 'there is a line down the left side. This could have been used to trim the image.' A damaged rim is cut at its own depth, but a thin dark line (a crease, the
    page's edge) just beyond it, with plain paper behind it, belongs to the rim too: it is the line where the page really ends. Returns the cut (px) that takes in such a
    line, or 0. `Lv` is the Lab view (depth, along the side, 3), `cut` the rim's depth, `D` the depth measured. Never a coloured line, never one that has art in front of it."""
    reach = min(int(LINE_MAX_REACH * m), D - 6)
    if reach <= cut + 3:
        return 0
    L = Lv[:reach + 6, :, 0]
    n = L.shape[1]
    best, bd = 0.0, 0
    for d in range(cut + 1, reach):
        a, b = L[d - 4], L[d + 4]
        dark = L[d] < np.minimum(a, b) - LINE_MIN_DL
        sc = float(dark.mean())
        if sc > best:
            best, bd = sc, d
    if best < LINE_MIN_SHARE:
        return 0
    zone = Lv[cut:bd + 3]
    if float((np.hypot(zone[..., 1], zone[..., 2]) > 55).mean()) > 0.02:      # coloured print in front of the line: art
        return 0
    beyond = Lv[bd + 4:bd + 12, :, 0]
    if beyond.shape[0] < 4 or float(np.median(beyond.std(axis=0))) > 4.5:     # paper must follow it
        return 0
    return bd + 3


SLANT_MIN_SHARE = 0.30        # v0.36.43: a slanted edge line must be seen along at least this share of the side ...
SLANT_GAIN = 1.5              # ... and be this many times more of the side than any straight line at the same depth (a printed frame is straight)
SLANT_MAX_REACH = 0.06        # ... and lie no farther than this share of the page from the edge at its deepest
SLANT_MIN_DL = 6.0            # (a faded stretch of the line still counts down to this contrast)
SLANT_PAPER_STD = 2.5         # ... and the page behind it (the 8 rows beyond) must be plain paper: its spread along the side no more than this (the 0.36.43 first limit, 4.5, let the printed frame of s04 through: art with flat colour is 4.4)


def _slant_line(Lv: np.ndarray, D: int, m: int, tan_a: float):
    """v0.36.43: 'when rotated, left an artifact line in the top left'. The dark line at the edge of a scan (the page's own edge, a crease, the scanner lid) is turned with the page
    when it is straightened, so it ends up SLANTED by the rotation angle: no single cut depth reaches all of it and a straight cut leaves its far end behind. The strip is sheared
    by tan(angle) (a little more and less, both ways) and the line is looked for again; it must run along at least SLANT_MIN_SHARE of the side, be clearly more of the side than a
    straight line is, have plain paper behind it and no ink or coloured print in front of it. Returns (cut per position along the side in px or 0, first row, last row) or None."""
    n = Lv.shape[1]
    reach = min(int(SLANT_MAX_REACH * m), D - 6)
    if abs(tan_a) < 0.004 or reach < 14 or n < 200:
        return None
    L0 = np.ascontiguousarray(Lv[:D + int(abs(tan_a) * n) + 8].astype(np.float32))

    def shear(k):
        M = np.array([[1.0, 0.0, 0.0], [k, 1.0, 0.0]], np.float32)
        return cv2.warpAffine(L0, M, (n, D), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)

    def best_line(S, lo, hi):
        L = S[..., 0]
        best, bd = 0.0, 0
        for d in range(lo, hi):
            dark = L[d] < np.minimum(L[d - 4], L[d + 4]) - LINE_MIN_DL
            sc = float(dark.mean())
            if sc > best:
                best, bd = sc, d
        return best, bd

    lo, hi = 5, reach
    base_best, _ = best_line(L0[:D], lo, hi)
    cands = []
    for sgn in (1.0, -1.0):
        for sc_ in (0.9, 0.95, 1.0, 1.05, 1.1):
            k = sgn * sc_ * abs(tan_a)
            S = shear(k)
            b, d = best_line(S, lo, hi)
            cands.append((b, d, k, S))
    if not cands:
        return None
    b, bd, k, S = max(cands, key=lambda t: t[0])
    if b < SLANT_MIN_SHARE or b < SLANT_GAIN * base_best:
        return None
    L = S[..., 0]
    front = S[:max(1, bd - 3)]
    if float((np.hypot(front[..., 1], front[..., 2]) > 55).mean()) > 0.02 or float((front[..., 0] < 40).mean()) > 0.03:     # print / ink in front of the line: art
        return None
    beyond = L[bd + 4:bd + 12]
    if beyond.shape[0] < 4 or float(np.median(beyond.std(axis=0))) > SLANT_PAPER_STD or float(np.median(beyond)) < 55.0:       # paper must follow it
        return None
    seg = L[bd:bd + 4].min(axis=0) < np.minimum(L[bd - 4], L[bd + 8]) - SLANT_MIN_DL
    blk = 32
    nb = (n + blk - 1) // blk
    share = np.array([seg[i * blk:(i + 1) * blk].mean() for i in range(nb)])
    on = share >= 0.5
    if on.sum() * blk < SLANT_MIN_SHARE * 0.6 * n:
        return None
    on = on | np.r_[on[1:], False] & np.r_[False, on[:-1]]                       # (a single missing block inside the line is part of it)
    on = np.repeat(on, blk)[:n]
    ext = cv2.dilate(on.astype(np.uint8).reshape(1, -1), np.ones((1, 2 * (blk // 2) + 1), np.uint8)).reshape(-1).astype(bool)
    prof = np.median(L[:, on], axis=1)
    c = bd - 2 + int(np.argmin(prof[bd - 2:bd + 6]))                              # the line's own centre (the first depth that passed may be its upper edge)
    cut = np.where(ext, np.rint(c + k * np.arange(n) + 5), 0).astype(np.int32)
    cut = np.clip(cut, 0, D - 4)
    idx = np.nonzero(cut > 0)[0]
    if idx.size == 0:
        return None
    if int(cut.max()) > reach + 4:                                                 # the far end of a slanted line must also be within reach (s04: the printed frame, 6 - 7% in, ran 82 -> 95 px)
        return None
    return cut, int(idx[0]), int(idx[-1])


REBUILD_REF_MAX_DROP = 32.0   # v0.36.47: the 'paper' behind a side's rim must be no more than this much darker (Lab L) than the lightest side's paper. Real pages: every side within 25 (the lowest,
                              # a splash page's bottom, is 25 below its right margin). Deadpool 124: the tan wall and brown floor along the right and bottom (L 52 / 48) against the tan margin at the left (L 90):
                              # 38 and 42 below. That art was painted over as a 'damaged rim', clipping 'ME.' and 'THE END'


REBUILD_FRAME_SHARE = 0.30      # v0.37.24: a cut that would reach a printed frame line (a dark line after clean paper) along this share of the side: the side is left alone


def _frame_line_depth(Lv: np.ndarray, maxd: int, light_run: int = 12, dark_L: float = 45.0, light_L: float = 62.0, art_de: float = 10.0) -> np.ndarray:
    """v0.37.24: for each position along a side (Lv: depth x positions x Lab, depth 0 at the page edge), the depth of the first dark printed line that comes after at least
    `light_run` px of light paper AND has something else than that paper right behind it (art: a pale sky, a wall) - a panel frame. A dark scan edge has no paper before it; a
    spine fold or a crease has the same paper behind it, so neither counts. Positions with none get a large value. Judged on a 9-position average along the side, so lettering and
    specks do not count."""
    d = min(int(maxd) + 14, Lv.shape[0])
    Lab = cv2.blur(np.ascontiguousarray(Lv[:d], dtype=np.float32), (9, 1))
    L = Lab[..., 0]
    light, dark = L > light_L, L < dark_L
    n = L.shape[1]
    big = 10 ** 6
    out = np.full(n, big, np.int32)
    run = np.zeros(n, np.int32)
    seen = np.zeros(n, bool)
    for r in range(min(int(maxd), d)):
        run = np.where(light[r], run + 1, 0)
        seen |= run >= light_run
        hit = seen & dark[r] & (out == big)
        out[hit] = r
    k = np.nonzero(out < big)[0]
    if k.size:
        cs = np.concatenate([np.zeros((1, n, 3), np.float32), np.cumsum(Lab, axis=0)], 0)
        r = out[k]
        b0, b1 = np.maximum(0, r - light_run), np.maximum(1, r - 2)
        a0, a1 = np.minimum(d - 1, r + 4), np.minimum(d, r + 12)
        before = (cs[b1, k] - cs[b0, k]) / np.maximum(1, b1 - b0)[:, None]
        after = (cs[a1, k] - cs[a0, k]) / np.maximum(1, a1 - a0)[:, None]
        same = (np.hypot(after[:, 1] - before[:, 1], after[:, 2] - before[:, 2]) < art_de) | (a1 - a0 < 4)   # (colour, not lightness: a worn edge is lighter)
        out[k[same]] = big                                  # the same paper behind the line: a fold or a crease, not a frame
    return out


BANNER_EDGE = 0.05             # v0.37.24 website footer banner: this share of the width at each end of every banner row is black ...
BANNER_MIN = 0.012             # ... the banner is this share of the page height at least ...
BANNER_MAX = 0.08              # ... and at most this
BANNER_EDGE_TIGHT = 0.015      # v0.37.26: ... or this share, when the row is black and white only (BANNER_BW of it) - the writing can run close to the ends
BANNER_BW = 0.75
BANNER_ROW_DARK = 0.20         # v0.37.45: this share of a row with writing in it is black at least (was 0.35: big bold letters fill 65% of the row through their middle)
BANNER_DARK = 45               # 'black' (grey 0..255)
BANNER_PURE = 12               # the banner's black is a computer's black (0..12), not printed ink (a scanned black is 15 or more)
BANNER_SKIP = 2                # v0.37.30: up to this many rows in a row that are greyer (the soft bottom edge of JPEG letters) do not end the banner


# --------------------------------------------------------------------------- #
# v0.37.47: typing put over a scan (a library's or website's lines), and the Internet Archive's see-through building
# --------------------------------------------------------------------------- #
TYPING_TOL = 20                 # how far (0-255, any channel) a letter's core may be from the typing's one colour
TYPING_MAX_PATCHES = 60000      # past this the rest is filled plainly (a box drawn round a whole page of text must not run for ever)
IA_GREY = 125.0                 # the Internet Archive's grey (its letters are solid, its building is a tint of about 10 %)
_UNTYPE_CACHE = collections.OrderedDict()      # the last few pages' results: a page cleaned again does not find and fill the same letters again
_UNTYPE_LOCK = threading.Lock()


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


ART_CROSS_MIN, ART_CROSS_SHARE = 3, 0.30     # v0.37.48: at least this many drawn marks, along this share of a side, run from its edge strip into the page: art printed to the edge


def art_crosses(Lv: np.ndarray, cut: int):
    """v0.37.48: (number, share of the side's 24 stretches) of drawn marks that run unbroken from inside the strip of `cut` pixels to well past it. A torn,
    shaded or stained strip ends where the paper begins; a drawing goes on. `Lv` is the page in Lab with this side on top."""
    d = max(10, cut // 2)
    if cut < 3 or Lv.shape[0] < cut + d + 4:
        return 0, 0.0
    b = Lv[:cut + d]
    g = cv2.GaussianBlur(b, (0, 0), 12)
    m = ((b[..., 0] - g[..., 0] < -4) | (np.hypot(b[..., 1] - g[..., 1], b[..., 2] - g[..., 2]) > 5)).astype(np.uint8)[max(0, cut - d):]
    n, l, st, _c = cv2.connectedComponentsWithStats(m, connectivity=8)
    h, w = l.shape
    k, hit = 0, np.zeros(24, bool)
    for i in range(1, n):
        x, y, ww, hh, _a = st[i]
        if y == 0 and hh >= h:
            k += 1
            xs = np.nonzero((l[:, x:x + ww] == i).any(axis=0))[0] + x
            hit[np.unique(xs * 24 // w)] = True
    return k, float(hit.mean())


def lettering_at_sides(lab: np.ndarray, depth: int) -> dict:
    """v0.37.48: {side: pixels from that edge to the nearest printed lettering}, for the sides whose outer `depth` pixels hold any. Lettering = dark, even strokes standing on a line."""
    H, W = lab.shape[:2]
    near = ((lab[..., 0] < 45) & (np.hypot(lab[..., 1], lab[..., 2]) < 25)).astype(np.uint8)
    _l, st, ids, _rows = _letters_of(near, max(7, int(0.004 * H)), max(12, int(0.05 * H)))
    out = {}
    for i in ids:
        x, y, w, h = (int(v) for v in st[i][:4])
        for side, a in (("left", x), ("top", y), ("right", W - x - w), ("bottom", H - y - h)):
            if a < depth:
                out[side] = min(a, out.get(side, depth))
    return out


def rebuild_sides(rgb: np.ndarray, fracs=(0.07, 0.05, 0.035, 0.025), max_px: int = 110, dL_tol: float = 6.0,
                  dab_tol: float = 8.0, win: int = 31, dens_min: float = 0.4, cuts_in=None, angle=None, lines_out=None, lines_in=None, kept_out=None):
    """Rebuild a damaged outer rim of the page as plain paper. Torn, shaded or hinge / staple strips, a dark edge line or
    a sliver of scanner bed along a side are not part of the printed page, and left in they turn into black or rust
    lines when the paper is whitened. For each side the strip along the page edge that differs from the blank paper just
    inside it is measured (in Lab, over windows of `win` pixels, so stains and specks do not count); when it runs along
    at least 10% of the side, ONE straight cut is made at its 95th-percentile depth and the strip is replaced by the
    paper colour found right behind the cut (smoothed along the side, 3 px feather). Never touched: anything deeper than
    the strip, a side whose margin is not blank paper (art or lettering close to the edge), and strongly coloured print.
    `cuts_in` ({side: pixels}, from an earlier call on the finished page) skips the measuring and cuts the same strips,
    so the pictures kept beside the page (before enrichment, before deep black) get the same edge.
    v0.36.43: `angle` (degrees the page was straightened by) lets a SLANTED edge line be found and cut along its own track (`_slant_line`); the cut it made, one depth per position
    along the side, is put in `lines_out` ({side: array}) and handed back as `lines_in` for the pictures kept beside the page.
    v0.37.48: a side where the drawing goes on past the strip is left alone (its name goes in the list `kept_out`), and a cut stops short of printed lettering.
    Returns (image, share of the page replaced, {side: cut pixels}); the pixels of a side with a slanted line are the deepest cut made on it."""
    f = np.ascontiguousarray(rgb, dtype=np.float32)
    H, W = f.shape[:2]
    if min(H, W) < 200:
        return rgb, 0.0, {}
    lab = cv2.cvtColor(cv2.GaussianBlur(f, (0, 0), 1.0), cv2.COLOR_RGB2Lab)
    out = f.copy()
    cuts = {}
    views = {"left": lambda a: a.transpose(1, 0, 2), "right": lambda a: a.transpose(1, 0, 2)[::-1],
             "top": lambda a: a, "bottom": lambda a: a[::-1]}

    def paper_ref(Lv, d, r):
        zone = Lv[d:d + r]
        zmed = np.median(zone, axis=0)
        ok = (zone[..., 0].std(axis=0) < 4.0) & (np.hypot(zmed[:, 1], zmed[:, 2]) < 42.0) & (zmed[:, 0] > 35.0)
        return zmed, ok

    def along(vals, ok, sigma):                           # fill the gaps along the side, then smooth
        idx = np.nonzero(ok)[0]
        n = len(ok)
        v = np.stack([np.interp(np.arange(n), idx, vals[idx, c]) for c in range(3)], 1).astype(np.float32)
        return cv2.GaussianBlur(v.reshape(-1, 1, 3), (1, 0), 0, sigmaY=sigma).reshape(-1, 3)

    slants = {}                                           # v0.36.43: {side: (cut per position, first, last)} for a slanted edge line
    ref_L = {}                                            # v0.36.47: {side: lightness of the paper reference behind it}
    tasks = []                                            # (side, Lv, Ov, cut): painted after every side is measured (a printed frame is told from a damaged edge by the opposite side)
    lines = {}
    for side, view in views.items():
        Lv, Ov = view(lab), view(out)
        depth_len, n = Lv.shape[:2]
        if cuts_in is not None:
            cut = int(cuts_in.get(side, 0))
            arr = (lines_in or {}).get(side)
            if arr is not None and len(arr) == n:                    # the slanted cut of the page itself
                if depth_len < int(np.max(arr)) + 12 or int(np.max(arr)) < 3:
                    continue
                if _paint_strip(Lv, Ov, arr, along):
                    cuts[side] = int(np.max(arr))
                continue
            if cut < 3 or depth_len < cut + 12:
                continue
            if _paint_strip(Lv, Ov, cut, along):
                cuts[side] = cut
            continue
        if angle is not None and abs(angle) >= 0.3:       # v0.36.43: a slanted line at the page edge (found whether or not the strip next to it is damaged)
            try:
                sl = _slant_line(Lv, int(min(max_px, max(8, round(fracs[0] * min(H, W))))), min(H, W), math.tan(math.radians(angle)))
            except Exception:
                sl = None
            if sl is not None:
                slants[side] = sl
        D = None
        for fr in fracs:                                  # the margin may be narrow on one side: try shallower bands
            d_try = int(min(max_px, max(8, round(fr * min(H, W)))))
            r_try = max(12, d_try // 3)
            if depth_len < d_try + r_try + 8:
                continue
            zmed, ok = paper_ref(Lv, d_try, r_try)
            if ok.mean() >= 0.6:
                D, R = d_try, r_try
                break
        if D is None:
            continue
        ref_L[side] = float(np.median(zmed[ok, 0]))
        P = along(zmed, ok, 18)
        band = Lv[:D]
        dL = band[..., 0] - P[None, :, 0]
        dab = np.hypot(band[..., 1] - P[None, :, 1], band[..., 2] - P[None, :, 2])
        dev = ((np.abs(dL) > dL_tol) | (dab > dab_tol)).astype(np.float32)
        dens = cv2.blur(dev, (win, 1))                    # share of deviating pixels around each position, per depth
        art = cv2.blur((np.hypot(band[..., 1], band[..., 2]) > 55).astype(np.float32), (win, 1))
        low = dens < dens_min
        # v0.36.39: a rotation wedge is now filled with paper (not the old tan / grey), so the damaged strip of a straightened page may START a little in from the edge:
        # the leading paper rows (up to 3% of the short side) are skipped for a column when the strip begins right after them.
        lead_max = min(max(4, int(0.03 * min(H, W))), D - 8)
        hi = dens[:lead_max] >= 0.5
        lead = np.where(hi.any(axis=0), hi.argmax(axis=0), 0)
        low = low & (np.arange(D)[:, None] >= lead[None, :])
        run = low[:-3] & low[1:-2] & low[2:-1] & low[3:]  # first depth where the strip has clearly ended (4 px in a row)
        k = np.argmax(run, axis=0)
        valid = run.any(axis=0) & (k < D - 3) & (hi.any(axis=0) | (dens[0] >= 0.5))
        k = np.where(valid, k, 0)
        cum = np.maximum.accumulate(art, axis=0)          # strongly coloured print inside the strip: that is art
        valid &= cum[np.minimum(k, D - 1), np.arange(n)] <= 0.15
        pos = k[valid]
        if pos.size < 0.10 * n:                           # hardly any of the side is damaged: leave it
            continue
        cut = int(np.ceil(np.percentile(pos, 95))) + 3
        if cut >= D - 2 or cut < 3:
            continue
        cut_hi = int(np.ceil(np.percentile(pos, 99.5))) + 3      # a staple / hinge remnant a little deeper than the strip is part of it:
        if cut < cut_hi <= cut + max(20, int(0.4 * cut)) and cut_hi < D - 2:   # reach it too (only a little further, and only if paper follows)
            z2h = Lv[cut_hi:cut_hi + 10]
            z2hm = np.median(z2h, axis=0)
            uni_h = (z2h[..., 0].std(axis=0) < 5.0) & (np.hypot(z2hm[:, 1], z2hm[:, 2]) < 42.0)
            if uni_h.mean() >= 0.6 and _paper_rows(z2hm, uni_h).mean() >= 0.35:
                cut = cut_hi
        fl = _frame_line_depth(Lv, cut + 4)                 # v0.37.24 (sample 16: a cream margin measured against the pale sky inside the frame was all 'damaged'):
        if (fl < cut + 4).mean() >= REBUILD_FRAME_SHARE:   # a cut that reaches a printed frame line after clean paper was measured against the art, not the
            continue                                       # paper: the side is left as it is (its paper reference lay inside the frame)
        ln = _line_beyond(Lv, cut, D, min(H, W))
        if ln:
            lines[side] = ln
        tasks.append((side, Lv, Ov, cut))
    opp = {"left": "right", "right": "left", "top": "bottom", "bottom": "top"}
    tried = set()
    words = {}
    if tasks:
        try:
            words = lettering_at_sides(lab, max(t[3] for t in tasks) + 2 * max_px)
        except Exception:
            words = {}
    dark_ground = {sd for sd, v in ref_L.items() if v < max(ref_L.values()) - REBUILD_REF_MAX_DROP}     # not paper: a printed wall / floor (v0.36.47)
    tried |= dark_ground
    todo, art_ = [], set()
    for side, Lv, Ov, cut in tasks:
        if side in dark_ground:
            continue
        if side in lines and opp[side] not in lines:      # a line on both opposite sides is a printed frame: kept
            cut = max(cut, lines[side])
        k_, share_ = art_crosses(Lv, int(cut))
        if k_ >= ART_CROSS_MIN and share_ >= ART_CROSS_SHARE:       # v0.37.48: not damage: the picture is printed to the edge here
            art_.add(side)
            continue
        todo.append((side, Lv, Ov, cut))
    if len(art_) >= 2:                                    # v0.37.48: ... on two sides or more: it is printed to the edge all round, so no side is taken for damage
        todo = []
        art_all = set(opp)
    else:
        art_all = art_
    tried |= art_all
    if kept_out is not None:
        kept_out.extend(sorted(art_))
    for side, Lv, Ov, cut in todo:
        cutv = cut
        if side in slants:                                # v0.36.43: ... and the slanted line of the page edge, cut where it is
            cutv = np.maximum(int(cut), slants[side][0])
        tried.add(side)
        room = words.get(side)
        if room is not None and room - 4 < int(np.max(cutv)):       # v0.37.48: never over printed words: the cut ends just before them
            cutv = np.minimum(cutv, room - 4)
            if np.ndim(cutv) == 0:
                cutv = int(cutv)
            if int(np.min(cutv)) < 3:
                continue
        if not _paint_strip(Lv, Ov, cutv, along):
            continue
        cuts[side] = int(np.max(cutv))
        if side in slants and lines_out is not None:
            lines_out[side] = np.asarray(cutv, np.int32)
    for side, (sc, _a0, _a1) in slants.items():           # (a slanted line on a side that had no damaged strip of its own)
        if side in tried:
            continue
        Lv, Ov = views[side](lab), views[side](out)
        if _paint_strip(Lv, Ov, sc, along):
            cuts[side] = int(np.max(sc))
            if lines_out is not None:
                lines_out[side] = np.asarray(sc, np.int32)
    if not cuts:
        return rgb, 0.0, {}
    share = float((_cmax(np.abs(out - f)) > 0.01).mean())
    return np.clip(out, 0, 1).astype(rgb.dtype), share, cuts


def trim_cover_edges(rgb: np.ndarray, max_frac: float = 0.08, outer_frac: float = 0.012, paper_chroma: float = 14.0):
    """Per-edge trim of a cover's scan margin. A cover is printed to the edge, so along each side, going inwards, whatever
    comes before the artwork is not part of it: plain pale paper, a thin or worn line, or dark edging right at the page
    edge. Each side is decided on its own, by the same rules (all on the page before the colour steps):
      * artwork starts at the first row with coloured print (inked in >= 6% of the row, or in a few places for 3 rows in a
        row - the tips of a masthead's letters) or with thick dark ink; the cut stops 2 px before it, so nothing printed
        is ever cut;
      * a thin dark line (<= 0.25% of the page, up to 2 px more for a ragged one) within the outer 1.2% of the page is
        margin when blank paper lies behind it, or when it is worn / ragged right at the page edge; a crisp line hugging
        the artwork is a printed border and is kept; dark edging (neutral black, <= 1.2% of the page) counts as margin
        when blank paper lies behind it; thick dark ink is art;
      * the margin must be bright paper (a tinted / low-contrast strip may be art) and no more than `max_frac` of the page
        is cut from a side.
    Returns (left, top, right, bottom) pixels to cut and {side: {"cut": px, "parts": [...], "held": guardrail or None}};
    a side that had something to trim but was held back (or was cut only up to a limit) is named with its guardrail:
    'art/masthead guardrail', 'border/contrast guardrail' or 'max trim cap'."""
    H, W = rgb.shape[:2]
    f = np.ascontiguousarray(rgb, dtype=np.float32)
    Y = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
    lab = cv2.cvtColor(f, cv2.COLOR_RGB2Lab)
    C = np.hypot(lab[..., 1], lab[..., 2])
    col = (C > 30) & (Y >= 0.45) & (Y < 0.97)         # coloured print
    dk = (Y < 0.62) & (C <= 40)                       # dark ink / line (neutral or brownish)
    bright = (Y > 0.80) & (C < paper_chroma)          # plain white-ish paper, not cream or tinted art (`paper_chroma` is 14; a cover whose paper colour
                                                      # could not be measured is judged with more tolerance for aged, tan paper - v0.36.35)
    black = (Y < 0.30) & (C < 22)                     # scanner black
    m = min(H, W)
    lim = int(max_frac * m)
    outer = max(6, int(outer_frac * m))
    line_max = max(3, int(round(0.0025 * m)))
    gap_min = max(4, line_max + 1)
    edge_zone = max(4, int(0.004 * m))                # 'right at the page edge'
    cuts, info = {}, {}
    views = {"left": [a.T for a in (col, dk, bright, black, C)], "right": [a[:, ::-1].T for a in (col, dk, bright, black, C)],
             "top": [col, dk, bright, black, C], "bottom": [a[::-1] for a in (col, dk, bright, black, C)]}
    for side, (K, D, B, Bk, Cc) in views.items():
        R = min(K.shape[0], lim + gap_min + 6)
        if R < 8:
            continue
        ksh = K[:R].mean(1)
        ksol = np.zeros(R, np.float32)
        ksol[:R - 2] = (K[:R - 2] & K[1:R - 1] & K[2:R]).mean(1)
        col_row = (ksh >= 0.06) | (ksol >= 0.015)
        dsh = D[:R].mean(1)
        dk_row = dsh >= 0.04
        s_col = int(np.argmax(col_row)) if col_row.any() else R
        end, parts, why = min(s_col, lim), [], None
        r = 0
        while r < end:                                              # dark runs before the artwork
            if not dk_row[r]:
                r += 1
                continue
            L = 1
            while r + L < R and dk_row[r + L]:
                L += 1
            nxt = min(r + L + 0, R)
            while nxt < R and not (col_row[nxt] or dk_row[nxt]):
                nxt += 1
            G = nxt - (r + L)                                        # blank rows behind this run
            gap_ok = G >= gap_min and float(B[r + L:r + L + min(G, gap_min + 4)].mean()) > 0.5
            sh = D[r:r + L]
            has = sh.any(0)
            thick = sh.sum(0)[has]
            crisp = float(has.mean()) >= 0.9 and (not thick.size or float(thick.std() / max(thick.mean(), 1e-6)) <= 0.45)
            chroma_run = float(Cc[r:r + L][sh].mean()) if sh.any() else 0.0
            thin = L <= line_max + 2 and chroma_run < 35.0
            edge_dark = L <= outer and float(Bk[r:r + L].mean()) >= 0.6
            if r < outer and thin and (gap_ok or (not crisp and r <= edge_zone)):
                parts.append("outer line")
            elif r < outer and edge_dark and gap_ok:
                parts.append("dark edge")
            else:
                end = r                                              # artwork, or a printed border hugging it
                if r < outer and (thin or r >= 3):                   # something at the page edge held the cut (not just art further in,
                    why = HOLD_BORDER if thin else HOLD_ART          # and not dark print with nothing outside it to trim)
                elif thin and r < lim:                               # a thin line deeper in than the outer zone: may be a printed keyline
                    why = HOLD_BORDER
                break
            r += L
        stopped = end < min(s_col, lim) or s_col < lim
        cut = end - 2
        entry = {"cut": 0, "parts": [], "held": None}
        if cut >= 2:
            pale = ~(D[:cut].any(1) | K[:cut].any(1))
            if pale.any() and float(B[:cut][pale].mean()) <= 0.6:
                cut, why = 0, HOLD_BORDER                           # not clean paper: tinted / low-contrast, may be art
        if cut >= 2 and not parts and float((B[:cut].mean(1) >= 0.5).mean()) < 0.6:
            cut, why = 0, HOLD_BORDER                               # only a 'pale strip' is being cut, so it must really BE bright paper along its whole width: the
                                                                    # dark blue margin of a blue cover (with a logo in the corner) is printed colour, not scan margin (v0.36.30)
        if cut >= 2 and not parts:                                  # v0.36.39: 'The top of the page should not have cropped. You should look for a line or demarcation in order to crop.'
            _A = (K[:R] | D[:R])                                    # (a pale sky above a title is picture, not margin: there the picture does not start along one line)
            _first = np.where(_A.any(0), _A.argmax(0), R)
            _near = float(((_first >= cut - 3) & (_first <= cut + max(6, int(0.004 * m)))).mean())
            if _near < STRIP_EDGE_MIN:
                cut, why = 0, HOLD_LINE
        if cut >= 2:
            kinds = list(dict.fromkeys(parts))
            pale_n = int((~(D[:cut].any(1))).sum())
            if pale_n > 0.3 * cut or not kinds:
                kinds.append("pale strip")
            if not stopped and s_col >= lim:
                why = HOLD_CAP                                       # pale all the way to the per-side limit
            cuts[side] = cut
            entry.update(cut=cut, parts=kinds, held=why)
            info[side] = entry
        else:
            if not why:                                              # margin at most positions, but art touches the edge at some (a taper / skew)
                depth = np.where(K[:lim].any(0), K[:lim].argmax(0), lim)
                if lim >= 4 and float(np.median(depth)) >= 4:
                    why = HOLD_ART
            if why:
                entry["held"] = why
                info[side] = entry
    l, t, r_, b = cuts.get("left", 0), cuts.get("top", 0), cuts.get("right", 0), cuts.get("bottom", 0)
    if W - l - r_ < 0.6 * W or H - t - b < 0.6 * H:
        return (0, 0, 0, 0), {k: dict(v, cut=0, parts=[], held=v["held"] or HOLD_ART) for k, v in info.items()}
    return (l, t, r_, b), info


STRIP_MAX = 0.03         # v0.36.80: a cover's scan strip is at most this share of the side's length deep ...
STRIP_DE = 15.0          # ... the cover starts where the colour is this far (Lab) from the strip's colour for 3 px in a row ...
STRIP_ROWS = 0.90        # ... on at least this share of the side ...
STRIP_TAPER = 0.012      # ... along a nearly straight line (10th to 90th percentile of where it starts within this share of the page's width: a cover scanned a little crooked) ...
STRIP_EVEN = 6.0         # ... and the strip is one even colour (median distance from its colour at most this) ...
STRIP_SAME_DE, STRIP_INSIDE = 8.0, 0.03   # ... that is not the cover's own: at most 3% of the inside of the page is within 8 (Lab) of it


def W_ok(img, cuts) -> bool:
    """v0.36.80: cuts (left, top, right, bottom) leave at least 60% of the page each way (the cover trim's own limit)."""
    H, W = img.shape[:2]
    l, t, r, b = cuts
    return W - l - r >= 0.6 * W and H - t - b >= 0.6 * H


def cover_strip_cut(rgb: np.ndarray) -> dict:
    """v0.36.80 ('I would expect the white border trim to have been cropped off', US Fighting Air Force 11 cover). On a cover scanned with the edge of the
    sheet showing, trim_cover_edges cut nothing: the left strip was tan aged paper (chroma 29, read as printed colour, so 'artwork' started at the very edge)
    and the right strip was the scanner's white lid beside a cover scanned a little crooked (the art reached the edge on a few rows, so the art guardrail held
    the side). Both strips are paper-coloured (tan / cream newsprint, or a white / black lid; not print), ONE even colour along the whole side (STRIP_EVEN),
    and the cover starts along a nearly straight line (STRIP_TAPER) within STRIP_MAX of the edge on STRIP_ROWS of the side. Such a strip is cut up to where
    the cover starts on nine rows in ten (+1 px): at a crooked edge a few pixels of the cover's very edge go with it. Returns {side: px} for the sides
    that have one (left, top, right, bottom); pale print (a light sky, a cream band) is not paper-coloured, or not one even colour, or does not end
    along a straight line. A paper-coloured ground printed to the edge (a cream sky) is found inside the cover too (STRIP_INSIDE) and is not cut."""
    f = np.ascontiguousarray(rgb, np.float32)
    if f.ndim != 3 or min(f.shape[:2]) < 200:
        return {}
    lab = cv2.cvtColor(f, cv2.COLOR_RGB2LAB)
    H, W = f.shape[:2]
    m = min(H, W)
    out = {}
    for side in ("left", "right", "top", "bottom"):
        if side in ("left", "right"):
            A = lab[int(0.04 * H):int(0.96 * H)]
            A = A if side == "left" else A[:, ::-1]
            n_ = W
        else:
            A = lab[:, int(0.04 * W):int(0.96 * W)].transpose(1, 0, 2)
            A = A if side == "top" else A[:, ::-1]
            n_ = H
        Z = int(STRIP_MAX * n_)
        if Z < 6:
            continue
        ref = np.median(A[:, :3].reshape(-1, 3), axis=0)
        C = float(np.hypot(ref[1], ref[2]))
        hue = float(np.degrees(np.arctan2(ref[2], ref[1])) % 360.0)
        lid = C < 12.0 and (ref[0] > 85.0 or ref[0] < 25.0)                  # a white or black scanner lid / white paper
        aged = ref[0] > 55.0 and 12.0 <= C < 36.0 and 40.0 <= hue <= 110.0     # tan / cream newsprint
        if not (lid or aged):
            continue
        d = np.linalg.norm(A[:, :Z + 8] - ref, axis=-1)
        off = d > STRIP_DE
        run = off[:, :-2] & off[:, 1:-1] & off[:, 2:]
        first = np.where(run.any(1), run.argmax(1), Z + 8)
        if float((first <= Z).mean()) < STRIP_ROWS:
            continue
        p10, p90 = np.percentile(first, [10, 90])
        if p10 < 2 or p90 > Z or p90 - p10 > max(3.0, STRIP_TAPER * m):
            continue
        rows = np.arange(0, d.shape[0], 5)
        even = np.array([float(d[r, :max(1, min(first[r], Z))].mean()) for r in rows])
        if float(np.median(even)) > STRIP_EVEN:
            continue
        inner = lab[int(0.08 * H):int(0.92 * H):3, int(0.08 * W):int(0.92 * W):3]     # the strip's colour must not be the cover's own ground: a cream
        if float((np.linalg.norm(inner - ref, axis=-1) < STRIP_SAME_DE).mean()) > STRIP_INSIDE:     # sky printed to the edge goes on inside (US Fighting Air Force 17)
            continue
        out[side] = int(p90) + 1
    return out


COVER_AGED_PAPER_CHROMA = 26.0    # a cover whose paper colour was left alone (nothing to measure at its margin): its tan scan-margin strip still counts as paper (not as tinted art)
HOLD_GROUND = "grey ground guardrail"
GROUND_PAPER_L, GROUND_MAX_CHROMA = 80.0, 8.0     # a margin that is neutral grey (chroma <= 8) and darker than L 80 in the ORIGINAL is a ground, not paper


def keep_grey_ground(cuts, info, orig):
    """A cover's pale-strip trim is judged on the paper-corrected page, where a flat mid-grey ground (a graphic's background, not a
    scan) has been whitened and looks like blank paper. The strip that would be cut is therefore looked at again in the ORIGINAL: if it
    is neutral grey and not bright (aged paper is white, cream or tan - warm - never dead-neutral mid-grey), the cut is dropped.
    `cuts` is (left, top, right, bottom); returns (cuts, info) with those sides set to 0 and marked HOLD_GROUND."""
    l, t, r, b = [int(v) for v in cuts]
    if not (l or t or r or b) or orig is None:
        return cuts, info
    H, W = orig.shape[:2]
    lab = cv2.cvtColor(np.ascontiguousarray(orig, dtype=np.float32), cv2.COLOR_RGB2Lab)
    strips = {"left": lab[:, :l] if l else None, "top": lab[:t] if t else None,
              "right": lab[:, W - r:] if r else None, "bottom": lab[H - b:] if b else None}
    new = {"left": l, "top": t, "right": r, "bottom": b}
    info = {k: dict(v) for k, v in info.items()}
    for side, strip in strips.items():
        if strip is None or strip.size == 0:
            continue
        px = strip.reshape(-1, 3)
        L0 = float(np.median(px[:, 0]))
        C0 = float(np.hypot(np.median(px[:, 1]), np.median(px[:, 2])))
        if L0 < GROUND_PAPER_L and C0 <= GROUND_MAX_CHROMA:
            new[side] = 0
            e = info.get(side) or {"cut": 0, "parts": [], "held": None}
            info[side] = dict(e, cut=0, parts=[], held=HOLD_GROUND)
    return (new["left"], new["top"], new["right"], new["bottom"]), info


def cover_binding_cut(rgb: np.ndarray, max_frac: float = 0.06):
    """A cover scanned with its spine edge shows a strip of plain paper, then a soft dark crease (the fold / staples), then the cover:
    that strip, the crease and the worn fold beside it are not artwork. Looks in the outer `max_frac` of the left and right sides for
    such a crease (a soft darker band, several pixels wide, running down most of the page, never a thin crisp printed line and
    never dark print at the very edge) and returns {"left": px, "right": px}: how far to cut so the cover starts where the crease
    ends. Only sides that have one are in the answer."""
    H, W = rgb.shape[:2]
    Z = int(max_frac * W)
    if Z < 24 or H < 120:
        return {}
    Y = cv2.cvtColor(np.ascontiguousarray(rgb, dtype=np.float32), cv2.COLOR_RGB2GRAY)
    y0, y1 = int(0.08 * H), int(0.92 * H)
    out = {}
    for side in ("left", "right"):
        Ys = Y[y0:y1, :Z + Z // 2] if side == "left" else Y[y0:y1, W - Z - Z // 2:][:, ::-1]
        prof = np.median(Ys, axis=0)
        ref = float(np.median(prof[Z:]))                         # the cover's own brightness just inside the zone
        zone = prof[:Z]
        idx = int(np.argmin(zone))
        depth = ref - float(zone[idx])
        if idx < 4 or depth < 0.10:
            continue                                             # no crease (or dark print right at the edge)
        half = float(zone[idx]) + depth / 2.0
        a = idx
        while a > 0 and zone[a - 1] < half:
            a -= 1
        b = idx
        while b < Z - 1 and zone[b + 1] < half:
            b += 1
        width = b - a + 1
        if width < max(5, int(0.0035 * W)) or width > int(0.03 * W):
            continue                                             # a thin crisp line is printed; a wide band is art
        if a < 4:
            continue                                             # nothing outside the crease
        strip = (rgb[y0:y1, :a - 1] if side == "left" else rgb[y0:y1, W - a + 1:])
        sy = Y[y0:y1, :a - 1] if side == "left" else Y[y0:y1, W - a + 1:]
        mx, mn = strip.max(-1), strip.min(-1)
        if float(np.median((mx - mn) / np.maximum(mx, 1e-3))) > 0.6 or float(np.median(sy.std(0))) > 0.12:
            continue                                             # what lies outside is print or ragged (varies down the page), not a plain paper strip
        lo, hi = max(idx - 12, 0), min(idx + 13, Z)                # (a crease is rarely exactly parallel to the page side)
        band = cv2.blur(Ys[:, lo:hi].min(1).reshape(-1, 1), (1, 9)).ravel()
        inside = Ys[:, Z:].mean(1)
        if float((band < inside - 0.4 * depth).mean()) < 0.75:
            continue                                             # not along most of the side: a patch, not a crease
        x = idx
        while x < Z + Z // 2 - 1 and prof[x] < float(zone[idx]) + 0.85 * depth:
            x += 1
        cut = x + 2 + int(round(0.017 * W))                       # plus the worn, torn fold that sits beside the crease
        if cut <= Z + Z // 4:
            out[side] = int(cut)
    return out


CHIP_MIN_AREA, CHIP_MAX_AREA = 0.00012, 0.006    # a chip is 0.012% to 0.6% of the page (smaller is a speck, bigger is art such as a caption box)
CHIP_EDGE_BAND = 0.075                            # ... and sits within this share of the page's width / height from an edge (wear is at the edges and the spine)


def fill_cover_chips(out: np.ndarray):
    """v0.36.35: where the printed colour of a cover has flaked off at an edge or the staples, the bare paper shows as a pale spot in the colour
    (the My Secret Marriage cover: a cream chip around the staple, which the old cleaning even whitened). It is damage, not art: the colour
    is filled back in from the ground all around it. Found conservatively: a pale, weakly coloured, irregular patch (not a round dot, not a
    rectangle), of a limited size, close to the page edge, whose whole surround is one strongly coloured ground with no dark outline (a white
    balloon, a caption box or a highlight in the art is outlined or lies inside shading, and is left alone). Returns (image, share filled, number of chips)."""
    if out.ndim != 3:
        return out, 0.0, 0
    H, W = out.shape[:2]
    if min(H, W) < 200:
        return out, 0.0, 0
    s = min(1.0, 1000.0 / max(H, W))
    sm = cv2.resize(np.ascontiguousarray(out, np.float32), (max(8, int(W * s)), max(8, int(H * s))), interpolation=cv2.INTER_AREA) if s < 1.0 else np.ascontiguousarray(out, np.float32)
    h, w = sm.shape[:2]
    lab = cv2.cvtColor(sm, cv2.COLOR_RGB2LAB)
    L, C = lab[..., 0], np.hypot(lab[..., 1], lab[..., 2])
    ground = (C >= 42.0) & (L >= 55.0)
    if float(ground.mean()) < 0.10:                                               # a page that is not printed on a strong colour has no ground to fill from
        return out, 0.0, 0
    cand = ((L >= 68.0) & (C <= 36.0) & ~ground).astype(np.uint8)
    cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    n, lbl, st, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    mask = np.zeros((h, w), np.uint8)
    found = 0
    rin = max(6, int(0.012 * min(h, w)))
    for i in range(1, n):
        x, y, bw, bh, area = (int(v) for v in st[i])
        if not (CHIP_MIN_AREA * h * w <= area <= CHIP_MAX_AREA * h * w):
            continue
        if not (x <= CHIP_EDGE_BAND * w or x + bw >= (1 - CHIP_EDGE_BAND) * w or y <= CHIP_EDGE_BAND * h or y + bh >= (1 - CHIP_EDGE_BAND) * h):
            continue
        if area / float(bw * bh) > 0.78:                                          # a rectangle (a stripe, a box) is art
            continue
        comp = (lbl == i).astype(np.uint8)
        cnts, _h = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hull = cv2.contourArea(cv2.convexHull(max(cnts, key=cv2.contourArea))) if cnts else 0.0
        if hull <= 0 or area / hull > 0.90:                                       # a round dot or a plain shape is art; a chip is ragged
            continue
        big = cv2.dilate(comp, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rin + 1, 2 * rin + 1)))
        near = cv2.dilate(comp, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        ring = (big > 0) & (near == 0) & (cand == 0)
        if int(ring.sum()) < 40:
            continue
        if float(ground[ring].mean()) < 0.70 or float((L[ring] < 40.0).mean()) > 0.12:       # all around: strong colour, and no black outline
            continue
        gl = L[ring & ground]
        if gl.size < 30 or float(gl.std()) > 9.0:                                                    # one flat ground, not shading
            continue
        mask |= cv2.dilate(comp, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        found += 1
    if not found:
        return out, 0.0, 0
    if (h, w) != (H, W):
        mask = cv2.resize(mask, (W, H), interpolation=cv2.INTER_NEAREST)
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)
    u8 = np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8)
    filled = cv2.inpaint(u8, mask, 7, cv2.INPAINT_TELEA).astype(np.float32) / 255.0
    m3 = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 1.2)[..., None]
    res = np.clip(filled * m3 + out * (1.0 - m3), 0, 1).astype(out.dtype)
    return res, float(mask.mean()), found


def fill_cover_slivers(out: np.ndarray, judge: np.ndarray, max_frac: float = 0.015, max_share: float = 0.012, ramp_frac: float = 0.022):
    """A cover that was cut crooked leaves a thin sliver of bright scanner bed along one side, thickest at one end, that no
    rectangle can cut off without cutting printed art on the other. Find it on `judge` (the page before the colour steps): bright, nearly
    colourless pixels that run in from the page edge for at most `max_frac` of the page, with print right behind them. They are filled
    from the picture around them (smooth continuation, no copied art). Anything thick, or more than `max_share` of the page, is
    art (a white balloon or collar at the edge) and is left alone. v0.36.35: a sliver that slopes (the bed's straight edge, thickest in one corner)
    may run on up to `ramp_frac` where it keeps going from a column that is within `max_frac`, by at most 1 px from one column to the next - an
    abrupt step (a balloon's side) never continues it. The worn strip just under the bed is filled too. Returns (image, share filled, [sides])."""
    H, W = judge.shape[:2]
    if out.shape[:2] != (H, W) or min(H, W) < 120:
        return out, 0.0, []
    f = np.ascontiguousarray(judge, dtype=np.float32)
    Y = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
    lab = cv2.cvtColor(f, cv2.COLOR_RGB2Lab)
    bed = (Y > 0.62) & (np.hypot(lab[..., 1], lab[..., 2]) < 18)       # (the sliver shades off towards the print: not only its bright core)
    mask = np.zeros((H, W), bool)
    core = np.zeros((H, W), bool)
    sides = []
    for side, view, lim in (("top", bed, max_frac * H), ("bottom", bed[::-1], max_frac * H),
                            ("left", bed.T, max_frac * W), ("right", bed[:, ::-1].T, max_frac * W)):
        run = np.argmin(view, axis=0)                        # bright rows in from the edge, per column
        run = np.where(view.all(axis=0), view.shape[0], run)
        ok = (run >= 1) & (run <= int(lim))
        if int(ok.sum()) < 0.03 * view.shape[1]:
            continue                                         # (a few specks, not a sliver along the side)
        far = (run >= 1) & (run <= int(lim * ramp_frac / max_frac)) & ~ok
        if far.any():                                        # a sloping bed edge continues past the limit from a page corner, a pixel or less per column
            r_ = run.astype(int)
            n_ = len(r_)
            idx = np.arange(n_)
            gentle = (np.abs(r_ - r_[np.clip(idx - 12, 0, n_ - 1)]) <= 6) & (np.abs(r_[np.clip(idx + 12, 0, n_ - 1)] - r_) <= 6)      # a scan edge is a straight, gentle slope; the top of a letter or a balloon is not
            seed = np.zeros(n_, bool)                        # the slope must start at a corner of the page (the bed's edge runs out of the picture there)
            seed[:4], seed[-4:] = far[:4], far[-4:]
            for seq, st_ in ((range(1, n_), -1), (range(n_ - 2, -1, -1), 1)):
                for x in seq:
                    if far[x] and gentle[x] and (seed[x + st_]) and abs(r_[x] - r_[x + st_]) <= 1:
                        seed[x] = True
            ok |= seed
        m = np.zeros(view.shape, bool)
        cols = np.nonzero(ok)[0]
        for x in cols:
            m[:run[x], x] = True
        m_core = m.copy()
        try:                                                  # v0.36.35: the worn, paler strip of the cover just under the bed is filled with the bed (it was copied into the fill: a pale band)
            labv = {"top": lab, "bottom": lab[::-1], "left": lab.transpose(1, 0, 2), "right": lab[:, ::-1].transpose(1, 0, 2)}[side]
            ext = int(max(6, round(0.006 * view.shape[0])))
            rr = run[cols]
            ys = np.minimum(rr[:, None] + np.arange(ext)[None, :], view.shape[0] - 1)
            vals = labv[ys, cols[:, None]]                                            # (columns, ext, 3): the rows just under the bed
            ys2 = np.minimum(rr[:, None] + ext + 8 + np.arange(32)[None, :], view.shape[0] - 1)
            rv = labv[ys2, cols[:, None]]                                             # (columns, 32, 3): the ground a little further in
            refc = np.median(rv, axis=1)
            cv_, cr_ = np.hypot(vals[..., 1], vals[..., 2]), np.hypot(refc[:, 1], refc[:, 2])
            flat = (rv[..., 0].std(1) <= 5.0) & (np.hypot(rv[..., 1], rv[..., 2]).std(1) <= 8.0)      # a flat colour behind it, not lettering or art
            same_hue = ((vals[..., 1] * refc[:, None, 1] + vals[..., 2] * refc[:, None, 2]) >= 0.9 * cv_ * cr_[:, None])    # the strip is a paler version of that colour (within ~25 degrees)
            lead = (np.arange(ext) < 4)[None, :]                                      # (the first rows are the bed's soft shading: whitish, hue not yet readable)
            pale = ((cv_ <= 0.92 * cr_[:, None]) & ((cv_ >= 0.35 * cr_[:, None]) | lead) & (same_hue | lead) & (vals[..., 0] >= refc[:, None, 0] - 6.0)
                    & (cr_[:, None] >= 30.0) & flat[:, None])
            n_ext = np.logical_and.accumulate(pale, axis=1).sum(axis=1)                # contiguous from the bed inwards
            n_ext = np.where(n_ext >= 6, n_ext, 0)                                     # a worn strip is several pixels deep; the soft edge of a letter or line is 1 - 3 px
            if cols.size >= 61:                                                        # one even depth along the side (a running median), not a streaky one
                n_ext = cv2.medianBlur(n_ext.astype(np.uint8).reshape(1, -1), 61).reshape(-1)
            elif cols.size >= 15:
                n_ext = cv2.medianBlur(n_ext.astype(np.uint8).reshape(1, -1), 15).reshape(-1)
            for x, r_, e_ in zip(cols, rr, n_ext):
                if e_:
                    m[r_:r_ + int(e_), x] = True
        except Exception:
            pass
        orient = lambda a: (lambda b: (lambda c: c[:, ::-1] if side == "right" else c)(b[::-1] if side == "bottom" else b))(a.T if side in ("left", "right") else a)
        mask |= orient(m)
        core |= orient(m_core)
        sides.append(side)
    share = float(core.mean())                               # (the share limit is for the bed itself, not the strip filled under it)
    if not mask.any() or share > max_share:
        return out, 0.0, []
    mask = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=2)
    u8 = np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8)
    filled = cv2.inpaint(u8, mask, 4, cv2.INPAINT_TELEA).astype(np.float32) / 255.0
    m3 = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 0.8)[..., None]
    res = np.clip(filled * m3 + out * (1.0 - m3), 0, 1).astype(out.dtype)
    return res, share, sides


BAND_MAX_FRAC = 0.03      # the pale band is looked for in the outer 3% of the cover's width
BAND_MIN_SHARE = 0.15     # ... and has to run along at least this share of the left edge
BAND_FLAT = 1.8           # a band this flat (no halftone dots, no ink) is unprinted paper
BAND_MIN_PX = 4
BAND_LINE_SHARE = 0.60     # ... and the band's rows need the cover's dark edge line right outside it, on at least this share of them
BAND_CUT_FRAC = 0.007      # the cut is never deeper than this share of the cover's width (the rows without a band lose a little of their edge)
BAND_CHOP = 4             # pixels of real ink the cut may take (the nose of a plane that points into the band)


def cover_pale_band_cut(img: np.ndarray):
    """v0.36.39: 'For the Air Force Cover, when it is cleaned the left side becomes solid white touching up to the image. This is not part of the image and should be trimmed.'
    Along the spine side of an old cover there can be a band of UNPRINTED paper (no halftone dots, no ink: flat, pale, low colour) between the cover's edge line and the
    picture; once the paper is cleaned it is solid white. It is slanted against the picture (the print is not square to the cover), so one straight cut cannot take all of
    it without cutting picture. The cut is the band's usual width (75th percentile along the side), but never further in than BAND_CHOP px beyond the first real ink
    (dark or strongly coloured print) found in the outer strip on any stretch of the side (the edge line itself is not counted), so next to no picture is cut.
    Returns the pixels to cut from the left (0 when there is no such band)."""
    H, W = img.shape[:2]
    if min(H, W) < 300:
        return 0
    D = max(16, int(BAND_MAX_FRAC * W)) + 8
    f = np.ascontiguousarray(img, dtype=np.float32)
    lab = cv2.cvtColor(f[:, :D + 12], cv2.COLOR_RGB2LAB)
    L, C = lab[..., 0], np.hypot(lab[..., 1], lab[..., 2])
    hp = cv2.blur(np.abs(L - cv2.GaussianBlur(L, (0, 0), 2.0)), (5, 5))[:, :D]
    L, C = L[:, :D], C[:, :D]
    rows = np.arange(H)
    idx = np.arange(D)[None, :]
    # the cover's edge line: a thin dark run that starts within the first 6 px (and is at most 9 px wide); `lend` = first pixel after it (0 when there is none)
    dark = L < 40.0
    has_d = dark[:, :6].any(axis=1)
    xd = np.where(has_d, dark[:, :6].argmax(axis=1), 0)
    after = ~dark & (idx >= xd[:, None])
    lend = np.where(has_d, np.where(after.any(axis=1), after.argmax(axis=1), D), 0)
    lend = np.where(lend <= 9, lend, 0)
    flat = (L >= 58.0) & (C <= 26.0) & (hp <= BAND_FLAT)
    fl = flat & (idx >= lend[:, None] + 3)                              # (the edge line's own blur is not flat: look from 3 px after it)
    s0 = np.where(fl[:, :lend.max() + 14].any(axis=1) if lend.max() + 14 <= D else fl.any(axis=1), fl.argmax(axis=1), D)
    near = s0 <= lend + 10                                              # the flat paper must start right after the line
    nf = ~flat & (idx >= s0[:, None])
    end = np.where(nf.any(axis=1), nf.argmax(axis=1), D)
    end = np.where(near, end, 0)
    has = near & (end - lend >= BAND_MIN_PX)
    if float(has.mean()) < BAND_MIN_SHARE:
        return 0
    if float((lend[has] > 0).mean()) < BAND_LINE_SHARE:                 # an unprinted band lies right inside the cover's edge line: a flat pale part of the picture (a sky) does not
        return 0
    width = int(np.ceil(np.percentile(end[has], 75)))
    ink = ((L < 45.0) | (C > 45.0)) & (idx >= lend[:, None] + 1)
    first = np.where(ink.any(axis=1), ink.argmax(axis=1), D).astype(float)
    win = max(9, H // 150)
    step = max(1, win // 2)
    meds = [float(np.median(first[y:y + win])) for y in range(0, H - win + 1, step) if float(has[y:y + win].mean()) >= 0.5]      # (where the band is)
    limit = (int(min(meds)) + BAND_CHOP) if meds else 0
    cap = max(BAND_MIN_PX, int(round(BAND_CUT_FRAC * W)))              # one straight cut also takes a little of the rows that have no band (the spine strip's edge): never much
    cut = min(width, limit, cap)
    return int(cut) if cut >= 3 else 0


def cover_edge_text(info: dict) -> str:
    """One short phrase per touched side, e.g. 'top trimmed 22 px (outer line + pale strip); bottom held back
    (art/masthead guardrail)'. Nothing numeric beyond the pixels cut; empty when no edge was touched."""
    out = []
    for side in ("top", "bottom", "left", "right"):
        e = (info or {}).get(side)
        if not e:
            continue
        if e.get("cut"):
            what = " + ".join(e.get("parts") or ["pale strip"])
            out.append("%s trimmed %d px (%s)%s" % (side, e["cut"], what,
                                                    ", stopped by %s" % e["held"] if e.get("held") else ""))
        elif e.get("held"):
            out.append("%s held back (%s)" % (side, e["held"]))
        elif e.get("parts"):
            out.append("%s %s" % (side, " + ".join(e["parts"])))
    return "; ".join(out)


def trim_cover_margin(rgb: np.ndarray, max_frac: float = 0.08):
    """Crop a cover's scan margin (see trim_cover_edges). Returns (image, (left, top, right, bottom) pixels cut)."""
    (l, t, r, b), _info = trim_cover_edges(rgb, max_frac)
    H, W = rgb.shape[:2]
    if not (l or t or r or b):
        return rgb, (0, 0, 0, 0)
    return np.ascontiguousarray(rgb[t:H - b, l:W - r]), (l, t, r, b)


TRIM_ADD_MAX = 0.30   # v0.37.29: Trim / rotate - a negative side adds at most this share of the side's length as plain paper


def extend_page(rgb: np.ndarray, trim) -> np.ndarray:
    """Give back the margin a trim took off: add (left, top, right, bottom) pixels of plain paper colour, taken
    from the page's own outer edge (smoothed along each side, so no speckles or art are copied)."""
    l, t, r, b = [int(v) for v in trim]
    if not (l or t or r or b):
        return rgb
    H, W = rgb.shape[:2]
    m = 4 if min(H, W) > 64 else 0                      # sample a little inside the page: the very edge can still be shaded
    pr = _edge_profiles(rgb[m:H - m, m:W - m])
    pr = {k: np.pad(v, ((m, m), (0, 0)), mode="edge") for k, v in pr.items()}
    out = cv2.copyMakeBorder(rgb, t, b, l, r, cv2.BORDER_REPLICATE)
    NH, NW = out.shape[:2]
    ys = np.clip(np.arange(NH) - t, 0, H - 1)
    xs = np.clip(np.arange(NW) - l, 0, W - 1)
    if l:
        out[:, :l] = pr["left"][ys][:, None, :]
    if r:
        out[:, NW - r:] = pr["right"][ys][:, None, :]
    if t:
        out[:t] = pr["top"][xs][None, :, :]
    if b:
        out[NH - b:] = pr["bottom"][xs][None, :, :]
    return np.clip(out, 0, 1).astype(rgb.dtype)


def _frame_ring_is_paper(rgb: np.ndarray, comp: np.ndarray) -> bool:
    """The pixels just round a dark piece at the page border (not counting the border itself) are at least 90% blank paper (light, not strongly coloured)."""
    ring = (cv2.dilate(comp, np.ones((11, 11), np.uint8)) > 0) & (comp == 0)
    rv = rgb[ring]
    if len(rv) < 30:
        return False
    ry = rv @ LUMA
    rlab = cv2.cvtColor(rv.reshape(-1, 1, 3).astype(np.float32), cv2.COLOR_RGB2LAB).reshape(-1, 3)
    return float(((ry > 0.60) & (np.hypot(rlab[:, 1], rlab[:, 2]) < 32)).mean()) >= 0.90


def fill_frame(rgb: np.ndarray, band_frac: float = 0.10, thr: float = 0.37, max_thick: float = 0.06, extra=None):
    """Slide scans show the black edge of the film / slide mount cutting into the paper corners and sides as
    angled wedges. Find dark regions that touch the image border, are thin and lie in the outer band, and replace
    them with the page's own paper-margin colour (smoothly continued from the nearby margin). Art is never touched:
    a region must touch the border, stay inside the outer band and be thin (big dark blocks are art, not frame).
    Returns (image, fraction of the page replaced)."""
    H, W = rgb.shape[:2]
    Y = _edge_luma(rgb, 1.2)
    bx, by = max(4, int(W * band_frac)), max(4, int(H * band_frac))
    band = np.zeros((H, W), np.uint8)
    band[:by] = 1; band[H - by:] = 1; band[:, :bx] = 1; band[:, W - bx:] = 1
    dark = ((Y < thr) & (band > 0)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(dark, connectivity=4)
    mask = np.zeros((H, W), np.uint8)
    lim = max_thick * min(H, W)
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < 12 or not (x == 0 or y == 0 or x + w == W or y + h == H):
            continue
        comp = (lab == i).astype(np.uint8)
        if float(cv2.distanceTransform(comp, cv2.DIST_L2, 3).max()) > lim:
            continue                                  # a thick dark block: artwork, not the slide frame
        # the slide frame is a smooth solid wedge with blank paper just inside it; artwork is spiky or has
        # other colours next to it (full-bleed art that runs off the page must never be mistaken for it)
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        pts = np.vstack(cnts)
        hull = cv2.contourArea(cv2.convexHull(pts))
        if hull <= 0 or float(a) / hull < 0.80:
            continue
        if not _frame_ring_is_paper(rgb, comp):
            continue
        mask |= comp
    if extra is not None:                              # dark edge runs found along the sides: each piece must have blank paper all round it, as a slide frame does.
        ex = extra.astype(np.uint8)                    # A black ink line that runs off the page to a white letter is a run too, and was painted white (v0.36.36)
        ne, el, est, _e = cv2.connectedComponentsWithStats(ex, connectivity=4)
        for i in range(1, ne):
            comp = (el == i).astype(np.uint8)
            if int(est[i][4]) < 12 or _frame_ring_is_paper(rgb, comp):
                mask |= comp
    frac = float(mask.mean())
    if frac < 0.0004 or frac > 0.08:
        return rgb, 0.0
    grow = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))   # include the soft dark halo
    # paper margin colour: bright, unsaturated-ish pixels near the border that are not frame
    valid = ((Y > 0.55) & (band > 0) & (grow == 0)).astype(np.float32)
    num = np.zeros_like(rgb); den = np.zeros((H, W), np.float32)
    for sg in (12.0, 40.0, 120.0):                    # widen until every wedge pixel has paper nearby
        d = cv2.GaussianBlur(valid, (0, 0), sg)
        nm = cv2.GaussianBlur(rgb * valid[..., None], (0, 0), sg)
        take = (den < 1e-3) & (d > 1e-3)
        num[take] = nm[take] / d[take][:, None]
        den[take] = d[take]
    fill = np.where(den[..., None] > 1e-3, num, np.median(rgb[valid > 0], axis=0) if valid.any() else rgb)
    alpha = np.clip(cv2.GaussianBlur(grow.astype(np.float32), (0, 0), 1.3), 0, 1)[..., None]
    out = rgb * (1 - alpha) + fill * alpha
    return np.clip(out, 0, 1).astype(rgb.dtype), float(grow.mean())


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
def _apply_cover_cut(out, review_img, cuts, ref_out=None):
    """Cut (left, top, right, bottom) pixels from the finished page and from every companion picture of it."""
    l_, t_, r_, b_ = [int(v) for v in cuts]
    if not (l_ or t_ or r_ or b_):
        return out, review_img

    def crop(a):
        h, w = a.shape[:2]
        return np.ascontiguousarray(a[t_:h - b_, l_:w - r_])
    out = crop(out)
    review_img = crop(review_img)
    if ref_out is not None:
        for k in ("ref", "plain", "keepcol"):
            if k in ref_out:
                ref_out[k] = crop(ref_out[k])
    return out, review_img


TRACE_SIDE = 360          # longest side of a step picture in the debug log (pixels)
TRACE_SEEN = 8            # a pixel counts as changed by a step when a channel moved by more than this (of 255)


def _trace_thumb(img):
    a = img if img.dtype == np.uint8 else to_u8(img)
    k = min(1.0, TRACE_SIDE / float(max(a.shape[:2])))
    return cv2.resize(a, (max(1, int(a.shape[1] * k)), max(1, int(a.shape[0] * k))), interpolation=cv2.INTER_AREA)


def trace_step(trace, step, detail, img, t0=None):
    """Debug log: after a step, keep a small picture of the page and how much / where this step changed it compared with the step
    before (share of pixels changed, a 4x4 grid of that share, the mean colour move, a heat picture). `trace` is a list that
    grows by one entry per step; entries hold only small JPEG bytes and numbers (about 30 KB each). Never raises."""
    try:
        th = _trace_thumb(img)
        e = {"step": str(step), "detail": str(detail), "size": [int(img.shape[1]), int(img.shape[0])],
             "t": round(time.perf_counter() - t0, 2) if t0 is not None else None, "changed": 0.0, "grid": None, "shift": None}
        prev = trace[-1].get("_th") if trace else None
        if prev is not None:
            pv = prev
            if prev.shape != th.shape:                         # a crop / rotation moved the picture: there is nothing to compare pixel by pixel
                e["geometry_changed"] = True
                e["changed"] = None
                pv = None
        if prev is not None and pv is not None:
            d = np.abs(th.astype(np.int16) - pv.astype(np.int16))
            m = d.max(-1) > TRACE_SEEN
            e["changed"] = round(float(m.mean()), 4)
            if m.any():
                e["shift"] = [round(float(v), 1) for v in (th.astype(np.float32) - pv.astype(np.float32))[m].mean(0)]
                gh, gw = th.shape[0] // 4, th.shape[1] // 4
                e["grid"] = [[round(float(m[r * gh:(r + 1) * gh if r < 3 else None, c * gw:(c + 1) * gw if c < 3 else None].mean()), 3)
                              for c in range(4)] for r in range(4)]
            heat = np.clip(d.max(-1) * 4, 0, 255).astype(np.uint8)
            ok, buf = cv2.imencode(".jpg", heat, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                e["heat"] = buf.tobytes()
        ok, buf = cv2.imencode(".jpg", th[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 82])
        if ok:
            e["thumb"] = buf.tobytes()
        e["_th"] = th
        if trace:
            trace[-1].pop("_th", None)                    # only the latest raw picture is kept (to compare the next step with)
        trace.append(e)
    except Exception:
        pass


def trace_close(trace, out, t0=None):
    """The page as it was finally saved, compared with the last step (what a safety retry or a hand-off changed shows up here)."""
    if trace is None or out is None:
        return
    trace_step(trace, "Result", "the cleaned page", out, t0)
    if trace:
        trace[-1].pop("_th", None)


WHY_RADIUS = 2       # v0.37.31 'Why did it do that?': the spot is read as the (2r+1) x (2r+1) pixels round it in the small step pictures
WHY_SEEN = 6.0       # a step counts as having changed the spot when it moved a colour channel there by more than this (of 255)


def trace_at(trace, x: float, y: float, r: int = WHY_RADIUS):
    """v0.37.31 ('Click any spot on a cleaned page and see which steps changed it and by how much'): for a spot (x, y as shares of the page's
    width and height), each cleaning step of the debug log `trace` (trace_step) that changed it: {"step", "detail", "moved" (largest channel
    move there, 0..255), "before" and "after" (RGB there before and after the step), "darker" (lightness change, + = lighter), "approx"
    (True when the page was cut or turned after that step, so the spot is matched by its share of the page and may be a little off)}.
    In step order, only steps that moved the spot by more than WHY_SEEN. Read from the small step pictures (TRACE_SIDE), so it is a guide,
    not an exact pixel value."""
    out = []
    try:
        items = [e for e in (trace or []) if e.get("thumb")]
        if len(items) < 2:
            return out
        final = items[-1].get("size")
        thumbs = [cv2.imdecode(np.frombuffer(e["thumb"], np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1] for e in items]
        later_geom = [False] * len(items)                          # was the page cut / turned AFTER step k?
        seen = False
        for k in range(len(items) - 1, -1, -1):
            later_geom[k] = seen
            if items[k].get("geometry_changed"):
                seen = True
        for k in range(1, len(items)):
            a, b = thumbs[k - 1], thumbs[k]
            if a.shape != b.shape:                                  # a crop / rotation here: nothing to compare at a spot
                continue

            def at(img):
                h, w = img.shape[:2]
                cx, cy = int(round(min(max(x, 0.0), 1.0) * (w - 1))), int(round(min(max(y, 0.0), 1.0) * (h - 1)))
                return img[max(0, cy - r):cy + r + 1, max(0, cx - r):cx + r + 1].reshape(-1, 3).astype(np.float32).mean(0)
            pa, pb = at(a), at(b)
            moved = float(np.abs(pb - pa).max())
            if moved <= WHY_SEEN:
                continue
            la = float(cv2.cvtColor(pa.reshape(1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2LAB)[0, 0, 0]) * 100.0 / 255.0
            lb = float(cv2.cvtColor(pb.reshape(1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2LAB)[0, 0, 0]) * 100.0 / 255.0
            e = items[k]
            out.append({"step": e.get("step", ""), "detail": e.get("detail", ""), "moved": round(moved, 1),
                        "before": [int(round(v)) for v in pa], "after": [int(round(v)) for v in pb], "lighter": round(lb - la, 1),
                        "approx": bool(later_geom[k] and e.get("size") != final)})
    except Exception:
        return out
    return out


def render_trace_sheet(trace, per_row=6):
    """One picture of the whole log: for every step, the page after it (top) and where it changed the page (below, bright = changed),
    labelled with the step name and the share of the page it changed. Returns uint8 RGB, or None when there is nothing to show."""
    try:
        items = [e for e in (trace or []) if e.get("thumb")]
        if not items:
            return None
        cells = []
        for i, e in enumerate(items):
            a = cv2.imdecode(np.frombuffer(e["thumb"], np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1]
            a = cv2.resize(a, (210, max(1, int(a.shape[0] * 210.0 / a.shape[1]))), interpolation=cv2.INTER_AREA)
            if e.get("heat"):
                h = cv2.imdecode(np.frombuffer(e["heat"], np.uint8), cv2.IMREAD_GRAYSCALE)
                h = cv2.resize(h, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA)
                h = np.repeat(h[:, :, None], 3, 2)
            else:
                h = np.zeros_like(a)
            lab = np.full((34, a.shape[1], 3), 245, np.uint8)
            cv2.putText(lab, ("%d %s" % (i + 1, e["step"]))[:30], (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
            cv2.putText(lab, "size changed" if e.get("geometry_changed") else "changed %.1f%%" % (100 * (e.get("changed") or 0)),
                        (3, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (160, 0, 0), 1, cv2.LINE_AA)
            cells.append(np.vstack([lab, a, h]))
        hh = max(c.shape[0] for c in cells)
        rows = []
        for r in range(0, len(cells), per_row):
            row = cells[r:r + per_row]
            row = [np.vstack([c, np.full((hh - c.shape[0], c.shape[1], 3), 255, np.uint8)]) if c.shape[0] < hh else c for c in row]
            while len(row) < per_row:
                row.append(np.full_like(row[0], 255))
            rows.append(np.hstack([np.pad(c, ((0, 0), (0, 6), (0, 0)), constant_values=255) for c in row]))
        return np.vstack(rows)
    except Exception:
        return None


def trace_summary(trace):
    """The log without the pictures, for trace.json."""
    out = []
    for e in trace or []:
        out.append({k: v for k, v in e.items() if k not in ("thumb", "heat", "_th")})
    return out


def profile_summary(prof, depth=0):
    """A batch profile as plain numbers for the debug log (big arrays are summarised, never dumped)."""
    try:
        if isinstance(prof, dict):
            return {str(k): profile_summary(v, depth + 1) for k, v in prof.items()} if depth < 4 else "..."
        if isinstance(prof, np.ndarray):
            if prof.size <= 12:
                return _json_safe(prof.tolist())
            return {"array": list(prof.shape), "min": float(np.min(prof)), "max": float(np.max(prof)), "mean": float(np.mean(prof))}
        if isinstance(prof, (list, tuple)):
            return [profile_summary(v, depth + 1) for v in prof[:12]] + (["..."] if len(prof) > 12 else [])
        return _json_safe(prof)
    except Exception:
        return None


def clean_array(rgb: np.ndarray, opts: Options, analyze_only: bool = False, _guard: bool = True,
                profile=None, _profile_only: bool = False, progress=None, ref_out=None, _cover_defer: bool = False, _probe=None, trace=None):
    """Clean one page. `progress(step, detail)` (optional) is called as each step starts / finishes so a
    program can show what is happening live; detail "..." means the step has just started.
    `trace` (optional list) collects the debug log: one entry per finished step (see trace_step)."""
    rep = {}
    notes = []
    cover_info = {}                           # a cover's per-edge notes: {side: {"cut", "parts", "held"}}

    _t0 = time.perf_counter()

    def _p(step, detail="..."):
        if progress is not None:
            try:
                progress(step, detail)
            except Exception:
                pass
        if trace is not None and detail != "...":
            try:
                _cur = out                                        # the page as it stands after this step
            except NameError:
                _cur = rgb                                        # (before the page has a working copy)
            trace_step(trace, step, detail, _cur, _t0)
    if _guard:                                               # (the page's own call; the trial passes it makes inside itself go on from the state it has reached)
        cv2.setRNGSeed(0)                                    # v0.36.51: OpenCV's random generator (kmeans starts) carries its state from one page to the next in a process: every page starts from the same state, so the same page gives the same pixels every time
    H, W = rgb.shape[:2]
    rgb_as_received = rgb                                    # (the safety check's "left UNCHANGED" returns THIS, not the trimmed / rebuilt page)
    rep["width"], rep["height"] = W, H
    if opts.convert_only and not analyze_only and not _profile_only:      # v0.36.69: pass through: the page goes out as it came in
        rep["convert_only"], rep["review"] = True, None
        rep["notes"] = "convert only: nothing cleaned"
        if getattr(opts, "footer_banner", True):                           # v0.37.66: but a website's banner is not part of the page
            rgb, _fb = drop_footer_banner(rgb)
            if _fb:
                rep["footer_banner"], rep["height"] = _fb, rgb.shape[0]
                rep["notes"] += "; website banner along the bottom cut off (%d px)" % _fb
        if ref_out is not None:
            ref_out["ref"] = ref_out["plain"] = ref_out["keepcol"] = rgb
        return rgb, rep
    if min(H, W) < 96:
        rep["notes"] = "image too small, left unchanged"
        return rgb, rep

    if trace is not None:
        trace_step(trace, "Original", "the scan as loaded", rgb, _t0)
    if getattr(opts, "untype", "") and _guard and not analyze_only and not _profile_only:      # v0.37.47: typing over the scan goes before anything is measured
        _p("Removing the typing")
        _ut = {}
        try:
            rgb = untype_page(rgb, opts.untype, _ut)
        except Exception as e:
            notes.append("the typing could not be taken off (%s)" % type(e).__name__)
        rgb_as_received = rgb
        if _ut.get("letters") or _ut.get("logo"):
            rep["typing_letters"], rep["typing_logo"] = int(_ut.get("letters", 0)), bool(_ut.get("logo"))
            _bits = (["%d letter(s) filled in from the page round them" % _ut["letters"]] if _ut.get("letters") else []) + (["the Internet Archive's building taken off"] if _ut.get("logo") else [])
            notes.append("typing over the scan removed: " + ", ".join(_bits))
            if trace is not None:
                trace_step(trace, "Typing removed", ", ".join(_bits), rgb, _t0)
    if getattr(opts, "footer_banner", True) and not analyze_only and not _profile_only:
        try:
            _fb = find_footer_banner(rgb)
        except Exception:
            _fb = 0
        if _fb:                                              # v0.37.24: a website's banner is not part of the page: cut before anything is measured
            rgb = np.ascontiguousarray(rgb[:rgb.shape[0] - _fb])
            rgb_as_received = rgb
            H, W = rgb.shape[:2]
            rep["width"], rep["height"] = W, H
            rep["footer_banner"] = int(_fb)
            notes.append("website banner along the bottom cut off (%d px)" % _fb)
            if trace is not None:
                trace_step(trace, "Website banner", "cut off the bottom (%d px)" % _fb, rgb, _t0)
    _pk = normalise_page_kind(getattr(opts, "page_kind", "auto"))       # v0.36.49: "auto" = the program decides (every earlier version); anything else is the person's word for this page
    if _pk != "auto":
        rep["page_kind_set"] = _pk
        notes.append("page type set by hand: %s" % PAGE_KINDS[_pk])
    _p("Analysing the page")
    if not analyze_only and not _profile_only and _pk in ("auto", "digital", "modern") and (_pk == "digital" or (opts.vibrance <= 1.0 and opts.palette <= 1.0 and opts.light_strength <= 1.0)):
        _dg = digital_original(rgb) or (0.0001 if _pk == "digital" else 0.0)      # a modern digital page: converted, nothing else (v0.36.36); set by hand it needs no proof
        _designed = False
        if not _dg and _pk == "auto" and not opts.cover and opts.consistency and not modern_release_page(rgb.shape[1], rgb.shape[0]) and designed_ground_page(rgb, profile):
            _dg, _designed = 0.0001, True                                         # v0.36.61: a parchment-ground page in a white modern book (not a Modern-size release page: those have their own printed-ground rules, Deadpool 124)
        if _dg:
            rep["digital_original"] = round(_dg, 4)
            rep["page_kind"], rep["page_kinds"] = "digital", ["digital"]
            rep["clean_page"] = True
            rep["review"] = None
            rep["notes"] = ("this page's ground is a designed one (a strong colour such as parchment, or a grey wash printed to the page edge on black) while the rest of the book is on white: it is the page's design, so it is only converted (set the Page type by hand to change that)" if _designed else
                            "modern digital page (pure white balloons and lettering inside the picture): nothing needed cleaning, so it is only converted")
            if ref_out is not None:
                ref_out["ref"] = ref_out["plain"] = ref_out["keepcol"] = rgb
            if trace is not None:
                trace_step(trace, "Result", "modern digital page: left as it is (only converted)", rgb, _t0)
            return rgb, rep
    if not opts.cover and not analyze_only and not _profile_only and _pk in ("auto", "modern") and (_pk == "modern" or modern_release_page(W, H)):
        rep["modern_release"] = True                         # (v0.36.50: marked whatever the trim settings are: the colour steps read it too)
    if forced(opts, "ink_fix") and opts.color:
        opts = replace(opts, ink_fix=True, edge_ink_fix=True)                           # v0.36.97: forced: every stain on printed colour, not only those from the edge
    if rep.get("modern_release") and (opts.trim_edges or opts.deskew or opts.centre_art):
        opts = replace(opts, trim_edges=opts.trim_edges and forced(opts, "fix_frame"), deskew=opts.deskew and forced(opts, "deskew"),
                       centre_art=opts.centre_art and forced(opts, "centre_art"))      # a modern release page: nothing to crop, trim, straighten or centre (v0.36.47), unless forced (v0.36.97)
        notes.append("modern release page (%d x %d px%s): not cropped, trimmed, straightened or centred" % (W, H, ", set by hand" if _pk == "modern" else ", the Modern canvas size"))
    if opts.fix_frame:
        _p("Page edge")
        trimmed = (0, 0, 0, 0)
        if opts.trim_edges:
            _held = {}
            rgb, trimmed, _sl = trim_scan_edges(rgb, cover=opts.cover, info=_held)
            if not opts.cover:                                  # a strip of pale scanner bed (the black-edge trim cannot see it)
                _bi = {}
                try:
                    rgb, _bed = trim_bed_edges(rgb, info=_bi)
                except Exception:
                    _bed = (0, 0, 0, 0)
                if _bi.get("floor"):
                    rep["pale_margin_kept"] = list(_bi["floor"])         # (v0.36.45) paper margin kept in front of dark art: the smudge pass protects the panel's edge there
                if any(_bed):
                    trimmed = tuple(int(a) + int(b) for a, b in zip(trimmed, _bed))
                    rep["bed_trim"] = list(_bed)
            rep["trim"] = list(trimmed)
            if opts.cover:
                for _s, _v in zip(("left", "top", "right", "bottom"), trimmed):
                    if _v:
                        cover_info[_s] = {"cut": int(_v), "parts": ["dark edge"], "held": None}
                for _s, _why in _held.items():
                    cover_info.setdefault(_s, {"cut": 0, "parts": [], "held": _why})
            if any(trimmed):
                notes.append("%s trimmed (left %d, top %d, right %d, bottom %d px)%s" % ((("scan edge (black and pale bed)" if sum(trimmed) > sum(rep["bed_trim"]) else "pale scanner-bed edge") if rep.get("bed_trim") else "black scan edge",) + trimmed + (
                    ", paper margin added back to keep the page size" if (opts.extend_page and not opts.cover) else "",)))
            H, W = rgb.shape[:2]
            rep["width"], rep["height"] = W, H
        if opts.trim_edges and opts.cover:        # printed to the edge: dark runs are art unless a scan edge was accepted on that side
            _xm = edge_run_mask(rgb, sides={n for n, v in zip(("left", "top", "right", "bottom"), trimmed) if v}) if any(trimmed) else None
        else:
            _xm = edge_run_mask(rgb) if opts.trim_edges else None
        rgb, ff = fill_frame(rgb, extra=_xm)
        if any(trimmed) and opts.extend_page and not opts.cover:      # a cover is trimmed to its artwork: no invented margin
            rgb = extend_page(rgb, trimmed)
            rep["extended"] = True
            H, W = rgb.shape[:2]
            rep["width"], rep["height"] = W, H
        rep["frame_fill"] = round(ff, 4)
        if ff:
            notes.append("black slide-frame edge at the page border replaced with paper margin (%.1f%% of the page)" % (100 * ff))
        _bits = []
        if any(trimmed):
            _bits.append("trimmed " + ", ".join("%s %d px" % (nm, v) for nm, v in zip(("left", "top", "right", "bottom"), trimmed) if v)
                         + (" and paper margin added back" if (opts.extend_page and not opts.cover) else ""))
        if ff:
            _bits.append("replaced %.1f%% of the page" % (100 * ff))
        _p("Page edge", "; ".join(_bits) if _bits else "no black frame edge found")
    paper0 = analyze_paper(rgb)
    if paper0 is None:
        notes.append("no paper found")
    noise, _src = estimate_noise(rgb, paper0)
    rep["noise_sigma"] = round(noise, 2)

    # --- deskew
    angle, conf, n = (0.0, 0.0, 0)
    if opts.deskew and not _profile_only:
        _p("Straighten")
        angle, conf, n = estimate_skew(rgb, opts.max_angle)
    rep["angle"] = round(angle, 2)
    rep["skew_conf"] = round(conf, 2)
    do_rotate = opts.deskew and (opts.min_angle <= abs(angle) <= opts.max_angle or (forced(opts, "deskew") and FORCE_MIN_ANGLE <= abs(angle) <= opts.max_angle))
    if opts.deskew and not do_rotate:
        if abs(angle) > opts.max_angle:
            notes.append("skew %.1f deg exceeds limit, not rotated" % angle)
        elif n and conf < 0.55:
            notes.append("skew evidence weak")
    if not do_rotate:
        rep["angle"] = 0.0
    if opts.deskew and not _profile_only:
        _p("Straighten", "rotating %+.2f deg" % angle if do_rotate else "not needed")

    if analyze_only:
        Y = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        bs, _ = estimate_blur_sigma(Y)
        rep["blur_sigma"] = None if bs is None else round(bs, 2)
        if paper0 is not None:
            fit = fit_paper_field(paper0)
            if fit is not None:
                field, mask = fit
                rep["paper_before"] = hexcol(np.median(paper0["small"][mask], axis=0))
        rep["notes"] = "; ".join(notes)
        return rgb, rep

    out = rgb
    if do_rotate:
        out = rotate_image(out, angle, opts.rotate_edges)
    early = {"cut": (0, 0, 0, 0), "bind": {}}       # a cover's geometry cut, decided right after the paper step (see below)

    _rot_memo = {}

    def _rot(img):
        """The original in the geometry of the result: straightened, and with the same early cover cut.
        v0.36.58: the original is asked for about ten times per page (each step that compares with it); the straightened copy is worked out once per cut and handed out as a copy
        (a Lanczos warp of a full page is 0.2 s). A page that is not rotated and not cut is returned as it was, as before."""
        l_, t_, rr_, b_ = early["cut"]
        if not (do_rotate or l_ or t_ or rr_ or b_):
            return img
        key = (id(img), img.shape, (l_, t_, rr_, b_), angle, do_rotate, opts.rotate_edges)
        hit = _rot_memo.get("last")
        if hit is not None and hit[0] == key and hit[1] is img:
            return hit[2].copy()
        r_ = rotate_image(img, angle, opts.rotate_edges) if do_rotate else img
        if l_ or t_ or rr_ or b_:
            h_, w_ = r_.shape[:2]
            r_ = np.ascontiguousarray(r_[t_:h_ - b_, l_:w_ - rr_])
        _rot_memo["last"] = (key, img, r_)
        return r_.copy()

    # --- v0.37.34: the two halves of a spread brought together at the fold, before anything is measured on the page
    if opts.color and getattr(opts, "spread_match", True) and not opts.cover and not _profile_only and not rep.get("digital_original") \
            and out.shape[1] >= SPREAD_ASPECT * out.shape[0]:
        _p("Spread halves")
        try:
            out, _si = match_spread_halves(out)
        except Exception:
            _si = None
        rep["spread_match"] = _si
        _pct = lambda v: "/".join("%+.0f" % (100 * (np.exp(x) - 1)) for x in v)
        if _si:
            notes.append("two-page spread: the halves were scanned differently (the right half %s%% R/G/B at the fold); both brought halfway to meet" % _pct(_si["step"]))
        _p("Spread halves", "halves matched at the fold (right half %s%% R/G/B)" % _pct(_si["step"]) if _si else "halves already match")

    # --- paper colour / stains / illumination
    lum_gain = 1.0
    done = False
    stain_dir = depth_map = tint_w = None
    if opts.color:
        _p("Paper colour & stains")
        _pb = None
        if opts.cover:
            try:
                _pb = printed_border(out)                  # v0.36.35: a printed (yellow) border is not paper: it is neither whitened nor trimmed
            except Exception:
                _pb = None
        if _pb:
            rep["printed_border"] = _pb
            notes.append("the coloured margin of this cover is printed colour, not paper (it is %.0f chroma, the white inside the picture %.0f): paper colour left alone" % (_pb["margin"], _pb["white"]))
        _fb = None
        if not _pb and not opts.cover and _pk == "full_bleed":
            _fb = {"set_by_hand": True}                    # v0.36.49: the person says there is no paper margin on this page
        elif not _pb and not opts.cover and _pk in ("auto", "modern"):       # (Modern release by hand is about size and trimming only: the page is still looked at)
            try:
                _fbv, _fbr = full_bleed_page(out)
                _fb = _fbr if _fbv else None
            except Exception:
                _fb = None
        if _fb:                                            # v0.36.45: full-bleed art: the pale pixels are inside the picture, so there is no paper to level
            rep["full_bleed"] = _fb
            notes.append("no paper margin on this page (the pale pixels are inside the art): paper colour and stain levelling left alone")
        _pg_ = None
        if not _pb and not _fb and _pk == "printed_ground":
            _pg_ = {"set_by_hand": True}                   # v0.36.49
        elif not _pb and not _fb and _pk in ("auto", "modern"):
            try:
                _pgv, _pgr = printed_ground_page(out)
                _pg_ = _pgr if _pgv else None
            except Exception:
                _pg_ = None
        if not _pb and not _fb and not _pg_ and not opts.cover and _pk in ("auto", "modern"):
            try:
                _dgs = dark_ground_page(out)               # v0.36.47: a shaded wall and floor round the figures, connected to the page edge, is not paper either
            except Exception:
                _dgs = 0.0
            if _dgs:
                _pg_ = {"dark_ground": round(float(_dgs), 3)}
        if _pg_:                                           # v0.36.45: a dim violet / blue ground over the whole page is a printed background, not paper
            rep["printed_ground"] = _pg_
            if "dark_ground" in _pg_:
                notes.append("the ground of this page is printed (a shaded wall and floor, %.0f%% of what looked like paper is much darker than the rest): paper colour and stain levelling left alone" % (100 * _pg_["dark_ground"]))
            elif _pg_.get("set_by_hand"):
                notes.append("the ground of this page is printed (set by hand, not paper): paper colour and stain levelling left alone")
            else:
                notes.append("the ground of this page is printed (a dim %s, not paper): paper colour and stain levelling left alone" % "violet-blue")
        res = None if (_pb or _fb or _pg_) else correct_paper_field(out, opts, notes, profile)
        if res is not None:
            out, st = res
            done = True
            stain_dir, depth_map, tint_w = st.get("stain_dir"), st.get("depth_map"), st.get("tint_w")
            if st.get("ref") is not None:
                rep["ref_paper_rgb"] = st["ref"]
            rep.update({k: v for k, v in st.items() if k not in ("lum_gain", "ref", "matched", "stain_dir", "depth_map", "tint_w")})
            if st.get("matched"):
                notes.append("paper matched to batch")
            if st.get("paper_after") != st.get("paper_before"):   # strong corrections amplify noise: re-measure it
                p2 = analyze_paper(out)
                noise, _src = estimate_noise(out, p2)
                rep["noise_sigma"] = round(noise, 2)
    if opts.color:
        _p("Paper colour & stains", "%s -> %s" % (rep.get("paper_before"), rep.get("paper_after"))
           if rep.get("paper_before") and rep.get("paper_after") and rep["paper_before"] != rep["paper_after"] else "not needed")
    if opts.color and (opts.ink_fix or opts.edge_ink_fix):
        _p("Stain on printed colour")
        pre_ink = out
        ink = correct_ink_residual(out, opts, notes, stain_dir=stain_dir, depth_map=depth_map, aged=_aged_page(rep))
        if ink is not None and not opts.ink_fix:          # only stains that start at the page edge; the rest is manual
            zone = opts.edge_zone_in / max(opts.page_width_in, 1.0) * out.shape[1]
            kept, kfrac = edge_started_only(pre_ink, ink[0], zone)
            if kfrac <= 0:
                ink = None
            else:
                ink = (kept, dict(ink[1], ink_area=kfrac))
        if ink is not None and tint_w is not None:        # a printed background (a yellow text panel) is not a stain on the ink: leave it as it was
            tw = cv2.resize(tint_w, (out.shape[1], out.shape[0]), interpolation=cv2.INTER_LINEAR)[..., None]
            blended = (pre_ink * tw + ink[0] * (1.0 - tw)).astype(out.dtype)
            moved = float((_cmax(np.abs(blended - pre_ink)) > 0.012).mean())
            ink = (blended, dict(ink[1], ink_area=min(ink[1]["ink_area"], moved))) if moved >= INK_MIN_AREA else None
        _p("Stain on printed colour", "removed from %d%% of the page" % max(1, round(ink[1]["ink_area"] * 100))
           if ink is not None else "none found")
        if ink is not None:
            out, st_ink = ink
            rep["ink_area"], rep["ink_gain"] = st_ink["ink_area"], st_ink["ink_max_gain"]
            notes.append("stain on printed colour levelled (%d%% of the page)" % max(1, round(st_ink["ink_area"] * 100)))
    if opts.color and not done and paper0 is not None and (forced(opts, "color") or (not rep.get("printed_border") and not rep.get("full_bleed") and not rep.get("printed_ground"))):
        paper = analyze_paper(out) if do_rotate else paper0
        if paper is not None and opts.cover and paper_reaches_edges(paper) < COVER_PAPER_EDGE_MIN:
            notes.append("no paper margin on this cover (the pale pixels are inside the art): paper colour left alone")      # v0.36.35
            rep["paper_edge"] = round(paper_reaches_edges(paper), 3)
            paper = None
        if paper is not None:
            out, st = correct_paper(out, paper, opts, notes)
            rep.update({k: v for k, v in st.items() if k != "lum_gain"})
            lum_gain = st.get("lum_gain", 1.0)
    if (opts.cover or forced(opts, "crop_cover")) and opts.crop_cover and not _profile_only:
        # A cover keeps only real picture. Right after the paper colour is corrected (that needs the scan's own margins to measure
        # the paper, so it runs on the whole straightened scan) everything that is not picture is cut: the empty corner wedges the
        # straightening leaves, and the binding strip with its crease. Every later step then works on the picture only.
        wedge = (0, 0, 0, 0)
        if do_rotate and opts.rotate_edges == "pad":
            try:
                wedge = rotated_page_cuts(rgb.shape[1], rgb.shape[0], angle)
            except Exception:
                wedge = (0, 0, 0, 0)
        hh_, ww_ = out.shape[:2]
        if any(wedge) and (ww_ - wedge[0] - wedge[2] < 0.6 * ww_ or hh_ - wedge[1] - wedge[3] < 0.6 * hh_):
            wedge = (0, 0, 0, 0)
        bind = {}
        try:
            bind = cover_binding_cut(out)
            if (wedge[0] or wedge[2]) and not (bind.get("left") and bind.get("right")):
                # (a crooked cover's empty corner wedge pushes the crease further in: look again beyond the wedge)
                _w0, _w2 = wedge[0], wedge[2]
                _in = cover_binding_cut(np.ascontiguousarray(out[:, _w0:out.shape[1] - _w2]))
                if _in.get("left") and not bind.get("left"):
                    bind["left"] = _in["left"] + _w0
                if _in.get("right") and not bind.get("right"):
                    bind["right"] = _in["right"] + _w2
        except Exception:
            bind = {}
        wedge = (max(wedge[0], bind.get("left", 0)), wedge[1], max(wedge[2], bind.get("right", 0)), wedge[3])
        if any(wedge):
            _p("Cover edge", "cutting the straightened corners / binding strip")
            out = np.ascontiguousarray(out[wedge[1]:hh_ - wedge[3], wedge[0]:ww_ - wedge[2]])
            early["cut"], early["bind"] = wedge, bind
            rep["cover_early"] = [int(v) for v in wedge]
            rep["width"], rep["height"] = out.shape[1], out.shape[0]
    scan = rgb
    if opts.color and not opts.cover and not _profile_only and rep.get("paper_after") and _pk in ("auto", "paper"):
        # v0.37.65 (Love Tales 51, page 35): a page in black ink only, its paper yellow in patches with the pink print of the other side showing through: the colour steps took
        # that for faded printed colour and made it stronger. All of it goes, here, before them; and they are given the scan without it to compare with.
        _bi = 0.0
        try:
            if black_ink_page(rgb):
                _l = cv2.cvtColor(cv2.GaussianBlur(cv2.resize(out, (700, max(8, int(700 * out.shape[0] / out.shape[1]))), interpolation=cv2.INTER_AREA), (0, 0), 2.0).astype(np.float32), cv2.COLOR_RGB2LAB)
                _on = _l[..., 0] > 75
                _pale = _l[_on][:, 1:]
                _m = np.median(_pale[np.hypot(_pale[:, 0], _pale[:, 1]) <= np.percentile(np.hypot(_pale[:, 0], _pale[:, 1]), 40)], axis=0)
                _bi = float((np.linalg.norm(_pale - _m, axis=1) > 8.0).mean())
        except Exception:
            _bi = 0.0
        if _bi > BLACK_PAGE["uneven"]:
            _p("Black ink page")
            out = _paper_only(out)
            _pc0 = _hex_to_rgb01(rep.get("paper_before"))
            rgb = _paper_only(rgb, _pc0 if _pc0 is not None else (1.0, 1.0, 1.0))
            rep["black_page"] = round(_bi, 4)
            notes.append("a page printed in black only: the yellow and pink on its paper (%.0f%% of the paper) are stain and print showing through from the other side, taken out" % (100 * _bi))
            _p("Black ink page", "stain and show-through taken off the paper (%.0f%% of it)" % (100 * _bi))
    tg_w = None
    ph_ref = ph_w = None                    # v0.36.45: a photograph on the page is kept as scanned (hold_photo), not whitened / saturated / blocked up
    if not _profile_only:
        try:
            ph_ref = _rot(rgb)
            ph_w = photo_mask(ph_ref)
        except Exception:
            ph_ref = ph_w = None
        if ph_w is not None:
            out = hold_photo(out, ph_ref, ph_w)
            rep["photo"] = round(float((ph_w > 0.5).mean()), 4)
            notes.append("photograph (%.0f%% of the page) kept as scanned: it is not paper and not faded print" % (100 * rep["photo"]))
        if ph_ref is not None:
            tg_w = text_ground_mask(ph_ref, skip=ph_w, printed=bool(rep.get("printed_ground")))
            if tg_w is not None:
                rep["text_ground"] = round(float((tg_w > 0.5).mean()), 4)
                notes.append("a pale graphic behind running text (%.0f%% of the page) is cleaned or only lightly enhanced, never stronger or darker than the lettering can stand" % (100 * rep["text_ground"]))
    light = []
    if opts.levels:
        _p("Lighting")
    dark_is_print = False
    if opts.levels and opts.light_strength > 0 and opts.black_anchor > 0:
        try:                                    # a cover whose dark outlines are coloured print has no faded black ink to stretch (v0.36.30)
            _pc = black_ink_core(out)
            dark_is_print = bool(_pc and _pc.get("coloured"))
        except Exception:
            dark_is_print = False
    out = tone(out, opts, notes, whites_done=("paper_after" in rep), light=light, profile=profile, rep=rep, dark_is_print=dark_is_print)
    rep["lighting"] = ", ".join(light)
    if opts.levels:
        _p("Lighting", ", ".join(light) if light else "not needed")
    _dg_ground = "dark_ground" in (rep.get("printed_ground") or {}) or bool((rep.get("printed_ground") or {}).get("set_by_hand"))     # v0.36.47: a printed shaded wall and floor (not paper) keeps its own colour
    if opts.color and opts.edge_paper and _dg_ground and not forced(opts, "edge_paper"):
        rep["edge_paper"] = 0.0                                   # v0.36.47: the 'paper' along this page's edges is a printed wall: no stain to clean (it left pale blotches)
        _p("Edge stain on paper", "left alone: the page's ground is printed (shaded wall and floor)")
    if opts.color and opts.edge_paper and (not _dg_ground or forced(opts, "edge_paper")):
        _p("Edge stain on paper")
        try:
            out, efrac = clean_edge_paper(out, opts.edge_zone_in / max(opts.page_width_in, 1.0) * out.shape[1], ref=_rot(rgb))
        except Exception:
            efrac = 0.0
        rep["edge_paper"] = round(efrac, 4)
        if efrac > 0:
            notes.append("stain on the page margin / edges cleaned (%.1f%% of the page)" % (100 * efrac))
        _p("Edge stain on paper", "cleaned (%.1f%% of the page)" % (100 * efrac) if efrac > 0 else "none found")
    if _profile_only:
        if opts.black_anchor > 0:                       # the page's black ink (lettering / balloon outlines), for the batch's shared black
            try:
                _bc = black_ink_core(out)
                rep["black_core"] = None if (_bc and _bc.get("coloured")) else _bc
            except Exception:
                rep["black_core"] = None
        rep["notes"] = "; ".join(notes)
        return out, rep

    # --- denoise
    if opts.denoise > 0:
        _p("Noise reduction")
    out, h = denoise(out, rep.get("noise_sigma", noise), lum_gain if not done else 1.0, opts)
    rep["denoise_h"] = None if h is None else round(h, 1)
    if opts.denoise > 0:
        _p("Noise reduction", "applied (strength %.1f)" % h if h is not None else "not needed")

    # --- deblur
    if opts.deblur > 0:
        _p("Sharpen / deblur")
        bs, ne = estimate_blur_sigma(cv2.cvtColor(out, cv2.COLOR_RGB2GRAY))
        rep["blur_sigma"] = None if bs is None else round(bs, 2)
        if bs is None:
            notes.append("too few strong edges to measure blur")
        else:
            sd = math.sqrt(max(bs ** 2 - 0.6 ** 2, 0.0)) * opts.deblur
            sd = min(sd, 1.6)
            if forced(opts, "deblur"):
                sd = max(sd, FORCE_MIN_BLUR)                    # v0.36.97: forced on: sharpen even a page measured as sharp
            if sd >= 0.55:
                iters = int(np.clip(round(8 + 3 * sd), 8, 16))
                pre = out
                out = deblur(pre, sd, opts.deblur, iters)
                # Sharpening must make lettering crisper, never heavier: if it spreads the dark ink, back it off
                # until the amount of dark ink is within 2% of what the page had before.
                Yp = cv2.cvtColor(pre, cv2.COLOR_RGB2GRAY)
                light = cv2.GaussianBlur(Yp, (0, 0), 7.0) > 0.60        # lettering and linework on light ground
                nl = max(1, int(light.sum()))
                dark = lambda a: float(((cv2.cvtColor(a, cv2.COLOR_RGB2GRAY) < 0.35) & light).sum()) / nl
                d0, d1 = dark(pre), dark(out)
                if d1 > d0 * 1.02 + 1e-4:
                    post = out
                    lo, hi = 0.0, 1.0
                    for _ in range(7):
                        mid = 0.5 * (lo + hi)
                        if dark(pre + (post - pre) * mid) <= d0 * 1.02 + 1e-4:
                            lo = mid
                        else:
                            hi = mid
                    out = pre + (post - pre) * lo
                    notes.append("sharpening reduced to keep lettering from getting heavier (%d%%)" % round(lo * 100))
                rep["deblur_sigma"] = round(sd, 2)
        _p("Sharpen / deblur", "sharpened (blur ~%.1f px)" % rep["blur_sigma"] if rep.get("deblur_sigma") else "not needed")

    rep["enhance_relax"] = round(noise_relax(rep.get("noise_sigma")), 2)          # v0.36.41: how much of the stronger (0.36.40) colour / black-point limits this scan may use (1 = all, 0 = the 0.36.39 limits: a noisy scan)

    # --- colour: strengthen printed colour that the cleaning faded (hue of the original, lightness unchanged)
    if opts.restore_colour > 0 and opts.color:
        _p("Colour strength")
        ref_c = _rot(rgb)
        try:
            out, cfrac = restore_colour(ref_c, out, opts.restore_colour, reach=opts.colour_reach, headroom=(RESTORE_HEADROOM_COVER if opts.cover else _relaxed(RESTORE_HEADROOM_COVER, RESTORE_HEADROOM, noise_relax(rep.get("noise_sigma")))))
        except Exception:
            cfrac = 0.0
        rep["colour_restored"] = round(cfrac, 4)
        if cfrac > 0:
            notes.append("faded printed colour strengthened (%.1f%% of the page)" % (100 * cfrac))
        _p("Colour strength", "faded colours strengthened (%.1f%% of the page)" % (100 * cfrac) if cfrac > 0 else "no faded colour")

    black_info = None                           # the page's own black, read from the lettering / balloon outlines BEFORE the lettering step darkens faint letters
    black_coloured = bool(dark_is_print)          # judged once, on the page before Lighting (lifting the midtones changes what counts as a balloon, so the later read can differ)
    if opts.black_anchor > 0:
        try:
            black_info = black_ink_core(out, noise_relax(rep.get("noise_sigma")))
        except Exception:
            black_info = None
        if black_info is not None and black_info.get("coloured"):
            black_info, black_coloured = None, True      # a blue cover: its dark 'outlines' are printed colour. No black point from it, and none borrowed from the batch either
        if black_coloured:
            black_info = None
        pb = (profile or {}).get("black")
        if pb:                                  # a batch black saved by an older version may itself be a coloured 'black' (a blue cover in the batch): never believed
            try:
                _pl = cv2.cvtColor(np.asarray(pb["core"], np.float32).reshape(1, 1, 3), cv2.COLOR_RGB2LAB)[0, 0]
                if float(np.hypot(_pl[1], _pl[2])) > BLACK_ANCHOR_CHROMA_MAX:
                    pb = None
            except Exception:
                pb = None
        if pb and not black_coloured:           # the batch's black: a page with nothing readable borrows it; a page close to it takes it (pages match)
            if black_info is None:
                _own = rep.get("own_black_lo")
                _bl = float(np.asarray(pb["core"], np.float32) @ LUMA)
                if _own is not None and _own <= BLACK_ALREADY_DEEP and _own < 0.5 * _bl:
                    pass                        # v0.36.34: this page's own blacks are already deep (a cover printed in a deeper black than the interior pages): the batch's lifted black would only darken every colour on it
                else:
                    black_info = {"core": list(pb["core"]), "from": ["the batch"]}
            elif float(np.abs(np.array(black_info["core"]) - np.array(pb["core"])).max()) <= PROFILE_BLACK_TOL:
                black_info = {"core": list(pb["core"]), "from": list(black_info["from"]) + ["the batch"]}
    if tg_w is not None:                    # v0.36.45: the colour strength step has been through the graphic behind the text: it is held to the scan plus a light enhancement
        out = keep_faded_behind_text(out, ph_ref, tg_w)
    # --- lettering: sharpen blurred letters, thin bled ones, darken faint ones (only inside detected lettering)
    if opts.lettering > 0:
        _p("Lettering")
        _pre_l = out
        out, li = enhance_lettering(out, opts.lettering)
        if tg_w is not None and out.shape == _pre_l.shape and tg_w.shape == out.shape[:2]:
            # v0.36.45: a column of running text on a graphic is not balloon lettering: the 'bled letters thinned / faint letters darkened' judgement sees the graphic as bleed and left
            # some words thin and others heavy. There the letters stay as the earlier steps made them (the scan's own weight).
            out = (_pre_l * tg_w[..., None] + out * (1.0 - tg_w[..., None])).astype(out.dtype)
        rep["lettering_info"] = li
        bits = []
        if li["sharpen"]:
            bits.append("blurred letters sharpened")
        if li["thin"]:
            bits.append("bled letters thinned")
        if li["darken"]:
            bits.append("faint letters darkened %d%%" % round(100 * li["darken"]))
        rep["lettering"] = ", ".join(bits)
        if bits:
            notes.append("lettering: " + ", ".join(bits))
        _p("Lettering", rep["lettering"] if bits else ("already clear" if "core" in li else "no lettering found"))

    # --- thin blobbed lettering (opt-in)
    if opts.thin_text > 0:
        _p("Lettering weight")
        out, tf = thin_strokes(out, opts.thin_text)
        _p("Lettering weight", "thinned (strength %.2f)" % opts.thin_text)
        rep["thinned"] = round(opts.thin_text, 2)
        if tf > 0.002:
            notes.append("lettering/narrow lines thinned (strength %.2f)" % opts.thin_text)

    if ph_w is not None:
        out = hold_photo(out, ph_ref, ph_w)
    if tg_w is not None:
        out = keep_faded_behind_text(out, ph_ref, tg_w)
    if ref_out is not None:                  # the original in the same geometry as the result (for 'Keep as is')
        ref_out["ref"] = _rot(scan)

    # --- fidelity guard
    if _probe is not None and not _guard:        # a retry: its safety numbers are taken here, on the same footing as the first check (before the newsstand colour / enrichment)
        try:
            _pref = _rot(rgb)
            _probe["fid"] = fidelity(_pref, out)
        except Exception:
            pass
    if _guard:
        _p("Safety check")
        ref = _rot(rgb)
        e, t = fidelity(ref, out)
        _p("Safety check", "lettering and lines match the original %d%%" % round(100 * e))
        rep["fidelity_edge"], rep["fidelity_tone"] = round(e, 3), round(t, 3)
        _lines = page_line_share(ref)                       # v0.36.93: a blank page has no layout to compare (see FIDELITY_EMPTY_LINES)
        if _lines < FIDELITY_EMPTY_LINES:
            rep["fidelity_lines"] = round(_lines, 4)
        if not fidelity_ok(e, t, _lines):
            # Not convincingly the same picture: retry with only the gentlest fixes, first without denoise / sharpen,
            # then also without matching the page to the rest of the batch (a book-wide paper / black reference can
            # move the light and dark layout of a heavily shaded page just past the limit).
            safe = replace(opts, denoise=0.0, deblur=0.0)
            e2 = t2 = 0.0
            for _stage, (_o, _what) in enumerate(((safe, "denoise/sharpen dropped"),
                                                  (replace(safe, consistency=False),
                                                   "denoise/sharpen and batch matching dropped"),
                                                  (replace(opts, **{**PRESETS["light"], "consistency": False}),
                                                   "retried at the Gentle strength"))):
                if _stage == 1 and (not opts.consistency or profile is None):
                    continue                                # nothing more to drop at this stage
                if _stage == 2 and all(getattr(opts, _k) == _v for _k, _v in PRESETS["light"].items()):
                    break                                   # already Gentle
                _pr = {}
                out2, rep2 = clean_array(scan, _o, False, _guard=False, profile=profile, _cover_defer=True, _probe=_pr)
                if "fid" in _pr:
                    e2, t2 = _pr["fid"]
                else:
                    ref2 = rotate_image(scan, rep2["angle"], opts.rotate_edges) if rep2.get("angle") else scan
                    _ec = rep2.get("cover_early")
                    if _ec and any(_ec):
                        ref2 = np.ascontiguousarray(ref2[_ec[1]:ref2.shape[0] - _ec[3], _ec[0]:ref2.shape[1] - _ec[2]])
                    _rt2 = rep2.get("rotate_trim")
                    if _rt2 and any(_rt2):
                        ref2 = np.ascontiguousarray(ref2[_rt2[1]:ref2.shape[0] - _rt2[3], _rt2[0]:ref2.shape[1] - _rt2[2]])
                    _cs2 = rep2.get("centre_shift")
                    if _cs2:
                        ref2 = shift_page(ref2, _cs2["cut"], _cs2["add"])
                    e2, t2 = fidelity(ref2, out2)
                if fidelity_ok(e2, t2, _lines):
                    rep2.update(fidelity_edge=round(e2, 3), fidelity_tone=round(t2, 3),
                                notes="fidelity guard: " + _what + "; " + rep2.get("notes", ""))
                    if (opts.cover or forced(opts, "crop_cover")) and opts.crop_cover:   # the cuts were decided on the retry's own paper-corrected page
                        _cuts = rep2.get("cover_late") or [0, 0, 0, 0]
                        out2, _ = _apply_cover_cut(out2, out2, _cuts)
                        try:
                            out2, _s_, _x_ = fill_cover_slivers(out2, out2)
                        except Exception:
                            pass
                        rep2["width"], rep2["height"] = out2.shape[1], out2.shape[0]
                    return out2, rep2
            rep["notes"] = "fidelity guard: page left UNCHANGED"
            rep.update(angle=0.0, fidelity_edge=round(e2, 3), fidelity_tone=round(t2, 3))
            for k in ("paper_after", "denoise_h", "deblur_sigma"):
                rep.pop(k, None)
            rgb = rgb_as_received
            rep["width"], rep["height"] = rgb.shape[1], rgb.shape[0]
            for k in ("trim", "bed_trim", "extended", "frame_fill", "cover_early", "cover_late", "cover_crop", "rotate_trim", "centre_shift"):
                rep.pop(k, None)
            rep["review"] = review_reason(rep, rgb)
            return rgb, rep

    clean_page = bool(opts.color and opts.vibrance <= 1.0 and opts.palette <= 1.0 
                      and page_already_clean(rep, black_core=(black_info or {}).get("core")))
    rep["clean_page"] = clean_page
    if clean_page:
        notes.append("page already clean (white paper, black ink and colour need nothing): printed colour, black ink and light were left as scanned")
        _p("Newsstand colour", "page already clean: left as scanned")
    _modern_rel = bool(rep.get("modern_release"))             # v0.36.50: the Golden Age ink palette is for old print, not for a modern release page
    if opts.palette > 0 and opts.color and not clean_page and _dg_ground and not forced(opts, "palette"):
        _p("Newsstand colour", "left alone: the page's ground is printed (shaded wall and floor)")
    elif opts.palette > 0 and opts.color and not clean_page and _modern_rel and not forced(opts, "palette"):
        _p("Newsstand colour", "left alone: a modern release page (its inks are not Golden Age inks)")
    if opts.color and opts.blend_colour > 0.0 and (forced(opts, "blend_colour") or (not opts.cover and _aged_page(rep))):
        _p("Even pale areas")                       # v0.36.82: a pale tint (skin) gets one colour per outlined area before the colour steps multiply its blotches (after the lettering step: changed earlier, a face beside a balloon changed what it took for letters)
        try:
            out, _pa = even_pale_areas(out, _rot(rgb), float(opts.blend_colour), paper=rep.get("paper_before"), paper_now=rep.get("paper_after"))
        except Exception:
            _pa = {"areas": 0, "share": 0.0}
        rep["pale_areas"] = _pa
        if _pa.get("areas"):
            notes.append("skin given one even colour in %d outlined area(s) (%.1f%% of the page) before the colour steps" % (_pa["areas"], 100 * _pa["share"]))
        _p("Even pale areas", "%d area(s), %.1f%% of the page" % (_pa.get("areas", 0), 100 * _pa.get("share", 0.0)) if _pa.get("areas") else "nothing to even")
    if opts.palette > 0 and opts.color and (forced(opts, "palette") or (not clean_page and not _dg_ground and not _modern_rel)):       # newsstand colour: after the safety check (colour only, no edge moves)
        _p("Newsstand colour")
        pf = 0.0
        try:
            ref_p = None if rep.get("printed_border") else _rot(rgb)       # (the original is judged with its 'paper' made white; a printed yellow border is not paper, and doing so turned faces pink)
            out, pf = match_palette(out, opts.palette, ref=ref_p, art_band=not opts.cover)   # (v0.37.3: inside pages only - Shadow 2's cover moved)
        except Exception:
            pf = 0.0
        rep["palette"] = round(pf, 4)
        if pf > 0.001:
            notes.append("printed colour moved toward the Golden Age comic inks (%.0f%% of the page)" % (100 * pf))
        _p("Newsstand colour", "printed colour moved toward the comic inks on %.0f%% of the page" % (100 * pf) if pf > 0.001 else "colours already match the comic inks")
    review_img = out                           # the checks and the review flag are judged on the page before the black / colour steps below (they move tones, so shadowed paper must still count as paper)
    if opts.black_anchor > 0 and (not clean_page or forced(opts, "black_anchor")):   # the lettering is black ink: its black point becomes the page's
        _p("Black from lettering")
        try:
            if black_info is None:
                ba = {"skipped": BLACK_COLOURED_SKIP if black_coloured else "no lettering or balloon outline dark enough to read the page's black from"}
            else:
                _bs = opts.black_anchor * (NEUTRAL_PRINT_BLACK if neutral_print_page(rep) else 1.0)      # v0.36.76
                out, ba = apply_black_anchor(out, black_info, _bs, noise_relax(rep.get("noise_sigma")))
        except Exception:
            ba = None
        rep["black_anchor"] = ba
        _bp_txt = "/".join(str(int(round(v * 255))) for v in ba["bp"]) if ba and ba.get("bp") else ""
        if ba and ba.get("bp") and max(ba["bp"]) >= 0.02:
            notes.append("tones set from the page's own black (%s; black point %s)" % (" and ".join(ba["from"]), _bp_txt))
        _p("Black from lettering", "black point %s taken from the page's %s" % (_bp_txt, " and ".join(ba["from"])) if ba and ba.get("bp") and max(ba["bp"]) >= 0.02 else ((ba.get("skipped") if ba and ba.get("skipped") == BLACK_COLOURED_SKIP else None) or "no lettering or balloon outline dark enough to read black from" if ba else "no lettering to measure"))
    pre_deep = out                              # the page after the black point but before Deep black ink (the 'Keep colour' tool puts it back inside a box)
    if opts.levels and opts.light_strength > 0 and opts.color and not _profile_only and (forced(opts, "levels") or (not opts.cover and rep.get("paper_after") and _aged_page(rep))):
        _p("Even black level")    # (aged pages only: on a modern or digital page dark greys are drawn shading, and evened region by region they showed as blocks, valkyrie1_016)
                     # v0.36.82: the scanner's uneven light also lifted the INK on one side; Lighting evens the paper only (after Black from lettering: before it, the paper step's lift hides which ink is dark)
        try:
            out, _bl = even_black_level(out, float(opts.light_strength))
        except Exception:
            _bl = {"max": 0.0, "share": 0.0}
        rep["black_level"] = _bl
        if _bl.get("share", 0) > 0.002:
            notes.append("black level evened: ink on the side the scanner lit lighter taken down to the page's own black (up to %.0f L units, %.1f%% of the page; paper and pale colour unchanged)" % (_bl["max"], 100 * _bl["share"]))
        _p("Even black level", "ink darkened up to %.0f L units on %.1f%% of the page" % (_bl["max"], 100 * _bl["share"]) if _bl.get("share", 0) > 0.002 else "ink already even")
    if opts.deep_black > 0 and (not clean_page or forced(opts, "deep_black")):   # deep neutral black ink (large black areas); thin lines and lettering keep their weight
        _p("Deep black ink")
        bf = 0.0
        try:
            if not _dg_ground or forced(opts, "deep_black"):    # (v0.36.47: not on a printed shaded ground: its dark floor is the picture, it is not black ink)
                # v0.36.60: paper_clean = the paper step changed nothing (before == after): nothing tinted the darks navy, so a dark colour of real chroma is print (Starfish 40 / 44).
                # v0.36.75: also when it only brightened the paper without changing its tint (paper_tint_kept)
                out, bf = deepen_black(out, opts.deep_black, black=(rep.get("black_anchor") or {}).get("black"), paper_found=bool(rep.get("paper_before")), coloured_print=black_coloured, paper_clean=bool(rep.get("paper_before")) and (rep.get("paper_after") == rep.get("paper_before") or paper_tint_kept(rep.get("paper_before"), rep.get("paper_after"))), neutral_print=neutral_print_page(rep))
        except Exception:
            bf = 0.0
        rep["deep_black"] = round(bf, 4)
        nf = 0.0
        if not opts.cover and not _dg_ground and not neutral_print_page(rep):     # (v0.36.76: on clean neutral paper the paper step left no cast in the darks to take out)
            try:                                           # v0.36.43: what is left of the paper step's blue cast in dark, warm-neutral ink goes (see neutralise_darks)
                _pc = None
                _pbh = _hex_to_rgb01(rep.get("paper_before"))
                if _pbh is not None:
                    _pl = cv2.cvtColor(np.array(_pbh, np.float32).reshape(1, 1, 3), cv2.COLOR_RGB2LAB)[0, 0]
                    _pc = float(np.hypot(_pl[1], _pl[2]))
                out, nf = neutralise_darks(out, _rot(rgb), opts.deep_black, _pc)
            except Exception:
                nf = 0.0
        rep["neutral_dark"] = round(nf, 4)
        if bf > 0.001:
            notes.append("black ink made a deep neutral black (%.1f%% of the page)" % (100 * bf))
        if nf > 0.001:
            notes.append("blue cast taken out of black ink (%.1f%% of the page)" % (100 * nf))
        _p("Deep black ink", ("black ink made deep and neutral on %.1f%% of the page" % (100 * bf) if bf > 0.001 else "no black ink to deepen")
           + ("; cast taken out of black ink on %.1f%%" % (100 * nf) if nf > 0.001 else ""))
    vib_scale = vivid_clean_scale(rgb, rep, cover=bool(opts.cover)) if opts.vibrance > 0 else 1.0     # a clean page that is already richly coloured needs little (v0.36.33)
    if rep.get("modern_release") and opts.vibrance > 0:
        vib_scale *= MODERN_VIBRANCE_SCALE                 # v0.36.50: a modern release is already a new copy's inks: its colour is lifted only gently
    if opts.vibrance > 0 and neutral_print_page(rep):
        vib_scale *= NEUTRAL_PRINT_ENRICH                  # v0.36.76: printed on clean neutral paper: the colours are as printed, not faded
        rep["neutral_print"] = True
        notes.append("printed on clean, neutral white paper: its colours are as printed, so they are lifted only gently and the black point is taken at half strength")
    if forced(opts, "enrich"):
        vib_scale = max(vib_scale, 1.0)                    # v0.36.97: forced on: the full lift, even on a page judged already rich
    vib = opts.vibrance * vib_scale
    rep["vivid_scale"] = round(vib_scale, 3)
    if clean_page and ref_out is not None:
        ref_out["plain"] = out
    if opts.vibrance > 0 and (not clean_page or forced(opts, "enrich")):
        _p("Colour enrichment")
        if ref_out is not None:
            ref_out["plain"] = out                       # the page before enrichment (to compare levels without piling them up)
        _ykeep = 0.0 if rep.get("paper_before") else ENRICH_YELLOW_KEEP       # a full-bleed cover (no paper found): its yellow ground must not go muddy
        _wfloor = 6.0 if rep.get("paper_before") else ENRICH_COVER_FLOOR       # ... and the faint cast of its greys is not printed colour (v0.36.35)
        out, ef = enrich_colour(out, vib, _ykeep, _wfloor, flesh_areas=not opts.cover)
        rep["enriched"] = round(ef, 4)
        if ef > 0.001:
            notes.append("colour enriched (level %.1f, %.0f%% of the page)" % (vib, 100 * ef))
        if vib_scale < 0.999:
            notes.append("colour already rich and nothing to put right: enrichment cut to %.0f%%" % (100 * vib_scale))
        _p("Colour enrichment", ("printed colour lifted on %.0f%% of the page" % (100 * ef) if ef > 0.001 else "no printed colour to lift")
           + (" (colour already rich and nothing to put right: only %.0f%% of the usual lift)" % (100 * vib_scale) if vib_scale < 0.999 else ""))
    if opts.color and not opts.cover and not analyze_only and _aged_page(rep):
        _p("Ink density")                        # v0.36.82: faded printed colour on yellowed paper made denser (paper, black ink and lettering unchanged)
        try:
            out, _idn = restore_ink_density(out, INK_DENSITY_GAIN * min(1.0, float(opts.vibrance)) + (1.0 - min(1.0, float(opts.vibrance))))
        except Exception:
            _idn = 0.0
        rep["ink_density"] = round(float(_idn), 4)
        if _idn > 0.01:
            notes.append("faded printed colour made denser on yellowed paper (%.0f%% of the page; paper, black ink and lettering unchanged)" % (100 * _idn))
        _p("Ink density", "printed colour deepened on %.0f%% of the page" % (100 * _idn) if _idn > 0.01 else "nothing to deepen")
    if ref_out is not None and (rep.get("deep_black") or 0) > 0.001:
        kc = pre_deep                                    # the page as it would be without Deep black ink: dark colour that was taken for black ink keeps its own colour
        if opts.vibrance > 0:
            try:
                kc, _ = enrich_colour(kc, vib, _ykeep, _wfloor, flesh_areas=not opts.cover)
            except Exception:
                kc = pre_deep
        ref_out["keepcol"] = kc
    if opts.color and opts.palette > 0:
        _p("Colour highlights")
        hf = 0.0
        try:
            _refh = _rot(rgb)
            out, hf = tame_colour_highlights(out, _refh, letters=not opts.cover)
            if hf > 0 and ref_out is not None:
                for _k in ("plain", "keepcol"):
                    if _k in ref_out:
                        ref_out[_k] = tame_colour_highlights(ref_out[_k], _refh, letters=not opts.cover)[0]
        except Exception:
            hf = 0.0
        rep["highlights"] = round(hf, 4)
        if hf > 0.0005:
            notes.append("pale highlights inside printed colour kept close to the colour around them (%.1f%% of the page)" % (100 * hf))
        _p("Colour highlights", "pale highlights in printed colour kept near the colour around them (%.1f%% of the page)" % (100 * hf) if hf > 0.0005 else "none needed")
    if opts.color and opts.cool_fringe > 0.0 and not opts.cover and not analyze_only and not _profile_only and not rep.get("digital_original"):
        # v0.36.44: the blue cast the paper step leaves on line fringes, halftone greys and paper (the neutral-black step only reaches the dark ink); real blue / green / purple / plum inks and flesh stay
        _p("Cool fringe")
        _cf = 0.0
        try:
            _refc = _rot(rgb)
            out, _cf = soften_cool_fringe(out, _refc, opts.cool_fringe)
            if _cf > 0 and ref_out is not None:
                for _k in ("plain", "keepcol"):
                    if _k in ref_out:
                        ref_out[_k] = soften_cool_fringe(ref_out[_k], _refc, opts.cool_fringe)[0]
        except Exception:
            _cf = 0.0
        rep["cool_fringe"] = round(float(_cf), 4)
        if _cf > 0.001:
            notes.append("blue cast eased on line fringes, halftone greys and paper (%.1f%% of the page; blue / green / purple / plum inks and flesh tones untouched)" % (100 * _cf))
        _p("Cool fringe", "blue cast eased on %.1f%% of the page" % (100 * _cf) if _cf > 0.001 else "no cool cast to ease")
    if opts.color and opts.blend_colour > 0.0 and not opts.cover and not analyze_only and not _profile_only:
        _p("Face tone")
        fi = None
        try:
            out, fi = balance_faces(out, opts.blend_colour)
        except Exception:
            fi = None
        if fi:
            rep["face_tone"] = fi
            notes.append("%d face(s) redder than the others on the page brought back toward the page's typical flesh tone (chroma -%s; lightness, shading and linework kept)" % (len(fi["pulled"]), "/".join("%.0f" % p["pull"] for p in fi["pulled"])))
            _p("Face tone", "%d of %d flesh areas pulled back toward the page's typical flesh tone (chroma -%s)" % (len(fi["pulled"]), fi["faces"], "/".join("%.0f" % p["pull"] for p in fi["pulled"])))
        else:
            _p("Face tone", "faces already consistent (or too few to compare)")
    if opts.color and opts.blend_colour > 0.0 and not opts.cover and not analyze_only and not _profile_only and _aged_page(rep):
        _p("Even pale areas (after colour)")        # v0.36.82: the colour steps (and the cream laid on pale tints) made blotches of the grain left in pale areas: the same areas evened once more, before the page is trimmed (its picture of the original must line up; Paper tone lays its cream evenly over an area, so it makes no blotches)
        try:
            out, _pa2 = even_pale_areas(out, _rot(rgb), float(opts.blend_colour), late=True, paper=rep.get("paper_before"), paper_now=rep.get("paper_after"))
        except Exception:
            _pa2 = {"areas": 0, "share": 0.0}
        rep["pale_areas_late"] = _pa2
        _p("Even pale areas (after colour)", "%d area(s), %.1f%% of the page" % (_pa2.get("areas", 0), 100 * _pa2.get("share", 0.0)) if _pa2.get("areas") else "nothing to even")
    if opts.cover and opts.color:
        _p("Cover ground")
        gfrac = 0.0
        try:
            out, gfrac = level_cover_ground(out)
            if gfrac > 0 and ref_out is not None:
                for _k in ("plain", "keepcol"):
                    if _k in ref_out:
                        ref_out[_k] = level_cover_ground(ref_out[_k])[0]
        except Exception:
            gfrac = 0.0
        rep["cover_ground"] = round(gfrac, 4)
        if gfrac > 0.005:
            notes.append("stained patches in the cover's flat ground levelled (%.0f%% of the page)" % (100 * gfrac))
        _p("Cover ground", "stained patches in the flat ground levelled on %.0f%% of the page" % (100 * gfrac) if gfrac > 0.005 else "no stained flat ground found")
        _p("Cover lightness")
        lf = 0.0
        try:
            _refl = _rot(rgb)
            out, lf = keep_cover_light(out, _refl)
            if lf > 0 and ref_out is not None:
                for _k in ("plain", "keepcol"):
                    if _k in ref_out:
                        ref_out[_k] = keep_cover_light(ref_out[_k], _refl)[0]
        except Exception:
            lf = 0.0
        rep["cover_light"] = round(lf, 4)
        if lf > 0.001:
            notes.append("light colour kept close to the scan's lightness on the cover (%.0f%% of the page)" % (100 * lf))
        _p("Cover lightness", "light colour brought back to within %.1f of the scan's lightness on %.0f%% of the page" % (COVER_LIGHT_SLACK, 100 * lf) if lf > 0.001 else "no light colour was darkened")
    if opts.cover and opts.color and not analyze_only and not _profile_only and not rep.get("digital_original"):
        _p("Cover paper")                             # v0.37.58: with no paper found on a cover the colour steps took its bare paper for pale print and made it three times as yellow
        bf = 0.0
        try:
            _refb = _rot(rgb)
            _w, _col = bare_paper(_refb)
            _m = (_w > 0.8) if _w is not None else None
            if _m is not None and int(_m.sum()) > 500:
                _now = np.median(cv2.cvtColor(np.ascontiguousarray(out[_m][::5][None], np.float32), cv2.COLOR_RGB2LAB)[0], axis=0)
                if float(np.hypot(_now[1], _now[2])) > BARE_YELLOW:
                    out, bf = whiten_bare_paper(out, _refb)
                    if bf > 0 and ref_out is not None:
                        for _k in ("plain", "keepcol"):
                            if _k in ref_out:
                                ref_out[_k] = whiten_bare_paper(ref_out[_k], _refb)[0]
        except Exception:
            bf = 0.0
        rep["cover_paper"] = round(bf, 4)
        if bf > 0:
            notes.append("bare paper on the cover (white letters, balloons) made white (%.1f%% of the page)" % (100 * bf))
        _p("Cover paper", "bare paper made white on %.1f%% of the page" % (100 * bf) if bf > 0 else "no yellowed bare paper")
    if ph_w is not None or tg_w is not None:      # the colour / black / lightness steps since the safety check have all been through the photograph / the graphic again
        out = keep_faded_behind_text(hold_photo(out, ph_ref, ph_w), ph_ref, tg_w)
        if ref_out is not None:
            for _k in ("plain", "keepcol"):
                if _k in ref_out:
                    ref_out[_k] = keep_faded_behind_text(hold_photo(ref_out[_k], ph_ref, ph_w), ph_ref, tg_w)
    if opts.fix_frame and opts.trim_edges and not opts.cover:
        # Last of all, so nothing measured earlier (noise, paper, black, lettering) is changed by it: the damaged rim of each
        # side (torn / hinge / shaded strip, a sliver of scanner bed) is rebuilt as paper on the finished page.
        _p("Page sides")
        _lines = {}
        _art_sides = []
        out, _sr, _sides = rebuild_sides(out, angle=(angle if do_rotate else None), lines_out=_lines, kept_out=_art_sides)
        if _art_sides:                                           # v0.37.48
            rep["art_to_edge"] = list(_art_sides)
            notes.append("the picture is printed to the page edge (%s): not taken for damage" % ", ".join(_art_sides))
        rep["side_rebuild"] = {k: int(v) for k, v in _sides.items()}
        if _lines:
            rep["side_lines"] = {k: {"rows": [int(np.nonzero(v > 0)[0][0]), int(np.nonzero(v > 0)[0][-1])], "depth": int(v.max())} for k, v in _lines.items()}
        if _sides:
            if ref_out is not None:
                for _k in ("plain", "keepcol"):
                    if _k in ref_out:
                        ref_out[_k] = rebuild_sides(ref_out[_k], cuts_in=_sides, lines_in=_lines)[0]
            _txt = ", ".join("%s %d px" % kv for kv in _sides.items())
            notes.append("damaged page edge rebuilt as paper (%s)" % _txt)
            if _lines:
                _lt = ", ".join("%s rows %d-%d" % (k, v["rows"][0], v["rows"][1]) for k, v in rep["side_lines"].items())
                notes.append("slanted line left at the page edge by the straightening removed (%s)" % _lt)
                _txt += "; slanted edge line removed (%s)" % _lt
            _p("Page sides", "damaged edge rebuilt as paper (%s)" % _txt)
        else:
            _p("Page sides", "no damaged edge found")
    size_cap = (out.shape[1], out.shape[0])      # v0.36.41: the size 0.36.39 would give an inside page (it only trimmed straightened pages); the centring step may not make the page larger
    if do_rotate and opts.rotate_edges == "pad" and not opts.cover and not _profile_only:
        # v0.36.39: a straightened page keeps its picture whole but not its empty border: the empty wedges and the rebuilt rim are trimmed as far as they are
        # empty (never into art), so the page stays near its original size and a thin white strip down a side is gone. Border stays only where art reaches the edge.
        _p("Straightened edges")
        _tc = (0, 0, 0, 0)
        _pb0 = _hex_to_rgb01(rep.get("paper_before"))
        _later = bool(opts.centre_art and not analyze_only and not rep.get("digital_original") and _pb0 is not None and min(_pb0) < PAPER_MODERN_MIN)
        try:
            # v0.36.41: on a vintage page the art is centred on the FINISHED page (centre_blank_margins, once the dirt is gone); here only the empty wedges / rim are cut. Every other page is
            # centred here as in 0.36.39. The size 0.36.39 would have given the page is kept as the cap the later step must not exceed.
            _tc = trim_blank_edges(out, rgb.shape[1], rgb.shape[0], angle, rep.get("side_rebuild"), centre=not _later)
            if _later:
                _t39 = trim_blank_edges(out, rgb.shape[1], rgb.shape[0], angle, rep.get("side_rebuild"), centre=True, legacy=True)
                size_cap = (out.shape[1] - int(_t39[0]) - int(_t39[2]), out.shape[0] - int(_t39[1]) - int(_t39[3]))
        except Exception:
            _tc = (0, 0, 0, 0)
        if any(_tc):
            out, review_img = _apply_cover_cut(out, review_img, _tc, ref_out)
            rep["width"], rep["height"] = out.shape[1], out.shape[0]
            rep["rotate_trim"] = [int(v) for v in _tc]
            _txt = ", ".join("%s %d px" % (s_, v_) for s_, v_ in zip(("left", "top", "right", "bottom"), _tc) if v_)
            notes.append("empty border left by straightening trimmed (%s)" % _txt)
            _p("Straightened edges", "empty border trimmed (%s)" % _txt)
        else:
            _p("Straightened edges", "no empty border to trim")
    if opts.cover and cover_info:
        rep["cover_edges"] = {k: dict(v) for k, v in cover_info.items()}
    if (opts.cover or forced(opts, "crop_cover")) and opts.crop_cover:       # judged on the page before the colour steps (paper-corrected, not yet enriched), cut from both
        _p("Cover edge")
        cc_info = {}
        # the straightened corners and the binding strip were already cut after the paper step (`early`); what is decided here is
        # the usual per-edge trim (pale strips, scan edging) on what is left.
        wedge = early["cut"]
        bind = early["bind"]
        base = review_img
        cc2_, cc_info = trim_cover_edges(base, paper_chroma=(COVER_AGED_PAPER_CHROMA if rep.get("paper_edge") is not None else 14.0))
        try:
            _ro = _rot(rgb)
            if _ro.shape[:2] == base.shape[:2]:
                cc2_, cc_info = keep_grey_ground(cc2_, cc_info, _ro)
        except Exception:
            pass
        try:                                                   # v0.36.80: a paper-coloured scan strip along a side (tan sheet edge, scanner lid) is cut
            _strip = cover_strip_cut(base)                     # even where the per-edge trim was held back (tan read as colour; a crooked edge)
        except Exception:
            _strip = {}
        if _strip:
            _cc = list(cc2_)
            for _k, _s in enumerate(("left", "top", "right", "bottom")):
                _held = (cc_info.get(_s) or {}).get("held")
                if _strip.get(_s, 0) > _cc[_k] and (_held or not _cc[_k]):      # only where the per-edge trim was held back or cut nothing
                    _cc[_k] = _strip[_s]
                    _e = cc_info.get(_s) or {"cut": 0, "parts": [], "held": None}
                    cc_info[_s] = dict(_e, cut=int(_strip[_s]), parts=list(dict.fromkeys(list(_e.get("parts") or []) + ["scan strip"])), held=None)
            if W_ok(base, _cc):
                cc2_ = tuple(_cc)
        cc_ = tuple(int(a) for a in cc2_)                      # the part still to cut from the finished page
        rep["cover_late"] = list(cc_)
        for _s, _v, _kind in zip(("left", "top", "right", "bottom"), wedge, ("straightened corner",) * 4):
            if _v:
                _e = cc_info.get(_s) or {"cut": 0, "parts": [], "held": None}
                _kinds = (["binding strip"] if (bind.get(_s) and bind[_s] >= _v) else [_kind]) + list(_e.get("parts") or [])
                cc_info[_s] = dict(_e, cut=int(_e.get("cut", 0)) + int(_v), parts=list(dict.fromkeys(_kinds)))
        rep["cover_crop"] = [int(a) + int(b) for a, b in zip(wedge, cc_)]      # (all of it, from the straightened scan)
        edges = {k: dict(v) for k, v in (rep.get("cover_edges") or {}).items()}
        for _s, _e in cc_info.items():
            old = edges.get(_s)
            if old and old.get("cut") and _e.get("cut"):
                _e = dict(_e, parts=list(dict.fromkeys(old["parts"] + _e["parts"])), cut=_e["cut"] + old["cut"])
            elif old and old.get("cut"):
                _e = dict(old, held=_e.get("held") or old.get("held"))
            elif old and old.get("held") and not _e.get("held"):
                _e = dict(_e, held=old["held"])
            edges[_s] = _e
        rep["cover_edges"] = edges
        txt_edges = cover_edge_text(edges)
        if not _cover_defer:
            out, review_img = _apply_cover_cut(out, review_img, cc_, ref_out)
            rep["width"], rep["height"] = out.shape[1], out.shape[0]
            try:
                out, _sl_share, _sl_sides = fill_cover_slivers(out, review_img)
            except Exception:
                _sl_share, _sl_sides = 0.0, []
            try:                                                   # v0.36.35: flaked-off colour (bare paper chips) at the edge / staples is filled from the ground around it
                out, _chip_share, _chips = fill_cover_chips(out)
            except Exception:
                _chip_share, _chips = 0.0, 0
            rep["cover_chips"] = int(_chips)
            if _chips:
                notes.append("%d chip(s) where the cover's colour had flaked off filled from the colour around them (%.2f%% of the page)" % (_chips, 100 * _chip_share))
            if _sl_sides:
                for _s in _sl_sides:
                    _e = dict(edges.get(_s) or {"cut": 0, "parts": [], "held": None})
                    _e["parts"] = list(dict.fromkeys(list(_e.get("parts") or []) + ["bed sliver filled"]))
                    edges[_s] = _e
                rep["cover_edges"] = edges
                txt_edges = cover_edge_text(edges)
        if txt_edges:
            notes.append("cover edges: " + txt_edges)
        _p("Cover edge", txt_edges or "no edge to trim")
    if opts.color and opts.edge_paper and not analyze_only and rep.get("paper_before") and not rep.get("digital_original"):
        try:
            out, _er = clean_edge_residue(out)
        except Exception:
            _er = 0.0
        rep["edge_residue"] = round(_er, 4)
        if _er > 0.0005:
            notes.append("edge residue (olive halftone along the page edge) repainted as paper (%.1f%% of the page)" % (100 * _er))
        _p("Edge residue", "olive residue along the page edge repainted as paper on %.1f%% of the page" % (100 * _er) if _er > 0.0005 else "no edge residue")
    if opts.color and not analyze_only and not rep.get("paper_before") and not rep.get("digital_original") and (opts.cover or rep.get("cover_edges") is not None):
        _eg = 0.0
        try:
            out, _eg = even_cover_ground(out, whitened=rep.get("cover_paper", 0) > 0)
        except Exception:
            _eg = 0.0
        rep["even_ground"] = round(_eg, 4)
        if _eg > 0.005:
            notes.append("pale cover ground evened in colour (yellow wash / green patches; lightness and dots untouched) on %.0f%% of the page" % (100 * _eg))
        _p("Cover ground colour", "pale ground evened in colour on %.0f%% of the page" % (100 * _eg) if _eg > 0.005 else "no uneven ground")
    if opts.color and opts.paper_tone > 0 and not analyze_only:
        _pb = _hex_to_rgb01(rep.get("paper_before"))
        _vint = _pb is not None and min(_pb) < PAPER_MODERN_MIN
        _bt = book_tone_for_page(rep, profile if opts.consistency else None, bool(opts.cover)) if _pb is not None else None
        if _bt is not None and _vint != (_bt == "cream"):                  # v0.37.33 Book match: a page near the line follows its book
            _vint = _bt == "cream"
            rep["book_tone"] = _bt
            notes.append("paper %s like the rest of the book (its own paper was near the line between white and vintage stock)" % ("toned cream" if _vint else "kept white"))
        if _pb is not None and (_vint or forced(opts, "paper_tone")) and rep.get("paper_after"):          # vintage stock (its paper was tinted): cream newsprint, not white
            _p("Paper tone")
            _pt, _pg = 0.0, None
            try:
                out, _pt, _pg = apply_paper_tone(out, opts.paper_tone, cool=bool(opts.cover), no_cool=tg_w, tints=_aged_page(rep))
                if ref_out is not None and _pg is not None and _pt > 0:
                    for _k in ("plain", "keepcol"):
                        if _k in ref_out:
                            ref_out[_k] = apply_paper_tone(ref_out[_k], opts.paper_tone, _pg, cool=bool(opts.cover), no_cool=tg_w, tints=_aged_page(rep))[0]
            except Exception:
                _pt = 0.0
            rep["paper_tone"] = round(_pt, 4)
            if _pt > 0.001:
                notes.append("paper toned to cream newsprint (#F2EBD9) as on a vintage page (%.0f%% of the page)" % (100 * _pt))
            _p("Paper tone", "paper toned to cream newsprint #F2EBD9 on %.0f%% of the page" % (100 * _pt) if _pt > 0.001 else "no paper to tone")
    if (opts.crease_fix > 0.0 or opts.stain_spot > 0.0) and not analyze_only and not _profile_only and not rep.get("digital_original"):
        # v0.36.44: guarded repairs of a corner fold and of a small blotch on skin. Before the art is centred (a crease in the margin must not count as art). Each is blended from the
        # paper / flesh around it and is replayed on the other versions of the page (Keep colour), and a page they find nothing on is returned exactly as it was.
        if opts.crease_fix > 0.0:
            _p("Corner crease")
            _cr = None
            try:
                out, _cr = fix_corner_crease(out, opts.crease_fix)
                if _cr and ref_out is not None:
                    for _k in ("plain", "keepcol"):
                        if _k in ref_out:
                            for _c1 in _cr["creases"]:
                                ref_out[_k] = repair_crease(ref_out[_k], _c1)
            except Exception:
                _cr = None
            rep["crease"] = _cr
            if _cr:
                notes.append("corner crease blended away (%s; %s; paper tone and grain from beside the line, ink untouched)" % (", ".join(c_["corner"] for c_ in _cr["creases"]), ", ".join("%s %.1f deg" % (c_["kind"], c_["angle"]) for c_ in _cr["creases"])))
            _p("Corner crease", "%d crease(s) blended away" % len(_cr["creases"]) if _cr else "no corner crease found")
        if opts.stain_spot > 0.0:
            _p("Stain spot")
            _sp = None
            try:
                out, _sp = fix_stain_spots(out, opts.stain_spot)
                if _sp and ref_out is not None:
                    for _k in ("plain", "keepcol"):
                        if _k in ref_out:
                            for _s1 in _sp["spots"]:
                                ref_out[_k] = repair_stain(ref_out[_k], _s1)
            except Exception:
                _sp = None
            rep["stain_spots"] = _sp
            if _sp:
                notes.append("%d small blotch(es) on skin blended into the flesh around them (ink untouched)" % len(_sp["spots"]))
            _p("Stain spot", "%d blotch(es) blended away" % len(_sp["spots"]) if _sp else "no isolated blotch on skin found")
    _pre_loose = out                       # the page before the stronger (v0.36.40) steps, to measure how much of the art they changed
    if opts.remove_smudges and not analyze_only and not _profile_only and (forced(opts, "remove_smudges") or (not opts.cover and not rep.get("digital_original"))):
        # v0.36.40: smudges that are not art - the grey dotted streaks beside the art, smears in white word balloons - are painted as the paper / balloon white around them. Before the art is
        # centred (a streak must not count as art). Vintage stock only.
        _pbs = _hex_to_rgb01(rep.get("paper_before"))
        if _pbs is not None and (min(_pbs) < PAPER_MODERN_MIN or forced(opts, "remove_smudges")):
            _p("Smudges")
            _sm = {"margin": 0.0, "balloon": 0.0}
            _pre_sm = out
            _near_empty = False
            try:                                                     # v0.36.93: an almost empty page (an endpaper, an inscription): its writing is darkened first. Left pale grey by the
                                                                     # paper step, handwriting with no printed art around it was taken for grey smudges and painted out ('With complements of
                                                                     # the', Nast 0003); dark, it is ink, and the smudge step keeps it
                _near_empty = page_line_share(rgb) < FIDELITY_EMPTY_LINES
            except Exception:
                _near_empty = False
            _to_edge = len(rep.get("art_to_edge") or ()) >= 2          # v0.37.48: a picture printed to the page edges: not an almost empty page, and no margin to clean dirt from
            if _near_empty and not _to_edge:                          # (the top of a pale drawing, above its last strong ink, was wiped as margin dirt)
                try:
                    out, _wr = darken_writing(out)
                except Exception:
                    _wr = 0.0
                rep["writing_darkened"] = round(_wr, 4)
                if _wr > 0.0:
                    notes.append("almost empty page: handwriting / marks darkened (%.2f%% of the page)" % (100 * _wr))
            try:
                out, _sm = remove_smudges(out, margins=not _to_edge, panel_edge=bool(rep.get("pale_margin_kept")))
            except Exception:
                _sm = {"margin": 0.0, "balloon": 0.0}
            out = mix_back(_pre_sm, out, opts.smudge_mix)
            rep["smudges"] = {"margin": round(float(_sm.get("margin", 0.0)), 4), "balloon": round(float(_sm.get("balloon", 0.0)), 4), "specks": int(_sm.get("specks", 0)), "box": _sm.get("box")}
            if _sm.get("margin", 0.0) > 0.0 or _sm.get("balloon", 0.0) > 0.0:
                _what = ", ".join(x_ for x_ in (("smudges and %d dirt speck(s) outside the art (%.1f%% of the page)" % (int(_sm.get("specks", 0)), 100 * _sm["margin"])) if _sm.get("margin", 0.0) > 0.0 else "",
                                                ("smears in word balloons (%.1f%% of the page)" % (100 * _sm["balloon"])) if _sm.get("balloon", 0.0) > 0.0 else "") if x_)
                notes.append("smudges painted out: " + _what + " (black ink, lettering and colour untouched)")
                _p("Smudges", "painted out: " + _what)
            else:
                _p("Smudges", "no smudges found")
    if opts.blend_colour > 0.0 and not opts.cover and not analyze_only and not _profile_only and not rep.get("digital_original"):
        # v0.36.40: 'better blend colors (for example the face issue)': the colour inside each outlined area is evened out (ageing blotches, a face paler on one side). Vintage stock only.
        _pbb = _hex_to_rgb01(rep.get("paper_before"))
        if _pbb is not None and min(_pbb) < PAPER_MODERN_MIN:
            _p("Blend colour")
            _bl = {"areas": 0, "share": 0.0, "mean": 0.0}
            try:
                out, _bl = blend_colour(out, float(opts.blend_colour))
            except Exception:
                _bl = {"areas": 0, "share": 0.0, "mean": 0.0}
            _tb = 0.0
            try:
                _tref = _rot(rgb)
                _rt = rep.get("rotate_trim")
                if _rt and any(_rt):                                       # the original in the geometry of the result (the empty border a straightened page left was trimmed)
                    _tref = np.ascontiguousarray(_tref[_rt[1]:_tref.shape[0] - _rt[3], _rt[0]:_tref.shape[1] - _rt[2]])
                out, _tb = even_tint_block(out, _tref, float(opts.blend_colour))
            except Exception:
                _tb = 0.0
            rep["blend"] = {"areas": int(_bl["areas"]), "share": round(float(_bl["share"]), 4), "mean": round(float(_bl["mean"]), 2), "tint": round(float(_tb), 4)}
            if _tb > 0.01:
                notes.append("the printed yellow tint block evened (%.0f%% of the page: patches that ageing had left lime or cream brought back to the block's own colour)" % (100 * _tb))
            if _bl["share"] > 0.002:
                notes.append("colour blended inside %d outlined area(s) (%.1f%% of the page moved, by %.1f on average; linework, halftone and black ink kept)" % (_bl["areas"], 100 * _bl["share"], _bl["mean"]))
                _p("Blend colour", "colour evened inside %d area(s) (%.1f%% of the page)" % (_bl["areas"], 100 * _bl["share"]))
            else:
                _p("Blend colour", "colour already even")
    try:
        _sbox = (rep.get("smudges") or {}).get("box")
        _ac = art_change(_pre_loose, out, _sbox) if (out is not _pre_loose and out.shape == _pre_loose.shape) else {"share": 0.0, "mean": 0.0, "flag": False}
    except Exception:
        _ac = {"share": 0.0, "mean": 0.0, "flag": False}
    rep["art_changed"] = _ac
    if _ac["flag"]:
        notes.append("FLAGGED: the art was changed a lot by the stronger steps (%.0f%% of the picture moved by more than %d Lab units, %.1f on average): compare with the original" % (100 * _ac["share"], ART_FLAG_DE, _ac["mean"]))
    if opts.centre_art and not analyze_only and not _profile_only and (forced(opts, "centre_art") or (not opts.cover and not rep.get("digital_original"))):
        # v0.36.41: on an older inside page the art is put in the middle of the page (equal empty paper left / right and top / bottom) by TRIMMING the wider margin: the page never gets larger
        # (0.36.40 shifted the art and padded the other side). Judged on the finished page, so the dirt that cleaning took out of the margins does not count as art. Vintage stock only.
        _pbv = _hex_to_rgb01(rep.get("paper_before"))
        if _pbv is not None and (min(_pbv) < PAPER_MODERN_MIN or forced(opts, "centre_art")) and (len(rep.get("art_to_edge") or ()) < 2 or forced(opts, "centre_art")):   # (v0.37.48: a picture printed to the edges has no margin to centre)
            _p("Centre art")
            _cut, _add = (0, 0, 0, 0), (0, 0, 0, 0)
            try:
                _cut, _add = centre_blank_margins(out, size_cap)
            except Exception:
                _cut, _add = (0, 0, 0, 0), (0, 0, 0, 0)
            if any(_cut) or any(_add):
                out = shift_page(out, _cut, _add)
                review_img = shift_page(review_img, _cut, _add)
                if ref_out is not None:
                    for _k in ("ref", "plain", "keepcol"):
                        if _k in ref_out:
                            ref_out[_k] = shift_page(ref_out[_k], _cut, _add)
                rep["centre_shift"] = {"cut": [int(v) for v in _cut], "add": [int(v) for v in _add]}
                rep["size_cap"] = [int(size_cap[0]), int(size_cap[1])]
                _mv = ", ".join("%s %d px" % (s_, v_) for s_, v_ in zip(("left", "top", "right", "bottom"), _cut) if v_)
                notes.append("art centred on the page (empty paper trimmed: %s; nothing was added, the page is not larger than in 0.36.39)" % _mv)
                _p("Centre art", "art centred by trimming the wider empty margin (%s)" % _mv)
            else:
                _p("Centre art", "already centred")
    if (opts.cover or forced(opts, "crop_cover")) and opts.crop_cover and not _cover_defer and not analyze_only and not _profile_only:
        # v0.36.39: last of all (the paper tone is what turns the unprinted band along the spine solid white), the band is trimmed as far as it can be without cutting picture
        try:
            _pbc = cover_pale_band_cut(out)
        except Exception:
            _pbc = 0
        if _pbc:
            out, review_img = _apply_cover_cut(out, review_img, (_pbc, 0, 0, 0), ref_out)
            rep["width"], rep["height"] = out.shape[1], out.shape[0]
            _cc = list(rep.get("cover_crop") or [0, 0, 0, 0])
            _cc[0] += int(_pbc)
            rep["cover_crop"] = _cc
            _ed = dict((rep.get("cover_edges") or {}))
            _le = dict(_ed.get("left") or {"cut": 0, "parts": [], "held": None})
            _le["cut"] = int(_le.get("cut", 0)) + int(_pbc)
            _le["parts"] = list(dict.fromkeys(list(_le.get("parts") or []) + ["unprinted pale band"]))
            _ed["left"] = _le
            rep["cover_edges"] = _ed
            notes.append("left edge: unprinted pale band along the spine trimmed %d px (as far as it goes without cutting picture)" % _pbc)
            _p("Cover edge", "unprinted pale band along the left edge trimmed %d px" % _pbc)
    rep["notes"] = "; ".join(notes)
    rep["page_kinds"] = page_kinds_of(rep, bool(opts.cover))          # v0.36.49: one plain answer to "what kind of page did the cleaner take this for?"
    rep["page_kind"] = rep["page_kinds"][0]
    rep["edge_smear"] = None
    if (rep.get("extended") or rep.get("frame_fill") or rep.get("side_rebuild") or rep.get("angle") or rep.get("cover_late")) and not analyze_only and not _profile_only:
        try:                                                # v0.36.48: only where an edge was padded, painted or rebuilt (a plain page cannot have a smeared edge)
            _sm = edge_smear_sides(edge_smear_stats(out))
            rep["edge_smear"] = {sd: round(float(v), 2) for sd, v in _sm.items()} or None
        except Exception:
            rep["edge_smear"] = None
    try:
        rep["review"] = review_reason(rep, review_img)
    except Exception:
        rep["review"] = None
    return out, rep


# --------------------------------------------------------------------------- #
# Batch runner
# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
# v0.36.44: standardized 300 DPI comic-age canvases (an EXPORT step; off by default)
# --------------------------------------------------------------------------- #
CANVAS_DPI = 300
CANVAS_ERAS = {"golden": (2325, 3150), "silver": (2063, 3150), "bronze": (1988, 3075), "modern": (1988, 3056)}   # width x height at 300 DPI
CANVAS_CHOICES = ("off", "auto") + tuple(CANVAS_ERAS)
CANVAS_CREAM, CANVAS_WHITE = (0xF2, 0xEB, 0xD9), (0xFA, 0xFA, 0xFA)       # the two paper grounds: fresh newsprint, and modern coated stock
CANVAS_SAFE = 0.035        # inside pages: share of each canvas side kept clear of art (the 'safe margin'); a cover is fitted to the whole canvas
CANVAS_PAD = 0.006         # a little of the page's own paper is carried round the art so soft edges are not cut (share of the art's longer side)
CANVAS_MAX_UP = 3.0        # a page is never enlarged by more than this (a tiny scan would only be blown up into a blur)
CANVAS_ASPECT_SIGMA = 0.018      # how far a page's width / height may be from an era's before the era stops fitting (scans carry a little margin)
CANVAS_MIN_SHARE = 0.5     # a batch's era vote is used only when the winning era has at least this share of the votes
CANVAS_LANDSCAPE = 1.02    # wider than this (width / height): a spread, left as it is (it would have to be distorted or shrunk to a sliver)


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


CSV_FIELDS = ["version", "file", "width", "height", "angle", "skew_conf", "fidelity_edge", "fidelity_tone", "paper_before", "paper_after",
              "lighting", "stain", "noise_sigma", "denoise_h", "blur_sigma", "deblur_sigma", "palette", "black_point", "black_from",
              "deep_black", "enriched", "saved_as", "seconds", "review", "notes", "error"]


def _init_worker():
    cv2.setNumThreads(1)


def _out_path(rel: Path, out_dir: Path, fmt: str) -> Path:
    suffix = {"same": rel.suffix, "png": ".png", "jpg": ".jpg", "webp": ".webp", "webp-lossless": ".webp"}[fmt]
    return (out_dir / rel).with_suffix(suffix)


def _work(job):
    src, rel, dst, cmp_dst, opts, analyze_only, profile = job[:7]
    auto = job[7] if len(job) > 7 else None            # v0.36.42: {"out_dir": ...} when pages flagged for review are saved as test samples; None = off
    canvas = job[8] if len(job) > 8 else None          # v0.36.44: {"choice": "auto" / an era, "consensus": {...}} when pages are placed on a 300 DPI era canvas; None = off
    t0 = time.perf_counter()
    rep = {"file": str(rel)}
    tr = [] if (auto and not analyze_only) else None   # the debug log (steps.jpg / trace.json of the sample) is only collected when it will be used
    try:
        rgb, meta = load_rgb(src)
        out, r = clean_array(rgb, opts, analyze_only, profile=profile, trace=tr)
        if tr is not None:
            trace_close(tr, out)
        rep.update(r)
        ba = r.get("black_anchor") or {}                  # flat columns for the report (the step's numbers, for testing)
        if ba.get("bp"):
            rep["black_point"] = "/".join(str(int(round(v * 255))) for v in ba["bp"])
            rep["black_from"] = " + ".join(ba.get("from") or [])
        elif ba.get("skipped"):
            rep["black_from"] = "none readable"
        if not analyze_only:
            dst.parent.mkdir(parents=True, exist_ok=True)
            out_u8 = to_u8(out)
            save_u8, save_meta = out_u8, meta
            if canvas and not opts.convert_only and canvas_choice(canvas.get("choice")) != "off":
                save_u8, _ci = apply_canvas(out_u8, canvas.get("choice"), rep, canvas.get("consensus"), cover=bool(opts.cover))
                rep["canvas"] = _ci
                if _ci and not _ci.get("skipped"):
                    save_meta = canvas_meta(meta)
                    rep["canvas_era"] = _ci["era"]
            if opts.convert_only and same_file_type(src, dst) and not rep.get("footer_banner"):       # v0.36.69: already the wanted type: the file itself, not a second encoding of it
                rep["saved_as"] = copy_page(src, dst)
            else:
                rep["saved_as"] = save_image(save_u8, dst, save_meta, opts.quality)
            if getattr(opts, "record", False):          # v0.36.56: a failure to write the record is a warning in the report, never a failed page
                try:
                    rep["record"] = write_record(dst, record_data(src, rep, opts))
                except Exception as e:
                    rep["record_error"] = "%s: %s" % (type(e).__name__, e)
            if cmp_dst is not None:
                make_compare(to_u8(rgb), out_u8, cmp_dst)
            if auto and rep.get("review"):              # flagged: keep a test sample of it (after the page itself is saved; a failure here is a warning, never an error)
                try:
                    rep["auto_sample"] = auto_save_sample(
                        sample_roots(auto.get("out_dir"), src), src, out_u8, dict(rep), {"options": asdict(opts), "cover": bool(opts.cover)},
                        plain_changes(rep), trace=tr, profile=profile, flag=rep["review"], timeout=auto.get("timeout"))
                except Exception as e:
                    rep["auto_sample"] = {"status": "failed", "path": None, "reason": rep.get("review"),
                                          "message": "test sample NOT saved: %s: %s" % (type(e).__name__, e)}
    except Exception as e:  # keep going on a bad file
        rep["error"] = friendly_error(e)                   # v0.37.35: in plain words (the technical message in brackets)
        rep["error_kind"] = "disk_full" if (isinstance(e, OSError) and getattr(e, "errno", None) == 28) else type(e).__name__
    rep["seconds"] = round(time.perf_counter() - t0, 1)
    return rep


def fmt_line(i, n, rep):
    if rep.get("error"):
        return "[%d/%d] %s  ERROR %s" % (i, n, rep["file"], rep["error"])
    bits = []
    if "angle" in rep:
        bits.append("rot %+.2f deg" % rep["angle"])
    if rep.get("paper_before"):
        bits.append("paper %s->%s" % (rep["paper_before"], rep.get("paper_after", "-")))
    if rep.get("lighting"):
        bits.append("light: %s" % rep["lighting"])
    if rep.get("noise_sigma") is not None:
        bits.append("noise %.1f%s" % (rep["noise_sigma"],
                                      "->h%.1f" % rep["denoise_h"] if rep.get("denoise_h") else " (skip)"))
    if rep.get("blur_sigma") is not None:
        bits.append("blur %.1f%s" % (rep["blur_sigma"],
                                     "->%.1f" % rep["deblur_sigma"] if rep.get("deblur_sigma") else " (skip)"))
    line = "[%d/%d] %s  %s  (%.1fs)" % (i, n, rep["file"], " | ".join(bits), rep.get("seconds", 0))
    if rep.get("notes"):
        line += "  [%s]" % rep["notes"]
    if rep.get("review"):
        line += "  <CHECK: %s>" % rep["review"]
    sm = rep.get("auto_sample")
    if sm:                                              # only when the option is on and the page was flagged
        line += ("  <%s>" if sm.get("status") in ("saved", "duplicate") else "  <WARNING: %s>") % sm.get("message", "test sample not saved")
    return line


def collect_images(root: Path, recursive: bool, exclude: Path):
    root, exclude = Path(root).resolve(), Path(exclude).resolve()
    skip = exclude if root in exclude.parents else None     # only when the output sits inside this folder
    it = root.rglob("*") if recursive else root.glob("*")
    files = []
    for p in it:
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS and not p.name.startswith("._"):
            if skip is not None:
                try:
                    p.resolve().relative_to(skip)
                    continue                  # an earlier output, not an original
                except ValueError:
                    pass
            files.append(p)
    return sorted(files, key=natural_key)


# --------------------------------------------------------------------------- #
# Output location: <output location> / <name of the original folder> / pages
# --------------------------------------------------------------------------- #
DEFAULT_ROOT_NAME = "Cleaned"


def _json_safe(o, depth=0):
    """Make a report / settings structure JSON-serialisable (numpy numbers, arrays, paths, NaN) without ever raising."""
    if depth > 8:
        return str(o)
    if isinstance(o, dict):
        return {str(k): _json_safe(v, depth + 1) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [_json_safe(v, depth + 1) for v in o]
    if isinstance(o, np.ndarray):
        return "array%s" % (tuple(o.shape),) if o.size > 64 else _json_safe(o.tolist(), depth + 1)
    if isinstance(o, np.generic):
        return _json_safe(o.item(), depth + 1)
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, (str, int, bool)) or o is None:
        return o
    if isinstance(o, Path):
        return o.name                                       # never a folder name from the person's computer
    return str(o)


def golden_dir() -> Path:
    """v0.37.31: the golden test pages next to this program (golden/manifest.json + golden/inputs/<id>/), where the owner unzipped them."""
    return Path(__file__).resolve().parent / "golden"


def add_sample_to_golden(zip_path, gold=None, note: str = "", tags=None) -> str:
    """v0.37.31 ('make samples becoming tests optional'): put a test sample's original scan, settings and batch profile in the golden set as a
    NEW page (golden/inputs/<id>/, a manifest entry with "new": true and "from_sample": true). It has no accepted result yet: golden_tests.py lists it
    and leaves it out of the pass / fail count until the owner accepts it (python golden_tests.py --accept <id>). Returns the page id; raises
    when there is no golden set here or the sample has no original scan. The golden folder is private (git-ignored), like every test page."""
    gold = Path(gold) if gold is not None else golden_dir()
    man_p = gold / "manifest.json"
    if not man_p.exists():
        raise FileNotFoundError("no golden set next to the program (golden/manifest.json)")
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        orig = next((n for n in names if n.startswith("original.")), None)
        if orig is None or "settings.json" not in names:
            raise ValueError("the sample has no original scan (tick 'Include the original scan')")
        with open(man_p, encoding="utf-8") as f:
            man = json.load(f)
        base = "sample_" + re.sub(r"[^a-z0-9]+", "_", Path(zip_path).stem.lower().replace("sample_", "")).strip("_")
        sid, k = base, 2
        while sid in man["samples"] or (gold / "inputs" / sid).exists():
            sid, k = "%s_%d" % (base, k), k + 1
        d = gold / "inputs" / sid
        d.mkdir(parents=True)
        (d / "original.jpg").write_bytes(z.read(orig))           # (golden_tests reads by content; the name is fixed there)
        (d / "settings.json").write_bytes(z.read("settings.json"))
        if "profile.json" in names:
            (d / "profile.json").write_bytes(z.read("profile.json"))
        info = {}
        if "info.json" in names:
            try:
                info = json.loads(z.read("info.json").decode("utf-8"))
            except Exception:
                info = {}
        st = json.loads(z.read("settings.json").decode("utf-8"))
    first = (note or "").strip().splitlines()[0][:160] if (note or "").strip() else ""
    why = "From test sample %s%s%s" % (Path(zip_path).name, (": " + first) if first else "", (" [" + ", ".join(tags) + "]") if tags else "")
    (d / "origin.txt").write_text(why + "\n" + (note or "").strip() + "\n", encoding="utf-8")
    man["samples"][sid] = {"why": why, "from": info.get("original_file", orig), "cover": bool(st.get("cover", False)),
                           "from_sample": True, "new": True}
    write_json_atomic(man_p, man)
    return sid


def build_test_sample(dest_root, src_path, clean, report, settings=None, changes=None, note="", include_original=True,
                      trace=None, profile=None, tags=None, verdict=None, extra_info=None, fixed_name=None):
    """Bundle one page into a single .zip a person can send for testing: the original scan (a byte copy), the cleaned page
    (lossless WebP), a side-by-side picture, the cleaning report, the settings / preset / hand edits used, the Changes list
    as text, the person's note and the program version. Only file NAMES are stored, never folders. The debug log goes in too when
    there is one: steps.jpg (the page after every step, and where each step changed it), trace.json (the same as numbers: share of
    the page changed, where, the colour move, seconds), profile.json (what the page was matched to in its batch), and `tags` /
    `verdict` ("good" = a page that came out right, kept as an example) in info.json. Returns the zip's Path;
    raises OSError when the folder cannot be written (the caller says so). `clean` is the page as shown (uint8 RGB).
    v0.36.42: `extra_info` (a dict) is added to info.json (the automatic sample records why the page was flagged there); `fixed_name`
    names the zip exactly (no time stamp: the automatic sample's name carries the page's fingerprint, so an unchanged page is never saved
    twice); the zip is written under a temporary name and renamed when complete, so a full disk or a lost folder never leaves half a zip."""
    import platform
    import shutil
    import tempfile
    src_path, dest_root = Path(src_path), Path(dest_root)
    dest_root.mkdir(parents=True, exist_ok=True)
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", src_path.stem)[:40] or "page"
    if fixed_name:
        zpath = dest_root / (re.sub(r"[^A-Za-z0-9._-]+", "_", str(fixed_name))[:120] + ".zip")
    else:
        name = "sample_%s_%s" % (stem, time.strftime("%Y%m%d-%H%M%S"))
        zpath, n = dest_root / (name + ".zip"), 1
        while zpath.exists():                               # two samples in the same second
            n += 1
            zpath = dest_root / ("%s_%d.zip" % (name, n))
    info = {"program": "Comic Page Cleaner", "version": __version__, "made": time.strftime("%Y-%m-%d %H:%M:%S"),
            "original_file": src_path.name, "python": sys.version.split()[0], "opencv": cv2.__version__, "numpy": np.__version__,
            "pillow": Image.__version__, "platform": platform.platform()}
    if extra_info:
        info.update(_json_safe(dict(extra_info)))
    orig_rgb = None
    try:
        info["original_bytes"] = src_path.stat().st_size
        orig_rgb, meta = load_rgb(src_path)
        info["original_pixels"] = "%dx%d" % (orig_rgb.shape[1], orig_rgb.shape[0])
        info["original_dpi"] = _json_safe(meta.get("dpi"))
    except Exception as e:
        info["original_unreadable"] = "%s: %s" % (type(e).__name__, e)
    if clean is not None:
        info["cleaned_pixels"] = "%dx%d" % (clean.shape[1], clean.shape[0])
    if tags:
        info["tags"] = [str(t) for t in tags]
    if verdict:
        info["verdict"] = str(verdict)
    with tempfile.TemporaryDirectory(prefix="ccsample_") as td:
        td = Path(td)
        files = []

        def put(fname, data):
            (td / fname).write_bytes(data if isinstance(data, bytes) else data.encode("utf-8"))
            files.append(fname)

        if include_original and src_path.is_file():
            shutil.copyfile(src_path, td / ("original" + (src_path.suffix.lower() or ".img")))
            files.append("original" + (src_path.suffix.lower() or ".img"))
        if clean is not None:
            try:
                Image.fromarray(clean).save(td / "cleaned.webp", lossless=True, quality=100, method=4)
                files.append("cleaned.webp")
            except Exception:
                Image.fromarray(clean).save(td / "cleaned.png")
                files.append("cleaned.png")
        try:                                                # a quick look, side by side
            if clean is not None and orig_rgb is not None:
                pics = []
                for im in (to_u8(orig_rgb), clean):
                    k = min(1.0, 1400.0 / max(im.shape[0], 1))
                    pics.append(cv2.resize(im, (max(1, int(im.shape[1] * k)), max(1, int(im.shape[0] * k))), interpolation=cv2.INTER_AREA))
                hh = max(p.shape[0] for p in pics)
                canvas = np.full((hh, sum(p.shape[1] for p in pics) + 12, 3), 255, np.uint8)
                x = 0
                for p in pics:
                    canvas[:p.shape[0], x:x + p.shape[1]] = p
                    x += p.shape[1] + 12
                Image.fromarray(canvas).save(td / "before_after.jpg", quality=88)
                files.append("before_after.jpg")
        except Exception:
            pass
        if trace:
            try:
                sheet = render_trace_sheet(trace)
                if sheet is not None:
                    Image.fromarray(sheet).save(td / "steps.jpg", quality=82)
                    files.append("steps.jpg")
                put("trace.json", json.dumps(_json_safe(trace_summary(trace)), indent=1))
            except Exception:
                pass
        if profile is not None:
            try:
                put("profile.json", json.dumps(_json_safe(profile_summary(profile)), indent=1))
            except Exception:
                pass
        put("report.json", json.dumps(_json_safe(report or {}), indent=2))
        put("settings.json", json.dumps(_json_safe(settings or {}), indent=2))
        put("changes.txt", "\n".join(str(c) for c in (changes or [])) + "\n")
        put("note.txt", (note or "").strip() + "\n")
        put("info.json", json.dumps(_json_safe(info), indent=2))
        part = zpath.with_name(zpath.name + ".part")
        try:
            with zipfile.ZipFile(part, "w", zipfile.ZIP_DEFLATED) as z:
                for fname in files:
                    z.write(td / fname, fname, compress_type=zipfile.ZIP_STORED if fname.endswith((".webp", ".jpg", ".png")) or fname.startswith("original") else zipfile.ZIP_DEFLATED)
            os.replace(part, zpath)
        finally:
            try:
                if part.exists():
                    part.unlink()
            except OSError:
                pass
    return zpath


# --------------------------------------------------------------------------- #
# v0.36.42: automatic test sample for a page that is flagged for review
# --------------------------------------------------------------------------- #
AUTO_SAMPLE_DIR = "_test_samples"          # beside the cleaned pages (the output location), the same folder the Test sample button uses
AUTO_SAMPLE_TIMEOUT = 180.0                # seconds one bundle may take before the batch goes on without it (a stalled disk or share)
AUTO_SAMPLE_MIN_FREE = 24 * 1024 * 1024    # free space always left on the disk (bytes) ...
AUTO_SAMPLE_KEY_SKIP = ("page_state",)     # ... and what is NOT part of a page's fingerprint: it changes without the page changing


def sample_roots(out_dir, src_path, extra=()):
    """Folders to try, in order, for an automatic test sample: `_test_samples` in the output location, then `_test_samples` in the
    source folder (the original's own folder), then any `extra` ones. Duplicates removed, never raises."""
    roots = []
    try:
        if out_dir:
            roots.append(Path(out_dir) / AUTO_SAMPLE_DIR)
        roots.append(Path(src_path).parent / AUTO_SAMPLE_DIR)
        roots += [Path(r) for r in extra]
    except Exception:
        pass
    seen, out = set(), []
    for r in roots:
        if str(r) not in seen:
            seen.add(str(r))
            out.append(r)
    return out


RECORD_SUFFIX = ".cleaning.json"
RECORD_DROP = ("auto_sample", "canvas")          # report entries that are about files or other runs, not about this page


def record_path(dst) -> Path:
    """Where a cleaned page's record goes: beside the page, <name>.cleaning.json (page_01.webp -> page_01.cleaning.json)."""
    dst = Path(dst)
    return dst.with_name(dst.stem + RECORD_SUFFIX)


def record_data(src, rep, opts, edits=None, overrides=None, note=None) -> dict:
    """v0.36.56: everything worth knowing about how one page was cleaned, as plain JSON data: the program version, when, the source file's NAME (never a folder),
    the settings used, the page kind, the list of changes in words, the flag reason (if any), the cleaner's numbers, and - from the viewer - the hand edits
    and the per-page choices. Never raises."""
    try:
        rep = dict(rep or {})
        kinds = rep.get("page_kinds") or ([rep["page_kind"]] if rep.get("page_kind") else None)
        data = {
            "program": "ComicPageCleaner", "version": __version__, "written": time.strftime("%Y-%m-%d %H:%M:%S"),
            "source": Path(str(src)).name, "page_kinds": kinds, "flag": rep.get("review"),
            "changes": plain_changes(rep), "options": asdict(opts) if opts is not None else None,
            "report": {k: v for k, v in rep.items() if k not in RECORD_DROP},
        }
        if edits:
            data["hand_edits"] = edits
        if overrides:
            data["page_choices"] = overrides
        if note:
            data["note"] = note
        return _json_safe(data)
    except Exception as e:
        return {"program": "ComicPageCleaner", "version": __version__, "error": "%s: %s" % (type(e).__name__, e)}


def write_record(dst, data) -> str:
    """Write the record of a cleaned page beside it. Returns the file's name, or raises (callers treat a failure as a warning, never as a failed page)."""
    path = record_path(dst)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)
    return path.name


def make_regress_page(src, name, dest_root=None, cover=None, force=False) -> dict:
    """v0.36.57: turn a page into a ready test page: <dest_root>/<name>/ with the original scan, settings.json (the Options and 'cover', in the form the tests read) and, when a
    test sample brought one, profile.json (the batch match) and origin.txt (why the page was kept). `src` is a test-sample .zip (the Test sample... button or the automatic sample of a flagged
    page) or a single image file. The default place is regress_pages next to this program. Returns {"folder", "files", "options", "cover", "from"}; raises ValueError for a name that is not
    plain letters / digits / _ / -, a folder that is already there (unless force) or a source that is not a page."""
    import shutil
    import zipfile
    src = Path(src)
    name = str(name)
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,60}", name):
        raise ValueError("the name must be 1 to 60 letters, digits, _ or - (got %r)" % name)
    root = Path(dest_root) if dest_root else Path(__file__).resolve().parent / "regress_pages"
    dest = root / name
    if dest.exists() and not force:
        raise ValueError("%s already exists: choose another name, or use --force to replace it" % dest)
    if not src.is_file():
        raise ValueError("not a file: %s" % src)
    names = {f.name for f in fields(Options)}
    files, settings, profile_txt, origin = {}, None, None, None
    if src.suffix.lower() == ".zip":
        with zipfile.ZipFile(src) as z:
            members = {Path(m).name: m for m in z.namelist() if not m.endswith("/")}
            orig = [m for m in members if m.startswith("original.")]
            if not orig:
                raise ValueError("%s has no original scan inside (a sample made with the original left out cannot become a test page)" % src.name)
            files[orig[0]] = z.read(members[orig[0]])
            if "settings.json" in members:
                settings = json.loads(z.read(members["settings.json"]).decode("utf-8"))
            if "profile.json" in members:
                profile_txt = z.read(members["profile.json"]).decode("utf-8")
            bits = ["kept from the test sample %s on %s by comic_cleaner %s" % (src.name, time.strftime("%Y-%m-%d"), __version__)]
            for fn in ("note.txt", "changes.txt"):
                if fn in members:
                    bits.append("--- %s ---\n%s" % (fn, z.read(members[fn]).decode("utf-8", "replace").strip()))
            if "info.json" in members:
                try:
                    inf = json.loads(z.read(members["info.json"]).decode("utf-8"))
                    for k in ("flag_reason", "verdict", "original_file", "original_pixels"):
                        if inf.get(k):
                            bits.append("%s: %s" % (k, inf[k]))
                except Exception:
                    pass
            origin = "\n".join(bits) + "\n"
    else:
        if src.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"):
            raise ValueError("%s is not a page image or a test sample .zip" % src.name)
        files["original" + src.suffix.lower()] = src.read_bytes()
        origin = "made from the image %s on %s by comic_cleaner %s\n" % (src.name, time.strftime("%Y-%m-%d"), __version__)
    opt_in = dict((settings or {}).get("options") or {})
    opt_dict = {k: v for k, v in asdict(Options()).items()}
    opt_dict.update({k: v for k, v in opt_in.items() if k in names})
    cov = bool(cover) if cover is not None else bool((settings or {}).get("cover", opt_dict.get("cover", False)))
    opt_dict["cover"] = cov
    # the original must open as a page, or the test page would fail later for a reason that has nothing to do with it
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        probe = Path(td) / next(iter(files))
        probe.write_bytes(next(iter(files.values())))
        rgb, _ = load_rgb(probe)
        h, w = rgb.shape[:2]
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    for fn, data in files.items():
        (dest / fn).write_bytes(data)
    (dest / "settings.json").write_text(json.dumps({"options": _json_safe(opt_dict), "cover": cov}, indent=2), encoding="utf-8")
    if profile_txt:
        (dest / "profile.json").write_text(profile_txt, encoding="utf-8")
    (dest / "origin.txt").write_text(origin, encoding="utf-8")
    return {"folder": str(dest), "files": sorted(p.name for p in dest.iterdir()), "cover": cov, "pixels": "%dx%d" % (w, h),
            "from": src.name, "unknown_options_dropped": sorted(k for k in opt_in if k not in names)}


def update_record_flag(dst, flag) -> bool:
    """The book check (0.36.52) flags a page after it was saved: put the new flag reason into its record too. False when there is no record to update; never raises."""
    try:
        path = record_path(dst)
        if not path.exists():
            return False
        data = json.loads(path.read_text(encoding="utf-8"))
        data["flag"] = flag
        data["changes"] = [c for c in (data.get("changes") or []) if not str(c).startswith("flagged for review:")]
        data["changes"].insert(0, "flagged for review: %s" % flag)
        (data.get("report") or {})["review"] = flag
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
        return True
    except Exception:
        return False


def plain_changes(report):
    """The Changes list of a page as plain text lines for changes.txt when the program has no window to take it from (the command
    line): the flag reason first, then the cleaner's own notes."""
    lines = []
    rep = report or {}
    if rep.get("review"):
        lines.append("flagged for review: %s" % rep["review"])
    for n in str(rep.get("notes") or "").split("; "):
        if n.strip():
            lines.append(n.strip())
    return lines


def sample_fingerprint(src_path, clean, settings, flag, profile=None):
    """A short code for 'this page, this result': the original (name, size, time), the program version, the settings and hand edits that
    made the result (not volatile things such as the page's state), the profile it was matched to, the flag reason and the cleaned
    pixels. The same page cleaned again with nothing changed gives the same code, so it is not saved twice."""
    h = hashlib.sha1()
    p = Path(src_path)
    try:
        st = p.stat()
        part = [p.name, st.st_size, st.st_mtime_ns]
    except OSError:
        part = [p.name, None, None]
    st_ = {k: v for k, v in (settings or {}).items() if k not in AUTO_SAMPLE_KEY_SKIP}
    prof = None
    if profile is not None:
        try:
            prof = profile_summary(profile)
        except Exception:
            prof = None
    h.update(json.dumps([__version__, part, _json_safe(st_), _json_safe(prof), str(flag)], sort_keys=True).encode("utf-8"))
    try:
        if clean is not None:
            h.update(np.ascontiguousarray(clean).tobytes())
    except Exception:
        pass
    return h.hexdigest()[:12]


def _free_bytes(folder):
    """Free space on the disk that holds `folder` (which may not exist yet), or None when it cannot be told."""
    import shutil
    p = Path(folder)
    for _i in range(64):
        if p.exists():
            break
        if p.parent == p:
            break
        p = p.parent
    try:
        return int(shutil.disk_usage(str(p)).free)
    except Exception:
        return None


def _with_timeout(fn, seconds):
    """Run fn() on a helper thread and wait at most `seconds`: (finished, result, exception). A call that hangs (a share that went away)
    is left behind on its daemon thread and the caller carries on."""
    box = {}

    def go():
        try:
            box["r"] = fn()
        except BaseException as e:                     # noqa: BLE001 - reported to the caller, never raised here
            box["e"] = e

    t = threading.Thread(target=go, daemon=True, name="auto-sample")
    t.start()
    t.join(seconds)
    if t.is_alive():
        return False, None, None
    return True, box.get("r"), box.get("e")


def auto_save_sample(roots, src_path, clean, report, settings=None, changes=None, trace=None, profile=None, flag=None, timeout=None):
    """Save the standard test-sample zip (see build_test_sample: original scan, cleaned page, before / after picture, report.json,
    settings.json, changes.txt, steps.jpg, trace.json, profile.json, info.json, note.txt) for ONE page that was flagged for review.
    `flag` is the flag reason (the page's report["review"]); with no flag nothing is written ("not_flagged"). The reason goes into
    note.txt and info.json ("flagged", "flag_reason"). The zip is named after the page's fingerprint, so the same page re-evaluated with
    nothing changed finds its zip and writes nothing ("duplicate"); a changed page (other settings, a hand edit, another result) is a new
    sample. Folders are tried in order (`roots`: see sample_roots); a folder that cannot be written, or has too little free space, is
    skipped with the reason kept. NEVER RAISES and never waits longer than `timeout` seconds (AUTO_SAMPLE_TIMEOUT): the result is a dict
    {"status": saved | duplicate | not_flagged | failed | timeout, "path", "message", "reason", "key"} for the caller to show."""
    res = {"status": "failed", "path": None, "message": "", "reason": flag, "key": None}
    try:
        if not flag:
            res.update(status="not_flagged", message="the page is not flagged: no test sample")
            return res
        src_path = Path(src_path)
        roots = [Path(r) for r in (roots or [])]
        if not roots:
            res["message"] = "no folder to save a test sample in"
            return res
        key = sample_fingerprint(src_path, clean, settings, flag, profile)
        res["key"] = key
        stem = re.sub(r"[^A-Za-z0-9._-]+", "_", src_path.stem)[:40] or "page"
        name = "sample_%s_flagged_%s" % (stem, key)
        for r in roots:                                  # saved before (in this folder or a fallback one) and still there
            try:
                if (r / (name + ".zip")).is_file():
                    res.update(status="duplicate", path=str(r / (name + ".zip")), message="test sample already saved: %s (nothing written)" % (name + ".zip"))
                    return res
            except OSError:
                pass
        why = str(flag).strip()
        note = ("Saved automatically because this page was flagged for review.\nReason: %s\n(Comic Page Cleaner %s)" % (why, __version__))
        extra = {"flagged": True, "flag_reason": why, "auto_saved": True, "sample_key": key}
        try:
            need = int(2 * src_path.stat().st_size + (clean.nbytes if clean is not None else 0) + AUTO_SAMPLE_MIN_FREE)
        except Exception:
            need = AUTO_SAMPLE_MIN_FREE
        problems = []
        limit = AUTO_SAMPLE_TIMEOUT if timeout is None else float(timeout)
        for r in roots:
            free = _free_bytes(r)
            if free is not None and free < need:
                problems.append("%s: only %d MB free (about %d MB needed)" % (r, free // 1048576, need // 1048576))
                continue
            done, z, err = _with_timeout(lambda r=r: build_test_sample(
                r, src_path, clean, report, settings, changes, note, True, trace=trace, profile=profile, tags=["flagged for review"],
                extra_info=extra, fixed_name=name), limit)
            if not done:
                problems.append("%s: no answer after %d s (the disk or share is not responding)" % (r, int(limit)))
                res.update(status="timeout")
                break                                    # another folder would likely stall too; the batch goes on
            if err is not None:
                problems.append("%s: %s: %s" % (r, type(err).__name__, err))
                continue
            res.update(status="saved", path=str(z), message="test sample saved: %s (in %s)" % (Path(z).name, Path(z).parent))
            if problems:
                res["message"] += "  [earlier folder(s) skipped: %s]" % "; ".join(problems)
            return res
        if res["status"] != "timeout":
            res["status"] = "failed"
        res["message"] = "test sample NOT saved: " + ("; ".join(problems) if problems else "no folder could be written")
        return res
    except Exception as e:                               # a sample must never stop a batch
        res.update(status="failed", message="test sample NOT saved: %s: %s" % (type(e).__name__, e))
        return res


class AutoSampler(threading.Thread):
    """Writes the automatic test samples of flagged pages on a background thread (the window uses it, so neither the cleaning nor the page
    on screen waits for a zip). submit() takes a snapshot of one flagged page; every finished result - saved, already saved, or NOT
    saved and why - is kept in `all` for the caller to report; a failure also goes to `log` (the window's error.log). Nothing here can
    reach the cleaning or the saving of pages."""

    def __init__(self, log=None):
        super().__init__(daemon=True, name="auto-sampler")
        self.q = queue.Queue()
        self.all = []                                    # finished results, oldest first: {"label", "status", "path", "message", "reason", "key"}
        self.log = log
        self._lock = threading.Lock()

    def submit(self, label, roots, src, clean, report, settings, changes, trace, profile, flag):
        self.q.put((label, roots, src, clean, report, settings, changes, trace, profile, flag))

    def pending(self):
        return self.q.unfinished_tasks

    def count(self):
        with self._lock:
            return len(self.all)

    def results_since(self, start):
        with self._lock:
            return list(self.all[start:])

    def run(self):
        while True:
            label, roots, src, clean, report, settings, changes, trace, profile, flag = self.q.get()
            try:
                res = auto_save_sample(roots, src, clean, report, settings, changes, trace=trace, profile=profile, flag=flag)
            except Exception as e:                       # (auto_save_sample does not raise; this is the second net)
                res = {"status": "failed", "path": None, "reason": flag, "key": None, "message": "test sample NOT saved: %s: %s" % (type(e).__name__, e)}
            res["label"] = label
            with self._lock:
                self.all.append(res)
            if res.get("status") in ("failed", "timeout") and self.log is not None:
                try:
                    self.log("Auto test sample for %s: %s" % (label, res.get("message")))
                except Exception:
                    pass
            self.q.task_done()


def auto_sample_summary(results, pending=0):
    """(heading, [lines]) for an end-of-run summary of automatic test samples, or None when there were none (the option was off, or no
    page was flagged). Failures are listed with their reason."""
    if not results:
        return None
    saved = [r for r in results if r.get("status") == "saved"]
    dup = [r for r in results if r.get("status") == "duplicate"]
    bad = [r for r in results if r.get("status") in ("failed", "timeout")]
    where = sorted({str(Path(r["path"]).parent) for r in saved if r.get("path")})
    head = "Test samples of flagged pages: %d saved, %d already saved%s%s" % (
        len(saved), len(dup), ", %d NOT saved" % len(bad) if bad else "", " (%d still being written)" % pending if pending else "")
    return head, ["Saved in: %s" % w for w in where[:3]] + ["%s: %s" % (r.get("label"), r.get("message")) for r in bad]


def config_path() -> Path:
    base = os.environ.get("APPDATA") or os.path.join(os.path.expanduser("~"), ".config")
    return Path(base) / "ComicPageCleaner" / "settings.json"


def load_config() -> dict:
    try:
        with open(config_path(), "r", encoding="utf-8") as fh:
            d = json.load(fh)
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def _json_default(o):
    """json fallback for numpy numbers / arrays and anything else odd, so one stray value can never abort a save half way."""
    try:
        return o.tolist() if hasattr(o, "tolist") else (o.item() if hasattr(o, "item") else str(o))
    except Exception:
        return str(o)


def write_json_atomic(path, obj, **kw) -> None:
    """Write JSON so the file is always either the old complete one or the new complete one: written beside it, then swapped in. A crash,
    a full disk or a second copy of the program can no longer leave a half-written settings / hand-edits file (which would read as empty)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".%d.tmp" % os.getpid())
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(obj, fh, default=_json_default, **kw)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        os.replace(tmp, path)
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass


def save_config(update: dict) -> bool:
    """Remember settings between runs (output location, output format). Never raises."""
    try:
        cfg = load_config()
        cfg.update(update)
        write_json_atomic(config_path(), cfg, indent=2)
        return True
    except Exception:
        return False


def default_output_root(source_folder: Path) -> Path:
    """Used when no output location is configured: a 'Cleaned' folder next to the originals."""
    source_folder = Path(source_folder)
    return source_folder.parent / DEFAULT_ROOT_NAME


class FolderPicks:
    """The folders chosen for one batch (no window code in it, so it can be tested). Every folder is its own comic: its first page is
    the cover and its pages are matched to each other, not to the pages of the other folders."""

    def __init__(self, exclude=None):
        self.items = []                                   # [Path], in the order they were added
        self.exclude = Path(exclude).resolve() if exclude else None      # the output location: never offered as a source folder

    @staticmethod
    def count_images(folder):
        """Pages directly inside `folder` (what a batch would take from it)."""
        try:
            return sum(1 for f in Path(folder).iterdir()
                       if f.suffix.lower() in IMAGE_EXTS and not f.name.startswith("._") and f.is_file())
        except OSError:
            return 0

    def add(self, folder):
        """Add one folder. Returns True when it was added (False: not a folder, or already in the list)."""
        try:
            p = Path(folder).resolve()
            if not p.is_dir() or p in self.items:
                return False
        except (OSError, ValueError, TypeError):
            return False
        self.items.append(p)
        return True

    def add_children(self, parent):
        """Add every sub-folder of `parent` that holds pages (natural order; hidden folders and the output location are left out).
        Returns how many were added."""
        try:
            kids = sorted((k for k in Path(parent).iterdir() if k.is_dir() and not k.name.startswith(".")), key=natural_key)
        except (OSError, TypeError, ValueError):
            return 0
        n = 0
        for k in kids:
            try:
                if self.exclude is not None and k.resolve() == self.exclude:
                    continue
            except OSError:
                continue
            if self.count_images(k) and self.add(k):
                n += 1
        return n

    def remove(self, indexes):
        for i in sorted({int(i) for i in indexes}, reverse=True):
            if 0 <= i < len(self.items):
                del self.items[i]

    def clear(self):
        self.items = []

    def total_pages(self):
        return sum(self.count_images(p) for p in self.items)

    def label(self, i):
        p = self.items[i]
        return "%s     (%d page%s)     %s" % (p.name or str(p), self.count_images(p), "" if self.count_images(p) == 1 else "s", p)


# --------------------------------------------------------------------------- #
# v0.37.39 (the five-features list: 'Open and save CBZ in the window, keeping ComicInfo.xml')
# --------------------------------------------------------------------------- #
CBZ_EXTS = {".cbz"}
CBZ_MARK = ".cbz_source.txt"     # in an unpacked comic's folder: the .cbz it came from
CBZ_MAX_ENTRY = 400 * 1024 * 1024
CBZ_MAX_TOTAL = 4 * 1024 * 1024 * 1024
COMICINFO = "ComicInfo.xml"


def cbz_work_root() -> Path:
    """Where .cbz files are unpacked to be cleaned (the temporary folder; one sub-folder per .cbz and version of it)."""
    import tempfile
    return Path(tempfile.gettempdir()) / "ComicPageCleaner_cbz"


def open_cbz(path, work_root=None) -> Path:
    """Unpack the pages (and ComicInfo.xml) of a .cbz into a folder named after it, and return that folder, so the comic is cleaned like any
    folder of pages and comes out under its own name. The same .cbz (same path, size and time) is unpacked once. Only images and
    ComicInfo.xml are taken, by their file name alone (a path inside the zip can never write outside the folder); pages in sub-folders keep
    their order (the sub-folder goes in front of the name). Raises zipfile.BadZipFile for a file that is not a zip."""
    src = Path(path).resolve()
    st = src.stat()
    key = hashlib.sha1(("%s|%d|%d" % (src, st.st_size, int(st.st_mtime))).encode("utf-8", "replace")).hexdigest()[:12]
    dest = Path(work_root or cbz_work_root()) / key / (src.stem or "comic")
    if (dest / CBZ_MARK).exists():
        return dest
    try:
        z = zipfile.ZipFile(src)
    except zipfile.BadZipFile:
        raise zipfile.BadZipFile("%s is not a .cbz (zip) file" % src.name) from None
    dest.mkdir(parents=True, exist_ok=True)
    total, used = 0, set()
    split = lambda i: [q for q in i.filename.replace("\\", "/").split("/") if q and q not in (".", "..")]
    junk = lambda ps: not ps or ps[0] == "__MACOSX" or any(q.startswith(".") for q in ps)
    dirs = [split(i)[:-1] for i in z.infolist() if not i.is_dir() and Path(i.filename).suffix.lower() in IMAGE_EXTS and not junk(split(i))]
    common = 0                                                        # the folder every page sits in ('pages/') is left off their names
    while dirs and all(len(d) > common for d in dirs) and len({d[common] for d in dirs}) == 1:
        common += 1
    with z:
        for info in sorted(z.infolist(), key=lambda i: natural_key(i.filename)):
            parts = split(info)
            if info.is_dir() or junk(parts):
                continue
            base = parts[-1]
            parts = parts[min(common, len(parts) - 1):]
            if base.lower() == COMICINFO.lower():
                out = dest / COMICINFO
            elif Path(base).suffix.lower() in IMAGE_EXTS:
                flat = "_".join(parts)
                flat = "".join(c if (c.isalnum() or c in " ._-()") else "_" for c in flat)
                n, stem_, ext_ = 1, Path(flat).stem, Path(flat).suffix
                while flat.lower() in used:
                    n += 1
                    flat = "%s_%d%s" % (stem_, n, ext_)
                used.add(flat.lower())
                out = dest / flat
            else:
                continue
            if info.file_size > CBZ_MAX_ENTRY or total + info.file_size > CBZ_MAX_TOTAL:
                continue
            total += info.file_size
            with z.open(info) as fi, open(out, "wb") as fo:
                shutil.copyfileobj(fi, fo, 1 << 20)
    (dest / CBZ_MARK).write_text(str(src), encoding="utf-8")
    return dest


def cbz_source_of(folder):
    """The .cbz a folder of pages was unpacked from (open_cbz), or None."""
    try:
        t = (Path(folder) / CBZ_MARK).read_text(encoding="utf-8").strip()
        return Path(t) if t else None
    except OSError:
        return None


def expand_cbz_inputs(paths, work_root=None) -> list:
    """Inputs with each .cbz replaced by the folder it is unpacked to; a folder also brings the .cbz files right inside it (each its own
    comic). Other inputs are kept as they are."""
    out = []
    for p in paths:
        p = Path(p)
        if p.is_file() and p.suffix.lower() in CBZ_EXTS:
            out.append(open_cbz(p, work_root))
            continue
        out.append(p)
        if p.is_dir():
            for c in sorted((c for c in p.iterdir() if c.is_file() and c.suffix.lower() in CBZ_EXTS and not c.name.startswith(".")),
                            key=lambda c: natural_key(c.name)):
                out.append(open_cbz(c, work_root))
    return out


def pack_cbz(page_dir, cbz_path, comicinfo=None) -> int:
    """Pack the cleaned pages in `page_dir` (images only, in page order) into `cbz_path`, with `comicinfo` (a ComicInfo.xml file) added
    unchanged. Written to a temporary name and moved into place, so a half-written .cbz is never left. Returns the number of pages."""
    page_dir, cbz_path = Path(page_dir), Path(cbz_path)
    pages = sorted((p for p in page_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS and not p.name.startswith(".")),
                   key=lambda p: natural_key(p.name))
    if not pages:
        return 0
    tmp = cbz_path.with_name(cbz_path.name + ".part")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:
        for p in pages:
            z.write(p, p.name)
        if comicinfo is not None and Path(comicinfo).is_file():
            z.write(comicinfo, COMICINFO, compress_type=zipfile.ZIP_DEFLATED)
    os.replace(tmp, cbz_path)
    return len(pages)


def cbz_has_info(cbz_path) -> bool:
    """Does the .cbz hold a ComicInfo.xml?"""
    try:
        with zipfile.ZipFile(cbz_path) as z:
            return any(n.split("/")[-1].lower() == COMICINFO.lower() for n in z.namelist())
    except (OSError, zipfile.BadZipFile):
        return False


def cbz_target(out_root, label, source=None) -> Path:
    """Where the cleaned .cbz of comic `label` goes: <out_root>/<label>.cbz, or '<label> (cleaned).cbz' when that would be the .cbz it came
    from (the output folder set to the comic's own folder) - an original is never written over."""
    t = Path(out_root) / (label + ".cbz")
    try:
        if source is not None and t.resolve() == Path(source).resolve():
            t = Path(out_root) / (label + " (cleaned).cbz")
    except OSError:
        pass
    return t


def plan_inputs(inputs, recursive=False, out_root=None):
    """Turn any mix of image files and folders into [(source_path, relative_output_path)].

    Every page is placed in a sub-folder named after the folder it came from, inside the
    output location:  <out_root>/<original folder name>/<page>.  `out_root` defaults to a
    'Cleaned' folder next to the first original folder. Returns (pairs, out_root, description).
    Raises FileNotFoundError / ValueError."""
    paths = [Path(p).resolve() for p in inputs]
    for p in paths:
        if not p.exists():
            raise FileNotFoundError(str(p))
    first = paths[0] if (paths[0].is_dir() or paths[0].suffix.lower() in CBZ_EXTS) else paths[0].parent   # (a .cbz is a comic, like a folder)
    root = Path(out_root).resolve() if out_root else default_output_root(first).resolve()
    paths = [Path(p).resolve() for p in expand_cbz_inputs(paths)]      # v0.37.39: a .cbz is cleaned as the folder it unpacks to

    entries = []                                   # (file, folder it came from, path inside that folder)
    for p in paths:
        if p.is_dir():
            entries += [(f, p, f.relative_to(p)) for f in collect_images(p, recursive, root)]
        else:
            entries.append((p, p.parent, Path(p.name)))

    # one label per distinct source folder; two different folders with the same name stay apart
    labels, used = {}, {}
    for _, folder, _ in entries:
        if folder in labels:
            continue
        base = folder.name or (folder.anchor.rstrip(":\\/") or "root")
        label, n = base, 1
        if label.lower() in used:
            label = "%s (%s)" % (base, folder.parent.name or "root")
        while label.lower() in used:
            n += 1
            label = "%s (%d)" % (base, n)
        used[label.lower()] = folder
        labels[folder] = label

    seen_src, seen_key, pairs = set(), set(), []
    for f, folder, sub in entries:
        if f in seen_src or f.suffix.lower() not in IMAGE_EXTS:
            continue
        seen_src.add(f)
        rel = Path(labels[folder]) / sub
        key = rel.with_suffix("").as_posix().lower()
        n = 1
        while key in seen_key:                     # a.jpg and a.png in one folder would both become a.webp
            n += 1
            rel = rel.with_name("%s_%d%s" % (sub.stem, n, sub.suffix)) if len(sub.parts) == 1 else \
                rel.with_name("%s_%d%s" % (rel.stem, n, rel.suffix))
            key = rel.with_suffix("").as_posix().lower()
        seen_key.add(key)
        pairs.append((f, rel))

    for f, rel in pairs:                           # never write into the folder holding the originals
        if (root / rel).parent == f.parent:
            raise ValueError("That output location would save into the same folder as the originals "
                             "(%s). Choose a different output location." % f.parent)
    desc = str(next(iter(labels))) if len(labels) == 1 else "%d folders" % len(labels)
    return pairs, root, desc


def account_pages(inputs, out_dir, recursive=False) -> dict:
    """v0.36.59: are all the pages accounted for? Compares the originals with the cleaned folder: every original needs a cleaned page of the same name (in any
    picture format) in its place; a cleaned picture with no original is listed too (a page the viewer split in two shows up here, so extras are information,
    not a failure). Returns {"expected", "found", "missing": [source paths], "extra": [output paths], "renamed": [(source, new name)], "ok": bool}. Never writes anything."""
    pairs, root, _desc = plan_inputs(inputs, recursive, out_dir)
    root = Path(out_dir).resolve()
    stems = {}                                        # folder -> {lower stem: path}
    labels = sorted({rel.parts[0] for _, rel in pairs}, key=natural_key)

    def folder_map(d):
        if d not in stems:
            m = {}
            if d.is_dir():
                for q in sorted(d.iterdir(), key=natural_key):
                    if q.is_file() and q.suffix.lower() in IMAGE_EXTS and not q.name.startswith("._"):
                        m.setdefault(q.stem.lower(), q)
            stems[d] = m
        return stems[d]
    missing, renamed, used = [], [], set()
    for f, rel in pairs:
        hit = folder_map((root / rel).parent).get(rel.stem.lower())
        if hit is None:
            missing.append(f)
        else:
            used.add(hit)
        if rel.stem != f.stem:
            renamed.append((f, rel.name))
    extra = []
    for label in labels:                              # pictures in this run's folders that no original explains
        base = root / label
        seen_dirs = {(root / rel).parent for _, rel in pairs if rel.parts[0] == label} | {base}
        for d in sorted(seen_dirs, key=natural_key):
            extra += [q for q in folder_map(d).values() if q not in used]
    extra = sorted(set(extra), key=natural_key)
    return {"expected": len(pairs), "found": len(pairs) - len(missing), "missing": missing, "extra": extra, "renamed": renamed,
            "ok": not missing, "out_dir": root}


def account_lines(res, limit=12) -> list:
    """The plain-words report of account_pages()."""
    L = []
    if res["ok"]:
        L.append("all %d original page(s) are accounted for in the cleaned folder" % res["expected"])
    else:
        L.append("%d of %d original page(s) have NO cleaned page:" % (len(res["missing"]), res["expected"]))
        L += ["   missing: %s" % m.name for m in res["missing"][:limit]]
        if len(res["missing"]) > limit:
            L.append("   ... and %d more" % (len(res["missing"]) - limit))
    if res["renamed"]:
        L.append("%d page(s) were saved under another name because two originals had the same name (e.g. %s -> %s)" % (len(res["renamed"]), res["renamed"][0][0].name, res["renamed"][0][1]))
    if res["extra"]:
        L.append("%d cleaned picture(s) in the output have no original (a page split in two, or files from another run):" % len(res["extra"]))
        L += ["   extra: %s" % e.name for e in res["extra"][:limit]]
        if len(res["extra"]) > limit:
            L.append("   ... and %d more" % (len(res["extra"]) - limit))
    return L


COMPARE_NUMBERS = ("width", "height", "angle", "paper_before", "paper_after", "noise_sigma", "lum_gain")


def _load_records(folder) -> dict:
    """{relative path without the record suffix, lower case: data} for every .cleaning.json under a folder."""
    out, root = {}, Path(folder)
    for q in sorted(root.rglob("*" + RECORD_SUFFIX), key=natural_key):
        try:
            data = json.loads(q.read_text(encoding="utf-8"))
        except Exception:
            data = {"error": "this record could not be read"}
        rel = q.relative_to(root).as_posix()
        out[rel[:-len(RECORD_SUFFIX)].lower()] = (rel[:-len(RECORD_SUFFIX)], data)
    return out


def compare_runs(old_dir, new_dir) -> dict:
    """v0.36.59: two cleaning runs side by side, from the .cleaning.json record files beside the saved pages (switch the record on first). Pages are matched by their
    place and name. Returns {"old": n, "new": n, "only_old": [...], "only_new": [...], "same": n, "changed": [{"page", "differences": [...]}]}; a difference is one plain sentence."""
    a, b = _load_records(old_dir), _load_records(new_dir)
    res = {"old": len(a), "new": len(b), "only_old": sorted((a[k][0] for k in a.keys() - b.keys()), key=str.lower),
           "only_new": sorted((b[k][0] for k in b.keys() - a.keys()), key=str.lower), "same": 0, "changed": []}
    for k in sorted(a.keys() & b.keys(), key=lambda x: natural_key(Path(x))):
        (name, da), (_n, db) = a[k], b[k]
        diffs = []
        if da.get("version") != db.get("version"):
            diffs.append("program version %s -> %s" % (da.get("version"), db.get("version")))
        if da.get("flag") != db.get("flag"):
            diffs.append("flag: %s -> %s" % (da.get("flag") or "none", db.get("flag") or "none"))
        ca, cb = [str(x) for x in (da.get("changes") or [])], [str(x) for x in (db.get("changes") or [])]
        ca_, cb_ = [x for x in ca if not x.startswith("flagged for review:")], [x for x in cb if not x.startswith("flagged for review:")]
        for x in cb_:
            if x not in ca_:
                diffs.append("new change: %s" % x)
        for x in ca_:
            if x not in cb_:
                diffs.append("change no longer made: %s" % x)
        oa, ob = da.get("options") or {}, db.get("options") or {}
        for key in sorted(set(oa) | set(ob)):
            if oa.get(key) != ob.get(key):
                diffs.append("setting %s: %s -> %s" % (key, oa.get(key), ob.get(key)))
        ra, rb = da.get("report") or {}, db.get("report") or {}
        for key in COMPARE_NUMBERS:
            va, vb = ra.get(key), rb.get(key)
            if va != vb and not (isinstance(va, (int, float)) and isinstance(vb, (int, float)) and abs(va - vb) <= 1e-6 * max(1.0, abs(va))):
                diffs.append("%s: %s -> %s" % (key, va, vb))
        if da.get("hand_edits") != db.get("hand_edits"):
            diffs.append("hand edits differ (%d -> %d)" % (len(da.get("hand_edits") or []), len(db.get("hand_edits") or [])))
        if diffs:
            res["changed"].append({"page": name, "differences": diffs})
        else:
            res["same"] += 1
    return res


def compare_lines(res, limit=8) -> list:
    L = ["records: %d in the first folder, %d in the second" % (res["old"], res["new"])]
    if not res["old"] or not res["new"]:
        L.append("a folder with no .cleaning.json files cannot be compared: switch 'Keep a record of every page' on (Settings, or --record) and clean again")
        return L
    L.append("%d page(s) identical, %d different, %d only in the first, %d only in the second" % (res["same"], len(res["changed"]), len(res["only_old"]), len(res["only_new"])))
    for name in res["only_old"][:limit]:
        L.append("  only in the first: %s" % name)
    for name in res["only_new"][:limit]:
        L.append("  only in the second: %s" % name)
    for c in res["changed"][:limit * 3]:
        L.append("  %s" % c["page"])
        L += ["      %s" % d for d in c["differences"][:limit]]
        if len(c["differences"]) > limit:
            L.append("      ... and %d more" % (len(c["differences"]) - limit))
    if len(res["changed"]) > limit * 3:
        L.append("  ... and %d more different pages (see the CSV)" % (len(res["changed"]) - limit * 3))
    return L


def write_compare_csv(res, path) -> str:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["page", "result", "difference"])
        for n in res["only_old"]:
            w.writerow([n, "only in the first", ""])
        for n in res["only_new"]:
            w.writerow([n, "only in the second", ""])
        for c in res["changed"]:
            for d in c["differences"]:
                w.writerow([c["page"], "different", d])
    return str(path)


def build_parser():
    p = argparse.ArgumentParser(
        prog="comic_cleaner",
        description="Clean up scanned / aged comic page images (deskew, de-yellow, denoise, deblur).",
        epilog=__doc__.split("Examples", 1)[1].join(["Examples", ""]) if "Examples" in __doc__ else None,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", type=Path, nargs="*",
                   help="one or more image files and/or folders (several files can be given at once)")
    p.add_argument("-o", "--output", type=Path, metavar="LOCATION",
                   help="where the output sub-folders are created (one per original folder, named after it). "
                        "Default: the saved location (see --set-output-root), else a 'Cleaned' folder next to the originals")
    p.add_argument("--set-output-root", type=Path, metavar="LOCATION",
                   help="remember LOCATION as the default output location (also used by the app); use '' to reset")
    p.add_argument("--preset", choices=list(PRESETS), default="normal",
                   help="light = gentlest, strong = most aggressive (default: normal)")
    g = p.add_argument_group("turn steps off")
    for name in ("deskew", "color", "levels", "denoise", "deblur", "consistency", "ink-fix"):
        g.add_argument("--no-" + name, action="store_true")
    t = p.add_argument_group("fine tuning (override the preset)")
    t.add_argument("--denoise", type=float, metavar="X", help="denoise strength, 1 = normal")
    t.add_argument("--deblur", type=float, metavar="X", help="deblur strength, 1 = normal")
    t.add_argument("--thin-text", type=float, metavar="X", help="thin blobbed lettering: 0 = off (default), 0.4 = gentle, 0.7 = strong")
    t.add_argument("--color-strength", type=float, metavar="X",
                   help="0 keeps the paper tint, 1 neutralises it fully")
    t.add_argument("--lighting", type=float, metavar="X",
                   help="auto-lighting strength: 0 off, 1 normal (default), 1.5 stronger")
    t.add_argument("--saturation", type=float, metavar="X", help="1 = unchanged")
    t.add_argument("--white-target", type=int, metavar="N", help="paper brightness 0-255 (default 250)")
    t.add_argument("--paper-tone", type=float, metavar="X", help="0 = white paper, 1 = cream newsprint (#F2EBD9) on vintage pages (default 1)")
    t.add_argument("--edges", choices=["pad", "crop", "same"], default=None,
                   help="what to do with the corners after straightening: pad = nothing is cut off; empty paper along the sides is "
                        "trimmed again on inside pages and a border stays only where the tilt needs one (default), "
                        "crop = trim the empty corners, same = keep the page size")
    t.add_argument("--no-edge-paper", action="store_true", help="do not clean stain on the blank paper along the page edges")
    t.add_argument("--record", action="store_true",
                   help="v0.36.56: write a small <page>.cleaning.json next to each cleaned page: the version, the settings, what was done, why a page was flagged")
    t.add_argument("--page-kind", dest="page_kind", choices=sorted(PAGE_KINDS), default=None,
                   help="v0.36.49: tell the program what kind of page this is instead of letting it decide (auto = it decides, the default): "
                        "paper = an ordinary scanned page, full_bleed = art to the edge with no paper margin, printed_ground = a printed wall / floor / tint, "
                        "digital = only convert, modern = never crop / trim / straighten / centre. Applies to every page of the run")
    t.add_argument("--no-centre", action="store_true", help="do not move the art to the middle of an older inside page (equal empty paper on both sides)")
    t.add_argument("--fix-crease", dest="fix_crease", action="store_true", help="v0.36.44: blend away a fold that cuts off a page corner through blank paper (strict: a straight 20-70 degree chord between two page edges, paper only, never across ink or a printed frame). Off by default")
    t.add_argument("--fix-stains", dest="fix_stains", action="store_true", help="v0.36.44: blend away a small, isolated grey-brown blotch inside a flesh area (skips anything ambiguous). Off by default")
    t.add_argument("--cool-fringe", dest="cool_fringe", type=float, metavar="X", help="v0.36.44: ease the blue cast left on line fringes, halftone greys and paper after the black steps (0 = off (default), 1 = full); blue, green, purple and plum inks and flesh are left alone")
    t.add_argument("--no-smudges", action="store_true", help="do not paint out grey smudges outside the art and smears in white word balloons")
    t.add_argument("--no-blend", action="store_true", help="do not even out the colour inside outlined areas (ageing blotches, a face paler on one side)")
    t.add_argument("--blend-colour", type=float, default=None, help="how strongly to even out colour inside outlined areas, 0 (off) .. 1.5 (default 1)")
    t.add_argument("--no-edge-ink-fix", action="store_true", help="do not remove stains that start at the page edge from printed colour")
    t.add_argument("--edge-zone", type=float, default=None, help="inches from the page edge within which a stain counts as an edge stain (default 1.4)")
    t.add_argument("--ink-fix", action="store_true", help="also try to remove stain from printed colour automatically (off by default)")
    t.add_argument("--no-colour-restore", action="store_true", help="do not strengthen printed colour that cleaning faded")
    t.add_argument("--no-black-anchor", action="store_true", help="do not set the page's black point from its lettering")
    t.add_argument("--no-deep-black", action="store_true", help="do not make large black-ink areas a deep neutral black")
    t.add_argument("--no-palette", action="store_true", help="do not move printed colour toward the Golden Age comic ink palette (Newsstand colour)")
    t.add_argument("--no-lettering", action="store_true", help="do not sharpen / thin / darken lettering for readability")
    t.add_argument("--no-extend", action="store_true", help="after trimming black scan edges, do not add paper margin back (page gets smaller)")
    t.add_argument("--no-trim", action="store_true", help="do not crop off black scanner strips along the page sides")
    t.add_argument("--no-frame-fix", action="store_true", help="leave the black slide-frame edge at the page border as is")
    t.add_argument("--no-cover", action="store_true", help="do not treat the first page as the cover (a cover is trimmed edge by edge, with no margin added back)")
    t.add_argument("--keep-size", action="store_true", help="same as --edges same")
    t.add_argument("--max-angle", type=float, metavar="DEG", help="largest rotation applied (default 3)")
    o = p.add_argument_group("output / workflow")
    o.add_argument("--format", choices=["webp", "webp-lossless", "png", "jpg", "same"], default="webp",
                   help="webp = small WebP that looks the same (default); webp-lossless = exact; same = keep each file's format")
    o.add_argument("--convert-only", dest="convert_only", action="store_true",
                   help="pass through: clean nothing, only write each page as the --format file type (a page already of that type is copied byte for byte)")
    o.add_argument("--quality", type=int, default=None,
                   help="fixed JPEG/WebP quality 1-99 (default: jpg 95; webp is chosen automatically per page)")
    o.add_argument("-j", "--jobs", type=int, default=0, help="pages processed at the same time (default 1: strictly one page at a time)")
    o.add_argument("-r", "--recursive", action="store_true", help="include sub-folders")
    o.add_argument("--compare", action="store_true",
                   help="also write before/after sheets to <output location>/_before-after/")
    o.add_argument("--analyze", action="store_true", help="measure and report only; write no images")
    o.add_argument("--auto-sample", dest="auto_sample", action="store_true", default=None,
                   help="save a test sample (a .zip with the original, the cleaned page, the report, the settings and why the page was flagged) of every page "
                        "flagged for review, in a _test_samples folder in the output location (the original's own folder if that cannot be written). "
                        "Default: the choice saved in the program's Settings window (off if never set)")
    o.add_argument("--no-auto-sample", dest="auto_sample", action="store_false", help="do not save test samples of flagged pages (overrides a saved choice)")
    o.add_argument("--canvas-era", dest="canvas_era", choices=CANVAS_CHOICES, default=None, metavar="{%s}" % ",".join(CANVAS_CHOICES),
                   help="v0.36.44: place each cleaned page on a standardized 300 DPI comic-age canvas (art centred in proportion inside safe margins on a paper-matched ground, "
                        "300 x 300 DPI metadata): golden 2325x3150, silver 2063x3150, bronze 1988x3075, modern 1988x3056; 'auto' tells the era from the pages' proportions and "
                        "paper (one era for the whole folder when its pages agree). Landscape pages (spreads) are left as they are. Default: the choice saved in the Settings window (off if never set)")
    o.add_argument("--cbz", action="store_true", help="also pack the result into <output>.cbz")
    o.add_argument("--overwrite", action="store_true", help="replace existing output files (also a page's older copy of another file type)")
    p.add_argument("--make-regress", dest="make_regress", metavar="NAME", default=None,
                   help="v0.36.57: do not clean anything: turn the ONE test sample (.zip) or page image given as input into the test page regress_pages/NAME "
                        "(the original, settings.json, profile.json and origin.txt), ready for the tests. Use --regress-dir for another place, --as-cover if it is a cover, --force to replace")
    p.add_argument("--regress-dir", dest="regress_dir", type=Path, default=None, help="where --make-regress puts the page (default: regress_pages next to this program)")
    p.add_argument("--force", action="store_true", help="--make-regress: replace a test page of that name that already exists")
    p.add_argument("--as-cover", dest="cover_page", action="store_true", help="--make-regress: the page is a cover (a sample zip already says so)")
    p.add_argument("--check-output", dest="check_output", type=Path, metavar="OUT_DIR", default=None,
                   help="v0.36.59: clean nothing: check that every original page given as input has a cleaned page in OUT_DIR (the place the cleaned pages were saved). Exit code 1 when pages are missing")
    p.add_argument("--compare-runs", dest="compare_runs", type=Path, nargs=2, metavar=("FIRST", "SECOND"), default=None,
                   help="v0.36.59: clean nothing: compare the .cleaning.json records of two cleaned folders (a run before and after a change). Needs the record switched on in both runs")
    p.add_argument("--compare-csv", dest="compare_csv", type=Path, default=None, help="--compare-runs: also write the differences to this .csv file")
    p.add_argument("--version", action="version", version="Comic Page Cleaner %s" % __version__)
    return p


def quality_for(fmt: str) -> int:
    """Save quality for an output-format choice. For WebP: 0 = automatic, 100 = lossless."""
    return {"webp": 0, "webp-lossless": 100}.get(fmt, 95)


def make_options(a) -> Options:
    opts = replace(Options(), **PRESETS[a.preset])
    for field, val in (("denoise", a.denoise), ("deblur", a.deblur), ("color_strength", a.color_strength),
                       ("saturation", a.saturation), ("light_strength", a.lighting), ("white_target", a.white_target), ("paper_tone", getattr(a, "paper_tone", None)),
                       ("max_angle", a.max_angle), ("thin_text", a.thin_text), ("cool_fringe", (max(0.0, min(1.0, a.cool_fringe)) if getattr(a, "cool_fringe", None) is not None else None))):
        if val is not None:
            opts = replace(opts, **{field: val})
    if getattr(a, "fix_crease", False):
        opts = replace(opts, crease_fix=1.0)
    if getattr(a, "fix_stains", False):
        opts = replace(opts, stain_spot=1.0)
    if a.no_deskew:
        opts = replace(opts, deskew=False)
    if a.no_color:
        opts = replace(opts, color=False)
    if a.no_levels:
        opts = replace(opts, levels=False)
    if a.no_denoise:
        opts = replace(opts, denoise=0.0)
    if a.no_deblur:
        opts = replace(opts, deblur=0.0)
    if a.no_consistency:
        opts = replace(opts, consistency=False)
    if getattr(a, "page_kind", None):
        opts = replace(opts, page_kind=normalise_page_kind(a.page_kind))
    if getattr(a, "record", False):
        opts = replace(opts, record=True)
    if getattr(a, "convert_only", False):
        opts = replace(opts, convert_only=True)
    if getattr(a, "no_centre", False):
        opts = replace(opts, centre_art=False)
    if getattr(a, "no_smudges", False):
        opts = replace(opts, remove_smudges=False)
    if getattr(a, "no_blend", False):
        opts = replace(opts, blend_colour=0.0)
    elif getattr(a, "blend_colour", None) is not None:
        opts = replace(opts, blend_colour=max(0.0, min(1.5, float(a.blend_colour))))
    if getattr(a, "no_edge_paper", False):
        opts = replace(opts, edge_paper=False)
    if getattr(a, "no_edge_ink_fix", False):
        opts = replace(opts, edge_ink_fix=False)
    if getattr(a, "edge_zone", None):
        opts = replace(opts, edge_zone_in=a.edge_zone)
    if getattr(a, "ink_fix", False):
        opts = replace(opts, ink_fix=True)
    if getattr(a, "no_ink_fix", False):
        opts = replace(opts, ink_fix=False)
    q = a.quality if a.quality is not None else quality_for(a.format)
    if a.edges:
        opts = replace(opts, rotate_edges=a.edges)
    elif a.keep_size:
        opts = replace(opts, rotate_edges="same")
    if getattr(a, "no_frame_fix", False):
        opts = replace(opts, fix_frame=False)
    if getattr(a, "no_colour_restore", False):
        opts = replace(opts, restore_colour=0.0)
    if getattr(a, "no_black_anchor", False):
        opts = replace(opts, black_anchor=0.0)
    if getattr(a, "no_deep_black", False):
        opts = replace(opts, deep_black=0.0)
    if getattr(a, "no_palette", False):
        opts = replace(opts, palette=0.0)
    if getattr(a, "no_lettering", False):
        opts = replace(opts, lettering=0.0)
    if getattr(a, "no_extend", False):
        opts = replace(opts, extend_page=False)
    if getattr(a, "no_trim", False):
        opts = replace(opts, trim_edges=False)
    return replace(opts, fmt=a.format, quality=q)


def main(argv=None) -> int:
    parser = build_parser()
    a = parser.parse_args(argv)
    if a.set_output_root is not None:
        val = str(a.set_output_root.resolve()) if str(a.set_output_root) not in ("", ".") else ""
        save_config({"output_root": val})
        print("output location %s" % ("set to: " + val if val else "reset to the default (a 'Cleaned' folder next to the originals)"))
        if not a.input:
            return 0
    if a.compare_runs:                             # v0.36.59: two runs side by side; nothing is cleaned
        for d in a.compare_runs:
            if not Path(d).is_dir():
                print("error: not a folder: %s" % d, file=sys.stderr)
                return 2
        res = compare_runs(*a.compare_runs)
        print("\n".join(compare_lines(res)))
        if a.compare_csv:
            print("csv: %s" % write_compare_csv(res, a.compare_csv))
        return 0 if res["old"] and res["new"] and not (res["changed"] or res["only_old"] or res["only_new"]) else (1 if res["old"] and res["new"] else 2)
    if not a.input:
        parser.error("give at least one image file or folder")
    if a.check_output:                             # v0.36.59: are all the pages there? nothing is cleaned
        try:
            res = account_pages(a.input, a.check_output, a.recursive)
        except (FileNotFoundError, ValueError) as e:
            print("error: %s" % e, file=sys.stderr)
            return 2
        print("\n".join(account_lines(res)))
        return 0 if res["ok"] else 1
    if a.make_regress:                             # v0.36.57: a test page from a sample; nothing is cleaned
        if len(a.input) != 1:
            parser.error("--make-regress takes exactly one test sample (.zip) or page image")
        try:
            res = make_regress_page(a.input[0], a.make_regress, a.regress_dir, cover=True if a.cover_page else None, force=a.force)
        except (ValueError, OSError, zipfile.BadZipFile, json.JSONDecodeError) as e:
            print("error: %s" % e, file=sys.stderr)
            return 2
        print("test page made: %s  (%s, %s)" % (res["folder"], res["pixels"], "a cover" if res["cover"] else "an inside page"))
        print("  files: %s" % ", ".join(res["files"]))
        if res["unknown_options_dropped"]:
            print("  settings not known to this version were left out: %s" % ", ".join(res["unknown_options_dropped"]))
        print("  next: write a test that reads it (see v45_real_pages in edge_tools_tests.py), and keep the original scan out of public git (it is ignored by .gitignore).")
        return 0
    if a.convert_only and a.analyze:
        parser.error("--convert-only and --analyze cannot be used together")
    if a.convert_only and canvas_choice(a.canvas_era) != "off":
        parser.error("--convert-only and --canvas-era cannot be used together (the canvas changes the page)")
    opts = make_options(a)
    auto_on = bool(a.auto_sample) if getattr(a, "auto_sample", None) is not None else bool(load_config().get("auto_sample"))
    auto_on = auto_on and not a.analyze                  # an analysis cleans nothing: there is no cleaned page to bundle
    canvas_pick = canvas_choice(a.canvas_era if getattr(a, "canvas_era", None) is not None else load_config().get("canvas_era"))
    if a.analyze or a.convert_only:
        canvas_pick = "off"                              # an analysis writes no page; a page that is only converted keeps its size

    out_root = a.output or load_config().get("output_root") or None
    try:
        pairs, out_dir, desc = plan_inputs(a.input, a.recursive, out_root)
    except (FileNotFoundError, ValueError, zipfile.BadZipFile) as e:
        print("error: %s" % e, file=sys.stderr)
        return 2
    if not pairs:
        print("no images found in the given input(s)", file=sys.stderr)
        return 1

    cmp_dir = out_dir / "_before-after"
    jobs = []
    skipped = 0
    first_of = {}                                  # the first page of EACH folder is its cover (several folders = several comics)
    for f, rel in pairs:
        first_of.setdefault(rel.parts[0], f)
    unfinished = 0
    for f, rel in pairs:
        dst = _out_path(rel, out_dir, opts.fmt)
        if not a.analyze:
            _stale = dst.with_name(dst.name + ".tmp")     # v0.37.35: a file an earlier run was writing when it stopped (power cut, crash)
            if _stale.exists():
                try:
                    _stale.unlink()
                except OSError:
                    pass
        if not a.analyze and dst.exists() and not a.overwrite:
            if output_whole(dst):
                skipped += 1
                continue
            unfinished += 1                                # an empty or cut-off file (from an older version, or copied badly): made again
        cmp_dst = (cmp_dir / rel).with_suffix(".jpg") if (a.compare and not a.analyze) else None
        page_opts = replace(opts, cover=True) if (f == first_of[rel.parts[0]] and not a.no_cover) else opts    # the first page of a folder is always the cover
        jobs.append((f, rel, dst, cmp_dst, page_opts, a.analyze, None) + (
            (({"out_dir": str(out_dir)} if auto_on else None), ({"choice": canvas_pick, "consensus": None} if canvas_pick != "off" else None))
            if (auto_on or canvas_pick != "off") else ()))

    folders = sorted({rel.parts[0] for _, rel in pairs}, key=natural_key)
    target = out_dir / folders[0] if len(folders) == 1 else "%s  (one sub-folder per original folder)" % out_dir
    print("%s %d page(s) from %s%s" % ("Analysing" if a.analyze else "Converting (nothing is cleaned)" if a.convert_only else "Cleaning", len(jobs), desc,
                                        "" if a.analyze else "  ->  %s" % target))
    if skipped:
        print("skipping %d page(s) already present in the output folder (use --overwrite to redo)" % skipped)
    if unfinished:
        print("making %d page(s) again: their file in the output folder is empty or damaged" % unfinished)

    if canvas_pick != "off":
        print("Canvas: %s (300 DPI)" % ("era told from each folder's pages" if canvas_pick == "auto" else canvas_pick + " " + "x".join(str(v) for v in CANVAS_ERAS[canvas_pick])), flush=True)
    if canvas_pick == "auto" and jobs:
        eras = {}
        for _f, _rel in pairs:
            eras.setdefault(_rel.parts[0], []).append(_f)
        votes = {}
        for folder, files in eras.items():
            if len(files) >= 2:
                votes[folder] = batch_era(files)
                v = votes[folder]
                print("  era of %s: %s (%d sample page(s) agree %.0f%%)" % (folder, v["era"] or "not told", v["n"], 100 * v["share"]), flush=True)
        jobs = [j[:8] + (dict(j[8], consensus=votes.get(j[1].parts[0])),) for j in jobs]
    if opts.consistency and not a.analyze and not a.convert_only and len(pairs) > 1:
        # pages are matched to the others of THEIR OWN folder: two folders are two comics, with their own paper and black
        by_folder = {}
        for f, rel in pairs:
            by_folder.setdefault(rel.parts[0], []).append(f)
        profiles = {}
        for folder, files in by_folder.items():
            if len(files) < 2:
                continue
            print("Measuring %d sample page(s)%s so the pages can be matched to each other..."
                  % (len(pick_samples(len(files))), " of %s" % folder if len(by_folder) > 1 else ""), flush=True)
            profile = build_profile(files, opts)
            profiles[folder] = profile
            if profile.get("tone"):                               # v0.37.33 Book match
                print("  book paper: %s (pages near the line between white and vintage stock follow it)" % profile["tone"])
            if profile.get("ref") is not None or profile.get("bp") is not None or profile.get("black") is not None:
                print("  shared black ink %s" % ("/".join("%d" % round(v * 255) for v in profile["black"]["core"]) if profile.get("black") else "-"))
                print("  shared paper reference %s, shared black point %s" % (
                    hexcol(profile["ref"]) if profile.get("ref") else "-",
                    "%d" % round(profile["bp"] * 255) if profile.get("bp") else "-"))
        jobs = [j[:6] + (profiles.get(j[1].parts[0]),) + j[7:] for j in jobs]
    workers = a.jobs or 1
    workers = max(1, min(workers, len(jobs) or 1))
    if workers > 1:                                # v0.37.35 (harden): as many pages at once as fit in memory with the biggest of them
        fit = memory_workers([j[0] for j in jobs], workers)
        if fit < workers:
            print("cleaning %d page(s) at a time, not %d: the biggest pages need about %.1f GB each and this computer has %.0f GB"
                  % (fit, workers, page_gb(max_mpx([j[0] for j in jobs])), ram_gb() or 0), flush=True)
            workers = fit
    results = []
    t0 = time.perf_counter()
    stopped = None

    def _full(r):                                  # v0.37.35: a full disk stops the run (every later page would fail the same way)
        return r.get("error_kind") == "disk_full"
    if workers == 1:
        for i, j in enumerate(jobs, 1):
            r = _work(j)
            results.append(r)
            print(fmt_line(i, len(jobs), r), flush=True)
            if _full(r):
                stopped = i
                break
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                                 mp_context=multiprocessing.get_context("spawn")) as ex:   # same on every system (a forked worker can hang after OpenCV has used its threads)
            futs = [ex.submit(_work, j) for j in jobs]
            for i, fu in enumerate(as_completed(futs), 1):
                try:
                    r = fu.result()
                except Exception as e:             # v0.37.35: a worker that died (out of memory) is one failed page, not the end of the run
                    r = {"file": "?", "error": "a cleaning process stopped unexpectedly - most likely the computer ran out of memory (%s)" % friendly_error(e)}
                    for f_, j_ in zip(futs, jobs):
                        if f_ is fu:
                            r["file"] = str(j_[1])
                    if "BrokenProcessPool" in type(e).__name__:
                        results.append(r)
                        print(fmt_line(i, len(jobs), r), flush=True)
                        print("the cleaning processes stopped (out of memory?): try again with fewer pages at once (-j 1)", flush=True)
                        stopped = i
                        break
                results.append(r)
                print(fmt_line(i, len(jobs), r), flush=True)
                if _full(r):
                    stopped = i
                    for f_ in futs:
                        f_.cancel()
                    break
    if stopped is not None and stopped < len(jobs):
        print("STOPPED after %d of %d page(s): %s. The pages saved so far are complete; run again (after making room) and the rest are "
              "cleaned - the finished ones are skipped." % (stopped, len(jobs), "the disk is full" if any(_full(r) for r in results) else "see above"),
              flush=True)

    results.sort(key=lambda r: natural_key(Path(r["file"])))
    for r in results:
        r["version"] = __version__
    if not a.analyze:                              # v0.36.52: each input folder is one book; its pages are compared with each other
        for label in folders:
            _bk = [r for r in results if Path(r["file"]).parts[0] == label]
            apply_book_check(_bk)
        for r in results:
            if r.get("review") and "book check:" in r["review"]:
                print("  <CHECK: %s - %s>" % (Path(r["file"]).name, r["review"].split("book check:")[-1].strip()), flush=True)
                if r.get("record"):                    # v0.36.56: the record was written before the book was compared: bring its flag up to date
                    update_record_flag(_out_path(Path(r["file"]), out_dir, opts.fmt), r["review"])
    errors = [r for r in results if r.get("error")]
    sample_status = [(r.get("auto_sample") or {}).get("status") for r in results if isinstance(r.get("auto_sample"), dict)]

    if results:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        rpt = out_dir / ("%s_%s.csv" % ("analysis" if a.analyze else "cleaning_report", stamp))
        rpt.parent.mkdir(parents=True, exist_ok=True)
        with open(rpt, "w", newline="", encoding="utf-8") as fh:
            for r in results:                          # (only when the option is on: the report keeps its columns otherwise)
                if isinstance(r.get("auto_sample"), dict):
                    r["auto_sample"] = "%s: %s" % (r["auto_sample"].get("status"), r["auto_sample"].get("path") or r["auto_sample"].get("message"))
            for r in results:
                if isinstance(r.get("canvas"), dict):
                    r["canvas"] = (("skipped: " + str(r["canvas"].get("skipped"))) if r["canvas"].get("skipped") else
                                   "%s %dx%d (%s)" % (r["canvas"].get("era"), r["canvas"]["canvas"][0], r["canvas"]["canvas"][1], r["canvas"].get("source")))
            w = csv.DictWriter(fh, fieldnames=CSV_FIELDS + (["auto_sample"] if auto_on else []) + (["canvas"] if canvas_pick != "off" else []), extrasaction="ignore")
            w.writeheader()
            w.writerows(results)
        print("report: %s" % rpt)

    if not a.analyze:                              # v0.36.70: a page is in the output once: its older copies of another file type go when the new one is there
        src_of = {str(rel): f for f, rel in pairs}
        made = [(src_of[r["file"]], _out_path(Path(r["file"]), out_dir, opts.fmt)) for r in results if not r.get("error") and r["file"] in src_of]
        if a.overwrite:
            res = [remove_old_copies(f, d) for f, d in made]
            n_gone, left = sum(len(g) for g, _ in res), [n for _, ns in res for n in ns]
            if n_gone:
                print("replaced %d older copies of another file type" % n_gone)
            if left:
                print("WARNING: %d older copies could not be removed (open in another program?): %s%s" % (len(left), ", ".join(left[:8]), " ..." if len(left) > 8 else ""))
        else:
            n_old = sum(1 for f, d in made if old_copies(f, d))
            if n_old:
                print("%d page(s) also have an older copy of another file type in the output folder (--overwrite replaces it)" % n_old)

    src_of = {}
    for p_, rel_ in pairs:                         # v0.37.39: the folder each comic came from (a .cbz unpacked: its ComicInfo.xml goes back in)
        src_of.setdefault(rel_.parts[0], p_.parent)
    if not a.analyze:
        for label in folders:                      # one .cbz per original folder (--cbz), and always for a comic that came as a .cbz
            from_cbz = cbz_source_of(src_of.get(label, Path("."))) if label in src_of else None
            if not (a.cbz or from_cbz):
                continue
            outs = [_out_path(Path(r["file"]), out_dir, opts.fmt) for r in results
                    if not r.get("error") and Path(r["file"]).parts[0] == label]
            outs = [p for p in outs if p.exists()]
            if not outs:
                continue
            cbz = cbz_target(out_dir, label, from_cbz)
            info = src_of[label] / COMICINFO if label in src_of else None
            tmp = cbz.with_name(cbz.name + ".part")
            with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:
                for p in sorted(outs, key=natural_key):
                    z.write(p, p.relative_to(out_dir / label).as_posix())
                if info is not None and info.is_file():
                    z.write(info, COMICINFO, compress_type=zipfile.ZIP_DEFLATED)
            os.replace(tmp, cbz)
            print("cbz: %s" % cbz)
    if a.compare and not a.analyze:
        print("before/after sheets: %s" % cmp_dir)

    if auto_on:
        bad = sample_status.count("failed") + sample_status.count("timeout")
        print("test samples of flagged pages: %d saved, %d already saved, %d NOT saved%s" % (
            sample_status.count("saved"), sample_status.count("duplicate"), bad,
            " (see the warnings above; the batch was not affected)" if bad else ""))
    if not a.analyze and pairs:                    # v0.36.59: every original page needs its cleaned page
        try:
            gone = [f for f, rel in pairs if not _out_path(rel, out_dir, opts.fmt).exists()]
            if gone:
                print("CHECK: %d of %d original page(s) have no cleaned page: %s%s" % (len(gone), len(pairs), ", ".join(g.name for g in gone[:8]), " ..." if len(gone) > 8 else ""))
            else:
                print("all %d original page(s) are accounted for in the output" % len(pairs))
        except Exception:
            pass
    print("done: %d ok, %d failed, %.1fs" % (len(results) - len(errors), len(errors),
                                             time.perf_counter() - t0))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())

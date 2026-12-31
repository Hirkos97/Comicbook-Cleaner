"""Reading and saving pictures: what fits in memory, the small WebP files, working copies, before / after sheets."""
from __future__ import annotations

import json
import math
import os
import warnings
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from cleaning.basics import to_u8

# ==== the code ====


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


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


WEBP_LOSSLESS_CHECK = 1.5  # v0.37.10: the real lossless file is made (to keep the smaller) only when a fast lossless pass is within 1.5x of the lossy file


# --------------------------------------------------------------------------- #
# WebP (small files): one save, and a look at the result (webp_small)
# --------------------------------------------------------------------------- #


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
# Output location: <output location> / <name of the original folder> / pages
# --------------------------------------------------------------------------- #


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

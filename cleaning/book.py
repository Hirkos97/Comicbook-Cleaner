"""A whole book: its paper and black from all its pages, and pages that differ from the rest."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from cleaning.basics import Options, _hex_to_rgb01
from cleaning.files import load_rgb
from cleaning.paper import PROFILE_DE, color_de
from cleaning.pagekind import page_kinds_of
from cleaning.colour import book_tone_vote
from cleaning.clean_page import PROFILE_BLACK_TOL, clean_array

# ==== the code ====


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

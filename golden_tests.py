#!/usr/bin/env python3
"""Golden-page check: does this version still clean the user's real sample pages the way they were accepted?

The folder golden/ holds a set of the pages you sent in sample zips (golden/inputs/<id>/original.jpg + settings.json
[+ profile.json]) and, for each, a compact FINGERPRINT of the result that was accepted as good (golden/expected/<id>.json,
plus a small picture, <id>.jpg, for people). The check cleans every page again with the code in this folder and compares:

  colour   the page is cut into 64 px tiles; each tile's average colour (CIE Lab) must stay within a few units of the
           accepted one, and the page's overall colour cast must not move   (catches: yellow panel turned blue, faces
           gone blotchy or washed out, ink tinted)
  local    the same colour comparison again on 16 px tiles, so a small blotch (a patchy face) is seen even though it
           barely moves a 64 px tile
  detail   each tile's fine-detail energy (Laplacian of the lightness) must not collapse or explode  (catches: smeared
           lettering, blurred line art, noise made into texture)
  size     the cleaned page must keep its size to within a few pixels  (catches: a page trimmed or padded by mistake)
  ceiling  an inside page may never come out LARGER than version 0.36.39 made it (manifest key "max_size": [width, height]);
           centring only trims empty paper, it never pads or shifts   (catches: a page grown just to centre the art, v0.36.41)

It is a tripwire, not a judge: a legitimate improvement also changes pages. When a change is deliberate, look at the
report pictures (--report DIR), and if they are better, accept them:  python golden_tests.py --accept [ids]

  python golden_tests.py                       check every page (exit code 1 if any page changed too much)
  python golden_tests.py --report DIR          also write DIR/<id>_compare.jpg for each page that failed (all with --all-reports)
  python golden_tests.py --only ID [ID ...]    check some pages only
  python golden_tests.py --quick               check the QUICK set only (manifest key "quick": about a third of the pages, two or three per book plus
                                               the pages that caught side effects before) - after each change; all pages before a version goes to GitHub
  python golden_tests.py --accept [ID ...]     take the current results as the new accepted ones (all pages when none named)
  python golden_tests.py --module-dir PATH     test another copy of comic_cleaner.py (e.g. an older version, to see what it would flag)
  python golden_tests.py --other-computer     wider LOCAL limits for a computer other than the one the accepted results were made on
  python golden_tests.py --jobs N              pages cleaned at the same time (default: up to 4)
  python golden_tests.py --samples             only the pages added from test samples (v0.37.31: the tick box in Save test sample)
  python golden_tests.py --all                 check every page even when its code did not change (see v0.37.32 below)

v0.37.32: ONLY THE PAGES A CHANGE CAN AFFECT ARE CLEANED. Each time a page is accepted or passes, the check writes down which parts of the
program cleaning it used (every function it ran, the settings it took from the defaults) and a fingerprint of each one (golden/expected/
<id>.uses.json). Next time, a page whose parts are all unchanged, with the same original and settings, and with the same Python, OpenCV and
numpy, gives the same result, so it is not cleaned again: it is listed as 'same code' and counts as passed. A page is cleaned when any part
it used changed, when it has no record yet (the first run is a full one), or with --all. A change to a constant (PAPER_GROUND_DROP = 28.0)
counts for every function that names it; a change outside the functions (imports, a setting's default) counts for every page that
could depend on it.

v0.37.31: a page added from a test sample is NEW until it is accepted: it is cleaned and listed, but it is not counted as passed or
failed. Look at it (--report DIR --all-reports writes its picture) and, once it is fixed and looks right, accept it:
python golden_tests.py --accept <id>. Until then the other pages are checked as usual.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
GOLD = HERE / "golden"
TILE = 64
FINE = 16

# ---- how much change is too much (tuned on repeat runs and on the older versions that really had these bugs)
SIZE_TOL = 3            # px, each side
MEAN_DE = 0.8           # average tile colour change over the whole page (CIE Lab units)
TILE_DE = 4.0           # a tile "moved" when its colour changes by more than this ...
FRAC_MOVED = 0.03       # ... and this share of the page's tiles may move
WORST_DE = 9.0          # no single tile may move more than this
CAST = 1.5              # overall a/b (colour cast) shift of the page
E_MIN = 2.0             # tiles with less detail than this (flat paper, flat colour) are not judged for sharpness
SHARP_LOSS = 0.55       # detail energy below this fraction of the accepted ...
SHARP_GAIN = 1.8        # ... or above this multiple counts as lost / gained
FRAC_LOST = 0.02        # share of the detailed tiles that may lose detail
FRAC_GAINED = 0.03      # ... or gain it
FINE_WORST = 12.0       # 16 px tiles: no single small spot may change colour by more than this ...
FINE_FRAC = 0.0015      # ... and no more than this share of the tiles may change by more than 6

# The limits above are for the computer the accepted results were made on (and any computer that gives bit-identical numbers: the
# same program version gives the same page there, so any change is real). Another computer - another processor, another OpenCV
# build - rounds the last decimal of some sums differently, and a few decisions that sit right on a threshold then tip the other
# way: a strip of damaged page edge is rebuilt a few pixels wider, a small patch of faded colour is strengthened or not, the page
# is straightened by 0.02 degrees more or less (half a pixel at the far corner). It is visually the same page, but the
# tile numbers move. --other-computer allows for that: local limits (one tile, one small spot, a few detail tiles) and the
# half-pixel page shift (average / share of tiles that moved) are widened; the overall colour cast and the page size stay tight, and
# a changed colour across a large part of the page (a yellow panel gone blue, a washed-out page) is still far beyond the limits.
OTHER_COMPUTER = dict(MEAN_DE=1.5, FRAC_MOVED=0.08, WORST_DE=20.0, FINE_WORST=45.0, FINE_FRAC=0.08, FRAC_LOST=0.08, FRAC_GAINED=0.08)
LEVEL = "same"
REPORT_KEEP_W = 760     # width of the copies of each page kept for the report pictures (8-bit)


def lim(name):
    return OTHER_COMPUTER.get(name, globals()[name]) if LEVEL == "other" else globals()[name]


def load_module(module_dir):
    if module_dir:
        sys.path.insert(0, str(Path(module_dir).resolve()))
    else:
        sys.path.insert(0, str(HERE))
    import comic_cleaner as cc
    return cc


def manifest():
    with open(GOLD / "manifest.json", encoding="utf-8") as f:
        return json.load(f)


def sample_dir(man, sid):
    return GOLD / "inputs" / man["samples"][sid].get("input", sid)


def fingerprint(out):
    """Compact description of a cleaned page (float RGB 0..1): size, tile colours, tile detail."""
    h, w = out.shape[:2]
    lab = cv2.cvtColor(np.ascontiguousarray(out, np.float32), cv2.COLOR_RGB2Lab)
    gh, gw = max(1, round(h / TILE)), max(1, round(w / TILE))
    lab_g = cv2.resize(lab, (gw, gh), interpolation=cv2.INTER_AREA)
    lap = cv2.Laplacian(np.ascontiguousarray(lab[..., 0]), cv2.CV_32F, ksize=3)
    en = cv2.resize(lap * lap, (gw, gh), interpolation=cv2.INTER_AREA)
    fh, fw = max(1, round(h / FINE)), max(1, round(w / FINE))
    fine = cv2.resize(lab, (fw, fh), interpolation=cv2.INTER_AREA)
    return {"size": np.array([w, h], np.int32), "lab": np.round(lab_g, 2).astype(np.float32), "energy": np.round(en, 3).astype(np.float32),
            "fine": np.round(fine * 20).astype(np.int16)}                  # fine: Lab x 20, whole numbers (small files)


def compare(exp, fp, max_size=None):
    """Return (metrics dict, list of problems). `exp` / `fp` are fingerprints; `max_size` = (width, height) ceiling or None."""
    ew, eh = [int(v) for v in exp["size"]]
    w, h = [int(v) for v in fp["size"]]
    problems = []
    if abs(w - ew) > lim("SIZE_TOL") or abs(h - eh) > lim("SIZE_TOL"):
        problems.append("size %dx%d, accepted %dx%d" % (w, h, ew, eh))
    if max_size is not None and (w > int(max_size[0]) + lim("SIZE_TOL") or h > int(max_size[1]) + lim("SIZE_TOL")):
        problems.append("page is larger than 0.36.39 made it: %dx%d, ceiling %dx%d (an inside page is only trimmed, never grown)" % (
            w, h, int(max_size[0]), int(max_size[1])))
    el, nl = np.asarray(exp["lab"], np.float32), np.asarray(fp["lab"], np.float32)
    ee, ne = np.asarray(exp["energy"], np.float32), np.asarray(fp["energy"], np.float32)
    ef, nf = np.asarray(exp["fine"], np.float32) / 20.0, np.asarray(fp["fine"], np.float32) / 20.0
    if el.shape != nl.shape:                                   # a different size: compare on the accepted grid anyway
        nl = cv2.resize(nl, (el.shape[1], el.shape[0]), interpolation=cv2.INTER_LINEAR)
        ne = cv2.resize(ne, (ee.shape[1], ee.shape[0]), interpolation=cv2.INTER_LINEAR)
    if ef.shape != nf.shape:
        nf = cv2.resize(nf, (ef.shape[1], ef.shape[0]), interpolation=cv2.INTER_LINEAR)
    fde = np.sqrt(((ef - nf) ** 2).sum(axis=-1))
    fine_worst, fine_frac = float(fde.max()), float((fde > 6.0).mean())
    de = np.sqrt(((el - nl) ** 2).sum(axis=-1))
    mean_de, worst, moved = float(de.mean()), float(de.max()), float((de > lim("TILE_DE")).mean())
    cast = float(np.hypot(*(nl[..., 1:].reshape(-1, 2).mean(0) - el[..., 1:].reshape(-1, 2).mean(0))))
    mask = ee > lim("E_MIN")
    ratio = (ne + 1e-3) / (ee + 1e-3)
    n = max(int(mask.sum()), 1)
    lost = float(((ratio < lim("SHARP_LOSS")) & mask).sum() / n)
    gained = float(((ratio > lim("SHARP_GAIN")) & mask).sum() / n)
    m = {"mean_de": mean_de, "worst_de": worst, "moved": moved, "cast": cast, "lost": lost, "gained": gained,
         "fine_worst": fine_worst, "fine_frac": fine_frac, "de": de, "fde": fde, "ratio": ratio, "mask": mask}
    if mean_de > lim("MEAN_DE"):
        problems.append("average colour moved %.2f (limit %.1f)" % (mean_de, lim("MEAN_DE")))
    if moved > lim("FRAC_MOVED"):
        problems.append("%.0f%% of the page changed colour by more than %.0f (limit %.0f%%)" % (moved * 100, lim("TILE_DE"), lim("FRAC_MOVED") * 100))
    if worst > lim("WORST_DE"):
        problems.append("one area changed colour by %.1f (limit %.0f)" % (worst, lim("WORST_DE")))
    if fine_worst > lim("FINE_WORST"):
        problems.append("a small spot changed colour by %.1f (limit %.0f)" % (fine_worst, lim("FINE_WORST")))
    if fine_frac > lim("FINE_FRAC"):
        problems.append("%.2f%% of the small tiles changed colour by more than 6 (limit %.2f%%)" % (fine_frac * 100, lim("FINE_FRAC") * 100))
    if cast > lim("CAST"):
        problems.append("overall colour cast moved %.2f (limit %.1f)" % (cast, lim("CAST")))
    if lost > lim("FRAC_LOST"):
        problems.append("%.0f%% of the detailed areas lost detail (smeared / blurred; limit %.0f%%)" % (lost * 100, lim("FRAC_LOST") * 100))
    if gained > lim("FRAC_GAINED"):
        problems.append("%.0f%% of the detailed areas gained detail (sharpened / noisier; limit %.0f%%)" % (gained * 100, lim("FRAC_GAINED") * 100))
    return m, problems


# ---- v0.37.32: which parts of the program a page used, and whether any of them changed since
import ast
import hashlib
import platform

USES_FORMAT = 1


def _h(text):
    return hashlib.sha1(text.encode("utf-8", "replace")).hexdigest()[:12]


CODE_MARK = "# ==== the code ====\n"


def program_text(folder):
    """v0.37.71: the cleaning program as the one text it was before it was split: comic_cleaner.py's own description, the imports, and the code of the parts
    of the folder cleaning in their order. A copy of the program from before the split is simply its comic_cleaner.py. The tests read this text and build
    their broken copies from it."""
    folder = Path(folder)
    main = (folder / "comic_cleaner.py").read_text(encoding="utf-8")
    if not (folder / "cleaning" / "__init__.py").exists():
        return main
    names = next(ast.literal_eval(n.value) for n in ast.parse((folder / "cleaning" / "__init__.py").read_text(encoding="utf-8")).body
                 if isinstance(n, ast.Assign) and n.targets[0].id == "PARTS")
    imports, code = [], []
    for name in names:
        text = (folder / "cleaning" / (name + ".py")).read_text(encoding="utf-8")
        assert text.count(CODE_MARK) == 1, name
        head, body = text.split(CODE_MARK)
        code.append(body.strip("\n"))
        for node in ast.parse(head).body:
            if isinstance(node, (ast.Import, ast.ImportFrom)) and not (getattr(node, "module", None) or "").startswith(("cleaning.", "__future__")):
                line = ast.unparse(node)
                if line not in imports: imports.append(line)
    return ("from __future__ import annotations\n" + "\n".join(imports) + "\n\n" + CODE_MARK + "\n\n" + "\n\n\n".join(code)
            + '\n\n\nif __name__ == "__main__":\n    sys.exit(main())\n')


def code_index(path, src=None):
    """{key: fingerprint} for one source file. Keys: 'file:qualname' for every function and method (as Python names them:
    outer.<locals>.inner, Class.method), 'file:Class.<body>' for a class body without its methods, 'file:Class.<field>.NAME' for a
    dataclass field's default, 'file:<module>' for everything outside functions and classes that is not a plain NAME = value line.
    A function's fingerprint covers its own text (decorators and defaults too) and the text of every module-level NAME = value line
    it names, so changing a constant changes every function that uses it."""
    src = Path(path).read_text(encoding="utf-8") if src is None else src
    tree = ast.parse(src)
    fn = Path(path).name
    seg = lambda n: ast.get_source_segment(src, n) or ast.dump(n)
    consts, rest = {}, []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        tgt = None
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            tgt = node.targets[0].id
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            tgt = node.target.id
        if tgt:
            consts[tgt] = consts.get(tgt, "") + seg(node) + "\n"
        else:
            rest.append(seg(node))
    out = {fn + ":<module>": _h("\n".join(rest))}
    classes = {}

    def names_in(node):
        return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}

    def deco(node):
        return "".join("@" + seg(d) + "\n" for d in getattr(node, "decorator_list", []))

    def visit(node, qual):
        for ch in ast.iter_child_nodes(node):
            if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef)):
                q = qual + ch.name
                used = sorted(n for n in names_in(ch) if n in consts or n in classes)
                text = deco(ch) + seg(ch) + "".join("\n#" + n + "=" + (consts.get(n) or classes.get(n, "")) for n in used)
                out[fn + ":" + q] = _h(text)
                visit(ch, q + ".<locals>.")
            elif isinstance(ch, ast.ClassDef):
                q = qual + ch.name
                body = [b for b in ch.body if not isinstance(b, (ast.FunctionDef, ast.AsyncFunctionDef))]
                for b in body:
                    if isinstance(b, ast.AnnAssign) and isinstance(b.target, ast.Name):
                        out[fn + ":" + q + ".<field>." + b.target.id] = _h(seg(b))
                other = [b for b in body if not (isinstance(b, ast.AnnAssign) and isinstance(b.target, ast.Name))]
                out[fn + ":" + q + ".<body>"] = _h(deco(ch) + ch.name + "".join(seg(b) for b in other))
                visit(ch, q + ".")
            else:
                visit(ch, qual)
    # class bodies first, so a function that names a class depends on it
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            classes[node.name] = "".join(seg(b) for b in node.body if not isinstance(b, (ast.FunctionDef, ast.AsyncFunctionDef)))
    visit(tree, "")
    return out


def code_key(index, filename, qualname):
    """The index key for a code object Python ran: a lambda, comprehension or nested class falls back to the function round it."""
    q = qualname
    while True:
        k = filename + ":" + q
        if k in index:
            return k
        if "." not in q:
            return filename + ":<module>"
        q = q.rsplit(".", 1)[0]
        if q.endswith(".<locals>"):
            q = q[: -len(".<locals>")]


def runtime_tag(cc_mod=None):
    return {"python": platform.python_version(), "opencv": cv2.__version__, "numpy": np.__version__, "machine": platform.machine(),
            "format": USES_FORMAT}


def input_hash(d, expected=None):
    """Fingerprint of a page's original, settings, profile and (v0.37.32) its accepted result: a page re-accepted or restored from
    the private zip is cleaned again."""
    h = hashlib.sha1()
    if expected is not None and Path(expected).exists():
        h.update(b"expected:" + Path(expected).read_bytes())
    for name in ("original.jpg", "settings.json", "profile.json"):
        p = d / name
        h.update(name.encode() + b":")
        if p.exists():
            h.update(p.read_bytes())
    return h.hexdigest()[:16]


class UsesRecorder:
    """Writes down which Python functions of this folder's .py files run while a page is cleaned. With one page at a time, each function
    is noted once and then left alone (sys.monitoring DISABLE: almost no slow-down); with several pages at the same time, every call is
    looked at, in the thread that made it."""
    TOOL = 4

    def __init__(self, folder, one_at_a_time):
        # v0.37.46: the folder as given and written out in full. Python names a file the way it was opened, and on Windows that can be the short
        # form (C:\\Users\\RUNNER~1\\...), which never starts with the full name: nothing was noted there.
        self.folders = tuple({os.path.join(os.path.normcase(str(f)), "") for f in (Path(folder).absolute(), Path(folder).resolve())})
        self.once = one_at_a_time
        self.local = threading.local()
        self.on = False

    def start(self):
        m = getattr(sys, "monitoring", None)
        if m is None:
            return False
        try:
            m.use_tool_id(self.TOOL, "golden_uses")
        except ValueError:
            return False
        m.register_callback(self.TOOL, m.events.PY_START, self._start)
        m.set_events(self.TOOL, m.events.PY_START)
        m.restart_events()                                   # (places switched off by an earlier recorder count again)
        self.on = True
        return True

    def stop(self):
        if self.on:
            m = sys.monitoring
            m.set_events(self.TOOL, 0)
            m.register_callback(self.TOOL, m.events.PY_START, None)
            m.free_tool_id(self.TOOL)
            self.on = False

    def _start(self, code, offset):
        seen = getattr(self.local, "seen", None)
        if seen is not None and os.path.normcase(code.co_filename).startswith(self.folders):
            f = Path(code.co_filename)                       # (the parts of the cleaning count as the one program they are, see program_text)
            seen.add(("comic_cleaner.py" if f.parent.name == "cleaning" else f.name, code.co_qualname))
        return sys.monitoring.DISABLE if self.once else None

    def begin_page(self):
        if self.on and self.once:
            sys.monitoring.restart_events()
        self.local.seen = set()

    def end_page(self):
        seen, self.local.seen = getattr(self.local, "seen", set()), None
        return seen


def page_uses(seen, indexes, defaults_used):
    """{key: fingerprint} of what a page used: its functions, the module and class bodies of the files it ran, the defaults it took."""
    uses = {}
    files = {f for f, _q in seen}
    for f in files:
        idx = indexes.get(f, {})
        uses[f + ":<module>"] = idx.get(f + ":<module>", "?")
    for f, q in seen:
        idx = indexes.get(f)
        if idx is None:
            continue
        k = code_key(idx, f, q)
        uses[k] = idx[k]
        cls = k.split(":", 1)[1].split(".")
        for i in range(1, len(cls)):                                   # a method also depends on its class body
            bk = f + ":" + ".".join(cls[:i]) + ".<body>"
            if bk in idx:
                uses[bk] = idx[bk]
    for k in defaults_used:
        for idx in indexes.values():
            if k in idx:
                uses[k] = idx[k]
    return uses


def why_changed(rec, indexes, tag, inp):
    """None when nothing the page used changed; otherwise a short reason."""
    if not rec:
        return "no record yet"
    if rec.get("runtime") != tag:
        return "another Python / OpenCV / numpy"
    if rec.get("input") != inp:
        return "its original or settings changed"
    changed = []
    for k, h in rec.get("uses", {}).items():
        f = k.split(":", 1)[0]
        if indexes.get(f, {}).get(k) != h:
            changed.append(k.split(":", 1)[1])
    if not changed:
        return None
    return "changed: " + ", ".join(changed[:3]) + (" and %d more" % (len(changed) - 3) if len(changed) > 3 else "")


def defaults_taken(cc, st):
    """The Options fields this page's settings do not give (so it takes their defaults)."""
    given = set(st.get("options", {}))
    return ["comic_cleaner.py:Options.<field>." + f.name for f in dataclasses.fields(cc.Options) if f.name not in given]


def run_one(cc, man, sid, recorder=None):
    """Clean one sample exactly as the program would (its saved options, cover flag and batch profile). -> (fingerprint, seconds, preview)"""
    d = sample_dir(man, sid)
    with open(d / "settings.json", encoding="utf-8") as f:
        st = json.load(f)
    names = {f.name for f in dataclasses.fields(cc.Options)}
    opts = cc.Options(**{k: v for k, v in st["options"].items() if k in names})
    cover = man["samples"][sid].get("cover", st.get("cover", False))
    if "cover" in names:
        opts = dataclasses.replace(opts, cover=bool(cover))
    profile = None
    if (d / "profile.json").exists():
        with open(d / "profile.json", encoding="utf-8") as f:
            profile = json.load(f)
    rgb, _meta = cc.load_rgb(d / "original.jpg")
    if recorder is not None:
        recorder.begin_page()
        with getattr(cc, "_PN_LOCK", threading.Lock()):
            if hasattr(cc, "_PN_CACHE"):
                cc._PN_CACHE.clear()                      # (a remembered answer would hide the code that made it)
    t0 = time.perf_counter()
    try:
        out, _rep = cc.clean_array(rgb, opts, profile=profile)
    finally:
        seen = recorder.end_page() if recorder is not None else None
    secs = time.perf_counter() - t0
    out = np.clip(np.asarray(out, np.float32), 0, 1)
    fp = fingerprint(out)
    # v0.36.76: only small 8-bit copies are kept for the report pictures: with 80 big pages, keeping every full-size original and result (float) until the
    # end ran an 8 GB computer out of memory
    def small(img, width=REPORT_KEEP_W):
        h, w = img.shape[:2]
        img = np.ascontiguousarray(img, np.float32)
        if w > width:
            img = cv2.resize(img, (width, max(1, round(h * width / float(w)))), interpolation=cv2.INTER_AREA)
        return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)
    if seen is not None:
        run_one.seen[sid] = (seen, defaults_taken(cc, st))
    return fp, secs, small(np.asarray(rgb, np.float32)), small(out)


run_one.seen = {}


def thumb(img01, width=360):
    h, w = img01.shape[:2]
    s = width / float(w)
    im = cv2.resize((np.clip(img01, 0, 1) * 255 + 0.5).astype(np.uint8), (width, max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    return im


def label(img, text):
    img = img.copy()
    cv2.rectangle(img, (0, 0), (img.shape[1], 22), (0, 0, 0), -1)
    cv2.putText(img, text, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def write_report(path, sid, rgb, out, exp_thumb, m, problems, width=380):
    """original | accepted | now | colour change (red = moved) | detail change (blue = lost, yellow = gained)"""
    h, w = out.shape[:2]
    th = max(1, round(h * width / float(w)))
    def fit(a):
        return cv2.resize(a, (width, th), interpolation=cv2.INTER_AREA)
    orig = label(fit(thumb(rgb, width * 2)), "original")
    new = label(fit(thumb(out, width * 2)), "now")
    if exp_thumb is not None:
        acc = label(fit(exp_thumb), "accepted")
    else:
        acc = label(np.zeros_like(new), "(no accepted picture)")
    de = cv2.resize(np.clip(m["fde"] / 12.0, 0, 1).astype(np.float32), (width, th), interpolation=cv2.INTER_NEAREST)
    heat = cv2.applyColorMap((de * 255).astype(np.uint8), cv2.COLORMAP_HOT)[..., ::-1]
    lr = np.log2(np.clip(m["ratio"], 1 / 8.0, 8.0))
    lr[~m["mask"]] = 0
    lr = cv2.resize(lr.astype(np.float32), (width, th), interpolation=cv2.INTER_NEAREST)
    detail = np.full((th, width, 3), 40, np.uint8)
    detail[lr < -0.86] = (60, 90, 255)                  # blue (lost detail), shown in RGB order below
    detail[lr > 0.85] = (255, 220, 0)                   # yellow (gained)
    detail[(lr >= -0.86) & (lr <= 0.85) & (lr != 0)] = (70, 70, 70)
    panels = [orig, acc, new, label(heat.copy(), "colour change"), label(detail, "detail: blue lost / yellow gained")]
    sheet = np.concatenate(panels, axis=1)
    cv2.imwrite(str(path), sheet[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])


def main(argv=None):
    ap = argparse.ArgumentParser(description="Golden-page check (see the top of this file).")
    ap.add_argument("--only", nargs="+", metavar="ID")
    ap.add_argument("--quick", action="store_true", help='only the quick set (manifest key "quick"); run all pages before a version goes to GitHub')
    ap.add_argument("--accept", nargs="*", metavar="ID", help="accept the current results (all pages when none named)")
    ap.add_argument("--report", metavar="DIR", help="write comparison pictures here for the pages that failed")
    ap.add_argument("--all-reports", action="store_true", help="with --report: for every page, not only the failures")
    ap.add_argument("--module-dir", metavar="PATH")
    ap.add_argument("--other-computer", action="store_true",
                    help="allow for the small differences another computer makes (use it anywhere but where the accepted results were made)")
    ap.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument("--samples", action="store_true", help="only the pages added from test samples (v0.37.31)")
    ap.add_argument("--all", action="store_true", help="clean every page, even those whose code did not change (v0.37.32)")
    a = ap.parse_args(argv)

    if not (GOLD / "manifest.json").exists() or not (GOLD / "inputs").is_dir():
        print("golden check SKIPPED: the golden/ folder (sample pages) was not found next to this file.")
        return 0
    global LEVEL
    LEVEL = "other" if a.other_computer else "same"
    cc = load_module(a.module_dir)
    man = manifest()
    ids = list(man["samples"])
    if a.quick and not man.get("quick"):
        print('no quick set in golden/manifest.json (key "quick")')
        return 2
    want = a.only if a.only else (a.accept if a.accept else (list(man["quick"]) if a.quick else ids))
    if a.samples:                                                 # v0.37.31: the pages added from test samples
        want = [s for s in want if man["samples"][s].get("from_sample")]
        if not want:
            print("no pages added from test samples yet (tick 'Also keep it as a golden test page' in Save test sample)")
            return 0
    for s in want:
        if s not in man["samples"]:
            print("unknown page id: %s (known: %s)" % (s, ", ".join(ids)))
            return 2
    ids = [s for s in ids if s in want]
    ids = [s for s in ids if (sample_dir(man, s) / "original.jpg").exists()]
    exp_dir = GOLD / "expected"
    accepting = a.accept is not None
    new = []
    if not accepting:
        missing = [s for s in ids if not (exp_dir / (s + ".npz")).exists()]
        new = [s for s in missing if man["samples"][s].get("new")]         # v0.37.31: added from a test sample, not accepted yet
        missing = [s for s in missing if s not in new]
        if missing:
            print("no accepted result yet for: %s (run: python golden_tests.py --accept)" % ", ".join(missing))
            return 2
    ver = getattr(cc, "__version__", "?")
    # v0.37.32: pages none of whose code changed are not cleaned again
    folder = Path(cc.__file__).resolve().parent
    indexes = {}
    for f in sorted(folder.glob("*.py")):
        try:
            indexes[f.name] = code_index(f, program_text(folder) if f.name == "comic_cleaner.py" else None)
        except (SyntaxError, UnicodeDecodeError, OSError):
            pass
    tag = runtime_tag()
    same = {}
    if not accepting and not a.all:
        for s in ids:
            if s in new:
                continue
            up = exp_dir / (s + ".uses.json")
            rec = None
            if up.exists():
                try:
                    with open(up, encoding="utf-8") as f:
                        rec = json.load(f)
                except (OSError, ValueError):
                    rec = None
            if why_changed(rec, indexes, tag, input_hash(sample_dir(man, s), exp_dir / (s + ".npz"))) is None:
                same[s] = rec
    run_ids = [s for s in ids if s not in same]
    print("Golden check - comic_cleaner %s, %d page(s), tiles %d px%s%s" % (
        ver, len(ids), TILE, " [ACCEPTING]" if accepting else "", " [limits for another computer]" if LEVEL == "other" else ""))
    if same:
        print("  %d page(s) use no code that changed since they last passed: not cleaned again (--all cleans them too)" % len(same))
    if run_ids:
        print("  cleaning %s first (a line as each is done), then the table" % ("every page" if len(run_ids) == len(ids) else "%d page(s)" % len(run_ids)), flush=True)
    t0 = time.perf_counter()
    results = {}
    recorder = UsesRecorder(folder, one_at_a_time=a.jobs <= 1)
    recording = recorder.start()
    run_one.seen = {}
    try:
      with ThreadPoolExecutor(max_workers=max(1, a.jobs)) as ex:
        futs = {s: ex.submit(run_one, cc, man, s, recorder if recording else None) for s in run_ids}
        for k, s in enumerate(run_ids, 1):
            try:
                results[s] = futs[s].result()
            except Exception as e:                              # a crash on a page is a failure, never a skip
                results[s] = e
            # v0.36.80: a line as each page is done, so a long run does not look stuck (the table comes at the end)
            print("  [%d/%d] %-20s %s  (%.0fs so far)" % (k, len(run_ids), s, "error" if isinstance(results[s], Exception) else "done",
                                                         time.perf_counter() - t0), flush=True)
    finally:
        recorder.stop()

    def remember(s):                                             # v0.37.32: what this page used, for next time
        if s not in run_one.seen:
            return
        seen, defaults = run_one.seen[s]
        rec = {"version": ver, "runtime": tag, "input": input_hash(sample_dir(man, s), exp_dir / (s + ".npz")), "uses": page_uses(seen, indexes, defaults)}
        with open(exp_dir / (s + ".uses.json"), "w", encoding="utf-8") as f:
            json.dump(rec, f, indent=0, sort_keys=True)

    def forget(s):
        try:
            (exp_dir / (s + ".uses.json")).unlink()
        except OSError:
            pass
    failed = []
    if accepting:
        exp_dir.mkdir(exist_ok=True)
        for s in ids:
            r = results[s]
            if isinstance(r, Exception):
                print("  %-20s ERROR %s: %s" % (s, type(r).__name__, r))
                failed.append(s)
                continue
            fp, secs, rgb, out = r
            np.savez_compressed(exp_dir / (s + ".npz"), version=np.array(ver), seconds=np.array(round(secs, 1)), **fp)
            cv2.imwrite(str(exp_dir / (s + ".jpg")), thumb(out.astype(np.float32) / 255.0)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])
            print("  %-20s accepted  %dx%d  %.0fs" % (s, int(fp["size"][0]), int(fp["size"][1]), secs))
            remember(s)
            man["samples"][s].pop("new", None)                     # (v0.37.31: a page from a test sample is no longer new)
        if not a.accept:                                          # (v0.37.31: accepting a few pages does not relabel the whole set)
            man["accepted_version"] = ver
        with open(GOLD / "manifest.json", "w", encoding="utf-8") as f:
            json.dump(man, f, indent=1)
        print("accepted with comic_cleaner %s" % ver)
        return 1 if failed else 0

    rep_dir = Path(a.report) if a.report else None
    if rep_dir:
        rep_dir.mkdir(parents=True, exist_ok=True)
    print("  %-20s %7s %7s %7s %6s %6s %7s %6s  %s" % ("page", "meanDE", "worstDE", "moved", "lost", "gained", "spotDE", "secs", "result"))
    for s in ids:
        if s in same:
            print("  %-20s %7s %7s %7s %6s %6s %7s %6s  %s" % (s, "", "", "", "", "", "", "-", "ok (same code, last passed with %s)" % same[s].get("version", "?")))
            continue
        r = results[s]
        if isinstance(r, Exception):
            print("  %-20s ERROR %s: %s" % (s, type(r).__name__, r))
            failed.append(s)
            forget(s)
            continue
        fp, secs, rgb, out = r
        if s in new:                                             # v0.37.31: nothing accepted to compare with yet
            print("  %-20s %7s %7s %7s %6s %6s %7s %5.0f  %s" % (s, "-", "-", "-", "-", "-", "-", secs, "NEW (not accepted yet)"))
            if rep_dir:                                          # its original and how it comes out now, side by side
                a_, b_ = label(thumb(rgb.astype(np.float32) / 255.0), "original"), label(thumb(out.astype(np.float32) / 255.0), "now (new page)")
                hh = max(a_.shape[0], b_.shape[0])
                pad = lambda im: np.pad(im, ((0, hh - im.shape[0]), (0, 0), (0, 0)))
                cv2.imwrite(str(rep_dir / (s + "_new.jpg")), np.hstack([pad(a_), pad(b_)])[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
            continue
        with np.load(exp_dir / (s + ".npz")) as z:
            exp = {k: z[k] for k in ("size", "lab", "energy", "fine")}
        m, problems = compare(exp, fp, man["samples"][s].get("max_size"))
        print("  %-20s %7.2f %7.1f %6.1f%% %5.1f%% %5.1f%% %7.1f %5.0f  %s" % (
            s, m["mean_de"], m["worst_de"], m["moved"] * 100, m["lost"] * 100, m["gained"] * 100, m["fine_worst"], secs,
            "ok" if not problems else "FAIL"))
        if problems:
            failed.append(s)
            forget(s)
            for p in problems:
                print("        - " + p)
            print("        why this page is here: " + man["samples"][s].get("why", ""))
        else:
            remember(s)
        if rep_dir and (problems or a.all_reports):
            tp = exp_dir / (s + ".jpg")
            et = cv2.imread(str(tp))[..., ::-1] if tp.exists() else None
            write_report(rep_dir / (s + "_compare.jpg"), s, rgb.astype(np.float32) / 255.0, out.astype(np.float32) / 255.0, et, m, problems)
    print("%d of %d page(s) changed too much, %.0fs%s" % (len(failed), len(ids) - len(new), time.perf_counter() - t0,
                                                         " (%d not cleaned: same code)" % len(same) if same else ""))
    if not recording and run_ids:
        print("(this Python cannot note which code a page uses - 3.12 or newer can - so every page is cleaned each time)")
    if new:
        print("NEW pages from test samples, not checked until accepted (look at them, then: python golden_tests.py --accept %s)" % " ".join(new))
    if a.quick:
        print("QUICK SET only (%d of %d pages): run all pages (without --quick) before a version goes to GitHub." % (len(ids), len(man["samples"])))
    if failed:
        print("If the change is deliberate and the pictures look better, accept it:  python golden_tests.py --accept %s" % " ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

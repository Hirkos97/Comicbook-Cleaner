"""Test samples, page records and regress pages: everything that writes down how a page was cleaned."""
from __future__ import annotations

import hashlib
import json
import os
import queue
import re
import sys
import threading
import time
import zipfile
from dataclasses import asdict, fields
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from cleaning.basics import Options, __version__, program_folder, to_u8
from cleaning.files import _json_safe, load_rgb, write_json_atomic
from cleaning.clean_page import render_trace_sheet, trace_summary

# ==== the code ====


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


def golden_dir() -> Path:
    """v0.37.31: the golden test pages next to this program (golden/manifest.json + golden/inputs/<id>/), where the owner unzipped them."""
    return program_folder() / "golden"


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


AUTO_SAMPLE_DIR = "_test_samples"          # beside the cleaned pages (the output location), the same folder the Test sample button uses
AUTO_SAMPLE_TIMEOUT = 180.0                # seconds one bundle may take before the batch goes on without it (a stalled disk or share)
AUTO_SAMPLE_MIN_FREE = 24 * 1024 * 1024    # free space always left on the disk (bytes) ...
AUTO_SAMPLE_KEY_SKIP = ("page_state",)     # ... and what is NOT part of a page's fingerprint: it changes without the page changing


# --------------------------------------------------------------------------- #
# v0.36.42: automatic test sample for a page that is flagged for review
# --------------------------------------------------------------------------- #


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
    root = Path(dest_root) if dest_root else program_folder() / "regress_pages"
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

"""A run over many pages: one page at a time or several, the counts at the end, comparing two runs."""
from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict
from pathlib import Path

import cv2

from cleaning.basics import natural_key, to_u8
from cleaning.files import IMAGE_EXTS, copy_page, friendly_error, load_rgb, make_compare, same_file_type, save_image
from cleaning.clean_page import clean_array, trace_close
from cleaning.canvas import apply_canvas, canvas_choice, canvas_meta
from cleaning.samples import RECORD_SUFFIX, auto_save_sample, plain_changes, record_data, sample_roots, write_record
from cleaning.cbz import plan_inputs

# ==== the code ====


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

"""The command line: python comic_cleaner.py ... (see --help)."""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing
import os
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

from cleaning.basics import Options, __version__, hexcol, natural_key
from cleaning.files import friendly_error, max_mpx, memory_workers, old_copies, output_whole, page_gb, ram_gb, remove_old_copies
from cleaning.settings import load_config, save_config
from cleaning.pagekind import CANVAS_ERAS, PAGE_KINDS, normalise_page_kind
from cleaning.clean_page import PRESETS
from cleaning.book import apply_book_check, build_profile, pick_samples
from cleaning.canvas import CANVAS_CHOICES, batch_era, canvas_choice
from cleaning.samples import make_regress_page, update_record_flag
from cleaning.cbz import COMICINFO, cbz_source_of, cbz_target, plan_inputs
from cleaning.batch import _init_worker, _out_path, _work, account_lines, account_pages, compare_lines, compare_runs, fmt_line, write_compare_csv

# ==== the code ====


EXAMPLES = """Examples
  python comic_cleaner.py "D:\\Comics\\Issue 01"             # -> D:\\Comics\\Cleaned\\Issue 01\\
  python comic_cleaner.py p01.jpg p05.jpg p09.jpg        # several chosen files, one at a time
  python comic_cleaner.py "Issue 01" -o out --compare    # also write before/after sheets
  python comic_cleaner.py "Issue 01" --analyze           # report only, write nothing
  python comic_cleaner.py "Issue 01" --preset light --format png --cbz
  python comic_cleaner.py "Series" -r --no-deblur        # recurse into sub-folders
"""


CSV_FIELDS = ["version", "file", "width", "height", "angle", "skew_conf", "fidelity_edge", "fidelity_tone", "paper_before", "paper_after",
              "lighting", "stain", "noise_sigma", "denoise_h", "blur_sigma", "deblur_sigma", "palette", "black_point", "black_from",
              "deep_black", "enriched", "saved_as", "seconds", "review", "notes", "error"]


def build_parser():
    p = argparse.ArgumentParser(
        prog="comic_cleaner",
        description="Clean up scanned / aged comic page images (deskew, de-yellow, denoise, deblur).",
        epilog=EXAMPLES,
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

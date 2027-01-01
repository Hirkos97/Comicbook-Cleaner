"""Cleaning one page from start to finish (clean_array), step by step, with the record of what each step did."""
from __future__ import annotations

import math
import time
from dataclasses import replace

import cv2
import numpy as np

from cleaning.basics import Options, _cmax, _hex_to_rgb01, hexcol, to_u8
from cleaning.paper import (
    LUMA, analyze_paper, bare_paper, correct_paper, correct_paper_field, dark_ground_page, fit_paper_field, full_bleed_page, hold_photo,
    keep_faded_behind_text, page_already_clean, paper_field_grid, paper_network, paper_reaches_edges, photo_mask, printed_border,
    printed_ground_page, printed_light, text_ground_mask, tone, whiten_bare_paper
)
from cleaning.pagekind import (
    PAGE_KINDS, PAPER_MODERN_MIN, designed_ground_page, digital_original, modern_release_page, normalise_page_kind, page_kinds_of
)
from cleaning.colour import (
    ENRICH_TAN,
    RESTORE_HEADROOM, SPREAD_ASPECT, _relaxed, apply_paper_tone, balance_faces, book_tone_for_page, enrich_colour, match_palette,
    match_spread_halves, noise_relax, restore_colour, tame_colour_highlights, vivid_clean_scale
)
from cleaning.straighten import (
    ART_FLAG_DE, art_change, centre_blank_margins, estimate_skew, extend_page, rotate_image, rotated_page_cuts, shift_page, trim_blank_edges
)
from cleaning.specks import darken_writing, mix_back, remove_smudges
from cleaning.blend import INK_DENSITY_GAIN, _aged_page, _tan_page, blend_colour, even_black_level, even_pale_areas, even_tint_block, restore_ink_density
from cleaning.stains import (
    BLACK_PAGE, INK_MIN_AREA, _paper_only, black_ink_page, clean_edge_paper, clean_edge_residue, correct_ink_residual, edge_started_only
)
from cleaning.lettering import enhance_lettering, thin_strokes
from cleaning.blacks import (
    BLACK_ANCHOR_CHROMA_MAX, apply_black_anchor, black_ink_core, deepen_black, fill_black_grain, neutral_print_page, neutralise_darks, paper_tint_kept
)
from cleaning.sharpen import brightness_steps, even_light_flats, deblur, denoise, estimate_blur_sigma, estimate_noise, forced
from cleaning.damage import fix_corner_crease, fix_stain_spots, repair_crease, repair_stain, soften_cool_fringe
from cleaning.guard import FIDELITY_EMPTY_LINES, fidelity, fidelity_ok, page_line_share
from cleaning.edges import edge_run_mask, edge_smear_sides, edge_smear_stats, trim_bed_edges, trim_scan_edges
from cleaning.typing import drop_footer_banner, find_footer_banner, untype_page
from cleaning.covers import (
    COVER_LIGHT_SLACK, W_ok, cover_binding_cut, cover_edge_text, cover_pale_band_cut, cover_strip_cut, even_cover_ground, fill_cover_chips,
    fill_cover_slivers, fill_frame, keep_cover_light, keep_grey_ground, level_cover_ground, rebuild_sides, trim_cover_edges
)

# ==== the code ====


PRESETS = {
    "light": dict(denoise=0.6, deblur=0.6, color_strength=0.8, light_strength=0.6),
    "normal": dict(),
    "strong": dict(denoise=1.5, deblur=1.5, max_angle=4.0, max_gain=3.6, light_strength=1.3),
}
PROFILE_BLACK_TOL = 0.06    # a page whose own black is this close (every channel) to the batch's takes the batch's, so pages match
# A page is flagged only when it is genuinely in question whether cleaning improved it. An old comic's paper is normally stained
# 10-20% and uneven by about that much, and cleaning handles it, so those alone are no reason to ask for a look (earlier versions
# flagged nearly every page for them). What is left: the safety check rejecting the clean, or truly extreme staining.
REVIEW_STAIN = 0.35         # flag pages whose paper stain was at least this deep (very heavy: the repair is a big change)
REVIEW_STAIN_PRINTED = 0.45  # v0.36.48: ... and from this depth the flag says it may be a printed ground, not a stain (real pages: up to about 0.4; Deadpool 124 0.52)
REVIEW_INK_GAIN = 1.35      # ...by at least this much
REVIEW_INK_AREA = 0.25      # ...or where stain was removed from printed colour over this much of the page...
REVIEW_PAPER_DEPTH = 0.30   # ...or whose paper is still this uneven after cleaning (the cleaning did not level it)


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


COVER_PAPER_EDGE_MIN = 0.10   # a cover's 'paper' must cover at least this share of the page's outer ring (6% wide) to be believed to be paper (v0.36.35)
FORCE_MIN_BLUR = 0.6           # a forced Sharpen / deblur sharpens at least this much (sigma, px)
FORCE_MIN_ANGLE = 0.05         # a forced Straighten turns the page from this tilt on (degrees)
ENRICH_COVER_FLOOR = 12.0       # on a page with no paper to measure, colour weaker than this (Lab chroma) is not lifted: an aged grey's faint yellow is a stain (v0.36.35)
ENRICH_YELLOW_KEEP = 0.75        # share of the deepening a light yellow does NOT get (v0.36.34)


MODERN_VIBRANCE_SCALE = 0.25  # v0.36.50: on a modern release page the colour-enrichment level is this share of what it is on an old scan (and the Golden Age ink palette is not applied)
BARE_YELLOW = 9.0                                # ... whitened when the finished page shows it yellower than this (Lab chroma)
RESTORE_HEADROOM_COVER = 2.0 # ... but a COVER keeps the old +2: the approved Parade cover (and the other golden covers) must come out as they were
BLACK_ALREADY_DEEP = 0.04         # a page whose own darkest 0.1% is already this dark (luma) has no lifted black to put right: it does not borrow the batch's black (v0.36.34)
BLACK_COLOURED_SKIP = "the dark outlines on this page are coloured print, not black ink: no black point taken"


NEUTRAL_PRINT_ENRICH = 0.15    # v0.36.76: a page printed on clean, neutral white paper (neutral_print_page) keeps this share of the colour enrichment ...
NEUTRAL_PRINT_BLACK = 0.50     # ... and of the black point taken from its lettering


COVER_AGED_PAPER_CHROMA = 26.0    # a cover whose paper colour was left alone (nothing to measure at its margin): its tan scan-margin strip still counts as paper (not as tinted art)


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
                if _pg_ is None and opts.cover:
                    _pg_ = printed_light(out)              # v0.37.80: a yellow sky or title band that was taken for the paper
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
            elif "light" in _pg_:
                notes.append("what looked like paper on this cover is printed colour (it is %.0f chroma; %.0f%% of the cover is as light and only %.0f): paper colour left alone" % (_pg_["light"], 100 * _pg_["share"], _pg_["white"]))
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

    tan = not opts.cover and _tan_page(rep, profile if opts.consistency else None)            # v0.37.75: pale tan paper: light inks keep their lightness in the colour steps, flat colour is evened alike
    # --- denoise
    if opts.denoise > 0:
        _p("Noise reduction")
    before_smoothing = out
    out, h = denoise(out, rep.get("noise_sigma", noise), lum_gain if not done else 1.0, opts, tan=tan)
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
        if tan and cfrac > 0 and h is not None:              # (the colour it adds is measured against the paper nearby and can leave a bluish spot on a forehead)
            out = even_light_flats(out, brightness_steps(out), before_smoothing)[0]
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
            out, pf = match_palette(out, opts.palette, ref=ref_p, art_band=not opts.cover, tan=tan)   # (v0.37.3: inside pages only - Shadow 2's cover moved)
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
        gf = wf = 0.0
        if tan and not _dg_ground and not neutral_print_page(rep):
            try:                                           # v0.37.80: specks of paper in solid black ink, and brown gone grey (see fill_black_grain)
                out, gf, wf = fill_black_grain(out, _rot(rgb), opts.deep_black)
            except Exception:
                gf = wf = 0.0
        rep["black_grain"] = round(gf, 4)
        if gf > 0.001:
            notes.append("specks of paper in solid black ink filled (%.1f%% of the page)" % (100 * gf))
        if wf > 0.001:
            notes.append("dark brown print given its brown back (%.1f%% of the page)" % (100 * wf))
        if bf > 0.001:
            notes.append("black ink made a deep neutral black (%.1f%% of the page)" % (100 * bf))
        if nf > 0.001:
            notes.append("blue cast taken out of black ink (%.1f%% of the page)" % (100 * nf))
        _p("Deep black ink", ("black ink made deep and neutral on %.1f%% of the page" % (100 * bf) if bf > 0.001 else "no black ink to deepen")
           + ("; cast taken out of black ink on %.1f%%" % (100 * nf) if nf > 0.001 else "")
           + ("; paper specks in black filled on %.1f%%" % (100 * gf) if gf > 0.001 else "")
           + ("; brown given back on %.1f%%" % (100 * wf) if wf > 0.001 else ""))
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
    if tan and vib > 1.0 and not forced(opts, "enrich"):
        vib = 1.0 + (vib - 1.0) * ENRICH_TAN
    rep["vivid_scale"] = round(vib_scale, 3)
    if clean_page and ref_out is not None:
        ref_out["plain"] = out
    if opts.vibrance > 0 and (not clean_page or forced(opts, "enrich")):
        _p("Colour enrichment")
        if ref_out is not None:
            ref_out["plain"] = out                       # the page before enrichment (to compare levels without piling them up)
        _ykeep = 0.0 if rep.get("paper_before") else ENRICH_YELLOW_KEEP       # a full-bleed cover (no paper found): its yellow ground must not go muddy
        _wfloor = 6.0 if rep.get("paper_before") else ENRICH_COVER_FLOOR       # ... and the faint cast of its greys is not printed colour (v0.36.35)
        out, ef = enrich_colour(out, vib, _ykeep, _wfloor, flesh_areas=not opts.cover, tan=tan)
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
                kc, _ = enrich_colour(kc, vib, _ykeep, _wfloor, flesh_areas=not opts.cover, tan=tan)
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

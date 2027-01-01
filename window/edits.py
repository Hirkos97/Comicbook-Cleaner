"""What was done to a page and what a fix does to it: the list of changes, hand edits, recipes, similar pages. No windows in here."""
from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, fields as dc_fields, replace

import cv2
import numpy as np
from PIL import Image, ImageOps

import comic_cleaner as cc
import restoration_session as rs
from window.basics import BLEND_KINDS, PAINT_KINDS, PAINT_UNGUARDED, RECOVER_DEFAULT, SMALLEST_BOX, STRENGTH_UI

# ==== the code ====


STRENGTH_FIELDS = ("denoise", "deblur", "color_strength", "light_strength", "max_angle", "max_gain")

CANVAS_LABELS = {"off": "Off (each page keeps its own size)", "auto": "Auto (tell the age from the pages)", "golden": "Golden Age  2325 x 3150",
                 "silver": "Silver Age  2063 x 3150", "bronze": "Bronze Age  1988 x 3075", "modern": "Modern  1988 x 3056"}
CANVAS_VALUES = {v: k for k, v in CANVAS_LABELS.items()}


def canvas_row(ci):
    """The Changes-list row for the 300 DPI canvas a saved page was put on (or why it was not)."""
    if ci.get("skipped"):
        return ("warn", "300 DPI canvas", "not applied: %s" % ci["skipped"])
    src = {"chosen": "the age you chose", "batch": "the age the folder's pages agree on", "page": "the age this page looks like"}.get(ci.get("source"), "")
    return (True, "300 DPI canvas", "saved on the %s canvas, %d x %d px at 300 x 300 DPI (%s%s): art centred in proportion%s on %s paper, scale x%.2f%s" % (
        ci["era"].capitalize(), ci["canvas"][0], ci["canvas"][1], src, ", an uncertain call: pick an age in Settings to override" if ci.get("uncertain") else "",
        "" if ci.get("cover") else " inside safe margins", ci.get("ground", ""), ci.get("scale", 1.0), "; enlargement limited to x3" if ci.get("scale_clamped") else ""))


# Changes the cleaner can recommend for a page, each with the option value that switches it off.
REC_STEPS = rs.AUTO_STEPS        # (key, label, Options that switch it off): the table lives in restoration_session.py (v0.36.46)
# Extra changes that are never recommended automatically but can be switched on for a page.
STEP_HELP = {
    "deskew": "Rotates the page so panels and lettering are level. Nothing is cut off: the corners are padded with paper, then any empty paper left along a side is trimmed off again and the art is centred in its margins, so the page keeps close to its original size (a border stays only where the tilt needs one). Covers are handled separately.",
    "fix_frame": "Removes the black scan edge and fills slide-mount wedges with the paper colour. On the finished page, a torn, shaded or hinge / staple strip along a side of the margin (and the smear a straightened page leaves there) is rebuilt as plain paper, in one straight cut; nothing deeper than that strip is changed.",
    "crop_cover": "The first page is always the cover. Covers are printed to the edge, so on each side what comes before the art (a pale paper strip, a thin or worn line, dark scan edging) is cropped off, up to a safe limit, and nothing is added back. An edge next to artwork, a masthead or a printed border is left alone; the Changes list and status line say which edge was trimmed or held back and why.",
    "color": "Removes the yellow-brown tint and stains from the blank paper only.",
    "edge_paper": "Removes brown / yellow / pink stain from the blank paper along the page edges and margins, up to 1.4 in in. Art and linework stop it.",
    "ink_fix": "Removes brown stain that starts within 1.4 in of a page edge and bleeds in, including over printed colour. A stain floating further in is left for 'Fix stain on art'.",
    "consistency": "Gives this page the same paper colour and black point as the other pages in the batch.",
    "levels": "Evens out shadows, brightness and contrast.",
    "denoise": "Smooths scan grain and speckle while keeping lines and lettering.",
    "deblur": "Sharpens a soft scan; backs off where it would make the lettering heavier.",
    "lettering": "Inside lettering only: sharpens blurred letters, thins bled ones, darkens faint ones. Words unchanged.",
    "restore_colour": "Adds back printed colour (skin, clothing) that removing the paper tint faded, back toward what the original showed (a little more is allowed, never clipped).",
    "palette": "Colour only: printed colour that is close to one of the Golden Age comic inks (the 48-colour yellow / red / blue chart, paper white) is moved toward it, judged from the original scan with its own paper made white. Halftone stays halftone; paper, black ink and linework are not touched (black is handled by 'Deep black ink'); colours far from any ink are left alone.",
    "black_anchor": "Lettering and the black outlines of word balloons are always black ink, so their darkest part is the page's own black. If it reads dark grey (the scan lifted the blacks), the page's black point is moved to it, which deepens every printed colour by the amount the scan lifted it - the same way on every page. It is measured before the lettering step darkens faint letters. Paper white stays white; shapes, lettering and hues are not moved. Small, soft lettering is not used; the thicker balloon outlines still are.",
    "deep_black": "Large areas of black ink (a musical note, a shadow, black hair) lose their blue / brown tint and are made a deep, neutral black, as when the book was new. Thin lines and lettering keep their weight (only the tint goes). Dark colours that really are coloured, and everything lighter, are not changed.",
    "enrich": "Colour only: gives printed colour more strength in its own hue, as when the book was new. Coloured areas may deepen slightly (fresh ink is deeper than faded ink). Paper, black ink and lettering are not changed.",
    "paper_tone": "Vintage pages (their paper was yellowed or toned and was corrected) end with the paper and balloon white as fresh newsprint, cream #F2EBD9, not pure white. Only paper-like pixels change: printed colour, black ink and lettering are not touched. Pages whose paper was already white (modern coated stock) and digital pages are never toned. Switch off for white paper.",
    "remove_smudges": "Older inside pages: the grey dotted streaks and smudges that lie OUTSIDE the art (beside the panel frames and in the margins) and the grey / pink smears inside white word balloons are painted as the paper / balloon white around them. Black ink, lettering and printed colour are never touched, and grey that is part of the drawing (a cloud, a shadow, hatching) is kept because it lies inside the art or has no lettering around it. The loosened art rule: this is a repair, not a copy of the scan.",
    "blend_colour": "Older inside pages: old comics print flat colour inside black outlines, so a patch that is lighter, darker or off-hue inside ONE outlined area (a face paler on one side) is ageing, not drawing. Each smooth area of colour is evened out (blotches and gradients go; halftone dots, linework and the edges between areas stay). Nothing moves by more than 16 Lab units, black ink, paper and white balloons are not touched, and a page where the art changed a lot is flagged ('Check this page').",
    "centre_art": "Older inside pages: the art is put in the middle of the page (equal empty paper left / right and top / bottom) by trimming the wider empty margin down to the narrower one. Nothing is added or shifted, so the page is never larger than before (and never larger than 0.36.39 gave it); only empty paper is cut, never more than 12% of a side; not done to covers or modern white pages.",
    "thin_text": "Thins heavy, blobby small lettering. Off unless you switch it on.",
    "crease_fix": "Off unless you switch it on. A fold that cuts a page corner off: a straight line at 20-70 degrees between two page edges, through blank margin paper (a shadow and highlight pair, a narrow ridge or the edge of a folded flap). Blended from the paper on either side with its grain; never across a printed frame, lettering or art, and nothing is done where the line is not found.",
    "stain_spot": "Off unless you switch it on. A small, compact grey-brown blotch lying wholly inside a flesh area (darker and greyer than the flesh around it, no ink in it, flesh on every side) is blended into the flesh with its halftone. Skin shading, lips, blush, hair and linework are not touched, and anything doubtful is skipped: use the Repair brush for those.",
    "cool_fringe": "Off unless you switch it on. The blue cast the paper step leaves on the soft edge of black lines, on the greys of halftone and on paper is eased back (at most 60% of it). Real blue, green, purple and plum inks, warm and flesh colours and flat printed tints are not touched. Inside pages only.",
}
CHANGED_DOT = "#ffb454"
ROW_ON, ROW_OFF = "#14301c", "#1c1c1c"
OPTIONAL_STEPS = rs.OPTIONAL_STEPS


def edge_bits(r):
    """Plain-language pieces describing what was done at the page edge (trim, paper margin added back, wedge fill)."""
    tr = r.get("trim") or [0, 0, 0, 0]
    bits = []
    if any(tr):
        bits.append("black scan edge trimmed (" + ", ".join(
            "%s %d px" % (n, v) for n, v in zip(("left", "top", "right", "bottom"), tr) if v) + ")"
            + (", paper margin added back" if r.get("extended") else ""))
    if r.get("frame_fill"):
        bits.append("%.1f%% of the page filled with paper" % (100 * r["frame_fill"]))
    sr = r.get("side_rebuild")
    if sr:
        bits.append("damaged edge rebuilt as paper (" + ", ".join("%s %d px" % (k, v) for k, v in sr.items()) + ")")
    sl = r.get("side_lines")
    if sl:
        bits.append("slanted line left at the page edge by the straightening removed (" + ", ".join("%s, rows %d-%d" % (k, v["rows"][0], v["rows"][1]) for k, v in sl.items()) + ")")
    return bits


def applied_steps(r):
    """{step key: short detail} for the changes the cleaner actually made to a page."""
    notes = r.get("notes") or ""
    if "fidelity guard: page left UNCHANGED" in notes:
        return {}
    d = {}
    if r.get("angle"):
        d["deskew"] = "rotate %+.2f deg" % r["angle"]
    bits = edge_bits(r)
    if bits:
        d["fix_frame"] = "; ".join(bits)
    if any(r.get("cover_crop") or ()):
        d["crop_cover"] = cc.cover_edge_text(r.get("cover_edges")) or "cropped " + ", ".join(
            "%s %d px" % (n, v) for n, v in zip(("left", "top", "right", "bottom"), r["cover_crop"]) if v)
    pb, pa = r.get("paper_before"), r.get("paper_after")
    if (pb and pa and pb != pa) or "stain/toning" in notes:
        d["color"] = "%s -> %s" % (pb, pa) if pb and pa and pb != pa else "stain levelled"
    if r.get("edge_paper"):
        d["edge_paper"] = "%.1f%% of the page" % (100 * r["edge_paper"])
    if "stain on printed colour" in notes:
        d["ink_fix"] = "stain at the page edge removed (%d%% of the page)" % max(1, round(100 * (r.get("ink_area") or 0)))
    if "matched to batch" in notes:
        d["consistency"] = "paper colour and black point matched"
    if r.get("lighting"):
        d["levels"] = r["lighting"]
    if r.get("denoise_h"):
        d["denoise"] = "strength %.1f" % r["denoise_h"]
    if r.get("deblur_sigma"):
        d["deblur"] = "blur ~%.1f px" % (r.get("blur_sigma") or 0)
    if r.get("lettering"):
        d["lettering"] = r["lettering"]
    if r.get("colour_restored"):
        d["restore_colour"] = "%.1f%% of the page" % (100 * r["colour_restored"])
    if (r.get("palette") or 0) > 0.001:
        d["palette"] = "moved toward the comic inks on %.0f%% of the page" % (100 * r["palette"])
    _ba = r.get("black_anchor")
    if _ba and _ba.get("bp") and max(_ba["bp"]) >= 0.02:
        d["black_anchor"] = "black point %s (from %s)" % ("/".join(str(int(round(v * 255))) for v in _ba["bp"]), " and ".join(_ba.get("from") or ["lettering"]))
    if (r.get("deep_black") or 0) > 0.001:
        d["deep_black"] = "deepened on %.1f%% of the page" % (100 * r["deep_black"])
    if (r.get("enriched") or 0) > 0.001:
        d["enrich"] = "lifted on %.0f%% of the page" % (100 * r["enriched"])
    if (r.get("paper_tone") or 0) > 0.001:
        d["paper_tone"] = "paper toned to cream newsprint #F2EBD9 (%.0f%% of the page)" % (100 * r["paper_tone"])
    _sm = r.get("smudges") or {}
    if (_sm.get("margin") or 0) > 0.0 or (_sm.get("balloon") or 0) > 0.0:
        d["remove_smudges"] = "%.1f%% of the page painted as paper / balloon white" % (100 * ((_sm.get("margin") or 0) + (_sm.get("balloon") or 0)))
    _bl = r.get("blend") or {}
    if (_bl.get("share") or 0) > 0.002:
        d["blend_colour"] = "colour evened in %d area(s) (%.1f%% of the page)" % (_bl.get("areas", 0), 100 * _bl["share"])
    _ft = r.get("face_tone")
    if _ft and _ft.get("pulled"):                       # (face tone is part of 'Blend colour': the same switch turns it off)
        _t = "%d face(s) brought back toward the page's flesh tone" % len(_ft["pulled"])
        d["blend_colour"] = (d["blend_colour"] + "; " + _t) if d.get("blend_colour") else _t
    if r.get("centre_shift"):
        _c = r["centre_shift"]
        d["centre_art"] = "empty paper trimmed: %d px left / right, %d px top / bottom (nothing added)" % (_c["cut"][0] + _c["cut"][2], _c["cut"][1] + _c["cut"][3])
    return d


# --------------------------------------------------------------------------- #
# Plain-language list of what was changed on a page
# --------------------------------------------------------------------------- #
def review_help(reason):
    """(suggested fix text, step keys to highlight) for a 'Check this page' reason from the cleaner."""
    reason = reason or ""
    tips, keys = [], set()
    if "paper is still uneven" in reason:
        tips.append("Stain or shading is still on the paper: raise the cleaning strength (slide), or drag a box round it "
                    "with Fix stain on art (X). If it is pale artwork, not stain, just save it.")
        keys |= {"color", "edge_paper", "levels"}
    if "heavy staining was removed" in reason:
        tips.append("Compare the colour near the stained edge with the ORIGINAL. If art looks lighter or changed, use "
                    "Keep as is (K); if stain remains, use Fix stain on art (X).")
        keys |= {"color", "edge_paper"}
    if "stain was removed from printed colour" in reason:
        tips.append("Check the printed colour near the edges. If it looks wrong, use Keep as is (K) there, or click the "
                    "highlighted step to switch it off.")
        keys |= {"ink_fix"}
    if "art was changed a lot" in reason:
        tips.append("The stronger colour blending / smudge removal changed a lot of the picture. Compare with the ORIGINAL (V); "
                    "use Revert (R) on any area that went too far, or switch off 'Blend colour inside outlined areas' / 'Paint out grey smudges' for this page.")
        keys |= {"blend_colour", "remove_smudges"}
    if "safety check" in reason:
        tips.append("The page was left unchanged. Try the Gentle strength, or keep the original (Esc).")
    if not tips and reason:
        tips.append("Look at the CLEANED view next to the ORIGINAL and fix or keep as needed.")
    return " ".join(tips), keys


def describe_changes(r, opts=None):
    """Plain-language list of (applied?, step, detail) for one cleaning report."""
    if r.get("convert_only"):
        return [(False, "Convert only", "nothing is cleaned or changed; the page is only saved as the chosen file type")]
    notes = [n.strip() for n in (r.get("notes") or "").split(";") if n.strip()]
    rows = []
    if r.get("review"):
        rows.append(("warn", "Check this page", r["review"]))
        rows.append(("warn", "Suggested fix", review_help(r["review"])[0]))
    if r.get("typing_letters") or r.get("typing_logo"):
        rows.append((True, "Typing over the scan removed", "; ".join((["%d letter(s) filled in from the page round them (what was printed under them is a guess)" % r["typing_letters"]]
                                                                      if r.get("typing_letters") else []) +
                                                                     (["the Internet Archive's see-through building taken off (what is under it is the scan's own)"] if r.get("typing_logo") else []))))
    if r.get("geometry"):
        rows.append((True, "Trimmed / rotated by hand", "%d change(s): %s (the page is only cut or turned; nothing is redrawn)" % (r["geometry"], r.get("geometry_text", ""))))
    if r.get("black_clicks"):
        rows.append((True, "True black set", "%d click(s): the darks moved so the clicked spot is pure black (paper, highlights and light colours unchanged)" % r["black_clicks"]))
    if r.get("colour_boxes"):
        rows.append((True, "Colour strengthened", "%d marked area(s): colour lost in cleaning put back, then made clearly stronger (colour only; paper, white, black ink and linework unchanged; never clipped)" % r["colour_boxes"]))
    if r.get("tape_smudges"):
        rows.append((True, "Tape smudge removed", "%d marked area(s): the smudge rebuilt from the clean artwork / paper next to it (ink lines kept)" % r["tape_smudges"]))
    if r.get("tint_boxes"):
        rows.append((True, "Tint taken out", "%d marked area(s): the picked colour taken out (or put back); other colours and black ink unchanged" % r["tint_boxes"]))
    if r.get("dots_filled"):
        rows.append((True, "White dots filled", "%d stray white dot(s) filled with the colour printed around them" % r["dots_filled"]))
    if r.get("kept_colours"):
        rows.append((True, "Colour kept", "%d marked area(s): dark colour that Deep black ink had turned black shows its own colour again" % r["kept_colours"]))
    if r.get("recovered_boxes"):
        rows.append((True, "Faded colour recovered", "%d marked area(s): washed-out colour raised toward the same colour elsewhere on the page (colour only; lightness, paper and linework unchanged)" % r["recovered_boxes"]))
    if r.get("specks_removed"):
        rows.append((True, "Specks removed", "%d dust speck(s) filled in from the flat colour around them" % r["specks_removed"]))
    if r.get("pencil_strokes"):
        rows.append((True, "Painted with the pencil", "%d stroke(s) painted by hand with a colour (or the texture) taken from the page" % r["pencil_strokes"]))
    if r.get("eraser_strokes"):
        rows.append((True, "Erased to paper", "%d stroke(s): smudges and marks under the eraser turned to the paper colour around them" % r["eraser_strokes"]))
    if r.get("repairs"):
        rows.append((True, "Tear / crease repaired", "%d stroke(s) filled in from the surrounding colours and lines (nothing new drawn)" % r["repairs"]))
    if r.get("redraws"):
        rows.append((True, "Lettering redrawn from typed text", "%d line(s) redrawn from the page's own letters: %s" % (r["redraws"], r.get("redraw_text", ""))))
    if r.get("bold_boxes"):
        rows.append((True, "Lettering made bolder", "%d marked area(s): the letters darker and a little thicker (outlines, frames and art unchanged)" % r["bold_boxes"]))
    if r.get("text_boxes"):
        rows.append((True, "Text box cleaned", "%d caption(s): smudges and ghost text behind the lettering lifted%s; the wording is unchanged"
                     % (r["text_boxes"], ("; letters " + r["text_fixed"]) if r.get("text_fixed") else "")))
    if r.get("keeps"):
        rows.append((True, "Reverted to the original", "%d marked area(s) show the original scan again (art the cleaning had changed)" % r["keeps"]))
    if r.get("reverts"):
        rows.append((True, "Hand fix undone", "%d marked area(s) went back to the automatic cleaning" % r["reverts"]))
    if r.get("fixes"):
        rows.append((True, "Fixed by hand", "%d marked spot(s) matched to a clean sample of the same ink" % r["fixes"]))
    if "fidelity guard" in (r.get("notes") or ""):
        rows.append((False, "Safety check", "the cleaned result changed the page too much, so the ORIGINAL is shown "
                                              "unchanged. Nothing was altered."))
        return rows
    ang = r.get("angle")
    rows.append((bool(ang), "Straighten", "rotated %+.2f deg (nothing is stretched; empty corners get the page's edge colour)" % ang
                 if ang else "not needed" + (" (no clear skew found)" if any("skew evidence weak" in n for n in notes) else "")))
    bits = edge_bits(r)
    rows.append((bool(bits), "Page edge", "; ".join(bits) or "no black scan edge found"))
    ce = cc.cover_edge_text(r.get("cover_edges"))
    if ce:                                                  # the cover (page 1): each edge trimmed or held back, with the guardrail
        rows.append((any((e or {}).get("cut") for e in (r.get("cover_edges") or {}).values()), "Cover edges", ce))
    pb, pa = r.get("paper_before"), r.get("paper_after")
    rows.append((bool(pb and pa and pb != pa), "Paper colour",
                 "%s  ->  %s" % (pb, pa) if pb and pa and pb != pa else "not needed"))
    stain = next((n for n in notes if n.startswith("stain/toning")), None)
    if stain:
        rows.append((True, "Stain / toning", stain.replace("stain/toning levelled", "levelled across the page")))
    ink = next((n for n in notes if n.startswith("stain on printed colour")), None)
    if ink:
        rows.append((True, "Stain on colour", ink.replace("stain on printed colour levelled",
                                                          "brown tint removed from printed colour, matched to the same ink elsewhere")))
    batch = next((n for n in notes if "batch" in n or "differs from" in n), None)
    if batch:
        rows.append((True, "Match to batch", "paper colour and black point matched to the other pages"
                     if "matched to batch" in batch else "this page's paper differs from the rest, corrected on its own"))
    light = [x.strip() for x in (r.get("lighting") or "").split(",") if x.strip()]
    rows.append((bool(light), "Lighting", "; ".join(light) if light else "not needed"))
    if r.get("denoise_h"):
        rows.append((True, "Noise reduction", "applied (strength %.1f), edges protected" % r["denoise_h"]))
    else:
        rows.append((False, "Noise reduction", "not needed" + (" (noise %.1f)" % r["noise_sigma"] if r.get("noise_sigma") is not None else "")))
    if r.get("deblur_sigma"):
        rows.append((True, "Sharpen / deblur", "sharpened (estimated blur %.1f px), halos limited" % (r.get("blur_sigma") or 0)))
    else:
        rows.append((False, "Sharpen / deblur", "not needed"))
    if r.get("edge_paper"):
        rows.append((True, "Edge stain on paper", "brown/yellow/pink stain cleaned from the page margin and edges (%.1f%% of the page)" % (100 * r["edge_paper"])))
    if r.get("spread_match"):                                       # v0.37.34
        rows.append((True, "Spread halves", "two-page spread: the halves were scanned differently; both brought halfway to meet at the fold"))
    if r.get("book_tone"):                                          # v0.37.33
        rows.append((True, "Book match", "paper %s like the rest of the book" % ("toned cream" if r["book_tone"] == "cream" else "kept white")))
    if (r.get("palette") or 0) > 0.001:
        rows.append((True, "Newsstand colour", "printed colour moved toward the Golden Age comic inks (%.0f%% of the page; halftone, paper, black ink and linework unchanged)" % (100 * r["palette"])))
    _ba = r.get("black_anchor")
    if _ba and _ba.get("bp") and max(_ba["bp"]) >= 0.02:
        rows.append((True, "Black from lettering", "tones set from the page's own black (%s; black point %s): printed colour deepened by the amount this scan lifted its blacks; paper white, shapes and lettering unchanged" % (" and ".join(_ba.get("from") or ["lettering"]), "/".join(str(int(round(v * 255))) for v in _ba["bp"]))))
    elif _ba and _ba.get("skipped"):
        rows.append((False, "Black from lettering", "no lettering or balloon outline dark enough to read the page's black from"))
    if (r.get("deep_black") or 0) > 0.001:
        rows.append((True, "Deep black ink", "large black areas made a deep neutral black (%.1f%% of the page; thin lines and lettering keep their weight)" % (100 * r["deep_black"])
                     + ("; the blue cast the paper correction leaves in dark ink taken out on %.1f%% of the page (blue, green and purple inks, and a brown horse, are not touched)" % (100 * r["neutral_dark"]) if (r.get("neutral_dark") or 0) > 0.001 else "")))
    elif (r.get("neutral_dark") or 0) > 0.001:
        rows.append((True, "Neutral black", "the blue cast the paper correction leaves in dark ink taken out on %.1f%% of the page (blue, green and purple inks, and a brown horse, are not touched)" % (100 * r["neutral_dark"])))
    if (r.get("enriched") or 0) > 0.001:
        rows.append((True, "Colour enrichment", "printed colour given more strength in its own hue (%.0f%% of the page; paper, black ink and lettering unchanged)" % (100 * r["enriched"])))
    if (r.get("highlights") or 0) > 0.0005:
        rows.append((True, "Colour highlights", "pale highlights inside printed colour (a light cheek, a gleam) kept near the colour around them, as light as they were in the original and no lighter (%.1f%% of the page; their texture is kept)" % (100 * r["highlights"])))
    _ft = r.get("face_tone")
    if _ft and _ft.get("pulled"):
        rows.append((True, "Face tone", "%d of %d faces redder than the others on the page brought back toward the page's typical flesh tone (chroma -%s, at most %d; shading, linework and lightness kept; a face lit differently is left alone)" % (len(_ft["pulled"]), _ft.get("faces", 0), "/".join("%.0f" % p["pull"] for p in _ft["pulled"]), int(cc.FACE_MAX_DC))))
    if r.get("black_page"):
        rows.append((True, "Black ink page", "this page is printed in black only: the yellow and pink on its paper (%.0f%% of the paper) are stain and print showing through from the other side, taken out" % (100 * r["black_page"])))
    if r.get("colour_restored"):
        rows.append((True, "Colour strength", "faded printed colour strengthened back toward the original (%.1f%% of the page; lightness and linework unchanged)" % (100 * r["colour_restored"])))
    else:
        rows.append((False, "Colour strength", "no faded colour"))
    if r.get("lettering"):
        rows.append((True, "Lettering", r["lettering"] + " (only inside the lettering; words unchanged)"))
    elif r.get("lettering_info") is not None:
        rows.append((False, "Lettering", "already clear" if "core" in r["lettering_info"] else "no lettering found"))
    if r.get("thinned"):
        rows.append((True, "Lettering weight", "blobby lettering / narrow lines thinned (strength %.2f); words unchanged" % r["thinned"]))
    _sm = r.get("smudges") or {}
    if (_sm.get("margin") or 0) > 0.0 or (_sm.get("balloon") or 0) > 0.0:
        rows.append((True, "Smudges", "grey smudges and dotted streaks outside the art (%.1f%% of the page) and smears in word balloons (%.1f%%) painted as paper / balloon white; black ink, lettering and printed colour untouched" % (100 * (_sm.get("margin") or 0), 100 * (_sm.get("balloon") or 0))))
    _bl = r.get("blend") or {}
    if (_bl.get("share") or 0) > 0.002:
        rows.append((True, "Colour blend", "colour evened inside %d outlined area(s) (%.1f%% of the page moved, %.1f Lab units on average); halftone, linework and black ink kept" % (_bl.get("areas", 0), 100 * _bl["share"], _bl.get("mean", 0.0))))
    if r.get("centre_shift"):
        _c = r["centre_shift"]
        rows.append((True, "Centre art", "art centred by trimming %d px left / right and %d px top / bottom of empty paper (nothing added; the page is not larger)" % (_c["cut"][0] + _c["cut"][2], _c["cut"][1] + _c["cut"][3])))
    _cr = r.get("crease")
    if _cr and _cr.get("creases"):
        rows.append((True, "Corner crease", "%d fold(s) across a page corner (%s) blended away with the paper tone and grain beside the line (%.2f%% of the page; ink, frames and art untouched)" % (
            len(_cr["creases"]), ", ".join("%s %s %.0f deg" % ({"tl": "top-left", "tr": "top-right", "bl": "bottom-left", "br": "bottom-right"}.get(c_["corner"], c_["corner"]), c_["kind"], c_["angle"]) for c_ in _cr["creases"]), 100 * _cr.get("share", 0.0))))
    _sp = r.get("stain_spots")
    if _sp and _sp.get("spots"):
        rows.append((True, "Stain spot", "%d small blotch(es) on skin blended into the flesh around them (%.2f%% of the page; ink and linework untouched)" % (len(_sp["spots"]), 100 * _sp.get("share", 0.0))))
    if (r.get("cool_fringe") or 0) > 0.001:
        rows.append((True, "Cool fringe", "blue cast eased on line fringes, halftone greys and paper (%.1f%% of the page; blue, green, purple and plum inks and flesh tones untouched)" % (100 * r["cool_fringe"])))
    _ac = r.get("art_changed") or {}
    if _ac.get("flag"):
        rows.append(("warn", "Art changed a lot", "%.0f%% of the printed art moved clearly (%.1f Lab units on average) because of the stronger smudge / colour-blend steps: compare with the ORIGINAL and use Revert (R) or switch the step off if it went too far" % (100 * (_ac.get("share") or 0), _ac.get("mean") or 0)))
    other = [n for n in notes if n not in (stain, ink, batch) and "skew evidence" not in n and not n.startswith("FLAGGED")]
    for n in other:
        rows.append((False, "Note", n))
    if r.get("fidelity_edge") is not None:
        rows.append((True, "Safety check", "lines and lettering match the original %d%%" % round(100 * r["fidelity_edge"])))
    return rows


KIND_SHORT = {"paper": "paper", "full_bleed": "full-bleed art", "printed_ground": "printed ground", "digital": "digital", "modern": "modern release", "cover": "cover"}


def badge_words(badge):
    """v0.36.97 ('Also fix this': a row read just 'No box'): what a box-only row's badge means, in words."""
    b = str(badge or "")
    if b == "No box":
        return "only works inside areas you mark with its tool - none marked on this page"
    m = re.match(r"^(\d+) box(es)?$", b)
    if m:
        n = int(m.group(1))
        return "used in %d area%s you marked" % (n, "" if n == 1 else "s")
    return b


def job_options(base, preset=None, overrides=None):
    """Options for one page: the person's own settings (`base`, never changed by the strength slide), with a strength
    preset on top (Normal = the settings exactly as they are) and then this page's switched-off steps."""
    o = base
    if preset and preset != "normal":
        p = replace(cc.Options(), **cc.PRESETS[preset])
        vals = {f: getattr(p, f) for f in STRENGTH_FIELDS}
        for f in ("denoise", "deblur"):
            if getattr(base, f) <= 0:                     # keep a step the person has turned off in Settings
                vals[f] = 0.0
        o = replace(o, **vals)
    if overrides:
        o = replace(o, **overrides)
    return o


RAW_MARK = "converted"        # v0.37.59: first in a page's remembered fixes: they were made on the converted page, not on a cleaned one


def job_sig(job):
    return repr((job.preset, sorted(job.overrides.items()))) + (" as converted" if getattr(job, "raw", False) else "")


# --------------------------------------------------------------------------- #
# Background worker: cleans pages ahead of the user
# --------------------------------------------------------------------------- #
def edit_sig(job):
    """The page's hand edits and steps as one text: another text means that the page changed since it was saved."""
    try:
        return json.dumps([job.edits, job_sig(job)], default=str, sort_keys=True)
    except Exception:
        return repr((len(job.edits), job_sig(job)))


def tape_params(sens):
    """v0.36.83: Remove tape smudge's parameters for the toolbar's Strength (`sens` 1 = as before; higher takes fainter smudge), or None."""
    if sens is None or abs(float(sens) - 1.0) < 1e-6:
        return None
    return {"dL": cc.TAPE_PARAMS["dL"] / float(sens), "db": cc.TAPE_PARAMS["db"] / float(sens)}


def spots_fix(f, box, sens=None, info=None):
    """v0.36.98 ('Let's merge white dots and specks'): the Spots tool. Dust specks (dark or light, on a flat surround) are removed, then white dots
    and white gaps inside coloured print are filled (fill_white_dots, a gap beside a black line included). `sens` is the toolbar's Strength (1 = as
    the two tools worked before). Returns (image, how many spots were changed); `info` gets 'specks', 'dots', 'gaps' and the dots' 'skipped'."""
    s = 1.0 if sens is None else float(sens)
    out, n1 = cc.remove_specks(f, box, s)
    di = {}
    out, n2 = cc.fill_white_dots(out, box, dots_params(s), di)
    if info is not None:
        info.update({"specks": int(n1), "dots": int(n2) - int(di.get("gaps", 0)), "gaps": int(di.get("gaps", 0)), "skipped": di.get("skipped") or {}})
    return out, int(n1) + int(n2)


def dots_params(sens):
    """v0.36.83: Fill white dots' parameters for the toolbar's Strength (`sens` 1 = as before; higher takes bigger dots), or None."""
    if sens is None or abs(float(sens) - 1.0) < 1e-6:
        return None
    return {"max_diam": cc.WHITE_DOT_PARAMS["max_diam"] * float(sens)}


RECENT_COLOURS, RECENT_BOOKS = 8, 60       # v0.37.63: colours shown for a book; books remembered
# v0.37.73 ('pre-defined common skin colors to preselect from'): Add colour's Skin colours list. The third value says where a colour comes from: the dots of yellow, red
# and blue it was printed with (cc.COMIC_PALETTE), "page" (measured on cleaned pages) or "" (mixed by eye for this list).
SKIN_COLOURS = (
    ("1940s to 1980s", (("Light flesh (the usual one)", "#F8C5B0", "Y25 R25 B0"), ("Pale flesh", "#FAE0D3", ""), ("Peach, on cream paper", "#EFCAA5", "page"),
                        ("Faded flesh", "#E4B6A2", "page"), ("Pink flesh (romance comics)", "#F4C8DB", "Y0 R25 B0"), ("Golden tan", "#FBC189", "Y50 R25 B0"),
                        ("Sunburned or flushed", "#F39374", "Y50 R50 B0"), ("Flesh in shadow", "#C08679", "Y50 R50 B25"))),
    ("Brown", (("Light brown", "#D9A37B", ""), ("Golden brown", "#B7885B", "Y75 R50 B25"), ("Reddish brown", "#B5604F", "Y75 R75 B25"),
               ("Brown", "#8F594E", "Y75 R75 B50"), ("Dark brown", "#6B4433", ""), ("Deep brown", "#4A2E24", ""))),
    ("Modern comics", (("Fair", "#F3D5C3", ""), ("Medium", "#E0AC87", ""), ("Olive", "#C99A6B", ""), ("Tan", "#B5794F", ""))),
    ("Monsters and aliens", (("Zombie green", "#87A188", "Y50 R25 B50"), ("Pale gray", "#BEB2B2", "Y25 R25 B25"), ("Green", "#80C79A", "Y50 R0 B50"), ("Bright green", "#8AC23E", "Y100 R0 B50"),
                             ("Blue", "#6DCBF3", "Y0 R0 B50"), ("Purple", "#857FBD", "Y0 R50 B50"), ("Red", "#ED1244", "Y75 R100 B0"))),
)
PROTECT_MARK = "protected"    # v0.37.62: with a page's remembered fixes: its protected areas


def keep_safe(before, new8, rings):
    """v0.37.62: the protected areas (`rings`, page fractions) of a page stay exactly as they were. Returns the new picture (uint8), or None when nothing
    else changed."""
    safe = cc.poly_mask(before.shape, rings) > 0
    out = np.array(new8)
    out[safe] = before[safe]
    return out if (out != before).any() else None


def protect_rings(job):
    """The page's protected areas as outlines on the page as it is now. An area follows a trim / rotate made after it; one whose own trim was taken off
    again has no place any more and is left out. Returns (rings, how many areas count)."""
    areas, clean = getattr(job, "protect", None) or [], job.clean
    if not areas or clean is None:
        return [], 0
    geo = [{k: v for k, v in e.items() if k not in ("id", "skipped", "enabled")} for e in job.edits if e.get("kind") in GEOM_KINDS and edit_applied(e)]
    key = (clean.shape[:2], json.dumps([geo, [a["id"] for a in areas]], default=str))
    if getattr(job, "_protect_was", None) and job._protect_was[0] == key:
        return job._protect_was[1]
    total, n = np.zeros(clean.shape[:2], np.uint8), 0
    for a in areas:
        if json.loads(json.dumps(geo[:len(a["geo"])], default=str)) != a["geo"]:
            continue
        m = cc.poly_mask(tuple(a["shape"]), a["rings"])
        for e in geo[len(a["geo"]):]:
            ee = rs.trim_effective(e, (m.shape[1], m.shape[0])) if e.get("kind") == "trim" else e
            m2 = cc.geometry_edit(np.repeat(m[..., None], 3, axis=2), ee, fill=(0, 0, 0)) if ee is not None else None
            m = ((m2[..., 0] > 127) * 255).astype(np.uint8) if m2 is not None else m
        if m.shape == total.shape:
            total |= ((m > 0) * 255).astype(np.uint8)
            n += 1
    job._protect_was = (key, (cc.fill_rings(total), n))
    return job._protect_was[1]


def apply_edit(clean, ref, base, e, aux=None):
    """One recorded hand edit put on a page (see _apply_edit_marked); v0.37.62: what was protected when it was made stays as it was."""
    r = _apply_edit_marked(clean, ref, base, e, aux)
    if r is None or not e.get("safe"):
        return r
    out = keep_safe(clean, r[0], e["safe"])
    return None if out is None else (out, r[1])


def _apply_edit_marked(clean, ref, base, e, aux=None):
    """Apply one recorded hand edit to a cleaned page (uint8 RGB). Returns (new uint8 image, {report key: amount})
    or None when the edit no longer applies (nothing found where it was made). Used for the live edit's replay after a
    page is cleaned again, so hand fixes are not lost. v0.36.79: a box tool that was painted on with the brush (the edit has
    'pts' and 'width') works on its box as before, and keeps the result under its strokes only."""
    r = _apply_edit_box(clean, ref, base, e, aux)
    if r is None:
        return r
    if e.get("pct") is not None and e.get("kind") in BLEND_KINDS:   # v0.36.83: the Strength it was made with
        r = (cc.to_u8(cc.blend_amount(clean.astype(np.float32) / 255.0, r[0].astype(np.float32) / 255.0, float(e["pct"]))), r[1])
    if e.get("poly") and e.get("kind") not in ("repair", "eraser", "pencil", "tone"):    # ... and the free-form outline it was made in
        out, n = cc.limit_to_poly(clean.astype(np.float32) / 255.0, r[0].astype(np.float32) / 255.0, e["poly"])
        return (cc.to_u8(out), r[1]) if n else None
    if e.get("kind") not in PAINT_KINDS or not e.get("pts"):
        return r
    out, n = cc.limit_to_strokes(clean.astype(np.float32) / 255.0, r[0].astype(np.float32) / 255.0, [e["pts"]], float(e["width"]),
                                 guard=bool(e.get("guard", True)) and e.get("kind") not in PAINT_UNGUARDED)
    return (cc.to_u8(out), r[1]) if n else None


def edit_strength(e):
    """v0.37.61: where a recorded hand edit keeps the Strength it was made with: (tool, field, value of 1 %), or None for one that has none
    (Eraser, a painted crease, Trim ...). Used to change the strength of a fix that is already on the page."""
    k = e.get("kind")
    if k in BLEND_KINDS:
        return BLEND_KINDS[k], "pct", 1.0
    if k in ("colour", "recover"):
        return (k, "strength", RECOVER_DEFAULT / 100.0) if "strength" in e else None
    if k == "untint":
        return None if e.get("back") else ("tint", "strength", 0.01)
    if k == "bold":
        return "bold", "strength", 0.01
    if k == "pencil":
        return "pencil", "amount", 0.01
    if k in ("spots", "specks", "whitedots", "tape", "pen") or (k == "repair" and e.get("poly")):
        return {"spots": "specks", "whitedots": "dots"}.get(k, k), "strength" if e.get("anyway") else "sens", 0.01
    return None


def edit_pct(e):
    """The strength of a hand edit in % (None: it has none)."""
    s = edit_strength(e)
    return None if s is None else int(round(float(e.get(s[1], 100.0 * s[2]) or 0.0) / s[2]))


def edit_with_pct(e, pct):
    """The same hand edit with another strength, kept within what its tool allows."""
    tool, field, one = edit_strength(e)
    lo, hi, _w = STRENGTH_UI[tool]
    pct = int(min(max(pct, lo), hi))
    return dict(e, **{field: pct if field == "pct" else round(pct * one, 4)})


def merge_report(report, delta):
    """The page's report with what one hand edit adds to it."""
    rpt = dict(report)
    for k, v in delta.items():
        if k in ("text_fixed", "geometry_text"):
            rpt[k] = v if k == "text_fixed" or not rpt.get(k) else rpt[k] + "; " + v
        elif k == "redraw_text":
            rpt[k] = (rpt.get(k, "") + (" / " if rpt.get(k) else "") + v)
        else:
            rpt[k] = int(rpt.get(k, 0)) + v
    return rpt


ALL_SAFE_TEXT = "That is a protected area (striped green): nothing was changed. Clear takes the protection off."


INSIST_KEY = {"fix": "fixes", "text": "text_boxes", "colour": "colour_boxes", "recover": "recovered_boxes", "tape": "tape_smudges", "pen": "pen_marks", "whitedots": "dots_filled",
              "spots": "specks_removed", "bold": "bold_boxes", "keepcol": "kept_colours", "setblack": "black_clicks", "tone": "tone_changes", "eraser": "eraser_strokes"}


def edit_mask(shape, e):
    """The stroke or outline an edit was made with, as a page-size mask, or None (a box, a click, the whole page)."""
    if e.get("poly"):
        return cc.poly_mask(shape, e["poly"])
    if e.get("pts"):
        return cc.stroke_mask(shape, [e["pts"]], float(e.get("width", 0.0)))[0]
    return None


def _apply_edit_box(clean, ref, base, e, aux=None):
    """apply_edit for one edit, as made (a box tool on its whole box)."""
    f = clean.astype(np.float32) / 255.0
    k = e["kind"]
    if e.get("anyway"):                                       # v0.37.59: the plain version of the tool (cc.insist), as it was used
        out, _say = cc.insist(k, f, e.get("box"), ref if ref is not None and ref.shape == clean.shape else None, float(e.get("strength", 1.0)), pt=e.get("pt"),
                              mask=edit_mask(clean.shape, e), tone=(e.get("contrast", 0), e.get("light", 0)), paper=e.get("paper"))
        return (cc.to_u8(out), {INSIST_KEY[k]: 1}) if out is not None else None
    if k == "fix":
        out, st = cc.fix_spot(f, e["box"], e.get("ref"), orig=ref.astype(np.float32) / 255.0 if ref is not None and ref.shape == clean.shape else None)
        return (cc.to_u8(out), {"fixes": 1}) if st.get("fixed_area") else None
    if k == "text":
        info = {}
        out, n = cc.clean_text_box(f, e["box"], info_out=info)
        bits = [w for kk, w in (("sharpen", "sharpened"), ("thin", "thinned"), ("darken", "darkened")) if info.get(kk, 0) > 0.05]
        return (cc.to_u8(out), {"text_boxes": 1, "text_fixed": ", ".join(bits)}) if n else None
    if k == "colour":
        if "strength" in e:                                   # 0.36.6: restore + a clear, bounded lift (works without the original too)
            r_ = ref.astype(np.float32) / 255.0 if ref is not None and ref.shape == clean.shape else None
            out, frac = cc.strengthen_colour(r_, f, e["box"], float(e["strength"]))
            return (cc.to_u8(out), {"colour_boxes": 1}) if frac > 0 else None
        if ref is None or ref.shape != clean.shape:           # an edit saved by an older version
            return None
        out, frac = cc.restore_colour(ref.astype(np.float32) / 255.0, f, 1.0, box=e["box"])
        return (cc.to_u8(out), {"colour_boxes": 1}) if frac > 0 else None
    if k == "setblack":
        out, info = cc.set_black_point(f, pt=e.get("pt"), box=e.get("box"))
        return (cc.to_u8(out), {"black_clicks": 1}) if info.get("applied") else None
    if k == "untint":                                         # v0.37.60: Remove tint, or Put back (the page as it was before the first of them)
        if e.get("back"):
            src = (aux or {}).get("pre_tint")
            if e.get("scan"):                                                      # (only when that is what the person was given: the page had been saved without its tint)
                src = ref
            if src is None or src.shape != clean.shape:
                return None
            out, n = cc.keep_region(src.astype(np.float32) / 255.0, f, e.get("box") or (0, 0, 1, 1), feather=2.0)
            return (cc.to_u8(out), {"tint_boxes": 1}) if n else None
        out, share, _why = cc.remove_tint(f, e["rgb"], e.get("box"), float(e.get("strength", 1.0)), bool(e.get("strong", True)))
        return (cc.to_u8(out), {"tint_boxes": 1}) if share > 0 else None
    if k == "tape":
        out, share = cc.remove_tape_smudge(f, e["box"], tape_params(e.get("sens")))
        return (cc.to_u8(out), {"tape_smudges": 1}) if share > 0 else None
    if k == "pen":                                            # v0.37.37: Pen / pencil mark (painted: the stroke shows the mark, so not strict)
        out, n = cc.remove_pen_marks(f, e["box"], float(e.get("sens", 1.0)), strict=not (e.get("pts") or e.get("poly")))
        return (cc.to_u8(out), {"pen_marks": 1}) if n else None
    if k == "whitedots":
        out, n = cc.fill_white_dots(f, e["box"], dots_params(e.get("sens")))
        return (cc.to_u8(out), {"dots_filled": n}) if n else None
    if k == "bold":                                           # v0.37.25: Bold text
        out, n = cc.strengthen_lettering(f, e["box"], float(e.get("strength", 1.0)))
        return (cc.to_u8(out), {"bold_boxes": 1}) if n else None
    if k == "recover":
        if ref is None or ref.shape != clean.shape:
            return None
        out, share = cc.recover_faded_colour(ref.astype(np.float32) / 255.0, f, e["box"], float(e.get("strength", 1.0)))
        return (cc.to_u8(out), {"recovered_boxes": 1}) if share > 0 else None
    if k == "keepcol":                                        # the page as it was before Deep black ink, inside the box
        kc = aux.get("keepcol") if aux else None
        if kc is None or kc.shape != clean.shape:
            return None
        out, n = cc.keep_region(kc.astype(np.float32) / 255.0, f, e["box"])
        return (cc.to_u8(out), {"kept_colours": 1}) if n and float(np.abs(out - f).max()) > 0.004 else None
    if k == "specks":
        out, n = cc.remove_specks(f, e["box"], float(e.get("sens", 1.0)))
        return (cc.to_u8(out), {"specks_removed": n}) if n else None
    if k == "spots":                                          # v0.36.98: Spots = specks, then white dots and gaps, in the same place
        out, n = spots_fix(f, e["box"], e.get("sens"))
        return (cc.to_u8(out), {"specks_removed": n}) if n else None
    if k == "repair" and e.get("poly"):                       # v0.36.83: crease / tear lines found inside a free-form outline
        out, n = cc.repair_area(f, e["poly"], float(e.get("sens", 1.0)))
        return (cc.to_u8(out), {"repairs": 1}) if n else None
    if k == "tone":                                           # v0.36.83: Contrast / light
        area = None if e.get("whole") else cc.poly_mask(f.shape, e.get("poly"))
        out, share = cc.adjust_tone(f, float(e.get("contrast", 0)), float(e.get("light", 0)), area=area)
        return (cc.to_u8(out), {"tone_changes": 1}) if share > 0 else None
    if k == "repair":
        out, n = cc.repair_strokes(f, [e["pts"]], e["width"])
        return (cc.to_u8(out), {"repairs": 1}) if n else None
    if k == "pencil":                                         # v0.36.74
        mask = cc.poly_mask(f.shape, e["poly"]) if e.get("poly") else None
        out, n = cc.pencil_strokes(f, [e["pts"]] if e.get("pts") else [], float(e.get("width", 0.0)), rgb=e.get("rgb"), src=e.get("src"), tex=e.get("tex"),
                                   guard=e.get("guard", True), mask=mask, amount=float(e.get("amount", 1.0)))
        return (cc.to_u8(out), {"pencil_strokes": 1}) if n else None
    if k == "eraser":
        mask = cc.poly_mask(f.shape, e["poly"]) if e.get("poly") else None
        out, n, _p = cc.erase_strokes(f, [e["pts"]] if e.get("pts") else [], float(e.get("width", 0.0)), paper=e.get("paper"),
                                      guard=e.get("guard", True), mask=mask)
        return (cc.to_u8(out), {"eraser_strokes": 1}) if n else None
    if k == "redraw":
        out, done = cc.redraw_lettering(f, e["box"], e["text"], {})
        lines = e["text"].strip().splitlines()
        return (cc.to_u8(out), {"redraws": len(done), "redraw_text": " | ".join(lines[i - 1] for i in done if i - 1 < len(lines))}) if done else None
    if k == "keep":
        if ref is None or ref.shape != clean.shape:
            return None
        cur, target, key = f, ref.astype(np.float32) / 255.0, "keeps"
        if base is not None and base.shape == clean.shape:
            H, W = f.shape[:2]
            b = e["box"]
            x0, y0, x1, y1 = int(b[0] * W), int(b[1] * H), int(b[2] * W), int(b[3] * H)
            reg = (slice(max(y0, 0), max(y1, 1)), slice(max(x0, 0), max(x1, 1)))
            if cur[reg].size and float(np.abs(cur[reg] - base[reg].astype(np.float32) / 255.0).mean()) > 0.003:
                target, key = base.astype(np.float32) / 255.0, "reverts"
        out, n = cc.keep_region(target, cur, e["box"])
        return (cc.to_u8(out), {key: 1}) if n else None
    return None



ALIGNED = ("ref", "base", "keepcol", "plain", "pre_tint")      # the pictures kept in the same geometry as `clean`
GEOM_KINDS = ("trim", "rotate")                    # hand edits that change the page's shape (they move all of those with it)


def geometry_job(job, e):
    """Apply a recorded trim / rotate edit to the page AND to every picture kept aligned with it (the original in the cleaned geometry,
    the automatic result, the without-deep-black and before-enrichment pages), so the other hand tools still line up. Returns
    (new clean uint8, {report key: amount}, undo snapshot), or None when the edit cannot be made (nothing is changed then)."""
    clean = job.clean
    new_clean = cc.geometry_edit(clean, e)
    if new_clean is None:
        return None
    new_al = {}
    for n in ALIGNED:
        a = getattr(job, n)
        new_al[n] = cc.geometry_edit(a, e) if (a is not None and a.shape == clean.shape) else None
    snap = (tuple(getattr(job, n) for n in ALIGNED), job.pre_geom)
    if job.pre_geom is None:
        job.pre_geom = tuple(getattr(job, n) for n in ALIGNED)       # what Full reset / removing the edit goes back to
    for n in ALIGNED:
        setattr(job, n, new_al[n])
    job._ref_img = None
    return new_clean, {"geometry": 1, "geometry_text": geometry_text(e)}, snap


# ---------------------------------------------------------------- v0.37.31: apply a trim / rotate to similar pages
SIMILAR_SIDE_GREY = 28.0      # a cut strip 'matches' on another page when its mean grey (0..255) is this close ...
SIMILAR_SIDE_DARK = 0.25      # ... its share of dark pixels (grey < 70) this close ...
SIMILAR_SIDE_CHROMA = 12.0    # ... its colourfulness (Lab chroma) this close ...
SIMILAR_SIDE_STEP = 18.0      # ... and it stands apart from the band just inside it the same way (strip minus inside, grey) within this
SIMILAR_SIZE = 0.03           # pages count as the same scan size when width and height are within 3 %
SIMILAR_LOAD_PX = 700         # pages are compared at this height (fast; a strip of 1 % is still 7 px)
SIDE_NAMES = ("left", "top", "right", "bottom")


def side_strip(g, chroma, side: int, frac: float):
    """(strip, band just inside it) of a grey picture and its chroma, for side 0..3 (left, top, right, bottom) and a strip `frac` of that side."""
    h, w = g.shape[:2]
    n = max(1, int(round(frac * (w if side in (0, 2) else h))))
    if side == 0:
        sl, il = (slice(None), slice(0, n)), (slice(None), slice(n, 2 * n))
    elif side == 2:
        sl, il = (slice(None), slice(w - n, w)), (slice(None), slice(max(0, w - 2 * n), w - n))
    elif side == 1:
        sl, il = (slice(0, n), slice(None)), (slice(n, 2 * n), slice(None))
    else:
        sl, il = (slice(h - n, h), slice(None)), (slice(max(0, h - 2 * n), h - n), slice(None))
    return (g[sl], chroma[sl]), (g[il], chroma[il])


def strip_signature(rgb, side: int, frac: float):
    """What a cut strip looks like: (mean grey, share dark, mean chroma, strip grey minus the band inside it)."""
    a = np.asarray(rgb)[..., :3]
    if a.dtype != np.uint8:
        a = cc.to_u8(a)
    g = cv2.cvtColor(np.ascontiguousarray(a), cv2.COLOR_RGB2GRAY).astype(np.float32)
    lab = cv2.cvtColor(np.ascontiguousarray(a), cv2.COLOR_RGB2LAB).astype(np.float32)
    ch = np.hypot(lab[..., 1] - 128.0, lab[..., 2] - 128.0)
    (sg, sc), (ig, _ic) = side_strip(g, ch, side, frac)
    return (float(sg.mean()), float((sg < 70).mean()), float(sc.mean()), float(sg.mean() - (ig.mean() if ig.size else sg.mean())))


def strips_match(a, b) -> bool:
    return (abs(a[0] - b[0]) <= SIMILAR_SIDE_GREY and abs(a[1] - b[1]) <= SIMILAR_SIDE_DARK and abs(a[2] - b[2]) <= SIMILAR_SIDE_CHROMA
            and abs(a[3] - b[3]) <= SIMILAR_SIDE_STEP)


def mirror_edit(e: dict) -> dict:
    """The same trim with left and right swapped (the facing page of a book has its gutter on the other side)."""
    m = json.loads(json.dumps(e))
    if m.get("kind") == "trim":
        f = list(m["frac"])
        m["frac"] = [f[2], f[1], f[0], f[3]]
    m.pop("id", None)
    return m


# --------------------------------------------------------------------------- #
# v0.37.40 (the five-features list: 'Book recipes: save a book's settings named for the series; the next issue starts from it')
# --------------------------------------------------------------------------- #
_ISSUE_TAIL = re.compile(r"[\s_.#-]*(?:(?:v|vol|volume|no|issue|#)\.?\s*)?\d+(?:\.\d+)?\s*(?:\([^)]*\)\s*)*$", re.I)


def series_name(label: str) -> str:
    """The series a comic's folder (or .cbz) name belongs to: its name without the issue number at the end and anything in brackets after
    it ('Terry-Toons 066' / 'Terry-Toons #66 (1948)' -> 'Terry-Toons'; 'Shadow v2 012' -> 'Shadow'). A name that is only a number stays."""
    name = re.sub(r"\s*\[[^\]]*\]\s*$", "", str(label or "")).strip()
    prev = None
    while prev != name:
        prev = name
        cut = _ISSUE_TAIL.sub("", name).strip(" _-.#")
        name = cut if cut else name
    return name or str(label or "")


def recipe_from(opts, fmt, jobs) -> dict:
    """v0.37.40: a book's recipe - its settings (every Options field), the file type, and the page types it was given by hand: the cover's
    own and, when most of the other pages were set to one type, that one ('inside')."""
    rec = {"options": asdict(opts), "format": fmt}
    cover = [j for j in jobs if getattr(j, "cover", False)]
    inside = [j for j in jobs if not getattr(j, "cover", False)]
    if cover and (cover[0].overrides or {}).get("page_kind"):
        rec["cover_kind"] = cover[0].overrides["page_kind"]
    kinds = [(j.overrides or {}).get("page_kind") for j in inside]
    if kinds:
        top = max(set(kinds), key=kinds.count)
        if top and kinds.count(top) * 2 > len(kinds):
            rec["inside_kind"] = top
    return rec


def recipe_options(rec: dict, base):
    """The Options a recipe holds, on top of `base` (fields this version does not know are left out; a broken value keeps the base's)."""
    known = {f.name for f in dc_fields(base)}
    vals = {k: v for k, v in (rec.get("options") or {}).items() if k in known and type(v) is type(getattr(base, k))}
    try:
        return replace(base, **vals)
    except Exception:
        return base


def recipe_page_kinds(rec: dict, jobs) -> int:
    """Give the pages the recipe's page types (a page with its own choice keeps it). Returns how many pages got one."""
    n = 0
    for j in jobs:
        k = rec.get("cover_kind") if getattr(j, "cover", False) else rec.get("inside_kind")
        if k and not (j.overrides or {}).get("page_kind"):
            j.overrides["page_kind"] = k
            n += 1
    return n


CHOICE_KEYS = ("page_kind", "vibrance", "colour_reach")   # v0.37.38: the page-only choices Apply to similar pages can copy


def copyable_choices(job) -> tuple:
    """v0.37.38 ('Apply to similar pages, for more tools'): what of this page's own choices can go to other pages - its page-only options
    (page type, colour enrichment, colour match; CHOICE_KEYS) and its whole-page Contrast / light edits. Returns (options dict, edits list)."""
    ov = {k: v for k, v in (getattr(job, "overrides", None) or {}).items() if k in CHOICE_KEYS and v is not None}
    tone = [{k: v for k, v in e.items() if k not in ("id", "skipped", "enabled", "safe")} for e in (getattr(job, "edits", None) or [])
            if (e.get("kind") == "tone" or (e.get("kind") == "untint" and not e.get("back"))) and e.get("whole") and e.get("enabled", True) is not False]
    return ov, tone      # (v0.37.63: and its whole-page Remove tint)


def tint_there(rgb, tints) -> float:
    """v0.37.63: the share of a page (uint8, any size) on which the first of these Remove tint edits would change something to see."""
    e = tints[0]
    f = rgb[..., :3].astype(np.float32) / 255.0
    out, _s, _w = cc.remove_tint(f, e["rgb"], None, float(e.get("strength", 1.0)), bool(e.get("strong", True)))
    return float((np.abs(out - f).max(-1) > 5.0 / 255.0).mean())


TINT_THERE = 0.10             # Apply to similar pages: a page with the tint on this share of it is ticked


def choices_text(ov: dict, tone: list) -> str:
    """The choices in words, for the dialog and the status line."""
    bits = []
    if ov.get("page_kind"):
        bits.append("page type %s" % KIND_SHORT.get(ov["page_kind"], ov["page_kind"]))
    if "vibrance" in ov:
        bits.append("colour enrichment %s" % ("%.1f" % ov["vibrance"] if ov["vibrance"] > 0 else "off"))
    if ov.get("colour_reach"):
        bits.append("colour matched")
    for e in tone:
        if e.get("kind") == "untint":
            bits.append("tint #%02X%02X%02X taken out of the whole page" % tuple(e["rgb"][:3]))
            continue
        bits.append("contrast %+d / light %+d on the whole page" % (int(e.get("contrast", 0)), int(e.get("light", 0))))
    return ", ".join(bits)


def choice_verdict(src_job, cand_job, ov: dict, tone: list) -> tuple:
    """v0.37.38: should page `cand_job` get this page's choices? A page that has its own choice for one of them keeps it (not picked); a page
    the cleaner took for the same kind of page (cover, paper, full-bleed...) is picked; another kind, or a page not cleaned yet, is not
    (it can still be ticked). Returns (pick, why)."""
    own = [k for k in ov if (getattr(cand_job, "overrides", None) or {}).get(k) is not None]
    for kind_, word_ in (("tone", "contrast / light"), ("untint", "Remove tint")):
        if any(e.get("kind") == kind_ for e in tone) and any(e.get("kind") == kind_ and e.get("whole") for e in (getattr(cand_job, "edits", None) or [])):
            own.append(word_)
    if own:
        names = {"page_kind": "page type", "vibrance": "enrichment", "colour_reach": "colour match"}
        return False, "has its own %s already" % ", ".join(names.get(k, k) for k in own)
    seen = lambda j: ((getattr(j, "report", None) or {}).get("page_kind"))
    a, b = seen(src_job), seen(cand_job)
    if not b:
        return False, "not cleaned yet (tick to give it the same)"
    if a and a == b:
        return True, "the same kind of page (%s)" % KIND_SHORT.get(b, b)
    return False, "a different kind of page (%s)" % KIND_SHORT.get(b, b)


def similar_verdict(src, cand, edits) -> tuple:
    """Does page `cand` (RGB, any size) need the trim / rotate made on page `src` (RGB, the page before that edit)? Returns
    (pick: bool, mirrored: bool, why: str). A trim's cut sides must look the same on both pages (or, mirrored left <-> right, on a facing page);
    a trim that only adds paper, or a rotation, is suggested for pages of the same scan size."""
    sh, sw = src.shape[:2]
    ch_, cw_ = cand.shape[:2]
    same_size = abs(ch_ / float(sh) - 1.0) <= SIMILAR_SIZE and abs(cw_ / float(sw) - 1.0) <= SIMILAR_SIZE
    trims = [e for e in edits if e.get("kind") == "trim"]
    cuts = [(i, float(v)) for e in trims for i, v in enumerate(e["frac"]) if float(v) > 0]
    if not cuts:
        return (same_size, False, "same scan size" if same_size else "a different size")
    best = None
    for mirrored in (False, True):
        ok, names = True, []
        for i, v in cuts:
            j = {0: 2, 2: 0}.get(i, i) if mirrored else i
            if not strips_match(strip_signature(src, i, v), strip_signature(cand, j, v)):
                ok = False
                break
            names.append(SIDE_NAMES[j])
        if ok:
            best = (True, mirrored, "the same strip at the " + " and ".join(names) + (" (mirrored: a facing page)" if mirrored else ""))
            break
    return best or (False, False, "its edge looks different")


def load_small(path, h: int = SIMILAR_LOAD_PX):
    """A page's scan as RGB uint8, about `h` px high (JPEG draft mode: quick), or None."""
    try:
        with Image.open(path) as im:
            try:
                im.draft("RGB", (max(1, int(im.width * h / max(im.height, 1))), h))
            except Exception:
                pass
            im = ImageOps.exif_transpose(im).convert("RGB")
            if im.height > h:
                im = im.resize((max(1, int(round(im.width * h / im.height))), h), Image.BILINEAR)
            return np.asarray(im)
    except Exception:
        return None


def restore_geometry(job, snap):
    """Undo of geometry_job: put the aligned pictures back as they were."""
    al, pre = snap
    for n, v in zip(ALIGNED, al):
        setattr(job, n, v)
    job.pre_geom = pre
    job._ref_img = None


def geometry_text(e):
    """A few words for a trim / rotate edit (for the report and the Changes list)."""
    if e.get("kind") == "rotate":
        bits = []
        if int(e.get("quarter", 0)) % 4:
            bits.append("turned %d degrees" % (90 * (int(e.get("quarter", 0)) % 4)))
        if abs(float(e.get("angle", 0.0))) >= 0.01:
            bits.append("straightened %+.2f degrees" % float(e["angle"]))
        return ", ".join(bits) or "rotated"
    fr = list(e.get("frac", (0, 0, 0, 0)))
    names = ("left", "top", "right", "bottom")
    bits = ["%s %.1f%%" % (n, 100 * float(v)) for n, v in zip(names, fr) if float(v) > 0]
    adds = ["%s %.1f%%" % (n, -100 * float(v)) for n, v in zip(names, fr) if float(v) < 0]      # v0.37.29: negative = paper added
    txt = ("trimmed " + ", ".join(bits) + ("; paper margin added back to keep the page size" if e.get("keep") else "")) if bits else ""
    if adds:
        txt += ("; " if txt else "") + "paper border added: " + ", ".join(adds)
    return txt or "trimmed"


THUMB_H = 150                      # v0.36.86: was 72; the picture gave back that height so the pages in the strip are easier to see
STATE_COLOURS = {"saved": "#34c759", "skipped": "#8e8e93", "flag": "#ff3b30", "pending": "#3a3a3c", "now": "#ffd60a"}
MARK_COLOURS = {"Saved": "#34c759", "Convert": "#c3a6ff", "Check": "#ff6961", "Failed": "#ff6961", "Cleaned": "#ffffff", "Waiting": "#a0a0a0", "Processing": "#ffcc66"}      # the word under a thumbnail (v0.36.71)


def run_time_left(times, t0, left):
    """v0.36.94: 'about 4 min left' for a run that has finished pages at `times` (time.time() values; started at t0) with `left` pages to go: the average of the last
    (at most) 8 pages. '' until a page is done; 'under a minute' below 60 s."""
    if not times or t0 is None or left <= 0:
        return ""
    pts = [t0] + list(times)
    gaps = [b - a for a, b in zip(pts[:-1], pts[1:])][-8:]
    per = sum(gaps) / float(len(gaps))
    sec = per * left
    if sec < 60:
        return "under a minute left"
    mins = int(round(sec / 60.0))
    return "about %d min left (%d s a page)" % (mins, int(round(per)))


def needs_check(j):
    """A page the cleaner flagged that has not been looked at (one that is only converted is not cleaned, so there is nothing to check)."""
    return bool(j.review and not j.reviewed and not j.conv)


def strip_select(sel, anchor, cur, k, mode):
    """v0.36.72: picking pages in the thumbnail strip. `mode`: "plain" (a click: only that page), "toggle" (Ctrl + click: add or take off one page), "range" (Shift + click: every page from the
    anchor to this one). Returns (selected pages, new anchor, page to show). The page shown is always one of the selected; the last selected page cannot be taken off."""
    sel = set(sel) or ({cur} if cur >= 0 else set())
    if mode == "range":
        a = anchor if anchor is not None else (cur if cur >= 0 else k)
        return set(range(min(a, k), max(a, k) + 1)), a, k
    if mode == "toggle":
        if k in sel and len(sel) > 1:
            sel.discard(k)
            return sel, k, cur if cur in sel else min(sel)
        sel.add(k)
        return sel, k, k
    return {k}, k, k


ASKED = "asked"                   # Job.thumb_saved: the small picture of the saved file is being made


def after_thumb(j):
    """The small picture of how a page comes out: the cleaned one; of a converted page its saved file (v0.37.78: that can differ from the original, a website's
    banner is cut off), or the original as long as there is none."""
    if j.conv:
        made = getattr(j, "thumb_saved", None)
        return made if made and made is not ASKED else j.thumb
    return (j.thumb_clean if j.state == "saved" else None)


def room_for_tool(box, shape, least=SMALLEST_BOX):
    """v0.37.54: a box dragged tightly round a small mark, zoomed in, made at least `least` px wide and high about its middle: the tools need that much to
    see what is round the mark (smaller boxes were ignored)."""
    out = [0.0] * 4
    for a, size in ((0, shape[1]), (1, shape[0])):
        lo, hi = min(box[a], box[a + 2]), max(box[a], box[a + 2])
        half, mid = max((hi - lo) / 2.0, 0.5 * least / size), (lo + hi) / 2.0
        mid = min(max(mid, half), 1.0 - half) if half < 0.5 else 0.5
        out[a], out[a + 2] = (lo, hi) if (hi - lo) * size >= least else (mid - half, mid + half)
    return tuple(out)


def mask_at(m, x, y):
    """Is the spot (x, y: page fractions) in the mask?"""
    H, W = m.shape[:2]
    return bool(m[min(max(int(y * H), 0), H - 1), min(max(int(x * W), 0), W - 1)])


def edit_covers(e, x, y, shape):
    """v0.37.54: is the spot (x, y: page fractions) in the area this hand edit was made on? (Why? compared the spot in pixels with boxes in page fractions,
    so it never found the fix and said 'a hand fix'.)"""
    if e.get("whole"):
        return True
    if e.get("poly"):
        H, W = shape[:2]
        m = cc.poly_mask(shape, e["poly"])
        return bool(m[min(max(int(y * H), 0), H - 1), min(max(int(x * W), 0), W - 1)])
    if e.get("pts"):
        a = float(shape[0]) / max(shape[1], 1)                      # (the brush width is a share of the page's width)
        ps = [(float(p[0]), float(p[1]) * a) for p in e["pts"]]
        q, r = (x, y * a), 0.5 * float(e.get("width", 0.0))
        for p1, p2 in zip(ps, ps[1:] or ps):
            dx, dy = p2[0] - p1[0], p2[1] - p1[1]
            t = min(max(((q[0] - p1[0]) * dx + (q[1] - p1[1]) * dy) / max(dx * dx + dy * dy, 1e-12), 0.0), 1.0)
            if math.hypot(q[0] - p1[0] - t * dx, q[1] - p1[1] - t * dy) <= r:
                return True
        return False
    b = e.get("box")
    return bool(b and len(b) == 4 and b[0] <= x <= b[2] and b[1] <= y <= b[3])


def edit_applied(e):
    """True when a recorded hand edit is part of the page now (not switched off in the Changes list, not left out by a margin that leaves nothing to cut)."""
    return e.get("enabled", True) is not False and not e.get("skipped")


def edit_label(e):
    """One short line naming a recorded hand edit and roughly where on the page it was made (with a note when it is switched off)."""
    lab = _edit_label(e)
    if e.get("pad"):
        lab += " (margin %+d px)" % int(e["pad"])
    if e.get("enabled", True) is False:
        lab += " [off]"
    elif e.get("skipped"):
        lab += " [not applied now]"
    return lab


def _edit_label(e):
    k = e["kind"]
    if k in GEOM_KINDS:
        return ("Page %s" % geometry_text(e))[:70]
    if k == "setblack" and e.get("pt"):
        e = dict(e, box=(e["pt"][0], e["pt"][1], e["pt"][0], e["pt"][1]))
    if e.get("poly"):                                         # v0.36.83: a free-form outline: its middle (v0.37.27: or Fill area's)
        cx, cy = cc.poly_centre(e["poly"])
    elif k in ("repair", "pencil", "eraser") and e.get("pts"):
        cx, cy = e["pts"][0]
    else:
        b = e.get("box") or (0.5, 0.5, 0.5, 0.5)
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    where = "%s %s" % ("top" if cy < 0.34 else ("bottom" if cy > 0.66 else "middle"),
                       "left" if cx < 0.34 else ("right" if cx > 0.66 else "centre"))
    what = {"fix": "Stain fixed", "text": "Text box cleaned", "bold": "Lettering made bolder", "colour": "Colour strengthened", "recover": "Faded colour recovered", "keepcol": "Colour kept", "specks": "Specks removed", "spots": "Spots removed",
            "repair": "Tear / crease repaired", "redraw": "Lettering redrawn", "keep": "Reverted", "eraser": "Erased to paper",
            "pencil": "Pencil, texture" if e.get("src") or e.get("tex") else "Pencil, %s" % ("#%02X%02X%02X" % tuple(e["rgb"][:3]) if e.get("rgb") else "colour"),
            "tape": "Tape smudge removed", "pen": "Pen / pencil mark removed", "untint": "Tint put back" if e.get("back") else "Tint %s taken out" % ("#%02X%02X%02X" % tuple(e["rgb"][:3]) if e.get("rgb") else ""), "whitedots": "White dots filled", "setblack": "True black set",
            "tone": "Contrast %+d / light %+d" % (int(e.get("contrast", 0)), int(e.get("light", 0)))}.get(k, k)
    if k in ("tone", "untint") and e.get("whole"):
        return what + " - whole page"
    if k == "redraw":
        first = (e.get("text") or "").strip().splitlines()[:1]
        what += (" (" + first[0][:18] + ("..." if len(first[0]) > 18 else "") + ")") if first else ""
    return "%s - %s" % (what, where)

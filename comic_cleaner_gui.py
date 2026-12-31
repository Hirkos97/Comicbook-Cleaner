#!/usr/bin/env python3
"""
Comic Page Cleaner (GUI)

Pick a folder of comic page images. Pages are cleaned one at a time; for each
page you see the ORIGINAL and the CLEANED result side by side and decide whether
to save it. Originals are never modified - accepted pages are written to a
separate output folder.

Built on comic_cleaner.py (same folder).
"""
from __future__ import annotations

import concurrent.futures
import functools
import heapq
import json
import math
import multiprocessing
import os
import pickle
import sys
import queue
import shutil
import tempfile
import time
import re
import threading
import traceback
import types
import zipfile
from dataclasses import asdict, fields as dc_fields, replace
from pathlib import Path

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps, ImageTk

import comic_cleaner as cc
import restoration_session as rs

try:                                          # optional: drop folders / images onto the window
    from tkinterdnd2 import DND_FILES, TkinterDnD
    _TkBase = TkinterDnD.Tk
except Exception:
    DND_FILES, TkinterDnD, _TkBase = None, None, tk.Tk


# Controls that use a key themselves. A window-wide shortcut stands aside for them (see App._hotkey).
_TEXT_OWNERS = (tk.Entry, ttk.Entry, tk.Text, ttk.Combobox)      # every key
_PRESS_OWNERS = (ttk.Button, ttk.Checkbutton)                      # Space presses them
_SLIDE_OWNERS = (ttk.Scale,)                                       # arrow keys, Home and End move them


def _edits_file() -> Path:
    return cc.config_path().parent / "hand_edits.json"


def load_edits() -> dict:
    """Hand edits of pages not yet saved, kept between sessions: {original path: [edit, ...]}. v0.37.35 (harden): a damaged file is kept
    aside as hand_edits.damaged-<time>.json (not written over by the next save), so nothing in it is lost for good."""
    f = _edits_file()
    try:
        with open(f, "r", encoding="utf-8") as fh:
            d = json.load(fh)
        return d if isinstance(d, dict) else {}
    except FileNotFoundError:
        return {}
    except Exception:
        try:
            if f.exists() and f.stat().st_size:
                os.replace(f, f.with_name("hand_edits.damaged-%s.json" % time.strftime("%Y%m%d-%H%M%S")))
                log_error("hand_edits.json could not be read; kept as %s" % f.with_name("hand_edits.damaged-*.json").name)
        except Exception:
            pass
        return {}


def save_edits(db: dict) -> None:
    try:
        cc.write_json_atomic(_edits_file(), db)
    except Exception:
        pass

APP_NAME = "Comic Page Cleaner"
EDGE_LABELS = {"pad": "Nothing cut off (trim blank edges)", "crop": "Crop the corners", "same": "Keep the page size"}
EDGE_VALUES = {v: k for k, v in EDGE_LABELS.items()}
FMT_LABELS = {"webp": "WebP (small files)", "webp-lossless": "WebP (lossless)", "png": "PNG (exact, large)", "jpg": "JPG",
              "same": "Same as the original"}                         # what the "Save as" list shows; the saved setting keeps the short name
FMT_VALUES = {v: k for k, v in FMT_LABELS.items()}
FOLDER_WELCOME = "Choose a folder or images to begin"
APP_TITLE = "%s v%s" % (APP_NAME, cc.__version__)
UPDATE_REPO = "Hirkos97/Comicbook-Cleaner"     # where new versions are published (GitHub Releases)


def update_token():
    """The read-only GitHub token shared by Hirkos97's apps (the repository is private): one line in
    %APPDATA%\\Hirkos97\\github_token.txt. Empty when there is none."""
    try:
        path = Path(os.environ.get("APPDATA") or Path.home()) / "Hirkos97" / "github_token.txt"
        return path.read_text(encoding="utf-8-sig").strip().splitlines()[0].strip() if path.exists() else ""
    except (OSError, IndexError, UnicodeError):
        return ""


def version_tuple(v):
    """'v0.36.68' -> (0, 36, 68); anything that is not a version -> ()."""
    m = re.fullmatch(r"[vV]?(\d+(?:\.\d+)*)", str(v).strip())
    return tuple(int(x) for x in m[1].split(".")) if m else ()


def latest_release(current, token, opener=None):
    """Asks GitHub for the newest release. Returns (version, web page) when it is newer than `current`, else None.
    Never raises: offline, no token, a private repository without a token, or a bad answer all give None."""
    import urllib.request
    try:
        req = urllib.request.Request("https://api.github.com/repos/%s/releases/latest" % UPDATE_REPO,
                                     headers={"Accept": "application/vnd.github+json", "User-Agent": "ComicPageCleaner"})
        if token:
            req.add_header("Authorization", "Bearer " + token)
        with (opener or urllib.request.urlopen)(req, timeout=10) as r:
            info = json.loads(r.read().decode("utf-8"))
        tag, url = str(info.get("tag_name", "")), str(info.get("html_url", ""))
        new, have = version_tuple(tag), version_tuple(current)
        if new and have and new > have and url.startswith("https://github.com/"):
            return tag.lstrip("vV"), url
    except Exception:
        pass
    return None
PROCESS_TEXT, STOP_BATCH_TEXT = "Process images", "Stop processing"
KEPT_GB, KEPT_FREE_GB = 4.0, 5.0   # v0.37.52: the pictures the fix tools need, kept in the temporary folder: at most this much, and never the disk's last 5 GB
CONV_AHEAD = 4                 # v0.37.13: converted pages handed to the saver at a time (the rest wait in the queue, so Pause / Stop can hold them)
QUICK_AHEAD = 3                # v0.37.51: of the JPG pages that are saved quickly (cc.jpeg_to_webp): this many for each writer, so none runs dry
FOLLOW_EVERY = 1.0             # v0.37.51: while converting, a new page comes into the big picture at most this often (seconds; pages come several a second),
FOLLOW_SHARE = 0.15            # ... and showing them takes at most this share of the window's time
CONV_ISSUE_TEXT, CONV_EVERY_TEXT = "Convert issue", "Convert all issues"   # v0.37.5 ('allow convert all for that issue (all images in that particular folder)')
CONV_TEXT, CONV_ALL_TEXT = "Convert only", "Convert all"
CLEAN_ISSUE_TEXT = "Clean issue"   # v0.37.52 ('We have convert issue but not clean issue')
SLOT_W = 13          # v0.37.42 ('The THIS PAGE box changes the words inside so the approve button constantly shifts'): every button of THIS PAGE
#                      is this wide (characters) and the row always has the same slots, so a button never moves when the words change   # (v0.36.99: the owner's words again - 'I am not seeing where to do a convert only'; 0.36.94-98 said "Keep original")
FINAL_TEXT, FINAL_AUTO_TEXT = "Save unsaved pages", "Finalize when done"
# v0.36.84: review as you go. Start cleaning saves the Convert only pages first, then cleans one page at a time for you to look at; Enter saves it to the output
# folder at once and goes on (the next page is already being cleaned). Clean all remaining cleans and saves every page not saved yet, at once (v0.36.91).
CLEAN_ON_OPEN = False      # v0.37.5 ('Images are cleaned before I can tell it to clean or convert ... only clean when a clean remaining is selected' - the owner chose
                           # 'Only Finish remaining'): opening a page shows its original; nothing is cleaned on opening it or ahead of it; Enter on such a page moves on.
                           # A cleaned page is still cleaned again when one of its steps is changed (else the change could not be seen). True = the 0.36.84-0.37.4 way.
START_TEXT, CLEAN_ALL_TEXT, SAVE_NEXT_TEXT = "Next unsaved", "Clean all", "Push to Completed  (Enter)"   # (v0.37.56: beside "Convert all"; was "Process remaining images"; v0.36.92: was "Clean all remaining";
#  v0.37.36: Save & next is Push to Completed - the page belt: Return to Queue (left), Push to Completed (right); only Push saves)
PULL_QUEUE_TEXT, PUSH_DONE_TEXT = "Return to Queue", "Push to Completed"   # v0.37.36: the buttons beside the picture (were Next / Back); the owner:
# 'when I click an image from the completed, it moves back into the large picture ... the button on the right should be move to completed so that
# once the edits are made, it can be moved back' - so a COMPLETED page comes back by a click (or the Left arrow key), and Push sends it back;
# then 'Should it be that you click an image in the scroll... it moves to the picture... then the button is return to queue?' - both buttons say
# where the page on screen GOES (left: back to the queue, unsaved; right: into COMPLETED, saved) and the next page waiting comes in; a click
# on any page in QUEUE or COMPLETED brings that page in
PAGE_MENU_TEXT, MORE_MENU_TEXT = "Page", "More"         # v0.37.36: the page's rare choices / the book's (Start over is in More)
WAITING_TEXT = "Not processed yet. Nothing runs until you click Process."
AWAKE_EVERY = 5000           # v0.37.54: how often (ms) the window looks whether the computer must stay awake
SMALLEST_BOX = 26            # v0.37.54: px of the page: a box dragged smaller than this is widened to it (the largest least-size any fix tool has is 24)
WORK_PREFIX, WORK_LOCK = "ComicPageCleaner_work_", "in_use.lock"
BRUSH_W = 0.0035        # repair brush width, as a fraction of the page width
FIX_OFF_TEXT, FIX_ON_TEXT = "Fix stain on art  (X)", "Fixing stain on art - click to stop  (X)"
KEEP_OFF_TEXT, KEEP_ON_TEXT = "Revert  (R)", "Reverting - click to stop  (R)"
TEXT_OFF_TEXT, TEXT_ON_TEXT = "Clean text box  (T)", "Cleaning a text box - click to stop  (T)"
TEXT_HINT = ("Clean text box: drag a box round a caption or balloon with smudges or ghost text behind the lettering. "
             "Smudges and ghost text behind the letters are lifted, and soft or faint letters are sharpened and darkened "
             "(wording unchanged). Z undoes. Right-drag pans.")
COLOUR_OFF_TEXT, COLOUR_ON_TEXT = "Strengthen colour  (C)", "Strengthening colour - click to stop  (C)"
COLOUR_HINT = ("Strengthen colour: drag a box round pale colour (skin, sky). What cleaning took off compared with the original is put back, "
               "and the colour is then made clearly stronger (the Strength slider sets how much). Paper, white, black ink and linework "
               "are left alone, and colours stop short of clipping. Z undoes, V compares. Right-drag pans.")
RECOVER_OFF_TEXT, RECOVER_ON_TEXT = "Recover faded colour  (E)", "Recovering faded colour - click to stop  (E)"
RECOVER_HINT = ("Recover faded colour: drag a box round a washed-out area or panel. Its colour is raised toward how rich the same "
                "colour is elsewhere on this page; paper, highlights, black ink and linework are left alone and lightness is not changed. "
                "Colour only - nothing is drawn. The Strength slider sets how far; drag again to go further. Z undoes, V compares. Right-drag pans.")
KEEPCOL_OFF_TEXT, KEEPCOL_ON_TEXT = "Keep colour  (N)", "Keeping colour - click to stop  (N)"
KEEPCOL_HINT = ("Keep colour: a dark area that should keep its own colour (a navy jacket turned black) - drag a box round it, paint over it (Brush), "
                "or click inside it (Fill area: up to its black outline, like Add colour). There Deep black ink is undone, so it shows the colour it had "
                "before that step; nothing else changes. Z undoes, V compares. H or right-drag moves the picture.")
SPECKS_OFF_TEXT, SPECKS_ON_TEXT = "Spots  (D)", "Removing spots - click to stop  (D)"   # v0.36.98: Specks and White dots are one tool
SPECKS_HINT = ("Spots: drag a box, paint, or click inside an area (Fill area). Dust specks (dark or light) in flat colour or on blank paper are filled in from "
               "around them, and white dots inside coloured print take that colour - a white gap between a black line and its colour too. "
               "Lettering, eye whites inside their outline, lines and halftone are left alone. Strength: higher takes bigger and fainter spots. "
               "Z undoes, V compares. Right-drag pans.")
REPAIR_OFF_TEXT, REPAIR_ON_TEXT = "Repair tear / crease  (B)", "Repairing - click to stop  (B)"
REPAIR_HINT = ("Repair tear / crease: paint along the crease, scratch or tear line. Only the painted pixels are replaced, filled in "
               "from the colours and lines right around them - nothing new is drawn. Z undoes. Right-drag pans.")
PEN_OFF_TEXT, PEN_ON_TEXT = "Pen / pencil mark  (K)", "Removing pen marks - click to stop  (K)"      # v0.37.37
PEN_HINT = ("Pen / pencil mark: drag a box round handwriting or a scribble (with a little room round it), or click inside an area. The thin "
            "lines that are darker or greyer than the printed colour round them are found and filled in from that colour. Printed black lines "
            "and lettering stay, and a line that runs into black or goes on past the box is taken for printed art. For a mark that touches a "
            "black line, paint over it with the Brush. Sensitivity: higher takes fainter marks. Z undoes, V compares. Right-drag pans.")
PENCIL_OFF_TEXT, PENCIL_ON_TEXT = "Pencil  (I)", "Pencil on - click to stop  (I)"
PENCIL_HINT = ("Pencil: Alt + click a spot on the cleaned page to take its colour (or use Pick colour), then paint. Flat colour paints that colour; "
               "Texture (U) copies the page from the picked spot as you paint, printing dots and all, so bigger fills blend in. "
               "'Leave black lines alone' keeps the linework under your paint. [ and ] change the brush size. Z undoes. Right-drag pans.")
PROTECT_HINT = ("Protect: mark a face, a title or anything else that no fix tool may change (striped green while a tool is on). Click inside a protected area to take it "
                "off. Press the button again to go on with the tool you had.")      # v0.37.62
TINT_OFF_TEXT, TINT_ON_TEXT = "Remove tint  (R)", "Removing a tint - click to stop  (R)"      # v0.37.60
TINT_HINT = ("Remove tint: drag a box over the tint (or brush, or click inside an area). The tint that covers most of it goes, nothing else. To name the colour yourself: Alt + click it, or type its code. "
             "'Keep strong colour' leaves printed colour that is clearly stronger than the tint. Put back: mark where it took too much. Z undoes, V compares.")
ERASER_OFF_TEXT, ERASER_ON_TEXT = "Eraser  (O)", "Eraser on - click to stop  (O)"
ERASER_HINT = ("Eraser: rub out smudges and marks on the paper. The rubbed pixels take the cleaned paper colour from right around them. "
               "With 'Leave black lines alone' on, black linework and printed colour are kept, so only the smudge goes. "
               "[ and ] change the brush size. Z undoes. Right-drag pans.")
PAINTABLE = {"fix": "fix", "specks": "spots", "tape": "tape", "pen": "pen", "colour": "colour", "recover": "recover", "keepcol": "keepcol", "dots": "whitedots", "bold": "bold", "tint": "untint", "protect": "protect"}
"""v0.36.79: the box tools that can also be painted on with the brush (Mark with: Box / Brush), and the edit kind each records."""
PAINT_KINDS = set(PAINTABLE.values())
PAINT_UNGUARDED = {"keepcol", "protect"}       # Keep colour brings back dark colour that turned black: 'Leave black lines alone' would keep exactly that out
PAINT_RING = "#5ac8fa"              # the brush circle while a box tool is painted


PAINT_BANNER = "paint over the area (Shift + click: a straight line)"
TOOL_BANNER = {"pencil": "Alt + click to pick a colour, then paint", "eraser": "rub over smudges on the paper", "fix": "mark the stain (Alt + click a clean spot to pick the colour)",
               "text": "drag a box round the caption", "keep": "drag a box to undo a hand fix / show the original",
               "colour": "drag a box round pale colour", "recover": "drag a box round the washed-out area", "keepcol": "drag a box round the dark colour that turned black", "specks": "drag a box round the dust and white dots",
               "repair": "paint along the tear or crease", "redraw": "drag a box round the caption, then type its words",
               "tape": "drag a box just round the smudge", "pen": "drag a box round the pen or pencil mark", "dots": "drag a box round the area with white dots",
               "black": "click a spot that should be true black", "bold": "drag a box round the lettering to make bolder", "tint": "mark the tint; it goes, nothing else", "protect": "mark what no tool may change"}
TONE_OFF_TEXT, TONE_ON_TEXT = "Contrast / light  (Q)", "Contrast / light on - click to stop  (Q)"
TONE_HINT = ("Contrast / light: set Contrast and Light in the row under the tools, then drag a box or click inside an area (or press Apply to whole "
             "page). Contrast deepens the darks and cleans the lights (or the reverse); Light makes it lighter or darker. The paper stays paper colour "
             "and black stays black. Z undoes, V compares. Right-drag pans.")
TOOL_BANNER["tone"] = "set Contrast / Light, then drag a box or click inside an area"

# v0.36.83 ('Have a toggle to turn on remove stain and then a dial or push level to select the intensity. The area would be selected either as a
# pencil, box, or free-form selector'): the toolbar shows six groups; the row under it the tools of the group that is on (each keeps its key)
TOOL_GROUPS = (("clean", "Clean", "fix_stain"), ("repair", "Repair", "repair"), ("colour", "Colour", "colour"),
               ("letter", "Letters", "clean_text"), ("shape", "Shape", "trim"))   # (v0.37.22: 'Letters' - 'Lettering' was cut off; v0.37.25: Revert gone)
GROUP_TIPS = {"clean": "Clean: dirt on the page - Stain (X), Spots (D or H), Eraser (O), Remove tint (R)",
              "repair": "Repair: damage to the paper - Tear / crease (B), Tape smudge (G), Pen / pencil mark (K); Typing put over the scan",
              "colour": "Colour: Strengthen (C), Recover faded (E), Keep colour (N), True black (P), Add colour (I), Contrast / light (Q)",
              "letter": "Lettering: Clean text (T), Bold text (J), Redraw (W)", "shape": "Shape: Trim / rotate (M) - opens its window",
              "revert": "Revert (R): undo hand fixes in an area, or show the original scan there"}
GROUP_TOOLS = {"clean": (("fix", "Stain", "X"), ("specks", "Spots", "D"), ("eraser", "Eraser", "O"), ("tint", "Remove tint", "R")),   # v0.37.60: Remove tint; v0.36.98: Specks + White dots = Spots (H opens it too)
               "repair": (("repair", "Tear / crease", "B"), ("tape", "Tape smudge", "G"), ("pen", "Pen / pencil", "K"), ("typing", "Typing...", "")),   # (v0.37.47: Typing opens its own window)
               "colour": (("colour", "Strengthen", "C"), ("recover", "Recover faded", "E"), ("keepcol", "Keep colour", "N"),
                          ("black", "True black", "P"), ("pencil", "Add colour", "I"), ("tone", "Contrast / light", "Q")),
               "letter": (("text", "Clean text", "T"), ("bold", "Bold text", "J"), ("redraw", "Redraw", "W")),   # (v0.37.25: Bold text)
               "shape": (("trim", "Trim / rotate", "M"),),
               }   # (v0.37.25: 'Let's get rid of Revert (R), it seems redundant' - Undo fix and Reset page remain; old Revert edits still replay)
TOOL_GROUP = {t: g for g, ts in GROUP_TOOLS.items() for t, _l, _k in ts}
TOOL_LABEL = {t: l for ts in GROUP_TOOLS.values() for t, l, _k in ts}
TOOL_LABEL["protect"] = "Protect"
_ALL_MODES = ("brush", "box", "fill")              # v0.37.27: Fill area (click inside an area) replaces Free-form ("lasso")
TOOL_MODES = {"fix": _ALL_MODES, "specks": _ALL_MODES, "dots": _ALL_MODES, "eraser": ("brush", "fill"), "repair": ("brush", "fill"), "tape": _ALL_MODES,
              "pen": _ALL_MODES,
              "colour": _ALL_MODES, "recover": _ALL_MODES, "keepcol": _ALL_MODES, "black": (), "pencil": _ALL_MODES, "tone": ("box", "fill"),
              "text": ("box", "fill"), "redraw": ("box",), "keep": ("box", "fill"), "bold": _ALL_MODES, "tint": _ALL_MODES, "protect": _ALL_MODES}
"""v0.36.83: how each tool can be told where to work (Select with). True black is a click; it has none."""
STRENGTH_UI = {"fix": (10, 100, "strength"), "keepcol": (10, 100, "strength"), "black": (10, 100, "strength"), "text": (10, 100, "strength"),
               "pencil": (10, 100, "coverage"), "colour": (30, 170, "strength"), "recover": (30, 170, "strength"),
               "specks": (30, 300, "sensitivity"), "dots": (30, 300, "sensitivity"), "tape": (30, 300, "sensitivity"),
               "repair": (30, 300, "sensitivity"), "pen": (30, 300, "sensitivity"), "bold": (30, 170, "strength"), "tint": (10, 100, "strength")}
"""v0.36.83: the toolbar's Strength per tool (%, 100 = as the tool worked before): how much of its result is kept, the colour lift, or how faint /
big a mark still counts. Tools not listed have none."""
def card_rows_for(cur, mode):
    """v0.37.36 (design review: 'rows that don't apply are hidden'): which lines of the FIX TOOLS card show for the tool that is on - 0 the groups
    (always), 'sub' the group's tools, 1 Select with, 2 Strength (only a tool that has one), 3 Brush size / Colour match (only while Brush or
    Fill area is chosen). No tool on: the groups only."""
    on = bool(cur)
    return {0: True, "sub": on and cur != "protect", 1: on, 2: on and cur in STRENGTH_UI, 3: on and mode in ("brush", "fill")}


def mark_choices_for(cur):
    """v0.37.36: what Select with shows for a tool - only the ways it takes, in the order Brush, Box, Fill area, then Move (which works with every
    tool) last; a tool with no way to select (True black: a click; Trim / rotate: its own window) shows 'none' in their place."""
    if not cur:
        return []
    ways = [m for m in ("brush", "box", "fill") if m in TOOL_MODES.get(cur, ())]
    return (ways or ["none"]) + ["move"]


BLEND_KINDS = {"fix": "fix", "keepcol": "keepcol", "setblack": "black", "text": "text"}   # edit kind -> the tool whose Strength keeps that share of its result
SUB_HINT = {"fix": "the stain is replaced with the clean colour of the same ink found next to it; lines stay. Wrong colour, or a patch that is too pale: Alt + click a clean spot.",
            "specks": "dust specks (dark or light) are filled in from around them, and white dots or gaps inside coloured print take that colour - a white gap "
                      "between a black line and its colour too. Lettering, eye whites inside their outline, linework and halftone stay.",
            "dots": "tiny white dots inside coloured print are filled with the colour around them.",
            "eraser": "marks on the bare paper go back to paper colour; lines and printed colour stay.",
            "protect": "no fix tool changes what you mark (a face, a title). Click inside a protected area to take it off. Cleaning, Trim and Reset page are not held back.",
            "tint": "the tint that covers most of your mark is taken out; other colours and black stay. To choose it yourself: Pick, or type its code. Put back brings back what it took too much of.",
            "repair": "Brush: only what you paint is filled in from its surroundings. Fill area: the crease or tear lines inside the area clicked are found and filled.",
            "tape": "the brown / yellow stain is found and rebuilt from the clean art around it, printing dots included; lines that cross it stay.",
            "pen": "handwriting and scribbles are found and filled in from the printed colour round them; printed lines and lettering stay.",
            "colour": "pale colour is made clearly stronger; paper, black ink and lines stay.",
            "recover": "washed-out colour is raised toward the same colour elsewhere on the page.",
            "keepcol": "a dark area that turned black gets its colour back (a navy jacket).",
            "black": "click a spot that should be pure black (a grey black is deepened, dark blue / brown ink turned black).",
            "pencil": "Alt + click a colour on the page, then paint it in, or drag a box / click inside an area to fill it. Texture copies the printing dots.",
            "tone": "set Contrast and Light, then drag a box or click inside an area, or press Apply to whole page.",
            "text": "the lettering inside is cleaned; the words are not changed.",
            "bold": "the letters inside are made darker and a little thicker; balloon outlines, frames and drawn art stay as they are.",
            "redraw": "drag a box round a damaged caption, then type its words.",
            "keep": "hand fixes inside are undone (or the original scan is shown there)."}
LASSO_BANNER = "draw round the area - a rough outline is fine, nothing outside it changes"
FILL_BANNER = "click - it works inside the blue area"   # v0.37.27
MOVE_BANNER = "Move: drag to move the picture (H to work again)"   # v0.37.29
WHY_BANNER = "Why? click a spot to see what changed it (Y to stop)"   # v0.37.31
WHY_HINT = ("Why? (Y): click any spot on the cleaned page to see which cleaning steps changed it, how much and which way (lighter, darker, colour), "
            "and whether a hand fix did. Nothing on the page changes. Y again, or any tool, to stop.")
LOOK_HINT = ("Move (H): look round the page without changing it - drag moves the zoomed picture, the wheel or a click zooms in, right-click "
             "zooms out; no tool works while it is on. Click it (or H) again, or pick a tool, to fix again.")   # v0.37.42
MOVE_HINT = ("Move (H): the tool stays chosen, but dragging only moves the zoomed picture and nothing on the page changes. Click zooms in, "
             "right-click zooms out. Press H again, or pick Brush, Box or Fill area, to work with the tool again. (Dragging with the right "
             "button moves the picture with any tool, too.)")
HINT_WRAP_TALL = 300          # v0.37.27: the tool's hint in the tall FIX TOOLS card wraps at this (px)
MATCH_RANGE = (4.0, 40.0)     # v0.37.27: the Colour match slider (Fill area): how different a colour may be and still be the same area (Lab units)
BLACK_OFF_TEXT, BLACK_ON_TEXT = "Set true black  (P)", "Setting true black - click to stop  (P)"

BLACK_HINT = ("Set true black: click a spot that should be pure black. If it reads dark grey, the page's darks are moved so it becomes black "
              "(paper, highlights and light colours are not touched, and the shift is limited so shadows are not crushed). If it is a dark BLUE, "
              "purple or brown that should be black ink, that ink - the connected area of the same hue, as dark or darker - is turned black. "
              "A spot that is not dark is refused. You can also drag a small box. Z undoes, V compares. Right-drag pans.")
TRIM_HINT = ("Trim / rotate: cut a strip off any side (left, top, right, bottom) and straighten or turn the page. Z undoes.")
TAPE_OFF_TEXT, TAPE_ON_TEXT = "Remove tape smudge  (G)", "Removing tape smudge - click to stop  (G)"
TAPE_HINT = ("Remove tape smudge: drag a box just round the smudge, with a little clean art around it. The brown / yellow stain is found "
             "and rebuilt from the clean artwork or paper next to it (halftone dots included); ink lines that cross it stay. It never "
             "copies from the smudge, ink or a different colour. Z undoes, V compares. Right-drag pans.")
DOTS_OFF_TEXT, DOTS_ON_TEXT = "Fill white dots", "Filling white dots - click to stop"   # (v0.37.29: H is Move)
DOTS_HINT = ("Fill white dots: drag a box round the area. Tiny stray white dots completely surrounded by coloured print are filled with "
             "that colour. Highlights, balloons, lettering, dots beside black ink, halftone / texture and page margins are left alone. "
             "Z undoes, V compares. Right-drag pans.")
REDRAW_OFF_TEXT, REDRAW_ON_TEXT = "Redraw lettering  (W)", "Redrawing lettering - click to stop  (W)"
BOLD_OFF_TEXT, BOLD_ON_TEXT = "Bold text  (J)", "Making text bolder - click to stop  (J)"
BOLD_HINT = ("Bold text: drag a box (or paint, or click inside a balloon) round faint or thin lettering. The letters are made darker and a little thicker; only "
             "letters in rows on a light ground count, so balloon outlines, panel frames and drawn art are left as they are. The Strength "
             "slider sets how much. Z undoes, Reset page takes every hand fix off. Right-drag pans.")
REDRAW_HINT = ("Redraw lettering: drag a box round the caption, then type its words as they should read (one line per line). "
               "Lines that already match are kept as scanned; a line with missing letters is redrawn from the letters of this "
               "same page. Z undoes. Right-drag pans.")
KEEP_HINT = ("Revert: drag a box. Where you made a hand fix it goes back to the automatic cleaning; where you did not, "
             "the ORIGINAL scan shows again (for art that cleaning lightened or changed). Z undoes. Right-drag pans.")
FIX_HINT = ("Fix a stain: drag a box round the stain - the clean colour is found automatically. "
            "If it is wrong, click (brush or Fill area: Alt + click) a spot that has the correct colour. Right-drag pans.")
MAX_PREVIEW_ZOOM = 8.0
ZOOM_HINT = ("Click the picture to zoom in on that spot, right-click to zoom out (F shows the whole page). "
             "Scroll wheel zooms too, drag pans (both views stay in sync).")
ZOOM_STEP = 2.0          # one click / key press zooms in or out by this factor (steps back to "whole page" at either end)
CLICK_SLOP = 4           # a press that moves less than this many pixels is a click, not a pan
TUNE_TIP = "  [Mouse wheel or Shift+click: stronger by 10%.  Ctrl+click: weaker by 10%.]"
RECOVER_DEFAULT = 1.5    # Strength slider start for Strengthen / Recover colour (0.5 = gentle ... 2.5 = strongest)
STRENGTH_MIN, STRENGTH_MAX = 0.5, 2.5

# Dark theme: black background, white text.
BG, PANEL, FG, MUTED = "#000000", "#141414", "#ffffff", "#b4b4b4"
LINE, ACCENT, BTN, BTN_HOT, OFF = "#3a3a3a", "#2f81f7", "#1f1f1f", "#343434", "#6b6b6b"
TAGS = {"on": "#5fd37a", "off": "#a0a0a0", "warn": "#ffb454", "run": "#6cb2ff"}
VIEW_BG = "#c8c8c8"          # light grey behind the page images: black borders and other flaws stand out
FIT_MARGIN = 14              # v0.37.0 ('Add a gray box behind the large image to better see edges needing cleaning'): grey shown round a fitted page (px)
FONT, FONT_B = ("Segoe UI", 10), ("Segoe UI", 10, "bold")
# 0.36.25 (interface review), all measured against the black window: SELECT is the fill behind white text on a lit tool or a pressed button
# (4.6:1; ACCENT gave 3.8:1), EDGE outlines buttons and boxes (4.1:1; LINE gave 1.9:1), DISABLED_FG is greyed text (5.5:1 on a disabled
# button; OFF gave 3.5:1), FOCUS is the outline that shows which control the keyboard is on (it used to be hidden).
SELECT, EDGE, DISABLED_FG, FOCUS = "#1f6feb", "#6e6e6e", "#8c8c8c", "#ffd60a"


def apply_dark_theme(root):
    """Black interface with white characters (ttk 'clam' theme restyled; system dialogs stay native)."""
    root.configure(bg=BG)
    st = ttk.Style(root)
    try:
        st.theme_use("clam")
    except tk.TclError:
        pass
    st.configure(".", background=BG, foreground=FG, fieldbackground=PANEL, bordercolor=LINE, lightcolor=BG,
                 darkcolor=BG, troughcolor=PANEL, focuscolor=FOCUS, insertcolor=FG, font=FONT)
    st.map(".", foreground=[("disabled", DISABLED_FG)])
    st.configure("TButton", background=BTN, foreground=FG, bordercolor=EDGE, padding=(10, 4))
    for sb_ in ("TScrollbar", "Vertical.TScrollbar", "Horizontal.TScrollbar"):      # v0.37.53: a bar with nothing to scroll turned white
        st.map(sb_, background=[("disabled", BG)], arrowcolor=[("disabled", BG)], bordercolor=[("disabled", BG)], lightcolor=[("disabled", BG)], darkcolor=[("disabled", BG)])
    st.map("TButton", background=[("disabled", PANEL), ("pressed", SELECT), ("active", BTN_HOT)])
    # v0.37.2 (design review: one meaning per colour): green = go / save (Main: Finish remaining images, Clean now; Save: Save & next), blue = what is
    # selected or on (Sel: the view in use; Toolbutton when selected), red = Stop and flagged pages
    st.configure("Main.TButton", background="#2f7d52", foreground=FG, bordercolor="#2f7d52", padding=(10, 4))     # the main go button (v0.36.71; green 0.37.2)
    st.map("Main.TButton", background=[("disabled", PANEL), ("pressed", "#25643f"), ("active", "#3a9563")])
    st.configure("Book.TButton", background="#10203c", foreground="#dfe9ff", bordercolor="#2f6fe8", padding=(10, 4))   # v0.37.36: Clean all
    st.map("Book.TButton", background=[("disabled", PANEL), ("pressed", "#0c1830"), ("active", "#1a2f55")])          # (blue: only Push to Completed is green)
    st.configure("Sel.TButton", background=SELECT, foreground=FG, bordercolor=SELECT, padding=(10, 4))             # v0.37.2: a choice that is on (View)
    st.map("Sel.TButton", background=[("disabled", PANEL), ("pressed", BTN_HOT), ("active", ACCENT)])
    st.configure("Save.TButton", background="#2f7d52", foreground=FG, bordercolor="#2f7d52", padding=(10, 4))      # v0.36.94: Save & next (green)
    st.map("Save.TButton", background=[("disabled", PANEL), ("pressed", "#25643f"), ("active", "#3a9563")])
    st.configure("Stop.TButton", background=BTN, foreground="#ff8a80", bordercolor="#8a3b36", padding=(10, 4))     # v0.36.94: Stop (red text)
    st.map("Stop.TButton", background=[("disabled", PANEL), ("active", BTN_HOT)])
    st.configure("TMenubutton", background=BTN, foreground=FG, bordercolor=EDGE, arrowcolor=FG, padding=(8, 4))
    st.map("TMenubutton", background=[("disabled", PANEL), ("active", BTN_HOT)])
    st.configure("Toolbutton", background=BTN, foreground=FG, bordercolor=EDGE, padding=(8, 2))
    st.map("Toolbutton", background=[("disabled", PANEL), ("selected", SELECT), ("active", BTN_HOT)])   # (v0.37.2: a greyed choice is never lit blue)
    st.configure("TCheckbutton", background=BG, indicatorbackground=PANEL, indicatorforeground=FG)
    st.map("TCheckbutton", background=[("active", BG)],
           indicatorbackground=[("selected", SELECT), ("disabled", PANEL)])
    st.configure("TCombobox", fieldbackground=PANEL, background=BTN, foreground=FG, arrowcolor=FG, bordercolor=EDGE)
    st.map("TCombobox", fieldbackground=[("readonly", PANEL)], foreground=[("readonly", FG)],
           background=[("active", BTN_HOT)])
    st.configure("TEntry", fieldbackground=PANEL, foreground=FG, bordercolor=EDGE)
    st.configure("Horizontal.TScale", background=BTN_HOT, troughcolor=PANEL)
    st.configure("Horizontal.TProgressbar", background=ACCENT, troughcolor=PANEL, bordercolor=LINE)
    st.configure("TSeparator", background=LINE)
    st.configure("TPanedwindow", background=LINE)
    for opt, val in (("background", PANEL), ("foreground", FG), ("selectBackground", SELECT), ("selectForeground", FG)):
        root.option_add("*TCombobox*Listbox." + opt, val)


# --------------------------------------------------------------------------- #
# Toolbar icons (drawn here, so the exe needs no image files)
# --------------------------------------------------------------------------- #
ICON_PX = 22


def draw_icon(kind, px=ICON_PX, color=(255, 255, 255, 255)):
    """White line icon on a transparent background: gear, add_image, folder, back, next, reset."""
    import math
    from PIL import ImageDraw
    S = 8
    n = px * S
    im = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    u = n / 24.0                                              # drawing grid: 24 x 24
    w = max(2, int(round(2.0 * u)))
    P = lambda x, y: (x * u, y * u)
    def plus_badge():
        """Round badge with a plus in the lower-right corner (cut out of whatever lies beneath it)."""
        d.ellipse([P(13, 13), P(24, 24)], fill=(0, 0, 0, 255))
        d.ellipse([P(13.6, 13.6), P(23.4, 23.4)], fill=color)
        d.line([P(18.5, 15.8), P(18.5, 21.2)], fill=(0, 0, 0, 255), width=w)
        d.line([P(15.8, 18.5), P(21.2, 18.5)], fill=(0, 0, 0, 255), width=w)
        ring = Image.new("L", (n, n), 0)
        ImageDraw.Draw(ring).ellipse([P(13, 13), P(24, 24)], fill=255)
        ImageDraw.Draw(ring).ellipse([P(13.6, 13.6), P(23.4, 23.4)], fill=0)
        alpha = im.split()[3]
        alpha.paste(0, mask=ring)
        im.putalpha(alpha)

    if kind == "gear":
        cx = cy = 12 * u
        for k in range(8):                                    # teeth
            a = math.radians(k * 45)
            c, s = math.cos(a), math.sin(a)
            pts = [(-2.0, 8.0), (2.0, 8.0), (1.6, 11.2), (-1.6, 11.2)]
            d.polygon([(cx + (x * c - y * s) * u, cy + (x * s + y * c) * u) for x, y in pts], fill=color)
        d.ellipse([cx - 8 * u, cy - 8 * u, cx + 8 * u, cy + 8 * u], fill=color)
        d.ellipse([cx - 3.6 * u, cy - 3.6 * u, cx + 3.6 * u, cy + 3.6 * u], fill=(0, 0, 0, 0))
    elif kind == "add_image":
        d.rounded_rectangle([P(2, 4), P(19, 19)], radius=2 * u, outline=color, width=w)
        d.polygon([P(4.5, 17), P(9, 10.5), P(12, 14.5), P(14, 12), P(17, 17)], fill=color)      # hills
        d.ellipse([P(13, 6.2), P(16, 9.2)], fill=color)                                             # sun
        plus_badge()
    elif kind == "folder":                                    # a partially open folder, with a plus like "Add images"
        d.polygon([P(1.5, 4), P(8, 4), P(10, 6.5), P(18, 6.5), P(18, 16), P(1.5, 16)], outline=color, width=w)   # back panel + tab
        d.polygon([P(4, 18.5), P(19, 18.5), P(17, 9.5), P(1, 9.5)], fill=color)                                  # front flap, tilted open
        plus_badge()
    elif kind in ("fix_stain", "clean_text", "specks"):       # a glyph with a broom in front
        if kind == "fix_stain":
            d.rounded_rectangle([P(2, 3), P(20, 18)], radius=2 * u, outline=color, width=w)
            d.polygon([P(4.5, 16), P(9, 9.5), P(12, 13.5), P(14.5, 11), P(18, 16)], fill=color)
            d.ellipse([P(13.5, 5), P(17, 8.5)], fill=color)
        elif kind == "clean_text":
            d.rectangle([P(3, 3), P(21, 7.5)], fill=color)                                      # the letter T
            d.rectangle([P(10, 3), P(14.5, 21)], fill=color)
        else:                                                                                   # dust specks
            for cx_, cy_, r_ in ((5, 6, 1.6), (12, 4, 1.2), (19, 7, 1.7), (16, 14, 1.4), (7, 12, 1.2), (21, 18, 1.3)):
                d.ellipse([P(cx_ - r_, cy_ - r_), P(cx_ + r_, cy_ + r_)], fill=color)
        broom = Image.new("L", (n, n), 0)
        bd = ImageDraw.Draw(broom)
        ux, uy = 0.66, -0.75                                   # handle direction: up and to the right
        sx, sy = 10.5, 15.0                                    # where bristles meet the handle
        bd.line([P(sx, sy), P(sx + ux * 9.5, sy + uy * 9.5)], fill=255, width=int(1.5 * u))
        px_, py_ = -uy, ux                                     # perpendicular
        dx, dy = -ux, -uy                                      # bristle direction (down-left)
        head = [(sx + px_ * 1.4, sy + py_ * 1.4), (sx - px_ * 1.4, sy - py_ * 1.4),
                (sx + dx * 6.4 - px_ * 3.3, sy + dy * 6.4 - py_ * 3.3), (sx + dx * 6.4 + px_ * 3.3, sy + dy * 6.4 + py_ * 3.3)]
        bd.polygon([P(*p) for p in head], fill=255)
        from PIL import ImageFilter
        halo = broom.filter(ImageFilter.MaxFilter(int(2.0 * u) | 1))        # a gap round the broom so it reads as 'in front'
        alpha = im.split()[3]
        alpha.paste(0, mask=halo)
        im.putalpha(alpha)
        im.paste(Image.new("RGBA", (n, n), color), (0, 0), broom)
    elif kind == "colour":                                    # a droplet with an up arrow cut out of it
        d.ellipse([P(4.5, 8.5), P(19.5, 23.5)], fill=color)
        d.polygon([P(12, 0.8), P(18.2, 13), P(5.8, 13)], fill=color)
        cut = Image.new("L", (n, n), 0)
        cd = ImageDraw.Draw(cut)
        cd.polygon([P(12, 11), P(16, 16), P(13.3, 16), P(13.3, 20.5), P(10.7, 20.5), P(10.7, 16), P(8, 16)], fill=255)
        alpha = im.split()[3]
        alpha.paste(0, mask=cut)
        im.putalpha(alpha)
    elif kind == "recover":                                   # a droplet with a plus sign cut out of it
        d.ellipse([P(4.5, 8.5), P(19.5, 23.5)], fill=color)
        d.polygon([P(12, 0.8), P(18.2, 13), P(5.8, 13)], fill=color)
        cut = Image.new("L", (n, n), 0)
        cd = ImageDraw.Draw(cut)
        cd.rectangle([P(10.7, 11.5), P(13.3, 20.5)], fill=255)
        cd.rectangle([P(7.5, 14.7), P(16.5, 17.3)], fill=255)
        alpha = im.split()[3]
        alpha.paste(0, mask=cut)
        im.putalpha(alpha)
    elif kind == "keepcol":                                   # a droplet with a ring cut out of it
        d.ellipse([P(4.5, 8.5), P(19.5, 23.5)], fill=color)
        d.polygon([P(12, 0.8), P(18.2, 13), P(5.8, 13)], fill=color)
        cut = Image.new("L", (n, n), 0)
        cd = ImageDraw.Draw(cut)
        cd.ellipse([P(8.2, 12.4), P(15.8, 20)], fill=255)
        cd.ellipse([P(10.4, 14.6), P(13.6, 17.8)], fill=0)
        alpha = im.split()[3]
        alpha.paste(0, mask=cut)
        im.putalpha(alpha)
    elif kind == "blackpoint":                                # a black dot in a ring with cross-hair ticks
        d.ellipse([P(7.5, 7.5), P(16.5, 16.5)], fill=color)
        d.ellipse([P(3.5, 3.5), P(20.5, 20.5)], outline=color, width=max(1, int(1.3 * u)))
        for a_, b_, c_, e_ in ((12, 0.8, 12, 5), (12, 19, 12, 23.2), (0.8, 12, 5, 12), (19, 12, 23.2, 12)):
            d.line([P(a_, b_), P(c_, e_)], fill=color, width=max(1, int(1.3 * u)))
    elif kind == "trim":                                      # crop marks
        lw = max(2, int(2.2 * u))
        d.line([P(7, 2), P(7, 17)], fill=color, width=lw)
        d.line([P(7, 17), P(22, 17)], fill=color, width=lw)
        d.line([P(17, 22), P(17, 7)], fill=color, width=lw)
        d.line([P(17, 7), P(2, 7)], fill=color, width=lw)
    elif kind == "tape":                                      # a strip of tape lying slanted over a smudge
        lay = Image.new("RGBA", (n, n), (0, 0, 0, 0))
        ld = ImageDraw.Draw(lay)
        ld.rectangle([P(2, 7.5), P(22, 16.5)], outline=color, width=w)
        for xx in (4.2, 7.0):                                                                   # torn / serrated ends
            ld.line([P(xx, 7.5), P(xx - 1.2, 10), P(xx, 12.5), P(xx - 1.2, 15), P(xx, 16.5)], fill=color, width=max(1, int(0.9 * u)))
        for cx_, cy_, r_ in ((12, 10.5, 1.1), (15.5, 13.5, 1.3), (18.5, 10.2, 1.0), (11, 14, 0.9)):   # smudge flecks
            ld.ellipse([P(cx_ - r_, cy_ - r_), P(cx_ + r_, cy_ + r_)], fill=color)
        lay = lay.rotate(-22, resample=Image.BICUBIC)
        im.alpha_composite(lay)
    elif kind == "whitedot":                                  # a coloured square with white dots punched out and one filled
        d.rounded_rectangle([P(2.5, 2.5), P(21.5, 21.5)], radius=3 * u, fill=color)
        cut = Image.new("L", (n, n), 0)
        cd = ImageDraw.Draw(cut)
        for cx_, cy_, r_ in ((8, 8, 1.9), (16, 7, 1.5), (14, 15.5, 2.1), (6.8, 16.2, 1.4)):
            cd.ellipse([P(cx_ - r_, cy_ - r_), P(cx_ + r_, cy_ + r_)], fill=255)
        alpha = im.split()[3]
        alpha.paste(0, mask=cut)
        im.putalpha(alpha)
    elif kind == "redraw":                                    # the letter A with a pen
        d.polygon([P(2, 21), P(7.5, 3), P(10, 3), P(15.5, 21), P(12.8, 21), P(11.7, 17.4), P(5.8, 17.4), P(4.7, 21)], fill=color)
        d.polygon([P(6.6, 14.6), P(8.75, 7.2), P(10.9, 14.6)], fill=(0, 0, 0, 0))
        pen = Image.new("L", (n, n), 0)
        pd = ImageDraw.Draw(pen)
        pd.polygon([P(13, 20.5), P(14.2, 16.3), P(21.8, 8.7), P(24, 10.9), P(16.4, 18.5)], fill=255)
        from PIL import ImageFilter
        halo = pen.filter(ImageFilter.MaxFilter(int(2.0 * u) | 1))
        alpha = im.split()[3]
        alpha.paste(0, mask=halo)
        im.putalpha(alpha)
        im.paste(Image.new("RGBA", (n, n), color), (0, 0), pen)
    elif kind == "pencil":                                    # a pencil, point down to the left
        lay = Image.new("RGBA", (n, n), (0, 0, 0, 0))
        ld = ImageDraw.Draw(lay)
        ld.polygon([P(1.5, 12), P(7, 8.6), P(7, 15.4)], fill=color)
        ld.rectangle([P(8.2, 8.6), P(19, 15.4)], fill=color)
        ld.rounded_rectangle([P(20.2, 8.6), P(23, 15.4)], radius=1.2 * u, fill=color)
        lay = lay.rotate(-40, resample=Image.BICUBIC)
        im.alpha_composite(lay)
    elif kind == "eraser":                                    # an eraser block with its band, slanted
        lay = Image.new("RGBA", (n, n), (0, 0, 0, 0))
        ld = ImageDraw.Draw(lay)
        ld.rounded_rectangle([P(2, 7.5), P(22, 16.5)], radius=2.2 * u, outline=color, width=w)
        ld.rounded_rectangle([P(2, 7.5), P(10.5, 16.5)], radius=2.2 * u, fill=color)
        lay = lay.rotate(30, resample=Image.BICUBIC)
        im.alpha_composite(lay)
    elif kind == "repair":                                    # a bandage
        lay = Image.new("RGBA", (n, n), (0, 0, 0, 0))
        ld = ImageDraw.Draw(lay)
        ld.rounded_rectangle([P(1, 8), P(23, 16)], radius=3.5 * u, fill=color)
        ld.rectangle([P(8.5, 8), P(15.5, 16)], fill=(0, 0, 0, 0))
        ld.rectangle([P(8.5, 8), P(15.5, 16)], outline=color, width=max(1, int(0.9 * u)))
        for cx_, cy_ in ((10.5, 10.5), (13.5, 10.5), (10.5, 13.5), (13.5, 13.5)):
            ld.ellipse([P(cx_ - 0.7, cy_ - 0.7), P(cx_ + 0.7, cy_ + 0.7)], fill=color)
        lay = lay.rotate(45, resample=Image.BICUBIC)
        im.alpha_composite(lay)
    elif kind == "pen":                                       # v0.37.37: a scribbled loop, struck out
        pts = [P(3 + 18 * t, 12 + 5.5 * math.sin(t * 9.5) - 3 * t) for t in [i / 40.0 for i in range(41)]]
        d.line(pts, fill=color, width=max(1, int(w * 1.1)), joint="curve")
        d.line([P(4, 20), P(20, 4)], fill=color, width=int(w * 1.4))
    elif kind in ("first", "last"):                           # end bar + double chevron
        sgn = -1 if kind == "first" else 1
        x = lambda v: (12 + sgn * v) * u
        lw = int(w * 1.5)
        d.line([(x(9.5), 5 * u), (x(9.5), 19 * u)], fill=color, width=lw)
        for apex in (6.0, -1.5):
            d.line([(x(apex), 12 * u), (x(apex - 5.5), 5.8 * u)], fill=color, width=lw)
            d.line([(x(apex), 12 * u), (x(apex - 5.5), 18.2 * u)], fill=color, width=lw)
    elif kind in ("back", "next"):
        sgn = -1 if kind == "back" else 1
        x = lambda v: (12 + sgn * v) * u
        d.line([(x(-8), 12 * u), (x(8), 12 * u)], fill=color, width=int(w * 1.6))
        d.line([(x(8), 12 * u), (x(1.5), 5.5 * u)], fill=color, width=int(w * 1.6))
        d.line([(x(8), 12 * u), (x(1.5), 18.5 * u)], fill=color, width=int(w * 1.6))
    elif kind == "reset":                                     # curved back (undo) arrow
        cx, cy, r = 12.5, 13.0, 7.0
        d.arc([P(cx - r, cy - r), P(cx + r, cy + r)], start=200, end=20, fill=color, width=int(w * 1.2))
        th = math.radians(200)
        px0, py0 = cx + r * math.cos(th), cy + r * math.sin(th)                # arrow tip end of the arc
        tx, ty = math.sin(th) * -1.0, math.cos(th)                             # direction of travel (counter-clockwise)
        tx, ty = -math.sin(th), math.cos(th)
        nx, ny = -ty, tx
        tip = (px0 + tx * 4.2, py0 + ty * 4.2)
        d.polygon([P(*tip), P(px0 + nx * 3.4, py0 + ny * 3.4), P(px0 - nx * 3.4, py0 - ny * 3.4)], fill=color)
    return im.resize((px, px), Image.LANCZOS)


def make_icon(kind, px=ICON_PX):
    """A PhotoImage for the toolbar, or None when images cannot be made (the button then shows its text)."""
    try:
        return ImageTk.PhotoImage(draw_icon(kind, px))
    except Exception:
        return None


def _dim_icon(kind, px, keep):
    """The greyed version of an icon, shown while its button is disabled (a plain white icon looked live when it was not)."""
    try:
        dim = ImageTk.PhotoImage(draw_icon(kind, px, (118, 118, 118, 255)))
    except Exception:
        return None
    keep.append(dim)
    return dim


def icon_button(parent, kind, text, command, keep, px=ICON_PX, show_text=None, **kw):
    """Button showing an icon (text only if the icon cannot be made). `keep` is a list that holds the image.
    show_text: a short word shown beside the icon, because an icon alone is easy to miss."""
    img = make_icon(kind, px)
    if img is None:
        return ttk.Button(parent, text=show_text or text, command=command, **kw)
    keep.append(img)                                          # tkinter drops images that nothing refers to
    dim = _dim_icon(kind, px, keep)
    extra = dict(text=show_text, compound="left") if show_text else {}
    if dim is not None:
        try:
            return ttk.Button(parent, image=(img, "disabled", dim), command=command, padding=(6, 4), **extra, **kw)
        except Exception:
            pass
    return ttk.Button(parent, image=img, command=command, padding=(6, 4), **extra, **kw)


def tool_button(parent, kind, text, command, var, keep, px=36):
    """Large toggle button with an icon (lit while its tool is on); text only if the icon cannot be made."""
    img = make_icon(kind, px)
    if img is None:
        return ttk.Checkbutton(parent, text=text, style="Toolbutton", variable=var, command=command)
    keep.append(img)
    dim = _dim_icon(kind, px, keep)
    if dim is not None:
        try:
            return ttk.Checkbutton(parent, image=(img, "disabled", dim), style="Toolbutton", variable=var, command=command, padding=(8, 6))
        except Exception:
            pass
    return ttk.Checkbutton(parent, image=img, style="Toolbutton", variable=var, command=command, padding=(8, 6))


def group_button(parent, kind, text, var, value, command, keep, px=28):
    """v0.36.83: one of the toolbar's six groups: an icon with its name under it (lit while a tool of the group is on)."""
    kw = dict(text=text, style="Toolbutton", variable=var, value=value, command=command, padding=(6, 3))
    img = make_icon(kind, px)
    if img is not None:
        keep.append(img)
        kw.update(image=img, compound="top")
    return ttk.Radiobutton(parent, **kw)


def _box_chroma(rgb01, box):
    """Average colour strength (Lab chroma) of the coloured pixels inside a box (fractions of the page) - for status messages."""
    H, W = rgb01.shape[:2]
    y0, y1 = max(int(box[1] * H), 0), min(int(round(box[3] * H)), H)
    x0, x1 = max(int(box[0] * W), 0), min(int(round(box[2] * W)), W)
    if y1 - y0 < 2 or x1 - x0 < 2:
        return 0.0
    lab = cv2.cvtColor(np.ascontiguousarray(rgb01[y0:y1, x0:x1], dtype=np.float32), cv2.COLOR_RGB2Lab)
    c = np.hypot(lab[..., 1], lab[..., 2])
    m = c > 8.0
    return float(c[m].mean()) if m.any() else 0.0


def hover_text(widget, setter, text, tip=False):
    """Show `text` through `setter` while the pointer is over `widget`. tip=True (the icon-only buttons) also pops the text up beside
    the pointer after a short wait, where a person is looking, and shows it while the button has the keyboard focus."""
    widget.bind("<Enter>", lambda e: setter(text), add="+")
    widget.bind("<Leave>", lambda e: setter(""), add="+")
    if not tip:
        return
    widget.bind("<FocusIn>", lambda e: setter(text), add="+")
    widget.bind("<FocusOut>", lambda e: setter(""), add="+")
    state = {"id": None, "win": None}

    def hide(_e=None):
        if state["id"] is not None:
            try:
                widget.after_cancel(state["id"])
            except Exception:
                pass
            state["id"] = None
        if state["win"] is not None:
            try:
                state["win"].destroy()
            except Exception:
                pass
            state["win"] = None

    def show(x, y):
        state["id"] = None
        try:
            tw = tk.Toplevel(widget)
            tw.wm_overrideredirect(True)
            tw.configure(bg=EDGE)
            tk.Label(tw, text=text, bg="#1a1a1a", fg=FG, font=("Segoe UI", 9), justify="left", wraplength=380,
                     padx=8, pady=5).pack(padx=1, pady=1)
            tw.update_idletasks()
            w_, h_ = tw.winfo_reqwidth(), tw.winfo_reqheight()
            l_, t_, vw, vh = tw.winfo_vrootx(), tw.winfo_vrooty(), tw.winfo_vrootwidth(), tw.winfo_vrootheight()
            if vw <= 1 or vh <= 1:                                   # no virtual screen reported: the main screen
                l_, t_, vw, vh = 0, 0, tw.winfo_screenwidth(), tw.winfo_screenheight()
            tw.geometry("+%d+%d" % tip_position(x, y, w_, h_, (l_, t_, l_ + vw, t_ + vh)))
            state["win"] = tw
        except Exception:
            state["win"] = None

    def arm(e):
        hide()
        try:
            state["id"] = widget.after(450, lambda x=e.x_root, y=e.y_root: show(x, y))
        except Exception:
            state["id"] = None

    widget.bind("<Enter>", arm, add="+")
    widget.bind("<Leave>", hide, add="+")
    widget.bind("<ButtonPress>", hide, add="+")
    widget.bind("<Destroy>", hide, add="+")


def _unbind_all_one(widget, seq, funcid):
    """Remove ONE bind_all handler. (Tk's unbind_all(seq) would remove every handler bound to that sequence, other
    windows' included.)"""
    try:
        lines = widget.tk.call("bind", "all", seq).split("\n")
        keep = "\n".join(ln for ln in lines if not ln.startswith('if {"[%s ' % funcid))
        widget.tk.call("bind", "all", seq, keep if keep.strip() else "")
        widget.deletecommand(funcid)
    except Exception:
        pass


def bind_wheel(widget, scroll, step=1):
    """Mouse-wheel scrolling for `widget` (a frame or a window): scroll(n) is called while the pointer is anywhere over
    it. The handlers are added to the global ones (never replacing another window's) and exactly these are removed
    again when `widget` is destroyed, so opening and closing windows does not pile them up. Returns the remover."""
    def over(e):
        try:
            w = widget.winfo_containing(e.x_root, e.y_root)
        except Exception:
            return False
        while w is not None:
            if w is widget:
                return True
            w = getattr(w, "master", None)
        return False

    def on_wheel(e, direction=None):
        if over(e):
            d = direction if direction is not None else (-1 if getattr(e, "delta", 0) > 0 else 1)
            scroll(d * step)

    ids = [(seq, widget.bind_all(seq, lambda e, d=d: on_wheel(e, d), add="+"))
           for seq, d in (("<MouseWheel>", None), ("<Button-4>", -1), ("<Button-5>", 1))]       # Button-4/5: Linux

    def remove():
        for seq, fid in ids:
            _unbind_all_one(widget, seq, fid)
        ids.clear()

    widget.bind("<Destroy>", lambda e: remove() if e.widget is widget else None, add="+")
    return remove


def safe_tool(label):
    """Decorator for the hand-fix tools: an error inside the core must not make the tool silently do nothing (the windowed
    exe has no console). It is logged, the person is told, and the page is left as it was (the edit is only put on the
    page after the core has returned)."""
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(self, *a, **k):
            try:
                return fn(self, *a, **k)
            except Exception as e:
                log_error("%s: %s" % (label, traceback.format_exc()))
                self.status.configure(text="%s could not be applied: %s: %s. The page was not changed." % (label, type(e).__name__, e))
        return wrapper
    return deco


def log_error(text):
    """Append an error to error.log next to the settings (never raises), so a problem in the windowed exe can be looked at."""
    try:
        import datetime
        p = cc.config_path().parent / "error.log"
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.exists() and p.stat().st_size > 500_000:
            p.write_text("")
        with open(p, "a", encoding="utf-8") as fh:
            fh.write("%s  v%s\n%s\n\n" % (datetime.datetime.now().isoformat(timespec="seconds"), cc.__version__, text))
    except Exception:
        pass
    try:
        print(text, flush=True)                                      # the console, when there is one
    except Exception:
        pass


def tip_position(x_root, y_root, w, h, bounds):
    """Where to put a pop-up tip of size w x h for a pointer at (x_root, y_root): above the pointer, or below it when
    there is no room above, and always inside `bounds` = (left, top, right, bottom) of the screen."""
    left, top, right, bottom = bounds
    x = min(max(x_root + 12, left), max(right - w - 4, left))
    y = y_root - h - 12
    if y < top + 4:
        y = y_root + 24
    y = min(max(y, top), max(bottom - h - 4, top))
    return x, y


# Cleaning strength shown on the main screen: a three-position slide.
PRESET_ORDER = ["light", "normal", "strong"]
PRESET_LABELS = {"light": "Gentle", "normal": "Normal", "strong": "Strong"}
PRESET_HELP = {
    "light": "Gentle: lighter noise reduction and sharpening, softer colour and lighting changes.",
    "normal": "Normal: the recommended balance.",
    "strong": "Strong: firmer noise reduction, sharpening, lighting and stain removal; allows more rotation.",
}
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
REC_KEYS = [k for k, _, _ in REC_STEPS]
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
            m2 = cc.geometry_edit(np.repeat(m[..., None], 3, axis=2), ee) if ee is not None else None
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
        out, n = cc.pencil_strokes(f, [e["pts"]] if e.get("pts") else [], float(e.get("width", 0.0)), rgb=e.get("rgb"), src=e.get("src"),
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


def after_thumb(j):
    """The small picture of how a page comes out: the cleaned one, or the original when it is only converted."""
    return j.thumb if j.conv else (j.thumb_clean if j.state == "saved" else None)


def make_thumb(img, h=160):
    im = img.copy()
    im.thumbnail((h * 2, h), Image.LANCZOS)
    return im


class ThumbMaker(threading.Thread):
    """Makes a small picture of every page in the background (the pages themselves are loaded one at a time)."""

    def __init__(self):
        super().__init__(daemon=True)
        self.q = queue.Queue()
        self.done = {}                  # path -> PIL thumbnail (None if it could not be read)

    def add(self, paths):
        for p in paths:
            self.q.put(p)

    def run(self):
        while True:
            p = self.q.get()
            if p in self.done:
                continue
            try:
                with Image.open(p) as im:
                    try:
                        im.draft("RGB", (400, 400))
                    except Exception:
                        pass
                    self.done[p] = make_thumb(im.convert("RGB"), 160)
            except Exception:
                self.done[p] = None


STRIP_BAR_H = 22                 # v0.36.81: the bar under the thumbnails (the plain scrollbar was too thin to grab)
STRIP_HANDLE_MIN = 60            # its handle never gets narrower than this, however many pages are open
STRIP_HANDLE, STRIP_HANDLE_HOT = ACCENT, "#5aa2ff"


def strip_handle(lo, hi, width, min_px=STRIP_HANDLE_MIN):
    """v0.36.81: pixel span (x0, x1) of the bar's handle when the part lo..hi (0..1) of the thumbnail strip is in view, on a bar
    `width` px wide. The handle is at least min_px wide; it then travels over width - handle, so both ends are still reached."""
    width = max(1.0, float(width))
    span = max(0.0, min(1.0, hi - lo))
    if span >= 1.0:
        return 0.0, width
    hw = max(min(float(min_px), width), span * width)
    x0 = (width - hw) * max(0.0, min(1.0, lo / (1.0 - span)))
    return x0, x0 + hw


def strip_jump(x, width, lo, hi, min_px=STRIP_HANDLE_MIN):
    """v0.36.81: where the strip goes (its new left edge, 0..1) for a click at x on the bar: the handle's middle moves to the click,
    so a click near the right end goes near the last page (not one screen further, as a plain scrollbar does)."""
    width = max(1.0, float(width))
    span = max(0.0, min(1.0, hi - lo))
    if span >= 1.0:
        return 0.0
    x0, x1 = strip_handle(lo, hi, width, min_px)
    travel = width - (x1 - x0)
    if travel <= 0:
        return 0.0
    return max(0.0, min(1.0, (x - (x1 - x0) / 2.0) / travel)) * (1.0 - span)


def strip_marker(page_left, page_right, strip_width, bar_width):
    """v0.36.81: x of the yellow mark on the bar for the page on screen: where that page sits along the whole strip."""
    if strip_width <= 0:
        return None
    return max(0.0, min(1.0, (page_left + page_right) / 2.0 / strip_width)) * bar_width


class StripBar(tk.Canvas):
    """v0.36.81: the bar under the thumbnails, in place of the thin scrollbar. A tall track with a bright handle (with a grip) that is
    never narrower than STRIP_HANDLE_MIN; a click anywhere on the track jumps there (and can be dragged on from there); the mouse wheel
    scrolls; a yellow mark shows where the page on screen is. Works like a scrollbar: `command` is the strip's xview, set() is its
    xscrollcommand."""

    def __init__(self, master, command):
        super().__init__(master, height=STRIP_BAR_H, bg=PANEL, highlightthickness=0, bd=0, cursor="hand2")
        self.command = command
        self.lo, self.hi = 0.0, 1.0
        self.mark = None                          # x of the yellow mark, or None
        self._grab = None                         # while dragging: where on the handle it was taken
        self._hot = False
        self.bind("<Configure>", lambda e: self._draw())
        self.bind("<Button-1>", self._press)
        self.bind("<B1-Motion>", self._drag)
        self.bind("<ButtonRelease-1>", lambda e: setattr(self, "_grab", None))
        self.bind("<Motion>", self._hover)
        self.bind("<Leave>", lambda e: self._set_hot(False))
        self.bind("<MouseWheel>", lambda e: self.command("scroll", -1 if e.delta > 0 else 1, "units"))
        self.bind("<Button-4>", lambda e: self.command("scroll", -1, "units"))
        self.bind("<Button-5>", lambda e: self.command("scroll", 1, "units"))

    def set(self, lo, hi):
        self.lo, self.hi = float(lo), float(hi)
        self._draw()

    def set_mark(self, x):
        self.mark = x
        self._draw()

    def handle(self):
        return strip_handle(self.lo, self.hi, self.winfo_width())

    def _draw(self):
        self.delete("all")
        w, h = max(1, self.winfo_width()), STRIP_BAR_H
        if self.hi - self.lo >= 1.0:              # everything fits: no handle, only the page mark
            self.configure(cursor="")
        else:
            self.configure(cursor="hand2")
            x0, x1 = self.handle()
            self.create_rectangle(x0 + 1, 3, x1 - 1, h - 3, fill=STRIP_HANDLE_HOT if (self._hot or self._grab is not None) else STRIP_HANDLE,
                                  outline="", tags="handle")
            cx = (x0 + x1) / 2.0
            for dx in (-5, 0, 5):                   # the grip
                self.create_line(cx + dx, 7, cx + dx, h - 7, fill="#d6e8ff", width=2, tags="handle")
        if self.mark is not None:
            self.create_rectangle(self.mark - 1.5, 1, self.mark + 1.5, h - 1, fill=STATE_COLOURS["now"], outline="", tags="mark")

    def _set_hot(self, hot):
        if hot != self._hot:
            self._hot = hot
            self._draw()

    def _hover(self, e):
        x0, x1 = self.handle()
        self._set_hot(self.hi - self.lo < 1.0 and x0 <= e.x <= x1)

    def _press(self, e):
        if self.hi - self.lo >= 1.0:
            return
        x0, x1 = self.handle()
        if not (x0 <= e.x <= x1):                 # on the track: jump there first
            self.command("moveto", strip_jump(e.x, self.winfo_width(), self.lo, self.hi))
            self.update_idletasks()
            x0, x1 = self.handle()
        self._grab = e.x - x0
        self._draw()

    def _drag(self, e):
        if self._grab is None or self.hi - self.lo >= 1.0:
            return
        x0, x1 = self.handle()
        travel = self.winfo_width() - (x1 - x0)
        if travel > 0:
            self.command("moveto", max(0.0, min(1.0, (e.x - self._grab) / travel)) * (1.0 - (self.hi - self.lo)))


BELT_H = 150                       # v0.36.95: the tallest thumbnail on a belt (the one next to the picture); farther ones are smaller (BELT_SIZES)
BELT_SIZES = (1.0, 0.86, 0.76, 0.68, 0.62, 0.58)
BELT_BUSY_WORDS = ("Cleaning", "Converting")   # v0.37.18: shown under a page on the belt however small it is
BELT_ROW_MIN = 130                 # v0.37.11 ('Lets make this area two rows so we can see more'): a belt this tall per row shows another row of pages
BELT_ROWS_MAX = 3
STRIP_W = 120                  # v0.37.23: the QUEUE and COMPLETED columns (STRIP_W_NARROW below WIDE_WINDOW px)
STRIP_W_NARROW = 96
COMP_W, COMP_W_NARROW = 150, 120   # v0.37.25 ('make the completion box on the right wider so the images are 25% bigger'): COMPLETED, 25% wider than QUEUE
WIDE_WINDOW = 1800
DETAILS_COL_MIN_NARROW = 250   # v0.37.23: the step list's narrowest in a window under WIDE_WINDOW px ('handles ~1560 px cleanly')
REVIEW_SLOTS = 4               # v0.37.23 #6: NEEDS REVIEW shows this many pages
CARD_TALL = True               # v0.37.26 ('Move the image further left ... Make the Cleaning tools expand vertically'): the narrow, tall FIX TOOLS card
PICTURE_SHARE = 0.75           # v0.37.25 ('Make the big picture 25% smaller and give the space to the What was done column')
REVIEW_MIN_H = 64              # v0.37.28: NEEDS REVIEW's pages (under QUEUE) get smaller to fit, but not under this height
REVIEW_H = 150                 # v0.37.25: the height of NEEDS REVIEW's row of pages (it no longer takes all the height under the tools)


COVER_WORDS = ("cover", "fc", "front")


def _last_number(name):
    nums = re.findall(r"\d+", Path(name).stem)
    return int(nums[-1]) if nums else None


def first_page_is_cover(first, names):
    """v0.37.24 ('this is getting cropped weird on the sides': page 16 was the first file of its folder, taken for the cover and its sides trimmed like a cover's): the first page of
    a folder is its cover unless its name says it is a later page - its last number is 2 or more and that number counts the pages (it differs from page to page). A name with
    'cover', 'fc' or 'front' is a cover; a name with no number keeps the old rule (a cover)."""
    stem = Path(first).stem.lower()
    if re.search(r"(^|[^a-z])(%s)([^a-z]|$)" % "|".join(COVER_WORDS), stem):
        return True
    n = _last_number(first)
    if n is None or n <= 1:
        return True
    nums = [_last_number(x) for x in names]
    counts_pages = len(nums) < 2 or (None not in nums and len(set(nums)) == len(nums))
    return not counts_pages


def wrap_rows(widths, avail, gap=8):
    """v0.37.23: the row each button goes on when a row of buttons must fit in `avail` px (a row takes buttons until the next does not fit;
    a button wider than `avail` gets a row of its own)."""
    rows, x, r = [], 0, 0
    for w in widths:
        if x and x + gap + w > avail:
            r, x = r + 1, 0
        rows.append(r)
        x = (x + gap + w) if x else w
    return rows


def strip_widths(W):
    """v0.37.23: (QUEUE / COMPLETED column width, the step list's narrowest) for a window line `W` px wide."""
    return (STRIP_W, DETAILS_COL_MIN) if W >= WIDE_WINDOW else (STRIP_W_NARROW, DETAILS_COL_MIN_NARROW)


def review_order(ks, idx):
    """v0.37.23: NEEDS REVIEW's pages in slot order - the ones after the page on screen first, then the ones before it (page order both)."""
    ks = sorted(k for k in ks if k != idx)
    return [k for k in ks if k > idx] + [k for k in ks if k < idx]
BELT_BG = "#000000"            # v0.37.2: one card look for every panel - black inside (was #0f0f11 on the belts only), CARD_EDGE round it
CARD_TITLE_FONT = ("Segoe UI", 9)   # v0.37.2: every panel's title (FIX TOOLS, THIS PAGE, TO DO, CLEANED, COMPLETED, WHAT WAS DONE...), grey capitals
CARD_EDGE = "#3a3a42"
PC_INFO_LINES_SHORT = 3        # v0.37.2: ... in a window under 1000 px high
DETAILS_SHARE, DETAILS_MIN, DETAILS_MAX = 0.28, 180, 320   # v0.37.2: the step list's height: this share of the window's, within these
DETAILS_COL_MIN = 300          # v0.37.6: the narrowest the step list column (right of the picture) gets
PC_INFO_LINES = 6              # v0.37.2: the most lines of 'What the cleaner did' THIS PAGE shows          # v0.37.1: the edge of the FIX TOOLS card


def details_height(window_h):
    """v0.37.2: the step list's height in a window `window_h` px high (DETAILS_SHARE of it, DETAILS_MIN to DETAILS_MAX)."""
    return int(max(DETAILS_MIN, min(DETAILS_MAX, window_h * DETAILS_SHARE)))


def middle_cut(text, keep):
    """v0.37.2: `text` shortened to about `keep` letters with '...' in the middle (the start and the folder's own name stay)."""
    if len(text) <= keep:
        return text
    keep = max(keep - 3, 5)
    head = keep * 2 // 5
    return text[:head] + "..." + text[len(text) - (keep - head):]


BRUSH_R_MIN = 3.0                 # v0.37.22: the brush outline never smaller than this (px) ...
BRUSH_R_MAX_SHARE = 0.45          # ... nor larger than this share of the picture area's smaller side


def normalize_hex(text):
    """v0.37.22: '#c8a2c8', 'C8A2C8', ' #C8A2C8 ' -> '#C8A2C8'; anything else (3 digits, other letters, ...) -> None."""
    t = str(text or "").strip()
    if t.startswith("#"):
        t = t[1:]
    if len(t) != 6 or any(c not in "0123456789abcdefABCDEF" for c in t):
        return None
    return "#" + t.upper()


def brush_radius_clamped(r, area_w, area_h):
    """v0.37.22: the brush outline's radius on screen, kept visible and inside the picture area."""
    top = max(BRUSH_R_MIN, BRUSH_R_MAX_SHARE * max(1, min(area_w, area_h)))
    return float(min(max(r, BRUSH_R_MIN), top))


def brush_ring_colour(hex_col, level):
    """v0.37.22: the brush outline's colour for a tool strength `level` 0..1 (None: as it is) - mixed toward mid grey when the strength is low,
    the tool's own colour at full strength."""
    if level is None:
        return hex_col
    t = 0.35 + 0.65 * min(max(float(level), 0.0), 1.0)
    h = hex_col.lstrip("#")
    rgb = [int(h[i:i + 2], 16) for i in (0, 2, 4)]
    mixed = [int(round(110 * (1 - t) + c * t)) for c in rgb]
    return "#%02x%02x%02x" % tuple(mixed)


def belt_rows(canvas_h):
    """v0.37.11: how many rows of pages a belt this tall shows (1 to BELT_ROWS_MAX; 1 before it is drawn)."""
    if canvas_h <= 1:
        return 1
    return int(max(1, min(BELT_ROWS_MAX, canvas_h // BELT_ROW_MIN)))


def belt_height(canvas_h):
    """v0.37.2: the tallest thumbnail a belt can show in a canvas this tall: BELT_H when there is room, smaller (not under 40 px) when the tools above
    take the height; 1 or less (not drawn yet) counts as room."""
    if canvas_h <= 1:
        return BELT_H
    return int(max(40, min(BELT_H, canvas_h - 40)))


def paged_start(start, n, per_page):
    """v0.37.23: the first item shown by a paged strip - a whole number of screenfuls, never past the last screenful, never below 0."""
    per_page = max(1, int(per_page))
    if n <= per_page:
        return 0
    last = ((n - 1) // per_page) * per_page
    start = max(0, min(int(start), last))
    return (start // per_page) * per_page


def belt_order(jobs, idx, todo):
    """v0.36.95: the pages on a belt, nearest the picture first. TO DO (todo=True): the pages after the one on screen, then any skipped before it.
    CLEANED: the pages before it, newest (highest) first, then any cleaned ahead of it. `jobs` is a list of (k, on_this_belt)."""
    ks = [k for k, on in jobs if on and k != idx]
    if todo:
        return [k for k in ks if k > idx] + [k for k in ks if k < idx]
    return sorted([k for k in ks if k < idx], reverse=True) + sorted([k for k in ks if k > idx], reverse=True)


class Belt(tk.Frame):
    """v0.36.95 ('something of a construction line where the images move through as they process'): one side of the line beside the picture.
    side='right' (TO DO): the page next up sits at the left end, next to the picture; side='left' (CLEANED): the newest at the right end.
    Thumbnails get smaller away from the picture. Click a page to open it; Ctrl / Shift + click pick pages as in the old strip."""

    def __init__(self, master, title, on_pick, side, on_select=None, empty="", extra_below=False, title_fg=None, cap=None, vertical=False):
        super().__init__(master, bg=BELT_BG, highlightbackground=CARD_EDGE, highlightthickness=1)
        self.on_pick, self.on_select, self.side, self.empty = on_pick, on_select, side, empty
        self.cap = cap                                       # v0.37.23: NEEDS REVIEW shows exactly `cap` slots (4), one row
        self.vertical = vertical                             # v0.37.28: ... or one above the other, as many as fit (at most `cap`), in a narrow column
        head = tk.Frame(self, bg=BELT_BG)
        head.pack(fill="x", padx=4 if vertical else 10, pady=(6, 2))
        tk.Label(head, text=title, bg=BELT_BG, fg=title_fg or MUTED, font=CARD_TITLE_FONT if not title_fg else (CARD_TITLE_FONT[0], CARD_TITLE_FONT[1], "bold")).pack(
            side="top" if vertical else "left")
        self.lbl_sub = tk.Label(head, text="", bg=BELT_BG, fg=FG, font=("Segoe UI", 9), wraplength=110 if vertical else 0, justify="center")
        self.lbl_sub.pack(side="top" if vertical else "left", padx=(0 if vertical else 8, 0))
        self.extra = ttk.Frame(self if extra_below else head)  # the belt's own buttons (Flagged; ... Convert all, Finish remaining images)
        if extra_below:                                      # (v0.37.0: on a line of their own under the title - they do not fit beside it)
            self.extra.pack(padx=8, pady=(0, 4))
        else:
            self.extra.pack(side="right")
        self.canvas = tk.Canvas(self, bg=BELT_BG, height=BELT_H + 40, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True, padx=4, pady=(0, 6))   # (v0.37.2: gives way when the tools need the height)
        self.canvas.bind("<MouseWheel>", lambda e: self.canvas.xview_scroll(-1 if e.delta > 0 else 1, "units"))
        self.canvas.bind("<Configure>", lambda e: self._place())
        self._photos, self.items, self.shown = {}, [], []

    def redraw(self, items, sub=""):
        """items: (k, picture or None, border colour, word under it, picked), nearest the picture first."""
        self.items = list(items)
        self.lbl_sub.configure(text=sub)
        self._place()

    def _place(self):
        c = self.canvas
        c.delete("all")
        self.shown = []
        W = max(1, c.winfo_width())
        top = 4
        bh = belt_height(c.winfo_height())                              # v0.37.2: the tallest page fits the belt's height (BELT_H at most)
        if self.cap:
            return self._place_slots(c, W)
        if not self.items:
            c.create_text(W // 2, (bh + 40) // 2, text=self.empty, fill=MUTED, font=("Segoe UI", 9))
            c.configure(scrollregion=(0, 0, W, bh + 40))
            return
        rows = belt_rows(c.winfo_height())                                # v0.37.11: two rows (or three) when the belt is tall enough
        if rows > 1:
            bh = belt_height(c.winfo_height() // rows)
        row_h = bh + 40
        cells, x, row = [], 6, 0
        for n, (k, img, col, word, picked) in enumerate(self.items):
            h = int(bh * BELT_SIZES[min(n, len(BELT_SIZES) - 1)])
            w = int(h * (img.width / float(img.height))) if img is not None and img.height else int(h * 0.68)
            if x + w > W - 6 and x > 6 and row < rows - 1:                    # the row is full: go on in the next one (the last row scrolls)
                row, x = row + 1, 6
            cells.append((k, img, col, word, picked, x, w, h, row))
            x += w + 12
        total = max([W] + [cx + cw + 12 for *_r, cx, cw, _h, _rw in cells])
        for r_ in range(row + 1):
            y_mid = top + r_ * row_h + bh // 2
            c.create_line(0, y_mid, total, y_mid, fill="#2d2d33", width=4, dash=(14, 8))     # the belt (one per row)
        for k, img, col, word, picked, x0, w, h, r_ in cells:
            if self.side == "left":                                  # nearest at the right end
                x0 = total - x0 - w
            y0 = top + r_ * row_h + (bh - h) // 2
            tag = "b%d" % k
            if img is not None:
                c.create_image(x0, y0, image=strip_photo(self._photos, img, w, h, 600), anchor="nw", tags=tag)
            else:
                c.create_rectangle(x0, y0, x0 + w, y0 + h, fill="#1c1c20", outline="", tags=tag)
            c.create_rectangle(x0 - 1, y0 - 1, x0 + w + 1, y0 + h + 1, outline=ACCENT if picked else col, width=3 if picked else 2, tags=tag)
            if w < 76 and "\u00b7" in word:                         # v0.37.2: a small page shows its number only (the words ran into each other)
                num_, what_ = (t.strip() for t in word.split("\u00b7", 1))
                word = ("%s\n%s" % (num_, what_)) if what_ in BELT_BUSY_WORDS else num_   # (v0.37.18: Cleaning / Converting always shows, on a second line)
            c.create_text(x0 + w // 2, y0 + h + 12, text=word, fill=col if col not in ("#3a3a3c",) else MUTED, font=("Segoe UI", 9), tags=tag,
                          justify="center", anchor="n" if "\n" in word else "center")
            c.tag_bind(tag, "<Button-1>", lambda e, k=k: self.on_pick(k))
            if self.on_select:
                c.tag_bind(tag, "<Control-Button-1>", lambda e, k=k: self.on_select(k, "toggle"))
                c.tag_bind(tag, "<Shift-Button-1>", lambda e, k=k: self.on_select(k, "range"))
            self.shown.append(k)
        c.configure(scrollregion=(0, 0, total, (row + 1) * row_h))
        c.xview_moveto(1.0 if self.side == "left" else 0.0)


    def _place_slots(self, c, W):
        """v0.37.23 ('Make NEEDS REVIEW render exactly 4 thumbnail slots'): `cap` equal slots in one row, the first pages waiting in them (in page
        order, after the page on screen); a slot with no page is an empty outline. The page you open leaves its slot and the next one fills it; a
        page you leave without an OK comes back (the list is drawn from the pages, not kept)."""
        n = int(self.cap)
        Hc = max(1, c.winfo_height())
        gap = 10
        if self.vertical:                                    # v0.37.28: one above the other, as many as the column's height holds
            sw = max(20, W - 2 * gap)
            room = Hc - 6 - (56 if not self.items else 0)
            want_n = max(1, min(n, len(self.items) or 1))
            for n in range(want_n, 0, -1):                     # smaller pages so the waiting ones fit (not under REVIEW_MIN_H tall)
                sh = min(int(sw / 0.68), room // n - 24 - gap)
                if sh >= REVIEW_MIN_H:
                    break
            sh = max(30, sh)
            sw = min(sw, int(sh * 0.68))
            if not self.items:
                c.create_text(W // 2, 20, text=self.empty, fill=MUTED, font=("Segoe UI", 9), width=max(40, W - 8), justify="center")
        else:
            sw = max(20, (W - gap * (n + 1)) // n)
            sh = max(30, min(Hc - 34, int(sw / 0.68)))
            sw = min(sw, int(sh * 0.68)) if sh < sw / 0.68 else sw
        x0_all = (W - (n * sw + (n - 1) * gap)) // 2 if not self.vertical else (W - sw) // 2
        top = max(4, (Hc - sh - 24) // 2) if not self.vertical else 6
        if not self.items and not self.vertical:
            c.create_text(W // 2, top + sh + 14, text=self.empty, fill=MUTED, font=("Segoe UI", 9))
        for s_ in range(n):
            x0 = x0_all + s_ * (sw + gap) if not self.vertical else x0_all
            if self.vertical:
                top = 6 + s_ * (sh + 24 + gap) + (56 if not self.items else 0)
                if top + sh > Hc and s_ > 0:
                    break
            if s_ >= len(self.items):
                c.create_rectangle(x0, top, x0 + sw, top + sh, outline="#2d2d33", width=1, dash=(4, 4))
                continue
            k, img, col, word, picked = self.items[s_]
            tag = "b%d" % k
            w, h = sw, sh
            if img is not None and img.height:
                ar = img.width / float(img.height)
                w, h = (sw, int(sw / ar)) if sw / ar <= sh else (int(sh * ar), sh)
            xi, yi = x0 + (sw - w) // 2, top + (sh - h) // 2
            if img is not None:
                c.create_image(xi, yi, image=strip_photo(self._photos, img, w, h, 600), anchor="nw", tags=tag)
            else:
                c.create_rectangle(xi, yi, xi + w, yi + h, fill="#1c1c20", outline="", tags=tag)
            c.create_rectangle(xi - 1, yi - 1, xi + w + 1, yi + h + 1, outline=ACCENT if picked else col, width=3 if picked else 2, tags=tag)
            c.create_text(x0 + sw // 2, top + sh + 12, text=word.split("\u00b7")[0].strip() if sw < 76 else word, fill=col if col not in ("#3a3a3c",) else MUTED,
                          font=("Segoe UI", 9), tags=tag)
            c.tag_bind(tag, "<Button-1>", lambda e, k=k: self.on_pick(k))
            if self.on_select:
                c.tag_bind(tag, "<Control-Button-1>", lambda e, k=k: self.on_select(k, "toggle"))
                c.tag_bind(tag, "<Shift-Button-1>", lambda e, k=k: self.on_select(k, "range"))
            self.shown.append(k)
        c.configure(scrollregion=(0, 0, W, Hc))
        c.xview_moveto(0.0)


def strip_photo(cache, img, w, h, cap):
    """v0.37.44: the screen picture of the thumbnail `img` at w x h, kept in `cache` (the oldest go when there are more than `cap`). The
    thumbnail itself is kept with it: only its number id(img) was, and Python gives that number to a new picture once the old one is gone, so
    a page cleaned again could show ANOTHER page's thumbnail."""
    key = (id(img), w, h)
    hit = cache.get(key)
    if hit is None or hit[0] is not img:
        while len(cache) >= cap:
            cache.pop(next(iter(cache)))
        hit = cache[key] = (img, ImageTk.PhotoImage(img.resize((max(1, w), max(1, h)))))
    return hit[1]


class PageButtons:
    """v0.37.53: the choices for the page on screen as buttons in the FIX TOOLS card (they were the Page menu under the picture). Numbered as in that menu."""
    ROWS = ((0,), (1, 2), (5, 6), (8, 4), (7,))
    TEXT = {0: "Page type: Automatic", 1: "Enrich colour...", 2: "Match colour...", 4: "Test sample...", 5: "Similar pages...", 6: "Find damage  (F)",
            7: "Remove Internet Archive logo", 8: "Remove typing..."}
    TIPS = {0: "What kind of page this is. Automatic lets the program decide; choose another to tell it (this page only).",
            1: "Enrich colour: make the printed colour of this page, or of the whole book, stronger.",
            2: "Match colour: give this page the paper and colours of another page of the book.",
            4: "Test sample: save this page's original, its cleaned picture and the log of what was done, to look into a problem. During a run it pauses the run.",
            5: "Similar pages (Shift+M): put this page's trim / rotate, page type, colour choices and whole-page contrast / light on the similar pages of the book.",
            6: "Find damage (F): look for pen marks, stains, tape and folds on this page. Each is shown before and after; you choose which to fix.",
            7: "Remove the Internet Archive text and logo from this page.",
            8: "Remove typing: take out letters typed or stamped over the page."}

    def __init__(self, box, hover=None):
        ttk.Separator(box, orient="horizontal").grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 6))
        ttk.Label(box, text=PAGE_MENU_TEXT, foreground=MUTED).grid(row=1, column=0, columnspan=2, sticky="w", pady=(0, 3))
        for c in (0, 1):
            box.columnconfigure(c, weight=1, uniform="page")
        self.buttons = {}
        for r, row in enumerate(self.ROWS):
            for c, i in enumerate(row):
                b = (ttk.Menubutton if i == 0 else ttk.Button)(box, text=self.TEXT[i], padding=(6, 3))
                b.grid(row=2 + r, column=c, columnspan=2 if len(row) == 1 else 1, sticky="ew", padx=(3 if c else 0, 0), pady=(0, 3))
                if hover is not None:
                    hover_text(b, hover, self.TIPS[i], tip=True)
                self.buttons[i] = b

    def entryconfigure(self, i, label=None, state=None):
        b = self.buttons[i]
        for k, v in (("text", label), ("state", state)):
            if v is not None and str(b.cget(k)) != v:
                b.configure(**{k: v})

    def entrycget(self, i, what):
        return self.buttons[i].cget("text" if what == "label" else what)

    def invoke(self, i):
        self.buttons[i].invoke()


class PagedStrip(tk.Frame):
    """v0.37.23 (QUEUE, left; COMPLETED, right): a column of page thumbnails, top to bottom, with up / down arrows that move one screenful at a time (greyed at
    the first / last screenful). The same redraw(items, sub) as a Belt; `active` marks the page open in the big picture."""

    def __init__(self, master, title, on_pick, width=110, empty="", title_fg=None, head=None):
        super().__init__(master, bg=BELT_BG, highlightbackground=CARD_EDGE, highlightthickness=1, width=width)
        self.on_pick, self.empty, self.start, self.per_page = on_pick, empty, 0, 1
        self.items, self.shown, self._photos, self.active = [], [], {}, None
        top = tk.Frame(self, bg=BELT_BG)
        top.pack(fill="x", padx=6, pady=(6, 0))
        tk.Label(top, text=title, bg=BELT_BG, fg=title_fg or MUTED, font=CARD_TITLE_FONT).pack()
        self.lbl_sub = tk.Label(top, text="", bg=BELT_BG, fg=FG, font=("Segoe UI", 9), justify="center")
        self.lbl_sub.pack()
        self.head = tk.Frame(self, bg=BELT_BG)                 # (COMPLETED puts its count here)
        self.head.pack(fill="x")
        self.extra = ttk.Frame(self)                         # (not shown; the Belt API)
        self.btn_up = ttk.Button(self, text="\u25b2", width=3, command=lambda: self.page(-1))
        self.btn_up.pack(pady=(4, 2))
        self.canvas = tk.Canvas(self, bg=BELT_BG, highlightthickness=0, width=width - 8)
        self.canvas.pack(fill="both", expand=True, padx=3)
        self.btn_down = ttk.Button(self, text="\u25bc", width=3, command=lambda: self.page(1))
        self.btn_down.pack(pady=(2, 6))
        self.canvas.bind("<Configure>", lambda e: self._place())
        self.canvas.bind("<MouseWheel>", lambda e: self.page(-1 if e.delta > 0 else 1))

    def redraw(self, items, sub=""):
        self.items = list(items)
        self.lbl_sub.configure(text=sub)
        self._place()

    def page(self, d):
        """▲ / ▼: one screenful up or down (nothing past either end)."""
        self.start = paged_start(self.start + d * self.per_page, len(self.items), self.per_page)
        self._place()

    def _place(self):
        c = self.canvas
        c.delete("all")
        self.shown = []
        W, Hc = max(1, c.winfo_width()), max(1, c.winfo_height())
        tw = max(30, W - 14)
        th = int(tw / 0.68)
        cell = th + 24
        self.per_page = max(1, (Hc - 4) // cell)
        self.start = paged_start(self.start, len(self.items), self.per_page)
        if not self.items:
            c.create_text(W // 2, 30, text=self.empty, fill=MUTED, font=("Segoe UI", 9), width=W - 6, justify="center")
        y = 4
        for k, img, col, word, picked in self.items[self.start:self.start + self.per_page]:
            tag = "b%d" % k
            w, h = tw, th
            if img is not None and img.height:
                ar = img.width / float(img.height)
                w, h = (tw, int(tw / ar)) if tw / ar <= th else (int(th * ar), th)
            x0, y0 = (W - w) // 2, y + (th - h) // 2
            if img is not None:
                c.create_image(x0, y0, image=strip_photo(self._photos, img, w, h, 400), anchor="nw", tags=tag)
            else:
                c.create_rectangle(x0, y0, x0 + w, y0 + h, fill="#1c1c20", outline="", tags=tag)
            hot = picked or k == self.active
            c.create_rectangle(x0 - 1, y0 - 1, x0 + w + 1, y0 + h + 1, outline=ACCENT if hot else col, width=3 if hot else 2, tags=tag)
            num_, _sep, what_ = word.partition("\u00b7")
            c.create_text(W // 2, y + th + 11, text=num_.strip() + (" " + what_.strip() if what_.strip() in BELT_BUSY_WORDS else ""),
                          fill=col if col not in ("#3a3a3c",) else MUTED, font=("Segoe UI", 9), tags=tag)
            c.tag_bind(tag, "<Button-1>", lambda e, k=k: self.on_pick(k))
            self.shown.append(k)
            y += cell
        more_up, more_down = self.start > 0, self.start + self.per_page < len(self.items)
        self.btn_up.configure(state="normal" if more_up else "disabled")
        self.btn_down.configure(state="normal" if more_down else "disabled")


class ThumbStrip(tk.Frame):
    """A row of page thumbnails along the bottom. Border colour = state; click a page to go to it."""

    def __init__(self, master, on_pick, on_hover=None, on_select=None):
        super().__init__(master, bg=BG)
        self.on_pick, self.on_hover, self.on_select = on_pick, on_hover, on_select
        self.sel = set()                                 # v0.36.72: pages picked with Ctrl / Shift + click (empty = only the page on screen)
        top = tk.Frame(self, bg=BG)
        top.pack(fill="x")
        self.lbl = tk.Label(top, text="", bg=BG, fg=STATE_COLOURS["flag"], font=("Segoe UI", 9, "bold"), anchor="w")
        self.lbl.pack(side="left", fill="x", expand=True)
        self.show_after = True                       # saved pages show their CLEANED picture (False: the original)
        self.btn_ba = ttk.Button(top, text="Showing: AFTER (cleaned)  - click for BEFORE", command=self.toggle_ba, padding=(6, 0))
        self.btn_ba.pack(side="right")
        self.pos_lbl = tk.Label(top, text="", bg=BG, fg=MUTED, font=("Segoe UI", 9))      # v0.36.81: "Page 4 of 120"
        self.pos_lbl.pack(side="right", padx=(0, 10))
        self._jobs, self._tip = [], None
        self.canvas = tk.Canvas(self, bg=BG, height=THUMB_H + 36, highlightthickness=0)
        self.sb = StripBar(self, command=self.canvas.xview)                                  # v0.36.81: was a thin ttk.Scrollbar
        self.canvas.configure(xscrollcommand=self.sb.set)
        self.canvas.pack(fill="x")
        self.sb.pack(fill="x", pady=(2, 2))
        self.sb.bind("<Configure>", lambda e: (self._place_mark(), self.sb._draw()), add="+")
        self._photos = {}
        self.canvas.bind("<MouseWheel>", lambda e: self.canvas.xview_scroll(-1 if e.delta > 0 else 1, "units"))

    def _place_mark(self):
        """v0.36.81: the yellow mark on the bar at the page on screen."""
        bb = None
        try:
            if 0 <= getattr(self, "_idx", -1) < len(self._jobs):
                bb = self.canvas.bbox("p%d" % self._idx)
        except Exception:
            bb = None
        span = max(getattr(self, "_strip_w", 0), self.canvas.winfo_width())     # all pages fit: the bar stands for the window width
        self.sb.set_mark(strip_marker(bb[0], bb[2], span, self.sb.winfo_width()) if bb else None)

    def toggle_ba(self):
        self.show_after = not self.show_after
        self.btn_ba.configure(text="Showing: AFTER (cleaned)  - click for BEFORE" if self.show_after
                              else "Showing: BEFORE (originals)  - click for AFTER")
        if self._jobs:
            self.redraw(self._jobs, self._idx, self._thumbs)

    def _show_tip(self, k, event):
        """Hovering a saved page: the other version (before when the strip shows after, and the other way round)."""
        self._hide_tip()
        if not (0 <= k < len(self._jobs)):
            return
        j = self._jobs[k]
        if j.conv or j.state != "saved" or j.thumb_clean is None:
            return
        other = self._thumbs.get(j.path) if self.show_after else j.thumb_clean
        if other is None:
            return
        try:
            tip = tk.Toplevel(self)
            tip.wm_overrideredirect(True)
            tip.configure(bg="#ffd60a")
            ph = ImageTk.PhotoImage(other)
            lab = tk.Label(tip, image=ph, bg="#262626", bd=0, text="BEFORE" if self.show_after else "AFTER", compound="top",
                           fg="#ffd60a", font=("Segoe UI", 9, "bold"))
            lab.image = ph
            lab.pack(padx=2, pady=2)
            tip.update_idletasks()
            w_, h_ = tip.winfo_reqwidth(), tip.winfo_reqheight()
            l_, t_, vw, vh = tip.winfo_vrootx(), tip.winfo_vrooty(), tip.winfo_vrootwidth(), tip.winfo_vrootheight()
            if vw <= 1 or vh <= 1:                                   # no virtual screen reported: the main screen
                l_, t_, vw, vh = 0, 0, tip.winfo_screenwidth(), tip.winfo_screenheight()
            tip.geometry("+%d+%d" % tip_position(event.x_root, event.y_root, w_, h_, (l_, t_, l_ + vw, t_ + vh)))
            self._tip = tip
        except Exception:
            self._tip = None

    def _hide_tip(self):
        if self._tip is not None:
            try:
                self._tip.destroy()
            except Exception:
                pass
            self._tip = None

    def redraw(self, jobs, idx, thumbs):
        self._jobs, self._idx, self._thumbs = jobs, idx, thumbs
        if not self.winfo_ismapped():                    # v0.37.51: not on screen (since 0.36.95): drawing 1400 pages here several times a second took
            return                                       # half the window's time and about 5 MB of memory each time, never given back
        c = self.canvas
        c.delete("all")
        x = 6
        for k, j in enumerate(jobs):
            t = thumbs.get(j.path)
            which = "o"
            if self.show_after and not j.conv and j.state == "saved" and j.thumb_clean is not None and not needs_check(j):
                t, which = j.thumb_clean, "c"                      # finished pages show how they came out
            if t is not None:
                ph = strip_photo(self._photos, t, int(t.width * THUMB_H / t.height), THUMB_H, max(600, 2 * len(jobs)))
                w = ph.width()
            else:
                ph, w = None, int(THUMB_H * 0.66)
            needs = needs_check(j)
            if k == idx:
                col, wd = STATE_COLOURS["now"], 3
            elif needs:                                      # needs a look: red, even if a batch already saved it
                col, wd = STATE_COLOURS["flag"], 4
            elif j.mark == "Saved":
                col, wd = STATE_COLOURS["saved"], 2
            elif j.mark in ("Cleaned", "Convert"):
                col, wd = MARK_COLOURS[j.mark], 1
            elif j.mark == "Failed":
                col, wd = STATE_COLOURS["flag"], 2
            else:
                col, wd = STATE_COLOURS["pending"], 1
            tag = "p%d" % k
            if ph is not None:
                c.create_image(x, 4, image=ph, anchor="nw", tags=tag)
            c.create_rectangle(x - 1, 3, x + w + 1, THUMB_H + 5, outline=col, width=wd, tags=tag)
            if needs and k == idx:                           # the page you are on still needs attention: red inside the yellow
                c.create_rectangle(x + 3, 7, x + w - 3, THUMB_H + 1, outline=STATE_COLOURS["flag"], width=3, tags=tag)
            if k in self.sel:                                # picked: a blue frame and a blue band along the bottom
                if k != idx:
                    c.create_rectangle(x - 1, 3, x + w + 1, THUMB_H + 5, outline=ACCENT, width=3, tags=tag)
                c.create_rectangle(x + 1, THUMB_H - 3, x + w - 1, THUMB_H + 3, fill=ACCENT, outline="", tags=tag)
            if j.edits:
                c.create_oval(x + 3, 7, x + 11, 15, fill="#0a84ff", outline="", tags=tag)         # hand-edited
            if needs:
                c.create_text(x + w - 3, 11, text="!", fill=STATE_COLOURS["flag"], anchor="e", font=("Segoe UI", 11, "bold"), tags=tag)
            c.create_text(x + w // 2, THUMB_H + 15, text=str(k + 1), fill=FG if k == idx else MUTED, font=("Segoe UI", 9), tags=tag)
            c.create_text(x + w // 2, THUMB_H + 28, text=j.mark, fill=MARK_COLOURS.get(j.mark, MUTED), font=("Segoe UI", 8), tags=tag)
            c.tag_bind(tag, "<Button-1>", lambda e, k=k: (self._hide_tip(), self.on_pick(k)))
            if self.on_select:
                c.tag_bind(tag, "<Control-Button-1>", lambda e, k=k: (self._hide_tip(), self.on_select(k, "toggle")))
                c.tag_bind(tag, "<Shift-Button-1>", lambda e, k=k: (self._hide_tip(), self.on_select(k, "range")))
            if self.on_hover:
                c.tag_bind(tag, "<Enter>", lambda e, k=k: (self.on_hover(k), self._show_tip(k, e)))
                c.tag_bind(tag, "<Leave>", lambda e: (self.on_hover(None), self._hide_tip()))
            x += w + 8
        n_need = sum(1 for j in jobs if needs_check(j))
        n_other = sum(1 for k, j in enumerate(jobs) if needs_check(j) and k != idx)
        self.lbl.configure(fg=STATE_COLOURS["flag"])
        if len(self.sel) > 1:
            self.lbl.configure(fg=ACCENT, text="%d pages selected: Convert only and Clean N pages act on all of them. Ctrl + click adds or takes off a page, Shift + click a range, Esc clears." % len(self.sel))
        elif n_other:                                          # (other pages to go to: say how many; the page you are ON needs no 'click to open')
            self.lbl.configure(text="%d %spage(s) need attention - outlined in red; click one to open it" % (n_other, "other " if n_need > n_other else ""))
        elif n_need:
            self.lbl.configure(text="This page needs a check - see the note in the middle panel")
        else:
            self.lbl.configure(text="")
        c.configure(scrollregion=(0, 0, x + 6, THUMB_H + 36))
        self._strip_w = x + 6
        self.pos_lbl.configure(text=("Page %d of %d" % (idx + 1, len(jobs))) if 0 <= idx < len(jobs) else
                               ("%d pages" % len(jobs) if jobs else ""))
        self._place_mark()
        if 0 <= idx < len(jobs):                                            # keep the current page in view
            try:
                bb = c.bbox("p%d" % idx)
                if bb:
                    lo, hi = c.xview()
                    width = max(x + 6, 1)
                    if bb[0] / width < lo or bb[2] / width > hi:
                        c.xview_moveto(max(0.0, (bb[0] - 40) / width))
            except Exception:
                pass


SHEET_BUTTON_TEXT = "Before / after sheet  (A)"     # (v0.36.94: was "Show all pages"; in the ... menu at the bottom right)
SHEET_BUTTON_TIP = ("Show all pages (A): the before / after sheet of every saved page, the one that pops up after a batch. Click a page on it to open that page; "
                    "this button brings the sheet back.")
DONE_QUESTION = "Are you done with these images?"
DONE_YES, DONE_NO = "Yes, I'm done - clear them", "No, keep editing"


class ContactSheet(tk.Toplevel):
    """Before / after thumbnails of every page, to spot a page that went wrong. Click a page to open it (that is 'keep editing').
    With `on_done`, the bottom of the window asks 'Are you done with these images?': Yes -> on_done(True) (the program clears the
    deck for the next images), No -> on_done(False) (everything stays open for more edits). With `ask_on_close` (the sheet that pops up
    by itself after a batch), closing the window without answering asks the same question in a message box."""

    def __init__(self, app, jobs, on_pick, on_done=None, ask_on_close=False, status_of=None, on_resave=None):
        super().__init__(app)
        self._status_of = status_of
        self.title("All pages - before and after")
        self.geometry("1100x760")
        self.configure(bg=BG)
        self._on_pick, self._on_done, self._ask_on_close, self._answered = on_pick, on_done, ask_on_close, False
        ttk.Label(self, text="Original (left) and cleaned (right) for every page. Click a page to open it; the 'Show all pages' button (or the A key) brings this sheet back. "
                             "Orange = flagged for a check, blue dot = hand-edited.", foreground=MUTED).pack(anchor="w", padx=10, pady=6)
        if on_resave is not None:                               # v0.36.53: clean every processed page again (asks first)
            self.btn_resave = ttk.Button(self, text="Process all again...", command=lambda: (self.destroy(), on_resave()))
            self.btn_resave.pack(anchor="e", padx=10, pady=(0, 4))
        if on_done is not None:                                 # packed before the picture area so it is never pushed out of the window
            qbar = ttk.Frame(self, padding=(10, 8))
            qbar.pack(side="bottom", fill="x")
            ttk.Label(qbar, text=DONE_QUESTION, font=FONT_B).pack(side="left")
            ttk.Button(qbar, text=DONE_NO, command=lambda: self._answer(False)).pack(side="right")
            ttk.Button(qbar, text=DONE_YES, command=lambda: self._answer(True)).pack(side="right", padx=(0, 8))
            self.protocol("WM_DELETE_WINDOW", self._closed)
        outer = ttk.Frame(self)
        outer.pack(fill="both", expand=True)
        cv = tk.Canvas(outer, bg=BG, highlightthickness=0)
        sb = ttk.Scrollbar(outer, orient="vertical", command=cv.yview)
        cv.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        cv.pack(side="left", fill="both", expand=True)
        bind_wheel(self, lambda n: cv.yview_scroll(n, "units"))     # scrolls while the pointer is over this window only
        self._photos = []
        cw, ch = 250, 190
        per = 4
        for n, (k, j) in enumerate(jobs):
            r, col = divmod(n, per)
            x, y = 10 + col * (cw + 12) + 0, 6 + r * (ch + 12)
            flagged = bool(j.review) and not j.conv
            cv.create_rectangle(x, y, x + cw, y + ch, outline="#ff9f0a" if flagged else "#3a3a3c", width=2 if flagged else 1, tags="c%d" % k)
            for side, im in ((0, j.thumb), (1, after_thumb(j))):
                if im is None:
                    continue
                t = im.copy()
                t.thumbnail((cw // 2 - 8, ch - 30))
                ph = ImageTk.PhotoImage(t)
                self._photos.append(ph)
                cv.create_image(x + 4 + side * (cw // 2), y + 4, image=ph, anchor="nw", tags="c%d" % k)
            cv.create_text(x + 6, y + ch - 22, text="%d  %s%s" % (k + 1, j.rel.name[:26], "  \u25cf" if j.edits else ""), fill=FG,
                           anchor="w", font=("Segoe UI", 8), tags="c%d" % k)
            if self._status_of is not None:                     # v0.36.53: what happened to the file (saved at ..., SAVE FAILED ...)
                try:
                    _st = self._status_of(j)
                except Exception:
                    _st = ""
                cv.create_text(x + 6, y + ch - 9, text=_st[:48], fill="#ff453a" if _st.startswith("SAVE FAILED") else MUTED, anchor="w", font=("Segoe UI", 8), tags="c%d" % k)
            cv.tag_bind("c%d" % k, "<Button-1>", lambda e, k=k: self._pick(k))
        rows = (len(jobs) + per - 1) // per
        cv.configure(scrollregion=(0, 0, 10 + per * (cw + 12), 12 + rows * (ch + 12)))
        try:                                                    # v0.36.36: come to the front (a window opened right after a dialog closed can end up behind the main one)
            self.lift()
            self.attributes("-topmost", True)
            self.after(500, self._not_topmost)
            self.focus_force()
        except Exception:
            pass

    def _not_topmost(self):
        try:
            self.attributes("-topmost", False)
        except Exception:
            pass

    def _pick(self, k):
        """A page was clicked: the person wants to look at it / edit it, so the question is answered ('No')."""
        self._answered = True
        self.destroy()
        self._on_pick(k)

    def _answer(self, done):
        self._answered = True
        self.destroy()
        if self._on_done is not None:
            self._on_done(bool(done))

    def _closed(self):
        """The window was closed without a choice. After a batch that is asked in a message box; the sheet opened by hand just closes."""
        if self._answered or not self._ask_on_close or self._on_done is None:
            self._answered = True
            self.destroy()
            return
        try:
            done = bool(messagebox.askyesno(APP_NAME, DONE_QUESTION + "\n\nYes: the images are cleared, ready for the next ones (the cleaned pages "
                                            "stay saved).\nNo: everything stays open so you can keep editing.", parent=self))
        except Exception:
            done = False
        self._answer(done)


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
            "pencil": "Pencil, texture" if e.get("src") else "Pencil, %s" % ("#%02X%02X%02X" % tuple(e["rgb"][:3]) if e.get("rgb") else "colour"),
            "tape": "Tape smudge removed", "pen": "Pen / pencil mark removed", "untint": "Tint put back" if e.get("back") else "Tint %s taken out" % ("#%02X%02X%02X" % tuple(e["rgb"][:3]) if e.get("rgb") else ""), "whitedots": "White dots filled", "setblack": "True black set",
            "tone": "Contrast %+d / light %+d" % (int(e.get("contrast", 0)), int(e.get("light", 0)))}.get(k, k)
    if k in ("tone", "untint") and e.get("whole"):
        return what + " - whole page"
    if k == "redraw":
        first = (e.get("text") or "").strip().splitlines()[:1]
        what += (" (" + first[0][:18] + ("..." if len(first[0]) > 18 else "") + ")") if first else ""
    return "%s - %s" % (what, where)


COLOUR_REACH = 1.6          # how far 'Match colour' reaches for paler faded colours (never past the original)
COLOUR_WEAK = 0.92          # a page keeping less than this share of the original's colour is a candidate
COLOUR_MIN_GAIN = 0.02      # ... and is listed only if matching would bring back at least this much


def _small_pair(job, side=1000):
    """The cleaned page and its aligned original, reduced to `side` px (float 0..1), or None."""
    clean, ref = job.clean, job.ref                     # read once: a page can be released (set to None) at any moment
    if clean is None or ref is None or ref.shape != clean.shape:
        return None
    s = min(1.0, side / max(clean.shape[:2]))
    f = lambda a: (cv2.resize(a, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else a).astype(np.float32) / 255.0
    return f(ref), f(clean)


def analyse_colour(jobs, progress=None):
    """Colour check of every cleaned page: how much of the original's printed colour each page kept, and what
    'Match colour' would bring back. Returns (rows, median kept). Row = dict(k, job, kept, after, gain, listed).
    Only colour is looked at (lightness is never touched) and nothing is changed."""
    rows = []
    for n, (k, j) in enumerate(jobs):
        if progress:
            progress(n, len(jobs))
        pair = _small_pair(j)
        if pair is None:
            continue
        ref, now = pair
        kept = cc.colour_retention(ref, now)
        if kept is None:
            continue
        after = kept
        if kept < COLOUR_WEAK:
            try:
                matched, _f = cc.restore_colour(ref, now, 1.0, reach=COLOUR_REACH)
                a = cc.colour_retention(ref, matched)
                after = kept if a is None else max(kept, a)
            except Exception:
                pass
        rows.append(dict(k=k, job=j, kept=kept, after=after, gain=after - kept,
                         listed=kept < COLOUR_WEAK and after - kept >= COLOUR_MIN_GAIN))
    med = float(np.median([r["kept"] for r in rows])) if rows else None
    return rows, med


class ColourMatchDialog(tk.Toplevel):
    """'Match colour': checks the colour of every cleaned page against its original, lists the pages whose colour
    came out weaker than the original showed, previews them (ORIGINAL / NOW / MATCHED) and changes nothing until
    you press Apply. Matching only strengthens colour toward what the original showed; lightness is never touched."""

    def __init__(self, app, jobs, on_apply, unloaded=0):
        super().__init__(app)
        self.title("Match colour")
        self.geometry("1100x640")
        self.configure(bg=BG)
        self.app, self.on_apply, self._jobs, self.unloaded = app, on_apply, jobs, unloaded
        self.rows, self.vars, self._photos, self._shown = [], {}, [], None
        self.head = ttk.Label(self, text="Checking the colour of %d page(s)..." % len(jobs), font=FONT_B, padding=(10, 8))
        self.head.pack(anchor="w")
        self.note = ttk.Label(self, foreground=MUTED, padding=(10, 0), wraplength=1050, justify="left",
                              text="Only colour is looked at: lightness, paper, linework and lettering are never touched, and a colour "
                                   "is never pushed past what the original showed. Nothing changes until you press Apply."
                                   + ((" %d saved or skipped page(s) are not loaded, so they are not checked here; open one with "
                                       "Back / Next (it is cleaned again) to include it." % unloaded) if unloaded else ""))
        self.note.pack(anchor="w")
        body = ttk.Frame(self)
        body.pack(fill="both", expand=True, padx=10, pady=8)
        left = ttk.Frame(body)
        left.pack(side="left", fill="y")
        self.list_fr = ttk.Frame(left)
        self.list_fr.pack(fill="y")
        self.view = tk.Canvas(body, bg=BG, highlightthickness=0)
        self.view.pack(side="left", fill="both", expand=True, padx=(12, 0))
        bar = ttk.Frame(self, padding=(10, 6))
        bar.pack(fill="x", side="bottom")
        self.btn_apply = ttk.Button(bar, text="Apply", command=self._apply, state="disabled")
        self.btn_apply.pack(side="right")
        ttk.Button(bar, text="Close", command=self.destroy).pack(side="right", padx=8)
        self.scope = tk.StringVar(value="ticked")
        self.rb_page = ttk.Radiobutton(bar, text="Only the page I'm reviewing" + ((" (page %d)" % (self.cur + 1)) if self.cur >= 0 else ""), value="page", variable=self.scope,
                                       command=self._scope_changed)
        self.rb_page.pack(side="right", padx=8)
        ttk.Radiobutton(bar, text="Ticked pages", value="ticked", variable=self.scope, command=self._scope_changed).pack(side="right", padx=8)
        ttk.Label(bar, text="Apply to:").pack(side="right")
        self._res = None
        self._shown_key = None                                  # (page index, id of its picture) the preview was made from
        self._shown_obj = None
        threading.Thread(target=self._work, daemon=True).start()
        self.after(150, self._poll)
        self.after(600, self._follow)

    @property
    def cur(self):
        """The page on screen in the main window, read when needed (it changes while this window is open)."""
        return self.app.idx

    def _current_row(self):
        """Colour check of the page on screen right now (its picture as it is after any hand fixes), or None when it is not ready."""
        i = self.cur
        if not (0 <= i < len(self.app.jobs)):
            return None
        j = self.app.jobs[i]
        rows, _med = analyse_colour([(i, j)])
        return rows[0] if rows else None

    def _show_current(self):
        """Preview the page being reviewed: ORIGINAL, NOW (its current picture) and MATCHED, whether or not it was listed."""
        i = self.cur
        j = self.app.jobs[i] if 0 <= i < len(self.app.jobs) else None
        self.rb_page.configure(text="Only the page I'm reviewing" + ((" (page %d)" % (i + 1)) if i >= 0 else ""))
        r = self._current_row()
        self.view.delete("all")
        if r is None:
            self._shown_key = (i, id(j.clean) if j is not None else None)
            self._shown_obj = j.clean if j is not None else None
            self.view.create_text(4, 4, anchor="nw", fill=FG, font=FONT_B, width=600,
                                  text="Page %d cannot be compared yet: it is still being cleaned, or its original could not be lined up with "
                                       "the cleaned picture (or it has hardly any printed colour). Wait a moment, or go to another page." % (i + 1))
            self.btn_apply.configure(state="disabled")
            return
        self._shown_key = (i, id(j.clean))
        self._shown_obj = j.clean                               # keeps that picture alive, so its id can never be reused by a newer one
        self._preview(r)
        self.btn_apply.configure(state="normal")

    def _scope_changed(self):
        if self.scope.get() == "page":
            self._show_current()
        else:
            listed = [r for r in self.rows if r["listed"]]
            if listed:
                self._preview(next((r for r in listed if r["k"] == self.cur), listed[0]))
            self.btn_apply.configure(state="normal" if self.rows else "disabled")

    def _follow(self):
        """While 'only the page I'm reviewing' is chosen, keep the preview on the page on screen (it follows Back / Next and any hand fix)."""
        try:
            if not self.winfo_exists():
                return
            if self.scope.get() == "page" and self._res is not None:
                i = self.cur
                j = self.app.jobs[i] if 0 <= i < len(self.app.jobs) else None
                key = (i, id(j.clean) if j is not None else None)
                if key != self._shown_key:
                    self._show_current()
            self.after(600, self._follow)
        except Exception:
            pass

    def _work(self):
        try:
            self._res = analyse_colour(self._jobs)
        except Exception:
            self._res = ([], None)

    def _poll(self):
        if self._res is None:
            self.after(150, self._poll)
            return
        self.rows, med = self._res
        listed = [r for r in self.rows if r["listed"]]
        if not self.rows:
            self.head.configure(text="No colour to compare yet.")
            self.note.configure(text="Colour is compared on pages that have been cleaned and have enough printed colour. "
                                     "Open or finish a few pages first, then try again.")
            self.scope.set("page")                              # the page on screen can still be tried on its own
            self._show_current()
            return
        self.head.configure(text="Colour kept from the originals: %d%% typical across %d pages.  %s" % (
            round(100 * (med or 0)), len(self.rows),
            ("%d page(s) came out weaker than the rest:" % len(listed)) if listed else "No page needs matching."))
        for r in listed:
            k = r["k"]
            self.vars[k] = tk.BooleanVar(value=True)
            row = ttk.Frame(self.list_fr)
            row.pack(fill="x", pady=1)
            ttk.Checkbutton(row, variable=self.vars[k]).pack(side="left")
            lbl = ttk.Label(row, cursor="hand2", text="Page %d   %d%% -> about %d%%" % (k + 1, round(100 * r["kept"]), round(100 * r["after"])))
            lbl.pack(side="left")
            lbl.bind("<Button-1>", lambda e, r=r: self._preview(r))
        self.btn_apply.configure(state="normal")
        if self.scope.get() == "page":
            self._show_current()
        elif listed:
            first = next((r for r in listed if r["k"] == self.cur), listed[0])     # start on the page on screen when it is listed
            self._preview(first)
        else:
            self.scope.set("page")                              # nothing was listed: offer the page on screen instead of an empty window
            self._show_current()

    def _preview(self, r):
        pair = _small_pair(r["job"], 520)
        if pair is None:
            return
        ref, now = pair
        try:
            matched, _f = cc.restore_colour(ref, now, 1.0, reach=COLOUR_REACH)
        except Exception:
            matched = now
        self.view.delete("all")
        self._photos = []
        try:
            avail = int(self.view.winfo_height()) - 64
        except Exception:
            avail = 520
        side = max(260, min(520, avail if avail > 100 else 520))      # fit the visible canvas so nothing is cut off
        mine = "you are reviewing this page" if r["k"] == self.cur else "you are on page %d" % (self.cur + 1)
        extra = "" if r["listed"] else " - this page does not need matching, so the change is small"
        self.view.create_text(4, 2, anchor="nw", fill=FG, font=FONT_B, text="Previewing page %d (%s): colour kept %d%% now, about %d%% matched%s." % (
            r["k"] + 1, mine, round(100 * r["kept"]), round(100 * r["after"]), extra))
        x = 0
        for title, a in (("ORIGINAL", ref), ("NOW", now), ("MATCHED", matched)):
            im = Image.fromarray(np.clip(a * 255 + 0.5, 0, 255).astype(np.uint8))
            im.thumbnail((330, side))
            ph = ImageTk.PhotoImage(im)
            self._photos.append(ph)
            self.view.create_text(x + 4, 24, text=title, fill=FG, anchor="nw", font=FONT_B)
            self.view.create_image(x, 44, image=ph, anchor="nw")
            x += im.width + 10

    def _apply(self):
        if self.scope.get() == "page":
            i = self.cur
            j = self.app.jobs[i] if 0 <= i < len(self.app.jobs) else None
            if j is None or j.clean is None or j.ref is None or j.ref.shape != j.clean.shape:
                self.view.delete("all")
                self.view.create_text(4, 4, anchor="nw", fill=FG, font=FONT_B, width=600,
                                      text="The page on screen is not ready to be matched (still being cleaned, or no original to compare). "
                                           "Wait a moment and press Apply again.")
                return
            ks = [i]
        else:
            ks = [r["k"] for r in self.rows if r["listed"] and self.vars.get(r["k"]) is not None and self.vars[r["k"]].get()]
        self.destroy()
        self.on_apply(ks)


def _win_pick_folders(owner, title, start):
    """v0.36.70: Windows' own folder window with several folders allowed (IFileOpenDialog; tkinter's askdirectory takes one only). Returns the chosen paths, [] = cancelled; raises when
    it cannot be used. Runs in a thread of its own (see pick_folders): `owner` is the window handle it belongs to, or None."""
    import ctypes
    from ctypes import wintypes as wt
    ole, shell = ctypes.WinDLL("ole32"), ctypes.WinDLL("shell32")
    HR, P, U = ctypes.c_long, ctypes.c_void_p, ctypes.c_ulong
    ole.CoInitializeEx.argtypes, ole.CoInitializeEx.restype = [P, U], HR
    ole.CoCreateInstance.argtypes, ole.CoCreateInstance.restype = [P, P, U, P, P], HR
    ole.CoTaskMemFree.argtypes, ole.CoTaskMemFree.restype = [P], None
    shell.SHCreateItemFromParsingName.argtypes, shell.SHCreateItemFromParsingName.restype = [ctypes.c_wchar_p, P, P, P], HR

    def guid(text):
        import uuid
        return (ctypes.c_byte * 16).from_buffer_copy(uuid.UUID(text).bytes_le)

    def call(obj, slot, types=(), *args):
        """Method number `slot` of a COM object (the numbers are the order in Windows' shobjidl_core.h)."""
        table = ctypes.cast(ctypes.cast(obj, ctypes.POINTER(P))[0], ctypes.POINTER(P))
        return ctypes.WINFUNCTYPE(HR, P, *types)(table[slot])(obj, *args)

    def ok(hr, what):
        if hr < 0:
            raise OSError("%s failed (0x%08X)" % (what, hr & 0xFFFFFFFF))

    ok(ole.CoInitializeEx(None, 0x2 | 0x4), "CoInitializeEx")                       # apartment threaded, no OLE1
    held = []                                                                       # every object got is let go again, last one first
    try:
        dlg = P()
        ok(ole.CoCreateInstance(guid("DC1C5A9C-E88A-4DDE-A5A1-60F82A20AEF7"), None, 1, guid("D57C7288-D4AD-4768-BE02-9D969532D960"), ctypes.byref(dlg)), "FileOpenDialog")
        held.append(dlg)
        flags = U()
        ok(call(dlg, 10, [P], ctypes.byref(flags)), "GetOptions")
        ok(call(dlg, 9, [U], flags.value | 0x20 | 0x40 | 0x200 | 0x800 | 0x8), "SetOptions")      # folders, real ones only, several, must exist, leave the current folder alone
        call(dlg, 17, [ctypes.c_wchar_p], title)                                    # SetTitle
        if start and os.path.isdir(start):
            item = P()
            if shell.SHCreateItemFromParsingName(os.path.normpath(start), None, guid("43826D1E-E718-42EE-BC55-A1E261C37BFE"), ctypes.byref(item)) >= 0 and item:
                held.append(item)
                call(dlg, 12, [P], item)                                            # SetFolder
        hr = call(dlg, 3, [wt.HWND], owner)                                         # Show: waits until the window is closed
        if hr & 0xFFFFFFFF == 0x800704C7:                                           # cancelled
            return []
        ok(hr, "Show")
        items, n, out = P(), U(), []
        ok(call(dlg, 27, [P], ctypes.byref(items)), "GetResults")
        held.append(items)
        ok(call(items, 7, [P], ctypes.byref(n)), "GetCount")
        for i in range(n.value):
            item, name = P(), P()
            ok(call(items, 8, [U, P], i, ctypes.byref(item)), "GetItemAt")
            held.append(item)
            ok(call(item, 5, [U, P], 0x80058000, ctypes.byref(name)), "GetDisplayName")      # the full path
            out.append(ctypes.wstring_at(name.value))
            ole.CoTaskMemFree(name)
        return out
    finally:
        for obj in reversed(held):
            call(obj, 2)                                                            # Release
        ole.CoUninitialize()


def pick_folders(parent, title, start=None):
    """Ask for one folder or several: a list of paths, [] = cancelled. On Windows its own folder window (Ctrl or Shift + click takes several); elsewhere, or if that window cannot be
    used, tkinter's (one folder). The Windows one runs in its own thread while this one keeps the program's windows alive: shown from tkinter's thread, its message loop could call back
    into tkinter at a moment Python does not expect, and end the program."""
    if sys.platform == "win32":
        box = {}
        try:
            import ctypes
            u = ctypes.WinDLL("user32")
            u.GetAncestor.argtypes, u.GetAncestor.restype = [ctypes.c_void_p, ctypes.c_uint], ctypes.c_void_p
            owner = u.GetAncestor(parent.winfo_id(), 2)                             # the real window round tkinter's

            def work():
                try:
                    box["got"] = _win_pick_folders(owner, title, start)
                except BaseException as e:
                    box["error"] = "%s: %s" % (type(e).__name__, e)
            t = threading.Thread(target=work, daemon=True, name="folder-window")
            t.start()
            while t.is_alive():
                parent.update()
                time.sleep(0.01)
        except tk.TclError:                                                         # the program was closed meanwhile
            return []
        except Exception as e:
            box.setdefault("error", "%s: %s" % (type(e).__name__, e))
        if "got" in box:
            return box["got"]
        log_error("folder window: %s (the one-folder window is used instead)" % box.get("error"))
    d = filedialog.askdirectory(parent=parent, title=title, mustexist=True, initialdir=start)
    return [d] if d else []


class FoldersDialog(tk.Toplevel):
    """'Open folders': pick one folder or several. Add them one or several at a time (v0.36.70), or add all the sub-folders of a parent folder at once
    (a folder of comics). Each folder is cleaned as its own comic."""

    def __init__(self, app, on_open, start_dir=None, exclude=None):
        super().__init__(app)
        self.title("Open folders")
        self.configure(bg=BG)
        self.app, self.on_open, self.start_dir = app, on_open, start_dir
        self.picks = cc.FolderPicks(exclude)
        self._picking = False
        try:
            self.transient(app)
        except Exception:
            pass
        ttk.Label(self, text="Choose the folder(s) of comic pages to clean", font=FONT_B, padding=(14, 12, 14, 2)).pack(anchor="w")
        ttk.Label(self, foreground=MUTED, padding=(14, 0, 14, 8), wraplength=560, justify="left",
                  text="Each folder is cleaned as its own comic (its first page is the cover, and its pages are matched to each other). "
                       + ("In the \"Add folders...\" window, hold Ctrl and click to choose several. " if sys.platform == "win32" else "") +
                       "Use \"Add all sub-folders of...\" to take every comic inside a folder at once.").pack(anchor="w")
        bar = ttk.Frame(self, padding=(14, 8, 14, 14))
        bar.pack(fill="x", side="bottom")
        self.btn_open = ttk.Button(bar, text="Open", command=self._open, padding=(18, 6), state="disabled")
        self.btn_open.pack(side="right")
        ttk.Button(bar, text="Cancel", command=self.destroy, padding=(18, 6)).pack(side="right", padx=(0, 10))
        self.lbl_total = ttk.Label(bar, text="", foreground=MUTED)
        self.lbl_total.pack(side="left")
        body = ttk.Frame(self, padding=(14, 0, 14, 0))
        body.pack(fill="both", expand=True)
        self.box = tk.Listbox(body, selectmode="extended", width=84, height=12, activestyle="none")
        sb = ttk.Scrollbar(body, orient="vertical", command=self.box.yview)
        self.box.configure(yscrollcommand=sb.set)
        self.box.pack(side="left", fill="both", expand=True)
        sb.pack(side="left", fill="y")
        side = ttk.Frame(body, padding=(10, 0, 0, 0))
        side.pack(side="left", fill="y")
        for text, cmd in (("Add folders..." if sys.platform == "win32" else "Add folder...", self._add_one), ("Add all sub-folders of...", self._add_children),
                          ("Remove selected", self._remove), ("Clear", self._clear)):
            ttk.Button(side, text=text, command=cmd).pack(fill="x", pady=2)
        self.bind("<Return>", lambda e: self._open())
        self.bind("<Escape>", lambda e: self.destroy())
        self.bind("<Delete>", lambda e: self._remove())
        self._refresh()
        try:
            self.grab_set()
        except Exception:
            pass
        self.after(150, self._add_one)                    # the usual first step: choose a folder

    def _where(self):
        last = self.picks.items[-1].parent if self.picks.items else None
        if last is None and self.start_dir and self.picks.count_images(self.start_dir):
            last = Path(self.start_dir).parent            # v0.36.70: the last comic opened: start beside it, where the other comics are, not inside it
        return str(last or self.start_dir or "") or None

    def _add_one(self):
        if self._picking:                                 # its window is open already
            return
        self._picking = True
        try:
            got = pick_folders(self, "Add folders of comic pages (Ctrl + click takes several)" if sys.platform == "win32" else "Add a folder of comic pages", self._where())
        finally:
            self._picking = False
        if got and self.winfo_exists():
            new = [d for d in sorted(got, key=lambda p: cc.natural_key(Path(p))) if self.picks.add(d)]
            self._refresh()
            if not new:
                messagebox.showinfo(APP_TITLE, "That folder is already in the list." if len(got) == 1 else "Those folders are already in the list.", parent=self)

    def _add_children(self):
        d = filedialog.askdirectory(parent=self, title="Choose a folder that holds the comic folders", mustexist=True, initialdir=self._where())
        if d:
            n = self.picks.add_children(d)
            if not n:
                messagebox.showinfo(APP_TITLE, "No new sub-folders with pages (jpg, png, webp, bmp, tif) were found in that folder.", parent=self)
            self._refresh()

    def _remove(self):
        self.picks.remove(self.box.curselection())
        self._refresh()

    def _clear(self):
        self.picks.clear()
        self._refresh()

    def _refresh(self):
        self.box.delete(0, "end")
        for i in range(len(self.picks.items)):
            self.box.insert("end", self.picks.label(i))
        n = len(self.picks.items)
        self.lbl_total.configure(text="%d folder(s), %d page(s)" % (n, self.picks.total_pages()) if n else "No folder chosen yet")
        self.btn_open.configure(state="normal" if n else "disabled")

    def _open(self):
        items = list(self.picks.items)
        if not items:
            return
        self.destroy()
        self.on_open(items)


class WhyPopup(tk.Toplevel):
    """v0.37.31 'Why did it do that?': what changed one spot of the page - the original colour, each cleaning step that moved it (largest first marked
    with a bar), any hand fix there, and the colour now. Read from the small step pictures, so it is a guide, not exact pixel values."""

    def __init__(self, app, x, y, steps, hand, now, orig, moved, have_trace):
        super().__init__(app)
        self.title("Why did it do that?")
        self.configure(bg=BG)
        try:
            self.transient(app)
        except Exception:
            pass
        self.steps, self.hand = steps, hand
        hexc = lambda c: "#%02x%02x%02x" % tuple(int(min(max(v, 0), 255)) for v in c[:3])
        top = ttk.Frame(self, padding=(14, 12, 14, 4))
        top.pack(fill="x")
        ttk.Label(top, text="What changed this spot (%d%% across, %d%% down)" % (round(x * 100), round(y * 100)), font=FONT_B).pack(anchor="w")
        sw = ttk.Frame(self, padding=(14, 2, 14, 6))
        sw.pack(fill="x")
        for name, c in (("Original", orig), ("Now", now)):
            if c is None:
                continue
            tk.Label(sw, bg=hexc(c), width=4, relief="flat").pack(side="left", padx=(0, 4))
            ttk.Label(sw, text="%s %s" % (name, hexc(c).upper())).pack(side="left", padx=(0, 16))
        body = ttk.Frame(self, padding=(14, 0, 14, 6))
        body.pack(fill="both", expand=True)
        if not have_trace:
            ttk.Label(body, foreground=MUTED, wraplength=520, justify="left",
                      text="This page's cleaning steps are not known any more (it was cleaned in an earlier session). Process it again to see them.").pack(anchor="w")
        elif not steps:
            ttk.Label(body, foreground=MUTED, text="No cleaning step changed this spot noticeably.").pack(anchor="w")
        else:
            big = max(d["moved"] for d in steps)
            for d in steps:
                row = ttk.Frame(body)
                row.pack(fill="x", pady=1)
                cv = tk.Canvas(row, width=90, height=12, bg=BG, highlightthickness=0)
                cv.pack(side="left", padx=(0, 8))
                cv.create_rectangle(0, 2, max(2, int(88 * d["moved"] / max(big, 1e-6))), 10, fill="#0a84ff" if d is not max(steps, key=lambda t: t["moved"]) else "#ff9f0a", width=0)
                tk.Label(row, bg=hexc(d["before"]), width=2).pack(side="left")
                ttk.Label(row, text="\u2192").pack(side="left")
                tk.Label(row, bg=hexc(d["after"]), width=2).pack(side="left", padx=(0, 8))
                way = "lighter" if d["lighter"] > 1.5 else ("darker" if d["lighter"] < -1.5 else "colour only")
                ttk.Label(row, text="%s: %s (changed %d of 255, %s)%s" % (d["step"], d["detail"], round(d["moved"]), way,
                                                                    "  ~position approximate" if d.get("approx") else ""), wraplength=470, justify="left").pack(side="left", anchor="w")
        if hand:
            ttk.Label(body, text="Hand fixes here: " + "; ".join(hand), wraplength=560, justify="left").pack(anchor="w", pady=(8, 0))
        ttk.Label(self, foreground=MUTED, padding=(14, 4, 14, 0), wraplength=560, justify="left",
                  text="Read from small step pictures, so the colours are a guide. To change what a step does, use its row in the Changes list.").pack(anchor="w")
        bar = ttk.Frame(self, padding=(14, 8, 14, 12))
        bar.pack(fill="x")
        ttk.Button(bar, text="Close", command=self.destroy, padding=(16, 5)).pack(side="right")
        self.bind("<Escape>", lambda e: self.destroy())
        try:
            px_, py_ = app.winfo_pointerx(), app.winfo_pointery()
            self.update_idletasks()
            self.geometry("+%d+%d" % (max(0, px_ + 20), max(0, py_ - 40)))
        except Exception:
            pass


DAMAGE_WORD = {"pen": "Pen mark", "stain": "Stain", "tape": "Tape", "crease": "Fold"}


class DamageDialog(tk.Toplevel):
    """v0.37.41: what Find damage found on the page - each place before and after, ticked; Fix ticked fixes them."""
    THUMB = 220

    def __init__(self, app, job, rows, on_fix):
        super().__init__(app)
        self.title("Find damage")
        self.configure(bg=BG)
        self.app, self.job, self.rows, self.on_fix = app, job, rows, on_fix
        self._photos = []
        try:
            self.transient(app)
        except Exception:
            pass
        ttk.Label(self, text="Possible damage on this page", font=FONT_B, padding=(14, 12, 14, 2)).pack(anchor="w")
        ttk.Label(self, foreground=MUTED, padding=(14, 0, 14, 8), wraplength=700, justify="left",
                  text="Each place as it is (left, or on top) and fixed. Tick what is damage; leave what is part of the art. Each fix can be "
                       "undone on its own (Z, or the Changes list).").pack(anchor="w")
        bar = ttk.Frame(self, padding=(14, 8, 14, 14))
        bar.pack(fill="x", side="bottom")
        self.btn_ok = ttk.Button(bar, text="Fix ticked", command=self._ok, padding=(18, 6))
        self.btn_ok.pack(side="right")
        ttk.Button(bar, text="Cancel", command=self.destroy, padding=(18, 6)).pack(side="right", padx=(0, 10))
        body = ttk.Frame(self, padding=(14, 0, 14, 0))
        body.pack(fill="both", expand=True)
        self.vars = []
        H, W = job.clean.shape[:2]
        for k, r in enumerate(rows):
            v = tk.BooleanVar(value=r.get("kind", "pen") == "pen")      # (v0.37.63: stains, tape and folds are less certain: you tick them)
            v.trace_add("write", lambda *a: self._count())
            self.vars.append(v)
            cell = ttk.Frame(body, padding=6)
            cell.grid(row=k // 2, column=k % 2, sticky="nw")
            x0, y0, x1, y1 = r["box"]
            px, py = 0.25 * (x1 - x0) + 0.01, 0.25 * (y1 - y0) + 0.01        # (v0.37.63: with a little of what is round it)
            x0, y0, x1, y1 = max(0.0, x0 - px), max(0.0, y0 - py), min(1.0, x1 + px), min(1.0, y1 + py)
            bx = (int(x0 * W), int(y0 * H), max(int(x1 * W), int(x0 * W) + 2), max(int(y1 * H), int(y0 * H) + 2))
            try:
                a = Image.fromarray(job.clean[bx[1]:bx[3], bx[0]:bx[2]])
                b = Image.fromarray(r["after"][bx[1]:bx[3], bx[0]:bx[2]])
                if a.width > 3 * a.height:                                # (a fold across the page: one above the other)
                    both = Image.new("RGB", (a.width, a.height * 2 + 10), (40, 40, 42))
                    both.paste(b, (0, a.height + 10))
                else:
                    both = Image.new("RGB", (a.width * 2 + 6, a.height), (40, 40, 42))
                    both.paste(b, (a.width + 6, 0))
                both.paste(a, (0, 0))
                both.thumbnail((self.THUMB * 2, self.THUMB))
                ph = ImageTk.PhotoImage(both)
                self._photos.append(ph)
                lbl = tk.Label(cell, image=ph, bg=BG, cursor="hand2")
                lbl.pack()
                lbl.bind("<Button-1>", lambda e, v=v: v.set(not v.get()))
            except Exception:
                pass
            ttk.Checkbutton(cell, text="%s %d (%s %s)" % (DAMAGE_WORD.get(r.get("kind"), "Mark"), k + 1, "top" if (y0 + y1) < 0.68 else ("bottom" if (y0 + y1) > 1.32 else "middle"),
                                                            "left" if (x0 + x1) < 0.68 else ("right" if (x0 + x1) > 1.32 else "centre")),
                            variable=v).pack(anchor="w")
        self._count()
        self.bind("<Escape>", lambda e: self.destroy())
        try:
            self.grab_set()
        except Exception:
            pass

    def _count(self):
        n = sum(1 for v in self.vars if v.get())
        self.btn_ok.configure(text="Fix %d ticked" % n, state="normal" if n else "disabled")

    def picked(self):
        return [r for r, v in zip(self.rows, self.vars) if v.get()]

    def _ok(self):
        rows = self.picked()
        self.destroy()
        if rows:
            self.on_fix(self.job, rows)


class RecipesDialog(tk.Toplevel):
    """v0.37.40: the book recipes saved (one per series), what each holds, and Delete."""

    def __init__(self, app):
        super().__init__(app)
        self.title("Book recipes")
        self.configure(bg=BG)
        self.app = app
        try:
            self.transient(app)
        except Exception:
            pass
        ttk.Label(self, text="Book recipes", font=FONT_B, padding=(14, 12, 14, 2)).pack(anchor="w")
        ttk.Label(self, foreground=MUTED, padding=(14, 0, 14, 8), wraplength=520, justify="left",
                  text="A comic you open whose name is of one of these series (its name without the issue number) starts from its recipe: "
                       "the settings, file type and page types. Make one with More > Save as book recipe.").pack(anchor="w")
        self.lst = tk.Listbox(self, height=10, width=60, bg="#1c1c1e", fg="#f2f2f7", selectbackground="#0a84ff", highlightthickness=0)
        self.lst.pack(fill="both", expand=True, padx=14)
        self.lbl = ttk.Label(self, text="", foreground=MUTED, padding=(14, 6, 14, 0), wraplength=520, justify="left")
        self.lbl.pack(anchor="w")
        bar = ttk.Frame(self, padding=(14, 8, 14, 14))
        bar.pack(fill="x")
        ttk.Button(bar, text="Close", command=self.destroy).pack(side="right")
        self.btn_del = ttk.Button(bar, text="Delete", command=self._delete)
        self.btn_del.pack(side="left")
        self.lst.bind("<<ListboxSelect>>", lambda e: self._show())
        self.bind("<Escape>", lambda e: self.destroy())
        self._fill()

    def _fill(self):
        self.recs = self.app._recipes()
        self.names = sorted(self.recs, key=str.lower)
        self.lst.delete(0, "end")
        for n in self.names:
            self.lst.insert("end", n)
        if not self.names:
            self.lbl.configure(text="No recipes saved yet.")
        self.btn_del.configure(state="normal" if self.names else "disabled")

    def _show(self):
        sel = self.lst.curselection()
        if not sel:
            return
        r = self.recs.get(self.names[sel[0]]) or {}
        o = r.get("options") or {}
        bits = ["file type %s" % FMT_LABELS.get(r.get("format"), r.get("format") or "?")]
        if "vibrance" in o:
            bits.append("colour enrichment %.1f" % float(o["vibrance"]))
        if r.get("cover_kind"):
            bits.append("cover: %s" % KIND_SHORT.get(r["cover_kind"], r["cover_kind"]))
        if r.get("inside_kind"):
            bits.append("inside pages: %s" % KIND_SHORT.get(r["inside_kind"], r["inside_kind"]))
        self.lbl.configure(text="; ".join(bits) + "; and the rest of Settings.")

    def _delete(self):
        sel = self.lst.curselection()
        if not sel:
            return
        recs = dict(self.recs)
        recs.pop(self.names[sel[0]], None)
        cc.save_config({"recipes": recs})
        self._fill()


class SimilarPagesDialog(tk.Toplevel):
    """v0.37.31 ('fix once, apply to the whole book'): the pages of the book that look like they need the trim / rotate just made, each with a tick box
    (the ones that match are ticked), a small picture with the cut (red) or added paper (green) drawn on it, and why it was or wasn't picked."""
    THUMB = 150

    def __init__(self, app, rows, edits, on_apply, what=None):
        super().__init__(app)
        self.title("Apply to similar pages")
        self.configure(bg=BG)
        self.app, self.rows, self.edits, self.on_apply = app, rows, edits, on_apply
        self._photos = []
        try:
            self.transient(app)
        except Exception:
            pass
        what = what or "; ".join(geometry_text(e) for e in edits)
        ttk.Label(self, text="Apply the same to other pages of this book", font=FONT_B, padding=(14, 12, 14, 2)).pack(anchor="w")
        ttk.Label(self, foreground=MUTED, padding=(14, 0, 14, 8), wraplength=760, justify="left",
                  text="This page: %s. Ticked pages look like they need the same (for a trim: the same strip along that edge, or the same scan size; "
                       "for a page's choices: the same kind of page). "
                       "Untick any that don't. A processed page is processed again with it; the others get it when they are processed. "
                       "Each page can undo it on its own (Changes list or Z)." % what).pack(anchor="w")
        bar = ttk.Frame(self, padding=(14, 8, 14, 14))
        bar.pack(fill="x", side="bottom")
        self.btn_ok = ttk.Button(bar, text="Apply", command=self._ok, padding=(18, 6))
        self.btn_ok.pack(side="right")
        ttk.Button(bar, text="Cancel", command=self.destroy, padding=(18, 6)).pack(side="right", padx=(0, 10))
        ttk.Button(bar, text="Tick all", command=lambda: self._all(True)).pack(side="left")
        ttk.Button(bar, text="Untick all", command=lambda: self._all(False)).pack(side="left", padx=(8, 0))
        self.lbl_n = ttk.Label(bar, text="", foreground=MUTED)
        self.lbl_n.pack(side="left", padx=(14, 0))
        body = ttk.Frame(self, padding=(14, 0, 14, 0))
        body.pack(fill="both", expand=True)
        self.cv = tk.Canvas(body, bg=BG, highlightthickness=0, width=780, height=520)
        sb = ttk.Scrollbar(body, orient="vertical", command=self.cv.yview)
        self.cv.configure(yscrollcommand=sb.set)
        self.cv.pack(side="left", fill="both", expand=True)
        sb.pack(side="left", fill="y")
        self.inner = ttk.Frame(self.cv)
        self.cv.create_window(0, 0, anchor="nw", window=self.inner)
        self.inner.bind("<Configure>", lambda e: self.cv.configure(scrollregion=self.cv.bbox("all")))
        self.cv.bind("<MouseWheel>", lambda e: self.cv.yview_scroll(-1 if e.delta > 0 else 1, "units"))
        self.vars = []
        per = 4
        for k, r in enumerate(rows):
            v = tk.BooleanVar(value=bool(r["pick"]))
            v.trace_add("write", lambda *a: self._count())
            self.vars.append(v)
            cell = ttk.Frame(self.inner, padding=6)
            cell.grid(row=k // per, column=k % per, sticky="nw")
            img = self._thumb(r)
            if img is not None:
                lbl = tk.Label(cell, image=img, bg=BG, cursor="hand2")
                lbl.pack()
                lbl.bind("<Button-1>", lambda e, v=v: v.set(not v.get()))
            ttk.Checkbutton(cell, text=r["name"], variable=v).pack(anchor="w")
            ttk.Label(cell, text=r["why"], foreground=MUTED, wraplength=self.THUMB + 20, justify="left").pack(anchor="w")
        self._count()
        self.bind("<Escape>", lambda e: self.destroy())
        try:
            self.grab_set()
        except Exception:
            pass

    def _thumb(self, r):
        im = r.get("thumb")
        if im is None:
            return None
        try:
            im = im.convert("RGB").copy()
            im.thumbnail((self.THUMB, self.THUMB))
            d = ImageDraw.Draw(im)
            w, h = im.size
            for e in self.edits:
                if e.get("kind") != "trim":
                    continue
                f = list(e["frac"])
                if r.get("mirrored"):
                    f = [f[2], f[1], f[0], f[3]]
                for i, v in enumerate(f):
                    if v == 0:
                        continue
                    n = max(2, int(round(abs(v) * (w if i in (0, 2) else h))))
                    box = [(0, 0, n, h), (0, 0, w, n), (w - n, 0, w, h), (0, h - n, w, h)][i]
                    d.rectangle(box, outline=(255, 69, 58) if v > 0 else (48, 209, 88), width=2)
            ph = ImageTk.PhotoImage(im)
            self._photos.append(ph)
            return ph
        except Exception:
            return None

    def _all(self, on):
        for v in self.vars:
            v.set(on)

    def _count(self):
        n = sum(1 for v in self.vars if v.get())
        self.lbl_n.configure(text="%d of %d page(s) ticked" % (n, len(self.vars)))
        self.btn_ok.configure(text="Apply to %d page(s)" % n, state="normal" if n else "disabled")

    def picked(self):
        return [r for r, v in zip(self.rows, self.vars) if v.get()]

    def _ok(self):
        rows = self.picked()
        self.destroy()
        if rows:
            self.on_apply(rows, self.edits)


class TrimRotateDialog(tk.Toplevel):
    """'Trim / rotate': cut a strip off any side and turn / straighten the page. Each side is a percentage of that side's length, so what you
    see is what is cut whatever the page size; a red band on the preview shows each strip. Rotation: 90-degree turns and a fine straighten
    (the empty corners get the page's own edge colour). Apply puts it on the page (Z undoes, Full reset takes it off)."""

    SIDES = (("Left", "left"), ("Top", "top"), ("Right", "right"), ("Bottom", "bottom"))
    MAX_PCT = 30.0
    MIN_PCT = -30.0     # v0.37.29 ('Allow trim to use negative values to add paper border to pages when needed'): below 0 adds plain paper

    def __init__(self, app, job, on_apply):
        super().__init__(app)
        self.title("Trim / rotate this page")
        self.configure(bg=BG)
        self.app, self.on_apply = app, on_apply
        self.quarter = 0
        self._photo = None
        try:
            img = Image.fromarray(job.clean)
            img.thumbnail((420, 520), Image.LANCZOS)
        except Exception:
            img = Image.new("RGB", (4, 4), (255, 255, 255))
        self.base = img
        try:
            self.k = float(job.clean.shape[1]) / max(img.width, 1)          # preview pixels -> real pixels
        except Exception:
            self.k = 1.0
        self.vars = {k: tk.DoubleVar(value=0.0) for _n, k in self.SIDES}
        self.var_angle = tk.DoubleVar(value=0.0)
        self.var_keep = tk.BooleanVar(value=False)                # off: the strip is really cut off and the page gets smaller (on: it is painted over with paper)
        self.lbl_px = {}
        # buttons first (at the bottom), so a small window or a scaled display shrinks the preview, never the buttons
        bar = ttk.Frame(self, padding=(16, 10, 16, 14))
        bar.pack(fill="x", side="bottom")
        self.btn_apply = ttk.Button(bar, text="Apply", command=self._apply, padding=(18, 6))
        self.btn_apply.pack(side="right")
        self.btn_similar = ttk.Button(bar, text="Apply + similar pages...", command=lambda: self._apply(similar=True), padding=(12, 6))
        self.btn_similar.pack(side="right", padx=(0, 10))          # v0.37.31: this page, then the pages of the book that need the same
        ttk.Button(bar, text="Close", command=self.destroy, padding=(18, 6)).pack(side="right", padx=(0, 10))
        ttk.Button(bar, text="Reset", command=self._reset, padding=(14, 6)).pack(side="left")
        body = ttk.Frame(self, padding=(16, 12, 16, 0))
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=1)
        body.rowconfigure(0, weight=1)
        self.view = tk.Canvas(body, width=440, height=540, bg="#1a1a1a", highlightthickness=0)
        self.view.grid(row=0, column=0, sticky="nsew", padx=(0, 16))
        side = ttk.Frame(body)
        side.grid(row=0, column=1, sticky="n")
        ttk.Label(side, text="Trim a strip off each side", font=FONT_B).pack(anchor="w", pady=(0, 2))
        ttk.Label(side, text="A negative number adds a border of plain paper instead", foreground=MUTED).pack(anchor="w", pady=(0, 6))
        grid = ttk.Frame(side)
        grid.pack(anchor="w")
        for r, (name, key) in enumerate(self.SIDES):
            ttk.Label(grid, text=name + ":", width=8).grid(row=r, column=0, sticky="w", pady=3)
            sp = ttk.Spinbox(grid, from_=self.MIN_PCT, to=self.MAX_PCT, increment=0.1, textvariable=self.vars[key], width=6, format="%.1f",
                             command=self._draw)
            sp.grid(row=r, column=1, pady=3)
            ttk.Label(grid, text="%").grid(row=r, column=2, padx=(4, 8))
            self.lbl_px[key] = ttk.Label(grid, text="", foreground=MUTED, width=14)
            self.lbl_px[key].grid(row=r, column=3, sticky="w")
            self.vars[key].trace_add("write", lambda *a: self._draw())
        ttk.Checkbutton(side, text="Fill the cut strip with plain paper\ninstead of cropping (keeps page size)", variable=self.var_keep).pack(anchor="w", pady=(8, 2))
        ttk.Separator(side).pack(fill="x", pady=12)
        ttk.Label(side, text="Rotate / straighten", font=FONT_B).pack(anchor="w", pady=(0, 6))
        turn = ttk.Frame(side)
        turn.pack(anchor="w")
        ttk.Button(turn, text="\u21b6 Turn left 90\u00b0", command=lambda: self._turn(1), padding=(10, 4)).pack(side="left")
        ttk.Button(turn, text="Turn right 90\u00b0 \u21b7", command=lambda: self._turn(-1), padding=(10, 4)).pack(side="left", padx=(8, 0))
        self.lbl_turn = ttk.Label(side, text="", foreground=MUTED)
        self.lbl_turn.pack(anchor="w", pady=(4, 6))
        fine = ttk.Frame(side)
        fine.pack(anchor="w")
        ttk.Label(fine, text="Straighten:", width=10).pack(side="left")
        ttk.Spinbox(fine, from_=-10.0, to=10.0, increment=0.05, textvariable=self.var_angle, width=7, format="%.2f",
                    command=self._draw).pack(side="left")
        ttk.Label(fine, text="degrees").pack(side="left", padx=(6, 0))
        self.var_angle.trace_add("write", lambda *a: self._draw())
        self.lbl_note = ttk.Label(side, foreground=MUTED, wraplength=300, justify="left",
                                  text="Positive turns the page anticlockwise. The preview is small; the result is made from the full picture. "
                                       "Nothing is stretched, and no artwork is added.")
        self.lbl_note.pack(anchor="w", pady=(10, 0))
        self.view.bind("<Configure>", lambda e: self._draw())
        try:
            self.update_idletasks()
            w = max(820, self.winfo_reqwidth() + 20)
            h = max(640, self.winfo_reqheight() + 20)
            self.minsize(min(w, 760), min(h, 600))
            self.geometry("%dx%d" % (w, h))
        except Exception:
            pass
        self._draw()

    def _num(self, var, lo, hi):
        try:
            v = float(var.get())
        except Exception:
            return 0.0
        return min(max(v, lo), hi) if math.isfinite(v) else 0.0

    def fractions(self):
        return tuple(round(self._num(self.vars[k], self.MIN_PCT, self.MAX_PCT) / 100.0, 4) for _n, k in self.SIDES)

    def angle(self):
        return round(self._num(self.var_angle, -10.0, 10.0), 2)

    def _turn(self, q):
        self.quarter = (self.quarter + q) % 4
        self._draw()

    def _reset(self):
        self.quarter = 0
        for v in self.vars.values():
            v.set(0.0)
        self.var_angle.set(0.0)
        self._draw()

    def result_edits(self, mode="pad"):
        """The hand edits this dialog stands for, in the order they are applied: rotate first, then trim."""
        edits = []
        ang = self.angle()
        if self.quarter or abs(ang) >= 0.01:
            edits.append({"kind": "rotate", "quarter": int(self.quarter), "angle": ang, "mode": mode})
        fr = self.fractions()
        if any(v != 0 for v in fr):
            edits.append({"kind": "trim", "frac": list(fr), "keep": bool(self.var_keep.get())})
        return edits

    def _preview(self):
        img = self.base
        if self.quarter:
            img = img.rotate(90 * self.quarter, expand=True)
        ang = self.angle()
        if abs(ang) >= 0.01:
            try:
                px = np.asarray(img.convert("RGB"))
                fill = tuple(int(v) for v in np.median(np.concatenate([px[0], px[-1], px[:, 0], px[:, -1]]), axis=0))
            except Exception:
                fill = (255, 255, 255)
            img = img.rotate(ang, resample=Image.BILINEAR, expand=True, fillcolor=fill)
        return img

    def _draw(self):
        try:
            img = self._preview()
            cw, ch = max(self.view.winfo_width(), 100), max(self.view.winfo_height(), 100)
            l, t, r, b = self.fractions()
            al, at, ar, ab = (max(-v, 0.0) for v in (l, t, r, b))          # v0.37.29: paper added round the page (shown in paper colour)
            l, t, r, b = (max(v, 0.0) for v in (l, t, r, b))
            sc = min((cw - 8) / (img.width * (1 + al + ar)), (ch - 8) / (img.height * (1 + at + ab)), 1.5)
            w, h = max(1, int(img.width * sc)), max(1, int(img.height * sc))
            shown = img.resize((w, h), Image.BILINEAR)
            self._photo = ImageTk.PhotoImage(shown)
            x0 = (cw - int(w * (1 + al + ar))) // 2 + int(al * w)
            y0 = (ch - int(h * (1 + at + ab))) // 2 + int(at * h)
            self.view.delete("all")
            if al or at or ar or ab:
                try:
                    px_ = np.asarray(img.convert("RGB"))
                    paper = "#%02x%02x%02x" % tuple(int(v) for v in np.median(np.concatenate([px_[0], px_[-1], px_[:, 0], px_[:, -1]]), axis=0))
                except Exception:
                    paper = "#f4f1e8"
                self.view.create_rectangle(x0 - al * w, y0 - at * h, x0 + w + ar * w, y0 + h + ab * h, fill=paper, outline="#30d158", dash=(4, 3))
            self.view.create_image(x0, y0, anchor="nw", image=self._photo)
            for (ax, ay, bx, by) in ((0, 0, l * w, h), (0, 0, w, t * h), (w - r * w, 0, w, h), (0, h - b * h, w, h)):
                if bx - ax > 0.5 and by - ay > 0.5:
                    self.view.create_rectangle(x0 + ax, y0 + ay, x0 + bx, y0 + by, fill="#ff3b30", stipple="gray50", outline="")
            self.view.create_rectangle(x0, y0, x0 + w, y0 + h, outline="#6b6b6b")
            ow, oh = img.width * self.k, img.height * self.k
            for (_n, k), full in zip(self.SIDES, (ow, oh, ow, oh)):
                v_ = self._num(self.vars[k], self.MIN_PCT, self.MAX_PCT) / 100.0 * full
                self.lbl_px[k].configure(text=("~%d px added" % round(-v_) if v_ < 0 else "~%d px" % round(v_)) if full else "")
            self.lbl_turn.configure(text="Turned: %d\u00b0 %s" % (90 * self.quarter, "anticlockwise") if self.quarter else "Not turned")
        except Exception:
            pass

    def _apply(self, similar=False):
        mode = "pad"
        try:
            mode = self.app.rotate_mode()
        except Exception:
            pass
        edits = self.result_edits(mode)
        if not edits:
            self.destroy()
            return
        if self.on_apply(edits):
            self.destroy()
            if similar:
                try:
                    self.app.apply_to_similar(edits)
                except Exception:
                    log_error("Apply to similar pages: " + traceback.format_exc())


class TypingDialog(tk.Toplevel):
    """v0.37.47 'Remove typing': the ORIGINAL scan; drag a box round typing that was put over it and the letters found light up in red (a click on
    a letter in a box picks its colour by hand). Nothing changes until Remove; then the page is cleaned again from the scan without them."""

    def __init__(self, app, job, on_apply):
        super().__init__(app)
        self.title("Remove typing from this page")
        self.configure(bg=BG)
        self.app, self.job, self.on_apply = app, job, on_apply
        self.orig = job.orig
        had = cc.parse_untype((job.overrides or {}).get("untype", ""))
        self.had = bool(had)
        self.ia = "ia" in had                                         # (kept as it is: Page > Remove Internet Archive text sets it)
        self.boxes = []                                               # [box (fractions), colour or None, mask cut to the box, info]
        self.zoom, self.cx, self.cy = 1.0, 0.5, 0.5                    # 1 = the whole page
        self._drag = self._pan = None
        self._photo = self._small = None
        bar = ttk.Frame(self, padding=(16, 8, 16, 14))
        bar.pack(fill="x", side="bottom")
        self.btn_go = ttk.Button(bar, text="Remove", command=self._apply, padding=(18, 6))
        self.btn_go.pack(side="right")
        ttk.Button(bar, text="Close", command=self.destroy, padding=(18, 6)).pack(side="right", padx=(0, 10))
        ttk.Button(bar, text="Clear boxes", command=self._clear, padding=(12, 6)).pack(side="left")
        ttk.Button(bar, text="\u2212", width=3, command=lambda: self._zoom_by(1 / 1.5)).pack(side="left", padx=(16, 0))
        ttk.Button(bar, text="+", width=3, command=lambda: self._zoom_by(1.5)).pack(side="left", padx=(4, 0))
        ttk.Button(bar, text="Whole page", command=lambda: self._zoom_by(0), padding=(8, 2)).pack(side="left", padx=(4, 0))
        self.lbl = ttk.Label(self, text="", padding=(16, 4, 16, 0), wraplength=720, justify="left")
        self.lbl.pack(fill="x", side="bottom")
        ttk.Label(self, foreground=MUTED, padding=(16, 10, 16, 6), wraplength=720, justify="left",
                  text="This is the original scan. Drag a box round the typing: the letters found turn red. Wrong ones? Click on one of the letters to "
                       "pick its colour. The wheel zooms, right-drag moves the picture. The page's own black lettering looks like typing too, so "
                       "keep the box to what should go.").pack(fill="x", side="top")
        self.view = tk.Canvas(self, width=640, height=640, bg="#1a1a1a", highlightthickness=0, cursor="crosshair")
        self.view.pack(fill="both", expand=True, padx=16)
        self.view.bind("<Configure>", lambda e: self._draw())
        self.view.bind("<ButtonPress-1>", self._down)
        self.view.bind("<B1-Motion>", self._move)
        self.view.bind("<ButtonRelease-1>", self._up)
        self.view.bind("<ButtonPress-3>", lambda e: setattr(self, "_pan", (e.x, e.y, self.cx, self.cy)))
        self.view.bind("<B3-Motion>", self._panned)
        self.view.bind("<MouseWheel>", lambda e: self._zoom_by(1.25 if e.delta > 0 else 0.8, e))
        self.view.bind("<Button-4>", lambda e: self._zoom_by(1.25, e))
        self.view.bind("<Button-5>", lambda e: self._zoom_by(0.8, e))
        self.bind("<Escape>", lambda e: self.destroy())
        for it in had:
            if it != "ia":
                self._find(it[1], it[2])
        try:
            h = min(int(self.winfo_screenheight() * 0.86), 1100)
            self.geometry("%dx%d" % (min(780, int(self.winfo_screenwidth() * 0.9)), h))
            self.minsize(560, 460)
        except Exception:
            pass
        self._say()
        self._draw()

    # ---- the picture on screen
    def _place(self):
        """(scale, x, y): where the page's top left corner is on the canvas, and how big the page is shown."""
        cw, ch = max(self.view.winfo_width(), 50), max(self.view.winfo_height(), 50)
        H, W = self.orig.shape[:2]
        s = min(cw / W, ch / H) * self.zoom
        x = (cw - W * s) / 2.0 if W * s <= cw else min(0.0, max(cw - W * s, cw / 2.0 - self.cx * W * s))
        y = (ch - H * s) / 2.0 if H * s <= ch else min(0.0, max(ch - H * s, ch / 2.0 - self.cy * H * s))
        return s, x, y

    def _frac(self, ex, ey):
        s, x, y = self._place()
        H, W = self.orig.shape[:2]
        return min(max((ex - x) / (W * s), 0.0), 1.0), min(max((ey - y) / (H * s), 0.0), 1.0)

    def _draw(self):
        try:
            s, x, y = self._place()
            H, W = self.orig.shape[:2]
            cw, ch = self.view.winfo_width(), self.view.winfo_height()
            x0, y0 = max(0, int(-x / s)), max(0, int(-y / s))
            x1, y1 = min(W, int(math.ceil((cw - x) / s)) + 1), min(H, int(math.ceil((ch - y) / s)) + 1)
            part = self.orig[y0:y1, x0:x1].copy()
            for b, _c, m, _i in self.boxes:
                bx, by = int(b[0] * W), int(b[1] * H)
                ax0, ay0, ax1, ay1 = max(x0, bx), max(y0, by), min(x1, bx + m.shape[1]), min(y1, by + m.shape[0])
                if ax1 > ax0 and ay1 > ay0:
                    part[ay0 - y0:ay1 - y0, ax0 - x0:ax1 - x0][m[ay0 - by:ay1 - by, ax0 - bx:ax1 - bx] > 0] = (255, 40, 40)
            size = (max(1, int(round(part.shape[1] * s))), max(1, int(round(part.shape[0] * s))))
            self._photo = ImageTk.PhotoImage(Image.fromarray(cv2.resize(part, size, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)))
            self.view.delete("all")
            self.view.create_image(x + x0 * s, y + y0 * s, anchor="nw", image=self._photo)
            for b, _c, _m, i in self.boxes:
                self.view.create_rectangle(x + b[0] * W * s, y + b[1] * H * s, x + b[2] * W * s, y + b[3] * H * s, width=2,
                                           outline="#30d158" if i["letters"] else "#ffd60a")
            if self._drag and len(self._drag) == 4:
                self.view.create_rectangle(*self._drag, outline="#4c9aff", width=2)
        except Exception:
            pass

    def _zoom_by(self, f, e=None):
        if f == 0:
            self.zoom, self.cx, self.cy = 1.0, 0.5, 0.5
        else:
            at = self._frac(e.x, e.y) if e is not None else (self.cx, self.cy)
            new = min(max(self.zoom * f, 1.0), 12.0)
            k = self.zoom / new                                        # (the spot under the pointer stays where it is)
            self.cx, self.cy, self.zoom = at[0] + (self.cx - at[0]) * k, at[1] + (self.cy - at[1]) * k, new
        self._draw()

    def _panned(self, e):
        if self._pan is None:
            return
        px, py, cx, cy = self._pan
        s, _x, _y = self._place()
        H, W = self.orig.shape[:2]
        self.cx, self.cy = min(max(cx - (e.x - px) / (W * s), 0.0), 1.0), min(max(cy - (e.y - py) / (H * s), 0.0), 1.0)
        self._draw()

    # ---- marking
    def _down(self, e):
        self._drag = (e.x, e.y)

    def _move(self, e):
        if self._drag:
            self._drag = (self._drag[0], self._drag[1], e.x, e.y)
            self._draw()

    def _up(self, e):
        d, self._drag = self._drag, None
        if not d:
            return
        if abs(e.x - d[0]) <= 4 and abs(e.y - d[1]) <= 4:
            self._pick(*self._frac(e.x, e.y))
        else:
            (ax, ay), (bx, by) = self._frac(d[0], d[1]), self._frac(e.x, e.y)
            box = (min(ax, bx), min(ay, by), max(ax, bx), max(ay, by))
            if box[2] - box[0] > 0.004 and box[3] - box[1] > 0.002:
                self._find(box, None)
        self._say()
        self._draw()

    def _find(self, box, colour, at=None):
        box = tuple(round(float(v), 5) for v in box)                   # (as it is kept: what is shown is what is removed)
        m, i = cc.find_typing(self.orig, box, colour)
        H, W = m.shape
        cut = m[int(box[1] * H):int(math.ceil(box[3] * H)), int(box[0] * W):int(math.ceil(box[2] * W))].copy()
        row = [box, colour, cut, i]
        if at is None:
            self.boxes.append(row)
        else:
            self.boxes[at] = row

    def _pick(self, fx, fy):
        """A click in a box: the letters are of the colour under the pointer (the most even spot close to it)."""
        for k in range(len(self.boxes) - 1, -1, -1):
            b = self.boxes[k][0]
            if b[0] <= fx <= b[2] and b[1] <= fy <= b[3]:
                H, W = self.orig.shape[:2]
                x, y = min(W - 1, int(fx * W)), min(H - 1, int(fy * H))
                p = self.orig[max(0, y - 1):y + 2, max(0, x - 1):x + 2].reshape(-1, 3)
                self._find(b, tuple(int(v) for v in np.median(p, axis=0)), k)
                return

    def _clear(self):
        self.boxes = []
        self._say()
        self._draw()

    def _say(self):
        n = sum(r[3]["letters"] for r in self.boxes)
        none = sum(1 for r in self.boxes if not r[3]["letters"])
        if self.boxes:
            t = "%d letter(s) found in %d box(es)." % (n, len(self.boxes))
            if none:
                t += "  No typing found in the yellow box: click on one of its letters, or draw the box closer."
        else:
            t = "Nothing is marked: the typing taken off before comes back." if self.had and not self.ia else "Drag a box round the typing."
        self.lbl.configure(text=t)
        back = self.had and not self.boxes and not self.ia
        self.btn_go.configure(text="Put it back" if back else "Remove", state="normal" if n or back or (self.had and not self.boxes) else "disabled")

    def spec(self):
        return cc.format_untype((["ia"] if self.ia else []) + [("box", r[0], r[1]) for r in self.boxes if r[3]["letters"]])

    def _apply(self):
        if self.on_apply(self.job, self.spec()):
            self.destroy()


ENRICH_LEVELS = (("Off", 0.0), ("Gentle", 0.7), ("Medium", 1.0), ("Rich", 1.8))   # v0.37.27 ('I want the highest value to be a much deeper colour enrichment. I would place
                                                                                # what happened ... at a "gentle" or "Medium" level'): Gentle is every page's default (0.7), Medium the old Rich


class TestSampleDialog(tk.Toplevel):
    """'Test sample': say what looks wrong on this page, and it is saved as one .zip (the original scan, the cleaned page, the
    report, the settings and your note) that can be sent for testing."""

    TAGS = ("Colour washed out or lost", "Stain left behind", "Colour or tint wrong", "Too dark or too light", "Edge or crop wrong",
            "Lettering damaged", "Art changed or smeared", "Something else")

    def __init__(self, app, on_save):
        super().__init__(app)
        self.title("Save test sample")
        self.configure(bg=BG)
        self.on_save = on_save
        # Buttons and the tick box are placed FIRST (at the bottom), so a window that is a little small or a Windows display scaled to
        # 125-150% shrinks the note box, never the buttons.
        bar = ttk.Frame(self, padding=(16, 10, 16, 14))
        bar.pack(fill="x", side="bottom")
        ttk.Button(bar, text="Save sample", command=self._save, padding=(18, 6)).pack(side="right")
        ttk.Button(bar, text="Cancel", command=self.destroy, padding=(18, 6)).pack(side="right", padx=(0, 10))
        self.var_orig = tk.BooleanVar(value=True)
        has_gold = (cc.golden_dir() / "manifest.json").exists()           # v0.37.31: only where the golden test pages are
        try:
            keep = bool(cc.load_config().get("sample_to_golden", False))
        except Exception:
            keep = False
        self.var_gold = tk.BooleanVar(value=keep and has_gold)
        cb = ttk.Checkbutton(self, text="Also keep it as a golden test page (checked by golden_tests.py from now on)" if has_gold
                             else "Also keep it as a golden test page (the golden test pages are not next to this program)", variable=self.var_gold)
        cb.pack(side="bottom", anchor="w", padx=16, pady=(0, 6))
        if not has_gold:
            cb.state(["disabled"])
        ttk.Checkbutton(self, text="Include the original scan (needed to test it)", variable=self.var_orig).pack(
            side="bottom", anchor="w", padx=16, pady=(4, 2))
        self.var_good = tk.BooleanVar(value=False)
        self.var_tags = [tk.BooleanVar(value=False) for _t in self.TAGS]
        tg = ttk.Frame(self, padding=(16, 0, 16, 0))
        tg.pack(side="bottom", fill="x")
        ttk.Checkbutton(tg, text="This page came out RIGHT (keep it as a good example)", variable=self.var_good).grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, 4))
        for i, (t, v) in enumerate(zip(self.TAGS, self.var_tags)):
            ttk.Checkbutton(tg, text=t, variable=v).grid(row=1 + i // 2, column=i % 2, sticky="w", padx=(0, 20))
        ttk.Label(self, text="What looks wrong (tick all that apply):", foreground=MUTED, padding=(16, 0, 16, 2)).pack(side="bottom", anchor="w")
        head = ttk.Label(self, font=FONT_B, padding=(16, 14, 16, 4), text="Save this page as a test sample")
        head.pack(anchor="w")
        self._lbl = ttk.Label(self, foreground=MUTED, padding=(16, 0, 16, 6), wraplength=560, justify="left",
                              text="One zip with the original scan, the cleaned page, a before / after picture, a step-by-step log of what each "
                                   "cleaning step did to the page, the cleaning report and your settings. Only file names are stored, never "
                                   "folders. Say in words what looks wrong (or right) on this page, and where:")
        self._lbl.pack(anchor="w", fill="x")
        self.note = tk.Text(self, height=8, width=60, wrap="word", bg=PANEL, fg=FG, insertbackground=FG, relief="flat",
                            padx=8, pady=6, font=FONT)
        self.note.pack(fill="both", expand=True, padx=16, pady=(4, 8))
        try:
            self.update_idletasks()
            w = max(640, self.winfo_reqwidth() + 20)
            h = max(520, self.winfo_reqheight() + 20)
            self.minsize(min(w, 560), min(h, 520))
            self.geometry("%dx%d" % (w, h))
            self.bind("<Configure>", self._rewrap)
            self.note.focus_set()
        except Exception:
            pass

    def _rewrap(self, e=None):
        try:
            self._lbl.configure(wraplength=max(260, self.winfo_width() - 40))
        except Exception:
            pass

    def _save(self):
        try:
            text = self.note.get("1.0", "end")
        except Exception:
            text = ""
        tags = [t for t, v in zip(self.TAGS, self.var_tags) if v.get()]
        gold = bool(self.var_gold.get()) and bool(self.var_orig.get())
        cc.save_config({"sample_to_golden": bool(self.var_gold.get())})      # (the choice is remembered for next time)
        if self.on_save(str(text), bool(self.var_orig.get()), tags, bool(self.var_good.get()), gold) is not None:
            self.destroy()


class ColourEnrichDialog(tk.Toplevel):
    """'Enrich colour': a colour-only lift for clean pages that look flat next to the book when it was new. Pick a level and
    flip through the pages that are loaded to compare NOW with the chosen level; nothing changes until you press Apply,
    and then it is used for every page (pages already cleaned are cleaned again). Lightness, paper, black ink and
    lettering are never changed."""

    def __init__(self, app, pages, current, on_apply):
        super().__init__(app)
        self.title("Enrich colour")
        self.geometry("1100x700")
        self.configure(bg=BG)
        self.pages, self.on_apply, self.at, self._photos = pages, on_apply, 0, []
        self.cur = app.idx
        self.scope = tk.StringVar(value="all")
        self.level = tk.StringVar(value=next((n for n, v in ENRICH_LEVELS if abs(v - current) < 0.05), "Gentle"))
        ttk.Label(self, font=FONT_B, padding=(10, 8), text="Enrich colour - a colour-only lift, as the book looked when new").pack(anchor="w")
        ttk.Label(self, foreground=MUTED, padding=(10, 0), wraplength=1050, justify="left",
                  text="Weak colours are lifted more than strong ones, flesh tones less, and coloured areas deepen, as fresh ink is "
                       "deeper than faded ink (Gentle is what every page gets; Rich is much deeper and lifts pale washes too). Paper, black ink and lettering are never changed, so no stain comes back. Pick a level, flip through the pages, choose All pages or just the page you are reviewing, then Apply "
                       "(pages already cleaned are cleaned again). Nothing changes until you press Apply.").pack(anchor="w")
        row = ttk.Frame(self, padding=(10, 8))
        row.pack(fill="x")
        ttk.Label(row, text="Level:").pack(side="left")
        for name, _v in ENRICH_LEVELS:
            ttk.Radiobutton(row, text=name, value=name, variable=self.level, command=self._draw).pack(side="left", padx=8)
        self.lbl_page = ttk.Label(row, foreground=MUTED)
        self.lbl_page.pack(side="right")
        ttk.Button(row, text="Next page >", command=lambda: self._step(1)).pack(side="right", padx=4)
        ttk.Button(row, text="< Previous page", command=lambda: self._step(-1)).pack(side="right", padx=4)
        self.view = tk.Canvas(self, bg=BG, highlightthickness=0)
        self.view.pack(fill="both", expand=True, padx=10, pady=6)
        bar = ttk.Frame(self, padding=(10, 6))
        bar.pack(fill="x", side="bottom")
        ttk.Button(bar, text="Apply", command=self._apply).pack(side="right")
        ttk.Button(bar, text="Close", command=self.destroy).pack(side="right", padx=8)
        ttk.Radiobutton(bar, text="This page only (page %d)" % (self.cur + 1), value="page", variable=self.scope).pack(side="right", padx=8)
        ttk.Radiobutton(bar, text="All pages", value="all", variable=self.scope).pack(side="right", padx=8)
        ttk.Label(bar, text="Apply to:").pack(side="right")
        self.after(50, self._draw)

    def _step(self, d):
        n = len(self.pages)
        for _ in range(n):                                  # skip pages that were saved / skipped (released) meanwhile
            self.at = (self.at + d) % n
            if self._base(self.at) is not None:
                break
        self._draw()

    def _base(self, i):
        job = self.pages[i][1]
        plain, clean = job.plain, job.clean                 # read once: the page can be released at any moment
        return plain if plain is not None else clean

    def value(self):
        return dict(ENRICH_LEVELS)[self.level.get()]

    def _draw(self):
        if self._base(self.at) is None:                      # look for a page that is still loaded
            self.at = next((i for i in range(len(self.pages)) if self._base(i) is not None), self.at)
        k, job = self.pages[self.at]
        base = self._base(self.at)
        if base is None:
            self.view.delete("all")
            self.view.create_text(12, 12, anchor="nw", fill=MUTED, font=FONT_B, width=900,
                                  text="Every page that was loaded when this window opened has been saved or skipped since, so "
                                       "there is nothing to compare. You can still choose a level and Apply it to all pages.")
            self.lbl_page.configure(text="")
            return
        s = min(1.0, 640.0 / max(base.shape[:2]))
        small = (cv2.resize(base, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else base).astype(np.float32) / 255.0
        v = self.value()
        new = cc.enrich_colour(small, v)[0] if v > 0 else small
        self.view.delete("all")
        self._photos = []
        x = 0
        for title, a in (("NOW (without enrichment)", small), ("WITH: %s" % self.level.get(), new)):
            im = Image.fromarray(np.clip(a * 255 + 0.5, 0, 255).astype(np.uint8))
            im.thumbnail((520, 640))
            ph = ImageTk.PhotoImage(im)
            self._photos.append(ph)
            self.view.create_text(x + 4, 2, text=title, fill=FG, anchor="nw", font=FONT_B)
            self.view.create_image(x, 24, image=ph, anchor="nw")
            x += im.width + 16
        self.lbl_page.configure(text="Page %d  (%d of %d loaded)" % (k + 1, self.at + 1, len(self.pages)))

    def _apply(self):
        v, sc = self.value(), self.scope.get()
        self.destroy()
        self.on_apply(v, sc, self.cur)                      # the page named on the button, not whichever page is open now


class BatchSummaryDialog(tk.Toplevel):
    """End-of-batch summary. A header, then every problem page with its full reason in a scrolling list, then the question and its
    buttons. The buttons are packed first, at the bottom, so a long list can never push them out of the window."""

    def __init__(self, app, head, sections, question=None, warn=False):
        super().__init__(app)
        self.title(APP_NAME)
        self.configure(bg=BG)
        self.result = False
        try:
            self.transient(app)
        except Exception:
            pass
        try:
            sw, sh = int(self.winfo_screenwidth()), int(self.winfo_screenheight())
        except Exception:
            sw, sh = 1366, 768
        w = max(480, min(860, sw - 120))
        cpl = max(40, (w - 90) // 7)                                  # characters per line at this width, roughly
        rows = sum(1 + sum(1 + len(x) // cpl for x in items) for _h, items in sections) + 1
        want = 120 + 16 * head.count("\n") + 20 * min(rows, 24) + (70 if question else 40)
        h = max(260, min(want, int(sh * 0.82)))
        try:
            x = max(0, app.winfo_rootx() + (app.winfo_width() - w) // 2)
            y = max(0, app.winfo_rooty() + max(0, (app.winfo_height() - h) // 3))
            self.geometry("%dx%d+%d+%d" % (w, h, min(x, max(0, sw - w)), min(y, max(0, sh - h))))
        except Exception:
            self.geometry("%dx%d" % (w, h))
        bar = ttk.Frame(self, padding=(12, 8))
        bar.pack(fill="x", side="bottom")                             # first, so it keeps its place however long the list is
        if question:
            ttk.Button(bar, text="Yes", command=lambda: self._close(True)).pack(side="right")
            ttk.Button(bar, text="No", command=lambda: self._close(False)).pack(side="right", padx=8)
            ttk.Label(self, text=question, wraplength=w - 30, justify="left", font=FONT_B, padding=(12, 6)).pack(fill="x", side="bottom")
        else:
            ttk.Button(bar, text="OK", command=lambda: self._close(False)).pack(side="right")
        ttk.Label(self, text=head, wraplength=w - 30, justify="left", padding=(12, 10, 12, 4)).pack(fill="x", side="top")
        if sections:
            frame = ttk.Frame(self)
            frame.pack(fill="both", expand=True, padx=12, pady=(0, 4))
            sb = ttk.Scrollbar(frame, orient="vertical")
            self.text = tk.Text(frame, wrap="word", bg=PANEL, fg=FG, relief="flat", height=6, font=FONT, yscrollcommand=sb.set)
            sb.configure(command=self.text.yview)
            sb.pack(side="right", fill="y")
            self.text.pack(side="left", fill="both", expand=True)
            self.text.tag_configure("h", font=FONT_B, spacing1=8, spacing3=3)
            self.text.tag_configure("item", lmargin1=12, lmargin2=30, spacing3=2)
            for heading, items in sections:
                self.text.insert("end", heading + "\n", "h")
                for it in items:
                    self.text.insert("end", it + "\n", "item")
            self.text.configure(state="disabled")
        self.bind("<Return>", lambda e: self._close(bool(question)))
        self.bind("<Escape>", lambda e: self._close(False))
        self.protocol("WM_DELETE_WINDOW", lambda: self._close(False))
        try:
            self.grab_set()
            self.focus_set()
        except Exception:
            pass

    def _close(self, result):
        self.result = bool(result)
        try:
            self.destroy()
        except Exception:
            pass


class ChoiceDialog(tk.Toplevel):
    """A question whose buttons say what they do ("Start over" / "Keep working") instead of Yes / No / Cancel.
    choices: [(button text, value), ...] from left to right. Enter picks `default` (the safe choice for anything that throws work away);
    Esc or the close box gives `cancel`. The first line of the message is shown in bold as the question."""

    def __init__(self, parent, title, message, choices, default=0, cancel=None):
        super().__init__(parent)
        self.title(title)
        self.configure(bg=BG)
        self.resizable(False, False)
        self.result = cancel
        try:
            self.transient(parent)
        except Exception:
            pass
        head, _, rest = str(message).partition("\n\n")
        body = ttk.Frame(self, padding=(16, 14, 16, 6))
        body.pack(fill="both", expand=True)
        ttk.Label(body, text=head, font=FONT_B if rest else FONT, wraplength=460, justify="left").pack(anchor="w")
        if rest:
            ttk.Label(body, text=rest, wraplength=460, justify="left").pack(anchor="w", pady=(8, 0))
        bar = ttk.Frame(self, padding=(16, 10, 16, 14))
        bar.pack(fill="x")
        self.buttons = []
        for text, value in choices:
            b = ttk.Button(bar, text=text, command=lambda v=value: self._close(v), padding=(12, 5))
            b.pack(side="left", padx=(0, 8))
            b.bind("<Return>", lambda e, v=value: (self._close(v), "break")[1])      # Enter on a focused button presses that button
            self.buttons.append(b)
        self.bind("<Escape>", lambda e: self._close(cancel))
        self.bind("<Return>", lambda e: self._close(choices[default][1]))
        self.protocol("WM_DELETE_WINDOW", lambda: self._close(cancel))
        try:                                                     # centred over the main window
            self.update_idletasks()
            w_, h_ = int(self.winfo_reqwidth()), int(self.winfo_reqheight())
            x = parent.winfo_rootx() + (parent.winfo_width() - w_) // 2
            y = parent.winfo_rooty() + max(0, (parent.winfo_height() - h_) // 3)
            sw, sh = int(self.winfo_screenwidth()), int(self.winfo_screenheight())
            self.geometry("+%d+%d" % (max(0, min(x, sw - w_)), max(0, min(y, sh - h_))))
        except Exception:
            pass
        try:
            self.grab_set()
            self.buttons[default].focus_set()
        except Exception:
            pass

    def _close(self, value):
        self.result = value
        try:
            self.destroy()
        except Exception:
            pass


def finalize_lines(clean_done, clean_n, conv_done, conv_n):
    """v0.36.77: the lines of the Finalize box. The page being written is counted (one more than the pages done), so the first line reads
    "Saving cleaned page 1 of 20" from the start; a kind that is finished says so. A kind with no pages has no line."""
    lines = []
    for done, n, doing, over in ((clean_done, clean_n, "Saving cleaned page", "cleaned pages saved"), (conv_done, conv_n, "Converting page", "pages converted")):
        if n <= 0:
            continue
        done = max(0, min(done, n))
        lines.append("%s %d of %d" % (doing, done + 1, n) if done < n else "All %d %s" % (n, over))
    return lines


class FinalizeBox(tk.Toplevel):
    """v0.36.77: a small box while Finalize writes the pages: "Saving cleaned page 3 of 20", "Converting page 1 of 10", a bar and the page being written.
    It does not hold the window: the pages can still be looked at. Hide closes the box only; the saving goes on, and the line at the bottom keeps counting."""

    def __init__(self, parent):
        super().__init__(parent)
        self.title(APP_TITLE)
        self.configure(bg=BG)
        self.resizable(False, False)
        self.seen = []                     # every set of lines shown (for the window check)
        try:
            self.transient(parent)
        except Exception:
            pass
        body = ttk.Frame(self, padding=(16, 14, 16, 6))
        body.pack(fill="both", expand=True)
        ttk.Label(body, text="Saving the pages to the output folder", font=FONT_B).pack(anchor="w")
        self.lbl = ttk.Label(body, text="Finishing the last changes...", justify="left", width=44)
        self.lbl.pack(anchor="w", pady=(8, 0))
        self.bar = ttk.Progressbar(body, length=340, mode="determinate", maximum=1, value=0)
        self.bar.pack(anchor="w", pady=(8, 0))
        self.lbl_now = ttk.Label(body, text="", foreground=MUTED, width=50)
        self.lbl_now.pack(anchor="w", pady=(6, 0))
        bar = ttk.Frame(self, padding=(16, 8, 16, 14))
        bar.pack(fill="x")
        ttk.Button(bar, text="Hide", command=self.withdraw, padding=(12, 5)).pack(side="left")
        ttk.Label(bar, text="The saving goes on if you hide this.", foreground=MUTED).pack(side="left", padx=(10, 0))
        self.protocol("WM_DELETE_WINDOW", self.withdraw)
        self.bind("<Escape>", lambda e: self.withdraw())
        try:                                                     # centred over the main window
            self.update_idletasks()
            w_, h_ = int(self.winfo_reqwidth()), int(self.winfo_reqheight())
            x = parent.winfo_rootx() + (parent.winfo_width() - w_) // 2
            y = parent.winfo_rooty() + max(0, (parent.winfo_height() - h_) // 3)
            sw, sh = int(self.winfo_screenwidth()), int(self.winfo_screenheight())
            self.geometry("+%d+%d" % (max(0, min(x, sw - w_)), max(0, min(y, sh - h_))))
        except Exception:
            pass

    def show(self, lines, done, total, now=""):
        lines = list(lines) or ["Finishing the last changes..."]
        if not self.seen or self.seen[-1] != lines:
            self.seen.append(lines)
        try:
            self.lbl.configure(text="\n".join(lines))
            self.bar.configure(maximum=max(1, total), value=done)
            self.lbl_now.configure(text=("Writing: " + now) if now else "")
        except tk.TclError:
            pass


def ask_choice(parent, title, message, choices, default=0, cancel=None):
    """Ask with action-labelled buttons and wait. Returns the chosen button's value (`cancel` for Esc / the close box)."""
    try:
        dlg = ChoiceDialog(parent, title, message, choices, default=default, cancel=cancel)
    except Exception:                                            # last resort: a plain Yes / No box
        return choices[0][1] if messagebox.askyesno(title, message) else cancel
    try:
        dlg.wait_window()
    except Exception:
        pass
    return dlg.result


class Patch:
    """v0.37.54: a picture kept as the part that a later one changed (see History)."""
    def __init__(self, box, part):
        self.box, self.part = box, part

    def on(self, later):
        y0, y1, x0, x1 = self.box
        pic = later.copy()
        pic[y0:y1, x0:x1] = self.part
        return pic


def patch_of(before, later):
    """`before` as a Patch on `later`, or `before` itself when the two have other sizes or differ over most of the page."""
    if before.shape != later.shape:
        return before
    diff = (before != later).any(axis=2)
    ys, xs = np.flatnonzero(diff.any(axis=1)), np.flatnonzero(diff.any(axis=0))
    if not len(ys):
        return Patch((0, 0, 0, 0), before[:0, :0].copy())
    y0, y1, x0, x1 = int(ys[0]), int(ys[-1]) + 1, int(xs[0]), int(xs[-1]) + 1
    if (y1 - y0) * (x1 - x0) > 0.5 * diff.size:
        return before
    return Patch((y0, y1, x0, x1), before[y0:y1, x0:x1].copy())


class History(list):
    """The page as it was before each hand fix, newest last: (picture, report[, geometry]). v0.37.54: every brush stroke kept a whole page (16 MB and up:
    100 strokes, 2 GB). Only the newest entry is a whole picture now; the older ones hold what the next fix changed, and are whole again when Undo gets there."""
    def append(self, entry):
        if self and isinstance(self[-1][0], np.ndarray):
            self[-1] = (patch_of(self[-1][0], entry[0]),) + tuple(self[-1][1:])
        super().append(entry)

    def pop(self):
        entry = super().pop()
        if self and isinstance(self[-1][0], Patch):
            self[-1] = (self[-1][0].on(entry[0]),) + tuple(self[-1][1:])
        return entry


class Job:
    """One page: original + cleaned arrays (uint8 RGB), report, state."""

    @property
    def history(self):
        return self._history

    @history.setter
    def history(self, entries):
        self._history = entries if isinstance(entries, History) else History(entries)

    def __init__(self, path: Path, rel: Path):
        self.path, self.rel = path, rel
        self.orig = self.clean = self.meta = self._f = None
        self.report = {}
        self.error = None
        self.done = threading.Event()
        self.generation = -1          # settings generation used for `clean`
        self.state = "pending"        # pending = waiting; saved = processed, its working copy is written (v0.36.71: NOT in the output folder yet); skipped = it could not be cleaned
        self.conv = False             # v0.36.71: 'Convert only' is ticked: Finalize saves the original in the chosen file type
        self.raw = False              # v0.37.59: a converted page with fix tools on it: the original as it is, nothing cleaned, plus the hand fixes
        self.baked = []               # v0.37.53: hand fixes that are part of the picture itself (the page came back from its saved file)
        self.fetch_failed = False     # ... and its pictures could not be brought back without cleaning
        self.conv_asked = False       # v0.37.50: ... by Convert issue / Convert all: the page stays in QUEUE until its file is written
        self.work = "page"            # the name of its working copy
        self.stage_ver = 0            # how many times its working copy has been written
        self.stage_gen = None         # the settings generation that copy was cleaned with
        self.final = None             # what Finalize last wrote for this page (App._final_key), None = nothing yet
        self.mark = "Waiting"         # the word under its thumbnail (App._mark)
        self.requeued = False         # v0.37.57: put back with Return to Queue: it stays in QUEUE until it is pushed to COMPLETED or Clean all takes it
        self.review = None            # why this page deserves a second look (from the cleaner), or None
        self.plain = None             # the cleaned page before colour enrichment (only kept while enrichment is on)
        self.pre_tint = None          # v0.37.60: the page before the first Remove tint (for its Put back)
        self.keepcol = None           # the page as it would be without Deep black ink (for the Keep colour tool)
        self.held = False             # a batch cleaned this flagged page but did not save it: it waits for your review
        self.reviewed = False         # the person has looked at this flagged page and saved / skipped it
        self.history = []             # earlier versions of `clean` (before each manual spot fix)
        self.protect = []             # v0.37.62: protected areas: [{"id", "rings", "geo" (the trims / turns on the page then), "shape"}]
        self._protect_was = None
        self.redo = []                # v0.37.61: the fixes Undo took off, newest last (see App.redo_fix)
        self.picked = None            # v0.37.61: the id of the hand fix clicked in the list
        self.step_undo = []           # v0.36.65: the step list as it was before each change to it (tick box, - / +, Default, Reset), newest last, so Undo can take them back one by one
        self.reset_snap = None        # what Full reset took away (edits, step choices, strength, picture), so Undo can bring it back
        self._ref_img = None
        self.saved_sig = None                  # edits + settings at the moment the page was saved (to tell if it changed since)
        self.thumb = self.thumb_clean = None   # small pictures for the strip / contact sheet
        self.cover = False            # the first page of a folder: crop its pale paper strip (covers are printed to the edge)
        self.resave = False           # re-clean finished -> save again (colour matching of an already saved page)
        self.resave_asked = False     # ... and its re-clean has been requested (they are asked for a few at a time)
        self.base_report = {}         # the report of the automatic cleaning (before any hand edit)
        self.edits = []               # the hand edits made on this page, in order (replayed when the page is cleaned again)
        self.replay_msg = ""          # what happened to them after the last cleaning
        self.spot_box = self.spot_ref = None
        self.base = None              # the automatic cleaning, before any hand fix
        self.ref = None               # the original in the same geometry as `clean` (for 'Keep as is')
        self.pre_geom = None          # (ref, base, keepcol, plain) as they were before the first hand trim / rotate (None = none made)
        self.last_fix = None          # box of the last automatic stain fix (a click on a clean spot redoes it with that colour)
        self.last_paint = None        # v0.36.79: the stroke of the last automatic stain fix painted with the brush (redone under it with a clicked colour)
        self.peek = False             # showing the version before the last fix
        self.preset = None            # strength chosen for this page on the main screen (None = same as all pages)
        self.overrides = {}           # option -> value for steps switched off (or on) for this page only
        self.steps = None             # v0.36.46: the page's step list (RestorationSession; created when first needed). `overrides` is derived from it
        self.opts = None              # options used for this page (None = the global options)
        self.recommended = []         # step keys the cleaner recommended for this page (kept even when switched off)
        self.stages = []              # live progress: (step, detail)
        self.want_sig = job_sig(self)
        self.done_sig = None          # want_sig of the last finished run
        self._slow_logged = False     # a very slow page has been written to error.log
        self.kept = None              # v0.37.52: where the pictures of its last cleaning are put aside for the fix tools (Cleaner._keep)
        self.trace = None             # the debug log of the last cleaning: a small picture + numbers per step (goes into a test sample)
        self.profile_used = None      # the batch profile this page was matched to
        self.earlier = False          # v0.37.54: saved in an earlier session (App._carry_on): nothing is known of how it was cleaned
        self.canvas_ref = None        # v0.36.44: what the saver was given for the 300 DPI canvas (its 'info' says what was done; None = canvas off)


def drop_work(folder, fh=None):
    """Remove a temporary folder of processed pages. Never raises (what cannot go now goes at a later start)."""
    try:
        if fh is not None:
            fh.close()
        shutil.rmtree(folder, ignore_errors=True)
    except Exception:
        pass


def clear_old_work(base=None, max_age=None):
    """At start-up: processed pages that a crash left behind. Only folders with this program's name that are not in use (Windows refuses to delete the lock file of a window that is still
    open) and at least 10 minutes old (elsewhere, where the lock says nothing, a day; v0.37.54: a day on Windows too before: up to several GB stayed on the disk after a crash). Returns how many went; never raises."""
    n = 0
    if max_age is None:
        max_age = 600.0 if sys.platform == "win32" else 86400.0
    try:
        for d in Path(base or tempfile.gettempdir()).glob(WORK_PREFIX + "*"):
            try:
                newest = max([d.stat().st_mtime] + [f.stat().st_mtime for f in d.iterdir()])
                if not d.is_dir() or d.is_symlink() or time.time() - newest < max_age:
                    continue
                (d / WORK_LOCK).unlink(missing_ok=True)
                drop_work(d)
                n += 1
            except OSError:
                continue
    except Exception:
        pass
    return n


def keep_awake(on, call=None):
    """v0.37.54: ask Windows not to put the computer to sleep while pages are cleaned or saved (a long run stopped when it did); `on` False takes that back. The
    screen may still go dark. `call`: for the tests. Returns True when Windows was asked. Never raises."""
    try:
        if call is None:
            if sys.platform != "win32":
                return False
            import ctypes
            call = ctypes.windll.kernel32.SetThreadExecutionState
            call.argtypes, call.restype = [ctypes.c_uint], ctypes.c_uint
        call(0x80000001 if on else 0x80000000)                       # ES_CONTINUOUS (| ES_SYSTEM_REQUIRED); it ends with the program by itself too
        return True
    except Exception:
        return False


def default_workers():
    """How many pages may be cleaned at once: a cleaning needs about 1 GB of memory and several cores, so the number follows the
    computer (one worker on a small machine). COMIC_CLEANER_WORKERS=n in the environment overrides it."""
    try:
        v = int(os.environ.get("COMIC_CLEANER_WORKERS", ""))
        return max(1, min(v, 8))
    except Exception:
        pass
    cpus = os.cpu_count() or 1
    ram_gb = None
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
                ram_gb = ms.ullTotalPhys / 2 ** 30
        else:
            ram_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30
    except Exception:
        ram_gb = None
    by_cpu = max(1, cpus // 2)
    by_ram = max(1, int((ram_gb - 3.0) // 2.0)) if ram_gb else 1       # leave room for the window, the pictures kept for review and the saver
    return max(1, min(3, by_cpu, by_ram))


class MemoryGate:
    """v0.37.35 (harden: 'long runs stay steady'): the workers clean only as many pages at once as fit in the computer's memory - a big scan
    waits until the others are done instead of running the computer out of memory. A page bigger than the whole budget is cleaned alone."""

    def __init__(self, budget_gb=None):
        ram = cc.ram_gb()
        self.budget = budget_gb if budget_gb is not None else (max(1.0, 0.85 * ram - 2.5) if ram else 1e9)   # (room for the window and its pictures)
        self.used = 0.0
        self.n = 0
        self.cv = threading.Condition()

    def take(self, gb, stop=None):
        with self.cv:
            while self.n and self.used + gb > self.budget:
                if stop is not None and stop.is_set():
                    break
                self.cv.wait(0.5)
            self.used += gb
            self.n += 1

    def give(self, gb):
        with self.cv:
            self.used = max(0.0, self.used - gb)
            self.n = max(0, self.n - 1)
            self.cv.notify_all()


MEMORY_GATE = MemoryGate()


def pack_kept(job):
    """v0.37.52 ('When I pull an image from completed for cleaning... it recleans the full image'): a page as the cleaning left it, before any hand fix, as
    bytes: the pictures the fix tools work on (exact; the others as their difference from the first, which is smaller) and the log of its steps."""
    base = job.base
    def png(a):
        ok, buf = cv2.imencode(".png", a, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if not ok:
            raise ValueError("a picture could not be packed")
        return buf.tobytes()
    pics = {"base": (False, png(base))}
    for n in ("ref", "keepcol", "plain"):
        a = getattr(job, n)
        if a is not None:
            same = a.shape == base.shape
            pics[n] = (same, png(a - base if same else a))      # (uint8: wraps round, and back again in unpack_kept)
    return pickle.dumps({"pics": pics, "trace": job.trace}, protocol=4)


def unpack_kept(data):
    """The pictures and the log of pack_kept: ({"base", "ref", "keepcol", "plain"} - None where there was none, trace)."""
    d = pickle.loads(data)                                      # (written by this window into its own temporary folder a moment ago)
    out = {"ref": None, "keepcol": None, "plain": None}
    for n, (diff, buf) in d["pics"].items():
        a = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
        if a is None:
            raise ValueError("a kept picture could not be read")
        out[n] = a + out["base"] if diff else a
    return out, d["trace"]


class Cleaner(threading.Thread):
    """Processes requested jobs in order. Re-queues work when settings change."""

    def __init__(self):
        super().__init__(daemon=True)
        self.q: "queue.PriorityQueue" = queue.PriorityQueue()
        self.opts = cc.Options()
        self.generation = 0
        self._n = 0
        self._stop_evt = threading.Event()
        self.paths = []               # every page of the current batch (for the consistency profile)
        self.profile = None
        self.profile_failed = False   # the last sample analysis failed (pages are then cleaned without matching)
        self.profile_gen = -1         # generation the profile was measured for
        self.profile_batch = -1
        self._group = {}              # page path -> the folder (comic) it belongs to, when the batch holds several folders
        self._group_paths = {}        # folder -> its page paths: pages are matched to the others of their own folder only
        self._profiles = {}           # folder -> (generation, batch, profile, failed)
        self.batch = 0
        self.note = ""                # short status text the UI can show
        self._active = {}             # worker thread id (or a test's key) -> (page being cleaned, when it started)
        self._alock = threading.RLock()
        self._plock = threading.Lock()   # one worker at a time measures the sample pages (the others wait and then use the result)
        self._deferred = []           # pages a second request for which arrived while another worker was cleaning them
        self.n_workers = default_workers()
        self.keep_path = None         # v0.37.52: called (job): the file its pictures are kept in, or None (set by the window)
        self._kept, self._klock = [], threading.Lock()   # the pages kept, oldest first: (job, file, bytes)
        self.saved_files = None       # v0.37.53: called (job): (cleaned page's file, file of the original lined up with it or None), or None (set by the window)
        self.on_flagged = None        # v0.36.42: called (job, options, profile) when a cleaned page is flagged for review (the window saves its test sample)
        self._extra = []              # the additional worker threads
        self._revived = 0
        self._worker = None           # the thread that is running `run` (the first one, or a revived one)

    # -- what the workers are doing (several pages can be cleaned at once on a computer with the cores and memory for it)
    @property
    def current(self):
        """The page most recently started by a worker (None when all are idle)."""
        with self._alock:
            best = max(self._active.values(), key=lambda v: v[1], default=None)
        return best[0] if best else None

    @current.setter
    def current(self, job):
        with self._alock:
            if job is None:
                self._active.pop("manual", None)
            else:
                self._active["manual"] = (job, time.time())

    @property
    def current_since(self):
        with self._alock:
            best = max(self._active.values(), key=lambda v: v[1], default=None)
        return best[1] if best else 0.0

    def is_active(self, job):
        with self._alock:
            return any(j is job for j, _t in self._active.values())

    def active_since(self, job):
        with self._alock:
            return next((t for j, t in self._active.values() if j is job), 0.0)

    def active_count(self):
        with self._alock:
            return len({id(j) for j, _t in self._active.values()})

    def _claim(self, job):
        """Start work on `job` unless another worker is already on it. Returns False when it is."""
        with self._alock:
            if any(j is job for j, _t in self._active.values()):
                if not any(j is job for j in self._deferred):
                    self._deferred.append(job)
                return False
            self._active[threading.get_ident()] = (job, time.time())
            return True

    def _finish_claim(self, job, key=None):
        """Work on `job` is over. If another request for it arrived meanwhile and its result is out of date, queue it again."""
        again = False
        with self._alock:
            self._active.pop(threading.get_ident() if key is None else key, None)
            if any(j is job for j in self._deferred):
                self._deferred = [j for j in self._deferred if j is not job]
                again = job.generation != self.generation or job.done_sig != job.want_sig or (job.clean is None and not job.error)
        if again:
            self.request(job, -1)

    def start(self):
        """Start the first worker (this thread object) and the additional ones."""
        super().start()
        for _i in range(max(0, self.n_workers - 1)):
            t = threading.Thread(target=self.run, daemon=True, name="cleaner-%d" % (_i + 2))
            self._extra.append(t)
            t.start()

    def set_batch(self, paths, groups=None):
        """`groups` (optional, one folder name per path): a batch of several folders is several comics, each matched to its own pages."""
        self.paths = list(paths)
        self.batch += 1
        self.profile, self.profile_failed = None, False
        self._group, self._group_paths, self._profiles = {}, {}, {}
        if groups is not None and len(set(groups)) > 1 and len(groups) == len(self.paths):
            for p_, g_ in zip(self.paths, groups):
                self._group[p_] = g_
                self._group_paths.setdefault(g_, []).append(p_)

    def set_options(self, opts):
        self.opts = opts
        self.generation += 1

    def _ensure_profile(self, gen, key=None):
        """Measure a few evenly spaced pages so every page is matched to the same paper/black point (those of its own folder when the
        batch has several). Returns the profile (None when matching is off or failed)."""
        paths = self._group_paths.get(key, self.paths) if key is not None else self.paths
        if not (self.opts.consistency and len(paths) > 1):
            self.profile, self.profile_failed = None, False
            self.profile_gen, self.profile_batch = gen, self.batch
            if key is not None:
                self._profiles[key] = (gen, self.batch, None, False)
            return None
        with self._plock:
            if key is None:
                if self.profile_gen == gen and self.profile_batch == self.batch:
                    return self.profile                           # (another worker measured it while this one waited)
            else:
                have = self._profiles.get(key)
                if have and have[0] == gen and have[1] == self.batch:
                    return have[2]
            self.note = "Analysing sample pages so all pages match..."
            prof, failed = None, False
            try:
                prof = cc.build_profile(paths, self.opts, workers=self.n_workers)
            except Exception:
                log_error("Matching pages to each other: " + traceback.format_exc())
                failed = True
            self.profile, self.profile_failed = prof, failed
            self.profile_gen, self.profile_batch = gen, self.batch
            if key is not None:
                self._profiles[key] = (gen, self.batch, prof, failed)
            self.note = ""
            return prof

    def _profile_note(self, rep, opts, prof, key=None):
        """If the sample analysis failed, say so in the page's notes (they show in the Changes list)."""
        failed = self.profile_failed if key is None else bool((self._profiles.get(key) or (0, 0, None, False))[3])
        n = len(self.paths) if key is None else len(self._group_paths.get(key, ()))
        if prof is None and opts.consistency and n > 1 and failed:
            rep["notes"] = (rep.get("notes") + "; " if rep.get("notes") else "") + \
                "pages could not be matched to each other (the sample analysis failed), this page was cleaned on its own"

    def clear(self):
        """Forget all queued work (used when a new batch replaces the old one)."""
        try:
            while True:
                self.q.get_nowait()
        except queue.Empty:
            pass

    def request(self, job: Job, priority: int):
        job.done.clear()
        self._n += 1
        self.q.put((priority, self._n, job))

    def cancel(self, job):
        """Forget every queued request for `job` (it has been let go of; opening it again asks again)."""
        with self.q.mutex:
            keep = [e for e in self.q.queue if e[2] is not job]
            if len(keep) != len(self.q.queue):
                self.q.queue[:] = keep
                heapq.heapify(self.q.queue)

    def front(self, job):
        """`job` is the page on screen: it goes first. Pages that were on screen earlier (asked for at priority -1, one after another as
        you moved through the book) fall back behind everything else, so paging through flagged pages never leaves the page in front of
        you waiting for the ones you have already left. They keep their place in line among themselves and are asked for first again
        if you return to them. A page that is neither being cleaned nor queued gets a first-in-line request (it can never be forgotten)."""
        with self.q.mutex:
            items = list(self.q.queue)
            changed = False
            for k, (p, n, j) in enumerate(items):
                if p < 0 and j is not job:
                    items[k] = (10_000 + n, n, j)
                    changed = True
            if changed:
                self.q.queue[:] = items
                heapq.heapify(self.q.queue)
            has_first = any(p < 0 and j is job for p, n, j in self.q.queue)
        if not has_first and not self.is_active(job) and not job.done.is_set():
            self.request(job, -1)
        return changed

    def ahead(self, job):
        """How many other pages the worker will do before `job`: the one it is busy with, plus every queued page that comes first."""
        try:
            with self.q.mutex:
                entries = list(self.q.queue)
            mine = [(p, n) for p, n, j in entries if j is job]
            first = min(mine) if mine else None
            with self._alock:
                working = {id(j) for j, _t in self._active.values() if j is not job}
            queued = len({id(j) for p, n, j in entries if j is not job and id(j) not in working and (p, n) < first}) if first is not None else 0
            return queued + (1 if working else 0)       # (the workers are busy in parallel: the page waits for the first of them to be free)
        except Exception:
            return 0

    def revive(self):
        """If the worker thread ever died (it should not), start another one on the same queue so a page can never wait for ever."""
        w = self._worker
        if self._stop_evt.is_set() or w is None:
            return False
        revived = False
        for k, t in enumerate(list(self._extra)):          # an additional worker that died is replaced quietly
            if not t.is_alive():
                self._extra[k] = nt = threading.Thread(target=self.run, daemon=True, name=t.name)
                nt.start()
        if w.is_alive():
            return revived
        self._revived += 1
        log_error("The cleaning thread had stopped; starting it again (%d)." % self._revived)
        threading.Thread(target=self.run, daemon=True).start()
        return True

    def run(self):
        if self._worker is None or not self._worker.is_alive():
            self._worker = threading.current_thread()       # (the first thread, or the one that replaced a dead first thread)
        while not self._stop_evt.is_set():
            try:
                _, _, job = self.q.get(timeout=0.2)
            except queue.Empty:
                continue
            claimed = True
            try:
                claimed = self._do(job) is not False
            except BaseException as e:          # nothing may kill the worker: the page gets an error message and the next one carries on
                log_error("Cleaning thread: " + traceback.format_exc())
                try:
                    job.error = cc.friendly_error(e)          # v0.37.35: in plain words
                    job.generation, job.done_sig = self.generation, job.want_sig
                    job.done.set()
                except Exception:
                    pass
            finally:
                if claimed:
                    self._finish_claim(job)

    def _do(self, job):
        """Clean one page. v0.37.35 (harden): only as many pages at once as fit in memory (MEMORY_GATE)."""
        if not self._claim(job):                           # another worker is on this very page: it will say when it is done
            return False
        sz = cc.page_size(job.path)
        need = cc.page_gb(sz[0] * sz[1] / 1e6) if sz else cc.page_gb(4.0)
        MEMORY_GATE.take(need, self._stop_evt)
        try:
            return self._do_page(job)
        finally:
            MEMORY_GATE.give(need)

    def _keep(self, job, want):
        """v0.37.52: put the page's pictures aside, so a fix tool on the finished page starts from them. Never in the way: without room (KEPT_GB, KEPT_FREE_GB) or
        on an error nothing is kept, and the page is cleaned again when a tool asks for it, as before."""
        job.kept = None
        try:
            path = self.keep_path(job) if self.keep_path is not None else None
            if path is None:
                return
            data = pack_kept(job)
            with self._klock:
                self._kept = [e for e in self._kept if e[0] is not job and e[1].parent == path.parent]
                while self._kept and sum(e[2] for e in self._kept) + len(data) > KEPT_GB * 2 ** 30:       # the oldest go first
                    old, p_, _n = self._kept.pop(0)
                    old.kept = None
                    p_.unlink(missing_ok=True)
                if shutil.disk_usage(path.parent).free - len(data) < KEPT_FREE_GB * 2 ** 30:
                    path.unlink(missing_ok=True)
                    return
                path.write_bytes(data)
                self._kept.append((job, path, len(data)))
            job.kept = {"path": path, "sig": want, "report": dict(job.base_report), "profile": job.profile_used}
        except FileNotFoundError:
            pass                                               # (v0.37.54: other pages were opened meanwhile: the folder of these is gone, and so is the use of it)
        except Exception:
            log_error("Keeping a page's pictures: " + traceback.format_exc())

    def _from_kept(self, job, gen, want):
        """v0.37.52: a finished page whose pictures were let go of: the ones put aside when it was cleaned, with its hand fixes put back. Nothing is cleaned, so
        the page is exactly as it was, whatever the Settings say now. False: not possible (its steps were changed, it is to be cleaned again, nothing kept)."""
        kept = getattr(job, "kept", None)
        if not kept or kept["sig"] != want or job.state != "saved" or job.resave or job.clean is not None:
            return False
        try:
            rgb, meta = cc.load_rgb(job.path)
            pics, trace = unpack_kept(kept["path"].read_bytes())
        except Exception:
            log_error("A page's kept pictures: " + traceback.format_exc())
            job.kept = None
            return False
        job.orig, job.meta, job._f = cc.to_u8(rgb), meta, rgb
        job.trace, job.profile_used = trace, kept["profile"]
        job.ref, job.keepcol, job.plain, job.base = pics["ref"], pics["keepcol"], pics["plain"], pics["base"]
        job.base_report, job.report, job.error = dict(kept["report"]), dict(kept["report"]), None
        job.spot_box, job.spot_ref, job.peek, job.pre_geom = None, None, False, None
        self._unbake(job)
        self._replay(job)
        job.replay_msg = ""                                    # (nothing new: the page looks as it did)
        job.generation = job.stage_gen = gen
        job.done_sig = want
        return True

    def fetch(self, job):
        """v0.37.53 ('It should not reclean the image from scratch and the fix tools should become active immediately'): bring a finished page's
        pictures back in a thread of its own, so it never waits for the pages being cleaned: the ones put aside when it was cleaned, or else its
        saved file. True: they are there or on their way (job.done says when). False: the page can only be cleaned again."""
        if job.clean is not None and job.done.is_set():
            return True
        if job.state != "saved" or job.conv or job.resave or job.error or job.fetch_failed:
            return False
        files = self.saved_files(job) if self.saved_files is not None else None
        kept = bool(job.kept) and job.kept["sig"] == job.want_sig
        if getattr(job, "raw", False):                         # (v0.37.59: read anew from the original, which is as quick)
            return False
        key = ("fetch", id(job))
        with self._alock:
            if any(j is job for j, _t in self._active.values()):
                return True
            if not kept and files is None:
                return False
            self._active[key] = (job, time.time())
            job.done.clear()
        threading.Thread(target=self._fetch, args=(job, files, key), daemon=True, name="page-fetch").start()
        return True

    def _fetch(self, job, files, key):
        ok = False
        try:
            gen, want = self.generation, job.want_sig
            ok = self._from_kept(job, gen, want) or (files is not None and self._from_saved(job, gen, want, files))
        except Exception:
            log_error("Bringing a finished page back: " + traceback.format_exc())
        finally:
            job.fetch_failed = not ok
            job.done.set()
            self._finish_claim(job, key)

    def _from_saved(self, job, gen, want, files):
        """v0.37.53: nothing was put aside for this page (a very long session): its saved file, as it is, is what the fix tools go on from. Its earlier hand
        fixes are part of that picture (job.baked); when the page is cleaned again they are put back like any other."""
        def read(p):
            with Image.open(p) as im:
                return np.array(im.convert("RGB"))
        base = read(files[0])
        rgb, meta = cc.load_rgb(job.path)
        ref = read(files[1]) if files[1] is not None else None
        if ref is None or ref.shape != base.shape:             # (without the lined-up original: the scan itself, when the page was not trimmed)
            u8 = cc.to_u8(rgb)
            ref = u8 if u8.shape == base.shape else None
        job.orig, job.meta, job._f = cc.to_u8(rgb), meta, rgb
        job.ref, job.keepcol, job.plain, job.pre_tint, job.base = ref, None, None, None, base
        job.trace = job.profile_used = None
        job.base_report = dict(job.report or {})
        job.spot_box, job.spot_ref, job.peek, job.pre_geom, job.history = None, None, False, None, []
        on = [e for e in job.edits if edit_applied(e)]
        job.baked, job.edits = job.baked + on, [e for e in job.edits if not edit_applied(e)]
        job.saved_sig = App._edit_sig(job)
        job.clean, job.error, job.replay_msg = base, None, ""
        job.generation = job.stage_gen = gen
        job.done_sig = want
        return True

    @staticmethod
    def _unbake(job):
        """The page starts from a picture without its hand fixes again: the ones that were part of it go back on the list, before the later ones."""
        if job.baked:
            job.edits, job.baked = job.baked + job.edits, []

    def _do_page(self, job):
        if True:
            gen = self.generation
            want = job.want_sig
            if job.generation == gen and job.clean is not None and job.done_sig == want:
                job.done.set()
                return
            if self._from_kept(job, gen, want):
                job.done.set()
                return
            job.stages = []
            if getattr(job, "raw", False):
                self._do_raw(job, gen, want)
                return
            try:
                scan = job._f                                  # (v0.37.54: held here: the page may be let go of (Start over) while the sample pages are measured)
                if job.orig is None or scan is None:
                    scan, meta = cc.load_rgb(job.path)
                    job.orig, job.meta = cc.to_u8(scan), meta
                    job._f = scan
                key = self._group.get(job.path)
                got = self._ensure_profile(gen, key)
                opts = job.opts or self.opts
                if job.cover:
                    opts = replace(opts, cover=True)
                prof = (got if key is not None else self.profile) if opts.consistency else None
                holder = {}
                tr = []
                out, rep = cc.clean_array(scan, opts, profile=prof, ref_out=holder, trace=tr,
                                          progress=lambda step, detail="...", _j=job: _j.stages.append((step, detail)))
                cc.trace_close(tr, out)
                job.trace, job.profile_used = tr, prof
                self._profile_note(rep, opts, prof, key)
                job.ref = cc.to_u8(holder["ref"]) if "ref" in holder else None
                job.plain = cc.to_u8(holder["plain"]) if "plain" in holder else None
                job.keepcol = cc.to_u8(holder["keepcol"]) if "keepcol" in holder else None
                job.clean, job.report, job.error = cc.to_u8(out), rep, None
                job.base = job.clean                           # the automatic result (Revert goes back to it)
                job.base_report = dict(rep)
                job.review, job.history, job.spot_box, job.spot_ref, job.peek = rep.get("review"), [], None, None, False
                job.pre_geom = None                            # the pictures above are fresh: no hand trim / rotate has been made on them
                self._keep(job, want)
                job.fetch_failed = job.earlier = False
                self._unbake(job)
                self._replay(job)
                job.generation = gen
                job.done_sig = want
                if self.on_flagged is not None and job.review and job.clean is not None:
                    try:                                       # a test sample must never stop the cleaning
                        self.on_flagged(job, opts, prof)
                    except Exception:
                        log_error("Auto test sample hook: " + traceback.format_exc())
            except Exception as e:
                job.error = cc.friendly_error(e)              # v0.37.35: in plain words
                job.generation = gen          # settled: don't retry until settings change
                job.done_sig = want
                traceback.print_exc()
                log_error("Cleaning %s: %s" % (job.path, traceback.format_exc()))
            job.done.set()

    def _do_raw(self, job, gen, want):
        """v0.37.59 ('Think about auto cleaning or converting as a separate process from the fix tools'): a converted page the fix tools are used on. No
        automatic step runs: its picture is the original, pixel for pixel, with the hand fixes put on it."""
        try:
            scan, meta = cc.load_rgb(job.path)
            scan, cut = cc.drop_footer_banner(scan)                        # v0.37.66: a website's banner is not part of the page
            job.orig, job.meta, job._f = cc.to_u8(scan), meta, scan
            job.ref, job.plain, job.keepcol, job.trace, job.profile_used = job.orig, None, None, None, None
            job.clean = job.base = job.orig
            job.report = {"raw": True, "notes": "", "width": job.orig.shape[1], "height": job.orig.shape[0], "raw_banner": cut}
            job.base_report, job.error, job.review = dict(job.report), None, None
            job.history, job.spot_box, job.spot_ref, job.peek, job.pre_geom, job._ref_img = [], None, None, False, None, None
            job.fetch_failed = job.earlier = False
            self._unbake(job)
            self._replay(job)
            job.stage_gen = gen if not job.edits else job.stage_gen
        except Exception as e:
            job.error = cc.friendly_error(e)
            traceback.print_exc()
            log_error("Opening a converted page %s: %s" % (job.path, traceback.format_exc()))
        job.generation, job.done_sig = gen, want
        job.done.set()

    @staticmethod
    def _replay(job):
        """Put the page's hand edits back on the fresh cleaning, in the order they were made."""
        old, job.edits, job.replay_msg = job.edits, [], ""
        if job.pre_geom is not None:                           # a hand trim / rotate had moved the aligned pictures: back to the first geometry
            for n, v in zip(ALIGNED, job.pre_geom):
                setattr(job, n, v)
            job.pre_geom, job._ref_img = None, None
        job.clean, job.report, job.history, job.pre_tint = job.base, dict(job.base_report or job.report), [], None
        lost, inactive = 0, 0
        for e in old:
            e.pop("skipped", None)
        for e in old:
            snap = None
            if e.get("enabled", True) is False:                    # switched off in the Changes list: kept (with its settings), not applied
                job.edits.append(e)
                inactive += 1
                continue
            try:
                if e.get("kind") in GEOM_KINDS:
                    ee = rs.trim_effective(e, (job.clean.shape[1], job.clean.shape[0])) if e.get("kind") == "trim" else e
                    if ee is None:                                  # the margin leaves nothing to cut: the edit stays, not applied
                        e["skipped"] = True
                        job.edits.append(e)
                        inactive += 1
                        continue
                    g = geometry_job(job, ee)
                    res, snap = ((g[0], g[1]), g[2]) if g else (None, None)
                else:
                    if e.get("kind") == "untint" and not e.get("back") and job.pre_tint is None:
                        job.pre_tint = job.clean
                    res = apply_edit(job.clean, job.ref, job.base, e, {"keepcol": job.keepcol, "pre_tint": job.pre_tint})
            except Exception:
                traceback.print_exc()
                res = None
            if res is None:
                if inactive:                                        # an earlier edit is switched off: this one may only fail because of that, so it is kept, not applied
                    e["skipped"] = True
                    job.edits.append(e)
                    inactive += 1
                    continue
                lost += 1
                continue
            img, delta = res
            job.history.append((job.clean, dict(job.report)) + ((snap,) if snap is not None else ()))
            job.clean = img
            job.report = merge_report(job.report, delta)
            job.edits.append(e)
        if old:
            kept = len(old) - lost - inactive
            job.replay_msg = ("%d hand fix(es) put back on the new cleaning." % kept) + (
                " %d no longer applied (nothing left to fix where they were made, or the original was not available) and were dropped." % lost if lost else "")

    def stop(self):
        self._stop_evt.set()


class Saver(threading.Thread):
    """Writes pages in the background: the working copies of processed pages, and the finished pages when they are finalized (the WebP quality search takes several seconds per page, so the next page is shown
    without waiting for it). Two threads write at once on a computer with the cores for it, so Accept all is not held up by the saves
    once the cleaning is parallel. A page saved twice in a row ends with the newer copy (writes to one file never overlap)."""

    def __init__(self, workers=None):
        super().__init__(daemon=True)
        self.q: "queue.Queue" = queue.Queue()
        self.done, self.errors = [], []
        self.stage_errors = []       # v0.36.71: processed pages whose working copy could not be written
        self.n_workers = workers if workers is not None else (2 if (os.cpu_count() or 1) >= 4 else 1)
        self.quick = queue.Queue()   # v0.37.51: JPG pages only converted to WebP (small files): one quick save each, on most of the cores
        self.n_quick = workers if workers is not None else cc.quick_workers()
        self._lock = threading.Lock()
        self._seq = 0
        self.old_gone, self.old_left = [], []      # v0.36.70: older copies of another file type that were taken away / could not be
        self._page_latest = {}       # page (the file without its ending) -> number of the newest request for it, whatever the type
        self._latest = {}            # file -> number of the newest request for it
        self._file_locks = {}        # page (the file without its ending) -> lock held while it is written
        self._busy = {}              # file -> writes of it that are queued or running (v0.36.43)
        self._eras = {}              # folder key -> the era its sample pages vote for (v0.36.44: the 300 DPI canvas of 'Auto')
        self.result = {}             # v0.36.53: file -> ("ok" | "error", "HH:MM:SS", text) of the newest write that finished (what the page shows as its save status)
        self.now = {}                # v0.36.77: writer thread -> the finished page it is writing now (shown in the Finalize box)
        self.full = set()            # v0.37.35 (harden): folders found on a full disk: later pages for them fail at once (no encoding), until a new Finalize

    def era_of(self, key, paths):
        """The era the pages of one folder agree on (cached: up to 6 scans are read the first time)."""
        with self._lock:
            have = self._eras.get(key)
        if have is None:
            try:
                have = cc.batch_era(paths)
            except Exception:
                have = {"era": None, "share": 0.0, "n": 0}
            with self._lock:
                self._eras[key] = have
        return have

    def submit(self, dst, arr, meta, quality, label, canvas=None, record=None, copy_from=None, src=None, stage=False, load=None):
        """`stage` (v0.36.71): keep a processed page (`dst` is its working copy, nothing goes to the output folder). `load`: read the picture when its turn comes, from this working copy
        or, with "original", from `src` (a whole book can then be queued without holding it in memory). `src` (v0.36.70): the original page; given, its older copies of another file type are taken away once this one is written. `copy_from` (v0.36.69): write a byte copy of this file instead of encoding `arr` (a page that is only converted and already has the wanted type)."""
        with self._lock:
            if not self._busy:                     # v0.37.35: a new round of saving: try a disk that was full again
                self.full.clear()
            self._seq += 1
            seq = self._seq
            self._latest[str(dst)] = self._page_latest[os.path.splitext(str(dst))[0]] = seq
            self._busy[str(dst)] = self._busy.get(str(dst), 0) + 1
        fast = (load == "original" and copy_from is None and not canvas and quality <= 0 and str(dst).lower().endswith(".webp") and cc.is_jpeg(src))
        (self.quick if fast else self.q).put((dst, arr, meta, quality, label, seq, canvas, record, copy_from, src, stage, load))

    def drop_old(self, src, dst):
        """Take away the page's older copies of another file type (v0.36.70), and keep count for the summary."""
        gone, left = cc.remove_old_copies(src, dst)
        self.old_gone += gone
        self.old_left += [str(Path(dst).with_name(n)) for n in left]

    def _note(self, dst, kind, text):
        """Remember the result of the newest write of a file (v0.36.53). Never raises: a status note must not stop the saver."""
        try:
            import time as _t
            with self._lock:
                self.result[str(dst)] = (kind, _t.strftime("%H:%M:%S"), text)
        except Exception:
            pass

    def pending(self):
        return self.q.unfinished_tasks + self.quick.unfinished_tasks

    def writing(self):
        """v0.36.77: the finished pages being written right now."""
        with self._lock:
            return sorted(self.now.values(), key=cc.natural_key)

    def busy_for(self, dst):
        """True while a write of THIS file is queued or running (v0.36.43: a page's saved copy was treated as 'not there' while ANY page was
        being saved, so paging back through finished pages during a save cleaned them all again)."""
        with self._lock:
            return self._busy.get(str(dst), 0) > 0

    def start(self):
        super().start()
        for _i in range(max(0, self.n_workers - 1)):
            threading.Thread(target=self.run, daemon=True, name="saver-%d" % (_i + 2)).start()
        for _i in range(self.n_quick):
            threading.Thread(target=self.run, args=(self.quick,), daemon=True, name="quick-saver-%d" % (_i + 1)).start()

    def run(self, line=None):
        line = self.q if line is None else line
        while True:
            dst, arr, meta, quality, label, seq, canvas, record, copy_from, src, stage, load = line.get()
            try:
                with self._lock:
                    flock = self._file_locks.setdefault(os.path.splitext(str(dst))[0], threading.Lock())
                with flock:
                    if self._latest.get(str(dst)) != seq:
                        if not stage:
                            self.done.append((label, "replaced by a newer save"))   # a later request for the same file will write it
                        continue
                    if not stage and str(dst.parent) in self.full:
                        raise OSError(28, "No space left on device (found when an earlier page of this folder was written)")
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    if stage:
                        self._note(dst, "ok", cc.write_working(arr, dst))
                        continue
                    with self._lock:
                        self.now[threading.get_ident()] = label
                    cut = cc.footer_banner_px(src) if load == "original" and src is not None else 0      # v0.37.66: a converted page loses a website's banner too
                    if cut and line is not self.quick:
                        rgb, meta = cc.load_rgb(src)
                        arr, copy_from = cc.to_u8(rgb)[:-cut], None
                    elif load is not None and line is not self.quick:
                        if load == "original" and copy_from is not None:
                            cc.readable_quick(copy_from)                   # v0.37.20: a page already of the wanted type is copied as it is - only a light check
                            arr = None                                     # that the file is whole first, no decoding of the picture
                        elif load == "original":
                            rgb, meta = cc.load_rgb(src)
                            arr = cc.to_u8(rgb)
                        else:
                            arr = cc.read_working(load)
                    extra = ", website banner cut off (%d px)" % cut if cut else ""
                    if canvas and cc.canvas_choice(canvas.get("choice")) != "off":
                        # v0.36.44: the 300 DPI era canvas is put on the finished page here, as it is written: the page on screen and every fix tool (Undo, Reset page,
                        # Trim / rotate) keep working on the cleaned art itself. A failure leaves the page as it was cleaned (the reason is in canvas["info"]).
                        cons = self.era_of(canvas.get("key"), canvas.get("paths") or []) if cc.canvas_choice(canvas.get("choice")) == "auto" and len(canvas.get("paths") or []) > 1 else None
                        arr, ci = cc.apply_canvas(arr, canvas.get("choice"), canvas.get("report"), cons, cover=bool(canvas.get("cover")))
                        canvas["info"] = ci
                        if ci and not ci.get("skipped"):
                            meta = cc.canvas_meta(meta)
                            extra += ", %s canvas %dx%d" % (ci["era"], ci["canvas"][0], ci["canvas"][1])
                    _msg = (cc.jpeg_to_webp(src, dst, cut) if line is self.quick else
                            cc.copy_page(copy_from, dst) if copy_from is not None else cc.save_image(arr, dst, meta or {}, quality)) + extra
                    self.done.append((label, _msg))
                    self._note(dst, "ok", _msg)
                    if src is not None and self._page_latest.get(os.path.splitext(str(dst))[0]) == seq:      # (an older request must not remove what a newer one wrote)
                        self.drop_old(src, dst)
                    if record is not None:                          # v0.36.56: the page's record, beside it; a failure here is a warning, never a failed page
                        try:
                            cc.write_record(dst, record)
                        except Exception as _e:
                            self.done.append((label, "record file not written: %s: %s" % (type(_e).__name__, _e)))
                            try:
                                log_error("record file not written for %s: %s: %s" % (label, type(_e).__name__, _e))
                            except Exception:
                                pass
            except Exception as e:
                if isinstance(e, OSError) and getattr(e, "errno", None) == 28:
                    self.full.add(str(Path(dst).parent))
                (self.stage_errors if stage else self.errors).append((label, cc.friendly_error(e)))     # v0.37.35: in plain words
                self._note(dst, "error", cc.friendly_error(e))
                if not (isinstance(e, OSError) and getattr(e, "errno", None) == 28):
                    traceback.print_exc()
            finally:
                with self._lock:
                    self.now.pop(threading.get_ident(), None)
                    n_ = self._busy.get(str(dst), 0) - 1
                    if n_ > 0:
                        self._busy[str(dst)] = n_
                    else:
                        self._busy.pop(str(dst), None)
                line.task_done()


# --------------------------------------------------------------------------- #
# Zoom / pan image pane
# --------------------------------------------------------------------------- #
def shift_held(e):
    """Shift was down during this mouse event."""
    s = getattr(e, "state", 0)
    return isinstance(s, int) and bool(s & 0x0001)


class ImagePane(tk.Canvas):
    """Canvas showing one image; view state (zoom + centre) is shared via `view`."""

    def __init__(self, master, title, view, on_change):
        super().__init__(master, bg=VIEW_BG, highlightthickness=0, cursor="fleur")
        self.title, self.view, self.on_change = title, view, on_change
        self.img = None                  # PIL image (full res)
        self.photo = None
        self._drag = None
        self._click = self._rclick = None    # where a left / right press started while it can still turn out to be a click (zoom in / out)
        self._map = (0.0, 0.0, 1.0)      # canvas -> image mapping of the last draw: x0, y0, zoom
        self.on_stroke, self.brush, self.brush_w = None, False, BRUSH_W     # freehand brush (Repair, Pencil, Eraser)
        self.brush_fill, self.brush_ring = "#ff3b30", "#ff3b30"     # the stroke being painted / the brush circle (v0.36.74: the pencil shows its colour)
        self.on_pick, self.pick_next = None, False                  # Alt + click (or the next click after Pick colour) takes a colour
        self._stroke, self._stroke_xy = None, []
        self.lasso, self.on_lasso, self._lasso, self._lasso_xy = False, None, None, []   # v0.36.83: free-form outline round an area
        self.fill, self.on_fill, self._fill_at = False, None, None    # v0.37.27: Fill area - a click inside an area
        self.split = None                 # split compare: x position of the divider as a fraction of the width (None = off)
        self.other_getter = None          # returns the original in the same geometry (PIL) for the split view, or None
        self._split_drag = False
        self._split_drawn = False         # the divider is on screen (only then can it be grabbed)
        self.on_image = None              # called after set_image (v0.36.73)
        self.empty_text = ""              # shown while no picture is loaded
        self.banner_reserve = 0           # width kept free at the right of the banner (for buttons placed over the image)
        self.banner = ""                  # tool name + instruction shown at the bottom of the image while a tool is on
        self.on_box = self.on_ref = None  # set on the CLEANED pane: drag a box round a stain / click a clean sample
        self.fix_mode = False             # 'Fix a stain' on: plain drag draws the box, plain click picks the clean colour
        self.mark_box = self.mark_ref = None
        self.mark_edit = None            # v0.37.61: the hand fix clicked in the list: outlined on the page
        self.safe_rings = self.area_mask = None      # v0.37.62: protected areas (green stripes); the area under the mouse with Fill area on (blue)
        self.on_over = self.line_key = None
        self.straight, self._line_from, self._ov = False, None, []
        self._rubber = None
        self.bind("<Configure>", lambda e: self.redraw())
        self.bind("<ButtonPress-1>", self._press)
        self.bind("<B1-Motion>", self._move)
        self.bind("<ButtonRelease-1>", self._release)
        self.bind("<Alt-Button-1>", self._alt_pick)                 # v0.36.74: the pencil's colour
        self.bind("<ButtonPress-3>", self._press_pan)               # right button always pans (even while fixing a stain)
        self.bind("<B3-Motion>", self._move)
        self.bind("<ButtonRelease-3>", self._release_pan)
        self.bind("<Motion>", self._hover)
        self.bind("<Leave>", lambda e: self.delete("brushcur"))
        self.bind("<MouseWheel>", self._wheel)          # Windows / macOS
        self.bind("<Button-4>", lambda e: self._zoom(1.15, e))   # Linux
        self.bind("<Button-5>", lambda e: self._zoom(1 / 1.15, e))

    def set_image(self, pil):
        self.img = pil
        self.redraw()
        if self.on_image:
            self.on_image()                                          # v0.36.73: the slider view puts the pane with a picture on top

    # -- geometry
    def fit_zoom(self):
        if self.img is None:
            return 1.0
        m = 2 * FIT_MARGIN if self.img.width > 4 * FIT_MARGIN else 0           # v0.37.0: a grey frame round the whole page, so its edges show
        w, h = max(self.winfo_width() - m, 1), max(self.winfo_height() - m, 1)
        return min(w / self.img.width, h / self.img.height)

    def redraw(self):
        self.delete("all")
        if self.img is None:
            if self.empty_text:
                w_, h_ = max(self.winfo_width(), 2), max(self.winfo_height(), 2)
                self.create_text(w_ / 2, h_ / 2, text=self.empty_text, fill="#7a7a7a", font=("Segoe UI", 13), justify="center",
                                 width=max(w_ - 60, 100))
            return
        cw, ch = max(self.winfo_width(), 2), max(self.winfo_height(), 2)
        fz = self.fit_zoom()
        z = fz if self.view["fit"] else self.view["zoom"]
        iw, ih = self.img.size
        cx, cy = self.view["cx"] * iw, self.view["cy"] * ih
        if self.view["fit"]:
            cx, cy = iw / 2, ih / 2
        # source rectangle (in image px) that fills the canvas
        sw, sh = cw / z, ch / z
        x0, y0 = cx - sw / 2, cy - sh / 2
        x0 = min(max(x0, min(0, iw - sw)), max(0, iw - sw)) if sw < iw else (iw - sw) / 2
        y0 = min(max(y0, min(0, ih - sh)), max(0, ih - sh)) if sh < ih else (ih - sh) / 2
        box = (max(0, x0), max(0, y0), min(iw, x0 + sw), min(ih, y0 + sh))
        if box[2] <= box[0] or box[3] <= box[1]:
            return
        crop = self.img.crop(tuple(int(round(v)) for v in box))
        tw, th = max(1, int(round(crop.width * z))), max(1, int(round(crop.height * z)))
        resample = Image.LANCZOS if z < 1 else (Image.NEAREST if z >= 3 else Image.BICUBIC)
        crop = crop.resize((tw, th), resample)
        split_x = None
        self._split_drawn = False
        if self.split is not None and self.other_getter:
            other = self.other_getter()
            if other is not None and other.size == self.img.size:
                split_x = int(self.split * cw)
                oc = other.crop(tuple(int(round(v)) for v in box)).resize((tw, th), resample)
                left = int(split_x - (box[0] - x0) * z)               # divider position inside the drawn picture
                if left > 0:
                    crop = crop.copy()
                    crop.paste(oc.crop((0, 0, min(left, tw), th)), (0, 0))
        self.photo = ImageTk.PhotoImage(crop)
        self._map = (x0, y0, z)
        self.create_image((box[0] - x0) * z, (box[1] - y0) * z, image=self.photo, anchor="nw")
        self._draw_marks()
        if split_x is not None:
            self._split_drawn = True
            self.create_line(split_x, 0, split_x, ch, fill="#ffd60a", width=2, tags="split")
            self.create_oval(split_x - 14, ch // 2 - 14, split_x + 14, ch // 2 + 14, fill="#262626", outline="#ffd60a", width=2, tags="split")
            self.create_text(split_x, ch // 2, text="\u25c0\u25b6", fill="#ffd60a", font=("Segoe UI", 8, "bold"), tags="split")
            self.create_text(split_x - 8, 44, text="ORIGINAL", fill="#ffd60a", anchor="e", font=("Segoe UI", 9, "bold"), tags="split")
            self.create_text(split_x + 8, 44, text="CLEANED", fill="#ffd60a", anchor="w", font=("Segoe UI", 9, "bold"), tags="split")
        else:
            self._draw_title()                                       # (with the divider, its own ORIGINAL / CLEANED labels say it)
        if self.banner:                                              # a plate exactly as wide as the text (measured, not guessed)
            avail = max(cw - self.banner_reserve, 200) - 6
            txt = self.create_text(16, ch - 18, text=self.banner, fill="#ffd60a", anchor="w", font=("Segoe UI", 10, "bold"),
                                   width=max(120, avail - 20), tags="banner")       # wraps to two lines on a narrow view
            try:
                x0, y0, x1, y1 = self.bbox(txt)
            except Exception:
                x0, y0, x1, y1 = 16, ch - 28, 6 + 8 * len(self.banner) + 20, ch - 8
            plate = self.create_rectangle(6, min(y0, ch - 30) - 4, x1 + 10, max(y1, ch - 8) + 4, fill="#262626", outline="#ff9f0a",
                                          tags="banner")
            self.tag_lower(plate, txt)

    def _draw_title(self):
        """The ORIGINAL / CLEANED badge: a dark plate that is exactly as wide as the text (measured, not guessed)."""
        txt = self.create_text(13, 16, text=self.title, fill=FG, anchor="w", font=("Segoe UI", 9, "bold"))
        try:
            right = self.bbox(txt)[2] + 7
        except Exception:
            right = 6 + 8 * len(self.title) + 14                     # could not measure: the old estimate
        plate = self.create_rectangle(6, 6, right, 26, fill="#262626", outline="")
        self.tag_lower(plate, txt)

    # -- marks for "fix this spot"
    def _to_img(self, ex, ey):
        x0, y0, z = self._map
        iw, ih = self.img.size
        return min(max((x0 + ex / z) / iw, 0.0), 1.0), min(max((y0 + ey / z) / ih, 0.0), 1.0)

    def _to_canvas(self, fx, fy):
        x0, y0, z = self._map
        iw, ih = self.img.size
        return (fx * iw - x0) * z, (fy * ih - y0) * z

    def set_safe(self, rings):
        self.safe_rings, self._safe_mask = rings, None
        self._draw_over()

    def set_area(self, mask):
        self.area_mask = mask
        self._draw_over()

    def _draw_over(self):
        """v0.37.62: the see-through layers over the page: blue where Fill area will work, green stripes where nothing may."""
        self.delete("over")
        self._ov = []
        if self.img is None or (self.area_mask is None and not self.safe_rings):
            return
        iw, ih = self.img.size
        x0, y0, z = self._map
        cw, ch = max(self.winfo_width(), 2), max(self.winfo_height(), 2)
        bx = (int(max(0, x0)), int(max(0, y0)), int(min(iw, math.ceil(x0 + cw / z))), int(min(ih, math.ceil(y0 + ch / z))))
        if bx[2] <= bx[0] or bx[3] <= bx[1]:
            return
        size = (max(1, int(round((bx[2] - bx[0]) * z))), max(1, int(round((bx[3] - bx[1]) * z))))
        if self.safe_rings and (self._safe_mask is None or self._safe_mask.shape != (ih, iw)):
            self._safe_mask = cc.poly_mask((ih, iw), self.safe_rings)
        for m, rgb, stripes in ((self.area_mask, (30, 120, 255), False), (self._safe_mask if self.safe_rings else None, (50, 205, 110), True)):
            if m is None or m.shape[:2] != (ih, iw):
                continue
            part = cv2.resize(m[bx[1]:bx[3], bx[0]:bx[2]], size, interpolation=cv2.INTER_AREA if z < 1 else cv2.INTER_NEAREST)
            on = (part > 100).astype(np.uint8)
            if not on.any():
                continue
            rim = cv2.morphologyEx(np.pad(on, 1), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))[1:-1, 1:-1] > 0
            if stripes:
                yy, xx = np.ogrid[:size[1], :size[0]]
                a = np.where((on > 0) & ((xx + yy) % 12 < 2), 190, 0)
            else:
                a = on.astype(np.int32) * 80
            a = np.where(rim, 235, a).astype(np.uint8)
            pic = ImageTk.PhotoImage(Image.fromarray(np.dstack([np.full(a.shape, v, np.uint8) for v in rgb] + [a]), "RGBA"))
            self._ov.append(pic)
            self.create_image((bx[0] - x0) * z, (bx[1] - y0) * z, image=pic, anchor="nw", tags="over")
        for t in ("split", "banner", "brushcur", "rubber"):
            self.tag_raise(t)

    def _draw_edit(self, e):
        """v0.37.61: the place of a hand fix, in yellow dashes: its outline (Fill area), its stroke and the box round it (Brush), its box, or the whole page."""
        look = dict(fill="#ffc800", width=2, dash=(6, 4))
        rings = e.get("poly") or []
        if rings and not isinstance(rings[0][0], (list, tuple)):
            rings = [rings]
        for r in rings:
            if len(r) > 2:
                step = max(1, len(r) // 1500)
                pts = [self._to_canvas(*p[:2]) for p in list(r)[::step]]
                self.create_line(*[v for p in pts + pts[:1] for v in p], **look)
        if rings:
            return
        b = e.get("box")
        if e.get("pts"):
            ps = [self._to_canvas(*p[:2]) for p in e["pts"]]
            r = max(4.0, 0.5 * float(e.get("width", 0.0)) * self.img.size[0] * self._map[2])
            xs, ys = [p[0] for p in ps], [p[1] for p in ps]
            c = (min(xs) - r, min(ys) - r, max(xs) + r, max(ys) + r)
        elif e.get("pt") and not b:
            x, y = self._to_canvas(*e["pt"])
            c = (x - 12, y - 12, x + 12, y + 12)
        else:
            b = b or (0.0, 0.0, 1.0, 1.0)
            c = self._to_canvas(b[0], b[1]) + self._to_canvas(b[2], b[3])
        self.create_line(c[0], c[1], c[2], c[1], c[2], c[3], c[0], c[3], c[0], c[1], **look)

    def _draw_marks(self):
        if self.img is None:
            return
        self._draw_over()
        if self.mark_edit:
            self._draw_edit(self.mark_edit)
        if self.mark_box:
            a, b = self._to_canvas(self.mark_box[0], self.mark_box[1]), self._to_canvas(self.mark_box[2], self.mark_box[3])
            self.create_rectangle(a[0], a[1], b[0], b[1], outline="#ff3b30", width=2, dash=(6, 3))
        if self.mark_ref:
            x, y = self._to_canvas(*self.mark_ref)
            self.create_oval(x - 9, y - 9, x + 9, y + 9, outline="#34c759", width=3)
            self.create_line(x - 14, y, x + 14, y, fill="#34c759", width=2)
            self.create_line(x, y - 14, x, y + 14, fill="#34c759", width=2)

    def set_marks(self, box=None, ref=None):
        self.mark_box, self.mark_ref = box, ref
        self.redraw()

    # -- interaction (updates shared view, then asks both panes to redraw)
    def set_banner(self, text):
        if text != self.banner:
            self.banner = text
            self.redraw()

    def _hover(self, e):
        """Repair tool: show the brush as a circle of its real size on the cursor.
        v0.37.22 ('Scale the brush indicator ... radius with brush size, and adjust its brightness/lightness with strength. Clamp extreme radii and keep
        a subtle contrast outline'): the radius is kept between BRUSH_R_MIN and BRUSH_R_MAX_SHARE of the picture area; a dark ring under the coloured
        one keeps it visible on light and dark panels; the colour runs from dim (low strength) to full (high strength); a dot marks the centre."""
        self.delete("brushcur")
        self.delete("lineto")
        if self.img is not None and self.fix_mode and self.fill and self.on_over and self._fill_at is None:
            iw_, ih_ = self.img.size
            if 0 <= self._map[0] + e.x / self._map[2] < iw_ and 0 <= self._map[1] + e.y / self._map[2] < ih_:
                self.on_over(*self._to_img(e.x, e.y))
        if self.brush and self.img is not None and self._stroke is None and shift_held(e) and self._line_start() is not None:
            a = self._to_canvas(*self._line_start())                 # v0.37.62: Shift: the line a click would paint
            self.create_line(a[0], a[1], e.x, e.y, fill="#ffd60a", width=2, dash=(6, 3), tags="lineto")
        if self.brush and self.img is not None:
            r = self.brush_w * self.img.size[0] * self._map[2] / 2.0
            r = brush_radius_clamped(r, self.winfo_width(), self.winfo_height())
            col = brush_ring_colour(self.brush_ring, getattr(self, "brush_level", None))
            self.create_oval(e.x - r - 1, e.y - r - 1, e.x + r + 1, e.y + r + 1, outline="#000000", width=3, tags="brushcur")
            self.create_oval(e.x - r, e.y - r, e.x + r, e.y + r, outline=col, width=1, tags="brushcur")
            if r >= 6:
                self.create_oval(e.x - 1, e.y - 1, e.x + 1, e.y + 1, outline=col, fill=col, tags="brushcur")

    def set_fix_mode(self, on, brush=False, lasso=False, fill=False):
        self.fix_mode = on
        self.brush = bool(on and brush)                              # brush: paint a stroke instead of dragging a box
        self.lasso = bool(on and lasso and not brush)                # v0.36.83: draw a free-form outline instead of dragging a box
        self.fill = bool(on and fill and not brush)                  # v0.37.27: click inside an area
        self.configure(cursor="pencil" if self.brush else ("crosshair" if on else "fleur"))
        if not on:
            self.pick_next = False

    def _line_start(self):
        """Where a straight line starts: the end of the last stroke, made with this tool on this page."""
        if self._line_from is None or (self.line_key and self._line_from[0] != self.line_key()):
            return None
        return self._line_from[1]

    def _keys_back(self):
        """v0.37.61: a click on the page takes the keyboard back from a text box (after a Hex colour was typed, Z and the tool keys went on into that box)."""
        try:
            if isinstance(self.focus_get(), _TEXT_OWNERS):
                self.focus_set()
        except Exception:
            pass

    def _alt_pick(self, e):
        self._keys_back()
        if self.img is not None and self.on_pick:
            self.pick_next = False
            self.on_pick(*self._to_img(e.x, e.y))
        return "break"

    def _press(self, e):
        self._keys_back()
        if self.pick_next and self.img is not None and self.on_pick:
            self.pick_next = False                           # Pick colour: this click takes the colour
            self.on_pick(*self._to_img(e.x, e.y))
            return
        if self.split is not None and self._split_drawn and abs(e.x - self.split * max(self.winfo_width(), 1)) <= 14:
            self._split_drag = True                          # grab the divider (works whatever tool is on)
            return
        if self.img is not None and self.fix_mode and self.brush and self.on_stroke:
            at = self._line_start() if shift_held(e) else None
            self.straight = at is not None                            # v0.37.62: Shift + click: a straight line from the last click or stroke
            self._stroke = ([at] if self.straight else []) + [self._to_img(e.x, e.y)]
            self._stroke_xy = ([self._to_canvas(*at)] if self.straight else []) + [(e.x, e.y)]
            return
        if self.img is not None and self.fix_mode and self.fill and self.on_fill:
            self._fill_at = (e.x, e.y)                               # v0.37.27: Fill area - a click (a drag moves the page)
            self._drag = (e.x, e.y)
            return
        if self.img is not None and self.fix_mode and self.lasso and self.on_lasso:
            self._lasso = [self._to_img(e.x, e.y)]                   # v0.36.83: start of a free-form outline (a click on its own: a clean colour)
            self._lasso_xy = [(e.x, e.y)]
            return
        if self.img is not None and self.on_box and self.fix_mode:
            self._rubber = (e.x, e.y)                                # drag = box round the stain, click = clean colour
            return
        self._drag = (e.x, e.y)
        self._click = (e.x, e.y)                                     # no tool on: a click without moving zooms in on that spot

    def _press_pan(self, e):
        self._drag = (e.x, e.y)
        self._rclick = (e.x, e.y)                                    # right-click without moving zooms back out

    def _release_pan(self, e):
        click, self._rclick, self._drag = self._rclick, None, None
        if click is not None and self.img is not None and abs(e.x - click[0]) <= CLICK_SLOP and abs(e.y - click[1]) <= CLICK_SLOP:
            self.step_zoom(-1, e.x, e.y)

    def _release(self, e):
        if self._split_drag:
            self._split_drag = False
            return
        if self._fill_at is not None:                                 # v0.37.27: Fill area
            at, self._fill_at, self._drag = self._fill_at, None, None
            if self.img is not None and self.on_fill and abs(e.x - at[0]) <= CLICK_SLOP and abs(e.y - at[1]) <= CLICK_SLOP:
                self.on_fill(*self._to_img(at[0], at[1]))
            return
        if self._stroke is not None and self.img is not None:
            pts, self._stroke, self._stroke_xy = self._stroke, None, []
            self.delete("rubber")
            self.delete("lineto")
            if self.on_stroke and pts:
                self._line_from = (self.line_key() if self.line_key else None, pts[-1])
                self.on_stroke(pts)
            self.straight = False
            self._drag = None
            return
        if self._lasso is not None and self.img is not None:
            pts, xy, self._lasso, self._lasso_xy = self._lasso, self._lasso_xy, None, []
            self.delete("rubber")
            xs, ys = [p[0] for p in xy], [p[1] for p in xy]
            if len(pts) >= 3 and (max(xs) - min(xs)) > 6 and (max(ys) - min(ys)) > 6:
                self.on_lasso(pts)                                   # the outline is closed back to where it started
            elif self.on_ref:
                self.on_ref(*self._to_img(e.x, e.y))                 # a click: this spot has the correct colour (Stain) / true black
            self._drag = None
            return
        if self._rubber is not None and self.img is not None:
            start, self._rubber = self._rubber, None
            self.delete("rubber")
            a, b = self._to_img(*start), self._to_img(e.x, e.y)
            if abs(e.x - start[0]) < 5 and abs(e.y - start[1]) < 5:
                if self.on_ref:
                    self.on_ref(*b)                                  # a click: this spot has the correct colour
            else:                                                    # (v0.37.54: a box under half a percent of the page was dropped without a word)
                self.on_box(min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1]))
        click, self._click, self._drag = self._click, None, None
        if click is not None and self.img is not None and abs(e.x - click[0]) <= CLICK_SLOP and abs(e.y - click[1]) <= CLICK_SLOP:
            self.step_zoom(1, e.x, e.y)                                # a plain click on the picture: zoom in on that spot

    def _move(self, e):
        if self._split_drag:
            self.split = min(max(e.x / max(self.winfo_width(), 1), 0.02), 0.98)
            self.redraw()
            return
        if self._stroke is not None:
            if self.straight:                                         # (its end follows the mouse until the button is let go)
                del self._stroke[1:], self._stroke_xy[1:]
            self._stroke.append(self._to_img(e.x, e.y))
            self._stroke_xy.append((e.x, e.y))
            self.delete("rubber")
            self._hover(e)
            if len(self._stroke_xy) > 1 and self.img is not None:
                wpx = max(3, int(self.brush_w * self.img.size[0] * self._map[2]))
                self.create_line(*[c for p in self._stroke_xy for c in p], fill=self.brush_fill, width=wpx, capstyle="round",
                                 joinstyle="round", tags="rubber", stipple="gray50")
            return
        if self._lasso is not None:
            self._lasso.append(self._to_img(e.x, e.y))
            self._lasso_xy.append((e.x, e.y))
            self.delete("rubber")
            if len(self._lasso_xy) > 1:
                self.create_line(*[c for p in self._lasso_xy + self._lasso_xy[:1] for c in p], fill="#ff3b30", width=2, dash=(6, 3), tags="rubber")
            return
        if self._rubber is not None:
            self.delete("rubber")
            self.create_rectangle(self._rubber[0], self._rubber[1], e.x, e.y, outline="#ff3b30", width=2, dash=(6, 3), tags="rubber")
            return
        if self._drag is None or self.img is None:
            return
        start = self._click or self._rclick
        if start is not None:
            if abs(e.x - start[0]) <= CLICK_SLOP and abs(e.y - start[1]) <= CLICK_SLOP:
                return                                               # still within a click: do not pan yet
            self._click = self._rclick = None                        # it is a drag: pans, never zooms
        self._enter_manual()
        z = self.view["zoom"]
        dx, dy = (e.x - self._drag[0]) / z, (e.y - self._drag[1]) / z
        self._drag = (e.x, e.y)
        iw, ih = self.img.size
        self.view["cx"] = min(max(self.view["cx"] - dx / iw, 0.0), 1.0)
        self.view["cy"] = min(max(self.view["cy"] - dy / ih, 0.0), 1.0)
        self.on_change()

    def _wheel(self, e):
        self._zoom(1.15 if e.delta > 0 else 1 / 1.15, e)

    def _zoom(self, factor, e):
        """Scroll wheel: zoom about the point under the cursor; zooming out past the whole page snaps back to it."""
        if self.img is None:
            return
        fz, cur = self.fit_zoom(), self.current_zoom()
        new = min(cur * factor, MAX_PREVIEW_ZOOM)
        if new <= fz * 1.02:
            self.reset_zoom()
            return
        iw, ih = self.img.size
        fx, fy = self._to_img(e.x, e.y)                              # the picture point under the cursor stays under it
        cw, ch = max(self.winfo_width(), 2), max(self.winfo_height(), 2)
        self.view.update(fit=False, zoom=new, cx=min(max(fx - (e.x - cw / 2) / new / iw, 0.0), 1.0),
                         cy=min(max(fy - (e.y - ch / 2) / new / ih, 0.0), 1.0))
        self.on_change()

    def current_zoom(self):
        return self.fit_zoom() if self.view["fit"] else self.view["zoom"]

    def reset_zoom(self):
        """Back to the whole page in the window (the way every page opens)."""
        self.view.update(fit=True, cx=0.5, cy=0.5)
        self.on_change()

    def step_zoom(self, direction, x=None, y=None):
        """One zoom step in (+1) or out (-1), centred on the canvas point (x, y) (the view centre when None). Stepping in past the
        biggest zoom, or out to the whole page, returns to the whole page - the view can never get stuck zoomed in."""
        if self.img is None:
            return
        fz, cur = self.fit_zoom(), self.current_zoom()
        if direction > 0:
            if cur >= MAX_PREVIEW_ZOOM * 0.98:
                self.reset_zoom()
                return
            new = min(cur * ZOOM_STEP, MAX_PREVIEW_ZOOM)
        else:
            new = cur / ZOOM_STEP
            if new <= fz * 1.1:
                self.reset_zoom()
                return
        if x is not None:
            fx, fy = self._to_img(x, y)
        elif self.view["fit"]:
            fx, fy = 0.5, 0.5
        else:
            fx, fy = self.view["cx"], self.view["cy"]
        self.view.update(fit=False, zoom=new, cx=fx, cy=fy)
        self.on_change()

    def _enter_manual(self):
        if self.view["fit"]:
            self.view["fit"] = False
            self.view["zoom"] = self.fit_zoom()
            self.view["cx"] = self.view["cy"] = 0.5


# --------------------------------------------------------------------------- #
# Settings dialog
# --------------------------------------------------------------------------- #
class SettingsDialog(tk.Toplevel):
    def __init__(self, master, opts, apply_cb, output_root="", auto_sample=False, sample_cb=None, canvas_era=None, canvas_cb=None):
        super().__init__(master)
        if canvas_era is None:
            canvas_era = getattr(master, "canvas_era", "off")           # v0.36.44: the window's own saved choice and setter (the call above is unchanged from 0.36.42)
        if canvas_cb is None:
            canvas_cb = getattr(master, "set_canvas_era", None)
        self.record_cb = getattr(master, "set_record_pages", None)                       # v0.36.56: the window's own saved choice and setter, like the canvas above
        self.record_var = tk.BooleanVar(value=bool(getattr(master, "record_pages", False)))
        self.title("Cleaning settings")
        self.configure(bg=BG)
        self.resizable(False, False)
        self.transient(master)
        self.apply_cb = apply_cb
        self.sample_cb = sample_cb
        self.canvas_cb = canvas_cb
        self.canvas_var = tk.StringVar(value=CANVAS_LABELS.get(cc.canvas_choice(canvas_era), CANVAS_LABELS["off"]))      # v0.36.44: a save-time choice, like the test samples: it never cleans a page again
        self.auto_sample_var = tk.BooleanVar(value=bool(auto_sample))      # v0.36.42: a workflow choice, not a cleaning option (switching it never cleans a page again)
        self.base_opts = opts
        self.vars = {
            "deskew": tk.BooleanVar(value=opts.deskew),
            "color": tk.BooleanVar(value=opts.color),
            "levels": tk.BooleanVar(value=opts.levels),
            "denoise_on": tk.BooleanVar(value=opts.denoise > 0),
            "deblur_on": tk.BooleanVar(value=opts.deblur > 0),
            "denoise": tk.DoubleVar(value=opts.denoise if opts.denoise > 0 else 1.0),
            "deblur": tk.DoubleVar(value=opts.deblur if opts.deblur > 0 else 1.0),
            "thin_text": tk.DoubleVar(value=opts.thin_text),
            "color_strength": tk.DoubleVar(value=opts.color_strength),
            "saturation": tk.DoubleVar(value=opts.saturation),
            "max_angle": tk.DoubleVar(value=opts.max_angle),
            "light_strength": tk.DoubleVar(value=opts.light_strength),
            "consistency": tk.BooleanVar(value=opts.consistency),
            "ink_fix": tk.BooleanVar(value=opts.ink_fix),
            "edge_ink_fix": tk.BooleanVar(value=opts.edge_ink_fix),
            "edge_paper": tk.BooleanVar(value=opts.edge_paper),
            "fix_frame": tk.BooleanVar(value=opts.fix_frame),
            "lettering": tk.BooleanVar(value=opts.lettering > 0),
            "restore_colour": tk.BooleanVar(value=opts.restore_colour > 0),
            "remove_smudges": tk.BooleanVar(value=opts.remove_smudges),
            "blend_colour": tk.BooleanVar(value=opts.blend_colour > 0),
            "centre_art": tk.BooleanVar(value=opts.centre_art),
            "crease_fix": tk.BooleanVar(value=opts.crease_fix > 0),         # v0.36.44: the three guarded repair passes (all off unless ticked)
            "stain_spot": tk.BooleanVar(value=opts.stain_spot > 0),
            "cool_fringe": tk.BooleanVar(value=opts.cool_fringe > 0),
            "edges": tk.StringVar(value=EDGE_LABELS.get(opts.rotate_edges, EDGE_LABELS["pad"])),
        }
        pad = dict(padx=10, pady=3)
        foot = ttk.Frame(self, padding=(12, 6, 12, 12))
        foot.pack(side="bottom", fill="x")                           # packed first: the buttons stay in view however tall the list is
        body = ScrollFrame(self)
        body.pack(side="top", fill="both", expand=True)
        f = ttk.Frame(body.inner, padding=(12, 12, 12, 0))
        f.grid()
        r = 0
        ttk.Label(f, foreground=MUTED, justify="left", wraplength=430, text="Cleaning strength (Gentle / Normal / Strong) is the slide in the "
                                             "Page assistant window.").grid(row=r, column=0, columnspan=3, sticky="w", **pad)
        r += 1
        for key, label, note in (("deskew", "Straighten (deskew)", ""),
                                 ("color", "Fix yellowing / paper colour", ""),
                                 ("levels", "Auto lighting: shadows, brightness, contrast", ""),
                                 ("consistency", "Match pages to each other", "Same paper colour, and stains removed the same way on every page."),
                                 ("edge_paper", "Clean stains on the blank paper along page edges and margins", ""),
                                 ("edge_ink_fix", "Remove stains that start at a page edge, even over art",
                                  "Within 1.4 in of the edge. Stains in the middle of a page are left for you to mark."),
                                 ("ink_fix", "Also try to remove stains anywhere on printed colour", "A best guess, so it is off by default."),
                                 ("fix_frame", "Trim black scan edges and repair damaged page sides",
                                  "Also fills slide-mount wedges; damaged sides are rebuilt as paper."),
                                 ("lettering", "Make lettering readable", "Sharpens blurred letters, thins bled ones, darkens faint ones."),
                                 ("restore_colour", "Strengthen printed colour that cleaning faded", "Flesh tones, sky and the like."),
                                 ("blend_colour", "Blend colour inside outlined areas", "Evens out ageing stains and off-colour patches (a face paler on one side); soft shading is kept as printed. Also brings a face that came out redder than the other faces on the page back toward the page's typical flesh tone (only its chroma, by a limited amount; a face lit differently is left alone). Pages where the art changes a lot are flagged."),
                                 ("remove_smudges", "Paint out grey smudges and dirt specks beside the art and in white balloons", "Dotted streaks, smears and tiny specks of dirt in the margins; page numbers, small print, lettering and colour are never touched."),
                                 ("centre_art", "Centre the art on older pages", "Equal empty paper left / right and top / bottom, by trimming the wider margin; nothing is added, the page is never larger."),
                                 ("crease_fix", "Blend away a fold across a page corner (strict; off by default)", "Only a straight 20-70 degree line between two page edges, through blank paper; never across a panel frame, lettering or art."),
                                 ("stain_spot", "Blend away a small isolated blotch on skin (off by default)", "Only a compact grey-brown spot ringed by flesh; anything doubtful is left for the Repair brush."),
                                 ("cool_fringe", "Ease the blue cast on line fringes and halftone greys (off by default)", "Blue, green, purple and plum inks and flesh tones are kept; covers are not touched.")):
            ttk.Checkbutton(f, text=label, variable=self.vars[key]).grid(row=r, column=0, columnspan=3, sticky="w", **pad)
            r += 1
            if note:
                ttk.Label(f, text=note, foreground=MUTED, font=("Segoe UI", 9), justify="left", wraplength=430).grid(
                    row=r, column=0, columnspan=3, sticky="w", padx=(34, 10), pady=(0, 3))
                r += 1
        for key, label, lo, hi in (("denoise", "Noise reduction", 0.2, 2.5), ("deblur", "Sharpen / deblur", 0.2, 2.5)):
            ttk.Checkbutton(f, text=label, variable=self.vars[key + "_on"]).grid(row=r, column=0, sticky="w", **pad)
            ttk.Scale(f, from_=lo, to=hi, variable=self.vars[key], length=180).grid(row=r, column=1, **pad)
            self._val_label(f, self.vars[key]).grid(row=r, column=2)
            r += 1
        for key, label, lo, hi in (("thin_text", "Thin blobby lettering (0 = off)", 0.0, 0.8),
                                   ("light_strength", "Lighting strength", 0.2, 1.5),
                                   ("color_strength", "Paper tint removal", 0.0, 1.0),
                                   ("saturation", "Colour saturation", 0.5, 1.5),
                                   ("max_angle", "Max rotation (deg)", 0.5, 6.0)):
            ttk.Label(f, text=label).grid(row=r, column=0, sticky="w", **pad)
            ttk.Scale(f, from_=lo, to=hi, variable=self.vars[key], length=180).grid(row=r, column=1, **pad)
            self._val_label(f, self.vars[key]).grid(row=r, column=2)
            r += 1
        ttk.Label(f, text="After straightening").grid(row=r, column=0, sticky="w", **pad)
        ttk.Combobox(f, textvariable=self.vars["edges"], values=list(EDGE_LABELS.values()), state="readonly",
                     width=30).grid(row=r, column=1, columnspan=2, sticky="w", **pad)
        r += 1
        ttk.Separator(f, orient="horizontal").grid(row=r, column=0, columnspan=3, sticky="ew", pady=6)
        r += 1
        ttk.Checkbutton(f, text="Write a record file beside each saved page", variable=self.record_var).grid(
            row=r, column=0, columnspan=3, sticky="w", **pad)
        r += 1
        ttk.Label(f, foreground=MUTED, justify="left", wraplength=430,
                  text="A small <page>.cleaning.json next to each saved page: the program version, the settings, what was done to the page, why it was flagged and any hand "
                       "edits. Only file names are written, never folders. A record that cannot be written shows as a warning; the page is saved anyway.").grid(
            row=r, column=0, columnspan=3, sticky="w", padx=(34, 10), pady=(0, 3))
        r += 1
        ttk.Checkbutton(f, text="Auto-save a test sample for flagged pages", variable=self.auto_sample_var).grid(
            row=r, column=0, columnspan=3, sticky="w", **pad)
        r += 1
        ttk.Label(f, foreground=MUTED, justify="left", wraplength=430,
                  text="Every page the cleaner flags for review is also bundled as a test sample (a .zip with the original, the cleaned page, the report, "
                       "the settings and why it was flagged) in a _test_samples folder next to your cleaned pages. The same page is never saved twice, "
                       "and a full disk or a folder you cannot write to only shows a warning: cleaning goes on.").grid(
            row=r, column=0, columnspan=3, sticky="w", padx=(34, 10), pady=(0, 3))
        r += 1
        ttk.Label(f, text="Standard 300 DPI canvas").grid(row=r, column=0, sticky="w", **pad)
        ttk.Combobox(f, textvariable=self.canvas_var, values=list(CANVAS_LABELS.values()), state="readonly", width=34).grid(
            row=r, column=1, columnspan=2, sticky="w", **pad)
        r += 1
        ttk.Label(f, foreground=MUTED, justify="left", wraplength=430,
                  text="Off keeps each page at its own size. Otherwise every page is saved on the canvas of a comic age (Golden 2325x3150, Silver 2063x3150, Bronze 1988x3075, "
                       "Modern 1988x3056 pixels at 300 x 300 DPI): the art is centred in proportion inside safe margins on a paper-matched ground (cream #F2EBD9 or white #FAFAFA). "
                       "Auto tells the age from the pages' proportions and paper (one age for the whole folder when its pages agree); pick an age to override it. "
                       "Applied as each page is saved: Undo, Reset page and Trim / rotate work on the cleaned art, and pages already saved get it when you click Finalize images again. "
                       "Wide spreads are left as they are.").grid(
            row=r, column=0, columnspan=3, sticky="w", padx=(34, 10), pady=(0, 3))
        r += 1
        ttk.Separator(f, orient="horizontal").grid(row=r, column=0, columnspan=3, sticky="ew", pady=6)
        r += 1
        ttk.Label(f, text="Save cleaned pages in:", font=("Segoe UI", 9, "bold")).grid(
            row=r, column=0, columnspan=3, sticky="w", **pad)
        r += 1
        self.root_var = tk.StringVar(value=output_root or "")
        ttk.Entry(f, textvariable=self.root_var, width=46).grid(row=r, column=0, columnspan=2, sticky="we", padx=10)
        ttk.Button(f, text="Browse...", command=self._browse).grid(row=r, column=2, padx=(0, 10))
        r += 1
        ttk.Label(f, foreground=MUTED, justify="left", wraplength=430,
                  text="A sub-folder named after each original folder is created here.\n"
                       "Leave empty to use a 'Cleaned' folder next to the originals.").grid(
            row=r, column=0, columnspan=3, sticky="w", padx=10, pady=(0, 6))
        ttk.Button(foot, text="Close", command=self.destroy).pack(side="right")
        ttk.Button(foot, text="Apply to this and later pages", command=self._apply).pack(side="right", padx=(0, 8))
        self.bind("<Escape>", lambda e: self.destroy())
        self._fit(body, f, foot)
        self.grab_set()

    def _fit(self, body, content, foot):
        """Size the window to its list, but never taller than the screen: a tall list scrolls and the buttons stay in view.
        v0.37.43: the grey notes wrap to the width of the tick boxes and sliders, so a long note makes the list longer, never wider."""
        try:
            self.update_idletasks()
            room_w = int(self.winfo_screenwidth() * 0.9)
            notes = [w for w in content.winfo_children() if w.winfo_class() == "TLabel" and int(str(w.cget("wraplength") or 0)) > 0]
            rows = [int(w.winfo_reqwidth()) + 20 for w in content.winfo_children() if w not in notes]
            wide = max(430, min(max(rows + [430]), room_w - 80))
            for w in notes:
                left = int(str(w.grid_info().get("padx", "10")).strip("()").replace(",", " ").split()[0])
                w.configure(wraplength=wide - left - 10)
            self.update_idletasks()
            want_w, want_h = int(content.winfo_reqwidth()) + 4, int(content.winfo_reqheight())
            room = int(self.winfo_screenheight() * 0.88) - int(foot.winfo_reqheight()) - 40
            body.canvas.configure(width=min(want_w, room_w), height=max(200, min(want_h, room)))
        except Exception:
            pass

    def _browse(self):
        d = filedialog.askdirectory(parent=self, title="Choose where cleaned pages are saved",
                                    initialdir=self.root_var.get() or None)
        if d:
            self.root_var.set(d)

    @staticmethod
    def _val_label(parent, var):
        sv = tk.StringVar(value="%.2f" % var.get())
        var.trace_add("write", lambda *a: sv.set("%.2f" % var.get()))
        return ttk.Label(parent, textvariable=sv, width=5)

    def _apply(self):
        v = self.vars
        opts = replace(
            self.base_opts,
            deskew=v["deskew"].get(), color=v["color"].get(), levels=v["levels"].get(),
            consistency=v["consistency"].get(), ink_fix=v["ink_fix"].get(), edge_ink_fix=v["edge_ink_fix"].get(), edge_paper=v["edge_paper"].get(), fix_frame=v["fix_frame"].get(),
            lettering=1.0 if v["lettering"].get() else 0.0,
            restore_colour=1.0 if v["restore_colour"].get() else 0.0,
            blend_colour=1.0 if v["blend_colour"].get() else 0.0,
            remove_smudges=v["remove_smudges"].get(), centre_art=v["centre_art"].get(),
            crease_fix=1.0 if v["crease_fix"].get() else 0.0, stain_spot=1.0 if v["stain_spot"].get() else 0.0, cool_fringe=1.0 if v["cool_fringe"].get() else 0.0,
            rotate_edges=EDGE_VALUES.get(v["edges"].get(), "pad"),
            thin_text=round(v["thin_text"].get(), 2),
            denoise=round(v["denoise"].get(), 2) if v["denoise_on"].get() else 0.0,
            deblur=round(v["deblur"].get(), 2) if v["deblur_on"].get() else 0.0,
            color_strength=round(v["color_strength"].get(), 2),
            saturation=round(v["saturation"].get(), 2),
            max_angle=round(v["max_angle"].get(), 2),
            light_strength=round(v["light_strength"].get(), 2),
        )
        self.apply_cb(opts, self.root_var.get().strip())
        if self.sample_cb is not None:
            self.sample_cb(self.auto_sample_var.get())
        if self.canvas_cb is not None:
            self.canvas_cb(CANVAS_VALUES.get(self.canvas_var.get(), "off"))
        if self.record_cb is not None:
            self.record_cb(self.record_var.get())


class ScrollFrame(ttk.Frame):
    """A frame whose content scrolls (vertical scroll bar + mouse wheel while the pointer is over it)."""

    def __init__(self, master):
        super().__init__(master)
        self.canvas = tk.Canvas(self, bg=BG, highlightthickness=0, borderwidth=0, width=1, height=1)
        self.bar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.bar.set)
        self.bar.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.inner = tk.Frame(self.canvas, bg=BG)
        self._win = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.inner.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfigure(self._win, width=e.width))
        # scrolls while the pointer is anywhere over this frame (rows included); removed again when the frame is destroyed
        bind_wheel(self, lambda n: self.canvas.yview_scroll(n, "units"), step=2)


class _StatusHint:
    """Stand-in for a label: hover explanations are shown in the window's status line instead of taking panel room."""

    def __init__(self, widget):
        self.widget = widget

    def configure(self, text=""):
        try:
            self.widget.winfo_toplevel().status.configure(text=text or "")
        except Exception:
            pass


# v0.37.53 ('the What was done area should be summarized by type of change enacted'): the types, in the order they are shown, and the steps of each (the
# automatic steps by key, the change rows by the id of their tool)
CHANGE_TYPES = (
    ("Page shape & edges", ("shape_1", "deskew", "fix_frame", "crop_cover", "centre_art")),
    ("Paper & stains", ("page_1", "page_2", "color", "edge_paper", "ink_fix", "consistency", "paper_tone", "stain_spot", "crease_fix", "cool_fringe")),
    ("Colour", ("colour_1", "colour_2", "colour_4", "colour_5", "restore_colour", "palette", "enrich", "blend_colour")),
    ("Black ink & light", ("colour_3", "black_anchor", "deep_black", "levels")),
    ("Lettering & balloons", ("lettering_1", "lettering_2", "lettering", "remove_smudges", "thin_text")),
    ("Noise & sharpness", ("denoise", "deblur")),
)
OTHER_CHANGES = "Other changes"
OWN_FIXES = "Your fixes"          # v0.37.61: every hand fix of the page in one place, on top, in the order made


def changes_by_type(entries):
    """(used, unused, notes) from AssistantPanel.merged_entries. used: [(type, its lines)] - the steps that were done, or that you switched off, each with
    your hand fixes first (OWN_FIXES); unused: the steps this page did not need and the optional ones; notes: the cleaner's remarks."""
    where = {k: t for t, keys in CHANGE_TYPES for k in keys}
    groups, unused, notes = {}, [], []
    for e in entries:
        if e["kind"] == "note":
            notes.append(e)
            continue
        if e["kind"] == "edit":
            groups.setdefault(OWN_FIXES, []).append(e)            # (v0.37.61: together; they were under their step, and those without one were not listed)
            continue
        act = e["act"] or ("", "")
        key = act[1][5:] if e["kind"] == "row" and str(act[1]).startswith("step_") else act[1]
        idle = not e["on"] and not e["partial"] and not e["flag"] and ((act[0] == "force" and act[2]) or e["detail"].startswith("optional"))
        if idle:
            unused.append(e)
            continue
        groups.setdefault(where.get(key, OTHER_CHANGES), []).append(e)
    if OWN_FIXES in groups:
        groups[OWN_FIXES].sort(key=lambda e: e.get("remove") if e.get("remove") is not None else -1)
    return [(t, groups[t]) for t in [OWN_FIXES] + [t for t, _k in CHANGE_TYPES] + [OTHER_CHANGES] if t in groups], unused, notes


def change_count(lines):
    """'3 changes', '1 change + 2 hand fixes', 'switched off': what a type's heading says."""
    n = sum(1 for e in lines if e["kind"] != "edit" and (e["on"] or e["partial"]))
    h = sum(1 for e in lines if e["kind"] == "edit" and e["on"])
    bits = ["%d change%s" % (n, "" if n == 1 else "s")] if n else []
    bits += ["%d hand fix%s" % (h, "" if h == 1 else "es")] if h else []
    return " + ".join(bits) or "switched off"


def changes_summary(used):
    """The page in a line or two: '6 changes' and one line for each type with what was done."""
    out = []
    for t, lines in used:
        done = [e for e in lines if e["kind"] != "edit" and (e["on"] or e["partial"])]
        h = sum(1 for e in lines if e["kind"] == "edit" and e["on"])
        what = [e["name"].split(" (")[0] for e in done] + (["%d hand fix%s" % (h, "" if h == 1 else "es")] if h else [])
        if what:
            out.append("%s:  %s" % (t, ", ".join(what)))
    return "\n".join(out)


class AssistantPanel(ttk.Frame):
    """Fixed panel between the ORIGINAL and CLEANED views. TOP: what is being changed and the status, live (v0.36.46: the Gentle - Strong
    slide that used to head this panel is gone). The step list lives in its own pop-up window (button 'Changes (active/total)...'): one row
    per change, a tick box (on / off - nothing is deleted), the name and a value badge with - / + (10 % steps, or 10 px for Crop / Trim).
    Clicking a row selects it; the buttons under the list tune the selected row. Below the rows, a collapsed group 'Other automatic steps'
    keeps every one of the 20 automatic on / off steps (and the 4 optional extras); noise, sharpen and lighting also have a value."""
    WIDTH = 480                                                      # the middle column (v0.36.62: it holds the change rows, which were in the pop-up; 400 -> 480 in v0.36.64: on a real screen the rows were cut off)
    POP_WIDTH = 440                                                  # the pop-up (the report)
    REPORT_W = 400                                                   # v0.36.73: the report beside the steps (slider view, wide window)

    def __init__(self, master, on_toggle, on_reset, on_select, on_tune, on_default, on_switch, on_box):
        super().__init__(master, width=self.WIDTH)
        self.pack_propagate(False)                                   # fixed width
        self.on_toggle, self.on_reset, self.on_select = on_toggle, on_reset, on_select
        self.on_tune, self.on_default, self.on_switch, self.on_box = on_tune, on_default, on_switch, on_box
        self.on_remove_edit = None                                   # set by the app: remove hand edit number i
        wrap = self.WIDTH - 30
        self._keep = []

        # ---- v0.36.62: the change rows (tick box, name, value badge, - / +) fill the middle column; the report (what is being changed live, then the finished list, status, progress)
        #      is in the pop-up window behind the button.
        top = ttk.Frame(self)
        self.btn_changes = ttk.Button(top, text="Report...", command=self.toggle_window)   # opens the pop-up report
        self.btn_changes.pack(side="bottom", fill="x", padx=10, pady=(4, 8))
        top.pack(fill="both", expand=True)
        self._top, self.wide = top, False
        side = ttk.Frame(self)                                       # v0.36.73: the same report, in the panel (shown by set_wide)
        self._side = side
        self.head2 = ttk.Label(side, text="", font=FONT_B, padding=(4, 8, 6, 0), wraplength=self.REPORT_W - 20)
        self.head2.pack(fill="x")
        self.status2 = ttk.Label(side, text="", foreground=MUTED, padding=(4, 2, 6, 4), wraplength=self.REPORT_W - 20)
        self.status2.pack(fill="x")
        tf2 = ttk.Frame(side)
        tf2.pack(fill="both", expand=True)
        sb2 = ttk.Scrollbar(tf2, orient="vertical")
        sb2.pack(side="right", fill="y")
        self.txt2 = tk.Text(tf2, wrap="word", relief="flat", padx=6, pady=2, font=FONT, cursor="arrow", height=5,
                            bg=BG, fg=FG, insertbackground=FG, highlightthickness=0, width=1, yscrollcommand=sb2.set)
        self.txt2.pack(side="left", fill="both", expand=True)
        sb2.configure(command=self.txt2.yview)
        self.win = tk.Toplevel(self.winfo_toplevel())
        self.win.title("Report for this page")
        self.win.geometry("%dx%d" % (self.POP_WIDTH, 560))
        self.win.minsize(320, 240)
        self.win.configure(bg=BG)
        self.win.withdraw()
        self.win.protocol("WM_DELETE_WINDOW", self.win.withdraw)
        self.win.bind("<Escape>", lambda e: self.win.withdraw())
        self.head = ttk.Label(self.win, text="", font=FONT_B, padding=(10, 8, 10, 0), wraplength=self.POP_WIDTH - 30)
        self.head.pack(fill="x")
        row = ttk.Frame(self.win, padding=(10, 2, 10, 4))
        row.pack(fill="x")
        self.bar = ttk.Progressbar(row, mode="indeterminate", length=70)       # shown only while a page is being cleaned
        self._bar_row = row
        self.status = ttk.Label(row, text="", foreground=MUTED, wraplength=self.POP_WIDTH - 120)
        self.status.pack(side="left", padx=8)
        tf = ttk.Frame(self.win)
        tf.pack(fill="both", expand=True)
        sb = ttk.Scrollbar(tf, orient="vertical")
        sb.pack(side="right", fill="y")
        self.txt = tk.Text(tf, wrap="word", relief="flat", padx=10, pady=2, font=FONT, cursor="arrow", height=5,
                           bg=BG, fg=FG, insertbackground=FG, highlightthickness=0, width=1, yscrollcommand=sb.set)
        self.txt.pack(side="left", fill="both", expand=True)
        sb.configure(command=self.txt.yview)
        for tag, col in TAGS.items():
            self.txt.tag_configure(tag, foreground=col)
        self.txt.tag_configure("name", font=FONT_B, foreground=FG)
        self.txt.configure(state="disabled")
        for tag, col in TAGS.items():
            self.txt2.tag_configure(tag, foreground=col)
        self.txt2.tag_configure("name", font=FONT_B, foreground=FG)
        self.txt2.configure(state="disabled")

        # ---- the change rows, in the middle column
        self.win_title = ttk.Label(top, text="Changes made to this page", font=FONT_B, padding=(10, 8, 10, 0), wraplength=self.WIDTH - 20)
        self.win_title.pack(fill="x")
        self.hint = _StatusHint(self)                                # hover explanations go to the main window's status line
        self.foot = ttk.Frame(top, padding=(10, 4, 10, 8))
        self.foot.pack(fill="x", side="bottom")
        self.lbl_tune = ttk.Label(self.foot, text="Click a step, then use - / + (or the mouse wheel over its value).", foreground=MUTED,
                                  wraplength=self.WIDTH - 40, justify="left")      # v0.36.64: its own line (the buttons covered its end on a real screen)
        self.lbl_tune.pack(fill="x", pady=(0, 2))
        tune = ttk.Frame(self.foot)
        tune.pack(fill="x", pady=(0, 6))
        self.btn_dflt = ttk.Button(tune, text="Default", width=8, command=self._default)
        self.btn_plus = ttk.Button(tune, text="+", width=3, command=lambda: self._tune(1))
        self.btn_minus = ttk.Button(tune, text="−", width=3, command=lambda: self._tune(-1))
        self.btn_dflt.pack(side="right")
        self.btn_plus.pack(side="right", padx=2)
        self.btn_minus.pack(side="right")
        self.btn_reset = ttk.Button(self.foot, text="Reset to recommended", command=self.on_reset)
        self.btn_reset.pack(fill="x")
        self.on_apply = None                                         # set by the app: clean the page again now with the changes made so far
        self.btn_apply = ttk.Button(self.foot, text="Clean now", command=lambda: self.on_apply() if self.on_apply else None)   # shown only while changes are waiting (v0.36.62)
        self.scroll = ScrollFrame(top)                               # step rows: scroll bar when they do not all fit
        self.scroll.pack(fill="both", expand=True, padx=(10, 0))
        self.box = self.scroll.inner
        self.row_ids, self.enabled, self.group_open = [], True, False
        self.selected = None                                         # id of the selected row
        self.highlight = set()                                      # step keys to outline as 'check this'
        hover_text(self.btn_changes, lambda s: self.hint.configure(text=s), "Open the report of what was done to this page, step by step, with the cleaner's reasons and the flags (key L). The changes you can switch on or off are in the middle column.")
        for b_, t_ in ((self.btn_minus, "Less: 10 % weaker (Crop / Trim: 10 px less margin)"), (self.btn_plus, "More: 10 % stronger (greyed at the strongest setting)"),
                       (self.btn_dflt, "Back to the default value of the selected step")):
            hover_text(b_, lambda s, t=t_: self.hint.configure(text=t if s else ""), "on")

    # -- v0.36.96 ('make the what was done list a comprehensive list of everything done and not done. To the left of each is a checkbox ... The checkboxes
    #    can then also be used to perform and remove the setting'): one list of every step in three columns under the construction line. Ticked = done;
    #    a click on the box takes the step off (or puts it back) and the page is cleaned again; - / + on the line sets its strength. The old step rows and
    #    report are still built (hidden): the keys and the checks use them.
    on_summary = None                                                 # v0.37.53: set by the App (the page's changes in a few words, by type)
    on_force = None                                                   # v0.36.97: set by the App (force a step on / back to automatic)

    def use_merged(self):
        self.merged_on = True
        self._top.pack_forget()
        self._side.pack_forget()
        self.btn_changes.pack_forget()
        mf = ttk.Frame(self)
        self.m_frame = mf
        head = ttk.Frame(mf)
        head.pack(fill="x", pady=(2, 4))
        self.m_title = ttk.Label(head, text="WHAT WAS DONE ON THIS PAGE", foreground=MUTED, font=CARD_TITLE_FONT)
        self.m_title.pack(side="left")
        self.m_hint = ttk.Label(mf, text="ticked = done  \u00b7  click a box to take a step off or put it back (the page is cleaned again)  \u00b7  \u2212 / + sets the strength",
                                foreground=MUTED, font=("Segoe UI", 9), justify="left", wraplength=280)
        self.m_hint.pack(fill="x", pady=(0, 4))                             # (v0.37.6: a narrow column - the hint and the buttons on lines of their own)
        mf.bind("<Configure>", lambda e: (self.m_hint.configure(wraplength=max(160, e.width - 8)),
                                          self.m_status.configure(wraplength=max(100, e.width - self.m_reset.winfo_reqwidth() - 16))), add="+")
        head2 = ttk.Frame(mf)
        head2.pack(fill="x", pady=(0, 4))
        self.m_reset = ttk.Button(head2, text="Reset to recommended", command=self.on_reset, padding=(8, 1))
        self.m_reset.pack(side="right")
        self.m_apply = ttk.Button(head2, text="Reprocess", command=lambda: self.on_apply() if self.on_apply else None, padding=(8, 1), style="Main.TButton")
        self.m_status = ttk.Label(head2, text="", foreground=MUTED, justify="left")
        self.m_status.pack(side="left")
        self.m_scroll = ScrollFrame(mf)
        self.m_scroll.pack(fill="both", expand=True)
        self.m_live = ttk.Frame(mf)                                   # while a page is being cleaned: the live steps (the report text)
        self.m_items, self.m_open = [], set()
        mf.pack(fill="both", expand=True)
        self._side.pack(in_=self.m_live, fill="both", expand=True)   # (the live steps / message text, shown while cleaning)
        self._m_show("list")

    def _m_show(self, which):
        """'list' (the merged list) or 'text' (live steps while cleaning, or a message such as 'Waiting')."""
        if which == "list":
            self.m_live.pack_forget()
            if not self.m_scroll.winfo_manager():
                self.m_scroll.pack(fill="both", expand=True)
        else:
            self.m_scroll.pack_forget()
            if not self.m_live.winfo_manager():
                self.m_live.pack(fill="both", expand=True)
        self._m_which = which

    def merged_entries(self, rows, group, report_rows=()):
        """v0.36.96: the lines of the merged list, in order: the page's change rows (with their hand fixes under them), every other automatic step, the
        optional extras, then the cleaner's notes (no box). Each: dict(kind, on, name, detail, tune, act, flag, partial, edit)."""
        out = []
        for r in rows:
            tune = (r["id"], r["badge"], r["can_up"], r["can_down"]) if (r["pct"] is not None or (r["tool_id"] == "shape_1" and r["tunable"])) else None
            detail = r["detail"] or ("" if tune else badge_words(r["badge"]))
            out.append(dict(kind="row", on=bool(r["active"]), name=r["label"], detail=detail, tune=tune, act=("toggle", r["id"]),
                            flag=self._row_flag(r), partial=bool(r["partial"]), help=r["help"], sel=r["id"]))
            for b in r["boxes"]:
                out.append(self.fix_entry(b))
        for b in getattr(self, "loose", None) or ():                  # v0.37.61: the hand fixes that belong to no step (Remove tint, Spots, Eraser ...)
            out.append(self.fix_entry(b))
        for g in group or ():
            avail = g["available"]
            if g.get("owner") and avail:
                continue                                              # (the same step is a row above)
            t = g.get("tune")
            tune = (t["id"], "%d%%" % t["pct"], t["can_up"], t["can_down"]) if (t and avail) else None
            if g.get("optional"):
                out.append(dict(kind="switch", on=bool(g["on"]), name=g["label"], detail=g["detail"] or "optional - not recommended automatically",
                                tune=None, act=("switch", g["key"], not g["on"]), flag=False, partial=False, help=STEP_HELP.get(g["key"], "")))
            elif avail and g.get("forced"):
                out.append(dict(kind="switch", on=True, name=g["label"], detail=(g["detail"] or "done") + "  (forced on by you)", tune=tune,
                                act=("force", g["key"], False), flag=g["key"] in self.highlight, partial=False,
                                help="You forced this step on. Untick it to let the cleaner decide again."))
            elif avail:
                out.append(dict(kind="switch", on=bool(g["on"]), name=g["label"], detail=g["detail"] or ("done" if g["on"] else "taken off"), tune=tune,
                                act=("switch", g["key"], not g["on"]), flag=g["key"] in self.highlight, partial=False, help=STEP_HELP.get(g["key"], "")))
            elif g.get("forced"):                                     # v0.36.97: forced on, but it found nothing to change on this page
                out.append(dict(kind="switch", on=True, name=g["label"].split(" (")[0], detail="forced on by you - nothing found to change", tune=None,
                                act=("force", g["key"], False), flag=False, partial=False,
                                help="Forced on: the step ran but found nothing on this page to change. Untick it to let the cleaner decide again."))
            else:                                                     # v0.36.97 ('I want to be able to choose to override it'): tick to force it on
                out.append(dict(kind="switch", on=False, name=g["label"].split(" (")[0], detail="not needed on this page - tick to force it on", tune=None,
                                act=("force", g["key"], True), flag=False, partial=False,
                                help="The cleaner judged this page does not need this step. Tick it to run it anyway (the page is cleaned again)."))
        for on, name, detail in report_rows or ():
            if on == "warn" or name in ("Note", "Safety check"):
                out.append(dict(kind="note", on=on, name=name, detail=detail, tune=None, act=None, flag=on == "warn", partial=False, help=""))
        return out

    @staticmethod
    def fix_entry(b, tick=True):
        """The line of one hand fix. v0.37.61: click its name to work on it - it is outlined on the page, and - / + change its strength."""
        pct, picked = b.get("strength"), bool(b.get("picked"))
        lo_hi = b.get("range") or (0, 0)
        return dict(kind="edit", on=bool(b["on"]), name=b.get("label", b.get("kind", "")), detail="", act=("box", b["edit_id"]) if tick else None,
                    tune=(("edit", b["edit_id"]), "%d%%" % pct, pct < lo_hi[1], pct > lo_hi[0]) if picked and pct is not None and b["on"] else None,
                    flag=False, partial=False, remove=b.get("index"), pick=b["edit_id"], picked=picked,
                    help="Your hand fix. Click its name to see where it is%s. %s\u2716 takes it off." % (
                        " and change its strength with - / +" if pct is not None else "", "Untick to leave it out; " if tick else ""))

    def show_fixes(self, boxes):
        """v0.37.61: a page with hand fixes but no list of steps (a converted page): the fixes alone, to click, change or take off."""
        if not getattr(self, "merged_on", False) or not boxes:
            return
        self.enabled = True
        self._m_build([self.fix_entry(b, tick=False) for b in boxes])
        self._m_show("list")

    def _m_build(self, entries):
        box = self.m_scroll.inner
        for w in box.winfo_children():
            w.destroy()
        self.m_items = entries
        used, unused, notes = changes_by_type(entries)                     # v0.37.53: by type of change
        if self.on_summary is not None:
            self.on_summary(changes_summary(used))
        if not entries:
            return
        col = ttk.Frame(box)
        col.grid(row=0, column=0, sticky="new")
        box.columnconfigure(0, weight=1)

        def note(e):
            ttk.Label(col, text=("\u26a0 " if e["on"] == "warn" else "\u2022 ") + e["name"] + "  " + e["detail"], foreground="#ffb340" if e["on"] == "warn" else MUTED,
                      wraplength=max(200, box.winfo_width() - 12), justify="left").pack(anchor="w")   # (v0.37.6: the narrow column)
        for e in notes:
            if e["on"] == "warn":                                         # (a warning is never folded away)
                note(e)
        for t, lines in used:
            head = tk.Frame(col, bg="#1c1c1f")
            head.pack(fill="x", pady=(8, 2))
            tk.Label(head, text=t, bg="#1c1c1f", fg=FG, font=("Segoe UI", 10, "bold"), anchor="w").pack(side="left", padx=(6, 0), pady=2)
            tk.Label(head, text=change_count(lines), bg="#1c1c1f", fg="#6fd39a", font=("Segoe UI", 9), anchor="e").pack(side="right", padx=(0, 8))
            for e in lines:
                self._m_line(col, e)
        self._m_fold(col, "unused", "Not needed on this page (%d)" % len(unused), unused, lambda e: self._m_line(col, e), "  -  open to force one")
        rest = [e for e in notes if e["on"] != "warn"]
        self._m_fold(col, "notes", "The cleaner's notes (%d)" % len(rest), rest, note)

    def _m_fold(self, col, key, title, lines, draw, more=""):
        """v0.37.53: a heading that opens and closes the lines under it (closed at first; it stays as you left it from page to page)."""
        if not lines:
            return
        is_open = key in self.m_open
        lb = tk.Label(col, text=("\u25be  " if is_open else "\u25b8  ") + title + ("" if is_open else more), bg=BG, fg=MUTED, font=("Segoe UI", 9, "bold"), anchor="w", cursor="hand2")
        lb.pack(fill="x", pady=(10, 2))
        lb.bind("<Button-1>", lambda ev: self.m_fold(key))
        if is_open:
            for e in lines:
                draw(e)

    def m_fold(self, key, show=None):
        """Open / close 'unused' or 'notes' (`show`: which; None: the other way round)."""
        show = (key not in self.m_open) if show is None else show
        (self.m_open.add if show else self.m_open.discard)(key)
        self._m_build(self.m_items)

    def _m_line(self, parent, e):
        on, en = bool(e["on"]), self.enabled
        bg = "#1a2233" if e.get("changed") else BG
        fr = tk.Frame(parent, bg=bg, highlightthickness=2 if e["flag"] or e.get("picked") else 0, highlightbackground="#ffc800" if e.get("picked") else CHANGED_DOT)
        fr.pack(fill="x", pady=1, padx=(22 if e["kind"] == "edit" else 0, 0))
        if e["kind"] == "edit":
            e["w_line"] = fr
        clickable = en and e["act"] is not None
        mark = "\u25a3" if e["partial"] else ("\u2611" if on else "\u2610")
        tick = tk.Label(fr, text=mark, bg=bg, fg="#3fa66b" if on else MUTED, font=("Segoe UI", 13), width=2, cursor="hand2" if clickable else "arrow")
        tick.pack(side="left")
        e["w_tick"] = tick                                            # (the window check clicks it)
        kids = [fr, tick]
        if e["kind"] == "edit" and e.get("remove") is not None:
            x = tk.Label(fr, text="\u2716", bg=bg, fg="#ff6b6b", font=("Segoe UI", 9, "bold"), cursor="hand2" if en else "arrow")
            x.pack(side="right", padx=4)
            if en:
                x.bind("<Button-1>", lambda ev, i=e["remove"]: self.on_remove_edit and self.on_remove_edit(i))
        if e["tune"] is not None and on:
            ident, badge, up, down = e["tune"]
            kids += self._tuner(fr, bg, ident, badge, up, down, FG, size=9)
            kids[-2].bind("<Button-3>", lambda ev, i=ident: (self.on_default(i) if self.enabled else None))     # right-click the value: back to its default
        txt = tk.Frame(fr, bg=bg)                                     # the name, and under it what the step did (or why not)
        txt.pack(side="left", fill="x", expand=True, pady=1)
        name = tk.Label(txt, text=e["name"], bg=bg, fg=FG if on else MUTED, font=("Segoe UI", 9, "bold"), anchor="w", justify="left")
        name.pack(fill="x")
        det = tk.Label(txt, text=e["detail"], bg=bg, fg="#6fd39a" if on else "#7c7c85", font=("Segoe UI", 9), anchor="w", justify="left")
        if e["detail"]:
            det.pack(fill="x")
        kids += [txt, name, det]
        txt.bind("<Configure>", lambda ev, a_=name, b_=det: (a_.configure(wraplength=max(80, ev.width - 4)), b_.configure(wraplength=max(80, ev.width - 4))))
        tick.pack_configure(anchor="n")
        for w in kids:
            w.bind("<Enter>", lambda ev, h=e.get("help", ""): self.hint.configure(text=h), add="+")
            w.bind("<Leave>", lambda ev: self.hint.configure(text=""), add="+")
        if clickable:
            a = e["act"]
            if a[0] == "toggle":
                do = lambda ev, i=a[1]: self.on_toggle(i)
            elif a[0] == "box":
                do = lambda ev, i=a[1]: self.on_box("toggle", i)
            elif a[0] == "force":
                do = lambda ev, k=a[1], v=a[2]: self.on_force(k, v) if self.on_force else None
            else:
                do = lambda ev, k=a[1], v=a[2]: self.on_switch(k, v)
            tick.bind("<Button-1>", do)
        if en and e.get("pick") is not None:                          # v0.37.61
            for w in (fr, txt, name, det):
                w.configure(cursor="hand2")
                w.bind("<Button-1>", lambda ev, i=e["pick"]: self.on_box("pick", i))
        if clickable:
            if e.get("sel"):
                for w in (name, det):
                    w.bind("<Button-1>", lambda ev, i=e["sel"]: self.on_select(i))

    def set_pending(self, n):
        """v0.36.62: n changes are made and waiting to be cleaned (0: none). Shows / hides the 'Clean now' button."""
        try:
            if getattr(self, "merged_on", False):
                if n:
                    self.m_apply.configure(text="Reprocess  (%d change%s)" % (n, "" if n == 1 else "s"))   # (v0.37.17: was 'Clean now')
                    if not self.m_apply.winfo_manager():
                        self.m_apply.pack(side="right", padx=(0, 8), before=self.m_status)
                elif self.m_apply.winfo_manager():
                    self.m_apply.pack_forget()
        except Exception:
            pass
        try:
            if n:
                self.btn_apply.configure(text="Reprocess  (%d change%s)" % (n, "" if n == 1 else "s"))
                if not self.btn_apply.winfo_manager():
                    self.btn_apply.pack(fill="x", pady=(4, 0))          # its own full-width line: the text was cut off beside Reset (v0.36.64)
            elif self.btn_apply.winfo_manager():
                self.btn_apply.pack_forget()
        except Exception:
            pass

    def set_wide(self, on, extra=0):
        """v0.36.73: the report beside the steps (True), or behind the 'Report...' button as before. v0.36.75: `extra` px more room for the panel
        (the slider view gives it a quarter of the picture's width): the report gets it when it is beside the steps, else the steps do."""
        if getattr(self, "merged_on", False):
            return                                                   # (v0.36.96: the merged list fills the band)
        on, extra = bool(on), max(0, int(extra))
        if on == self.wide and extra == getattr(self, "extra", 0):
            return
        self.extra = extra
        self.head2.configure(wraplength=self.REPORT_W + extra - 20)
        self.status2.configure(wraplength=self.REPORT_W + extra - 20)
        if on == self.wide:
            self.configure(width=self.WIDTH + (self.REPORT_W if on else 0) + extra)
            return
        self.wide = on
        self._top.pack_forget()
        self._side.pack_forget()
        if on:
            self.configure(width=self.WIDTH + self.REPORT_W + extra)
            self._top.configure(width=self.WIDTH)
            self._top.pack_propagate(False)
            self._top.pack(side="left", fill="y")
            self._side.pack(side="left", fill="both", expand=True)
            self.btn_changes.pack_forget()
            self.win.withdraw()
        else:
            self.configure(width=self.WIDTH + extra)
            self._top.pack_propagate(True)
            self._top.pack(fill="both", expand=True)
            self.btn_changes.pack(side="bottom", fill="x", padx=10, pady=(4, 8), before=self.win_title)

    # -- pop-up window
    def toggle_window(self):
        if self.win.state() == "withdrawn":
            self.open_window()
        else:
            self.win.withdraw()

    def open_window(self):
        self.win.deiconify()
        self.win.lift()

    def window_open(self):
        try:
            return self.win.state() != "withdrawn"
        except Exception:
            return False

    # -- top
    def _set_text(self, pieces):
        for t in (self.txt, self.txt2):
            t.configure(state="normal")
            t.delete("1.0", "end")
            for text, tag in pieces:
                t.insert("end", text, tag)
            t.configure(state="disabled")

    def show_live(self, title, status, stages):
        """Steps of the page being cleaned right now, each marked as it starts and finishes."""
        self._live = True
        if getattr(self, "merged_on", False):
            self._m_show("text")
            self.m_status.configure(text=status)
        self.head.configure(text=title)
        self.status.configure(text=status)
        self.head2.configure(text=title)
        self.status2.configure(text=status)
        if not self.bar.winfo_manager():
            self.bar.pack(side="left", before=self.status)
        self.bar.start(15)
        order, last = [], {}
        for step, detail in stages:
            if step not in last:
                order.append(step)
            last[step] = detail
        pieces = []
        for step in order:
            detail = last[step]
            running = detail == "..."
            pieces += [("… " if running else "✔ ", "run" if running else "on"), (step, "name"),
                       ("  working...\n" if running else "  %s\n" % detail, "run" if running else "on")]
        self._set_text(pieces or [("Starting...\n", "run")])

    def show_report(self, title, rows, message=None, status="", edits=None):
        self._live = False
        self._report_rows = list(rows or [])
        if getattr(self, "merged_on", False):
            self.m_status.configure(text=status)
            self._m_show("text" if message and not rows else "list")
        self.bar.stop()
        self.bar.pack_forget()
        self.head.configure(text=title)
        self.win_title.configure(text=title)
        self.status.configure(text=status)
        self.head2.configure(text="What was done")
        self.status2.configure(text=status)
        pieces = [(message + "\n", "off")] if message else []
        for on, name, detail in rows:
            tag = "warn" if on == "warn" else ("on" if on else "off")
            pieces += [("⚠ " if on == "warn" else ("✔ " if on else "– "), tag), (name, "name"),
                       ("  " + detail + "\n", tag)]
        if edits:
            pieces += [("\nYour hand edits (click ✖ to take one off):\n", "name")]
            for i, label in enumerate(edits):
                pieces += [("  ✖ ", "x%d" % i), (label + "\n", "on")]
        self._set_text(pieces)
        for i in range(len(edits or [])):
            tag = "x%d" % i
            for t in (self.txt, self.txt2):
                try:
                    t.tag_configure(tag, foreground="#ff6b6b", font=("Segoe UI", 10, "bold"))
                    t.tag_bind(tag, "<Button-1>", lambda e, i=i: self.on_remove_edit and self.on_remove_edit(i))
                    t.tag_bind(tag, "<Enter>", lambda e, t=t: t.configure(cursor="hand2"))
                    t.tag_bind(tag, "<Leave>", lambda e, t=t: t.configure(cursor=""))
                except Exception:
                    pass

    # -- the step list
    def _row_flag(self, r):
        return any(k in self.highlight for k in rs.SLOT[r["tool_id"]].switches)

    def set_enabled(self, on):
        """The - / + / Default buttons follow whether the list can be changed right now (not while a page is being cleaned)."""
        if not on:
            for b in (self.btn_minus, self.btn_plus, self.btn_dflt):
                b.configure(state="disabled")
            self.btn_reset.configure(state="disabled")

    def show_steps(self, rows, group, counts, enabled=True, note="", target=None):
        """rows / group / counts come from the session (RestorationSession.view / group_view / counts); `target` = target_info() of the selected row."""
        for w in self.box.winfo_children():
            w.destroy()
        self.enabled = enabled
        self.row_ids = [r["id"] for r in rows]
        sel = next((r for r in rows if r["selected"]), None)
        self.selected = (sel["id"] if sel else None) or (target or {}).get("id")
        if not rows and not group:
            ttk.Label(self.box, foreground=MUTED, text=note or "Nothing to adjust on this page.").pack(anchor="w", pady=4)
        elif not rows:
            ttk.Label(self.box, foreground=MUTED, text=note or "No changes listed yet. Pressing a tool in the toolbar adds its row.", wraplength=self.WIDTH - 60).pack(anchor="w", pady=4)
        for n, r in enumerate(rows, 1):
            self._step_row(r, n)
        if group:
            self._group(group)
        self.btn_reset.configure(state="normal" if enabled else "disabled")
        if getattr(self, "merged_on", False):
            self.m_reset.configure(state="normal" if enabled else "disabled")
            if not getattr(self, "_live", False) and (rows or group):
                self._m_build(self.merged_entries(rows, group, getattr(self, "_report_rows", ())))
                self._m_show("list")
            elif not (rows or group):
                self._m_build([])
                if not getattr(self, "_live", False):
                    self._m_show("text")
        flagged = sum(1 for r in rows if self._row_flag(r)) + sum(1 for g in group or () if g.get("key") in self.highlight and g.get("available"))
        self.btn_changes.configure(text="Report%s..." % ("  -  %d to check" % flagged if flagged else ""))
        self._tune_state(target)

    def _tune_state(self, target):
        on = self.enabled and bool(target)
        if target:
            self.lbl_tune.configure(text="%s: %s" % (target["label"], target["text"]))
        else:
            self.lbl_tune.configure(text="Click a step, then use - / + (or the mouse wheel over its value).")
        self.btn_minus.configure(state="normal" if on and target["can_down"] else "disabled")
        self.btn_plus.configure(state="normal" if on and target["can_up"] else "disabled")
        self.btn_dflt.configure(state="normal" if on and target["kind"] in ("engine", "pad") else "disabled")

    def _tune(self, d):
        if self.enabled and self.selected:
            self.on_tune(d, self.selected)

    def _default(self):
        if self.enabled and self.selected:
            self.on_default(self.selected)

    def _tuner(self, parent, bg, ident, text, can_up, can_down, fg, size=10):
        """[-] value [+] packed from the right: - / + are greyed at the ends (a capped row has a greyed + at its default). The wheel over the value tunes too."""
        plus = tk.Label(parent, text="+", bg=bg, fg=FG if (can_up and self.enabled) else OFF, font=("Segoe UI", size + 3, "bold"), width=2,
                        cursor="hand2" if (can_up and self.enabled) else "arrow")
        val = tk.Label(parent, text=text, bg=bg, fg=fg, font=("Segoe UI", size, "bold"), width=8, anchor="e")
        minus = tk.Label(parent, text="−", bg=bg, fg=FG if (can_down and self.enabled) else OFF, font=("Segoe UI", size + 3, "bold"), width=2,
                         cursor="hand2" if (can_down and self.enabled) else "arrow")
        plus.pack(side="right")
        val.pack(side="right")
        minus.pack(side="right")
        if self.enabled:
            if can_up:
                plus.bind("<Button-1>", lambda e: self.on_tune(1, ident))
            if can_down:
                minus.bind("<Button-1>", lambda e: self.on_tune(-1, ident))
            val.bind("<Button-1>", lambda e: self.on_select(ident))
            for seq, d in (("<MouseWheel>", None), ("<Button-4>", 1), ("<Button-5>", -1)):
                def wheel(e, d=d):
                    dd = d if d is not None else (1 if e.delta > 0 else -1)
                    self.on_tune(dd, ident)
                    return "break"
                val.bind(seq, wheel)
        return [plus, val, minus]

    def _step_row(self, r, num):
        """One row: [number] [tick] name + what it did ... [-] value [+]; boxes of the row are listed under it, each with its own tick."""
        on, flag, sel = r["active"], self._row_flag(r), r["selected"]
        bg = ROW_ON if on else ROW_OFF
        fr = tk.Frame(self.box, bg=bg, highlightthickness=3 if flag else (2 if sel else 1),
                      highlightbackground=CHANGED_DOT if flag else (ACCENT if sel else (LINE if on else OFF)),
                      cursor="hand2" if self.enabled else "arrow")
        fr.pack(fill="x", pady=(2, 0 if r["boxes"] else 2))
        kids, sel_w = [fr], [fr]
        n_l = tk.Label(fr, text=str(num) if num <= 9 else "", bg=bg, fg=MUTED, font=FONT, width=2)
        n_l.pack(side="left", padx=(4, 0), pady=4)
        mark = "▣" if r["partial"] else ("☑" if on else "☐")
        tick = tk.Label(fr, text=mark, bg=bg, fg=FG if on else MUTED, font=("Segoe UI", 15), width=2)
        tick.pack(side="left", padx=(0, 4), pady=2)
        kids += [n_l]
        sel_w.append(n_l)
        if flag:                                                    # packed BEFORE the text column: Tk gives space in packing order, so these stay whole
            rv = tk.Label(fr, text="REVIEW", bg=bg, fg=CHANGED_DOT, font=("Segoe UI", 9, "bold"))
            rv.pack(side="right", padx=6)
            kids.append(rv)
        if r["pct"] is not None or (r["tool_id"] == "shape_1" and r["tunable"]):
            kids += self._tuner(fr, bg, r["id"], r["badge"], r["can_up"], r["can_down"], FG if on else MUTED)
        else:
            val = tk.Label(fr, text=r["badge"], bg=bg, fg=FG if on else MUTED, font=("Segoe UI", 10, "bold"), width=8, anchor="e")
            val.pack(side="right", padx=(0, 8))
            kids.append(val)
            sel_w.append(val)
        txt = tk.Frame(fr, bg=bg)
        txt.pack(side="left", fill="x", expand=True, pady=3)
        wrap_ = self.WIDTH - 210 - (60 if flag else 0)
        t1 = tk.Label(txt, text=r["label"], bg=bg, fg=FG if on else MUTED, font=FONT_B, anchor="w", justify="left", wraplength=wrap_)
        t1.pack(fill="x")
        kids += [txt, t1]
        sel_w += [txt, t1]
        if r["detail"]:
            t2 = tk.Label(txt, text=r["detail"], bg=bg, fg=MUTED, font=("Segoe UI", 9), anchor="w", justify="left", wraplength=wrap_)
            t2.pack(fill="x")
            kids.append(t2)
            sel_w.append(t2)
        for w in kids + [tick]:
            w.bind("<Enter>", lambda e, h=r["help"]: self.hint.configure(text=h), add="+")
            w.bind("<Leave>", lambda e: self.hint.configure(text=""), add="+")
        if self.enabled:
            tick.bind("<Button-1>", lambda e, i=r["id"]: self.on_toggle(i))
            for w in sel_w:
                w.bind("<Button-1>", lambda e, i=r["id"]: self.on_select(i), add="+")
                w.bind("<Shift-Button-1>", lambda e, i=r["id"]: (self.on_tune(1, i), "break")[1])         # Shift+click = one step more, Ctrl+click = one step less
                w.bind("<Control-Button-1>", lambda e, i=r["id"]: (self.on_tune(-1, i), "break")[1])
        for b in r["boxes"]:
            self._box_row(r, b, bg)

    def _box_row(self, r, b, row_bg):
        bg = "#101a14" if b["on"] else "#141414"
        fr = tk.Frame(self.box, bg=bg, highlightthickness=2 if b["selected"] else 1,
                      highlightbackground=ACCENT if b["selected"] else LINE, cursor="hand2" if self.enabled else "arrow")
        fr.pack(fill="x", padx=(26, 0), pady=(0, 1))
        tick = tk.Label(fr, text="☑" if b["on"] else "☐", bg=bg, fg=FG if b["on"] else MUTED, font=("Segoe UI", 12), width=2)
        tick.pack(side="left", padx=(4, 2))
        x = tk.Label(fr, text="✖", bg=bg, fg="#ff6b6b", font=("Segoe UI", 10, "bold"), cursor="hand2" if self.enabled else "arrow")
        x.pack(side="right", padx=6)
        badge = ""
        if b.get("pct") is not None:
            badge = "%d%%" % b["pct"] if b["on"] else "off"
        elif b.get("pad") is not None and b.get("kind") == "trim":
            badge = "%+dpx" % int(b["pad"] or 0)
        val = tk.Label(fr, text=badge, bg=bg, fg=FG if b["on"] else MUTED, font=("Segoe UI", 9, "bold"), width=6, anchor="e")
        val.pack(side="right")
        lab = tk.Label(fr, text=b.get("label", b.get("kind", "")), bg=bg, fg=FG if b["on"] else MUTED, font=("Segoe UI", 9), anchor="w", justify="left",
                       wraplength=self.WIDTH - 220)
        lab.pack(side="left", fill="x", expand=True, pady=2)
        if self.enabled:
            tick.bind("<Button-1>", lambda e, i=b["edit_id"]: self.on_box("toggle", i))
            for w in (fr, lab, val):
                w.bind("<Button-1>", lambda e, i=b["edit_id"]: self.on_box("select", i))
            x.bind("<Button-1>", lambda e, i=b.get("index"): self.on_remove_edit and i is not None and self.on_remove_edit(i))

    def _group(self, group):
        """The collapsed 'Other automatic steps' group: all 20 automatic steps and the 4 optional extras, each still switchable."""
        n_on = sum(1 for g in group if g["on"] and g["available"])
        n_all = sum(1 for g in group if g["available"])
        head = ttk.Label(self.box, foreground=FG, cursor="hand2", wraplength=self.WIDTH - 60, font=FONT_B)
        head.pack(anchor="w", pady=(10, 2))

        def title():
            head.configure(text="%s Other automatic steps (%d of %d on)" % ("▼" if self.group_open else "▶", n_on, n_all))
        title()
        body = ttk.Frame(self.box)
        shown_opt = False
        for g in group:
            if g.get("optional") and not shown_opt:
                shown_opt = True
                ttk.Label(body, foreground=MUTED, text="Optional - not recommended automatically").pack(anchor="w", pady=(6, 2))
            self._group_row(body, g)

        def flip(_e=None):
            self.group_open = not self.group_open
            title()
            if self.group_open:
                body.pack(fill="x", padx=(8, 0))
            else:
                body.pack_forget()
        head.bind("<Button-1>", flip)
        if self.group_open:
            body.pack(fill="x", padx=(8, 0))

    def _group_row(self, body, g):
        on, avail = g["on"], g["available"]
        bg = ROW_ON if (on and avail) else ROW_OFF
        flag = g["key"] in self.highlight and avail
        fr = tk.Frame(body, bg=bg, highlightthickness=3 if flag else 1, highlightbackground=CHANGED_DOT if flag else (LINE if (on and avail) else OFF),
                      cursor="hand2" if (self.enabled and avail) else "arrow")
        fr.pack(fill="x", pady=1)
        mark = "☑" if on else "☐"
        tick = tk.Label(fr, text=mark if avail else "–", bg=bg, fg=FG if (on and avail) else MUTED, font=("Segoe UI", 13), width=2)
        tick.pack(side="left", padx=(4, 2), pady=2)
        kids = [fr, tick]
        t = g.get("tune")
        if t and avail:
            kids += self._tuner(fr, bg, t["id"], "%d%%" % t["pct"], t["can_up"], t["can_down"], FG if on else MUTED, size=9)
        txt = tk.Frame(fr, bg=bg)
        txt.pack(side="left", fill="x", expand=True, pady=2)
        wrap_ = self.WIDTH - (200 if t else 110)
        name = g["label"] if avail else g["label"].split(" (")[0]
        t1 = tk.Label(txt, text=name, bg=bg, fg=FG if (on and avail) else MUTED, font=("Segoe UI", 9, "bold"), anchor="w", justify="left", wraplength=wrap_)
        t1.pack(fill="x")
        kids += [txt, t1]
        click_w = [tick, txt, t1]
        extra = g["detail"] if avail else "not needed on this page"
        if g.get("owner") and avail:
            extra = (extra + "  " if extra else "") + "(also a row above)"
        if extra:
            t2 = tk.Label(txt, text=extra, bg=bg, fg=MUTED, font=("Segoe UI", 9), anchor="w", justify="left", wraplength=wrap_)
            t2.pack(fill="x")
            kids.append(t2)
            click_w.append(t2)
        help_ = STEP_HELP.get(g["key"], "")
        for w in kids:
            w.bind("<Enter>", lambda e, h=help_: self.hint.configure(text=h), add="+")
            w.bind("<Leave>", lambda e: self.hint.configure(text=""), add="+")
        if self.enabled and avail:
            for w in click_w:
                w.bind("<Button-1>", lambda e, k=g["key"], v=not on: self.on_switch(k, v))
            if t:                                                   # the name of a step with a value also selects it for the - / + buttons
                for w in (txt, t1):
                    w.bind("<Button-1>", lambda e, i=t["id"]: self.on_select(i), add="+")

    def toggle_row_number(self, n):
        """Number key n (1-9) switches the nth row of the list."""
        if self.enabled and 1 <= n <= len(self.row_ids):
            self.on_toggle(self.row_ids[n - 1])


# --------------------------------------------------------------------------- #
# Main application
# --------------------------------------------------------------------------- #
def _after_ready(method):
    """v0.36.62: a saved page shown from its saved copy has no cleaned picture yet (it is got ready when a fix tool is clicked). A change to its steps (tick box, - / +, Default, Reset)
    used to do nothing there except say 'wait until the page has finished cleaning', so there was no way to change and save such a page again. Now the page is got ready first and the change is
    made by itself when it is (it is kept when the page is left)."""
    def wrapper(self, *a, **k):
        if self._convert_blocks():
            return None
        # v0.37.17 ('it should not reprocess when a box changes but instead when I am done with my selections and click reprocess'): a page
        # shown from its saved copy is no longer cleaned at the first change of its steps - the change is noted and 'Reprocess' cleans it
        if not self._lazy_step_job() and self._when_tools_ready(lambda: wrapper(self, *a, **k)):
            return None
        job = self._cur()
        before = self._step_snapshot(job) if job is not None else None
        out = method(self, *a, **k)
        if before is not None and self._step_snapshot(job) != before:          # v0.36.65: Undo takes this change back (one change at a time, newest first)
            job.step_undo.append({"snap": before, "hist": len(job.history)})
            del job.step_undo[:-40]
            self._set_fix_buttons()
        return out
    wrapper.__name__, wrapper.__doc__ = method.__name__, method.__doc__
    return wrapper


class App(_TkBase):
    def __init__(self):
        super().__init__()
        self.title(APP_TITLE)
        self.geometry("1560x900")
        self.minsize(900, 600)
        try:                                   # the window size / place from last time (only if it is still on screen)
            m = re.fullmatch(r"(\d+)x(\d+)([+-]\d+)([+-]\d+)", str(cc.load_config().get("geometry", "")))
            if m:
                w, h, x, y = int(m[1]), int(m[2]), int(m[3]), int(m[4])
                sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
                w, h = min(max(w, 900), sw), min(max(h, 600), sh)
                self.geometry("%dx%d" % (w, h) + ("+%d+%d" % (x, y) if -20 <= x <= sw - 200 and 0 <= y <= sh - 150 else ""))
        except Exception:
            pass
        try:                                   # always start maximised (the remembered size is used when you restore it)
            self.state("zoomed")
        except Exception:
            try:
                self.attributes("-zoomed", True)
            except Exception:
                pass
        self.cleaner = Cleaner()
        self.cleaner.start()
        self.saver = Saver()
        self._done0 = self._err0 = 0
        self.saver.start()
        self.sampler = cc.AutoSampler(log=log_error)       # v0.36.42: automatic test samples of flagged pages (background; off unless switched on in Settings)
        self.sampler.start()
        self._sample0 = 0
        self.cleaner.on_flagged = self._auto_sample_job
        self.cleaner.saved_files = self._saved_files
        self.cleaner.keep_path = lambda job: self._work / ("%s_%x.kept" % (job.work, id(job))) if self._work is not None else None   # v0.37.52
        #                        (id: a page of the folder open before, still being cleaned, must not write over a page of this one)
        self.opts = self.cleaner.opts
        try:                                   # the colour enrichment level chosen last time
            _cfg = cc.load_config()
            v_ = float(_cfg.get("vibrance", self.opts.vibrance)) if "vibrance" in _cfg else self.opts.vibrance   # no saved choice: the built-in default
            if 0.0 <= v_ <= 2.0 and abs(v_ - self.opts.vibrance) > 1e-9:        # (v0.37.27: Rich is 1.8)
                self.opts = replace(self.opts, vibrance=v_)
                self.cleaner.set_options(self.opts)         # (the strength is Normal at start-up, so this is the default)
        except Exception:
            pass
        self.in_dir: Path | None = None
        self.out_dir: Path | None = None
        self.jobs: list[Job] = []
        self.idx = -1
        self.auto_accept = False           # Process images is running
        self._paused = False               # v0.36.94: Finish remaining images was paused (Resume carries on, Stop ends it)
        self._run_issue = None             # v0.37.52: Clean issue: the run stays in this issue (None: every issue)
        self._run = None                   # v0.36.94: the run's clock: {"t0", "times" (when each page was done), "done", "total"} for 'about N min left'
        self.walk = False                  # v0.36.84: Start cleaning is on (each page is cleaned when shown, Enter saves it)
        self._want_save, self._direct, self._direct_after = [], [], None    # v0.36.84: pages to save at once [(page, picture or None)], and the ones being written [(page, key, file)]
        self._conv_batch, self._conv_paused = [], False    # v0.37.13: the pages of Convert issue / Convert all being saved (made at the first one before 0.37.54)
        self._batch_save = False           # v0.36.84: a Clean all remaining run: each page goes to the output folder as soon as it is cleaned
        self._work, self._work_fh = None, None     # v0.36.71: where processed pages wait for Finalize (a temporary folder, made when first needed)
        self._final = []                   # what Finalize is writing: [(page, key, file)]
        self._final_tok = 0                # a Finalize (or the end of a Process run) that belongs to pages no longer loaded stops
        self._finalizing = False
        self._final_box = None             # v0.36.77: the box that counts the pages while Finalize saves them
        self._shown = None                 # the page on screen (its hand changes are kept when another one is opened)
        self.view_mode = cc.load_config().get("view", "slider")      # v0.36.73: one picture with a slider, or the two side by side (remembered)
        if self.view_mode not in ("slider", "side"):
            self.view_mode = "slider"
        self._split_pos = 0.5              # where the slider is (it starts in the middle and stays put from page to page)
        self.sel, self._anchor = set(), None     # v0.36.72: pages picked in the strip (Ctrl / Shift + click); empty = only the page on screen
        threading.Thread(target=clear_old_work, daemon=True, name="old-work").start()   # (v0.37.54: beside the window: several GB took a while to go)
        self.fix_mode = False              # 'Fix stain on art' tool on?
        self.keep_mode = False             # 'Keep as is' tool on?
        self.text_mode = False             # 'Clean text box' tool on?
        self.colour_mode = self.specks_mode = self.repair_mode = self.redraw_mode = self.recover_mode = self.keepcol_mode = False   # Strengthen colour / Remove specks / Repair
        self.tape_mode = self.dots_mode = self.pen_mode = False                                                                                 # Remove tape smudge / Fill white dots
        self.black_mode = False                                                                                                 # Set true black (click)
        self.protect_mode, self._before_protect = False, None        # v0.37.62
        self.tint_mode, self.tint_rgb = False, None        # v0.37.60 Remove tint: the colour to take out (r, g, b 0..255); v0.37.67: None = the tint that covers most of the mark
        self.tint_found = None                             # ... and that tint, as found in the last mark (shown in the colour box)
        self.pencil_mode = self.eraser_mode = False                                                                             # v0.36.74 Pencil / Eraser
        self.tone_mode = False                                                                                                  # v0.36.83 Contrast / light
        self.bold_mode = False                                                                                                  # v0.37.25 Bold text
        self._pct = {}                     # v0.36.83: the toolbar's Strength per tool (%, STRENGTH_UI; 100 = as before)
        self._group_last, self._group_on, self._sub_group = {}, "", None     # the tool last used in each group; the group that is on
        self._tone = {"contrast": 0, "light": 0}
        self.pencil_rgb = None             # the pencil's colour (r, g, b 0..255), picked from the page
        self.pencil_src = None             # where it was picked (x, y page fractions): Texture copies from there
        self.review_only = False           # show only the pages flagged for a check
        self._batch_failed = []            # pages Process could not clean (listed when it is done)
        self.view = {"fit": True, "zoom": 1.0, "cx": 0.5, "cy": 0.5}
        cfg = cc.load_config()
        self.output_root = cfg.get("output_root") or ""
        self.auto_sample = bool(cfg.get("auto_sample"))     # v0.36.42: save a test sample of every page flagged for review (Settings; off by default)
        self.record_pages = bool(cfg.get("record"))             # v0.36.56: write a <page>.cleaning.json beside each saved page (Settings; off by default)
        self.canvas_era = cc.canvas_choice(cfg.get("canvas_era"))     # v0.36.44: standardized 300 DPI comic-age canvas at save time (Settings; off by default)
        self._where = []
        self._edits_db = load_edits()
        lp_ = cfg.get("last_pages")
        self._last_pages = dict(lp_) if isinstance(lp_, dict) else {}
        self._folder_key = ""
        self._finished = False             # the run is over: no page is the current one in the strip
        self._info_full, self._info_wrap = "", 600
        self._summary_shown = False        # the end-of-run summary has been shown (afterwards, saving a red page goes to the next one)
        self._sheet_due = False
        self.fmt = tk.StringVar(value=cfg.get("format") if cfg.get("format") in
                                ("webp", "webp-lossless", "png", "jpg", "same") else "webp")
        self.fmt.trace_add("write", lambda *a: cc.save_config({"format": self.fmt.get()}))
        self.fmt_label = tk.StringVar(value=FMT_LABELS.get(self.fmt.get(), FMT_LABELS["webp"]))     # what the list shows (see FMT_LABELS)
        self.fmt.trace_add("write", lambda *a: self.fmt_label.set(FMT_LABELS.get(self.fmt.get(), FMT_LABELS["webp"])))
        self._fmt_now = self.fmt.get()                       # v0.37.51: read hundreds of thousands of times with 1400 pages open: not asked of the window each time
        self.fmt.trace_add("write", lambda *a: setattr(self, "_fmt_now", self.fmt.get()))
        _mw = {"lasso": "fill"}.get(cfg.get("mark_with"), cfg.get("mark_with"))      # (v0.37.27: Free-form became Fill area)
        self.var_mark = tk.StringVar(value=_mw if _mw in ("brush", "box", "fill") else "box")   # (v0.36.83: + Free-form)    # v0.36.79: box tools: drag a box / paint
        self.var_mark.trace_add("write", lambda *a: (cc.save_config({"mark_with": self.var_mark.get()}), self._sync_tools()))
        self._paint = None                 # v0.36.79: while a painted stroke is being applied: its points, width and guard
        self.preset_name = "normal"        # strength used for every page unless a page's own slide says otherwise
        self._tok = 0                      # identifies the current wait-for-page loop
        self._sw_tok = 0                   # v0.36.43: counts showings of a page (a wait for a page's own save belongs to one of them)
        self._rerun_id = None              # pending (debounced) re-clean after a tick box change
        self._resave_after = None          # the one watcher that saves pages again (_start_resave / _resave_poll)
        self._shown_stages = -1            # stage count last drawn in the assistant (live view)
        self._busy_t = 0.0                 # when the 'what is it waiting for' text was last updated
        apply_dark_theme(self)
        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._quit)
        hk = self._hotkey
        self.bind("<Return>", hk(self.accept))
        self.bind("<space>", hk(self.accept, press=True))
        self.bind("<Right>", hk(self.pull_queue, slide=True))          # v0.37.36: the page belt (were Next / Back through the book's order)
        self.bind("<Left>", hk(self.pull_completed, slide=True))
        self.bind("<Home>", hk(self.go_first, slide=True))
        self.bind("<End>", hk(self.go_last, slide=True))
        self.bind("<Escape>", hk(self._escape))
        for key, fn in (("x", self.toggle_fix_mode), ("t", self.toggle_text_mode),
                        ("c", self.toggle_colour_mode), ("e", self.toggle_recover_mode), ("n", self.toggle_keepcol_mode),
                        ("d", self.toggle_specks_mode), ("b", self.toggle_repair_mode), ("w", self.toggle_redraw_mode),
                        ("g", self.toggle_tape_mode), ("k", self.toggle_pen_mode), ("f", self.find_damage), ("h", self.toggle_move), ("p", self.toggle_black_mode),   # (v0.37.29: H is Move; Spots is D)
                        ("m", self.open_trim_rotate), ("s", self.toggle_view), ("a", self.open_contact_sheet),
                        ("i", self.toggle_pencil_mode), ("o", self.toggle_eraser_mode), ("r", self.toggle_tint_mode), ("u", self.toggle_pencil_texture), ("q", self.toggle_tone_mode), ("j", self.toggle_bold_mode),
                        ("bracketleft", lambda: self.brush_size(-1)), ("bracketright", lambda: self.brush_size(1))):   # (v0.37.22: no F - the tools are always open)
            self.bind(key, hk(fn))
        self.bind("<Tab>", self._tab_mark)                     # v0.36.79: Box / Brush for the box tool that is on
        self.bind("<F11>", lambda e: self.toggle_fullscreen())
        self.bind("<Control-a>", hk(self.select_all))
        self.bind("<Control-A>", hk(self.select_all))
        pop = self.assistant.win                # keys keep working while the changes window has the focus
        for key, fn in (("z", self.undo_fix), ("v", self.peek_before), ("l", self.assistant.toggle_window)):
            for win in (self, pop):             # the same three keys in both windows
                win.bind(key, hk(fn))           # (v0.37.22: not while typing in a text box)
        for key, fn in (("<Return>", self.accept), ("<Right>", self.pull_queue), ("<Left>", self.pull_completed)):
            pop.bind(key, lambda e, fn=fn: fn())
        for _n in range(1, 10):                 # number keys switch the rows of the changes list (main window and Changes window)
            row_key = hk(lambda n=_n: self.assistant.toggle_row_number(n))   # (v0.37.22: not while typing - the hex colour box takes digits)
            pop.bind(str(_n), row_key)
            self.bind(str(_n), row_key)
        self.bind("y", hk(self.toggle_why))                       # v0.37.31: Why? - what changed the spot you click
        self.bind("M", hk(self.apply_to_similar))                 # v0.37.31: Shift+M - this page's trim / rotate onto the similar pages of the book
        self.bind("0", hk(self.fit))                              # keyboard only: back to the whole page (there is no Fit button) (v0.37.22: not while typing)
        # (v0.37.61: it was F, which took the key away from Find damage (F) - the button's own key never worked)
        for win in (self, pop):                                   # v0.37.61: Redo (Y alone is Why?)
            for k_ in ("<Control-y>", "<Control-Y>"):
                win.bind(k_, hk(self.redo_fix))
        for key, direction in (("plus", 1), ("equal", 1), ("KP_Add", 1), ("minus", -1), ("KP_Subtract", -1)):
            self.bind(key, lambda e, d=direction: self.pane_c.step_zoom(d))
        try:                                    # reopen the changes window where it was last time
            cfg_ = cc.load_config()
            g = str(cfg_.get("changes_geometry", ""))
            m = re.fullmatch(r"(\d+)x(\d+)([+-]\d+)([+-]\d+)", g)
            if m and -20 <= int(m[3]) <= self.winfo_screenwidth() - 200 and 0 <= int(m[4]) <= self.winfo_screenheight() - 150:
                pop.geometry(g)
            if cfg_.get("changes_open"):
                self.after(300, self.assistant.open_window)
        except Exception:
            pass
        self._set_controls(False)
        self._start_update_check()
        self.after(AWAKE_EVERY, self._awake_tick)

    # -- update notice (a new version on GitHub)
    def _start_update_check(self):
        """Asks GitHub in the background whether a newer version is out; the answer is shown in the top bar. Never blocks or fails the window."""
        if os.environ.get("COMICCLEANER_NO_UPDATE_CHECK"):
            return
        box = []
        threading.Thread(target=lambda: box.append(latest_release(cc.__version__, update_token())), daemon=True).start()
        self.after(2000, lambda: self._update_poll(box, 0))

    def _update_poll(self, box, tries):
        if not box:
            if tries < 15:                       # 30 seconds at most, then give up quietly
                self.after(2000, lambda: self._update_poll(box, tries + 1))
            return
        if box[0]:
            self._show_update(*box[0])

    def _show_update(self, version, url):
        self._update = (version, url)
        self.lbl_update.configure(text="New version %s available - click to download" % version)
        self.lbl_update.pack(side="left", padx=(0, 14), before=self.lbl_folder)
        self.lbl_update.bind("<Button-1>", lambda e: self._open_update())
        hover_text(self.lbl_update, lambda s: self.status.configure(text=s),
                   "Opens the download page for version %s. Run ComicPageCleaner-Setup.exe from there to update (your settings are kept)." % version, tip=True)

    def _open_update(self):
        import webbrowser
        if self._update:
            webbrowser.open(self._update[1])

    def report_callback_exception(self, exc, val, tb):
        """Any error inside a button / key handler: written to error.log and shown in the status line instead of vanishing."""
        log_error("".join(traceback.format_exception(exc, val, tb)))
        try:
            self.status.configure(text="Something went wrong (%s: %s). Details are in error.log next to the settings."
                                  % (getattr(exc, "__name__", "Error"), val))
        except Exception:
            pass

    # -- UI
    def _build_ui(self):
        top = ttk.Frame(self, padding=(8, 6))
        top.pack(fill="x")
        ttk.Label(top, text="%s" % APP_NAME, font=("Segoe UI", 11, "bold")).pack(side="left")
        ttk.Label(top, text=" v%s" % cc.__version__, font=("Segoe UI", 9), foreground=MUTED).pack(side="left", padx=(0, 14))
        self.lbl_update = ttk.Label(top, text="", foreground="#E8B923", cursor="hand2")   # shown only when a newer version is out
        self._update = None
        self.lbl_folder = ttk.Label(top, text=FOLDER_WELCOME)
        self._folder_full = FOLDER_WELCOME
        self.btn_issues = ttk.Menubutton(top, text="Issues")              # v0.37.7: the issues open, each with its pages (shown with 2 or more)
        self._issue_list_menu = tk.Menu(self.btn_issues, tearoff=0, postcommand=lambda: self._issues_menu())
        self.btn_issues.configure(menu=self._issue_list_menu)
        self._icons = []
        b_folder = icon_button(top, "folder", "Open folder(s)...", self.choose_folder, self._icons, show_text="Open folder")
        b_add = icon_button(top, "add_image", "Add images...", self.choose_files, self._icons, show_text="Add images")
        b_set = icon_button(top, "gear", "Settings...", self.open_settings, self._icons, show_text="Settings")
        # Right-hand end, left to right: Start over, Add images, Open folder, "Save as" box, Settings (packed from the right)
        b_set.pack(side="right")
        cb_fmt = ttk.Combobox(top, textvariable=self.fmt_label, values=list(FMT_LABELS.values()), state="readonly", width=19, font=FONT)   # (v0.37.2: the window's one text size)
        cb_fmt.bind("<<ComboboxSelected>>", lambda e: self.fmt.set(FMT_VALUES.get(self.fmt_label.get(), "webp")))
        cb_fmt.pack(side="right", padx=(0, 14))
        ttk.Label(top, text="Save as:").pack(side="right", padx=(0, 4))
        b_folder.pack(side="right", padx=(6, 18))
        b_add.pack(side="right", padx=(18, 0))
        self.btn_startover = ttk.Button(top, text="Start over", command=self.start_over, padding=(8, 4))   # (v0.37.36: not shown - More \u25be has it,
        #  in red: one slip from Add images it lost every page's work)
        self.lbl_folder.pack(side="left", fill="x", expand=True)         # packed last: it takes what is left and never pushes the buttons away
        self.lbl_folder.bind("<Configure>", lambda e: self._fit_folder())
        self.lbl_folder.bind("<Enter>", lambda e: self.status.configure(text=self._folder_full), add="+")
        self.lbl_folder.bind("<Leave>", lambda e: self.status.configure(text=""), add="+")
        for b, t in ((b_folder, "Open folder(s)...: choose a folder of comic pages, or several folders (each is cleaned as its own comic)"),
                     (b_add, "Add images...: pick individual page images"),
                     (b_set, "Settings...: cleaning options, and where cleaned pages are saved"),
                     (self.btn_startover, "Start over: clear the loaded pages and everything done to them, back to the opening screen")):
            hover_text(b, lambda s, t=t: self.status.configure(text=s), t, tip=True)

        # v0.36.95 (the owner's construction line): CLEANED | Back | the picture | Next | TO DO | COMPLETED across the middle; under it the summary line,
        # the details of the page, then the fix tools. The old bottom row and page strip are gone (their widgets live on, unshown, in self._spare).
        self._spare = ttk.Frame(self)                                        # (not shown)
        line = ttk.Frame(self, padding=(8, 4, 8, 4))
        line.pack(fill="both", expand=True)
        self._line = line
        # v0.37.0 ('I want the to be cleaned / converted images on the left and the converted / cleaned images on the right'): the pages flow left to
        # right - TO DO | Next | the page | Back | CLEANED | COMPLETED; the page's name and buttons span the window ('can extend past the picture');
        # the tool buttons sit under TO DO and Select with ... Undo under CLEANED ('put the tools in the space on the left and Select with thru Undo on
        # the right').
        # rows: 0 the page's name | 1 the tools (above the belts, centred) | 2 the belts, Next / Back, COMPLETED | 3 the page's buttons; the picture spans 1-2
        # v0.37.6 (the owner's layout: 'What was done ... down the full right side. Then to the right of that the Completed box. Then the This page
        # would go under the large picture ... Cleaned/Flagged would go below To do'; 'This page can be shorter to allow more image'):
        # rows: 0 the page's name | 1 FIX TOOLS | 2 TO DO | 3 CLEANED; columns: 0 the left side | 1 Next | 2 the picture, its buttons and THIS PAGE |
        # 3 Back | 4 the step list (all rows) | 5 COMPLETED (all rows)
        line.rowconfigure(0, weight=0)
        line.rowconfigure(1, weight=0)
        line.rowconfigure(2, weight=1)                                     # (v0.37.25: the room between the tools and NEEDS REVIEW)
        line.rowconfigure(3, weight=0)
        # v0.37.23 (the owner's approved mock-up): columns 0 QUEUE (the pages still to do, top to bottom, up / down) | 1 FIX TOOLS over NEEDS REVIEW |
        # 2 Next | 3 the page's name and view buttons, the picture, its buttons, the TO DO buttons, THIS PAGE | 4 Back | 5 the step list | 6 COMPLETED
        for c_, w_ in ((0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (5, 1), (6, 0)):
            line.columnconfigure(c_, weight=w_)                              # (v0.37.6: the left side as wide as it needs; the step list takes the rest)
        ccol = ttk.Frame(line)                                               # v0.37.6: the picture, the page's buttons and THIS PAGE, one column
        ccol.grid(row=1, column=3, rowspan=3, sticky="ns", padx=4)
        self._ccol = ccol
        # v0.37.28 ('For the short windows issue ... That one works'): the tools have the left column's whole height (NEEDS REVIEW went under QUEUE);
        # if a short window still cannot hold them, they scroll (a scroll bar shows only then)
        lwrap = ttk.Frame(line)
        lwrap.grid(row=1, column=1, rowspan=3, sticky="nsew", pady=(4, 10))
        self._lcanvas = tk.Canvas(lwrap, bg=BG, highlightthickness=0, width=1, height=1)
        self._lcanvas.pack(side="left", fill="both", expand=True)
        self._lsb = ttk.Scrollbar(lwrap, orient="vertical", command=self._lcanvas.yview)
        self._lcanvas.configure(yscrollcommand=self._lsb.set)
        self._ltools, self._rtools = ttk.Frame(self._lcanvas), ttk.Frame(ccol)
        self._lwin = self._lcanvas.create_window(0, 0, window=self._ltools, anchor="nw")
        self._ltools.bind("<Configure>", lambda e: self._ltools_fit(), add="+")
        self._lcanvas.bind("<Configure>", lambda e: self._ltools_fit(), add="+")
        for ev_ in ("<MouseWheel>", "<Button-4>", "<Button-5>"):             # (the wheel scrolls the tools when the pointer is over them and they scroll)
            self.bind_all(ev_, self._ltools_wheel, add="+")
        self._rtools.pack(side="bottom", fill="x", pady=(6, 0))           # (v0.37.6: THIS PAGE under the picture and its buttons)
        # v0.37.23 #5 ('Remove the TO DO box ... add a left queue strip with up/down paging'): the TO DO belt is now the QUEUE column; its buttons
        # moved under the picture (self._todo_row)
        lcol = tk.Frame(line, bg=BG)                                         # v0.37.28: QUEUE over NEEDS REVIEW, the left edge of the window
        lcol.grid(row=0, column=0, rowspan=4, sticky="nsew", padx=(0, 6))
        self._lcol_box = lcol
        self.belt_todo = PagedStrip(lcol, "QUEUE", self._activate_page, width=STRIP_W, empty="Nothing left to do")
        lcol.rowconfigure(0, weight=1, uniform="lcol")                        # (the two halves of the column)
        lcol.rowconfigure(1, weight=1, uniform="lcol")
        lcol.columnconfigure(0, weight=1)
        self.belt_todo.grid(row=0, column=0, sticky="nsew")
        self.belt_done = Belt(lcol, "NEEDS REVIEW", self._activate_page, "left", on_select=self._strip_select,   # (v0.37.15: was CLEANED - 'how about Needs Review')
                              empty="Cleaned pages wait here for your OK", title_fg=STATE_COLOURS["flag"], cap=REVIEW_SLOTS,   # (v0.37.18: red; v0.37.23: 4 slots)
                              extra_below=True, vertical=True)                 # v0.37.28: under QUEUE, the pages one above the other
        self.belt_done.grid(row=1, column=0, sticky="nsew", pady=(8, 0))
        self.belt_done.canvas.configure(height=1, width=1)
        self._lcol, self._rcol = self.belt_todo, self.belt_done
        self._acts = ttk.Frame(ccol)                                         # this page's own buttons, under the picture
        self._todo_row = ttk.Frame(ccol)                                     # v0.37.23: the TO DO buttons (... Convert issue, Convert all, Finish remaining)
        self._todo_row.pack(side="bottom", pady=(6, 0))
        self._acts.pack(side="bottom", pady=(6, 0))
        # v0.37.53 ('Put the return to and move to Below the picture ... use the extra space on the sides to widen the fields to the left and right'):
        # Return to Queue / Push to Completed right under the picture, half its width each; the step list got the room beside it
        self._nav_row = ttk.Frame(ccol)
        self._nav_row.pack(side="bottom", fill="x", pady=(6, 0))
        for c_ in (0, 1):
            self._nav_row.columnconfigure(c_, weight=1, uniform="nav")
        centre = ttk.Frame(ccol, width=520)
        centre.pack(side="top", fill="y", expand=True)
        centre.pack_propagate(False)
        self._centre = centre
        self._pic_head = ttk.Frame(ccol)
        self._pic_head.pack(side="top", fill="x", pady=(0, 2), before=centre)          # (v0.37.6: over the picture, in its column)
        ccol.grid_configure(row=0, rowspan=4)
        self.lbl_acts_run = ttk.Frame(self._acts)                          # v0.37.5 ('the pause and stop button should be here and it should replace the text'):
                                                                            # during a run, under the picture: how far, Pause / Resume, Stop
        # v0.37.23 #2 ('Completed right strip with top/bottom paging arrows ... clicking loads the page'): the count on top, the saved pages under it
        comp = PagedStrip(line, "COMPLETED", self._activate_page, width=COMP_W, empty="Saved pages show here")
        comp.grid(row=0, column=6, rowspan=4, padx=(8, 0), sticky="nsew")    # (v0.37.6: right of the step list, the window's height)
        self.comp_box = comp
        comp_in = tk.Frame(comp.head, bg=BELT_BG, cursor="hand2")
        comp_in.pack()
        self.lbl_comp = tk.Label(comp_in, text="0", bg=BELT_BG, fg=STATE_COLOURS["saved"], font=("Segoe UI", 20, "bold"))
        self.lbl_comp.pack()
        self.lbl_comp_of = tk.Label(comp_in, text="", bg=BELT_BG, fg=MUTED, font=("Segoe UI", 9), justify="center")
        self.lbl_comp_of.pack()
        self.lbl_comp_saving = tk.Label(comp_in, text="", bg=BELT_BG, fg="#ff9f0a", font=("Segoe UI", 9, "bold"))   # v0.37.10: pages still being written
        self.lbl_comp_saving.pack()
        self.lbl_comp_sheet = tk.Label(comp_in, text="before / after", bg=BELT_BG, fg=ACCENT, font=("Segoe UI", 9, "underline"), cursor="hand2")
        self.lbl_comp_sheet.pack(pady=(2, 0))
        for w_ in [comp_in] + list(comp_in.winfo_children()):
            w_.bind("<Button-1>", lambda e: self.open_contact_sheet())
        line.bind("<Configure>", lambda e: self._fit_centre())
        self._ltools.bind("<Configure>", lambda e: self.after_idle(self._fit_centre), add="+")   # v0.37.23: a tool's own controls widen the card
        self._details = tk.Frame(line, width=300, height=200, bg=BG, highlightbackground=CARD_EDGE, highlightthickness=1)   # (v0.37.6: down the right side)
        self._details.grid(row=0, column=5, rowspan=4, sticky="nsew", padx=(10, 0))   # (v0.37.2: a card like the others)                          # (packed under the summary line, below; v0.37.0: taller - the tools left the bottom)
        self._details.pack_propagate(False)
        panes = ttk.Frame(centre)
        panes.pack(fill="both", expand=True)
        panes.rowconfigure(0, weight=1)
        self._panes = panes
        self.pane_o = ImagePane(panes, "ORIGINAL", self.view, self._redraw_both)
        self.pane_c = ImagePane(panes, "CLEANED", self.view, self._redraw_both)
        self.assistant = AssistantPanel(self._details, self.step_toggled, self.reset_steps, self.step_selected, self.step_tuned, self.step_default,
                                        self.switch_toggled, self.box_action)
        msg = ('To begin, click "Open folder" (top right) and choose a folder of comic pages, or click "Add images" to pick individual files.'
               + ("\n\nYou can also drag a folder or images onto this window." if DND_FILES else ""))
        self._welcome = msg
        self.pane_o.empty_text = self.pane_c.empty_text = msg
        if DND_FILES:
            for w_ in (self.pane_o, self.pane_c):
                try:
                    w_.drop_target_register(DND_FILES)
                    w_.dnd_bind("<<Drop>>", self._on_drop)
                except Exception:
                    pass
        self.pane_c.other_getter = self._aligned                 # v0.36.73: the original under the slider, in the cleaned page's geometry
        self.pane_o.on_image = self.pane_c.on_image = self._stack
        self.apply_view()
        panes.bind("<Configure>", lambda e: self._fit_report())
        self.pane_c.on_box, self.pane_c.on_ref = self._set_box, self._set_ref
        self.pane_c.on_over = self._area_hover                       # v0.37.62
        self.pane_c.line_key = lambda: (id(self._cur()), self._cur_tool())
        self.pane_c.on_stroke = self._brush_stroke
        self.pane_c.on_lasso = self._lasso_done                         # v0.36.83: free-form outline
        self.pane_c.on_fill = self._fill_done                           # v0.37.27: Fill area
        self.pane_c.on_pick = self.pick_colour
        self.assistant.on_remove_edit = self.remove_edit
        self.assistant.on_apply = self._apply_now
        self.lbl_busy = tk.Label(self.pane_c, text="", bg="#1a1a1a", fg=FG, font=("Segoe UI", 14), wraplength=420, justify="center", padx=14, pady=8)

        info = self._pic_head                                                # v0.36.95: the page's name over the picture
        self.lbl_page = ttk.Label(info, text="", font=("Segoe UI", 10, "bold"))
        self.lbl_page.pack(side="top", anchor="w")                          # (v0.37.36: the view buttons go on the line under it)
        # v0.37.23 #11 ('Move Side by side next to the Slider toggle ... right next to the active image, and only appear when an image is loaded')
        self._view_box = ttk.Frame(info)                                     # (packed by _sync_view_box)
        self.btn_view_slider = ttk.Button(self._view_box, text="\u25d0 Slider", command=self.show_slider, padding=(6, 1))
        self.btn_view_side = ttk.Button(self._view_box, text="Side by side", command=lambda: self.set_view("side"), padding=(6, 1))
        self.btn_view_slider.pack(side="left")
        self.btn_view_side.pack(side="left", padx=(4, 0))
        self._divider = tk.Frame(self, height=2, bg="#4a4a52")         # v0.37.0: 'Draw a line between the images and the what was done area'
        about = ttk.Frame(self, padding=(8, 4, 8, 2))                        # the summary line (v0.37.2: not shown - its text and buttons are in THIS PAGE)
        self._about = about
        # v0.37.2 ('How can we better utilize this space?' - the empty space above CLEANED; the owner chose 'a THIS PAGE panel, mirroring FIX TOOLS'):
        # the page on screen in one card - where it stands, why it is flagged and what to do, what the cleaner did (one item a line), and its buttons
        pc = tk.Frame(self._rtools, bg=BG, highlightbackground=CARD_EDGE, highlightthickness=1)
        pc.pack(fill="x")
        self._page_card = pc
        pc_head = ttk.Frame(pc)                                             # v0.37.6 ('This page can be shorter'): line 1 - THIS PAGE, where it stands, page n
        pc_head.pack(fill="x", padx=10, pady=(5, 3))
        ttk.Label(pc_head, text="THIS PAGE", foreground=MUTED, font=CARD_TITLE_FONT).pack(side="left")
        self.lbl_pc_num = ttk.Label(pc_head, text="", foreground=DISABLED_FG, font=CARD_TITLE_FONT)
        self.lbl_pc_num.pack(side="right")
        self.lbl_pc_state = ttk.Label(pc_head, text="No page open", font=("Segoe UI", 10, "bold"), justify="left", wraplength=300)
        self.lbl_pc_state.pack(side="left", padx=(12, 0), fill="x", expand=True)
        self._pc_tip_text = ""
        self.lbl_pc_state.bind("<Enter>", lambda e: self._pc_tip_text and self.status.configure(text=self._pc_tip_text), add="+")
        self.lbl_pc_state.bind("<Leave>", lambda e: self._pc_tip_text and self.status.configure(text=""), add="+")
        self.lbl_pc_why = ttk.Label(self._spare, text="")                 # (v0.37.6: not shown - the reason is on the state line, what to do is its hover text)
        self.lbl_pc_tip = ttk.Label(self._spare, text="")
        self._pc_after_state = ttk.Frame(self._spare)
        pc_body = ttk.Frame(pc, padding=(10, 0, 10, 6))                    # line 2 - the page's buttons
        pc_body.pack(fill="x")
        self._pc_btns = ttk.Frame(pc_body)
        self._pc_btns.pack(anchor="w")

        pc.bind("<Configure>", lambda e: self.lbl_pc_state.configure(wraplength=max(160, e.width - 180)), add="+")
        info_box = tk.Frame(self._details, bg=BG)                          # v0.37.6: what the cleaner did, at the top of the step list (was in THIS PAGE)
        info_box.pack(side="top", fill="x", padx=(8, 4), pady=(6, 0))
        ttk.Label(info_box, text="What the cleaner did", foreground=MUTED, font=("Segoe UI", 9)).pack(anchor="w")
        self.lbl_pc_info = ttk.Label(info_box, text="", justify="left", wraplength=300)
        self.lbl_pc_info.pack(anchor="w", pady=(2, 0))
        ttk.Separator(info_box, orient="horizontal").pack(fill="x", pady=(6, 0))
        info_box.bind("<Configure>", lambda e: self.lbl_pc_info.configure(wraplength=max(160, e.width - 8)), add="+")
        self.assistant.pack(fill="both", expand=True, padx=(8, 4), pady=(2, 6))   # (v0.37.6: a margin inside its card)
        self.assistant.use_merged()                                          # v0.36.96: one list of every step, done or not
        self.assistant.on_summary = self._changes_said                       # v0.37.53
        self.assistant.on_force = self.force_toggled                         # v0.36.97: tick a 'not needed' step to force it on
        self.btn_match = ttk.Button(self._pc_btns, text="Match...", command=self.open_colour_match, padding=(6, 2))
        self.btn_enrich = ttk.Button(self._pc_btns, text="Enrich...", command=self.open_colour_enrich, padding=(6, 2))
        self.btn_sample = ttk.Button(self._pc_btns, text="Test sample...", command=self.open_test_sample, padding=(6, 2))
        for k_, b_ in enumerate((self.btn_sample, self.btn_enrich, self.btn_match)):   # (v0.37.6: one line with Page type; shorter names, the hover text says the rest)
            b_.grid(row=0, column=k_ + 1, sticky="ew", padx=(0, 4))
        self._pc_btns.pack_forget()                                          # (v0.37.36: not shown - the Page \u25be menu under the picture has them)
        self.lbl_info = ttk.Label(about, text="", foreground=MUTED, justify="left")
        self.lbl_info.pack(side="left")
        about.bind("<Configure>", lambda e: self._fit_info(about))
        self.progress = ttk.Progressbar(info, length=90)              # v0.37.2: not shown (it repeated the counts and looked like an empty box)

        # v0.36.85 ('Let's hide the Tool section and make the slide window bigger' ... 'an expand/contract section and the images in the slide still go bigger'):
        # the tools fold away under a header (F); folded, the pictures get their height. A tool that comes on opens the section by itself.
        cfg_ = cc.load_config()
        self.tools_open = True                                    # v0.37.22 ('Fix tools are permanently static. Remove the Hide (F)'): always open, not remembered
        if not cfg_.get("layout95"):
            try:
                cc.save_config({"layout95": True, "tools_open": True})
            except Exception:
                pass
        self.tools_head = self._details                                     # (the tools come right under the details)
        self.btn_tools = ttk.Button(self._spare, text="", command=self.toggle_tools_section, padding=(8, 1))   # (v0.36.95: no button: the tools are open; F folds them)
        hover_text(self.btn_tools, lambda s_: self.status.configure(text=s_), "Show or hide the fix tools (F). Hidden, the pictures are bigger; pressing a tool key shows them again.", tip=True)
        # v0.37.1 ('make the tool buttons look better and more aesthetic in their new location'): one card with a border like the belts, titled
        # FIX TOOLS; the names in one column on the left, the controls lined up in a second column, buttons of one width, longer sliders
        bar2 = tk.Frame(self._ltools, bg=BG, highlightbackground=CARD_EDGE, highlightthickness=1)   # v0.37.0: every tool above TO DO
        self._bar2 = bar2
        bar2r = ttk.Frame(self._rtools)                                     # (v0.37.0: the right side's tool row - empty now)
        self._bar2r = bar2r
        card_head = ttk.Frame(bar2)
        card_head.pack(fill="x", padx=10, pady=(6, 2))
        ttk.Label(card_head, text="FIX TOOLS", foreground=MUTED, font=CARD_TITLE_FONT).pack(side="left")
        card = ttk.Frame(bar2)
        card.pack(padx=12, pady=(0, 10))                                   # (the grid centred in the card)
        self._card, self._card_rows, self._card_wide, self._card_w_wide = card, [], None, 0
        l1_, l2_, l3_, l3b_, l4_ = (ttk.Frame(card) for _ in range(5))   # the lines: Tool, Select with, Strength, Brush size, Undo (placed by _card_layout)
        if self.tools_open:
            bar2.pack(fill="x")
            bar2r.pack(fill="x")
        self.var_fix, self.var_keep, self.var_text = tk.BooleanVar(value=False), tk.BooleanVar(value=False), tk.BooleanVar(value=False)
        self.var_colour, self.var_specks, self.var_repair = tk.BooleanVar(value=False), tk.BooleanVar(value=False), tk.BooleanVar(value=False)
        self.var_redraw, self.var_recover = tk.BooleanVar(value=False), tk.BooleanVar(value=False)
        self.var_tape, self.var_dots = tk.BooleanVar(value=False), tk.BooleanVar(value=False)
        self.var_pen = tk.BooleanVar(value=False)
        self.var_keepcol = tk.BooleanVar(value=False)
        self.var_black = tk.BooleanVar(value=False)
        self.var_bold = tk.BooleanVar(value=False)

        def group(title, where=None, key=""):   # v0.37.1: one line of the card - its name (and key), its controls (placed by _card_layout)
            where = bar2 if where is None else where
            fr = ttk.Frame(card)
            names_ = [ttk.Label(fr, text=title, foreground=MUTED, font=("Segoe UI", 9))]
            if key:
                names_.append(ttk.Label(fr, text=key, foreground=DISABLED_FG, font=("Segoe UI", 9)))
            self._card_rows.append((fr, names_, where))
            return where
        # v0.36.83: the 15 separate tool buttons are still made (their state, hover text and tuning are read elsewhere) but not shown: the toolbar has
        # the six groups (TOOL_GROUPS), Select with, Strength and Brush size, and the row under it (brush_row) the tools of the group that is on
        self._old_tools = ttk.Frame(bar2)
        g_page = g_text = g_col = g_shape = g_undo_old = self._old_tools
        self.var_tone = tk.BooleanVar(value=False)
        self.var_group = tk.StringVar(value="")
        g_tool = group("Tool", l1_)
        self.group_btns = {}
        for gk, glabel, gicon in TOOL_GROUPS:
            b_ = group_button(g_tool, gicon, glabel, self.var_group, gk, lambda gk=gk: self.pick_group(gk), self._icons)
            b_.configure(width=7)                                         # (v0.37.1: six buttons of one width)
            b_.pack(side="left", padx=(0 if not self.group_btns else 3, 0))
            self.group_btns[gk] = b_
            hover_text(b_, lambda s_: self.status.configure(text=s_), GROUP_TIPS[gk], tip=True)
        g_sel = group("Select with", l2_, "(Tab)")
        self.mark_box = ttk.Frame(g_sel)
        self.mark_box.pack(side="left")
        self.rb_move = ttk.Radiobutton(self.mark_box, text="Move", width=5, value="move", variable=self.var_mark, style="Toolbutton", padding=(6, 5))
        self.rb_brush = ttk.Radiobutton(self.mark_box, text="Brush", width=6, value="brush", variable=self.var_mark, style="Toolbutton", padding=(6, 5))
        self.rb_box = ttk.Radiobutton(self.mark_box, text="Box", width=5, value="box", variable=self.var_mark, style="Toolbutton", padding=(6, 5))
        self.rb_lasso = ttk.Radiobutton(self.mark_box, text="Fill area", width=8, value="fill", variable=self.var_mark, style="Toolbutton", padding=(6, 5))
        for i_, rb_ in enumerate((self.rb_move, self.rb_brush, self.rb_box, self.rb_lasso)):   # v0.37.29: Move first
            rb_.pack(side="left", padx=(0 if i_ == 0 else 3, 0))
        hover_text(self.mark_box, lambda s_: self.status.configure(text=s_),
                   "Move (H): drag to move the zoomed picture; the tool stays chosen and nothing changes. "
                   "Brush: paint over it; only the painted pixels change. Box: drag a box round the area. Fill area: click inside an area, like a colouring "
                   "book - the tool works up to the black lines round it (small gaps in a line count as closed) or where the colour changes, and nothing "
                   "outside it changes; Colour match sets how alike the colours must be. Tab switches.", tip=True)
        g_str = group("Strength", l3_)
        self.lbl_str_name = self._card_rows[-1][1][0]                   # (v0.37.27: in the tall card what Strength means is said here)
        self.str_box = ttk.Frame(g_str)
        self.str_box.pack(side="left")
        self.lbl_str = ttk.Label(g_str, text="", foreground=DISABLED_FG, font=("Segoe UI", 9))   # what Strength means for the tool that is on ('blend %')
        self.lbl_str.pack(side="left", padx=(6, 0))                   # (v0.37.2: on the slider's line, so the card is shorter)
        self.btn_str_minus = ttk.Button(self.str_box, text="\u2212", width=3, command=lambda: self.step_strength(-1))
        self.btn_str_minus.pack(side="left")
        self.var_pct = tk.DoubleVar(value=100.0)
        self.scl_str = ttk.Scale(self.str_box, from_=10, to=100, variable=self.var_pct, length=150, command=self._strength_moved)
        self.scl_str.pack(side="left", padx=6)
        self.btn_str_plus = ttk.Button(self.str_box, text="+", width=3, command=lambda: self.step_strength(1))
        self.btn_str_plus.pack(side="left")
        self.lbl_str_val = ttk.Label(self.str_box, text="", width=6)
        self.lbl_str_val.pack(side="left", padx=(8, 0))
        hover_text(self.str_box, lambda s_: self.status.configure(text=s_),
                   "Strength of the tool that is on (100% = as it always worked). For Stain, Keep colour, True black and Clean text: how much of the fix is "
                   "kept; Strengthen / Recover: how strong the colour gets; Spots, Tape smudge, Tear / crease: how faint or big a mark still "
                   "counts; Add colour: coverage. Each tool remembers its own.", tip=True)
        self.lbl_live = tk.Label(self._card_rows[-1][0], text="\u25cf changes the last fix  \u2716", bg=BG, fg="#ffc800", font=("Segoe UI", 9), cursor="hand2")   # v0.37.61
        g_size = group("Brush size", l3b_, "( [ ] )")
        self.lbl_live_match = tk.Label(self._card_rows[-1][0], text="\u25cf changes the last fix", bg=BG, fg="#ffc800", font=("Segoe UI", 9), cursor="hand2")
        for l_ in (self.lbl_live, self.lbl_live_match):
            l_.bind("<Button-1>", lambda e: self._live_off())
            hover_text(l_, lambda s_: self.status.configure(text=s_), "These sliders change the fix you just made. Mark somewhere new, switch tools or click here, and they are for the next one.", tip=True)
        self.lbl_size_name = self._card_rows[-1][1][0]                  # (v0.37.27: 'Colour match' while Fill area is on)
        self.var_match = tk.DoubleVar(value=float(min(max(float(cc.load_config().get("fill_match", cc.FILL_TOL) or cc.FILL_TOL), MATCH_RANGE[0]), MATCH_RANGE[1])))
        self.brush_box = ttk.Frame(g_size)
        self.brush_box.pack(side="left")
        self.btn_size_minus = ttk.Button(self.brush_box, text="\u2212", width=3, command=lambda: self.brush_size(-1))
        self.btn_size_minus.pack(side="left")
        self.var_brush = tk.DoubleVar(value=BRUSH_W * 1000)
        self.scl_brush = ttk.Scale(self.brush_box, from_=1.5, to=30.0, variable=self.var_brush, length=150, command=self._brush_moved)
        self.scl_brush.pack(side="left", padx=6)
        self.btn_size_plus = ttk.Button(self.brush_box, text="+", width=3, command=lambda: self.brush_size(1))
        self.btn_size_plus.pack(side="left")
        self.lbl_size = ttk.Label(self.brush_box, text="", width=6)
        self.lbl_size.pack(side="left", padx=(8, 0))
        # v0.37.36 (design review): Undo fix / Reset page on a line of their own at the foot of the card; Show before and Why? are about seeing the
        # page, so they sit beside Slider / Side by side over the picture
        self._undo_box = ttk.Frame(bar2, padding=(12, 0, 12, 10))
        self._undo_box.pack(side="bottom", fill="x")
        ttk.Separator(self._undo_box, orient="horizontal").grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 8))
        self._undo_box.columnconfigure(0, weight=1, uniform="undo")
        self._undo_box.columnconfigure(1, weight=1, uniform="undo")
        g_undo = self._undo_box
        self.btn_fix = tool_button(g_page, "fix_stain", FIX_OFF_TEXT, self.toggle_fix_mode, self.var_fix, self._icons)
        self.btn_specks = tool_button(g_page, "specks", SPECKS_OFF_TEXT, self.toggle_specks_mode, self.var_specks, self._icons)
        self.btn_repair = tool_button(g_page, "repair", REPAIR_OFF_TEXT, self.toggle_repair_mode, self.var_repair, self._icons)
        self.btn_tape = tool_button(g_page, "tape", TAPE_OFF_TEXT, self.toggle_tape_mode, self.var_tape, self._icons)
        self.btn_pen = tool_button(g_page, "pen", PEN_OFF_TEXT, self.toggle_pen_mode, self.var_pen, self._icons)   # v0.37.37 (the card's row has it)
        self.var_pencil, self.var_eraser = tk.BooleanVar(value=False), tk.BooleanVar(value=False)
        self.btn_pencil = tool_button(g_page, "pencil", PENCIL_OFF_TEXT, self.toggle_pencil_mode, self.var_pencil, self._icons)
        self.btn_eraser = tool_button(g_page, "eraser", ERASER_OFF_TEXT, self.toggle_eraser_mode, self.var_eraser, self._icons)
        self.var_tint = tk.BooleanVar(value=False)
        self.btn_tint = tool_button(g_page, "fix_stain", TINT_OFF_TEXT, self.toggle_tint_mode, self.var_tint, self._icons)   # (not shown: the card's row has it)
        self.btn_text = tool_button(g_text, "clean_text", TEXT_OFF_TEXT, self.toggle_text_mode, self.var_text, self._icons)
        self.btn_redraw = tool_button(g_text, "redraw", REDRAW_OFF_TEXT, self.toggle_redraw_mode, self.var_redraw, self._icons)
        self.btn_bold = tool_button(g_text, "clean_text", BOLD_OFF_TEXT, self.toggle_bold_mode, self.var_bold, self._icons)   # (not shown: the row under the toolbar has it)
        self.btn_colour = tool_button(g_col, "colour", COLOUR_OFF_TEXT, self.toggle_colour_mode, self.var_colour, self._icons)
        self.btn_recover = tool_button(g_col, "recover", RECOVER_OFF_TEXT, self.toggle_recover_mode, self.var_recover, self._icons)
        self.btn_keepcol = tool_button(g_col, "keepcol", KEEPCOL_OFF_TEXT, self.toggle_keepcol_mode, self.var_keepcol, self._icons)
        self.btn_dots = tool_button(g_col, "whitedot", DOTS_OFF_TEXT, self.toggle_dots_mode, self.var_dots, self._icons)
        self.btn_black = tool_button(g_col, "blackpoint", BLACK_OFF_TEXT, self.toggle_black_mode, self.var_black, self._icons)
        self.btn_trim = icon_button(g_shape, "trim", "Trim / rotate...", self.open_trim_rotate, self._icons, px=26)
        self.btn_keep = tool_button(g_undo_old, "reset", KEEP_OFF_TEXT, self.toggle_keep_mode, self.var_keep, self._icons)
        tunable_keys = (("fix", self.btn_fix), ("tape", self.btn_tape), ("text", self.btn_text), ("redraw", self.btn_redraw), ("colour", self.btn_colour),
                        ("recover", self.btn_recover), ("keepcol", self.btn_keepcol), ("black", self.btn_black), ("dots", self.btn_dots),
                        ("trim", self.btn_trim))
        tunable = {b for _k, b in tunable_keys}
        for b_, t in ((self.btn_fix, "Fix stain on art (X): drag a box round a stain on art"),
                      (self.btn_text, "Clean text box (T): drag a box round smudged lettering"),
                      (self.btn_keep, "Revert (R): drag a box to undo a hand fix there, or to show the original scan again"),
                      (self.btn_tape, "Remove tape smudge (G): drag a box just round a tape smudge; it is rebuilt from the clean art or paper around it"),
                      (self.btn_dots, "Fill white dots: drag a box; tiny stray white dots inside coloured print are filled with the colour around them"),
                      (self.btn_colour, "Strengthen colour (C): drag a box round pale colour; it is made clearly stronger (see the Strength slider)"),
                      (self.btn_recover, "Recover faded colour (E): drag a box round a washed-out area; its colour is raised toward the same colour elsewhere on the page"),
                      (self.btn_keepcol, "Keep colour (N): drag a box round a dark area that turned black but should keep its colour (a navy jacket)"),
                      (self.btn_black, "Set true black (P): click a spot that should be pure black (a grey black is deepened; a dark blue / purple / brown ink is turned black)"),
                      (self.btn_trim, "Trim / rotate (M): cut a strip off the left, top, right or bottom (or add paper), turn the page 90 degrees, or straighten it. "
                                     "Shift+M: put this page's trim / rotate, page type, colour choices and whole-page contrast / light on the similar pages of the book"),
                      (self.btn_specks, "Spots (D or H): dust specks are removed and white dots / gaps in colour take that colour"),
                      (self.btn_repair, "Repair tear / crease (B): paint along the damage to fill it in from its surroundings"),
                      (self.btn_pencil, "Pencil (I): Alt + click to take a colour from the page, then paint spots in; Texture (U) copies the printing dots too"),
                      (self.btn_eraser, "Eraser (O): rub smudges and marks on the paper back to the paper colour (black lines and printed colour are kept)"),
                      (self.btn_redraw, "Redraw lettering (W): type the words of a damaged caption; missing letters are redrawn from the page's own letters")):
            hover_text(b_, lambda s, t=t: self.status.configure(text=s), t + (TUNE_TIP if b_ in tunable else ""), tip=True)
        for key_, b_ in tunable_keys:
            self._bind_tuning(key_, b_)
        self.btn_undo = ttk.Button(g_undo, text="Undo fix (Z)", command=self.undo_fix)
        self.btn_redo = ttk.Button(g_undo, text="Redo (Ctrl+Y)", command=self.redo_fix)      # v0.37.61
        hover_text(self.btn_redo, lambda s, t=None: self.status.configure(text=s), "Redo (Ctrl + Y): put the fix that Undo just took off back on. A new fix or another change ends it.", tip=True)
        self.btn_full = ttk.Button(g_undo, text="Reset page", command=self.full_reset)
        hover_text(self.btn_full, lambda s, t=None: self.status.configure(text=s),
                   "Reset page: take every hand fix and every step / strength change off this page and show it as first cleaned. "
                   "Undo (Z) brings it all back.", tip=True)
        self.btn_peek = ttk.Button(self._view_box, text="Before", command=self.peek_before, padding=(6, 1))
        hover_text(self.btn_peek, lambda s, t=None: self.status.configure(text=s), "Before (V): switch between this page before your last fix and as it is now.", tip=True)
        self.why_mode, self.var_why = False, tk.BooleanVar(value=False)       # v0.37.31: 'Why did it do that?'
        self.btn_why = ttk.Checkbutton(self._view_box, text="Why?", style="Toolbutton", variable=self.var_why, command=self.toggle_why, padding=(6, 1))
        hover_text(self.btn_why, lambda s, t=None: self.status.configure(text=s), WHY_HINT, tip=True)
        for i_, b_ in enumerate((self.btn_undo, self.btn_redo)):
            b_.grid(row=1, column=i_, sticky="ew", padx=(0 if i_ == 0 else 3, 0))
        self.btn_restart = ttk.Button(g_undo, text="Re-clean from original", command=self.process_one, padding=(1, 5), width=1)   # v0.37.53: in sight also while a run is paused
        self.btn_full.grid(row=2, column=0, sticky="ew", pady=(3, 0))
        self.btn_restart.grid(row=2, column=1, sticky="ew", padx=(3, 0), pady=(3, 0))
        hover_text(self.btn_restart, lambda s, t=None: self.status.configure(text=s),
                   "Re-clean: start this page again from the original scan, with the present settings. Its hand fixes are taken off; Undo (Z) puts them back.", tip=True)
        # v0.37.42 ('In the fix tools I need a selector option. When I zoom in on the picture, I can't move it around without enacting a
        # cleaning'): Move (H) over the picture, always there - on, dragging only moves the picture and no tool works on it
        self.var_look = tk.BooleanVar(value=False)
        self.btn_look = ttk.Checkbutton(self._view_box, text="Move  (H)", style="Toolbutton", variable=self.var_look,
                                        command=self._look_clicked, padding=(6, 1))
        hover_text(self.btn_look, lambda s, t=None: self.status.configure(text=s), LOOK_HINT, tip=True)
        self.var_mark.trace_add("write", lambda *a: self.var_look.set(self.var_mark.get() == "move"))
        self.btn_look.pack(side="left", padx=(10, 0))
        self.btn_peek.pack(side="left", padx=(4, 0))
        self.btn_why.pack(side="left", padx=(4, 0))
        self.lbl_nomode = ttk.Label(self.mark_box, text="Just click the spot on the page", foreground=MUTED)   # v0.37.36: True black / Trim
        self._card_layout(not CARD_TALL)
        self.brush_row = ttk.Frame(bar2, padding=(12, 0, 12, 10))        # v0.36.74: a line of its own under the tools while a brush is on (v0.37.1: in the card)
        ttk.Separator(self.brush_row, orient="horizontal").pack(side="top", fill="x", pady=(0, 8))
        self.brush_row.bind("<Configure>", lambda e: self.lbl_tool_hint.configure(
            wraplength=max(240, e.width - 30) if self._card_wide is not False else HINT_WRAP_TALL), add="+")   # (v0.37.27: the tall card - a fixed width, or it held the column wide)
        self.sub_box = ttk.Frame(card)                                 # v0.36.83: the tools of the group that is on (v0.37.36: right under the
        #                                                                   groups - pick a group, then a tool, then how to select, then how much)
        self.lbl_group = ttk.Label(self.sub_box, text="", foreground=MUTED, width=8, anchor="e")
        # (v0.37.1: the group's tools three to a line, one width - placed by _sub_layout)
        for c_ in (1, 2, 3):
            self.sub_box.columnconfigure(c_, uniform="sub")
        self.var_sub = tk.StringVar(value="")
        self.sub_btns = []
        self.tone_box = ttk.Frame(self.brush_row)                      # v0.36.83: Contrast / light
        self.lbl_con, self.lbl_light = {}, {}
        tone_a = ttk.Frame(self.tone_box)
        tone_a.pack(anchor="w")
        for r_, (key_, title_) in enumerate((("contrast", "Contrast"), ("light", "Light"))):   # (v0.37.1: one under the other, lined up)
            ttk.Label(tone_a, text=title_, foreground=MUTED).grid(row=r_, column=0, sticky="w", padx=(0, 8), pady=(0 if r_ == 0 else 4, 0))
            ttk.Button(tone_a, text="\u2212", width=3, command=lambda k=key_: self.step_tone(k, -1)).grid(row=r_, column=1, pady=(0 if r_ == 0 else 4, 0))
            lb_ = ttk.Label(tone_a, text="0", width=4, anchor="center")
            lb_.grid(row=r_, column=2, padx=4, pady=(0 if r_ == 0 else 4, 0))
            (self.lbl_con if key_ == "contrast" else self.lbl_light)["v"] = lb_
            ttk.Button(tone_a, text="+", width=3, command=lambda k=key_: self.step_tone(k, 1)).grid(row=r_, column=3, pady=(0 if r_ == 0 else 4, 0))
        ttk.Button(self.tone_box, text="Apply to whole page", command=lambda: self.tone_marked(whole=True), padding=(8, 1)).pack(anchor="w", pady=(6, 0))
        self.pencil_box = ttk.Frame(self.brush_row)                    # the pencil's colour and Flat / Texture
        pen_a, pen_b = ttk.Frame(self.pencil_box), ttk.Frame(self.pencil_box)   # (v0.37.2: two short lines - the colour and how to pick it;
        pen_c = pen_a                                                          #  Flat / Texture)
        pen_h = ttk.Frame(self.pencil_box)                                     # (v0.37.27: Hex on a line of its own - the tall card is narrow)
        pen_a.pack(anchor="w")
        pen_h.pack(anchor="w", pady=(6, 0))
        pen_b.pack(anchor="w", pady=(6, 0))
        self.swatch = tk.Label(pen_a, width=3, bg=VIEW_BG, relief="solid", bd=1)
        self.swatch.pack(side="left")
        self.lbl_pencil = ttk.Label(pen_a, text="none yet", foreground=MUTED, width=8)
        self.lbl_pencil.pack(side="left", padx=(6, 6))
        ttk.Button(pen_c, text="Pick  (Alt + click)", command=self.start_pick, padding=(6, 1)).pack(side="left")
        ttk.Button(pen_h, text="Paper", command=self.pencil_paper, padding=(6, 1)).pack(side="left", padx=(0, 10))
        ttk.Label(pen_h, text="Hex", foreground=MUTED).pack(side="left", padx=(0, 4))   # v0.37.22 ('entering/pasting a hex color code (#RRGGBB / RRGGBB,
        self.var_hex = tk.StringVar(value="")                                               #  validated and normalized with a live swatch')
        self.ent_hex = tk.Entry(pen_h, textvariable=self.var_hex, width=9, bg=PANEL, fg=FG, insertbackground=FG, relief="solid", bd=1,
                                highlightthickness=1, highlightbackground=CARD_EDGE, highlightcolor=CARD_EDGE)
        self.ent_hex.pack(side="left")
        self.ent_hex.bind("<KeyRelease>", lambda e: self._hex_typed(final=False), add="+")
        self.ent_hex.bind("<Return>", lambda e: (self._hex_typed(final=True), self.pane_c.focus_set(), "break")[2], add="+")
        self.ent_hex.bind("<FocusOut>", lambda e: self._hex_typed(final=True), add="+")
        self.ent_hex.bind("<<Paste>>", lambda e: self.after(10, lambda: self._hex_typed(final=True)), add="+")
        hover_text(self.ent_hex, lambda s: self.status.configure(text=s),
                   "Type or paste a colour as #RRGGBB or RRGGBB (Enter). The pencil paints with it; Pick or Alt + click takes one from the page.", tip=True)
        self.var_tex = tk.BooleanVar(value=False)
        ttk.Radiobutton(pen_b, text="Flat colour", value=False, variable=self.var_tex, command=self._tex_changed).pack(side="left")
        ttk.Radiobutton(pen_b, text="Texture  (U)", value=True, variable=self.var_tex, command=self._tex_changed).pack(side="left", padx=(14, 0))
        # v0.37.60 ('I would prefer a picker box like we use for color'): Remove tint's colour, chosen as Add colour's is
        # v0.37.62: protected areas, above the tool's own controls
        self._area_shown = self._area_id = self._area_want = self._area_at = self._area_job = None
        self._area_cache = {}                                             # (used by the pool's one thread only)
        self._area_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        self.protect_box = ttk.Frame(self.brush_row)
        self.lbl_protect = ttk.Label(self.protect_box, text="Protected areas: none", foreground=MUTED, font=("Segoe UI", 9))
        self.lbl_protect.grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 3))
        self.btn_protect = ttk.Button(self.protect_box, text="Protect an area", command=self.toggle_protect_mode, padding=(6, 1), width=16)
        self.btn_protect.grid(row=1, column=0, sticky="w")
        self.btn_unprotect = ttk.Button(self.protect_box, text="Clear", command=self.clear_protect, padding=(6, 1), width=7)
        self.btn_unprotect.grid(row=1, column=1, sticky="w", padx=(4, 0))
        hover_text(self.btn_protect, lambda s: self.status.configure(text=s), PROTECT_HINT, tip=True)
        hover_text(self.btn_unprotect, lambda s: self.status.configure(text=s), "Clear: nothing on this page is protected any more. Fixes already made stay as they are.", tip=True)
        self.protect_box.pack(side="top", anchor="w", pady=(0, 8))
        self.tint_box = ttk.Frame(self.brush_row)
        tin_a, tin_h, tin_m = (ttk.Frame(self.tint_box) for _i in range(3))
        for i_, w_ in enumerate((tin_a, tin_h, tin_m)):
            w_.pack(anchor="w", pady=(0 if i_ == 0 else 6, 0))
        self.tint_swatch = tk.Label(tin_a, width=3, bg=VIEW_BG, relief="solid", bd=1)
        self.tint_swatch.pack(side="left")
        self.lbl_tint = ttk.Label(tin_a, text="auto", foreground=MUTED, width=8)
        self.lbl_tint.pack(side="left", padx=(6, 6))
        ttk.Button(tin_a, text="Pick  (Alt + click)", command=self.start_pick, padding=(6, 1)).pack(side="left")
        ttk.Label(tin_h, text="Hex", foreground=MUTED).pack(side="left", padx=(0, 4))
        self.var_tint_hex = tk.StringVar(value="")
        self.ent_tint = tk.Entry(tin_h, textvariable=self.var_tint_hex, width=9, bg=PANEL, fg=FG, insertbackground=FG, relief="solid", bd=1,
                                 highlightthickness=1, highlightbackground=CARD_EDGE, highlightcolor=CARD_EDGE)
        self.ent_tint.pack(side="left")
        self.ent_tint.bind("<KeyRelease>", lambda e: self._tint_typed(final=False), add="+")
        self.ent_tint.bind("<Return>", lambda e: (self._tint_typed(final=True), self.pane_c.focus_set(), "break")[2], add="+")
        self.ent_tint.bind("<FocusOut>", lambda e: self._tint_typed(final=True), add="+")
        self.ent_tint.bind("<<Paste>>", lambda e: self.after(10, lambda: self._tint_typed(final=True)), add="+")
        hover_text(self.ent_tint, lambda s: self.status.configure(text=s), "Empty: the tint that covers most of your mark is taken out. Or type or paste a colour as #RRGGBB (Enter); Pick or Alt + click takes one from the page.", tip=True)
        self._recent_rows, self._recent_drawn = [], []              # v0.37.63: recent colours, in Remove tint and in Add colour
        for home_ in (self.tint_box, self.pencil_box):
            box_ = ttk.Frame(home_)
            ttk.Label(box_, text="Recent", foreground=MUTED).pack(side="left", padx=(0, 6))
            cells_ = []
            for _k in range(RECENT_COLOURS):
                c_ = tk.Label(box_, width=2, bg=VIEW_BG, relief="solid", bd=1, cursor="hand2")
                c_.hex_ = "#000000"
                c_.bind("<Button-1>", lambda e, c=c_: self._take_recent(c.hex_))
                hover_text(c_, lambda s: self.status.configure(text=s), "A colour used in this book: click to use it again.", tip=True)
                cells_.append(c_)
            self._recent_rows.append((box_, cells_))
        self.var_tint_back = tk.BooleanVar(value=False)
        ttk.Radiobutton(tin_m, text="Take out", value=False, variable=self.var_tint_back).pack(side="left")
        rb_ = ttk.Radiobutton(tin_m, text="Put back", value=True, variable=self.var_tint_back)
        rb_.pack(side="left", padx=(14, 0))
        hover_text(rb_, lambda s: self.status.configure(text=s), "Put back: mark where Remove tint took too much; the page is as before there, printing dots and all.", tip=True)
        self.var_tint_strong = tk.BooleanVar(value=True)
        self.chk_strong = ttk.Checkbutton(self.tint_box, text="Keep strong colour", variable=self.var_tint_strong)
        self.chk_strong.pack(anchor="w", pady=(6, 0))
        hover_text(self.chk_strong, lambda s: self.status.configure(text=s), "On: printed colour clearly stronger than the tint stays (a yellow title). Off: all of that colour goes.", tip=True)
        tin_w = ttk.Frame(self.tint_box)
        tin_w.pack(anchor="w", pady=(6, 0))
        ttk.Button(tin_w, text="Apply to whole page", command=lambda: self.tint_marked(None), padding=(6, 1)).pack(side="left")
        self.btn_tint_more = ttk.Button(tin_w, text="Similar pages...", command=self.tint_similar, padding=(6, 1))
        self.btn_tint_more.pack(side="left", padx=(4, 0))
        hover_text(self.btn_tint_more, lambda s: self.status.configure(text=s), "Similar pages: take the same tint out of other pages of this book. You see the pages and tick them first; each can undo it.", tip=True)
        self.var_guard = tk.BooleanVar(value=True)
        self.chk_guard = ttk.Checkbutton(self.brush_row, text="Leave black lines alone", variable=self.var_guard)
        hover_text(self.chk_guard, lambda s: self.status.configure(text=s),
                   "On: black linework under the pencil or eraser is kept (the eraser also keeps printed colour). Off: the brush paints over everything.", tip=True)
        self.recover_box = ttk.Frame(self._old_tools)                  # (v0.36.83: not shown; the toolbar's Strength sets it)                              # strength, shown only while Recover faded colour is on
        ttk.Label(self.recover_box, text="Strength:  Subtle", foreground=MUTED).pack(side="left", padx=(0, 6))
        self.var_recover_strength = tk.DoubleVar(value=RECOVER_DEFAULT)
        ttk.Scale(self.recover_box, from_=STRENGTH_MIN, to=STRENGTH_MAX, variable=self.var_recover_strength, length=120).pack(side="left")
        ttk.Label(self.recover_box, text="Strong", foreground=MUTED).pack(side="left", padx=(6, 0))
        self.lbl_tool_hint = ttk.Label(self.brush_row, foreground=MUTED, text="", wraplength=520)   # what the tool that is on does (v0.36.83: in the row under the tools)
        try:
            self._tools_head_text()                                     # v0.36.85: the header of the fix tools
        except Exception:
            self.btn_tools.configure(text="Fix tools")
        self.strip = ThumbStrip(self._spare, self._goto_page, self._strip_hover, on_select=self._strip_select)   # (v0.36.95: not shown; the belts show the pages)
        self.thumbs = ThumbMaker()
        self.thumbs.start()
        self._strip_after = None
        # v0.36.94 ('this is a huge improvement'): the row in three groups - MOVE AROUND | THIS PAGE | WHOLE BOOK - under a progress line. Buttons used rarely are
        # in the ... menu (their old widgets stay, unshown, in self._spare: the keys and the window check still use them).
        bottom = ttk.Frame(self._spare, padding=(8, 4, 8, 8))                # (v0.36.95: not shown; its buttons moved to the line)
        prow = ttk.Frame(bottom)
        prow.pack(fill="x")
        self.prog = tk.Canvas(prow, height=6, bg=BG, highlightthickness=0, bd=0)
        self.prog.pack(side="left", fill="x", expand=True, padx=(0, 10), pady=4)
        self.prog.bind("<Configure>", lambda e: self._draw_progress())
        self.lbl_counts = ttk.Label(prow, text="", foreground=MUTED)
        self.lbl_counts.pack(side="right")
        bar = ttk.Frame(bottom)
        bar.pack(fill="x", pady=(4, 0))

        def group(title, side="left"):
            fr = ttk.Frame(bar)
            fr.pack(side=side, padx=(0, 0) if side == "left" else (0, 0))
            lab = ttk.Label(fr, text=title, foreground=MUTED, font=("Segoe UI", 8))
            lab.pack(anchor="w" if side == "left" else "e")
            row = ttk.Frame(fr)
            row.pack(anchor="w" if side == "left" else "e")
            return row, lab

        g_move, _l = group("MOVE AROUND")
        self.btn_back = icon_button(self._nav_row, "next", "Push to Completed  (Enter)", self.accept, self._icons, px=22, show_text=PUSH_DONE_TEXT)
        self.lbl_pos = ttk.Label(g_move, text="", padding=(10, 0), width=16, anchor="center")
        self.btn_next = icon_button(self._nav_row, "back", "Return to Queue", self.pull_queue, self._icons, px=22, show_text=PULL_QUEUE_TEXT)
        self.btn_next.configure(compound="left", width=1, padding=(6, 5))   # (width 1: the row decides - half the picture each; v0.37.36: the page
        self.btn_back.configure(compound="right", width=1, padding=(6, 5))  #  belt - both pull a page onto the picture, only Push to Completed saves)
        self.btn_next.grid(row=0, column=0, sticky="ew", padx=(0, 4))
        self.btn_back.grid(row=0, column=1, sticky="ew", padx=(4, 0))
        self.btn_first = icon_button(self._spare, "first", "|\u25c0\u25c0", self.go_first, self._icons, px=26)      # (Home / End keys; not shown)
        self.btn_last = icon_button(self._spare, "last", "\u25b6\u25b6|", self.go_last, self._icons, px=26)
        hover_text(self.btn_first, lambda s: self.status.configure(text=s), "First page  (Home)", tip=True)
        hover_text(self.btn_last, lambda s: self.status.configure(text=s), "Last page  (End)", tip=True)
        hover_text(self.btn_back, lambda s: self.status.configure(text=s), "Push to Completed  (Enter): save this page as you see it and bring in the next "
                   "page waiting. On a page in NEEDS REVIEW it is your OK. To edit a saved page again, click it in COMPLETED (the Left arrow key brings back the last one saved).", tip=True)
        hover_text(self.btn_next, lambda s: self.status.configure(text=s), "Return to Queue  (Right arrow key): this page goes to QUEUE with everything done to it, "
                   "and the next page waiting comes in. Push to Completed (Enter) saves it instead. A click on a page in QUEUE brings that page in.", tip=True)
        self.btn_start = ttk.Button(g_move, text=START_TEXT, command=self.start_walk)
        self.review_var = tk.BooleanVar(value=False)
        sw = ttk.Frame(g_move)
        self.rb_all = ttk.Radiobutton(sw, text="All pages", style="Toolbutton", variable=self.review_var, value=False, command=self.toggle_review, padding=(10, 4))
        self.btn_review = ttk.Checkbutton(self.belt_done.extra, text="Flagged (0)", style="Toolbutton", variable=self.review_var, command=self.toggle_review, padding=(10, 3))
        self.rb_all.pack(side="left")
        # (v0.37.19: not shown - 'I did mean the pending but seemed redundant ... I think it can be removed'; NEEDS REVIEW shows the flagged
        #  pages in red and counts them in its title line)
        self.lbl_pos.pack(side="left")
        self.btn_start.pack(side="left", padx=(6, 0))
        sw.pack(side="left", padx=(12, 0))
        self._div_page = ttk.Separator(bar, orient="vertical")
        self._div_page.pack(side="left", fill="y", padx=14, pady=2)
        g_page, self.lbl_page_group = self._acts, ttk.Label(self._spare, text="THIS PAGE")   # v0.36.95: under the picture
        self._page_group = g_page                                           # (its buttons give way to a note while Finish remaining images runs)
        self.btn_accept = ttk.Button(g_page, text=SAVE_NEXT_TEXT, command=self.accept, style="Save.TButton")
        self.var_conv = tk.BooleanVar(value=False)                               # v0.36.71: for the page on screen (kept in job.conv); v0.36.94: in THIS PAGE
        self.btn_conv = ttk.Checkbutton(g_page, text=CONV_TEXT, variable=self.var_conv, command=self.toggle_conv)
        self.btn_one = ttk.Button(g_page, text="Re-clean", command=self.process_one, width=SLOT_W)
        self.btn_conv.configure(width=SLOT_W)                         # (v0.37.42: a tick box: its box takes the rest of the slot)
        self._slot_gap = [ttk.Label(g_page, text="", width=SLOT_W) for _i in range(1)]   # v0.37.42: an empty slot keeps the others in place
        # v0.37.36 (design review, the owner's choice): the two rows under the picture say what they act on, and the page's rare choices are one menu
        self.lbl_row_page = ttk.Label(g_page, text="THIS PAGE", foreground=MUTED, font=("Segoe UI", 8), width=13)
        self.lbl_row_book = ttk.Label(self._todo_row, text="WHOLE BOOK", foreground=MUTED, font=("Segoe UI", 8), width=13)
        # v0.37.53 ('The page drop-down should be expanded and placed in the box with the fix tools'): every choice of the Page menu is a button in FIX TOOLS
        self.page_box = ttk.Frame(self._bar2, padding=(12, 0, 12, 10))
        self.page_box.pack(side="bottom", fill="x", before=self._undo_box)      # (under Undo fix / Reset page)
        self._page_menu = PageButtons(self.page_box, hover=lambda s: self.status.configure(text=s))
        self._page_kind_menu = tk.Menu(self._page_menu.buttons[0], tearoff=0)
        self._page_menu.buttons[0].configure(menu=self._page_kind_menu)
        for i_, fn_ in ((1, lambda: self.open_colour_enrich()), (2, lambda: self.open_colour_match()), (4, lambda: self.open_test_sample()),
                        (5, lambda: self.apply_to_similar()), (6, lambda: self.find_damage()), (7, lambda: self.remove_ia()), (8, lambda: self.open_typing())):
            self._page_menu.buttons[i_].configure(command=fn_)
        # v0.37.23 #17: a page waiting for your OK gets Re-clean / Original in place of the usual buttons (v0.37.55: Approve is gone - it did just
        # what the green Push to Completed under the picture does: 'What is the difference between approve and push to completed?')
        self.btn_reclean = ttk.Button(g_page, text="Re-clean", command=self.process_one, width=SLOT_W)
        self.btn_original = ttk.Button(g_page, text="Original", command=self.original_page, width=SLOT_W)
        g_book = self._todo_row                                             # v0.37.23: under the picture (was on the TO DO belt)
        self.btn_more = ttk.Menubutton(g_book, text=MORE_MENU_TEXT, width=5)             # v0.37.36: 'More' says what it is (was \u22ef)
        self._more = tk.Menu(self.btn_more, tearoff=0)
        self.var_conv_all = tk.BooleanVar(value=False)                    # (v0.37.5: the belt button - every page of the issue on screen)
        self.var_conv_every = tk.BooleanVar(value=False)                  # (v0.37.5: the ... menu - every page of every issue)
        self._more.add_command(label="Before / after sheet of all pages   (A)", command=lambda: self.open_contact_sheet())
        self._more.add_checkbutton(label=CONV_EVERY_TEXT, variable=self.var_conv_every, command=self.toggle_conv_every)
        self._more.add_command(label="Save unsaved pages", command=lambda: self.finalize())
        self._more.add_separator()
        self._more.add_command(label="Save as book recipe...", command=lambda: self.save_recipe())      # v0.37.40
        self._more.add_command(label="Book recipes...", command=lambda: self.open_recipes())
        self._more.add_separator()
        self._more.add_command(label="Start over...", command=lambda: self.start_over(), foreground="#ff8a80", activeforeground="#ffb3ab")   # (v0.37.36: from the top bar)
        self.btn_more.configure(menu=self._more)
        self.lbl_run = ttk.Label(self.lbl_acts_run, text="", justify="right", foreground=MUTED)   # (v0.37.5: under the picture, beside Pause / Stop)
        self.lbl_run.pack(side="left", padx=(0, 14))
        self.btn_pause = ttk.Button(self.lbl_acts_run, text="Pause", command=self.pause_run, width=9)
        self.btn_stop = ttk.Button(self.lbl_acts_run, text="Stop", command=self.stop_run, style="Stop.TButton", width=8)
        self.btn_pause.pack(side="left")
        self.btn_stop.pack(side="left", padx=(8, 0))
        self.lbl_run.configure(font=("Segoe UI", 10))
        self.lbl_run.bind("<Enter>", lambda e: self.status.configure(text="Clean all: " + (getattr(self, "_run_rate", "") or "the time left shows after the first page is done")))
        self.lbl_run.bind("<Leave>", lambda e: self.status.configure(text=""))
        zoom = tk.Frame(about, bg=BG)                                            # v0.36.95: Page type on the summary line
        hover_text(self.btn_conv, lambda s: self.status.configure(text=s), "Convert only: this page is saved as its original (in the \"Save as\" file type), not cleaned. A cleaned version is kept in case you untick it.", tip=True)
        hover_text(self.btn_one, lambda s: self.status.configure(text=s), "Clean this page, or start it again from the original scan with the present settings (its hand fixes go; Undo puts them back). Also the pages picked with Ctrl / Shift + click.", tip=True)
        self._kind_var = tk.StringVar(value="auto")                              # v0.36.49: what kind of page this is (the program's guess, or the person's word)
        self.btn_kind = ttk.Menubutton(self._pc_btns, text="Page type: Automatic", padding=(8, 2))   # (v0.37.2: in THIS PAGE)
        self._kind_menu = tk.Menu(self.btn_kind, tearoff=0)
        for _k, _lab in cc.PAGE_KINDS.items():
            self._kind_menu.add_radiobutton(label=_lab, value=_k, variable=self._kind_var, command=lambda k=_k: self.set_page_kind(k))
            self._page_kind_menu.add_radiobutton(label=_lab, value=_k, variable=self._kind_var, command=lambda k=_k: self.set_page_kind(k))
        self.btn_kind.configure(menu=self._kind_menu)
        self.btn_kind.grid(row=0, column=0, sticky="w", padx=(0, 4))
        hover_text(self.btn_kind, lambda s: self.status.configure(text=s), "What kind of page this is. Automatic lets the program decide; choose another to tell it (this page only).", tip=True)
        zoom.pack(side="right", padx=(0, 12))                                  # not over the picture
        self.btn_all = ttk.Button(g_book, text=CLEAN_ALL_TEXT, command=self.clean_all_remaining, style="Book.TButton")   # v0.36.92: the main button
        #                                                                         (v0.37.36: blue - only Push to Completed is green)
        self.btn_clean_issue = ttk.Button(g_book, text=CLEAN_ISSUE_TEXT, command=self.clean_issue)      # v0.37.52: shown when 2 or more issues are open
        self.btn_final = ttk.Button(self._spare, text=FINAL_TEXT, command=self.finalize)      # (v0.36.94: in the ... menu)
        self.var_auto = tk.BooleanVar(value=False)                               # off at every start
        self.btn_auto = ttk.Checkbutton(self._spare, text=FINAL_AUTO_TEXT, variable=self.var_auto)
        self.btn_conv_all = ttk.Checkbutton(g_book, text=CONV_ALL_TEXT, variable=self.var_conv_all, command=self.toggle_conv_issue, style="Toolbutton",
                                            padding=(10, 4))                 # v0.37.0: 'Add the select all to convert back to an action button' (on the TO DO belt)
        self.btn_conv_every = ttk.Checkbutton(g_book, text=CONV_ALL_TEXT, variable=self.var_conv_every, command=self.toggle_conv_every,
                                              style="Toolbutton", padding=(10, 4))   # v0.37.12 ('a Convert All option to convert everything in the entire queue')
        hover_text(self.btn_conv_every, lambda s: self.status.configure(text=s),
                   "Convert all: every page still waiting, in every issue open, is saved as the original (only the file type changes). Pages already cleaned or converted are left alone.", tip=True)
        self._pack_book()
        for b_, t_ in ((self.btn_start, "Next unsaved: go to the next page not saved yet (it is cleaned for you to look at). Enter saves the page on screen and goes on."),
                       (self.btn_all, "Clean all: the Convert only pages are saved first, then every other page not saved yet is cleaned and saved, in every book open, without stopping (Stop processing stops it)."),
                       (self.btn_clean_issue, "Clean issue: clean and save every page of the issue on screen that is not saved yet. The other issues wait. On a converted issue it asks first."),
                       (self.btn_final, "Save unsaved pages: save every page that is cleaned (or ticked Convert only) but not in the output folder as it is now."),
                       (self.btn_auto, "Finalize when done: save by itself as soon as Process images has finished."),
                       (self.btn_conv_all, "Convert: every page still waiting here is saved as the original; nothing is cleaned. When all are done already it asks before changing any."),
                       (self.btn_more, "More: before / after sheet of all pages (A), keep all as originals, save unsaved pages, start over."),
                       (self.btn_pause, "Pause: stop after the page being cleaned. Resume carries on where it stopped."),
                       (self.btn_stop, "Stop: end the run. Pages already saved stay saved; Clean all carries on later.")):
            hover_text(b_, lambda s: self.status.configure(text=s), t_, tip=True)
        self.btn_sheet = ttk.Button(self._spare, text=SHEET_BUTTON_TEXT, command=self.open_contact_sheet)       # (v0.36.94: in the ... menu, key A)
        hover_text(self.btn_sheet, lambda s: self.status.configure(text=s), SHEET_BUTTON_TIP, tip=True)
        self.status = ttk.Label(self, text=ZOOM_HINT,
                                anchor="w", padding=(8, 2), foreground=MUTED)
        self.status.pack(fill="x", side="bottom")
        # v0.37.2 (design review: 'with a tool open the step list disappears off the bottom'): the status line, the step list and the line above it are
        # packed from the bottom BEFORE the line of pictures, so they keep their height; a tall FIX TOOLS card squeezes the belts instead
        self.status.pack_configure(before=self._line)
        self._divider.configure(height=0, bg=BG)                       # (v0.37.6: not shown - the step list is beside the picture now)

    # -- v0.36.71: pages wait until you say so. Process cleans them (the result is kept in a temporary folder), Finalize saves them
    def _page(self):
        return self.jobs[self.idx] if 0 <= self.idx < len(self.jobs) else None

    def _convert_blocks(self, quiet=False):
        """True while the page on screen is set to Convert only: nothing that changes a page may run on it (the reason goes in the status line)."""
        job = self._page()
        if job is None or not job.conv:
            return False
        if not quiet:
            self.status.configure(text="This page is set to Convert only, so it is not changed. Untick \"%s\" (under the picture) to clean or fix it." % CONV_TEXT)
        return True

    def _fix_converted(self, then):
        """v0.37.59: a fix tool (`then`: its name, or what to do when the page is ready) on a page that is converted, not cleaned. True: the page is being
        opened for it. Converting and cleaning are the automatic part; the fix tools work on whatever picture is there after it."""
        job = self._page()
        if job is None or not job.conv or getattr(self, "_finished", False):
            return False
        if self.auto_accept or self._conv_locked() or self._saving(job):
            self.status.configure(text="This page is still being converted. The fix tools can be used on it as soon as its file is written.")
            return True
        if job.edits or job.baked:                                    # a cleaned version with fixes of its own is kept under it
            if not job.raw:
                self.status.configure(text="This page also has a cleaned version with your fixes. Untick \"%s\" (under the picture) to go on with that one." % CONV_TEXT)
                return True
        self._tools_off()
        job.raw, job.conv, job.conv_asked = True, False, False
        job.state, job.error, job.resave, job.resave_asked = "saved", None, False, False
        job.preset, job.overrides, job.steps, job.opts, job.step_undo, job.reset_snap = None, {}, None, None, [], None
        job.want_sig, job.generation, job.kept = job_sig(job), -1, None
        job.clean = job.base = None
        if not job.edits:
            job.saved_sig = self._edit_sig(job)
        self._shown = job
        self._sync_counts()
        self._prepare_tools(then)
        return True

    def _unraw(self, job):
        """v0.37.59: a converted page that was opened for the fix tools and has no fix on it is just a converted page again."""
        if job is None or not getattr(job, "raw", False) or job.edits or job.baked:
            return
        job.raw, job.conv, job.state = False, True, "pending"
        job.clean = job.base = job.ref = job._ref_img = job.thumb_clean = job.kept = None
        job.history, job.report, job.base_report, job.saved_sig = [], {}, {}, None
        job.want_sig, job.generation, job.stage_gone = job_sig(job), -1, False
        self._persist_edits(job)

    def _raw_blocks(self, quiet=False):
        """v0.37.59: True on a converted page with fixes: the automatic steps and settings do not touch it."""
        job = self._page()
        if job is None or not getattr(job, "raw", False):
            return False
        if not quiet:
            self.status.configure(text="This page is converted, not cleaned: only your fixes are on it. Re-clean runs the automatic cleaning on the original.")
        return True

    def _done_title(self):
        job = self._page()
        return "CONVERTED + YOUR FIXES" if job is not None and getattr(job, "raw", False) else "CLEANED"

    def _fresh_work(self):
        """A new, empty place for processed pages. The old one goes once nothing is being read from it any more."""
        old, fh = self._work, self._work_fh
        self._work = Path(tempfile.mkdtemp(prefix=WORK_PREFIX))
        self._work_fh = open(self._work / WORK_LOCK, "w")
        if old is not None:
            self._drop_work(old, fh)

    def _drop_work(self, old, fh):
        if self.saver.pending():
            self.after(500, lambda: self._drop_work(old, fh))
            return
        drop_work(old, fh)

    def _dst(self, job):
        """The page's working copy: how it came out of the cleaning and your fixes (exact). Finalize makes the saved page (_out) from it."""
        if self._work is None:
            self._fresh_work()
        return self._work / (job.work + ".png")

    def _out(self, job):
        """The page's file in the output folder. (v0.37.51: worked out once per page, folder and file type.)"""
        fmt = getattr(self, "_fmt_now", None) or self.fmt.get()
        c = getattr(job, "_out_was", None)
        if c is None or c[0] is not job.rel or c[1] is not self.out_dir or c[2] != fmt:
            c = job._out_was = (job.rel, self.out_dir, fmt, cc._out_path(job.rel, self.out_dir, fmt))
        return c[3]

    def _final_key(self, job):
        """What Finalize would write for this page now, or None when it is not ready (neither processed nor ticked). Compared with job.final it tells whether the saved file is up to date."""
        fmt = getattr(self, "_fmt_now", None) or self.fmt.get()
        if job.conv or (getattr(job, "raw", False) and not job.edits and not job.baked):
            return ("converted", str(self._out(job)), fmt)
        if job.state != "saved":
            return None
        return ("cleaned", str(self._out(job)), fmt, job.stage_ver, getattr(self, "canvas_era", "off"))

    def _due(self, job):
        """Ready, and not in the output folder as it is now."""
        key = self._final_key(job)
        return key is not None and (key != job.final or (not job.conv and (self._changed_since_save(job) or job.resave)))

    def _unready(self):
        """Pages that are neither processed (or being processed) nor ticked Convert only."""
        return [j for j in self.jobs if not j.conv and j.state != "saved" and not j.resave]

    def _unfinal(self):
        """Pages with work in them (cleaned, or cleaned and fixed) that is not in the output folder."""
        return [j for j in self.jobs if not j.conv and j.state == "saved" and self._due(j)]

    @staticmethod
    def _there_note(pages):
        """`pages`: [(original, output file)]. v0.36.70: a copy of any file type counts, because saving the page replaces it."""
        n = sum(1 for src, dst in pages if dst.exists() or cc.old_copies(src, dst))
        return "%d page(s) already have a saved copy there. It will be REPLACED, whatever its file type." % n if n else ""

    def _mark(self, job):
        """The word under the page's thumbnail."""
        if self._final_key(job) is not None and not self._due(job):
            return "Saved"
        if job.conv:
            return "Convert"
        if job.resave:
            return "Processing"
        if job.state == "saved":
            return "Check" if needs_check(job) else "Cleaned"
        return "Failed" if job.state == "skipped" else "Waiting"

    def _busy_now(self):
        """Process or Finalize is running: the tick boxes wait."""
        return bool(self.auto_accept or self._finalizing)

    def _sync_counts(self):
        """The bottom row: how many pages wait, how many are ticked, and which of the two big buttons can be clicked."""
        try:
            self._sync_issues_button()                                 # (v0.37.7: Issues (n) in the top bar)
        except Exception:
            pass
        n, conv = len(self.jobs), sum(1 for j in self.jobs if j.conv)
        for j in self.jobs:
            j.mark = self._mark(j)
        if self.auto_accept or getattr(self, "_page_live_was", False):     # v0.37.53: the page choices in FIX TOOLS follow a run's start and end
            self._page_live_was = bool(self.auto_accept)
            if self.auto_accept:
                self._page_menu_live()
            else:
                self._set_fix_buttons()
        left = len(self._left_to_clean())
        to_finish = left + sum(1 for j in self.jobs if j.conv and self._due(j) and not self._saving(j))   # v0.36.92: the Convert only pages count too
        if self.auto_accept:
            self.btn_all.configure(text=STOP_BATCH_TEXT, state="normal")
        else:
            self.btn_all.configure(text=CLEAN_ALL_TEXT, state="normal" if to_finish and not self._finalizing else "disabled")
        self.btn_start.configure(text="Next unsaved page" if self.walk else START_TEXT,
                                 state="normal" if n and not self._busy_now() and (left or any(j.conv and self._due(j) for j in self.jobs)) else "disabled")
        due = any(self._due(j) for j in self.jobs) or bool(self._unready())
        self.btn_final.configure(state="normal" if n and due and not self._busy_now() else "disabled")
        issue = self._issue_jobs()
        self.var_conv_all.set(bool(issue) and all(j.conv for j in issue))
        self.var_conv_every.set(bool(n) and conv == n)
        self.btn_conv_every.configure(state="normal" if n and not self._busy_now() else "disabled")
        mine = {id(j) for j in issue}
        self.btn_clean_issue.configure(state="normal" if not self._busy_now() and (any(id(j) in mine for j in self._left_to_clean()) or any(
            j.conv and not self._saving(j) for j in issue)) else "disabled")   # (v0.37.66: a converted issue too: it asks)
        self._pack_book()                                         # (v0.37.12: Convert all shows beside Convert issue when 2 or more issues are open)
        self.btn_conv_all.configure(text=CONV_ISSUE_TEXT if self._many_issues() else CONV_ALL_TEXT,   # (v0.37.5: one issue open - just 'Convert all')                 # (v0.37.2: no '(3 of 8)' - the ticked pages show on the belt)
                                    state="normal" if n and not self._busy_now() else "disabled")   # (v0.37.0: on the TO DO belt: short unless only some pages are ticked)
        try:                                                     # v0.36.94: the ... menu, the progress line and the running group
            busy = "normal" if n and not self._busy_now() else "disabled"
            self._more.entryconfigure(0, state="normal" if n else "disabled")
            self._more.entryconfigure(1, label=CONV_EVERY_TEXT if self._many_issues() else CONV_ALL_TEXT, state=busy)
            self._more.entryconfigure(2, state="normal" if n and due and not self._busy_now() else "disabled")
            self._more.entryconfigure(4, state=busy)
            self.btn_more.configure(state="normal" if n else "disabled")
            self._pack_book()
            self._draw_progress()
        except Exception:
            pass

    def _working(self):
        """Pages are being cleaned, converted or saved (and the run is not paused)."""
        return bool(self.auto_accept or self._finalizing or self._direct or (self._want_save and not getattr(self, "_conv_paused", False))
                    or any(j.resave for j in self.jobs))

    def _awake_tick(self):
        """Every AWAKE_EVERY ms: keep the computer awake while there is work, let it sleep when there is none."""
        on = self._working()
        if on != getattr(self, "_awake", False):
            self._awake = on
            keep_awake(on)
        self.after(AWAKE_EVERY, self._awake_tick)

    def _counts(self):
        """v0.36.94: (saved, waiting, flagged) for the progress line."""
        saved = sum(1 for j in self.jobs if self._saved_now(j) and not getattr(j, "requeued", False))
        return saved, len(self.jobs) - saved, len(self.flagged_pending())

    def _draw_progress(self):
        """v0.36.94: the line over the row: saved (green), flagged (amber), being cleaned now (blue), the rest waiting; and the counts beside it."""
        c = self.prog
        c.delete("all")
        n = len(self.jobs)
        w, h = max(1, c.winfo_width()), max(1, c.winfo_height())
        c.create_rectangle(0, 0, w, h, fill="#1d1d21", width=0)
        if not n:
            self.lbl_counts.configure(text="")
            return
        saved, waiting, flagged = self._counts()
        x = 0
        for count, colour in ((saved, "#3fa66b"), (flagged, "#e0a43a"), (1 if self.auto_accept else 0, "#4a85ef")):
            wd = int(round(w * count / float(n)))
            if wd > 0:
                c.create_rectangle(x, 0, x + wd, h, fill=colour, width=0)
                x += wd
        self.lbl_counts.configure(text="Saved %d   \u00b7   Waiting %d%s" % (saved, waiting, ("   \u00b7   Flagged %d" % flagged) if flagged else ""))

    def _pack_book(self):
        """v0.36.94: WHOLE BOOK shows ... and Clean all, or - while a run goes on or is paused - how far it is, Pause / Resume and Stop."""
        running = bool(self.auto_accept and self._batch_save) or self._paused
        many = self._many_issues()
        want = [] if running else ([self.lbl_row_book, self.btn_all] + ([self.btn_clean_issue] if many else []) + [self.btn_conv_all] +
                                   ([self.btn_conv_every] if many else []) + [self.btn_more])                       # (v0.37.36: labelled; the main button first, More last)
        self._place_acts(running)
        self._book_want = want
        self._wrap_into(self._todo_row, (self.lbl_row_book, self.btn_more, self.btn_clean_issue, self.btn_conv_all, self.btn_conv_every, self.btn_all), want)   # (v0.37.23: under the picture)
        # (v0.37.5: the run's progress, Pause and Stop are under the picture - lbl_acts_run, placed by _place_acts)
        if running:
            self.btn_pause.configure(text="Resume" if self._paused else "Pause")
            self.lbl_run.configure(text=self._run_text())

    def _place_acts(self, running=None):
        """v0.36.95 / 0.36.99: the page's buttons under the picture: Save & next, Convert only, and Clean again / Clean selected (only when it differs
        from what Enter does); during Clean all a note instead."""
        if running is None:
            running = bool(self.auto_accept and self._batch_save) or self._paused
        jobs_, idx_ = getattr(self, "jobs", []), getattr(self, "idx", -1)
        job = jobs_[idx_] if 0 <= idx_ < len(jobs_) else None
        if running:
            want = [self.lbl_acts_run]                                   # (v0.37.53: Test sample, the one page choice of a run, is in FIX TOOLS)
        elif getattr(self, "_finished", False) or (job is None and jobs_):
            want = []                                                    # v0.37.23 #16: the last page is done - no page, no page buttons
        elif job is not None and needs_check(job) and job.state == "saved":
            want = [self.lbl_row_page, self.btn_reclean, self.btn_original]   # v0.37.23 #17 (Push to Completed under the picture is the OK)
        else:                                                              # (v0.37.36: labelled; Push to Completed is beside the picture)
            gap = (getattr(self, "_slot_gap", None) or [None])[0]        # v0.37.42: the same slots as a page waiting for an OK, an empty slot where
            want = [w for w in [self.lbl_row_page, (self.btn_one if getattr(self, "_one_shown", True) else gap),   # slot where a button is
                                self.btn_conv] if w is not None]         # not shown (v0.37.55: two slots, not three: Approve is gone, and its line with it)
        every_ = (self.lbl_row_page, self.btn_accept, self.btn_conv, self.btn_one, self.btn_reclean,
                  self.btn_original, self.lbl_acts_run) + tuple(getattr(self, "_slot_gap", None) or ())
        self._acts_want = want
        if self._wrap_into(self._acts, every_, want):
            try:
                self._fit_centre()
            except Exception:
                pass

    def _wrap_into(self, frame, every, want, avail=None):
        """v0.37.23 ('allow tight/wrapping rows so nothing clips'): grid `want` into `frame` in rows that fit the picture's width; the rest of
        `every` is taken off. True when something moved."""
        if avail is None:
            try:
                avail = max(200, int(self._centre.cget("width")) + 40)
            except Exception:
                avail = 600
        if frame is getattr(self, "_acts", None) and len(want) > 1 and want[0] is getattr(self, "lbl_row_page", None):
            return self._wrap_slots(frame, every, want, avail)
        rows = wrap_rows([w.winfo_reqwidth() for w in want], avail, 8)
        key = (tuple(id(w) for w in want), tuple(rows))
        if getattr(frame, "_wrap_key", None) == key:
            return False
        frame._wrap_key = key
        for w in every:
            if w not in want and w.winfo_manager():
                w.grid_forget()
        if frame is getattr(self, "_acts", None):
            for c in range(1, 9):                                          # v0.37.44: the slots of _wrap_slots go (they left empty room beside
                frame.columnconfigure(c, minsize=0, uniform="")            #  Pause / Stop, which pushed them off the middle)
            for r in range(5):
                frame.rowconfigure(r, minsize=0)
        col = {}
        for w, r in zip(want, rows):
            c = col.get(r, 0)
            col[r] = c + 1
            w.grid(row=r, column=c, padx=(0 if c == 0 else 8, 0), pady=(0 if r == 0 else 4, 0), sticky="w")
        return True

    def _wrap_slots(self, frame, every, want, avail):
        """v0.37.42 ('the approve button constantly shifts'): THIS PAGE as fixed slots - the label, then each button in a slot as wide as the
        widest button the row can hold, as many slots to a line as fit; so a button is in the same place whatever the words or the page."""
        slot = max(w.winfo_reqwidth() for w in (self.btn_one, self.btn_conv, self.btn_reclean, self.btn_original))
        per = max(1, (avail - want[0].winfo_reqwidth()) // (slot + 8))
        key = ("slots", tuple(id(w) for w in want), per, slot)
        if getattr(frame, "_wrap_key", None) == key:
            return False
        frame._wrap_key = key
        for w in every:
            if w not in want and w.winfo_manager():
                w.grid_forget()
        for c in range(1, per + 1):
            frame.columnconfigure(c, minsize=slot, uniform="slot")
        tall = max(w.winfo_reqheight() for w in (self.btn_one, self.btn_conv, self.btn_reclean, self.btn_original))
        for r in range(5):                                                 # v0.37.53: each line as tall as a button, also with only an empty slot in it
            frame.rowconfigure(r, minsize=(tall + (4 if r else 0)) if r <= (len(want) - 2) // per else 0)   # (or the buttons moved up and down)
        want[0].grid(row=0, column=0, padx=(0, 0), sticky="w")
        for i, w in enumerate(want[1:]):
            r, c = divmod(i, per)
            w.grid(row=r, column=1 + c, padx=(8, 0), pady=(0 if r == 0 else 4, 0), sticky="ew")
        return True

    def _run_text(self):
        """v0.36.94 'I like the 4 minutes left': 'Finishing: page 48 of 106  -  12 of 71 done' and 'about 4 min left' from the pages done so far."""
        r = self._run or {}
        done, total = int(r.get("done", 0)), int(r.get("total", 0))
        head = "Paused" if self._paused else "Finishing"        # (v0.37.2: no 'x of n done' - TO DO and COMPLETED count the pages)
        left = run_time_left(r.get("times") or [], r.get("t0"), total - done)
        self._run_rate = left                                    # (v0.36.95: the seconds a page go to the hover text: the belt has little room)
        return head + ("  \u00b7  " + left.split(" (")[0] if left and not self._paused else "")   # (v0.37.5: one line, under the picture)

    def pause_run(self):
        """v0.36.94: Pause stops after the page being cleaned (its result is saved); Resume carries on with the same count and clock."""
        if self._paused:
            self.clean_all_remaining()                           # (it keeps the run's count and clock while _paused is set, then clears it)
            if not self.auto_accept:                             # nothing left to clean
                self._paused, self._run = False, None
            self._sync_counts()
            return
        if self.auto_accept:
            self._paused = True
            self.accept_all()                                    # (stops the run; the pages already done stay saved)
            self.status.configure(text="Paused. Resume carries on; Stop ends the run.")
        self._sync_counts()

    def stop_run(self):
        """v0.36.94: end the run (or a paused one). Pages already saved stay saved."""
        was = self.auto_accept
        self._paused = False
        if was:
            self.accept_all()
        self._run = None
        self._run_issue = None
        self._sync_counts()
        self.status.configure(text="Stopped. Pages already saved stay saved; Clean all carries on later.")

    def _targets(self):
        """The pages the row under the pictures acts on: the pages picked in the strip, or the page on screen."""
        if len(self.sel) > 1:
            return [self.jobs[k] for k in sorted(self.sel) if 0 <= k < len(self.jobs)]
        job = self._page()
        return [job] if job is not None else []

    def _sync_page(self, job):
        """The row under the pictures: the Convert only box and the Process button, for the picked pages or the page on screen."""
        ts = self._targets()
        multi = len(ts) > 1
        self.var_conv.set(bool(ts) and all(j.conv for j in ts))
        self.btn_conv.configure(text="%s (%d)" % (CONV_TEXT.split(" (")[0], len(ts)) if multi else CONV_TEXT,
                                state="normal" if ts and not self._busy_now() else "disabled")
        go = [j for j in ts if not j.conv and not j.resave]
        if multi:
            text = "Clean %d pages" % len(go)                         # (v0.37.42: short enough for its slot)
        elif job is not None and job.resave:
            text = "Cleaning..."
        else:
            text = "Clean this page" if not job or job.state != "saved" else "Re-clean"
        self.btn_one.configure(text=text, state="normal" if go and not self._busy_now() else "disabled")
        self.btn_restart.configure(state="normal" if len(go) == 1 and go[0].state == "saved" and not self._busy_now() else "disabled")
        self._one_shown = text != "Clean this page" or not CLEAN_ON_OPEN   # (v0.37.5: Enter no longer cleans: the button is the way to clean one page) v0.36.99: on a page not cleaned yet Enter already says 'Clean this page': no second button
        self._place_acts()

    def _strip_select(self, k, mode):
        """Ctrl / Shift + click in the thumbnail strip (v0.36.72): pick pages for Convert only and Process selected."""
        if not (0 <= k < len(self.jobs)) or self.auto_accept:
            return
        sel, anchor, show = strip_select(self.sel, self._anchor, self.idx, k, mode)
        if show != self.idx:
            self._goto(show)
        self.sel, self._anchor = (sel if len(sel) > 1 else set()), anchor
        self._sync_page(self._page())
        self.refresh_strip()
        self.status.configure(text="%d pages selected." % len(sel) if len(sel) > 1 else "One page selected.")

    def select_all(self):
        """Ctrl + A: every page."""
        if self.jobs and not self.auto_accept:
            self.sel, self._anchor = set(range(len(self.jobs))) if len(self.jobs) > 1 else set(), 0
            self._sync_page(self._page())
            self.refresh_strip()
            self.status.configure(text="All %d pages selected." % len(self.jobs))

    def clear_selection(self):
        if self.sel:
            self.sel = set()
            self._sync_page(self._page())
            self.refresh_strip()
            self.status.configure(text="Selection cleared: the buttons act on the page on screen.")

    def _tools_off(self):
        for t in self.TOOL_HINTS:
            setattr(self, t + "_mode", False)
        self._sync_tools()

    def toggle_conv(self):
        """'Convert only' for the picked pages, or the page on screen. A cleaned version is kept, so unticking brings it back."""
        ts = self._targets()
        if not ts or self._busy_now():
            self._sync_page(self._page())
            return
        if getattr(self, "_conv_batch", None):                 # v0.37.50: nor while converted pages are being saved, paused too (as Convert issue: a
            self.status.configure(text="Converted pages are being saved: Stop in the save window first.")   # page unticked then was never saved nor cleaned)
            self._sync_page(self._page())
            return
        self._stash(self._page())                              # your fixes first: they come back with the cleaned version
        self._tools_off()
        on = bool(self.var_conv.get())
        for j in ts:
            j.conv = on
            j.conv_asked = False
        self.show(self.idx)
        self.refresh_strip()
        what = "Page %d" % (self.jobs.index(ts[0]) + 1) if len(ts) == 1 else "%d pages" % len(ts)
        if on:
            self.status.configure(text="%s: Finalize saves the original as %s, not cleaned." % (what, self.fmt_label.get()))
        elif len(ts) == 1:
            self.status.configure(text="%s: %s" % (what, "the cleaned version is used again." if ts[0].state == "saved" else "waiting to be processed."))
        else:
            self.status.configure(text="%s: Convert only is off. Cleaned pages use their cleaned version again; the others wait to be processed." % what)

    @staticmethod
    def _issue_key(job):
        """v0.37.5: the issue (folder) a page belongs to: the first folder of its path inside what was opened ('' for loose pages)."""
        parts = job.rel.parts
        return parts[0] if len(parts) > 1 else ""

    def _many_issues(self):
        return len({self._issue_key(j) for j in self.jobs}) > 1

    def _issue_jobs(self):
        """The pages of the issue on screen (every page when only one issue is open)."""
        job = self.jobs[self.idx] if 0 <= self.idx < len(self.jobs) else (self.jobs[0] if self.jobs else None)
        if job is None:
            return []
        key = self._issue_key(job)
        return [j for j in self.jobs if self._issue_key(j) == key]

    def toggle_conv_issue(self):
        """v0.37.5 'Convert issue' (on the TO DO belt): tick every page of the issue on screen, or untick them when all are ticked.
        v0.37.7 ('if I do Convert Issue it should convert and then stop on the next issue ... What happens now is the issue converts and then it goes
        right into cleaning'): the ticked pages are saved as originals at once - nothing is cleaned - and the next issue with pages to do comes up."""
        pages = self._issue_jobs()
        many = bool(pages) and self._many_issues()
        what = ("'%s'" % self._issue_key(pages[0])) if many else "all"
        if self._set_conv(pages, what) and many:
            self._conv_next_issue = self._issue_key(pages[0])         # (v0.37.12: once its files are written - the pages come up one by one first)

    def clean_issue(self):
        """v0.37.52 ('We have convert issue but not clean issue'): Clean all for the issue on screen only: its Convert only pages are
        saved, its other pages not saved yet are cleaned and saved. The other issues are not touched. Then the next issue with pages to do comes up."""
        pages = self._issue_jobs()
        if not pages or self._busy_now() or self._paused:
            return
        waits = [j for j in pages if not self._handled(j)]
        if not waits:                                              # v0.37.66: a finished issue is done again only when you say so here
            back = [j for j in pages if j.conv]
            if not back or not self._ask_redo("%d page(s) of '%s' are already converted (saved as the original).\n\nClean them now? The cleaned pages replace the "
                                              "saved ones." % (len(back), self._issue_key(pages[0]) or "(loose pages)"), "Clean them"):
                self._sync_counts()
                return
            self._stash(self._page())
            for j in back:
                j.conv = j.conv_asked = False
        self.clean_all_remaining(issue=self._issue_key(pages[0]))

    def _handled(self, job):
        """v0.37.66 ('the already processed issue should not be retouched unless I tell it to do so'): cleaned, converted, or being saved. A page you put
        back in QUEUE is not: that is telling."""
        return not getattr(job, "requeued", False) and (job.state == "saved" or bool(job.resave) or self._saving(job) or self._saved_now(job))

    def _ask_redo(self, question, yes):
        """A finished issue is to be done again: ask. Leaving it is the default."""
        return ask_choice(self, APP_NAME, question, [("Leave as is", "no"), (yes, "yes")], default=0, cancel="no") == "yes"

    def _in_run(self, job):
        """v0.37.52: this page belongs to the run that is going on (every page, except for Clean issue)."""
        key = getattr(self, "_run_issue", None)
        return key is None or self._issue_key(job) == key

    def _issue_finished(self, key, failed):
        """v0.37.52: Clean issue has been through its pages. As after a whole run, a page that could not be cleaned is saved as the original (it would
        be missing otherwise) - of THIS issue: the pages of the others still wait to be cleaned."""
        self._batch_save, self._run, self._paused, self._run_issue = False, None, False, None
        mine = [j for j in self.jobs if self._issue_key(j) == key]
        for j in mine:
            if not j.conv and j.state != "saved" and not j.resave:
                j.conv = True
        self._save_converts(mine)
        self._sync_counts()
        self._issue_written(key, failed, self.idx)

    def _issue_written(self, key, failed, at):
        """Waits until the issue's files are written, then says how it went and goes on to the next issue (a page to check comes first)."""
        mine = [j for j in self.jobs if self._issue_key(j) == key]
        if not mine:                                               # (Start over)
            return
        if any(self._saving(j) or j.resave for j in mine):
            self.after(200, lambda: self._issue_written(key, failed, at))
            return
        self._pack_cbz_comics(key)
        saved = [j for j in mine if self._saved_now(j)]
        check = [j for j in mine if needs_check(j)]
        text = "'%s': %d page(s) cleaned and saved%s%s%s." % (key or "(loose pages)", sum(1 for j in saved if not j.conv), ", %d saved as the original" % sum(
            1 for j in saved if j.conv) if any(j.conv for j in saved) else "", ", %d to check" % len(check) if check else "",
            ", %d NOT saved" % (len(mine) - len(saved)) if len(saved) < len(mine) else "")
        if not self._busy_now():
            self.status.configure(text=text)
            if not check and self.idx == at and not getattr(self, "_quit_when_saved", False):
                self._goto_next_issue(key)
        self.refresh_strip()
        if failed:
            self._summary_dialog(text, [("%d page(s) could not be cleaned; they were saved as the original:" % len(failed), failed)], None, warn=True)

    def toggle_conv_every(self):
        """'Convert all issues' (the ... menu): every page of every issue (v0.37.7: saved as originals at once; nothing is cleaned)."""
        self._set_conv(list(self.jobs), "all")

    def _issue_keys(self):
        """v0.37.7: the issues open, in the order of their pages."""
        keys = []
        for j in self.jobs:
            k = self._issue_key(j)
            if k not in keys:
                keys.append(k)
        return keys

    def _goto_next_issue(self, key):
        """v0.37.7: go to the first page still to do (not cleaned, not Convert only) of the next issue after `key` (round to the start)."""
        keys = self._issue_keys()
        if key not in keys:
            return
        order = keys[keys.index(key) + 1:] + keys[:keys.index(key)]
        for k in order:
            todo = [n for n, j in enumerate(self.jobs) if self._issue_key(j) == k and j.state == "pending" and not j.conv]
            if todo:
                self._goto(todo[0])
                self.status.configure(text=self.status.cget("text") + "  Now on '%s'." % (k or "(loose pages)"))
                return
        self.status.configure(text=self.status.cget("text") + "  No other issue has pages to do.")

    def _issues_menu(self):
        """v0.37.7 ('I can't see all the issues imported'): the Issues list in the top bar - each issue with its pages; a click goes to it."""
        m = self._issue_list_menu
        m.delete(0, "end")
        cur = self._issue_key(self.jobs[self.idx]) if 0 <= self.idx < len(self.jobs) else None
        for k in self._issue_keys():
            js = [n for n, j in enumerate(self.jobs) if self._issue_key(j) == k]
            done = sum(1 for n in js if not self._due(self.jobs[n]) and self._final_key(self.jobs[n]) is not None)
            conv = sum(1 for n in js if self.jobs[n].conv)
            todo = [n for n in js if self.jobs[n].state == "pending" and not self.jobs[n].conv]
            label = "%s%s   -   %d page(s): %d saved, %d to do%s" % ("\u25b6 " if k == cur else "    ", k or "(loose pages)", len(js), done, len(todo),
                                                               ", %d Convert only" % conv if conv else "")
            m.add_command(label=label, command=lambda n=(todo[0] if todo else js[0]): (not self._busy_now()) and self._goto(n))

    def _sync_issues_button(self):
        n = len(self._issue_keys()) if self.jobs else 0
        parts = getattr(self, "_folder_parts", None)
        if parts and self._folder_full in ("%s   ->   %s" % parts, "->   %s" % parts[1]):
            want = ("->   %s" % parts[1]) if n > 1 else ("%s   ->   %s" % parts)   # (with Issues (n) beside it the line says only where pages are saved)
            if want != self._folder_full:
                self._set_folder(want)
        if n > 1:
            self.btn_issues.configure(text="Issues (%d)" % n)
            if not self.btn_issues.winfo_manager():
                self.btn_issues.pack(side="left", padx=(0, 10), before=self.lbl_folder)
        elif self.btn_issues.winfo_manager():
            self.btn_issues.pack_forget()

    def toggle_conv_all(self):
        """'Convert all': tick every page, or untick every page when all are ticked (kept for the tests and older calls)."""
        self._set_conv(list(self.jobs), "all")

    def _set_conv(self, pages, what):
        if not pages or self._busy_now():
            self._sync_counts()
            return
        if getattr(self, "_conv_batch", None):                 # v0.37.13: not while converted pages are being saved (unticking one in the queue would
            self.status.configure(text="Converted pages are being saved: Stop in the save window first.")   # leave it neither saved nor cleaned)
            self._sync_counts()
            return
        self._stash(self._page())
        for j in pages:
            self._unraw(j)
        # v0.37.66 ('If I do a Convert issue or clean issue and then after do a convert all or clean all... the already processed issue should not be retouched
        # unless I tell it to do so'): only the pages that still wait. (Every page was ticked: the original was written over each cleaned one; and a second
        # Convert all took the tick off again, so that Clean all cleaned what had been converted.)
        waits, every, on, done_ = [j for j in pages if not self._handled(j)], len(pages), True, 0
        if waits:
            pages, done_ = waits, every - len(waits)
        else:
            name = "All %d page(s)" % every if what == "all" else "All %d page(s) of %s" % (every, what)
            cleaned = [j for j in pages if not j.conv]
            if cleaned and what == "all" and self._many_issues():
                self._sync_counts()
                self.status.configure(text="%s are already cleaned or converted: nothing is changed. (To convert a finished issue: open it, then %s.)" % (name, CONV_ISSUE_TEXT))
                return
            if cleaned:
                go = any(not j.edits and not j.baked for j in cleaned)
                if go and not self._ask_redo("%s are already done; %d of them cleaned.\n\nConvert them instead? The originals replace the cleaned pages "
                                             "(pages with your own fixes are left as they are)." % (name, len(cleaned)), "Convert them"):
                    go = False
                    self.status.configure(text="%s are left as they are." % name)
                elif not go:
                    self.status.configure(text="%s are already done, with your fixes on the cleaned ones: left as they are (tick \"%s\" on a page to convert it)." % (name, CONV_TEXT))
                if not go:
                    self._sync_counts()
                    return
                pages = cleaned
            elif self._ask_redo("%s are already converted.\n\nPut them back in QUEUE to be cleaned? The saved files stay until then." % name, "Put them back"):
                on = False
            else:
                self._sync_counts()
                self.status.configure(text="%s are already converted: left as they are." % name)
                return
        kept_ = [j for j in pages if on and not j.conv and (j.edits or j.baked)]      # v0.37.59: converting is automatic work: it does not write over your fixes
        pages = [j for j in pages if not any(j is k for k in kept_)]
        self._tools_off()
        for j in pages:
            j.conv = j.conv_asked = on
        saving = 0
        if on:                                                         # v0.37.7: saved as originals now - nothing is cleaned, no run starts
            queued = []
            for j in pages:
                if j.conv and (self._due(j) or getattr(j, "requeued", False)) and not self._saving(j):
                    self._queue_save(j)
                    queued.append(j)
            saving = len(queued)
            if queued:
                self._save_progress_start(queued)                      # v0.37.10: 'X of ## pages converted', counting up as each file is written
        if self._page() is not None:
            self.show(self.idx)
        self._sync_counts()
        self.refresh_strip()
        if what == "all":
            self.status.configure(text=("%s %d page(s) are Convert only: %d being saved as originals, nothing is cleaned." % ("The other" if done_ else "All", len(pages), saving)) if on
                                  else "No page is set to Convert only (files already saved stay in the output folder).")
        else:
            self.status.configure(text=("%s: %d page(s) Convert only, %d being saved as originals, nothing is cleaned." if on else
                                        "%s: %d page(s) no longer Convert only (files already saved stay in the output folder).") % (
                                            what, len(pages), *((saving,) if on else ())))
        if done_:
            self.status.configure(text=self.status.cget("text") + " %d page(s) already cleaned or converted are left as they are." % done_)
        if kept_:
            self.status.configure(text=self.status.cget("text") + " %d page(s) with your fixes are left as they are (tick \"%s\" on the page to convert one)." % (len(kept_), CONV_TEXT))
        return on

    def _stash(self, job):
        """Keep what was changed by hand on a processed page (fixes, steps): into its working copy when the picture is there, else it is cleaned with the change behind the scenes.
        Called whenever the page is left, so no change depends on a Save button."""
        if job is None or job.state != "saved" or job.resave or job.error:
            return
        waiting = self._rerun_id is not None and self._shown is job      # a step change that 'Clean now' has not been pressed for
        if waiting:
            self.after_cancel(self._rerun_id)
            self._rerun_id, self._pending_n = None, 0
            self.assistant.set_pending(0)
        if not waiting and not self._changed_since_save(job):
            return
        if not waiting and job.clean is not None and job.done.is_set() and job.done_sig == job_sig(job):
            self._submit(job, job.clean, "Change kept:")
            return
        job.opts, job.want_sig = self._job_opts(job), job_sig(job)
        if waiting:
            job.generation = -1                                # its picture is from before the change
        job.resave, job.resave_asked = True, False
        self._start_resave()

    # -- v0.36.84: review as you go
    def _walk_off(self):
        """Start cleaning is off again (a new folder, Start over). Saves already handed to the saver finish by themselves."""
        self.walk, self._batch_save = False, False
        self._paused, self._run, self._run_issue = False, None, None    # v0.37.54: a paused run is about these pages (the next book opened 'Paused')
        self._want_save, self._direct = [], []
        if getattr(self, "_conv_batch", None):                          # v0.37.54: ... and so is a conversion: its window stayed, and Next / Back were locked for good
            self._conv_batch, self._conv_paused, self._conv_next_issue, self._conv_stopped = [], False, None, None
            self._close_save_win(getattr(self, "_save_win", None))
        if self._direct_after is not None:
            try:
                self.after_cancel(self._direct_after)
            except Exception:
                pass
            self._direct_after = None

    def _saved_now(self, job):
        """In the output folder as it is now."""
        return self._final_key(job) is not None and not self._due(job)

    def _saving(self, job):
        w, c = self._want_save, getattr(self, "_want_ids", None)
        if c is None or c[0] is not w or c[1] != len(w):               # (v0.37.51: with 1400 pages waiting, looking through them for every page
            c = self._want_ids = (w, len(w), {id(j) for j, _a in w})   # froze the window)
        return id(job) in c[2] or any(j is job for j, _k, _o in self._direct)

    def _left_to_clean(self):
        """Pages Clean all remaining would clean and save: not saved, not ticked Convert only, not failed, not being saved; and the pages put back in QUEUE."""
        return [j for j in self.jobs if getattr(j, "requeued", False) or not j.conv and j.state != "skipped" and not self._saved_now(j) and not self._saving(j)]

    def _next_unsaved(self, after, review=True, back=True):
        """The next page to look at (wrapping round to the start), or None when every page is saved or being saved.
        v0.37.21 (the owner's recording: Save & next on a flagged page after a run said 'That was the last page not saved' with 20 pages still in
        NEEDS REVIEW and stayed on the page): with `review`, a saved page that still waits for your OK (flagged, not looked at) counts too.
        v0.37.57: the pages you put back in QUEUE come after all the others (`back` False: not at all)."""
        own = {k for k, j in enumerate(self.jobs) if getattr(j, "requeued", False)}
        ks = [k for k, j in enumerate(self.jobs) if k not in own and not j.conv and j.state != "skipped" and
              ((not self._saved_now(j) and not self._saving(j)) or (review and needs_check(j)))] or (sorted(own) if back else [])
        return next((k for k in ks if k > after), ks[0] if ks else None)

    def _walk_clean(self, job, on_screen):
        """Clean one waiting page now (the page on screen first; the next page behind it)."""
        job.error = None
        job.opts, job.want_sig, job.generation = self._job_opts(job), job_sig(job), -1
        job.resave, job.resave_asked = True, on_screen
        if on_screen:
            self.cleaner.request(job, -1)
        self._start_resave()

    def _walk_prepare(self, i):
        """The next page not saved yet is cleaned while you look at this one (one page ahead, so few pictures wait)."""
        for k in range(i + 1, len(self.jobs)):
            j = self.jobs[k]
            if j.conv or j.state == "skipped" or self._saved_now(j) or self._saving(j):
                continue
            if j.state == "pending" and not j.resave and not j.error:
                self._walk_clean(j, False)
            return

    def _save_converts(self, pages=None):
        """Convert only pages are always saved first (`pages`: only these, v0.37.52). Returns how many."""
        js = [j for j in (self.jobs if pages is None else pages) if j.conv and self._due(j) and not self._saving(j)]
        for j in js:
            self._queue_save(j)
        return len(js)

    def start_walk(self):
        """Start cleaning: Convert only pages are saved first, then the first page not saved yet is cleaned and shown. Enter saves it and goes on."""
        if not self.jobs or self._busy_now():
            return
        self._stash(self._page())
        self._tools_off()
        if self.review_only:
            self.exit_review()
        going = self.walk                                  # v0.36.88: already started, the button is "Next unsaved page": look AFTER this page (wrapping round)
        self.walk = True
        n = self._save_converts()
        k = self._next_unsaved(self.idx if going else (self.idx - 1 if self.idx >= 0 else -1))
        if k is None or (going and k == self.idx):
            self._sync_counts()
            self.status.configure(text=("Saving %d Convert only page(s). " % n if n else "") +
                                  ("This is the only page not saved yet." if k is not None else "Every other page is saved."))
            return
        self._goto(k)
        self.status.configure(text=("%d Convert only page(s) are saved first. " % n if n else "") +
                              ("Page %d is being cleaned. Look it over, fix what needs it, then press Enter to save it and go on." % (k + 1) if CLEAN_ON_OPEN else
                               "Page %d is shown as it is. %s cleans the pages that wait; a cleaned page is saved with Enter." % (k + 1, CLEAN_ALL_TEXT)))

    def original_page(self):
        """v0.37.23 #17 Original: save the untouched original over this page's saved file, take it off NEEDS REVIEW and go on."""
        job = self._page()
        if job is None or self.auto_accept or self._finished or self._busy_now():
            return
        self._stash(job)
        self._tools_off()
        job.conv = True                                                   # (kept as Convert only: the saved file is the original)
        job.reviewed = True
        self.var_conv.set(True)
        self.accept()

    def _activate_page(self, k):
        """v0.37.23 #2 / #3: a page clicked in QUEUE, NEEDS REVIEW or COMPLETED opens in the big picture, ready for the fix tools (one path for all three)."""
        if not (0 <= k < len(self.jobs)):
            return
        self._goto_page(k)
        self.comp_box.active = k
        self.comp_box._place()

    def _end_view(self, text):
        """v0.37.23 #16 ('Empty the main window after the final image'): no page in the big picture; tools off, the view buttons and page buttons go.
        Opening any page (a strip, Next / Back) brings it all back."""
        self._tools_off()
        self._finished = True
        self._tools_lazy = False                                        # (v0.37.48: a click on a tool must not get the page that was here ready again)
        self._unraw(self._shown)
        self._shown = None
        self._tok += 1                                                  # (a wait still running for the page would put it back on screen)
        self._sw_tok += 1
        self.lbl_busy.place_forget()
        self.pane_o.empty_text = self.pane_c.empty_text = text
        self.pane_o.set_image(None)
        self.pane_c.set_image(None)
        self.lbl_page.configure(text="")
        self._set_info("")
        try:
            self.assistant.show_report("No page open", [], message="Open a page from QUEUE, NEEDS REVIEW or COMPLETED.", status="")
        except Exception:
            pass
        self._place_acts()
        self._sync_view_box()
        self._page_card_shown(False)
        self._set_fix_buttons()                                         # v0.37.48: no page open: the tools, Undo fix, Reset page and Push are greyed
        self.refresh_strip()

    def _sync_view_box(self):
        """v0.37.23 #11: Slider / Side by side beside the page's name, only while a page is in the big picture."""
        on = bool(self.jobs) and not self._finished and 0 <= self.idx < len(self.jobs) and not self.auto_accept   # (v0.37.26: not while processing)
        if on and not self._view_box.winfo_manager():
            self._view_box.pack(side="bottom", anchor="w", pady=(4, 0))   # (v0.37.36: a line of its own under the name - with Before / Why?
            #                                                                 beside the name it was wider than the picture and squeezed the step list)
        elif not on and self._view_box.winfo_manager():
            self._view_box.pack_forget()

    def _page_card_shown(self, tool_on):
        """v0.37.23 #4 ('hiding THIS PAGE while a fix tool is active'): the card goes while a tool is on (its errors still reach the status line)."""
        hide = bool(tool_on) or self._finished
        if hide and self._rtools.winfo_manager():
            self._rtools.pack_forget()
        elif not hide and not self._rtools.winfo_manager():
            self._rtools.pack(side="bottom", fill="x", pady=(6, 0), before=self._todo_row)
        try:
            self._fit_centre()
        except Exception:
            pass

    def _walk_accept(self, job):
        """Enter while Start cleaning is on: save this page to the output folder now (cleaned, or the original if ticked Convert only) and go to the next page not saved."""
        i = self.idx
        if job.state == "skipped" and not job.conv:
            self.status.configure(text="This page could not be cleaned. Tick \"%s\" to save the original, or go on with the arrow keys." % CONV_TEXT)
            return
        if not job.conv and job.state == "pending" and not job.resave:
            if CLEAN_ON_OPEN:
                self._walk_clean(job, True)
                self.show(i)
                return
            k = self._next_unsaved(i)                          # v0.37.5: a page not cleaned yet is cleaned by Finish remaining images only: Enter moves on
            if k is not None and k != i:
                self._goto(k)
            self.status.configure(text="Page %d is not cleaned yet: %s cleans every page that waits." % (i + 1, CLEAN_ALL_TEXT))
            return
        if not job.conv:
            job.reviewed = job.reviewed or bool(job.review)
            self._stash(job)                                   # a change made on the page is kept first
        self._queue_save(job)
        k = self._next_unsaved(i)
        self.refresh_strip()
        if k is None:
            self._end_view("All pages are done.\nOpen a page from COMPLETED to look at it again.")   # v0.37.23 #16
            self.status.configure(text="Saving page %d. That was the last page not saved or waiting for your OK." % (i + 1))
            return
        self._goto(k)
        nxt = self.jobs[k] if 0 <= k < len(self.jobs) else None
        waits = nxt is not None and nxt.state == "pending" and not nxt.conv and not nxt.resave and not CLEAN_ON_OPEN
        flagged_ = nxt is not None and needs_check(nxt) and self._saved_now(nxt)
        self.status.configure(text=("Page %d is being saved. Page %d waits: %s cleans it, or 'Clean this page'." % (i + 1, k + 1, CLEAN_ALL_TEXT)) if waits else
                              ("Page %d: OK. Page %d needs review (%s) - fix it or press Enter." % (i + 1, k + 1, nxt.review)) if flagged_ else
                              "Page %d is being saved. Page %d: look it over, then Enter." % (i + 1, k + 1))

    def clean_all_remaining(self, issue=None):
        """Clean and save every page not saved yet, in every book open, without stopping (Stop processing stops it). v0.36.91: no pages to look
        at first any more ('The tool is cleaning the cover... then stopping. I click Clean all remaining and it jumps to the next cover?')."""
        if self.auto_accept:
            self.accept_all()                                  # (the button is Stop processing while it runs)
            return
        if not self.jobs or self._finalizing:
            return
        self._stash(self._page())
        self.walk = True
        if not (self._paused and self._run):                   # v0.37.52: Clean issue: this issue's pages only (Resume keeps it)
            self._run_issue = issue
        key = getattr(self, "_run_issue", None)
        mine = [j for j in self.jobs if key is None or self._issue_key(j) == key]
        convs = [j for j in mine if j.conv and self._due(j) and not self._saving(j)]
        if key is None:
            self._save_converts()
        else:
            self._save_converts(mine)
        for j in mine:                                         # a page being cleaned ahead of time joins the run; one already cleaned (not saved) is saved now
            if getattr(j, "requeued", False) or (not j.conv and (j.resave or (j.state == "saved" and self._due(j))) and not self._saving(j)):
                self._queue_save(j)                            # (v0.37.57: a page put back in QUEUE and not changed since goes to COMPLETED as it is)
        if not any(j.state == "pending" and not j.conv for j in mine):
            self._run_issue = None
            self._sync_counts()
            self.status.configure(text="Every page%s is cleaned; the last ones are being saved." % ("" if key is None else " of this issue"))
            return
        self._batch_save = True
        if not (self._paused and self._run):                   # v0.36.94: a new run starts its clock; Resume keeps it
            self._run = {"t0": time.time(), "times": [], "done": 0,
                         "total": sum(1 for j in mine if not j.conv and j.state == "pending")}
        self._paused = False
        self.accept_all(ask=False)
        if convs and self.auto_accept and getattr(self, "_run_view", None) is None:
            self._show_converted(convs[-1])                    # v0.37.6: 'The image is going to show the last image cleaned or converted'

    def _show_converted(self, job):
        """v0.37.6: during a run, a Convert only page that was just saved is the 'last' page in the big picture (its original is what was saved)
        until the first cleaned page is done."""
        try:
            pic = self._quick_original(job)
        except Exception:
            pic = None
        if pic is None:
            return
        self._run_view = job
        self._run_ref = None                                           # (no slider: a converted page is its original)
        self.lbl_busy.place_forget()
        self.pane_o.set_image(pic)
        self.pane_c.set_image(pic)
        self.pane_c.title = "LAST CONVERTED"
        self._blank = False
        self.lbl_page.configure(text="Last converted:  %s" % job.rel)
        self._sync_page_card()
        try:
            self.assistant.show_report("Converted", [], message="Convert only: this page is saved as the original, not cleaned.", status="Converted")
            self._set_info("")
        except Exception:
            pass
        self.fit()

    def _queue_save(self, job, arr=None):
        """Save this page to the output folder as soon as it is ready (still being cleaned, or its working copy still being written). `arr`: its cleaned picture."""
        if getattr(job, "raw", False):
            self._unraw(job)                                           # (v0.37.59: opened for the fix tools, nothing done: converted as before)
        self._push_n = int(getattr(self, "_push_n", 0)) + 1            # v0.37.36: Pull from Completed brings back the last page saved first
        job.push_seq = self._push_n
        job.requeued = False                                           # (v0.37.57: it leaves QUEUE)
        for k, (j, a) in enumerate(self._want_save):
            if j is job:
                if arr is not None:
                    self._want_save[k] = (job, arr)            # (a run cleaned it meanwhile: save that picture)
                return
        self._want_save.append((job, arr))
        if self._direct_after is None:
            self._direct_after = self.after(50, self._direct_poll)

    def _needs_reclean(self, job):
        """A cleaned page to save whose picture is neither in memory nor in a working copy (let go of after it was saved)."""
        return (not job.conv and job.state == "saved" and not job.resave and job.clean is None and getattr(job, "stage_gone", False)
                and not self._dst(job).exists() and not self.saver.busy_for(self._dst(job)))

    def _reclean(self, job):
        job.opts, job.want_sig, job.generation = self._job_opts(job), job_sig(job), -1
        job.resave, job.resave_asked = True, False
        self._start_resave()

    def _drop_stage(self, job):
        """Saved and unchanged: its working copies are not needed any more (v0.36.84: few pictures are kept). v0.36.92: also when it was saved as
        the original (ticked Convert only after it was cleaned): its cleaned working copies were left behind in the temporary folder."""
        if self._due(job) or job.resave:
            return
        for p in (self._dst(job), self._dst_o(job)):
            if self.saver.busy_for(p):
                return
        for p in (self._dst(job),) if not job.conv else (self._dst(job), self._dst_o(job)):   # v0.37.27: the lined-up original stays for the
            try:                                                                               # slider ('When I pause and select an already
                p.unlink()                                                                     # processed image, I should see the slider')
            except OSError:
                pass
        job.stage_gone = True

    def _direct_poll(self):
        """Hands the pages to save to the saver when they are ready, and marks each saved page once its file is written."""
        self._direct_after = None
        if getattr(self, "_run_view", None) is not None:              # v0.37.6: the page in the big picture during a run shows 'being saved', then 'saved'
            self._sync_page_card()
        keep, handed, full = [], False, set()
        for job, arr in self._want_save:
            if job not in self.jobs:
                continue
            if job.resave or (not job.conv and job.state == "pending"):
                keep.append((job, arr))                        # still being cleaned
                continue
            if not job.conv and job.state == "skipped":
                self.status.configure(text="%s could not be cleaned, so it was not saved: %s" % (job.rel.name, job.error))
                continue
            if not self._due(job):
                continue                                       # already in the output folder as it is
            if job.conv and self._in_conv_batch(job):          # v0.37.13: converted pages go to the saver a few at a time, so Pause can hold the rest
                quick = self._quick_page(job)                  # (v0.37.51: JPG pages are counted apart: many are written at once, each in about a second)
                if quick in full:
                    keep.append((job, arr))
                    continue
                if getattr(self, "_conv_paused", False) or sum(1 for j_, _k, _o in self._direct if j_.conv and self._quick_page(j_) == quick) >= self._conv_ahead(quick):
                    full.add(quick)
                    keep.append((job, arr))
                    continue
            if arr is None and not job.conv:
                if self._needs_reclean(job):
                    self._reclean(job)
                    keep.append((job, arr))
                    continue
                if job.clean is not None and not self._changed_since_save(job) and job.stage_gen == job.generation:
                    arr = job.clean.copy()
                elif self.saver.busy_for(self._dst(job)):
                    keep.append((job, arr))                    # its working copy is still being written
                    continue
            self._direct.append((job, self._final_key(job), self._out(job)))
            self._submit_final(job, arr)
            handed = handed or job.conv
        self._want_save = keep
        if handed:                                             # v0.37.50: QUEUE says 'Converting' under the pages just handed over (it was drawn only
            self.refresh_strip()                               # when a file was done, so it showed one page too few until the next one)
        left, changed = [], False
        for j, key, out in self._direct:
            if self.saver.busy_for(out):
                left.append((j, key, out))
                continue
            changed = True
            with self.saver._lock:
                res = self.saver.result.get(str(out))
            if res and res[0] == "ok" and out.exists():
                j.final = key
                self._persist_edits(j)
                self._drop_stage(j)
            else:
                self.status.configure(text="%s could not be saved: %s" % (j.rel.name, res[2] if res else "no file"))
        self._direct = left
        if changed:
            self.refresh_strip()
            if not getattr(self, "_conv_batch", None):                # (v0.37.51: while converting, refresh_strip does it, a few times a second)
                self._sync_counts()
            if not self._finalizing and self._page() is not None and not self.auto_accept:
                job = self._page()
                self._set_page_label(job)   # (v0.37.2: no 'Page 7 of 108' - the belts show where you are)
            if getattr(self, "_run_view", None) is not None:
                self._sync_page_card()                                # (v0.37.6: 'saved' as soon as its file is written)
        self._save_progress_tick()
        if self._want_save or self._direct:
            self._direct_after = self.after(200, self._direct_poll)
        elif changed and self.walk and not self.auto_accept and self._next_unsaved(-1, review=False) is None and not any(j.conv and self._due(j) for j in self.jobs):
            self.status.configure(text="Every page is saved in %s." % (self._where[0] if getattr(self, "_where", None) else "the output folder"))

    def process_one(self):
        """Clean the picked pages, or the page on screen (again), with the present settings. The watcher that updates pages behind the scenes keeps the results, also if you go to another page
        meanwhile. Pages ticked Convert only are left out."""
        go = [j for j in self._targets() if not j.conv and not j.resave]
        if not go or self._busy_now():
            return
        if self._rerun_id is not None:
            self.after_cancel(self._rerun_id)
            self._rerun_id, self._pending_n = None, 0
            self.assistant.set_pending(0)
        self._tools_off()
        cur = self._page()
        off = 0
        if go == [cur] and cur.state == "saved" and (cur.baked or cur.edits):   # v0.37.53 ('click re-clean to start the image from the starting point'):
            off = len(cur.baked) + len(cur.edits)                               # the page's hand fixes go too; Undo (Z) puts them back
            cur.reset_snap = {"edits": json.loads(json.dumps(cur.baked + cur.edits, default=list)), "overrides": dict(cur.overrides), "preset": cur.preset,
                              "generation": None, "steps": cur.steps.to_dict() if cur.steps is not None else None, "raw": bool(cur.raw)}
            cur.edits, cur.baked, cur.history, cur.step_undo = [], [], [], []
            self._persist_edits(cur)
        for job in go:
            if job.raw and job.state == "saved":               # v0.37.59: 'Re-clean' on a converted page with fixes: now the automatic cleaning runs
                job.raw = False
            job.error, job.state = None, "pending" if job.state == "skipped" else job.state
            job.opts, job.want_sig, job.generation = self._job_opts(job), job_sig(job), -1
            job.resave, job.resave_asked = True, job is cur
        if cur in go:
            self.cleaner.request(cur, -1)                      # the page on screen first
        self._start_resave()
        self.show(self.idx)
        self.refresh_strip()
        if off:
            self.status.configure(text="Re-clean: from the original scan again. %d hand fix(es) taken off; Undo (Z) puts them back." % off)
        if len(go) > 1:
            self.status.configure(text="Processing %d page(s). Nothing is saved until you click %s." % (len(go), FINAL_TEXT))

    def _ask_final(self, unready, ahead=False):
        """The question before Finalize: asked when pages would be converted without cleaning, when flagged pages were not looked at, or when files are replaced. True = go on.
        `ahead`: asked before a run that finalizes by itself."""
        parts = []
        if unready:
            parts.append("%d page(s) have not been processed and are not ticked Convert only. If you go on, they are converted WITHOUT cleaning: the original is saved as %s." % (len(unready), self.fmt_label.get()))
        flagged = 0 if ahead else len(self.flagged_pending())
        if flagged:
            parts.append("%d page(s) were flagged for a check and you have not looked at them yet (\"Check\" under the thumbnail)." % flagged)
        there = self._there_note([(j.path, self._out(j)) for j in self.jobs if j.final is None])
        if there:
            parts.append(there)
        if not parts:
            return True
        clean, conv = sum(1 for j in self.jobs if not j.conv and j.state == "saved"), sum(1 for j in self.jobs if j.conv)
        head = "Convert %d page(s) without cleaning?" % len(unready) if unready else ("Process the pages and save them when done?" if ahead else "Finalize the images?")
        tail = "" if ahead else "\n\nReady: %d cleaned, %d ticked to convert." % (clean, conv)
        return ask_choice(self, APP_TITLE, "%s\n\n%s%s\n\nSaved in:\n%s\n\nYour original files are never changed." % (head, "\n\n".join(parts), tail, "\n".join(self._where[:4]) + ("\n..." if len(self._where) > 4 else "")),
                          [("Convert them and finalize" if unready else "Process and finalize" if ahead else "Finalize", "yes"), ("Go back", "no")], default=1, cancel="no") == "yes"

    def finalize(self, ask=True):
        """Save the pages: the cleaned version, or the original of a page ticked Convert only. Only pages whose file is not up to date are written."""
        if not self.jobs or self._busy_now():
            return
        self._stash(self._page())
        unready = self._unready()
        if ask and not self._ask_final(unready):
            self.status.configure(text="Nothing was saved.")
            return
        for j in unready:
            j.conv = True
        self._tools_off()
        self._final_tok += 1
        self._finalizing = True
        self._final_box_open()
        self._done0, self._err0 = len(self.saver.done), len(self.saver.errors)
        self._old0 = (len(self.saver.old_gone), len(self.saver.old_left))
        if self._page() is not None:
            self.show(self.idx)
        self._finalize_go(self._final_tok)

    def _finalize_go(self, tok):
        """Waits until every processed page is kept (a page being cleaned again with a change, a working copy still being written), then hands the pages to the saver."""
        if tok != self._final_tok:
            return
        for j in self.jobs:                                     # v0.36.84: saved before and changed since (another file type...), its working copy let go of
            if self._due(j) and self._needs_reclean(j):
                self._reclean(j)
        if any(j.resave for j in self.jobs) or self.saver.pending() or self._want_save or self._direct:
            self.status.configure(text="Finishing the last changes, then the pages are saved...")
            self.after(200, lambda: self._finalize_go(tok))
            return
        self._stage_failures()
        self._final = []
        for j in self.jobs:
            self._unraw(j)
            if self._due(j):
                self._final.append((j, self._final_key(j), self._out(j)))
                self._submit_final(j)
        self._final_n = len(self._final)
        self._final_all = [(j.conv, out) for j, _k, out in self._final]      # v0.36.77: for the counts in the box
        self._final_poll(tok)

    def _submit_final(self, job, arr=None):
        """Hand one page to the saver: read when its turn comes, so a long book is never held in memory. `arr` (v0.36.84): the cleaned picture itself (no working copy needed)."""
        out, conv = self._out(job), job.conv
        rec = None
        if getattr(self, "record_pages", False):                  # v0.36.56: the record of this page (settings, what was done, hand edits), written beside it by the saver
            try:
                rep = dict(convert_only=True, notes="convert only: nothing cleaned") if conv else dict(job.report or {}, review=job.review)
                rec = cc.record_data(job.path, rep, getattr(job, "opts", None) or self.opts, edits=None if conv else getattr(job, "baked", []) + job.edits, overrides=None if conv else job.overrides)
            except Exception:
                rec = None
        job.canvas_ref = None if conv else self._canvas_for(job)                                # 'as is' means as scanned: no canvas
        if arr is not None and not conv:
            self.saver.submit(out, arr, job.meta, cc.quality_for(self.fmt.get()), str(job.rel), job.canvas_ref, record=rec, src=job.path)
            return
        self.saver.submit(out, None, job.meta, cc.quality_for(self.fmt.get()), str(job.rel), job.canvas_ref, record=rec, src=job.path,
                          load="original" if conv else self._dst(job), **({"copy_from": job.path} if conv and cc.same_file_type(job.path, out) else {}))

    def _final_poll(self, tok):
        """Marks each page as it reaches the output folder; a page that could not be written stays 'not saved', and the summary names it."""
        if tok != self._final_tok:
            return
        left = []
        for j, key, out in self._final:
            if self.saver.busy_for(out):
                left.append((j, key, out))
                continue
            with self.saver._lock:
                res = self.saver.result.get(str(out))
            if res and res[0] == "ok" and out.exists():
                j.final = key
                self._persist_edits(j)
                self._drop_stage(j)
        changed, self._final = len(left) != len(self._final), left
        self.progress.configure(maximum=max(1, self._final_n), value=self._final_n - len(left))
        self._final_box_show(left)
        if changed:
            self.refresh_strip()
        if left or self.saver.pending():
            self.status.configure(text="Saving: %d page(s) left." % len(left))
            self.after(200, lambda: self._final_poll(tok))
            return
        self._finalizing = False
        self._final_box_close()
        self._cbz_made = self._pack_cbz_comics()                # v0.37.39: a comic opened as a .cbz is saved as a .cbz too
        self._finish_when_saved()

    def _final_box_open(self):
        """v0.36.77: the box that counts the pages while Finalize saves them (a new Finalize gets a new box)."""
        self._final_box_close()
        try:
            self._final_box = FinalizeBox(self)
        except tk.TclError:
            self._final_box = None

    def _final_box_show(self, left):
        """The counts: cleaned pages saved and pages converted so far, and the pages being written."""
        box = self._final_box
        if box is None:
            return
        left_files = {str(out) for _j, _k, out in left}
        allp = getattr(self, "_final_all", [])
        clean_n, conv_n = sum(1 for c, _o in allp if not c), sum(1 for c, _o in allp if c)
        clean_done = sum(1 for c, o in allp if not c and str(o) not in left_files)
        conv_done = sum(1 for c, o in allp if c and str(o) not in left_files)
        now = self.saver.writing()
        box.show(finalize_lines(clean_done, clean_n, conv_done, conv_n), clean_done + conv_done, clean_n + conv_n,
                 ", ".join(now[:2]) + (" ..." if len(now) > 2 else ""))

    def _final_box_close(self):
        box, self._final_box = getattr(self, "_final_box", None), None
        if box is not None:
            try:
                box.destroy()
            except tk.TclError:
                pass

    def _set_controls(self, on):
        self._set_nav()
        self._set_fix_buttons()
        self._sync_counts()
        self.assistant.set_enabled(on)

    @staticmethod
    def _edit_sig(job):
        try:
            return json.dumps([job.edits, job_sig(job)], default=str, sort_keys=True)
        except Exception:
            return repr((len(job.edits), job_sig(job)))

    def _set_page_label(self, job):
        """v0.37.2: the page's name and state over the picture, and THIS PAGE, from one place (so they never disagree)."""
        self.lbl_page.configure(text="%s   [%s]" % (job.rel, self.save_status(job)))
        self._sync_page_card()

    def _fit_details(self):
        """v0.37.2: the step list's height follows the window's (DETAILS_SHARE of it, between DETAILS_MIN and DETAILS_MAX), so a short window keeps room
        for the belts; THIS PAGE shows fewer of the cleaner's notes in a short window."""
        if True:                                       # v0.37.6: the step list is a full-height column beside the picture: its height follows the window by itself
            pass
        lines = PC_INFO_LINES if self.winfo_height() >= 1000 else PC_INFO_LINES_SHORT
        if lines != getattr(self, "_pc_lines", PC_INFO_LINES):
            self._pc_lines = lines
            self._set_info(self._info_full)

    def _cleaning_shown(self, job):
        """v0.37.2: this page is on screen and its picture is the 'CLEANING...' stand-in (the cleaner is on it)."""
        return (0 <= self.idx < len(self.jobs) and self.jobs[self.idx] is job and getattr(self.pane_c, "title", "") == "CLEANING..."
                and not job.done.is_set())

    def _sync_page_card(self):
        """v0.37.2: THIS PAGE - where the page on screen stands and, when the cleaner flagged it, why and what to do."""
        if not hasattr(self, "lbl_pc_state"):
            return
        job = self.jobs[self.idx] if 0 <= self.idx < len(self.jobs) else None
        if self._run_view_on():
            job = self._run_view                       # (v0.37.5: the page in the big picture)
        self._pc_tip_text = ""
        if job is None:
            self.lbl_pc_state.configure(text="No page open", foreground=MUTED)
            self.lbl_pc_num.configure(text="")
            return
        self.lbl_pc_num.configure(text="page %d" % (self.jobs.index(job) + 1))
        st = self.save_status(job)
        if needs_check(job):
            tip = review_help(job.review)[0]
            self.lbl_pc_state.configure(text="Check this page: " + str(job.review), foreground=STATE_COLOURS["flag"])   # (v0.37.6: one line)
            self.lbl_pc_why.configure(text="Why: " + str(job.review))
            self.lbl_pc_tip.configure(text=tip or "")
            self._pc_tip_text = tip or ""                                  # (what to do: the state line's hover text)
        else:
            col = STATE_COLOURS["saved"] if st.startswith("saved") else ("#ff9f0a" if st.startswith("SAVE FAILED") or st.startswith("could not") else "")
            self.lbl_pc_state.configure(text=st[:1].upper() + st[1:], foreground=col)

    def save_status(self, job):
        """Where this page stands, in words (v0.36.71: 'saved' = in the output folder; a processed page is not saved until Finalize)."""
        if job.resave or (job.state == "pending" and self._cleaning_shown(job)):   # (v0.37.2: not 'waiting' while the picture says CLEANING...)
            return "being cleaned"
        key = self._final_key(job)
        if key is None:
            return "could not be cleaned: %s" % job.error if job.state == "skipped" else "waiting, not processed"
        with self.saver._lock:
            res = self.saver.result.get(str(self._out(job)))
        if not self._due(job):
            return "saved %s (%s)" % (res[1] if res else "before", "converted, with your fixes" if job.raw and key[0] == "cleaned" else key[0])
        if res and res[0] == "error":
            return "SAVE FAILED at %s: %s" % (res[1], res[2])
        what = "will be converted, not cleaned" if job.conv else "converted, with your fixes" if job.raw else "cleaned"
        if self._saving(job):                                          # v0.37.6: in a run a page is saved right away ('It is not obvious to me what it is waiting for')
            return ("converted" if job.conv else "cleaned") + ", being saved"
        return what + (", changed since it was saved" if job.final else ", not saved yet")

    def save_all_again(self, ask=True):
        """Every processed page is cleaned again with its present settings (v0.36.71: kept like any processed page; Finalize saves it). Returns how many pages were queued."""
        ks = [j for j in self.jobs if j.state == "saved" and not j.conv and not j.raw]
        if not ks or self._busy_now():
            self.status.configure(text="No processed pages to clean again." if not ks else "Wait until the pages are processed or saved.")
            return 0
        if ask and ask_choice(self, APP_TITLE, "Process all %d cleaned page(s) again?\n\nEach is cleaned again with its present settings (your hand fixes are put back). "
                                               "Nothing is saved until you click %s." % (len(ks), FINAL_TEXT),
                              [("Process all again", "yes"), ("Cancel", "no")], default=1, cancel="no") != "yes":
            return 0
        self._stash(self._page())
        for j in ks:
            j.generation = -1
            j.resave, j.resave_asked = True, False
        self._start_resave()
        self._sync_counts()
        self.status.configure(text="Processing %d page(s) again..." % len(ks))
        return len(ks)

    def _changed_since_save(self, job):
        return job.state == "saved" and job.saved_sig is not None and job.saved_sig != self._edit_sig(job)

    def _set_decision_buttons(self):
        """Enter never saves (v0.36.71: only Finalize does): it goes to the next page, and a flagged page counts as looked at."""
        job = None if getattr(self, "_finished", False) and not self.auto_accept else self._page()   # (v0.37.48: after the last page there is none to push)
        if self.review_only:
            text = "Looks good, next  (Enter)"
        elif job is not None and job.conv:
            text = "Save original & next  (Enter)"
        elif job is not None and job.state == "pending" and not job.resave:
            text = "Clean this page  (Enter)" if CLEAN_ON_OPEN else "Next  (Enter)"   # (v0.37.5: Finish remaining images cleans it)
        else:
            text = SAVE_NEXT_TEXT
        self.btn_accept.configure(text=text,
                                  state="normal" if job is not None and not self.auto_accept else "disabled")
        saves = text == SAVE_NEXT_TEXT or (job is not None and job.conv and not self.review_only)   # v0.37.36: the button beside COMPLETED says the same
        side = {SAVE_NEXT_TEXT: PUSH_DONE_TEXT, "Save original & next  (Enter)": "Push original to Completed",
                "Looks good, next  (Enter)": "Looks good, next", "Next  (Enter)": "Next page (waiting)"}.get(text, PUSH_DONE_TEXT)
        locked = self._conv_locked() if hasattr(self, "_conv_locked") else False
        self.btn_back.configure(text=side, style="Save.TButton" if saves else "TButton",
                                state="normal" if job is not None and not self.auto_accept and not locked else "disabled")

    def _card_layout(self, wide):
        """v0.37.1: the FIX TOOLS card. Wide: the names in a column on the left, the controls lined up beside them, buttons of one width, a group's
        tools three to a line. v0.37.26 ('Move the image further left to make more room for the what was done area. Make the Cleaning tools expand
        vertically to make up the difference'): the tall card (CARD_TALL, used in every window now) - each name on its own line above its controls,
        the five tool buttons three to a line, Undo / Reset / Show before two to a line, shorter sliders, a group's tools two to a line; so the card
        is narrower and taller and the picture moves left."""
        if wide == self._card_wide:
            return
        self._card_wide = wide
        card = self._card
        card.columnconfigure(0, minsize=80 if wide else 0)
        for i_, (fr, names_, where) in enumerate(self._card_rows):
            top = 0 if i_ == 0 else (8 if wide else 6)
            for n_ in names_:
                n_.pack_forget()
            if wide:                                                     # (v0.37.36: line 1 is the group's tools - see _sub_layout)
                r_ = i_ if i_ == 0 else i_ + 1
                fr.grid(row=r_, column=0, columnspan=1, sticky="ne", padx=(0, 10), pady=(top, 0))
                for j_, n_ in enumerate(names_):
                    n_.pack(anchor="e", pady=(4, 0) if j_ == 0 else 0)
                where.grid(row=r_, column=1, columnspan=1, sticky="w", pady=(top, 0))
            else:                                                        # (tall: the name on its line, then the controls under it; rows 2-3 are
                r_ = 0 if i_ == 0 else 2 * i_ + 2                        #  the group's tools - v0.37.36)
                fr.grid(row=r_, column=0, columnspan=2, sticky="w", pady=(top, 2))
                for n_ in names_:
                    n_.pack(side="left", padx=(0, 6))
                where.grid(row=r_ + 1, column=0, columnspan=2, sticky="w")
        for b_ in self.group_btns.values():
            b_.pack_forget()                                           # (all first: grid and pack cannot share a frame)
        for k_, b_ in enumerate(self.group_btns.values()):           # v0.37.36: the five groups on one line, like tabs
            b_.configure(width=6 if not wide else 7, padding=(1, 3) if not wide else (6, 3))   # (narrow: five fit the card's width)
            b_.grid(row=0, column=k_, padx=(0, 3), pady=(0, 0 if wide else 3))
        for rb_ in (self.rb_brush, self.rb_box, self.rb_lasso):
            rb_.configure(width=9 if wide else 8, padding=(8, 5) if wide else (2, 5))
        for sc_ in (self.scl_str, self.scl_brush):
            sc_.configure(length=150 if wide else 110)
        if wide:                                                        # (v0.37.27: what Strength means - beside the slider, or on its name's line)
            self.lbl_str.pack(side="left", padx=(6, 0))
        else:
            self.lbl_str.pack_forget()
        self._sub_layout()

    def _apply_card_rows(self):
        """v0.37.36 ('rows that don't apply are hidden'): with no tool on only the groups show; Select with shows only the ways the tool takes;
        Strength only for a tool that has one; Brush size / Colour match only while Brush or Fill area is chosen."""
        vis = getattr(self, "_row_vis", None) or {}
        for i_, (fr, _names, where) in enumerate(getattr(self, "_card_rows", [])):
            on = vis.get(i_, i_ == 0)
            for w_ in (fr, where):
                if on and not w_.winfo_manager():
                    w_.grid()
                elif not on and w_.winfo_manager():
                    w_.grid_remove()
        if hasattr(self, "sub_box"):
            on = vis.get("sub", False)
            if on and not self.sub_box.winfo_manager():
                self.sub_box.grid()
            elif not on and self.sub_box.winfo_manager():
                self.sub_box.grid_remove()

    def _sub_layout(self):
        """v0.37.1: the tools of the group that is on: three to a line beside the group's name (wide card), or (v0.37.26, the tall card) the name on
        its own line and the tools two to a line under it."""
        if not hasattr(self, "lbl_group"):
            return
        wide = self._card_wide is not False
        if wide:                                                        # v0.37.36: the group's tools are the card's second line
            self.sub_box.grid(row=1, column=0, columnspan=2, sticky="w", pady=(8, 0))
        else:
            self.sub_box.grid(row=2, column=0, columnspan=2, rowspan=2, sticky="w", pady=(8, 0))
        self._apply_card_rows()
        per = 3 if wide else 2
        if wide:
            self.lbl_group.grid(row=0, column=0, columnspan=1, sticky="ne", padx=(0, 10), pady=(4, 0))
        else:
            self.lbl_group.grid(row=0, column=1, columnspan=2, sticky="w", pady=(0, 3))
        self.lbl_group.configure(width=8 if wide else 0, anchor="e" if wide else "w")
        self.sub_box.columnconfigure(3, uniform="sub" if wide else "")   # (v0.37.27: an empty third column of the group took room in the tall card)
        if not wide and hasattr(self, "lbl_tool_hint"):
            self.lbl_tool_hint.configure(wraplength=HINT_WRAP_TALL)
        for n_, rb in enumerate(self.sub_btns):
            rb.grid(row=n_ // per + (0 if wide else 1), column=1 + n_ % per, sticky="ew", padx=(0, 3), pady=(0, 3))

    def toggle_tools_section(self, on=None):
        """v0.37.22: the fix tools are always open (the Hide (F) fold is gone); this only makes sure the tools, and the row of the tool that is on,
        are shown - called when a tool comes on."""
        self.tools_open = True
        if not self._bar2.winfo_manager():
            self._bar2.pack(fill="x")
        if not self._bar2r.winfo_manager():
            self._bar2r.pack(fill="x")
        self._tools_head_text()
        if self._cur_tool() is not None and not self.brush_row.winfo_manager():
            self.brush_row.pack(fill="x")

    def _tools_head_text(self):
        cur = self._cur_tool() if hasattr(self, "_group_on") else None
        self.btn_tools.configure(text="Fix tools" + ("  -  %s" % TOOL_LABEL.get(cur, cur) if cur else ""))

    def _set_fix_buttons(self):
        job = self.jobs[self.idx] if 0 <= self.idx < len(self.jobs) and (not getattr(self, "_finished", False) or self.auto_accept) else None   # (v0.37.48: no page open, no tools)
        self._set_decision_buttons()
        ready = bool(job and job.state == "saved" and job.clean is not None and job.error is None) and not job.conv
        tools = ready or (bool(job) and not job.conv and bool(getattr(self, "_tools_lazy", False)))     # (a processed page shown from its working copy: clicking a tool gets them ready)
        if job is not None and job.conv and not self.auto_accept and not self._conv_locked():     # v0.37.59: a converted page: a click opens it for the tool
            tools = True
        auto_ = tools and not (job is not None and (job.conv or getattr(job, "raw", False)))
        self.btn_fix.configure(state="normal" if tools or self.fix_mode else "disabled")
        self.btn_keep.configure(state="normal" if tools or self.keep_mode else "disabled")
        self.btn_text.configure(state="normal" if tools or self.text_mode else "disabled")
        self.btn_colour.configure(state="normal" if tools or self.colour_mode else "disabled")
        self.btn_recover.configure(state="normal" if tools or self.recover_mode else "disabled")
        self.btn_keepcol.configure(state="normal" if tools or self.keepcol_mode else "disabled")
        self.btn_match.configure(state="normal" if auto_ else "disabled")
        self._refresh_kind_button(job, auto_ or bool(job and not getattr(job, "raw", False) and not job.conv and job.state != "saved" and not job.resave and not self.auto_accept))      # (also before it is processed)
        self._sync_page(job)
        self.btn_sample.configure(state="normal" if tools and not job.conv else "disabled")
        try:                                                              # v0.37.36: the Page \u25be menu's entries follow the old buttons
            for i_, b_ in ((1, self.btn_enrich), (2, self.btn_match), (4, self.btn_sample)):
                self._page_menu.entryconfigure(i_, state="normal" if b_.instate(["!disabled"]) else "disabled")
            for i_ in (5, 6, 7, 8):                                       # (v0.37.53: always in sight, so off when there is no page they could work on)
                self._page_menu.entryconfigure(i_, state="normal" if job is not None and not job.conv else "disabled")
        except Exception:
            pass
        self._page_menu_live()
        self.btn_specks.configure(state="normal" if tools or self.specks_mode else "disabled")
        self.btn_repair.configure(state="normal" if tools or self.repair_mode else "disabled")
        self.btn_redraw.configure(state="normal" if tools or self.redraw_mode else "disabled")
        self.btn_bold.configure(state="normal" if tools or self.bold_mode else "disabled")
        self.btn_tape.configure(state="normal" if tools or self.tape_mode else "disabled")
        self.btn_pen.configure(state="normal" if tools or self.pen_mode else "disabled")
        self.btn_dots.configure(state="normal" if tools or self.dots_mode else "disabled")
        self.btn_black.configure(state="normal" if tools or self.black_mode else "disabled")
        self.btn_pencil.configure(state="normal" if tools or self.pencil_mode else "disabled")
        self.btn_eraser.configure(state="normal" if tools or self.eraser_mode else "disabled")
        self.btn_tint.configure(state="normal" if tools or self.tint_mode else "disabled")
        self.btn_trim.configure(state="normal" if tools else "disabled")
        self.btn_undo.configure(state="normal" if ready and (job.history or job.reset_snap or job.step_undo) else "disabled")
        self.btn_redo.configure(state="normal" if ready and self._redo_ok(job) else "disabled")
        self.btn_peek.configure(state="normal" if ready and job.history else "disabled")
        settled = ready and job.done.is_set()
        self.btn_full.configure(state="normal" if settled and (job.edits or job.baked or job.history or job.overrides or job.preset is not None) else "disabled")

    def _set_nav(self):
        n = len(self.jobs)
        pool = self._pool()
        has_prev = bool(n) and any(k < self.idx for k in pool)
        has_next = bool(n) and any(k > self.idx for k in pool)
        locked = self._conv_locked()                           # v0.37.14 ('Next and Back to the sides of the big picture are still accessible'): greyed
        k_ = self._next_unsaved(self.idx, back=False) if n and 0 <= self.idx < n and not self.review_only else None
        pull_ = has_next if self.review_only else (k_ is not None and k_ != self.idx)   # v0.37.36: Return to Queue has a page to bring in
        if not self.review_only and n and 0 <= self.idx < n and not getattr(self, "_finished", False):   # v0.37.57: ... or this page to put back
            pull_ = pull_ or self._can_requeue(self.jobs[self.idx]) or getattr(self.jobs[self.idx], "requeued", False)
        for b, on in ((self.btn_first, has_prev), (self.btn_next, pull_), (self.btn_last, has_next)):   # while converting
            b.configure(state="normal" if on and not locked else "disabled")
        self._set_decision_buttons()                           # (v0.37.36: Push to Completed, beside the picture)
        self._sync_page_card()
        nflag = len(self.flagged_pending())
        self.btn_review.configure(text="Flagged (%d)" % nflag, state="normal" if nflag or self.review_only else "disabled")
        self.lbl_pos.configure(text=("Page %d of %d" % (self.idx + 1, n)) if n and 0 <= self.idx < n else "")
        if self.auto_accept or self._paused:                   # v0.36.94: 'Finishing: page X of N ... about N min left' follows the page on screen
            self._pack_book()

    def _redraw_both(self):
        self.pane_o.redraw()
        self.pane_c.redraw()

    def fit(self):
        self.view.update(fit=True, cx=0.5, cy=0.5)
        self._redraw_both()

    # -- loading a batch (a folder, or any number of selected image files)
    def choose_folder(self):
        """Open one folder or several (each is cleaned as its own comic)."""
        FoldersDialog(self, self._begin, cc.load_config().get("last_folder") or None, self.output_root or None)

    def choose_files(self):
        fs = filedialog.askopenfilenames(
            initialdir=cc.load_config().get("last_folder") or None,
            title="Select comics (.cbz) or page images (hold Ctrl or Shift to choose several)",
            filetypes=[("Comics and images", "*.cbz *.jpg *.jpeg *.png *.webp *.bmp *.tif *.tiff"), ("Comics (.cbz)", "*.cbz"),
                       ("Images", "*.jpg *.jpeg *.png *.webp *.bmp *.tif *.tiff"), ("All files", "*.*")])   # (v0.37.39: .cbz too)
        if fs:
            self._begin([Path(f) for f in fs])

    def _begin(self, inputs):
        if self.jobs and not self._ok_to_drop("Open other pages?", "Open the other pages"):
            return
        self._walk_off()
        while True:
            try:
                pairs, out, desc = cc.plan_inputs(inputs, False, self.output_root or None)
            except (OSError, zipfile.BadZipFile) as e:          # a file or folder that is missing / cannot be read (v0.37.39: or a broken .cbz)
                messagebox.showerror(APP_TITLE, "Could not read the pages: %s" % e)
                return
            except ValueError as e:                             # the output location is not usable
                messagebox.showerror(APP_TITLE, str(e))
                d = filedialog.askdirectory(title="Choose where cleaned pages should be saved")
                if not d:
                    return
                self.output_root = d
                cc.save_config({"output_root": d})
                continue
            if not pairs:
                messagebox.showinfo(APP_TITLE, "No images (jpg, png, webp, bmp, tif) were found.")
                return
            folders = sorted({rel.parts[0] for _, rel in pairs}, key=cc.natural_key)
            break
        self._where = [str(out / f) for f in folders]
        self._tok += 1                         # whatever was going on with the pages loaded before has nothing to do with these
        self._final_tok += 1
        self.sel, self._anchor = set(), None
        self._finalizing, self._final, self._shown = False, [], None
        self._final_box_close()
        self._stop_timers()
        self.review_only = False
        self.review_var.set(False)
        self._fresh_work()
        self.cleaner.clear()
        self.cleaner.set_batch([p for p, _ in pairs], [rel.parts[0] for _, rel in pairs])
        self.out_dir = out
        self.jobs = [Job(p, rel) for p, rel in pairs]
        for k, j in enumerate(self.jobs):
            j.work = "%05d" % (k + 1)
        try:
            first = Path(inputs[0])
            self._folder_key = str(first.resolve()) if len(inputs) == 1 else "|".join(sorted(str(Path(i).resolve()) for i in inputs))
            cc.save_config({"last_folder": str(first if first.is_dir() else first.parent)})
        except Exception:
            self._folder_key = ""
        seen_folders = set()
        for j in self.jobs:                    # the first page of each folder is its cover (several folders are several comics)
            if j.rel.parts[0] not in seen_folders:
                seen_folders.add(j.rel.parts[0])
                sibs_ = [x.rel.name for x in self.jobs if x.rel.parts[0] == j.rel.parts[0]]
                j.cover = first_page_is_cover(j.rel.name, sibs_)    # v0.37.24: not when its name says it is a later page (16.jpg)
        for j in self.jobs:                    # hand edits from an earlier session, on pages not saved yet
            try:
                saved = self._edits_db.get(str(j.path.resolve()))
            except Exception:
                saved = None
            if isinstance(saved, list):                 # a damaged or hand-edited file must not bring a bad edit in
                good = [e for e in saved if isinstance(e, dict) and isinstance(e.get("kind"), str)]
                j.raw = any(e["kind"] == RAW_MARK for e in good)      # (v0.37.59: they were made on the converted page: they go on that again)
                j.protect = next((list(e.get("areas") or []) for e in good if e["kind"] == PROTECT_MARK), [])      # v0.37.62
                good = [e for e in good if e["kind"] not in (RAW_MARK, PROTECT_MARK)]
                j.raw = j.raw and bool(good)
                j.want_sig = job_sig(j)
                if good:
                    j.edits = good
        self.thumbs.add([j.path for j in self.jobs])
        self._summary_shown = False
        self._sheet_due = False
        self.idx = 0
        self._recent = []
        self._set_batch(False)
        self._done0, self._err0 = len(self.saver.done), len(self.saver.errors)
        self._old0 = (len(self.saver.old_gone), len(self.saver.old_left))
        self._sample0 = self.sampler.count()               # this run's automatic test samples are counted from here
        self._folder_parts = (desc, out)
        self._set_folder("%s   ->   %s" % (desc, out))
        self._leave_recipe()
        used = self._use_recipe(folders)                   # v0.37.40: the series' book recipe, if one was saved
        there = self._carry_on()
        if there:
            self.idx = next((k for k, j in enumerate(self.jobs) if j.state == "pending"), 0)
        self.show(self.idx)                    # v0.36.71: the original only; nothing is cleaned until Process is clicked
        self.status.configure(text="%d page(s) loaded, nothing is running. %sTick %s on pages that should only change file type, then press Enter on each page, "
                                   "or click %s to do them all." % (len(self.jobs), ("Book recipe '%s' used (More > Book recipes). " % used) if used else "",
                                                                    CONV_TEXT, CLEAN_ALL_TEXT))
        if there:
            left = len(self.jobs) - there
            self.status.configure(text="%d page(s) were saved before and are in COMPLETED. %s" % (there, "%s does the other %d." % (CLEAN_ALL_TEXT, left) if left else
                                                                                                 "Click one to look at it or work on it."))

    def _saved_before(self):
        """v0.37.54: the pages that have a saved file in the output folder, of the file type chosen and newer than the page itself (for a .cbz: than the .cbz), with
        no hand fixes that wait to be saved."""
        out = []
        for j in self.jobs:
            try:
                src = cc.cbz_source_of(j.path.parent) or j.path
                st = self._out(j).stat()
                if st.st_size > 0 and st.st_mtime >= src.stat().st_mtime and not j.edits:
                    out.append(j)
            except OSError:
                pass
        return out

    def _carry_on(self):
        """v0.37.54: a book that was partly done in an earlier session (or before a crash): offer to go on with the rest. Every page counted as not done, so a
        long batch began again from page 1. Returns how many pages are taken as finished."""
        there = self._saved_before()
        if not there:
            return 0
        n, left = len(there), len(self.jobs) - len(there)
        text = ("%d of these %d pages are already saved in the output folder, from an earlier time.\n\nCarry on leaves them as they are (they are in COMPLETED, where you "
                "can still open one) and only the other %d are to do." % (n, len(self.jobs), left) if left else
                "All %d pages are already saved in the output folder, from an earlier time.\n\nOpen as finished puts them in COMPLETED, where you can look at them or work "
                "on one." % n)
        if ask_choice(self, APP_TITLE, text + "\n\nStart again does every page anew and replaces the saved ones.",
                      [("Carry on with the other %d" % left if left else "Open as finished", "yes"), ("Start again", "no")], default=0, cancel="no") != "yes":
            return 0
        for j in there:
            j.state, j.stage_gone, j.earlier = "saved", True, True
            j.generation, j.done_sig = self.cleaner.generation, j.want_sig
            j.saved_sig, j.final = self._edit_sig(j), self._final_key(j)
            if getattr(self, "canvas_era", "off") != "off":
                j.canvas_ref = {"info": None}                        # (saved on a larger canvas: the fix tools must not go on from that file)
            j.done.set()
        return n

    # -- v0.37.40: book recipes
    def _leave_recipe(self):
        """v0.37.54: the settings a book recipe brought are that series' only: the next book starts from your own again (they stayed for every book after it, and
        its file type for good). A setting changed by hand meanwhile is kept."""
        was, self._own = getattr(self, "_own", None), None
        if was is None:
            return
        opts, fmt, r_opts, r_fmt = was
        if self.opts == r_opts and opts != r_opts:
            self.opts = opts
            self.cleaner.set_options(self._default_opts())
        if self.fmt.get() == r_fmt and fmt != r_fmt:
            self.fmt.set(fmt)

    def _recipes(self) -> dict:
        r = cc.load_config().get("recipes")
        return r if isinstance(r, dict) else {}

    def _use_recipe(self, folders):
        """When every comic opened is of one series that has a recipe, start from it: its settings, file type and page types. Returns the
        series name, or None."""
        names = {series_name(f) for f in folders}
        if len(names) != 1:
            return None
        name = names.pop()
        rec = self._recipes().get(name)
        if not isinstance(rec, dict):
            return None
        own = (self.opts, self.fmt.get())
        new = recipe_options(rec, self.opts)
        if new != self.opts:
            self.opts = new
            self.cleaner.set_options(self._default_opts())
        if rec.get("format") in FMT_LABELS:
            self.fmt.set(rec["format"])
        if recipe_page_kinds(rec, self.jobs):
            for j in self.jobs:
                if j.overrides:
                    j.opts = self._job_opts(j)
                    j.want_sig = job_sig(j)
        self._own = own + (self.opts, self.fmt.get())
        self._recipe_used = name
        return name

    def save_recipe(self):
        """More > Save as book recipe: this book's settings, file type and page types, named for its series (asked, the series filled in)."""
        if not self.jobs:
            self.status.configure(text="Open a comic first: a recipe is made from the book on screen.")
            return
        folders = sorted({j.rel.parts[0] for j in self.jobs if len(j.rel.parts) > 1}) or [self.jobs[0].path.parent.name]
        from tkinter import simpledialog
        name = simpledialog.askstring(APP_TITLE, "Save this book's settings, file type and page types as the recipe for the series:\n"
                                                 "(the next issue of it you open starts from them)", initialvalue=series_name(folders[0]), parent=self)
        name = (name or "").strip()
        if not name:
            return
        recs = self._recipes()
        recs[name] = recipe_from(self.opts, self.fmt.get(), self.jobs)
        cc.save_config({"recipes": recs})
        self.status.configure(text="Book recipe '%s' saved. A comic of that series you open next starts from it." % name)

    def find_damage(self):
        """v0.37.41 Page > Find damage (F): look for pen / pencil marks on the cleaned page on screen (cc.find_damage) and list them, each
        ticked, with the page before and after; the ticked ones are fixed (each its own Pen / pencil edit, undoable with Z), the rest left."""
        if self._fix_converted(self.find_damage):
            return
        if self._when_tools_ready(self.find_damage):
            return
        job = self._cur()
        if job is None or job.clean is None:
            self.status.configure(text="Find damage: open a cleaned page first (it looks at the cleaned page).")
            return
        self.status.configure(text="Looking for pen marks, stains, tape and folds on this page...")
        self.update_idletasks()
        sug = cc.find_damage(job.clean) + cc.find_folds(job.clean) + cc.find_stains(job.clean)      # v0.37.63: more than pen marks
        if not sug:
            self.status.configure(text="Find damage: nothing found on this page. For something it missed, use Stain (X), Tape smudge (G), Tear / crease (B) or Pen / pencil (K).")
            return None
        rows = []
        for d in sug:
            got = self._damage_fix(job, d)
            if got is not None:
                new, edit = got
                new = keep_safe(job.clean, cc.to_u8(new), protect_rings(job)[0]) if job.protect else cc.to_u8(new)
                if new is not None:
                    rows.append(dict(d, after=new, edit=edit))
        if not rows:
            self.status.configure(text="Find damage: nothing on this page could be fixed on its own.")
            return None
        self.status.configure(text="Find damage: %d place(s) that may be damage. Tick the ones to fix." % len(rows))
        return DamageDialog(self, job, rows, self._fix_damage)

    DAMAGE_KEY = {"pen": "pen_marks", "stain": "fixes", "tape": "tape_smudges", "crease": "repairs"}

    @staticmethod
    def _damage_fix(job, d):
        """v0.37.63: a suggestion of Find damage fixed on the page as it is now: (picture, the edit), or None when its tool can do nothing useful there."""
        f = job.clean.astype(np.float32) / 255.0
        k = d["kind"]
        if k == "pen":
            out, n = cc.remove_pen_marks(f, d["box"])
            return (out, {"kind": "pen", "box": tuple(d["box"]), "found": True}) if n else None
        if k == "crease":
            out, n = cc.repair_area(f, d["poly"], 1.0)
            edit = {"kind": "repair", "poly": [tuple(p) for p in d["poly"]], "sens": 1.0, "found": True}
            return (out, edit) if n and cc.seen(f, out, cc.poly_mask(f.shape, d["poly"]), 0.03) else None
        x0, y0, x1, y1 = cc._box_px(d["box"], *f.shape[:2])
        lit = lambda a: float(np.percentile(cv2.cvtColor(np.ascontiguousarray(a[y0:y1, x0:x1, :3]), cv2.COLOR_RGB2LAB)[..., 0], 40))
        for kind in (("tape", "fix") if k == "tape" else ("fix",)):
            edit = {"kind": kind, "box": tuple(d["box"]), "found": True}
            if kind == "fix":
                edit["ref"] = None
            r = apply_edit(job.clean, job.ref, job.base, edit)
            if r is not None and lit(r[0].astype(np.float32) / 255.0) > lit(f) + 1.5:      # (a stain that is lifted is lighter after it)
                return r[0].astype(np.float32) / 255.0, edit
        return None

    def _fix_damage(self, job, rows):
        """Fix the ticked suggestions on `job` (still the page on screen), each as its own Pen / pencil edit."""
        if job is not self._cur() or job.clean is None:
            self.status.configure(text="Find damage: the page changed; open it again and look again.")
            return 0
        done = 0
        for d in rows:
            got = self._damage_fix(job, d)
            if got is not None:
                n_ = len(job.edits)
                self._commit_edit(got[0], self.DAMAGE_KEY[d["kind"]], "Fixed (found by Find damage). Z undoes, V compares.", got[1])
                done += len(job.edits) > n_
        self.status.configure(text="Find damage: %d place(s) fixed. Z undoes the last one, V compares." % done)
        return done

    def open_recipes(self):
        """More > Book recipes: the saved recipes; one can be deleted."""
        RecipesDialog(self)

    def _ok_to_drop(self, title, go):
        """Asked before the loaded pages are let go of (other pages, Start over): True when no cleaned page would be lost, or the person agrees."""
        if not self._finalizing:
            self._stash(self._page())
        lost = self._unfinal()
        conv = sum(1 for j in self.jobs if j.conv and self._saving(j))
        if conv and not self._finalizing:                            # v0.37.54: hundreds of pages still to be converted were dropped without a word
            return ask_choice(self, APP_TITLE, "%s\n\n%d page(s) are still being converted. That stops: the pages not written yet are NOT saved%s.\n\nPages already "
                              "saved stay saved." % (title, conv, ", and %d cleaned page(s) not saved yet are lost" % len(lost) if lost else ""),
                              [(go, "yes"), ("Keep working", "no")], default=1, cancel="no") == "yes"
        if not lost and not self.auto_accept:
            return True
        shown = ", ".join(str(self.jobs.index(j) + 1) for j in lost[:10]) + (", ..." if len(lost) > 10 else "")
        what = ("%d cleaned page(s) are not saved yet (page %s). They are lost unless you click %s first; hand fixes are remembered for the next time you process these pages." % (len(lost), shown, FINAL_TEXT)
                if lost else "Pages are still being processed. That stops, and what is not saved is lost.")
        return ask_choice(self, APP_TITLE, "%s\n\n%s\n\nPages already saved stay saved." % (title, what), [(go, "yes"), ("Keep working", "no")], default=1, cancel="no") == "yes"

    def _stop_timers(self):
        for attr in ("_rerun_id", "_resave_after"):
            h = getattr(self, attr, None)
            if h is not None:
                try:
                    self.after_cancel(h)
                except Exception:
                    pass
                setattr(self, attr, None)

    def start_over(self):
        """Master reset: forget the loaded pages and everything done to them in this session and go back to the opening screen
        (for a wrong folder). Saved pages stay saved, originals are never touched, Settings are kept."""
        if not self.jobs:
            self.status.configure(text="Nothing is loaded yet. Open a folder or add images to begin.")
            return
        n = len(self.jobs)
        n_saved = sum(1 for j in self.jobs if j.final is not None)
        if not self._finalizing:
            self._stash(self._page())
        n_lost = len(self._unfinal())
        n_edit = sum(1 for j in self.jobs if j.edits)
        wait = 0 if any(j.conv and self._saving(j) for j in self.jobs) else self.saver.pending()
        n_conv = sum(1 for j in self.jobs if j.conv and self._saving(j))
        msg = ("Start over?\n\nThis clears the %d loaded page(s) and everything done to them in this session: hand edits (%d page(s)), "
               "strengths, tick boxes (Convert only too) and colour choices. You will be back at the opening screen to choose a folder again.\n\n"
               "%sPages already saved (%d) stay saved, your original files are never changed, and your Settings are kept.%s"
               % (n, n_edit, ("%d CLEANED PAGE(S) ARE NOT SAVED YET and would be lost. Click %s first to keep them.\n\n" % (n_lost, FINAL_TEXT)) if n_lost else ("%d PAGE(S) ARE STILL BEING CONVERTED. That stops: the pages not written yet are not saved.\n\n" % n_conv) if n_conv else "", n_saved, ("\n\n%d page(s) still being saved will finish saving first." % wait) if wait else ""))
        if ask_choice(self, APP_TITLE, msg, [("Start over", "yes"), ("Keep working", "no")], default=1, cancel="no") != "yes":
            return
        self._reset_everything()

    def _reset_everything(self):
        """The work of start_over (no question asked): back to the state of a freshly opened program, Settings and saved files untouched."""
        self._paused, self._run, self._run_issue = False, None, None    # v0.37.52: (a paused run ends here: its pages are gone)
        self._set_batch(False)
        self._walk_off()
        self._tok += 1                                       # any wait-for-page loop that is running stops
        self._final_tok += 1
        self.sel, self._anchor = set(), None
        self._finalizing, self._final, self._shown = False, [], None
        self._final_box_close()
        self._stop_timers()
        for t in self.TOOL_HINTS:                            # every hand-fix tool off
            setattr(self, t + "_mode", False)
        try:
            self._sync_tools()
        except Exception:
            pass
        self.cleaner.clear()
        self.cleaner.set_batch([], None)                     # (also forgets the matching of the pages to each other)
        try:                                                 # hand edits and the 'carry on where you left off' spot of these pages are dropped
            for j in self.jobs:
                self._edits_db.pop(str(j.path.resolve()), None)
            save_edits(self._edits_db)
            if self._folder_key:
                self._last_pages.pop(self._folder_key, None)
                cc.save_config({"last_pages": self._last_pages})
        except Exception:
            pass
        for j in self.jobs:
            self._release(j)
        self.jobs = []
        self.idx = -1
        self._fresh_work()
        self.var_auto.set(False)
        self._batch_failed, self._where = [], []
        self._folder_key = ""
        self._finished = False
        self._tools_lazy, self._pending_tool = False, None
        self._summary_shown = False
        self._sheet_due = False
        self.review_only = False
        self.preset_name = "normal"
        self._shown_stages = -1
        self._done0, self._err0 = len(self.saver.done), len(self.saver.errors)
        self._old0 = (len(self.saver.old_gone), len(self.saver.old_left))
        self._sample0 = self.sampler.count()               # this run's automatic test samples are counted from here
        try:
            self.assistant.show_report("No page open", [], message="Open a folder or add images to begin.", status="")
            self.assistant.show_steps([], [], (0, 0), enabled=False, note="Open a folder or add images to begin.")
        except Exception:
            pass
        self.view.update(fit=True, zoom=1.0, cx=0.5, cy=0.5)
        self.pane_o.empty_text = self.pane_c.empty_text = getattr(self, "_welcome", "")
        for pane in (self.pane_o, self.pane_c):
            pane.set_image(None)
        self.pane_c.set_marks(None, None)
        self.pane_c.title = self._done_title()
        self.lbl_busy.place_forget()
        self._set_folder(FOLDER_WELCOME)
        self.lbl_page.configure(text="")
        self._set_info("")
        self.progress.configure(maximum=1, value=0)
        self._set_controls(False)
        self.refresh_strip()
        self.status.configure(text="Cleared. Open a folder or add images to start again.")

    def open_settings(self):
        SettingsDialog(self, self.opts, self.apply_options, self.output_root, self.auto_sample, self.set_auto_sample)

    def _root_conflict(self, root):
        return next((j for j in self.jobs if (root / j.rel).parent == j.path.resolve().parent), None)

    def _default_opts(self):
        """What a page without choices of its own is cleaned with: the base settings plus the 'all pages' strength."""
        return job_options(self.opts, self.preset_name)

    def _job_opts(self, j):
        """Options for one page, or None when it simply follows the default (page strength falls back to the 'all pages'
        strength; the page's switched-off steps and other overrides are applied on top)."""
        if not (j.preset or j.overrides):
            return None
        return job_options(self.opts, j.preset or self.preset_name, j.overrides)

    def apply_options(self, opts, root=None):
        if opts != self.opts:                                 # Settings were really changed: they replace page choices
            self._stash(self._page())
            self.opts = opts
            again = False
            done = [j for j in self.jobs if j.state == "saved" and not j.conv and not j.raw]
            redo = bool(done) and not self._busy_now() and ask_choice(        # v0.36.71: nothing is cleaned again without being asked for
                self, APP_TITLE, "Use the new settings on the %d page(s) already cleaned?\n\nThey are cleaned again (your hand fixes are put back, step choices made for a single page are not). "
                                 "Pages not processed yet use the new settings in any case. Nothing is saved until you click %s." % (len(done), FINAL_TEXT),
                [("Clean them again", "yes"), ("Keep them as they are", "no")], default=1, cancel="no") == "yes"
            for j in self.jobs:
                if j.state != "saved" or (redo and j in done):
                    j.preset, j.overrides, j.opts, j.recommended, j.steps = None, {}, None, [], None
                    j.want_sig = job_sig(j)
                    if j.state == "saved":
                        j.resave, j.resave_asked, again = True, False, True
            self.cleaner.set_options(self._default_opts())
            if again:
                self._start_resave()
        if root is not None and root != self.output_root:
            new = Path(root).resolve() if root else (
                cc.default_output_root(self.jobs[0].path.resolve().parent) if self.jobs else None)
            if new is not None and self.jobs and self._root_conflict(new):
                messagebox.showerror(APP_TITLE, "That location would save into the same folder as the originals. "
                                               "Choose a different output location.")
            else:
                self.output_root = root
                cc.save_config({"output_root": root})
                if new is not None and self.jobs:          # pages saved from now on go to the new place
                    self.out_dir = new
                    self._where = sorted({str(new / j.rel.parts[0]) for j in self.jobs})
                    self._set_folder("%s" % new)
                self.status.configure(text="Output location: %s" % (root or "default (a 'Cleaned' folder next to the originals)"))
        if self.idx >= 0:
            self.show(self.idx)

    # -- paging
    def _lookahead(self):
        """How many pages after the one on screen are cleaned ahead of time: enough to keep every cleaning thread busy (more during Accept all)."""
        try:
            return max(2, int(self.cleaner.n_workers) + (2 if self.auto_accept else 1))
        except Exception:
            return 2

    def _saved_on_demand(self, job):
        """A page that is saved, unchanged since, and no longer in memory: it is shown from its saved copy and is cleaned again only
        when a fix tool is asked for (v0.36.31; before that it was cleaned again every time it was opened, and the next few pages
        ahead of it too, which made paging through finished pages slow)."""
        return self._settled(job) and job.clean is None

    def _settled(self, job):
        """A page that is saved and has not been changed since (no hand edit, no strength / switched-off step of its own changed, nothing
        waiting to be saved again, no error): its saved copy, or the pictures still in memory from when it was saved, ARE its result. A later
        change of Settings or of the strength for all pages reaches it only when you ask (Match colour, Enrich, Save changes...): it used to
        count as 'out of date' and was cleaned all over again every time it was opened (v0.36.43)."""
        return job.state == "saved" and not job.resave and not job.error and not self._changed_since_save(job)

    def _saved_in_memory(self, job):
        """A settled page whose pictures are still in memory (a fix tool was opened on it, or it is one of the last few looked at): it is shown
        as it is, even if the settings generation has moved on since it was cleaned. Its own settings must still match (a page option that was just
        changed and changed back could otherwise show a half-finished run)."""
        return self._settled(job) and job.clean is not None and job.orig is not None and job.done_sig == job.want_sig

    def _prefetch(self, start, count=2):
        for k in range(start, min(start + count, len(self.jobs))):
            j = self.jobs[k]
            if self._saved_on_demand(j) or self._saved_in_memory(j):
                continue
            if j.conv or (j.state != "saved" and not j.resave and not (self.auto_accept and j.state == "pending" and self._in_run(j))):
                continue                                                  # v0.36.71: a waiting page is cleaned only when Process asks for it
            if j.error and j.done.is_set() and j.generation == self.cleaner.generation and j.done_sig == j.want_sig:
                continue                                                  # it could not be cleaned a moment ago: not again and again
            if j.generation != self.cleaner.generation or j.clean is None or j.done_sig != j.want_sig:
                self.cleaner.request(j, -1 if k == self.idx else k)       # the page on screen always goes first, whatever else is waiting

    def next_page(self):
        """The next page of a running Process: every page that waits and is not ticked Convert only."""
        if not self.auto_accept:                                          # stopped: stay where we are
            return
        if self.saver.pending() >= 3 + 2 * self.saver.n_workers:          # do not let pages pile up in memory
            self.status.configure(text="Keeping the processed pages...")
            self.after(150, self.next_page)
            return
        pending = [k for k, j in enumerate(self.jobs) if j.state == "pending" and not j.conv and not j.held and self._in_run(j)]   # (v0.37.52)
        if not pending:
            self.finish()
            return
        self.idx = next((k for k in pending if k > self.idx), pending[0])     # next waiting page
        self.show(self.idx)

    def _book_check(self):
        """Flags the page that differs from the rest of its folder (size, paper colour, a lone digital page). Only a hint: the page is not changed."""
        books = {}
        for j in self.jobs:
            books.setdefault(j.rel.parts[0] if len(j.rel.parts) > 1 else "", []).append(j)
        for js in books.values():
            reps = [dict(j.report or {}, error=None) if (j.report and j.state == "saved" and not j.conv and not getattr(j, "error", None)) else {} for j in js]
            for i, why in cc.book_outliers(reps).items():
                j = js[i]
                if "book check:" in (j.review or ""):
                    continue
                j.review = (j.review + "; " if j.review else "") + "book check: " + why
                j.reviewed = False

    def flagged_pending(self):
        """Pages the cleaner flagged for a check that the person has not dealt with yet."""
        return [k for k, j in enumerate(self.jobs) if needs_check(j)]

    def _pool(self):
        """Page numbers that Back / Next / First / Last move between (all pages, or only the flagged ones)."""
        if self.review_only:
            return sorted(set(self.flagged_pending()) | ({self.idx} if 0 <= self.idx < len(self.jobs) else set()))
        return list(range(len(self.jobs)))

    def _conv_locked(self):
        """v0.37.13 ('Maybe we should not allow navigation to a new page while images are processing? ... They have a pause and stop if they need to
        move'): converted pages are being saved and not paused - the picture follows them; Pause or Stop in the save window frees it."""
        return bool(getattr(self, "_conv_batch", None)) and not getattr(self, "_conv_paused", False)

    def _nav_blocked(self):
        if not self._conv_locked():
            return False
        live = [j for j in self._conv_batch if j in self.jobs]
        done = sum(1 for j in live if self._saved_now(j) and not self._saving(j))
        self.status.configure(text="Saving converted pages, %d of %d. Pause or Stop in the save window to move to another page." % (done, len(live)))
        w = getattr(self, "_save_win", None)
        if w is not None and w.winfo_exists():
            w.deiconify(); w.lift()
        return True

    def _goto(self, k, follow=False):
        if not follow and self._nav_blocked():
            return
        if getattr(self, "auto_accept", False) and not follow:   # v0.37.35 (harden): opening another page during Process stopped the run without a word
            self.accept_all()                              # and left the button saying Stop: now it stops the same way the Stop button does ...
            self.after(0, lambda: self.status.configure(    # ... and says so (after the page has been shown)
                text="Processing paused because another page was opened. Pages already processed are kept; press the Process button to carry on "
                     "with the rest."))
        self._set_batch(False)
        self.sel, self._anchor = set(), k                 # (Ctrl / Shift + click put the picked pages back after this)
        self.idx = k
        self.show(k)

    def pull_queue(self):
        """v0.37.36 (the page belt): Return to Queue - the page on screen goes back to the queue (not saved; it keeps its changes and waits) and
        the next page that waits (not saved, or waiting for your OK) comes onto the picture. While only the flagged pages are shown, it goes to
        the next flagged page as before.
        v0.37.57 ('I hit return to queue. It went to pending review. I did this again for a second page and both disappeared'): it only moved on to
        another page; the page itself stayed in COMPLETED, or went to NEEDS REVIEW when it had been changed. Now a cleaned page goes to QUEUE and
        stays there; the pages you put back are not brought in by themselves, so with nothing else waiting the picture is empty."""
        if self.review_only:
            self.go(1)
            return
        if self._nav_blocked() or not self.jobs or not (0 <= self.idx < len(self.jobs)):
            return
        i, job, here = self.idx, self.jobs[self.idx], not getattr(self, "_finished", False)
        if here and self._can_requeue(job):
            self._stash(job)                                   # a change made on the page is kept first
            job.requeued = True
        own = here and getattr(job, "requeued", False)
        k = self._next_unsaved(i, back=False)
        if own and k is None:
            self._end_view("Page %d is in QUEUE.\nClick a page in QUEUE to work on it." % (i + 1))
            self._sync_counts()
        elif k is not None and k != i:
            self._goto(k)
        if own:
            self.status.configure(text="Page %d is back in QUEUE, with its changes. Click it there to work on it again." % (i + 1))
        elif k is None or k == i:
            self.status.configure(text="Nothing else waits in the queue." if k is None else
                                  "This is the only page that waits. Push to Completed (Enter) saves it.")

    def _can_requeue(self, job):
        """v0.37.57: a page that is cleaned (or converted) can be put back in QUEUE; one not cleaned yet is there already."""
        return not self.auto_accept and (job.state == "saved" or bool(job.conv)) and not getattr(job, "requeued", False)

    def _completed_order(self):
        """v0.37.36: the pages in COMPLETED, the last one saved first (pages saved before this session, which have no push number, come after,
        the latest page first)."""
        left = set(self._converting_now() + self._convert_waiting())   # (v0.37.50: a page to convert whose file is not written yet is in QUEUE)
        ks = [k for k, j in enumerate(self.jobs) if (self._saved_now(j) or self._saving(j)) and k not in left and not getattr(j, "requeued", False)]
        return sorted(ks, key=lambda k: (-int(getattr(self.jobs[k], "push_seq", 0) or 0), -k))

    def pull_completed(self):
        """v0.37.36: bring the last page saved back onto the picture to edit it again; pressed again, the one saved before it. Nothing is saved
        by moving (the page on screen keeps its changes and waits)."""
        if self.review_only:
            self.go(-1)
            return
        if self._nav_blocked() or not self.jobs or not (0 <= self.idx < len(self.jobs)):
            return
        order = self._completed_order()
        if self.idx in order and not getattr(self, "_finished", False):         # on a completed page: the one saved before it
            pos = order.index(self.idx)
            k = order[pos + 1] if pos + 1 < len(order) else None
        else:
            k = order[0] if order else None
        if k is None:
            self.status.configure(text="Nothing is in COMPLETED yet: Push to Completed (Enter) saves the page on screen." if not order else
                                  "This is the first page you saved: nothing older in COMPLETED.")
            return
        self._goto(k)

    def go(self, delta):
        """Back / forward through the pages to preview them. Nothing is saved or skipped by moving."""
        if self._nav_blocked():                                # (v0.37.13: not while converted pages are being saved)
            return
        if not self.jobs or not (0 <= self.idx < len(self.jobs)):
            return
        pool = self._pool()
        cand = [k for k in pool if (k > self.idx if delta > 0 else k < self.idx)]
        if cand:
            self._goto(min(cand) if delta > 0 else max(cand))

    def go_first(self):
        pool = self._pool()
        if self.jobs and pool and pool[0] != self.idx:
            self._goto(pool[0])

    def go_last(self):
        pool = self._pool()
        if self.jobs and pool and pool[-1] != self.idx:
            self._goto(pool[-1])

    def toggle_review(self):
        if self.review_var.get():
            self.enter_review()
        else:
            self.exit_review()

    def enter_review(self):
        """Show only the pages flagged for a check; the cleaner's reason and the step to try are highlighted."""
        flagged = self.flagged_pending()
        if not flagged:
            self.review_only = False
            self.review_var.set(False)
            self.status.configure(text="No flagged pages left to review.")
            self._set_nav()
            return
        self.review_only = True
        self.review_var.set(True)
        self._set_batch(False)
        self.idx = next((k for k in flagged if k >= self.idx), flagged[0])
        self.status.configure(text="Reviewing %d flagged page(s). Pages with no issues are hidden. Fix what needs fixing; Enter goes to the next one." % len(flagged))
        self.show(self.idx)

    def exit_review(self, message=None):
        self.review_only = False
        self.review_var.set(False)
        self._set_nav()
        self.status.configure(text=message or "Showing all pages again.")

    def _review_next(self):
        """In review mode, Enter on a flagged page: the next flagged page, or the end of the review."""
        job = self.jobs[self.idx] if 0 <= self.idx < len(self.jobs) else None
        if job is not None:
            job.reviewed = True
        left = self.flagged_pending()
        if not left:
            self.exit_review("All flagged pages have been looked at. %s saves the pages." % FINAL_TEXT)
            self._set_controls(True)
            self.refresh_strip()
            return
        self.idx = next((k for k in left if k > self.idx), left[0])
        self.show(self.idx)

    # -- Page assistant panel: strength slide, live changes (top), recommended settings (bottom)
    def _refresh_changes(self, job=None, i=None):
        self.refresh_strip()
        w = self.assistant
        if job is None:
            if not (0 <= self.idx < len(self.jobs)):
                return
            job, i = self.jobs[self.idx], self.idx
        title = "Page %d of %d:  %s" % (i + 1, len(self.jobs), job.rel.name)
        w.highlight = review_help(job.review)[1] if (job.done.is_set() and job.review) else set()
        idle = not self.auto_accept and not job.resave
        w.loose = []
        if job.conv and not self.auto_accept:
            w.show_report(title, [], "The original is saved as: %s. Nothing on the page is changed." % self.fmt_label.get(), status="Convert only: this page is not cleaned")
            w.show_steps([], [], (0, 0), enabled=False, note="Convert only. Untick to bring the cleaned version back." if job.state == "saved" else "Convert only: no steps run.")
        elif job.state == "pending" and idle:
            w.show_report(title, [], WAITING_TEXT, status="Waiting")
            w.show_steps([], [], (0, 0), enabled=False, note="Waiting: process it, or tick Convert only.")
        elif job.error:
            w.show_report(title, [], "Could not process: %s" % job.error, status="Could not clean this page")
            w.show_steps([], [], (0, 0), enabled=False, note="No settings to adjust.")
        elif not job.done.is_set():
            w.show_live(title, self.cleaner.note or "Cleaning this page...", list(job.stages))
            w.show_steps(*self._steps_view(job)[:3], enabled=False, target=self._steps_view(job)[3])
            self._shown_stages = len(job.stages)
        elif getattr(job, "raw", False):
            w.show_report(title, [], "The original, not cleaned, with your fixes on it. Re-clean runs the automatic cleaning.", status="Converted, with your fixes", edits=[edit_label(e) for e in job.edits])
            w.show_steps([], [], (0, 0), enabled=False, note="Converted: no automatic steps.")
            w.show_fixes(self._fix_lines(job))
        elif getattr(job, "earlier", False) and not job.edits:
            w.show_report(title, [], "Saved in an earlier session. The fix tools go on from the saved page; 'Re-clean from original' cleans it anew.", status="Saved earlier")
            w.show_steps([], [], (0, 0), enabled=False, note="Re-clean the page to see and change its steps.")
        else:
            rows = describe_changes(job.report, self.opts)
            _ci = (getattr(job, "canvas_ref", None) or {}).get("info")
            if _ci:
                rows.append(canvas_row(_ci))
            n = sum(1 for r in rows if r[0] is True and r[1] != "Safety check")
            w.show_report(title, rows, status="Finished - %d change(s) applied" % n, edits=[edit_label(e) for e in job.edits])
            rows_, group_, counts_, target_ = self._steps_view(job)
            w.loose = [b for b in self._fix_lines(job) if not rs.KIND_TO_ROW.get(b["kind"])]
            w.show_steps(rows_, group_, counts_, enabled=True, target=target_)
        self._show_picked(job)
        self._show_protect()

    def _note_recommended(self, job):
        """Remember every step the cleaner has recommended for this page, so a step stays listed when it is ticked off."""
        for key in applied_steps(job.report):
            if key not in job.recommended:
                job.recommended.append(key)

    def reprocess_current(self):
        """Clean the page on screen again with its own strength / switched-off steps."""
        self._rerun_id = None
        self._pending_n = 0
        self.assistant.set_pending(0)
        if not (0 <= self.idx < len(self.jobs)):
            return
        job, i = self.jobs[self.idx], self.idx
        self._tools_lazy = False
        job.opts = self._job_opts(job)
        job.want_sig = job_sig(job)
        self._set_controls(False)
        self.lbl_busy.configure(text="Cleaning again...")
        self.lbl_busy.place(relx=0.5, rely=0.5, anchor="center")
        self.cleaner.request(job, -1)
        self._refresh_changes(job, i)
        self._wait(job, i)

    # -- the step list (v0.36.46): rows with a tick box and a value replace the old Gentle - Strong slide. Hand-edit rows (boxes) are rebuilt by
    # replaying the page's edits (fast); engine rows write job.overrides and the page is cleaned again (debounced, with a status line).
    STEP_RERUN_MS = 3600000       # v0.36.65: no quick automatic clean (0.8 s in 0.36.46, 3 s in 0.36.62: 'it quickly cleans'). The page is cleaned when 'Clean now' is pressed, or Save / Next page is; this hour is only a safety net

    def _apply_now(self):
        """'Clean now': clean the page with the changes made so far, without waiting out the pause."""
        if self._rerun_id is not None:
            self.after_cancel(self._rerun_id)
            self.reprocess_current()

    def _sess(self, job):
        """The page's step list (made when first needed). job.edits stays the one store of boxes; job.overrides is derived from the list."""
        if job.steps is None:
            job.steps = rs.RestorationSession(lambda j=job: j.edits, asdict(cc.Options()))
        return job.steps

    @staticmethod
    def _edits_key(job):
        try:
            return json.dumps(job.edits, default=str, sort_keys=True)
        except Exception:
            return repr(len(job.edits))

    def _step_snapshot(self, job):
        """The step list of a page as plain data (switches, row values, which hand-edit boxes are on): what Undo puts back."""
        try:
            sess = self._sess(job)
            return {"switch": dict(sess.switch),
                    "steps": {k: (bool(st.enabled), json.dumps(st.params, sort_keys=True, default=str)) for k, st in sess.steps.items()},
                    "external": json.dumps(sess.external, sort_keys=True, default=str),
                    "boxes": {str(e.get("id")): e.get("enabled", True) is not False for e in job.edits}}
        except Exception:
            return None

    def _step_restore(self, job, snap):
        sess = self._sess(job)
        sess.switch = dict(snap["switch"])
        for k, (en, params) in snap["steps"].items():
            st = sess._step(k)
            if st is not None:
                st.enabled, st.params = en, json.loads(params)
        for k in [k for k in sess.steps if k not in snap["steps"]]:
            sess.steps[k].enabled = True
        sess.external = json.loads(snap["external"])
        for e in job.edits:
            on = snap["boxes"].get(str(e.get("id")), True)
            if on:
                e.pop("enabled", None)
            else:
                e["enabled"] = False

    def _lazy_step_job(self):
        """v0.37.17: the page on screen when it is shown from its saved copy (its cleaned picture not in memory) and its steps can still be
        changed: the change is noted and the page is cleaned with all of them at 'Reprocess'. None otherwise."""
        if not getattr(self, "_tools_lazy", False) or not (0 <= self.idx < len(self.jobs)):
            return None
        job = self.jobs[self.idx]
        if job.conv or job.error is not None or not job.done.is_set() or job.state != "saved":
            return None
        return job

    def _step_job(self, quiet=False):
        """The page on screen when its list may be changed (it has finished cleaning); otherwise None, with the reason in the status line."""
        if self._convert_blocks(quiet) or self._raw_blocks(quiet):
            return None
        job = self._cur() or self._lazy_step_job()
        if job is None or not job.done.is_set() or job.error is not None:
            if not quiet:
                self.status.configure(text="Wait until the page has finished cleaning, then change its steps.")
            return None
        return job

    def _ensure_ids(self, job):
        """Every hand edit gets an id (so its box can be selected in the list); the pending-edits file is written again when that gave new ones."""
        had = [e.get("id") for e in job.edits]
        self._sess(job).ensure_ids()
        if [e.get("id") for e in job.edits] != had:
            self._persist_edits(job)

    def _steps_view(self, job):
        sess = self._sess(job)
        self._ensure_ids(job)
        applied = applied_steps(job.report) if job.clean is not None else {}
        details = {}
        for tid in rs.MAIN_IDS:
            bits = [applied[k] for k in rs.SLOT[tid].switches if k in applied]
            if bits:
                details[tid] = "; ".join(bits)
        if job.clean is not None:
            sess.page_size = (job.clean.shape[1], job.clean.shape[0])
        rows = sess.view(self.opts, job.recommended, details)
        for r in rows:
            for b in r["boxes"]:
                i = next((k for k, e in enumerate(job.edits) if e.get("id") == b["edit_id"]), None)
                b["index"] = i
                b["label"] = edit_label(job.edits[i]) if i is not None else str(b["kind"])
                if i is not None:
                    b.update(self._fix_facts(job, job.edits[i]))
        return rows, sess.group_view(self.opts, job.recommended, applied), sess.counts(self.opts, job.recommended), sess.target_info()

    @staticmethod
    def _fix_facts(job, e):
        """v0.37.61: what the list needs to know of a hand fix beyond its name: clicked or not, its strength and between what it can go."""
        s = edit_strength(e)
        return {"picked": job.picked is not None and e.get("id") == job.picked, "strength": edit_pct(e), "range": STRENGTH_UI[s[0]][:2] if s else None}

    def _fix_lines(self, job):
        """The page's hand fixes for AssistantPanel.show_fixes."""
        self._ensure_ids(job)
        return [dict(edit_id=e["id"], kind=e.get("kind"), on=edit_applied(e), index=i, label=edit_label(e), **self._fix_facts(job, e)) for i, e in enumerate(job.edits)]

    def _show_picked(self, job):
        """v0.37.61: outline the fix clicked in the list, where it was made. A trim / rotate made after it moved the page under it: no outline then."""
        i = next((k for k, e in enumerate(job.edits) if e.get("id") == job.picked), None) if job is not None and job.picked is not None else None
        e = job.edits[i] if i is not None else None
        if job is not None and i is None:
            job.picked = None
        if e is not None and (e.get("kind") in GEOM_KINDS or any(x.get("kind") in GEOM_KINDS and edit_applied(x) for x in job.edits[i + 1:])):
            e = None
        if e is not self.pane_c.mark_edit:
            self.pane_c.mark_edit = e
            self.pane_c.redraw()

    def pick_fix(self, edit_id):
        """A click on a hand fix in the list: work on it (again: done with it)."""
        job = self._cur()
        if job is None:
            return
        job.picked = None if job.picked == edit_id else edit_id
        e = next((x for x in job.edits if x.get("id") == job.picked), None)
        self._refresh_changes(job, self.idx)
        if e is None:
            self.status.configure(text="Done with that fix.")
        elif self.pane_c.mark_edit is None:
            self.status.configure(text="%s. The page was trimmed or turned after it, so its place is not outlined.%s" % (
                edit_label(e), " - / + beside it changes its strength." if edit_pct(e) is not None else ""))
        else:
            self.status.configure(text="%s: outlined on the page.%s \u2716 takes it off; click it again when you are done." % (
                edit_label(e), " - / + beside it changes its strength." if edit_pct(e) is not None else " It has no strength to change."))

    def tune_fix(self, d, edit_id, default=False):
        """- / + beside the clicked fix: 10 % less or more, with every later fix put on again on top of it. Undo takes the change back."""
        job = self._cur()
        i = next((k for k, e in enumerate(job.edits) if e.get("id") == edit_id), None) if job is not None else None
        if i is None or edit_strength(job.edits[i]) is None or not edit_applied(job.edits[i]):
            return
        old = job.edits[i]
        new = edit_with_pct(old, 100 if default else edit_pct(old) + 10 * d)
        if edit_pct(new) == edit_pct(old):
            return
        self.status.configure(text="Changing that fix...")
        self.update_idletasks()
        u = job.step_undo[-1] if job.step_undo else {}
        if self._change_edit(job, i, new, "%s is now at %d%%. Z puts the strength back." % (edit_label(new), edit_pct(new))):
            if not (u.get("fix") and u["fix"].get("id") == edit_id and u["hist"] == len(job.history)):     # (several clicks: one Undo)
                job.step_undo.append({"fix": old, "hist": len(job.history)})
                del job.step_undo[:-40]
            self._set_fix_buttons()

    def _change_edit(self, job, i, new, said):
        """v0.37.61: put hand edit number `i` on the page as `new` instead (another strength). The last fix: made again on the page as it was before it.
        An older one: the page is rebuilt, the later fixes on top. When that cannot be done nothing changes. Returns True when it was changed."""
        old, last_fix, paint = job.edits[i], job.last_fix, getattr(job, "last_paint", None)
        last = job.history and not any(edit_applied(e) for e in job.edits[i + 1:]) and edit_applied(old)
        ok = False
        if last and old.get("kind") not in GEOM_KINDS:
            before = job.history[-1]
            res = apply_edit(before[0], job.ref, job.base, new, {"keepcol": job.keepcol, "pre_tint": job.pre_tint})
            if res is not None:
                job.clean, job.report, job.edits[i], ok = res[0], merge_report(before[1], res[1]), new, True
        elif job.base is not None:
            was, n = list(job.edits), len(job.history)
            job.edits[i] = new
            Cleaner._replay(job)
            ok = len(job.edits) == len(was) and len(job.history) == n
            if not ok:                                                # it, or a fix after it, would be lost: everything as it was
                job.edits = was
                Cleaner._replay(job)
            job.replay_msg = ""
        if not ok:
            self.status.configure(text="At that strength there is nothing left for it to change, so the fix is kept as it was. \u2716 or Z takes it off.")
            return False
        if self._live and self._live["edit"] is old:
            self._live["edit"] = new
        self._persist_edits(job)
        self._show_state(job, said)
        job.last_fix, job.last_paint = last_fix, paint                # (a click for the right colour still redoes a Stain fix)
        return True

    # -- v0.37.61: Strength, Contrast / Light and Colour match change the fix just made
    _live = None              # {"job", "edit", "tool", "at"}: the fix just made with the tool that is on
    _live_id = None
    _live_fill = False

    def _made(self, job, edit):
        """A fix was just made: until you mark somewhere new, switch tools or press 'last fix', its strength follows the slider."""
        tool = self._cur_tool()
        self._live_off(show=False)
        if tool is not None and (edit_strength(edit) is not None or edit.get("kind") == "tone") and any(e is edit for e in job.edits):
            self._live = {"job": job, "edit": edit, "tool": tool, "at": None}
        self._show_live()

    def _new_mark(self):
        """You mark somewhere new: from now on the slider is for that place, also when nothing is found there."""
        if self._live is not None and not self._refilling:
            self._live_off(show=False)
            self._show_live()

    _refilling = False

    def _live_ok(self):
        """The fix the slider changes now, or None (another page, another tool, undone, something made after it)."""
        v = self._live
        if v is None or v["job"] is not self._cur() or v["tool"] != self._cur_tool() or not v["job"].history:
            return None
        top = next((e for e in reversed(v["job"].edits) if edit_applied(e)), None)
        return v if top is v["edit"] else None

    def _live_off(self, show=True):
        if self._live_id is not None:
            self.after_cancel(self._live_id)
        self._live, self._live_id, self._live_fill = None, None, False
        if show:
            self._show_live()
            self.status.configure(text="Strength is now for the next fix; the last one stays as it is.")

    def _show_live(self):
        """'changes the last fix' on the Strength line while it does."""
        v = self._live_ok()
        for lab, on in ((self.lbl_live, v is not None), (self.lbl_live_match, v is not None and v["at"] is not None)):
            if on and not lab.winfo_manager():
                lab.pack(side="left")
            elif not on and lab.winfo_manager():
                lab.pack_forget()

    def _live_later(self, fill=False):
        """The slider moved: the last fix is made again when it rests (LIVE_MS)."""
        if self._live_ok() is None:
            return
        if self._live_id is not None:
            self.after_cancel(self._live_id)
        self._live_fill = self._live_fill or (fill and self._live["at"] is not None)
        self._live_id = self.after(self.LIVE_MS, self._live_go)

    LIVE_MS = 220

    @safe_tool("Change the last fix")
    def _live_go(self):
        self._live_id = None
        v, fill, self._live_fill = self._live_ok(), self._live_fill, False
        if v is None:
            return
        job, old = v["job"], v["edit"]
        if fill:
            self._live_refill(job, v)
            return
        if old.get("kind") == "tone":
            new = dict(old, contrast=int(self._tone["contrast"]), light=int(self._tone["light"]))
            said = "The last fix is now Contrast %+d, Light %+d." % (new["contrast"], new["light"])
        else:
            new = edit_with_pct(old, self._pct_of(v["tool"]))
            said = "The last fix is now at %d%%." % edit_pct(new)
        if new == old or (edit_strength(old) and edit_pct(new) == edit_pct(old)):
            return
        self.status.configure(text="Changing the last fix...")
        self.update_idletasks()
        i = next(k for k, e in enumerate(job.edits) if e is old)
        self._change_edit(job, i, new, said + " Mark somewhere new and it is for that one. Z undoes, V compares.")
        self._show_live()

    def _live_refill(self, job, v):
        """Colour match moved after a Fill area click: the same click again with it (the area gets bigger or smaller)."""
        x, y = v["at"]
        first = (job.clean, job.report, list(job.edits), list(job.history), job.pre_tint, job.last_fix, getattr(job, "last_paint", None))
        job.clean, job.report = job.history.pop()[:2]
        del job.edits[next(k for k, e in enumerate(job.edits) if e is v["edit"])]
        self._refilling = True
        try:
            self._fill_done(x, y)
        finally:
            self._refilling = False
        if len(job.edits) < len(first[2]):                            # nothing was done there with it: the fix as it was
            said = self.status.cget("text")
            job.clean, job.report, job.edits, job.history, job.pre_tint = first[:5]
            self._persist_edits(job)
            self._show_state(job, "Nothing done with that Colour match, so the last fix is kept. (%s)" % said)
            job.last_fix, job.last_paint = first[5:]
            self._live = v
        self._show_live()

    # -- v0.37.61: Redo
    @staticmethod
    def _redo_ok(job):
        """What Redo can put back is the page exactly as Undo left it: any other change since then ends it (and lets the pictures go)."""
        if job.redo and (job.clean is None or job.clean is not job.redo[-1]["before"]):
            job.redo = []
        return bool(job.redo)

    def redo_fix(self):
        """Ctrl + Y: put the fix that Undo just took off back on, as it was."""
        if self._convert_blocks():
            return
        job = self._cur()
        if job is None or not job.done.is_set():
            return
        if not self._redo_ok(job):
            self.status.configure(text="Nothing to redo: Redo puts back what Undo (Z) just took off.")
            return
        r = job.redo[-1]
        e, snap = r["edit"], None
        if e.get("kind") in GEOM_KINDS:                               # a trim / rotate: the aligned pictures go with it again
            g = geometry_job(job, rs.trim_effective(e, (job.clean.shape[1], job.clean.shape[0])) if e.get("kind") == "trim" else e)
            if g is None:
                return
            snap = g[2]
        elif e.get("kind") == "untint" and not e.get("back") and not any(x.get("kind") == "untint" and not x.get("back") for x in job.edits):
            job.pre_tint = job.clean
        job.redo.pop()
        job.history.append((job.clean, dict(job.report)) + ((snap,) if snap is not None else ()))
        job.edits.append(e)
        job.clean, job.report = r["after"], r["report"]
        self._persist_edits(job)
        self._show_state(job, "Put back: %s. %s" % (edit_label(e), "Ctrl + Y again for the next one." if job.redo else "Z undoes."))
        if snap is not None:
            try:
                self.fit()
            except Exception:
                pass

    def _replayed(self, job, message):
        """Rebuild the page from its automatic cleaning and its hand edits (switched-off ones skipped), then show it."""
        shape = job.clean.shape if job.clean is not None else None
        Cleaner._replay(job)
        self._persist_edits(job)
        job.last_fix, job.peek = None, False
        self.pane_c.title = self._done_title()
        self.pane_c.set_image(Image.fromarray(job.clean))
        self.pane_c.set_marks(None, None)
        self._set_info(self._describe(job.report))
        self._refresh_changes(job, self.idx)
        self._set_fix_buttons()
        if shape is not None and job.clean.shape != shape:          # a trim changed the page's size: show the whole page again
            try:
                self.fit()
            except Exception:
                pass
        self.status.configure(text=message)

    def _after_steps(self, job, before_edits, before_overrides, message=None):
        """A row was switched or tuned: if the cleaner's settings changed, clean the page again (after a short wait, so several clicks are one pass);
        if only boxes changed, rebuild the page from its edits now."""
        sess = self._sess(job)
        self._ensure_ids(job)
        job.overrides = sess.overrides(self.opts)
        engine = job.overrides != before_overrides
        boxes = self._edits_key(job) != before_edits
        if engine or (boxes and job.base is None):
            self._persist_edits(job)
            self._pending_n = int(self.__dict__.get("_pending_n", 0) or 0) + 1
            self.status.configure(text="%s  Not cleaned yet: make all your choices, then press 'Reprocess' (going to another page cleans it too)." % (message or "Change noted."))
            self.assistant.set_pending(self._pending_n)
            if self._rerun_id is not None:
                self.after_cancel(self._rerun_id)
            self._rerun_id = self.after(self.STEP_RERUN_MS, self.reprocess_current)
            self._refresh_changes(job, self.idx)
            return
        if boxes:
            self._replayed(job, message or "Page rebuilt without the switched-off boxes.")
            return
        self._refresh_changes(job, self.idx)
        if message:
            self.status.configure(text=message)

    @_after_ready
    def step_toggled(self, step_id):
        job = self._step_job()
        if job is None:
            return
        sess = self._sess(job)
        b_e, b_o = self._edits_key(job), dict(job.overrides)
        new = sess.toggle_step(step_id, self.opts)
        st = sess.step_by_id(step_id)
        if new is None or st is None:
            return
        self._after_steps(job, b_e, b_o, "%s %s." % (st.label, "is on" if new else "is off (nothing was deleted: tick it again to bring it back)"))

    def step_selected(self, step_id):
        if isinstance(step_id, tuple):                                # (v0.37.61: the % of a clicked hand fix)
            return
        job = self._step_job(quiet=True)
        if job is None:
            return
        self._sess(job).select_step(step_id)
        self._refresh_changes(job, self.idx)

    def step_tuned(self, d, step_id):
        if isinstance(step_id, tuple):                                # v0.37.61: - / + beside a clicked hand fix
            self.tune_fix(d, step_id[1])
            return
        self._step_tuned(d, step_id)

    @_after_ready
    def _step_tuned(self, d, step_id):
        job = self._step_job()
        if job is None:
            return
        sess = self._sess(job)
        b_e, b_o = self._edits_key(job), dict(job.overrides)
        sess.select_step(step_id) if sess.step_by_id(step_id) is not None and sess.selected_step_id != step_id else None
        res = sess.tune_step(d, step_id, self.opts)
        self._after_steps(job, b_e, b_o, res.message)

    def step_default(self, step_id):
        if isinstance(step_id, tuple):
            self.tune_fix(0, step_id[1], default=True)
            return
        self._step_default(step_id)

    @_after_ready
    def _step_default(self, step_id):
        job = self._step_job()
        if job is None:
            return
        sess = self._sess(job)
        b_e, b_o = self._edits_key(job), dict(job.overrides)
        changed = sess.reset_intensity(step_id)
        self._after_steps(job, b_e, b_o, "Back to the default." if changed else "Already at the default.")

    @_after_ready
    def force_toggled(self, key, on):
        """v0.36.97: force an automatic step on for the page on screen (or back to automatic); the page is cleaned again."""
        job = self._step_job()
        if job is None:
            return
        sess = self._sess(job)
        b_e, b_o = self._edits_key(job), dict(job.overrides)
        sess.set_force(key, on)
        lab = (rs.AUTO_LABEL.get(key) or key).split(" (")[0]
        self._after_steps(job, b_e, b_o, "%s %s." % (lab, "is forced on for this page" if on else "is back to automatic for this page"))

    def switch_toggled(self, key, on):
        """A tick box of the 'Other automatic steps' group."""
        job = self._step_job()
        if job is None:
            return
        sess = self._sess(job)
        b_e, b_o = self._edits_key(job), dict(job.overrides)
        sess.set_switch(key, on)
        self._after_steps(job, b_e, b_o, "%s %s." % (rs.AUTO_LABEL.get(key) or rs.OPT_LABEL.get(key, key), "is on" if on else "is off for this page"))

    def box_action(self, what, edit_id):
        if self._convert_blocks():
            return
        if what == "pick":
            self.pick_fix(edit_id)
            return
        if what != "select" and self._when_tools_ready(lambda: self.box_action(what, edit_id)):
            return
        job = self._step_job()
        if job is None:
            return
        sess = self._sess(job)
        if what == "select":
            sess.select_edit(edit_id)
            self._refresh_changes(job, self.idx)
            return
        b_e, b_o = self._edits_key(job), dict(job.overrides)
        on = sess.toggle_edit(edit_id, self.opts)
        self._after_steps(job, b_e, b_o, "Box %s." % ("switched on" if on else "switched off (kept: tick it again to bring it back)"))

    @_after_ready
    def reset_steps(self):
        job = self._step_job()
        if job is None:
            return
        sess = self._sess(job)
        b_e, b_o = self._edits_key(job), dict(job.overrides)
        changed = sess.reset_all()
        self._after_steps(job, b_e, b_o, "Every step is back to the recommended setting." if changed else "Nothing to reset: every step is as recommended.")

    def _select_tool_row(self, key):
        """A toolbar tool was switched on: its row is created if absent, switched back on if it was off, and selected."""
        job = self._cur()
        if job is None or not job.done.is_set() or getattr(job, "raw", False):
            return
        sess = self._sess(job)
        b_e, b_o = self._edits_key(job), dict(job.overrides)
        sess.select_or_add_tool(key, self.opts)
        self._after_steps(job, b_e, b_o, None)

    def _bind_tuning(self, key, widget):
        """Wheel up / Shift+click = one step stronger, wheel down / Ctrl+click = one step weaker, on the tool's row (the tool itself is not switched)."""
        def wheel(e, d=None):
            self.tune_tool(key, d if d is not None else (1 if getattr(e, "delta", 0) > 0 else -1))
            return "break"

        def click(e, d):
            self.tune_tool(key, d)
            return "break"
        widget.bind("<MouseWheel>", wheel, add="+")
        widget.bind("<Button-4>", lambda e: wheel(e, 1), add="+")
        widget.bind("<Button-5>", lambda e: wheel(e, -1), add="+")
        widget.bind("<Shift-Button-1>", lambda e: click(e, 1), add="+")
        widget.bind("<Control-Button-1>", lambda e: click(e, -1), add="+")

    @_after_ready
    def tune_tool(self, key, d):
        """Wheel over a toolbar icon, or Shift / Ctrl + click on it: one tuning step of its row (the tool itself is not switched)."""
        job = self._step_job()
        if job is None:
            return
        if key not in rs.TOOL_ROW:
            self.status.configure(text="This tool has no step in the list yet, so there is nothing to tune.")
            return
        sess = self._sess(job)
        b_e, b_o = self._edits_key(job), dict(job.overrides)
        st = sess.select_or_add_tool(key, self.opts)
        res = sess.tune_step(d, st.id, self.opts, prefer_box=True)
        self._after_steps(job, b_e, b_o, res.message)

    def show(self, i):
        was_end = self._finished
        self._finished = False
        if was_end:                                     # v0.37.23 #16: back from the empty main window
            self._page_card_shown(self.fix_mode or self._other_tool())
        self._tools_lazy = False                        # (set again below when the page is shown from its saved copy)
        job = self.jobs[i]
        again_ = self._pending_tool if (self._shown is job and getattr(self, "_pending_tool", None)) else None
        self._pending_tool = None
        if again_:                                      # v0.37.23 #8: the same page shown again (its save finished) keeps the tool that was clicked
            self.after(60, lambda t_=again_, j_=job: self._shown is j_ and not getattr(self, t_ + "_mode", False) and self._toggle_tool(t_))
        if self._shown is not job:                      # v0.36.71: what was changed on the page you leave is kept by itself
            self._stash(self._shown)
            self._unraw(self._shown)
            if self._shown is not None and any(getattr(self, t + "_mode", False) for t in self.TOOL_HINTS):
                self._tools_off()                       # v0.37.18 ('When I move to a new image, the tools should reset ... so that I can re-activate it')
        self._shown = job
        if self._folder_key:
            self._last_pages[self._folder_key] = i
        if CLEAN_ON_OPEN and self.walk and not self.auto_accept:   # v0.36.84: review as you go (v0.37.5: off - see CLEAN_ON_OPEN)
            if not job.conv and job.state == "pending" and not job.resave and not job.error:
                self._walk_clean(job, True)
            self._walk_prepare(i)
        self._set_controls(False)
        if self._run_view_on():
            # v0.37.5 ('Last cleaned page in the big picture with the one being cleaned noted in the left incoming to do section'): during Finish
            # remaining images the big picture, its name and THIS PAGE stay on the page cleaned last; the page being cleaned is first on TO DO.
            self.lbl_busy.place_forget()
            try:
                self.cleaner.front(job)
            except Exception:
                log_error("Cleaner.front: " + traceback.format_exc())
            self._prefetch(i, self._lookahead() + 1)
            self._remember_page(i)
            self._sync_counts()
            self._wait(job, i)
            return
        self.pane_c.set_marks(job.spot_box, job.spot_ref)
        self.pane_c.title = self._done_title()
        self.pane_o.title = "ORIGINAL"
        self._slider_place()                              # (v0.36.73: the slider stays where it was; it is drawn only over a cleaned page)
        self._set_page_label(job)   # (v0.37.2: no 'Page 7 of 108')
        self.after(30, self._fit_info)
        self._set_info("")
        if not self._finalizing:
            self.progress.configure(maximum=max(1, len(self.jobs)), value=sum(1 for j in self.jobs if j.conv or j.state != "pending"))
        self.lbl_busy.configure(text=self.cleaner.note or "Cleaning...")
        self.lbl_busy.place(relx=0.5, rely=0.5, anchor="center")
        self.pane_o.empty_text = self.pane_c.empty_text = "Getting this page ready..."     # (not the welcome text: a folder is open)
        self.pane_o.set_image(None)
        self.pane_c.set_image(None)
        self._blank = True                              # _wait puts the original on screen as soon as it is loaded
        self._saved_shown = False
        self._sw_tok += 1                               # (a wait for a page's own save belongs to one showing of it)
        if job.conv or (not job.resave and job.state != "saved" and not (self.auto_accept and job.state == "pending")):
            self._show_idle(job, i)
            return
        wait_save = False
        quick = None
        if job.orig is None and not self.auto_accept:   # a page that was let go of (saved / skipped): both pictures are on screen at once,
            quick = self._quick_original(job)           # read here, so nothing waits for the cleaning thread (it may be busy with other pages)
            if quick is not None:
                self.pane_o.set_image(quick)
        if job.state == "saved" and job.clean is None and not self._changed_since_save(job):
            saved = self._saved_copy(job)               # a page that was saved: its saved copy is the first thing you see (every saved page,
            if saved is not None:                       # not only flagged ones), the fix tools follow when the page has been cleaned again behind it
                self._saved_shown = True
                self.pane_c.title = self._clean_title(job)
                self.pane_c.set_image(saved)
                self._tools_lazy = True                            # v0.36.31: the tools are got ready only when one is clicked
                self.lbl_busy.configure(text="Getting the fix tools ready... (the cleaned page is shown)")
            elif self.saver.busy_for(self._dst(job)) and not getattr(job, "_save_wait_over", False):
                wait_save = True                                   # its own copy is being written right now: wait for it, do not clean the page again
        if quick is not None:
            self._blank = False                         # the original is already up (_wait must not paint over it)
            if not self._saved_shown:
                self.pane_c.title = "CLEANING..."       # the same scan, clearly not the result yet
                self.pane_c.set_image(quick)
                self._set_page_label(job)   # (v0.37.2: one state everywhere)
        self.fit()
        if wait_save:
            self.pane_c.title = self._done_title()
            self.lbl_busy.configure(text="One moment...")
            self.lbl_busy.place(relx=0.5, rely=0.5, anchor="center")
            self.status.configure(text="This page is just being put aside; it is shown in a moment.")
            self._remember_page(i)
            self.after(150, lambda: self._saved_wait(job, i, self._sw_tok, 0))
            return
        if self._tools_lazy:                            # a finished page: it is not cleaned again; its pictures come back by themselves (v0.37.53)
            self.lbl_busy.place_forget()
            self._warm_tok = tok_ = getattr(self, "_warm_tok", 0) + 1
            self.after(200, lambda: self._warm_tools(job, i, tok_))
            self.status.configure(text="Pick a fix tool: it carries on from the page as it is now.")
            self._set_fix_buttons()                     # the tool buttons can be clicked: that is what gets the tools ready
            self._refresh_changes(job, i)
            self._remember_page(i)
            return
        try:
            self.cleaner.front(job)                    # earlier pages' interactive requests fall back; this page goes first
        except Exception:
            log_error("Cleaner.front: " + traceback.format_exc())
        self._prefetch(i, self._lookahead() + 1)
        self._refresh_changes(job, i)
        self._remember_page(i)
        self._wait(job, i)

    def _clean_title(self, job):
        what = ("CONVERTED + YOUR FIXES" if job.edits or job.baked else "CONVERTED") if getattr(job, "raw", False) else "CLEANED"
        return what + (" (SAVED)" if not self._due(job) else " (NOT SAVED YET)")

    def _show_idle(self, job, i):
        """A page nothing runs on (v0.36.71): one that waits, one that is only converted, or one that could not be cleaned. The original is read from its file; no cleaning is asked for."""
        self.lbl_busy.place_forget()
        self._blank = False
        self._tok += 1                                  # (a wait for another page's cleaning ends)
        quick = self._quick_original(job, big=True)
        self.pane_o.empty_text = "This page could not be read." if quick is None else ""
        self.pane_o.title = "ORIGINAL" if self.view_mode != "slider" else (
            "ORIGINAL - NOT PROCESSED YET" if job.state == "pending" else "ORIGINAL - COULD NOT BE CLEANED: %s" % job.error)
        self.pane_o.set_image(quick)
        if job.conv:
            self.pane_c.title = "CONVERTED (SAVED)" if not self._due(job) else "WILL BE CONVERTED, NOT CLEANED"
            self.pane_c.set_image(quick)
        else:
            self.pane_c.title = "RESULT"
            self.pane_c.empty_text = WAITING_TEXT if job.state == "pending" else "This page could not be cleaned:\n%s\n\nTick Convert only to save the original, or try Process this page again." % job.error
            self.pane_c.set_image(None)
        self.fit()
        self._set_fix_buttons()
        self._refresh_changes(job, i)
        self._remember_page(i)

    def _saved_wait(self, job, i, tok, tries):
        """The page on screen is saved and its own copy was still being written when it was opened: look again until the write is over, then
        show it from its saved copy (a minute at most; after that the page is got ready the ordinary way)."""
        if i != self.idx or tok != self._sw_tok:
            return                                      # another page was opened meanwhile
        if self.saver.busy_for(self._dst(job)) and tries < 400:
            self.after(150, lambda: self._saved_wait(job, i, tok, tries + 1))
            return
        if tries >= 400:
            job._save_wait_over = True
        self.show(i)

    def _when_tools_ready(self, fn):
        """For a button that needs the cleaned page (Test sample, Trim / rotate, Match colour): while only the saved copy is on screen the page is
        got ready first and `fn` runs by itself when it is. Returns True when `fn` was put off that way (the caller then returns)."""
        if getattr(self, "_tools_lazy", False) and self._cur() is None:
            self._prepare_tools(then=fn)
            return True
        return False

    def _warm_tools(self, job, i, tok, asked=False):
        """v0.37.53 ('the fix tools should become active immediately'): the finished page on screen gets its pictures back without a click, while it is looked at.
        A tool clicked meanwhile goes through _prepare_tools and waits for the same pictures."""
        if tok != self._warm_tok or i != self.idx or self._shown is not job or not self._tools_lazy or self.auto_accept or self._finalizing:
            return
        if not asked and not self.cleaner.fetch(job):
            return                                              # (nothing to bring back: a click on a tool gets the page ready the old way)
        if not job.done.is_set():
            self.after(60, lambda: self._warm_tools(job, i, tok, True))
            return
        if job.clean is None:
            return
        self._tools_lazy = False
        self._wait(job, i)

    def _saved_files(self, job):
        """v0.37.53: where a finished page is as it looks now: (its working copy or the file in the output folder, the original lined up with it or None);
        None when neither is that page (changed since, being written, or saved on a larger canvas)."""
        if job.conv or job.state != "saved" or self._changed_since_save(job):
            return None
        p, o = self._dst(job), self._dst_o(job)
        if not p.exists():
            f = job.final
            if not f or f[0] != "cleaned" or f[3] != job.stage_ver or job.canvas_ref:
                return None
            p = Path(f[1])
        if self.saver.busy_for(p) or not p.exists():
            return None
        return p, (o if o.exists() and not self.saver.busy_for(o) else None)

    def _prepare_tools(self, then=None):
        """The page on screen is its saved copy and a fix tool was clicked: only now is the page cleaned again (it brings back the
        pictures the tools work on). `then` is the tool to switch on when it is ready."""
        if not (0 <= self.idx < len(self.jobs)):
            return
        job, i = self.jobs[self.idx], self.idx
        self._tools_lazy = False
        self._pending_tool = then
        self._set_controls(False)
        self._saved_shown = True
        self.lbl_busy.configure(text="Getting the fix tools ready... (the cleaned page is shown)")
        self.lbl_busy.place(relx=0.5, rely=0.5, anchor="center")
        if not self.cleaner.fetch(job):                     # (v0.37.53: only a page that cannot be brought back is cleaned again)
            try:
                self.cleaner.front(job)
            except Exception:
                log_error("Cleaner.front: " + traceback.format_exc())
            self.cleaner.request(job, -1)
        self._refresh_changes(job, i)
        self._wait(job, i)

    def _busy_progress(self, job):
        """While a page is waited for, say what the cleaner is doing (about once a second): the step and seconds when it is on this page,
        or how many pages it has to finish first. A page that takes very long is written to error.log with its step."""
        now = time.time()
        if now - self._busy_t < 1.0:
            return
        self._busy_t = now
        c = self.cleaner
        base = "Getting the fix tools ready... (the cleaned page is shown)" if getattr(self, "_saved_shown", False) else "Cleaning..."
        if c.is_active(job):
            secs = int(now - c.active_since(job))
            step = ""
            for st, detail in reversed(job.stages):
                if detail == "...":
                    step = st
                    break
            text = "%s\n%s%ds" % (base, (step + " - ") if step else "", secs)
            if secs > 150 and not job._slow_logged:
                job._slow_logged = True
                log_error("Slow page %s: still cleaning after %d s at step '%s'" % (job.path, secs, step))
        else:
            n = c.ahead(job)
            text = "%s\nwaiting for %d other page(s) to finish cleaning first" % (base, n) if n else base
        try:
            self.lbl_busy.configure(text=text, wraplength=max(240, self.pane_c.winfo_width() - 90))
        except Exception:
            pass

    def _quick_original(self, job, big=False):
        """The page's original scan as a picture for the screen, read right now (a second or less for a normal page), or None."""
        try:
            if not big and job.path.stat().st_size > 60 * 2 ** 20:           # a very large scan would hold the window up: its picture comes with the cleaning
                return None
            rgb, _meta = cc.load_rgb(job.path)
            if job.conv or getattr(job, "raw", False):                       # v0.37.66: as it is saved
                rgb = cc.drop_footer_banner(rgb)[0]
            return Image.fromarray(cc.to_u8(rgb))
        except Exception:
            return None

    RECENT_PAGES = 5               # pages that are saved / skipped keep their pictures in memory while they are among the last few looked at

    def _remember_page(self, i):
        """Pages you have moved on from give their pictures back when they are saved (or skipped) and unchanged: opening one again shows its
        saved copy at once and cleans it again behind that. Without this, paging through a long book would keep every page in memory."""
        order = self.__dict__.setdefault("_recent", [])
        if i in order:
            order.remove(i)
        order.append(i)
        while len(order) > self.RECENT_PAGES:
            k = order.pop(0)
            if not (0 <= k < len(self.jobs)) or k == self.idx:
                continue
            j = self.jobs[k]
            if j.state in ("saved", "skipped") and not self._changed_since_save(j):
                if self.cleaner.is_active(j):
                    order.insert(0, k)                          # still being cleaned: let go of it at the next page instead
                    break
                self.cleaner.cancel(j)
                self._release(j)

    def _saved_copy(self, job):
        """The cleaned file a batch saved for this page, as a picture (or None when it is not there yet / cannot be read)."""
        try:
            dst = self._dst(job)
            if getattr(job, "stage_gone", False) and not self._due(job):   # v0.36.84: saved, its working copy let go of: the saved file is the page
                dst = self._out(job)
            if self.saver.busy_for(dst) or not dst.exists():           # (only a write of THIS file matters; v0.36.43)
                return None
            with Image.open(dst) as im:
                im.load()
                return im.convert("RGB")
        except Exception:
            return None

    def _wait(self, job, i, tok=None):
        if tok is None:
            self._tok += 1
            tok = self._tok
        if i != self.idx or tok != self._tok:
            return
        stale = (job.generation != self.cleaner.generation and not self._saved_in_memory(job)) or job.done_sig != job.want_sig
        if not job.done.is_set() or stale:
            if job.done.is_set() and stale:
                self.cleaner.request(job, -1)
            self.cleaner.revive()                           # (only does anything if the worker thread had died)
            try:
                self.cleaner.front(job)                     # idempotent: if the page was ever left out of the queue, it is put first again
            except Exception:
                pass
            self._busy_progress(job)
            if len(job.stages) != self._shown_stages and not self._run_view_on():   # live: show each step as it happens (not under the last cleaned page)
                self._refresh_changes(job, i)
            if getattr(self, "_blank", False) and job.orig is not None and not self._run_view_on():
                self._blank = False                         # something to look at while the page is cleaned
                shown = Image.fromarray(job.orig)
                self.pane_o.set_image(shown)
                if not getattr(self, "_saved_shown", False):
                    self.pane_c.title = "CLEANING..."       # the same scan, clearly not the result yet
                    self.pane_c.set_image(shown)
                    self._set_page_label(job)
            self.after(80, lambda: self._wait(job, i, tok))
            return
        if not job.error and (job.orig is None or job.clean is None):
            self.cleaner.request(job, -1)                   # a released page whose result is gone: clean it again, never show nothing
            self.after(80, lambda: self._wait(job, i, tok))
            return
        self._blank = False
        self.lbl_busy.place_forget()
        if job.error:
            if not self.auto_accept:
                self._page_failed(job)
            self._set_info("Could not process: %s" % job.error)
            self._refresh_changes(job, i)
            self.pane_o.set_image(Image.fromarray(job.orig) if job.orig is not None else None)
            self.pane_c.set_image(None)
            if self.auto_accept:
                self.after(10, lambda: self._batch_error(job))
            else:
                self.show(i)
            return
        if not self.auto_accept and (job.state != "saved" or job.resave or job.stage_gen != job.generation or self._changed_since_save(job)):
            self._submit(job, job.clean, "Cleaned:")            # kept at once: what you see is what Finalize saves
        self.pane_c.title = "CLEANED" if self.auto_accept else self._clean_title(job)
        self._note_recommended(job)
        self.pane_o.set_image(Image.fromarray(job.orig))
        self.pane_c.set_image(Image.fromarray(job.clean))
        self.pane_c.set_marks(job.spot_box, job.spot_ref)
        self._set_info(self._describe(job.report))
        if "could not be matched to each other" in (job.report.get("notes") or ""):
            self.status.configure(text="The sample analysis that matches pages to each other failed, so this page was cleaned "
                                       "on its own. Details are in error.log next to the settings.")
        if job.replay_msg:
            self.status.configure(text=job.replay_msg)
        else:
            _ce = cc.cover_edge_text(job.report.get("cover_edges"))
            if _ce and "could not be matched to each other" not in (job.report.get("notes") or ""):
                self.status.configure(text="Cover edges: " + _ce + ".")        # brief, only when an edge was trimmed or held back
        if not self.auto_accept:
            self._set_page_label(job)   # (v0.37.2: no 'Page 7 of 108')
        else:                                                         # v0.37.5: this page is now the one in the big picture until the next is done
            self._run_view = job
            try:                                                      # v0.37.16 ('when cleaning all, I sometimes have the slider and sometimes don't'): keep
                ok_ = job.ref is not None and job.clean is not None and job.ref.shape == job.clean.shape   # the lined-up original for the slider -
                self._run_ref = Image.fromarray(job.ref) if ok_ else None   # the run frees the page's own copy once it is saved
            except Exception:
                self._run_ref = None
            self.pane_c.title = "LAST CLEANED"
            self.lbl_page.configure(text="Last cleaned:  %s" % job.rel)
            self._sync_page_card()
            self._refresh_belts_soon()
        if needs_check(job):
            extra = ""
            if self.review_only:
                fl = self.flagged_pending()
                extra = " - flagged page %d of %d" % (fl.index(i) + 1 if i in fl else 1, max(len(fl), 1))
            self.lbl_page.configure(text=self.lbl_page.cget("text") + "   [CHECK THIS PAGE%s]" % extra)
        self._set_controls(True)
        self._refresh_changes(job, i)
        self._prefetch(i + 1, self._lookahead())
        want, self._pending_tool = getattr(self, "_pending_tool", None), None
        if callable(want):                                          # the button (Test sample, Trim / rotate, Match colour) whose click got the page ready
            want()
        elif want:                                                  # the tool whose click got the tools ready
            self._toggle_tool(want)
        if self.auto_accept:
            self.after(10, lambda: (self._batch_step(job), self._run_view_on() and self._sync_page_card()))   # (v0.37.6: THIS PAGE after the page is marked done)

    def _page_failed(self, job):
        """This page could not be cleaned (the reason is in job.error). One that was cleaned before keeps that version (the change that failed is not asked for again and again)."""
        job.resave = job.resave_asked = False
        if job.state != "saved":
            job.state = "skipped"
            return
        why, job.error = job.error, None
        self._release(job)
        job.saved_sig = self._edit_sig(job)
        self.after(300, lambda: self.status.configure(text="%s could not be cleaned again (%s). Its earlier cleaned version is kept." % (job.rel.name, why)))

    def _stage_failures(self):
        """Processed pages whose working copy could not be written (a full disk): they count as not cleaned. Returns their lines for the summary."""
        out = []
        for j in self.jobs:
            if j.state != "saved" or self._dst(j).exists() or getattr(j, "stage_gone", False):
                continue
            with self.saver._lock:
                res = self.saver.result.get(str(self._dst(j)))
            j.error = "the cleaned page could not be kept (%s)" % (res[2] if res else "its file is gone")
            j.state, j.resave = "skipped", False
            out.append("%s - %s" % (j.rel.name, j.error))
        return out

    @staticmethod
    def _describe(r):
        if not r:                                                    # v0.37.54: (_carry_on: how it was cleaned is not known)
            return "saved in an earlier session; the fix tools go on from it, Re-clean starts it anew"
        bits = ["converted, not cleaned: the original with your fixes on it"] if r.get("raw") else []
        if r.get("raw_banner"):
            bits.append("website banner cut off the bottom (%d px)" % r["raw_banner"])
        if r.get("angle"):
            bits.append("straightened %+.2f deg" % r["angle"])
        if r.get("paper_before") and r.get("paper_after") and r["paper_before"] != r["paper_after"]:
            bits.append("paper %s -> %s" % (r["paper_before"], r["paper_after"]))
        if r.get("lighting"):
            bits.append("lighting: %s" % r["lighting"])
        if r.get("denoise_h"):
            bits.append("noise reduced")
        if r.get("deblur_sigma"):
            bits.append("sharpened (blur ~%.1f px)" % (r.get("blur_sigma") or 0))
        if r.get("notes"):
            bits.append(r["notes"])
        text = "  |  ".join(bits) if bits else "no changes needed"
        if r.get("review"):
            text = "CHECK: %s   ||   %s" % (r["review"], text)
        if r.get("fidelity_edge") is not None:
            text += "   ||   line/lettering match to original: %d%%" % round(100 * r["fidelity_edge"])
        return text

    # -- review tools: next flagged page, mark + fix a stain, undo, peek
    def _cur(self):
        """The page on screen with its cleaned picture in memory, or None. v0.37.48: None too when the main window is empty (after the last page): Z, Reset
        page and the tools worked on the page you could no longer see, so a page just saved was changed behind your back and 'not saved yet' at Quit."""
        if getattr(self, "_finished", False) and not self.auto_accept:
            return None
        if 0 <= self.idx < len(self.jobs) and self.jobs[self.idx].clean is not None:
            return self.jobs[self.idx]
        return None

    TOOL_HINTS = {"black": (BLACK_HINT, "Set true black"), "fix": (FIX_HINT, "Fix stain on art"), "text": (TEXT_HINT, "Clean text box"), "keep": (KEEP_HINT, "Revert"),
                  "colour": (COLOUR_HINT, "Strengthen colour"), "recover": (RECOVER_HINT, "Recover faded colour"), "keepcol": (KEEPCOL_HINT, "Keep colour"), "specks": (SPECKS_HINT, "Spots"),
                  "repair": (REPAIR_HINT, "Repair tear / crease"), "redraw": (REDRAW_HINT, "Redraw lettering"),
                  "tape": (TAPE_HINT, "Remove tape smudge"), "dots": (DOTS_HINT, "Fill white dots"), "pen": (PEN_HINT, "Pen / pencil mark"),
                  "pencil": (PENCIL_HINT, "Add colour"), "eraser": (ERASER_HINT, "Eraser"), "tint": (TINT_HINT, "Remove tint"), "protect": (PROTECT_HINT, "Protect"), "tone": (TONE_HINT, "Contrast / light"),
                  "bold": (BOLD_HINT, "Bold text")}

    def _toggle_tool(self, name):
        """Switch one hand-fix tool on / off (only one can be on at a time)."""
        attr = name + "_mode"
        if not getattr(self, attr) and self._fix_converted(name):
            return
        if getattr(self, "_tools_lazy", False) and self._cur() is None and not getattr(self, attr):
            self._prepare_tools(name)                               # the saved copy is on screen: get the tools ready, then switch this one on
            return
        if self._cur() is None and not getattr(self, attr):
            # v0.37.23 #8 ('A tool click auto-activates edit mode'): a saved page on screen is made ready for the tools, then the tool comes on
            j_ = self.jobs[self.idx] if 0 <= self.idx < len(self.jobs) and not self._finished else None
            if j_ is not None and not j_.conv and j_.state == "saved" and not self.auto_accept:
                self._prepare_tools(name)
            else:
                self.status.configure(text="Open a cleaned page first: the fix tools work on a cleaned page (%s cleans the pages that wait)." % CLEAN_ALL_TEXT)
            return
        new = not getattr(self, attr)
        if new and self.var_mark.get() == "move":                   # v0.37.42: picking a tool ends Move - the tool is meant to work
            self.var_mark.set(getattr(self, "_mark_before_move", None) or "box")
        for t in self.TOOL_HINTS:
            setattr(self, t + "_mode", False)
        setattr(self, attr, new)
        self._sync_tools()
        hint, label = self.TOOL_HINTS[name]
        if new and name in PAINTABLE and self.var_mark.get() == "brush":       # v0.36.79: the tool is painted on
            hint = "%s, Brush: paint over the area; the tool works round the stroke and only the painted pixels change. Tab: drag a box instead." % label
        self.status.configure(text=hint if new else "%s is off. Dragging pans the view again." % label)
        if new:
            self._select_tool_row(name)                         # the tool's row in the Changes list is created / switched on / selected

    def toggle_fix_mode(self):
        self._toggle_tool("fix")

    def toggle_keep_mode(self):
        self._toggle_tool("keep")

    def toggle_text_mode(self):
        self._toggle_tool("text")

    def toggle_colour_mode(self):
        self._toggle_tool("colour")

    def toggle_recover_mode(self):
        self._toggle_tool("recover")

    def toggle_keepcol_mode(self):
        self._toggle_tool("keepcol")

    def toggle_specks_mode(self):
        self._toggle_tool("specks")

    def toggle_repair_mode(self):
        self._toggle_tool("repair")

    def toggle_redraw_mode(self):
        self._toggle_tool("redraw")

    def toggle_tape_mode(self):
        self._toggle_tool("tape")

    def toggle_dots_mode(self):
        self._toggle_tool("dots")

    def toggle_pen_mode(self):
        self._toggle_tool("pen")

    def toggle_black_mode(self):
        self._toggle_tool("black")

    def toggle_bold_mode(self):
        self._toggle_tool("bold")

    def toggle_tone_mode(self):
        self._toggle_tool("tone")

    # -- v0.36.83: the toolbar of six groups
    def _cur_tool(self):
        """The hand tool that is on (a TOOL_HINTS name), or None."""
        for t in self.TOOL_HINTS:
            if getattr(self, t + "_mode", False):
                return t
        return None

    def _eff_mode(self, tool):
        """How the tool that is on is told where to work: 'brush', 'box' or 'lasso' (Select with, as far as the tool offers it), or None."""
        if tool and self.var_mark.get() == "move":
            return "move"                                            # v0.37.29: Move - the tool stays on, dragging moves the picture
        modes = TOOL_MODES.get(tool, ()) if tool else ()
        if not modes:
            return None
        m = self.var_mark.get()
        return m if m in modes else modes[0]

    def _look_clicked(self):
        """v0.37.42: the Move button over the picture (its tick follows var_mark through the trace; this does the switching)."""
        self.var_look.set(self.var_mark.get() == "move")                # (put back first: toggle_move decides)
        self.toggle_move()

    def toggle_move(self):
        """v0.37.29 ('a selector so that when you zoom into the image you can move it around ... without enacting a cleaning tool'): H switches
        Move on, and off again back to the way of selecting used before it."""
        if self.var_mark.get() == "move":
            back = getattr(self, "_mark_before_move", None) or "box"
            self.var_mark.set(back)
            cur = self._cur_tool()
            self.status.configure(text="Move is off: %s works again (%s)." % (TOOL_LABEL.get(cur, cur), {"brush": "Brush", "box": "Box", "fill": "Fill area"}.get(
                self._eff_mode(cur) or back, back)) if cur else "Move is off.")
        else:
            self._mark_before_move = self.var_mark.get()
            self.var_mark.set("move")
            self.status.configure(text=MOVE_HINT)

    def _switch_to(self, tool):
        fn = getattr(self, "toggle_%s_mode" % tool, None)
        if fn is not None:
            fn()
        else:
            self._toggle_tool(tool)

    def pick_group(self, gk):
        """A group button: the tool last used in that group comes on; clicking the group that is on turns its tool off. Shape opens Trim / rotate."""
        cur = self._cur_tool()
        if gk == "shape":
            self.var_group.set(TOOL_GROUP.get(cur, "") if cur else "")
            self.open_trim_rotate()
            return
        if cur is not None and TOOL_GROUP.get(cur) == gk:
            self._switch_to(cur)                                     # off
            return
        self._switch_to(self._group_last.get(gk) or GROUP_TOOLS[gk][0][0])
        if self._cur_tool() is None:
            self.var_group.set("")

    def pick_sub(self, tool):
        """A tool in the row under the toolbar."""
        if tool == "typing":                                       # v0.37.47: its own window
            self.var_sub.set(self._cur_tool() or "")
            self.open_typing()
            return
        if tool == "trim":
            self.open_trim_rotate()
            return
        if not getattr(self, tool + "_mode", False):
            self._switch_to(tool)

    def _pct_of(self, tool):
        ui = STRENGTH_UI.get(tool)
        if not ui:
            return 100
        return int(min(max(float(self._pct.get(tool, 100)), ui[0]), ui[1]))

    def _strength_moved(self, v=None):
        cur = self._cur_tool()
        if cur not in STRENGTH_UI:
            return
        lo, hi, _w = STRENGTH_UI[cur]
        val = int(round(min(max(float(self.var_pct.get()), lo), hi) / 5.0) * 5)
        self._pct[cur] = val
        self.lbl_str_val.configure(text="%d%%" % val)
        self.pane_c.brush_level = (val - lo) / float(max(1, hi - lo))     # v0.37.22: the brush outline's colour follows the strength
        if cur in ("colour", "recover"):
            self.var_recover_strength.set(round(RECOVER_DEFAULT * val / 100.0, 2))
        self._live_later()

    def step_strength(self, d):
        cur = self._cur_tool()
        if cur not in STRENGTH_UI:
            return
        lo, hi, _w = STRENGTH_UI[cur]
        self.var_pct.set(min(max(self._pct_of(cur) + 10 * d, lo), hi))
        self._strength_moved()
        self.status.configure(text="%s: %s %d%%." % (TOOL_LABEL.get(cur, cur), STRENGTH_UI[cur][2], self._pct_of(cur)))

    def _brush_moved(self, v=None):
        self.pane_c.brush_w = float(self.var_brush.get()) / 1000.0
        self._show_size()

    def _match_moved(self, v=None):
        try:
            cc.save_config({"fill_match": round(float(self.var_match.get()), 1)})
        except Exception:
            pass
        self._show_size()
        self._live_later(fill=True)
        self._area_again()

    def _show_size(self):
        if getattr(self, "_size_is_match", False):
            self.lbl_size.configure(text="%d" % int(round(float(self.var_match.get()))))
            return
        img = self.pane_c.img
        px = max(3, int(round(float(self.var_brush.get()) / 1000.0 * (img.size[0] if img is not None else 1500))))
        self.lbl_size.configure(text="%d px" % px)

    def step_tone(self, key, d):
        self._tone[key] = int(min(max(self._tone[key] + 10 * d, -50), 50))
        lb = (self.lbl_con if key == "contrast" else self.lbl_light)["v"]
        lb.configure(text=("%+d" % self._tone[key]) if self._tone[key] else "0")
        self.status.configure(text="Contrast %+d, Light %+d: drag a box or click inside an area to apply it (or press Apply to whole page)."
                                   % (self._tone["contrast"], self._tone["light"]))
        self._live_later()

    def _sync_toolbar(self, cur, mode):
        """The six groups, the row of the group's tools, Select with, Strength and Brush size, for the tool that is on."""
        self._tools_head_text()
        g = TOOL_GROUP.get(cur, "") if cur else ""
        self._group_on = g
        if self.var_group.get() != g:
            self.var_group.set(g)
        if cur:
            self._group_last[g] = cur
        if g != self._sub_group:
            for w_ in self.sub_btns:
                w_.destroy()
            self.sub_btns = []
            self._sub_group = g
            self.lbl_group.configure(text=(dict((k, l) for k, l, _i in TOOL_GROUPS)[g]) if g else "")   # (v0.37.2: no colon)
            for t, lab, key in GROUP_TOOLS.get(g, ()):
                rb = ttk.Radiobutton(self.sub_box, text="%s  (%s)" % (lab, key) if key else lab, value=t, variable=self.var_sub, style="Toolbutton",
                                     padding=(10, 3), command=lambda t=t: self.pick_sub(t))
                self.sub_btns.append(rb)
            self._sub_layout()                                        # (v0.37.1: three to a line, or two in a narrow card)
        if self.var_sub.get() != (cur or ""):
            self.var_sub.set(cur or "")
        modes = TOOL_MODES.get(cur, ()) if cur else ()
        for m, rb in (("brush", self.rb_brush), ("box", self.rb_box), ("fill", self.rb_lasso)):
            rb.state(["!disabled"] if m in modes else ["disabled"])
        self.rb_move.state(["!disabled"] if cur else ["disabled"])            # v0.37.29: Move works with every tool
        w_of = {"brush": self.rb_brush, "box": self.rb_box, "fill": self.rb_lasso, "none": self.lbl_nomode, "move": self.rb_move}
        want_ = [w_of[m_] for m_ in mark_choices_for(cur)] or [self.rb_brush, self.rb_box, self.rb_lasso, self.rb_move]   # v0.37.36: the tool's own ways
        if getattr(self, "_mark_shown", None) != want_:
            self._mark_shown = want_
            for w_ in (self.rb_move, self.rb_brush, self.rb_box, self.rb_lasso, self.lbl_nomode):
                w_.pack_forget()
            for i_, w_ in enumerate(want_):
                w_.pack(side="left", padx=(0 if i_ == 0 else 3, 0) if w_ is not self.lbl_nomode else (0, 10))
        self._row_vis = card_rows_for(cur, mode)                   # v0.37.36: the lines that do not apply are hidden
        self._apply_card_rows()
        if mode and self.var_mark.get() != mode:
            self.var_mark.set(mode)                                  # (its trace saves it and calls _sync_tools once more: then nothing changes)
        ui = STRENGTH_UI.get(cur) if cur else None
        for w_ in (self.btn_str_minus, self.btn_str_plus, self.scl_str):
            w_.state(["!disabled"] if ui else ["disabled"])
        if ui:
            self.scl_str.configure(from_=ui[0], to=ui[1])
            v = self._pct_of(cur)
            self.var_pct.set(v)
            self.lbl_str.configure(text=str(ui[2]))
            self.lbl_str_name.configure(text=str(ui[2]).capitalize())      # v0.37.36: Strength / Sensitivity / Coverage (the line hides for none)
            self.lbl_str_val.configure(text="%d%%" % v)
            if cur in ("colour", "recover"):
                self.var_recover_strength.set(round(RECOVER_DEFAULT * v / 100.0, 2))
        else:
            self.lbl_str.configure(text="none" if cur else "")
            self.lbl_str_name.configure(text="Strength")
            self.lbl_str_val.configure(text="")
        self._show_live()                                            # v0.37.61
        self._show_protect()                                         # v0.37.62
        self._show_recent()                                          # v0.37.63
        if self._area_shown is not None and not self._same_area(self._area_shown[0], self._area_key()):
            self._area_off()
        fill = mode == "fill"                                        # v0.37.27: the Brush size line is Colour match while Fill area is on
        if fill != getattr(self, "_size_is_match", False):
            self._size_is_match = fill
            self.lbl_size_name.configure(text="Colour match" if fill else "Brush size")
            if fill:
                self.scl_brush.configure(from_=MATCH_RANGE[0], to=MATCH_RANGE[1], variable=self.var_match, command=self._match_moved)
            else:
                self.scl_brush.configure(from_=1.5, to=30.0, variable=self.var_brush, command=self._brush_moved)
        on = mode in ("brush", "fill")
        for w_ in (self.btn_size_minus, self.btn_size_plus, self.scl_brush):
            w_.state(["!disabled"] if on else ["disabled"])
        self._show_size()
        if cur and mode == "move":
            self.lbl_tool_hint.configure(text="%s (Move): drag to move the picture; nothing on the page changes. H, Brush, Box or Fill area to work "
                                              "with the tool again." % TOOL_LABEL.get(cur, cur))
        elif cur:
            how = {"brush": "Brush", "box": "Box", "fill": "Fill area"}.get(mode, "")
            self.lbl_tool_hint.configure(text="%s%s: %s" % (TOOL_LABEL.get(cur, cur), (" (%s)" % how) if how else "",
                                                           ("click inside an area; " if mode == "fill" else "") + SUB_HINT.get(cur, "")))

    @safe_tool("Free-form")
    def _lasso_done(self, poly):
        """v0.36.83 ('When using free form it will be hard to be exact. It should take it to mean we are doing work in the selected area'): a free-form
        outline was drawn. It is a fence, not a stencil: the tool works on the box round it and finds what to fix inside it; nothing outside changes."""
        job = self._cur()
        cur = self._cur_tool()
        if job is None or job.clean is None or cur is None:
            return
        if poly and isinstance(poly[0][0], (list, tuple)):            # v0.37.27: Fill area's outlines (its edge and its holes)
            poly = [[(float(x), float(y)) for x, y in r] for r in poly]
        else:
            poly = [(float(x), float(y)) for x, y in poly]
            if len(poly) > 400:
                poly = poly[::int(math.ceil(len(poly) / 400.0))]
        if cur == "repair":
            return self.repair_area_marked(poly)
        if cur == "eraser":
            return self.eraser_area_marked(poly)
        if cur == "pencil":
            return self.pencil_area_marked(poly)
        if cur == "tone":
            return self.tone_marked(poly=poly)
        fn = {"specks": "specks_marked", "tape": "tape_marked", "pen": "pen_marked", "colour": "colour_marked", "recover": "recover_marked", "keepcol": "keepcol_marked",
              "dots": "dots_marked", "text": "text_marked", "keep": "keep_marked", "bold": "bold_marked", "tint": "tint_marked", "protect": "protect_marked"}.get(cur)
        if cur != "fix" and fn is None:
            return
        box = cc.poly_box(job.clean.shape, poly)
        if box is None:
            return
        n0 = len(job.edits)
        self._paint = {"poly": poly}
        try:
            if cur == "fix":
                job.spot_box, job.spot_ref, job.last_fix = box, None, None
                self.fix_marked()
            else:
                getattr(self, fn)(box)
        finally:
            self._paint = None
        if len(job.edits) == n0:
            t = self.status.cget("text")
            for old, new in (("in that box", "inside the outline"), ("in the box", "inside the outline"), ("that box", "the outline"),
                             ("Drag a box round", "Draw round"), ("drag a box round", "draw round"), ("drag a different box", "draw a different outline"),
                             ("Drag a larger box", "Draw a larger outline"), ("drag a box", "draw round it"), ("next to that box", "next to the outline")):
                t = t.replace(old, new)
            self.status.configure(text=t)

    @safe_tool("Why?")
    def toggle_why(self):
        """v0.37.31 ('Why did it do that?' - 'Click any spot on a cleaned page and see which steps changed it and by how much'): Y or the Why? button;
        while it is on a click on the cleaned page lists what changed that spot (WhyPopup). Any tool switched on turns it off."""
        if self._convert_blocks():
            self.var_why.set(False)
            return
        if not self.why_mode and self._when_tools_ready(self.toggle_why):
            return
        self.why_mode = not self.why_mode
        if self.why_mode:
            for t in self.TOOL_HINTS:
                setattr(self, t + "_mode", False)
            self.status.configure(text=WHY_HINT)
        self._sync_tools()

    @safe_tool("Why?")
    def _why_at(self, x, y):
        job = self._cur()
        if job is None or job.clean is None:
            return None
        steps = cc.trace_at(getattr(job, "trace", None), x, y)
        hand = []
        try:
            H_, W_ = job.clean.shape[:2]
            px, py = int(round(x * (W_ - 1))), int(round(y * (H_ - 1)))
            base = job.base if job.base is not None and job.base.shape == job.clean.shape else None
            moved = (float(np.abs(job.clean[max(0, py - 2):py + 3, max(0, px - 2):px + 3].astype(np.float32)
                                  - base[max(0, py - 2):py + 3, max(0, px - 2):px + 3].astype(np.float32)).mean(axis=(0, 1)).max())
                     if base is not None else None)
            for e in job.edits:
                if e.get("enabled", True) is False or e.get("kind") in GEOM_KINDS:
                    continue
                if edit_covers(e, x, y, job.clean.shape):
                    hand.append(edit_label(e))
            if moved is not None and moved > cc.WHY_SEEN and not hand:
                hand.append("a hand fix")
            if base is None and any(e.get("kind") in GEOM_KINDS for e in job.edits):
                hand.append("(the page was trimmed / turned by hand, so hand fixes are not compared pixel by pixel)")
        except Exception:
            moved = None
        orig = None
        try:
            o = job.ref if getattr(job, "ref", None) is not None else None      # (the original scan, in the cleaned page's geometry)
            if o is not None:
                oh, ow = o.shape[:2]
                orig = [int(v) for v in o[int(round(y * (oh - 1))), int(round(x * (ow - 1)))][:3]]
        except Exception:
            orig = None
        now = [int(v) for v in job.clean[int(round(y * (job.clean.shape[0] - 1))), int(round(x * (job.clean.shape[1] - 1)))][:3]]
        return WhyPopup(self, x, y, steps, hand, now, orig, moved, bool(getattr(job, "trace", None)))

    @safe_tool("Fill area")
    def _fill_done(self, x, y):
        """v0.37.27 ('replace Freeform with a function where if I click ... it will perform the cleaning task more like a coloring book section ... within
        the section that is contained by black ink or is all the same contiguous color set'): the area round the click (cc.fill_area: black ink with small
        gaps closed, and a colour change bigger than Colour match, stop it) goes to the tool that is on as its outlines, the way a free-form outline did."""
        if self.why_mode and self._cur_tool() is None:                 # v0.37.31: 'Why?' is on - the click asks about the spot
            if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
                self._why_at(x, y)
            return
        job = self._cur()
        cur = self._cur_tool()
        if job is None or job.clean is None or cur is None:
            return
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            return
        self._new_mark()
        if getattr(self, "protect_mode", False) and self._unprotect_at(x, y):
            return
        tol = float(self.var_match.get())
        s = self._area_shown                                             # v0.37.62: the blue area on the page is the one that is taken
        m = s[1] if s is not None and self._same_area(s[0], self._area_key()) and mask_at(s[1], x, y) else self._fill_mask(job, cur, x, y, round(tol, 1))
        self._area_off()
        rings = cc.fill_rings(m) if m is not None else []
        if not rings:
            self.status.configure(text="That is a black line. Click inside the area next to it.")
            return
        share = float((m > 0).mean())
        n0 = len(job.edits)
        self._lasso_done(rings)
        if len(job.edits) > n0:
            if self._live_ok() is not None:                         # v0.37.61: Colour match can still change this area
                self._live["at"] = (x, y)
                self._show_live()
            self.status.configure(text="%s inside the area clicked (%.1f%% of the page, Colour match %d). Z undoes, V compares." % (
                TOOL_LABEL.get(cur, cur), 100.0 * share, int(round(tol))))
        else:
            t = self.status.cget("text").replace("inside the outline", "in that area").replace("the outline", "that area").replace(
                "Draw round", "Click inside").replace("draw round", "click inside").replace("Draw a larger outline", "Click a bigger area")
            self.status.configure(text=t)

    @safe_tool("Repair")
    def repair_area_marked(self, poly):
        job = self._cur()
        if job is None or job.clean is None:
            return
        sens = self._pct_of("repair") / 100.0
        self.status.configure(text="Looking for the crease / tear lines inside the outline...")
        self.update_idletasks()
        out, n = cc.repair_area(job.clean.astype(np.float32) / 255.0, poly, sens)
        for k_ in (1.7, 3.0):                                  # v0.37.59: fainter lines are looked for without asking you to raise Strength first
            if not n or not self._shows(out, None):
                sens = min(3.0, sens * k_)
                out, n = cc.repair_area(job.clean.astype(np.float32) / 255.0, poly, sens)
        if not n:
            self.status.configure(text="No crease or tear line found inside that outline, not even a faint one. Switch to Brush and "
                                       "paint over it.")
            return
        self._commit_edit(out, "repairs", "Crease / tear lines found and repaired inside the outline (drawn lines kept). Z undoes, V compares.",
                          {"kind": "repair", "poly": poly, "sens": round(sens, 2)})

    @safe_tool("Eraser")
    def eraser_area_marked(self, poly):
        job = self._cur()
        if job is None or job.clean is None:
            return
        guard = bool(self.var_guard.get())
        out, n, paper = cc.erase_strokes(job.clean.astype(np.float32) / 255.0, [], 0.0, guard=guard, mask=cc.poly_mask(job.clean.shape, poly))
        if not n or not self._shows(out, None):
            self._insist("eraser", None, poly=poly, guard=guard, **({"paper": tuple(int(v) for v in paper[:3])} if paper is not None else {}))
            return
        self._commit_edit(out, "eraser_strokes", "Marks on the paper inside the outline erased to #%02X%02X%02X. Z undoes, V compares." % tuple(paper[:3]),
                          {"kind": "eraser", "poly": poly, "guard": guard, "paper": tuple(int(v) for v in paper[:3])})

    @safe_tool("Add colour")
    def pencil_area_marked(self, poly):
        """Add colour with a box or a free-form outline: the area is filled with the picked colour (or its texture), up to the black lines."""
        job = self._cur()
        if job is None or job.clean is None:
            return
        tex, guard = bool(self.var_tex.get()), bool(self.var_guard.get())
        if tex and self.pencil_src is None:
            self.status.configure(text="Texture copies from a spot you pick: Alt + click a clean spot first, then click inside the area.")
            return
        if not tex and self.pencil_rgb is None:
            self.status.configure(text="Pick a colour first: Alt + click a spot on the cleaned page (or press Pick colour, or Paper).")
            return
        src = (self.pencil_src[0] - cc.poly_first(poly)[0], self.pencil_src[1] - cc.poly_first(poly)[1]) if tex else None
        rgb = None if tex else tuple(int(v) for v in self.pencil_rgb[:3])
        amount = self._pct_of("pencil") / 100.0
        out, n = cc.pencil_strokes(job.clean.astype(np.float32) / 255.0, [], 0.0, rgb=rgb, src=src, guard=guard,
                                   mask=cc.poly_mask(job.clean.shape, poly), amount=amount)
        if not n:
            self.status.configure(text="Nothing filled: the area was empty or covers too much of the page (nearly all of it).")
            return
        edit = {"kind": "pencil", "poly": poly, "guard": guard, "amount": round(amount, 2)}
        edit.update({"src": tuple(src)} if tex else {"rgb": rgb})
        self._commit_edit(out, "pencil_strokes", "Area filled%s. Z undoes, V compares." % (" (texture)" if tex else " with " + self._pencil_hex().upper()), edit)

    @safe_tool("Contrast / light")
    def tone_marked(self, poly=None, whole=False):
        job = self._cur()
        if job is None or job.clean is None:
            return
        if whole:
            self._new_mark()
        c, l = int(self._tone["contrast"]), int(self._tone["light"])
        if c == 0 and l == 0:
            self.status.configure(text="Contrast and Light are both 0: set one with - / + first, then select the area (or press Apply to whole page).")
            return
        f = job.clean.astype(np.float32) / 255.0
        area = None if whole else cc.poly_mask(f.shape, poly)
        out, share = cc.adjust_tone(f, c, l, area=area)
        if share <= 0 or not self._shows(out, None):
            self._insist("tone", None, contrast=c, light=l, **({"whole": True} if whole else {"poly": poly}))
            return
        edit = {"kind": "tone", "contrast": c, "light": l}
        edit.update({"whole": True} if whole else {"poly": poly})
        self._commit_edit(out, "tone_changes", "Contrast %+d, Light %+d %s (paper and black kept). Z undoes, V compares."
                          % (c, l, "on the whole page" if whole else "inside the area"), edit)

    def ask_lettering(self):
        """Small window: the person types the caption's words. Returns the text, or None if cancelled."""
        win = tk.Toplevel(self)
        win.title("Redraw lettering")
        win.transient(self)
        ttk.Label(win, text="Type the words in the box as they should read, one line per line of the caption.\n"
                            "(Lines that are already fine are kept exactly as scanned.)", justify="left").pack(padx=12, pady=(12, 6), anchor="w")
        txt = tk.Text(win, width=44, height=12, wrap="none", font=("Consolas", 11))
        txt.pack(padx=12, pady=4)
        txt.focus_set()
        res = {"v": None}

        def ok():
            res["v"] = txt.get("1.0", "end").strip("\n")
            win.destroy()
        row = ttk.Frame(win)
        row.pack(pady=(4, 12))
        ttk.Button(row, text="Redraw", command=ok).pack(side="left", padx=6)
        ttk.Button(row, text="Cancel", command=win.destroy).pack(side="left", padx=6)
        win.grab_set()
        self.wait_window(win)
        return res["v"]

    @safe_tool("Redraw lettering")
    def redraw_marked(self, box):
        job = self._cur()
        if job is None or job.clean is None:
            return
        words = self.ask_lettering()
        if not words or not words.strip():
            self.status.configure(text="Redraw lettering: nothing typed, nothing changed.")
            return
        info = {}
        out, done = cc.redraw_lettering(job.clean.astype(np.float32) / 255.0, box, words, info)
        if not done:
            self.status.configure(text=info.get("message") or "Nothing needed redrawing.")
            return
        lines_ = words.strip().splitlines()
        rt = " | ".join(lines_[i - 1] for i in done if i - 1 < len(lines_))
        rt = (job.report.get("redraw_text", "") + (" / " if job.report.get("redraw_text") else "") + rt)
        note = ""
        if info.get("missing"):
            note = " (no example of %s on the page, those lines were left alone)" % ", ".join(info["missing"])
        self._commit_edit(out, "redraws", "Redrew line(s) %s from your typed words%s. Z undoes, V compares."
                          % (", ".join(str(i) for i in done), note), {"kind": "redraw", "box": tuple(box), "text": words},
                          amount=len(done), extra={"redraw_text": rt})

    def _other_tool(self):
        return any(getattr(self, t + "_mode", False) for t in self.TOOL_HINTS if t != "fix")

    def _commit_edit(self, new, key, message, edit, amount=1, extra=None):
        """Put a hand edit on the CLEANED page (undoable with Z) and note it in the report."""
        job = self._cur()
        new, edit = self._painted(job.clean, new, edit)     # v0.36.79: a box tool painted with the brush changes the painted pixels only
        if new is None and self.__dict__.get("_all_safe"):
            self.status.configure(text=ALL_SAFE_TEXT)
            return
        if new is None:
            self.status.configure(text="Nothing changed under the stroke: paint over the area itself (black lines stay as they are while 'Leave black lines alone' is on).")
            return
        new8 = cc.to_u8(new)                                # any error happens here, before the page is touched
        job.history.append((job.clean, dict(job.report)))
        job.edits.append(edit)
        self._persist_edits(job)
        job.clean = new8
        job.report = dict(job.report, **{key: int(job.report.get(key, 0)) + amount}, **(extra or {}))
        job.last_fix, job.peek = None, False
        self.pane_c.title = self._done_title()
        self.pane_c.set_image(Image.fromarray(job.clean))
        self.pane_c.set_marks(None, None)
        self._set_info(self._describe(job.report))
        self._refresh_changes(job, self.idx)
        self._set_fix_buttons()
        self._made(job, edit)
        if edit.get("rgb") and edit.get("kind") in ("pencil", "untint") and not self._refilling:
            self._used_colour(edit["rgb"])
        self.status.configure(text=message)

    BROAD = {"tint": 0.001, "fix": 0.004, "tape": 0.004, "colour": 0.03, "recover": 0.03, "keepcol": 0.01, "tone": 0.03}      # share of the mark that must change to count

    def _shows(self, out, box):
        """v0.37.59: the tool's result can be seen where you marked (under the stroke, inside the area, in the box): a handful of pixels under a long stroke is
        'nothing happened' to the person who painted it."""
        job = self._cur()
        before = job.clean.astype(np.float32) / 255.0
        paint = self._paint or {}
        area = edit_mask(job.clean.shape, paint)
        if area is None and box is not None:
            H, W = job.clean.shape[:2]
            area = np.zeros((H, W), np.uint8)
            area[int(box[1] * H):int(box[3] * H) + 1, int(box[0] * W):int(box[2] * W) + 1] = 1
        share = self.BROAD.get(self._cur_tool(), 0.0)
        return cc.seen(before, np.asarray(out, np.float32), area, (max(share, 0.05) if share and paint else share))

    def _insist(self, kind, box=None, strength=1.0, **more):
        """v0.37.59 ('Think about auto cleaning or converting as a separate process from the fix tools'): the careful tool changed nothing that can be seen where
        you marked: do the plain version of it there (cc.insist). Undo takes it back like any other fix. Returns True when something was done."""
        job = self._cur()
        paint = self._paint or {}
        edit = {"kind": kind, "anyway": 1, "strength": round(float(strength), 2)}
        edit.update({"box": tuple(box)} if box is not None else {})
        edit.update(more)
        ref = job.ref if job.ref is not None and job.ref.shape == job.clean.shape else None
        self.update_idletasks()
        out, say = cc.insist(kind, job.clean.astype(np.float32) / 255.0, box, ref, strength, pt=more.get("pt"), mask=edit_mask(job.clean.shape, dict(paint, **more)),
                             tone=(more.get("contrast", 0), more.get("light", 0)), paper=more.get("paper"))
        if out is not None and not self._shows(out, box):
            out, say = None, "There is next to nothing to change there: it is like that already."
        if out is None:
            self.status.configure(text=say)
            return False
        n = len(job.edits)
        self._commit_edit(out, INSIST_KEY[kind], say + " Strength sets how much; Z undoes, V compares.", edit)
        return len(job.edits) > n

    @safe_tool("Clean text box")
    def text_marked(self, box):
        job = self._cur()
        if job is None or job.clean is None:
            return
        linfo = {}
        out, n = cc.clean_text_box(job.clean.astype(np.float32) / 255.0, box, info_out=linfo)
        if not n or not self._shows(out, box):
            self._insist("text", box)
            return
        bits = [w for k, w in (("sharpen", "sharpened"), ("thin", "thinned"), ("darken", "darkened")) if linfo.get(k, 0) > 0.05]
        self._commit_edit(out, "text_boxes", "Text box cleaned%s - the wording was not changed. Z undoes, V compares."
                          % ((" and letters " + " and ".join(bits)) if bits else ""), {"kind": "text", "box": tuple(box)},
                          extra={"text_fixed": ", ".join(bits)})

    def _tool_unavailable(self, job, tool):
        """Why a tool that needs the aligned original (Revert, Strengthen colour) cannot be used on the page on screen."""
        if job is None or job.clean is None:
            return "%s: wait until the page has finished cleaning (a page you open again is cleaned again first)." % tool
        return "%s is not available for this page: its original could not be lined up with the cleaned page." % tool

    def _strength(self):
        try:
            return round(min(max(float(self.var_recover_strength.get()), STRENGTH_MIN), STRENGTH_MAX), 2)
        except Exception:
            return RECOVER_DEFAULT

    @safe_tool("Strengthen colour")
    def colour_marked(self, box):
        """Make the printed colour inside the box clearly stronger: what cleaning took off is put back first, then the colour is lifted by
        the Strength slider (colour only, never clipped). The original is used when it lines up, but is not required."""
        job = self._cur()
        if job is None or job.clean is None:
            self.status.configure(text=self._tool_unavailable(job, "Strengthen colour"))
            return
        strength = self._strength()
        cur = job.clean.astype(np.float32) / 255.0
        ref = job.ref.astype(np.float32) / 255.0 if job.ref is not None and job.ref.shape == job.clean.shape else None
        out, frac = cc.strengthen_colour(ref, cur, box, strength)
        before, after = _box_chroma(cur, box), _box_chroma(out, box)
        if frac <= 0 or after - before < 1.0 or not self._shows(out, box):        # v0.37.59: it said 'already at its strongest' and did nothing you could see
            self._insist("colour", box, strength)
            return
        msg = "Colour strengthened (colour strength %.0f -> %.0f, colour only). Z undoes, V compares." % (before, after)
        self._commit_edit(out, "colour_boxes", msg, {"kind": "colour", "box": tuple(box), "strength": strength})

    @safe_tool("Remove tape smudge")
    def tape_marked(self, box):
        job = self._cur()
        if job is None or job.clean is None:
            self.status.configure(text=self._tool_unavailable(job, "Remove tape smudge"))
            return
        self.status.configure(text="Removing the tape smudge and rebuilding the area (a few seconds)...")
        self.update_idletasks()
        info = {}
        sens = self._pct_of("tape") / 100.0
        out, share = cc.remove_tape_smudge(job.clean.astype(np.float32) / 255.0, box, tape_params(sens), info)
        if share <= 0 or not self._shows(out, box):
            self._insist("tape", box, sens)
            return
        extra = " Part of it could not be matched and was smoothed in." if info.get("smoothed_px") else ""
        how = "its brown lifted off the drawing (several colours meet there)" if info.get("lifted") else "the area rebuilt from the artwork around it"
        self._commit_edit(out, "tape_smudges", "Tape smudge removed and %s.%s Z undoes, V compares." % (how, extra),
                          dict({"kind": "tape", "box": tuple(box)}, **({"sens": round(sens, 2)} if sens != 1.0 else {})))

    @safe_tool("Pen / pencil mark")
    def pen_marked(self, box):
        """v0.37.37: Repair > Pen / pencil mark in a box (or the box round a Fill area / a brush stroke: _commit_edit keeps the result inside
        the area or under the stroke). Painted, the stroke shows the mark, so a mark that runs into a black line is taken too (not strict)."""
        job = self._cur()
        if job is None or job.clean is None:
            self.status.configure(text=self._tool_unavailable(job, "Pen / pencil mark"))
            return
        sens = self._pct_of("pen") / 100.0
        painted = getattr(self, "_paint", None) is not None
        info = {}
        out, n = cc.remove_pen_marks(job.clean.astype(np.float32) / 255.0, box, sens, info, strict=not painted)
        if not n or not self._shows(out, box):
            self._insist("pen", box, sens)
            return
        self._commit_edit(out, "pen_marks", "Pen / pencil mark removed and filled in from the printed colour round it (printed lines kept). "
                                            "Z undoes, V compares.",
                          dict({"kind": "pen", "box": tuple(box)}, **({"sens": round(sens, 2)} if sens != 1.0 else {})))

    @safe_tool("Fill white dots")
    def dots_marked(self, box):
        job = self._cur()
        if job is None or job.clean is None:
            self.status.configure(text=self._tool_unavailable(job, "Fill white dots"))
            return
        info = {}
        sens = self._pct_of("dots") / 100.0
        out, n = cc.fill_white_dots(job.clean.astype(np.float32) / 255.0, box, dots_params(sens), info)
        if not n or not self._shows(out, box):
            self._insist("whitedots", box, sens)
            return
        sk = info.get("skipped") or {}
        kept = sum(sk.values())
        self._commit_edit(out, "dots_filled", "%d white dot(s) filled%s. Z undoes, V compares."
                          % (n, ("; %d other white spot(s) kept (highlights, lettering, halftone, margins)" % kept) if kept else ""),
                          dict({"kind": "whitedots", "box": tuple(box)}, **({"sens": round(sens, 2)} if sens != 1.0 else {})), amount=n)

    @safe_tool("Bold text")
    def bold_marked(self, box):
        """v0.37.25 (#10): Bold text - the letters inside the box darker and a little thicker (cc.strengthen_lettering). The Strength slider
        sets how much (100% = as made). An edit like the others: Z undoes it, Reset page takes it off, a page cleaned again gets it back."""
        job = self._cur()
        if job is None or job.clean is None:
            self.status.configure(text=self._tool_unavailable(job, "Bold text"))
            return
        strength = round(self._pct_of("bold") / 100.0, 2)
        cur = job.clean.astype(np.float32) / 255.0
        info = {}
        out, n = cc.strengthen_lettering(cur, box, strength, info_out=info)
        if not n or not self._shows(out, box):
            self._insist("bold", box, strength)
            return
        self._commit_edit(out, "bold_boxes", "Lettering made bolder (%d letter pixels, strength %d%%). Z undoes, V compares, Reset page takes it off."
                          % (info.get("letters_px", 0), int(round(strength * 100))), {"kind": "bold", "box": tuple(box), "strength": strength})

    @safe_tool("Recover faded colour")
    def recover_marked(self, box):
        """Raise washed-out printed colour inside the box toward how rich the same hue is elsewhere on the page. Needs the
        aligned original (to tell printed colour from paper); says why when it cannot run, and never touches the page then."""
        job = self._cur()
        if job is None or job.clean is None:
            self.status.configure(text=self._tool_unavailable(job, "Recover faded colour"))
            return
        strength = self._strength()
        cur = job.clean.astype(np.float32) / 255.0
        ref = job.ref.astype(np.float32) / 255.0 if job.ref is not None and job.ref.shape == job.clean.shape else None
        out, share = cc.recover_faded_colour(ref, cur, box, strength)
        before, after = _box_chroma(cur, box), _box_chroma(out, box)
        if share <= 0 or after - before < 1.5 or not self._shows(out, box):
            self._insist("recover", box, strength)
            return
        msg = "Faded colour recovered in %.0f%% of that box (colour strength %.0f -> %.0f; colour only). Z undoes, V compares." % (100 * share, before, after)
        self._commit_edit(out, "recovered_boxes", msg, {"kind": "recover", "box": tuple(box), "strength": strength})

    @safe_tool("Keep colour")
    def keepcol_marked(self, box):
        """Inside the box, put back the page as it was before Deep black ink (the page's black point stays), so a
        dark jacket that was taken for black ink keeps its own colour. Needs that picture, which exists only when those steps
        changed the page; says why when it cannot run, and never touches the page then."""
        job = self._cur()
        kc = getattr(job, "keepcol", None) if job is not None else None
        if job is None or job.clean is None:
            self.status.configure(text="Keep colour: wait until the page has finished cleaning (a page you open again is cleaned again first).")
            return
        cur = job.clean.astype(np.float32) / 255.0
        out, n = cc.keep_region(kc.astype(np.float32) / 255.0, cur, box) if kc is not None and kc.shape == job.clean.shape else (cur, 0)
        if not n or not self._shows(out, box):                     # v0.37.59: no picture without Deep black ink, or it is the same there: the scan's own colour
            self._insist("keepcol", box)
            return
        self._commit_edit(out, "kept_colours", "Colour kept there (Deep black ink is undone there). Z undoes, V compares.",
                          {"kind": "keepcol", "box": tuple(box)})

    @safe_tool("Spots")
    def specks_marked(self, box):
        job = self._cur()
        if job is None or job.clean is None:
            return
        sens = self._pct_of("specks") / 100.0
        info = {}
        out, n = spots_fix(job.clean.astype(np.float32) / 255.0, box, sens, info)
        if not n or not self._shows(out, box):
            self._insist("spots", box, sens)
            return
        bits = [t % v for t, v in (("%d speck(s) removed", info.get("specks", 0)), ("%d white dot(s) filled", info.get("dots", 0)),
                                   ("%d white gap(s) beside a line filled with its colour", info.get("gaps", 0))) if v]
        self._commit_edit(out, "specks_removed", "%s. Z undoes, V compares." % "; ".join(bits).capitalize(),
                          dict({"kind": "spots", "box": tuple(box)}, **({"sens": round(sens, 2)} if sens != 1.0 else {})), amount=n)

    @safe_tool("Repair")
    def repair_stroke(self, pts):
        job = self._cur()
        if job is None or job.clean is None or not self.repair_mode:
            return
        out, n = cc.repair_strokes(job.clean.astype(np.float32) / 255.0, [pts], self.pane_c.brush_w)
        if not n:
            self.status.configure(text="Nothing repaired: the stroke was empty or covers too much of the page to fill in without inventing art.")
            return
        self._commit_edit(out, "repairs", "Repaired along the stroke. Z undoes, V compares.",
                          {"kind": "repair", "pts": [tuple(p) for p in pts], "width": self.pane_c.brush_w})

    def _paint_tool(self):
        """v0.36.79: the box tool that is on and can be painted (a PAINTABLE name), or None."""
        for name in PAINTABLE:
            if getattr(self, name + "_mode", False):
                return name
        return None

    def _tab_mark(self, e=None):
        """Tab: Box / Brush for the box tool that is on (with no such tool on, Tab moves between controls as usual)."""
        cur = self._cur_tool()
        modes = TOOL_MODES.get(cur, ()) if cur else ()
        if isinstance(getattr(e, "widget", None), _TEXT_OWNERS) or len(modes) < 2:
            return None
        m = self._eff_mode(cur)
        self.var_mark.set(modes[(modes.index(m) + 1) % len(modes)] if m in modes else modes[0])   # v0.36.83 (v0.37.29: from Move: the first)
        self.status.configure(text="%s: %s." % (TOOL_LABEL.get(cur, cur), {"brush": "paint over the area; only the painted pixels change ([ and ] set the brush size)",
                                                                              "box": "drag a box round the area",
                                                                              "fill": "click inside an area - it is fixed up to the black lines round it"}[self.var_mark.get()]))
        return "break"

    def paint_box_stroke(self, pts):
        """v0.36.79: a box tool painted with the brush. The tool works on the box round the stroke (cc.stroke_box) through its own code; its
        result is kept under the stroke only (in _commit_edit / fix_marked, through self._paint), and the edit records the stroke."""
        job = self._cur()
        name = self._paint_tool()
        if job is None or job.clean is None or name is None:
            return
        w = float(self.pane_c.brush_w)
        box = cc.stroke_box(job.clean.shape, [pts], w)
        if box is None:
            return
        n0 = len(job.edits)
        self._paint = {"pts": [tuple(p) for p in pts], "width": w,
                       "guard": bool(self.var_guard.get()) and PAINTABLE[name] not in PAINT_UNGUARDED}
        try:
            if name == "fix":
                job.spot_box, job.spot_ref, job.last_fix = box, None, None
                self.fix_marked()
            else:
                getattr(self, {"specks": "specks_marked", "tape": "tape_marked", "pen": "pen_marked", "colour": "colour_marked", "recover": "recover_marked",
                               "keepcol": "keepcol_marked", "dots": "dots_marked", "bold": "bold_marked", "tint": "tint_marked", "protect": "protect_marked"}[name])(box)
        finally:
            self._paint = None
        if len(job.edits) == n0:                                # nothing was done: the tool's own words, said for a painted stroke
            t = self.status.cget("text")
            for old, new in (("in that box", "under the stroke"), ("in the box", "under the stroke"), ("that box", "the painted area"),
                             ("Drag a box round", "Paint over"), ("drag a box round", "paint over"), ("drag a different box", "paint a different stroke"),
                             ("Drag a larger box", "Paint a wider stroke"), ("drag a box", "paint"), ("next to that box", "next to the stroke")):
                t = t.replace(old, new)
            self.status.configure(text=t)

    def _painted(self, before, new, edit):
        """The tool's result as it goes on the page: under the stroke or in the area only (_painted_only), and v0.37.62: not on what is protected."""
        self._all_safe = False
        new, edit = self._painted_only(before, new, edit)
        job = self._cur()
        rings = protect_rings(job)[0] if new is not None and getattr(job, "protect", None) else []
        if not rings:
            return new, edit
        out = keep_safe(before, cc.to_u8(new), rings)
        self._all_safe = out is None
        return (None if out is None else out.astype(np.float32) / 255.0), dict(edit, safe=rings)

    def _painted_only(self, before, new, edit):
        """While a painted stroke is applied (self._paint): keep `new` under the stroke only and add the stroke to `edit`.
        Returns (image, edit), or (None, edit) when the stroke changed nothing."""
        bt = BLEND_KINDS.get(edit.get("kind"))
        step = lambda a: cc.to_u8(a).astype(np.float32) / 255.0      # v0.37.61: rounded where apply_edit rounds, so a fix put on again is the same to the last bit
        if self._paint or (bt is not None and self._pct_of(bt) < 100):
            new = step(new)
        if bt is not None and self._pct_of(bt) < 100:                # v0.36.83: Strength keeps that share of the tool's result
            new = step(cc.blend_amount(before.astype(np.float32) / 255.0, new, self._pct_of(bt)))
            edit = dict(edit, pct=self._pct_of(bt))
        pt = self._paint
        if not pt:
            return new, edit
        if pt.get("poly"):                                           # v0.36.83: a free-form outline: its result inside the outline only
            out, n = cc.limit_to_poly(before.astype(np.float32) / 255.0, np.asarray(new, np.float32), pt["poly"])
            return (out if n else None), dict(edit, poly=pt["poly"])
        out, n = cc.limit_to_strokes(before.astype(np.float32) / 255.0, np.asarray(new, np.float32), [pt["pts"]], pt["width"], guard=pt["guard"])
        return (out if n else None), dict(edit, pts=pt["pts"], width=pt["width"], guard=pt["guard"])

    def _brush_stroke(self, pts):
        """A stroke was painted on the cleaned page: it goes to the brush tool that is on (Repair, Pencil or Eraser, or a box tool painted)."""
        self._new_mark()
        if len(pts) == 1 and self._unprotect_at(*pts[0]):
            return
        if self.pane_c.straight and self._line_from_dab(pts):         # v0.37.62: Shift + click after a click: one line, not a dot and a line
            return
        self._stroke_done(pts)

    def _line_from_dab(self, pts):
        """The first end of a straight line was a click, and that dot was already a fix: it is taken off and the line made instead. Returns True when done."""
        job = self._cur()
        e = job.edits[-1] if job is not None and job.edits and job.history else None
        ps = e.get("pts") if e is not None and edit_applied(e) else None
        if not ps or e.get("kind") != self._stroke_kind() or max(abs(p[0] - pts[0][0]) + abs(p[1] - pts[0][1]) for p in ps) > 0.004:
            return False
        first = (job.clean, job.report, list(job.edits), list(job.history), job.pre_tint)
        job.clean, job.report = job.history.pop()[:2]
        job.edits.pop()
        self._stroke_done(pts)
        if len(job.edits) < len(first[2]):                            # nothing done along the line: the dot stays
            said = self.status.cget("text")
            job.clean, job.report, job.edits, job.history, job.pre_tint = first
            self._persist_edits(job)
            self._show_state(job, said)
        return True

    def _stroke_kind(self):
        return PAINTABLE.get(self._paint_tool()) or self._cur_tool()

    def _stroke_done(self, pts):
        if self._paint_tool() is not None and self.var_mark.get() == "brush":
            self.paint_box_stroke(pts)
        elif self.pencil_mode:
            self.pencil_stroke(pts)
        elif self.eraser_mode:
            self.eraser_stroke(pts)
        else:
            self.repair_stroke(pts)

    def toggle_pencil_mode(self):
        self._toggle_tool("pencil")
        if self.pencil_mode and self.pencil_rgb is None:
            self.status.configure(text="Pencil: first Alt + click a spot on the cleaned page to take its colour (or press Pick colour, or Paper).")

    # -- v0.37.62: protected areas
    def toggle_protect_mode(self):
        """The Protect button: mark areas; pressed again: back to the tool that was on."""
        if self.protect_mode:
            back, self._before_protect = self._before_protect, None
            self._toggle_tool("protect")
            if back and not getattr(self, back + "_mode", False):
                self._switch_to(back)
            return
        self._before_protect = self._cur_tool()
        self._toggle_tool("protect")

    @safe_tool("Protect")
    def protect_marked(self, box=None):
        """The marked place becomes a protected area; a click (or a tiny box) in a protected one takes that one off."""
        job = self._cur()
        if job is None or job.clean is None:
            return
        shape = job.clean.shape
        paint = self._paint or {}
        mask = edit_mask(shape, paint)
        if mask is None and box is not None:
            mask = np.zeros(shape[:2], np.uint8)
            b = cc._box_px(box, *shape[:2])
            mask[b[1]:b[3], b[0]:b[2]] = 255
        rings = cc.fill_rings(mask)
        if not rings:
            self.status.configure(text="Protect: mark a little more than that.")
            return
        geo = json.loads(json.dumps([{k: v for k, v in e.items() if k not in ("id", "skipped", "enabled")} for e in job.edits if e.get("kind") in GEOM_KINDS and edit_applied(e)], default=str))
        job.protect = job.protect + [{"id": 1 + max([a["id"] for a in job.protect] or [0]), "rings": rings, "geo": geo, "shape": list(shape[:2])}]
        self._persist_edits(job)
        self._show_protect()
        self.status.configure(text="Protected (%.1f%% of the page): no fix tool changes it. Mark more, or press the button again to go on with your tool." % (100.0 * float((mask > 0).mean())))

    def _unprotect_at(self, x, y):
        """A click inside a protected area with Protect on: that area is taken off. Returns True when there was one."""
        job = self._cur()
        if job is None or not self.protect_mode or not job.protect:
            return False
        for a in reversed(job.protect):
            one = types.SimpleNamespace(protect=[a], clean=job.clean, edits=job.edits, _protect_was=None)
            rings = protect_rings(one)[0]
            if rings and edit_covers({"poly": rings}, x, y, job.clean.shape):
                job.protect = [b for b in job.protect if b is not a]
                self._persist_edits(job)
                self._show_protect()
                self.status.configure(text="That area is not protected any more.")
                return True
        return False

    def clear_protect(self):
        job = self._cur()
        if job is None or not job.protect:
            self.status.configure(text="Nothing is protected on this page.")
            return
        job.protect = []
        self._persist_edits(job)
        self._show_protect()
        self.status.configure(text="Nothing is protected on this page any more. Fixes already made stay as they are.")

    def _show_protect(self):
        """The stripes on the page (only while a tool is on, so you can look at the page without them) and the line in the card."""
        job = self._cur()
        rings, n = protect_rings(job) if job is not None and getattr(job, "protect", None) and job.clean is not None else ([], 0)
        lost = len(job.protect) - n if job is not None and getattr(job, "protect", None) else 0
        self.lbl_protect.configure(text="Protected areas: %s%s" % (n or "none", "  (%d off the page)" % lost if lost else ""))
        self.btn_protect.configure(text="Done protecting" if self.protect_mode else "Protect an area")
        self.btn_unprotect.configure(state="normal" if job is not None and getattr(job, "protect", None) else "disabled")
        shown = rings if rings and self._cur_tool() is not None else None
        if shown is not self.pane_c.safe_rings:
            self.pane_c.set_safe(shown)

    # -- v0.37.62: Fill area shows its area before the click
    AREA_MS = 90

    def _fill_mask(self, job, cur, x, y, tol, cache=None):
        """The area Fill area takes for a click at (x, y): a mask, or None."""
        kc = getattr(job, "keepcol", None)
        if cur == "keepcol" and kc is not None and kc.shape == job.clean.shape:
            return cc.keepcol_fill_area(kc, job.clean, x, y, tol=tol)      # v0.37.29: the dark area that turned black is the area, its outline the wall
        return cc.fill_area_any(job.clean, x, y, tol, cache)

    def _area_key(self):
        """What a shown area belongs to: the picture, the tool and Colour match. None: no area is shown now."""
        job, cur = self._cur(), self._cur_tool()
        if job is None or job.clean is None or cur is None or self.why_mode or self.auto_accept or self._eff_mode(cur) != "fill" or getattr(job, "peek", False):
            return None
        return job.clean, cur, round(float(self.var_match.get()), 1)

    @staticmethod
    def _same_area(a, b):
        return a is not None and b is not None and a[0] is b[0] and a[1:] == b[1:]

    def _area_hover(self, x, y):
        """The mouse is over the page at (x, y) while Fill area is on: show that area, once it rests there."""
        key = self._area_key()
        if key is None:
            self._area_off()
            return
        self._area_at = (x, y)
        s = self._area_shown
        if s is not None and self._same_area(s[0], key) and mask_at(s[1], x, y):
            return
        self._area_off(keep_at=True)
        self._area_id = self.after(self.AREA_MS, self._area_go)

    def _area_off(self, keep_at=False):
        if self._area_id is not None:
            self.after_cancel(self._area_id)
        self._area_id, self._area_want = None, None
        if not keep_at:
            self._area_at = None
        if self._area_shown is not None:
            self._area_shown = None
            self.pane_c.set_area(None)

    def _area_again(self):
        """Colour match moved: the area at the last place of the mouse, with the new value."""
        at = self._area_at
        if at is not None and self._area_key() is not None:
            self._area_off(keep_at=True)
            self._area_id = self.after(self.AREA_MS, self._area_go)

    def _area_go(self):
        self._area_id = None
        key, at = self._area_key(), self._area_at
        if key is None or at is None:
            return
        job = self._cur()
        self._area_want = want = (key, at)
        view = types.SimpleNamespace(clean=job.clean, keepcol=getattr(job, "keepcol", None))
        self._area_job = self._area_pool.submit(self._fill_mask, view, key[1], at[0], at[1], key[2], self._area_cache)
        self._area_wait(want, self._area_job)

    def _area_wait(self, want, fut):
        if self._area_want is not want:
            return                                                    # (the mouse went on)
        if not fut.done():
            self._area_id = self.after(30, lambda: self._area_wait(want, fut))
            return
        self._area_id = self._area_want = None
        try:
            m = fut.result()
        except Exception:
            m = None
        if m is not None and self._same_area(want[0], self._area_key()):
            self._area_shown = (want[0], m)
            self.pane_c.set_area(m)

    def toggle_tint_mode(self):
        self._toggle_tool("tint")

    def _tint_hex(self):
        c = self.tint_rgb or getattr(self, "tint_found", None)
        return "#%02X%02X%02X" % tuple(c[:3]) if c else None

    def _show_tint(self):
        hx = self._tint_hex()
        self.tint_swatch.configure(bg=hx or VIEW_BG)
        self.lbl_tint.configure(text=hx or "auto")
        if self.tint_rgb is None:                                        # (the code box holds only what the person chose: empty = the mark decides)
            if self.focus_get() is not self.ent_tint:
                self.var_tint_hex.set("")
        elif self.focus_get() is not self.ent_tint:
            self.var_tint_hex.set(hx)
            self.ent_tint.configure(highlightbackground=CARD_EDGE, highlightcolor=CARD_EDGE)
        self._sync_tools()

    def tint_similar(self):
        """v0.37.63: this page's whole-page Remove tint for the other pages (Apply to similar pages, without trim or the other choices)."""
        job = self._cur()
        if job is None or not any(e.get("kind") == "untint" and e.get("whole") and not e.get("back") and edit_applied(e) for e in job.edits):
            self.status.configure(text="First press Apply to whole page here, and look if it is right. Similar pages then gives the same to the pages you tick.")
            return None
        return self.apply_to_similar(tint_only=True)

    def _tint_typed(self, final):
        """The hex box of Remove tint (as Add colour's): a valid code is the colour at once; a wrong one is marked red when you leave the box."""
        txt = self.var_tint_hex.get()
        hx = normalize_hex(txt)
        if final and not txt.strip():                                    # v0.37.67: emptied: the mark decides again
            self.ent_tint.configure(highlightbackground=CARD_EDGE, highlightcolor=CARD_EDGE)
            if self.tint_rgb is not None:
                self.tint_rgb = self.tint_found = None
                self._show_tint()
                self.status.configure(text="Remove tint now takes out the tint that covers most of what you mark.")
            return
        if hx is None:
            if final and txt.strip():
                self.ent_tint.configure(highlightbackground=STATE_COLOURS["flag"], highlightcolor=STATE_COLOURS["flag"])
                self.status.configure(text="%r is not a colour code: use 6 hex digits, like #F2DDA4 or F2DDA4." % txt.strip())
            return
        self.ent_tint.configure(highlightbackground=CARD_EDGE, highlightcolor=CARD_EDGE)
        rgb = tuple(int(hx[i:i + 2], 16) for i in (1, 3, 5))
        if self.tint_rgb == rgb and not final:
            return
        self.tint_rgb = rgb
        if final:
            self.var_tint_hex.set(hx)
        self._show_tint()
        if final:
            self.status.configure(text="Remove tint takes out %s. Mark where, or press Apply to whole page." % hx)

    @safe_tool("Remove tint")
    def tint_marked(self, box=None):
        """v0.37.60: Remove tint in the box / stroke / area (None: the whole page), or Put back there."""
        job = self._cur()
        if job is None or job.clean is None:
            self.status.configure(text=self._tool_unavailable(job, "Remove tint"))
            return
        if box is None:
            self._new_mark()
        whole = {"whole": True} if box is None else {"box": tuple(box)}
        cur = job.clean.astype(np.float32) / 255.0
        if self.var_tint_back.get():
            taken = any(e.get("kind") == "untint" and not e.get("back") for e in job.edits)
            src, scan = (job.pre_tint if taken and job.pre_tint is not None and job.pre_tint.shape == job.clean.shape else None), {}
            how = "as it was before Remove tint"
            if src is None and any(e.get("kind") == "untint" for e in job.baked) and job.ref is not None and job.ref.shape == job.clean.shape:
                src, scan, how = job.ref, {"scan": True}, "as in the original scan (this page was saved with the tint taken out)"
            if src is None:
                self.status.configure(text="Put back: no tint has been taken out of this page yet.")
                return
            out, n = cc.keep_region(src.astype(np.float32) / 255.0, cur, box or (0, 0, 1, 1), feather=2.0)
            if not n or not self._shows(out, box):
                self.status.configure(text="Put back: Remove tint changed nothing there.")
                return
            self._commit_edit(out, "tint_boxes", "Colour put back there, %s. Z undoes, V compares." % how, dict({"kind": "untint", "back": True}, **whole, **scan))
            return
        rgb, own = self.tint_rgb, self.tint_rgb is None
        if own:                                                          # v0.37.67 ('remove the color tint predominantly captured in the box but nothing else')
            rgb = cc.find_tint(cur, box, edit_mask(job.clean.shape, self._paint or {})) if box is not None or getattr(self, "tint_found", None) is None else self.tint_found
            if rgb is None:
                self.status.configure(text="No pale tint stands out there. If you see one, Alt + click it, then mark again.")
                return
        s, strong = self._pct_of("tint") / 100.0, bool(self.var_tint_strong.get())
        self.status.configure(text="Taking the tint out...")
        self.update_idletasks()
        out, share, why = cc.remove_tint(cur, rgb, box, s, strong)
        if share <= 0 or not self._shows(out, box):
            self.status.configure(text=(why or "There is next to none of that colour there.") + ("" if own else " Or empty the Hex box: then the tint in your mark is taken."))
            return
        self.tint_found = tuple(rgb[:3]) if own else None
        n, was = len(job.edits), job.clean
        self._commit_edit(out, "tint_boxes", "%s taken out%s. Took too much somewhere? Choose Put back and mark it. Z undoes, V compares." % (
            self._tint_hex(), " of the whole page" if box is None else " there"), dict({"kind": "untint", "rgb": tuple(int(v) for v in rgb[:3]), "strength": round(s, 2), "strong": strong}, **whole))
        if len(job.edits) > n and not any(e.get("kind") == "untint" and not e.get("back") for e in job.edits[:n]):
            job.pre_tint = was
        if own:
            self._show_tint()

    def toggle_eraser_mode(self):
        self._toggle_tool("eraser")

    def toggle_pencil_texture(self):
        """U: the pencil paints a flat colour / copies the texture from the picked spot (it turns the pencil on)."""
        if not self.pencil_mode:
            self.toggle_pencil_mode()
            if not self.pencil_mode:
                return
        self.var_tex.set(not self.var_tex.get())
        self._tex_changed()

    def _tex_changed(self):
        if self.var_tex.get():
            self.status.configure(text="Pencil, Texture: paint and the page is copied from the picked spot (keeping the same distance), printing dots and all. "
                                       "Pick a clean spot a little away from the damage." if self.pencil_src else
                                       "Pencil, Texture: first Alt + click a clean spot to copy from, then paint.")
        else:
            self.status.configure(text="Pencil, Flat colour: paints the picked colour (best for small specks and spots).")
        self._sync_tools()

    def brush_size(self, step):
        """[ and ]: the brush one step smaller / bigger (Repair, Pencil, Eraser)."""
        if getattr(self, "_size_is_match", False):                  # v0.37.27: Fill area - [ and ] set Colour match
            self.var_match.set(min(max(float(self.var_match.get()) + (2.0 if step > 0 else -2.0), MATCH_RANGE[0]), MATCH_RANGE[1]))
            self._match_moved()
            self.status.configure(text="Colour match %d: higher takes in more of the colours next to the one clicked." % int(round(float(self.var_match.get()))))
            return
        v = float(self.var_brush.get())
        v = min(max(v * (1.25 if step > 0 else 0.8), 1.5), 30.0)
        self.var_brush.set(v)
        self.pane_c.brush_w = v / 1000.0
        if self.pane_c.brush:
            self.status.configure(text="Brush size %.1f (about %d px on this page)." % (v, max(3, int(round(v / 1000.0 * (self.pane_c.img.size[0] if self.pane_c.img else 0))))))

    def _pencil_hex(self):
        return "#%02x%02x%02x" % tuple(self.pencil_rgb[:3]) if self.pencil_rgb else None

    # -- v0.37.63: recent colours, kept with the book
    def _book_key(self):
        job = self._page()
        if job is None:
            return ""
        return str(job.rel.parts[0] if len(job.rel.parts) > 1 else Path(job.path).parent.name)

    def _book_colours(self):
        try:
            got = (cc.load_config().get("recent_colours") or {}).get(self._book_key()) or []
            return [h for h in got if normalize_hex(str(h))][:RECENT_COLOURS]
        except Exception:
            return []

    def _used_colour(self, rgb):
        """A colour was used in Add colour or Remove tint: it goes first in the book's row."""
        hx = "#%02X%02X%02X" % tuple(int(v) for v in rgb[:3])
        row = [hx] + [h for h in self._book_colours() if h != hx]
        try:
            books = dict(cc.load_config().get("recent_colours") or {})
            books.pop(self._book_key(), None)
            books[self._book_key()] = row[:RECENT_COLOURS]             # (the book used last is the last one; the oldest go)
            cc.save_config({"recent_colours": dict(list(books.items())[-RECENT_BOOKS:])})
        except Exception:
            traceback.print_exc()
        self._show_recent()

    def _show_recent(self):
        row = self._book_colours()
        if row == self._recent_drawn:
            return
        self._recent_drawn = row
        for box, cells in self._recent_rows:
            for k, c in enumerate(cells):
                if k < len(row):
                    c.configure(bg=row[k])
                    c.hex_ = row[k]
                    if not c.winfo_manager():
                        c.pack(side="left", padx=(0, 4))
                elif c.winfo_manager():
                    c.pack_forget()
            if row and not box.winfo_manager():
                box.pack(anchor="w", pady=(6, 0))
            elif not row and box.winfo_manager():
                box.pack_forget()

    def _take_recent(self, hx):
        """A click on a recent colour: it is the colour of the tool that is on."""
        rgb = tuple(int(hx[i:i + 2], 16) for i in (1, 3, 5))
        if self.tint_mode:
            self.tint_rgb = rgb
            self.var_tint_back.set(False)
            self._show_tint()
        else:
            self.pencil_rgb, self.pencil_src = rgb, None
            self._show_pencil()
        self.status.configure(text="%s. Mark where." % hx)

    def _show_pencil(self):
        hx = self._pencil_hex()
        try:
            self.swatch.configure(bg=hx or VIEW_BG)
            self.lbl_pencil.configure(text=(hx or "none yet").upper() if hx else "none yet")
            if hx and self.focus_get() is not self.ent_hex:              # (v0.37.22: the hex box shows the colour picked)
                self.var_hex.set(hx.upper())
                self.ent_hex.configure(highlightbackground=CARD_EDGE, highlightcolor=CARD_EDGE)
        except Exception:
            pass
        self._sync_tools()

    def _hex_typed(self, final):
        """v0.37.22: the hex box - a valid #RRGGBB / RRGGBB colour becomes the pencil's colour at once (the swatch and the brush follow); while typing
        an unfinished code is left alone; Enter / leaving the box with a wrong one marks the box red and says why. No click on the page is made."""
        txt = self.var_hex.get()
        hx = normalize_hex(txt)
        if hx is None:
            if final and txt.strip():
                self.ent_hex.configure(highlightbackground=STATE_COLOURS["flag"], highlightcolor=STATE_COLOURS["flag"])
                self.status.configure(text="%r is not a colour code: use 6 hex digits, like #C8A2C8 or C8A2C8." % txt.strip())
            return
        self.ent_hex.configure(highlightbackground=CARD_EDGE, highlightcolor=CARD_EDGE)
        rgb = tuple(int(hx[i:i + 2], 16) for i in (1, 3, 5))
        if self.pencil_rgb is not None and tuple(self.pencil_rgb[:3]) == rgb and not final:
            return
        self.pencil_rgb, self.pencil_src = rgb, None
        if final:
            self.var_hex.set(hx)
            if not self.pencil_mode:
                self._toggle_tool("pencil")
        self._show_pencil()
        if final:
            self.status.configure(text="Pencil colour %s. Paint with it (Flat colour)." % hx)

    def start_pick(self):
        """Pick colour: the next click on the cleaned page takes the colour there (the pencil is switched on)."""
        if self.tint_mode:                                             # v0.37.60: Remove tint has a colour box of its own
            self.pane_c.pick_next = True
            self.status.configure(text="Click the colour to take out (Alt + click does the same at any time).")
            return
        if not self.pencil_mode:
            self.toggle_pencil_mode()
            if not self.pencil_mode:
                return
        self.pane_c.pick_next = True
        self.status.configure(text="Click a spot on the cleaned page to take its colour (Alt + click does the same at any time).")

    def pick_colour(self, x, y):
        """Alt + click (or Pick colour): the pencil takes the colour at that spot, and remembers the spot for Texture."""
        job = self._cur()
        if job is None or job.clean is None:
            self.status.configure(text="Pick colour: wait until the page is ready for hand fixes (or switch on the Pencil first).")
            return
        if self.fix_mode and not self.pane_c.pick_next:                # v0.37.57: with Stain on, Alt + click is its clean colour (it switched to the Pencil);
            self._set_ref(x, y)                                        # with the brush or Fill area a plain click marks another spot, so there was no way to choose it
            return
        if self.tint_mode:                                             # v0.37.60
            self.tint_rgb = tuple(int(v) for v in cc.pick_colour(job.clean, (x, y))[:3])
            self.var_tint_back.set(False)
            self._show_tint()
            self.status.configure(text="Remove tint takes out %s. Mark where, or press Apply to whole page." % self._tint_hex())
            return
        self.pencil_rgb = cc.pick_colour(job.clean, (x, y))
        self.pencil_src = (min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0))
        if not self.pencil_mode:
            self._toggle_tool("pencil")
        self._show_pencil()
        self.status.configure(text="Picked %s. Paint with it%s." % (self._pencil_hex().upper(),
                                   " (Texture copies from this spot)" if self.var_tex.get() else "; U switches to Texture, which copies the printing dots too"))

    def pencil_paper(self):
        """Paper: the pencil gets the page's paper colour (flat)."""
        job = self._cur()
        if job is None or job.clean is None:
            return
        H, W = job.clean.shape[:2]
        small = job.clean[::8, ::8].astype(np.float32) / 255.0
        self.pencil_rgb = cc.paper_near(small, np.zeros(small.shape[:2], np.uint8), 1)
        self.pencil_src = None
        self.var_tex.set(False)
        if not self.pencil_mode:
            self._toggle_tool("pencil")
        self._show_pencil()
        self.status.configure(text="Pencil loaded with the paper colour %s (flat)." % self._pencil_hex().upper())

    @safe_tool("Pencil")
    def pencil_stroke(self, pts):
        job = self._cur()
        if job is None or job.clean is None or not self.pencil_mode:
            return
        tex, guard, w = bool(self.var_tex.get()), bool(self.var_guard.get()), self.pane_c.brush_w
        if tex and self.pencil_src is None:
            self.status.configure(text="Texture copies from a spot you pick: Alt + click a clean spot first, then paint.")
            return
        if not tex and self.pencil_rgb is None:
            self.status.configure(text="Pick a colour first: Alt + click a spot on the cleaned page (or press Pick colour, or Paper).")
            return
        src = (self.pencil_src[0] - pts[0][0], self.pencil_src[1] - pts[0][1]) if tex else None
        rgb = None if tex else tuple(int(v) for v in self.pencil_rgb[:3])
        amount = self._pct_of("pencil") / 100.0
        out, n = cc.pencil_strokes(job.clean.astype(np.float32) / 255.0, [pts], w, rgb=rgb, src=src, guard=guard, amount=amount)
        if not n:
            self.status.configure(text="Nothing painted: the stroke was empty or covers too much of the page (nearly all of it).")
            return
        edit = {"kind": "pencil", "pts": [tuple(p) for p in pts], "width": w, "guard": guard}
        if amount < 1.0:
            edit["amount"] = round(amount, 2)
        edit.update({"src": tuple(src)} if tex else {"rgb": rgb})
        self._commit_edit(out, "pencil_strokes", "Painted%s. Z undoes, V compares; the stroke is in the list with a red x to remove it."
                          % (" (texture)" if tex else " with " + self._pencil_hex().upper()), edit)

    @safe_tool("Eraser")
    def eraser_stroke(self, pts):
        job = self._cur()
        if job is None or job.clean is None or not self.eraser_mode:
            return
        guard, w = bool(self.var_guard.get()), self.pane_c.brush_w
        out, n, paper = cc.erase_strokes(job.clean.astype(np.float32) / 255.0, [pts], w, guard=guard)
        if not n or not self._shows(out, None):
            self._insist("eraser", None, pts=[tuple(p) for p in pts], width=w, guard=guard, **({"paper": tuple(int(v) for v in paper[:3])} if paper is not None else {}))
            return
        self._commit_edit(out, "eraser_strokes", "Erased to the paper colour #%02X%02X%02X%s. Z undoes, V compares."
                          % (tuple(paper[:3]) + ("" if guard else " (black lines and colour were not kept)",)),
                          {"kind": "eraser", "pts": [tuple(p) for p in pts], "width": w, "guard": guard, "paper": tuple(int(v) for v in paper[:3])})

    def _sync_tools(self):
        self.var_fix.set(self.fix_mode)
        self.var_keep.set(self.keep_mode)
        self.var_text.set(self.text_mode)
        self.var_colour.set(self.colour_mode)
        self.var_recover.set(self.recover_mode)
        self.var_keepcol.set(self.keepcol_mode)
        self.var_specks.set(self.specks_mode)
        self.var_repair.set(self.repair_mode)
        self.var_redraw.set(self.redraw_mode)
        self.var_tape.set(self.tape_mode)
        self.var_pen.set(self.pen_mode)
        self.var_dots.set(self.dots_mode)
        self.var_black.set(self.black_mode)
        self.var_pencil.set(self.pencil_mode)
        self.var_eraser.set(self.eraser_mode)
        self.var_tone.set(self.tone_mode)
        self.var_bold.set(self.bold_mode)
        self.var_tint.set(self.tint_mode)
        anyon = self.fix_mode or self._other_tool()
        cur = self._cur_tool()
        mode = self._eff_mode(cur)
        self._slider_place(anyon)
        self._page_card_shown(anyon)
        for name, (hint, label) in self.TOOL_HINTS.items():
            if getattr(self, name + "_mode"):
                self.pane_c.set_banner("%s: %s" % (label, TOOL_BANNER[name]))
                break
        else:
            self.pane_c.set_banner("")
        ptool = self._paint_tool()
        painting = ptool is not None and mode == "brush"
        if painting:
            self.pane_c.set_banner("%s: %s" % (self.TOOL_HINTS[ptool][1], PAINT_BANNER))
        brush = ((self.repair_mode or self.pencil_mode or self.eraser_mode) and mode == "brush") or painting
        lasso = False                                                # (v0.37.27: Free-form is gone; Fill area is a click)
        fill = mode == "fill"
        if mode == "move" and cur:
            self.pane_c.set_banner(MOVE_BANNER)
        elif fill and cur:
            self.pane_c.set_banner("%s: %s" % (TOOL_LABEL.get(cur, cur), FILL_BANNER))
        elif mode == "box" and cur in ("pencil", "tone"):
            self.pane_c.set_banner("%s: %s" % (TOOL_LABEL.get(cur, cur), "drag a box round the area" + (" to fill it" if cur == "pencil" else "")))
        if cur is not None:                                          # v0.36.83: the row under the tools: the group's tools and the tool's own controls
            if not self.tools_open:
                self.toggle_tools_section(True)                       # v0.36.85: a tool came on: its controls are shown
            if not self.brush_row.winfo_manager():
                self.brush_row.pack(fill="x")                             # (v0.37.1: at the foot of the FIX TOOLS card)
            for w_ in (self.pencil_box, self.tone_box, self.tint_box, self.chk_guard, self.lbl_tool_hint):
                w_.pack_forget()
            # (v0.37.36: under the card's lines, top to bottom: the pencil's / Contrast's controls, Leave black lines alone, what the tool does;
            #  the group's tools are in the card, right under the groups)
            if self.tone_mode:
                self.tone_box.pack(side="top", anchor="w", pady=(0, 6))
            if self.pencil_mode:
                self.pencil_box.pack(side="top", anchor="w", pady=(0, 6))
            if self.tint_mode:
                self.tint_box.pack(side="top", anchor="w", pady=(0, 6))
            if self.pencil_mode or self.eraser_mode or (painting and PAINTABLE[ptool] not in PAINT_UNGUARDED):
                self.chk_guard.pack(side="top", anchor="w", pady=(0, 6))
            self.lbl_tool_hint.pack(side="top", anchor="w", pady=(2, 0))
        else:
            self.brush_row.pack_forget()
        self._sync_toolbar(cur, mode)
        pc = self.pane_c
        pc.brush_ring = "#ffd60a" if (self.pencil_mode or self.eraser_mode) else (PAINT_RING if painting else "#ff3b30")
        if cur in STRENGTH_UI:                                             # v0.37.22: the brush outline's colour follows this tool's strength
            lo_, hi_, _w_ = STRENGTH_UI[cur]
            pc.brush_level = (self._pct_of(cur) - lo_) / float(max(1, hi_ - lo_))
        else:
            pc.brush_level = None
        pc.brush_fill = (self._pencil_hex() or "#ffd60a") if self.pencil_mode else ("#f4f1e8" if self.eraser_mode else (PAINT_RING if painting else "#ff3b30"))
        if anyon and self.why_mode:                                   # v0.37.31: a tool came on - 'Why?' goes off
            self.why_mode = False
        self.var_why.set(self.why_mode)
        if self.why_mode:
            self.pane_c.set_banner(WHY_BANNER)
            fill = True
        self.pane_c.set_fix_mode((anyon and mode != "move") or self.why_mode, brush=brush and not self.why_mode, lasso=lasso, fill=fill)   # (brush includes a box tool painted, v0.36.79; lasso:
        #                                                                       v0.36.83; v0.37.29: Move - the picture pans, the tool stays chosen)
        for b, on, t_on, t_off in ((self.btn_fix, self.fix_mode, FIX_ON_TEXT, FIX_OFF_TEXT),
                                   (self.btn_keep, self.keep_mode, KEEP_ON_TEXT, KEEP_OFF_TEXT),
                                   (self.btn_text, self.text_mode, TEXT_ON_TEXT, TEXT_OFF_TEXT),
                                   (self.btn_colour, self.colour_mode, COLOUR_ON_TEXT, COLOUR_OFF_TEXT),
                                   (self.btn_recover, self.recover_mode, RECOVER_ON_TEXT, RECOVER_OFF_TEXT),
                                   (self.btn_keepcol, self.keepcol_mode, KEEPCOL_ON_TEXT, KEEPCOL_OFF_TEXT),
                                   (self.btn_specks, self.specks_mode, SPECKS_ON_TEXT, SPECKS_OFF_TEXT),
                                   (self.btn_repair, self.repair_mode, REPAIR_ON_TEXT, REPAIR_OFF_TEXT),
                                   (self.btn_redraw, self.redraw_mode, REDRAW_ON_TEXT, REDRAW_OFF_TEXT),
                                   (self.btn_tape, self.tape_mode, TAPE_ON_TEXT, TAPE_OFF_TEXT),
                                   (self.btn_pen, self.pen_mode, PEN_ON_TEXT, PEN_OFF_TEXT),
                                   (self.btn_dots, self.dots_mode, DOTS_ON_TEXT, DOTS_OFF_TEXT),
                                   (self.btn_black, self.black_mode, BLACK_ON_TEXT, BLACK_OFF_TEXT),
                                   (self.btn_pencil, self.pencil_mode, PENCIL_ON_TEXT, PENCIL_OFF_TEXT),
                                   (self.btn_eraser, self.eraser_mode, ERASER_ON_TEXT, ERASER_OFF_TEXT),
                                   (self.btn_tint, self.tint_mode, TINT_ON_TEXT, TINT_OFF_TEXT),
                                   (self.btn_bold, self.bold_mode, BOLD_ON_TEXT, BOLD_OFF_TEXT)):
            if not str(b.cget("image")):                   # text fallback only (no icon)
                b.configure(text=t_on if on else t_off)

    @safe_tool("Revert")
    def keep_marked(self, box):
        """Revert inside the box. Where a hand fix was made, go back to the automatic cleaning; where there is none,
        show the ORIGINAL scan again (soft edge)."""
        job = self._cur()
        if job is None or job.ref is None or job.clean is None or job.ref.shape != job.clean.shape:
            self.status.configure(text=self._tool_unavailable(job, "Revert"))
            return
        cur = job.clean.astype(np.float32) / 255.0
        target, what, key = job.ref.astype(np.float32) / 255.0, "the original scan", "keeps"
        base = getattr(job, "base", None)
        if base is not None and base.shape == job.clean.shape:
            H, W = cur.shape[:2]
            x0, y0, x1, y1 = int(box[0] * W), int(box[1] * H), int(box[2] * W), int(box[3] * H)
            reg = (slice(max(y0, 0), max(y1, 1)), slice(max(x0, 0), max(x1, 1)))
            if cur[reg].size and float(np.abs(cur[reg] - base[reg].astype(np.float32) / 255.0).mean()) > 0.003:
                target, what, key = base.astype(np.float32) / 255.0, "the automatic cleaning (hand fix undone)", "reverts"
        out, n = cc.keep_region(target, cur, box)
        edit = {"kind": "keep", "box": tuple(box)}
        if n and self._paint and self._paint.get("poly"):               # v0.36.83: a free-form outline: reverted inside it only
            out, n = cc.limit_to_poly(cur, out, self._paint["poly"])
            edit["poly"] = self._paint["poly"]
        if not n:
            self.status.configure(text="That box was too small. Drag a larger box.")
            return
        out8 = cc.to_u8(out)
        job.history.append((job.clean, dict(job.report)))
        job.edits.append(edit)
        self._persist_edits(job)
        job.clean = out8
        job.report = dict(job.report, **{key: int(job.report.get(key, 0)) + 1})
        job.last_fix, job.peek = None, False
        self.pane_c.title = self._done_title()
        self.pane_c.set_image(Image.fromarray(job.clean))
        self.pane_c.set_marks(None, None)
        self._set_info(self._describe(job.report))
        self._refresh_changes(job, self.idx)
        self._set_fix_buttons()
        self.status.configure(text="Reverted to %s inside that box. Z undoes, V compares." % what)

    def _set_box(self, x0, y0, x1, y1):
        """A box was dragged round a stain: fix it at once, finding the clean colour automatically."""
        job = self._cur()
        if job is None:
            return
        self._new_mark()
        dragged = (x0, y0, x1, y1)
        if not (self.pencil_mode or self.tone_mode):
            x0, y0, x1, y1 = room_for_tool((x0, y0, x1, y1), job.clean.shape)
        if self.pencil_mode:                                         # v0.36.83: Add colour with a box fills it
            self.pencil_area_marked([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
            return
        if self.tone_mode:
            self.tone_marked(poly=[(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
            return
        if self.keep_mode:
            self.keep_marked((x0, y0, x1, y1))
            return
        if self.text_mode:
            self.text_marked((x0, y0, x1, y1))
            return
        if self.colour_mode:
            self.colour_marked((x0, y0, x1, y1))
            return
        if self.recover_mode:
            self.recover_marked((x0, y0, x1, y1))
            return
        if self.bold_mode:
            self.bold_marked((x0, y0, x1, y1))
            return
        if self.keepcol_mode:
            self.keepcol_marked((x0, y0, x1, y1))
            return
        if self.specks_mode:
            self.specks_marked((x0, y0, x1, y1))
            return
        if self.redraw_mode:
            self.redraw_marked((x0, y0, x1, y1))
            return
        if self.tape_mode:
            self.tape_marked((x0, y0, x1, y1))
            return
        if self.tint_mode:
            self.tint_marked((x0, y0, x1, y1))
            return
        if self.protect_mode:
            self.protect_marked(dragged)
            return
        if self.pen_mode:
            self.pen_marked((x0, y0, x1, y1))
            return
        if self.dots_mode:
            self.dots_marked((x0, y0, x1, y1))
            return
        if self.black_mode:
            self.black_marked(box=(x0, y0, x1, y1))
            return
        job.spot_box, job.spot_ref, job.last_fix = (x0, y0, x1, y1), None, None
        self.pane_c.set_marks(job.spot_box, None)
        self.fix_marked()

    def _set_ref(self, x, y):
        """A click on a spot with the correct colour: redo the fix of the last box with that colour."""
        job = self._cur()
        if getattr(self, "protect_mode", False) and self._unprotect_at(x, y):
            return
        if job is not None and self.black_mode:
            self.black_marked(pt=(x, y))
            return
        if job is None or self._other_tool():
            return
        paint = first = None
        if job.spot_box is not None:                                 # v0.37.57: nothing was found under a brush stroke / in a filled area: now with this colour,
            paint = getattr(job, "last_paint", None)                 # still only there
        elif job.last_fix is not None:                               # redo the automatic fix with the chosen colour
            box, paint = job.last_fix, getattr(job, "last_paint", None)
            first = (job.clean, dict(job.report), list(job.edits), list(job.history), box, paint)
            self.undo_fix()
            job.spot_box = box
        if job.spot_box is None:
            self.status.configure(text="First mark the stain, then click a spot with the correct colour if needed.")
            return
        job.spot_ref = (x, y)
        self.pane_c.set_marks(job.spot_box, job.spot_ref)
        self._paint = paint                                          # v0.36.79: the painted fix is redone under its own stroke
        try:
            self.fix_marked()
        finally:
            self._paint = None
        if first is not None and len(job.edits) < len(first[2]):     # v0.37.54: nothing could be done with that colour: the first fix stays (it was gone)
            said = self.status.cget("text")
            job.clean, job.report, job.edits, job.history = first[:4]
            job.spot_box = job.spot_ref = None
            self._persist_edits(job)
            self._show_state(job, "That colour did not fit the stain, so the first fix is kept. Click another spot, or Z takes it off. (%s)" % said)
            job.last_fix, job.last_paint = first[4], first[5]

    def fix_marked(self):
        """Fix the stain in the marked box (clean colour: the one clicked, else found automatically)."""
        job = self._cur()
        if job is None or not job.spot_box:
            return
        auto = job.spot_ref is None
        self.status.configure(text="Fixing the stain...")
        self.update_idletasks()
        try:
            orig = job.ref
            if orig is None:                                    # (a page opened from its saved copy: the original kept for the slider)
                pic = self._aligned()
                orig = np.asarray(pic.convert("RGB")) if pic is not None else None
            orig = orig.astype(np.float32) / 255.0 if orig is not None and orig.shape == job.clean.shape else None
            out, st = cc.fix_spot(job.clean.astype(np.float32) / 255.0, job.spot_box, job.spot_ref, orig=orig)
        except Exception as e:
            traceback.print_exc()
            messagebox.showerror(APP_TITLE, "Could not fix that spot: %s" % e)
            return
        if auto and not (st.get("fixed_area") and self._shows(out, job.spot_box)):                   # v0.37.59: you marked it, so it is done
            box, paint = tuple(job.spot_box), self._paint
            if self._insist("fix", box):
                job.last_fix, job.last_paint = box, paint       # (a click for the colour redoes it, as after any automatic fix)
                job.spot_box = job.spot_ref = None
                self.status.configure(text=self.status.cget("text") + " Wrong colour? %s a spot that has the right one." % ("Hold Alt and click" if paint else "Click"))
                return
            said = self.status.cget("text")
            st = {}
        if not st.get("fixed_area"):
            job.last_paint = self._paint                            # (v0.37.57: a click for the colour works in this area or under this stroke)
            self.status.configure(text=(
                ("%s To give it another colour, %s a spot that has it." % (said, "hold Alt and click" if self._paint else "click")) if auto else
                "Nothing there is close enough to that colour. Pick a spot of the same ink, or mark closer round the stain."))
            self._set_fix_buttons()
            return
        out, edit = self._painted(job.clean, out, {"kind": "fix", "box": tuple(job.spot_box), "ref": (tuple(job.spot_ref) if job.spot_ref else None)})
        if out is None:
            self.status.configure(text=ALL_SAFE_TEXT if self.__dict__.get("_all_safe") else "Nothing changed under the stroke: paint over the stain itself.")
            job.spot_box = job.spot_ref = None
            self.pane_c.set_marks(None, None)
            return
        job.history.append((job.clean, dict(job.report)))
        job.edits.append(edit)
        self._persist_edits(job)
        job.clean = cc.to_u8(out)
        job.report = dict(job.report, fixes=int(job.report.get("fixes", 0)) + 1)
        job.last_fix = job.spot_box if auto else None
        job.last_paint = pt_ = self._paint if auto else None    # v0.36.79: a click for the colour redoes the painted fix with the same stroke
        job.spot_box = job.spot_ref = None
        job.peek = False
        self.pane_c.title = self._done_title()
        self.pane_c.set_image(Image.fromarray(job.clean))
        self.pane_c.set_marks(None, None)
        self._set_info(self._describe(job.report))
        self._refresh_changes(job, self.idx)
        self._set_fix_buttons()
        self._made(job, edit)
        self.status.configure(text="Yellowed paper made white. Want another colour? %s a spot that has it. Z undoes, V compares." % (
            "Hold Alt and click" if pt_ else "Click") if st.get("white") else (
            "Stain fixed with a clean colour found next to it. Wrong colour? %s a spot that has the correct one. "
            "Z undoes, V compares." % ("Hold Alt and click" if pt_ else "Click") if auto else "Stain fixed with the colour you clicked. Z undoes, V compares."))

    def _show_state(self, job, text):
        """Show the page's current picture and notes after a reset / undo."""
        job.last_fix, job.peek = None, False
        self.pane_c.title = self._done_title()
        self.pane_c.set_image(Image.fromarray(job.clean))
        self.pane_c.set_marks(None, None)
        self._set_info(self._describe(job.report))
        self._refresh_changes(job, self.idx)
        self._set_fix_buttons()
        self.status.configure(text=text)

    def full_reset(self):
        """Put the page back to how it was first cleaned: every hand fix, step tick-box choice and page strength is taken off and any tool
        in use is switched off. Nothing is lost for good: Undo (Z) brings it all back (a settings change needs the page cleaned once more).
        Hand edits and save tracking stay consistent: the edits file is updated, and the change is kept when the page is left."""
        if self._convert_blocks():
            return
        job = self._cur()
        if job is None or job.base is None:
            return
        if not job.done.is_set():
            self.status.configure(text="Reset page: wait until the page has finished cleaning, then try again.")
            return
        baked = bool(job.baked)                                     # (v0.37.53: fixes that are part of the picture: only cleaning takes them off)
        settings = bool(job.overrides) or job.preset is not None or baked
        if not (job.edits or job.history or settings or self._rerun_id is not None):
            self.status.configure(text="Nothing to reset: this page is already as first cleaned.")
            return
        if self._rerun_id is not None:                              # a tick-box change still waiting to be cleaned: it goes too
            self.after_cancel(self._rerun_id)
            self._rerun_id = None
            self._pending_n = 0
            self.assistant.set_pending(0)
            settings = True
        for t in self.TOOL_HINTS:                                   # a half-made box or a tool still on is dropped
            setattr(self, t + "_mode", False)
        job.spot_box = job.spot_ref = None
        self._sync_tools()
        job.reset_snap = {"edits": json.loads(json.dumps(job.baked + job.edits, default=list)), "overrides": dict(job.overrides), "preset": job.preset,
                          "clean": job.clean, "report": dict(job.report), "history": list(job.history), "step_undo": list(job.step_undo),
                          "generation": None if baked else job.generation,
                          "aligned": tuple(getattr(job, n) for n in ALIGNED), "pre_geom": job.pre_geom,
                          "steps": job.steps.to_dict() if job.steps is not None else None}
        job.edits, job.baked, job.history, job.step_undo = [], [], [], []
        job.overrides, job.preset, job.steps = {}, None, None
        job.replay_msg = ""
        self._persist_edits(job)
        if settings:
            self.status.configure(text="Reset page: cleaning this page again with its default settings...")
            self.reprocess_current()
            return
        if job.pre_geom is not None:                                # a hand trim / rotate is taken off with everything else
            restore_geometry(job, (job.pre_geom, None))
            try:
                self.fit()
            except Exception:
                pass
        job.clean, job.report = job.base, dict(job.base_report or job.report)
        self._show_state(job, "Reset page: the page is back as first cleaned. Undo (Z) brings your fixes back.")

    def _undo_full_reset(self, job):
        snap, job.reset_snap = job.reset_snap, None
        same = (job.overrides == snap["overrides"] and job.preset == snap["preset"] and job.generation == snap["generation"]
                and job.done.is_set())
        job.edits = json.loads(json.dumps(snap["edits"]))
        for e in job.edits:                                         # JSON turns tuples into lists: put the boxes back as tuples
            for k in ("box", "ref"):
                if isinstance(e.get(k), list):
                    e[k] = tuple(e[k])
            if isinstance(e.get("pts"), list):
                e["pts"] = [tuple(p) for p in e["pts"]]
        job.overrides, job.preset = dict(snap["overrides"]), snap["preset"]
        job.steps = (rs.RestorationSession.from_dict(snap["steps"], lambda j=job: j.edits, asdict(cc.Options())) if snap.get("steps") else None)
        job.step_undo = list(snap.get("step_undo", []))
        if snap.get("raw"):                                         # v0.37.59: it was a converted page with fixes: that again
            job.raw = True
            job.want_sig = job_sig(job)
            self._persist_edits(job)
            self.status.configure(text="Re-clean undone: the converted page with your fixes is back.")
            self.reprocess_current()
            return
        self._persist_edits(job)
        if snap["generation"] is None and job.base is not None and job.done.is_set() and job.overrides == snap["overrides"] and job.preset == snap["preset"]:
            Cleaner._replay(job)                                    # v0.37.53: after Re-clean: the page is there without its fixes, so only they are put back
            self._show_state(job, "Re-clean undone: %d hand fix(es) are back on the page." % len(job.edits))
            return
        if same:
            job.clean, job.report, job.history = snap["clean"], snap["report"], list(snap["history"])
            if snap.get("aligned") is not None:
                restore_geometry(job, (snap["aligned"], snap.get("pre_geom")))
                try:
                    self.fit()
                except Exception:
                    pass
            self._show_state(job, "Full reset undone.")
            return
        self.status.configure(text="Undoing the full reset: cleaning this page again with its earlier settings and fixes...")
        self.reprocess_current()

    @safe_tool("Set true black")
    def black_marked(self, pt=None, box=None):
        """Click-to-set true black: the clicked spot (or dragged box) becomes the page's black; see cc.set_black_point for the guardrails."""
        job = self._cur()
        if job is None or job.clean is None:
            self.status.configure(text=self._tool_unavailable(job, "Set true black"))
            return
        self._new_mark()
        out, info = cc.set_black_point(job.clean.astype(np.float32) / 255.0, pt=pt, box=box)
        if not info.get("applied") or not self._shows(out, box):
            self._insist("setblack", box, **({"pt": (round(float(pt[0]), 5), round(float(pt[1]), 5))} if pt is not None else {}))
            return
        edit = {"kind": "setblack"}
        if box is not None:
            edit["box"] = tuple(box)
        else:
            edit["pt"] = (round(float(pt[0]), 5), round(float(pt[1]), 5))
        b = info["black"]
        if info.get("mode") == "tinted":
            msg = ("Dark tinted ink turned black (the spot was %d/%d/%d; %.1f%% of the page changed: the connected area of that colour only). "
                   "Z undoes, V compares." % (tuple(round(255 * v) for v in b) + (100 * info.get("share", 0.0),)))
        else:
            msg = ("True black set (the spot was %d/%d/%d, now 0/0/0; paper and light colours unchanged). "
                   "Z undoes, V compares." % tuple(round(255 * v) for v in b))
        self._commit_edit(out, "black_clicks", msg, edit)

    def rotate_mode(self):
        """How a hand rotation treats the corners: the same setting as the automatic straightening."""
        job = self._cur()
        m = getattr(job.opts if job is not None and job.opts is not None else self.opts, "rotate_edges", "pad")
        return m if m in ("pad", "same", "crop") else "pad"

    def apply_to_similar(self, edits=None, tint_only=False):
        """v0.37.31 ('fix once, apply to the whole book'; first for Trim / rotate): offer the trim / rotate of the page on screen to the other pages of the same
        book that look like they need it (SimilarPagesDialog). `edits`: the ones just made (default: this page's trim / rotate edits)."""
        job = self._page()                                       # (the page on screen, also when only its saved copy is shown)
        if job is None or self.auto_accept:
            self.status.configure(text="Apply to similar pages: pause the run first." if self.auto_accept else "")
            return None
        own_only = edits is not None                             # (from Trim / rotate: only the trim / rotate just made)
        if edits is None:
            edits = [e for e in job.edits if e.get("kind") in GEOM_KINDS and e.get("enabled", True) is not False]
        edits = [{k: v for k, v in e.items() if k not in ("id", "skipped", "enabled")} for e in edits if e.get("kind") in GEOM_KINDS]
        ov, tone = ({}, []) if own_only else copyable_choices(job)  # v0.37.38: and the page's own choices
        if tint_only:                                               # v0.37.63: from Remove tint's own button
            edits, ov, tone = [], {}, [e for e in tone if e.get("kind") == "untint"]
        if not edits and not ov and not tone:
            self.status.configure(text="Apply to similar pages: this page has nothing of its own to copy - no trim / rotate (M), page type, colour "
                                       "enrichment, colour match, whole-page contrast / light or whole-page Remove tint.")
            return None
        src = load_small(job.path)
        if src is None:
            self.status.configure(text="Apply to similar pages: this page's scan could not be read.")
            return None
        book = job.rel.parts[0] if len(job.rel.parts) > 1 else None
        raw = bool(getattr(job, "raw", False))                       # v0.37.63: from a converted page to the other converted pages (only what is a fix)
        if raw:
            ov, edits = {}, []
        cands = [j for j in self.jobs if j is not job and ((j.conv and not (j.edits or j.baked)) or j.raw if raw else not j.conv and not j.raw) and j.state != "skipped"
                 and (j.rel.parts[0] if len(j.rel.parts) > 1 else None) == book]
        if not cands:
            self.status.configure(text="Apply to similar pages: there are no other pages in this book.")
            return None
        self.status.configure(text="Comparing %d page(s) with this one..." % len(cands))
        self.update_idletasks()
        rows = []
        for j in cands:
            img = load_small(j.path)
            own = [e for e in j.edits if e.get("kind") in GEOM_KINDS]
            pick, mir, why = True, False, ""
            if img is None:
                pick, mir, why = False, False, "could not be read"
            elif edits:
                pick, mir, why = similar_verdict(src, img, edits)
                if own:
                    pick, why = False, "has its own trim / rotate already"
            tints = [e for e in tone if e.get("kind") == "untint"]
            if tints and img is not None and (raw or len(tints) == len(tone) and not ov):     # v0.37.63: is that tint on the page (as it is now)?
                now, at_ = img, (self._dst(j) if not raw and j.state == "saved" else None)
                try:
                    now = np.asarray(ImageOps.contain(Image.fromarray(cc.read_working(at_)), (700, 700))) if at_ is not None and at_.exists() else img
                except Exception:
                    now = img
                share = tint_there(now, tints)
                has = any(e.get("kind") == "untint" and e.get("whole") for e in j.edits)
                p2 = share >= TINT_THERE and not has
                w2 = "has its own Remove tint already" if has else ("the tint is on %d%% of it" % round(100 * share) if share >= 0.01 else "that tint is not on it")
                pick, why = (pick and p2), ("%s; %s" % (why, w2) if why else w2)
            elif (ov or tone) and img is not None:
                p2, w2 = choice_verdict(job, j, ov, tone)
                pick, why = (pick and p2), ("%s; %s" % (why, w2) if why else w2)
            rows.append({"job": j, "name": j.rel.name, "pick": pick, "mirrored": mir, "why": why,
                         "thumb": Image.fromarray(img) if img is not None else None})
        n = sum(1 for r in rows if r["pick"])
        self.status.configure(text="%d of %d page(s) look like they need the same." % (n, len(rows)))
        what = "; ".join([geometry_text(e) for e in edits] + ([choices_text(ov, tone)] if (ov or tone) else []))
        return SimilarPagesDialog(self, rows, edits, lambda rs, es: self._apply_similar(rs, es, ov, tone), what=what)

    def _apply_similar(self, rows, edits, ov=None, tone=None):
        """Add the edits to each picked page: a processed page is processed again with them, the others get them when they are processed.
        v0.37.38: also this page's own choices (`ov`: page type, enrichment, colour match) and its whole-page Contrast / light edits (`tone`)."""
        self._stash(self._page())
        ov, tone = dict(ov or {}), list(tone or [])
        again = 0
        for r in rows:
            j = r["job"]
            for k_, v_ in ov.items():
                self._set_override(j, k_, v_)
            if ov:
                j.opts = self._job_opts(j)
                j.want_sig = job_sig(j)
            new = [mirror_edit(e) if r.get("mirrored") else json.loads(json.dumps(e)) for e in edits] + [json.loads(json.dumps(e)) for e in tone]
            for e in new:
                e.pop("id", None)
                e["copied"] = True                              # (from another page: 'Apply to similar pages')
            if getattr(j, "conv", False):                         # v0.37.63: a converted page: the original with this fix on it (as when a fix tool is used on it)
                j.raw, j.conv, j.conv_asked = True, False, False
                j.state, j.error = "saved", None
                j.preset, j.overrides, j.steps, j.opts, j.step_undo, j.reset_snap = None, {}, None, None, [], None
                j.want_sig, j.kept, j.clean, j.base = job_sig(j), None, None, None
            j.edits.extend(new)
            self._ensure_ids(j)
            self._persist_edits(j)
            if j.state == "saved":
                j.generation = -1
                j.resave, j.resave_asked = True, False
                again += 1
        if again:
            self._start_resave()
        self._sync_counts()
        what = "; ".join([geometry_text(e) for e in edits] + ([choices_text(ov, tone)] if (ov or tone) else [])) or "nothing"
        self.status.configure(text="%s: given to %d page(s)%s. Each can undo it on its own in its Changes list." % (
            what[:1].upper() + what[1:], len(rows), ("; %d processed page(s) are being processed again" % again) if again else ""))
        return len(rows)

    def open_trim_rotate(self):
        if self._fix_converted(self.open_trim_rotate):
            return
        if self._when_tools_ready(self.open_trim_rotate):
            return
        job = self._cur()
        if job is None or job.clean is None or not job.done.is_set():
            self.status.configure(text="Trim / rotate: wait until the page has finished cleaning.")
            return
        for t in self.TOOL_HINTS:                                   # a tool left on would take the clicks meant for the window
            setattr(self, t + "_mode", False)
        self._sync_tools()
        self._select_tool_row("trim")
        TrimRotateDialog(self, job, self.apply_geometry)

    @safe_tool("Trim / rotate")
    def apply_geometry(self, edits):
        """Put the dialog's trim / rotate edits on the page (each one undoable with Z). Returns True when something was done."""
        job = self._cur()
        if job is None or job.clean is None:
            return False
        done, texts = 0, []
        for e in edits:
            before = (job.clean, dict(job.report))
            g = geometry_job(job, e)
            if g is None:
                self.status.configure(text="Trim / rotate: that cannot be done (strips cut can take at most 40% across, a border added at most 30% of a side, and the page "
                                               "must stay at least 64 px).")
                break
            new8, delta, snap = g
            job.history.append(before + (snap,))
            job.edits.append(e)
            if e.get("kind") == "trim":
                try:
                    size_ = (before[0].shape[1], before[0].shape[0])
                    self._sess(job).set_crop_rect(rs.rect_from_frac(e["frac"], size_), size_)
                except Exception:
                    pass
            job.clean = new8
            job.report = dict(job.report, geometry=int(job.report.get("geometry", 0)) + 1,
                              geometry_text=(job.report.get("geometry_text", "") + "; " if job.report.get("geometry_text") else "") + delta["geometry_text"])
            texts.append(delta["geometry_text"])
            done += 1
        if not done:
            return False
        self._persist_edits(job)
        job.last_fix, job.peek = None, False
        self.pane_c.title = self._done_title()
        self.pane_c.set_image(Image.fromarray(job.clean))
        self.pane_c.set_marks(None, None)
        self._set_info(self._describe(job.report))
        self._refresh_changes(job, self.idx)
        self._set_fix_buttons()
        try:
            self.fit()
        except Exception:
            pass
        self.status.configure(text="Page %s. Z undoes." % "; ".join(texts))
        return True

    # ---- v0.37.47: typing put over the scan
    def _typing_job(self, what, fn):
        """The page on screen, ready for `what` (its scan and cleaned page in memory), or None (the reason is in the status line, or `fn` runs when it is)."""
        if self.auto_accept or self._convert_blocks() or self._raw_blocks():
            return None
        if self._when_tools_ready(fn):
            return None
        job = self._cur()
        if job is None or job.orig is None or not job.done.is_set():
            self.status.configure(text="%s: wait until the page has finished cleaning, then try again." % what)
            return None
        return job

    def open_typing(self):
        job = self._typing_job("Remove typing", self.open_typing)
        if job is None:
            return
        for t in self.TOOL_HINTS:                                   # a tool left on would take the clicks meant for the window
            setattr(self, t + "_mode", False)
        self._sync_tools()
        TypingDialog(self, job, self.apply_typing)

    def remove_ia(self):
        """Page > Remove Internet Archive text and logo: looked for first (a second or two); nothing is changed unless it is clearly there."""
        job = self._typing_job("Remove Internet Archive text", self.remove_ia)
        if job is None:
            return
        old = cc.parse_untype(job.overrides.get("untype", ""))
        if "ia" in old:
            self.status.configure(text="The Internet Archive's text is already taken off this page. Undo (Z) or Reset page brings it back.")
            return
        self.status.configure(text="Looking for the Internet Archive's text and logo...")
        self.update_idletasks()
        try:
            _m, i, fit = cc.find_ia(job.orig)
        except Exception:
            log_error("Remove Internet Archive text: " + traceback.format_exc())
            i, fit = {"letters": 0}, None
        if not i["letters"] and fit is None:
            self.status.configure(text="No Internet Archive text or logo was found on this page, so nothing was changed. For other typing: Repair > Typing.")
            return
        words = "%s%s" % ("%d letters" % i["letters"] if i["letters"] else "no letters", " and the logo" if fit is not None else
                          " (the logo was not clearly found, so that part is left alone)")
        self.apply_typing(job, cc.format_untype(["ia"] + old), "Internet Archive: " + words)

    def apply_typing(self, job, spec, words=None):
        """Take the typing `spec` names off this page (kept as a choice of this page) and clean it again from the scan. Z undoes. True when done."""
        if job is not self._cur() or not job.done.is_set() or self.auto_accept:
            self.status.configure(text="Remove typing: another page is on screen or being cleaned now. Go back to the page and try again.")
            return False
        if spec == job.overrides.get("untype", ""):
            return True
        before = self._step_snapshot(job)
        self._set_override(job, "untype", spec or None)
        if before is not None:
            job.step_undo.append({"snap": before, "hist": len(job.history), "go": True})
            del job.step_undo[:-40]
        self.reprocess_current()
        self.status.configure(text=((words + " taken off. ") if words else "Typing taken off. " if spec else "The typing is put back. ") +
                              "The page is cleaned again from the scan (some seconds). Z undoes.")
        return True

    def undo_fix(self):
        if self._convert_blocks():
            return
        job = self._cur()
        if job is None:
            return
        job.step_undo = [u for u in job.step_undo if u["hist"] <= len(job.history)]
        if job.step_undo and job.step_undo[-1]["hist"] == len(job.history) and job.done.is_set():
            u = job.step_undo.pop()                                  # v0.36.65: the last thing done was a change to the step list: take that back first
            if u.get("fix"):                                         # v0.37.61: ... or to the strength of one of the fixes
                i = next((k for k, e in enumerate(job.edits) if e.get("id") == u["fix"].get("id")), None)
                if i is not None:
                    self._change_edit(job, i, u["fix"], "The strength of that fix is back at %d%%." % edit_pct(u["fix"]))
                self._set_fix_buttons()
                return
            b_e, b_o = self._edits_key(job), dict(job.overrides)
            self._step_restore(job, u["snap"])
            self._after_steps(job, b_e, b_o, "Last change to the steps undone.")
            if u.get("go") and job.overrides != b_o:                 # v0.37.47: Remove typing cleaned the page at once, so taking it back does too
                self.reprocess_current()
                self.status.configure(text="The typing is back: the page is cleaned again from the scan as it was.")
            self._set_fix_buttons()
            return
        if not job.history:
            if job.reset_snap and job.done.is_set():
                self._undo_full_reset(job)
            return
        entry = job.history.pop()
        self._redo_ok(job)                                          # (what an earlier Undo took off stays only while nothing else was done)
        undone = {"before": entry[0], "after": job.clean, "report": job.report}
        job.clean, job.report = entry[0], entry[1]
        if len(entry) > 2:                                          # the undone edit was a trim / rotate: the aligned pictures go back too
            restore_geometry(job, entry[2])
            try:
                self.fit()
            except Exception:
                pass
        for k in range(len(job.edits) - 1, -1, -1):                 # the last edit that is applied (switched-off boxes have no history entry)
            if edit_applied(job.edits[k]):
                undone["edit"] = job.edits.pop(k)
                if k == len(job.edits):                             # v0.37.61: Redo puts it back at the end
                    job.redo.append(undone)
                    del job.redo[:-20]
                break
        self._persist_edits(job)
        job.last_fix, job.peek = None, False
        self.pane_c.title = self._done_title()
        self.pane_c.set_image(Image.fromarray(job.clean))
        self._set_info(self._describe(job.report))
        self._refresh_changes(job, self.idx)
        self._set_fix_buttons()
        self.status.configure(text="Last fix undone. Redo (Ctrl + Y) puts it back.")

    def _fit_info(self, info=None):
        """The summary under the images: one line (v0.36.85; the Changes list and the report have the full detail)."""
        try:
            w = (info.winfo_width() if info is not None else self.winfo_width()) - 420 - (self.btn_tools.winfo_reqwidth() + 10 if hasattr(self, "btn_tools") else 0)
            self._info_wrap = max(240, w)
            self.lbl_info.configure(wraplength=self._info_wrap)
            self._set_info(self._info_full)
        except Exception:
            pass

    def _changes_said(self, text):
        """v0.37.53 ('summarized by type of change enacted'): the list was drawn: its summary goes to the top of the step list."""
        self._sum_text = text
        self._set_info(getattr(self, "_info_full", ""))

    def _set_info(self, text=""):
        self._info_full = text or ""
        try:                                                     # v0.37.2: THIS PAGE shows it whole, one item a line
            check_ = [b_.strip() for b_ in self._info_full.split("||") if b_.strip().startswith("CHECK:")]
            said_ = getattr(self, "_sum_text", "")
            items_ = [b_.strip() for b_ in self._info_full.replace(";", "|").split("|") if b_.strip()]
            n_ = getattr(self, "_pc_lines", PC_INFO_LINES)
            more_ = len(items_) - n_
            if more_ > 1:                                        # (a long report: the rest is in the step list and Test sample)
                items_ = items_[:n_] + ["... and %d more (see the list below)" % more_]
            if said_:                                            # v0.37.53: the page's changes by type (the cleaner's own notes are at the foot of the list)
                self.lbl_pc_info.configure(text="\n".join(check_ + [said_]))
            else:
                self.lbl_pc_info.configure(text="\n".join("\u2022 " + b_ for b_ in items_) or "-")
        except Exception:
            pass
        wrap = getattr(self, "_info_wrap", 600)
        limit = max(40, int(wrap / 7.4) - 6)                     # one line of text (v0.36.85: two before; the pictures get the room)
        shown = self._info_full if len(self._info_full) <= limit else self._info_full[:limit].rstrip() + " ..."
        self.lbl_info.configure(text=shown)

    def _on_drop(self, event):
        try:
            paths = [Path(p) for p in self.tk.splitlist(event.data)]
        except Exception:
            return
        if paths:
            self._begin(paths)

    def _persist_edits(self, job):
        """Keep a page's hand edits in a small file, so closing the app (or a crash) does not lose them."""
        try:
            key = str(job.path.resolve())
            edits = getattr(job, "baked", []) + job.edits
            if edits and (job.conv or job.state != "saved" or self._due(job)):    # kept until they are in a file in the output folder
                self._edits_db[key] = [json.loads(json.dumps(e)) for e in ([{"kind": RAW_MARK}] if getattr(job, "raw", False) else []) + (
                    [{"kind": PROTECT_MARK, "areas": job.protect}] if getattr(job, "protect", None) else []) + edits]
            else:
                self._edits_db.pop(key, None)
            save_edits(self._edits_db)
        except Exception:
            pass

    def _strip_hover(self, k):
        if k is None or not (0 <= k < len(self.jobs)):
            self.status.configure(text="")
            return
        j = self.jobs[k]
        why = ("  NEEDS ATTENTION: %s" % j.review) if needs_check(j) else ""
        self.status.configure(text="Page %d: %s  [%s]%s" % (k + 1, j.rel.name, self.save_status(j), why))

    def _goto_page(self, k):
        if 0 <= k < len(self.jobs) and (k != self.idx or getattr(self, "_finished", False)) and not self.auto_accept:   # (v0.37.48: after the last page nothing is on the
            self._goto(k)                                 # picture: the page that was there last - the only one of a one-page folder - opens again too)
        elif self.auto_accept and k != self.idx and 0 <= k < len(self.jobs):   # v0.37.53: the click did nothing, and nothing said why
            self.status.configure(text="Pages are being cleaned: press Pause, then click page %d to work on it. Resume carries on." % (k + 1))
        elif k == self.idx:                               # a plain click on the page on screen: only that page is picked
            self._anchor = k
            self.clear_selection()

    def refresh_strip(self):
        """Redraw the thumbnail strip (page states change often); thumbnails arrive from a background thread."""
        if self._strip_after is not None:
            return
        def go():
            self._strip_after = None
            self._sync_counts()
            for j in self.jobs:
                if j.thumb is None and self.thumbs.done.get(j.path) is not None:
                    j.thumb = self.thumbs.done[j.path]
            self.strip.sel = set(self.sel)
            self.strip.redraw(self.jobs, -1 if self._finished else self.idx, self.thumbs.done)
            self._draw_line()
            if any(j.path not in self.thumbs.done for j in self.jobs):          # more thumbnails still coming
                self._strip_after = self.after(700, lambda: (setattr(self, "_strip_after", None), self.refresh_strip()))
        self._strip_after = self.after(400 if getattr(self, "_conv_batch", None) else 60, go)   # (v0.37.51: converted pages come several a second)

    def _line_parts(self):
        """v0.36.95: (TO DO, CLEANED, completed) page numbers. Saved pages leave the line ('once the images are finalized or approved, they fall off the list
        and are added to a total completed count'); a saved page that still needs a check stays on CLEANED. The page on screen is in the middle.
        v0.37.50 ('Why does the queue read as 3'): a page of Convert issue / Convert all stays on TO DO until its file is written - the ones being
        written first, then the waiting ones in page order; only the 3 or 4 being written were there, the rest counted as completed."""
        idx = -1 if self._finished else self.idx
        conv_now, conv_wait = self._converting_now(), self._convert_waiting()
        left = set(conv_now + conv_wait)
        own = {k for k, j in enumerate(self.jobs) if getattr(j, "requeued", False) and k not in left}   # v0.37.57: put back by hand: in QUEUE, whatever their state
        done_now = [k for k, j in enumerate(self.jobs) if (self._saved_now(j) or self._saving(j)) and not needs_check(j) and k not in left and k not in own]
        gone = set(done_now)
        todo = belt_order([(k, k in own or (k not in gone and j.mark in ("Waiting", "Processing"))) for k, j in enumerate(self.jobs)], idx, True)
        if self._run_view_on() and 0 <= idx < len(self.jobs) and idx not in gone:
            todo = [idx] + [k for k in todo if k != idx]            # v0.37.5: the page being cleaned, next to the picture
        if left:                                                  # v0.37.18: converted pages being written are first on TO DO, 'Converting'
            first = [idx] if self._run_view_on() and idx in todo[:1] and idx not in conv_now else []    # (a page being cleaned comes before the waiting ones)
            todo = conv_now + first + [k for k in conv_wait if k not in first] + [k for k in todo if k not in left and k not in first]
        cleaned = belt_order([(k, k not in gone and k not in left and k not in own and j.mark not in ("Waiting", "Processing")) for k, j in enumerate(self.jobs)], idx, False)
        return todo, cleaned, done_now

    def _converting_now(self):
        """v0.37.18: the converted pages whose files are being written now (handed to the saver), in page order. v0.37.50: also after Stop, when
        Clean all saves the rest: it hands them all over at once, and the first CONV_AHEAD of them are the ones being written."""
        mine = [d for d, *_x in self._direct if d.conv and (getattr(d, "conv_asked", False) or self._in_conv_batch(d))]
        quick = [d for d in mine if self._quick_page(d)]                                   # (v0.37.51: these are written many at once)
        busy = {id(d) for d in [d for d in mine if not self._quick_page(d)][:CONV_AHEAD] + (quick[:self.saver.n_quick] if quick else [])}
        return [k for k, j in enumerate(self.jobs) if id(j) in busy]

    def _convert_waiting(self):
        """v0.37.50: the pages of Convert issue / Convert all that are not written and not being written now, in page order: waiting their turn,
        held back by Pause or Stop, or not saved because writing failed."""
        now = set(self._converting_now())
        mine = {id(j) for j in (getattr(self, "_conv_batch", None) or [])}
        return [k for k, j in enumerate(self.jobs) if j.conv and k not in now and (getattr(j, "conv_asked", False) or id(j) in mine)
                and (self._saving(j) or not self._saved_now(j))]

    def _draw_line(self):
        todo, cleaned, done_now = self._line_parts()
        conv_set = set(self._converting_now())
        th = self.thumbs.done

        def item(k):
            j = self.jobs[k]
            chk = needs_check(j)
            img = j.thumb_clean if (not j.conv and j.state == "saved" and j.thumb_clean is not None) else th.get(j.path)
            word = "Check" if chk else ("Original" if j.conv else "Converted" if getattr(j, "raw", False) and j.mark in ("Saved", "Cleaned") else "Cleaned" if j.mark == "Saved" else j.mark)   # (v0.37.57: a saved page put back in QUEUE)
            if self._run_view_on() and k == self.idx:                # v0.37.18 ('the image being worked on should say either clean or converting')
                return (k, img, MARK_COLOURS["Processing"], "%d  \u00b7  %s" % (k + 1, "Converting" if j.conv else "Cleaning"), False)
            if k in conv_set:
                return (k, img, MARK_COLOURS["Processing"], "%d  \u00b7  Converting" % (k + 1), False)
            if word == "Waiting":                                # v0.37.2: the TO DO belt says it already - only the page's number
                return (k, img, STATE_COLOURS["pending"], "%d" % (k + 1), k in self.sel)
            col = STATE_COLOURS["flag"] if chk else MARK_COLOURS.get("Convert" if j.conv else j.mark, STATE_COLOURS["pending"])
            if not chk and j.mark == "Waiting":
                col = STATE_COLOURS["pending"]
            return (k, img, col, "%d  \u00b7  %s" % (k + 1, word), k in self.sel)
        self.belt_todo.redraw([item(k) for k in todo], "%d to do" % len(todo))
        nflag_ = sum(1 for k in cleaned if needs_check(self.jobs[k]))   # (v0.37.19: the count the Flagged button had)
        cleaned = review_order(cleaned, -1 if self._finished else self.idx)   # v0.37.23 #6: 4 slots, the next pages first ('4 of 21')
        shown_ = cleaned[:REVIEW_SLOTS]
        self.belt_done.redraw([item(k) for k in shown_], ("%d of %d waiting for your OK%s" % (len(shown_), len(cleaned), "  \u00b7  %d flagged" % nflag_ if nflag_ else ""))
                              if cleaned else "")
        self.comp_box.active = None if self._finished else self.idx     # v0.37.23 #2: the saved pages, the one open highlighted
        self.comp_box.redraw([(k, self.jobs[k].thumb_clean if (not self.jobs[k].conv and self.jobs[k].thumb_clean is not None) else th.get(self.jobs[k].path),
                               STATE_COLOURS["saved"], "%d" % (k + 1), False) for k in sorted(done_now)])
        self._sync_view_box()
        # v0.37.10 ('the completed box is showing 34 pages saved so I exited. The images were still being written'): the count is the pages whose
        # file is written; the pages handed to the saver but not written yet are shown under it (v0.37.50: of a Convert only the ones being
        # written now - the waiting ones are in QUEUE)
        written = sum(1 for k in done_now if self._saved_now(self.jobs[k]) and not self._saving(self.jobs[k]))
        self.lbl_comp.configure(text=str(written))
        self.lbl_comp_of.configure(text="of %d pages saved" % len(self.jobs) if self.jobs else "pages saved")
        busy = len(done_now) - written + len(conv_set)
        self.lbl_comp_saving.configure(text=("%d being saved..." % busy) if busy else "")

    def open_contact_sheet(self, ask_done=False):
        """Every saved page, before and after. The sheet always asks 'Are you done with these images?' at its bottom (Yes clears the
        deck, No keeps everything open); with `ask_done` (the sheet that opens by itself after a batch) closing it with the X asks too."""
        pages = [(k, j) for k, j in enumerate(self.jobs) if j.conv or (j.state == "saved" and j.thumb_clean is not None)]
        if not pages:
            self.status.configure(text="No processed pages to show yet.")
            return
        for k, j in pages:
            if j.thumb is None:
                j.thumb = self.thumbs.done.get(j.path)
        ContactSheet(self, pages, self._sheet_pick, on_done=self._sheet_answer, ask_on_close=ask_done, status_of=self.save_status, on_resave=self.save_all_again)

    def _sheet_pick(self, k):
        """A page was clicked on the before / after sheet: open it, and say how to get the sheet back (it closes when a page is picked)."""
        if 0 <= k < len(self.jobs):
            self._goto(k)
            self.after(120, lambda: self.status.configure(text="Page %d opened. To see the before / after sheet of all pages again, press A or use '%s' in the ... menu at the bottom right."
                                                          % (k + 1, SHEET_BUTTON_TEXT.split("  (")[0])))

    def _sheet_answer(self, done):
        """'Are you done with these images?' was answered. No: nothing changes, the pages stay open for more edits. Yes: the deck is
        cleared for the next images (saved pages stay saved, originals are never touched, Settings are kept) - after asking once more if
        a page still has changes that were never saved, because clearing would lose them."""
        if not done:
            self.status.configure(text="Keep editing: click a page in the strip, or click 'Show all pages' (A) and click one there. "
                                       "When you are finished, 'Show all pages' asks again.")
            return
        self._stash(self._page())
        loose = [k + 1 for k, j in enumerate(self.jobs) if j.final is None or self._due(j) or self._changed_since_save(j)]
        if loose:
            shown = ", ".join(str(n) for n in loose[:12]) + (" ..." if len(loose) > 12 else "")
            if ask_choice(self, APP_TITLE, "%d page(s) are not saved yet (page %s).\n\n"
                                           "Clearing now loses what was cleaned on them. Click Finalize images first to keep it. Pages already saved stay saved." % (len(loose), shown),
                          [("Clear anyway", "yes"), ("Keep editing", "no")], default=1, cancel="no") != "yes":
                self.status.configure(text="Keep editing: click a page in the strip to open it.")
                return
        self._clear_deck_when_saved()

    def _clear_deck_when_saved(self):
        """Clear the deck once every save has finished (a page still being written is never lost)."""
        if self.saver.pending():
            self.status.configure(text="Finishing saves, then the images are cleared...")
            self.after(300, self._clear_deck_when_saved)
            return
        self._reset_everything()
        self.status.configure(text="Done. The images are cleared and your cleaned pages are saved. Open a folder or add images for the next batch.")

    def _page_menu_states(self):
        """v0.37.44: the page choices as the page and the run allow."""
        self._set_fix_buttons()

    def _page_menu_live(self):
        """v0.37.44: while a run is going (not paused) the picture shows the page cleaned LAST and the program is busy with another one, so
        the choices that change a page are off; the test sample pauses the run and takes the page in the picture."""
        try:
            live = bool(self.auto_accept)
            if live:
                for i_ in (0, 1, 2, 5, 6, 7, 8):
                    self._page_menu.entryconfigure(i_, state="disabled")
                view = getattr(self, "_run_view", None)
                self._page_menu.entryconfigure(4, state="normal" if self._run_view_on() and not view.conv else "disabled")
        except Exception:
            pass

    def _sample_from_run(self):
        """v0.37.44: a test sample asked for during a run: pause it, wait until the page in the picture is saved, open that page and go on
        with the sample. The run stays paused (Resume carries on). A Resume, Stop or another folder meanwhile ends the wait."""
        job = self._run_view
        self.pause_run()
        self.status.configure(text="Paused for the test sample: getting %s ready..." % Path(job.path).name)
        t_end = time.time() + 180

        def go():
            if not self._paused or not any(j is job for j in self.jobs):
                return
            if self.auto_accept or self._run_view is not None or self._saving(job) or not self._saved_now(job):
                if time.time() < t_end:
                    self.after(150, go)
                else:
                    self.status.configure(text="The page is not ready yet. The run is paused: click the page in COMPLETED, then Test sample in FIX TOOLS.")
                return
            self._goto(next(k for k, j in enumerate(self.jobs) if j is job))
            self.after(50, lambda: self._paused and self._page() is job and self.open_test_sample())
        self.after(150, go)

    def open_test_sample(self):
        if self._run_view_on():
            self._sample_from_run()
            return
        if self._convert_blocks():
            return
        if self._when_tools_ready(self.open_test_sample):
            return
        if self._cur() is None:
            self.status.configure(text="Test sample: wait until the page has finished cleaning, then try again.")
            return
        TestSampleDialog(self, self.save_test_sample)

    def _sample_parts(self, job):
        """(Changes list as text lines, settings dict) of a page, for a test sample (the button and the automatic one)."""
        opts = job.opts or self.opts
        try:
            changes = ["[%s] %s: %s" % ("x" if on else " ", step, detail) for on, step, detail in describe_changes(job.report, opts)]
            changes += ["hand edit: " + edit_label(e) for e in getattr(job, "baked", []) + job.edits]
            if job.review:
                changes.append("flagged for review: %s" % job.review)
            settings = {"options": asdict(opts), "global_options": asdict(self.opts), "preset": job.preset or getattr(self, "preset_name", None),
                        "page_overrides": dict(job.overrides), "hand_edits": [dict(e) for e in getattr(job, "baked", []) + job.edits], "cover": bool(job.cover),
                        "page_state": job.state}
            if job.steps is not None:                               # the Changes list as the person left it (on / off, tuned values, the boxes' own settings)
                settings["pipeline"] = job.steps.to_dict()
                settings["pipeline_active"] = [{"id": st.id, "tool": st.tool_id, "label": st.label, "params": dict(st.params)}
                                               for st in job.steps.active_pipeline(self.opts)]
        except Exception:
            traceback.print_exc()
            changes, settings = [], {}
        return changes, settings

    def _auto_sample_job(self, job, opts=None, prof=None):
        """Called by a cleaning thread when a page comes out flagged for review. With 'Auto-save a test sample for flagged pages' on, the
        page is handed to the background sampler (a snapshot: the zip is written there, so nothing waits for it). Off, or a page that is
        not flagged: nothing happens. Never raises (the caller also guards it)."""
        if not getattr(self, "auto_sample", False) or not job.review or job.clean is None:
            return None
        try:
            changes, settings = self._sample_parts(job)
            roots = cc.sample_roots(self.out_dir, job.path, extra=[cc.config_path().parent / "test_samples"])
            self.sampler.submit(Path(job.path).name, roots, job.path, job.clean, dict(job.report or {}), settings, changes, job.trace,
                                prof if prof is not None else job.profile_used, job.review)
            return True
        except Exception:
            log_error("Auto test sample (queue): " + traceback.format_exc())
            return False

    def set_canvas_era(self, choice):
        """Settings: the standardized 300 DPI canvas (off / auto / golden / silver / bronze / modern), remembered. It is applied as pages are SAVED, so no page is cleaned again and a
        page saved earlier keeps the size it was saved at."""
        choice = cc.canvas_choice(choice)
        if choice != self.canvas_era:
            self.canvas_era = choice
            cc.save_config({"canvas_era": choice})
            self.status.configure(text="300 DPI canvas: %s (applies to pages saved from now on)" % CANVAS_LABELS.get(choice, choice))

    def set_record_pages(self, on):
        """Settings: write (or stop writing) a <page>.cleaning.json beside each saved page (remembered; pages already saved are not revisited)."""
        on = bool(on)
        if on != getattr(self, "record_pages", False):
            self.record_pages = on
            cc.save_config({"record": on})
            self.status.configure(text="A record file beside each saved page is %s." % ("ON: pages saved from now on get a .cleaning.json" if on else "OFF."))

    def set_auto_sample(self, on):
        """Settings: turn the automatic test sample of flagged pages on or off (remembered; the pages already cleaned are not revisited)."""
        on = bool(on)
        if on != self.auto_sample:
            self.auto_sample = on
            cc.save_config({"auto_sample": on})
            self.status.configure(text="Auto-save of a test sample for flagged pages is %s." % ("ON: flagged pages cleaned from now on are saved in a _test_samples folder next to your cleaned pages" if on else "off"))

    def _sample_summary(self):
        """(heading, lines) for the end-of-run summary about the automatic test samples of this run, or None when there is nothing to say."""
        if not getattr(self, "sampler", None):
            return None
        return cc.auto_sample_summary(self.sampler.results_since(self._sample0), self.sampler.pending())

    def save_test_sample(self, note="", include_original=True, tags=None, good=False, golden=False):
        """Bundle the page on screen (original, cleaned result as shown with any hand edits, report, settings, Changes list, note)
        into one zip beside the output folder, with the debug log of the cleaning (what every step did to the page), the batch profile
        and the problem tags. Returns the zip's Path, or None (with the reason in the status line)."""
        job = self._cur()
        if job is None or job.clean is None:
            self.status.configure(text="Test sample: wait until the page has finished cleaning, then try again.")
            return None
        changes, settings = self._sample_parts(job)
        roots = cc.sample_roots(self.out_dir, job.path, extra=[cc.config_path().parent / "test_samples"])
        last = None
        for root in roots:
            try:
                z = cc.build_test_sample(root, job.path, job.clean, job.report, settings, changes, note, include_original,
                                         trace=job.trace, profile=job.profile_used, tags=tags,
                                         verdict="good" if good else None)
                msg = "Test sample saved: %s  (in %s). Send me that zip." % (z.name, z.parent)
                if golden:                                         # v0.37.31: also a NEW golden test page (optional)
                    try:
                        sid = cc.add_sample_to_golden(z, note=note, tags=tags)
                        msg += " Also kept as golden test page %s (new: accept it with golden_tests.py --accept %s once it looks right)." % (sid, sid)
                    except Exception as e:
                        msg += " It could not be kept as a golden test page: %s." % e
                self.status.configure(text=msg)
                return z
            except Exception as e:
                last = e
        self.status.configure(text="Could not save the test sample: %s: %s" % (type(last).__name__, last))
        return None

    def open_colour_enrich(self):
        if self._convert_blocks() or self._raw_blocks():
            return
        if self._when_tools_ready(self.open_colour_enrich):
            return
        pages = [(k, j) for k, j in enumerate(self.jobs) if j.clean is not None]
        if not pages:
            self.status.configure(text="Process a page first; the colour can be compared on a cleaned page.")
            return
        if self.idx >= 0:                                   # start with the page on screen
            pages.sort(key=lambda kj: kj[0] != self.idx)
        ColourEnrichDialog(self, pages, self.opts.vibrance, self.apply_colour_enrich)

    def _refresh_kind_button(self, job, enabled=True):
        """The 'Page type' menu shows this page's own choice, or what the cleaner took it for when the choice is Automatic."""
        try:
            own = cc.normalise_page_kind((job.overrides or {}).get("page_kind")) if job is not None else "auto"
            self._kind_var.set(own)
            seen = ((job.report or {}).get("page_kind") if job is not None and job.report else None)
            if own != "auto":
                txt = "Page type: " + KIND_SHORT.get(own, own) + " (set)"
            elif seen:
                txt = "Page type: Automatic (" + KIND_SHORT.get(seen, seen) + ")"
            else:
                txt = "Page type: Automatic"
            self.btn_kind.configure(text=txt, state="normal" if enabled and job is not None else "disabled")
            self._page_menu.entryconfigure(0, label=txt, state="normal" if enabled and job is not None else "disabled")   # v0.37.36: Page \u25be
        except Exception:
            pass

    def set_page_kind(self, kind, page=None):
        """One click: tell the program what kind of page this is (this page only, kept in its Changes list); Automatic takes the choice back.
        The page is cleaned again with it, if it was processed already; a page that waits uses it when it is processed."""
        page = self.idx if page is None else page
        if not (0 <= page < len(self.jobs)) or self._convert_blocks() or self._raw_blocks():
            return
        j = self.jobs[page]
        kind = cc.normalise_page_kind(kind)
        self._set_override(j, "page_kind", None if kind == "auto" else kind)
        j.opts = self._job_opts(j)
        j.want_sig = job_sig(j)
        j.resave = j.resave_asked = j.state == "saved"
        if j.resave:
            self.cleaner.request(j, 0)
        self.status.configure(text="Page %d: %s%s." % (page + 1, cc.PAGE_KINDS[kind], "; it is cleaned again" if j.resave else " (used when it is processed)"))
        if j.resave:
            self._start_resave()
        if page == self.idx:
            self.show(self.idx)

    def _set_override(self, j, key, value=None):
        """Write (or, with None, take off) one page-only option that a dialog chose. The page's step list keeps it too, so a later click
        on a row (which writes the page's overrides from the list) does not lose it."""
        if value is None:
            j.overrides.pop(key, None)
        else:
            j.overrides[key] = value
        if j.steps is not None or value is not None:
            self._sess(j).set_external(key, value)

    def apply_colour_enrich(self, level, scope="all", page=None):
        """Use this enrichment level for every page ("all": loaded pages are cleaned again, pages already saved are saved
        again) or for the page under review only ("page": a choice for that page alone, kept in its Changes list)."""
        if scope == "page":
            page = self.idx if page is None else page       # the dialog passes the page it was opened on
            if not (0 <= page < len(self.jobs)):
                return
            j = self.jobs[page]
            if abs(level - self.opts.vibrance) < 1e-6:
                self._set_override(j, "vibrance", None)    # same as every page: no page-only choice needed
            else:
                self._set_override(j, "vibrance", level)
            j.opts = self._job_opts(j)
            j.want_sig = job_sig(j)
            j.resave = j.resave_asked = j.state == "saved"
            if j.resave:
                self.cleaner.request(j, 0)
            self.status.configure(text="Colour enrichment %s for page %d only%s." % (
                "set to %.1f" % level if level > 0 else "off", page + 1, "; it is cleaned again" if j.resave else ""))
            if j.resave:
                self._start_resave()
            if page == self.idx:
                self.show(self.idx)
            return
        for j in self.jobs:                                 # "all pages" replaces page-only choices too
            self._set_override(j, "vibrance", None)
        if abs(level - self.opts.vibrance) < 1e-6 and not any(j.opts is not None and j.opts.vibrance != level for j in self.jobs):
            return
        self.opts = replace(self.opts, vibrance=level)
        self.cleaner.set_options(self._default_opts())
        cc.save_config({"vibrance": level})
        n_saved = 0
        for j in self.jobs:
            j.opts = self._job_opts(j)
            j.want_sig = job_sig(j)
            if j.state == "saved":
                j.resave, j.resave_asked = True, False      # _resave_poll asks for these a couple at a time
                n_saved += 1
        self.status.configure(text="Colour enrichment %s for all pages%s." % (
            "on (%.1f)" % level if level > 0 else "off", "; %d page(s) are being cleaned again" % n_saved if n_saved else ""))
        if n_saved:
            self._start_resave()
        if 0 <= self.idx < len(self.jobs):
            self.show(self.idx)

    def open_colour_match(self):
        if self._convert_blocks() or self._raw_blocks():
            return
        if self._when_tools_ready(self.open_colour_match):
            return
        pages = [(k, j) for k, j in enumerate(self.jobs) if j.clean is not None and j.ref is not None]
        if not pages:
            self.status.configure(text="Process a few pages first; colour is compared on cleaned pages.")
            return
        ColourMatchDialog(self, pages, self.apply_colour_match,
                          unloaded=sum(1 for j in self.jobs if j.clean is None and j.state in ("saved", "skipped")))

    def apply_colour_match(self, ks):
        """Clean the chosen pages again from their originals with the wider colour reach (hand edits are put back), and
        save them again if they were already saved."""
        if not ks:
            return
        for k in ks:
            j = self.jobs[k]
            self._set_override(j, "colour_reach", COLOUR_REACH)
            j.opts = self._job_opts(j)
            j.want_sig = job_sig(j)
            j.resave, j.resave_asked = j.state == "saved", False
            if not j.resave:
                self.cleaner.request(j, 5)                  # loaded pages are cleaned again now; saved ones a couple at a time
        self.status.configure(text="Matching colour: cleaning %d page(s) again..." % len(ks))
        self._start_resave()
        if 0 <= self.idx < len(self.jobs) and self.idx in ks:
            self.show(self.idx)

    def _start_resave(self):
        """Watch the pages marked `resave` and save each again as soon as it has been cleaned with the new settings
        (one watcher only, however many times it is asked for)."""
        if getattr(self, "_resave_after", None) is None:
            self._resave_after = self.after(1500, self._resave_poll)

    def _resave_poll(self):
        """Pages that must be cleaned (again) behind the scenes: Process this page, Match / Enrich colour, a change left without 'Clean now'. They are asked for a couple at a
        time and released once kept, so a long folder never fills memory; a page that cannot be cleaned again keeps its
        earlier version; a page whose settings changed again meanwhile is asked for again."""
        self._resave_after = None
        gen = self.cleaner.generation
        waiting = [j for j in self.jobs if j.resave]
        flying = sum(1 for j in waiting if j.resave_asked)
        for j in waiting:
            if not j.resave_asked:
                fresh = (j.done.is_set() and j.done_sig == j.want_sig and j.generation == gen
                         and j.clean is not None and j.orig is not None)    # e.g. the page on screen: already cleaned again
                if not fresh:
                    if flying >= max(2, int(getattr(self.cleaner, "n_workers", 1) or 1)):
                        continue
                    flying += 1
                    self.cleaner.request(j, 5)
                j.resave_asked = True
                if not fresh:
                    continue
            if not j.done.is_set():
                continue                                       # still being cleaned
            if not (j.done_sig == j.want_sig and j.generation == gen):
                self.cleaner.request(j, 5)                     # settings changed again: its result is out of date
                continue
            if j.error:
                self._page_failed(j)
                self.status.configure(text="Could not clean %s: %s" % (j.rel.name, j.error))
                if self._page() is j and not self.auto_accept:
                    self.show(self.idx)
            elif j.clean is None or j.orig is None:
                self.cleaner.request(j, 5)                     # released in the meantime: clean it once more
            elif self.saver.pending() < 4:
                j.resave = j.resave_asked = False
                self._submit(j, j.clean, "Cleaned:")
                if not (0 <= self.idx < len(self.jobs) and self.jobs[self.idx] is j):
                    self._release(j)                           # do not keep every page in memory
        if any(j.resave for j in self.jobs):
            self._resave_after = self.after(1500, self._resave_poll)
        elif waiting:
            self.refresh_strip()
            if not self._busy_now():
                self._set_controls(self._cur() is not None)
                if not self.walk:
                    self.status.configure(text="Pages cleaned. Nothing is saved until you click %s." % FINAL_TEXT)

    def toggle_view(self):
        """S: switch between the slider view and the two pictures side by side (v0.36.73; this was Split compare)."""
        self.set_view("side" if self.view_mode == "slider" else "slider")

    def set_view(self, mode):
        """The View buttons: one picture with a slider, or the two side by side. Remembered for the next start."""
        if mode not in ("slider", "side") or mode == self.view_mode:
            return
        self.view_mode = mode
        cc.save_config({"view": mode})
        self.apply_view()
        self.status.configure(text="Slider view: drag the yellow handle to compare. S switches to side by side." if mode == "slider" else
                              "Side by side: the original on the left, the cleaned page on the right. S switches to the slider.")

    def show_slider(self):
        """v0.37.57 ('when I am on an image and click slider it does not appear'): the Slider button always brings the slider up. While a fix tool was on the
        divider stood aside, and as the view was 'slider' already a click did nothing and said nothing. The tool goes off; where there is nothing to compare
        it says why."""
        if self._cur_tool() is not None or self.why_mode:
            self._tools_off()
        self.set_view("slider")
        pc = self.pane_c
        if pc.split is not None and not 0.06 <= pc.split <= 0.94:      # pushed against the edge of the picture: it could hardly be seen
            pc.split = None
            self._split_pos = 0.5
        self._slider_place()
        pc.redraw()
        job = self._page()
        if pc._split_drawn:
            text = "Slider: drag the yellow handle to compare. Pick a fix tool to go on with the page."
        elif job is None or getattr(self, "_finished", False):
            text = "Slider: open a page first."
        elif job.conv:
            text = "Slider: this page is converted, not cleaned - there is nothing to compare."
        elif job.state == "pending":
            text = "Slider: this page is not cleaned yet. It compares the original with the cleaned page."
        else:
            text = "Slider: one moment, the page is still being read."
        self.status.configure(text=text)

    def apply_view(self):
        """Lay the pictures and the middle panel out for the present view."""
        p, slider = self._panes, self.view_mode == "slider"
        for w in (self.pane_o, self.pane_c):
            w.grid_forget()
        if slider:
            p.columnconfigure(0, weight=1, uniform="")
            p.columnconfigure(1, weight=0, minsize=0, uniform="")
            p.columnconfigure(2, weight=0, minsize=0, uniform="")
            self.pane_o.grid(row=0, column=0, sticky="nsew")
            self.pane_c.grid(row=0, column=0, sticky="nsew")         # the same place: the one with a picture is on top
        else:
            p.columnconfigure(0, weight=1, uniform="p")
            p.columnconfigure(1, weight=0, minsize=6, uniform="")
            p.columnconfigure(2, weight=1, minsize=0, uniform="p")
            self.pane_o.grid(row=0, column=0, sticky="nsew")
            self.pane_c.grid(row=0, column=2, sticky="nsew")
            self.pane_o.title = "ORIGINAL"
        self._fit_centre()
        try:
            self.btn_view_slider.configure(style="Sel.TButton" if slider else "TButton")
            self.btn_view_side.configure(style="TButton" if slider else "Sel.TButton")
        except Exception:
            pass
        self._fit_report()
        self._slider_place()
        self._stack()
        if self.jobs and 0 <= self.idx < len(self.jobs) and not self._finished and not (self.fix_mode or self._other_tool()):
            self.show(self.idx)                                      # (titles and the slider for this view; not while a tool is drawing)

    PICTURE_SHARE = 0.75         # v0.36.75: in the slider view the picture is a quarter narrower than the room left beside the panel; the panel (report, steps) gets that quarter

    def _fit_report(self):
        """The report goes beside the steps in the slider view when the window has room for it (a picture of at least 520 px is left).
        v0.36.75: the slider view's picture is PICTURE_SHARE of the room it had, and the panel gets the rest."""
        self.assistant.set_wide(True, 0)                             # v0.36.95: the details band is under the line: the report always beside the steps

    def _fit_centre(self):
        """v0.36.95: the picture's width in the line: as wide as the page shape needs at the line's height (two pages side by side), never squeezing a belt
        below 200 px."""
        try:
            W, H = self._line.winfo_width(), self._line.winfo_height()
        except Exception:
            return
        if W < 50 or H < 50:
            return
        img = self.pane_c.img if self.pane_c.img is not None else self.pane_o.img
        a = (img.width / float(img.height)) if img is not None and img.height else 0.68
        pages = 1 if self.view_mode == "slider" else 2
        extra = self._nav_row.winfo_reqheight() + self._acts.winfo_reqheight() + self._rtools.winfo_reqheight() + 70   # (v0.37.6: the page's buttons and THIS PAGE are under the picture)
        want = int(PICTURE_SHARE * ((H - extra - 2 * FIT_MARGIN) * a * pages)) + (16 + 2 * FIT_MARGIN) * pages   # (v0.37.25: 25% smaller; the step list gets the room)
        if self._card_wide:                                            # v0.37.1: the wide FIX TOOLS card only where the picture keeps 480 px beside it
            self._card_w_wide = max(self._card_w_wide, self._bar2.winfo_reqwidth())
        sw_, dmin = strip_widths(W)                                    # v0.37.23: QUEUE / COMPLETED and the step list narrower in a smaller window
        cw_ = COMP_W if sw_ == STRIP_W else COMP_W_NARROW
        for c_, m_ in ((0, sw_), (6, cw_)):
            if int(self._line.grid_columnconfigure(c_)["minsize"] or 0) != m_:
                self._line.columnconfigure(c_, minsize=m_)
        comp_w = max(cw_, self.comp_box.winfo_reqwidth()) + 8           # (the strips' own titles and arrows can ask for more)
        queue_w = max(sw_, self.belt_todo.winfo_reqwidth()) + 6
        dmin += 12                                                      # (the step list's own padding)
        self._card_layout(not CARD_TALL and W - self._card_w_wide - dmin - comp_w - queue_w - 2 * 80 >= 480)   # (v0.37.26: the tall card)
        side = max(self._ltools.winfo_reqwidth(), 240) + (self._lsb.winfo_reqwidth() if self._lsb.winfo_manager() else 0)   # (the tools always fit beside the picture)
        # v0.37.6: the left side is as wide as its tools need; the step list (at least dmin) takes what the picture leaves
        if abs(int(self._line.grid_columnconfigure(1)["minsize"] or 0) - side) > 2:
            self._line.columnconfigure(1, minsize=side)
        dmin += 200 if W >= 1700 else 100 if W >= 1500 else 0           # v0.37.53: the arrow buttons are under the picture: beside a wide page (two pages in
        room = W - side - dmin - comp_w - queue_w - 30                  # one scan) their room goes to the step list, not to the picture
        w = max(320, min(want, room))
        self._pc_rows(w)                                               # (THIS PAGE's buttons on a second line when they do not fit under the picture)
        if abs(int(self._centre.cget("width")) - w) > 2:
            self._centre.configure(width=w)
        for fr_, every_, want_ in ((self._acts, (self.btn_accept, self.btn_conv, self.btn_one, self.btn_reclean, self.btn_original,
                                                self.lbl_acts_run), getattr(self, "_acts_want", None)),
                                   (self._todo_row, (self.btn_more, self.btn_clean_issue, self.btn_conv_all, self.btn_conv_every, self.btn_all), getattr(self, "_book_want", None))):
            if want_ is not None:
                self._wrap_into(fr_, every_, want_, w + 40)            # (v0.37.23: the button rows wrap at the picture's width)
        vb_ = self._view_box.winfo_reqwidth() + 20 if self._view_box.winfo_manager() else 0   # v0.37.23: the name and the view buttons share the picture's width
        self.lbl_page.configure(wraplength=max(140, w - vb_))                # (v0.37.6: as wide as the picture: a long name wraps over it)   # v0.36.99 / 0.37.0: a long page name wraps instead of being cut (it spans the window now)

    def _ltools_fit(self):
        """v0.37.28: the tools' scroll area as wide as the tools; a scroll bar only when the window is too short to hold them."""
        try:
            rw, rh = self._ltools.winfo_reqwidth(), self._ltools.winfo_reqheight()
            c = self._lcanvas
            if int(c.cget("width")) != rw:
                c.configure(width=rw)
            c.itemconfigure(self._lwin, width=rw)
            c.configure(scrollregion=(0, 0, rw, rh))
            hc = c.winfo_height()
            need = hc > 20 and rh > hc + 2
            if need and not self._lsb.winfo_manager():
                self._lsb.pack(side="right", fill="y")
                self.after_idle(self._fit_centre)
            elif not need and self._lsb.winfo_manager():
                self._lsb.pack_forget()
                c.yview_moveto(0.0)
                self.after_idle(self._fit_centre)
        except Exception:
            pass

    def _ltools_wheel(self, e):
        try:
            if not self._lsb.winfo_manager() or not str(e.widget).startswith(str(self._lcanvas)):
                return
            up = getattr(e, "delta", 0) > 0 or getattr(e, "num", 0) == 4
            self._lcanvas.yview_scroll(-2 if up else 2, "units")
        except Exception:
            pass

    def _pc_rows(self, w):
        """v0.37.6: THIS PAGE's buttons in one line under the picture, or - when the picture is narrower than that line - Page type on its own line."""
        btns = (self.btn_sample, self.btn_enrich, self.btn_match)
        one = self.btn_kind.winfo_reqwidth() + sum(b_.winfo_reqwidth() + 4 for b_ in btns) + 30
        two = w < one
        if two == getattr(self, "_pc_two", None):
            return
        self._pc_two = two
        self.btn_kind.grid_configure(row=0, column=0, columnspan=3 if two else 1, pady=(0, 4) if two else 0)
        for k_, b_ in enumerate(btns):
            b_.grid_configure(row=1 if two else 0, column=k_ if two else k_ + 1)

    def _stack(self):
        """Slider view: the cleaned picture is on top when there is one, else the original."""
        try:
            self._fit_centre()
        except Exception:
            pass
        if self.view_mode == "slider":
            tk.Misc.tkraise(self.pane_c if self.pane_c.img is not None else self.pane_o)

    def _slider_place(self, tool_on=None):
        """Where the divider is: in the slider view at its place (it moves aside while a fix tool is on, so you draw on the whole cleaned page), side by side not at all."""
        if tool_on is None:
            tool_on = bool(getattr(self, "fix_mode", False) or self._other_tool())
        pc = self.pane_c
        if pc.split is not None:
            self._split_pos = pc.split
        new = self._split_pos if self.view_mode == "slider" and not tool_on and not self.auto_accept else None   # (v0.37.26: none while a run is going)
        if new != pc.split:
            pc.split = new
            pc.redraw()

    def _aligned(self):
        """The original of the page on screen, turned and cropped like its cleaned picture (for the slider). None when the cleaned picture is not on screen or there is none."""
        if self.auto_accept:                                   # v0.37.26 ('Don't show the slider unless the image is paused or stopped. It should be
            return None                                        # hidden while processing'): no original under the picture while a run is going
        if self._run_view_on():                                # v0.37.16: during a run the picture is the last cleaned page, not the page being cleaned
            ref = getattr(self, "_run_ref", None)
            return ref if ref is not None and self.pane_c.img is not None and ref.size == self.pane_c.img.size else None
        job = self._page()
        if job is None or job.conv:
            return None
        if job.clean is not None and job.ref is not None and job.ref.shape == job.clean.shape:
            if getattr(job, "_ref_img", None) is None or job._ref_img.size != (job.ref.shape[1], job.ref.shape[0]):
                job._ref_img = Image.fromarray(job.ref)
            return job._ref_img
        if job.state == "saved" and getattr(self, "_saved_shown", False) and getattr(job, "_ref_img", None) is None:
            p = self._dst_o(job)
            try:
                if p.exists() and not self.saver.busy_for(p):
                    job._ref_img = Image.fromarray(cc.read_working(p))
            except Exception:
                job._ref_img = None
        return getattr(job, "_ref_img", None) if job.state == "saved" else None

    def _dst_o(self, job):
        """Beside the working copy: the original in the same geometry, kept for the slider (v0.36.73)."""
        if self._work is None:
            self._fresh_work()
        return self._work / (job.work + "_o.png")

    def _ref_image(self):
        job = self._cur()
        if job is None or job.ref is None:
            return None
        if getattr(job, "_ref_img", None) is None or job._ref_img.size != (job.ref.shape[1], job.ref.shape[0]):
            job._ref_img = Image.fromarray(job.ref)
        return job._ref_img

    def remove_edit(self, i):
        """Take one hand edit off the page (any one, not only the latest): the page is rebuilt without it."""
        if self._convert_blocks():
            return
        job = self._cur()
        if job is None or not (0 <= i < len(job.edits)) or job.base is None:
            return
        gone = edit_label(job.edits[i])
        job.edits.pop(i)
        self._replayed(job, "")
        dropped = " Another edit no longer applied without it and was dropped." if "dropped" in (job.replay_msg or "") else ""
        job.replay_msg = ""
        self.status.configure(text="Taken off: %s.%s" % (gone, dropped))

    def peek_before(self):
        job = self._cur()
        if job is None or not job.history:
            return
        job.peek = not job.peek
        self.pane_c.title = "BEFORE FIX" if job.peek else "CLEANED"
        self.pane_c.set_image(Image.fromarray(job.history[-1][0] if job.peek else job.clean))

    # -- decisions
    def _canvas_for(self, job):
        """What the saver needs to put the page on the era canvas (None = off): the choice, the folder's scans (for the era vote of 'Auto'), the cleaning report and whether it is a cover."""
        if getattr(self, "canvas_era", "off") == "off" or getattr(job, "raw", False):
            return None
        key = job.rel.parts[0] if len(job.rel.parts) > 1 else ""
        paths = [j.path for j in self.jobs if (j.rel.parts[0] if len(j.rel.parts) > 1 else "") == key]
        return {"choice": self.canvas_era, "key": key, "paths": paths, "report": dict(job.report or {}), "cover": bool(job.cover)}

    def _submit(self, job, arr, what, keep=True):
        """Keep a processed page: its working copy is written in the background and the page counts as cleaned. Nothing goes to the output folder (see finalize).
        `keep` False (v0.36.84, Clean all remaining): no working copy; the page goes to the output folder from memory."""
        dst = self._dst(job)
        try:
            job.thumb_clean = make_thumb(Image.fromarray(arr), 160)
        except Exception:
            pass
        job.held = job.resave = job.resave_asked = False
        job.stage_gone = not keep
        if keep:
            self.saver.submit(dst, arr, job.meta, 100, str(job.rel), None, stage=True)
        if job.ref is not None and job.ref.shape == arr.shape:                  # v0.36.73: the original lined up with it, for the slider (v0.37.27: also
                                                                        # during a run - 'When I pause and select an already processed image, I should see the slider')
            self.saver.submit(self._dst_o(job), job.ref, job.meta, 100, str(job.rel) + " (original)", None, stage=True)
        else:                                                           # (no lined-up original: an older one must not stay)
            try:
                self._dst_o(job).unlink()
            except OSError:
                pass
        job._ref_img = None
        job.state = "saved"
        job.saved_sig = self._edit_sig(job)
        job.stage_ver += 1
        job.stage_gen = job.generation
        self._persist_edits(job)
        self.refresh_strip()
        if what:
            self.status.configure(text="%s %s (not saved yet)" % (what, job.rel.name))

    def accept(self):
        """Enter: this page is fine, go to the next one. Nothing is saved (v0.36.71: only Finalize saves); changes made on the page are kept when it is left."""
        job = self._page()
        if job is None or self.auto_accept or getattr(self, "_finished", False):
            return
        if not self.review_only:                       # v0.36.94: Save & next always saves (the first press also saves the Keep original pages first)
            if not self.walk:
                self.walk = True
                self._save_converts()
            self._walk_accept(job)
            return
        if job.state == "saved" and not job.conv:
            job.reviewed = job.reviewed or bool(job.review)            # you looked at it: no longer needs attention
        if self.review_only:
            self._review_next()                                        # next flagged page (any position), or the end of the review
        elif any(k > self.idx for k in self._pool()):
            self.go(1)
        else:
            self._stash(job)
            self._set_controls(self._cur() is not None)
            wait = len(self._unready())
            self.status.configure(text="This is the last page. " + ("%d page(s) still wait: click %s." % (wait, CLEAN_ALL_TEXT) if wait else
                                  "Click %s to save the pages." % CLEAN_ALL_TEXT if any(self._due(j) for j in self.jobs) else "Every page is saved."))
        self.refresh_strip()
        self._after_flags_cleared()

    def _save_cleaned(self, job):
        """Keep the page a running Process just cleaned, let go of its pictures and move on."""
        if self._batch_save:                       # v0.36.84: Clean all remaining: straight to the output folder, no working copy
            arr = job.clean
            self._submit(job, arr, "", keep=False)
            self._queue_save(job, arr)
            if self._run is not None:                # v0.36.94: the run's clock
                self._run["done"] = int(self._run.get("done", 0)) + 1
                self._run.setdefault("times", []).append(time.time())
        else:
            self._submit(job, job.clean, "")
        self._release(job)
        self.next_page()

    def accept_all(self, ask=True):
        """Process images: every page that waits and is not ticked Convert only is cleaned with ITS OWN settings (the steps set for that page; pages not looked at use the automatic
        recommendation). The results are kept, not saved. Click again ("Stop processing") to stop; pages already processed stay processed."""
        if self.auto_accept:
            self._set_batch(False, "Stopped. Pages already saved stay saved; the others wait." if self._batch_save else "Stopped. Pages already processed are kept; nothing is saved.")
            self._batch_save = False
            if not self._paused:                               # v0.37.52: (Pause keeps the issue for Resume)
                self._run_issue = None
            for j in self.jobs:
                if j.state == "pending" and j is not self._page():
                    self.cleaner.cancel(j)
            self._set_controls(False)
            return
        if self._finalizing or not any(j.state == "pending" and not j.conv for j in self.jobs):
            return
        if ask and self.var_auto.get() and not self._ask_final([], ahead=True):
            return
        if self.review_only:                                   # a run walks every page, not only the flagged ones
            self.exit_review()
        self._stash(self._page())
        self._tools_off()
        self._batch_failed = []
        self._set_batch(True)
        self.idx -= 1                                          # (start with the page on screen, if it waits)
        self.next_page()
        # otherwise the page is still being cleaned: its wait loop moves the batch on when it is done

    def _batch_step(self, job):
        """One page of a running batch: keep it, move on. It never depends on a button being
        enabled, and every path ends in next_page(), so the batch cannot stop in the middle."""
        if not self.auto_accept or not (0 <= self.idx < len(self.jobs)) or self.jobs[self.idx] is not job:
            return
        left = sum(1 for j in self.jobs if j.state == "pending" and not j.conv and self._in_run(j))
        self.status.configure(text="Cleaning and saving: %d page(s) left." % left if self._batch_save else "Processing: %d page(s) left. Nothing is saved yet." % left)
        if job.state != "pending":                 # (processed meanwhile)
            self.next_page()
            return
        if job.clean is None:                      # nothing to save (should not happen): do not stall on it
            self._batch_error(job)
            return
        self._save_cleaned(job)                    # (a flagged page stays red until it is looked at)

    def _batch_error(self, job):
        """A page of a running Process could not be cleaned: remember why for the summary, carry on. Finalize asks before it converts such a page."""
        if not self.auto_accept or self._page() is not job:
            return
        job.error = job.error or "no result"
        self._page_failed(job)
        job.held = False
        self._batch_failed.append("%s - %s" % (job.rel.name, job.error))
        self._release(job)
        self.refresh_strip()
        self.next_page()

    def _page_card_has_run(self):
        """(window check) True if the run's progress or buttons sit in THIS PAGE (they moved under the picture in v0.37.5)."""
        w, card = self.btn_pause, self._page_card
        while w is not None:
            if w is card:
                return True
            w = w.master
        return False

    def _run_view_on(self):
        """v0.37.5: a Clean all run is going on and a page has been cleaned in it: that page stays in the big picture."""
        return bool(self.auto_accept and getattr(self, "_batch_save", False) and getattr(self, "_run_view", None) is not None)

    def _refresh_belts_soon(self):
        try:
            self.refresh_strip()
        except Exception:
            pass

    def _set_batch(self, on, message=None):
        self.auto_accept = on
        try:                                           # v0.37.26: the slider and the view buttons go while processing, come back on Pause / Stop / the end
            self._slider_place()
            self._sync_view_box()
        except Exception:
            pass
        view = getattr(self, "_run_view", None)
        if not on and view is not None:                # v0.37.5: the run is over (stopped, paused, finished): the picture goes back to the page on
            self._run_view = None
            self._run_ref = None                      # TO DO's first place, as before 0.37.5 (Pause lets that page finish and keeps its result)
            self.pane_c.title = self._done_title()
            self.after(0, lambda: (0 <= self.idx < len(self.jobs)) and not self.auto_accept and self.show(self.idx))
        self._sync_counts()
        if message:
            self.status.configure(text=message)

    def _release(self, job):
        """Let go of a page's pictures once it is saved / skipped / held. Opening it again cleans it again (show() asks
        for that because `clean` is None), which brings back orig, clean, ref and base for the hand-fix tools."""
        job.orig = job.clean = job.base = job.ref = job._ref_img = job.plain = job.keepcol = job.pre_geom = None
        job._f = None
        job.trace = job.profile_used = None                 # (the debug log is small, but a long folder would add up)
        job.stages = []                                     # the old step list would look like a cleaning in progress when it is opened again
        job.history, job.spot_box, job.spot_ref, job.peek, job.last_fix = [], None, None, False, None
        job.reset_snap, job.redo, job.picked, job.pre_tint = None, [], None, None

    def finish(self):
        """Process has been through every waiting page: wait until the last results are kept, then say how it went (or finalize at once)."""
        self.lbl_busy.place_forget()
        self._set_batch(False)
        self._final_tok += 1
        self._processed(self._final_tok)

    def _processed(self, tok):
        if tok != self._final_tok:
            return
        if self.saver.pending():
            self.after(150, lambda: self._processed(tok))
            return
        failed = list(self._batch_failed) + self._stage_failures()
        self._batch_failed = []
        try:                                                # v0.36.52: the pages of each folder are compared with each other; an odd one out is flagged for a look
            self._book_check()
        except Exception:
            log_error("book check: " + traceback.format_exc())
        key = getattr(self, "_run_issue", None)
        flagged = [k for k in self.flagged_pending() if self._in_run(self.jobs[k])]
        n = sum(1 for j in self.jobs if j.state == "saved" and not j.conv)
        self.idx = flagged[0] if flagged else 0 if key is None else next((k for k, j in enumerate(self.jobs) if self._in_run(j)), 0)
        self._shown = None
        self.show(self.idx)
        if key is not None:                                 # v0.37.52: Clean issue ends here: the ending below is about every page of every issue
            self._issue_finished(key, failed)
            return
        if self.var_auto.get() or self._batch_save:
            self._batch_save = False
            self._run = None
            self._paused = False
            self._auto_failed = failed
            for j in self._unready():                       # (only pages that could not be cleaned: the original is better than a missing page, as in every batch before)
                j.conv = True
            self.finalize(ask=False)
            return
        text = "Processing done: %d page(s) cleaned%s%s. Nothing is saved yet: check the pages, then click %s." % (
            n, ", %d to check" % len(flagged) if flagged else "", ", %d could not be cleaned" % len(failed) if failed else "", FINAL_TEXT)
        self.status.configure(text=text)
        sections = []
        try:
            _ss = self._sample_summary()
            if _ss:
                sections.append(_ss)
        except Exception:
            pass
        if failed:
            sections.append(("%d page(s) could not be cleaned (the originals are untouched). Tick Convert only to save the original instead:" % len(failed), failed))
        if sections:
            self._summary_dialog(text, sections, None, warn=bool(failed))
            self.status.configure(text=text)

    def _pack_cbz_comics(self, only=None):
        """v0.37.39 ('Open and save CBZ in the window, keeping ComicInfo.xml'): after Finalize, each comic that was opened as a .cbz is packed
        from its saved pages into <output>/<comic>.cbz (never over the .cbz it came from), with its ComicInfo.xml put back unchanged.
        Returns [(cbz path, pages)] made; a .cbz that could not be written is logged and left out. `only`: just this comic (v0.37.52, Clean issue)."""
        made = []
        seen = {}
        for j in self.jobs:
            lab = j.rel.parts[0] if len(j.rel.parts) > 1 else None
            if lab is None or lab in seen or (only is not None and lab != only):
                continue
            seen[lab] = j.path.parent
        for lab, src_dir in seen.items():
            src = cc.cbz_source_of(src_dir)
            if src is None or self.out_dir is None:
                continue
            page_dir = Path(self.out_dir) / lab
            if not page_dir.is_dir():
                continue
            try:
                target = cc.cbz_target(self.out_dir, lab, src)
                n = cc.pack_cbz(page_dir, target, src_dir / cc.COMICINFO)
                if n:
                    made.append((target, n))
            except Exception:
                log_error("Pack .cbz %s: %s" % (lab, traceback.format_exc()))
        return made

    def _finish_when_saved(self):
        """Finalize is over: the summary, then the before / after sheet."""
        self._summary_shown = True
        self._sheet_due = True                              # the before / after sheet opens once nothing is flagged (v0.36.36)
        errs = self.saver.errors[self._err0:]
        good = [j for j in self.jobs if j.final is not None and not self._due(j)]
        conv = sum(1 for j in good if j.conv)
        if self._page() is not None:
            self.show(self.idx)
        self.refresh_strip()
        head = "Saved %d page(s): %d cleaned, %d converted.\n\nSaved in:\n%s" % (len(good), len(good) - conv, conv, "\n".join(self._where[:6]) or self.out_dir)
        self.status.configure(text=head.split("\n")[0])
        if self.jobs and getattr(self.jobs[0], "cover", False) and not self.jobs[0].conv:                 # the run log's one line about the cover (page 1)
            _ce = cc.cover_edge_text((self.jobs[0].report or {}).get("cover_edges"))
            if _ce:
                head += "\n\nCover (page 1) edges: " + _ce + "."
        sections = []                                       # (heading, [lines]); every line is shown in full, nothing is cut off
        try:
            _ss = self._sample_summary()
            if _ss:
                sections.append(_ss)
        except Exception:
            pass
        _g0, _l0 = getattr(self, "_old0", (0, 0))
        _gone_old, _left_old = len(self.saver.old_gone) - _g0, self.saver.old_left[_l0:]
        if _gone_old:
            head += "\n\n%d older copies of another file type were replaced." % _gone_old
        for _cbz, _n in getattr(self, "_cbz_made", None) or []:     # v0.37.39
            head += "\n\nSaved as a comic: %s (%d pages%s)." % (_cbz, _n, ", ComicInfo.xml kept" if cc.cbz_has_info(_cbz) else "")
        if _left_old:
            sections.append(("%d older copies could NOT be removed (open in another program?). The new pages are saved beside them:" % len(_left_old), list(_left_old)))
        if errs:
            sections.append(("%d page(s) could not be saved:" % len(errs), ["%s: %s" % e for e in errs]))
        failed, self._auto_failed = getattr(self, "_auto_failed", []), []
        if failed:
            sections.append(("%d page(s) could not be cleaned; the original was converted instead:" % len(failed), list(failed)))
        left = [j for j in self.jobs if j not in good]
        if left:
            sections.append(("%d page(s) are NOT saved:" % len(left), ["%s - %s" % (j.rel, self.save_status(j)) for j in left[:40]]))
        _gone = [j for j in good if not self._out(j).exists()]         # v0.36.59: every saved page must really be in the output folder
        if _gone:
            sections.append(("%d saved page(s) are NOT in the output folder:" % len(_gone), [str(j.rel) for j in _gone[:20]]))
        elif good:
            head += "\n\nAll %d saved page(s) are in the output folder." % len(good)
        flagged = self.flagged_pending()
        if flagged:
            sections.append((
                "%d saved page(s) were flagged for a check and are outlined in red until you look at them. If you change one, click %s again:" % (len(flagged), FINAL_TEXT),
                ["Page %d: %s - %s" % (k + 1, self.jobs[k].rel.name, self.jobs[k].review) for k in flagged]))
        if flagged and len(self.jobs) == 1:                 # a single page: it was open all along, there is nothing to 'open'
            self._summary_dialog(head, sections, None, warn=bool(errs))
            self.after(200, self._maybe_sheet)
            return
        if flagged:
            question = ("%d page(s) need attention. They are outlined in red along the bottom (hover one to see why). "
                        "Open the first one now?" % len(flagged))
            if self._summary_dialog(head, sections, question):
                self._goto(flagged[0])
                self.refresh_strip()
            else:
                self.after(200, self._maybe_sheet)          # gated: it waits while red pages are left
            return
        if sections:
            self._summary_dialog(head, sections, None, warn=bool(errs))
        else:
            messagebox.showinfo(APP_NAME, head)
        self.after(200, self._maybe_sheet)

    def _summary_dialog(self, head, sections, question=None, warn=False):
        """Show the end-of-batch summary. With a question: Yes / No (True / False); otherwise OK. The list scrolls, the buttons
        never do. If the window cannot be built, the same text goes into a plain message box."""
        try:
            d = BatchSummaryDialog(self, head, sections, question, warn)
            self.wait_window(d)
            return bool(d.result)
        except Exception:
            log_error("summary dialog: " + traceback.format_exc())
            msg = head + "".join("\n\n%s\n%s" % (h, "\n".join("  " + x for x in items)) for h, items in sections)
            if question:
                return bool(messagebox.askyesno(APP_NAME, msg + "\n\n" + question))
            (messagebox.showwarning if warn else messagebox.showinfo)(APP_NAME, msg)
            return False

    def _maybe_sheet(self):
        """After a run: show every saved page, before and after, so a page that went wrong is easy to spot. Not while flagged
        pages still wait for a check (it opens when the last one has been dealt with); the 'Show all pages (A)' button works any time.
        v0.36.36: it opens after ANY finished run (a batch, or a run paged through by hand), comes to the front, and if it cannot open
        the status line says so (it used to fail without a word)."""
        if getattr(self, "_sheet_due", False) and not self.auto_accept and not self.flagged_pending():
            self._sheet_due = False
            try:
                self.open_contact_sheet(ask_done=True)
            except Exception:
                log_error("contact sheet: " + traceback.format_exc())
                self.status.configure(text="The before / after sheet could not be opened. Press A ('%s' in the ... menu) to try again." % SHEET_BUTTON_TEXT.split("  (")[0])

    def _after_flags_cleared(self):
        """The last flagged page of a batch was just dealt with: now the contact sheet may open (see _maybe_sheet)."""
        if getattr(self, "_sheet_due", False) and self._summary_shown and not self.auto_accept and not self.flagged_pending():
            self.after(300, self._maybe_sheet)

    def toggle_fullscreen(self):
        """F11: true full screen (no title bar or task bar) and back."""
        try:
            self.attributes("-fullscreen", not bool(self.attributes("-fullscreen")))
        except Exception:
            pass

    @staticmethod
    def _hotkey(fn, press=False, slide=False):
        """A window-wide shortcut that stands aside when the focused control uses the key itself: a text box or drop-down list always, a
        button for Space (Space presses it), a slider for the arrow / Home / End keys (they move it). Before 0.36.25 Space on a focused
        button also saved the page, and an arrow key on the slider also changed the page."""
        def handler(e):
            w = getattr(e, "widget", None)
            if isinstance(w, _TEXT_OWNERS) or (press and isinstance(w, _PRESS_OWNERS)) or (slide and isinstance(w, _SLIDE_OWNERS)):
                return None
            fn()
        return handler

    def _escape(self):
        """Esc: leave the hand-fix tool that is on; with no tool on, clear the pages picked in the strip (there is no Skip any more, v0.36.71)."""
        for name in self.TOOL_HINTS:
            if getattr(self, name + "_mode", False):
                self._toggle_tool(name)
                return
        self.clear_selection()

    def _set_folder(self, text):
        self._folder_full = text
        self._fit_folder()

    def _fit_folder(self):
        """Fit the folder line to the room it has: a long path is shortened in the middle, never allowed to push the buttons away."""
        text = self._folder_full
        try:                                                     # v0.37.2 (design review: 'the path is cut off against Start over'): measured in
            import tkinter.font as tkfont                        # the label's own font, not guessed at 7 px a letter
            room = int(self.lbl_folder.winfo_width()) - 12
            f_ = tkfont.Font(font=str(self.lbl_folder.cget("font")) or FONT)
            fits = (lambda t: f_.measure(t) <= room) if room > 40 else (lambda t: True)
        except Exception:
            fits = lambda t: True                                # noqa: E731
        keep = len(text)
        while keep > 8 and not fits(text if keep == len(text) else middle_cut(self._folder_full, keep)):
            keep -= 2
        if keep < len(text):
            text = middle_cut(self._folder_full, keep)
        if text != self.lbl_folder.cget("text"):
            self.lbl_folder.configure(text=text)

    def _save_progress_start(self, jobs):
        """v0.37.10 ('for conversion there should be a window pop-out that shows X of ## pages converted and increments as they are saved'):
        a small window over the main one, counting the converted pages as their files are written; it closes by itself when all are."""
        batch = getattr(self, "_conv_batch", None) or []
        if not batch:
            self._conv_seen = set()
        batch += [j for j in jobs if not any(j is b for b in batch)]
        self._conv_batch = batch
        w = getattr(self, "_save_win", None)
        if w is None or not w.winfo_exists():
            w = tk.Toplevel(self)
            w.title("Saving converted pages")
            w.configure(bg=PANEL)
            w.transient(self)
            w.resizable(False, False)
            f = ttk.Frame(w, padding=(18, 14))
            f.pack(fill="both", expand=True)
            self._save_lbl = ttk.Label(f, text="", font=("Segoe UI", 12, "bold"))
            self._save_lbl.pack(anchor="w")
            self._save_bar = ttk.Progressbar(f, length=380, mode="determinate")
            self._save_bar.pack(fill="x", pady=(10, 6))
            self._save_sub = ttk.Label(f, text="", foreground=MUTED)
            self._save_sub.pack(anchor="w")
            row = ttk.Frame(f)                                     # v0.37.13: Pause / Resume and Stop (as a cleaning run has); no Hide - the window is
            row.pack(anchor="e", pady=(10, 0))                     # how you get them
            self._save_pause = ttk.Button(row, text="Pause", width=9, command=self._conv_pause)
            self._save_pause.pack(side="left")
            self._save_btn = ttk.Button(row, text="Stop", style="Stop.TButton", width=8, command=self._conv_stop)
            self._save_btn.pack(side="left", padx=(8, 0))
            w.protocol("WM_DELETE_WINDOW", lambda: None)              # (closed by Stop, or by itself when all are written)
            self._save_win = w
            try:
                self.update_idletasks()
                w.geometry("+%d+%d" % (self.winfo_rootx() + self.winfo_width() // 2 - 210, self.winfo_rooty() + self.winfo_height() // 3))
            except Exception:
                pass
        else:
            w.deiconify()
        self._save_progress_tick()
        self._set_nav()                                                # (v0.37.14: Next / Back greyed while converting)

    def _quick_page(self, job):
        """v0.37.51: a page the saver converts quickly (a JPG that becomes WebP, small files)."""
        return job.conv and (getattr(self, "_fmt_now", None) or self.fmt.get()) == "webp" and str(job.path)[-5:].lower().endswith((".jpg", ".jpeg"))

    def _conv_ahead(self, quick):
        """How many converted pages are handed to the saver at a time."""
        return max(CONV_AHEAD, QUICK_AHEAD * self.saver.n_quick) if quick else CONV_AHEAD

    def _in_conv_batch(self, job):
        b, c = getattr(self, "_conv_batch", None) or [], getattr(self, "_batch_ids", None)
        if c is None or c[0] is not b or c[1] != len(b):
            c = self._batch_ids = (b, len(b), {id(j) for j in b})
        return id(job) in c[2]

    def _conv_pause(self):
        """v0.37.13: Pause - the pages already with the saver finish; the rest wait. You can move to other pages. Resume carries on."""
        self._conv_paused = not getattr(self, "_conv_paused", False)
        self._save_pause.configure(text="Resume" if self._conv_paused else "Pause")
        self.status.configure(text="Converting paused: the pages being written finish, the rest wait. Resume carries on." if self._conv_paused
                              else "Converting goes on.")
        if not self._conv_paused and self._direct_after is None and self._want_save:
            self._direct_after = self.after(50, self._direct_poll)
        self._save_progress_tick()
        self._set_nav()                                                # (v0.37.14: Next / Back back while paused)

    def _conv_stop(self):
        """v0.37.13: Stop - the converted pages not handed to the saver yet are not saved (they stay ticked Convert only, so Convert or Finish
        remaining images saves them later); the ones being written finish."""
        batch = getattr(self, "_conv_batch", None) or []
        held = [j for j, _a in self._want_save if any(j is b for b in batch)]
        self._want_save = [(j, a) for j, a in self._want_save if not any(j is b for b in batch)]
        writing = [j for j in batch if self._saving(j)]
        self._conv_batch, self._conv_paused, self._conv_next_issue = writing, False, None
        self._conv_stopped = len(held)
        self.status.configure(text="Converting stopped: %d page(s) not saved (still ticked Convert only)%s." % (
            len(held), ", %d finishing" % len(writing) if writing else ""))
        self._sync_counts()
        self.refresh_strip()
        w = getattr(self, "_save_win", None)
        self._set_nav()
        if not writing and w is not None:
            self._conv_stopped = None
            self._close_save_win(w)
        else:
            self._save_progress_tick()

    @staticmethod
    def _close_save_win(w):
        try:
            if w is not None and w.winfo_exists():
                w.destroy()
        except tk.TclError:
            pass                                                       # (the program was closed meanwhile)

    def _save_progress_tick(self):
        """Counts the batch's written files; called by _direct_poll after each round of saves."""
        batch = getattr(self, "_conv_batch", None)
        w = getattr(self, "_save_win", None)
        if not batch or w is None or not w.winfo_exists():
            return
        live = [j for j in batch if j in self.jobs]
        done = sum(1 for j in live if self._saved_now(j) and not self._saving(j))
        # v0.37.12 ('The images should move into the big image as they are converted'): the page whose file was just written comes up in the big picture
        seen = getattr(self, "_conv_seen", None)
        if seen is None:
            seen = self._conv_seen = set()
        fresh = [j for j in live if id(j) not in seen and self._saved_now(j) and not self._saving(j)]
        for j in fresh:
            seen.add(id(j))
        if fresh:
            self._conv_last = fresh[-1]
        last = getattr(self, "_conv_last", None)               # v0.37.51: pages come several a second: the newest one, once every FOLLOW_EVERY seconds
        if last is not None and not getattr(self, "_quit_when_saved", False) and not self.auto_accept and not self._busy_now() and (
                done >= len(live) or time.monotonic() >= getattr(self, "_conv_show_at", 0.0)):
            self._conv_last, t0 = None, time.monotonic()
            try:
                self._goto(self.jobs.index(last), follow=True)
            except ValueError:
                pass
            t1 = time.monotonic()
            self._conv_show_at = t1 + max(FOLLOW_EVERY, (t1 - t0) / FOLLOW_SHARE)
        failed = sum(1 for j in live if not self._saving(j) and not self._saved_now(j))
        total = len(live)
        self._save_bar.configure(maximum=max(total, 1), value=done)
        stopped = getattr(self, "_conv_stopped", None)
        if done + failed >= total and stopped is not None:     # (v0.37.13: after Stop - say so, not 'All ... saved')
            self._conv_stopped = None
            self._save_lbl.configure(text="Stopped: %d more page(s) saved, %d not saved" % (done, stopped))
            self.status.configure(text="Converting stopped: %d page(s) not saved - still ticked Convert only (Convert or Clean all "
                                       "saves them later)." % stopped)
            self._save_sub.configure(text="")
            self._save_pause.pack_forget()
            self._save_btn.configure(text="Close", command=w.destroy, style="TButton")
            w.protocol("WM_DELETE_WINDOW", w.destroy)
            self._conv_batch, self._conv_paused = [], False
            self._set_nav()
            self.after(2500, lambda: self._close_save_win(w))
            return
        if done + failed >= total:
            self._save_lbl.configure(text="All %d converted page(s) are saved" % done if not failed else "%d of %d converted pages saved" % (done, total))
            self._save_sub.configure(text=("in %s" % self._out(live[0]).parent) if live and not failed else
                                     ("%d could not be saved - see the status line" % failed if failed else ""))
            self._save_btn.configure(text="Close", command=w.destroy, style="TButton")
            self._save_pause.pack_forget()
            w.protocol("WM_DELETE_WINDOW", w.destroy)
            self._conv_batch, self._conv_paused = [], False
            self._set_nav()                                            # (v0.37.14: Next / Back back)
            nxt, self._conv_next_issue = getattr(self, "_conv_next_issue", None), None
            if not failed:
                self.status.configure(text="All %d converted page(s) are saved as originals in %s." % (done, self._out(live[0]).parent if live else "the output folder"))
            if nxt is not None and not getattr(self, "_quit_when_saved", False):
                self.after(1500, lambda: (not self.auto_accept) and self._goto_next_issue(nxt))   # (v0.37.12: Convert issue - the last page shows a moment, then
                                                                                                  # on to the next issue)
            if not failed:
                self.after(2500, lambda: self._close_save_win(w))
            if getattr(self, "_quit_when_saved", False) and not getattr(self, "_quit_queued", False):
                self._quit_queued = True
                self.after(300, self._quit)
            return
        self._save_lbl.configure(text="%s%d of %d pages %s" % ("Paused - " if getattr(self, "_conv_paused", False) else "", done, total,
                                                               "converted" if all(j.conv for j in live) else "saved"))
        busy = [j for j in live if self._saving(j)]
        self._save_sub.configure(text=("Writing %s ...%s" % (busy[0].rel.name, "   The program closes when all are written."
                                                              if getattr(self, "_quit_when_saved", False) else "")) if busy else "")

    def _quit(self):
        if getattr(self, "_closing", False):                           # (v0.37.10: 'Wait, then quit' can call this once more as the last file lands)
            return
        if not self._finalizing:
            self._stash(self._page())
        lost = self._unfinal()
        if (lost or self.auto_accept) and ask_choice(
                self, APP_TITLE, ("Quit without saving?\n\n%d cleaned page(s) are not saved yet (page %s%s). They are lost if you quit now; hand fixes are remembered for the next time "
                                  "you process these pages.\n\nTo keep them, go back and click More \u25be > %s (at the bottom, beside WHOLE BOOK)." % (
                                      len(lost), ", ".join(str(self.jobs.index(j) + 1) for j in lost[:8]), ", ..." if len(lost) > 8 else "", FINAL_TEXT)) if lost else
                "Quit while pages are being processed?\n\nNothing has been saved yet.",
                [("Quit anyway", "yes"), ("Keep working", "no")], default=1, cancel="no") != "yes":
            return
        writing = sum(1 for j in self.jobs if self._saving(j))           # v0.37.10: pages handed over but not written count too (not only the saver's queue)
        if (writing or self.saver.pending()) and not getattr(self, "_quit_when_saved", False):
            n = max(writing, self.saver.pending())
            ans = ask_choice(self, APP_TITLE, "%d page(s) are still being written to the output folder.\n\nIf you quit now they are NOT saved. "
                                              "Wait, and the program closes by itself when they are written." % n,
                             [("Wait, then quit", "wait"), ("Quit anyway", "yes"), ("Keep working", "no")], default=0, cancel="no")
            if ans == "wait":
                self._quit_when_saved = True
                if getattr(self, "_conv_paused", False):               # v0.37.54: paused, it waited for ever
                    self._conv_pause()
                if not getattr(self, "_conv_batch", None):
                    self._save_progress_start([j for j in self.jobs if self._saving(j)])
                else:
                    self._save_win.deiconify()
                self._save_progress_tick()
                return
            if ans != "yes":
                return
        elif getattr(self, "_quit_when_saved", False) and (writing or self.saver.pending()):
            return
        try:
            was_max = self.state() == "zoomed"
            if was_max:
                self.state("normal")            # remember the restored size, not the maximised one
                self.update_idletasks()
            cc.save_config({"geometry": self.geometry(), "last_pages": self._last_pages,
                            "changes_open": self.assistant.window_open(),
                            "changes_geometry": self.assistant.win.geometry()})
        except Exception:
            pass
        self.cleaner.stop()
        self._closing = True
        try:
            self.destroy()
        except tk.TclError:
            pass                                       # (closed from a timer - 'Wait, then quit': the window is gone, Tk only failed to drop that timer)
        finally:
            if self._work is not None:
                drop_work(self._work, self._work_fh)


class WindowCheck:
    """v0.36.54: `ComicPageCleaner.exe --window-check [folder]` (or `python comic_cleaner_gui.py --window-check`) runs the real window on a real
    screen with eight made-up pages, presses the buttons the stand-in tests only imitate, takes a screenshot at each step and writes report.txt
    (PASS / FAIL / SKIP per step). The made-up pages and the cleaned copies stay in the folder; nothing of yours is touched.
    A step that cannot run says FAIL with the reason, and the check always goes on to the next one."""

    def __init__(self, out_dir=None):
        self.root = Path(out_dir) if out_dir else Path.home() / "ComicPageCleaner_window_check"
        self.root = self.root / time.strftime("check_%Y%m%d_%H%M%S")
        self.shots = self.root / "screenshots"
        self.shots.mkdir(parents=True, exist_ok=True)
        self.rows, self.app, self._n, self._seen = [], None, 0, set()

    @staticmethod
    def make_pages(folder, n=8, odd=5):
        """Eight made-up pages of newsprint (paper tone, noise, lettering blocks); page `odd` is on white paper so the book check has one to find."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(7)
        paths = []
        for k in range(n):
            base = np.array([250, 250, 250] if k == odd else [226, 205, 160], np.float32)
            im = np.clip(base + rng.normal(0, 4, (1000, 700, 3)), 0, 255)
            for r in range(5):
                y, x = 80 + r * 170, 70 + (r % 2) * 40
                im[y:y + 110, x:x + 520] = (70, 90, 150) if r % 2 else (170, 60, 50)
                im[y + 30:y + 40, x + 40:x + 480] = (20, 20, 20)
            pth = folder / ("page_%02d.png" % (k + 1))
            Image.fromarray(im.astype(np.uint8)).save(pth)
            paths.append(pth)
        return paths

    def record(self, name, ok, detail="", shot=True):
        self.rows.append((name, ok, str(detail)))
        if shot:
            self.shot(name)

    def shot(self, name, widget=None):
        """A screenshot of the window (or of one dialog), saved as screenshots/NN_name.png. Not being able to take one is not a failure."""
        try:
            from PIL import ImageGrab
            w = widget or self.app
            w.update_idletasks()
            x, y, wd, ht = w.winfo_rootx(), w.winfo_rooty(), w.winfo_width(), w.winfo_height()
            self._n += 1
            fn = self.shots / ("%02d_%s.png" % (self._n, re.sub(r"[^A-Za-z0-9]+", "_", name)[:40]))
            ImageGrab.grab(bbox=(x, y, x + wd, y + ht)).save(fn)
        except Exception:
            pass

    def pump(self, until, timeout=180.0):
        t0 = time.time()
        while not until():
            if time.time() - t0 > timeout:
                raise TimeoutError("waited %d s" % timeout)
            self.app.update()
            self.watch()
            time.sleep(0.03)

    def poll(self):
        """Looks for new dialogs every 0.2 s, also while a question is waiting for its answer inside _begin()."""
        try:
            self.watch()
            self.app.after(200, self.poll)
        except Exception:
            pass

    def watch(self):
        """Dialogs that pop up by themselves (the end summary) are photographed and closed; the other questions are answered with `_press`."""
        for d in list(self.app.winfo_children()):
            if str(d) in self._seen or not isinstance(d, (BatchSummaryDialog, ChoiceDialog)):
                continue
            self._seen.add(str(d))                       # (v0.37.63: its Tk name, never used twice; by id() a new question could pass for a closed one, and the check hung)
            self.app.after(300, lambda d=d: self._answer(d))

    def _answer(self, d):
        try:
            self.shot("dialog_" + str(d.title())[:20], d)
            if isinstance(d, ChoiceDialog):
                want = getattr(self, "_press", None)
                for b in d.buttons:
                    if want and str(b.cget("text")) == want:
                        self.dialog_buttons = [str(x.cget("text")) for x in d.buttons]
                        b.invoke()
                        return
            d.destroy()
        except Exception:
            try:
                d.destroy()
            except Exception:
                pass

    def step(self, name, fn):
        try:
            res = fn()
            ok, detail = (res if isinstance(res, tuple) else (True, res or ""))
            self.record(name, bool(ok), detail)
        except Exception as e:
            self.record(name, False, "%s: %s" % (type(e).__name__, e))

    def run(self):
        folder = self.root / "pages" / "Book"
        paths = self.make_pages(folder)
        self.out = self.root / "cleaned"
        st = {}

        def opening():
            self.app = App()
            self.app.output_root = str(self.out)
            self.poll()
            self.app.update()
            time.sleep(0.5)
            self.app.update()
            return True, "window %dx%d" % (self.app.winfo_width(), self.app.winfo_height())
        self.step("opening window", opening)
        if self.app is None:
            return self.finish()
        app = self.app

        files = lambda root: sorted(p for p in Path(root).rglob("*") if p.is_file() and p.suffix.lower() in (".webp", ".png", ".jpg"))
        words = lambda: [app._mark(j) for j in app.jobs]

        def load():
            app._begin([str(folder)])
            t0 = time.time()
            self.pump(lambda: time.time() - t0 > 2.0)
            ran = [j for j in app.jobs if j.clean is not None or j.stages or j.report]
            return len(app.jobs) == 8 and not ran and not files(self.out) and set(words()) == {"Waiting"}, "%d pages, %s, %d cleaned, %d files" % (len(app.jobs), sorted(set(words())), len(ran), len(files(self.out)))
        self.step("opening a folder runs nothing", load)

        def question():
            self._press, self.dialog_buttons = "Go back", []
            app.btn_final.invoke()
            return self.dialog_buttons == ["Convert them and finalize", "Go back"] and not files(self.out) and not any(j.conv for j in app.jobs), "buttons: %s" % self.dialog_buttons
        self.step("Finalize with nothing processed asks first", question)

        def process():
            app.btn_conv.invoke()                          # page 1: Convert only
            app.accept_all()                               # (v0.36.84: the run that keeps pages without saving them, still used by Process this page / Process all again)
            self.pump(lambda: not app.auto_accept and not app.saver.pending() and all(j.conv or j.state == "saved" for j in app.jobs))
            t0 = time.time()
            self.pump(lambda: time.time() - t0 > 1.0)
            w = words()
            return w[0] == "Convert" and set(w[1:]) <= {"Cleaned", "Check"} and app.jobs[0].clean is None and not files(self.out), "%s; %d files in the output folder" % (w, len(files(self.out)))
        self.step("Process cleans the rest and saves nothing", process)

        def slider():                                      # v0.36.73: one picture, the original under a slider that starts in the middle
            app.set_view("slider")
            app._goto(1)
            t0 = time.time()
            self.pump(lambda: app.pane_c._split_drawn or time.time() - t0 > 20)
            pc, ok = app.pane_c, True
            ok = ok and pc._split_drawn and app._aligned() is not None and app._aligned().size == pc.img.size
            mid = pc.split
            app.toggle_fix_mode()                          # (on a page shown from its kept copy the tool comes on once the page is ready to edit)
            t0 = time.time()
            self.pump(lambda: app.fix_mode or time.time() - t0 > 30)
            self.pump((lambda t: lambda: time.time() - t > 0.4)(time.time()))
            aside = app.fix_mode and pc.split is None
            app.toggle_fix_mode()
            self.pump((lambda t: lambda: time.time() - t > 0.4)(time.time()))
            back = pc.split == mid
            app.toggle_view()                              # S: side by side
            self.pump((lambda t: lambda: time.time() - t > 0.4)(time.time()))
            side = app.view_mode == "side" and app.pane_o.winfo_ismapped() and not pc._split_drawn
            app.toggle_view()
            self.pump((lambda t: lambda: time.time() - t > 0.4)(time.time()))
            return ok and mid == 0.5 and aside and back and side and app.view_mode == "slider", "slider drawn %s at %s, aside while a tool is on %s, back after %s, side by side %s" % (ok, mid, aside, back, side) 
        self.step("slider view", slider)

        def brushes():                                     # v0.36.74: Pencil (pick, paint, texture) and Eraser on a processed page
            app.toggle_pencil_mode()
            t0 = time.time()
            self.pump(lambda: app.pencil_mode or time.time() - t0 > 30)
            job = app._cur()
            if not app.pencil_mode or job is None:
                return False, "the pencil did not come on"
            n0 = len(job.edits)
            app.pick_colour(0.5, 0.5)
            app.var_tex.set(False)
            app._brush_stroke([(0.45, 0.5), (0.55, 0.5)])
            flat = len(job.edits) == n0 + 1 and job.edits[-1].get("rgb") is not None
            app.var_tex.set(True)
            app._brush_stroke([(0.45, 0.6), (0.55, 0.6)])
            tex = len(job.edits) == n0 + 2 and job.edits[-1].get("src") is not None
            app.toggle_eraser_mode()
            app._brush_stroke([(0.45, 0.7), (0.55, 0.7)])
            era = app.eraser_mode and (len(job.edits) == n0 + 3 and job.edits[-1]["kind"] == "eraser" or app.status.cget("text").startswith(("That is the paper colour", "There are only black lines", "There is next to nothing")))
            shown = bool(app.brush_row.winfo_manager())
            for _ in range(len(job.edits) - n0):
                app.undo_fix()
            app._escape()
            self.pump((lambda t: lambda: time.time() - t > 0.4)(time.time()))
            back = len(job.edits) == n0 and not app.brush_row.winfo_manager()
            return flat and tex and era and shown and back, "flat %s, texture %s, eraser %s, brush line shown %s, all undone and off %s" % (flat, tex, era, shown, back)
        self.step("pencil and eraser", brushes)

        def painted():                                     # v0.36.79: a box tool (Fill white dots) painted with the brush changes the painted pixels only
            job = app._cur()
            if job is None or job.clean is None:
                return False, "no cleaned page on screen"
            col = np.argwhere((job.clean[..., 0].astype(int) - job.clean[..., 2].astype(int) > 60) & (job.clean[..., 1] < 140))
            if len(col) < 2000:
                return False, "no coloured band found on the cleaned page"
            (y0, x0), (y1, x1) = col.min(0), col.max(0)
            H, W = job.clean.shape[:2]
            cy = int(np.median(col[:, 0]))
            row = col[np.abs(col[:, 0] - cy) < 3][:, 1]
            ax, bx = int(np.percentile(row, 30)), int(np.percentile(row, 60))
            y, yb = cy, min(cy + 12, y1 - 3)
            if not (y0 + 3 < y < y1 - 3) or yb <= y:
                return False, "the coloured band is too thin"
            saved, mark0, n0 = job.clean.copy(), app.var_mark.get(), len(job.edits)
            job.clean[y - 2:y + 3, ax - 2:ax + 3] = 255                                      # speck A: under the stroke
            job.clean[yb - 2:yb + 3, bx - 2:bx + 3] = 255                                    # speck B: inside the stroke's box, not under it
            app.pane_c.set_image(Image.fromarray(job.clean))
            app.toggle_dots_mode()
            app.var_mark.set("brush")
            self.pump((lambda t: lambda: time.time() - t > 0.3)(time.time()))
            shown = bool(app.mark_box.winfo_ismapped()) and bool(app.brush_box.winfo_ismapped()) and app.pane_c.brush
            w0 = app.pane_c.brush_w
            app.pane_c.brush_w = 6.0 / W
            app._brush_stroke([(ax / W, y / H), ((bx + 25) / W, y / H), ((bx + 25) / W, (yb + 12) / H)])
            app.pane_c.brush_w = w0
            a_ok = int(job.clean[y, ax].min()) < 230
            b_ok = int(job.clean[yb, bx].min()) > 240
            rec = len(job.edits) == n0 + 1 and job.edits[-1].get("kind") == "whitedots" and bool(job.edits[-1].get("pts"))
            if len(job.edits) > n0:
                app.undo_fix()
            app.var_mark.set(mark0)
            app._escape()
            job.clean = saved
            app.pane_c.set_image(Image.fromarray(job.clean))
            self.pump((lambda t: lambda: time.time() - t > 0.3)(time.time()))
            back = len(job.edits) == n0 and not app.brush_row.winfo_manager()
            return shown and a_ok and b_ok and rec and back, ("Mark with / brush shown %s, speck under the stroke filled %s, speck beside it kept %s, "
                                                              "stroke recorded %s, undone and off %s" % (shown, a_ok, b_ok, rec, back))
        self.step("box tool painted with the brush", painted)

        def pen_mark():                                    # v0.37.37: Repair > Pen / pencil (K): a box round a drawn line takes it, the art round it stays
            job = app._cur()
            if job is None or job.clean is None:
                return False, "no cleaned page on screen"
            H, W = job.clean.shape[:2]
            saved, n0 = job.clean.copy(), len(job.edits)
            x0, y0, x1, y1 = int(W * 0.30), int(H * 0.40), int(W * 0.55), int(H * 0.52)
            patch = np.empty((y1 - y0 + 40, x1 - x0 + 40, 3), np.uint8)
            patch[:] = (200, 70, 50)                                                        # a flat printed colour ...
            job.clean[y0 - 20:y1 + 20, x0 - 20:x1 + 20] = patch
            pts = np.array([[x0 + 20 + (x1 - x0 - 40) * t, (y0 + y1) / 2 + (y1 - y0) * 0.3 * math.sin(8 * t)] for t in np.linspace(0, 1, 80)], np.int32)
            cv2.polylines(job.clean, [pts.reshape(-1, 1, 2)], False, (80, 60, 70), max(3, int(W * 0.004)), cv2.LINE_AA)   # ... with a pen line on it
            app.pane_c.set_image(Image.fromarray(job.clean))
            app.toggle_pen_mode()
            app.var_mark.set("box")
            self.pump((lambda t: lambda: time.time() - t > 0.3)(time.time()))
            subs = [str(b.cget("text")) for b in app.sub_btns]
            listed = any(t.startswith("Pen / pencil") and "(K)" in t for t in subs) and "Typing..." in subs and len(subs) == 4
            app._set_box(x0 / W, y0 / H, x1 / W, y1 / H)
            reg = job.clean[y0:y1, x0:x1].astype(int)
            gone = int(np.abs(reg - np.array([200, 70, 50])).max(axis=2).max()) < 45
            rec = len(job.edits) == n0 + 1 and job.edits[-1].get("kind") == "pen"
            if len(job.edits) > n0:
                app.undo_fix()
            app._escape()
            job.clean = saved
            app.pane_c.set_image(Image.fromarray(job.clean))
            self.pump((lambda t: lambda: time.time() - t > 0.3)(time.time()))
            back = len(job.edits) == n0 and not app.pen_mode
            return listed and gone and rec and back, ("in Repair's row %s (%s), pen line gone %s, recorded %s, undone and off %s"
                                                      % (listed, ", ".join(subs), gone, rec, back))
        self.step("Repair > Pen / pencil (K): a box takes a pen line", pen_mark)

        def typing():                                      # v0.37.47: Repair > Typing: a box in its window finds the letters, Remove cleans the page without them, Z brings them back
            job = app._cur()
            if job is None or job.orig is None:
                return False, "no cleaned page on screen"
            i0 = app.idx
            H, W = job.orig.shape[:2]
            keep_o, keep_f = job.orig, job._f
            b = (0.1, 0.42, 0.95, 0.55)
            page = job.orig.copy()
            cv2.putText(page, "Scanned by A. Library", (int(W * 0.14), int(H * 0.5)), cv2.FONT_HERSHEY_SIMPLEX, W / 700.0, (125, 125, 125), max(2, int(W / 260)), cv2.LINE_AA)
            job.orig, job._f = page, page.astype(np.float32) / 255.0
            ready = lambda: app.idx == i0 and job.done.is_set() and job.done_sig == job.want_sig and app._cur() is job and app.pane_c.img is not None and not app.lbl_busy.winfo_ismapped()
            try:
                app.pick_sub("typing")
                self.pump((lambda t: lambda: time.time() - t > 0.6)(time.time()))
                d = next((w_ for w_ in app.winfo_children() if isinstance(w_, TypingDialog)), None)
                if d is None:
                    return False, "the window did not open"
                off = str(d.btn_go.cget("state")) == "disabled"
                s, x, y = d._place()
                ev = lambda fx, fy: type("E", (), {"x": x + fx * W * s, "y": y + fy * H * s})()
                d._down(ev(b[0], b[1])); d._move(ev(b[2], b[3])); d._up(ev(b[2], b[3]))
                self.shot("Remove typing - the letters found are red", d)
                n = sum(r_[3]["letters"] for r_ in d.boxes)
                d.btn_go.invoke()
                closed = not d.winfo_exists()
                self.pump(ready, 120)
                self.pump((lambda t: lambda: time.time() - t > 0.5)(time.time()))
                rep = dict(job.report or {})
                took = rep.get("typing_letters", 0) >= 14 and "untype" in job.overrides and "typing" in str(rep.get("notes", ""))
                app.undo_fix()
                self.pump((lambda t: lambda: time.time() - t > 0.3)(time.time()))
                self.pump(ready, 120)
                self.pump((lambda t: lambda: time.time() - t > 0.5)(time.time()))
                back = "untype" not in job.overrides and not (job.report or {}).get("typing_letters")
                app.remove_ia()                                   # not an Internet Archive page: nothing may change
                none = "untype" not in job.overrides and "No Internet Archive" in str(app.status.cget("text"))
            finally:
                job.orig, job._f = keep_o, keep_f
                job.done_sig = None                               # (same settings, another picture: without this it would not be cleaned again)
                job.done.clear()
                app.reprocess_current()
                self.pump(ready, 120)
                self.pump((lambda t: lambda: time.time() - t > 0.5)(time.time()))
            return off and n >= 14 and closed and took and back and none, (
                "Remove off with nothing marked %s, %d letters found, window closed %s, taken off and noted %s, Z brings them back %s, no Internet Archive page - nothing changed %s"
                % (off, n, closed, took, back, none))
        self.step("Repair > Typing: a box finds the letters, Remove takes them, Undo brings them back", typing)

        def damage():                                      # v0.37.41: Page > Find damage (F) finds a pen line on its own; Fix ticked takes it
            job = app._cur()
            if job is None or job.clean is None:
                return False, "no cleaned page on screen"
            H, W = job.clean.shape[:2]
            saved, n0 = job.clean.copy(), len(job.edits)
            x0, y0, x1, y1 = int(W * 0.25), int(H * 0.35), int(W * 0.75), int(H * 0.65)
            job.clean[y0:y1, x0:x1] = (200, 70, 50)
            pts = np.array([[x0 + (x1 - x0) * (0.3 + 0.4 * t), (y0 + y1) / 2 + (y1 - y0) * 0.12 * math.sin(8 * t)] for t in np.linspace(0, 1, 80)], np.int32)
            cv2.polylines(job.clean, [pts.reshape(-1, 1, 2)], False, (80, 60, 70), max(3, int(W * 0.004)), cv2.LINE_AA)
            app.pane_c.set_image(Image.fromarray(job.clean))
            d = app.find_damage()
            self.pump((lambda t: lambda: time.time() - t > 0.4)(time.time()))
            found = d is not None and len(d.rows) >= 1
            if d is not None:
                d._ok()
            reg = job.clean[y0 + 5:y1 - 5, x0 + 5:x1 - 5].astype(int)
            gone = int(np.abs(reg - np.array([200, 70, 50])).max(axis=2).max()) < 45
            rec = len(job.edits) > n0 and job.edits[-1].get("kind") == "pen" and job.edits[-1].get("found")
            while len(job.edits) > n0:
                app.undo_fix()
            job.clean = saved
            app.pane_c.set_image(Image.fromarray(job.clean))
            self.pump((lambda t: lambda: time.time() - t > 0.3)(time.time()))
            return found and gone and rec and len(job.edits) == n0, ("found %s, fixed %s, recorded %s, undone %s"
                                                                       % (found, gone, rec, len(job.edits) == n0))
        self.step("Page > Find damage (F): a pen line found and fixed", damage)

        def groups():                                      # v0.36.83: the six groups, free-form (a fence, not a stencil), Strength, Contrast / light
            job = app._cur()
            if job is None or job.clean is None:
                return False, "no cleaned page on screen"
            col = np.argwhere((job.clean[..., 0].astype(int) - job.clean[..., 2].astype(int) > 60) & (job.clean[..., 1] < 140))
            if len(col) < 2000:
                return False, "no coloured band found on the cleaned page"
            H, W = job.clean.shape[:2]
            cy = int(np.median(col[:, 0]))
            row_ = col[np.abs(col[:, 0] - cy) < 3][:, 1]
            cx = int(np.percentile(row_, 40))
            saved, mark0, n0 = job.clean.copy(), app.var_mark.get(), len(job.edits)
            cy += max(6, int(round(0.012 * H)))                                         # (off the band's middle line, in flat colour)
            job.clean[cy - 1:cy + 2, cx - 1:cx + 2] = (240, 240, 240)                    # a light speck of dust inside the outline ...
            ox = cx + max(10, int(round(0.016 * H)))
            job.clean[cy - 1:cy + 2, ox - 1:ox + 2] = (240, 240, 240)                    # ... and one beside it: outside the outline, inside the box round it
            app.pane_c.set_image(Image.fromarray(job.clean))
            app.pick_group("clean")
            self.pump((lambda t: lambda: time.time() - t > 0.3)(time.time()))
            grp = app._cur_tool() is not None and TOOL_GROUP.get(app._cur_tool()) == "clean" and app.var_group.get() == "clean"
            subs = bool(app.brush_row.winfo_manager()) and len(app.sub_btns) == len(GROUP_TOOLS["clean"]) == 4   # (v0.36.98: Stain, Spots, Eraser; v0.37.60: Remove tint)
            app.pick_sub("specks")
            app.var_mark.set("fill")                                                    # v0.37.27: Fill area (was Free-form)
            self.pump((lambda t: lambda: time.time() - t > 0.3)(time.time()))
            lasso_on = app.pane_c.fill and app._cur_tool() == "specks" and app.lbl_size_name.cget("text") == "Colour match"
            d = max(6, int(round(0.010 * H)))                                           # a black ring drawn round the first speck: the area to click in
            cv2.rectangle(job.clean, (cx - d, cy - d), (cx + d, cy + d), (10, 10, 10), 2)
            app._fill_done((cx + d // 2) / W, (cy - d // 2) / H)
            e_ = job.edits[-1] if len(job.edits) > n0 else {}
            fixed = e_.get("kind") == "spots" and bool(e_.get("poly")) and int(job.clean[cy, cx].min()) < 150      # (v0.36.98: Spots records 'spots')
            fence = int(job.clean[cy, ox].min()) >= 225
            app.pick_sub("specks")
            p0 = app._pct_of("specks")
            app.step_strength(1)
            strength = app._pct_of("specks") == p0 + 10 and app.lbl_str_val.cget("text") == "%d%%" % (p0 + 10)
            app.step_strength(-1)
            app.pick_group("colour")
            app.pick_sub("tone")
            self.pump((lambda t: lambda: time.time() - t > 0.3)(time.time()))
            tone_shown = bool(app.tone_box.winfo_manager()) and len(app.sub_btns) == 6

            def in_card():                                 # v0.37.1: every control shown in the FIX TOOLS card lies inside it, at its full size
                c_ = app._bar2
                c_.update_idletasks()
                r_, out_ = c_.winfo_rootx() + c_.winfo_width(), []
                todo_ = list(c_.winfo_children())
                while todo_:
                    w_ = todo_.pop()
                    if not w_.winfo_ismapped():
                        continue
                    todo_.extend(w_.winfo_children())
                    if w_.winfo_rootx() + w_.winfo_width() > r_ + 1 or (w_.winfo_class() in ("TButton", "TRadiobutton", "TCheckbutton") and w_.winfo_width() < w_.winfo_reqwidth() - 2):
                        out_.append(w_.winfo_class() + ":" + str(w_.cget("text") if "text" in w_.keys() else "")[:20])
                return out_
            card_out = in_card()
            app.pick_sub("pencil")
            self.pump((lambda t: lambda: time.time() - t > 0.3)(time.time()))
            card_out += in_card() if app.pencil_box.winfo_ismapped() else ["the pencil's controls not shown"]
            app.update_idletasks()
            if app._ltools.winfo_reqwidth() > 360:                          # v0.37.27: the tall card stays narrow with a tool's own controls shown
                card_out.append("tools column %d px wide with Add colour on" % app._ltools.winfo_reqwidth())
            app.pick_sub("tone")
            self.pump((lambda t: lambda: time.time() - t > 0.3)(time.time()))
            c0 = dict(app._tone)
            app.step_tone("contrast", 1)
            app.step_tone("light", 1)
            n1 = len(job.edits)
            app.tone_marked(whole=True)
            tone = len(job.edits) == n1 + 1 and job.edits[-1].get("kind") == "tone" and job.edits[-1].get("whole") is True
            self.shot("new toolbar - Colour, Contrast and light on")
            app._tone.update(c0)
            # v0.37.60: Remove tint: its colour box is shown inside the card, a colour takes effect, Put back returns the page
            app.pick_group("clean")
            app.pick_sub("tint")
            if not app.tint_mode:
                card_out.append("Remove tint did not come on")
            self.pump((lambda t: lambda: time.time() - t > 0.3)(time.time()))
            card_out += in_card() if app.tint_box.winfo_ismapped() else ["Remove tint's colour box not shown"]
            if app._ltools.winfo_reqwidth() > 360:
                card_out.append("tools column %d px wide with Remove tint on" % app._ltools.winfo_reqwidth())
            t0_, was_ = (app.tint_rgb, app.var_tint_strong.get(), app.var_tint_back.get()), job.clean.copy()
            app.tint_rgb = tuple(int(v) for v in cc.pick_colour(job.clean, (0.5, 0.04))[:3])      # (v0.37.67: the page's own cream: chosen itself, it goes to neutral)
            app.var_tint_strong.set(False)
            app.var_tint_back.set(False)
            app._show_tint()
            app.tint_marked(None)
            took_ = job.edits[-1].get("kind") == "untint" and bool((job.clean != was_).any())
            self.shot("new toolbar - Clean, Remove tint on")
            # v0.37.61: the slider changes that fix, Undo and Redo, and the fix clicked in the list
            if app.tint_mode and app._live_ok() is not None and app.lbl_live.winfo_manager():
                card_out += in_card()
                full_, n_ = job.clean.copy(), len(job.edits)
                app.var_pct.set(40)
                app._strength_moved()
                self.pump(lambda: app._live_id is None)
                half_ = job.clean.copy()
                app.undo_fix()
                gone_ = np.array_equal(job.clean, was_)
                app.focus_force()
                app.ent_tint.focus_force()
                self.pump((lambda t: lambda: time.time() - t > 0.2)(time.time()))
                app.pane_c._keys_back()                            # (as a click on the page does: the keys leave the Hex box)
                self.pump((lambda t: lambda: time.time() - t > 0.2)(time.time()))
                app.event_generate("<Control-y>")
                self.pump((lambda t: lambda: time.time() - t > 0.3)(time.time()))
                app.box_action("pick", job.edits[-1].get("id"))
                line_ = next((x for x in app.assistant.m_items if x.get("picked")), None)
                shown_ = app.pane_c.mark_edit is job.edits[-1] and line_ is not None and line_["tune"][1] == "40%" and line_["w_line"].winfo_exists()
                self.shot("new toolbar - a fix clicked in the list")
                app.box_action("pick", job.edits[-1].get("id"))
                fine_ = (not np.array_equal(half_, full_), gone_, np.array_equal(job.clean, half_) and len(job.edits) == n_, shown_)
                if not all(fine_):
                    card_out.append("the slider changed the last fix %s, Undo %s, Ctrl + Y %s, clicked in the list %s" % fine_)
                app._pct["tint"] = 100
                app._sync_tools()
            else:
                card_out.append("no 'changes the last fix' after a fix")
            app.var_tint_back.set(True)
            app.tint_marked(None)
            if not took_ or not np.array_equal(job.clean, was_):
                card_out.append("Remove tint took out %s, Put back returned the page %s" % (took_, np.array_equal(job.clean, was_)))
            app.tint_rgb = t0_[0]
            app.var_tint_strong.set(t0_[1])
            app.var_tint_back.set(t0_[2])
            app.var_tint_hex.set("")
            app._show_tint()
            for _ in range(len(job.edits) - n0):
                app.undo_fix()
            app.var_mark.set(mark0)
            app._escape()
            job.clean = saved
            app.pane_c.set_image(Image.fromarray(job.clean))
            self.pump((lambda t: lambda: time.time() - t > 0.3)(time.time()))
            back = len(job.edits) == n0 and not app.brush_row.winfo_manager() and app.var_group.get() == ""
            ok = grp and subs and lasso_on and fixed and fence and strength and tone_shown and tone and back and not card_out
            return ok, ("group on %s, its tools shown %s, free-form on %s, speck inside the outline removed %s, speck outside left %s, Strength step %s, "
                        "Contrast / light shown %s and applied %s, all undone and off %s; outside the tools card or cut: %s"
                        % (grp, subs, lasso_on, fixed, fence, strength, tone_shown, tone, back, card_out or "none"))
        self.step("toolbar groups, free-form, strength, contrast", groups)

        def line():                                        # v0.36.95: the construction line - CLEANED | Back | picture | Next | TO DO | COMPLETED
            if len(app.jobs) < 4:
                return False, "fewer than 4 pages open"
            pause = lambda s_: self.pump((lambda t: lambda: time.time() - t > s_)(time.time()))
            app.refresh_strip(); pause(0.6)
            todo, cleaned, done = app._line_parts()
            idx = app.idx
            every = sorted(todo + cleaned + done + ([idx] if idx not in done + todo else [])) == list(range(len(app.jobs)))
            slots = review_order(cleaned, idx)[:REVIEW_SLOTS]     # v0.37.23: QUEUE shows the first screenful, NEEDS REVIEW 4 slots
            nrev = len(app.belt_done.shown)                       # (v0.37.28: under QUEUE, as many slots as the height holds)
            shown = (app.belt_todo.shown == todo[:len(app.belt_todo.shown)] and (len(app.belt_todo.shown) > 0) == bool(todo)
                     and app.belt_done.shown == slots[:nrev] and (nrev > 0) == bool(slots) and app.lbl_comp.cget("text") == str(len(done)))
            x = lambda w: w.winfo_rootx()
            y = lambda w: w.winfo_rooty()
            order = (x(app.belt_todo) < x(app._bar2) < x(app._centre) < x(app._details) < x(app.comp_box)   # v0.37.23 layout
                     and abs(x(app.belt_done) - x(app.belt_todo)) < 10 and y(app.belt_todo) < y(app.belt_done)                  # (v0.37.28: QUEUE over NEEDS REVIEW)
                     and y(app._centre) < y(app._acts) < y(app._todo_row) < y(app._page_card))                                 # (picture, its buttons, TO DO's, THIS PAGE)
            right = app.winfo_rootx() + app.winfo_width()
            inside = all(w.winfo_ismapped() and x(w) + w.winfo_width() <= right + 2
                         for w in (app.belt_done, app.belt_todo, app.comp_box, app._acts, app._todo_row) + tuple(app._acts.winfo_children()) + tuple(app._todo_row.winfo_children())
                         if w.winfo_manager())
            self.shot("construction line")
            opened = True
            if slots:                                      # a click on a NEEDS REVIEW page opens it; its slot is refilled
                k = slots[0]
                c = app.belt_done.canvas
                bb = c.bbox("b%d" % k)
                if bb:
                    c.event_generate("<Button-1>", x=int((bb[0] + bb[2]) / 2 - c.canvasx(0)), y=int((bb[1] + bb[3]) / 2))
                    self.pump(lambda: app.idx == k, 30)
                app.refresh_strip(); pause(0.4)
                opened = app.idx == k and k not in app.belt_done.shown and len(app.belt_done.shown) == min(nrev, len(cleaned) - 1 + (idx in cleaned))
                app._goto(idx); pause(0.4)
            return (every and shown and order and inside and opened,
                    "each page in one place %s; QUEUE %s, NEEDS REVIEW %s of %s, COMPLETED %s (%s); left to right in order %s; inside the window %s; a click on a review page opened it and refilled its slot %s" % (
                        every, todo[:6], slots, len(cleaned), len(done), shown, order, inside, opened))
        self.step("layout: QUEUE over NEEDS REVIEW | tools | picture, buttons, THIS PAGE | step list | COMPLETED", line)

        def toolbar():
            app.toggle_tools_section(True)                 # (v0.36.85: the tools can be folded away)
            self.pump((lambda t: lambda: time.time() - t > 0.4)(time.time()))
            bad = []
            right = app.winfo_rootx() + app.winfo_width()
            for nm in ("btn_back", "btn_next", "btn_accept", "btn_all", "btn_more", "btn_conv", "btn_one", "comp_box", "belt_todo", "belt_done", "btn_view_slider", "btn_view_side", "btn_restart", "btn_review",
                       "rb_brush", "rb_box", "rb_lasso", "btn_str_minus", "btn_str_plus", "btn_size_minus", "btn_size_plus", "btn_undo", "btn_redo", "btn_full", "btn_peek", "btn_why",
                       "grp_clean", "grp_repair", "grp_colour", "grp_letter", "grp_shape", "grp_revert"):     # (v0.36.83: the new toolbar; v0.37.36: Page type,
                w = getattr(app, nm, None) if not nm.startswith("grp_") else app.group_btns.get(nm[4:])   # Match, Enrich and Test sample are in Page)
                if w is None:
                    continue
                p_, hidden_ = w.master, False                  # v0.37.36: a line of the tools card that does not apply is hidden on purpose
                while p_ is not None and p_ is not app:
                    if not p_.winfo_manager():
                        hidden_ = True
                        break
                    p_ = p_.master
                if hidden_:
                    continue
                try:
                    if w.winfo_manager() and (not w.winfo_ismapped() or w.winfo_rootx() + w.winfo_width() > right + 2 or w.winfo_width() < w.winfo_reqwidth() - 2):
                        bad.append(nm)
                except Exception:
                    pass
            return not bad, ("cut off or hidden: %s" % bad) if bad else "all buttons inside the window"
        self.step("toolbar fits the window", toolbar)

        def fold():                                        # v0.37.22: no fold any more - the tools stay open; F does not hide them
            app._goto(1)
            self.pump(lambda: app.pane_c.img is not None, 60)
            pause = lambda s_: self.pump((lambda t: lambda: time.time() - t > s_)(time.time()))
            h_open = app.pane_c.winfo_height()
            app.event_generate("<KeyPress-f>"); pause(0.5)
            shown = app._bar2.winfo_ismapped() and app.tools_open
            app.toggle_specks_mode()
            self.pump(lambda: app.specks_mode, 30); pause(0.6)
            row = app.brush_row.winfo_ismapped()
            app._tools_off(); pause(0.3)
            st["fold"] = (h_open, 0)
            return (shown and row, "after F the tools are still shown %s; a tool's own row shows %s" % (shown, row))
        self.step("fix tools always open (no Hide / F)", fold)

        def move_and_keepcol():                            # v0.37.29: Move (H) pans with a tool chosen; Keep colour's Fill area on a blackened area
            pause = lambda s_: self.pump((lambda t: lambda: time.time() - t > s_)(time.time()))
            job = app._cur()
            if job is None or job.clean is None:
                app.toggle_specks_mode()
                self.pump(lambda: app._cur() is not None and app._cur().clean is not None, 60)
                job = app._cur()
            if job is None or job.clean is None:
                return False, "no cleaned page on screen"
            app.pick_group("colour"); app.pick_sub("keepcol")
            self.pump(lambda: app._cur_tool() == "keepcol", 60)        # (a saved page is made ready for the tools first)
            job = app._cur()
            app.var_mark.set("box"); pause(0.3)
            pc = app.pane_c
            pc.step_zoom(1, pc.winfo_width() // 2, pc.winfo_height() // 2); pause(0.3)
            app.toggle_move(); pause(0.4)                    # (what H does; key presses do not reach a window without focus here)
            moving = app.var_mark.get() == "move" and app._cur_tool() == "keepcol" and not pc.fix_mode and app.rb_move.instate(["selected"])
            n0, cx0 = len(job.edits), pc.view["cx"]
            ev = lambda x_, y_: type("E", (), {"x": x_, "y": y_})()
            x0_, y0_ = pc.winfo_width() // 2, pc.winfo_height() // 2
            pc._press(ev(x0_, y0_)); pc._move(ev(x0_ - 60, y0_)); pc._move(ev(x0_ - 120, y0_)); pc._release(ev(x0_ - 120, y0_)); pause(0.3)
            panned = pc.view["cx"] > cx0 and len(job.edits) == n0
            app.toggle_move(); pause(0.4)
            back = app.var_mark.get() == "box" and pc.fix_mode
            H_, W_ = job.clean.shape[:2]                     # a blackened jacket inside a black outline, and the picture it had before Deep black ink
            y0, y1, x0, x1 = int(0.30 * H_), int(0.45 * H_), int(0.25 * W_), int(0.75 * W_)
            saved_c, saved_k = job.clean.copy(), getattr(job, "keepcol", None)
            kc = job.clean.copy()
            kc[y0:y1, x0:x1] = (40, 51, 113)
            job.clean[y0:y1, x0:x1] = (20, 21, 28)
            for img_ in (kc, job.clean):
                cv2.rectangle(img_, (x0 - 3, y0 - 3), (x1 + 3, y1 + 3), (5, 5, 5), 3)
            job.keepcol = kc
            app.pane_c.set_image(Image.fromarray(job.clean))
            app.var_mark.set("fill"); pause(0.3)
            app._fill_done(0.5, (y0 + y1) / 2.0 / H_)
            e_ = job.edits[-1] if len(job.edits) > n0 else {}
            got = job.clean[(y0 + y1) // 2, W_ // 2]
            restored = e_.get("kind") == "keepcol" and bool(e_.get("poly")) and int(got[2]) > 90
            outside = int(job.clean[max(y0 - 20, 0), W_ // 2].astype(int).sum()) == int(saved_c[max(y0 - 20, 0), W_ // 2].astype(int).sum())
            for _ in range(len(job.edits) - n0):
                app.undo_fix()
            job.clean, job.keepcol = saved_c, saved_k
            app.pane_c.set_image(Image.fromarray(job.clean))
            app.var_mark.set("box"); app._tools_off(); pause(0.3)
            return (moving and panned and back and restored and outside,
                    "H: Move on with Keep colour still chosen %s; a drag moved the picture and changed nothing %s; H again back to Box %s; "
                    "Fill area on a blackened jacket gave its colour back %s (now %s), outside it unchanged %s" % (moving, panned, back, restored, tuple(int(v) for v in got), outside))
        self.step("Move (H) pans with a tool chosen; Keep colour Fill area", move_and_keepcol)

        def look_and_slots():                              # v0.37.42: the Move button over the picture; THIS PAGE's buttons keep their place
            job = app._cur()
            if job is None or job.clean is None:
                return False, "no cleaned page on screen"
            pause = lambda s_: self.pump((lambda t: lambda: time.time() - t > s_)(time.time()))
            app._tools_off(); app.var_mark.set("box"); pause(0.3)
            shown = bool(app.btn_look.winfo_ismapped())
            pc = app.pane_c
            pc.step_zoom(1, pc.winfo_width() // 2, pc.winfo_height() // 2); pause(0.3)
            app.btn_look.invoke(); pause(0.3)
            on = app.var_mark.get() == "move" and app.var_look.get() and not pc.fix_mode
            n0, cx0 = len(job.edits), pc.view["cx"]
            ev = lambda x_, y_: type("E", (), {"x": x_, "y": y_})()
            x0_, y0_ = int(pc.winfo_width() * 0.35), pc.winfo_height() // 2     # (away from the Slider view's divider in the middle)
            pc._press(ev(x0_, y0_)); pc._move(ev(x0_ - 80, y0_)); pc._release(ev(x0_ - 80, y0_)); pause(0.3)
            panned = pc.view["cx"] > cx0 and len(job.edits) == n0
            app.toggle_fix_mode(); pause(0.3)
            tool_ends = app.var_mark.get() != "move" and not app.var_look.get() and app.fix_mode and pc.fix_mode
            app._tools_off(); app.var_mark.set("box"); pause(0.3)
            pos = lambda w_: (w_.winfo_rootx(), w_.winfo_rooty()) if w_.winfo_ismapped() else None
            app._acts._wrap_key = None
            app._place_acts(); pause(0.3)
            slot1 = (app._acts.grid_slaves(row=0, column=1) or [None])[0]
            a_page, a_slot = pos(app.btn_conv), (pos(slot1) if slot1 is not None else None)
            dbg0 = "normal widths %s; " % [w_.winfo_width() for w_ in (app.lbl_row_page, app.btn_one, app.btn_conv)]
            t_one, t_conv = str(app.btn_one.cget("text")), str(app.btn_conv.cget("text"))
            app.btn_one.configure(text="Clean 12 pages"); app.btn_conv.configure(text="Convert only (12)")
            app._acts._wrap_key = None
            app._place_acts(); pause(0.3)
            b_page = pos(app.btn_conv)
            review = [app.lbl_row_page, app.btn_reclean, app.btn_original]   # (what a page waiting for an OK shows)
            every = (app.lbl_row_page, app.btn_accept, app.btn_conv, app.btn_one, app.btn_reclean, app.btn_original,
                     app.lbl_acts_run) + tuple(app._slot_gap)
            app._acts._wrap_key = None
            app._wrap_into(app._acts, every, review); pause(0.3)
            c_page, c_re = pos(app.btn_original), pos(app.btn_reclean)    # (v0.37.55: Re-clean where it is on every cleaned page, Original in Convert only's slot)
            dbg = "review widths %s grid %s; " % ([w_.winfo_width() for w_ in review], [w_.grid_info().get("column") for w_ in review])
            app.btn_one.configure(text=t_one); app.btn_conv.configure(text=t_conv)
            app._acts._wrap_key = None
            app._place_acts(); pause(0.3)
            near = lambda p, q: p is not None and q is not None and p[0] == q[0] and abs(p[1] - q[1]) <= 6   # (a tick box is lower than a button: centred in its row)
            steady = near(a_page, b_page) and near(a_page, c_page) and c_re == a_slot
            return (shown and on and panned and tool_ends and steady,
                    "Move over the picture %s; on with no tool, the view pans %s and nothing changes %s; a tool picked ends it %s; THIS PAGE: the second button at %s / "
                    "%s with longer words / %s on a page to review, Re-clean where the first button was %s %s" % (shown, on, panned, tool_ends, a_page, b_page, c_page,
                                                                                                        c_re == a_slot, ("" if steady else dbg0 + dbg)))
        self.step("Move button over the picture; THIS PAGE buttons keep their place", look_and_slots)

        def why_and_similar():                             # v0.37.31: Why? lists the steps that changed a spot; Apply to similar pages opens with the book's pages
            pause = lambda s_: self.pump((lambda t: lambda: time.time() - t > s_)(time.time()))
            job = app._cur()
            if job is None or job.clean is None:
                return False, "no cleaned page on screen"
            app.toggle_why(); pause(0.4)
            on = app.why_mode and app.pane_c.fix_mode and app.pane_c.fill and app.var_why.get()
            app._fill_done(0.5, 0.5); pause(0.5)
            pops = [w for w in app.winfo_children() if isinstance(w, WhyPopup)]
            listed = bool(pops) and (bool(pops[0].steps) or not getattr(job, "trace", None))
            names = [d["step"] for d in pops[0].steps] if pops else []
            for w in pops:
                w.destroy()
            app.toggle_why(); pause(0.3)
            off = not app.why_mode and not app.pane_c.fix_mode
            n0 = len(job.edits)
            ok_ = app.apply_geometry([{"kind": "trim", "frac": [0.02, 0.0, 0.0, 0.0], "keep": False}])
            pause(0.4)
            d = app.apply_to_similar()
            pause(0.6)
            rows = len(d.rows) if d is not None else -1
            others = len([j for j in app.jobs if j is not job and not j.conv and j.state != "skipped"])
            if d is not None:
                d.destroy()
            for _ in range(len(job.edits) - n0):
                app.undo_fix()
            pause(0.4)
            return (on and listed and off and ok_ and rows == others and len(job.edits) == n0,
                    "Why? on (click asks) %s; the spot's steps listed %s %s; off again %s; Apply + similar pages: the dialog lists the book's "
                    "%d other page(s) (%d); trim undone %s" % (on, listed, names[:4], off, others, rows, len(job.edits) == n0))
        self.step("Why? (Y) lists what changed a spot; Apply to similar pages", why_and_similar)

        def belt_size():                                   # v0.37.23: NEEDS REVIEW - at most 4 slots of one size, in one row; the picture keeps its height
            h_pic = st.get("fold", (0, 0))[0]
            app.refresh_strip()
            self.pump((lambda t: lambda: time.time() - t > 0.5)(time.time()))
            c = app.belt_done.canvas
            boxes = [c.bbox("b%d" % k) for k in app.belt_done.shown]
            hs = [bb[3] - bb[1] for bb in boxes if bb]
            tops_ = [bb[1] for bb in boxes if bb]
            lefts_ = [bb[0] for bb in boxes if bb]
            row = not lefts_ or (max(lefts_) - min(lefts_) <= 12 and tops_ == sorted(tops_))      # (v0.37.28: one above the other, under QUEUE)
            inside = all(bb[2] <= c.winfo_width() + 2 and bb[3] <= c.winfo_height() + 2 for bb in boxes if bb)
            ok = len(app.belt_done.shown) <= REVIEW_SLOTS and row and inside and (max(hs) - min(hs) <= 40 if hs else True)
            return (ok and h_pic >= 420, "NEEDS REVIEW %d pages, heights %s, one column %s, inside %s; the picture %d px tall" % (len(hs), hs, row, inside, h_pic))
        self.step("NEEDS REVIEW: at most 4 slots, one above the other", belt_size)

        def merged():                                      # v0.36.96: one list of every step; a click on a box takes a step off and puts it back
            pause = lambda s_: self.pump((lambda t: lambda: time.time() - t > s_)(time.time()))
            job = app._page()
            if job is None or job.state != "saved":
                app.process_one()
                self.pump(lambda: app._page() is not None and app._page().state == "saved" and app._page().done.is_set(), 120)
                job = app._page()
            pause(0.8)
            w = app.assistant
            w.m_fold("unused", True); pause(0.3)               # (v0.37.53: the steps this page did not need are folded away at first)
            items = list(w.m_items)
            said = str(app.lbl_pc_info.cget("text"))
            shown = w.m_scroll.winfo_ismapped() and len(items) >= 10 and any(t_ in said for t_, _k in CHANGE_TYPES)
            done_n = sum(1 for e in items if e["on"] and e["kind"] != "note")
            not_n = sum(1 for e in items if not e["on"] and e["kind"] != "note")
            sw = next((e for e in items if e["kind"] == "switch" and e["on"] and e["act"]), None)
            if sw is None:
                return False, "no step that can be taken off (%d lines)" % len(items)
            key = sw["act"][1]
            self.shot("one list - every step, ticked = done")
            sw["w_tick"].event_generate("<Button-1>")
            self.pump(lambda: not app._sess(job).switch_on(key, app.opts), 10)
            off = not app._sess(job).switch_on(key, app.opts)
            pause(0.5)
            now = next((e for e in w.m_items if e["kind"] == "switch" and e["act"] and e["act"][1] == key), None)
            shown_off = now is not None and not now["on"]
            if now is not None:
                now["w_tick"].event_generate("<Button-1>")         # back on
            self.pump(lambda: app._sess(job).switch_on(key, app.opts), 10)
            back = app._sess(job).switch_on(key, app.opts)
            self.pump(lambda: job.done.is_set() and not job.resave, 120)
            pause(0.5)
            # v0.36.97: tick a 'not needed' step: it is forced on, the page is cleaned again, and it shows ticked; unticking puts it back to automatic
            fz = next((e for e in w.m_items if e["act"] and e["act"][0] == "force" and e["act"][2]), None)
            forced_ok = False
            fkey = fz["act"][1] if fz else "-"
            if fz is not None:
                fz["w_tick"].event_generate("<Button-1>")
                self.pump(lambda: fkey in app._sess(job).force, 10)
                reached = (job.overrides or {}).get("force") is not None and fkey in (job.overrides or {}).get("force", ())
                self.pump(lambda: job.done.is_set() and not job.resave, 120)
                pause(0.8)
                now = next((e for e in w.m_items if e["act"] and e["act"][0] == "force" and e["act"][1] == fkey), None)
                ticked = now is not None and now["on"]
                self.shot("one list - a not-needed step forced on")
                if now is not None:
                    now["w_tick"].event_generate("<Button-1>")
                self.pump(lambda: fkey not in app._sess(job).force, 10)
                self.pump(lambda: job.done.is_set() and not job.resave, 120)
                forced_ok = reached and ticked and fkey not in app._sess(job).force
            return (shown and done_n >= 1 and not_n >= 1 and off and shown_off and back and forced_ok,
                    "list shown %s with %d lines (%d done, %d not done); clicking '%s' took it off %s (shown unticked %s) and a second click put it back %s; "
                    "ticking not-needed '%s' forced it on, reached the cleaner, showed ticked and went back to automatic %s" % (
                        shown, len(items), done_n, not_n, sw["name"][:40], off, shown_off, back, fkey, forced_ok))
        self.step("one list of every step: a click takes a step off and puts it back; a not-needed step can be forced on", merged)

        def book():
            def found():
                return [k for k, j in enumerate(app.jobs) if j.review and "book check" in j.review]
            try:                                           # v0.36.59: the end summary (which runs the book check) can arrive a moment after the last page is saved: wait for it
                self.pump(lambda: bool(found()), 30)
            except TimeoutError:
                pass
            flagged = found()
            if not flagged:                                # say what the book check had to work with, so a FAIL can be understood
                try:
                    why = "; ".join("%d:%s %sx%s paper %s flag %r" % (k + 1, ",".join((j.report or {}).get("page_kinds") or ["?"]), (j.report or {}).get("width"),
                                    (j.report or {}).get("height"), (j.report or {}).get("paper_before"), j.review) for k, j in enumerate(app.jobs))
                except Exception as e:
                    why = "could not read the reports (%s)" % e
                self.rows_note = why
            if flagged:
                app._goto(flagged[0])
                self.pump(lambda: True, 1)
            return flagged == [5], "pages flagged by the book check: %s (expected [6], the white page)%s" % (
                [k + 1 for k in flagged], ("" if flagged else " | " + getattr(self, "rows_note", "")))
        self.step("book check flag", book)

        def kind():
            n = app._kind_menu.index("end") + 1
            app.set_page_kind("paper")
            self.pump(lambda: True, 1)
            t1 = app.btn_kind.cget("text")
            app.set_page_kind("auto")
            self.pump(lambda: True, 1)
            return n == len(cc.PAGE_KINDS) and t1 != app.btn_kind.cget("text"), "%d choices; button said '%s' then '%s'" % (n, t1, app.btn_kind.cget("text"))
        self.step("Page type menu", kind)

        def sheet():
            app.open_contact_sheet()
            sheets = [d for d in app.winfo_children() if isinstance(d, ContactSheet)]
            if not sheets:
                return False, "the sheet did not open"
            st["sheet"] = sheets[0]
            self.pump(lambda: True, 1)
            self.shot("sheet", sheets[0])
            return hasattr(sheets[0], "btn_resave"), "the sheet shows 'Process all again...'" if hasattr(sheets[0], "btn_resave") else "no Process all again button"
        self.step("before / after sheet", sheet)

        def again():
            sh, v0 = st.get("sheet"), app.jobs[1].stage_ver
            if sh is None:
                return False, "no sheet"
            self._press = "Process all again"
            sh.btn_resave.invoke()
            self.pump(lambda: not any(j.resave for j in app.jobs) and not app.saver.pending(), 240)
            return app.jobs[1].stage_ver > v0 and not files(self.out), "cleaned again, still nothing saved"
        self.step("Process all again", again)

        def final():
            fmt, box = app.fmt.get(), messagebox.showinfo
            messagebox.showinfo = lambda *a, **k: None        # (with nothing flagged it ends in a plain message box, which would wait for a click)
            old = self.out / "Book" / paths[0].with_suffix(".webp").name      # v0.36.70: a copy an earlier run left, of another type
            old.parent.mkdir(parents=True, exist_ok=True)
            old.write_bytes(b"old")
            try:
                app.fmt.set("png")
                self._press = "Finalize"
                app.btn_final.invoke()
                fbox = app._final_box                         # v0.36.77: the box that counts the pages
                self.pump(lambda: not app._finalizing and not app.saver.pending() and set(words()) == {"Saved"})
            finally:
                app.fmt.set(fmt)
                messagebox.showinfo = box
            got = files(self.out)
            same = [p.read_bytes() == (self.out / "Book" / p.name).read_bytes() for p in paths]
            seen = [l for ls in (fbox.seen if fbox is not None else []) for l in ls]
            counted = "Saving cleaned page 1 of 7" in seen and "All 7 cleaned pages saved" in seen and ("Converting page 1 of 1" in seen or "All 1 pages converted" in seen)
            shut = app._final_box is None and not (fbox is not None and fbox.winfo_exists())
            return (len(got) == 8 and same == [True] + [False] * 7 and not old.exists() and counted and shut,
                    "%d files; the ticked page is %s copy of the original; the older .webp copy was %s; the box %s and %s" % (
                    len(got), "an exact" if same[0] else "NOT an exact", "NOT replaced" if old.exists() else "replaced",
                    "counted the pages" if counted else "did NOT count them (%s)" % seen[:6], "closed when done" if shut else "did NOT close"))
        self.step("Finalize saves cleaned and converted pages", final)

        def over():
            work = app._work
            for d in app.winfo_children():
                if isinstance(d, ContactSheet):
                    d.destroy()
            app._reset_everything()
            self.pump(lambda: not work.exists(), 10)
            return not app.jobs and not app.var_conv.get() and not app.var_conv_all.get() and len(files(self.out)) == 8, "back at the start; the temporary copies are gone, the saved pages are not"
        self.step("Start over", over)

        def walk():                                        # v0.36.84: review as you go; v0.37.5: nothing is cleaned by opening a page
            app._begin([str(folder)])
            t0 = time.time()
            self.pump(lambda: time.time() - t0 > 1.0)
            app._goto(0)
            app.btn_conv.invoke()                          # page 1: Convert only
            app.btn_start.invoke()
            first = app._saving(app.jobs[0]) or app._saved_now(app.jobs[0])
            j0, j1, j2, j3 = app.jobs[:4]
            self.pump(lambda: app._saved_now(j0) and app.idx == 1, 60)
            self.pump((lambda t: lambda: time.time() - t > 2.0)(time.time()))
            untouched = all(j.state == "pending" for j in app.jobs[1:]) and set(words()[1:]) == {"Waiting"}
            label = str(app.btn_accept.cget("text"))
            app.accept()                                   # Enter on a page not cleaned yet: goes on, cleans nothing
            self.pump(lambda: app.idx == 2 and app._shown is j2, 30)
            self.pump((lambda t: lambda: time.time() - t > 1.0)(time.time()))
            moved = app.idx == 2 and j1.state == "pending" and j2.state == "pending" and not files(self.out)[8:]
            app.btn_one.invoke()                           # 'Clean this page' still cleans the page on screen when asked
            self.pump(lambda: j2.state == "saved" and not j2.resave and app._shown is j2 and j2.done.is_set(), 180)
            label2 = str(app.btn_accept.cget("text"))
            st["img2"] = app.pane_o.img
            app.accept()                                   # Enter on a cleaned page: saved, and the NEXT page's picture comes up (v0.37.5 report)
            self.pump(lambda: (app._saved_now(j2) or app._saving(j2)) and app.idx == 3 and app._shown is j3, 60)
            self.pump((lambda t: lambda: time.time() - t > 1.0)(time.time()))
            self.shot("nothing cleaned ahead - page 4 shows its original after Save and next")
            pic = (app._shown is j3 and app.pane_o.img is not None and app.pane_o.img is not st.get("img2") and j3.rel.name in str(app.lbl_page.cget("text"))
                   and j3.state == "pending")
            return (first and untouched and label != SAVE_NEXT_TEXT and moved and label2 == SAVE_NEXT_TEXT and pic and words()[0] == "Saved" and words()[1] == "Waiting" and (app._saved_now(j2) or app._saving(j2)),
                    "converted page saved first %s, nothing cleaned on opening %s, Enter on a waiting page reads %r and went on cleaning nothing %s, "
                    "Clean this page then Enter (%r) saved it and showed page 4's picture %s; %s" % (first, untouched, label, moved, label2, pic, words()))
        self.step("Opening pages cleans nothing; Enter goes on; Save and next shows the next picture", walk)

        def cleanall():
            box = messagebox.showinfo
            messagebox.showinfo = lambda *a, **k: None
            try:
                app._goto(7)
                app.btn_conv.invoke()                      # v0.36.92: page 8 ticked Convert only: Finish remaining images saves it first
                self.pump((lambda t: lambda: time.time() - t > 0.5)(time.time()))
                app._sync_counts()
                left = len(app._left_to_clean()) + 1
                label = str(app.btn_all.cget("text"))
                main = str(app.btn_all.cget("style")) == "Book.TButton" and (app.btn_all.winfo_rooty() // 20, app.btn_all.winfo_rootx()) < (app.btn_conv_all.winfo_rooty() // 20, app.btn_conv_all.winfo_rootx())   # (v0.37.36: first in
                #                                                                           WHOLE BOOK, blue - only Push to Completed is green)
                waiting = not app._saved_now(app.jobs[1])  # page 2 (left waiting by the step before) is not saved ...
                app.btn_all.invoke()                       # ... v0.36.91: one click runs everything at once, nothing to look at first
                ran = app.auto_accept and app._batch_save
                conv_first = bool(app._want_save) and app._want_save[0][0] is app.jobs[7] or app._saved_now(app.jobs[7])
                self.pump(lambda: not app.auto_accept and not app._finalizing and not app._want_save and not app._direct and not app.saver.pending()
                          and all(app._saved_now(j) for j in app.jobs), 600)
            finally:
                messagebox.showinfo = box
            kept = sorted(p.name for p in app._work.glob("*.png") if not p.name.endswith("_o.png")) if app._work is not None and app._work.exists() else []
            # (v0.37.27: each page's lined-up original, NNNNN_o.png, stays for the slider - 'When I pause and select an already processed image')
            got = files(self.out)
            return (waiting and ran and label == CLEAN_ALL_TEXT and left > 0 and main and conv_first and len(got) == 8 and all(p.suffix == ".webp" for p in got)
                    and not kept and set(words()) == {"Saved"},
                    "button %r (expected %d), main button first in WHOLE BOOK %s, page 2 not saved before %s, ran at once %s, converted page first %s, %d files (%s), working copies left: %s" % (
                        label, left, main, waiting, ran, conv_first, len(got), sorted({p.suffix for p in got}), kept[:4]))
        self.step("Clean all: one click saves the converted pages and cleans and saves every other page", cleanall)

        def pausestop():                                   # v0.36.94: the running row - how far, about N min left, Pause / Resume, Stop
            box = messagebox.showinfo
            messagebox.showinfo = lambda *a, **k: None
            try:
                work = app._work
                app._reset_everything()
                self.pump(lambda: work is None or not work.exists(), 10)
                app._begin([str(folder)])
                self.pump((lambda t: lambda: time.time() - t > 1.0)(time.time()))
                app.btn_all.invoke()
                self.pump(lambda: app._run is not None and app._run.get("done", 0) >= 2, 300)
                self.pump((lambda t: lambda: time.time() - t > 0.3)(time.time()))
                self.shot("Finishing - last cleaned page in the picture, Pause and Stop under it")
                run_txt = str(app.lbl_run.cget("text"))
                last = app._run_view                       # v0.37.5: the big picture keeps the page cleaned last; the page being cleaned is first on TO DO
                todo = app._line_parts()[0]
                view = (last is not None and last is not app.jobs[app.idx] and app.pane_c.title == "LAST CLEANED"
                        and str(app.lbl_page.cget("text")).startswith("Last cleaned") and last.rel.name in str(app.lbl_page.cget("text"))
                        and bool(todo) and todo[0] == app.idx and app.btn_pause.master is app.lbl_acts_run and app.lbl_acts_run.winfo_ismapped()
                        and not app._page_card_has_run())
                shown = app.lbl_run.winfo_ismapped() and app.btn_pause.winfo_ismapped() and app.btn_stop.winfo_ismapped() and not app.btn_all.winfo_ismapped()
                right = app.winfo_rootx() + app.winfo_width()
                edge = right                                                                     # (v0.37.5: under the picture, inside the window)
                fits = all(w.winfo_rootx() + w.winfo_width() <= edge + 2 and w.winfo_width() >= w.winfo_reqwidth() - 2 for w in (app.lbl_run, app.btn_pause, app.btn_stop))
                app._page_menu_states()                    # v0.37.44: Page is beside Stop; only the test sample can be picked, and it takes the
                st_ = [str(app._page_menu.entrycget(i_, "state")) for i_ in (0, 1, 2, 4, 5, 6, 7, 8)]    # page in the picture
                b4_ = app._page_menu.buttons[4]            # (v0.37.53: a button in FIX TOOLS)
                in_run = b4_.winfo_ismapped() and b4_.winfo_rooty() + b4_.winfo_height() <= app.winfo_rooty() + app.winfo_height() and \
                    st_ == ["disabled"] * 3 + ["normal"] + ["disabled"] * 4
                asked, real_dlg = [], globals()["TestSampleDialog"]
                globals()["TestSampleDialog"] = lambda a_, cb_: asked.append(a_._cur())
                want_ = app._run_view
                try:
                    app._page_menu.invoke(4)
                    self.pump(lambda: bool(asked), 240)
                finally:
                    globals()["TestSampleDialog"] = real_dlg
                self.shot("Paused by Save a test sample")
                sampled = in_run and want_ is not None and asked == [want_] and app._paused and want_.clean is not None
                self.pump(lambda: not app.auto_accept, 120)
                done_then = int(app._run.get("done", 0)) if app._run else -1
                self.pump(lambda: app._run_view is None and not str(app.lbl_page.cget("text")).startswith("Last cleaned"), 30)
                opened = app._run_view is None and app.pane_c.title != "LAST CLEANED" and not str(app.lbl_page.cget("text")).startswith("Last cleaned")
                paused = app._paused and str(app.btn_pause.cget("text")) == "Resume" and str(app.lbl_run.cget("text")).startswith("Paused")
                app.btn_pause.invoke()                     # Resume: the same run goes on
                resumed = app.auto_accept and app._batch_save and app._run is not None and app._run.get("done", 0) == done_then
                self.pump(lambda: app._run is not None and app._run.get("done", 0) > done_then, 300)
                app.btn_stop.invoke()
                self.pump(lambda: not app.auto_accept and not app._want_save and not app._direct and not app.saver.pending(), 120)
                stopped = app._run is None and not app._paused and app.btn_all.winfo_ismapped() and not app.btn_stop.winfo_ismapped()
                some = 0 < sum(1 for j in app.jobs if app._saved_now(j)) < len(app.jobs)
            finally:
                messagebox.showinfo = box
            ok = sampled and shown and fits and "Finishing" in run_txt and "of" not in run_txt and view and opened and paused and resumed and stopped and some
            return ok, (("Page beside Stop with only the test sample on %s, it paused the run and took the page in the picture %s; " % (in_run, sampled)) +
                        "running row under the picture shown %s and fits %s (%r); last cleaned page in the picture, the page being cleaned first on TO DO %s; "
                        "Pause went back to the page being cleaned %s; paused %s, resumed with the same count %s, stopped %s, some pages saved and some waiting %s") % (
                shown, fits, run_txt, view, opened, paused, resumed, stopped, some)
        self.step("Clean all: how far, time left, Pause / Resume and Stop", pausestop)

        def belt():                                        # v0.37.36: the page belt - Return to Queue (left), Push to Completed (right, green)
            pause = lambda s_: self.pump((lambda t: lambda: time.time() - t > s_)(time.time()))
            order0 = app._completed_order()
            waiting = [k for k, j in enumerate(app.jobs) if not app._saved_now(j) and not app._saving(j) and not j.conv]
            if len(order0) < 2 or not waiting:
                return False, "needs two saved pages and one waiting (saved %d, waiting %d)" % (len(order0), len(waiting))
            app._goto(waiting[0]); pause(0.4)
            app.pull_completed(); pause(0.4)
            first = app.idx == order0[0]                   # the last page saved comes back first ...
            app.pull_completed(); pause(0.4)
            second = app.idx == order0[1]                  # ... pressed again, the one saved before it
            side = (str(app.btn_back.cget("text")) == PUSH_DONE_TEXT and str(app.btn_back.cget("style")) == "Save.TButton"
                    and app._ccol.winfo_rootx() <= app.btn_next.winfo_rootx() < app.btn_back.winfo_rootx()      # v0.37.53: under the picture
                    and min(app.btn_next.winfo_rooty(), app.btn_back.winfo_rooty()) >= app._centre.winfo_rooty() + app._centre.winfo_height()
                    and all(b_.winfo_height() >= b_.winfo_reqheight() - 2 for b_ in (app.btn_next, app.btn_back)))
            here = app.idx
            app.btn_next.invoke(); pause(0.4)              # Return to Queue: the next page waiting, nothing saved
            pulled = app.idx == app._next_unsaved(here) and app._saved_now(app.jobs[here]) and here in app._line_parts()[0]    # (v0.37.57: ... and it is in QUEUE)
            not_clean = str(app.btn_back.cget("text")) == "Next page (waiting)" and str(app.btn_back.cget("style")) == "TButton"
            app._goto(order0[1]); pause(0.4)
            seq0 = int(getattr(app.jobs[order0[1]], "push_seq", 0))
            app.btn_back.invoke()                          # Push to Completed: saved again, and now the last one saved
            self.pump(lambda: not app._want_save and not app._direct and not app.saver.pending(), 120)
            pushed = int(getattr(app.jobs[order0[1]], "push_seq", 0)) > seq0 and app._completed_order()[0] == order0[1] and app.idx != order0[1]
            in_row = app.btn_accept not in getattr(app, "_acts_want", [])
            self.shot("page belt: Return to Queue, Push to Completed")
            ok = first and second and side and pulled and not_clean and pushed and in_row
            return ok, ("Pull from Completed brought back the last page saved %s, then the one before %s; Push to Completed green on the right, Pull from "
                        "Queue on the left %s; Return to Queue took the next waiting page and saved nothing %s; on a page not cleaned the right button "
                        "says so %s; Push saved the page again and it is the last one saved %s; no second Push under the picture %s") % (
                first, second, side, pulled, not_clean, pushed, in_row)
        self.step("page belt: Return to Queue / Push to Completed / a COMPLETED page comes back", belt)

        def reopen():                                      # v0.37.48: after the last page the big picture is empty: that page opens again, and Z / the tools have nothing to work on
            pause = lambda s_: self.pump((lambda t: lambda: time.time() - t > s_)(time.time()))
            k = app._completed_order()[0]
            job = app.jobs[k]
            app._goto(k)
            self.pump(lambda: app._cur() is job and job.done.is_set(), 60); pause(0.5)
            app._end_view("All pages are done.")
            pause(0.3)
            sig, ver = app._edit_sig(job), job.stage_ver
            greyed = all(str(b_.cget("state")) == "disabled" for b_ in (app.btn_undo, app.btn_full, app.btn_back))
            self.shot("after the last page: no page open, tools greyed")
            app.undo_fix(); app.full_reset()               # (the Z key)
            pause(0.5)
            same = app._edit_sig(job) == sig and job.stage_ver == ver and app._saved_now(job)
            app._activate_page(k); pause(0.6)              # a click on it in COMPLETED
            back = not app._finished and app.idx == k and app.pane_c.img is not None and str(app.btn_back.cget("state")) == "normal"
            return greyed and same and back, "Undo, Reset page and Push greyed with no page open %s, Z changed nothing %s, a click in COMPLETED opened the page %s" % (greyed, same, back)
        self.step("after the last page: it opens again from COMPLETED, Z does nothing until then", reopen)

        def fromnow():                                     # v0.37.52: a tool on a COMPLETED page starts from the page as it is: nothing is cleaned again
            pause = lambda s_: self.pump((lambda t: lambda: time.time() - t > s_)(time.time()))
            k = app._completed_order()[0]
            job = app.jobs[k]
            if job.clean is not None:
                app._release(job)                          # (as after a run, or a few pages further on)
            app._goto(0 if k else 1); pause(0.3)
            asked, real, opts_ = [], cc.clean_array, app.opts
            cc.clean_array = lambda *a, **kw: (asked.append(app.cleaner.is_active(job)), real(*a, **kw))[1]     # (this page, not one still in line)
            try:
                app.opts = replace(app.opts, vibrance=1.6)
                app.cleaner.set_options(app.opts)          # Settings changed since: the page must not change with them
                app._goto(k)
                lazy = app._tools_lazy and app._cur() is None
                t0 = time.time()
                self.pump(lambda: app._cur() is job and job.clean is not None and not app._tools_lazy, 60)   # v0.37.53: no click needed
                lazy = lazy and app._cur() is job and app.btn_restart.winfo_ismapped() and str(app.btn_restart.cget("state")) == "normal"
                app.toggle_pencil_mode()
                self.pump(lambda: app.pencil_mode and app._cur() is job, 120)
                took = time.time() - t0
                same = app._saved_now(job) and not app._changed_since_save(job)
                n0 = len(job.edits)
                app.var_tex.set(False)
                app.pick_colour(0.5, 0.5)
                app._brush_stroke([(0.45, 0.5), (0.55, 0.5)])
                works = len(job.edits) == n0 + 1
                app.undo_fix()
                app._escape(); pause(0.4)
                back = len(job.edits) == n0 and app._saved_now(job)
                none = not any(asked)
            finally:
                cc.clean_array = real
                app.opts = opts_
                app.cleaner.set_options(opts_)
            return lazy and none and same and works and back, "opened from its saved copy, its tools ready without a click, Re-clean in sight %s; the pencil was ready in %.1f s with no cleaning %s; still saved and unchanged %s; it paints %s, undone %s" % (
                lazy, took, none, same, works, back)
        self.step("a fix tool on a COMPLETED page carries on from the page as it is", fromnow)

        def oneissue():                                    # v0.37.52: Clean issue - one of three issues open; Pause / Resume stay in it
            pause = lambda s_: self.pump((lambda t: lambda: time.time() - t > s_)(time.time()))
            box = messagebox.showinfo
            messagebox.showinfo = lambda *a, **k: None
            try:
                app._reset_everything(); pause(0.5)
                roots = [self.root / "pages" / n_ for n_ in ("Issue A", "Issue B", "Issue C")]
                for r_ in roots:
                    self.make_pages(r_, n=3, odd=99)
                shown1 = app.btn_clean_issue.winfo_ismapped()          # (nothing open: no such button)
                app._begin([str(r_) for r_ in roots]); pause(1.0)
                key = app._issue_key
                js = lambda n_: [j for j in app.jobs if key(j) == n_]
                raw = lambda n_: all(j.state == "pending" and j.clean is None and not app._saved_now(j) for j in js(n_))
                app._goto(app.jobs.index(js("Issue B")[1])); pause(0.6)
                seen = [b_.winfo_ismapped() and b_.winfo_width() >= b_.winfo_reqwidth() - 2 for b_ in (app.btn_all, app.btn_clean_issue, app.btn_conv_all, app.btn_conv_every)]
                self.shot("Clean issue beside Convert issue")
                app.btn_clean_issue.invoke()
                total = app._run["total"] if app._run else -1
                self.pump(lambda: not app.auto_accept and all(app._saved_now(j) for j in js("Issue B")), 300)
                self.pump(lambda: key(app.jobs[app.idx]) == "Issue C" or any(needs_check(j) for j in js("Issue B")), 20)
                one = all(app._saved_now(j) and not j.conv for j in js("Issue B")) and raw("Issue A") and raw("Issue C")
                went = key(app.jobs[app.idx]) == "Issue C" or any(needs_check(j) for j in js("Issue B"))
                said = str(app.status.cget("text"))
                self.shot("Clean issue done, on the next issue")
                app._goto(app.jobs.index(js("Issue C")[0])); pause(0.5)
                app.btn_clean_issue.invoke()
                self.pump(lambda: app._run is not None and app._run.get("done", 0) >= 1, 300)
                app.btn_pause.invoke()
                self.pump(lambda: not app.auto_accept, 60)
                held = app._paused and app._run_issue == "Issue C"
                app._goto(app.jobs.index(js("Issue A")[0])); pause(0.5)
                app.btn_pause.invoke()                                 # Resume, with a page of another issue on screen
                self.pump(lambda: not app.auto_accept and all(app._saved_now(j) for j in js("Issue C")), 300); pause(1.0)
                two = all(app._saved_now(j) for j in js("Issue C")) and raw("Issue A") and app._run_issue is None
                app._goto(app.jobs.index(js("Issue C")[0])); pause(0.5)
                grey = str(app.btn_clean_issue.cget("state")) == "disabled"
                app.btn_all.invoke()                                   # the whole queue again: the issue left over
                self.pump(lambda: not app.auto_accept and not app._finalizing and all(app._saved_now(j) for j in app.jobs), 300)
                rest = all(app._saved_now(j) for j in app.jobs)
            finally:
                messagebox.showinfo = box
            return not shown1 and all(seen) and total == 3 and one and went and held and two and grey and rest, (
                "not shown with nothing open %s; the four buttons in full %s; 3 pages in the run %s; only that issue cleaned %s; next issue up %s (%r); paused in its "
                "issue %s, Resume stayed in it %s; greyed when the issue is done %s; Clean all did the rest %s") % (
                not shown1, seen, total, one, went, said, held, two, grey, rest)
        self.step("Clean issue: one issue is cleaned and saved, the others wait", oneissue)
        return self.finish()

    def finish(self):
        lines = ["Comic Page Cleaner %s - window check, %s" % (cc.__version__, time.strftime("%Y-%m-%d %H:%M:%S")), ""]
        for name, ok, detail in self.rows:
            lines.append("%s  %s%s" % ("PASS" if ok else "FAIL", name, ("  - " + detail) if detail else ""))
        bad = sum(1 for r in self.rows if not r[1])
        lines += ["", "%d of %d steps passed. Screenshots: %s" % (len(self.rows) - bad, len(self.rows), self.shots)]
        (self.root / "report.txt").write_text("\n".join(lines), encoding="utf-8")
        try:                                   # v0.36.97: let a page still being cleaned finish first (quitting under it aborted the program: 'terminate called ...')
            if self.app is not None:
                self.app.cleaner.stop()
                self.pump(lambda: self.app.cleaner.current is None, 60)
        except Exception:
            pass
        try:
            if self.app is not None:
                self.app.destroy()
        except Exception:
            pass
        print("\n".join(lines))
        return bad


def main():
    multiprocessing.freeze_support()
    cv2.setNumThreads(max(1, (multiprocessing.cpu_count() or 2) - 1))
    try:                                   # crisp text on high-DPI Windows displays
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    if "--window-check" in sys.argv:                       # v0.36.54: the real-window check (see WindowCheck)
        i = sys.argv.index("--window-check")
        sys.exit(1 if WindowCheck(sys.argv[i + 1] if len(sys.argv) > i + 1 else None).run() else 0)
    app = App()
    app.mainloop()
    wait_for_cleaner(app)


def wait_for_cleaner(app, limit=30.0):
    """v0.36.97: after the window closes, give a page still being cleaned up to `limit` seconds to finish: Python shutting down under a running
    OpenCV call aborted the program ('terminate called without an active exception'). Returns True when the cleaner was idle in time."""
    t0 = time.time()
    c = getattr(app, "cleaner", None)
    while c is not None and c.current is not None and time.time() - t0 < limit:
        time.sleep(0.1)
    return c is None or c.current is None


if __name__ == "__main__":
    main()

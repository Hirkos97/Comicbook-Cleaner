"""The texts, colours and icons of the window, and small helpers every part uses."""
from __future__ import annotations

import functools
import json
import os
import time
import re
import traceback
import tkinter as tk
from pathlib import Path
from tkinter import ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

import comic_cleaner as cc

# ==== the code ====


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


def save_edits(db: dict) -> str:
    """Returns "" when they are saved, or why not (v0.37.68: it used to say nothing). Never raises."""
    try:
        cc.write_json_atomic(_edits_file(), db)
        return ""
    except Exception as e:
        log_error("the hand edits could not be saved in %s: %s: %s" % (_edits_file(), type(e).__name__, e))
        return getattr(e, "strerror", None) or str(e) or type(e).__name__

APP_NAME = "Comic Page Cleaner"
EDGE_LABELS = {"pad": "Nothing cut off (trim blank edges)", "crop": "Crop the corners", "same": "Keep the page size"}
EDGE_VALUES = {v: k for k, v in EDGE_LABELS.items()}
FMT_LABELS = {"webp": "WebP (small files)", "webp-lossless": "WebP (lossless)", "png": "PNG (exact, large)", "jpg": "JPG",
              "same": "Same as the original"}                         # what the "Save as" list shows; the saved setting keeps the short name
FMT_VALUES = {v: k for k, v in FMT_LABELS.items()}
EDITS_UNSAVED_TEXT = ("Your hand edits can't be remembered for later right now.\n\nReason: %s\nFile: %s\n\nYou can keep working: the edits are on your pages and Finalize saves them. "
                      "But if you close the program before you finalize, they are lost.\n\nCheck that the drive isn't full and that you may write in that folder.")   # v0.37.68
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
STOP_BATCH_TEXT = "Stop processing"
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
OPEN_BOOKS = "open_books.json"        # v0.37.76: beside the lock: the folders of the books that are open (the Ink & Order Toolkit reads it, see OpenBooks)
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
               "Texture (U) paints with the printing dots of the picked spot (nothing else of the page), so bigger fills blend in. "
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
            "pencil": "Alt + click a colour on the page, then paint it in, or drag a box / click inside an area to fill it. Texture: with its printing dots.",
            "tone": "set Contrast and Light, then drag a box or click inside an area, or press Apply to whole page.",
            "text": "the lettering inside is cleaned; the words are not changed.",
            "bold": "the letters inside are made darker and a little thicker; balloon outlines, frames and drawn art stay as they are.",
            "redraw": "drag a box round a damaged caption, then type its words.",
            "keep": "hand fixes inside are undone (or the original scan is shown there)."}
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

# The look of the Ink & Order Toolkit: comic yellow, black ink, a red shadow under every card, Bangers for the titles.
# (v0.37.74: always dark; the page itself stays on neutral grey, VIEW_BG)
YELLOW, RED, INK_ON_YELLOW = "#ffd400", "#e4002b", "#111111"
BG, PANEL, FG, MUTED = "#121212", "#1c1c1c", "#f4f4f4", "#b4b4b4"
LINE, ACCENT, BTN, BTN_HOT, OFF = "#4a4a4a", "#ffd400", "#1c1c1c", "#343434", "#7c7c7c"
TAGS = {"on": "#7fd896", "off": "#a0a0a0", "warn": "#ffb454", "run": "#8cc4ff"}
INK, GOOD, BAD, HILITE = "#f4f4f4", "#7fd896", "#ff8a80", "#ffd400"
ROW_HEAD, ROW_SEL, EMPTY_THUMB = "#262626", "#3a3410", "#2a2a2a"
VIEW_BG = "#c8c8c8"          # light grey behind the page images: black borders and other flaws stand out
FIT_MARGIN = 14              # v0.37.0 ('Add a gray box behind the large image to better see edges needing cleaning'): grey shown round a fitted page (px)
FONT, FONT_B = ("Segoe UI", 10), ("Segoe UI", 10, "bold")
# SELECT fills a lit tool (its text is INK_ON_YELLOW, 13:1), EDGE is the outline of buttons and boxes, DISABLED_FG is greyed text (5:1),
# FOCUS is the outline that shows which control the keyboard is on.
SELECT, EDGE, DISABLED_FG, FOCUS = YELLOW, INK, "#8c8c8c", RED


TITLE_FONT = "ComicTitle"       # the title of a card (QUEUE, FIX TOOLS...); made in comic_fonts


def comic_fonts(root):
    """v0.37.74: the toolkit's title lettering (Bangers, window/Bangers.ttf, free to pass on: Bangers-OFL.txt), for this program only - nothing is
    installed. Where it cannot be loaded the titles are in the window's own bold font."""
    import tkinter.font as tkfont
    try:
        import ctypes
        ctypes.windll.gdi32.AddFontResourceExW(str(Path(__file__).with_name("Bangers.ttf")), 0x10, 0)
    except Exception:
        pass                                                                # (not Windows, or the file is missing)
    there = "Bangers" in tkfont.families(root)
    root._title_fonts = [tkfont.Font(root, name=n, exists=False, family="Bangers" if there else FONT[0], size=z if there else z2, weight="normal" if there else "bold")
                         for n, z, z2 in ((TITLE_FONT, 15, 10), (TITLE_FONT + "Big", 24, 13))]
    return there


def ink_box(fill, edge, shade, back, down=False):
    """A square button with an ink outline and a hard shadow, as a picture that ttk stretches."""
    from PIL import ImageDraw
    im = Image.new("RGB", (24, 24), back)
    d, o = ImageDraw.Draw(im), 1 if down else 0
    if shade:
        d.rectangle((2, 2, 23, 23), fill=shade)
    d.rectangle((o, o, 20 + o + (0 if shade else 3), 20 + o + (0 if shade else 3)), fill=edge)
    d.rectangle((o + 2, o + 2, 18 + o + (0 if shade else 3), 18 + o + (0 if shade else 3)), fill=fill)
    return ImageTk.PhotoImage(im)


def ink_buttons(root, st):
    keep = root._ink = []

    def kind(style, fill, fg, hot, shade, base="Button", lit=None, back=None, pad=(8, 3), edge=None):
        edge, back = edge or INK, back or BG
        pics = [ink_box(fill, edge, shade, back), ink_box(PANEL, OFF, None, back), ink_box(hot, edge, shade, back, True), ink_box(hot, edge, shade, back)]
        lit_ = ink_box(lit, edge, shade, back) if lit else None
        foc = ink_box(fill, RED, shade, back)
        keep.extend(pics + [lit_, foc])
        states = [("disabled", pics[1]), ("pressed", pics[2])] + ([("selected", lit_)] if lit_ else []) + [("active", pics[3]), ("focus", foc)]
        el = style.replace(".", "") + "Ink.box"
        st.element_create(el, "image", pics[0], *states, border=6, padding=3, sticky="nsew")
        inner = [("Button.padding", {"sticky": "nsew", "children": ([("Menubutton.indicator", {"side": "right", "sticky": ""})] if base == "Menubutton" else [])
                                     + [("Button.label", {"sticky": "nsew", "side": "left" if base == "Menubutton" else "top", "expand": 1})]})]
        st.layout(style, [(el, {"sticky": "nsew", "children": inner})])
        st.configure(style, foreground=fg, background=fill, padding=pad, anchor="center", arrowcolor=fg, font=FONT_B if base != "Tool" else FONT)
        st.map(style, foreground=[("disabled", DISABLED_FG)] + ([("selected", INK_ON_YELLOW)] if lit else []), background=[("disabled", PANEL), ("pressed", hot)] + ([("selected", lit)] if lit else []) + [("active", hot)])
    kind("TButton", BTN, FG, BTN_HOT, INK)
    kind("Thin.TButton", BTN, FG, BTN_HOT, INK, base="Tool")                    # (a long name in a narrow place: not bold)
    for name in ("Main.TButton", "Save.TButton", "Sel.TButton", "Book.TButton"):
        kind(name, YELLOW if name != "Book.TButton" else BTN, INK_ON_YELLOW if name != "Book.TButton" else FG, "#ffe14d" if name != "Book.TButton" else BTN_HOT, INK if name != "Book.TButton" else RED)
    kind("Stop.TButton", BTN, BAD, BTN_HOT, RED)
    kind("TMenubutton", BTN, FG, BTN_HOT, INK, base="Menubutton")
    kind("Toolbutton", BTN, FG, BTN_HOT, None, base="Tool", lit=YELLOW, pad=(6, 2))
    kind("Head.TMenubutton", "#ffffff", "#111111", "#fff3b0", "#111111", base="Menubutton", back=YELLOW, edge="#111111")
    kind("Head.TButton", "#ffffff", "#111111", "#fff3b0", "#111111", back=YELLOW, edge="#111111")


def card_shadow(card, by=5):
    """The red shadow under a card, as in the toolkit: a plain frame that follows it."""
    sh = tk.Frame(card.master, bg=RED, bd=0, highlightthickness=0)

    def follow(_e=None):
        if card.winfo_ismapped() and card.winfo_width() > 9:
            sh.place(x=card.winfo_x() + by, y=card.winfo_y() + by, width=card.winfo_width(), height=card.winfo_height(), bordermode="outside")
            sh.lower(card)
        else:
            sh.place_forget()
    card.bind("<Configure>", follow, add="+")
    card.bind("<Map>", follow, add="+")
    card.bind("<Unmap>", follow, add="+")
    return sh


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
    for sb_ in ("TScrollbar", "Vertical.TScrollbar", "Horizontal.TScrollbar"):      # v0.37.53: a bar with nothing to scroll turned white
        st.configure(sb_, background=MUTED, troughcolor=BG, bordercolor=LINE, arrowcolor=BG)
        st.map(sb_, background=[("disabled", BG)], arrowcolor=[("disabled", BG)], bordercolor=[("disabled", BG)], lightcolor=[("disabled", BG)], darkcolor=[("disabled", BG)])
    comic_fonts(root)
    ink_buttons(root, st)
    st.configure("TCheckbutton", background=BG, indicatorbackground=PANEL, indicatorforeground="#ffffff")
    st.map("TCheckbutton", background=[("active", BG)],
           indicatorbackground=[("selected", RED), ("disabled", PANEL)])
    st.configure("TRadiobutton", background=BG, indicatorbackground=PANEL, indicatorforeground=RED)
    st.map("TRadiobutton", background=[("active", BG)], indicatorbackground=[("selected", "#ffffff")], indicatorforeground=[("selected", RED)])
    st.configure("TCombobox", fieldbackground=PANEL, background=BTN, foreground=FG, arrowcolor=FG, bordercolor=EDGE)
    st.map("TCombobox", fieldbackground=[("readonly", PANEL)], foreground=[("readonly", FG)],
           background=[("active", BTN_HOT)])
    st.configure("TEntry", fieldbackground=PANEL, foreground=FG, bordercolor=EDGE)
    st.configure("Horizontal.TScale", background=BTN_HOT, troughcolor=PANEL)
    st.configure("Horizontal.TProgressbar", background=RED, troughcolor=PANEL, bordercolor=LINE)
    st.configure("TSeparator", background=LINE)
    st.configure("TPanedwindow", background=LINE)
    for opt, val in (("background", PANEL), ("foreground", FG), ("selectBackground", SELECT), ("selectForeground", INK_ON_YELLOW)):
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


def make_icon(kind, px=ICON_PX, ink=None):
    """A PhotoImage for the toolbar, or None when images cannot be made (the button then shows its text)."""
    try:
        return ImageTk.PhotoImage(draw_icon(kind, px, tuple(int((ink or FG)[i:i + 2], 16) for i in (1, 3, 5)) + (255,)))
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


def icon_button(parent, kind, text, command, keep, px=ICON_PX, show_text=None, ink=None, **kw):
    """Button showing an icon (text only if the icon cannot be made). `keep` is a list that holds the image.
    show_text: a short word shown beside the icon, because an icon alone is easy to miss."""
    img = make_icon(kind, px, ink)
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
        lit = make_icon(kind, px, INK_ON_YELLOW)
        keep.append(lit)
        kw.update(image=(img, "selected", lit), compound="top")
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
            tk.Label(tw, text=text, bg=PANEL, fg=FG, font=("Segoe UI", 9), justify="left", wraplength=380,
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

"""The rows of small pages: QUEUE, COMPLETED, NEEDS REVIEW and the thread that makes the small pictures."""
from __future__ import annotations

import queue
import re
import threading
import tkinter as tk
from pathlib import Path
from tkinter import ttk

from PIL import Image, ImageTk

from window.basics import ACCENT, BG, EMPTY_THUMB, INK, LINE, TITLE_FONT, FG, MUTED, PAGE_MENU_TEXT, PANEL, hover_text, tip_position
from window.edits import ASKED, MARK_COLOURS, STATE_COLOURS, THUMB_H, needs_check

# ==== the code ====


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

    def add_saved(self, job, path):
        """v0.37.76: the small picture of a converted page's saved file (put in job.thumb_saved)."""
        job.thumb_saved = ASKED
        self.q.put((job, path))

    @staticmethod
    def _small(p):
        try:
            with Image.open(p) as im:
                try:
                    im.draft("RGB", (400, 400))
                except Exception:
                    pass
                return make_thumb(im.convert("RGB"), 160)
        except Exception:
            return None

    def run(self):
        while True:
            p = self.q.get()
            if isinstance(p, tuple):
                p[0].thumb_saved = self._small(p[1]) or ""       # ("": it cannot be read, so the original is shown)
            elif p not in self.done:
                self.done[p] = self._small(p)


STRIP_BAR_H = 22                 # v0.36.81: the bar under the thumbnails (the plain scrollbar was too thin to grab)
STRIP_HANDLE_MIN = 60            # its handle never gets narrower than this, however many pages are open
STRIP_HANDLE, STRIP_HANDLE_HOT = ACCENT, "#ffe14d"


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
BELT_BG = BG            # v0.37.2: one card look for every panel - black inside (was #0f0f11 on the belts only), CARD_EDGE round it
CARD_TITLE_FONT = TITLE_FONT   # v0.37.2: every panel's title (FIX TOOLS, THIS PAGE, TO DO, CLEANED, COMPLETED, WHAT WAS DONE...), grey capitals
CARD_EDGE = INK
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
        super().__init__(master, bg=BELT_BG, highlightbackground=CARD_EDGE, highlightthickness=3)
        self.on_pick, self.on_select, self.side, self.empty = on_pick, on_select, side, empty
        self.cap = cap                                       # v0.37.23: NEEDS REVIEW shows exactly `cap` slots (4), one row
        self.vertical = vertical                             # v0.37.28: ... or one above the other, as many as fit (at most `cap`), in a narrow column
        head = tk.Frame(self, bg=BELT_BG)
        head.pack(fill="x", padx=4 if vertical else 10, pady=(6, 2))
        tk.Label(head, text=title, bg=BELT_BG, fg=title_fg or FG, font=CARD_TITLE_FONT if not title_fg else CARD_TITLE_FONT).pack(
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
            c.create_line(0, y_mid, total, y_mid, fill=LINE, width=4, dash=(14, 8))     # the belt (one per row)
        for k, img, col, word, picked, x0, w, h, r_ in cells:
            if self.side == "left":                                  # nearest at the right end
                x0 = total - x0 - w
            y0 = top + r_ * row_h + (bh - h) // 2
            tag = "b%d" % k
            if img is not None:
                c.create_image(x0, y0, image=strip_photo(self._photos, img, w, h, 600), anchor="nw", tags=tag)
            else:
                c.create_rectangle(x0, y0, x0 + w, y0 + h, fill=EMPTY_THUMB, outline="", tags=tag)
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
                c.create_rectangle(x0, top, x0 + sw, top + sh, outline=LINE, width=1, dash=(4, 4))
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
                c.create_rectangle(xi, yi, xi + w, yi + h, fill=EMPTY_THUMB, outline="", tags=tag)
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
        super().__init__(master, bg=BELT_BG, highlightbackground=CARD_EDGE, highlightthickness=3, width=width)
        self.on_pick, self.empty, self.start, self.per_page = on_pick, empty, 0, 1
        self.items, self.shown, self._photos, self.active = [], [], {}, None
        top = tk.Frame(self, bg=BELT_BG)
        top.pack(fill="x", padx=6, pady=(6, 0))
        tk.Label(top, text=title, bg=BELT_BG, fg=title_fg or FG, font=CARD_TITLE_FONT).pack()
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
                c.create_rectangle(x0, y0, x0 + w, y0 + h, fill=EMPTY_THUMB, outline="", tags=tag)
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

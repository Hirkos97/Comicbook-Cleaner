"""The windows that open over the main one: the contact sheet, folders, trim and rotate, typing, test sample and the others."""
from __future__ import annotations

import math
import os
import sys
import time
import threading
import traceback
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageTk

import comic_cleaner as cc
from window.basics import (
    APP_NAME, APP_TITLE, BG, FG, FMT_LABELS, FONT, FONT_B, INK_ON_YELLOW, LINE, MUTED, PANEL, SELECT, bind_wheel, log_error)
from window.edits import KIND_SHORT, after_thumb, geometry_text
from window.strips import DONE_NO, DONE_QUESTION, DONE_YES

# ==== the code ====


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
        self.box = tk.Listbox(body, selectmode="extended", width=84, height=12, activestyle="none", bg=PANEL, fg=FG, selectbackground=SELECT, selectforeground=INK_ON_YELLOW, highlightthickness=1, highlightbackground=LINE)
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
        self.lst = tk.Listbox(self, height=10, width=60, bg=PANEL, fg=FG, selectbackground=SELECT, selectforeground=INK_ON_YELLOW, highlightthickness=0)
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
        ttk.Label(side, text="A negative number adds plain paper in the page's own colour", foreground=MUTED).pack(anchor="w", pady=(0, 6))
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
                    paper = "#%02x%02x%02x" % tuple(int(round(255 * float(v))) for v in cc.page_paper_colour(np.asarray(img.convert("RGB"))))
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

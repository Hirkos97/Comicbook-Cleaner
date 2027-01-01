"""`--window-check`: opens the real window on a made-up folder and tries it step by step."""
from __future__ import annotations

import math
import sys
import time
import re
from dataclasses import replace
from pathlib import Path
from tkinter import messagebox

import cv2
import numpy as np
from PIL import Image

import comic_cleaner as cc
from window.basics import CLEAN_ALL_TEXT, GROUP_TOOLS, PUSH_DONE_TEXT, SAVE_NEXT_TEXT, TOOL_GROUP
from window.edits import needs_check
from window.strips import REVIEW_SLOTS, review_order
from window.dialogs import BatchSummaryDialog, ChoiceDialog, ContactSheet, TypingDialog, WhyPopup
from window.panels import CHANGE_TYPES
from window.app import App

# ==== the code ====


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
            tex = len(job.edits) == n0 + 2 and job.edits[-1].get("tex") is not None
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
            app.var_tex.set(True)                                            # v0.37.73: a colour from the Skin colours list, chosen in the list itself
            app._skin_menu.invoke(1)
            if app.pencil_rgb != (0xF8, 0xC5, 0xB0) or app.var_tex.get() or app.lbl_pencil.cget("text") != "#F8C5B0":
                card_out.append("Skin colours: the first one gave %s" % (app.pencil_rgb,))
            app.pencil_rgb = None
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
                asked, home_ = [], sys.modules[App.open_test_sample.__module__]
                real_dlg, home_.TestSampleDialog = home_.TestSampleDialog, lambda a_, cb_: asked.append(a_._cur())
                want_ = app._run_view
                try:
                    app._page_menu.invoke(4)
                    self.pump(lambda: bool(asked), 240)
                finally:
                    home_.TestSampleDialog = real_dlg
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

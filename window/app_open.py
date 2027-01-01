"""The main window, the buttons and cards round the picture, opening folders, recipes, Start over and Settings."""
from __future__ import annotations

import zipfile
from pathlib import Path
from tkinter import filedialog, messagebox

import cv2
import numpy as np

import comic_cleaner as cc
from window.basics import (
    APP_TITLE, CLEAN_ALL_TEXT, CLEAN_ON_OPEN, CONV_TEXT, FINAL_TEXT, FMT_LABELS, FOLDER_WELCOME, HINT_WRAP_TALL, MUTED, PUSH_DONE_TEXT,
    SAVE_NEXT_TEXT, TOOL_LABEL, save_edits
)
from window.edits import (
    PROTECT_MARK, RAW_MARK, STATE_COLOURS, apply_edit, edit_sig, job_options, job_sig, keep_safe, needs_check, protect_rings, recipe_from,
    recipe_options, recipe_page_kinds, review_help, series_name
)
from window.strips import first_page_is_cover
from window.dialogs import DamageDialog, FoldersDialog, RecipesDialog, ask_choice
from window.work import Job
from window.panels import SettingsDialog

# ==== the code ====


class OpenPart:
    """Part of App: the buttons and cards round the picture, opening folders, recipes, Start over and Settings."""

    def _set_controls(self, on):
        self._set_nav()
        self._set_fix_buttons()
        self._sync_counts()
        self.assistant.set_enabled(on)

    @staticmethod
    def _edit_sig(job):
        return edit_sig(job)

    def _set_page_label(self, job):
        """v0.37.2: the page's name and state over the picture, and THIS PAGE, from one place (so they never disagree)."""
        self.lbl_page.configure(text="%s   [%s]" % (job.rel, self.save_status(job)))
        self._sync_page_card()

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
            self._bar2.pack(fill="x", padx=(0, 5), pady=(0, 5))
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
        self._packed = [str(i) for i in inputs if str(i).lower().endswith(".cbz")]      # v0.37.76: for OpenBooks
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
        what = ("%d cleaned page(s) are not saved yet (page %s). They are lost unless you click %s first; %s" % (len(lost), shown, FINAL_TEXT, self._edits_promise())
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

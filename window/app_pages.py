"""The main window, which pages there are, what state each one is in, the counts, and the issues."""
from __future__ import annotations

import tempfile
from pathlib import Path

import comic_cleaner as cc
from window.basics import (
    APP_NAME, AWAKE_EVERY, CLEAN_ALL_TEXT, CLEAN_ON_OPEN, CONV_ALL_TEXT, CONV_EVERY_TEXT, CONV_ISSUE_TEXT, CONV_TEXT, START_TEXT, STOP_BATCH_TEXT,
    WORK_LOCK, WORK_PREFIX
)
from window.edits import job_sig, needs_check, run_time_left, strip_select
from window.strips import wrap_rows
from window.dialogs import ask_choice
from window.work import drop_work, keep_awake

# ==== the code ====


class PagesPart:
    """Part of App: which pages there are, what state each one is in, the counts, and the issues."""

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
        c.create_rectangle(0, 0, w, h, fill="#888888", width=0)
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

"""The main window, saving pages, whole runs, keys, and closing the program."""
from __future__ import annotations

import time
import traceback
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

from PIL import Image

import comic_cleaner as cc
from window.basics import (
    APP_NAME, APP_TITLE, CLEAN_ALL_TEXT, CONV_AHEAD, FINAL_TEXT, FOLLOW_EVERY, FOLLOW_SHARE, FONT, MUTED, PANEL, QUICK_AHEAD, _PRESS_OWNERS,
    _SLIDE_OWNERS, _TEXT_OWNERS, log_error
)
from window.strips import SHEET_BUTTON_TEXT, make_thumb, middle_cut
from window.dialogs import BatchSummaryDialog, ask_choice
from window.work import drop_work

# ==== the code ====


class BatchPart:
    """Part of App: saving pages, whole runs, keys, and closing the program."""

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
                self, APP_TITLE, ("Quit without saving?\n\n%d cleaned page(s) are not saved yet (page %s%s). They are lost if you quit now; %s\n\nTo keep them, go back and click More \u25be > %s (at the bottom, beside WHOLE BOOK)." % (
                                      len(lost), ", ".join(str(self.jobs.index(j) + 1) for j in lost[:8]), ", ..." if len(lost) > 8 else "",
                                      self._edits_promise(), FINAL_TEXT)) if lost else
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

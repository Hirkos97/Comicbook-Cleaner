"""The main window, working through the pages: clean, convert, push to COMPLETED, and Finalize."""
from __future__ import annotations

import json
import time
import tkinter as tk

import comic_cleaner as cc
from window.basics import APP_TITLE, CLEAN_ALL_TEXT, CLEAN_ON_OPEN, CONV_TEXT, FINAL_TEXT
from window.edits import job_sig, needs_check
from window.dialogs import FinalizeBox, ask_choice, finalize_lines

# ==== the code ====


class FinishPart:
    """Part of App: working through the pages: clean, convert, push to COMPLETED, and Finalize."""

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
                j.thumb_saved = None                        # (v0.37.76: its small picture is made from the new file)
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
                j.thumb_saved = None                        # (v0.37.76: its small picture is made from the new file)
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

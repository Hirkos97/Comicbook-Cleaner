"""The main window, going from page to page, the list of steps with their strengths, and showing a page."""
from __future__ import annotations

import json
import time
import traceback
from dataclasses import asdict
from pathlib import Path

from PIL import Image

import comic_cleaner as cc
import restoration_session as rs
from window.basics import CLEAN_ON_OPEN, FINAL_TEXT, STRENGTH_UI, WAITING_TEXT, _after_ready, log_error, safe_tool
from window.edits import (
    GEOM_KINDS, applied_steps, apply_edit, canvas_row, describe_changes, edit_applied, edit_label, edit_pct, edit_strength, edit_with_pct,
    geometry_job, job_sig, merge_report, needs_check, review_help
)
from window.work import Cleaner

# ==== the code ====


class StepsPart:
    """Part of App: going from page to page, the list of steps with their strengths, and showing a page."""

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

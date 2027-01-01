"""The main window, the notes under the picture, the strips, the contact sheet, test samples, colour, and what the picture shows."""
from __future__ import annotations

import json
import time
import traceback
import tkinter as tk
from dataclasses import asdict, replace
from pathlib import Path
from tkinter import messagebox

from PIL import Image

import comic_cleaner as cc
from window.basics import APP_TITLE, CONV_AHEAD, EDITS_UNSAVED_TEXT, FINAL_TEXT, FIT_MARGIN, _edits_file, log_error, save_edits
from window.edits import (
    ASKED, CANVAS_LABELS, KIND_SHORT, MARK_COLOURS, PROTECT_MARK, RAW_MARK, STATE_COLOURS, after_thumb, describe_changes, edit_label, job_sig, needs_check
)
from window.strips import (
    CARD_TALL, COMP_W, COMP_W_NARROW, PC_INFO_LINES, PICTURE_SHARE, REVIEW_SLOTS, SHEET_BUTTON_TEXT, STRIP_W, belt_order, review_order,
    strip_widths
)
from window.dialogs import COLOUR_REACH, ColourEnrichDialog, ColourMatchDialog, ContactSheet, TestSampleDialog, ask_choice

# ==== the code ====


class ViewPart:
    """Part of App: the notes under the picture, the strips, the contact sheet, test samples, colour, and what the picture shows."""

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
            why = save_edits(self._edits_db)
        except Exception as e:
            log_error("the hand edits of a page could not be kept: %s" % traceback.format_exc())
            why = "%s: %s" % (type(e).__name__, e)
        self._edits_told(why)

    def _edits_promise(self):
        """What happens to the hand fixes of pages that are let go of before they are saved."""
        why = getattr(self, "_edits_unsaved", "")
        return "your hand fixes are lost too, because they can't be remembered right now (%s)." % why if why else "hand fixes are remembered for the next time you process these pages."

    def _edits_told(self, why):
        """v0.37.68: hand edits that can't be kept for later are told once, in a window, and once more when it works again. The edits on the screen are fine either way."""
        was, self._edits_unsaved = getattr(self, "_edits_unsaved", ""), why
        if why and not was:
            self.after(50, lambda: messagebox.showwarning(APP_TITLE, EDITS_UNSAVED_TEXT % (why, _edits_file()), parent=self))
        elif was and not why:
            self.status.configure(text="Your hand edits are being remembered again.")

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
            if any(j.path not in self.thumbs.done or j.thumb_saved is ASKED for j in self.jobs):          # more thumbnails still coming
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
        for k in done_now:                                             # v0.37.76 ('in the picture, the image did not have a border even though the completed did')
            j = self.jobs[k]
            if j.conv and j.thumb_saved is None and self._saved_now(j) and not self._saving(j):
                self.thumbs.add_saved(j, self._out(j))
        self.comp_box.redraw([(k, (after_thumb(self.jobs[k]) if self.jobs[k].conv else self.jobs[k].thumb_clean) or th.get(self.jobs[k].path),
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

"""The main window, which tools are on, reset and undo, similar pages, trim and typing, and remembering hand edits."""
from __future__ import annotations

import json
import traceback
from dataclasses import asdict
from tkinter import messagebox

import numpy as np
from PIL import Image, ImageOps

import comic_cleaner as cc
import restoration_session as rs
from window.basics import (
    APP_TITLE, BLACK_OFF_TEXT, BLACK_ON_TEXT, BOLD_OFF_TEXT, BOLD_ON_TEXT, COLOUR_OFF_TEXT, COLOUR_ON_TEXT, DOTS_OFF_TEXT, DOTS_ON_TEXT,
    ERASER_OFF_TEXT, ERASER_ON_TEXT, FILL_BANNER, FIX_OFF_TEXT, FIX_ON_TEXT, KEEPCOL_OFF_TEXT, KEEPCOL_ON_TEXT, KEEP_OFF_TEXT, KEEP_ON_TEXT,
    MOVE_BANNER, PAINTABLE, PAINT_BANNER, PAINT_RING, PAINT_UNGUARDED, PENCIL_OFF_TEXT, PENCIL_ON_TEXT, PEN_OFF_TEXT, PEN_ON_TEXT,
    RECOVER_OFF_TEXT, RECOVER_ON_TEXT, REDRAW_OFF_TEXT, REDRAW_ON_TEXT, REPAIR_OFF_TEXT, REPAIR_ON_TEXT, SPECKS_OFF_TEXT, SPECKS_ON_TEXT,
    STRENGTH_UI, TAPE_OFF_TEXT, TAPE_ON_TEXT, TEXT_OFF_TEXT, TEXT_ON_TEXT, TINT_OFF_TEXT, TINT_ON_TEXT, TOOL_BANNER, TOOL_LABEL, WHY_BANNER,
    log_error, safe_tool
)
from window.edits import (
    ALIGNED, ALL_SAFE_TEXT, GEOM_KINDS, TINT_THERE, choice_verdict, choices_text, copyable_choices, edit_applied, edit_pct, geometry_job,
    geometry_text, job_sig, load_small, mirror_edit, restore_geometry, room_for_tool, similar_verdict, tint_there
)
from window.dialogs import SimilarPagesDialog, TrimRotateDialog, TypingDialog
from window.work import Cleaner

# ==== the code ====


class UndoPart:
    """Part of App: which tools are on, reset and undo, similar pages, trim and typing, and remembering hand edits."""

    def _sync_tools(self):
        self.var_fix.set(self.fix_mode)
        self.var_keep.set(self.keep_mode)
        self.var_text.set(self.text_mode)
        self.var_colour.set(self.colour_mode)
        self.var_recover.set(self.recover_mode)
        self.var_keepcol.set(self.keepcol_mode)
        self.var_specks.set(self.specks_mode)
        self.var_repair.set(self.repair_mode)
        self.var_redraw.set(self.redraw_mode)
        self.var_tape.set(self.tape_mode)
        self.var_pen.set(self.pen_mode)
        self.var_dots.set(self.dots_mode)
        self.var_black.set(self.black_mode)
        self.var_pencil.set(self.pencil_mode)
        self.var_eraser.set(self.eraser_mode)
        self.var_tone.set(self.tone_mode)
        self.var_bold.set(self.bold_mode)
        self.var_tint.set(self.tint_mode)
        anyon = self.fix_mode or self._other_tool()
        cur = self._cur_tool()
        mode = self._eff_mode(cur)
        self._slider_place(anyon)
        self._page_card_shown(anyon)
        for name, (hint, label) in self.TOOL_HINTS.items():
            if getattr(self, name + "_mode"):
                self.pane_c.set_banner("%s: %s" % (label, TOOL_BANNER[name]))
                break
        else:
            self.pane_c.set_banner("")
        ptool = self._paint_tool()
        painting = ptool is not None and mode == "brush"
        if painting:
            self.pane_c.set_banner("%s: %s" % (self.TOOL_HINTS[ptool][1], PAINT_BANNER))
        brush = ((self.repair_mode or self.pencil_mode or self.eraser_mode) and mode == "brush") or painting
        lasso = False                                                # (v0.37.27: Free-form is gone; Fill area is a click)
        fill = mode == "fill"
        if mode == "move" and cur:
            self.pane_c.set_banner(MOVE_BANNER)
        elif fill and cur:
            self.pane_c.set_banner("%s: %s" % (TOOL_LABEL.get(cur, cur), FILL_BANNER))
        elif mode == "box" and cur in ("pencil", "tone"):
            self.pane_c.set_banner("%s: %s" % (TOOL_LABEL.get(cur, cur), "drag a box round the area" + (" to fill it" if cur == "pencil" else "")))
        if cur is not None:                                          # v0.36.83: the row under the tools: the group's tools and the tool's own controls
            if not self.tools_open:
                self.toggle_tools_section(True)                       # v0.36.85: a tool came on: its controls are shown
            if not self.brush_row.winfo_manager():
                self.brush_row.pack(fill="x")                             # (v0.37.1: at the foot of the FIX TOOLS card)
            for w_ in (self.pencil_box, self.tone_box, self.tint_box, self.chk_guard, self.lbl_tool_hint):
                w_.pack_forget()
            # (v0.37.36: under the card's lines, top to bottom: the pencil's / Contrast's controls, Leave black lines alone, what the tool does;
            #  the group's tools are in the card, right under the groups)
            if self.tone_mode:
                self.tone_box.pack(side="top", anchor="w", pady=(0, 6))
            if self.pencil_mode:
                self.pencil_box.pack(side="top", anchor="w", pady=(0, 6))
            if self.tint_mode:
                self.tint_box.pack(side="top", anchor="w", pady=(0, 6))
            if self.pencil_mode or self.eraser_mode or (painting and PAINTABLE[ptool] not in PAINT_UNGUARDED):
                self.chk_guard.pack(side="top", anchor="w", pady=(0, 6))
            self.lbl_tool_hint.pack(side="top", anchor="w", pady=(2, 0))
        else:
            self.brush_row.pack_forget()
        self._sync_toolbar(cur, mode)
        pc = self.pane_c
        pc.brush_ring = "#ffd60a" if (self.pencil_mode or self.eraser_mode) else (PAINT_RING if painting else "#ff3b30")
        if cur in STRENGTH_UI:                                             # v0.37.22: the brush outline's colour follows this tool's strength
            lo_, hi_, _w_ = STRENGTH_UI[cur]
            pc.brush_level = (self._pct_of(cur) - lo_) / float(max(1, hi_ - lo_))
        else:
            pc.brush_level = None
        pc.brush_fill = (self._pencil_hex() or "#ffd60a") if self.pencil_mode else ("#f4f1e8" if self.eraser_mode else (PAINT_RING if painting else "#ff3b30"))
        if anyon and self.why_mode:                                   # v0.37.31: a tool came on - 'Why?' goes off
            self.why_mode = False
        self.var_why.set(self.why_mode)
        if self.why_mode:
            self.pane_c.set_banner(WHY_BANNER)
            fill = True
        self.pane_c.set_fix_mode((anyon and mode != "move") or self.why_mode, brush=brush and not self.why_mode, lasso=lasso, fill=fill)   # (brush includes a box tool painted, v0.36.79; lasso:
        #                                                                       v0.36.83; v0.37.29: Move - the picture pans, the tool stays chosen)
        for b, on, t_on, t_off in ((self.btn_fix, self.fix_mode, FIX_ON_TEXT, FIX_OFF_TEXT),
                                   (self.btn_keep, self.keep_mode, KEEP_ON_TEXT, KEEP_OFF_TEXT),
                                   (self.btn_text, self.text_mode, TEXT_ON_TEXT, TEXT_OFF_TEXT),
                                   (self.btn_colour, self.colour_mode, COLOUR_ON_TEXT, COLOUR_OFF_TEXT),
                                   (self.btn_recover, self.recover_mode, RECOVER_ON_TEXT, RECOVER_OFF_TEXT),
                                   (self.btn_keepcol, self.keepcol_mode, KEEPCOL_ON_TEXT, KEEPCOL_OFF_TEXT),
                                   (self.btn_specks, self.specks_mode, SPECKS_ON_TEXT, SPECKS_OFF_TEXT),
                                   (self.btn_repair, self.repair_mode, REPAIR_ON_TEXT, REPAIR_OFF_TEXT),
                                   (self.btn_redraw, self.redraw_mode, REDRAW_ON_TEXT, REDRAW_OFF_TEXT),
                                   (self.btn_tape, self.tape_mode, TAPE_ON_TEXT, TAPE_OFF_TEXT),
                                   (self.btn_pen, self.pen_mode, PEN_ON_TEXT, PEN_OFF_TEXT),
                                   (self.btn_dots, self.dots_mode, DOTS_ON_TEXT, DOTS_OFF_TEXT),
                                   (self.btn_black, self.black_mode, BLACK_ON_TEXT, BLACK_OFF_TEXT),
                                   (self.btn_pencil, self.pencil_mode, PENCIL_ON_TEXT, PENCIL_OFF_TEXT),
                                   (self.btn_eraser, self.eraser_mode, ERASER_ON_TEXT, ERASER_OFF_TEXT),
                                   (self.btn_tint, self.tint_mode, TINT_ON_TEXT, TINT_OFF_TEXT),
                                   (self.btn_bold, self.bold_mode, BOLD_ON_TEXT, BOLD_OFF_TEXT)):
            if not str(b.cget("image")):                   # text fallback only (no icon)
                b.configure(text=t_on if on else t_off)

    @safe_tool("Revert")
    def keep_marked(self, box):
        """Revert inside the box. Where a hand fix was made, go back to the automatic cleaning; where there is none,
        show the ORIGINAL scan again (soft edge)."""
        job = self._cur()
        if job is None or job.ref is None or job.clean is None or job.ref.shape != job.clean.shape:
            self.status.configure(text=self._tool_unavailable(job, "Revert"))
            return
        cur = job.clean.astype(np.float32) / 255.0
        target, what, key = job.ref.astype(np.float32) / 255.0, "the original scan", "keeps"
        base = getattr(job, "base", None)
        if base is not None and base.shape == job.clean.shape:
            H, W = cur.shape[:2]
            x0, y0, x1, y1 = int(box[0] * W), int(box[1] * H), int(box[2] * W), int(box[3] * H)
            reg = (slice(max(y0, 0), max(y1, 1)), slice(max(x0, 0), max(x1, 1)))
            if cur[reg].size and float(np.abs(cur[reg] - base[reg].astype(np.float32) / 255.0).mean()) > 0.003:
                target, what, key = base.astype(np.float32) / 255.0, "the automatic cleaning (hand fix undone)", "reverts"
        out, n = cc.keep_region(target, cur, box)
        edit = {"kind": "keep", "box": tuple(box)}
        if n and self._paint and self._paint.get("poly"):               # v0.36.83: a free-form outline: reverted inside it only
            out, n = cc.limit_to_poly(cur, out, self._paint["poly"])
            edit["poly"] = self._paint["poly"]
        if not n:
            self.status.configure(text="That box was too small. Drag a larger box.")
            return
        out8 = cc.to_u8(out)
        job.history.append((job.clean, dict(job.report)))
        job.edits.append(edit)
        self._persist_edits(job)
        job.clean = out8
        job.report = dict(job.report, **{key: int(job.report.get(key, 0)) + 1})
        job.last_fix, job.peek = None, False
        self.pane_c.title = self._done_title()
        self.pane_c.set_image(Image.fromarray(job.clean))
        self.pane_c.set_marks(None, None)
        self._set_info(self._describe(job.report))
        self._refresh_changes(job, self.idx)
        self._set_fix_buttons()
        self.status.configure(text="Reverted to %s inside that box. Z undoes, V compares." % what)

    def _set_box(self, x0, y0, x1, y1):
        """A box was dragged round a stain: fix it at once, finding the clean colour automatically."""
        job = self._cur()
        if job is None:
            return
        self._new_mark()
        dragged = (x0, y0, x1, y1)
        if not (self.pencil_mode or self.tone_mode):
            x0, y0, x1, y1 = room_for_tool((x0, y0, x1, y1), job.clean.shape)
        if self.pencil_mode:                                         # v0.36.83: Add colour with a box fills it
            self.pencil_area_marked([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
            return
        if self.tone_mode:
            self.tone_marked(poly=[(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
            return
        if self.keep_mode:
            self.keep_marked((x0, y0, x1, y1))
            return
        if self.text_mode:
            self.text_marked((x0, y0, x1, y1))
            return
        if self.colour_mode:
            self.colour_marked((x0, y0, x1, y1))
            return
        if self.recover_mode:
            self.recover_marked((x0, y0, x1, y1))
            return
        if self.bold_mode:
            self.bold_marked((x0, y0, x1, y1))
            return
        if self.keepcol_mode:
            self.keepcol_marked((x0, y0, x1, y1))
            return
        if self.specks_mode:
            self.specks_marked((x0, y0, x1, y1))
            return
        if self.redraw_mode:
            self.redraw_marked((x0, y0, x1, y1))
            return
        if self.tape_mode:
            self.tape_marked((x0, y0, x1, y1))
            return
        if self.tint_mode:
            self.tint_marked((x0, y0, x1, y1))
            return
        if self.protect_mode:
            self.protect_marked(dragged)
            return
        if self.pen_mode:
            self.pen_marked((x0, y0, x1, y1))
            return
        if self.dots_mode:
            self.dots_marked((x0, y0, x1, y1))
            return
        if self.black_mode:
            self.black_marked(box=(x0, y0, x1, y1))
            return
        job.spot_box, job.spot_ref, job.last_fix = (x0, y0, x1, y1), None, None
        self.pane_c.set_marks(job.spot_box, None)
        self.fix_marked()

    def _set_ref(self, x, y):
        """A click on a spot with the correct colour: redo the fix of the last box with that colour."""
        job = self._cur()
        if getattr(self, "protect_mode", False) and self._unprotect_at(x, y):
            return
        if job is not None and self.black_mode:
            self.black_marked(pt=(x, y))
            return
        if job is None or self._other_tool():
            return
        paint = first = None
        if job.spot_box is not None:                                 # v0.37.57: nothing was found under a brush stroke / in a filled area: now with this colour,
            paint = getattr(job, "last_paint", None)                 # still only there
        elif job.last_fix is not None:                               # redo the automatic fix with the chosen colour
            box, paint = job.last_fix, getattr(job, "last_paint", None)
            first = (job.clean, dict(job.report), list(job.edits), list(job.history), box, paint)
            self.undo_fix()
            job.spot_box = box
        if job.spot_box is None:
            self.status.configure(text="First mark the stain, then click a spot with the correct colour if needed.")
            return
        job.spot_ref = (x, y)
        self.pane_c.set_marks(job.spot_box, job.spot_ref)
        self._paint = paint                                          # v0.36.79: the painted fix is redone under its own stroke
        try:
            self.fix_marked()
        finally:
            self._paint = None
        if first is not None and len(job.edits) < len(first[2]):     # v0.37.54: nothing could be done with that colour: the first fix stays (it was gone)
            said = self.status.cget("text")
            job.clean, job.report, job.edits, job.history = first[:4]
            job.spot_box = job.spot_ref = None
            self._persist_edits(job)
            self._show_state(job, "That colour did not fit the stain, so the first fix is kept. Click another spot, or Z takes it off. (%s)" % said)
            job.last_fix, job.last_paint = first[4], first[5]

    def fix_marked(self):
        """Fix the stain in the marked box (clean colour: the one clicked, else found automatically)."""
        job = self._cur()
        if job is None or not job.spot_box:
            return
        auto = job.spot_ref is None
        self.status.configure(text="Fixing the stain...")
        self.update_idletasks()
        try:
            orig = job.ref
            if orig is None:                                    # (a page opened from its saved copy: the original kept for the slider)
                pic = self._aligned()
                orig = np.asarray(pic.convert("RGB")) if pic is not None else None
            orig = orig.astype(np.float32) / 255.0 if orig is not None and orig.shape == job.clean.shape else None
            out, st = cc.fix_spot(job.clean.astype(np.float32) / 255.0, job.spot_box, job.spot_ref, orig=orig)
        except Exception as e:
            traceback.print_exc()
            messagebox.showerror(APP_TITLE, "Could not fix that spot: %s" % e)
            return
        if auto and not (st.get("fixed_area") and self._shows(out, job.spot_box)):                   # v0.37.59: you marked it, so it is done
            box, paint = tuple(job.spot_box), self._paint
            if self._insist("fix", box):
                job.last_fix, job.last_paint = box, paint       # (a click for the colour redoes it, as after any automatic fix)
                job.spot_box = job.spot_ref = None
                self.status.configure(text=self.status.cget("text") + " Wrong colour? %s a spot that has the right one." % ("Hold Alt and click" if paint else "Click"))
                return
            said = self.status.cget("text")
            st = {}
        if not st.get("fixed_area"):
            job.last_paint = self._paint                            # (v0.37.57: a click for the colour works in this area or under this stroke)
            self.status.configure(text=(
                ("%s To give it another colour, %s a spot that has it." % (said, "hold Alt and click" if self._paint else "click")) if auto else
                "Nothing there is close enough to that colour. Pick a spot of the same ink, or mark closer round the stain."))
            self._set_fix_buttons()
            return
        out, edit = self._painted(job.clean, out, {"kind": "fix", "box": tuple(job.spot_box), "ref": (tuple(job.spot_ref) if job.spot_ref else None)})
        if out is None:
            self.status.configure(text=ALL_SAFE_TEXT if self.__dict__.get("_all_safe") else "Nothing changed under the stroke: paint over the stain itself.")
            job.spot_box = job.spot_ref = None
            self.pane_c.set_marks(None, None)
            return
        job.history.append((job.clean, dict(job.report)))
        job.edits.append(edit)
        self._persist_edits(job)
        job.clean = cc.to_u8(out)
        job.report = dict(job.report, fixes=int(job.report.get("fixes", 0)) + 1)
        job.last_fix = job.spot_box if auto else None
        job.last_paint = pt_ = self._paint if auto else None    # v0.36.79: a click for the colour redoes the painted fix with the same stroke
        job.spot_box = job.spot_ref = None
        job.peek = False
        self.pane_c.title = self._done_title()
        self.pane_c.set_image(Image.fromarray(job.clean))
        self.pane_c.set_marks(None, None)
        self._set_info(self._describe(job.report))
        self._refresh_changes(job, self.idx)
        self._set_fix_buttons()
        self._made(job, edit)
        self.status.configure(text="Yellowed paper made white. Want another colour? %s a spot that has it. Z undoes, V compares." % (
            "Hold Alt and click" if pt_ else "Click") if st.get("white") else (
            "Stain fixed with a clean colour found next to it. Wrong colour? %s a spot that has the correct one. "
            "Z undoes, V compares." % ("Hold Alt and click" if pt_ else "Click") if auto else "Stain fixed with the colour you clicked. Z undoes, V compares."))

    def _show_state(self, job, text):
        """Show the page's current picture and notes after a reset / undo."""
        job.last_fix, job.peek = None, False
        self.pane_c.title = self._done_title()
        self.pane_c.set_image(Image.fromarray(job.clean))
        self.pane_c.set_marks(None, None)
        self._set_info(self._describe(job.report))
        self._refresh_changes(job, self.idx)
        self._set_fix_buttons()
        self.status.configure(text=text)

    def full_reset(self):
        """Put the page back to how it was first cleaned: every hand fix, step tick-box choice and page strength is taken off and any tool
        in use is switched off. Nothing is lost for good: Undo (Z) brings it all back (a settings change needs the page cleaned once more).
        Hand edits and save tracking stay consistent: the edits file is updated, and the change is kept when the page is left."""
        if self._convert_blocks():
            return
        job = self._cur()
        if job is None or job.base is None:
            return
        if not job.done.is_set():
            self.status.configure(text="Reset page: wait until the page has finished cleaning, then try again.")
            return
        baked = bool(job.baked)                                     # (v0.37.53: fixes that are part of the picture: only cleaning takes them off)
        settings = bool(job.overrides) or job.preset is not None or baked
        if not (job.edits or job.history or settings or self._rerun_id is not None):
            self.status.configure(text="Nothing to reset: this page is already as first cleaned.")
            return
        if self._rerun_id is not None:                              # a tick-box change still waiting to be cleaned: it goes too
            self.after_cancel(self._rerun_id)
            self._rerun_id = None
            self._pending_n = 0
            self.assistant.set_pending(0)
            settings = True
        for t in self.TOOL_HINTS:                                   # a half-made box or a tool still on is dropped
            setattr(self, t + "_mode", False)
        job.spot_box = job.spot_ref = None
        self._sync_tools()
        job.reset_snap = {"edits": json.loads(json.dumps(job.baked + job.edits, default=list)), "overrides": dict(job.overrides), "preset": job.preset,
                          "clean": job.clean, "report": dict(job.report), "history": list(job.history), "step_undo": list(job.step_undo),
                          "generation": None if baked else job.generation,
                          "aligned": tuple(getattr(job, n) for n in ALIGNED), "pre_geom": job.pre_geom,
                          "steps": job.steps.to_dict() if job.steps is not None else None}
        job.edits, job.baked, job.history, job.step_undo = [], [], [], []
        job.overrides, job.preset, job.steps = {}, None, None
        job.replay_msg = ""
        self._persist_edits(job)
        if settings:
            self.status.configure(text="Reset page: cleaning this page again with its default settings...")
            self.reprocess_current()
            return
        if job.pre_geom is not None:                                # a hand trim / rotate is taken off with everything else
            restore_geometry(job, (job.pre_geom, None))
            try:
                self.fit()
            except Exception:
                pass
        job.clean, job.report = job.base, dict(job.base_report or job.report)
        self._show_state(job, "Reset page: the page is back as first cleaned. Undo (Z) brings your fixes back.")

    def _undo_full_reset(self, job):
        snap, job.reset_snap = job.reset_snap, None
        same = (job.overrides == snap["overrides"] and job.preset == snap["preset"] and job.generation == snap["generation"]
                and job.done.is_set())
        job.edits = json.loads(json.dumps(snap["edits"]))
        for e in job.edits:                                         # JSON turns tuples into lists: put the boxes back as tuples
            for k in ("box", "ref"):
                if isinstance(e.get(k), list):
                    e[k] = tuple(e[k])
            if isinstance(e.get("pts"), list):
                e["pts"] = [tuple(p) for p in e["pts"]]
        job.overrides, job.preset = dict(snap["overrides"]), snap["preset"]
        job.steps = (rs.RestorationSession.from_dict(snap["steps"], lambda j=job: j.edits, asdict(cc.Options())) if snap.get("steps") else None)
        job.step_undo = list(snap.get("step_undo", []))
        if snap.get("raw"):                                         # v0.37.59: it was a converted page with fixes: that again
            job.raw = True
            job.want_sig = job_sig(job)
            self._persist_edits(job)
            self.status.configure(text="Re-clean undone: the converted page with your fixes is back.")
            self.reprocess_current()
            return
        self._persist_edits(job)
        if snap["generation"] is None and job.base is not None and job.done.is_set() and job.overrides == snap["overrides"] and job.preset == snap["preset"]:
            Cleaner._replay(job)                                    # v0.37.53: after Re-clean: the page is there without its fixes, so only they are put back
            self._show_state(job, "Re-clean undone: %d hand fix(es) are back on the page." % len(job.edits))
            return
        if same:
            job.clean, job.report, job.history = snap["clean"], snap["report"], list(snap["history"])
            if snap.get("aligned") is not None:
                restore_geometry(job, (snap["aligned"], snap.get("pre_geom")))
                try:
                    self.fit()
                except Exception:
                    pass
            self._show_state(job, "Full reset undone.")
            return
        self.status.configure(text="Undoing the full reset: cleaning this page again with its earlier settings and fixes...")
        self.reprocess_current()

    @safe_tool("Set true black")
    def black_marked(self, pt=None, box=None):
        """Click-to-set true black: the clicked spot (or dragged box) becomes the page's black; see cc.set_black_point for the guardrails."""
        job = self._cur()
        if job is None or job.clean is None:
            self.status.configure(text=self._tool_unavailable(job, "Set true black"))
            return
        self._new_mark()
        out, info = cc.set_black_point(job.clean.astype(np.float32) / 255.0, pt=pt, box=box)
        if not info.get("applied") or not self._shows(out, box):
            self._insist("setblack", box, **({"pt": (round(float(pt[0]), 5), round(float(pt[1]), 5))} if pt is not None else {}))
            return
        edit = {"kind": "setblack"}
        if box is not None:
            edit["box"] = tuple(box)
        else:
            edit["pt"] = (round(float(pt[0]), 5), round(float(pt[1]), 5))
        b = info["black"]
        if info.get("mode") == "tinted":
            msg = ("Dark tinted ink turned black (the spot was %d/%d/%d; %.1f%% of the page changed: the connected area of that colour only). "
                   "Z undoes, V compares." % (tuple(round(255 * v) for v in b) + (100 * info.get("share", 0.0),)))
        else:
            msg = ("True black set (the spot was %d/%d/%d, now 0/0/0; paper and light colours unchanged). "
                   "Z undoes, V compares." % tuple(round(255 * v) for v in b))
        self._commit_edit(out, "black_clicks", msg, edit)

    def rotate_mode(self):
        """How a hand rotation treats the corners: the same setting as the automatic straightening."""
        job = self._cur()
        m = getattr(job.opts if job is not None and job.opts is not None else self.opts, "rotate_edges", "pad")
        return m if m in ("pad", "same", "crop") else "pad"

    def apply_to_similar(self, edits=None, tint_only=False):
        """v0.37.31 ('fix once, apply to the whole book'; first for Trim / rotate): offer the trim / rotate of the page on screen to the other pages of the same
        book that look like they need it (SimilarPagesDialog). `edits`: the ones just made (default: this page's trim / rotate edits)."""
        job = self._page()                                       # (the page on screen, also when only its saved copy is shown)
        if job is None or self.auto_accept:
            self.status.configure(text="Apply to similar pages: pause the run first." if self.auto_accept else "")
            return None
        own_only = edits is not None                             # (from Trim / rotate: only the trim / rotate just made)
        if edits is None:
            edits = [e for e in job.edits if e.get("kind") in GEOM_KINDS and e.get("enabled", True) is not False]
        edits = [{k: v for k, v in e.items() if k not in ("id", "skipped", "enabled")} for e in edits if e.get("kind") in GEOM_KINDS]
        ov, tone = ({}, []) if own_only else copyable_choices(job)  # v0.37.38: and the page's own choices
        if tint_only:                                               # v0.37.63: from Remove tint's own button
            edits, ov, tone = [], {}, [e for e in tone if e.get("kind") == "untint"]
        if not edits and not ov and not tone:
            self.status.configure(text="Apply to similar pages: this page has nothing of its own to copy - no trim / rotate (M), page type, colour "
                                       "enrichment, colour match, whole-page contrast / light or whole-page Remove tint.")
            return None
        src = load_small(job.path)
        if src is None:
            self.status.configure(text="Apply to similar pages: this page's scan could not be read.")
            return None
        book = job.rel.parts[0] if len(job.rel.parts) > 1 else None
        raw = bool(getattr(job, "raw", False))                       # v0.37.63: from a converted page to the other converted pages (only what is a fix)
        if raw:
            ov, edits = {}, []
        cands = [j for j in self.jobs if j is not job and ((j.conv and not (j.edits or j.baked)) or j.raw if raw else not j.conv and not j.raw) and j.state != "skipped"
                 and (j.rel.parts[0] if len(j.rel.parts) > 1 else None) == book]
        if not cands:
            self.status.configure(text="Apply to similar pages: there are no other pages in this book.")
            return None
        self.status.configure(text="Comparing %d page(s) with this one..." % len(cands))
        self.update_idletasks()
        rows = []
        for j in cands:
            img = load_small(j.path)
            own = [e for e in j.edits if e.get("kind") in GEOM_KINDS]
            pick, mir, why = True, False, ""
            if img is None:
                pick, mir, why = False, False, "could not be read"
            elif edits:
                pick, mir, why = similar_verdict(src, img, edits)
                if own:
                    pick, why = False, "has its own trim / rotate already"
            tints = [e for e in tone if e.get("kind") == "untint"]
            if tints and img is not None and (raw or len(tints) == len(tone) and not ov):     # v0.37.63: is that tint on the page (as it is now)?
                now, at_ = img, (self._dst(j) if not raw and j.state == "saved" else None)
                try:
                    now = np.asarray(ImageOps.contain(Image.fromarray(cc.read_working(at_)), (700, 700))) if at_ is not None and at_.exists() else img
                except Exception:
                    now = img
                share = tint_there(now, tints)
                has = any(e.get("kind") == "untint" and e.get("whole") for e in j.edits)
                p2 = share >= TINT_THERE and not has
                w2 = "has its own Remove tint already" if has else ("the tint is on %d%% of it" % round(100 * share) if share >= 0.01 else "that tint is not on it")
                pick, why = (pick and p2), ("%s; %s" % (why, w2) if why else w2)
            elif (ov or tone) and img is not None:
                p2, w2 = choice_verdict(job, j, ov, tone)
                pick, why = (pick and p2), ("%s; %s" % (why, w2) if why else w2)
            rows.append({"job": j, "name": j.rel.name, "pick": pick, "mirrored": mir, "why": why,
                         "thumb": Image.fromarray(img) if img is not None else None})
        n = sum(1 for r in rows if r["pick"])
        self.status.configure(text="%d of %d page(s) look like they need the same." % (n, len(rows)))
        what = "; ".join([geometry_text(e) for e in edits] + ([choices_text(ov, tone)] if (ov or tone) else []))
        return SimilarPagesDialog(self, rows, edits, lambda rs, es: self._apply_similar(rs, es, ov, tone), what=what)

    def _apply_similar(self, rows, edits, ov=None, tone=None):
        """Add the edits to each picked page: a processed page is processed again with them, the others get them when they are processed.
        v0.37.38: also this page's own choices (`ov`: page type, enrichment, colour match) and its whole-page Contrast / light edits (`tone`)."""
        self._stash(self._page())
        ov, tone = dict(ov or {}), list(tone or [])
        again = 0
        for r in rows:
            j = r["job"]
            for k_, v_ in ov.items():
                self._set_override(j, k_, v_)
            if ov:
                j.opts = self._job_opts(j)
                j.want_sig = job_sig(j)
            new = [mirror_edit(e) if r.get("mirrored") else json.loads(json.dumps(e)) for e in edits] + [json.loads(json.dumps(e)) for e in tone]
            for e in new:
                e.pop("id", None)
                e["copied"] = True                              # (from another page: 'Apply to similar pages')
            if getattr(j, "conv", False):                         # v0.37.63: a converted page: the original with this fix on it (as when a fix tool is used on it)
                j.raw, j.conv, j.conv_asked = True, False, False
                j.state, j.error = "saved", None
                j.preset, j.overrides, j.steps, j.opts, j.step_undo, j.reset_snap = None, {}, None, None, [], None
                j.want_sig, j.kept, j.clean, j.base = job_sig(j), None, None, None
            j.edits.extend(new)
            self._ensure_ids(j)
            self._persist_edits(j)
            if j.state == "saved":
                j.generation = -1
                j.resave, j.resave_asked = True, False
                again += 1
        if again:
            self._start_resave()
        self._sync_counts()
        what = "; ".join([geometry_text(e) for e in edits] + ([choices_text(ov, tone)] if (ov or tone) else [])) or "nothing"
        self.status.configure(text="%s: given to %d page(s)%s. Each can undo it on its own in its Changes list." % (
            what[:1].upper() + what[1:], len(rows), ("; %d processed page(s) are being processed again" % again) if again else ""))
        return len(rows)

    def open_trim_rotate(self):
        if self._fix_converted(self.open_trim_rotate):
            return
        if self._when_tools_ready(self.open_trim_rotate):
            return
        job = self._cur()
        if job is None or job.clean is None or not job.done.is_set():
            self.status.configure(text="Trim / rotate: wait until the page has finished cleaning.")
            return
        for t in self.TOOL_HINTS:                                   # a tool left on would take the clicks meant for the window
            setattr(self, t + "_mode", False)
        self._sync_tools()
        self._select_tool_row("trim")
        TrimRotateDialog(self, job, self.apply_geometry)

    @safe_tool("Trim / rotate")
    def apply_geometry(self, edits):
        """Put the dialog's trim / rotate edits on the page (each one undoable with Z). Returns True when something was done."""
        job = self._cur()
        if job is None or job.clean is None:
            return False
        done, texts = 0, []
        for e in edits:
            before = (job.clean, dict(job.report))
            g = geometry_job(job, e)
            if g is None:
                self.status.configure(text="Trim / rotate: that cannot be done (strips cut can take at most 40% across, a border added at most 30% of a side, and the page "
                                               "must stay at least 64 px).")
                break
            new8, delta, snap = g
            job.history.append(before + (snap,))
            job.edits.append(e)
            if e.get("kind") == "trim":
                try:
                    size_ = (before[0].shape[1], before[0].shape[0])
                    self._sess(job).set_crop_rect(rs.rect_from_frac(e["frac"], size_), size_)
                except Exception:
                    pass
            job.clean = new8
            job.report = dict(job.report, geometry=int(job.report.get("geometry", 0)) + 1,
                              geometry_text=(job.report.get("geometry_text", "") + "; " if job.report.get("geometry_text") else "") + delta["geometry_text"])
            texts.append(delta["geometry_text"])
            done += 1
        if not done:
            return False
        self._persist_edits(job)
        job.last_fix, job.peek = None, False
        self.pane_c.title = self._done_title()
        self.pane_c.set_image(Image.fromarray(job.clean))
        self.pane_c.set_marks(None, None)
        self._set_info(self._describe(job.report))
        self._refresh_changes(job, self.idx)
        self._set_fix_buttons()
        try:
            self.fit()
        except Exception:
            pass
        self.status.configure(text="Page %s. Z undoes." % "; ".join(texts))
        return True

    # ---- v0.37.47: typing put over the scan
    def _typing_job(self, what, fn):
        """The page on screen, ready for `what` (its scan and cleaned page in memory), or None (the reason is in the status line, or `fn` runs when it is)."""
        if self.auto_accept or self._convert_blocks() or self._raw_blocks():
            return None
        if self._when_tools_ready(fn):
            return None
        job = self._cur()
        if job is None or job.orig is None or not job.done.is_set():
            self.status.configure(text="%s: wait until the page has finished cleaning, then try again." % what)
            return None
        return job

    def open_typing(self):
        job = self._typing_job("Remove typing", self.open_typing)
        if job is None:
            return
        for t in self.TOOL_HINTS:                                   # a tool left on would take the clicks meant for the window
            setattr(self, t + "_mode", False)
        self._sync_tools()
        TypingDialog(self, job, self.apply_typing)

    def remove_ia(self):
        """Page > Remove Internet Archive text and logo: looked for first (a second or two); nothing is changed unless it is clearly there."""
        job = self._typing_job("Remove Internet Archive text", self.remove_ia)
        if job is None:
            return
        old = cc.parse_untype(job.overrides.get("untype", ""))
        if "ia" in old:
            self.status.configure(text="The Internet Archive's text is already taken off this page. Undo (Z) or Reset page brings it back.")
            return
        self.status.configure(text="Looking for the Internet Archive's text and logo...")
        self.update_idletasks()
        try:
            _m, i, fit = cc.find_ia(job.orig)
        except Exception:
            log_error("Remove Internet Archive text: " + traceback.format_exc())
            i, fit = {"letters": 0}, None
        if not i["letters"] and fit is None:
            self.status.configure(text="No Internet Archive text or logo was found on this page, so nothing was changed. For other typing: Repair > Typing.")
            return
        words = "%s%s" % ("%d letters" % i["letters"] if i["letters"] else "no letters", " and the logo" if fit is not None else
                          " (the logo was not clearly found, so that part is left alone)")
        self.apply_typing(job, cc.format_untype(["ia"] + old), "Internet Archive: " + words)

    def apply_typing(self, job, spec, words=None):
        """Take the typing `spec` names off this page (kept as a choice of this page) and clean it again from the scan. Z undoes. True when done."""
        if job is not self._cur() or not job.done.is_set() or self.auto_accept:
            self.status.configure(text="Remove typing: another page is on screen or being cleaned now. Go back to the page and try again.")
            return False
        if spec == job.overrides.get("untype", ""):
            return True
        before = self._step_snapshot(job)
        self._set_override(job, "untype", spec or None)
        if before is not None:
            job.step_undo.append({"snap": before, "hist": len(job.history), "go": True})
            del job.step_undo[:-40]
        self.reprocess_current()
        self.status.configure(text=((words + " taken off. ") if words else "Typing taken off. " if spec else "The typing is put back. ") +
                              "The page is cleaned again from the scan (some seconds). Z undoes.")
        return True

    def undo_fix(self):
        if self._convert_blocks():
            return
        job = self._cur()
        if job is None:
            return
        job.step_undo = [u for u in job.step_undo if u["hist"] <= len(job.history)]
        if job.step_undo and job.step_undo[-1]["hist"] == len(job.history) and job.done.is_set():
            u = job.step_undo.pop()                                  # v0.36.65: the last thing done was a change to the step list: take that back first
            if u.get("fix"):                                         # v0.37.61: ... or to the strength of one of the fixes
                i = next((k for k, e in enumerate(job.edits) if e.get("id") == u["fix"].get("id")), None)
                if i is not None:
                    self._change_edit(job, i, u["fix"], "The strength of that fix is back at %d%%." % edit_pct(u["fix"]))
                self._set_fix_buttons()
                return
            b_e, b_o = self._edits_key(job), dict(job.overrides)
            self._step_restore(job, u["snap"])
            self._after_steps(job, b_e, b_o, "Last change to the steps undone.")
            if u.get("go") and job.overrides != b_o:                 # v0.37.47: Remove typing cleaned the page at once, so taking it back does too
                self.reprocess_current()
                self.status.configure(text="The typing is back: the page is cleaned again from the scan as it was.")
            self._set_fix_buttons()
            return
        if not job.history:
            if job.reset_snap and job.done.is_set():
                self._undo_full_reset(job)
            return
        entry = job.history.pop()
        self._redo_ok(job)                                          # (what an earlier Undo took off stays only while nothing else was done)
        undone = {"before": entry[0], "after": job.clean, "report": job.report}
        job.clean, job.report = entry[0], entry[1]
        if len(entry) > 2:                                          # the undone edit was a trim / rotate: the aligned pictures go back too
            restore_geometry(job, entry[2])
            try:
                self.fit()
            except Exception:
                pass
        for k in range(len(job.edits) - 1, -1, -1):                 # the last edit that is applied (switched-off boxes have no history entry)
            if edit_applied(job.edits[k]):
                undone["edit"] = job.edits.pop(k)
                if k == len(job.edits):                             # v0.37.61: Redo puts it back at the end
                    job.redo.append(undone)
                    del job.redo[:-20]
                break
        self._persist_edits(job)
        job.last_fix, job.peek = None, False
        self.pane_c.title = self._done_title()
        self.pane_c.set_image(Image.fromarray(job.clean))
        self._set_info(self._describe(job.report))
        self._refresh_changes(job, self.idx)
        self._set_fix_buttons()
        self.status.configure(text="Last fix undone. Redo (Ctrl + Y) puts it back.")

    def _fit_info(self, info=None):
        """The summary under the images: one line (v0.36.85; the Changes list and the report have the full detail)."""
        try:
            w = (info.winfo_width() if info is not None else self.winfo_width()) - 420 - (self.btn_tools.winfo_reqwidth() + 10 if hasattr(self, "btn_tools") else 0)
            self._info_wrap = max(240, w)
            self.lbl_info.configure(wraplength=self._info_wrap)
            self._set_info(self._info_full)
        except Exception:
            pass

    def _changes_said(self, text):
        """v0.37.53 ('summarized by type of change enacted'): the list was drawn: its summary goes to the top of the step list."""
        self._sum_text = text
        self._set_info(getattr(self, "_info_full", ""))

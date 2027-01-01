"""The main window, the fix tools: picking one, its size and strength, and what each does with a mark."""
from __future__ import annotations

import math
import tkinter as tk
from tkinter import ttk

import numpy as np
from PIL import Image

import comic_cleaner as cc
from window.basics import (
    BLACK_HINT, BLEND_KINDS, BOLD_HINT, CLEAN_ALL_TEXT, COLOUR_HINT, DOTS_HINT, ERASER_HINT, FIX_HINT, GROUP_TOOLS, KEEPCOL_HINT, KEEP_HINT,
    MATCH_RANGE, MOVE_HINT, PAINTABLE, PAINT_UNGUARDED, PENCIL_HINT, PEN_HINT, PROTECT_HINT, RECOVER_DEFAULT, RECOVER_HINT, REDRAW_HINT,
    REPAIR_HINT, SPECKS_HINT, STRENGTH_MAX, STRENGTH_MIN, STRENGTH_UI, SUB_HINT, TAPE_HINT, TEXT_HINT, TINT_HINT, TONE_HINT, TOOL_GROUP,
    TOOL_GROUPS, TOOL_LABEL, TOOL_MODES, WHY_HINT, _TEXT_OWNERS, _box_chroma, card_rows_for, mark_choices_for, safe_tool
)
from window.edits import (
    ALL_SAFE_TEXT, GEOM_KINDS, INSIST_KEY, dots_params, edit_applied, edit_covers, edit_label, edit_mask, keep_safe, mask_at, protect_rings,
    spots_fix, tape_params
)
from window.dialogs import WhyPopup

# ==== the code ====


class ToolsPart:
    """Part of App: the fix tools: picking one, its size and strength, and what each does with a mark."""

    # -- review tools: next flagged page, mark + fix a stain, undo, peek
    def _cur(self):
        """The page on screen with its cleaned picture in memory, or None. v0.37.48: None too when the main window is empty (after the last page): Z, Reset
        page and the tools worked on the page you could no longer see, so a page just saved was changed behind your back and 'not saved yet' at Quit."""
        if getattr(self, "_finished", False) and not self.auto_accept:
            return None
        if 0 <= self.idx < len(self.jobs) and self.jobs[self.idx].clean is not None:
            return self.jobs[self.idx]
        return None

    TOOL_HINTS = {"black": (BLACK_HINT, "Set true black"), "fix": (FIX_HINT, "Fix stain on art"), "text": (TEXT_HINT, "Clean text box"), "keep": (KEEP_HINT, "Revert"),
                  "colour": (COLOUR_HINT, "Strengthen colour"), "recover": (RECOVER_HINT, "Recover faded colour"), "keepcol": (KEEPCOL_HINT, "Keep colour"), "specks": (SPECKS_HINT, "Spots"),
                  "repair": (REPAIR_HINT, "Repair tear / crease"), "redraw": (REDRAW_HINT, "Redraw lettering"),
                  "tape": (TAPE_HINT, "Remove tape smudge"), "dots": (DOTS_HINT, "Fill white dots"), "pen": (PEN_HINT, "Pen / pencil mark"),
                  "pencil": (PENCIL_HINT, "Add colour"), "eraser": (ERASER_HINT, "Eraser"), "tint": (TINT_HINT, "Remove tint"), "protect": (PROTECT_HINT, "Protect"), "tone": (TONE_HINT, "Contrast / light"),
                  "bold": (BOLD_HINT, "Bold text")}

    def _toggle_tool(self, name):
        """Switch one hand-fix tool on / off (only one can be on at a time)."""
        attr = name + "_mode"
        if not getattr(self, attr) and self._fix_converted(name):
            return
        if getattr(self, "_tools_lazy", False) and self._cur() is None and not getattr(self, attr):
            self._prepare_tools(name)                               # the saved copy is on screen: get the tools ready, then switch this one on
            return
        if self._cur() is None and not getattr(self, attr):
            # v0.37.23 #8 ('A tool click auto-activates edit mode'): a saved page on screen is made ready for the tools, then the tool comes on
            j_ = self.jobs[self.idx] if 0 <= self.idx < len(self.jobs) and not self._finished else None
            if j_ is not None and not j_.conv and j_.state == "saved" and not self.auto_accept:
                self._prepare_tools(name)
            else:
                self.status.configure(text="Open a cleaned page first: the fix tools work on a cleaned page (%s cleans the pages that wait)." % CLEAN_ALL_TEXT)
            return
        new = not getattr(self, attr)
        if new and self.var_mark.get() == "move":                   # v0.37.42: picking a tool ends Move - the tool is meant to work
            self.var_mark.set(getattr(self, "_mark_before_move", None) or "box")
        for t in self.TOOL_HINTS:
            setattr(self, t + "_mode", False)
        setattr(self, attr, new)
        self._sync_tools()
        hint, label = self.TOOL_HINTS[name]
        if new and name in PAINTABLE and self.var_mark.get() == "brush":       # v0.36.79: the tool is painted on
            hint = "%s, Brush: paint over the area; the tool works round the stroke and only the painted pixels change. Tab: drag a box instead." % label
        self.status.configure(text=hint if new else "%s is off. Dragging pans the view again." % label)
        if new:
            self._select_tool_row(name)                         # the tool's row in the Changes list is created / switched on / selected

    def toggle_fix_mode(self):
        self._toggle_tool("fix")

    def toggle_keep_mode(self):
        self._toggle_tool("keep")

    def toggle_text_mode(self):
        self._toggle_tool("text")

    def toggle_colour_mode(self):
        self._toggle_tool("colour")

    def toggle_recover_mode(self):
        self._toggle_tool("recover")

    def toggle_keepcol_mode(self):
        self._toggle_tool("keepcol")

    def toggle_specks_mode(self):
        self._toggle_tool("specks")

    def toggle_repair_mode(self):
        self._toggle_tool("repair")

    def toggle_redraw_mode(self):
        self._toggle_tool("redraw")

    def toggle_tape_mode(self):
        self._toggle_tool("tape")

    def toggle_dots_mode(self):
        self._toggle_tool("dots")

    def toggle_pen_mode(self):
        self._toggle_tool("pen")

    def toggle_black_mode(self):
        self._toggle_tool("black")

    def toggle_bold_mode(self):
        self._toggle_tool("bold")

    def toggle_tone_mode(self):
        self._toggle_tool("tone")

    # -- v0.36.83: the toolbar of six groups
    def _cur_tool(self):
        """The hand tool that is on (a TOOL_HINTS name), or None."""
        for t in self.TOOL_HINTS:
            if getattr(self, t + "_mode", False):
                return t
        return None

    def _eff_mode(self, tool):
        """How the tool that is on is told where to work: 'brush', 'box' or 'lasso' (Select with, as far as the tool offers it), or None."""
        if tool and self.var_mark.get() == "move":
            return "move"                                            # v0.37.29: Move - the tool stays on, dragging moves the picture
        modes = TOOL_MODES.get(tool, ()) if tool else ()
        if not modes:
            return None
        m = self.var_mark.get()
        return m if m in modes else modes[0]

    def _look_clicked(self):
        """v0.37.42: the Move button over the picture (its tick follows var_mark through the trace; this does the switching)."""
        self.var_look.set(self.var_mark.get() == "move")                # (put back first: toggle_move decides)
        self.toggle_move()

    def toggle_move(self):
        """v0.37.29 ('a selector so that when you zoom into the image you can move it around ... without enacting a cleaning tool'): H switches
        Move on, and off again back to the way of selecting used before it."""
        if self.var_mark.get() == "move":
            back = getattr(self, "_mark_before_move", None) or "box"
            self.var_mark.set(back)
            cur = self._cur_tool()
            self.status.configure(text="Move is off: %s works again (%s)." % (TOOL_LABEL.get(cur, cur), {"brush": "Brush", "box": "Box", "fill": "Fill area"}.get(
                self._eff_mode(cur) or back, back)) if cur else "Move is off.")
        else:
            self._mark_before_move = self.var_mark.get()
            self.var_mark.set("move")
            self.status.configure(text=MOVE_HINT)

    def _switch_to(self, tool):
        fn = getattr(self, "toggle_%s_mode" % tool, None)
        if fn is not None:
            fn()
        else:
            self._toggle_tool(tool)

    def pick_group(self, gk):
        """A group button: the tool last used in that group comes on; clicking the group that is on turns its tool off. Shape opens Trim / rotate."""
        cur = self._cur_tool()
        if gk == "shape":
            self.var_group.set(TOOL_GROUP.get(cur, "") if cur else "")
            self.open_trim_rotate()
            return
        if cur is not None and TOOL_GROUP.get(cur) == gk:
            self._switch_to(cur)                                     # off
            return
        self._switch_to(self._group_last.get(gk) or GROUP_TOOLS[gk][0][0])
        if self._cur_tool() is None:
            self.var_group.set("")

    def pick_sub(self, tool):
        """A tool in the row under the toolbar."""
        if tool == "typing":                                       # v0.37.47: its own window
            self.var_sub.set(self._cur_tool() or "")
            self.open_typing()
            return
        if tool == "trim":
            self.open_trim_rotate()
            return
        if not getattr(self, tool + "_mode", False):
            self._switch_to(tool)

    def _pct_of(self, tool):
        ui = STRENGTH_UI.get(tool)
        if not ui:
            return 100
        return int(min(max(float(self._pct.get(tool, 100)), ui[0]), ui[1]))

    def _strength_moved(self, v=None):
        cur = self._cur_tool()
        if cur not in STRENGTH_UI:
            return
        lo, hi, _w = STRENGTH_UI[cur]
        val = int(round(min(max(float(self.var_pct.get()), lo), hi) / 5.0) * 5)
        self._pct[cur] = val
        self.lbl_str_val.configure(text="%d%%" % val)
        self.pane_c.brush_level = (val - lo) / float(max(1, hi - lo))     # v0.37.22: the brush outline's colour follows the strength
        if cur in ("colour", "recover"):
            self.var_recover_strength.set(round(RECOVER_DEFAULT * val / 100.0, 2))
        self._live_later()

    def step_strength(self, d):
        cur = self._cur_tool()
        if cur not in STRENGTH_UI:
            return
        lo, hi, _w = STRENGTH_UI[cur]
        self.var_pct.set(min(max(self._pct_of(cur) + 10 * d, lo), hi))
        self._strength_moved()
        self.status.configure(text="%s: %s %d%%." % (TOOL_LABEL.get(cur, cur), STRENGTH_UI[cur][2], self._pct_of(cur)))

    def _brush_moved(self, v=None):
        self.pane_c.brush_w = float(self.var_brush.get()) / 1000.0
        self._show_size()

    def _match_moved(self, v=None):
        try:
            cc.save_config({"fill_match": round(float(self.var_match.get()), 1)})
        except Exception:
            pass
        self._show_size()
        self._live_later(fill=True)
        self._area_again()

    def _show_size(self):
        if getattr(self, "_size_is_match", False):
            self.lbl_size.configure(text="%d" % int(round(float(self.var_match.get()))))
            return
        img = self.pane_c.img
        px = max(3, int(round(float(self.var_brush.get()) / 1000.0 * (img.size[0] if img is not None else 1500))))
        self.lbl_size.configure(text="%d px" % px)

    def step_tone(self, key, d):
        self._tone[key] = int(min(max(self._tone[key] + 10 * d, -50), 50))
        lb = (self.lbl_con if key == "contrast" else self.lbl_light)["v"]
        lb.configure(text=("%+d" % self._tone[key]) if self._tone[key] else "0")
        self.status.configure(text="Contrast %+d, Light %+d: drag a box or click inside an area to apply it (or press Apply to whole page)."
                                   % (self._tone["contrast"], self._tone["light"]))
        self._live_later()

    def _sync_toolbar(self, cur, mode):
        """The six groups, the row of the group's tools, Select with, Strength and Brush size, for the tool that is on."""
        self._tools_head_text()
        g = TOOL_GROUP.get(cur, "") if cur else ""
        self._group_on = g
        if self.var_group.get() != g:
            self.var_group.set(g)
        if cur:
            self._group_last[g] = cur
        if g != self._sub_group:
            for w_ in self.sub_btns:
                w_.destroy()
            self.sub_btns = []
            self._sub_group = g
            self.lbl_group.configure(text=(dict((k, l) for k, l, _i in TOOL_GROUPS)[g]) if g else "")   # (v0.37.2: no colon)
            for t, lab, key in GROUP_TOOLS.get(g, ()):
                rb = ttk.Radiobutton(self.sub_box, text="%s  (%s)" % (lab, key) if key else lab, value=t, variable=self.var_sub, style="Toolbutton",
                                     padding=(10, 3), command=lambda t=t: self.pick_sub(t))
                self.sub_btns.append(rb)
            self._sub_layout()                                        # (v0.37.1: three to a line, or two in a narrow card)
        if self.var_sub.get() != (cur or ""):
            self.var_sub.set(cur or "")
        modes = TOOL_MODES.get(cur, ()) if cur else ()
        for m, rb in (("brush", self.rb_brush), ("box", self.rb_box), ("fill", self.rb_lasso)):
            rb.state(["!disabled"] if m in modes else ["disabled"])
        self.rb_move.state(["!disabled"] if cur else ["disabled"])            # v0.37.29: Move works with every tool
        w_of = {"brush": self.rb_brush, "box": self.rb_box, "fill": self.rb_lasso, "none": self.lbl_nomode, "move": self.rb_move}
        want_ = [w_of[m_] for m_ in mark_choices_for(cur)] or [self.rb_brush, self.rb_box, self.rb_lasso, self.rb_move]   # v0.37.36: the tool's own ways
        if getattr(self, "_mark_shown", None) != want_:
            self._mark_shown = want_
            for w_ in (self.rb_move, self.rb_brush, self.rb_box, self.rb_lasso, self.lbl_nomode):
                w_.pack_forget()
            for i_, w_ in enumerate(want_):
                w_.pack(side="left", padx=(0 if i_ == 0 else 3, 0) if w_ is not self.lbl_nomode else (0, 10))
        self._row_vis = card_rows_for(cur, mode)                   # v0.37.36: the lines that do not apply are hidden
        self._apply_card_rows()
        if mode and self.var_mark.get() != mode:
            self.var_mark.set(mode)                                  # (its trace saves it and calls _sync_tools once more: then nothing changes)
        ui = STRENGTH_UI.get(cur) if cur else None
        for w_ in (self.btn_str_minus, self.btn_str_plus, self.scl_str):
            w_.state(["!disabled"] if ui else ["disabled"])
        if ui:
            self.scl_str.configure(from_=ui[0], to=ui[1])
            v = self._pct_of(cur)
            self.var_pct.set(v)
            self.lbl_str.configure(text=str(ui[2]))
            self.lbl_str_name.configure(text=str(ui[2]).capitalize())      # v0.37.36: Strength / Sensitivity / Coverage (the line hides for none)
            self.lbl_str_val.configure(text="%d%%" % v)
            if cur in ("colour", "recover"):
                self.var_recover_strength.set(round(RECOVER_DEFAULT * v / 100.0, 2))
        else:
            self.lbl_str.configure(text="none" if cur else "")
            self.lbl_str_name.configure(text="Strength")
            self.lbl_str_val.configure(text="")
        self._show_live()                                            # v0.37.61
        self._show_protect()                                         # v0.37.62
        self._show_recent()                                          # v0.37.63
        if self._area_shown is not None and not self._same_area(self._area_shown[0], self._area_key()):
            self._area_off()
        fill = mode == "fill"                                        # v0.37.27: the Brush size line is Colour match while Fill area is on
        if fill != getattr(self, "_size_is_match", False):
            self._size_is_match = fill
            self.lbl_size_name.configure(text="Colour match" if fill else "Brush size")
            if fill:
                self.scl_brush.configure(from_=MATCH_RANGE[0], to=MATCH_RANGE[1], variable=self.var_match, command=self._match_moved)
            else:
                self.scl_brush.configure(from_=1.5, to=30.0, variable=self.var_brush, command=self._brush_moved)
        on = mode in ("brush", "fill")
        for w_ in (self.btn_size_minus, self.btn_size_plus, self.scl_brush):
            w_.state(["!disabled"] if on else ["disabled"])
        self._show_size()
        if cur and mode == "move":
            self.lbl_tool_hint.configure(text="%s (Move): drag to move the picture; nothing on the page changes. H, Brush, Box or Fill area to work "
                                              "with the tool again." % TOOL_LABEL.get(cur, cur))
        elif cur:
            how = {"brush": "Brush", "box": "Box", "fill": "Fill area"}.get(mode, "")
            self.lbl_tool_hint.configure(text="%s%s: %s" % (TOOL_LABEL.get(cur, cur), (" (%s)" % how) if how else "",
                                                           ("click inside an area; " if mode == "fill" else "") + SUB_HINT.get(cur, "")))

    @safe_tool("Free-form")
    def _lasso_done(self, poly):
        """v0.36.83 ('When using free form it will be hard to be exact. It should take it to mean we are doing work in the selected area'): a free-form
        outline was drawn. It is a fence, not a stencil: the tool works on the box round it and finds what to fix inside it; nothing outside changes."""
        job = self._cur()
        cur = self._cur_tool()
        if job is None or job.clean is None or cur is None:
            return
        if poly and isinstance(poly[0][0], (list, tuple)):            # v0.37.27: Fill area's outlines (its edge and its holes)
            poly = [[(float(x), float(y)) for x, y in r] for r in poly]
        else:
            poly = [(float(x), float(y)) for x, y in poly]
            if len(poly) > 400:
                poly = poly[::int(math.ceil(len(poly) / 400.0))]
        if cur == "repair":
            return self.repair_area_marked(poly)
        if cur == "eraser":
            return self.eraser_area_marked(poly)
        if cur == "pencil":
            return self.pencil_area_marked(poly)
        if cur == "tone":
            return self.tone_marked(poly=poly)
        fn = {"specks": "specks_marked", "tape": "tape_marked", "pen": "pen_marked", "colour": "colour_marked", "recover": "recover_marked", "keepcol": "keepcol_marked",
              "dots": "dots_marked", "text": "text_marked", "keep": "keep_marked", "bold": "bold_marked", "tint": "tint_marked", "protect": "protect_marked"}.get(cur)
        if cur != "fix" and fn is None:
            return
        box = cc.poly_box(job.clean.shape, poly)
        if box is None:
            return
        n0 = len(job.edits)
        self._paint = {"poly": poly}
        try:
            if cur == "fix":
                job.spot_box, job.spot_ref, job.last_fix = box, None, None
                self.fix_marked()
            else:
                getattr(self, fn)(box)
        finally:
            self._paint = None
        if len(job.edits) == n0:
            t = self.status.cget("text")
            for old, new in (("in that box", "inside the outline"), ("in the box", "inside the outline"), ("that box", "the outline"),
                             ("Drag a box round", "Draw round"), ("drag a box round", "draw round"), ("drag a different box", "draw a different outline"),
                             ("Drag a larger box", "Draw a larger outline"), ("drag a box", "draw round it"), ("next to that box", "next to the outline")):
                t = t.replace(old, new)
            self.status.configure(text=t)

    @safe_tool("Why?")
    def toggle_why(self):
        """v0.37.31 ('Why did it do that?' - 'Click any spot on a cleaned page and see which steps changed it and by how much'): Y or the Why? button;
        while it is on a click on the cleaned page lists what changed that spot (WhyPopup). Any tool switched on turns it off."""
        if self._convert_blocks():
            self.var_why.set(False)
            return
        if not self.why_mode and self._when_tools_ready(self.toggle_why):
            return
        self.why_mode = not self.why_mode
        if self.why_mode:
            for t in self.TOOL_HINTS:
                setattr(self, t + "_mode", False)
            self.status.configure(text=WHY_HINT)
        self._sync_tools()

    @safe_tool("Why?")
    def _why_at(self, x, y):
        job = self._cur()
        if job is None or job.clean is None:
            return None
        steps = cc.trace_at(getattr(job, "trace", None), x, y)
        hand = []
        try:
            H_, W_ = job.clean.shape[:2]
            px, py = int(round(x * (W_ - 1))), int(round(y * (H_ - 1)))
            base = job.base if job.base is not None and job.base.shape == job.clean.shape else None
            moved = (float(np.abs(job.clean[max(0, py - 2):py + 3, max(0, px - 2):px + 3].astype(np.float32)
                                  - base[max(0, py - 2):py + 3, max(0, px - 2):px + 3].astype(np.float32)).mean(axis=(0, 1)).max())
                     if base is not None else None)
            for e in job.edits:
                if e.get("enabled", True) is False or e.get("kind") in GEOM_KINDS:
                    continue
                if edit_covers(e, x, y, job.clean.shape):
                    hand.append(edit_label(e))
            if moved is not None and moved > cc.WHY_SEEN and not hand:
                hand.append("a hand fix")
            if base is None and any(e.get("kind") in GEOM_KINDS for e in job.edits):
                hand.append("(the page was trimmed / turned by hand, so hand fixes are not compared pixel by pixel)")
        except Exception:
            moved = None
        orig = None
        try:
            o = job.ref if getattr(job, "ref", None) is not None else None      # (the original scan, in the cleaned page's geometry)
            if o is not None:
                oh, ow = o.shape[:2]
                orig = [int(v) for v in o[int(round(y * (oh - 1))), int(round(x * (ow - 1)))][:3]]
        except Exception:
            orig = None
        now = [int(v) for v in job.clean[int(round(y * (job.clean.shape[0] - 1))), int(round(x * (job.clean.shape[1] - 1)))][:3]]
        return WhyPopup(self, x, y, steps, hand, now, orig, moved, bool(getattr(job, "trace", None)))

    @safe_tool("Fill area")
    def _fill_done(self, x, y):
        """v0.37.27 ('replace Freeform with a function where if I click ... it will perform the cleaning task more like a coloring book section ... within
        the section that is contained by black ink or is all the same contiguous color set'): the area round the click (cc.fill_area: black ink with small
        gaps closed, and a colour change bigger than Colour match, stop it) goes to the tool that is on as its outlines, the way a free-form outline did."""
        if self.why_mode and self._cur_tool() is None:                 # v0.37.31: 'Why?' is on - the click asks about the spot
            if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
                self._why_at(x, y)
            return
        job = self._cur()
        cur = self._cur_tool()
        if job is None or job.clean is None or cur is None:
            return
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            return
        self._new_mark()
        if getattr(self, "protect_mode", False) and self._unprotect_at(x, y):
            return
        tol = float(self.var_match.get())
        s = self._area_shown                                             # v0.37.62: the blue area on the page is the one that is taken
        m = s[1] if s is not None and self._same_area(s[0], self._area_key()) and mask_at(s[1], x, y) else self._fill_mask(job, cur, x, y, round(tol, 1))
        self._area_off()
        rings = cc.fill_rings(m) if m is not None else []
        if not rings:
            self.status.configure(text="That is a black line. Click inside the area next to it.")
            return
        share = float((m > 0).mean())
        n0 = len(job.edits)
        self._lasso_done(rings)
        if len(job.edits) > n0:
            if self._live_ok() is not None:                         # v0.37.61: Colour match can still change this area
                self._live["at"] = (x, y)
                self._show_live()
            self.status.configure(text="%s inside the area clicked (%.1f%% of the page, Colour match %d). Z undoes, V compares." % (
                TOOL_LABEL.get(cur, cur), 100.0 * share, int(round(tol))))
        else:
            t = self.status.cget("text").replace("inside the outline", "in that area").replace("the outline", "that area").replace(
                "Draw round", "Click inside").replace("draw round", "click inside").replace("Draw a larger outline", "Click a bigger area")
            self.status.configure(text=t)

    @safe_tool("Repair")
    def repair_area_marked(self, poly):
        job = self._cur()
        if job is None or job.clean is None:
            return
        sens = self._pct_of("repair") / 100.0
        self.status.configure(text="Looking for the crease / tear lines inside the outline...")
        self.update_idletasks()
        out, n = cc.repair_area(job.clean.astype(np.float32) / 255.0, poly, sens)
        for k_ in (1.7, 3.0):                                  # v0.37.59: fainter lines are looked for without asking you to raise Strength first
            if not n or not self._shows(out, None):
                sens = min(3.0, sens * k_)
                out, n = cc.repair_area(job.clean.astype(np.float32) / 255.0, poly, sens)
        if not n:
            self.status.configure(text="No crease or tear line found inside that outline, not even a faint one. Switch to Brush and "
                                       "paint over it.")
            return
        self._commit_edit(out, "repairs", "Crease / tear lines found and repaired inside the outline (drawn lines kept). Z undoes, V compares.",
                          {"kind": "repair", "poly": poly, "sens": round(sens, 2)})

    @safe_tool("Eraser")
    def eraser_area_marked(self, poly):
        job = self._cur()
        if job is None or job.clean is None:
            return
        guard = bool(self.var_guard.get())
        out, n, paper = cc.erase_strokes(job.clean.astype(np.float32) / 255.0, [], 0.0, guard=guard, mask=cc.poly_mask(job.clean.shape, poly))
        if not n or not self._shows(out, None):
            self._insist("eraser", None, poly=poly, guard=guard, **({"paper": tuple(int(v) for v in paper[:3])} if paper is not None else {}))
            return
        self._commit_edit(out, "eraser_strokes", "Marks on the paper inside the outline erased to #%02X%02X%02X. Z undoes, V compares." % tuple(paper[:3]),
                          {"kind": "eraser", "poly": poly, "guard": guard, "paper": tuple(int(v) for v in paper[:3])})

    @safe_tool("Add colour")
    def pencil_area_marked(self, poly):
        """Add colour with a box or a free-form outline: the area is filled with the picked colour (or its texture), up to the black lines."""
        job = self._cur()
        if job is None or job.clean is None:
            return
        tex, guard = bool(self.var_tex.get()), bool(self.var_guard.get())
        if tex and self.pencil_src is None:
            self.status.configure(text="Texture fills with the printing dots of a spot you pick: Alt + click inside an even area first, then click inside the area to fill.")
            return
        if not tex and self.pencil_rgb is None:
            self.status.configure(text="Pick a colour first: Alt + click a spot on the cleaned page (or press Pick colour, or Paper).")
            return
        spot = tuple(self.pencil_src) if tex else None
        if tex and not self._texture_here(job, spot):
            return
        rgb = None if tex else tuple(int(v) for v in self.pencil_rgb[:3])
        amount = self._pct_of("pencil") / 100.0
        out, n = cc.pencil_strokes(job.clean.astype(np.float32) / 255.0, [], 0.0, rgb=rgb, tex=spot, guard=guard,
                                   mask=cc.poly_mask(job.clean.shape, poly), amount=amount)
        if not n:
            self.status.configure(text="Nothing filled: the area was empty or covers too much of the page (nearly all of it).")
            return
        edit = {"kind": "pencil", "poly": poly, "guard": guard, "amount": round(amount, 2)}
        edit.update({"tex": spot} if tex else {"rgb": rgb})
        self._commit_edit(out, "pencil_strokes", "Area filled%s. Z undoes, V compares." % (" (texture)" if tex else " with " + self._pencil_hex().upper()), edit)

    @safe_tool("Contrast / light")
    def tone_marked(self, poly=None, whole=False):
        job = self._cur()
        if job is None or job.clean is None:
            return
        if whole:
            self._new_mark()
        c, l = int(self._tone["contrast"]), int(self._tone["light"])
        if c == 0 and l == 0:
            self.status.configure(text="Contrast and Light are both 0: set one with - / + first, then select the area (or press Apply to whole page).")
            return
        f = job.clean.astype(np.float32) / 255.0
        area = None if whole else cc.poly_mask(f.shape, poly)
        out, share = cc.adjust_tone(f, c, l, area=area)
        if share <= 0 or not self._shows(out, None):
            self._insist("tone", None, contrast=c, light=l, **({"whole": True} if whole else {"poly": poly}))
            return
        edit = {"kind": "tone", "contrast": c, "light": l}
        edit.update({"whole": True} if whole else {"poly": poly})
        self._commit_edit(out, "tone_changes", "Contrast %+d, Light %+d %s (paper and black kept). Z undoes, V compares."
                          % (c, l, "on the whole page" if whole else "inside the area"), edit)

    def ask_lettering(self):
        """Small window: the person types the caption's words. Returns the text, or None if cancelled."""
        win = tk.Toplevel(self)
        win.title("Redraw lettering")
        win.transient(self)
        ttk.Label(win, text="Type the words in the box as they should read, one line per line of the caption.\n"
                            "(Lines that are already fine are kept exactly as scanned.)", justify="left").pack(padx=12, pady=(12, 6), anchor="w")
        txt = tk.Text(win, width=44, height=12, wrap="none", font=("Consolas", 11))
        txt.pack(padx=12, pady=4)
        txt.focus_set()
        res = {"v": None}

        def ok():
            res["v"] = txt.get("1.0", "end").strip("\n")
            win.destroy()
        row = ttk.Frame(win)
        row.pack(pady=(4, 12))
        ttk.Button(row, text="Redraw", command=ok).pack(side="left", padx=6)
        ttk.Button(row, text="Cancel", command=win.destroy).pack(side="left", padx=6)
        win.grab_set()
        self.wait_window(win)
        return res["v"]

    @safe_tool("Redraw lettering")
    def redraw_marked(self, box):
        job = self._cur()
        if job is None or job.clean is None:
            return
        words = self.ask_lettering()
        if not words or not words.strip():
            self.status.configure(text="Redraw lettering: nothing typed, nothing changed.")
            return
        info = {}
        out, done = cc.redraw_lettering(job.clean.astype(np.float32) / 255.0, box, words, info)
        if not done:
            self.status.configure(text=info.get("message") or "Nothing needed redrawing.")
            return
        lines_ = words.strip().splitlines()
        rt = " | ".join(lines_[i - 1] for i in done if i - 1 < len(lines_))
        rt = (job.report.get("redraw_text", "") + (" / " if job.report.get("redraw_text") else "") + rt)
        note = ""
        if info.get("missing"):
            note = " (no example of %s on the page, those lines were left alone)" % ", ".join(info["missing"])
        self._commit_edit(out, "redraws", "Redrew line(s) %s from your typed words%s. Z undoes, V compares."
                          % (", ".join(str(i) for i in done), note), {"kind": "redraw", "box": tuple(box), "text": words},
                          amount=len(done), extra={"redraw_text": rt})

    def _other_tool(self):
        return any(getattr(self, t + "_mode", False) for t in self.TOOL_HINTS if t != "fix")

    def _commit_edit(self, new, key, message, edit, amount=1, extra=None):
        """Put a hand edit on the CLEANED page (undoable with Z) and note it in the report."""
        job = self._cur()
        new, edit = self._painted(job.clean, new, edit)     # v0.36.79: a box tool painted with the brush changes the painted pixels only
        if new is None and self.__dict__.get("_all_safe"):
            self.status.configure(text=ALL_SAFE_TEXT)
            return
        if new is None:
            self.status.configure(text="Nothing changed under the stroke: paint over the area itself (black lines stay as they are while 'Leave black lines alone' is on).")
            return
        new8 = cc.to_u8(new)                                # any error happens here, before the page is touched
        job.history.append((job.clean, dict(job.report)))
        job.edits.append(edit)
        self._persist_edits(job)
        job.clean = new8
        job.report = dict(job.report, **{key: int(job.report.get(key, 0)) + amount}, **(extra or {}))
        job.last_fix, job.peek = None, False
        self.pane_c.title = self._done_title()
        self.pane_c.set_image(Image.fromarray(job.clean))
        self.pane_c.set_marks(None, None)
        self._set_info(self._describe(job.report))
        self._refresh_changes(job, self.idx)
        self._set_fix_buttons()
        self._made(job, edit)
        if edit.get("rgb") and edit.get("kind") in ("pencil", "untint") and not self._refilling:
            self._used_colour(edit["rgb"])
        self.status.configure(text=message)

    BROAD = {"tint": 0.001, "fix": 0.004, "tape": 0.004, "colour": 0.03, "recover": 0.03, "keepcol": 0.01, "tone": 0.03}      # share of the mark that must change to count

    def _shows(self, out, box):
        """v0.37.59: the tool's result can be seen where you marked (under the stroke, inside the area, in the box): a handful of pixels under a long stroke is
        'nothing happened' to the person who painted it."""
        job = self._cur()
        before = job.clean.astype(np.float32) / 255.0
        paint = self._paint or {}
        area = edit_mask(job.clean.shape, paint)
        if area is None and box is not None:
            H, W = job.clean.shape[:2]
            area = np.zeros((H, W), np.uint8)
            area[int(box[1] * H):int(box[3] * H) + 1, int(box[0] * W):int(box[2] * W) + 1] = 1
        share = self.BROAD.get(self._cur_tool(), 0.0)
        return cc.seen(before, np.asarray(out, np.float32), area, (max(share, 0.05) if share and paint else share))

    def _insist(self, kind, box=None, strength=1.0, **more):
        """v0.37.59 ('Think about auto cleaning or converting as a separate process from the fix tools'): the careful tool changed nothing that can be seen where
        you marked: do the plain version of it there (cc.insist). Undo takes it back like any other fix. Returns True when something was done."""
        job = self._cur()
        paint = self._paint or {}
        edit = {"kind": kind, "anyway": 1, "strength": round(float(strength), 2)}
        edit.update({"box": tuple(box)} if box is not None else {})
        edit.update(more)
        ref = job.ref if job.ref is not None and job.ref.shape == job.clean.shape else None
        self.update_idletasks()
        out, say = cc.insist(kind, job.clean.astype(np.float32) / 255.0, box, ref, strength, pt=more.get("pt"), mask=edit_mask(job.clean.shape, dict(paint, **more)),
                             tone=(more.get("contrast", 0), more.get("light", 0)), paper=more.get("paper"))
        if out is not None and not self._shows(out, box):
            out, say = None, "There is next to nothing to change there: it is like that already."
        if out is None:
            self.status.configure(text=say)
            return False
        n = len(job.edits)
        self._commit_edit(out, INSIST_KEY[kind], say + " Strength sets how much; Z undoes, V compares.", edit)
        return len(job.edits) > n

    @safe_tool("Clean text box")
    def text_marked(self, box):
        job = self._cur()
        if job is None or job.clean is None:
            return
        linfo = {}
        out, n = cc.clean_text_box(job.clean.astype(np.float32) / 255.0, box, info_out=linfo)
        if not n or not self._shows(out, box):
            self._insist("text", box)
            return
        bits = [w for k, w in (("sharpen", "sharpened"), ("thin", "thinned"), ("darken", "darkened")) if linfo.get(k, 0) > 0.05]
        self._commit_edit(out, "text_boxes", "Text box cleaned%s - the wording was not changed. Z undoes, V compares."
                          % ((" and letters " + " and ".join(bits)) if bits else ""), {"kind": "text", "box": tuple(box)},
                          extra={"text_fixed": ", ".join(bits)})

    def _tool_unavailable(self, job, tool):
        """Why a tool that needs the aligned original (Revert, Strengthen colour) cannot be used on the page on screen."""
        if job is None or job.clean is None:
            return "%s: wait until the page has finished cleaning (a page you open again is cleaned again first)." % tool
        return "%s is not available for this page: its original could not be lined up with the cleaned page." % tool

    def _strength(self):
        try:
            return round(min(max(float(self.var_recover_strength.get()), STRENGTH_MIN), STRENGTH_MAX), 2)
        except Exception:
            return RECOVER_DEFAULT

    @safe_tool("Strengthen colour")
    def colour_marked(self, box):
        """Make the printed colour inside the box clearly stronger: what cleaning took off is put back first, then the colour is lifted by
        the Strength slider (colour only, never clipped). The original is used when it lines up, but is not required."""
        job = self._cur()
        if job is None or job.clean is None:
            self.status.configure(text=self._tool_unavailable(job, "Strengthen colour"))
            return
        strength = self._strength()
        cur = job.clean.astype(np.float32) / 255.0
        ref = job.ref.astype(np.float32) / 255.0 if job.ref is not None and job.ref.shape == job.clean.shape else None
        out, frac = cc.strengthen_colour(ref, cur, box, strength)
        before, after = _box_chroma(cur, box), _box_chroma(out, box)
        if frac <= 0 or after - before < 1.0 or not self._shows(out, box):        # v0.37.59: it said 'already at its strongest' and did nothing you could see
            self._insist("colour", box, strength)
            return
        msg = "Colour strengthened (colour strength %.0f -> %.0f, colour only). Z undoes, V compares." % (before, after)
        self._commit_edit(out, "colour_boxes", msg, {"kind": "colour", "box": tuple(box), "strength": strength})

    @safe_tool("Remove tape smudge")
    def tape_marked(self, box):
        job = self._cur()
        if job is None or job.clean is None:
            self.status.configure(text=self._tool_unavailable(job, "Remove tape smudge"))
            return
        self.status.configure(text="Removing the tape smudge and rebuilding the area (a few seconds)...")
        self.update_idletasks()
        info = {}
        sens = self._pct_of("tape") / 100.0
        out, share = cc.remove_tape_smudge(job.clean.astype(np.float32) / 255.0, box, tape_params(sens), info)
        if share <= 0 or not self._shows(out, box):
            self._insist("tape", box, sens)
            return
        extra = " Part of it could not be matched and was smoothed in." if info.get("smoothed_px") else ""
        how = "its brown lifted off the drawing (several colours meet there)" if info.get("lifted") else "the area rebuilt from the artwork around it"
        self._commit_edit(out, "tape_smudges", "Tape smudge removed and %s.%s Z undoes, V compares." % (how, extra),
                          dict({"kind": "tape", "box": tuple(box)}, **({"sens": round(sens, 2)} if sens != 1.0 else {})))

    @safe_tool("Pen / pencil mark")
    def pen_marked(self, box):
        """v0.37.37: Repair > Pen / pencil mark in a box (or the box round a Fill area / a brush stroke: _commit_edit keeps the result inside
        the area or under the stroke). Painted, the stroke shows the mark, so a mark that runs into a black line is taken too (not strict)."""
        job = self._cur()
        if job is None or job.clean is None:
            self.status.configure(text=self._tool_unavailable(job, "Pen / pencil mark"))
            return
        sens = self._pct_of("pen") / 100.0
        painted = getattr(self, "_paint", None) is not None
        info = {}
        out, n = cc.remove_pen_marks(job.clean.astype(np.float32) / 255.0, box, sens, info, strict=not painted)
        if not n or not self._shows(out, box):
            self._insist("pen", box, sens)
            return
        self._commit_edit(out, "pen_marks", "Pen / pencil mark removed and filled in from the printed colour round it (printed lines kept). "
                                            "Z undoes, V compares.",
                          dict({"kind": "pen", "box": tuple(box)}, **({"sens": round(sens, 2)} if sens != 1.0 else {})))

    @safe_tool("Fill white dots")
    def dots_marked(self, box):
        job = self._cur()
        if job is None or job.clean is None:
            self.status.configure(text=self._tool_unavailable(job, "Fill white dots"))
            return
        info = {}
        sens = self._pct_of("dots") / 100.0
        out, n = cc.fill_white_dots(job.clean.astype(np.float32) / 255.0, box, dots_params(sens), info)
        if not n or not self._shows(out, box):
            self._insist("whitedots", box, sens)
            return
        sk = info.get("skipped") or {}
        kept = sum(sk.values())
        self._commit_edit(out, "dots_filled", "%d white dot(s) filled%s. Z undoes, V compares."
                          % (n, ("; %d other white spot(s) kept (highlights, lettering, halftone, margins)" % kept) if kept else ""),
                          dict({"kind": "whitedots", "box": tuple(box)}, **({"sens": round(sens, 2)} if sens != 1.0 else {})), amount=n)

    @safe_tool("Bold text")
    def bold_marked(self, box):
        """v0.37.25 (#10): Bold text - the letters inside the box darker and a little thicker (cc.strengthen_lettering). The Strength slider
        sets how much (100% = as made). An edit like the others: Z undoes it, Reset page takes it off, a page cleaned again gets it back."""
        job = self._cur()
        if job is None or job.clean is None:
            self.status.configure(text=self._tool_unavailable(job, "Bold text"))
            return
        strength = round(self._pct_of("bold") / 100.0, 2)
        cur = job.clean.astype(np.float32) / 255.0
        info = {}
        out, n = cc.strengthen_lettering(cur, box, strength, info_out=info)
        if not n or not self._shows(out, box):
            self._insist("bold", box, strength)
            return
        self._commit_edit(out, "bold_boxes", "Lettering made bolder (%d letter pixels, strength %d%%). Z undoes, V compares, Reset page takes it off."
                          % (info.get("letters_px", 0), int(round(strength * 100))), {"kind": "bold", "box": tuple(box), "strength": strength})

    @safe_tool("Recover faded colour")
    def recover_marked(self, box):
        """Raise washed-out printed colour inside the box toward how rich the same hue is elsewhere on the page. Needs the
        aligned original (to tell printed colour from paper); says why when it cannot run, and never touches the page then."""
        job = self._cur()
        if job is None or job.clean is None:
            self.status.configure(text=self._tool_unavailable(job, "Recover faded colour"))
            return
        strength = self._strength()
        cur = job.clean.astype(np.float32) / 255.0
        ref = job.ref.astype(np.float32) / 255.0 if job.ref is not None and job.ref.shape == job.clean.shape else None
        out, share = cc.recover_faded_colour(ref, cur, box, strength)
        before, after = _box_chroma(cur, box), _box_chroma(out, box)
        if share <= 0 or after - before < 1.5 or not self._shows(out, box):
            self._insist("recover", box, strength)
            return
        msg = "Faded colour recovered in %.0f%% of that box (colour strength %.0f -> %.0f; colour only). Z undoes, V compares." % (100 * share, before, after)
        self._commit_edit(out, "recovered_boxes", msg, {"kind": "recover", "box": tuple(box), "strength": strength})

    @safe_tool("Keep colour")
    def keepcol_marked(self, box):
        """Inside the box, put back the page as it was before Deep black ink (the page's black point stays), so a
        dark jacket that was taken for black ink keeps its own colour. Needs that picture, which exists only when those steps
        changed the page; says why when it cannot run, and never touches the page then."""
        job = self._cur()
        kc = getattr(job, "keepcol", None) if job is not None else None
        if job is None or job.clean is None:
            self.status.configure(text="Keep colour: wait until the page has finished cleaning (a page you open again is cleaned again first).")
            return
        cur = job.clean.astype(np.float32) / 255.0
        out, n = cc.keep_region(kc.astype(np.float32) / 255.0, cur, box) if kc is not None and kc.shape == job.clean.shape else (cur, 0)
        if not n or not self._shows(out, box):                     # v0.37.59: no picture without Deep black ink, or it is the same there: the scan's own colour
            self._insist("keepcol", box)
            return
        self._commit_edit(out, "kept_colours", "Colour kept there (Deep black ink is undone there). Z undoes, V compares.",
                          {"kind": "keepcol", "box": tuple(box)})

    @safe_tool("Spots")
    def specks_marked(self, box):
        job = self._cur()
        if job is None or job.clean is None:
            return
        sens = self._pct_of("specks") / 100.0
        info = {}
        out, n = spots_fix(job.clean.astype(np.float32) / 255.0, box, sens, info)
        if not n or not self._shows(out, box):
            self._insist("spots", box, sens)
            return
        bits = [t % v for t, v in (("%d speck(s) removed", info.get("specks", 0)), ("%d white dot(s) filled", info.get("dots", 0)),
                                   ("%d white gap(s) beside a line filled with its colour", info.get("gaps", 0))) if v]
        self._commit_edit(out, "specks_removed", "%s. Z undoes, V compares." % "; ".join(bits).capitalize(),
                          dict({"kind": "spots", "box": tuple(box)}, **({"sens": round(sens, 2)} if sens != 1.0 else {})), amount=n)

    @safe_tool("Repair")
    def repair_stroke(self, pts):
        job = self._cur()
        if job is None or job.clean is None or not self.repair_mode:
            return
        out, n = cc.repair_strokes(job.clean.astype(np.float32) / 255.0, [pts], self.pane_c.brush_w)
        if not n:
            self.status.configure(text="Nothing repaired: the stroke was empty or covers too much of the page to fill in without inventing art.")
            return
        self._commit_edit(out, "repairs", "Repaired along the stroke. Z undoes, V compares.",
                          {"kind": "repair", "pts": [tuple(p) for p in pts], "width": self.pane_c.brush_w})

    def _paint_tool(self):
        """v0.36.79: the box tool that is on and can be painted (a PAINTABLE name), or None."""
        for name in PAINTABLE:
            if getattr(self, name + "_mode", False):
                return name
        return None

    def _tab_mark(self, e=None):
        """Tab: Box / Brush for the box tool that is on (with no such tool on, Tab moves between controls as usual)."""
        cur = self._cur_tool()
        modes = TOOL_MODES.get(cur, ()) if cur else ()
        if isinstance(getattr(e, "widget", None), _TEXT_OWNERS) or len(modes) < 2:
            return None
        m = self._eff_mode(cur)
        self.var_mark.set(modes[(modes.index(m) + 1) % len(modes)] if m in modes else modes[0])   # v0.36.83 (v0.37.29: from Move: the first)
        self.status.configure(text="%s: %s." % (TOOL_LABEL.get(cur, cur), {"brush": "paint over the area; only the painted pixels change ([ and ] set the brush size)",
                                                                              "box": "drag a box round the area",
                                                                              "fill": "click inside an area - it is fixed up to the black lines round it"}[self.var_mark.get()]))
        return "break"

    def paint_box_stroke(self, pts):
        """v0.36.79: a box tool painted with the brush. The tool works on the box round the stroke (cc.stroke_box) through its own code; its
        result is kept under the stroke only (in _commit_edit / fix_marked, through self._paint), and the edit records the stroke."""
        job = self._cur()
        name = self._paint_tool()
        if job is None or job.clean is None or name is None:
            return
        w = float(self.pane_c.brush_w)
        box = cc.stroke_box(job.clean.shape, [pts], w)
        if box is None:
            return
        n0 = len(job.edits)
        self._paint = {"pts": [tuple(p) for p in pts], "width": w,
                       "guard": bool(self.var_guard.get()) and PAINTABLE[name] not in PAINT_UNGUARDED}
        try:
            if name == "fix":
                job.spot_box, job.spot_ref, job.last_fix = box, None, None
                self.fix_marked()
            else:
                getattr(self, {"specks": "specks_marked", "tape": "tape_marked", "pen": "pen_marked", "colour": "colour_marked", "recover": "recover_marked",
                               "keepcol": "keepcol_marked", "dots": "dots_marked", "bold": "bold_marked", "tint": "tint_marked", "protect": "protect_marked"}[name])(box)
        finally:
            self._paint = None
        if len(job.edits) == n0:                                # nothing was done: the tool's own words, said for a painted stroke
            t = self.status.cget("text")
            for old, new in (("in that box", "under the stroke"), ("in the box", "under the stroke"), ("that box", "the painted area"),
                             ("Drag a box round", "Paint over"), ("drag a box round", "paint over"), ("drag a different box", "paint a different stroke"),
                             ("Drag a larger box", "Paint a wider stroke"), ("drag a box", "paint"), ("next to that box", "next to the stroke")):
                t = t.replace(old, new)
            self.status.configure(text=t)

    def _painted(self, before, new, edit):
        """The tool's result as it goes on the page: under the stroke or in the area only (_painted_only), and v0.37.62: not on what is protected."""
        self._all_safe = False
        new, edit = self._painted_only(before, new, edit)
        job = self._cur()
        rings = protect_rings(job)[0] if new is not None and getattr(job, "protect", None) else []
        if not rings:
            return new, edit
        out = keep_safe(before, cc.to_u8(new), rings)
        self._all_safe = out is None
        return (None if out is None else out.astype(np.float32) / 255.0), dict(edit, safe=rings)

    def _painted_only(self, before, new, edit):
        """While a painted stroke is applied (self._paint): keep `new` under the stroke only and add the stroke to `edit`.
        Returns (image, edit), or (None, edit) when the stroke changed nothing."""
        bt = BLEND_KINDS.get(edit.get("kind"))
        step = lambda a: cc.to_u8(a).astype(np.float32) / 255.0      # v0.37.61: rounded where apply_edit rounds, so a fix put on again is the same to the last bit
        if self._paint or (bt is not None and self._pct_of(bt) < 100):
            new = step(new)
        if bt is not None and self._pct_of(bt) < 100:                # v0.36.83: Strength keeps that share of the tool's result
            new = step(cc.blend_amount(before.astype(np.float32) / 255.0, new, self._pct_of(bt)))
            edit = dict(edit, pct=self._pct_of(bt))
        pt = self._paint
        if not pt:
            return new, edit
        if pt.get("poly"):                                           # v0.36.83: a free-form outline: its result inside the outline only
            out, n = cc.limit_to_poly(before.astype(np.float32) / 255.0, np.asarray(new, np.float32), pt["poly"])
            return (out if n else None), dict(edit, poly=pt["poly"])
        out, n = cc.limit_to_strokes(before.astype(np.float32) / 255.0, np.asarray(new, np.float32), [pt["pts"]], pt["width"], guard=pt["guard"])
        return (out if n else None), dict(edit, pts=pt["pts"], width=pt["width"], guard=pt["guard"])

    def _brush_stroke(self, pts):
        """A stroke was painted on the cleaned page: it goes to the brush tool that is on (Repair, Pencil or Eraser, or a box tool painted)."""
        self._new_mark()
        if len(pts) == 1 and self._unprotect_at(*pts[0]):
            return
        if self.pane_c.straight and self._line_from_dab(pts):         # v0.37.62: Shift + click after a click: one line, not a dot and a line
            return
        self._stroke_done(pts)

    def _line_from_dab(self, pts):
        """The first end of a straight line was a click, and that dot was already a fix: it is taken off and the line made instead. Returns True when done."""
        job = self._cur()
        e = job.edits[-1] if job is not None and job.edits and job.history else None
        ps = e.get("pts") if e is not None and edit_applied(e) else None
        if not ps or e.get("kind") != self._stroke_kind() or max(abs(p[0] - pts[0][0]) + abs(p[1] - pts[0][1]) for p in ps) > 0.004:
            return False
        first = (job.clean, job.report, list(job.edits), list(job.history), job.pre_tint)
        job.clean, job.report = job.history.pop()[:2]
        job.edits.pop()
        self._stroke_done(pts)
        if len(job.edits) < len(first[2]):                            # nothing done along the line: the dot stays
            said = self.status.cget("text")
            job.clean, job.report, job.edits, job.history, job.pre_tint = first
            self._persist_edits(job)
            self._show_state(job, said)
        return True

    def _stroke_kind(self):
        return PAINTABLE.get(self._paint_tool()) or self._cur_tool()

    def _stroke_done(self, pts):
        if self._paint_tool() is not None and self.var_mark.get() == "brush":
            self.paint_box_stroke(pts)
        elif self.pencil_mode:
            self.pencil_stroke(pts)
        elif self.eraser_mode:
            self.eraser_stroke(pts)
        else:
            self.repair_stroke(pts)

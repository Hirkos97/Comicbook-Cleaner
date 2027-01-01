"""The main window, pencil, eraser, protected areas, Fill area and Remove tint."""
from __future__ import annotations

import json
import traceback
import types
from pathlib import Path

import numpy as np

import comic_cleaner as cc
from window.basics import MATCH_RANGE, VIEW_BG, safe_tool
from window.edits import GEOM_KINDS, RECENT_BOOKS, RECENT_COLOURS, STATE_COLOURS, edit_applied, edit_covers, edit_mask, mask_at, protect_rings
from window.strips import CARD_EDGE, normalize_hex

# ==== the code ====


class PaintPart:
    """Part of App: pencil, eraser, protected areas, Fill area and Remove tint."""

    def toggle_pencil_mode(self):
        self._toggle_tool("pencil")
        if self.pencil_mode and self.pencil_rgb is None:
            self.status.configure(text="Pencil: first Alt + click a spot on the cleaned page to take its colour (or press Pick colour, or Paper).")

    # -- v0.37.62: protected areas
    def toggle_protect_mode(self):
        """The Protect button: mark areas; pressed again: back to the tool that was on."""
        if self.protect_mode:
            back, self._before_protect = self._before_protect, None
            self._toggle_tool("protect")
            if back and not getattr(self, back + "_mode", False):
                self._switch_to(back)
            return
        self._before_protect = self._cur_tool()
        self._toggle_tool("protect")

    @safe_tool("Protect")
    def protect_marked(self, box=None):
        """The marked place becomes a protected area; a click (or a tiny box) in a protected one takes that one off."""
        job = self._cur()
        if job is None or job.clean is None:
            return
        shape = job.clean.shape
        paint = self._paint or {}
        mask = edit_mask(shape, paint)
        if mask is None and box is not None:
            mask = np.zeros(shape[:2], np.uint8)
            b = cc._box_px(box, *shape[:2])
            mask[b[1]:b[3], b[0]:b[2]] = 255
        rings = cc.fill_rings(mask)
        if not rings:
            self.status.configure(text="Protect: mark a little more than that.")
            return
        geo = json.loads(json.dumps([{k: v for k, v in e.items() if k not in ("id", "skipped", "enabled")} for e in job.edits if e.get("kind") in GEOM_KINDS and edit_applied(e)], default=str))
        job.protect = job.protect + [{"id": 1 + max([a["id"] for a in job.protect] or [0]), "rings": rings, "geo": geo, "shape": list(shape[:2])}]
        self._persist_edits(job)
        self._show_protect()
        self.status.configure(text="Protected (%.1f%% of the page): no fix tool changes it. Mark more, or press the button again to go on with your tool." % (100.0 * float((mask > 0).mean())))

    def _unprotect_at(self, x, y):
        """A click inside a protected area with Protect on: that area is taken off. Returns True when there was one."""
        job = self._cur()
        if job is None or not self.protect_mode or not job.protect:
            return False
        for a in reversed(job.protect):
            one = types.SimpleNamespace(protect=[a], clean=job.clean, edits=job.edits, _protect_was=None)
            rings = protect_rings(one)[0]
            if rings and edit_covers({"poly": rings}, x, y, job.clean.shape):
                job.protect = [b for b in job.protect if b is not a]
                self._persist_edits(job)
                self._show_protect()
                self.status.configure(text="That area is not protected any more.")
                return True
        return False

    def clear_protect(self):
        job = self._cur()
        if job is None or not job.protect:
            self.status.configure(text="Nothing is protected on this page.")
            return
        job.protect = []
        self._persist_edits(job)
        self._show_protect()
        self.status.configure(text="Nothing is protected on this page any more. Fixes already made stay as they are.")

    def _show_protect(self):
        """The stripes on the page (only while a tool is on, so you can look at the page without them) and the line in the card."""
        job = self._cur()
        rings, n = protect_rings(job) if job is not None and getattr(job, "protect", None) and job.clean is not None else ([], 0)
        lost = len(job.protect) - n if job is not None and getattr(job, "protect", None) else 0
        self.lbl_protect.configure(text="Protected areas: %s%s" % (n or "none", "  (%d off the page)" % lost if lost else ""))
        self.btn_protect.configure(text="Done protecting" if self.protect_mode else "Protect an area")
        self.btn_unprotect.configure(state="normal" if job is not None and getattr(job, "protect", None) else "disabled")
        shown = rings if rings and self._cur_tool() is not None else None
        if shown is not self.pane_c.safe_rings:
            self.pane_c.set_safe(shown)

    # -- v0.37.62: Fill area shows its area before the click
    AREA_MS = 90

    def _fill_mask(self, job, cur, x, y, tol, cache=None):
        """The area Fill area takes for a click at (x, y): a mask, or None."""
        kc = getattr(job, "keepcol", None)
        if cur == "keepcol" and kc is not None and kc.shape == job.clean.shape:
            return cc.keepcol_fill_area(kc, job.clean, x, y, tol=tol)      # v0.37.29: the dark area that turned black is the area, its outline the wall
        return cc.fill_area_any(job.clean, x, y, tol, cache)

    def _area_key(self):
        """What a shown area belongs to: the picture, the tool and Colour match. None: no area is shown now."""
        job, cur = self._cur(), self._cur_tool()
        if job is None or job.clean is None or cur is None or self.why_mode or self.auto_accept or self._eff_mode(cur) != "fill" or getattr(job, "peek", False):
            return None
        return job.clean, cur, round(float(self.var_match.get()), 1)

    @staticmethod
    def _same_area(a, b):
        return a is not None and b is not None and a[0] is b[0] and a[1:] == b[1:]

    def _area_hover(self, x, y):
        """The mouse is over the page at (x, y) while Fill area is on: show that area, once it rests there."""
        key = self._area_key()
        if key is None:
            self._area_off()
            return
        self._area_at = (x, y)
        s = self._area_shown
        if s is not None and self._same_area(s[0], key) and mask_at(s[1], x, y):
            return
        self._area_off(keep_at=True)
        self._area_id = self.after(self.AREA_MS, self._area_go)

    def _area_off(self, keep_at=False):
        if self._area_id is not None:
            self.after_cancel(self._area_id)
        self._area_id, self._area_want = None, None
        if not keep_at:
            self._area_at = None
        if self._area_shown is not None:
            self._area_shown = None
            self.pane_c.set_area(None)

    def _area_again(self):
        """Colour match moved: the area at the last place of the mouse, with the new value."""
        at = self._area_at
        if at is not None and self._area_key() is not None:
            self._area_off(keep_at=True)
            self._area_id = self.after(self.AREA_MS, self._area_go)

    def _area_go(self):
        self._area_id = None
        key, at = self._area_key(), self._area_at
        if key is None or at is None:
            return
        job = self._cur()
        self._area_want = want = (key, at)
        view = types.SimpleNamespace(clean=job.clean, keepcol=getattr(job, "keepcol", None))
        self._area_job = self._area_pool.submit(self._fill_mask, view, key[1], at[0], at[1], key[2], self._area_cache)
        self._area_wait(want, self._area_job)

    def _area_wait(self, want, fut):
        if self._area_want is not want:
            return                                                    # (the mouse went on)
        if not fut.done():
            self._area_id = self.after(30, lambda: self._area_wait(want, fut))
            return
        self._area_id = self._area_want = None
        try:
            m = fut.result()
        except Exception:
            m = None
        if m is not None and self._same_area(want[0], self._area_key()):
            self._area_shown = (want[0], m)
            self.pane_c.set_area(m)

    def toggle_tint_mode(self):
        self._toggle_tool("tint")

    def _tint_hex(self):
        c = self.tint_rgb or getattr(self, "tint_found", None)
        return "#%02X%02X%02X" % tuple(c[:3]) if c else None

    def _show_tint(self):
        hx = self._tint_hex()
        self.tint_swatch.configure(bg=hx or VIEW_BG)
        self.lbl_tint.configure(text=hx or "auto")
        if self.tint_rgb is None:                                        # (the code box holds only what the person chose: empty = the mark decides)
            if self.focus_get() is not self.ent_tint:
                self.var_tint_hex.set("")
        elif self.focus_get() is not self.ent_tint:
            self.var_tint_hex.set(hx)
            self.ent_tint.configure(highlightbackground=CARD_EDGE, highlightcolor=CARD_EDGE)
        self._sync_tools()

    def tint_similar(self):
        """v0.37.63: this page's whole-page Remove tint for the other pages (Apply to similar pages, without trim or the other choices)."""
        job = self._cur()
        if job is None or not any(e.get("kind") == "untint" and e.get("whole") and not e.get("back") and edit_applied(e) for e in job.edits):
            self.status.configure(text="First press Apply to whole page here, and look if it is right. Similar pages then gives the same to the pages you tick.")
            return None
        return self.apply_to_similar(tint_only=True)

    def _tint_typed(self, final):
        """The hex box of Remove tint (as Add colour's): a valid code is the colour at once; a wrong one is marked red when you leave the box."""
        txt = self.var_tint_hex.get()
        hx = normalize_hex(txt)
        if final and not txt.strip():                                    # v0.37.67: emptied: the mark decides again
            self.ent_tint.configure(highlightbackground=CARD_EDGE, highlightcolor=CARD_EDGE)
            if self.tint_rgb is not None:
                self.tint_rgb = self.tint_found = None
                self._show_tint()
                self.status.configure(text="Remove tint now takes out the tint that covers most of what you mark.")
            return
        if hx is None:
            if final and txt.strip():
                self.ent_tint.configure(highlightbackground=STATE_COLOURS["flag"], highlightcolor=STATE_COLOURS["flag"])
                self.status.configure(text="%r is not a colour code: use 6 hex digits, like #F2DDA4 or F2DDA4." % txt.strip())
            return
        self.ent_tint.configure(highlightbackground=CARD_EDGE, highlightcolor=CARD_EDGE)
        rgb = tuple(int(hx[i:i + 2], 16) for i in (1, 3, 5))
        if self.tint_rgb == rgb and not final:
            return
        self.tint_rgb = rgb
        if final:
            self.var_tint_hex.set(hx)
        self._show_tint()
        if final:
            self.status.configure(text="Remove tint takes out %s. Mark where, or press Apply to whole page." % hx)

    @safe_tool("Remove tint")
    def tint_marked(self, box=None):
        """v0.37.60: Remove tint in the box / stroke / area (None: the whole page), or Put back there."""
        job = self._cur()
        if job is None or job.clean is None:
            self.status.configure(text=self._tool_unavailable(job, "Remove tint"))
            return
        if box is None:
            self._new_mark()
        whole = {"whole": True} if box is None else {"box": tuple(box)}
        cur = job.clean.astype(np.float32) / 255.0
        if self.var_tint_back.get():
            taken = any(e.get("kind") == "untint" and not e.get("back") for e in job.edits)
            src, scan = (job.pre_tint if taken and job.pre_tint is not None and job.pre_tint.shape == job.clean.shape else None), {}
            how = "as it was before Remove tint"
            if src is None and any(e.get("kind") == "untint" for e in job.baked) and job.ref is not None and job.ref.shape == job.clean.shape:
                src, scan, how = job.ref, {"scan": True}, "as in the original scan (this page was saved with the tint taken out)"
            if src is None:
                self.status.configure(text="Put back: no tint has been taken out of this page yet.")
                return
            out, n = cc.keep_region(src.astype(np.float32) / 255.0, cur, box or (0, 0, 1, 1), feather=2.0)
            if not n or not self._shows(out, box):
                self.status.configure(text="Put back: Remove tint changed nothing there.")
                return
            self._commit_edit(out, "tint_boxes", "Colour put back there, %s. Z undoes, V compares." % how, dict({"kind": "untint", "back": True}, **whole, **scan))
            return
        rgb, own = self.tint_rgb, self.tint_rgb is None
        if own:                                                          # v0.37.67 ('remove the color tint predominantly captured in the box but nothing else')
            rgb = cc.find_tint(cur, box, edit_mask(job.clean.shape, self._paint or {})) if box is not None or getattr(self, "tint_found", None) is None else self.tint_found
            if rgb is None:
                self.status.configure(text="No pale tint stands out there. If you see one, Alt + click it, then mark again.")
                return
        s, strong = self._pct_of("tint") / 100.0, bool(self.var_tint_strong.get())
        self.status.configure(text="Taking the tint out...")
        self.update_idletasks()
        out, share, why = cc.remove_tint(cur, rgb, box, s, strong)
        if share <= 0 or not self._shows(out, box):
            self.status.configure(text=(why or "There is next to none of that colour there.") + ("" if own else " Or empty the Hex box: then the tint in your mark is taken."))
            return
        self.tint_found = tuple(rgb[:3]) if own else None
        n, was = len(job.edits), job.clean
        self._commit_edit(out, "tint_boxes", "%s taken out%s. Took too much somewhere? Choose Put back and mark it. Z undoes, V compares." % (
            self._tint_hex(), " of the whole page" if box is None else " there"), dict({"kind": "untint", "rgb": tuple(int(v) for v in rgb[:3]), "strength": round(s, 2), "strong": strong}, **whole))
        if len(job.edits) > n and not any(e.get("kind") == "untint" and not e.get("back") for e in job.edits[:n]):
            job.pre_tint = was
        if own:
            self._show_tint()

    def toggle_eraser_mode(self):
        self._toggle_tool("eraser")

    def toggle_pencil_texture(self):
        """U: the pencil paints a flat colour / copies the texture from the picked spot (it turns the pencil on)."""
        if not self.pencil_mode:
            self.toggle_pencil_mode()
            if not self.pencil_mode:
                return
        self.var_tex.set(not self.var_tex.get())
        self._tex_changed()

    def _tex_changed(self):
        if self.var_tex.get():
            self.status.configure(text="Pencil, Texture: paints with the printing dots of the spot you picked, and nothing else of the page. "
                                       "Pick inside an even area, a little away from its lines." if self.pencil_src else
                                       "Pencil, Texture: first Alt + click inside an even, dotted area, then paint.")
        else:
            self.status.configure(text="Pencil, Flat colour: paints the picked colour (best for small specks and spots).")
        self._sync_tools()

    def brush_size(self, step):
        """[ and ]: the brush one step smaller / bigger (Repair, Pencil, Eraser)."""
        if getattr(self, "_size_is_match", False):                  # v0.37.27: Fill area - [ and ] set Colour match
            self.var_match.set(min(max(float(self.var_match.get()) + (2.0 if step > 0 else -2.0), MATCH_RANGE[0]), MATCH_RANGE[1]))
            self._match_moved()
            self.status.configure(text="Colour match %d: higher takes in more of the colours next to the one clicked." % int(round(float(self.var_match.get()))))
            return
        v = float(self.var_brush.get())
        v = min(max(v * (1.25 if step > 0 else 0.8), 1.5), 30.0)
        self.var_brush.set(v)
        self.pane_c.brush_w = v / 1000.0
        if self.pane_c.brush:
            self.status.configure(text="Brush size %.1f (about %d px on this page)." % (v, max(3, int(round(v / 1000.0 * (self.pane_c.img.size[0] if self.pane_c.img else 0))))))

    def _pencil_hex(self):
        return "#%02x%02x%02x" % tuple(self.pencil_rgb[:3]) if self.pencil_rgb else None

    # -- v0.37.63: recent colours, kept with the book
    def _book_key(self):
        job = self._page()
        if job is None:
            return ""
        return str(job.rel.parts[0] if len(job.rel.parts) > 1 else Path(job.path).parent.name)

    def _book_colours(self):
        try:
            got = (cc.load_config().get("recent_colours") or {}).get(self._book_key()) or []
            return [h for h in got if normalize_hex(str(h))][:RECENT_COLOURS]
        except Exception:
            return []

    def _used_colour(self, rgb):
        """A colour was used in Add colour or Remove tint: it goes first in the book's row."""
        hx = "#%02X%02X%02X" % tuple(int(v) for v in rgb[:3])
        row = [hx] + [h for h in self._book_colours() if h != hx]
        try:
            books = dict(cc.load_config().get("recent_colours") or {})
            books.pop(self._book_key(), None)
            books[self._book_key()] = row[:RECENT_COLOURS]             # (the book used last is the last one; the oldest go)
            cc.save_config({"recent_colours": dict(list(books.items())[-RECENT_BOOKS:])})
        except Exception:
            traceback.print_exc()
        self._show_recent()

    def _show_recent(self):
        row = self._book_colours()
        if row == self._recent_drawn:
            return
        self._recent_drawn = row
        for box, cells in self._recent_rows:
            for k, c in enumerate(cells):
                if k < len(row):
                    c.configure(bg=row[k])
                    c.hex_ = row[k]
                    if not c.winfo_manager():
                        c.pack(side="left", padx=(0, 4))
                elif c.winfo_manager():
                    c.pack_forget()
            if row and not box.winfo_manager():
                box.pack(anchor="w", pady=(6, 0))
            elif not row and box.winfo_manager():
                box.pack_forget()

    def _take_recent(self, hx):
        """A click on a recent colour: it is the colour of the tool that is on."""
        rgb = tuple(int(hx[i:i + 2], 16) for i in (1, 3, 5))
        if self.tint_mode:
            self.tint_rgb = rgb
            self.var_tint_back.set(False)
            self._show_tint()
        else:
            self.pencil_rgb, self.pencil_src = rgb, None
            self._show_pencil()
        self.status.configure(text="%s. Mark where." % hx)

    def take_skin(self, name, hx):
        """v0.37.73: a colour from the Skin colours list is the colour of Add colour, painted flat (Texture copies from a spot on the page, and there is none)."""
        self.pencil_rgb, self.pencil_src = tuple(int(hx[i:i + 2], 16) for i in (1, 3, 5)), None
        self.var_tex.set(False)
        if not self.pencil_mode:
            self._toggle_tool("pencil")
        self._show_pencil()
        self.status.configure(text="%s, %s. Mark where." % (name, hx))

    def _show_pencil(self):
        hx = self._pencil_hex()
        try:
            self.swatch.configure(bg=hx or VIEW_BG)
            self.lbl_pencil.configure(text=(hx or "none yet").upper() if hx else "none yet")
            if hx and self.focus_get() is not self.ent_hex:              # (v0.37.22: the hex box shows the colour picked)
                self.var_hex.set(hx.upper())
                self.ent_hex.configure(highlightbackground=CARD_EDGE, highlightcolor=CARD_EDGE)
        except Exception:
            pass
        self._sync_tools()

    def _hex_typed(self, final):
        """v0.37.22: the hex box - a valid #RRGGBB / RRGGBB colour becomes the pencil's colour at once (the swatch and the brush follow); while typing
        an unfinished code is left alone; Enter / leaving the box with a wrong one marks the box red and says why. No click on the page is made."""
        txt = self.var_hex.get()
        hx = normalize_hex(txt)
        if hx is None:
            if final and txt.strip():
                self.ent_hex.configure(highlightbackground=STATE_COLOURS["flag"], highlightcolor=STATE_COLOURS["flag"])
                self.status.configure(text="%r is not a colour code: use 6 hex digits, like #C8A2C8 or C8A2C8." % txt.strip())
            return
        self.ent_hex.configure(highlightbackground=CARD_EDGE, highlightcolor=CARD_EDGE)
        rgb = tuple(int(hx[i:i + 2], 16) for i in (1, 3, 5))
        if self.pencil_rgb is not None and tuple(self.pencil_rgb[:3]) == rgb and not final:
            return
        self.pencil_rgb, self.pencil_src = rgb, None
        if final:
            self.var_hex.set(hx)
            if not self.pencil_mode:
                self._toggle_tool("pencil")
        self._show_pencil()
        if final:
            self.status.configure(text="Pencil colour %s. Paint with it (Flat colour)." % hx)

    def start_pick(self):
        """Pick colour: the next click on the cleaned page takes the colour there (the pencil is switched on)."""
        if self.tint_mode:                                             # v0.37.60: Remove tint has a colour box of its own
            self.pane_c.pick_next = True
            self.status.configure(text="Click the colour to take out (Alt + click does the same at any time).")
            return
        if not self.pencil_mode:
            self.toggle_pencil_mode()
            if not self.pencil_mode:
                return
        self.pane_c.pick_next = True
        self.status.configure(text="Click a spot on the cleaned page to take its colour (Alt + click does the same at any time).")

    def pick_colour(self, x, y):
        """Alt + click (or Pick colour): the pencil takes the colour at that spot, and remembers the spot for Texture."""
        job = self._cur()
        if job is None or job.clean is None:
            self.status.configure(text="Pick colour: wait until the page is ready for hand fixes (or switch on the Pencil first).")
            return
        if self.fix_mode and not self.pane_c.pick_next:                # v0.37.57: with Stain on, Alt + click is its clean colour (it switched to the Pencil);
            self._set_ref(x, y)                                        # with the brush or Fill area a plain click marks another spot, so there was no way to choose it
            return
        if self.tint_mode:                                             # v0.37.60
            self.tint_rgb = tuple(int(v) for v in cc.pick_colour(job.clean, (x, y))[:3])
            self.var_tint_back.set(False)
            self._show_tint()
            self.status.configure(text="Remove tint takes out %s. Mark where, or press Apply to whole page." % self._tint_hex())
            return
        self.pencil_rgb = cc.pick_colour(job.clean, (x, y))
        self.pencil_src = (min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0))
        self.pencil_src_job = job
        if not self.pencil_mode:
            self._toggle_tool("pencil")
        self._show_pencil()
        self.status.configure(text="Picked %s. Paint with it%s." % (self._pencil_hex().upper(),
                                   " (Texture: with the printing dots of this spot)" if self.var_tex.get() else "; U switches to Texture, which paints with the printing dots too"))

    def _texture_here(self, job, spot):
        """v0.37.75: can the picked spot give a texture on this page? Says why not."""
        if getattr(self, "pencil_src_job", job) is not job:
            self.status.configure(text="The texture was picked on another page: Alt + click a spot on this page first.")
            return False
        if cc.texture_patch(job.clean, spot) is None:
            self.status.configure(text="There is no clean patch of texture at the spot you picked (a line or another colour is too close). Alt + click a little further inside the texture.")
            return False
        return True

    def pencil_paper(self):
        """Paper: the pencil gets the page's paper colour (flat)."""
        job = self._cur()
        if job is None or job.clean is None:
            return
        H, W = job.clean.shape[:2]
        small = job.clean[::8, ::8].astype(np.float32) / 255.0
        self.pencil_rgb = cc.paper_near(small, np.zeros(small.shape[:2], np.uint8), 1)
        self.pencil_src = None
        self.var_tex.set(False)
        if not self.pencil_mode:
            self._toggle_tool("pencil")
        self._show_pencil()
        self.status.configure(text="Pencil loaded with the paper colour %s (flat)." % self._pencil_hex().upper())

    @safe_tool("Pencil")
    def pencil_stroke(self, pts):
        job = self._cur()
        if job is None or job.clean is None or not self.pencil_mode:
            return
        tex, guard, w = bool(self.var_tex.get()), bool(self.var_guard.get()), self.pane_c.brush_w
        if tex and self.pencil_src is None:
            self.status.configure(text="Texture paints with the printing dots of a spot you pick: Alt + click inside an even area first, then paint.")
            return
        if not tex and self.pencil_rgb is None:
            self.status.configure(text="Pick a colour first: Alt + click a spot on the cleaned page (or press Pick colour, or Paper).")
            return
        spot = tuple(self.pencil_src) if tex else None
        if tex and not self._texture_here(job, spot):
            return
        rgb = None if tex else tuple(int(v) for v in self.pencil_rgb[:3])
        amount = self._pct_of("pencil") / 100.0
        out, n = cc.pencil_strokes(job.clean.astype(np.float32) / 255.0, [pts], w, rgb=rgb, tex=spot, guard=guard, amount=amount)
        if not n:
            self.status.configure(text="Nothing painted: the stroke was empty or covers too much of the page (nearly all of it).")
            return
        edit = {"kind": "pencil", "pts": [tuple(p) for p in pts], "width": w, "guard": guard}
        if amount < 1.0:
            edit["amount"] = round(amount, 2)
        edit.update({"tex": spot} if tex else {"rgb": rgb})
        self._commit_edit(out, "pencil_strokes", "Painted%s. Z undoes, V compares; the stroke is in the list with a red x to remove it."
                          % (" (texture)" if tex else " with " + self._pencil_hex().upper()), edit)

    @safe_tool("Eraser")
    def eraser_stroke(self, pts):
        job = self._cur()
        if job is None or job.clean is None or not self.eraser_mode:
            return
        guard, w = bool(self.var_guard.get()), self.pane_c.brush_w
        out, n, paper = cc.erase_strokes(job.clean.astype(np.float32) / 255.0, [pts], w, guard=guard)
        if not n or not self._shows(out, None):
            self._insist("eraser", None, pts=[tuple(p) for p in pts], width=w, guard=guard, **({"paper": tuple(int(v) for v in paper[:3])} if paper is not None else {}))
            return
        self._commit_edit(out, "eraser_strokes", "Erased to the paper colour #%02X%02X%02X%s. Z undoes, V compares."
                          % (tuple(paper[:3]) + ("" if guard else " (black lines and colour were not kept)",)),
                          {"kind": "eraser", "pts": [tuple(p) for p in pts], "width": w, "guard": guard, "paper": tuple(int(v) for v in paper[:3])})

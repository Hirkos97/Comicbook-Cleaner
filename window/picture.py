"""The big picture: zoom, pan, the slider and the marks the fix tools draw on it."""
from __future__ import annotations

import math
import tkinter as tk

import cv2
import numpy as np
from PIL import Image, ImageTk

import comic_cleaner as cc
from window.basics import BRUSH_W, CLICK_SLOP, FG, FIT_MARGIN, MAX_PREVIEW_ZOOM, VIEW_BG, ZOOM_STEP, _TEXT_OWNERS
from window.strips import brush_radius_clamped, brush_ring_colour
from window.work import shift_held

# ==== the code ====


class ImagePane(tk.Canvas):
    """Canvas showing one image; view state (zoom + centre) is shared via `view`."""

    def __init__(self, master, title, view, on_change):
        super().__init__(master, bg=VIEW_BG, highlightthickness=0, cursor="fleur")
        self.title, self.view, self.on_change = title, view, on_change
        self.img = None                  # PIL image (full res)
        self.photo = None
        self._drag = None
        self._click = self._rclick = None    # where a left / right press started while it can still turn out to be a click (zoom in / out)
        self._map = (0.0, 0.0, 1.0)      # canvas -> image mapping of the last draw: x0, y0, zoom
        self.on_stroke, self.brush, self.brush_w = None, False, BRUSH_W     # freehand brush (Repair, Pencil, Eraser)
        self.brush_fill, self.brush_ring = "#ff3b30", "#ff3b30"     # the stroke being painted / the brush circle (v0.36.74: the pencil shows its colour)
        self.on_pick, self.pick_next = None, False                  # Alt + click (or the next click after Pick colour) takes a colour
        self._stroke, self._stroke_xy = None, []
        self.lasso, self.on_lasso, self._lasso, self._lasso_xy = False, None, None, []   # v0.36.83: free-form outline round an area
        self.fill, self.on_fill, self._fill_at = False, None, None    # v0.37.27: Fill area - a click inside an area
        self.split = None                 # split compare: x position of the divider as a fraction of the width (None = off)
        self.other_getter = None          # returns the original in the same geometry (PIL) for the split view, or None
        self._split_drag = False
        self._split_drawn = False         # the divider is on screen (only then can it be grabbed)
        self.on_image = None              # called after set_image (v0.36.73)
        self.empty_text = ""              # shown while no picture is loaded
        self.banner_reserve = 0           # width kept free at the right of the banner (for buttons placed over the image)
        self.banner = ""                  # tool name + instruction shown at the bottom of the image while a tool is on
        self.on_box = self.on_ref = None  # set on the CLEANED pane: drag a box round a stain / click a clean sample
        self.fix_mode = False             # 'Fix a stain' on: plain drag draws the box, plain click picks the clean colour
        self.mark_box = self.mark_ref = None
        self.mark_edit = None            # v0.37.61: the hand fix clicked in the list: outlined on the page
        self.safe_rings = self.area_mask = None      # v0.37.62: protected areas (green stripes); the area under the mouse with Fill area on (blue)
        self.on_over = self.line_key = None
        self.straight, self._line_from, self._ov = False, None, []
        self._rubber = None
        self.bind("<Configure>", lambda e: self.redraw())
        self.bind("<ButtonPress-1>", self._press)
        self.bind("<B1-Motion>", self._move)
        self.bind("<ButtonRelease-1>", self._release)
        self.bind("<Alt-Button-1>", self._alt_pick)                 # v0.36.74: the pencil's colour
        self.bind("<ButtonPress-3>", self._press_pan)               # right button always pans (even while fixing a stain)
        self.bind("<B3-Motion>", self._move)
        self.bind("<ButtonRelease-3>", self._release_pan)
        self.bind("<Motion>", self._hover)
        self.bind("<Leave>", lambda e: self.delete("brushcur"))
        self.bind("<MouseWheel>", self._wheel)          # Windows / macOS
        self.bind("<Button-4>", lambda e: self._zoom(1.15, e))   # Linux
        self.bind("<Button-5>", lambda e: self._zoom(1 / 1.15, e))

    def set_image(self, pil):
        self.img = pil
        self.redraw()
        if self.on_image:
            self.on_image()                                          # v0.36.73: the slider view puts the pane with a picture on top

    # -- geometry
    def fit_zoom(self):
        if self.img is None:
            return 1.0
        m = 2 * FIT_MARGIN if self.img.width > 4 * FIT_MARGIN else 0           # v0.37.0: a grey frame round the whole page, so its edges show
        w, h = max(self.winfo_width() - m, 1), max(self.winfo_height() - m, 1)
        return min(w / self.img.width, h / self.img.height)

    def redraw(self):
        self.delete("all")
        if self.img is None:
            if self.empty_text:
                w_, h_ = max(self.winfo_width(), 2), max(self.winfo_height(), 2)
                self.create_text(w_ / 2, h_ / 2, text=self.empty_text, fill="#7a7a7a", font=("Segoe UI", 13), justify="center",
                                 width=max(w_ - 60, 100))
            return
        cw, ch = max(self.winfo_width(), 2), max(self.winfo_height(), 2)
        fz = self.fit_zoom()
        z = fz if self.view["fit"] else self.view["zoom"]
        iw, ih = self.img.size
        cx, cy = self.view["cx"] * iw, self.view["cy"] * ih
        if self.view["fit"]:
            cx, cy = iw / 2, ih / 2
        # source rectangle (in image px) that fills the canvas
        sw, sh = cw / z, ch / z
        x0, y0 = cx - sw / 2, cy - sh / 2
        x0 = min(max(x0, min(0, iw - sw)), max(0, iw - sw)) if sw < iw else (iw - sw) / 2
        y0 = min(max(y0, min(0, ih - sh)), max(0, ih - sh)) if sh < ih else (ih - sh) / 2
        box = (max(0, x0), max(0, y0), min(iw, x0 + sw), min(ih, y0 + sh))
        if box[2] <= box[0] or box[3] <= box[1]:
            return
        crop = self.img.crop(tuple(int(round(v)) for v in box))
        tw, th = max(1, int(round(crop.width * z))), max(1, int(round(crop.height * z)))
        resample = Image.LANCZOS if z < 1 else (Image.NEAREST if z >= 3 else Image.BICUBIC)
        crop = crop.resize((tw, th), resample)
        split_x = None
        self._split_drawn = False
        if self.split is not None and self.other_getter:
            other = self.other_getter()
            if other is not None and other.size == self.img.size:
                split_x = int(self.split * cw)
                oc = other.crop(tuple(int(round(v)) for v in box)).resize((tw, th), resample)
                left = int(split_x - (box[0] - x0) * z)               # divider position inside the drawn picture
                if left > 0:
                    crop = crop.copy()
                    crop.paste(oc.crop((0, 0, min(left, tw), th)), (0, 0))
        self.photo = ImageTk.PhotoImage(crop)
        self._map = (x0, y0, z)
        self.create_image((box[0] - x0) * z, (box[1] - y0) * z, image=self.photo, anchor="nw")
        self._draw_marks()
        if split_x is not None:
            self._split_drawn = True
            self.create_line(split_x, 0, split_x, ch, fill="#ffd60a", width=2, tags="split")
            self.create_oval(split_x - 14, ch // 2 - 14, split_x + 14, ch // 2 + 14, fill="#262626", outline="#ffd60a", width=2, tags="split")
            self.create_text(split_x, ch // 2, text="\u25c0\u25b6", fill="#ffd60a", font=("Segoe UI", 8, "bold"), tags="split")
            self.create_text(split_x - 8, 44, text="ORIGINAL", fill="#ffd60a", anchor="e", font=("Segoe UI", 9, "bold"), tags="split")
            self.create_text(split_x + 8, 44, text="CLEANED", fill="#ffd60a", anchor="w", font=("Segoe UI", 9, "bold"), tags="split")
        else:
            self._draw_title()                                       # (with the divider, its own ORIGINAL / CLEANED labels say it)
        if self.banner:                                              # a plate exactly as wide as the text (measured, not guessed)
            avail = max(cw - self.banner_reserve, 200) - 6
            txt = self.create_text(16, ch - 18, text=self.banner, fill="#ffd60a", anchor="w", font=("Segoe UI", 10, "bold"),
                                   width=max(120, avail - 20), tags="banner")       # wraps to two lines on a narrow view
            try:
                x0, y0, x1, y1 = self.bbox(txt)
            except Exception:
                x0, y0, x1, y1 = 16, ch - 28, 6 + 8 * len(self.banner) + 20, ch - 8
            plate = self.create_rectangle(6, min(y0, ch - 30) - 4, x1 + 10, max(y1, ch - 8) + 4, fill="#262626", outline="#ff9f0a",
                                          tags="banner")
            self.tag_lower(plate, txt)

    def _draw_title(self):
        """The ORIGINAL / CLEANED badge: a dark plate that is exactly as wide as the text (measured, not guessed)."""
        txt = self.create_text(13, 16, text=self.title, fill="#ffffff", anchor="w", font=("Segoe UI", 9, "bold"))
        try:
            right = self.bbox(txt)[2] + 7
        except Exception:
            right = 6 + 8 * len(self.title) + 14                     # could not measure: the old estimate
        plate = self.create_rectangle(6, 6, right, 26, fill="#262626", outline="")
        self.tag_lower(plate, txt)

    # -- marks for "fix this spot"
    def _to_img(self, ex, ey):
        x0, y0, z = self._map
        iw, ih = self.img.size
        return min(max((x0 + ex / z) / iw, 0.0), 1.0), min(max((y0 + ey / z) / ih, 0.0), 1.0)

    def _to_canvas(self, fx, fy):
        x0, y0, z = self._map
        iw, ih = self.img.size
        return (fx * iw - x0) * z, (fy * ih - y0) * z

    def set_safe(self, rings):
        self.safe_rings, self._safe_mask = rings, None
        self._draw_over()

    def set_area(self, mask):
        self.area_mask = mask
        self._draw_over()

    def _draw_over(self):
        """v0.37.62: the see-through layers over the page: blue where Fill area will work, green stripes where nothing may."""
        self.delete("over")
        self._ov = []
        if self.img is None or (self.area_mask is None and not self.safe_rings):
            return
        iw, ih = self.img.size
        x0, y0, z = self._map
        cw, ch = max(self.winfo_width(), 2), max(self.winfo_height(), 2)
        bx = (int(max(0, x0)), int(max(0, y0)), int(min(iw, math.ceil(x0 + cw / z))), int(min(ih, math.ceil(y0 + ch / z))))
        if bx[2] <= bx[0] or bx[3] <= bx[1]:
            return
        size = (max(1, int(round((bx[2] - bx[0]) * z))), max(1, int(round((bx[3] - bx[1]) * z))))
        if self.safe_rings and (self._safe_mask is None or self._safe_mask.shape != (ih, iw)):
            self._safe_mask = cc.poly_mask((ih, iw), self.safe_rings)
        for m, rgb, stripes in ((self.area_mask, (30, 120, 255), False), (self._safe_mask if self.safe_rings else None, (50, 205, 110), True)):
            if m is None or m.shape[:2] != (ih, iw):
                continue
            part = cv2.resize(m[bx[1]:bx[3], bx[0]:bx[2]], size, interpolation=cv2.INTER_AREA if z < 1 else cv2.INTER_NEAREST)
            on = (part > 100).astype(np.uint8)
            if not on.any():
                continue
            rim = cv2.morphologyEx(np.pad(on, 1), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))[1:-1, 1:-1] > 0
            if stripes:
                yy, xx = np.ogrid[:size[1], :size[0]]
                a = np.where((on > 0) & ((xx + yy) % 12 < 2), 190, 0)
            else:
                a = on.astype(np.int32) * 80
            a = np.where(rim, 235, a).astype(np.uint8)
            pic = ImageTk.PhotoImage(Image.fromarray(np.dstack([np.full(a.shape, v, np.uint8) for v in rgb] + [a]), "RGBA"))
            self._ov.append(pic)
            self.create_image((bx[0] - x0) * z, (bx[1] - y0) * z, image=pic, anchor="nw", tags="over")
        for t in ("split", "banner", "brushcur", "rubber"):
            self.tag_raise(t)

    def _draw_edit(self, e):
        """v0.37.61: the place of a hand fix, in yellow dashes: its outline (Fill area), its stroke and the box round it (Brush), its box, or the whole page."""
        look = dict(fill="#ffc800", width=2, dash=(6, 4))
        rings = e.get("poly") or []
        if rings and not isinstance(rings[0][0], (list, tuple)):
            rings = [rings]
        for r in rings:
            if len(r) > 2:
                step = max(1, len(r) // 1500)
                pts = [self._to_canvas(*p[:2]) for p in list(r)[::step]]
                self.create_line(*[v for p in pts + pts[:1] for v in p], **look)
        if rings:
            return
        b = e.get("box")
        if e.get("pts"):
            ps = [self._to_canvas(*p[:2]) for p in e["pts"]]
            r = max(4.0, 0.5 * float(e.get("width", 0.0)) * self.img.size[0] * self._map[2])
            xs, ys = [p[0] for p in ps], [p[1] for p in ps]
            c = (min(xs) - r, min(ys) - r, max(xs) + r, max(ys) + r)
        elif e.get("pt") and not b:
            x, y = self._to_canvas(*e["pt"])
            c = (x - 12, y - 12, x + 12, y + 12)
        else:
            b = b or (0.0, 0.0, 1.0, 1.0)
            c = self._to_canvas(b[0], b[1]) + self._to_canvas(b[2], b[3])
        self.create_line(c[0], c[1], c[2], c[1], c[2], c[3], c[0], c[3], c[0], c[1], **look)

    def _draw_marks(self):
        if self.img is None:
            return
        self._draw_over()
        if self.mark_edit:
            self._draw_edit(self.mark_edit)
        if self.mark_box:
            a, b = self._to_canvas(self.mark_box[0], self.mark_box[1]), self._to_canvas(self.mark_box[2], self.mark_box[3])
            self.create_rectangle(a[0], a[1], b[0], b[1], outline="#ff3b30", width=2, dash=(6, 3))
        if self.mark_ref:
            x, y = self._to_canvas(*self.mark_ref)
            self.create_oval(x - 9, y - 9, x + 9, y + 9, outline="#34c759", width=3)
            self.create_line(x - 14, y, x + 14, y, fill="#34c759", width=2)
            self.create_line(x, y - 14, x, y + 14, fill="#34c759", width=2)

    def set_marks(self, box=None, ref=None):
        self.mark_box, self.mark_ref = box, ref
        self.redraw()

    # -- interaction (updates shared view, then asks both panes to redraw)
    def set_banner(self, text):
        if text != self.banner:
            self.banner = text
            self.redraw()

    def _hover(self, e):
        """Repair tool: show the brush as a circle of its real size on the cursor.
        v0.37.22 ('Scale the brush indicator ... radius with brush size, and adjust its brightness/lightness with strength. Clamp extreme radii and keep
        a subtle contrast outline'): the radius is kept between BRUSH_R_MIN and BRUSH_R_MAX_SHARE of the picture area; a dark ring under the coloured
        one keeps it visible on light and dark panels; the colour runs from dim (low strength) to full (high strength); a dot marks the centre."""
        self.delete("brushcur")
        self.delete("lineto")
        if self.img is not None and self.fix_mode and self.fill and self.on_over and self._fill_at is None:
            iw_, ih_ = self.img.size
            if 0 <= self._map[0] + e.x / self._map[2] < iw_ and 0 <= self._map[1] + e.y / self._map[2] < ih_:
                self.on_over(*self._to_img(e.x, e.y))
        if self.brush and self.img is not None and self._stroke is None and shift_held(e) and self._line_start() is not None:
            a = self._to_canvas(*self._line_start())                 # v0.37.62: Shift: the line a click would paint
            self.create_line(a[0], a[1], e.x, e.y, fill="#ffd60a", width=2, dash=(6, 3), tags="lineto")
        if self.brush and self.img is not None:
            r = self.brush_w * self.img.size[0] * self._map[2] / 2.0
            r = brush_radius_clamped(r, self.winfo_width(), self.winfo_height())
            col = brush_ring_colour(self.brush_ring, getattr(self, "brush_level", None))
            self.create_oval(e.x - r - 1, e.y - r - 1, e.x + r + 1, e.y + r + 1, outline="#000000", width=3, tags="brushcur")
            self.create_oval(e.x - r, e.y - r, e.x + r, e.y + r, outline=col, width=1, tags="brushcur")
            if r >= 6:
                self.create_oval(e.x - 1, e.y - 1, e.x + 1, e.y + 1, outline=col, fill=col, tags="brushcur")

    def set_fix_mode(self, on, brush=False, lasso=False, fill=False):
        self.fix_mode = on
        self.brush = bool(on and brush)                              # brush: paint a stroke instead of dragging a box
        self.lasso = bool(on and lasso and not brush)                # v0.36.83: draw a free-form outline instead of dragging a box
        self.fill = bool(on and fill and not brush)                  # v0.37.27: click inside an area
        self.configure(cursor="pencil" if self.brush else ("crosshair" if on else "fleur"))
        if not on:
            self.pick_next = False

    def _line_start(self):
        """Where a straight line starts: the end of the last stroke, made with this tool on this page."""
        if self._line_from is None or (self.line_key and self._line_from[0] != self.line_key()):
            return None
        return self._line_from[1]

    def _keys_back(self):
        """v0.37.61: a click on the page takes the keyboard back from a text box (after a Hex colour was typed, Z and the tool keys went on into that box)."""
        try:
            if isinstance(self.focus_get(), _TEXT_OWNERS):
                self.focus_set()
        except Exception:
            pass

    def _alt_pick(self, e):
        self._keys_back()
        if self.img is not None and self.on_pick:
            self.pick_next = False
            self.on_pick(*self._to_img(e.x, e.y))
        return "break"

    def _press(self, e):
        self._keys_back()
        if self.pick_next and self.img is not None and self.on_pick:
            self.pick_next = False                           # Pick colour: this click takes the colour
            self.on_pick(*self._to_img(e.x, e.y))
            return
        if self.split is not None and self._split_drawn and abs(e.x - self.split * max(self.winfo_width(), 1)) <= 14:
            self._split_drag = True                          # grab the divider (works whatever tool is on)
            return
        if self.img is not None and self.fix_mode and self.brush and self.on_stroke:
            at = self._line_start() if shift_held(e) else None
            self.straight = at is not None                            # v0.37.62: Shift + click: a straight line from the last click or stroke
            self._stroke = ([at] if self.straight else []) + [self._to_img(e.x, e.y)]
            self._stroke_xy = ([self._to_canvas(*at)] if self.straight else []) + [(e.x, e.y)]
            return
        if self.img is not None and self.fix_mode and self.fill and self.on_fill:
            self._fill_at = (e.x, e.y)                               # v0.37.27: Fill area - a click (a drag moves the page)
            self._drag = (e.x, e.y)
            return
        if self.img is not None and self.fix_mode and self.lasso and self.on_lasso:
            self._lasso = [self._to_img(e.x, e.y)]                   # v0.36.83: start of a free-form outline (a click on its own: a clean colour)
            self._lasso_xy = [(e.x, e.y)]
            return
        if self.img is not None and self.on_box and self.fix_mode:
            self._rubber = (e.x, e.y)                                # drag = box round the stain, click = clean colour
            return
        self._drag = (e.x, e.y)
        self._click = (e.x, e.y)                                     # no tool on: a click without moving zooms in on that spot

    def _press_pan(self, e):
        self._drag = (e.x, e.y)
        self._rclick = (e.x, e.y)                                    # right-click without moving zooms back out

    def _release_pan(self, e):
        click, self._rclick, self._drag = self._rclick, None, None
        if click is not None and self.img is not None and abs(e.x - click[0]) <= CLICK_SLOP and abs(e.y - click[1]) <= CLICK_SLOP:
            self.step_zoom(-1, e.x, e.y)

    def _release(self, e):
        if self._split_drag:
            self._split_drag = False
            return
        if self._fill_at is not None:                                 # v0.37.27: Fill area
            at, self._fill_at, self._drag = self._fill_at, None, None
            if self.img is not None and self.on_fill and abs(e.x - at[0]) <= CLICK_SLOP and abs(e.y - at[1]) <= CLICK_SLOP:
                self.on_fill(*self._to_img(at[0], at[1]))
            return
        if self._stroke is not None and self.img is not None:
            pts, self._stroke, self._stroke_xy = self._stroke, None, []
            self.delete("rubber")
            self.delete("lineto")
            if self.on_stroke and pts:
                self._line_from = (self.line_key() if self.line_key else None, pts[-1])
                self.on_stroke(pts)
            self.straight = False
            self._drag = None
            return
        if self._lasso is not None and self.img is not None:
            pts, xy, self._lasso, self._lasso_xy = self._lasso, self._lasso_xy, None, []
            self.delete("rubber")
            xs, ys = [p[0] for p in xy], [p[1] for p in xy]
            if len(pts) >= 3 and (max(xs) - min(xs)) > 6 and (max(ys) - min(ys)) > 6:
                self.on_lasso(pts)                                   # the outline is closed back to where it started
            elif self.on_ref:
                self.on_ref(*self._to_img(e.x, e.y))                 # a click: this spot has the correct colour (Stain) / true black
            self._drag = None
            return
        if self._rubber is not None and self.img is not None:
            start, self._rubber = self._rubber, None
            self.delete("rubber")
            a, b = self._to_img(*start), self._to_img(e.x, e.y)
            if abs(e.x - start[0]) < 5 and abs(e.y - start[1]) < 5:
                if self.on_ref:
                    self.on_ref(*b)                                  # a click: this spot has the correct colour
            else:                                                    # (v0.37.54: a box under half a percent of the page was dropped without a word)
                self.on_box(min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1]))
        click, self._click, self._drag = self._click, None, None
        if click is not None and self.img is not None and abs(e.x - click[0]) <= CLICK_SLOP and abs(e.y - click[1]) <= CLICK_SLOP:
            self.step_zoom(1, e.x, e.y)                                # a plain click on the picture: zoom in on that spot

    def _move(self, e):
        if self._split_drag:
            self.split = min(max(e.x / max(self.winfo_width(), 1), 0.02), 0.98)
            self.redraw()
            return
        if self._stroke is not None:
            if self.straight:                                         # (its end follows the mouse until the button is let go)
                del self._stroke[1:], self._stroke_xy[1:]
            self._stroke.append(self._to_img(e.x, e.y))
            self._stroke_xy.append((e.x, e.y))
            self.delete("rubber")
            self._hover(e)
            if len(self._stroke_xy) > 1 and self.img is not None:
                wpx = max(3, int(self.brush_w * self.img.size[0] * self._map[2]))
                self.create_line(*[c for p in self._stroke_xy for c in p], fill=self.brush_fill, width=wpx, capstyle="round",
                                 joinstyle="round", tags="rubber", stipple="gray50")
            return
        if self._lasso is not None:
            self._lasso.append(self._to_img(e.x, e.y))
            self._lasso_xy.append((e.x, e.y))
            self.delete("rubber")
            if len(self._lasso_xy) > 1:
                self.create_line(*[c for p in self._lasso_xy + self._lasso_xy[:1] for c in p], fill="#ff3b30", width=2, dash=(6, 3), tags="rubber")
            return
        if self._rubber is not None:
            self.delete("rubber")
            self.create_rectangle(self._rubber[0], self._rubber[1], e.x, e.y, outline="#ff3b30", width=2, dash=(6, 3), tags="rubber")
            return
        if self._drag is None or self.img is None:
            return
        start = self._click or self._rclick
        if start is not None:
            if abs(e.x - start[0]) <= CLICK_SLOP and abs(e.y - start[1]) <= CLICK_SLOP:
                return                                               # still within a click: do not pan yet
            self._click = self._rclick = None                        # it is a drag: pans, never zooms
        self._enter_manual()
        z = self.view["zoom"]
        dx, dy = (e.x - self._drag[0]) / z, (e.y - self._drag[1]) / z
        self._drag = (e.x, e.y)
        iw, ih = self.img.size
        self.view["cx"] = min(max(self.view["cx"] - dx / iw, 0.0), 1.0)
        self.view["cy"] = min(max(self.view["cy"] - dy / ih, 0.0), 1.0)
        self.on_change()

    def _wheel(self, e):
        self._zoom(1.15 if e.delta > 0 else 1 / 1.15, e)

    def _zoom(self, factor, e):
        """Scroll wheel: zoom about the point under the cursor; zooming out past the whole page snaps back to it."""
        if self.img is None:
            return
        fz, cur = self.fit_zoom(), self.current_zoom()
        new = min(cur * factor, MAX_PREVIEW_ZOOM)
        if new <= fz * 1.02:
            self.reset_zoom()
            return
        iw, ih = self.img.size
        fx, fy = self._to_img(e.x, e.y)                              # the picture point under the cursor stays under it
        cw, ch = max(self.winfo_width(), 2), max(self.winfo_height(), 2)
        self.view.update(fit=False, zoom=new, cx=min(max(fx - (e.x - cw / 2) / new / iw, 0.0), 1.0),
                         cy=min(max(fy - (e.y - ch / 2) / new / ih, 0.0), 1.0))
        self.on_change()

    def current_zoom(self):
        return self.fit_zoom() if self.view["fit"] else self.view["zoom"]

    def reset_zoom(self):
        """Back to the whole page in the window (the way every page opens)."""
        self.view.update(fit=True, cx=0.5, cy=0.5)
        self.on_change()

    def step_zoom(self, direction, x=None, y=None):
        """One zoom step in (+1) or out (-1), centred on the canvas point (x, y) (the view centre when None). Stepping in past the
        biggest zoom, or out to the whole page, returns to the whole page - the view can never get stuck zoomed in."""
        if self.img is None:
            return
        fz, cur = self.fit_zoom(), self.current_zoom()
        if direction > 0:
            if cur >= MAX_PREVIEW_ZOOM * 0.98:
                self.reset_zoom()
                return
            new = min(cur * ZOOM_STEP, MAX_PREVIEW_ZOOM)
        else:
            new = cur / ZOOM_STEP
            if new <= fz * 1.1:
                self.reset_zoom()
                return
        if x is not None:
            fx, fy = self._to_img(x, y)
        elif self.view["fit"]:
            fx, fy = 0.5, 0.5
        else:
            fx, fy = self.view["cx"], self.view["cy"]
        self.view.update(fit=False, zoom=new, cx=fx, cy=fy)
        self.on_change()

    def _enter_manual(self):
        if self.view["fit"]:
            self.view["fit"] = False
            self.view["zoom"] = self.fit_zoom()
            self.view["cx"] = self.view["cy"] = 0.5

"""The Settings window, and the panel that lists the changes of the page on screen."""
from __future__ import annotations

import tkinter as tk
from dataclasses import replace
from tkinter import filedialog, ttk

import comic_cleaner as cc
import restoration_session as rs
from window.basics import ACCENT, BG, EDGE_LABELS, EDGE_VALUES, FG, FONT, FONT_B, LINE, MUTED, OFF, TAGS, bind_wheel, hover_text
from window.edits import CANVAS_LABELS, CANVAS_VALUES, CHANGED_DOT, ROW_OFF, ROW_ON, STEP_HELP, badge_words
from window.strips import CARD_TITLE_FONT

# ==== the code ====


# --------------------------------------------------------------------------- #
# Settings dialog
# --------------------------------------------------------------------------- #
class SettingsDialog(tk.Toplevel):
    def __init__(self, master, opts, apply_cb, output_root="", auto_sample=False, sample_cb=None, canvas_era=None, canvas_cb=None):
        super().__init__(master)
        if canvas_era is None:
            canvas_era = getattr(master, "canvas_era", "off")           # v0.36.44: the window's own saved choice and setter (the call above is unchanged from 0.36.42)
        if canvas_cb is None:
            canvas_cb = getattr(master, "set_canvas_era", None)
        self.record_cb = getattr(master, "set_record_pages", None)                       # v0.36.56: the window's own saved choice and setter, like the canvas above
        self.record_var = tk.BooleanVar(value=bool(getattr(master, "record_pages", False)))
        self.title("Cleaning settings")
        self.configure(bg=BG)
        self.resizable(False, False)
        self.transient(master)
        self.apply_cb = apply_cb
        self.sample_cb = sample_cb
        self.canvas_cb = canvas_cb
        self.canvas_var = tk.StringVar(value=CANVAS_LABELS.get(cc.canvas_choice(canvas_era), CANVAS_LABELS["off"]))      # v0.36.44: a save-time choice, like the test samples: it never cleans a page again
        self.auto_sample_var = tk.BooleanVar(value=bool(auto_sample))      # v0.36.42: a workflow choice, not a cleaning option (switching it never cleans a page again)
        self.base_opts = opts
        self.vars = {
            "deskew": tk.BooleanVar(value=opts.deskew),
            "color": tk.BooleanVar(value=opts.color),
            "levels": tk.BooleanVar(value=opts.levels),
            "denoise_on": tk.BooleanVar(value=opts.denoise > 0),
            "deblur_on": tk.BooleanVar(value=opts.deblur > 0),
            "denoise": tk.DoubleVar(value=opts.denoise if opts.denoise > 0 else 1.0),
            "deblur": tk.DoubleVar(value=opts.deblur if opts.deblur > 0 else 1.0),
            "thin_text": tk.DoubleVar(value=opts.thin_text),
            "color_strength": tk.DoubleVar(value=opts.color_strength),
            "saturation": tk.DoubleVar(value=opts.saturation),
            "max_angle": tk.DoubleVar(value=opts.max_angle),
            "light_strength": tk.DoubleVar(value=opts.light_strength),
            "consistency": tk.BooleanVar(value=opts.consistency),
            "ink_fix": tk.BooleanVar(value=opts.ink_fix),
            "edge_ink_fix": tk.BooleanVar(value=opts.edge_ink_fix),
            "edge_paper": tk.BooleanVar(value=opts.edge_paper),
            "fix_frame": tk.BooleanVar(value=opts.fix_frame),
            "lettering": tk.BooleanVar(value=opts.lettering > 0),
            "restore_colour": tk.BooleanVar(value=opts.restore_colour > 0),
            "remove_smudges": tk.BooleanVar(value=opts.remove_smudges),
            "blend_colour": tk.BooleanVar(value=opts.blend_colour > 0),
            "centre_art": tk.BooleanVar(value=opts.centre_art),
            "crease_fix": tk.BooleanVar(value=opts.crease_fix > 0),         # v0.36.44: the three guarded repair passes (all off unless ticked)
            "stain_spot": tk.BooleanVar(value=opts.stain_spot > 0),
            "cool_fringe": tk.BooleanVar(value=opts.cool_fringe > 0),
            "edges": tk.StringVar(value=EDGE_LABELS.get(opts.rotate_edges, EDGE_LABELS["pad"])),
        }
        pad = dict(padx=10, pady=3)
        foot = ttk.Frame(self, padding=(12, 6, 12, 12))
        foot.pack(side="bottom", fill="x")                           # packed first: the buttons stay in view however tall the list is
        body = ScrollFrame(self)
        body.pack(side="top", fill="both", expand=True)
        f = ttk.Frame(body.inner, padding=(12, 12, 12, 0))
        f.grid()
        r = 0
        ttk.Label(f, foreground=MUTED, justify="left", wraplength=430, text="Cleaning strength (Gentle / Normal / Strong) is the slide in the "
                                             "Page assistant window.").grid(row=r, column=0, columnspan=3, sticky="w", **pad)
        r += 1
        for key, label, note in (("deskew", "Straighten (deskew)", ""),
                                 ("color", "Fix yellowing / paper colour", ""),
                                 ("levels", "Auto lighting: shadows, brightness, contrast", ""),
                                 ("consistency", "Match pages to each other", "Same paper colour, and stains removed the same way on every page."),
                                 ("edge_paper", "Clean stains on the blank paper along page edges and margins", ""),
                                 ("edge_ink_fix", "Remove stains that start at a page edge, even over art",
                                  "Within 1.4 in of the edge. Stains in the middle of a page are left for you to mark."),
                                 ("ink_fix", "Also try to remove stains anywhere on printed colour", "A best guess, so it is off by default."),
                                 ("fix_frame", "Trim black scan edges and repair damaged page sides",
                                  "Also fills slide-mount wedges; damaged sides are rebuilt as paper."),
                                 ("lettering", "Make lettering readable", "Sharpens blurred letters, thins bled ones, darkens faint ones."),
                                 ("restore_colour", "Strengthen printed colour that cleaning faded", "Flesh tones, sky and the like."),
                                 ("blend_colour", "Blend colour inside outlined areas", "Evens out ageing stains and off-colour patches (a face paler on one side); soft shading is kept as printed. Also brings a face that came out redder than the other faces on the page back toward the page's typical flesh tone (only its chroma, by a limited amount; a face lit differently is left alone). Pages where the art changes a lot are flagged."),
                                 ("remove_smudges", "Paint out grey smudges and dirt specks beside the art and in white balloons", "Dotted streaks, smears and tiny specks of dirt in the margins; page numbers, small print, lettering and colour are never touched."),
                                 ("centre_art", "Centre the art on older pages", "Equal empty paper left / right and top / bottom, by trimming the wider margin; nothing is added, the page is never larger."),
                                 ("crease_fix", "Blend away a fold across a page corner (strict; off by default)", "Only a straight 20-70 degree line between two page edges, through blank paper; never across a panel frame, lettering or art."),
                                 ("stain_spot", "Blend away a small isolated blotch on skin (off by default)", "Only a compact grey-brown spot ringed by flesh; anything doubtful is left for the Repair brush."),
                                 ("cool_fringe", "Ease the blue cast on line fringes and halftone greys (off by default)", "Blue, green, purple and plum inks and flesh tones are kept; covers are not touched.")):
            ttk.Checkbutton(f, text=label, variable=self.vars[key]).grid(row=r, column=0, columnspan=3, sticky="w", **pad)
            r += 1
            if note:
                ttk.Label(f, text=note, foreground=MUTED, font=("Segoe UI", 9), justify="left", wraplength=430).grid(
                    row=r, column=0, columnspan=3, sticky="w", padx=(34, 10), pady=(0, 3))
                r += 1
        for key, label, lo, hi in (("denoise", "Noise reduction", 0.2, 2.5), ("deblur", "Sharpen / deblur", 0.2, 2.5)):
            ttk.Checkbutton(f, text=label, variable=self.vars[key + "_on"]).grid(row=r, column=0, sticky="w", **pad)
            ttk.Scale(f, from_=lo, to=hi, variable=self.vars[key], length=180).grid(row=r, column=1, **pad)
            self._val_label(f, self.vars[key]).grid(row=r, column=2)
            r += 1
        for key, label, lo, hi in (("thin_text", "Thin blobby lettering (0 = off)", 0.0, 0.8),
                                   ("light_strength", "Lighting strength", 0.2, 1.5),
                                   ("color_strength", "Paper tint removal", 0.0, 1.0),
                                   ("saturation", "Colour saturation", 0.5, 1.5),
                                   ("max_angle", "Max rotation (deg)", 0.5, 6.0)):
            ttk.Label(f, text=label).grid(row=r, column=0, sticky="w", **pad)
            ttk.Scale(f, from_=lo, to=hi, variable=self.vars[key], length=180).grid(row=r, column=1, **pad)
            self._val_label(f, self.vars[key]).grid(row=r, column=2)
            r += 1
        ttk.Label(f, text="After straightening").grid(row=r, column=0, sticky="w", **pad)
        ttk.Combobox(f, textvariable=self.vars["edges"], values=list(EDGE_LABELS.values()), state="readonly",
                     width=30).grid(row=r, column=1, columnspan=2, sticky="w", **pad)
        r += 1
        ttk.Separator(f, orient="horizontal").grid(row=r, column=0, columnspan=3, sticky="ew", pady=6)
        r += 1
        ttk.Checkbutton(f, text="Write a record file beside each saved page", variable=self.record_var).grid(
            row=r, column=0, columnspan=3, sticky="w", **pad)
        r += 1
        ttk.Label(f, foreground=MUTED, justify="left", wraplength=430,
                  text="A small <page>.cleaning.json next to each saved page: the program version, the settings, what was done to the page, why it was flagged and any hand "
                       "edits. Only file names are written, never folders. A record that cannot be written shows as a warning; the page is saved anyway.").grid(
            row=r, column=0, columnspan=3, sticky="w", padx=(34, 10), pady=(0, 3))
        r += 1
        ttk.Checkbutton(f, text="Auto-save a test sample for flagged pages", variable=self.auto_sample_var).grid(
            row=r, column=0, columnspan=3, sticky="w", **pad)
        r += 1
        ttk.Label(f, foreground=MUTED, justify="left", wraplength=430,
                  text="Every page the cleaner flags for review is also bundled as a test sample (a .zip with the original, the cleaned page, the report, "
                       "the settings and why it was flagged) in a _test_samples folder next to your cleaned pages. The same page is never saved twice, "
                       "and a full disk or a folder you cannot write to only shows a warning: cleaning goes on.").grid(
            row=r, column=0, columnspan=3, sticky="w", padx=(34, 10), pady=(0, 3))
        r += 1
        ttk.Label(f, text="Standard 300 DPI canvas").grid(row=r, column=0, sticky="w", **pad)
        ttk.Combobox(f, textvariable=self.canvas_var, values=list(CANVAS_LABELS.values()), state="readonly", width=34).grid(
            row=r, column=1, columnspan=2, sticky="w", **pad)
        r += 1
        ttk.Label(f, foreground=MUTED, justify="left", wraplength=430,
                  text="Off keeps each page at its own size. Otherwise every page is saved on the canvas of a comic age (Golden 2325x3150, Silver 2063x3150, Bronze 1988x3075, "
                       "Modern 1988x3056 pixels at 300 x 300 DPI): the art is centred in proportion inside safe margins on a paper-matched ground (cream #F2EBD9 or white #FAFAFA). "
                       "Auto tells the age from the pages' proportions and paper (one age for the whole folder when its pages agree); pick an age to override it. "
                       "Applied as each page is saved: Undo, Reset page and Trim / rotate work on the cleaned art, and pages already saved get it when you click Finalize images again. "
                       "Wide spreads are left as they are.").grid(
            row=r, column=0, columnspan=3, sticky="w", padx=(34, 10), pady=(0, 3))
        r += 1
        ttk.Separator(f, orient="horizontal").grid(row=r, column=0, columnspan=3, sticky="ew", pady=6)
        r += 1
        ttk.Label(f, text="Save cleaned pages in:", font=("Segoe UI", 9, "bold")).grid(
            row=r, column=0, columnspan=3, sticky="w", **pad)
        r += 1
        self.root_var = tk.StringVar(value=output_root or "")
        ttk.Entry(f, textvariable=self.root_var, width=46).grid(row=r, column=0, columnspan=2, sticky="we", padx=10)
        ttk.Button(f, text="Browse...", command=self._browse).grid(row=r, column=2, padx=(0, 10))
        r += 1
        ttk.Label(f, foreground=MUTED, justify="left", wraplength=430,
                  text="A sub-folder named after each original folder is created here.\n"
                       "Leave empty to use a 'Cleaned' folder next to the originals.").grid(
            row=r, column=0, columnspan=3, sticky="w", padx=10, pady=(0, 6))
        ttk.Button(foot, text="Close", command=self.destroy).pack(side="right")
        ttk.Button(foot, text="Apply to this and later pages", command=self._apply).pack(side="right", padx=(0, 8))
        self.bind("<Escape>", lambda e: self.destroy())
        self._fit(body, f, foot)
        self.grab_set()

    def _fit(self, body, content, foot):
        """Size the window to its list, but never taller than the screen: a tall list scrolls and the buttons stay in view.
        v0.37.43: the grey notes wrap to the width of the tick boxes and sliders, so a long note makes the list longer, never wider."""
        try:
            self.update_idletasks()
            room_w = int(self.winfo_screenwidth() * 0.9)
            notes = [w for w in content.winfo_children() if w.winfo_class() == "TLabel" and int(str(w.cget("wraplength") or 0)) > 0]
            rows = [int(w.winfo_reqwidth()) + 20 for w in content.winfo_children() if w not in notes]
            wide = max(430, min(max(rows + [430]), room_w - 80))
            for w in notes:
                left = int(str(w.grid_info().get("padx", "10")).strip("()").replace(",", " ").split()[0])
                w.configure(wraplength=wide - left - 10)
            self.update_idletasks()
            want_w, want_h = int(content.winfo_reqwidth()) + 4, int(content.winfo_reqheight())
            room = int(self.winfo_screenheight() * 0.88) - int(foot.winfo_reqheight()) - 40
            body.canvas.configure(width=min(want_w, room_w), height=max(200, min(want_h, room)))
        except Exception:
            pass

    def _browse(self):
        d = filedialog.askdirectory(parent=self, title="Choose where cleaned pages are saved",
                                    initialdir=self.root_var.get() or None)
        if d:
            self.root_var.set(d)

    @staticmethod
    def _val_label(parent, var):
        sv = tk.StringVar(value="%.2f" % var.get())
        var.trace_add("write", lambda *a: sv.set("%.2f" % var.get()))
        return ttk.Label(parent, textvariable=sv, width=5)

    def _apply(self):
        v = self.vars
        opts = replace(
            self.base_opts,
            deskew=v["deskew"].get(), color=v["color"].get(), levels=v["levels"].get(),
            consistency=v["consistency"].get(), ink_fix=v["ink_fix"].get(), edge_ink_fix=v["edge_ink_fix"].get(), edge_paper=v["edge_paper"].get(), fix_frame=v["fix_frame"].get(),
            lettering=1.0 if v["lettering"].get() else 0.0,
            restore_colour=1.0 if v["restore_colour"].get() else 0.0,
            blend_colour=1.0 if v["blend_colour"].get() else 0.0,
            remove_smudges=v["remove_smudges"].get(), centre_art=v["centre_art"].get(),
            crease_fix=1.0 if v["crease_fix"].get() else 0.0, stain_spot=1.0 if v["stain_spot"].get() else 0.0, cool_fringe=1.0 if v["cool_fringe"].get() else 0.0,
            rotate_edges=EDGE_VALUES.get(v["edges"].get(), "pad"),
            thin_text=round(v["thin_text"].get(), 2),
            denoise=round(v["denoise"].get(), 2) if v["denoise_on"].get() else 0.0,
            deblur=round(v["deblur"].get(), 2) if v["deblur_on"].get() else 0.0,
            color_strength=round(v["color_strength"].get(), 2),
            saturation=round(v["saturation"].get(), 2),
            max_angle=round(v["max_angle"].get(), 2),
            light_strength=round(v["light_strength"].get(), 2),
        )
        self.apply_cb(opts, self.root_var.get().strip())
        if self.sample_cb is not None:
            self.sample_cb(self.auto_sample_var.get())
        if self.canvas_cb is not None:
            self.canvas_cb(CANVAS_VALUES.get(self.canvas_var.get(), "off"))
        if self.record_cb is not None:
            self.record_cb(self.record_var.get())


class ScrollFrame(ttk.Frame):
    """A frame whose content scrolls (vertical scroll bar + mouse wheel while the pointer is over it)."""

    def __init__(self, master):
        super().__init__(master)
        self.canvas = tk.Canvas(self, bg=BG, highlightthickness=0, borderwidth=0, width=1, height=1)
        self.bar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.bar.set)
        self.bar.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.inner = tk.Frame(self.canvas, bg=BG)
        self._win = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.inner.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfigure(self._win, width=e.width))
        # scrolls while the pointer is anywhere over this frame (rows included); removed again when the frame is destroyed
        bind_wheel(self, lambda n: self.canvas.yview_scroll(n, "units"), step=2)


class _StatusHint:
    """Stand-in for a label: hover explanations are shown in the window's status line instead of taking panel room."""

    def __init__(self, widget):
        self.widget = widget

    def configure(self, text=""):
        try:
            self.widget.winfo_toplevel().status.configure(text=text or "")
        except Exception:
            pass


# v0.37.53 ('the What was done area should be summarized by type of change enacted'): the types, in the order they are shown, and the steps of each (the
# automatic steps by key, the change rows by the id of their tool)
CHANGE_TYPES = (
    ("Page shape & edges", ("shape_1", "deskew", "fix_frame", "crop_cover", "centre_art")),
    ("Paper & stains", ("page_1", "page_2", "color", "edge_paper", "ink_fix", "consistency", "paper_tone", "stain_spot", "crease_fix", "cool_fringe")),
    ("Colour", ("colour_1", "colour_2", "colour_4", "colour_5", "restore_colour", "palette", "enrich", "blend_colour")),
    ("Black ink & light", ("colour_3", "black_anchor", "deep_black", "levels")),
    ("Lettering & balloons", ("lettering_1", "lettering_2", "lettering", "remove_smudges", "thin_text")),
    ("Noise & sharpness", ("denoise", "deblur")),
)
OTHER_CHANGES = "Other changes"
OWN_FIXES = "Your fixes"          # v0.37.61: every hand fix of the page in one place, on top, in the order made


def changes_by_type(entries):
    """(used, unused, notes) from AssistantPanel.merged_entries. used: [(type, its lines)] - the steps that were done, or that you switched off, each with
    your hand fixes first (OWN_FIXES); unused: the steps this page did not need and the optional ones; notes: the cleaner's remarks."""
    where = {k: t for t, keys in CHANGE_TYPES for k in keys}
    groups, unused, notes = {}, [], []
    for e in entries:
        if e["kind"] == "note":
            notes.append(e)
            continue
        if e["kind"] == "edit":
            groups.setdefault(OWN_FIXES, []).append(e)            # (v0.37.61: together; they were under their step, and those without one were not listed)
            continue
        act = e["act"] or ("", "")
        key = act[1][5:] if e["kind"] == "row" and str(act[1]).startswith("step_") else act[1]
        idle = not e["on"] and not e["partial"] and not e["flag"] and ((act[0] == "force" and act[2]) or e["detail"].startswith("optional"))
        if idle:
            unused.append(e)
            continue
        groups.setdefault(where.get(key, OTHER_CHANGES), []).append(e)
    if OWN_FIXES in groups:
        groups[OWN_FIXES].sort(key=lambda e: e.get("remove") if e.get("remove") is not None else -1)
    return [(t, groups[t]) for t in [OWN_FIXES] + [t for t, _k in CHANGE_TYPES] + [OTHER_CHANGES] if t in groups], unused, notes


def change_count(lines):
    """'3 changes', '1 change + 2 hand fixes', 'switched off': what a type's heading says."""
    n = sum(1 for e in lines if e["kind"] != "edit" and (e["on"] or e["partial"]))
    h = sum(1 for e in lines if e["kind"] == "edit" and e["on"])
    bits = ["%d change%s" % (n, "" if n == 1 else "s")] if n else []
    bits += ["%d hand fix%s" % (h, "" if h == 1 else "es")] if h else []
    return " + ".join(bits) or "switched off"


def changes_summary(used):
    """The page in a line or two: '6 changes' and one line for each type with what was done."""
    out = []
    for t, lines in used:
        done = [e for e in lines if e["kind"] != "edit" and (e["on"] or e["partial"])]
        h = sum(1 for e in lines if e["kind"] == "edit" and e["on"])
        what = [e["name"].split(" (")[0] for e in done] + (["%d hand fix%s" % (h, "" if h == 1 else "es")] if h else [])
        if what:
            out.append("%s:  %s" % (t, ", ".join(what)))
    return "\n".join(out)


class AssistantPanel(ttk.Frame):
    """Fixed panel between the ORIGINAL and CLEANED views. TOP: what is being changed and the status, live (v0.36.46: the Gentle - Strong
    slide that used to head this panel is gone). The step list lives in its own pop-up window (button 'Changes (active/total)...'): one row
    per change, a tick box (on / off - nothing is deleted), the name and a value badge with - / + (10 % steps, or 10 px for Crop / Trim).
    Clicking a row selects it; the buttons under the list tune the selected row. Below the rows, a collapsed group 'Other automatic steps'
    keeps every one of the 20 automatic on / off steps (and the 4 optional extras); noise, sharpen and lighting also have a value."""
    WIDTH = 480                                                      # the middle column (v0.36.62: it holds the change rows, which were in the pop-up; 400 -> 480 in v0.36.64: on a real screen the rows were cut off)
    POP_WIDTH = 440                                                  # the pop-up (the report)
    REPORT_W = 400                                                   # v0.36.73: the report beside the steps (slider view, wide window)

    def __init__(self, master, on_toggle, on_reset, on_select, on_tune, on_default, on_switch, on_box):
        super().__init__(master, width=self.WIDTH)
        self.pack_propagate(False)                                   # fixed width
        self.on_toggle, self.on_reset, self.on_select = on_toggle, on_reset, on_select
        self.on_tune, self.on_default, self.on_switch, self.on_box = on_tune, on_default, on_switch, on_box
        self.on_remove_edit = None                                   # set by the app: remove hand edit number i
        wrap = self.WIDTH - 30
        self._keep = []

        # ---- v0.36.62: the change rows (tick box, name, value badge, - / +) fill the middle column; the report (what is being changed live, then the finished list, status, progress)
        #      is in the pop-up window behind the button.
        top = ttk.Frame(self)
        self.btn_changes = ttk.Button(top, text="Report...", command=self.toggle_window)   # opens the pop-up report
        self.btn_changes.pack(side="bottom", fill="x", padx=10, pady=(4, 8))
        top.pack(fill="both", expand=True)
        self._top, self.wide = top, False
        side = ttk.Frame(self)                                       # v0.36.73: the same report, in the panel (shown by set_wide)
        self._side = side
        self.head2 = ttk.Label(side, text="", font=FONT_B, padding=(4, 8, 6, 0), wraplength=self.REPORT_W - 20)
        self.head2.pack(fill="x")
        self.status2 = ttk.Label(side, text="", foreground=MUTED, padding=(4, 2, 6, 4), wraplength=self.REPORT_W - 20)
        self.status2.pack(fill="x")
        tf2 = ttk.Frame(side)
        tf2.pack(fill="both", expand=True)
        sb2 = ttk.Scrollbar(tf2, orient="vertical")
        sb2.pack(side="right", fill="y")
        self.txt2 = tk.Text(tf2, wrap="word", relief="flat", padx=6, pady=2, font=FONT, cursor="arrow", height=5,
                            bg=BG, fg=FG, insertbackground=FG, highlightthickness=0, width=1, yscrollcommand=sb2.set)
        self.txt2.pack(side="left", fill="both", expand=True)
        sb2.configure(command=self.txt2.yview)
        self.win = tk.Toplevel(self.winfo_toplevel())
        self.win.title("Report for this page")
        self.win.geometry("%dx%d" % (self.POP_WIDTH, 560))
        self.win.minsize(320, 240)
        self.win.configure(bg=BG)
        self.win.withdraw()
        self.win.protocol("WM_DELETE_WINDOW", self.win.withdraw)
        self.win.bind("<Escape>", lambda e: self.win.withdraw())
        self.head = ttk.Label(self.win, text="", font=FONT_B, padding=(10, 8, 10, 0), wraplength=self.POP_WIDTH - 30)
        self.head.pack(fill="x")
        row = ttk.Frame(self.win, padding=(10, 2, 10, 4))
        row.pack(fill="x")
        self.bar = ttk.Progressbar(row, mode="indeterminate", length=70)       # shown only while a page is being cleaned
        self._bar_row = row
        self.status = ttk.Label(row, text="", foreground=MUTED, wraplength=self.POP_WIDTH - 120)
        self.status.pack(side="left", padx=8)
        tf = ttk.Frame(self.win)
        tf.pack(fill="both", expand=True)
        sb = ttk.Scrollbar(tf, orient="vertical")
        sb.pack(side="right", fill="y")
        self.txt = tk.Text(tf, wrap="word", relief="flat", padx=10, pady=2, font=FONT, cursor="arrow", height=5,
                           bg=BG, fg=FG, insertbackground=FG, highlightthickness=0, width=1, yscrollcommand=sb.set)
        self.txt.pack(side="left", fill="both", expand=True)
        sb.configure(command=self.txt.yview)
        for tag, col in TAGS.items():
            self.txt.tag_configure(tag, foreground=col)
        self.txt.tag_configure("name", font=FONT_B, foreground=FG)
        self.txt.configure(state="disabled")
        for tag, col in TAGS.items():
            self.txt2.tag_configure(tag, foreground=col)
        self.txt2.tag_configure("name", font=FONT_B, foreground=FG)
        self.txt2.configure(state="disabled")

        # ---- the change rows, in the middle column
        self.win_title = ttk.Label(top, text="Changes made to this page", font=FONT_B, padding=(10, 8, 10, 0), wraplength=self.WIDTH - 20)
        self.win_title.pack(fill="x")
        self.hint = _StatusHint(self)                                # hover explanations go to the main window's status line
        self.foot = ttk.Frame(top, padding=(10, 4, 10, 8))
        self.foot.pack(fill="x", side="bottom")
        self.lbl_tune = ttk.Label(self.foot, text="Click a step, then use - / + (or the mouse wheel over its value).", foreground=MUTED,
                                  wraplength=self.WIDTH - 40, justify="left")      # v0.36.64: its own line (the buttons covered its end on a real screen)
        self.lbl_tune.pack(fill="x", pady=(0, 2))
        tune = ttk.Frame(self.foot)
        tune.pack(fill="x", pady=(0, 6))
        self.btn_dflt = ttk.Button(tune, text="Default", width=8, command=self._default)
        self.btn_plus = ttk.Button(tune, text="+", width=3, command=lambda: self._tune(1))
        self.btn_minus = ttk.Button(tune, text="−", width=3, command=lambda: self._tune(-1))
        self.btn_dflt.pack(side="right")
        self.btn_plus.pack(side="right", padx=2)
        self.btn_minus.pack(side="right")
        self.btn_reset = ttk.Button(self.foot, text="Reset to recommended", command=self.on_reset)
        self.btn_reset.pack(fill="x")
        self.on_apply = None                                         # set by the app: clean the page again now with the changes made so far
        self.btn_apply = ttk.Button(self.foot, text="Clean now", command=lambda: self.on_apply() if self.on_apply else None)   # shown only while changes are waiting (v0.36.62)
        self.scroll = ScrollFrame(top)                               # step rows: scroll bar when they do not all fit
        self.scroll.pack(fill="both", expand=True, padx=(10, 0))
        self.box = self.scroll.inner
        self.row_ids, self.enabled, self.group_open = [], True, False
        self.selected = None                                         # id of the selected row
        self.highlight = set()                                      # step keys to outline as 'check this'
        hover_text(self.btn_changes, lambda s: self.hint.configure(text=s), "Open the report of what was done to this page, step by step, with the cleaner's reasons and the flags (key L). The changes you can switch on or off are in the middle column.")
        for b_, t_ in ((self.btn_minus, "Less: 10 % weaker (Crop / Trim: 10 px less margin)"), (self.btn_plus, "More: 10 % stronger (greyed at the strongest setting)"),
                       (self.btn_dflt, "Back to the default value of the selected step")):
            hover_text(b_, lambda s, t=t_: self.hint.configure(text=t if s else ""), "on")

    # -- v0.36.96 ('make the what was done list a comprehensive list of everything done and not done. To the left of each is a checkbox ... The checkboxes
    #    can then also be used to perform and remove the setting'): one list of every step in three columns under the construction line. Ticked = done;
    #    a click on the box takes the step off (or puts it back) and the page is cleaned again; - / + on the line sets its strength. The old step rows and
    #    report are still built (hidden): the keys and the checks use them.
    on_summary = None                                                 # v0.37.53: set by the App (the page's changes in a few words, by type)
    on_force = None                                                   # v0.36.97: set by the App (force a step on / back to automatic)

    def use_merged(self):
        self.merged_on = True
        self._top.pack_forget()
        self._side.pack_forget()
        self.btn_changes.pack_forget()
        mf = ttk.Frame(self)
        self.m_frame = mf
        head = ttk.Frame(mf)
        head.pack(fill="x", pady=(2, 4))
        self.m_title = ttk.Label(head, text="WHAT WAS DONE ON THIS PAGE", foreground=MUTED, font=CARD_TITLE_FONT)
        self.m_title.pack(side="left")
        self.m_hint = ttk.Label(mf, text="ticked = done  \u00b7  click a box to take a step off or put it back (the page is cleaned again)  \u00b7  \u2212 / + sets the strength",
                                foreground=MUTED, font=("Segoe UI", 9), justify="left", wraplength=280)
        self.m_hint.pack(fill="x", pady=(0, 4))                             # (v0.37.6: a narrow column - the hint and the buttons on lines of their own)
        mf.bind("<Configure>", lambda e: (self.m_hint.configure(wraplength=max(160, e.width - 8)),
                                          self.m_status.configure(wraplength=max(100, e.width - self.m_reset.winfo_reqwidth() - 16))), add="+")
        head2 = ttk.Frame(mf)
        head2.pack(fill="x", pady=(0, 4))
        self.m_reset = ttk.Button(head2, text="Reset to recommended", command=self.on_reset, padding=(8, 1))
        self.m_reset.pack(side="right")
        self.m_apply = ttk.Button(head2, text="Reprocess", command=lambda: self.on_apply() if self.on_apply else None, padding=(8, 1), style="Main.TButton")
        self.m_status = ttk.Label(head2, text="", foreground=MUTED, justify="left")
        self.m_status.pack(side="left")
        self.m_scroll = ScrollFrame(mf)
        self.m_scroll.pack(fill="both", expand=True)
        self.m_live = ttk.Frame(mf)                                   # while a page is being cleaned: the live steps (the report text)
        self.m_items, self.m_open = [], set()
        mf.pack(fill="both", expand=True)
        self._side.pack(in_=self.m_live, fill="both", expand=True)   # (the live steps / message text, shown while cleaning)
        self._m_show("list")

    def _m_show(self, which):
        """'list' (the merged list) or 'text' (live steps while cleaning, or a message such as 'Waiting')."""
        if which == "list":
            self.m_live.pack_forget()
            if not self.m_scroll.winfo_manager():
                self.m_scroll.pack(fill="both", expand=True)
        else:
            self.m_scroll.pack_forget()
            if not self.m_live.winfo_manager():
                self.m_live.pack(fill="both", expand=True)
        self._m_which = which

    def merged_entries(self, rows, group, report_rows=()):
        """v0.36.96: the lines of the merged list, in order: the page's change rows (with their hand fixes under them), every other automatic step, the
        optional extras, then the cleaner's notes (no box). Each: dict(kind, on, name, detail, tune, act, flag, partial, edit)."""
        out = []
        for r in rows:
            tune = (r["id"], r["badge"], r["can_up"], r["can_down"]) if (r["pct"] is not None or (r["tool_id"] == "shape_1" and r["tunable"])) else None
            detail = r["detail"] or ("" if tune else badge_words(r["badge"]))
            out.append(dict(kind="row", on=bool(r["active"]), name=r["label"], detail=detail, tune=tune, act=("toggle", r["id"]),
                            flag=self._row_flag(r), partial=bool(r["partial"]), help=r["help"], sel=r["id"]))
            for b in r["boxes"]:
                out.append(self.fix_entry(b))
        for b in getattr(self, "loose", None) or ():                  # v0.37.61: the hand fixes that belong to no step (Remove tint, Spots, Eraser ...)
            out.append(self.fix_entry(b))
        for g in group or ():
            avail = g["available"]
            if g.get("owner") and avail:
                continue                                              # (the same step is a row above)
            t = g.get("tune")
            tune = (t["id"], "%d%%" % t["pct"], t["can_up"], t["can_down"]) if (t and avail) else None
            if g.get("optional"):
                out.append(dict(kind="switch", on=bool(g["on"]), name=g["label"], detail=g["detail"] or "optional - not recommended automatically",
                                tune=None, act=("switch", g["key"], not g["on"]), flag=False, partial=False, help=STEP_HELP.get(g["key"], "")))
            elif avail and g.get("forced"):
                out.append(dict(kind="switch", on=True, name=g["label"], detail=(g["detail"] or "done") + "  (forced on by you)", tune=tune,
                                act=("force", g["key"], False), flag=g["key"] in self.highlight, partial=False,
                                help="You forced this step on. Untick it to let the cleaner decide again."))
            elif avail:
                out.append(dict(kind="switch", on=bool(g["on"]), name=g["label"], detail=g["detail"] or ("done" if g["on"] else "taken off"), tune=tune,
                                act=("switch", g["key"], not g["on"]), flag=g["key"] in self.highlight, partial=False, help=STEP_HELP.get(g["key"], "")))
            elif g.get("forced"):                                     # v0.36.97: forced on, but it found nothing to change on this page
                out.append(dict(kind="switch", on=True, name=g["label"].split(" (")[0], detail="forced on by you - nothing found to change", tune=None,
                                act=("force", g["key"], False), flag=False, partial=False,
                                help="Forced on: the step ran but found nothing on this page to change. Untick it to let the cleaner decide again."))
            else:                                                     # v0.36.97 ('I want to be able to choose to override it'): tick to force it on
                out.append(dict(kind="switch", on=False, name=g["label"].split(" (")[0], detail="not needed on this page - tick to force it on", tune=None,
                                act=("force", g["key"], True), flag=False, partial=False,
                                help="The cleaner judged this page does not need this step. Tick it to run it anyway (the page is cleaned again)."))
        for on, name, detail in report_rows or ():
            if on == "warn" or name in ("Note", "Safety check"):
                out.append(dict(kind="note", on=on, name=name, detail=detail, tune=None, act=None, flag=on == "warn", partial=False, help=""))
        return out

    @staticmethod
    def fix_entry(b, tick=True):
        """The line of one hand fix. v0.37.61: click its name to work on it - it is outlined on the page, and - / + change its strength."""
        pct, picked = b.get("strength"), bool(b.get("picked"))
        lo_hi = b.get("range") or (0, 0)
        return dict(kind="edit", on=bool(b["on"]), name=b.get("label", b.get("kind", "")), detail="", act=("box", b["edit_id"]) if tick else None,
                    tune=(("edit", b["edit_id"]), "%d%%" % pct, pct < lo_hi[1], pct > lo_hi[0]) if picked and pct is not None and b["on"] else None,
                    flag=False, partial=False, remove=b.get("index"), pick=b["edit_id"], picked=picked,
                    help="Your hand fix. Click its name to see where it is%s. %s\u2716 takes it off." % (
                        " and change its strength with - / +" if pct is not None else "", "Untick to leave it out; " if tick else ""))

    def show_fixes(self, boxes):
        """v0.37.61: a page with hand fixes but no list of steps (a converted page): the fixes alone, to click, change or take off."""
        if not getattr(self, "merged_on", False) or not boxes:
            return
        self.enabled = True
        self._m_build([self.fix_entry(b, tick=False) for b in boxes])
        self._m_show("list")

    def _m_build(self, entries):
        box = self.m_scroll.inner
        for w in box.winfo_children():
            w.destroy()
        self.m_items = entries
        used, unused, notes = changes_by_type(entries)                     # v0.37.53: by type of change
        if self.on_summary is not None:
            self.on_summary(changes_summary(used))
        if not entries:
            return
        col = ttk.Frame(box)
        col.grid(row=0, column=0, sticky="new")
        box.columnconfigure(0, weight=1)

        def note(e):
            ttk.Label(col, text=("\u26a0 " if e["on"] == "warn" else "\u2022 ") + e["name"] + "  " + e["detail"], foreground="#ffb340" if e["on"] == "warn" else MUTED,
                      wraplength=max(200, box.winfo_width() - 12), justify="left").pack(anchor="w")   # (v0.37.6: the narrow column)
        for e in notes:
            if e["on"] == "warn":                                         # (a warning is never folded away)
                note(e)
        for t, lines in used:
            head = tk.Frame(col, bg="#1c1c1f")
            head.pack(fill="x", pady=(8, 2))
            tk.Label(head, text=t, bg="#1c1c1f", fg=FG, font=("Segoe UI", 10, "bold"), anchor="w").pack(side="left", padx=(6, 0), pady=2)
            tk.Label(head, text=change_count(lines), bg="#1c1c1f", fg="#6fd39a", font=("Segoe UI", 9), anchor="e").pack(side="right", padx=(0, 8))
            for e in lines:
                self._m_line(col, e)
        self._m_fold(col, "unused", "Not needed on this page (%d)" % len(unused), unused, lambda e: self._m_line(col, e), "  -  open to force one")
        rest = [e for e in notes if e["on"] != "warn"]
        self._m_fold(col, "notes", "The cleaner's notes (%d)" % len(rest), rest, note)

    def _m_fold(self, col, key, title, lines, draw, more=""):
        """v0.37.53: a heading that opens and closes the lines under it (closed at first; it stays as you left it from page to page)."""
        if not lines:
            return
        is_open = key in self.m_open
        lb = tk.Label(col, text=("\u25be  " if is_open else "\u25b8  ") + title + ("" if is_open else more), bg=BG, fg=MUTED, font=("Segoe UI", 9, "bold"), anchor="w", cursor="hand2")
        lb.pack(fill="x", pady=(10, 2))
        lb.bind("<Button-1>", lambda ev: self.m_fold(key))
        if is_open:
            for e in lines:
                draw(e)

    def m_fold(self, key, show=None):
        """Open / close 'unused' or 'notes' (`show`: which; None: the other way round)."""
        show = (key not in self.m_open) if show is None else show
        (self.m_open.add if show else self.m_open.discard)(key)
        self._m_build(self.m_items)

    def _m_line(self, parent, e):
        on, en = bool(e["on"]), self.enabled
        bg = "#1a2233" if e.get("changed") else BG
        fr = tk.Frame(parent, bg=bg, highlightthickness=2 if e["flag"] or e.get("picked") else 0, highlightbackground="#ffc800" if e.get("picked") else CHANGED_DOT)
        fr.pack(fill="x", pady=1, padx=(22 if e["kind"] == "edit" else 0, 0))
        if e["kind"] == "edit":
            e["w_line"] = fr
        clickable = en and e["act"] is not None
        mark = "\u25a3" if e["partial"] else ("\u2611" if on else "\u2610")
        tick = tk.Label(fr, text=mark, bg=bg, fg="#3fa66b" if on else MUTED, font=("Segoe UI", 13), width=2, cursor="hand2" if clickable else "arrow")
        tick.pack(side="left")
        e["w_tick"] = tick                                            # (the window check clicks it)
        kids = [fr, tick]
        if e["kind"] == "edit" and e.get("remove") is not None:
            x = tk.Label(fr, text="\u2716", bg=bg, fg="#ff6b6b", font=("Segoe UI", 9, "bold"), cursor="hand2" if en else "arrow")
            x.pack(side="right", padx=4)
            if en:
                x.bind("<Button-1>", lambda ev, i=e["remove"]: self.on_remove_edit and self.on_remove_edit(i))
        if e["tune"] is not None and on:
            ident, badge, up, down = e["tune"]
            kids += self._tuner(fr, bg, ident, badge, up, down, FG, size=9)
            kids[-2].bind("<Button-3>", lambda ev, i=ident: (self.on_default(i) if self.enabled else None))     # right-click the value: back to its default
        txt = tk.Frame(fr, bg=bg)                                     # the name, and under it what the step did (or why not)
        txt.pack(side="left", fill="x", expand=True, pady=1)
        name = tk.Label(txt, text=e["name"], bg=bg, fg=FG if on else MUTED, font=("Segoe UI", 9, "bold"), anchor="w", justify="left")
        name.pack(fill="x")
        det = tk.Label(txt, text=e["detail"], bg=bg, fg="#6fd39a" if on else "#7c7c85", font=("Segoe UI", 9), anchor="w", justify="left")
        if e["detail"]:
            det.pack(fill="x")
        kids += [txt, name, det]
        txt.bind("<Configure>", lambda ev, a_=name, b_=det: (a_.configure(wraplength=max(80, ev.width - 4)), b_.configure(wraplength=max(80, ev.width - 4))))
        tick.pack_configure(anchor="n")
        for w in kids:
            w.bind("<Enter>", lambda ev, h=e.get("help", ""): self.hint.configure(text=h), add="+")
            w.bind("<Leave>", lambda ev: self.hint.configure(text=""), add="+")
        if clickable:
            a = e["act"]
            if a[0] == "toggle":
                do = lambda ev, i=a[1]: self.on_toggle(i)
            elif a[0] == "box":
                do = lambda ev, i=a[1]: self.on_box("toggle", i)
            elif a[0] == "force":
                do = lambda ev, k=a[1], v=a[2]: self.on_force(k, v) if self.on_force else None
            else:
                do = lambda ev, k=a[1], v=a[2]: self.on_switch(k, v)
            tick.bind("<Button-1>", do)
        if en and e.get("pick") is not None:                          # v0.37.61
            for w in (fr, txt, name, det):
                w.configure(cursor="hand2")
                w.bind("<Button-1>", lambda ev, i=e["pick"]: self.on_box("pick", i))
        if clickable:
            if e.get("sel"):
                for w in (name, det):
                    w.bind("<Button-1>", lambda ev, i=e["sel"]: self.on_select(i))

    def set_pending(self, n):
        """v0.36.62: n changes are made and waiting to be cleaned (0: none). Shows / hides the 'Clean now' button."""
        try:
            if getattr(self, "merged_on", False):
                if n:
                    self.m_apply.configure(text="Reprocess  (%d change%s)" % (n, "" if n == 1 else "s"))   # (v0.37.17: was 'Clean now')
                    if not self.m_apply.winfo_manager():
                        self.m_apply.pack(side="right", padx=(0, 8), before=self.m_status)
                elif self.m_apply.winfo_manager():
                    self.m_apply.pack_forget()
        except Exception:
            pass
        try:
            if n:
                self.btn_apply.configure(text="Reprocess  (%d change%s)" % (n, "" if n == 1 else "s"))
                if not self.btn_apply.winfo_manager():
                    self.btn_apply.pack(fill="x", pady=(4, 0))          # its own full-width line: the text was cut off beside Reset (v0.36.64)
            elif self.btn_apply.winfo_manager():
                self.btn_apply.pack_forget()
        except Exception:
            pass

    def set_wide(self, on, extra=0):
        """v0.36.73: the report beside the steps (True), or behind the 'Report...' button as before. v0.36.75: `extra` px more room for the panel
        (the slider view gives it a quarter of the picture's width): the report gets it when it is beside the steps, else the steps do."""
        if getattr(self, "merged_on", False):
            return                                                   # (v0.36.96: the merged list fills the band)
        on, extra = bool(on), max(0, int(extra))
        if on == self.wide and extra == getattr(self, "extra", 0):
            return
        self.extra = extra
        self.head2.configure(wraplength=self.REPORT_W + extra - 20)
        self.status2.configure(wraplength=self.REPORT_W + extra - 20)
        if on == self.wide:
            self.configure(width=self.WIDTH + (self.REPORT_W if on else 0) + extra)
            return
        self.wide = on
        self._top.pack_forget()
        self._side.pack_forget()
        if on:
            self.configure(width=self.WIDTH + self.REPORT_W + extra)
            self._top.configure(width=self.WIDTH)
            self._top.pack_propagate(False)
            self._top.pack(side="left", fill="y")
            self._side.pack(side="left", fill="both", expand=True)
            self.btn_changes.pack_forget()
            self.win.withdraw()
        else:
            self.configure(width=self.WIDTH + extra)
            self._top.pack_propagate(True)
            self._top.pack(fill="both", expand=True)
            self.btn_changes.pack(side="bottom", fill="x", padx=10, pady=(4, 8), before=self.win_title)

    # -- pop-up window
    def toggle_window(self):
        if self.win.state() == "withdrawn":
            self.open_window()
        else:
            self.win.withdraw()

    def open_window(self):
        self.win.deiconify()
        self.win.lift()

    def window_open(self):
        try:
            return self.win.state() != "withdrawn"
        except Exception:
            return False

    # -- top
    def _set_text(self, pieces):
        for t in (self.txt, self.txt2):
            t.configure(state="normal")
            t.delete("1.0", "end")
            for text, tag in pieces:
                t.insert("end", text, tag)
            t.configure(state="disabled")

    def show_live(self, title, status, stages):
        """Steps of the page being cleaned right now, each marked as it starts and finishes."""
        self._live = True
        if getattr(self, "merged_on", False):
            self._m_show("text")
            self.m_status.configure(text=status)
        self.head.configure(text=title)
        self.status.configure(text=status)
        self.head2.configure(text=title)
        self.status2.configure(text=status)
        if not self.bar.winfo_manager():
            self.bar.pack(side="left", before=self.status)
        self.bar.start(15)
        order, last = [], {}
        for step, detail in stages:
            if step not in last:
                order.append(step)
            last[step] = detail
        pieces = []
        for step in order:
            detail = last[step]
            running = detail == "..."
            pieces += [("… " if running else "✔ ", "run" if running else "on"), (step, "name"),
                       ("  working...\n" if running else "  %s\n" % detail, "run" if running else "on")]
        self._set_text(pieces or [("Starting...\n", "run")])

    def show_report(self, title, rows, message=None, status="", edits=None):
        self._live = False
        self._report_rows = list(rows or [])
        if getattr(self, "merged_on", False):
            self.m_status.configure(text=status)
            self._m_show("text" if message and not rows else "list")
        self.bar.stop()
        self.bar.pack_forget()
        self.head.configure(text=title)
        self.win_title.configure(text=title)
        self.status.configure(text=status)
        self.head2.configure(text="What was done")
        self.status2.configure(text=status)
        pieces = [(message + "\n", "off")] if message else []
        for on, name, detail in rows:
            tag = "warn" if on == "warn" else ("on" if on else "off")
            pieces += [("⚠ " if on == "warn" else ("✔ " if on else "– "), tag), (name, "name"),
                       ("  " + detail + "\n", tag)]
        if edits:
            pieces += [("\nYour hand edits (click ✖ to take one off):\n", "name")]
            for i, label in enumerate(edits):
                pieces += [("  ✖ ", "x%d" % i), (label + "\n", "on")]
        self._set_text(pieces)
        for i in range(len(edits or [])):
            tag = "x%d" % i
            for t in (self.txt, self.txt2):
                try:
                    t.tag_configure(tag, foreground="#ff6b6b", font=("Segoe UI", 10, "bold"))
                    t.tag_bind(tag, "<Button-1>", lambda e, i=i: self.on_remove_edit and self.on_remove_edit(i))
                    t.tag_bind(tag, "<Enter>", lambda e, t=t: t.configure(cursor="hand2"))
                    t.tag_bind(tag, "<Leave>", lambda e, t=t: t.configure(cursor=""))
                except Exception:
                    pass

    # -- the step list
    def _row_flag(self, r):
        return any(k in self.highlight for k in rs.SLOT[r["tool_id"]].switches)

    def set_enabled(self, on):
        """The - / + / Default buttons follow whether the list can be changed right now (not while a page is being cleaned)."""
        if not on:
            for b in (self.btn_minus, self.btn_plus, self.btn_dflt):
                b.configure(state="disabled")
            self.btn_reset.configure(state="disabled")

    def show_steps(self, rows, group, counts, enabled=True, note="", target=None):
        """rows / group / counts come from the session (RestorationSession.view / group_view / counts); `target` = target_info() of the selected row."""
        for w in self.box.winfo_children():
            w.destroy()
        self.enabled = enabled
        self.row_ids = [r["id"] for r in rows]
        sel = next((r for r in rows if r["selected"]), None)
        self.selected = (sel["id"] if sel else None) or (target or {}).get("id")
        if not rows and not group:
            ttk.Label(self.box, foreground=MUTED, text=note or "Nothing to adjust on this page.").pack(anchor="w", pady=4)
        elif not rows:
            ttk.Label(self.box, foreground=MUTED, text=note or "No changes listed yet. Pressing a tool in the toolbar adds its row.", wraplength=self.WIDTH - 60).pack(anchor="w", pady=4)
        for n, r in enumerate(rows, 1):
            self._step_row(r, n)
        if group:
            self._group(group)
        self.btn_reset.configure(state="normal" if enabled else "disabled")
        if getattr(self, "merged_on", False):
            self.m_reset.configure(state="normal" if enabled else "disabled")
            if not getattr(self, "_live", False) and (rows or group):
                self._m_build(self.merged_entries(rows, group, getattr(self, "_report_rows", ())))
                self._m_show("list")
            elif not (rows or group):
                self._m_build([])
                if not getattr(self, "_live", False):
                    self._m_show("text")
        flagged = sum(1 for r in rows if self._row_flag(r)) + sum(1 for g in group or () if g.get("key") in self.highlight and g.get("available"))
        self.btn_changes.configure(text="Report%s..." % ("  -  %d to check" % flagged if flagged else ""))
        self._tune_state(target)

    def _tune_state(self, target):
        on = self.enabled and bool(target)
        if target:
            self.lbl_tune.configure(text="%s: %s" % (target["label"], target["text"]))
        else:
            self.lbl_tune.configure(text="Click a step, then use - / + (or the mouse wheel over its value).")
        self.btn_minus.configure(state="normal" if on and target["can_down"] else "disabled")
        self.btn_plus.configure(state="normal" if on and target["can_up"] else "disabled")
        self.btn_dflt.configure(state="normal" if on and target["kind"] in ("engine", "pad") else "disabled")

    def _tune(self, d):
        if self.enabled and self.selected:
            self.on_tune(d, self.selected)

    def _default(self):
        if self.enabled and self.selected:
            self.on_default(self.selected)

    def _tuner(self, parent, bg, ident, text, can_up, can_down, fg, size=10):
        """[-] value [+] packed from the right: - / + are greyed at the ends (a capped row has a greyed + at its default). The wheel over the value tunes too."""
        plus = tk.Label(parent, text="+", bg=bg, fg=FG if (can_up and self.enabled) else OFF, font=("Segoe UI", size + 3, "bold"), width=2,
                        cursor="hand2" if (can_up and self.enabled) else "arrow")
        val = tk.Label(parent, text=text, bg=bg, fg=fg, font=("Segoe UI", size, "bold"), width=8, anchor="e")
        minus = tk.Label(parent, text="−", bg=bg, fg=FG if (can_down and self.enabled) else OFF, font=("Segoe UI", size + 3, "bold"), width=2,
                         cursor="hand2" if (can_down and self.enabled) else "arrow")
        plus.pack(side="right")
        val.pack(side="right")
        minus.pack(side="right")
        if self.enabled:
            if can_up:
                plus.bind("<Button-1>", lambda e: self.on_tune(1, ident))
            if can_down:
                minus.bind("<Button-1>", lambda e: self.on_tune(-1, ident))
            val.bind("<Button-1>", lambda e: self.on_select(ident))
            for seq, d in (("<MouseWheel>", None), ("<Button-4>", 1), ("<Button-5>", -1)):
                def wheel(e, d=d):
                    dd = d if d is not None else (1 if e.delta > 0 else -1)
                    self.on_tune(dd, ident)
                    return "break"
                val.bind(seq, wheel)
        return [plus, val, minus]

    def _step_row(self, r, num):
        """One row: [number] [tick] name + what it did ... [-] value [+]; boxes of the row are listed under it, each with its own tick."""
        on, flag, sel = r["active"], self._row_flag(r), r["selected"]
        bg = ROW_ON if on else ROW_OFF
        fr = tk.Frame(self.box, bg=bg, highlightthickness=3 if flag else (2 if sel else 1),
                      highlightbackground=CHANGED_DOT if flag else (ACCENT if sel else (LINE if on else OFF)),
                      cursor="hand2" if self.enabled else "arrow")
        fr.pack(fill="x", pady=(2, 0 if r["boxes"] else 2))
        kids, sel_w = [fr], [fr]
        n_l = tk.Label(fr, text=str(num) if num <= 9 else "", bg=bg, fg=MUTED, font=FONT, width=2)
        n_l.pack(side="left", padx=(4, 0), pady=4)
        mark = "▣" if r["partial"] else ("☑" if on else "☐")
        tick = tk.Label(fr, text=mark, bg=bg, fg=FG if on else MUTED, font=("Segoe UI", 15), width=2)
        tick.pack(side="left", padx=(0, 4), pady=2)
        kids += [n_l]
        sel_w.append(n_l)
        if flag:                                                    # packed BEFORE the text column: Tk gives space in packing order, so these stay whole
            rv = tk.Label(fr, text="REVIEW", bg=bg, fg=CHANGED_DOT, font=("Segoe UI", 9, "bold"))
            rv.pack(side="right", padx=6)
            kids.append(rv)
        if r["pct"] is not None or (r["tool_id"] == "shape_1" and r["tunable"]):
            kids += self._tuner(fr, bg, r["id"], r["badge"], r["can_up"], r["can_down"], FG if on else MUTED)
        else:
            val = tk.Label(fr, text=r["badge"], bg=bg, fg=FG if on else MUTED, font=("Segoe UI", 10, "bold"), width=8, anchor="e")
            val.pack(side="right", padx=(0, 8))
            kids.append(val)
            sel_w.append(val)
        txt = tk.Frame(fr, bg=bg)
        txt.pack(side="left", fill="x", expand=True, pady=3)
        wrap_ = self.WIDTH - 210 - (60 if flag else 0)
        t1 = tk.Label(txt, text=r["label"], bg=bg, fg=FG if on else MUTED, font=FONT_B, anchor="w", justify="left", wraplength=wrap_)
        t1.pack(fill="x")
        kids += [txt, t1]
        sel_w += [txt, t1]
        if r["detail"]:
            t2 = tk.Label(txt, text=r["detail"], bg=bg, fg=MUTED, font=("Segoe UI", 9), anchor="w", justify="left", wraplength=wrap_)
            t2.pack(fill="x")
            kids.append(t2)
            sel_w.append(t2)
        for w in kids + [tick]:
            w.bind("<Enter>", lambda e, h=r["help"]: self.hint.configure(text=h), add="+")
            w.bind("<Leave>", lambda e: self.hint.configure(text=""), add="+")
        if self.enabled:
            tick.bind("<Button-1>", lambda e, i=r["id"]: self.on_toggle(i))
            for w in sel_w:
                w.bind("<Button-1>", lambda e, i=r["id"]: self.on_select(i), add="+")
                w.bind("<Shift-Button-1>", lambda e, i=r["id"]: (self.on_tune(1, i), "break")[1])         # Shift+click = one step more, Ctrl+click = one step less
                w.bind("<Control-Button-1>", lambda e, i=r["id"]: (self.on_tune(-1, i), "break")[1])
        for b in r["boxes"]:
            self._box_row(r, b, bg)

    def _box_row(self, r, b, row_bg):
        bg = "#101a14" if b["on"] else "#141414"
        fr = tk.Frame(self.box, bg=bg, highlightthickness=2 if b["selected"] else 1,
                      highlightbackground=ACCENT if b["selected"] else LINE, cursor="hand2" if self.enabled else "arrow")
        fr.pack(fill="x", padx=(26, 0), pady=(0, 1))
        tick = tk.Label(fr, text="☑" if b["on"] else "☐", bg=bg, fg=FG if b["on"] else MUTED, font=("Segoe UI", 12), width=2)
        tick.pack(side="left", padx=(4, 2))
        x = tk.Label(fr, text="✖", bg=bg, fg="#ff6b6b", font=("Segoe UI", 10, "bold"), cursor="hand2" if self.enabled else "arrow")
        x.pack(side="right", padx=6)
        badge = ""
        if b.get("pct") is not None:
            badge = "%d%%" % b["pct"] if b["on"] else "off"
        elif b.get("pad") is not None and b.get("kind") == "trim":
            badge = "%+dpx" % int(b["pad"] or 0)
        val = tk.Label(fr, text=badge, bg=bg, fg=FG if b["on"] else MUTED, font=("Segoe UI", 9, "bold"), width=6, anchor="e")
        val.pack(side="right")
        lab = tk.Label(fr, text=b.get("label", b.get("kind", "")), bg=bg, fg=FG if b["on"] else MUTED, font=("Segoe UI", 9), anchor="w", justify="left",
                       wraplength=self.WIDTH - 220)
        lab.pack(side="left", fill="x", expand=True, pady=2)
        if self.enabled:
            tick.bind("<Button-1>", lambda e, i=b["edit_id"]: self.on_box("toggle", i))
            for w in (fr, lab, val):
                w.bind("<Button-1>", lambda e, i=b["edit_id"]: self.on_box("select", i))
            x.bind("<Button-1>", lambda e, i=b.get("index"): self.on_remove_edit and i is not None and self.on_remove_edit(i))

    def _group(self, group):
        """The collapsed 'Other automatic steps' group: all 20 automatic steps and the 4 optional extras, each still switchable."""
        n_on = sum(1 for g in group if g["on"] and g["available"])
        n_all = sum(1 for g in group if g["available"])
        head = ttk.Label(self.box, foreground=FG, cursor="hand2", wraplength=self.WIDTH - 60, font=FONT_B)
        head.pack(anchor="w", pady=(10, 2))

        def title():
            head.configure(text="%s Other automatic steps (%d of %d on)" % ("▼" if self.group_open else "▶", n_on, n_all))
        title()
        body = ttk.Frame(self.box)
        shown_opt = False
        for g in group:
            if g.get("optional") and not shown_opt:
                shown_opt = True
                ttk.Label(body, foreground=MUTED, text="Optional - not recommended automatically").pack(anchor="w", pady=(6, 2))
            self._group_row(body, g)

        def flip(_e=None):
            self.group_open = not self.group_open
            title()
            if self.group_open:
                body.pack(fill="x", padx=(8, 0))
            else:
                body.pack_forget()
        head.bind("<Button-1>", flip)
        if self.group_open:
            body.pack(fill="x", padx=(8, 0))

    def _group_row(self, body, g):
        on, avail = g["on"], g["available"]
        bg = ROW_ON if (on and avail) else ROW_OFF
        flag = g["key"] in self.highlight and avail
        fr = tk.Frame(body, bg=bg, highlightthickness=3 if flag else 1, highlightbackground=CHANGED_DOT if flag else (LINE if (on and avail) else OFF),
                      cursor="hand2" if (self.enabled and avail) else "arrow")
        fr.pack(fill="x", pady=1)
        mark = "☑" if on else "☐"
        tick = tk.Label(fr, text=mark if avail else "–", bg=bg, fg=FG if (on and avail) else MUTED, font=("Segoe UI", 13), width=2)
        tick.pack(side="left", padx=(4, 2), pady=2)
        kids = [fr, tick]
        t = g.get("tune")
        if t and avail:
            kids += self._tuner(fr, bg, t["id"], "%d%%" % t["pct"], t["can_up"], t["can_down"], FG if on else MUTED, size=9)
        txt = tk.Frame(fr, bg=bg)
        txt.pack(side="left", fill="x", expand=True, pady=2)
        wrap_ = self.WIDTH - (200 if t else 110)
        name = g["label"] if avail else g["label"].split(" (")[0]
        t1 = tk.Label(txt, text=name, bg=bg, fg=FG if (on and avail) else MUTED, font=("Segoe UI", 9, "bold"), anchor="w", justify="left", wraplength=wrap_)
        t1.pack(fill="x")
        kids += [txt, t1]
        click_w = [tick, txt, t1]
        extra = g["detail"] if avail else "not needed on this page"
        if g.get("owner") and avail:
            extra = (extra + "  " if extra else "") + "(also a row above)"
        if extra:
            t2 = tk.Label(txt, text=extra, bg=bg, fg=MUTED, font=("Segoe UI", 9), anchor="w", justify="left", wraplength=wrap_)
            t2.pack(fill="x")
            kids.append(t2)
            click_w.append(t2)
        help_ = STEP_HELP.get(g["key"], "")
        for w in kids:
            w.bind("<Enter>", lambda e, h=help_: self.hint.configure(text=h), add="+")
            w.bind("<Leave>", lambda e: self.hint.configure(text=""), add="+")
        if self.enabled and avail:
            for w in click_w:
                w.bind("<Button-1>", lambda e, k=g["key"], v=not on: self.on_switch(k, v))
            if t:                                                   # the name of a step with a value also selects it for the - / + buttons
                for w in (txt, t1):
                    w.bind("<Button-1>", lambda e, i=t["id"]: self.on_select(i), add="+")

    def toggle_row_number(self, n):
        """Number key n (1-9) switches the nth row of the list."""
        if self.enabled and 1 <= n <= len(self.row_ids):
            self.on_toggle(self.row_ids[n - 1])

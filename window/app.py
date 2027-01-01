"""The main window (App): how it is built. What it does is in the app_ files; each holds one part of the same class."""
from __future__ import annotations

import concurrent.futures
import os
import re
import threading
import traceback
import tkinter as tk
from dataclasses import replace
from pathlib import Path
from tkinter import ttk

import comic_cleaner as cc
from window.basics import (
    HILITE, INK_ON_YELLOW, LINE, TITLE_FONT, YELLOW, card_shadow,
    ACCENT, APP_NAME, APP_TITLE, AWAKE_EVERY, BG, BLACK_OFF_TEXT, BOLD_OFF_TEXT, BRUSH_W, CLEAN_ALL_TEXT, CLEAN_ISSUE_TEXT, COLOUR_OFF_TEXT,
    CONV_ALL_TEXT, CONV_EVERY_TEXT, CONV_TEXT, DISABLED_FG, DND_FILES, DOTS_OFF_TEXT, ERASER_OFF_TEXT, FG, FINAL_AUTO_TEXT, FINAL_TEXT,
    FIX_OFF_TEXT, FMT_LABELS, FMT_VALUES, FOLDER_WELCOME, FONT, GROUP_TIPS, HINT_WRAP_TALL, KEEPCOL_OFF_TEXT, KEEP_OFF_TEXT, LOOK_HINT,
    MATCH_RANGE, MORE_MENU_TEXT, MUTED, PANEL, PENCIL_OFF_TEXT, PEN_OFF_TEXT, PROTECT_HINT, PULL_QUEUE_TEXT, PUSH_DONE_TEXT, RECOVER_DEFAULT,
    RECOVER_OFF_TEXT, REDRAW_OFF_TEXT, REPAIR_OFF_TEXT, SAVE_NEXT_TEXT, SLOT_W, SPECKS_OFF_TEXT, START_TEXT, STRENGTH_MAX, STRENGTH_MIN,
    TAPE_OFF_TEXT, TEXT_OFF_TEXT, TINT_OFF_TEXT, TOOL_GROUPS, TUNE_TIP, VIEW_BG, WHY_HINT, ZOOM_HINT, _TkBase, apply_dark_theme, group_button,
    hover_text, icon_button, latest_release, load_edits, log_error, tool_button, update_token
)
from window.edits import RECENT_COLOURS, SKIN_COLOURS, STATE_COLOURS
from window.strips import (
    BELT_BG, Belt, CARD_EDGE, CARD_TALL, CARD_TITLE_FONT, COMP_W, PageButtons, PagedStrip, REVIEW_SLOTS, SHEET_BUTTON_TEXT, SHEET_BUTTON_TIP,
    STRIP_W, ThumbMaker, ThumbStrip
)
from window.work import Cleaner, Job, OpenBooks, Saver, clear_old_work
from window.picture import ImagePane
from window.panels import AssistantPanel
from window.app_pages import PagesPart
from window.app_finish import FinishPart
from window.app_open import OpenPart
from window.app_steps import StepsPart
from window.app_tools import ToolsPart
from window.app_paint import PaintPart
from window.app_undo import UndoPart
from window.app_view import ViewPart
from window.app_batch import BatchPart

# ==== the code ====


# --------------------------------------------------------------------------- #
# Main application
# --------------------------------------------------------------------------- #
class App(PagesPart, FinishPart, OpenPart, StepsPart, ToolsPart, PaintPart, UndoPart, ViewPart, BatchPart, _TkBase):
    def __init__(self):
        super().__init__()
        self.title(APP_TITLE)
        self.geometry("1560x900")
        self.minsize(900, 600)
        try:                                   # the window size / place from last time (only if it is still on screen)
            m = re.fullmatch(r"(\d+)x(\d+)([+-]\d+)([+-]\d+)", str(cc.load_config().get("geometry", "")))
            if m:
                w, h, x, y = int(m[1]), int(m[2]), int(m[3]), int(m[4])
                sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
                w, h = min(max(w, 900), sw), min(max(h, 600), sh)
                self.geometry("%dx%d" % (w, h) + ("+%d+%d" % (x, y) if -20 <= x <= sw - 200 and 0 <= y <= sh - 150 else ""))
        except Exception:
            pass
        try:                                   # always start maximised (the remembered size is used when you restore it)
            self.state("zoomed")
        except Exception:
            try:
                self.attributes("-zoomed", True)
            except Exception:
                pass
        self.cleaner = Cleaner()
        self.cleaner.start()
        self.saver = Saver()
        self._done0 = self._err0 = 0
        self.saver.start()
        self.sampler = cc.AutoSampler(log=log_error)       # v0.36.42: automatic test samples of flagged pages (background; off unless switched on in Settings)
        self.sampler.start()
        self._sample0 = 0
        self.cleaner.on_flagged = self._auto_sample_job
        self.cleaner.saved_files = self._saved_files
        self.cleaner.keep_path = lambda job: self._work / ("%s_%x.kept" % (job.work, id(job))) if self._work is not None else None   # v0.37.52
        #                        (id: a page of the folder open before, still being cleaned, must not write over a page of this one)
        self.opts = self.cleaner.opts
        try:                                   # the colour enrichment level chosen last time
            _cfg = cc.load_config()
            v_ = float(_cfg.get("vibrance", self.opts.vibrance)) if "vibrance" in _cfg else self.opts.vibrance   # no saved choice: the built-in default
            if 0.0 <= v_ <= 2.0 and abs(v_ - self.opts.vibrance) > 1e-9:        # (v0.37.27: Rich is 1.8)
                self.opts = replace(self.opts, vibrance=v_)
                self.cleaner.set_options(self.opts)         # (the strength is Normal at start-up, so this is the default)
        except Exception:
            pass
        self.in_dir: Path | None = None
        self.out_dir: Path | None = None
        self.jobs: list[Job] = []
        self.idx = -1
        self.auto_accept = False           # Process images is running
        self._paused = False               # v0.36.94: Finish remaining images was paused (Resume carries on, Stop ends it)
        self._run_issue = None             # v0.37.52: Clean issue: the run stays in this issue (None: every issue)
        self._run = None                   # v0.36.94: the run's clock: {"t0", "times" (when each page was done), "done", "total"} for 'about N min left'
        self.walk = False                  # v0.36.84: Start cleaning is on (each page is cleaned when shown, Enter saves it)
        self._want_save, self._direct, self._direct_after = [], [], None    # v0.36.84: pages to save at once [(page, picture or None)], and the ones being written [(page, key, file)]
        self._conv_batch, self._conv_paused = [], False    # v0.37.13: the pages of Convert issue / Convert all being saved (made at the first one before 0.37.54)
        self._batch_save = False           # v0.36.84: a Clean all remaining run: each page goes to the output folder as soon as it is cleaned
        self._work, self._work_fh = None, None     # v0.36.71: where processed pages wait for Finalize (a temporary folder, made when first needed)
        self._final = []                   # what Finalize is writing: [(page, key, file)]
        self._final_tok = 0                # a Finalize (or the end of a Process run) that belongs to pages no longer loaded stops
        self._finalizing = False
        self._final_box = None             # v0.36.77: the box that counts the pages while Finalize saves them
        self._shown = None                 # the page on screen (its hand changes are kept when another one is opened)
        self.view_mode = cc.load_config().get("view", "slider")      # v0.36.73: one picture with a slider, or the two side by side (remembered)
        if self.view_mode not in ("slider", "side"):
            self.view_mode = "slider"
        self._split_pos = 0.5              # where the slider is (it starts in the middle and stays put from page to page)
        self.sel, self._anchor = set(), None     # v0.36.72: pages picked in the strip (Ctrl / Shift + click); empty = only the page on screen
        threading.Thread(target=clear_old_work, daemon=True, name="old-work").start()   # (v0.37.54: beside the window: several GB took a while to go)
        self.fix_mode = False              # 'Fix stain on art' tool on?
        self.keep_mode = False             # 'Keep as is' tool on?
        self.text_mode = False             # 'Clean text box' tool on?
        self.colour_mode = self.specks_mode = self.repair_mode = self.redraw_mode = self.recover_mode = self.keepcol_mode = False   # Strengthen colour / Remove specks / Repair
        self.tape_mode = self.dots_mode = self.pen_mode = False                                                                                 # Remove tape smudge / Fill white dots
        self.black_mode = False                                                                                                 # Set true black (click)
        self.protect_mode, self._before_protect = False, None        # v0.37.62
        self.tint_mode, self.tint_rgb = False, None        # v0.37.60 Remove tint: the colour to take out (r, g, b 0..255); v0.37.67: None = the tint that covers most of the mark
        self.tint_found = None                             # ... and that tint, as found in the last mark (shown in the colour box)
        self.pencil_mode = self.eraser_mode = False                                                                             # v0.36.74 Pencil / Eraser
        self.tone_mode = False                                                                                                  # v0.36.83 Contrast / light
        self.bold_mode = False                                                                                                  # v0.37.25 Bold text
        self._pct = {}                     # v0.36.83: the toolbar's Strength per tool (%, STRENGTH_UI; 100 = as before)
        self._group_last, self._group_on, self._sub_group = {}, "", None     # the tool last used in each group; the group that is on
        self._tone = {"contrast": 0, "light": 0}
        self.pencil_rgb = None             # the pencil's colour (r, g, b 0..255), picked from the page
        self.pencil_src = None             # where it was picked (x, y page fractions): Texture takes the printing dots there
        self.review_only = False           # show only the pages flagged for a check
        self._batch_failed = []            # pages Process could not clean (listed when it is done)
        self.view = {"fit": True, "zoom": 1.0, "cx": 0.5, "cy": 0.5}
        cfg = cc.load_config()
        self.output_root = cfg.get("output_root") or ""
        self.auto_sample = bool(cfg.get("auto_sample"))     # v0.36.42: save a test sample of every page flagged for review (Settings; off by default)
        self.record_pages = bool(cfg.get("record"))             # v0.36.56: write a <page>.cleaning.json beside each saved page (Settings; off by default)
        self.canvas_era = cc.canvas_choice(cfg.get("canvas_era"))     # v0.36.44: standardized 300 DPI comic-age canvas at save time (Settings; off by default)
        self._where = []
        self._edits_db = load_edits()
        lp_ = cfg.get("last_pages")
        self._last_pages = dict(lp_) if isinstance(lp_, dict) else {}
        self._folder_key = ""
        self._finished = False             # the run is over: no page is the current one in the strip
        self._info_full, self._info_wrap = "", 600
        self._summary_shown = False        # the end-of-run summary has been shown (afterwards, saving a red page goes to the next one)
        self._sheet_due = False
        self.fmt = tk.StringVar(value=cfg.get("format") if cfg.get("format") in
                                ("webp", "webp-lossless", "png", "jpg", "same") else "webp")
        self.fmt.trace_add("write", lambda *a: cc.save_config({"format": self.fmt.get()}))
        self.fmt_label = tk.StringVar(value=FMT_LABELS.get(self.fmt.get(), FMT_LABELS["webp"]))     # what the list shows (see FMT_LABELS)
        self.fmt.trace_add("write", lambda *a: self.fmt_label.set(FMT_LABELS.get(self.fmt.get(), FMT_LABELS["webp"])))
        self._fmt_now = self.fmt.get()                       # v0.37.51: read hundreds of thousands of times with 1400 pages open: not asked of the window each time
        self.fmt.trace_add("write", lambda *a: setattr(self, "_fmt_now", self.fmt.get()))
        _mw = {"lasso": "fill"}.get(cfg.get("mark_with"), cfg.get("mark_with"))      # (v0.37.27: Free-form became Fill area)
        self.var_mark = tk.StringVar(value=_mw if _mw in ("brush", "box", "fill") else "box")   # (v0.36.83: + Free-form)    # v0.36.79: box tools: drag a box / paint
        self.var_mark.trace_add("write", lambda *a: (cc.save_config({"mark_with": self.var_mark.get()}), self._sync_tools()))
        self._paint = None                 # v0.36.79: while a painted stroke is being applied: its points, width and guard
        self.preset_name = "normal"        # strength used for every page unless a page's own slide says otherwise
        self._tok = 0                      # identifies the current wait-for-page loop
        self._sw_tok = 0                   # v0.36.43: counts showings of a page (a wait for a page's own save belongs to one of them)
        self._rerun_id = None              # pending (debounced) re-clean after a tick box change
        self._resave_after = None          # the one watcher that saves pages again (_start_resave / _resave_poll)
        self._shown_stages = -1            # stage count last drawn in the assistant (live view)
        self._busy_t = 0.0                 # when the 'what is it waiting for' text was last updated
        apply_dark_theme(self)
        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._quit)
        hk = self._hotkey
        self.bind("<Return>", hk(self.accept))
        self.bind("<space>", hk(self.accept, press=True))
        self.bind("<Right>", hk(self.pull_queue, slide=True))          # v0.37.36: the page belt (were Next / Back through the book's order)
        self.bind("<Left>", hk(self.pull_completed, slide=True))
        self.bind("<Home>", hk(self.go_first, slide=True))
        self.bind("<End>", hk(self.go_last, slide=True))
        self.bind("<Escape>", hk(self._escape))
        for key, fn in (("x", self.toggle_fix_mode), ("t", self.toggle_text_mode),
                        ("c", self.toggle_colour_mode), ("e", self.toggle_recover_mode), ("n", self.toggle_keepcol_mode),
                        ("d", self.toggle_specks_mode), ("b", self.toggle_repair_mode), ("w", self.toggle_redraw_mode),
                        ("g", self.toggle_tape_mode), ("k", self.toggle_pen_mode), ("f", self.find_damage), ("h", self.toggle_move), ("p", self.toggle_black_mode),   # (v0.37.29: H is Move; Spots is D)
                        ("m", self.open_trim_rotate), ("s", self.toggle_view), ("a", self.open_contact_sheet),
                        ("i", self.toggle_pencil_mode), ("o", self.toggle_eraser_mode), ("r", self.toggle_tint_mode), ("u", self.toggle_pencil_texture), ("q", self.toggle_tone_mode), ("j", self.toggle_bold_mode),
                        ("bracketleft", lambda: self.brush_size(-1)), ("bracketright", lambda: self.brush_size(1))):   # (v0.37.22: no F - the tools are always open)
            self.bind(key, hk(fn))
        self.bind("<Tab>", self._tab_mark)                     # v0.36.79: Box / Brush for the box tool that is on
        self.bind("<F11>", lambda e: self.toggle_fullscreen())
        self.bind("<Control-a>", hk(self.select_all))
        self.bind("<Control-A>", hk(self.select_all))
        pop = self.assistant.win                # keys keep working while the changes window has the focus
        for key, fn in (("z", self.undo_fix), ("v", self.peek_before), ("l", self.assistant.toggle_window)):
            for win in (self, pop):             # the same three keys in both windows
                win.bind(key, hk(fn))           # (v0.37.22: not while typing in a text box)
        for key, fn in (("<Return>", self.accept), ("<Right>", self.pull_queue), ("<Left>", self.pull_completed)):
            pop.bind(key, lambda e, fn=fn: fn())
        for _n in range(1, 10):                 # number keys switch the rows of the changes list (main window and Changes window)
            row_key = hk(lambda n=_n: self.assistant.toggle_row_number(n))   # (v0.37.22: not while typing - the hex colour box takes digits)
            pop.bind(str(_n), row_key)
            self.bind(str(_n), row_key)
        self.bind("y", hk(self.toggle_why))                       # v0.37.31: Why? - what changed the spot you click
        self.bind("M", hk(self.apply_to_similar))                 # v0.37.31: Shift+M - this page's trim / rotate onto the similar pages of the book
        self.bind("0", hk(self.fit))                              # keyboard only: back to the whole page (there is no Fit button) (v0.37.22: not while typing)
        # (v0.37.61: it was F, which took the key away from Find damage (F) - the button's own key never worked)
        for win in (self, pop):                                   # v0.37.61: Redo (Y alone is Why?)
            for k_ in ("<Control-y>", "<Control-Y>"):
                win.bind(k_, hk(self.redo_fix))
        for key, direction in (("plus", 1), ("equal", 1), ("KP_Add", 1), ("minus", -1), ("KP_Subtract", -1)):
            self.bind(key, lambda e, d=direction: self.pane_c.step_zoom(d))
        try:                                    # reopen the changes window where it was last time
            cfg_ = cc.load_config()
            g = str(cfg_.get("changes_geometry", ""))
            m = re.fullmatch(r"(\d+)x(\d+)([+-]\d+)([+-]\d+)", g)
            if m and -20 <= int(m[3]) <= self.winfo_screenwidth() - 200 and 0 <= int(m[4]) <= self.winfo_screenheight() - 150:
                pop.geometry(g)
            if cfg_.get("changes_open"):
                self.after(300, self.assistant.open_window)
        except Exception:
            pass
        self._set_controls(False)
        self._start_update_check()
        self.after(AWAKE_EVERY, self._awake_tick)

    # -- update notice (a new version on GitHub)
    def _start_update_check(self):
        """Asks GitHub in the background whether a newer version is out; the answer is shown in the top bar. Never blocks or fails the window."""
        if os.environ.get("COMICCLEANER_NO_UPDATE_CHECK"):
            return
        box = []
        threading.Thread(target=lambda: box.append(latest_release(cc.__version__, update_token())), daemon=True).start()
        self.after(2000, lambda: self._update_poll(box, 0))

    def _update_poll(self, box, tries):
        if not box:
            if tries < 15:                       # 30 seconds at most, then give up quietly
                self.after(2000, lambda: self._update_poll(box, tries + 1))
            return
        if box[0]:
            self._show_update(*box[0])

    def _show_update(self, version, url):
        self._update = (version, url)
        self.lbl_update.configure(text="New version %s available - click to download" % version)
        self.lbl_update.pack(side="left", padx=(0, 14), before=self.lbl_folder)
        self.lbl_update.bind("<Button-1>", lambda e: self._open_update())
        hover_text(self.lbl_update, lambda s: self.status.configure(text=s),
                   "Opens the download page for version %s. Run ComicPageCleaner-Setup.exe from there to update (your settings are kept)." % version, tip=True)

    def _open_update(self):
        import webbrowser
        if self._update:
            webbrowser.open(self._update[1])

    def report_callback_exception(self, exc, val, tb):
        """Any error inside a button / key handler: written to error.log and shown in the status line instead of vanishing."""
        log_error("".join(traceback.format_exception(exc, val, tb)))
        try:
            self.status.configure(text="Something went wrong (%s: %s). Details are in error.log next to the settings."
                                  % (getattr(exc, "__name__", "Error"), val))
        except Exception:
            pass

    # -- UI
    def _build_ui(self):
        top = tk.Frame(self, bg=YELLOW, padx=14, pady=6)
        top.pack(fill="x")
        dots = tk.Canvas(top, bg=YELLOW, highlightthickness=0)                 # the printed dots of the toolkit's yellow band
        dots.place(x=-14, y=-6, relwidth=1, width=28, relheight=1, height=12)
        for y_ in range(4, 60, 9):
            for x_ in range(4, 2600, 9):
                dots.create_rectangle(x_, y_, x_ + 1, y_ + 1, fill="#dbb600", outline="")
        tk.Frame(self, bg="#111111", height=4).pack(fill="x")
        tk.Label(top, text="%s " % APP_NAME, font=TITLE_FONT + "Big", bg=YELLOW, fg="#111111", bd=0, pady=0).pack(side="left")
        tk.Label(top, text="v%s" % cc.__version__, font=("Segoe UI", 9, "bold"), bg="#111111", fg=YELLOW, padx=6, pady=2).pack(side="left", padx=(4, 14))
        self.lbl_update = ttk.Label(top, text="", background=YELLOW, foreground="#b3001f", cursor="hand2", font=("Segoe UI", 10, "bold"))   # shown only when a newer version is out
        self._update = None
        self.lbl_folder = ttk.Label(top, text=FOLDER_WELCOME, background=YELLOW, foreground="#111111")
        self._folder_full = FOLDER_WELCOME
        self.btn_issues = ttk.Menubutton(top, text="Issues", style="Head.TMenubutton")              # v0.37.7: the issues open, each with its pages (shown with 2 or more)
        self._issue_list_menu = tk.Menu(self.btn_issues, tearoff=0, postcommand=lambda: self._issues_menu())
        self.btn_issues.configure(menu=self._issue_list_menu)
        self._icons = []
        b_folder = icon_button(top, "folder", "Open folder(s)...", self.choose_folder, self._icons, show_text="Open folder", ink="#111111", style="Head.TButton")
        b_add = icon_button(top, "add_image", "Add images...", self.choose_files, self._icons, show_text="Add images", ink="#111111", style="Head.TButton")
        b_set = icon_button(top, "gear", "Settings...", self.open_settings, self._icons, show_text="Settings", ink="#111111", style="Head.TButton")
        # Right-hand end, left to right: Start over, Add images, Open folder, "Save as" box, Settings (packed from the right)
        b_set.pack(side="right")
        cb_fmt = ttk.Combobox(top, textvariable=self.fmt_label, values=list(FMT_LABELS.values()), state="readonly", width=19, font=FONT)   # (v0.37.2: the window's one text size)
        cb_fmt.bind("<<ComboboxSelected>>", lambda e: self.fmt.set(FMT_VALUES.get(self.fmt_label.get(), "webp")))
        cb_fmt.pack(side="right", padx=(0, 14))
        ttk.Label(top, text="Save as:", background=YELLOW, foreground="#111111").pack(side="right", padx=(0, 4))
        b_folder.pack(side="right", padx=(6, 18))
        b_add.pack(side="right", padx=(18, 0))
        self.btn_startover = ttk.Button(top, text="Start over", command=self.start_over, padding=(8, 4))   # (v0.37.36: not shown - More \u25be has it,
        #  in red: one slip from Add images it lost every page's work)
        self.lbl_folder.pack(side="left", fill="x", expand=True)         # packed last: it takes what is left and never pushes the buttons away
        self.lbl_folder.bind("<Configure>", lambda e: self._fit_folder())
        self.lbl_folder.bind("<Enter>", lambda e: self.status.configure(text=self._folder_full), add="+")
        self.lbl_folder.bind("<Leave>", lambda e: self.status.configure(text=""), add="+")
        for b, t in ((b_folder, "Open folder(s)...: choose a folder of comic pages, or several folders (each is cleaned as its own comic)"),
                     (b_add, "Add images...: pick individual page images"),
                     (b_set, "Settings...: cleaning options, and where cleaned pages are saved"),
                     (self.btn_startover, "Start over: clear the loaded pages and everything done to them, back to the opening screen")):
            hover_text(b, lambda s, t=t: self.status.configure(text=s), t, tip=True)

        # v0.36.95 (the owner's construction line): CLEANED | Back | the picture | Next | TO DO | COMPLETED across the middle; under it the summary line,
        # the details of the page, then the fix tools. The old bottom row and page strip are gone (their widgets live on, unshown, in self._spare).
        self._spare = ttk.Frame(self)                                        # (not shown)
        line = ttk.Frame(self, padding=(8, 4, 8, 4))
        line.pack(fill="both", expand=True)
        self._line = line
        # v0.37.0 ('I want the to be cleaned / converted images on the left and the converted / cleaned images on the right'): the pages flow left to
        # right - TO DO | Next | the page | Back | CLEANED | COMPLETED; the page's name and buttons span the window ('can extend past the picture');
        # the tool buttons sit under TO DO and Select with ... Undo under CLEANED ('put the tools in the space on the left and Select with thru Undo on
        # the right').
        # rows: 0 the page's name | 1 the tools (above the belts, centred) | 2 the belts, Next / Back, COMPLETED | 3 the page's buttons; the picture spans 1-2
        # v0.37.6 (the owner's layout: 'What was done ... down the full right side. Then to the right of that the Completed box. Then the This page
        # would go under the large picture ... Cleaned/Flagged would go below To do'; 'This page can be shorter to allow more image'):
        # rows: 0 the page's name | 1 FIX TOOLS | 2 TO DO | 3 CLEANED; columns: 0 the left side | 1 Next | 2 the picture, its buttons and THIS PAGE |
        # 3 Back | 4 the step list (all rows) | 5 COMPLETED (all rows)
        line.rowconfigure(0, weight=0)
        line.rowconfigure(1, weight=0)
        line.rowconfigure(2, weight=1)                                     # (v0.37.25: the room between the tools and NEEDS REVIEW)
        line.rowconfigure(3, weight=0)
        # v0.37.23 (the owner's approved mock-up): columns 0 QUEUE (the pages still to do, top to bottom, up / down) | 1 FIX TOOLS over NEEDS REVIEW |
        # 2 Next | 3 the page's name and view buttons, the picture, its buttons, the TO DO buttons, THIS PAGE | 4 Back | 5 the step list | 6 COMPLETED
        for c_, w_ in ((0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (5, 1), (6, 0)):
            line.columnconfigure(c_, weight=w_)                              # (v0.37.6: the left side as wide as it needs; the step list takes the rest)
        ccol = ttk.Frame(line)                                               # v0.37.6: the picture, the page's buttons and THIS PAGE, one column
        ccol.grid(row=1, column=3, rowspan=3, sticky="ns", padx=4)
        self._ccol = ccol
        # v0.37.28 ('For the short windows issue ... That one works'): the tools have the left column's whole height (NEEDS REVIEW went under QUEUE);
        # if a short window still cannot hold them, they scroll (a scroll bar shows only then)
        lwrap = ttk.Frame(line)
        lwrap.grid(row=1, column=1, rowspan=3, sticky="nsew", pady=(4, 10))
        self._lcanvas = tk.Canvas(lwrap, bg=BG, highlightthickness=0, width=1, height=1)
        self._lcanvas.pack(side="left", fill="both", expand=True)
        self._lsb = ttk.Scrollbar(lwrap, orient="vertical", command=self._lcanvas.yview)
        self._lcanvas.configure(yscrollcommand=self._lsb.set)
        self._ltools, self._rtools = ttk.Frame(self._lcanvas), ttk.Frame(ccol)
        self._lwin = self._lcanvas.create_window(0, 0, window=self._ltools, anchor="nw")
        self._ltools.bind("<Configure>", lambda e: self._ltools_fit(), add="+")
        self._lcanvas.bind("<Configure>", lambda e: self._ltools_fit(), add="+")
        for ev_ in ("<MouseWheel>", "<Button-4>", "<Button-5>"):             # (the wheel scrolls the tools when the pointer is over them and they scroll)
            self.bind_all(ev_, self._ltools_wheel, add="+")
        self._rtools.pack(side="bottom", fill="x", pady=(6, 0))           # (v0.37.6: THIS PAGE under the picture and its buttons)
        # v0.37.23 #5 ('Remove the TO DO box ... add a left queue strip with up/down paging'): the TO DO belt is now the QUEUE column; its buttons
        # moved under the picture (self._todo_row)
        lcol = tk.Frame(line, bg=BG)                                         # v0.37.28: QUEUE over NEEDS REVIEW, the left edge of the window
        lcol.grid(row=0, column=0, rowspan=4, sticky="nsew", padx=(0, 6))
        self._lcol_box = lcol
        self.belt_todo = PagedStrip(lcol, "QUEUE", self._activate_page, width=STRIP_W, empty="Nothing left to do")
        lcol.rowconfigure(0, weight=1, uniform="lcol")                        # (the two halves of the column)
        lcol.rowconfigure(1, weight=1, uniform="lcol")
        lcol.columnconfigure(0, weight=1)
        self.belt_todo.grid(row=0, column=0, sticky="nsew", padx=(0, 5))
        self.belt_done = Belt(lcol, "NEEDS REVIEW", self._activate_page, "left", on_select=self._strip_select,   # (v0.37.15: was CLEANED - 'how about Needs Review')
                              empty="Cleaned pages wait here for your OK", title_fg=STATE_COLOURS["flag"], cap=REVIEW_SLOTS,   # (v0.37.18: red; v0.37.23: 4 slots)
                              extra_below=True, vertical=True)                 # v0.37.28: under QUEUE, the pages one above the other
        self.belt_done.grid(row=1, column=0, sticky="nsew", padx=(0, 5), pady=(10, 5))
        self.belt_done.canvas.configure(height=1, width=1)
        self._lcol, self._rcol = self.belt_todo, self.belt_done
        self._acts = ttk.Frame(ccol)                                         # this page's own buttons, under the picture
        self._todo_row = ttk.Frame(ccol)                                     # v0.37.23: the TO DO buttons (... Convert issue, Convert all, Finish remaining)
        self._todo_row.pack(side="bottom", pady=(6, 0))
        self._acts.pack(side="bottom", pady=(6, 0))
        # v0.37.53 ('Put the return to and move to Below the picture ... use the extra space on the sides to widen the fields to the left and right'):
        # Return to Queue / Push to Completed right under the picture, half its width each; the step list got the room beside it
        self._nav_row = ttk.Frame(ccol)
        self._nav_row.pack(side="bottom", fill="x", pady=(6, 0))
        for c_ in (0, 1):
            self._nav_row.columnconfigure(c_, weight=1, uniform="nav")
        centre = ttk.Frame(ccol, width=520)
        centre.pack(side="top", fill="y", expand=True)
        centre.pack_propagate(False)
        self._centre = centre
        self._pic_head = ttk.Frame(ccol)
        self._pic_head.pack(side="top", fill="x", pady=(0, 2), before=centre)          # (v0.37.6: over the picture, in its column)
        ccol.grid_configure(row=0, rowspan=4)
        self.lbl_acts_run = ttk.Frame(self._acts)                          # v0.37.5 ('the pause and stop button should be here and it should replace the text'):
                                                                            # during a run, under the picture: how far, Pause / Resume, Stop
        # v0.37.23 #2 ('Completed right strip with top/bottom paging arrows ... clicking loads the page'): the count on top, the saved pages under it
        comp = PagedStrip(line, "COMPLETED", self._activate_page, width=COMP_W, empty="Saved pages show here")
        comp.grid(row=0, column=6, rowspan=4, padx=(10, 5), pady=(0, 5), sticky="nsew")    # (v0.37.6: right of the step list, the window's height)
        self.comp_box = comp
        comp_in = tk.Frame(comp.head, bg=BELT_BG, cursor="hand2")
        comp_in.pack()
        self.lbl_comp = tk.Label(comp_in, text="0", bg=BELT_BG, fg=STATE_COLOURS["saved"], font=("Segoe UI", 20, "bold"))
        self.lbl_comp.pack()
        self.lbl_comp_of = tk.Label(comp_in, text="", bg=BELT_BG, fg=MUTED, font=("Segoe UI", 9), justify="center")
        self.lbl_comp_of.pack()
        self.lbl_comp_saving = tk.Label(comp_in, text="", bg=BELT_BG, fg="#ff9f0a", font=("Segoe UI", 9, "bold"))   # v0.37.10: pages still being written
        self.lbl_comp_saving.pack()
        self.lbl_comp_sheet = tk.Label(comp_in, text="before / after", bg=BELT_BG, fg=ACCENT, font=("Segoe UI", 9, "underline"), cursor="hand2")
        self.lbl_comp_sheet.pack(pady=(2, 0))
        for w_ in [comp_in] + list(comp_in.winfo_children()):
            w_.bind("<Button-1>", lambda e: self.open_contact_sheet())
        line.bind("<Configure>", lambda e: self._fit_centre())
        self._ltools.bind("<Configure>", lambda e: self.after_idle(self._fit_centre), add="+")   # v0.37.23: a tool's own controls widen the card
        self._details = tk.Frame(line, width=300, height=200, bg=BG, highlightbackground=CARD_EDGE, highlightthickness=3)   # (v0.37.6: down the right side)
        self._details.grid(row=0, column=5, rowspan=4, sticky="nsew", padx=(10, 0), pady=(0, 5))   # (v0.37.2: a card like the others)                          # (packed under the summary line, below; v0.37.0: taller - the tools left the bottom)
        self._details.pack_propagate(False)
        panes = ttk.Frame(centre)
        panes.pack(fill="both", expand=True)
        panes.rowconfigure(0, weight=1)
        self._panes = panes
        self.pane_o = ImagePane(panes, "ORIGINAL", self.view, self._redraw_both)
        self.pane_c = ImagePane(panes, "CLEANED", self.view, self._redraw_both)
        self.assistant = AssistantPanel(self._details, self.step_toggled, self.reset_steps, self.step_selected, self.step_tuned, self.step_default,
                                        self.switch_toggled, self.box_action)
        msg = ('To begin, click "Open folder" (top right) and choose a folder of comic pages, or click "Add images" to pick individual files.'
               + ("\n\nYou can also drag a folder or images onto this window." if DND_FILES else ""))
        self._welcome = msg
        self.pane_o.empty_text = self.pane_c.empty_text = msg
        if DND_FILES:
            for w_ in (self.pane_o, self.pane_c):
                try:
                    w_.drop_target_register(DND_FILES)
                    w_.dnd_bind("<<Drop>>", self._on_drop)
                except Exception:
                    pass
        self.pane_c.other_getter = self._aligned                 # v0.36.73: the original under the slider, in the cleaned page's geometry
        self.pane_o.on_image = self.pane_c.on_image = self._stack
        self.apply_view()
        panes.bind("<Configure>", lambda e: self._fit_report())
        self.pane_c.on_box, self.pane_c.on_ref = self._set_box, self._set_ref
        self.pane_c.on_over = self._area_hover                       # v0.37.62
        self.pane_c.line_key = lambda: (id(self._cur()), self._cur_tool())
        self.pane_c.on_stroke = self._brush_stroke
        self.pane_c.on_lasso = self._lasso_done                         # v0.36.83: free-form outline
        self.pane_c.on_fill = self._fill_done                           # v0.37.27: Fill area
        self.pane_c.on_pick = self.pick_colour
        self.assistant.on_remove_edit = self.remove_edit
        self.assistant.on_apply = self._apply_now
        self.lbl_busy = tk.Label(self.pane_c, text="", bg=PANEL, fg=FG, font=("Segoe UI", 14), wraplength=420, justify="center", padx=14, pady=8)

        info = self._pic_head                                                # v0.36.95: the page's name over the picture
        self.lbl_page = ttk.Label(info, text="", font=("Segoe UI", 10, "bold"))
        self.lbl_page.pack(side="top", anchor="w")                          # (v0.37.36: the view buttons go on the line under it)
        # v0.37.23 #11 ('Move Side by side next to the Slider toggle ... right next to the active image, and only appear when an image is loaded')
        self._view_box = ttk.Frame(info)                                     # (packed by _sync_view_box)
        self.btn_view_slider = ttk.Button(self._view_box, text="\u25d0 Slider", command=self.show_slider, padding=(6, 1))
        self.btn_view_side = ttk.Button(self._view_box, text="Side by side", command=lambda: self.set_view("side"), padding=(6, 1))
        self.btn_view_slider.pack(side="left")
        self.btn_view_side.pack(side="left", padx=(4, 0))
        self._divider = tk.Frame(self, height=2, bg=LINE)         # v0.37.0: 'Draw a line between the images and the what was done area'
        about = ttk.Frame(self, padding=(8, 4, 8, 2))                        # the summary line (v0.37.2: not shown - its text and buttons are in THIS PAGE)
        self._about = about
        # v0.37.2 ('How can we better utilize this space?' - the empty space above CLEANED; the owner chose 'a THIS PAGE panel, mirroring FIX TOOLS'):
        # the page on screen in one card - where it stands, why it is flagged and what to do, what the cleaner did (one item a line), and its buttons
        pc = tk.Frame(self._rtools, bg=BG, highlightbackground=CARD_EDGE, highlightthickness=3)
        pc.pack(fill="x", padx=(0, 5), pady=(0, 5))
        self._page_card = pc
        for card_ in (pc, self.belt_todo, self.belt_done, comp, self._details):
            card_shadow(card_)
        pc_head = ttk.Frame(pc)                                             # v0.37.6 ('This page can be shorter'): line 1 - THIS PAGE, where it stands, page n
        pc_head.pack(fill="x", padx=10, pady=(5, 3))
        ttk.Label(pc_head, text="THIS PAGE", foreground=FG, font=CARD_TITLE_FONT).pack(side="left")
        self.lbl_pc_num = ttk.Label(pc_head, text="", foreground=DISABLED_FG, font=CARD_TITLE_FONT)
        self.lbl_pc_num.pack(side="right")
        self.lbl_pc_state = ttk.Label(pc_head, text="No page open", font=("Segoe UI", 10, "bold"), justify="left", wraplength=300)
        self.lbl_pc_state.pack(side="left", padx=(12, 0), fill="x", expand=True)
        self._pc_tip_text = ""
        self.lbl_pc_state.bind("<Enter>", lambda e: self._pc_tip_text and self.status.configure(text=self._pc_tip_text), add="+")
        self.lbl_pc_state.bind("<Leave>", lambda e: self._pc_tip_text and self.status.configure(text=""), add="+")
        self.lbl_pc_why = ttk.Label(self._spare, text="")                 # (v0.37.6: not shown - the reason is on the state line, what to do is its hover text)
        self.lbl_pc_tip = ttk.Label(self._spare, text="")
        self._pc_after_state = ttk.Frame(self._spare)
        pc_body = ttk.Frame(pc, padding=(10, 0, 10, 6))                    # line 2 - the page's buttons
        pc_body.pack(fill="x")
        self._pc_btns = ttk.Frame(pc_body)
        self._pc_btns.pack(anchor="w")

        pc.bind("<Configure>", lambda e: self.lbl_pc_state.configure(wraplength=max(160, e.width - 180)), add="+")
        info_box = tk.Frame(self._details, bg=BG)                          # v0.37.6: what the cleaner did, at the top of the step list (was in THIS PAGE)
        info_box.pack(side="top", fill="x", padx=(8, 4), pady=(6, 0))
        ttk.Label(info_box, text="What the cleaner did", foreground=MUTED, font=("Segoe UI", 9)).pack(anchor="w")
        self.lbl_pc_info = ttk.Label(info_box, text="", justify="left", wraplength=300)
        self.lbl_pc_info.pack(anchor="w", pady=(2, 0))
        ttk.Separator(info_box, orient="horizontal").pack(fill="x", pady=(6, 0))
        info_box.bind("<Configure>", lambda e: self.lbl_pc_info.configure(wraplength=max(160, e.width - 8)), add="+")
        self.assistant.pack(fill="both", expand=True, padx=(8, 4), pady=(2, 6))   # (v0.37.6: a margin inside its card)
        self.assistant.use_merged()                                          # v0.36.96: one list of every step, done or not
        self.assistant.on_summary = self._changes_said                       # v0.37.53
        self.assistant.on_force = self.force_toggled                         # v0.36.97: tick a 'not needed' step to force it on
        self.btn_match = ttk.Button(self._pc_btns, text="Match...", command=self.open_colour_match, padding=(6, 2))
        self.btn_enrich = ttk.Button(self._pc_btns, text="Enrich...", command=self.open_colour_enrich, padding=(6, 2))
        self.btn_sample = ttk.Button(self._pc_btns, text="Test sample...", command=self.open_test_sample, padding=(6, 2))
        for k_, b_ in enumerate((self.btn_sample, self.btn_enrich, self.btn_match)):   # (v0.37.6: one line with Page type; shorter names, the hover text says the rest)
            b_.grid(row=0, column=k_ + 1, sticky="ew", padx=(0, 4))
        self._pc_btns.pack_forget()                                          # (v0.37.36: not shown - the Page \u25be menu under the picture has them)
        self.lbl_info = ttk.Label(about, text="", foreground=MUTED, justify="left")
        self.lbl_info.pack(side="left")
        about.bind("<Configure>", lambda e: self._fit_info(about))
        self.progress = ttk.Progressbar(info, length=90)              # v0.37.2: not shown (it repeated the counts and looked like an empty box)

        # v0.36.85 ('Let's hide the Tool section and make the slide window bigger' ... 'an expand/contract section and the images in the slide still go bigger'):
        # the tools fold away under a header (F); folded, the pictures get their height. A tool that comes on opens the section by itself.
        cfg_ = cc.load_config()
        self.tools_open = True                                    # v0.37.22 ('Fix tools are permanently static. Remove the Hide (F)'): always open, not remembered
        if not cfg_.get("layout95"):
            try:
                cc.save_config({"layout95": True, "tools_open": True})
            except Exception:
                pass
        self.tools_head = self._details                                     # (the tools come right under the details)
        self.btn_tools = ttk.Button(self._spare, text="", command=self.toggle_tools_section, padding=(8, 1))   # (v0.36.95: no button: the tools are open; F folds them)
        hover_text(self.btn_tools, lambda s_: self.status.configure(text=s_), "Show or hide the fix tools (F). Hidden, the pictures are bigger; pressing a tool key shows them again.", tip=True)
        # v0.37.1 ('make the tool buttons look better and more aesthetic in their new location'): one card with a border like the belts, titled
        # FIX TOOLS; the names in one column on the left, the controls lined up in a second column, buttons of one width, longer sliders
        bar2 = tk.Frame(self._ltools, bg=BG, highlightbackground=CARD_EDGE, highlightthickness=3)   # v0.37.0: every tool above TO DO
        self._bar2 = bar2
        card_shadow(bar2)
        bar2r = ttk.Frame(self._rtools)                                     # (v0.37.0: the right side's tool row - empty now)
        self._bar2r = bar2r
        card_head = ttk.Frame(bar2)
        card_head.pack(fill="x", padx=10, pady=(6, 2))
        ttk.Label(card_head, text="FIX TOOLS", foreground=FG, font=CARD_TITLE_FONT).pack(side="left")
        card = ttk.Frame(bar2)
        card.pack(padx=12, pady=(0, 10))                                   # (the grid centred in the card)
        self._card, self._card_rows, self._card_wide, self._card_w_wide = card, [], None, 0
        l1_, l2_, l3_, l3b_, l4_ = (ttk.Frame(card) for _ in range(5))   # the lines: Tool, Select with, Strength, Brush size, Undo (placed by _card_layout)
        if self.tools_open:
            bar2.pack(fill="x", padx=(0, 5), pady=(0, 5))
            bar2r.pack(fill="x")
        self.var_fix, self.var_keep, self.var_text = tk.BooleanVar(value=False), tk.BooleanVar(value=False), tk.BooleanVar(value=False)
        self.var_colour, self.var_specks, self.var_repair = tk.BooleanVar(value=False), tk.BooleanVar(value=False), tk.BooleanVar(value=False)
        self.var_redraw, self.var_recover = tk.BooleanVar(value=False), tk.BooleanVar(value=False)
        self.var_tape, self.var_dots = tk.BooleanVar(value=False), tk.BooleanVar(value=False)
        self.var_pen = tk.BooleanVar(value=False)
        self.var_keepcol = tk.BooleanVar(value=False)
        self.var_black = tk.BooleanVar(value=False)
        self.var_bold = tk.BooleanVar(value=False)

        def group(title, where=None, key=""):   # v0.37.1: one line of the card - its name (and key), its controls (placed by _card_layout)
            where = bar2 if where is None else where
            fr = ttk.Frame(card)
            names_ = [ttk.Label(fr, text=title, foreground=MUTED, font=("Segoe UI", 9))]
            if key:
                names_.append(ttk.Label(fr, text=key, foreground=DISABLED_FG, font=("Segoe UI", 9)))
            self._card_rows.append((fr, names_, where))
            return where
        # v0.36.83: the 15 separate tool buttons are still made (their state, hover text and tuning are read elsewhere) but not shown: the toolbar has
        # the six groups (TOOL_GROUPS), Select with, Strength and Brush size, and the row under it (brush_row) the tools of the group that is on
        self._old_tools = ttk.Frame(bar2)
        g_page = g_text = g_col = g_shape = g_undo_old = self._old_tools
        self.var_tone = tk.BooleanVar(value=False)
        self.var_group = tk.StringVar(value="")
        g_tool = group("Tool", l1_)
        self.group_btns = {}
        for gk, glabel, gicon in TOOL_GROUPS:
            b_ = group_button(g_tool, gicon, glabel, self.var_group, gk, lambda gk=gk: self.pick_group(gk), self._icons)
            b_.configure(width=7)                                         # (v0.37.1: six buttons of one width)
            b_.pack(side="left", padx=(0 if not self.group_btns else 3, 0))
            self.group_btns[gk] = b_
            hover_text(b_, lambda s_: self.status.configure(text=s_), GROUP_TIPS[gk], tip=True)
        g_sel = group("Select with", l2_, "(Tab)")
        self.mark_box = ttk.Frame(g_sel)
        self.mark_box.pack(side="left")
        self.rb_move = ttk.Radiobutton(self.mark_box, text="Move", width=5, value="move", variable=self.var_mark, style="Toolbutton", padding=(6, 5))
        self.rb_brush = ttk.Radiobutton(self.mark_box, text="Brush", width=6, value="brush", variable=self.var_mark, style="Toolbutton", padding=(6, 5))
        self.rb_box = ttk.Radiobutton(self.mark_box, text="Box", width=5, value="box", variable=self.var_mark, style="Toolbutton", padding=(6, 5))
        self.rb_lasso = ttk.Radiobutton(self.mark_box, text="Fill area", width=8, value="fill", variable=self.var_mark, style="Toolbutton", padding=(6, 5))
        for i_, rb_ in enumerate((self.rb_move, self.rb_brush, self.rb_box, self.rb_lasso)):   # v0.37.29: Move first
            rb_.pack(side="left", padx=(0 if i_ == 0 else 3, 0))
        hover_text(self.mark_box, lambda s_: self.status.configure(text=s_),
                   "Move (H): drag to move the zoomed picture; the tool stays chosen and nothing changes. "
                   "Brush: paint over it; only the painted pixels change. Box: drag a box round the area. Fill area: click inside an area, like a colouring "
                   "book - the tool works up to the black lines round it (small gaps in a line count as closed) or where the colour changes, and nothing "
                   "outside it changes; Colour match sets how alike the colours must be. Tab switches.", tip=True)
        g_str = group("Strength", l3_)
        self.lbl_str_name = self._card_rows[-1][1][0]                   # (v0.37.27: in the tall card what Strength means is said here)
        self.str_box = ttk.Frame(g_str)
        self.str_box.pack(side="left")
        self.lbl_str = ttk.Label(g_str, text="", foreground=DISABLED_FG, font=("Segoe UI", 9))   # what Strength means for the tool that is on ('blend %')
        self.lbl_str.pack(side="left", padx=(6, 0))                   # (v0.37.2: on the slider's line, so the card is shorter)
        self.btn_str_minus = ttk.Button(self.str_box, text="\u2212", width=3, command=lambda: self.step_strength(-1))
        self.btn_str_minus.pack(side="left")
        self.var_pct = tk.DoubleVar(value=100.0)
        self.scl_str = ttk.Scale(self.str_box, from_=10, to=100, variable=self.var_pct, length=150, command=self._strength_moved)
        self.scl_str.pack(side="left", padx=6)
        self.btn_str_plus = ttk.Button(self.str_box, text="+", width=3, command=lambda: self.step_strength(1))
        self.btn_str_plus.pack(side="left")
        self.lbl_str_val = ttk.Label(self.str_box, text="", width=6)
        self.lbl_str_val.pack(side="left", padx=(8, 0))
        hover_text(self.str_box, lambda s_: self.status.configure(text=s_),
                   "Strength of the tool that is on (100% = as it always worked). For Stain, Keep colour, True black and Clean text: how much of the fix is "
                   "kept; Strengthen / Recover: how strong the colour gets; Spots, Tape smudge, Tear / crease: how faint or big a mark still "
                   "counts; Add colour: coverage. Each tool remembers its own.", tip=True)
        self.lbl_live = tk.Label(self._card_rows[-1][0], text="\u25cf changes the last fix  \u2716", bg=BG, fg=HILITE, font=("Segoe UI", 9), cursor="hand2")   # v0.37.61
        g_size = group("Brush size", l3b_, "( [ ] )")
        self.lbl_live_match = tk.Label(self._card_rows[-1][0], text="\u25cf changes the last fix", bg=BG, fg=HILITE, font=("Segoe UI", 9), cursor="hand2")
        for l_ in (self.lbl_live, self.lbl_live_match):
            l_.bind("<Button-1>", lambda e: self._live_off())
            hover_text(l_, lambda s_: self.status.configure(text=s_), "These sliders change the fix you just made. Mark somewhere new, switch tools or click here, and they are for the next one.", tip=True)
        self.lbl_size_name = self._card_rows[-1][1][0]                  # (v0.37.27: 'Colour match' while Fill area is on)
        self.var_match = tk.DoubleVar(value=float(min(max(float(cc.load_config().get("fill_match", cc.FILL_TOL) or cc.FILL_TOL), MATCH_RANGE[0]), MATCH_RANGE[1])))
        self.brush_box = ttk.Frame(g_size)
        self.brush_box.pack(side="left")
        self.btn_size_minus = ttk.Button(self.brush_box, text="\u2212", width=3, command=lambda: self.brush_size(-1))
        self.btn_size_minus.pack(side="left")
        self.var_brush = tk.DoubleVar(value=BRUSH_W * 1000)
        self.scl_brush = ttk.Scale(self.brush_box, from_=1.5, to=30.0, variable=self.var_brush, length=150, command=self._brush_moved)
        self.scl_brush.pack(side="left", padx=6)
        self.btn_size_plus = ttk.Button(self.brush_box, text="+", width=3, command=lambda: self.brush_size(1))
        self.btn_size_plus.pack(side="left")
        self.lbl_size = ttk.Label(self.brush_box, text="", width=6)
        self.lbl_size.pack(side="left", padx=(8, 0))
        # v0.37.36 (design review): Undo fix / Reset page on a line of their own at the foot of the card; Show before and Why? are about seeing the
        # page, so they sit beside Slider / Side by side over the picture
        self._undo_box = ttk.Frame(bar2, padding=(12, 0, 12, 10))
        self._undo_box.pack(side="bottom", fill="x")
        ttk.Separator(self._undo_box, orient="horizontal").grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 8))
        self._undo_box.columnconfigure(0, weight=1, uniform="undo")
        self._undo_box.columnconfigure(1, weight=1, uniform="undo")
        g_undo = self._undo_box
        self.btn_fix = tool_button(g_page, "fix_stain", FIX_OFF_TEXT, self.toggle_fix_mode, self.var_fix, self._icons)
        self.btn_specks = tool_button(g_page, "specks", SPECKS_OFF_TEXT, self.toggle_specks_mode, self.var_specks, self._icons)
        self.btn_repair = tool_button(g_page, "repair", REPAIR_OFF_TEXT, self.toggle_repair_mode, self.var_repair, self._icons)
        self.btn_tape = tool_button(g_page, "tape", TAPE_OFF_TEXT, self.toggle_tape_mode, self.var_tape, self._icons)
        self.btn_pen = tool_button(g_page, "pen", PEN_OFF_TEXT, self.toggle_pen_mode, self.var_pen, self._icons)   # v0.37.37 (the card's row has it)
        self.var_pencil, self.var_eraser = tk.BooleanVar(value=False), tk.BooleanVar(value=False)
        self.btn_pencil = tool_button(g_page, "pencil", PENCIL_OFF_TEXT, self.toggle_pencil_mode, self.var_pencil, self._icons)
        self.btn_eraser = tool_button(g_page, "eraser", ERASER_OFF_TEXT, self.toggle_eraser_mode, self.var_eraser, self._icons)
        self.var_tint = tk.BooleanVar(value=False)
        self.btn_tint = tool_button(g_page, "fix_stain", TINT_OFF_TEXT, self.toggle_tint_mode, self.var_tint, self._icons)   # (not shown: the card's row has it)
        self.btn_text = tool_button(g_text, "clean_text", TEXT_OFF_TEXT, self.toggle_text_mode, self.var_text, self._icons)
        self.btn_redraw = tool_button(g_text, "redraw", REDRAW_OFF_TEXT, self.toggle_redraw_mode, self.var_redraw, self._icons)
        self.btn_bold = tool_button(g_text, "clean_text", BOLD_OFF_TEXT, self.toggle_bold_mode, self.var_bold, self._icons)   # (not shown: the row under the toolbar has it)
        self.btn_colour = tool_button(g_col, "colour", COLOUR_OFF_TEXT, self.toggle_colour_mode, self.var_colour, self._icons)
        self.btn_recover = tool_button(g_col, "recover", RECOVER_OFF_TEXT, self.toggle_recover_mode, self.var_recover, self._icons)
        self.btn_keepcol = tool_button(g_col, "keepcol", KEEPCOL_OFF_TEXT, self.toggle_keepcol_mode, self.var_keepcol, self._icons)
        self.btn_dots = tool_button(g_col, "whitedot", DOTS_OFF_TEXT, self.toggle_dots_mode, self.var_dots, self._icons)
        self.btn_black = tool_button(g_col, "blackpoint", BLACK_OFF_TEXT, self.toggle_black_mode, self.var_black, self._icons)
        self.btn_trim = icon_button(g_shape, "trim", "Trim / rotate...", self.open_trim_rotate, self._icons, px=26)
        self.btn_keep = tool_button(g_undo_old, "reset", KEEP_OFF_TEXT, self.toggle_keep_mode, self.var_keep, self._icons)
        tunable_keys = (("fix", self.btn_fix), ("tape", self.btn_tape), ("text", self.btn_text), ("redraw", self.btn_redraw), ("colour", self.btn_colour),
                        ("recover", self.btn_recover), ("keepcol", self.btn_keepcol), ("black", self.btn_black), ("dots", self.btn_dots),
                        ("trim", self.btn_trim))
        tunable = {b for _k, b in tunable_keys}
        for b_, t in ((self.btn_fix, "Fix stain on art (X): drag a box round a stain on art"),
                      (self.btn_text, "Clean text box (T): drag a box round smudged lettering"),
                      (self.btn_keep, "Revert (R): drag a box to undo a hand fix there, or to show the original scan again"),
                      (self.btn_tape, "Remove tape smudge (G): drag a box just round a tape smudge; it is rebuilt from the clean art or paper around it"),
                      (self.btn_dots, "Fill white dots: drag a box; tiny stray white dots inside coloured print are filled with the colour around them"),
                      (self.btn_colour, "Strengthen colour (C): drag a box round pale colour; it is made clearly stronger (see the Strength slider)"),
                      (self.btn_recover, "Recover faded colour (E): drag a box round a washed-out area; its colour is raised toward the same colour elsewhere on the page"),
                      (self.btn_keepcol, "Keep colour (N): drag a box round a dark area that turned black but should keep its colour (a navy jacket)"),
                      (self.btn_black, "Set true black (P): click a spot that should be pure black (a grey black is deepened; a dark blue / purple / brown ink is turned black)"),
                      (self.btn_trim, "Trim / rotate (M): cut a strip off the left, top, right or bottom (or add paper), turn the page 90 degrees, or straighten it. "
                                     "Shift+M: put this page's trim / rotate, page type, colour choices and whole-page contrast / light on the similar pages of the book"),
                      (self.btn_specks, "Spots (D or H): dust specks are removed and white dots / gaps in colour take that colour"),
                      (self.btn_repair, "Repair tear / crease (B): paint along the damage to fill it in from its surroundings"),
                      (self.btn_pencil, "Pencil (I): Alt + click to take a colour from the page, then paint spots in; Texture (U) paints with the printing dots too"),
                      (self.btn_eraser, "Eraser (O): rub smudges and marks on the paper back to the paper colour (black lines and printed colour are kept)"),
                      (self.btn_redraw, "Redraw lettering (W): type the words of a damaged caption; missing letters are redrawn from the page's own letters")):
            hover_text(b_, lambda s, t=t: self.status.configure(text=s), t + (TUNE_TIP if b_ in tunable else ""), tip=True)
        for key_, b_ in tunable_keys:
            self._bind_tuning(key_, b_)
        self.btn_undo = ttk.Button(g_undo, text="Undo fix (Z)", command=self.undo_fix)
        self.btn_redo = ttk.Button(g_undo, text="Redo (Ctrl+Y)", command=self.redo_fix)      # v0.37.61
        hover_text(self.btn_redo, lambda s, t=None: self.status.configure(text=s), "Redo (Ctrl + Y): put the fix that Undo just took off back on. A new fix or another change ends it.", tip=True)
        self.btn_full = ttk.Button(g_undo, text="Reset page", command=self.full_reset)
        hover_text(self.btn_full, lambda s, t=None: self.status.configure(text=s),
                   "Reset page: take every hand fix and every step / strength change off this page and show it as first cleaned. "
                   "Undo (Z) brings it all back.", tip=True)
        self.btn_peek = ttk.Button(self._view_box, text="Before", command=self.peek_before, padding=(6, 1))
        hover_text(self.btn_peek, lambda s, t=None: self.status.configure(text=s), "Before (V): switch between this page before your last fix and as it is now.", tip=True)
        self.why_mode, self.var_why = False, tk.BooleanVar(value=False)       # v0.37.31: 'Why did it do that?'
        self.btn_why = ttk.Checkbutton(self._view_box, text="Why?", style="Toolbutton", variable=self.var_why, command=self.toggle_why, padding=(6, 1))
        hover_text(self.btn_why, lambda s, t=None: self.status.configure(text=s), WHY_HINT, tip=True)
        for i_, b_ in enumerate((self.btn_undo, self.btn_redo)):
            b_.grid(row=1, column=i_, sticky="ew", padx=(0 if i_ == 0 else 3, 0))
        self.btn_restart = ttk.Button(g_undo, text="Re-clean from original", command=self.process_one, padding=(1, 5), width=1, style="Thin.TButton")   # v0.37.53: in sight also while a run is paused
        self.btn_full.grid(row=2, column=0, sticky="ew", pady=(3, 0))
        self.btn_restart.grid(row=2, column=1, sticky="ew", padx=(3, 0), pady=(3, 0))
        hover_text(self.btn_restart, lambda s, t=None: self.status.configure(text=s),
                   "Re-clean: start this page again from the original scan, with the present settings. Its hand fixes are taken off; Undo (Z) puts them back.", tip=True)
        # v0.37.42 ('In the fix tools I need a selector option. When I zoom in on the picture, I can't move it around without enacting a
        # cleaning'): Move (H) over the picture, always there - on, dragging only moves the picture and no tool works on it
        self.var_look = tk.BooleanVar(value=False)
        self.btn_look = ttk.Checkbutton(self._view_box, text="Move  (H)", style="Toolbutton", variable=self.var_look,
                                        command=self._look_clicked, padding=(6, 1))
        hover_text(self.btn_look, lambda s, t=None: self.status.configure(text=s), LOOK_HINT, tip=True)
        self.var_mark.trace_add("write", lambda *a: self.var_look.set(self.var_mark.get() == "move"))
        self.btn_look.pack(side="left", padx=(10, 0))
        self.btn_peek.pack(side="left", padx=(4, 0))
        self.btn_why.pack(side="left", padx=(4, 0))
        self.lbl_nomode = ttk.Label(self.mark_box, text="Just click the spot on the page", foreground=MUTED)   # v0.37.36: True black / Trim
        self._card_layout(not CARD_TALL)
        self.brush_row = ttk.Frame(bar2, padding=(12, 0, 12, 10))        # v0.36.74: a line of its own under the tools while a brush is on (v0.37.1: in the card)
        ttk.Separator(self.brush_row, orient="horizontal").pack(side="top", fill="x", pady=(0, 8))
        self.brush_row.bind("<Configure>", lambda e: self.lbl_tool_hint.configure(
            wraplength=max(240, e.width - 30) if self._card_wide is not False else HINT_WRAP_TALL), add="+")   # (v0.37.27: the tall card - a fixed width, or it held the column wide)
        self.sub_box = ttk.Frame(card)                                 # v0.36.83: the tools of the group that is on (v0.37.36: right under the
        #                                                                   groups - pick a group, then a tool, then how to select, then how much)
        self.lbl_group = ttk.Label(self.sub_box, text="", foreground=MUTED, width=8, anchor="e")
        # (v0.37.1: the group's tools three to a line, one width - placed by _sub_layout)
        for c_ in (1, 2, 3):
            self.sub_box.columnconfigure(c_, uniform="sub")
        self.var_sub = tk.StringVar(value="")
        self.sub_btns = []
        self.tone_box = ttk.Frame(self.brush_row)                      # v0.36.83: Contrast / light
        self.lbl_con, self.lbl_light = {}, {}
        tone_a = ttk.Frame(self.tone_box)
        tone_a.pack(anchor="w")
        for r_, (key_, title_) in enumerate((("contrast", "Contrast"), ("light", "Light"))):   # (v0.37.1: one under the other, lined up)
            ttk.Label(tone_a, text=title_, foreground=MUTED).grid(row=r_, column=0, sticky="w", padx=(0, 8), pady=(0 if r_ == 0 else 4, 0))
            ttk.Button(tone_a, text="\u2212", width=3, command=lambda k=key_: self.step_tone(k, -1)).grid(row=r_, column=1, pady=(0 if r_ == 0 else 4, 0))
            lb_ = ttk.Label(tone_a, text="0", width=4, anchor="center")
            lb_.grid(row=r_, column=2, padx=4, pady=(0 if r_ == 0 else 4, 0))
            (self.lbl_con if key_ == "contrast" else self.lbl_light)["v"] = lb_
            ttk.Button(tone_a, text="+", width=3, command=lambda k=key_: self.step_tone(k, 1)).grid(row=r_, column=3, pady=(0 if r_ == 0 else 4, 0))
        ttk.Button(self.tone_box, text="Apply to whole page", command=lambda: self.tone_marked(whole=True), padding=(8, 1)).pack(anchor="w", pady=(6, 0))
        self.pencil_box = ttk.Frame(self.brush_row)                    # the pencil's colour and Flat / Texture
        pen_a, pen_b = ttk.Frame(self.pencil_box), ttk.Frame(self.pencil_box)   # (v0.37.2: two short lines - the colour and how to pick it;
        pen_c = pen_a                                                          #  Flat / Texture)
        pen_h = ttk.Frame(self.pencil_box)                                     # (v0.37.27: Hex on a line of its own - the tall card is narrow)
        pen_a.pack(anchor="w")
        pen_h.pack(anchor="w", pady=(6, 0))
        pen_b.pack(anchor="w", pady=(6, 0))
        self.swatch = tk.Label(pen_a, width=3, bg=VIEW_BG, relief="solid", bd=1)
        self.swatch.pack(side="left")
        self.lbl_pencil = ttk.Label(pen_a, text="none yet", foreground=MUTED, width=8)
        self.lbl_pencil.pack(side="left", padx=(6, 6))
        ttk.Button(pen_c, text="Pick  (Alt + click)", command=self.start_pick, padding=(6, 1)).pack(side="left")
        ttk.Button(pen_h, text="Paper", command=self.pencil_paper, padding=(6, 1)).pack(side="left", padx=(0, 10))
        ttk.Label(pen_h, text="Hex", foreground=MUTED).pack(side="left", padx=(0, 4))   # v0.37.22 ('entering/pasting a hex color code (#RRGGBB / RRGGBB,
        self.var_hex = tk.StringVar(value="")                                               #  validated and normalized with a live swatch')
        self.ent_hex = tk.Entry(pen_h, textvariable=self.var_hex, width=9, bg=PANEL, fg=FG, insertbackground=FG, relief="solid", bd=1,
                                highlightthickness=1, highlightbackground=CARD_EDGE, highlightcolor=CARD_EDGE)
        self.ent_hex.pack(side="left")
        self.ent_hex.bind("<KeyRelease>", lambda e: self._hex_typed(final=False), add="+")
        self.ent_hex.bind("<Return>", lambda e: (self._hex_typed(final=True), self.pane_c.focus_set(), "break")[2], add="+")
        self.ent_hex.bind("<FocusOut>", lambda e: self._hex_typed(final=True), add="+")
        self.ent_hex.bind("<<Paste>>", lambda e: self.after(10, lambda: self._hex_typed(final=True)), add="+")
        hover_text(self.ent_hex, lambda s: self.status.configure(text=s),
                   "Type or paste a colour as #RRGGBB or RRGGBB (Enter). The pencil paints with it; Pick or Alt + click takes one from the page.", tip=True)
        pen_s = ttk.Frame(self.pencil_box)                                     # v0.37.73: skin colours to choose from
        pen_s.pack(anchor="w", pady=(6, 0), before=pen_b)
        self.btn_skin = ttk.Menubutton(pen_s, text="Skin colours", padding=(8, 2))
        self.btn_skin.pack(side="left")
        self._skin_menu, self._skin_pics = tk.Menu(self.btn_skin, tearoff=0), []
        for g_, (title_, rows_) in enumerate(SKIN_COLOURS):
            self._skin_menu.add_command(label=title_, state="disabled", columnbreak=(g_ == 2))      # (two columns: the list fits on a small screen)
            for name_, hx_, _from in rows_:
                pic_ = tk.PhotoImage(master=self, width=30, height=16)
                pic_.put("#808080", to=(0, 0, 30, 16))
                pic_.put(hx_, to=(1, 1, 29, 15))
                self._skin_pics.append(pic_)                                    # (Tk does not keep a picture by itself)
                self._skin_menu.add_command(label="  " + name_, image=pic_, compound="left", command=lambda n=name_, h=hx_: self.take_skin(n, h))
        self.btn_skin.configure(menu=self._skin_menu)
        hover_text(self.btn_skin, lambda s: self.status.configure(text=s), "Skin colours of old and new comics: choose one and paint with it. To match a face on this page exactly, Alt + click that face.", tip=True)
        self.var_tex = tk.BooleanVar(value=False)
        ttk.Radiobutton(pen_b, text="Flat colour", value=False, variable=self.var_tex, command=self._tex_changed).pack(side="left")
        ttk.Radiobutton(pen_b, text="Texture  (U)", value=True, variable=self.var_tex, command=self._tex_changed).pack(side="left", padx=(14, 0))
        # v0.37.60 ('I would prefer a picker box like we use for color'): Remove tint's colour, chosen as Add colour's is
        # v0.37.62: protected areas, above the tool's own controls
        self._area_shown = self._area_id = self._area_want = self._area_at = self._area_job = None
        self._area_cache = {}                                             # (used by the pool's one thread only)
        self._area_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        self.protect_box = ttk.Frame(self.brush_row)
        self.lbl_protect = ttk.Label(self.protect_box, text="Protected areas: none", foreground=MUTED, font=("Segoe UI", 9))
        self.lbl_protect.grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 3))
        self.btn_protect = ttk.Button(self.protect_box, text="Protect an area", command=self.toggle_protect_mode, padding=(6, 1), width=16)
        self.btn_protect.grid(row=1, column=0, sticky="w")
        self.btn_unprotect = ttk.Button(self.protect_box, text="Clear", command=self.clear_protect, padding=(6, 1), width=7)
        self.btn_unprotect.grid(row=1, column=1, sticky="w", padx=(4, 0))
        hover_text(self.btn_protect, lambda s: self.status.configure(text=s), PROTECT_HINT, tip=True)
        hover_text(self.btn_unprotect, lambda s: self.status.configure(text=s), "Clear: nothing on this page is protected any more. Fixes already made stay as they are.", tip=True)
        self.protect_box.pack(side="top", anchor="w", pady=(0, 8))
        self.tint_box = ttk.Frame(self.brush_row)
        tin_a, tin_h, tin_m = (ttk.Frame(self.tint_box) for _i in range(3))
        for i_, w_ in enumerate((tin_a, tin_h, tin_m)):
            w_.pack(anchor="w", pady=(0 if i_ == 0 else 6, 0))
        self.tint_swatch = tk.Label(tin_a, width=3, bg=VIEW_BG, relief="solid", bd=1)
        self.tint_swatch.pack(side="left")
        self.lbl_tint = ttk.Label(tin_a, text="auto", foreground=MUTED, width=8)
        self.lbl_tint.pack(side="left", padx=(6, 6))
        ttk.Button(tin_a, text="Pick  (Alt + click)", command=self.start_pick, padding=(6, 1)).pack(side="left")
        ttk.Label(tin_h, text="Hex", foreground=MUTED).pack(side="left", padx=(0, 4))
        self.var_tint_hex = tk.StringVar(value="")
        self.ent_tint = tk.Entry(tin_h, textvariable=self.var_tint_hex, width=9, bg=PANEL, fg=FG, insertbackground=FG, relief="solid", bd=1,
                                 highlightthickness=1, highlightbackground=CARD_EDGE, highlightcolor=CARD_EDGE)
        self.ent_tint.pack(side="left")
        self.ent_tint.bind("<KeyRelease>", lambda e: self._tint_typed(final=False), add="+")
        self.ent_tint.bind("<Return>", lambda e: (self._tint_typed(final=True), self.pane_c.focus_set(), "break")[2], add="+")
        self.ent_tint.bind("<FocusOut>", lambda e: self._tint_typed(final=True), add="+")
        self.ent_tint.bind("<<Paste>>", lambda e: self.after(10, lambda: self._tint_typed(final=True)), add="+")
        hover_text(self.ent_tint, lambda s: self.status.configure(text=s), "Empty: the tint that covers most of your mark is taken out. Or type or paste a colour as #RRGGBB (Enter); Pick or Alt + click takes one from the page.", tip=True)
        self._recent_rows, self._recent_drawn = [], []              # v0.37.63: recent colours, in Remove tint and in Add colour
        for home_ in (self.tint_box, self.pencil_box):
            box_ = ttk.Frame(home_)
            ttk.Label(box_, text="Recent", foreground=MUTED).pack(side="left", padx=(0, 6))
            cells_ = []
            for _k in range(RECENT_COLOURS):
                c_ = tk.Label(box_, width=2, bg=VIEW_BG, relief="solid", bd=1, cursor="hand2")
                c_.hex_ = "#000000"
                c_.bind("<Button-1>", lambda e, c=c_: self._take_recent(c.hex_))
                hover_text(c_, lambda s: self.status.configure(text=s), "A colour used in this book: click to use it again.", tip=True)
                cells_.append(c_)
            self._recent_rows.append((box_, cells_))
        self.var_tint_back = tk.BooleanVar(value=False)
        ttk.Radiobutton(tin_m, text="Take out", value=False, variable=self.var_tint_back).pack(side="left")
        rb_ = ttk.Radiobutton(tin_m, text="Put back", value=True, variable=self.var_tint_back)
        rb_.pack(side="left", padx=(14, 0))
        hover_text(rb_, lambda s: self.status.configure(text=s), "Put back: mark where Remove tint took too much; the page is as before there, printing dots and all.", tip=True)
        self.var_tint_strong = tk.BooleanVar(value=True)
        self.chk_strong = ttk.Checkbutton(self.tint_box, text="Keep strong colour", variable=self.var_tint_strong)
        self.chk_strong.pack(anchor="w", pady=(6, 0))
        hover_text(self.chk_strong, lambda s: self.status.configure(text=s), "On: printed colour clearly stronger than the tint stays (a yellow title). Off: all of that colour goes.", tip=True)
        tin_w = ttk.Frame(self.tint_box)
        tin_w.pack(anchor="w", pady=(6, 0))
        ttk.Button(tin_w, text="Apply to whole page", command=lambda: self.tint_marked(None), padding=(6, 1)).pack(side="left")
        self.btn_tint_more = ttk.Button(tin_w, text="Similar pages...", command=self.tint_similar, padding=(6, 1))
        self.btn_tint_more.pack(side="left", padx=(4, 0))
        hover_text(self.btn_tint_more, lambda s: self.status.configure(text=s), "Similar pages: take the same tint out of other pages of this book. You see the pages and tick them first; each can undo it.", tip=True)
        self.var_guard = tk.BooleanVar(value=True)
        self.chk_guard = ttk.Checkbutton(self.brush_row, text="Leave black lines alone", variable=self.var_guard)
        hover_text(self.chk_guard, lambda s: self.status.configure(text=s),
                   "On: black linework under the pencil or eraser is kept (the eraser also keeps printed colour). Off: the brush paints over everything.", tip=True)
        self.recover_box = ttk.Frame(self._old_tools)                  # (v0.36.83: not shown; the toolbar's Strength sets it)                              # strength, shown only while Recover faded colour is on
        ttk.Label(self.recover_box, text="Strength:  Subtle", foreground=MUTED).pack(side="left", padx=(0, 6))
        self.var_recover_strength = tk.DoubleVar(value=RECOVER_DEFAULT)
        ttk.Scale(self.recover_box, from_=STRENGTH_MIN, to=STRENGTH_MAX, variable=self.var_recover_strength, length=120).pack(side="left")
        ttk.Label(self.recover_box, text="Strong", foreground=MUTED).pack(side="left", padx=(6, 0))
        self.lbl_tool_hint = ttk.Label(self.brush_row, foreground=MUTED, text="", wraplength=520)   # what the tool that is on does (v0.36.83: in the row under the tools)
        try:
            self._tools_head_text()                                     # v0.36.85: the header of the fix tools
        except Exception:
            self.btn_tools.configure(text="Fix tools")
        self.strip = ThumbStrip(self._spare, self._goto_page, self._strip_hover, on_select=self._strip_select)   # (v0.36.95: not shown; the belts show the pages)
        self.thumbs = ThumbMaker()
        self.thumbs.start()
        OpenBooks(self).start()                                       # v0.37.76: tells the Ink & Order Toolkit which books are open
        self._strip_after = None
        # v0.36.94 ('this is a huge improvement'): the row in three groups - MOVE AROUND | THIS PAGE | WHOLE BOOK - under a progress line. Buttons used rarely are
        # in the ... menu (their old widgets stay, unshown, in self._spare: the keys and the window check still use them).
        bottom = ttk.Frame(self._spare, padding=(8, 4, 8, 8))                # (v0.36.95: not shown; its buttons moved to the line)
        prow = ttk.Frame(bottom)
        prow.pack(fill="x")
        self.prog = tk.Canvas(prow, height=6, bg=BG, highlightthickness=0, bd=0)
        self.prog.pack(side="left", fill="x", expand=True, padx=(0, 10), pady=4)
        self.prog.bind("<Configure>", lambda e: self._draw_progress())
        self.lbl_counts = ttk.Label(prow, text="", foreground=MUTED)
        self.lbl_counts.pack(side="right")
        bar = ttk.Frame(bottom)
        bar.pack(fill="x", pady=(4, 0))

        def group(title, side="left"):
            fr = ttk.Frame(bar)
            fr.pack(side=side, padx=(0, 0) if side == "left" else (0, 0))
            lab = ttk.Label(fr, text=title, foreground=MUTED, font=("Segoe UI", 8))
            lab.pack(anchor="w" if side == "left" else "e")
            row = ttk.Frame(fr)
            row.pack(anchor="w" if side == "left" else "e")
            return row, lab

        g_move, _l = group("MOVE AROUND")
        self.btn_back = icon_button(self._nav_row, "next", "Push to Completed  (Enter)", self.accept, self._icons, px=22, show_text=PUSH_DONE_TEXT, ink=INK_ON_YELLOW)
        self.lbl_pos = ttk.Label(g_move, text="", padding=(10, 0), width=16, anchor="center")
        self.btn_next = icon_button(self._nav_row, "back", "Return to Queue", self.pull_queue, self._icons, px=22, show_text=PULL_QUEUE_TEXT)
        self.btn_next.configure(compound="left", width=1, padding=(6, 5))   # (width 1: the row decides - half the picture each; v0.37.36: the page
        self.btn_back.configure(compound="right", width=1, padding=(6, 5))  #  belt - both pull a page onto the picture, only Push to Completed saves)
        self.btn_next.grid(row=0, column=0, sticky="ew", padx=(0, 4))
        self.btn_back.grid(row=0, column=1, sticky="ew", padx=(4, 0))
        self.btn_first = icon_button(self._spare, "first", "|\u25c0\u25c0", self.go_first, self._icons, px=26)      # (Home / End keys; not shown)
        self.btn_last = icon_button(self._spare, "last", "\u25b6\u25b6|", self.go_last, self._icons, px=26)
        hover_text(self.btn_first, lambda s: self.status.configure(text=s), "First page  (Home)", tip=True)
        hover_text(self.btn_last, lambda s: self.status.configure(text=s), "Last page  (End)", tip=True)
        hover_text(self.btn_back, lambda s: self.status.configure(text=s), "Push to Completed  (Enter): save this page as you see it and bring in the next "
                   "page waiting. On a page in NEEDS REVIEW it is your OK. To edit a saved page again, click it in COMPLETED (the Left arrow key brings back the last one saved).", tip=True)
        hover_text(self.btn_next, lambda s: self.status.configure(text=s), "Return to Queue  (Right arrow key): this page goes to QUEUE with everything done to it, "
                   "and the next page waiting comes in. Push to Completed (Enter) saves it instead. A click on a page in QUEUE brings that page in.", tip=True)
        self.btn_start = ttk.Button(g_move, text=START_TEXT, command=self.start_walk)
        self.review_var = tk.BooleanVar(value=False)
        sw = ttk.Frame(g_move)
        self.rb_all = ttk.Radiobutton(sw, text="All pages", style="Toolbutton", variable=self.review_var, value=False, command=self.toggle_review, padding=(10, 4))
        self.btn_review = ttk.Checkbutton(self.belt_done.extra, text="Flagged (0)", style="Toolbutton", variable=self.review_var, command=self.toggle_review, padding=(10, 3))
        self.rb_all.pack(side="left")
        # (v0.37.19: not shown - 'I did mean the pending but seemed redundant ... I think it can be removed'; NEEDS REVIEW shows the flagged
        #  pages in red and counts them in its title line)
        self.lbl_pos.pack(side="left")
        self.btn_start.pack(side="left", padx=(6, 0))
        sw.pack(side="left", padx=(12, 0))
        self._div_page = ttk.Separator(bar, orient="vertical")
        self._div_page.pack(side="left", fill="y", padx=14, pady=2)
        g_page, self.lbl_page_group = self._acts, ttk.Label(self._spare, text="THIS PAGE")   # v0.36.95: under the picture
        self._page_group = g_page                                           # (its buttons give way to a note while Finish remaining images runs)
        self.btn_accept = ttk.Button(g_page, text=SAVE_NEXT_TEXT, command=self.accept, style="Save.TButton")
        self.var_conv = tk.BooleanVar(value=False)                               # v0.36.71: for the page on screen (kept in job.conv); v0.36.94: in THIS PAGE
        self.btn_conv = ttk.Checkbutton(g_page, text=CONV_TEXT, variable=self.var_conv, command=self.toggle_conv)
        self.btn_one = ttk.Button(g_page, text="Re-clean", command=self.process_one, width=SLOT_W)
        self.btn_conv.configure(width=SLOT_W)                         # (v0.37.42: a tick box: its box takes the rest of the slot)
        self._slot_gap = [ttk.Label(g_page, text="", width=SLOT_W) for _i in range(1)]   # v0.37.42: an empty slot keeps the others in place
        # v0.37.36 (design review, the owner's choice): the two rows under the picture say what they act on, and the page's rare choices are one menu
        self.lbl_row_page = ttk.Label(g_page, text="THIS PAGE", foreground=MUTED, font=("Segoe UI", 8), width=13)
        self.lbl_row_book = ttk.Label(self._todo_row, text="WHOLE BOOK", foreground=MUTED, font=("Segoe UI", 8), width=13)
        # v0.37.53 ('The page drop-down should be expanded and placed in the box with the fix tools'): every choice of the Page menu is a button in FIX TOOLS
        self.page_box = ttk.Frame(self._bar2, padding=(12, 0, 12, 10))
        self.page_box.pack(side="bottom", fill="x", before=self._undo_box)      # (under Undo fix / Reset page)
        self._page_menu = PageButtons(self.page_box, hover=lambda s: self.status.configure(text=s))
        self._page_kind_menu = tk.Menu(self._page_menu.buttons[0], tearoff=0)
        self._page_menu.buttons[0].configure(menu=self._page_kind_menu)
        for i_, fn_ in ((1, lambda: self.open_colour_enrich()), (2, lambda: self.open_colour_match()), (4, lambda: self.open_test_sample()),
                        (5, lambda: self.apply_to_similar()), (6, lambda: self.find_damage()), (7, lambda: self.remove_ia()), (8, lambda: self.open_typing())):
            self._page_menu.buttons[i_].configure(command=fn_)
        # v0.37.23 #17: a page waiting for your OK gets Re-clean / Original in place of the usual buttons (v0.37.55: Approve is gone - it did just
        # what the green Push to Completed under the picture does: 'What is the difference between approve and push to completed?')
        self.btn_reclean = ttk.Button(g_page, text="Re-clean", command=self.process_one, width=SLOT_W)
        self.btn_original = ttk.Button(g_page, text="Original", command=self.original_page, width=SLOT_W)
        g_book = self._todo_row                                             # v0.37.23: under the picture (was on the TO DO belt)
        self.btn_more = ttk.Menubutton(g_book, text=MORE_MENU_TEXT, width=5)             # v0.37.36: 'More' says what it is (was \u22ef)
        self._more = tk.Menu(self.btn_more, tearoff=0)
        self.var_conv_all = tk.BooleanVar(value=False)                    # (v0.37.5: the belt button - every page of the issue on screen)
        self.var_conv_every = tk.BooleanVar(value=False)                  # (v0.37.5: the ... menu - every page of every issue)
        self._more.add_command(label="Before / after sheet of all pages   (A)", command=lambda: self.open_contact_sheet())
        self._more.add_checkbutton(label=CONV_EVERY_TEXT, variable=self.var_conv_every, command=self.toggle_conv_every)
        self._more.add_command(label="Save unsaved pages", command=lambda: self.finalize())
        self._more.add_separator()
        self._more.add_command(label="Save as book recipe...", command=lambda: self.save_recipe())      # v0.37.40
        self._more.add_command(label="Book recipes...", command=lambda: self.open_recipes())
        self._more.add_separator()
        self._more.add_command(label="Start over...", command=lambda: self.start_over(), foreground="#ff8a80", activeforeground="#ffb3ab")   # (v0.37.36: from the top bar)
        self.btn_more.configure(menu=self._more)
        self.lbl_run = ttk.Label(self.lbl_acts_run, text="", justify="right", foreground=MUTED)   # (v0.37.5: under the picture, beside Pause / Stop)
        self.lbl_run.pack(side="left", padx=(0, 14))
        self.btn_pause = ttk.Button(self.lbl_acts_run, text="Pause", command=self.pause_run, width=9)
        self.btn_stop = ttk.Button(self.lbl_acts_run, text="Stop", command=self.stop_run, style="Stop.TButton", width=8)
        self.btn_pause.pack(side="left")
        self.btn_stop.pack(side="left", padx=(8, 0))
        self.lbl_run.configure(font=("Segoe UI", 10))
        self.lbl_run.bind("<Enter>", lambda e: self.status.configure(text="Clean all: " + (getattr(self, "_run_rate", "") or "the time left shows after the first page is done")))
        self.lbl_run.bind("<Leave>", lambda e: self.status.configure(text=""))
        zoom = tk.Frame(about, bg=BG)                                            # v0.36.95: Page type on the summary line
        hover_text(self.btn_conv, lambda s: self.status.configure(text=s), "Convert only: this page is saved as its original (in the \"Save as\" file type), not cleaned. A cleaned version is kept in case you untick it.", tip=True)
        hover_text(self.btn_one, lambda s: self.status.configure(text=s), "Clean this page, or start it again from the original scan with the present settings (its hand fixes go; Undo puts them back). Also the pages picked with Ctrl / Shift + click.", tip=True)
        self._kind_var = tk.StringVar(value="auto")                              # v0.36.49: what kind of page this is (the program's guess, or the person's word)
        self.btn_kind = ttk.Menubutton(self._pc_btns, text="Page type: Automatic", padding=(8, 2))   # (v0.37.2: in THIS PAGE)
        self._kind_menu = tk.Menu(self.btn_kind, tearoff=0)
        for _k, _lab in cc.PAGE_KINDS.items():
            self._kind_menu.add_radiobutton(label=_lab, value=_k, variable=self._kind_var, command=lambda k=_k: self.set_page_kind(k))
            self._page_kind_menu.add_radiobutton(label=_lab, value=_k, variable=self._kind_var, command=lambda k=_k: self.set_page_kind(k))
        self.btn_kind.configure(menu=self._kind_menu)
        self.btn_kind.grid(row=0, column=0, sticky="w", padx=(0, 4))
        hover_text(self.btn_kind, lambda s: self.status.configure(text=s), "What kind of page this is. Automatic lets the program decide; choose another to tell it (this page only).", tip=True)
        zoom.pack(side="right", padx=(0, 12))                                  # not over the picture
        self.btn_all = ttk.Button(g_book, text=CLEAN_ALL_TEXT, command=self.clean_all_remaining, style="Book.TButton")   # v0.36.92: the main button
        #                                                                         (v0.37.36: blue - only Push to Completed is green)
        self.btn_clean_issue = ttk.Button(g_book, text=CLEAN_ISSUE_TEXT, command=self.clean_issue)      # v0.37.52: shown when 2 or more issues are open
        self.btn_final = ttk.Button(self._spare, text=FINAL_TEXT, command=self.finalize)      # (v0.36.94: in the ... menu)
        self.var_auto = tk.BooleanVar(value=False)                               # off at every start
        self.btn_auto = ttk.Checkbutton(self._spare, text=FINAL_AUTO_TEXT, variable=self.var_auto)
        self.btn_conv_all = ttk.Checkbutton(g_book, text=CONV_ALL_TEXT, variable=self.var_conv_all, command=self.toggle_conv_issue, style="Toolbutton",
                                            padding=(10, 4))                 # v0.37.0: 'Add the select all to convert back to an action button' (on the TO DO belt)
        self.btn_conv_every = ttk.Checkbutton(g_book, text=CONV_ALL_TEXT, variable=self.var_conv_every, command=self.toggle_conv_every,
                                              style="Toolbutton", padding=(10, 4))   # v0.37.12 ('a Convert All option to convert everything in the entire queue')
        hover_text(self.btn_conv_every, lambda s: self.status.configure(text=s),
                   "Convert all: every page still waiting, in every issue open, is saved as the original (only the file type changes). Pages already cleaned or converted are left alone.", tip=True)
        self._pack_book()
        for b_, t_ in ((self.btn_start, "Next unsaved: go to the next page not saved yet (it is cleaned for you to look at). Enter saves the page on screen and goes on."),
                       (self.btn_all, "Clean all: the Convert only pages are saved first, then every other page not saved yet is cleaned and saved, in every book open, without stopping (Stop processing stops it)."),
                       (self.btn_clean_issue, "Clean issue: clean and save every page of the issue on screen that is not saved yet. The other issues wait. On a converted issue it asks first."),
                       (self.btn_final, "Save unsaved pages: save every page that is cleaned (or ticked Convert only) but not in the output folder as it is now."),
                       (self.btn_auto, "Finalize when done: save by itself as soon as Process images has finished."),
                       (self.btn_conv_all, "Convert: every page still waiting here is saved as the original; nothing is cleaned. When all are done already it asks before changing any."),
                       (self.btn_more, "More: before / after sheet of all pages (A), keep all as originals, save unsaved pages, start over."),
                       (self.btn_pause, "Pause: stop after the page being cleaned. Resume carries on where it stopped."),
                       (self.btn_stop, "Stop: end the run. Pages already saved stay saved; Clean all carries on later.")):
            hover_text(b_, lambda s: self.status.configure(text=s), t_, tip=True)
        self.btn_sheet = ttk.Button(self._spare, text=SHEET_BUTTON_TEXT, command=self.open_contact_sheet)       # (v0.36.94: in the ... menu, key A)
        hover_text(self.btn_sheet, lambda s: self.status.configure(text=s), SHEET_BUTTON_TIP, tip=True)
        self.status = ttk.Label(self, text=ZOOM_HINT,
                                anchor="w", padding=(8, 2), foreground=MUTED)
        self.status.pack(fill="x", side="bottom")
        # v0.37.2 (design review: 'with a tool open the step list disappears off the bottom'): the status line, the step list and the line above it are
        # packed from the bottom BEFORE the line of pictures, so they keep their height; a tall FIX TOOLS card squeezes the belts instead
        self.status.pack_configure(before=self._line)
        self._divider.configure(height=0, bg=BG)                       # (v0.37.6: not shown - the step list is beside the picture now)

"""Comic Page Cleaner - the step list model (v0.36.46).

Replaces the Gentle - Strong strength slide. Every change the cleaner makes (or the person makes by hand) is a ROW in the Changes
list: a tick box (on / off, nothing is deleted), a name and a value badge. This module is the pure-Python model behind that list
(no tkinter, no image code), so it can be tested without a window:

  PipelineStep        one row: (id, tool_id, category, label, order_rank, enabled, params)
  RestorationSession  the controller of one page: select_or_add_tool, toggle_step, tune_step, set_crop_rect, active_pipeline,
                      plus overrides() = the cleaner Options this page's rows ask for, and edit flags for the hand-edit boxes.

How a row maps onto the cleaner (the engine and its step order are NOT changed - `order_rank` only orders the list and decides which
Options are passed in):
  * 0 % is "off / bypassed", the row's DEFAULT % is EXACTLY today's production value (no interpolation at that point: the stored
    Options value itself, so a page nobody touches is cleaned bit for bit as before), 100 % is the strongest setting that was tested safe.
  * Rows whose engine setting is already at its ceiling (Paper Tone, Tint & Highlights, Shadow Depth, Balloon Fill) stop at the default:
    `ceiling_pct` == `default_pct`, and "+" is greyed there. They do NOT pretend the default is 100 %.
  * Hand-edit boxes (the 15 toolbar tools) stay many-per-page in `job.edits`. A row owns the boxes of its edit kinds (KIND_TO_ROW). Switching
    a row off sets `enabled` False on its boxes (they stay, with their tuned strength); tuning follows ONE rule (tune_step):
      1. a selected box of that row that has a strength (Strengthen / Recover colour) is tuned;
      2. otherwise a row with an engine setting scales that setting (the boxes are left as they are);
      3. otherwise (box-only rows) the most recent box that has a strength is tuned; with none, nothing changes and the message says why.
"""
from __future__ import annotations

import copy
import dataclasses
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

STEP_PCT = 10          # one tuning step, in percent
PAD_STEP_PX = 10       # one tuning step of Crop / Trim, in pixels
PAD_LIMIT_PX = 400

# --- the strength of a Strengthen / Recover colour box (the same range the Strength slider has always had)
BOX_MIN, BOX_DEFAULT, BOX_MAX = 0.5, 1.5, 2.5

# --- "strongest safe" values (100 %) of the rows that have headroom. Found by running the 32 golden + 4 regression pages at these values (the
# first 7 pages one setting at a time, the other 29 with all four together as a harder test): the fidelity guard never tripped and no page
# lost its content (output sizes differ by 2-3 px at most, from the centre-trim). A row without a value here has no stronger safe setting.
INK_K_MAX = 2.0
INK_RELAX_MAX = 1.0
RESTORE_MAX = 1.5
LETTERING_MAX = 1.5
DENOISE_MAX = 1.5      # the old 'Strong' strength
DEBLUR_MAX = 1.5
LIGHT_MAX = 1.3

# --- the 20 automatic steps with their "off" Options (moved here from the window code; the window uses these tables)
AUTO_STEPS = (
    ("deskew", "Straighten the page", {"deskew": False}),
    ("fix_frame", "Trim black scan edges, fill slide-mount wedges, rebuild torn / dark page sides as paper", {"fix_frame": False}),
    ("crop_cover", "Trim the cover's edges (pale strip, thin line, dark edging)", {"crop_cover": False}),
    ("color", "Fix yellowing, toning and stains on the paper", {"color": False}),
    ("edge_paper", "Clean stain on the page margin and edges (blank paper)", {"edge_paper": False}),
    ("ink_fix", "Remove stain that starts at the page edge (also over art)", {"ink_fix": False, "edge_ink_fix": False}),
    ("consistency", "Match paper colour to the other pages", {"consistency": False}),
    ("levels", "Auto lighting (shadows, brightness, contrast)", {"levels": False}),
    ("denoise", "Reduce noise", {"denoise": 0.0}),
    ("deblur", "Sharpen / deblur", {"deblur": 0.0}),
    ("lettering", "Make lettering readable (sharpen blurred, thin bled, darken faint)", {"lettering": 0.0}),
    ("restore_colour", "Strengthen printed colour that cleaning faded (flesh, sky...)", {"restore_colour": 0.0}),
    ("palette", "Newsstand colour (printed colour toward the Golden Age comic inks)", {"palette": 0.0}),
    ("black_anchor", "Black set from lettering and balloon outlines (deeper, consistent colour)", {"black_anchor": 0.0}),
    ("deep_black", "Deep black ink (large black areas such as notes, shadows, hair)", {"deep_black": 0.0}),
    ("enrich", "Enrich printed colour (vibrance)", {"vibrance": 0.0}),
    ("paper_tone", "Cream newsprint paper on vintage pages (#F2EBD9, not white)", {"paper_tone": 0.0}),
    ("remove_smudges", "Paint out grey smudges beside the art and smears in white word balloons", {"remove_smudges": False}),
    ("blend_colour", "Blend colour inside outlined areas (ageing blotches, a face paler on one side)", {"blend_colour": 0.0}),
    ("centre_art", "Centre the art on older pages (equal empty paper each side; only trims, never adds)", {"centre_art": False}),
)

OPTIONAL_STEPS = (("thin_text", "Thin blobby lettering (heavy small text)", 0.4),
                  ("crease_fix", "Blend away a fold across a page corner (blank paper only)", 1.0),
                  ("stain_spot", "Blend away a small isolated blotch on skin", 1.0),
                  ("cool_fringe", "Ease the blue cast on line fringes and halftone greys", 1.0))

AUTO_KEYS = [k for k, _, _ in AUTO_STEPS]
AUTO_OFF = {k: off for k, _, off in AUTO_STEPS}
AUTO_LABEL = {k: lab for k, lab, _ in AUTO_STEPS}
OPT_KEYS = [k for k, _, _ in OPTIONAL_STEPS]
OPT_ON = {k: on for k, _, on in OPTIONAL_STEPS}
OPT_LABEL = {k: lab for k, lab, _ in OPTIONAL_STEPS}

# the Options defaults the curves anchor on when no Options object is given (a test checks them against comic_cleaner.Options())
FALLBACK_CANON = {"paper_tone": 1.0, "color_strength": 1.0, "edge_paper": True, "edge_ink_fix": True, "ink_fix": False, "ink_k": 1.0,
                  "ink_relax": 0.0, "smudge_mix": 1.0, "restore_colour": 1.0, "palette": 1.0, "deep_black": 1.0, "black_anchor": 1.0,
                  "vibrance": 0.7, "blend_colour": 1.0, "lettering": 1.0, "denoise": 1.0, "deblur": 1.0, "light_strength": 1.0}


@dataclass(frozen=True)
class FieldCurve:
    """One Options field driven by a row. `off` = value at 0 %; value at the row's default % = the page's own Options value (exact);
    `top` = value at 100 % (None = the default itself: a ceiling). `switch` = the automatic-step key whose tick box also controls it."""
    name: str
    off: object
    top: object = None
    kind: str = "float"          # "float" | "bool"
    switch: Optional[str] = None


@dataclass(frozen=True)
class Slot:
    tool_id: str
    category: str                # shape | page | lettering | colour | auto
    label: str
    order_rank: int
    default_pct: int
    ceiling_pct: int
    fields: Tuple[FieldCurve, ...] = ()
    switches: Tuple[str, ...] = ()       # automatic-step keys whose tick boxes are mirrored by this row
    help: str = ""
    listed: str = "main"                 # main | group


SLOTS: Tuple[Slot, ...] = (
    Slot("shape_1", "shape", "Crop / Trim", 0, 0, 100, help="A strip trimmed off the page with the Trim / rotate window. The badge is the margin added back (+10 px steps) or 'No box'."),
    Slot("page_1", "page", "Paper Tone", 10, 50, 50, (FieldCurve("paper_tone", 0.0, switch="paper_tone"),), ("paper_tone",),
         "Vintage paper ends as cream newsprint #F2EBD9 instead of white. The setting is already at its full strength, so it can only be lowered."),
    Slot("page_2", "page", "Stain & Foxing", 20, 40, 100,
         (FieldCurve("color_strength", 0.0), FieldCurve("edge_paper", False, kind="bool", switch="edge_paper"),
          FieldCurve("edge_ink_fix", False, kind="bool", switch="ink_fix"), FieldCurve("ink_k", 1.0, INK_K_MAX), FieldCurve("ink_relax", 0.0, INK_RELAX_MAX)),
         ("edge_paper", "ink_fix"), "Paper yellowing, foxing and stain on the paper and at the page edges, and your Fix stain (X) and Tape smudge (G) boxes."),
    Slot("lettering_1", "lettering", "Balloon & Box Fill", 40, 50, 50, (FieldCurve("smudge_mix", 0.0),), ("remove_smudges",),
         "Grey smears in white word balloons and dotted smudges beside the art are painted out (one step), and your Clean text (T) boxes. Already at full strength."),
    Slot("colour_4", "colour", "Halftone Dots", 45, 20, 20, (), (), "Your Fill white dots (H) boxes. It has no strength: switch it on or off, or take a box off."),
    Slot("colour_1", "colour", "Color & Fade", 50, 50, 100, (FieldCurve("restore_colour", 0.0, RESTORE_MAX, switch="restore_colour"),), ("restore_colour",),
         "Printed colour that cleaning faded is put back, and your Strengthen colour (C) and Recover faded colour (E) boxes (each box has its own strength)."),
    Slot("colour_2", "colour", "Tint & Highlights", 52, 40, 40, (FieldCurve("palette", 0.0, switch="palette"),), ("palette",),
         "Newsstand colour: printed colour is moved toward the Golden Age comic inks. Already at full strength, so it can only be lowered."),
    Slot("colour_3", "colour", "Shadow Depth", 54, 40, 40,
         (FieldCurve("deep_black", 0.0, switch="deep_black"), FieldCurve("black_anchor", 0.0, switch="black_anchor")), ("deep_black", "black_anchor"),
         "Black ink: set from the lettering and made a deep neutral black, and your Set true black (P) and Keep colour (N) boxes. Already at full strength."),
    Slot("colour_5", "colour", "Spot Color", 56, 50, 100,
         (FieldCurve("vibrance", 0.0, 1.0, switch="enrich"), FieldCurve("blend_colour", 0.0, switch="blend_colour")), ("enrich", "blend_colour"),
         "Printed colour is enriched and the colour inside each outlined area is evened out. No toolbar button."),
    Slot("lettering_2", "lettering", "Ink & Lettering", 60, 45, 100, (FieldCurve("lettering", 0.0, LETTERING_MAX, switch="lettering"),), ("lettering",),
         "Lettering made readable (sharpen if blurred, thin if bled, darken if faint), and your Redraw lettering (W) boxes."),
    # strength of three automatic steps that the old Gentle - Strong slide moved: they live in the collapsed 'Other automatic steps' group
    Slot("auto_denoise", "auto", "Reduce noise", 100, 50, 100, (FieldCurve("denoise", 0.0, DENOISE_MAX, switch="denoise"),), ("denoise",), listed="group"),
    Slot("auto_deblur", "auto", "Sharpen / deblur", 101, 50, 100, (FieldCurve("deblur", 0.0, DEBLUR_MAX, switch="deblur"),), ("deblur",), listed="group"),
    Slot("auto_light", "auto", "Auto lighting", 102, 50, 100, (FieldCurve("light_strength", 0.0, LIGHT_MAX, switch="levels"),), ("levels",), listed="group"),
)


def _has_headroom(s: "Slot") -> bool:
    """True when some field of the row can really be raised above its default (a stronger setting was found safe)."""
    return any(fc.kind == "float" and fc.top is not None and fc.top != FALLBACK_CANON.get(fc.name) for fc in s.fields)


# a row whose settings have no stronger safe value stops at its default, whatever the table says: "+" is greyed there
SLOTS = tuple(dataclasses.replace(s, ceiling_pct=(s.ceiling_pct if (not s.fields or _has_headroom(s)) else s.default_pct)) for s in SLOTS)
SLOT = {s.tool_id: s for s in SLOTS}
MAIN_IDS = [s.tool_id for s in sorted(SLOTS, key=lambda s: s.order_rank) if s.listed == "main"]
SWITCH_OWNER = {}                   # automatic-step key -> the slot that mirrors it
for _s in SLOTS:
    for _k in _s.switches:
        SWITCH_OWNER[_k] = _s.tool_id

# --- the 15 toolbar tools: which row each belongs to ('specks', 'repair', 'keep', 'pencil', 'eraser' have no row: they work as before)
TOOL_ROW = {"fix": "page_2", "tape": "page_2", "text": "lettering_1", "redraw": "lettering_2", "colour": "colour_1", "recover": "colour_1",
            "keepcol": "colour_3", "black": "colour_3", "dots": "colour_4", "trim": "shape_1"}
TOOL_KINDS = {"fix": ("fix",), "tape": ("tape",), "text": ("text",), "redraw": ("redraw",), "colour": ("colour",), "recover": ("recover",),
              "keepcol": ("keepcol",), "black": ("setblack",), "dots": ("whitedots",), "trim": ("trim",), "specks": ("specks", "spots"),
              "repair": ("repair",), "keep": ("keep",), "pencil": ("pencil",), "eraser": ("eraser",), "tone": ("tone",),
              "pen": ("pen",), "tint": ("untint",)}
KIND_TO_ROW = {}
for _t, _ks in TOOL_KINDS.items():
    for _k in _ks:
        if _t in TOOL_ROW:
            KIND_TO_ROW[_k] = TOOL_ROW[_t]
STRENGTH_KINDS = ("colour", "recover")          # the edit kinds that carry a `strength`


# ----------------------------------------------------------------------------------------------------------------------------------
# curves
# ----------------------------------------------------------------------------------------------------------------------------------
def curve_value(fc: FieldCurve, pct: float, default_pct: float, anchor):
    """Value of one field at `pct` %: off at 0, EXACTLY `anchor` (the page's own Options value) at the default %, `top` at 100 %.
    Linear in between. Bool fields are off at 0 and the anchor everywhere else (above the default: `top` when given)."""
    top = anchor if fc.top is None else fc.top
    if fc.kind == "bool":
        if pct <= 0:
            return fc.off
        return anchor if (pct <= default_pct or fc.top is None) else top
    if pct <= 0:
        return fc.off
    if pct == default_pct:
        return anchor
    if pct < default_pct:
        return round(fc.off + (anchor - fc.off) * (pct / float(default_pct)), 4)
    if default_pct >= 100 or top == anchor:
        return anchor
    return round(anchor + (top - anchor) * ((pct - default_pct) / (100.0 - default_pct)), 4)


def box_strength(pct: float, default_pct: float = 50.0):
    """Strength of a Strengthen / Recover box at `pct` %: None (the box is off) at 0, 0.5 at 10, 1.5 at the default %, 2.5 at 100 %."""
    if pct <= 0:
        return None
    if pct <= 10:
        return BOX_MIN
    if pct <= default_pct:
        return round(BOX_MIN + (BOX_DEFAULT - BOX_MIN) * (pct - 10.0) / max(default_pct - 10.0, 1e-6), 3) if pct < default_pct else BOX_DEFAULT
    return round(BOX_DEFAULT + (BOX_MAX - BOX_DEFAULT) * (pct - default_pct) / max(100.0 - default_pct, 1e-6), 3)


def box_pct(strength: float, default_pct: float = 50.0) -> int:
    """The percent that shows for a box with this strength (the inverse of box_strength)."""
    s = min(max(float(strength), BOX_MIN), BOX_MAX)
    if s <= BOX_DEFAULT:
        return int(round(10.0 + (s - BOX_MIN) / (BOX_DEFAULT - BOX_MIN) * (default_pct - 10.0)))
    return int(round(default_pct + (s - BOX_DEFAULT) / (BOX_MAX - BOX_DEFAULT) * (100.0 - default_pct)))


def trim_effective(e: dict, size: Tuple[int, int]):
    """A trim edit with its `pad` (margin_pad_px) applied: the strip taken off each side is `pad` pixels smaller (pad < 0 = larger), never
    below 0 and never past what the cleaner allows (40 % across). `size` = (width, height) of the page the trim is made on. Returns the
    edit to apply (without 'pad'), or None when nothing is left to cut (the page is left as it is)."""
    W, H = size
    fr = list(e.get("frac", (0, 0, 0, 0)))
    pad = int(e.get("pad", 0) or 0)
    dims = (W, H, W, H)
    out = []
    for v, d in zip(fr, dims):
        if float(v) < 0:                                      # v0.37.29: a side that ADDS paper is left as asked (the margin only moves cuts)
            out.append(float(v))
            continue
        px = float(v) * d - pad
        out.append(max(0.0, px) / float(d))
    for i, j in ((0, 2), (1, 3)):                          # (only the cut sides count towards the 40 %)
        cs = max(out[i], 0.0) + max(out[j], 0.0)
        if cs > 0.4:
            k = 0.4 / cs
            out[i], out[j] = (out[i] * k if out[i] > 0 else out[i]), (out[j] * k if out[j] > 0 else out[j])
    if not any(round(v * d) for v, d in zip(out, dims)):
        return None
    ne = {k: v for k, v in e.items() if k not in ("pad", "enabled", "id")}
    ne["frac"] = tuple(round(v, 6) for v in out)
    return ne


def rect_from_frac(frac, size):
    """The kept rectangle [x, y, w, h] (pixels of the page before the trim) of a trim edit."""
    W, H = size
    l, t, r, b = (float(v) for v in frac)
    x, y = int(round(l * W)), int(round(t * H))
    return [x, y, max(1, int(round(W - r * W)) - x), max(1, int(round(H - b * H)) - y)]


def frac_from_rect(rect, size):
    """(left, top, right, bottom) shares for a kept rectangle [x, y, w, h], clamped to the page (never more than 40 % across, never less than 64 px)."""
    W, H = size
    x, y, w, h = (float(v) for v in rect)
    x0, y0 = min(max(x, 0.0), W - 64.0), min(max(y, 0.0), H - 64.0)
    x1, y1 = min(max(x + w, x0 + 64.0), W), min(max(y + h, y0 + 64.0), H)
    fr = [x0 / W, y0 / H, (W - x1) / W, (H - y1) / H]
    if fr[0] + fr[2] > 0.4:
        k = 0.4 / (fr[0] + fr[2]); fr[0] *= k; fr[2] *= k
    if fr[1] + fr[3] > 0.4:
        k = 0.4 / (fr[1] + fr[3]); fr[1] *= k; fr[3] *= k
    return tuple(round(v, 6) for v in fr)


# ----------------------------------------------------------------------------------------------------------------------------------
# the model
# ----------------------------------------------------------------------------------------------------------------------------------
@dataclass
class PipelineStep:
    id: str
    tool_id: str
    category: str
    label: str
    order_rank: int
    enabled: bool = True
    params: dict = field(default_factory=dict)


@dataclass
class TuneResult:
    changed: bool = False
    target: str = ""             # "engine" | "box" | "pad" | ""
    step_id: str = ""
    edit_id: str = ""
    pct: Optional[int] = None
    message: str = ""
    at_limit: bool = False


def _num(v, default):
    try:
        v = float(v)
    except Exception:
        return default
    return v if v == v else default


class RestorationSession:
    """The step list of ONE page. `edits` is a function returning the page's hand-edit list (job.edits, which stays the only store of boxes)."""

    def __init__(self, edits: Optional[Callable[[], list]] = None, canon: Optional[dict] = None):
        self._edits = edits or (lambda: [])
        self.canon = dict(FALLBACK_CANON, **(canon or {}))
        self.steps: Dict[str, PipelineStep] = {}      # rows that exist (created by a tool, or touched); engine rows are listed by `visible`
        self.switch: Dict[str, bool] = {}             # automatic-step key -> on / off, only for keys the person changed
        self.force: set = set()                       # v0.36.97: automatic steps forced on by hand (run even where the cleaner thinks the page does not need them)
        self.selected_step_id: Optional[str] = None
        self.selected_edit_id: Optional[str] = None
        self.active_tool_id: Optional[str] = None
        self.next_edit = 1
        self.page_size: Optional[Tuple[int, int]] = None
        self.external: Dict[str, object] = {}         # page-only options chosen in a dialog (Enrich colour for this page, wider colour reach): kept, never recomputed

    # ---- rows
    def _step(self, tool_id: str, create: bool = True) -> Optional[PipelineStep]:
        st = self.steps.get(tool_id)
        if st is None and create and tool_id in SLOT:
            s = SLOT[tool_id]
            st = PipelineStep("step_" + tool_id, tool_id, s.category, s.label, s.order_rank, True,
                              {"intensity": s.default_pct, "margin_pad_px": 0, "rect": None})
            self.steps[tool_id] = st
        return st

    def step_by_id(self, step_id: str) -> Optional[PipelineStep]:
        for st in self.steps.values():
            if st.id == step_id:
                return st
        if step_id and step_id.startswith("step_") and step_id[5:] in SLOT:
            return self._step(step_id[5:])
        return None

    def ensure_ids(self) -> None:
        """Give every hand edit an `id` (kept in the saved edits) so a box can be selected. The newest box that had none becomes the selected
        one (and its row the selected row): tuning then works on the box that was just made."""
        used = {e.get("id") for e in self._edits() if e.get("id")}
        fresh = []
        for e in self._edits():
            if not e.get("id"):
                while "e%d" % self.next_edit in used:
                    self.next_edit += 1
                e["id"] = "e%d" % self.next_edit
                used.add(e["id"])
                self.next_edit += 1
                fresh.append(e)
        if fresh:
            last = fresh[-1]
            self.selected_edit_id = last["id"]
            row = KIND_TO_ROW.get(last.get("kind"))
            if row:
                self.selected_step_id = self._step(row).id

    def edits_of(self, tool_id: str) -> List[dict]:
        return [e for e in self._edits() if KIND_TO_ROW.get(e.get("kind")) == tool_id]

    @staticmethod
    def edit_on(e: dict) -> bool:
        return e.get("enabled", True) is not False

    # ---- switches (the automatic-step tick boxes; a row mirrors the ones it owns)
    def switch_on(self, key: str, base=None) -> bool:
        if key in self.switch:
            return bool(self.switch[key])
        if key in OPT_ON:
            return _num(getattr(base, key, 0.0), 0.0) > 0 if base is not None else False
        return True

    def set_switch(self, key: str, on: bool) -> None:
        self.switch[key] = bool(on)
        if not on:
            self.force.discard(key)

    def set_force(self, key: str, on: bool) -> None:
        """v0.36.97 ('I want to be able to choose to override it if I am not happy with the cleaning'): force an automatic step on for this page (it runs
        even where its own check finds the page does not need it), or back to automatic (the cleaner decides again)."""
        if key not in AUTO_OFF:
            return
        if on:
            self.force.add(key)
            self.switch[key] = True
        else:
            self.force.discard(key)
            self.switch.pop(key, None)

    def row_state(self, tool_id: str, base=None) -> Tuple[bool, bool]:
        """(active, partial): a row is active when anything in it is on (an engine switch or a box); partial when only some of it is."""
        s = SLOT[tool_id]
        parts = [self.switch_on(k, base) for k in s.switches] + [self.edit_on(e) for e in self.edits_of(tool_id)]
        if not parts:
            st = self.steps.get(tool_id)
            return (bool(st.enabled) if st else True), False
        return any(parts), any(parts) and not all(parts)

    def _sync_enabled(self, tool_id: str, base=None) -> None:
        st = self._step(tool_id)
        st.enabled = self.row_state(tool_id, base)[0]

    # ---- the user's API
    def select_or_add_tool(self, tool_id: str, base=None) -> Optional[PipelineStep]:
        """A toolbar button was pressed. `tool_id` is a row id (page_2 ...) or a toolbar key (fix, text, recover ...). The row is created if
        absent, switched back on if it was off, and selected. Returns it (None for the tools that have no row: they just become the
        active tool)."""
        tid = TOOL_ROW.get(tool_id, tool_id)
        self.active_tool_id = tool_id
        if tid not in SLOT or SLOT[tid].listed != "main":
            self.selected_step_id = None
            return None
        st = self._step(tid)
        if not self.row_state(tid, base)[0] or (st.params.get("intensity", 1) <= 0 and SLOT[tid].fields):
            self._set_row(tid, True, base)
            if st.params.get("intensity", 1) <= 0:
                st.params["intensity"] = SLOT[tid].default_pct
        self.selected_step_id = st.id
        self.selected_edit_id = None
        return st

    def _set_row(self, tool_id: str, on: bool, base=None) -> None:
        s = SLOT[tool_id]
        st = self._step(tool_id)
        for k in s.switches:
            self.set_switch(k, on)
        for e in self.edits_of(tool_id):
            if on:
                e.pop("enabled", None)
            else:
                e["enabled"] = False
        st.enabled = bool(on)

    def toggle_step(self, step_id: str, base=None) -> Optional[bool]:
        """Switch a row on or off. Nothing is deleted: its boxes and tuned values stay. Returns the new state (None for an unknown row)."""
        st = self.step_by_id(step_id)
        if st is None:
            return None
        active, _partial = self.row_state(st.tool_id, base)
        self._set_row(st.tool_id, not active, base)
        if not active and st.params.get("intensity", 1) <= 0 and SLOT[st.tool_id].fields:
            st.params["intensity"] = SLOT[st.tool_id].default_pct
        self.selected_step_id = st.id
        return not active

    def toggle_edit(self, edit_id: str, base=None) -> Optional[bool]:
        """Switch one box on or off."""
        for e in self._edits():
            if e.get("id") == edit_id:
                if self.edit_on(e):
                    e["enabled"] = False
                else:
                    e.pop("enabled", None)
                row = KIND_TO_ROW.get(e.get("kind"))
                if row:
                    self._sync_enabled(row, base)
                    self.selected_step_id = self._step(row).id
                self.selected_edit_id = edit_id
                return self.edit_on(e)
        return None

    def select_step(self, step_id: Optional[str]) -> None:
        self.selected_step_id = step_id
        self.selected_edit_id = None

    def select_edit(self, edit_id: Optional[str]) -> None:
        self.selected_edit_id = edit_id
        for e in self._edits():
            if e.get("id") == edit_id and KIND_TO_ROW.get(e.get("kind")):
                self.selected_step_id = self._step(KIND_TO_ROW[e["kind"]]).id

    def set_crop_rect(self, rect, size: Optional[Tuple[int, int]] = None):
        """Record the kept rectangle [x, y, w, h] of Crop / Trim, clamped to the page. Returns (left, top, right, bottom) shares for the trim edit."""
        size = size or self.page_size
        if not size:
            raise ValueError("page size unknown")
        fr = frac_from_rect(rect, size)
        st = self._step("shape_1")
        st.params["rect"] = rect_from_frac(fr, size)
        st.enabled = True
        self.selected_step_id = st.id
        return fr

    # ---- tuning
    def _recent_box(self, tool_id: str, strength_only: bool) -> Optional[dict]:
        for e in reversed(self.edits_of(tool_id)):
            if not strength_only or e.get("kind") in STRENGTH_KINDS:
                return e
        return None

    def tune_step(self, direction: int, step_id: Optional[str] = None, base=None, prefer_box: bool = False) -> TuneResult:
        """One tuning step: direction +1 / -1 (10 % or 10 px). The rule is in the module doc. `prefer_box` (a toolbar icon of a box tool)
        tunes the most recent box of the row first."""
        d = 1 if direction > 0 else -1
        st = self.step_by_id(step_id or self.selected_step_id or "")
        if st is None:
            return TuneResult(message="Select a step first.")
        s = SLOT[st.tool_id]
        res = TuneResult(step_id=st.id)
        sel = next((e for e in self.edits_of(st.tool_id) if e.get("id") == self.selected_edit_id and e.get("kind") in STRENGTH_KINDS), None)
        box = sel or (self._recent_box(st.tool_id, True) if (prefer_box or not s.fields) else None)
        if s.tool_id == "shape_1":
            tr = self._recent_box("shape_1", False)
            if tr is None:
                res.message = "Crop / Trim: no box yet. Use the Trim / rotate window first."
                return res
            pad = int(tr.get("pad", 0) or 0)
            new = max(-PAD_LIMIT_PX, min(PAD_LIMIT_PX, pad + d * PAD_STEP_PX))
            res.target, res.edit_id = "pad", tr.get("id", "")
            res.at_limit = new == pad
            if new != pad:
                tr["pad"] = new
                st.params["margin_pad_px"] = new
                res.changed = True
            res.pct = None
            res.message = "Crop / Trim margin %+d px." % new if res.changed else "Crop / Trim margin is at its limit (%+d px)." % pad
            return res
        if box is not None:
            cur = box_pct(box.get("strength", BOX_DEFAULT), s.default_pct) if self.edit_on(box) else 0
            new = max(0, min(100, cur + d * STEP_PCT))
            res.target, res.edit_id = "box", box.get("id", "")
            res.at_limit = new == cur
            if new != cur:
                if new <= 0:
                    box["enabled"] = False
                else:
                    box.pop("enabled", None)
                    box["strength"] = box_strength(new, s.default_pct)
                res.changed = True
                self._sync_enabled(st.tool_id, base)
            res.pct = new
            res.message = "Box strength %d%%." % new if res.changed else "That box is already at %d%%." % cur
            return res
        if s.fields:
            cur = int(st.params.get("intensity", s.default_pct))
            new = max(0, min(s.ceiling_pct, cur + d * STEP_PCT))
            res.target = "engine"
            res.at_limit = new == cur
            if new != cur:
                st.params["intensity"] = new
                res.changed = True
            res.pct = new
            if res.changed:
                res.message = "%s %d%%." % (st.label, new)
            elif d > 0 and cur >= s.ceiling_pct:
                res.message = ("%s is already at its full effect (%d%%): there is nothing stronger." % (st.label, cur)) if s.ceiling_pct < 100 else "%s is at 100%%." % st.label
            else:
                res.message = "%s is off (0%%)." % st.label
            return res
        res.message = "%s has no strength to tune: switch it on or off, or take a box off." % st.label
        return res

    def target_info(self, step_id: Optional[str] = None) -> Optional[dict]:
        """What tune_step would act on right now (for the label beside the - / + buttons): {label, text, can_up, can_down, kind}."""
        st = self.step_by_id(step_id or self.selected_step_id or "")
        if st is None:
            return None
        s = SLOT[st.tool_id]
        if s.tool_id == "shape_1":
            tr = self._recent_box("shape_1", False)
            if tr is None:
                return {"id": st.id, "label": s.label, "text": "No box", "can_up": False, "can_down": False, "kind": ""}
            pad = int(tr.get("pad", 0) or 0)
            return {"id": st.id, "label": "Crop / Trim margin", "text": "%+dpx" % pad if pad else "0px", "can_up": pad < PAD_LIMIT_PX, "can_down": pad > -PAD_LIMIT_PX, "kind": "pad"}
        sel = next((e for e in self.edits_of(st.tool_id) if e.get("id") == self.selected_edit_id and e.get("kind") in STRENGTH_KINDS), None)
        box = sel or (self._recent_box(st.tool_id, True) if not s.fields else None)
        if box is not None:
            cur = box_pct(box.get("strength", BOX_DEFAULT), s.default_pct) if self.edit_on(box) else 0
            return {"id": st.id, "label": "Box (%s)" % box.get("kind"), "text": "%d%%" % cur, "can_up": cur < 100, "can_down": cur > 0, "kind": "box"}
        if s.fields:
            cur = int(st.params.get("intensity", s.default_pct))
            return {"id": st.id, "label": s.label, "text": "%d%%%s" % (cur, " max" if s.ceiling_pct < 100 and cur >= s.ceiling_pct else ""),
                    "can_up": cur < s.ceiling_pct, "can_down": cur > 0, "kind": "engine"}
        return {"id": st.id, "label": s.label, "text": "no strength", "can_up": False, "can_down": False, "kind": ""}

    def reset_all(self) -> bool:
        """'Reset to recommended': every row on at its default %, every box on, no margin; the strength of a box stays (it is the box's own). True if anything changed."""
        before = (dict(self.switch), {t: (st.enabled, st.params.get("intensity")) for t, st in self.steps.items()}, [dict(e) for e in self._edits()],
                  dict(self.external))
        self.switch, self.external = {}, {}
        self.force = set()
        for st in self.steps.values():
            st.params["intensity"] = SLOT[st.tool_id].default_pct
            st.params["margin_pad_px"] = 0
            st.enabled = True
        for e in self._edits():
            for k in ("enabled", "pad", "skipped"):
                e.pop(k, None)
        after = (dict(self.switch), {t: (st.enabled, st.params.get("intensity")) for t, st in self.steps.items()}, [dict(e) for e in self._edits()],
                 dict(self.external))
        return before != after

    def reset_intensity(self, step_id: Optional[str] = None) -> bool:
        """Back to the default % (the page's own Options value). Returns True when it changed."""
        st = self.step_by_id(step_id or self.selected_step_id or "")
        if st is not None and st.tool_id == "shape_1":
            tr = self._recent_box("shape_1", False)
            if tr is None or not tr.get("pad"):
                return False
            tr.pop("pad", None)
            st.params["margin_pad_px"] = 0
            return True
        if st is None or not SLOT[st.tool_id].fields:
            return False
        s = SLOT[st.tool_id]
        was = st.params.get("intensity", s.default_pct)
        st.params["intensity"] = s.default_pct
        return was != s.default_pct

    # ---- what the rows ask of the cleaner
    def anchor(self, fc: FieldCurve, base=None):
        """The row's DEFAULT value of a field: the page's own Options value when it is set, else the production default."""
        v = getattr(base, fc.name, None) if base is not None else None
        if fc.kind == "bool":
            return bool(v) if v is not None else bool(self.canon[fc.name])
        v = _num(v, 0.0) if v is not None else 0.0
        return v if v > 0 else self.canon[fc.name]

    def overrides(self, base=None) -> dict:
        """Options this page asks for on top of the person's own settings. Empty for a page nobody touched: it is cleaned exactly as before."""
        ov: dict = {}
        for key, on in self.switch.items():                          # layer 1: the tick boxes (same overrides the old list wrote)
            if key in AUTO_OFF:
                if not on:
                    ov.update(AUTO_OFF[key])
            elif key in OPT_ON:
                ov[key] = (_num(getattr(base, key, 0.0), 0.0) or OPT_ON[key]) if on else 0.0
        forced = tuple(sorted(k for k in self.force if self.switch_on(k, base)))
        if forced:
            ov["force"] = forced                                     # v0.36.97: steps forced on by hand
        for tid, st in self.steps.items():                           # layer 2: tuned values
            s = SLOT[tid]
            if not s.fields:
                continue
            pct = int(st.params.get("intensity", s.default_pct))
            row_off = bool(s.switches) and not any(self.switch_on(k, base) for k in s.switches)
            for fc in s.fields:
                if fc.name in ov:
                    continue
                if fc.switch is not None and not self.switch_on(fc.switch, base):
                    continue
                anchor = self.anchor(fc, base)
                v = fc.off if (row_off and fc.switch is None) else curve_value(fc, pct, s.default_pct, anchor)
                if v != anchor:
                    ov[fc.name] = v
        ov.update(self.external)                                     # layer 3: what a dialog chose for this page (it wins: it was the latest decision)
        return ov

    def set_external(self, key: str, value=None) -> None:
        """A dialog chose (or, with None, withdrew) one page-only option. The list keeps it, so a later click on a row does not lose it."""
        if value is None:
            self.external.pop(key, None)
        else:
            self.external[key] = value

    def active_pipeline(self, base=None) -> List[PipelineStep]:
        """The enabled rows, in list order (order_rank)."""
        for tid in list(self.steps):
            self._sync_enabled(tid, base)
        return sorted((st for st in self.steps.values() if st.enabled), key=lambda st: st.order_rank)

    # ---- the list as the window shows it
    def visible_ids(self, recommended=(), listed_extra=()) -> List[str]:
        """Row ids shown in the main list: created rows, rows with boxes, and rows whose engine step the cleaner applied on this page."""
        rec = set(recommended)
        out = []
        for tid in MAIN_IDS:
            s = SLOT[tid]
            if tid in self.steps or tid in listed_extra or self.edits_of(tid) or any(k in rec for k in s.switches):
                out.append(tid)
        return out

    def view(self, base=None, recommended=(), applied=None) -> List[dict]:
        """Rows for the window: [{id, tool_id, label, active, partial, badge, tunable, can_up, can_down, selected, help, detail, boxes: [...]}]."""
        self.ensure_ids()
        applied = applied or {}
        rows = []
        for tid in self.visible_ids(recommended):
            s, st = SLOT[tid], self._step(tid)
            active, partial = self.row_state(tid, base)
            st.enabled = active
            pct = int(st.params.get("intensity", s.default_pct))
            boxes = []
            for e in self.edits_of(tid):
                bp = box_pct(e.get("strength", BOX_DEFAULT), s.default_pct) if e.get("kind") in STRENGTH_KINDS else None
                boxes.append({"edit_id": e["id"], "kind": e.get("kind"), "on": self.edit_on(e), "pct": bp, "pad": e.get("pad"),
                              "selected": e["id"] == self.selected_edit_id})
            if tid == "shape_1":
                tr = boxes[-1] if boxes else None
                badge = ("%+dpx" % int(tr["pad"] or 0) if tr["pad"] else "0px") if tr else "No box"
                tunable = bool(tr)
            elif s.fields:
                badge = "%d%%" % pct if pct < s.ceiling_pct or s.ceiling_pct >= 100 else "%d%% max" % pct
                tunable = True
            elif boxes:
                badge = "%d box%s" % (len(boxes), "" if len(boxes) == 1 else "es")
                tunable = False
            else:
                badge, tunable = "No box", False
            rows.append({"id": st.id, "tool_id": tid, "label": s.label, "active": active, "partial": partial, "badge": badge,
                         "tunable": tunable or any(b["pct"] is not None for b in boxes), "pct": pct if s.fields else None,
                         "can_up": bool(s.fields) and pct < s.ceiling_pct or tid == "shape_1" and bool(boxes), "can_down": (bool(s.fields) and pct > 0) or tid == "shape_1" and bool(boxes),
                         "selected": st.id == self.selected_step_id, "help": s.help, "detail": applied.get(tid, ""), "boxes": boxes,
                         "default_pct": s.default_pct, "ceiling_pct": s.ceiling_pct})
        return rows

    def group_view(self, base=None, recommended=(), applied=None) -> List[dict]:
        """The collapsed 'Other automatic steps' group: the 20 automatic steps + the 4 optional extras, each with its tick box state;
        denoise / deblur / auto lighting also carry a tunable percent."""
        applied = applied or {}
        rec = set(recommended)
        rows = []
        tun = {SLOT[t].switches[0]: t for t in ("auto_denoise", "auto_deblur", "auto_light")}
        for key, label, _off in AUTO_STEPS:
            row = {"key": key, "label": label, "on": self.switch_on(key, base), "available": key in rec, "detail": applied.get(key, ""), "forced": key in self.force,
                   "owner": SWITCH_OWNER.get(key) if SWITCH_OWNER.get(key) in MAIN_IDS else None, "tune": None}
            if key in tun:
                s, st = SLOT[tun[key]], self._step(tun[key])
                pct = int(st.params.get("intensity", s.default_pct))
                row["tune"] = {"id": st.id, "pct": pct, "can_up": pct < s.ceiling_pct, "can_down": pct > 0, "default_pct": s.default_pct}
            rows.append(row)
        for key, label, _on in OPTIONAL_STEPS:
            rows.append({"key": key, "label": label, "on": self.switch_on(key, base), "available": True, "detail": "", "owner": None, "tune": None, "optional": True})
        return rows

    def counts(self, base=None, recommended=()) -> Tuple[int, int]:
        """(active, total) rows of the main list: the footer reads 'Changes (active/total)...'."""
        ids = self.visible_ids(recommended)
        return sum(1 for t in ids if self.row_state(t, base)[0]), len(ids)

    # ---- saving
    def to_dict(self) -> dict:
        return {"steps": {t: {"enabled": st.enabled, "params": copy.deepcopy(st.params)} for t, st in self.steps.items()},
                "switch": dict(self.switch), "force": sorted(self.force), "selected": self.selected_step_id, "selected_edit": self.selected_edit_id,
                "tool": self.active_tool_id, "next_edit": self.next_edit, "external": dict(self.external)}

    @classmethod
    def from_dict(cls, d: Optional[dict], edits=None, canon=None) -> "RestorationSession":
        s = cls(edits, canon)
        d = d or {}
        for t, v in (d.get("steps") or {}).items():
            if t in SLOT:
                st = s._step(t)
                st.enabled = bool(v.get("enabled", True))
                st.params.update(v.get("params") or {})
        s.switch = {k: bool(v) for k, v in (d.get("switch") or {}).items() if k in AUTO_OFF or k in OPT_ON}
        s.force = {k for k in (d.get("force") or ()) if k in AUTO_OFF}
        s.selected_step_id, s.selected_edit_id = d.get("selected"), d.get("selected_edit")
        s.active_tool_id = d.get("tool")
        s.next_edit = int(d.get("next_edit", 1) or 1)
        s.external = dict(d.get("external") or {})
        return s

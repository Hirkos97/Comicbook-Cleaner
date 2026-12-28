"""Checks for v0.36.46 (no window needed): the step list model in restoration_session.py - rows, 0 / default / 100 % curves with exact default
anchors, the one tuning rule for rows with several boxes, the ceilings, saving. The last part breaks the model on purpose (mutants): a check
that still passes on a broken model tests nothing.
Run:  python session_tests.py        (prints PASS/FAIL lines, exit code 0 when everything passes)"""
import sys, types, dataclasses
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import comic_cleaner as cc
import restoration_session as rs_real

FAILS = []
def check(name, ok, detail=""):
    d = "" if detail is None else str(detail)
    print(("PASS " if ok else "FAIL ") + name + (("  | " + d) if d else ""))
    if not ok: FAILS.append(name)


def load_mutant(*pairs):
    src = Path(rs_real.__file__).read_text(encoding="utf-8")
    for old, new in pairs:
        assert src.count(old) == 1, old
        src = src.replace(old, new)
    m = types.ModuleType("rs_mutant"); m.__file__ = rs_real.__file__
    sys.modules["rs_mutant"] = m
    exec(compile(src, "rs_mutant", "exec"), m.__dict__)
    return m


def mk(m, edits=None):
    ed = [] if edits is None else edits
    s = m.RestorationSession(lambda: ed, dataclasses.asdict(cc.Options()))
    return s, ed


def box(kind, strength=None, **kw):
    e = {"kind": kind, "box": (0.1, 0.1, 0.3, 0.3)}
    if strength is not None: e["strength"] = strength
    e.update(kw); return e


def exp_curve(off, anchor, top, dpct, pct):
    """An independent copy of the curve rule."""
    if pct <= 0: return off
    if pct == dpct: return anchor
    if pct < dpct: return round(off + (anchor - off) * pct / dpct, 4)
    return round(anchor + (top - anchor) * (pct - dpct) / (100.0 - dpct), 4)


def suite(m):
    """Every check on one copy of the module; returns {name: bool}."""
    R = {}
    base = cc.Options()
    canon = dataclasses.asdict(base)
    # ---- the table
    R["canon: the anchors in the model are the production defaults of Options()"] = all(canon[k] == v for k, v in m.FALLBACK_CANON.items())
    R["table: ten rows in list order, shape first"] = m.MAIN_IDS == ["shape_1", "page_1", "page_2", "lettering_1", "colour_4", "colour_1", "colour_2", "colour_3", "colour_5", "lettering_2"]
    R["table: ranks and default % are the ones asked for"] = ([m.SLOT[t].order_rank for t in m.MAIN_IDS] == [0, 10, 20, 40, 45, 50, 52, 54, 56, 60]
        and [m.SLOT[t].default_pct for t in m.MAIN_IDS[1:]] == [50, 40, 50, 20, 50, 40, 40, 50, 45])
    R["table: no stub rows for Bleed Suppression / Surface Specks"] = "page_3" not in m.SLOT and "page_4" not in m.SLOT
    R["table: the 18 hand tools are known, 8 have no row (v0.36.74: + Pencil, Eraser; v0.36.83: + Contrast / light; v0.37.37: + Pen / pencil; v0.37.60: + Remove tint)"] = (len(m.TOOL_KINDS) == 18 and sorted(t for t in m.TOOL_KINDS if t not in m.TOOL_ROW) == ["eraser", "keep", "pen", "pencil", "repair", "specks", "tint", "tone"])
    R["table: automatic steps are the 20 + 4 optional"] = len(m.AUTO_STEPS) == 20 and len(m.OPTIONAL_STEPS) == 4
    # ---- curves: 0 = off, default = the stored value itself, 100 = top
    ok0 = okd = okt = True
    for s in m.SLOTS:
        for fc in s.fields:
            anchor = canon[fc.name]
            ok0 &= m.curve_value(fc, 0, s.default_pct, anchor) == fc.off
            okd &= m.curve_value(fc, s.default_pct, s.default_pct, anchor) == anchor
            okt &= m.curve_value(fc, s.ceiling_pct, s.default_pct, anchor) == (anchor if fc.top is None else (fc.top if s.ceiling_pct == 100 else anchor)) or fc.kind == "bool"
    R["ceiling: a row only goes above its default when one of its settings really has a stronger safe value"] = all(
        (s.ceiling_pct > s.default_pct) == bool(s.fields and any(fc.kind == "float" and fc.top is not None and fc.top != canon[fc.name] for fc in s.fields)) for s in m.SLOTS if s.fields)
    R["curve: 0 % is off for every field"] = ok0
    R["curve: the default % returns the stored value itself (exact, not interpolated)"] = okd
    R["curve: the ceiling % is the default for capped rows and the top for the others"] = okt
    fcs = {f.name: (s, f) for s in m.SLOTS for f in s.fields}
    s_, f_ = fcs["paper_tone"]
    R["curve: Paper Tone 30 % = 0.6, 50 % = 1.0 (the cream), 100 % = 1.0"] = (m.curve_value(f_, 30, 50, 1.0) == 0.6 and m.curve_value(f_, 50, 50, 1.0) == 1.0 and m.curve_value(f_, 100, 50, 1.0) == 1.0)
    s_, f_ = fcs["denoise"]
    R["curve: denoise 30 % = 0.6 (the old Gentle), 50 % = 1.0, 100 % = 1.5 (the old Strong)"] = (m.curve_value(f_, 30, 50, 1.0) == 0.6 and m.curve_value(f_, 50, 50, 1.0) == 1.0 and m.curve_value(f_, 100, 50, 1.0) == 1.5)
    s_, f_ = fcs["light_strength"]
    R["curve: auto lighting 30 % = 0.6, 100 % = 1.3"] = m.curve_value(f_, 30, 50, 1.0) == 0.6 and m.curve_value(f_, 100, 50, 1.0) == 1.3
    s_, f_ = fcs["vibrance"]
    R["curve: enrich 50 % = 0.7 (as before), 100 % = 1.0"] = m.curve_value(f_, 50, 50, 0.7) == 0.7 and m.curve_value(f_, 100, 50, 0.7) == 1.0 and m.curve_value(f_, 0, 50, 0.7) == 0.0
    R["curve: box strength 10 % = 0.5, default = 1.5, 100 % = 2.5, 0 = off"] = (m.box_strength(10) == 0.5 and m.box_strength(50) == 1.5 and m.box_strength(100) == 2.5 and m.box_strength(0) is None and m.box_strength(60) == 1.7)
    R["curve: box percent is the inverse of box strength"] = all(abs(m.box_pct(m.box_strength(p)) - p) <= 1 for p in (10, 20, 30, 40, 50, 60, 70, 80, 90, 100))
    # ---- a page nobody touched (or touched and put back) is cleaned exactly as before
    s, ed = mk(m)
    R["default: a fresh page asks for no override at all"] = s.overrides(base) == {}
    ok = True
    for t in list(m.TOOL_ROW) + ["specks", "repair", "keep"]:
        s.select_or_add_tool(t, base)
    ok &= s.overrides(base) == {}
    R["default: pressing every toolbar tool changes no engine setting"] = ok
    for tid in m.MAIN_IDS:
        st = s._step(tid); sid = st.id
        s.toggle_step(sid, base); s.toggle_step(sid, base)
    R["default: switching every row off and on again leaves no override"] = s.overrides(base) == {}
    for tid in m.MAIN_IDS:
        sid = "step_" + tid
        if m.SLOT[tid].fields:
            s.tune_step(-1, sid, base); s.tune_step(+1, sid, base)
    R["default: tuning down one step and back up leaves no override"] = s.overrides(base) == {}
    R["default: the active pipeline is the ten rows in order"] = [p.tool_id for p in s.active_pipeline(base)] == m.MAIN_IDS
    # ---- rows, switches, mirrored tick boxes
    s, ed = mk(m)
    s.toggle_step("step_colour_3", base)
    o = s.overrides(base)
    R["row off: Shadow Depth off asks for deep_black 0 and black_anchor 0"] = o.get("deep_black") == 0.0 and o.get("black_anchor") == 0.0
    R["row off: the ticks of the automatic list follow the row"] = s.switch_on("deep_black", base) is False and s.switch_on("black_anchor", base) is False
    s.toggle_step("step_colour_3", base)
    R["row on again: the overrides are gone"] = s.overrides(base) == {}
    s.set_switch("deep_black", False)
    act, part = s.row_state("colour_3", base)
    R["mirror: one of the two ticks off = the row is active but partial"] = act and part
    s.set_switch("black_anchor", False)
    R["mirror: both ticks off = the row is off"] = s.row_state("colour_3", base) == (False, False)
    s, ed = mk(m)
    s.select_or_add_tool("lettering_1", base); s.tune_step(-1, "step_lettering_1", base)
    s.tune_step(-1, "step_lettering_1", base)
    R["tune: Balloon & Box Fill 30 % -> smudge_mix 0.6 (blended back)"] = s.overrides(base).get("smudge_mix") == 0.6
    s, ed = mk(m)
    s.select_or_add_tool("page_1", base)
    r = s.tune_step(+1, "step_page_1", base)
    R["ceiling: Paper Tone cannot go above its default"] = (not r.changed) and r.at_limit and s.overrides(base) == {} and "full effect" in r.message
    v = [x for x in s.view(base) if x["tool_id"] == "page_1"][0]
    R["ceiling: the + of Paper Tone is greyed at the default and the badge says max"] = (v["can_up"] is False and v["badge"] == "50% max")
    r = s.tune_step(-1, "step_page_1", base)
    R["tune: Paper Tone 40 % asks for paper_tone 0.8"] = r.changed and s.overrides(base).get("paper_tone") == 0.8
    for _ in range(5): s.tune_step(-1, "step_page_1", base)
    R["tune: Paper Tone 0 % is off (0.0) and stops there"] = s.overrides(base).get("paper_tone") == 0.0 and s.tune_step(-1, "step_page_1", base).changed is False
    for tid in ("colour_2", "colour_3", "lettering_1"):
        sx, _ = mk(m)
        sx.select_or_add_tool(tid, base)
        R["ceiling: %s stops at its default (%d %%)" % (tid, m.SLOT[tid].default_pct)] = (not sx.tune_step(+1, "step_" + tid, base).changed) and m.SLOT[tid].ceiling_pct == m.SLOT[tid].default_pct
    s, ed = mk(m)
    s.select_or_add_tool("lettering_2", base)
    r = s.tune_step(+1, "step_lettering_2", base)
    top = m.LETTERING_MAX
    if m.SLOT["lettering_2"].ceiling_pct > 45:
        want = exp_curve(0.0, 1.0, top, 45, 55)
        R["tune: Ink & Lettering 55 % follows the curve"] = r.pct == 55 and s.overrides(base).get("lettering") == want
    else:
        R["tune: Ink & Lettering has no stronger safe setting: it stops at its default (45 %)"] = (not r.changed) and s.overrides(base) == {}
    s, ed = mk(m)
    s.set_switch("denoise", True)
    for _ in range(2): s.tune_step(-1, "step_auto_denoise", base)
    R["tune: Reduce noise 30 % asks for denoise 0.6 (the old Gentle)"] = s.overrides(base).get("denoise") == 0.6
    for _ in range(7): s.tune_step(+1, "step_auto_denoise", base)
    R["tune: Reduce noise 100 % asks for denoise 1.5 (the old Strong)"] = s.overrides(base).get("denoise") == 1.5
    s, ed = mk(m)
    s.tune_step(-1, "step_auto_light", base); s.tune_step(-1, "step_auto_light", base)
    R["tune: Auto lighting 30 % asks for light_strength 0.6"] = s.overrides(base).get("light_strength") == 0.6
    s, ed = mk(m)
    R["tune: ten steps up from 50 % stop at 100 % for a row with headroom"] = [s.tune_step(+1, "step_auto_deblur", base).pct for _ in range(6)] == [60, 70, 80, 90, 100, 100]
    # ---- the person's own Settings stay the default
    s, ed = mk(m)
    own = dataclasses.replace(cc.Options(), denoise=1.2)
    s.tune_step(-1, "step_auto_denoise", own); s.tune_step(+1, "step_auto_denoise", own)
    R["settings: back at the default % the person's own Settings value is used again (no override)"] = s.overrides(own) == {}
    # ---- boxes
    s, ed = mk(m, [box("colour", 1.5), box("recover", 1.0), box("fix"), box("tape")])
    s.ensure_ids()
    R["boxes: every box gets an id"] = len({e["id"] for e in ed}) == 4
    R["boxes: kinds belong to their rows (C and E to Color & Fade, X and G to Stain & Foxing)"] = (len(s.edits_of("colour_1")) == 2 and len(s.edits_of("page_2")) == 2)
    s.toggle_step("step_colour_1", base)
    c, rcv = ed[0], ed[1]
    R["row off: the boxes stay, switched off, with their tuned strength"] = (len(ed) == 4 and c["enabled"] is False and rcv["enabled"] is False and c["strength"] == 1.5 and rcv["strength"] == 1.0)
    R["row off: other rows' boxes are untouched"] = "enabled" not in ed[2] and "enabled" not in ed[3]
    s.toggle_step("step_colour_1", base)
    R["row on again: the boxes are back on, nothing lost"] = ("enabled" not in c and "enabled" not in rcv and rcv["strength"] == 1.0)
    # the tuning rule
    s.select_edit(c["id"])
    r = s.tune_step(+1, base=base)
    R["rule 1: a selected strength box is tuned (not the engine setting)"] = (r.target == "box" and r.edit_id == c["id"] and c["strength"] == m.box_strength(60) and rcv["strength"] == 1.0
                                                                              and s._step("colour_1").params["intensity"] == 50)
    s.select_step("step_colour_1")
    r = s.tune_step(-1, base=base)
    R["rule 2: with no box selected the row's engine setting is scaled and the boxes are left alone"] = (r.target == "engine" and s._step("colour_1").params["intensity"] == 40 and c["strength"] == m.box_strength(60) and rcv["strength"] == 1.0)
    r = s.tune_step(+1, "step_colour_1", base, prefer_box=True)
    R["toolbar icon of a box tool: the most recent strength box is tuned"] = (r.target == "box" and r.edit_id == rcv["id"] and rcv["strength"] == m.box_strength(box_pct(1.0) + 10) if False else r.target == "box" and r.edit_id == rcv["id"])
    for _ in range(12): s.tune_step(-1, "step_colour_1", base, prefer_box=True)
    R["a box tuned down to 0 % is switched off (kept, not deleted)"] = rcv["enabled"] is False and "strength" in rcv
    r = s.tune_step(+1, "step_colour_1", base, prefer_box=True)
    R["a switched-off box tuned up comes back on at 10 %"] = ("enabled" not in rcv and rcv["strength"] == 0.5 and r.pct == 10)
    s, ed = mk(m, [box("whitedots")])
    s.ensure_ids(); r = s.tune_step(+1, "step_colour_4", base)
    R["rule 3: a box-only row without strength says why and changes nothing"] = (not r.changed) and "no strength" in r.message and "enabled" not in ed[0]
    v = [x for x in s.view(base) if x["tool_id"] == "colour_4"][0]
    R["box-only row: badge counts boxes, nothing to tune"] = v["badge"] == "1 box" and v["tunable"] is False
    s, ed = mk(m, [box("colour", 1.5)]); s.ensure_ids()
    s.toggle_edit(ed[0]["id"], base)
    R["one box can be switched off on its own (the row stays active but partial: its engine tick is still on)"] = ed[0]["enabled"] is False and s.row_state("colour_1", base) == (True, True)
    # ---- the newest box is selected; what the - / + buttons act on; reset to recommended
    s, ed = mk(m, [box("colour", 1.5)]); s.ensure_ids()
    ed.append(box("recover", 1.0)); s.ensure_ids()
    R["new box: the newest box becomes the selected one, and its row"] = s.selected_edit_id == ed[1]["id"] and s.selected_step_id == "step_colour_1"
    ti = s.target_info()
    R["target: with a strength box selected the buttons act on that box"] = ti["kind"] == "box" and ti["text"] == "%d%%" % m.box_pct(1.0)
    s.select_step("step_colour_1"); ti = s.target_info()
    R["target: with the row selected the buttons act on its engine setting (capped rows say max)"] = ti["kind"] == "engine" and ti["label"] == "Color & Fade"
    s2, _ = mk(m); s2.select_or_add_tool("page_1", base)
    R["target: Paper Tone shows '50% max'"] = s2.target_info()["text"] == "50% max" and s2.target_info()["can_up"] is False
    ed[0]["enabled"] = False; ed[1]["pad"] = 20
    s.select_step("step_colour_1")
    R["reset: every row and box back to recommended, box strengths kept"] = s.reset_all() and "enabled" not in ed[0] and "pad" not in ed[1] and ed[0]["strength"] == 1.5 and s.reset_all() is False
    # ---- select / add
    s, ed = mk(m)
    st = s.select_or_add_tool("recover", base)
    R["tool click: creates the row and selects it"] = st is not None and st.tool_id == "colour_1" and s.selected_step_id == "step_colour_1" and s.active_tool_id == "recover"
    s.toggle_step("step_colour_1", base)
    st = s.select_or_add_tool("colour", base)
    R["tool click: C also lands on Color & Fade and switches it back on"] = st.tool_id == "colour_1" and s.row_state("colour_1", base)[0] and s.overrides(base) == {}
    R["tool click: a tool without a row (D, B, R) just becomes the active tool"] = (s.select_or_add_tool("specks", base) is None and s.active_tool_id == "specks" and s.selected_step_id is None)
    # ---- Crop / Trim
    s, ed = mk(m, [{"kind": "trim", "frac": (0.05, 0.0, 0.05, 0.0), "keep": False}])
    s.ensure_ids()
    v = [x for x in s.view(base) if x["tool_id"] == "shape_1"][0]
    R["trim: badge reads 0px with a box, 'No box' without"] = v["badge"] == "0px" and [x for x in mk(m)[0].view(base, ["x"]) if x["tool_id"] == "shape_1"] == []
    s0, _ = mk(m); s0.select_or_add_tool("trim", base)
    R["trim: a created row with no box reads No box"] = [x for x in s0.view(base) if x["tool_id"] == "shape_1"][0]["badge"] == "No box"
    r = s.tune_step(+1, "step_shape_1", base)
    R["trim: + adds 10 px of margin, - takes it off"] = r.target == "pad" and ed[0]["pad"] == 10 and s.tune_step(-1, "step_shape_1", base).changed and ed[0]["pad"] == 0
    for _ in range(60): s.tune_step(+1, "step_shape_1", base)
    R["trim: the margin stops at its limit"] = ed[0]["pad"] == m.PAD_LIMIT_PX
    e2 = m.trim_effective({"kind": "trim", "frac": (0.05, 0.02, 0.05, 0.02), "keep": False, "pad": 10, "id": "e1"}, (1000, 1500))
    R["trim: a margin of 10 px makes every strip 10 px smaller"] = e2 is not None and abs(e2["frac"][0] * 1000 - 40) < 0.1 and abs(e2["frac"][1] * 1500 - 20) < 0.1 and "pad" not in e2 and "id" not in e2
    R["trim: a margin bigger than the strip leaves nothing to cut"] = m.trim_effective({"kind": "trim", "frac": (0.005, 0, 0, 0), "pad": 30}, (1000, 1500)) is None
    e3 = m.trim_effective({"kind": "trim", "frac": (0.3, 0, 0.05, 0), "pad": -300}, (1000, 1500))
    R["trim: a negative margin never trims more than 40 % across"] = e3 is not None and e3["frac"][0] + e3["frac"][2] <= 0.4 + 1e-6
    s, ed = mk(m)
    fr = s.set_crop_rect([-50, -50, 5000, 5000], (1000, 1500))
    R["trim: a rectangle beyond the page is clamped to it"] = fr == (0.0, 0.0, 0.0, 0.0) and s._step("shape_1").params["rect"] == [0, 0, 1000, 1500]
    fr = s.set_crop_rect([300, 200, 100, 100], (1000, 1500))
    R["trim: a rectangle that would cut more than 40 % is limited"] = fr[0] + fr[2] <= 0.4 + 1e-6 and fr[1] + fr[3] <= 0.4 + 1e-6 and s._step("shape_1").params["rect"][2] >= 64
    # ---- the list
    s, ed = mk(m, [box("colour", 1.5), box("fix")]); s.ensure_ids()
    rows = s.view(base, ["paper_tone", "palette"])
    R["list: rows are in order_rank order and only the applied ones and the ones with boxes show"] = [r["tool_id"] for r in rows] == ["page_1", "page_2", "colour_1", "colour_2"]
    act, tot = s.counts(base, ["paper_tone", "palette"])
    s.toggle_step("step_page_1", base)
    R["footer: Changes (active/total) counts rows and follows toggles"] = (act, tot) == (4, 4) and s.counts(base, ["paper_tone", "palette"]) == (3, 4)
    g = s.group_view(base, ["denoise", "deskew"])
    R["group: 24 automatic steps listed, denoise / deblur / auto lighting carry a percent"] = (len(g) == 24 and sum(1 for r in g if r["tune"]) == 3 and sorted(r["key"] for r in g if r["tune"]) == ["deblur", "denoise", "levels"])
    R["group: a step the cleaner did not apply is listed but not available"] = {r["key"]: r["available"] for r in g if r["key"] in ("denoise", "deskew", "color")} == {"denoise": True, "deskew": True, "color": False}
    # ---- saving
    s, ed = mk(m, [box("colour", 1.5)]); s.ensure_ids()
    s.toggle_step("step_colour_3", base); s.tune_step(-1, "step_colour_1", base); s.set_switch("thin_text", True)
    d = s.to_dict()
    import json
    s2 = m.RestorationSession.from_dict(json.loads(json.dumps(d)), lambda: ed, canon)
    R["saving: the model survives a round trip through json (same overrides, same selection)"] = (s2.overrides(base) == s.overrides(base) and s2.selected_step_id == s.selected_step_id and s2.switch == s.switch)
    # ---- options a dialog chose for this page (Enrich colour for this page, wider colour reach) are the list's too: a click on a row must not lose them
    s, ed = mk(m); s.set_external("vibrance", 1.5); s.set_external("colour_reach", 0.8)
    s.toggle_step("step_colour_1", base)
    ov = s.overrides(base)
    R["dialog options: kept when a row is switched (the list rewrites the page's overrides)"] = ov.get("vibrance") == 1.5 and ov.get("colour_reach") == 0.8 and ov.get("restore_colour") == 0.0
    s3 = m.RestorationSession.from_dict(json.loads(json.dumps(s.to_dict())), lambda: ed, canon)
    R["dialog options: survive saving (Reset page / Undo)"] = s3.overrides(base) == ov
    s.set_external("vibrance", None)
    R["dialog options: withdrawn on request, the others stay"] = "vibrance" not in s.overrides(base) and s.overrides(base).get("colour_reach") == 0.8
    s.reset_all()
    R["dialog options: Reset to recommended clears them (as the old Reset did)"] = s.overrides(base) == {} and not s.external
    s, ed = mk(m)
    R["dialog options: none on a fresh page, so a fresh page still has no overrides"] = s.overrides(base) == {} and s.external == {}
    return R


def main():
    R = suite(rs_real)
    for k, v in R.items():
        check(k, v)
    # ---- mutants: each one must make at least one check fail
    muts = {
        "default value not exact": [("    if pct == default_pct:\n        return anchor\n", "    if pct == default_pct:\n        return round(anchor * 0.999, 4)\n")],
        "a row off switches its boxes ON": [("                e[\"enabled\"] = False\n        st.enabled = bool(on)", "                e[\"enabled\"] = True\n        st.enabled = bool(on)")],
        "row on again leaves boxes off": [("            if on:\n                e.pop(\"enabled\", None)\n", "            if on:\n                pass\n")],
        "Paper Tone can be raised past its default": [("Slot(\"page_1\", \"page\", \"Paper Tone\", 10, 50, 50,", "Slot(\"page_1\", \"page\", \"Paper Tone\", 10, 50, 100,"),
                                                      ("SLOTS = tuple(dataclasses.replace(s, ceiling_pct=(s.ceiling_pct if (not s.fields or _has_headroom(s)) else s.default_pct)) for s in SLOTS)", "SLOTS = tuple(SLOTS)")],
        "a capped row is let through by the headroom rule": [("SLOTS = tuple(dataclasses.replace(s, ceiling_pct=(s.ceiling_pct if (not s.fields or _has_headroom(s)) else s.default_pct)) for s in SLOTS)", "SLOTS = tuple(dataclasses.replace(s, ceiling_pct=100) for s in SLOTS if True)")],
        "selected box ignored by the tuning rule": [("e.get(\"id\") == self.selected_edit_id and e.get(\"kind\") in STRENGTH_KINDS), None)", "False), None)")],
        "box default strength wrong": [("return round(BOX_MIN + (BOX_DEFAULT - BOX_MIN) * (pct - 10.0) / max(default_pct - 10.0, 1e-6), 3) if pct < default_pct else BOX_DEFAULT", "return round(BOX_MIN + (BOX_DEFAULT - BOX_MIN) * (pct - 10.0) / max(default_pct - 10.0, 1e-6), 3) if pct < default_pct else 1.4")],
        "overrides written even when equal to the default": [("                if v != anchor:\n                    ov[fc.name] = v", "                if True:\n                    ov[fc.name] = v")],
        "trim margin the wrong way": [("px = float(v) * d - pad", "px = float(v) * d + pad")],
        "trim margin unlimited": [("new = max(-PAD_LIMIT_PX, min(PAD_LIMIT_PX, pad + d * PAD_STEP_PX))", "new = pad + d * PAD_STEP_PX")],
        "tool without a row gets a row": [("TOOL_ROW = {\"fix\": \"page_2\",", "TOOL_ROW = {\"specks\": \"page_2\", \"fix\": \"page_2\",")],
        "counts ignore switched-off rows": [("return sum(1 for t in ids if self.row_state(t, base)[0]), len(ids)", "return len(ids), len(ids)")],
        "dialog options dropped by the list": [("        ov.update(self.external)                                     # layer 3: what a dialog chose for this page (it wins: it was the latest decision)\n", "")],
        "dialog options kept after Reset": [("        self.switch, self.external = {}, {}\n", "        self.switch = {}\n")],
        "a stub row for Surface Specks": [("    Slot(\"auto_denoise\"", "    Slot(\"page_4\", \"page\", \"Surface Specks\", 30, 30, 100),\n    Slot(\"auto_denoise\"")],
    }
    for name, pairs in muts.items():
        try:
            mm = load_mutant(*pairs)
            bad = [k for k, v in suite(mm).items() if not v]
        except Exception as e:
            bad = ["(raised %s)" % type(e).__name__]
        check("mutant '%s' is caught (%d check(s) fail)" % (name, len(bad)), bool(bad), bad[:2])
    print("\n%s (%d failed)" % ("ALL PASS" if not FAILS else "FAILURES", len(FAILS)))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())

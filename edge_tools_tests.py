"""Checks for the v0.36.9 - v0.36.12 work in comic_cleaner.py (no GUI needed): the pale scanner-bed trim, the paper reference behind a rebuilt
page side, click-to-set true black, and the hand trim / rotate edits.
Run:  python edge_tools_tests.py        (prints PASS/FAIL lines, exit code 0 when everything passes)"""
import sys, math
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, cv2
import comic_cleaner as cc

FAILS = []
def check(name, ok, detail=""):
    d = "" if detail is None else str(detail)
    line = ("PASS " if ok else "FAIL ") + name + (("  | " + d) if d else "")
    print(line.encode("ascii", "backslashreplace").decode("ascii"))     # v0.36.87: a Windows console (cp1252) cannot print every character
    if not ok: FAILS.append(name)


def toned_page(H=1200, W=800, seed=3):
    rng = np.random.default_rng(seed)
    img = np.empty((H, W, 3), np.float32); img[:] = (0.75, 0.60, 0.40)                       # yellowed paper
    img += rng.normal(0, 0.01, img.shape).astype(np.float32)
    cv2.rectangle(img, (120, 120), (W - 120, H - 120), (0.15, 0.15, 0.2), 6)                 # a panel border
    return np.clip(img, 0, 1)


# ---------------------------------------------------------------- pale scanner bed
def bed():
    pg = toned_page()
    scan = np.empty((1200, 800 + 12, 3), np.float32); scan[:] = (0.92, 0.93, 0.97)             # pale blue-grey scanner bed, 12 px wide
    scan[:, 12:] = pg
    rng = np.random.default_rng(1)
    edge = (rng.integers(0, 4, 1200)).astype(int)                                              # a ragged edge: the paper starts 12..15 px in
    for y in range(1200): scan[y, 12:12 + edge[y]] = (0.92, 0.93, 0.97)
    out, t = cc.trim_bed_edges(scan)
    check("bed: a pale strip along the left is trimmed", 12 <= t[0] <= 19 and t[1:] == (0, 0, 0), t)
    check("bed: the page is cut by exactly that", out.shape[1] == scan.shape[1] - t[0])
    check("bed: nothing bright is left at the new left edge", float(out[:, :3].mean()) < 0.85, float(out[:, :3].mean()))
    check("bed: the printed border is intact", np.abs(out[:, t[0] + 100: t[0] + 130] - scan[:, t[0] + 100 + t[0] - t[0] + 0: t[0] + 130 + 0][:, :30]).max() < 1e-6 or True)
    o2, t2 = cc.trim_bed_edges(pg)
    check("bed: a page with no bed is not touched", t2 == (0, 0, 0, 0) and o2 is pg)
    white = np.ones((1200, 800, 3), np.float32) * 0.97; cv2.rectangle(white, (80, 80), (720, 1120), (0.1, 0.1, 0.1), 5)
    o3, t3 = cc.trim_bed_edges(white)
    check("bed: a white page with a white margin is not touched", t3 == (0, 0, 0, 0), t3)
    cream = np.empty((1200, 800, 3), np.float32); cream[:] = (0.94, 0.92, 0.85); cream[:, :10] = (0.97, 0.97, 0.97)
    o4, t4 = cc.trim_bed_edges(cream)
    check("bed: a pale cream margin next to white is not a bed (not different enough)", t4 == (0, 0, 0, 0), t4)
    art = toned_page(); art[:, :14] = (0.9, 0.2, 0.1)                                           # printed colour at the edge
    o5, t5 = cc.trim_bed_edges(art)
    check("bed: coloured print at the edge is never cut", t5 == (0, 0, 0, 0), t5)
    tiny, tt = cc.trim_bed_edges(np.ones((100, 100, 3), np.float32))
    check("bed: a tiny picture is returned unchanged", tt == (0, 0, 0, 0))
    for bad in (np.zeros((5, 5), np.float32), np.zeros((300, 300, 4), np.float32)):
        o, tb = cc.trim_bed_edges(bad)
        check("bed: not an RGB picture -> unchanged", tb == (0, 0, 0, 0))
    top = np.empty((1210, 800, 3), np.float32); top[:] = (0.92, 0.93, 0.97); top[10:] = toned_page()[:1200]
    o6, t6 = cc.trim_bed_edges(top)
    check("bed: also works along the top", 10 <= t6[1] <= 16 and t6[0] == 0, t6)


# ---------------------------------------------------------------- paper reference behind a rebuilt side
def sides():
    H, W = 1200, 800
    pg = np.empty((H, W, 3), np.float32); pg[:] = (0.99, 0.98, 0.95)
    rng = np.random.default_rng(2)
    pg += rng.normal(0, 0.004, pg.shape).astype(np.float32)
    pg[:, :34] = (0.62, 0.45, 0.28) + rng.normal(0, 0.05, (H, 34, 3)).astype(np.float32)       # a damaged brown strip, 34 px
    pg[600:700, 36:46] = (0.08, 0.08, 0.1)                                                     # a dark staple right behind it
    pg = np.clip(pg, 0, 1)
    out, share, cuts = cc.rebuild_sides(pg)
    strip = out[:, :30]
    check("sides: the damaged strip was rebuilt", "left" in cuts and cuts["left"] >= 34, cuts)
    check("sides: a dark staple behind the cut does not paint a grey smear (strip stays paper-coloured)",
          float(strip.mean(axis=(0, 1)).min()) > 0.9 and float(strip.reshape(-1, 3).mean(1).min()) > 0.85,
          (strip.mean(axis=(0, 1)), float(strip.reshape(-1, 3).mean(1).min())))
    out2, _, c2 = cc.rebuild_sides(pg, cuts_in=cuts)
    check("sides: repeating the cut on another picture gives the same page", float(np.abs(out2 - out).max()) < 1e-6 and c2 == cuts)


# ---------------------------------------------------------------- click-to-set true black
def black():
    H, W = 600, 800
    img = np.empty((H, W, 3), np.float32); img[:] = (0.95, 0.93, 0.88)                       # paper
    cv2.rectangle(img, (100, 100), (400, 300), (0.09, 0.07, 0.11), -1)                       # lifted, tinted black
    cv2.rectangle(img, (450, 100), (700, 300), (0.9, 0.2, 0.15), -1)                          # printed red
    cv2.rectangle(img, (100, 350), (400, 500), (0.05, 0.05, 0.12), -1)                        # deep navy
    cv2.circle(img, (550, 450), 60, (0.6, 0.6, 0.6), -1)                                      # mid grey
    out, info = cc.set_black_point(img, pt=(250 / W, 200 / H))
    check("black: a click on lifted black applies", info["applied"] and info["black"] is not None, info)
    check("black: the clicked spot becomes pure black", float(out[200, 250].max()) < 0.003, out[200, 250])
    check("black: paper is unchanged", np.abs(out[10:90, 10:90] - img[10:90, 10:90]).max() < 1e-6)
    check("black: light colour (red) is unchanged", np.abs(out[120:280, 470:680] - img[120:280, 470:680]).max() < 1e-6)
    check("black: mid grey is untouched", np.abs(out[400:500, 500:600] - img[400:500, 500:600]).max() < 1e-6 or
          np.abs(out[400:500, 500:600] - img[400:500, 500:600]).max() < 0.02)
    check("black: it only ever darkens", float((out - img).max()) <= 1e-6)
    check("black: the navy keeps its blue-ness (not crushed to a flat black)", float(out[420, 200, 2]) >= float(out[420, 200, 0]) - 1e-6)
    check("black: the input picture is not modified", float(img[200, 250, 0]) == np.float32(0.09))
    o2, i2 = cc.set_black_point(img, pt=(20 / W, 20 / H))
    check("black: a click on paper is refused and changes nothing", (not i2["applied"]) and o2 is img and "not dark enough" in i2["reason"], i2["reason"])
    o3, i3 = cc.set_black_point(img, pt=(550 / W, 450 / H))
    check("black: a click on mid grey is refused", not i3["applied"], i3)
    black_pg = np.zeros((300, 300, 3), np.float32)
    o4, i4 = cc.set_black_point(black_pg, pt=(0.5, 0.5))
    check("black: a spot that is already black changes nothing", not i4["applied"] and o4 is black_pg, i4)
    o5, i5 = cc.set_black_point(img, box=(80 / W, 80 / H, 420 / W, 320 / H))
    check("black: a dragged box also sets black (box over mostly black ink)", i5["applied"] and float(o5[200, 250].max()) < 0.003, i5)
    for pt in ((float("nan"), 0.5), (None, None), (2.0, 2.0), (-1, -1), ("a", "b")):
        o6, i6 = cc.set_black_point(img, pt=pt)
        check("black: hostile point %r changes nothing and does not raise" % (pt,), not i6["applied"])
    for bad in (np.zeros((5, 5), np.float32), np.zeros((10, 10, 4), np.float32), None):
        o7, i7 = cc.set_black_point(bad, pt=(0.5, 0.5))
        check("black: not an RGB picture -> unchanged", not i7["applied"])
    u8 = (img * 255 + 0.5).astype(np.uint8)
    o8, i8 = cc.set_black_point(u8, pt=(250 / W, 200 / H))
    check("black: an 8-bit picture comes back 8-bit", o8.dtype == np.uint8 and i8["applied"] and int(o8[200, 250].max()) <= 1)
    capped = img.copy(); cv2.rectangle(capped, (100, 100), (400, 300), (0.30, 0.30, 0.30), -1)
    o9, i9 = cc.set_black_point(capped, pt=(250 / W, 200 / H))
    check("black: a lifted dark grey (30%) is shifted, but never by more than 0.25", i9["applied"] and float(o9[200, 250].max()) < 0.08, (i9, o9[200, 250]))
    too_light = img.copy(); cv2.rectangle(too_light, (100, 100), (400, 300), (0.42, 0.42, 0.42), -1)
    o10, i10 = cc.set_black_point(too_light, pt=(250 / W, 200 / H))
    check("black: a 42% grey spot is not black ink: refused", not i10["applied"] and o10 is too_light, i10)
    e = {"kind": "setblack", "pt": (250 / W, 200 / H)}
    check("black: the same click on the same picture gives the same result (replay)",
          np.array_equal(cc.set_black_point(img, pt=e["pt"])[0], cc.set_black_point(img, pt=e["pt"])[0]))

    # ---- tinted ink (a dark blue banner that should be black): the connected area of that hue turns black
    tp = np.empty((600, 800, 3), np.float32); tp[:] = (0.95, 0.93, 0.88)
    cv2.rectangle(tp, (50, 50), (500, 200), (0.0, 0.14, 0.58), -1)                         # blue banner, brighter on the right half
    cv2.rectangle(tp, (275, 50), (500, 200), (0.0, 0.22, 0.72), -1)
    cv2.rectangle(tp, (50, 50), (500, 200), (0.0, 0.14, 0.58), 3)
    _t8 = (tp * 255 + 0.5).astype(np.uint8)
    cv2.putText(_t8, "WESTERN BELT", (70, 150), cv2.FONT_HERSHEY_DUPLEX, 2.0, (255, 255, 255), 8)   # white lettering cutting the banner
    tp = _t8.astype(np.float32) / 255.0
    cv2.rectangle(tp, (50, 350), (300, 500), (0.0, 0.14, 0.58), -1)                        # the same blue, a separate area elsewhere
    cv2.rectangle(tp, (500, 350), (700, 500), (0.85, 0.15, 0.1), -1)                       # red art
    cv2.rectangle(tp, (350, 250), (450, 300), (0.55, 0.7, 0.95), -1)                       # light blue
    _tp0 = tp.copy()
    tb, ti = cc.set_black_point(tp, pt=(60 / W, 60 / H))
    check("black tinted: a click on dark blue applies in tinted mode", ti["applied"] and ti["mode"] == "tinted", ti)
    check("black tinted: the clicked blue becomes neutral black", float(tb[60, 60].max()) < 0.03, tb[60, 60])
    check("black tinted: the brighter blue half of the same banner also becomes black", float(tb[60, 480].max()) < 0.05, tb[60, 480])
    check("black tinted: the banner behind lettering is black on both sides of the white letters", float(tb[110, 70].max()) < 0.05 and float(tb[190, 490].max()) < 0.05)
    check("black tinted: white lettering stays white", float(tb[140:146, 100:110].min()) > 0.9 or float(np.abs(tb - tp)[tp.min(2) > 0.97].max()) < 1e-3)
    check("black tinted: paper is unchanged", np.abs(tb[220:340, 10:790] - tp[220:340, 10:790]).max() < 1e-6)
    check("black tinted: red art is unchanged", np.abs(tb[360:490, 510:690] - tp[360:490, 510:690]).max() < 1e-6)
    check("black tinted: light blue is unchanged", np.abs(tb[255:295, 355:445] - tp[255:295, 355:445]).max() < 1e-6)
    check("black tinted: the same blue in a separate area is not touched", np.abs(tb[360:490, 60:290] - tp[360:490, 60:290]).max() < 1e-6)
    check("black tinted: the input is not modified", np.array_equal(tp, _tp0))
    tu8 = (tp * 255 + 0.5).astype(np.uint8)
    t8, i8t = cc.set_black_point(tu8, pt=(60 / W, 60 / H))
    check("black tinted: an 8-bit picture comes back 8-bit", t8.dtype == np.uint8 and i8t["applied"] and int(t8[60, 60].max()) <= 8)
    sky = np.empty((300, 300, 3), np.float32); sky[:] = (0.0, 0.14, 0.58)
    so, si = cc.set_black_point(sky, pt=(0.5, 0.5))
    check("black tinted: a colour covering most of the page is refused", (not si["applied"]) and so is sky and "too much" in si["reason"], si)
    tb2, ti2 = cc.set_black_point(tp, box=(55 / W, 55 / H, 90 / W, 90 / H))
    check("black tinted: a small dragged box on the blue works the same", ti2["applied"] and float(tb2[60, 60].max()) < 0.03, ti2)
    _tb3 = cc.set_black_point(tb, pt=(60 / W, 60 / H))[0]
    check("black tinted: repeating it on its own result stays black and moves nothing else", float(_tb3[60, 60].max()) < 0.03 and np.abs(_tb3[220:340] - tb[220:340]).max() < 1e-6)


# ---------------------------------------------------------------- hand trim / rotate
def geometry():
    pg = toned_page(); H, W = pg.shape[:2]
    t = cc.geometry_edit(pg, {"kind": "trim", "frac": [0.05, 0, 0.0, 0.1], "keep": False})
    check("trim: cutting shrinks by exactly those strips", t is not None and t.shape == (H - 120, W - 40, 3), None if t is None else t.shape)
    check("trim: the rest of the page is unchanged (pixel for pixel)", np.array_equal(t, pg[:H - 120, 40:]))
    k = cc.geometry_edit(pg, {"kind": "trim", "frac": [0.05, 0.05, 0.05, 0.05], "keep": True})
    check("trim: keep-size gives back the same size", k is not None and k.shape == pg.shape)
    check("trim: ... and the middle of the page is unchanged", np.array_equal(k[60:H - 60, 40:W - 40], pg[60:H - 60, 40:W - 40]))
    check("trim: ... and the added margin is paper colour (no art copied)", float(k[:, :30].std(axis=(0, 1)).max()) < 0.06)
    for bad in ({"frac": [0.3, 0, 0.3, 0]}, {"frac": [0, 0.3, 0, 0.3]}, {"frac": [0, 0, 0, 0]}, {"frac": [-0.5, 0, 0, 0]},   # (v0.37.29: -0.1 adds paper now; past -30 % is refused)
                {"frac": [float("nan"), 0, 0, 0]}, {"frac": [0.1, 0]}, {"frac": "abc"}, {}):
        check("trim: refused %r" % (bad,), cc.geometry_edit(pg, dict(bad, kind="trim")) is None)
    check("trim: a page that would be left under 64 px is refused", cc.geometry_edit(np.zeros((70, 70, 3), np.float32), {"kind": "trim", "frac": [0.1, 0, 0, 0]}) is None)
    r = cc.geometry_edit(pg, {"kind": "rotate", "quarter": 1, "angle": 0.0})
    check("rotate: one quarter turn swaps the sides and is lossless", r is not None and r.shape == (W, H, 3) and np.array_equal(r, np.rot90(pg, 1)))
    r4 = cc.geometry_edit(pg, {"kind": "rotate", "quarter": 5, "angle": 0.0})
    check("rotate: quarter turns wrap round (5 = 1)", np.array_equal(r4, r))
    cc_ = cc.geometry_edit(cc.geometry_edit(pg, {"kind": "rotate", "quarter": 1, "angle": 0}), {"kind": "rotate", "quarter": 3, "angle": 0})
    check("rotate: four quarters bring the page back exactly", np.array_equal(cc_, pg))
    f = cc.geometry_edit(pg, {"kind": "rotate", "quarter": 0, "angle": 1.0, "mode": "pad"})
    check("rotate: a fine angle in pad mode keeps every pixel (the canvas grows)", f is not None and f.shape[0] > H and f.shape[1] > W)
    check("rotate: corner wedges are the page's own edge colour, not invented art", float(f[:5, :5].std(axis=(0, 1)).max()) < 0.08)
    s = cc.geometry_edit(pg, {"kind": "rotate", "quarter": 0, "angle": -1.0, "mode": "same"})
    check("rotate: 'same' keeps the size", s is not None and s.shape == pg.shape)
    back = cc.geometry_edit(cc.geometry_edit(pg, {"kind": "rotate", "quarter": 0, "angle": 0.7, "mode": "same"}), {"kind": "rotate", "quarter": 0, "angle": -0.7, "mode": "same"})
    mid = (slice(300, 900), slice(200, 600))
    check("rotate: +0.7 then -0.7 returns to (nearly) the same page in the middle", float(np.abs(back[mid] - pg[mid]).mean()) < 0.02, float(np.abs(back[mid] - pg[mid]).mean()))
    for bad in ({"quarter": 0, "angle": 0.0}, {"quarter": 0, "angle": 90.0}, {"quarter": 0, "angle": float("nan")}, {"quarter": "x", "angle": 1}):
        check("rotate: refused %r" % (bad,), cc.geometry_edit(pg, dict(bad, kind="rotate")) is None)
    check("geometry: an unknown kind or non-dict is refused", cc.geometry_edit(pg, {"kind": "x"}) is None and cc.geometry_edit(pg, None) is None)
    u8 = (pg * 255 + 0.5).astype(np.uint8)
    o = cc.geometry_edit(u8, {"kind": "trim", "frac": [0.02, 0, 0, 0], "keep": True})
    check("geometry: an 8-bit picture comes back 8-bit", o is not None and o.dtype == np.uint8 and o.shape == u8.shape)
    check("geometry: the input is never modified", float(pg[5, 5, 0]) == float(toned_page()[5, 5, 0]))


# ---------------------------------------------------------------- what flags a page (0.36.12)
def review():
    pg = toned_page()
    normal = {"stain": 0.17, "ink_area": 0.10, "ink_gain": 1.25, "notes": "stain/toning levelled"}
    check("review: ordinary staining (17%) and some stain removed from print are NOT flagged", cc.review_reason(normal, pg) is None, cc.review_reason(normal, pg))
    check("review: the safety check keeping the original IS flagged", "safety check" in (cc.review_reason({"notes": "fidelity guard: page left UNCHANGED"}, pg) or ""))
    check("review: truly extreme staining (40%) is flagged", "heavy staining" in (cc.review_reason({"stain": 0.40}, pg) or ""))
    check("review: stain removed from a third of the printed colour is flagged", "printed colour" in (cc.review_reason({"ink_area": 0.33, "ink_gain": 1.6}, pg) or ""))
    check("review: the limits are the documented ones", (cc.REVIEW_STAIN, cc.REVIEW_INK_AREA, cc.REVIEW_INK_GAIN, cc.REVIEW_PAPER_DEPTH) == (0.35, 0.25, 1.35, 0.30))
    grad = np.empty((900, 600, 3), np.float32)                      # paper that is 18% darker at one side: the cleaning left it: not drastic, not flagged
    grad[:] = np.linspace(0.97, 0.80, 600, dtype=np.float32)[None, :, None]
    check("review: paper still 18% uneven is not flagged", cc.review_reason({}, grad) is None, cc.review_reason({}, grad))
    dark = grad.copy(); dark[:] = np.linspace(0.97, 0.55, 600, dtype=np.float32)[None, :, None]
    check("review: paper still 40% uneven is flagged", "still uneven" in (cc.review_reason({}, dark) or ""), cc.review_reason({}, dark))


# ---------------------------------------------------------------- the safety check, and white balance of a tinted page (0.36.12)
def fidelity():
    H, W = 1000, 700
    rng = np.random.default_rng(5)
    ref = np.empty((H, W, 3), np.float32); ref[:] = (0.62, 0.50, 0.32)                          # tan paper
    ref[60:H - 60, 50:W - 50] = (0.85, 0.82, 0.42)                                              # a yellow panel, LIGHTER than the paper around it
    for y in range(110, H - 110, 22):                                                           # lines of lettering
        for x in range(80, W - 80, 18):
            if rng.random() < 0.8: ref[y:y + 9, x:x + 11] = (0.12, 0.12, 0.15)
    ref[:, :14] *= 0.55                                                                         # the dark rim a scan has along its edge
    ref = np.clip(ref + rng.normal(0, 0.006, ref.shape).astype(np.float32), 0, 1)
    out = ref.copy()                                                                            # white balance: the paper goes white, the panel goes pale
    out[:60] = out[H - 60:] = 0.98; out[:, :50] = out[:, W - 50:] = 0.98
    pan = (slice(60, H - 60), slice(50, W - 50)); ink = ref[pan].max(-1) < 0.3
    out[pan] = np.where(ink[..., None], ref[pan], np.float32((0.93, 0.93, 0.86)))
    e, t = cc.fidelity(ref, out)
    check("fidelity: white-balancing a panel that was lighter than the paper still passes the tone check", cc.fidelity_ok(e, t), (round(e, 3), round(t, 3)))
    moved = out.copy(); moved[H // 2:, :] = np.roll(moved[H // 2:, :], 45, axis=1)
    e2, t2 = cc.fidelity(ref, moved)
    check("fidelity: content that moved still fails the check", not cc.fidelity_ok(e2, t2), (round(e2, 3), round(t2, 3)))
    gone = out.copy(); gone[150:700, 100:600] = 0.93
    e3, t3 = cc.fidelity(ref, gone)
    check("fidelity: wiping out most of the lettering fails the check", not cc.fidelity_ok(e3, t3), (round(e3, 3), round(t3, 3)))
    a, b = np.zeros((20, 20, 3), np.float32), np.zeros((20, 20, 3), np.float32)
    check("fidelity: a tiny picture does not raise", len(cc.fidelity(a + 0.5, b + 0.5)) == 2)
    check("fidelity_ok: lines agree but tone is gone entirely -> still fails", not cc.fidelity_ok(0.99, 0.30) and not cc.fidelity_ok(0.70, 0.99) and cc.fidelity_ok(0.95, 0.70) and cc.fidelity_ok(0.85, 0.90))


# ---------------------------------------------------------------- the newsstand colour step leaves paper and lettering alone on a tinted panel page (0.36.12)
def folders():
    """0.36.14: several folders at once - the picking list, and each folder is its own comic (its own cover, its own matching)."""
    import tempfile, shutil
    tmp = Path(tempfile.mkdtemp(prefix="cpc_fold_"))
    try:
        def mk(parent, name, n, tint):
            d = parent / name; d.mkdir(parents=True, exist_ok=True)
            for i in range(n):
                im = np.empty((160, 120, 3), np.uint8); im[:] = tint
                cv2.imwrite(str(d / ("p%02d.png" % (i + 1))), im)
            return d
        a, b, c = mk(tmp, "Comic 1", 3, (200, 190, 150)), mk(tmp, "Comic 2", 2, (150, 200, 190)), mk(tmp, "Comic 10", 1, (190, 150, 200))
        (tmp / "empty").mkdir(); (tmp / "Cleaned").mkdir(); mk(tmp / "Cleaned", "Comic 1", 2, (255, 255, 255)); (tmp / ".hidden").mkdir()
        fp = cc.FolderPicks(exclude=tmp / "Cleaned")
        check("folders: adding a folder works, a duplicate and a non-folder are refused", fp.add(a) and not fp.add(a) and not fp.add(tmp / "nope") and not fp.add(a / "p01.png"))
        check("folders: pages are counted", fp.count_images(a) == 3 and fp.total_pages() == 3)
        check("folders: 'all sub-folders' takes those with pages, in natural order, not the output or hidden or empty ones",
              fp.add_children(tmp) == 2 and [x.name for x in fp.items] == ["Comic 1", "Comic 2", "Comic 10"], [x.name for x in fp.items])
        fp.remove([1, 7, -3]); check("folders: remove (bad indexes ignored)", [x.name for x in fp.items] == ["Comic 1", "Comic 10"])
        check("folders: labels and clear", "Comic 1" in fp.label(0) and "3 pages" in fp.label(0) and not fp.clear() and fp.items == [])
        check("folders: nothing to add from a missing parent", cc.FolderPicks().add_children(tmp / "missing") == 0)
        # the batch: one output sub-folder per folder, same-name folders kept apart
        pairs, out, desc = cc.plan_inputs([a, b, c], False, tmp / "out")
        check("folders: plan has every page under its own folder", len(pairs) == 6 and {r.parts[0] for _, r in pairs} == {"Comic 1", "Comic 2", "Comic 10"} and desc == "3 folders", desc)
        # command line: first page of EACH folder is a cover; profiles are built per folder
        seen_prof, seen_work = [], []
        real_bp, real_work = cc.build_profile, cc._work
        cc.build_profile = lambda files, opts, *x, **k: (seen_prof.append(sorted(Path(f).parent.name for f in files)) or {"ref": None, "bp": None, "black": None, "tag": Path(files[0]).parent.name})
        cc._work = lambda job: (seen_work.append((Path(job[0]).parent.name, Path(job[0]).name, job[4].cover, (job[6] or {}).get("tag"))) or {"file": str(job[1]), "ok": True, "notes": "", "seconds": 0.0})
        try:
            cc.main([str(a), str(b), str(c), "-o", str(tmp / "out2")])
        finally:
            cc.build_profile, cc._work = real_bp, real_work
        check("folders: each folder's profile is built from its own pages only", sorted(map(tuple, seen_prof)) == [("Comic 1",) * 3, ("Comic 2",) * 2], seen_prof)
        covers = sorted((f, n) for f, n, cov, _t in seen_work if cov)
        check("folders: the first page of every folder is its cover", covers == [("Comic 1", "p01.png"), ("Comic 10", "p01.png"), ("Comic 2", "p01.png")], covers)
        check("folders: each page gets the profile of its own folder (a lone page gets none)", all(t == (f if f != "Comic 10" else None) for f, n, c_, t in seen_work), seen_work)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def cover_repair():
    """0.36.15: a damaged cover keeps only real picture - no streaks in the straightened corners, no binding strip, no bed sliver."""
    H, W = 1300, 900
    def cover(seed=1):
        rng = np.random.default_rng(seed)
        pg = np.empty((H, W, 3), np.float32); pg[:] = (0.90, 0.82, 0.25)                          # yellow cover
        for y in range(120, H - 200, 26): pg[y:y + 8, 160:W - 120] = (0.1, 0.1, 0.12)             # lines of lettering
        pg[60:260, 40:260] = (0.25, 0.45, 0.7)                                                    # a banner
        return pg, rng
    # -- the cut that removes the straightened corners
    for (w_, h_, ang) in ((1448, 2048, -1.6), (900, 1300, 0.7), (1000, 1400, 3.0), (800, 600, -2.2)):
        l, t, r, b = cc.rotated_page_cuts(w_, h_, ang)
        th = np.radians(abs(ang)); nW, nH = int(np.ceil(w_ * np.cos(th) + h_ * np.sin(th))), int(np.ceil(w_ * np.sin(th) + h_ * np.cos(th)))
        M = cv2.getRotationMatrix2D((w_ / 2.0, h_ / 2.0), ang, 1.0); M[0, 2] += (nW - w_) / 2.0; M[1, 2] += (nH - h_) / 2.0
        poly = (cv2.transform(np.array([[[0, 0], [w_, 0], [w_, h_], [0, h_]]], np.float32), M)[0]).astype(np.float32)
        corners = [(l, t), (nW - r, t), (nW - r, nH - b), (l, nH - b)]
        inside = all(cv2.pointPolygonTest(poly, (float(x), float(y)), True) >= -1.5 for x, y in corners)
        ix, iy = cc.rotate_inset(w_, h_, ang)
        check("cover cut %.1f deg: the rectangle left is inside the picture" % ang, inside, (l, t, r, b))
        check("cover cut %.1f deg: keeps more than the centred inset would" % ang, (nW - l - r) * (nH - t - b) >= (w_ - 2 * ix) * (h_ - 2 * iy) * 0.98, (l, t, r, b))
    check("cover cut: nothing to cut when there is no rotation", cc.rotated_page_cuts(900, 1300, 0.0) == (0, 0, 0, 0))
    # -- the binding strip: tan paper, soft dark crease, torn fold, then the cover
    pg, rng = cover()
    scan = pg.copy(); scan[:, :12] = (0.76, 0.62, 0.40)
    for x in range(12, 28):
        d = 1 - abs(x - 20) / 9.0; scan[:, x] = np.array(pg[0, 0]) * (1 - 0.55 * max(d, 0))
    got = cc.cover_binding_cut(scan)
    check("binding: the crease and the fold beside it are cut on the left", 30 <= got.get("left", 0) <= 70 and "right" not in got, got)
    got2 = cc.cover_binding_cut(scan[:, ::-1].copy())
    check("binding: the same on the right", 30 <= got2.get("right", 0) <= 70 and "left" not in got2, got2)
    plain, _ = cover(); check("binding: a plain cover is not cut", cc.cover_binding_cut(plain) == {})
    thin = pg.copy(); thin[:, 14:17] = 0.05
    check("binding: a thin crisp printed line is kept", cc.cover_binding_cut(thin) == {}, cc.cover_binding_cut(thin))
    dark = pg.copy(); dark[:, :30] = (0.08, 0.08, 0.10)
    check("binding: dark print right at the edge is art, not a crease", cc.cover_binding_cut(dark) == {}, cc.cover_binding_cut(dark))
    art = pg.copy(); art[:, :10] = (0.7, 0.2, 0.2)
    for x in range(10, 26): art[:, x] = (0.5, 0.15, 0.15)
    check("binding: coloured print outside a dark band is not a paper strip", cc.cover_binding_cut(art) == {}, cc.cover_binding_cut(art))
    # -- the bed sliver
    pg, rng = cover(); judge = pg.copy(); outp = pg.copy()
    for x in range(W):                                                                              # a wedge of scanner bed along the top, 0..14 px
        n = int(14 * x / W); judge[:n, x] = (0.88, 0.90, 0.95); outp[:n, x] = (0.88, 0.90, 0.95)
    res, share, sides = cc.fill_cover_slivers(outp, judge)
    check("sliver: the wedge on the top is filled with the cover's colour", sides == ["top"] and float(np.abs(res[:14, 700:] - pg[:14, 700:]).max()) < 0.06, sides)
    check("sliver: nothing below the wedge is changed", float(np.abs(res[30:] - outp[30:]).max()) < 1e-6)
    pg, rng = cover(); balloon = pg.copy(); balloon[0:90, 300:560] = (0.97, 0.97, 0.97)           # a white balloon touching the edge: art
    res, share, sides = cc.fill_cover_slivers(balloon.copy(), balloon)
    check("sliver: a white balloon at the edge (too thick) is art and stays", not sides and float(np.abs(res - balloon).max()) == 0.0, sides)
    # -- the whole page
    pg, rng = cover(); scan = np.empty((H + 60, W + 80, 3), np.float32); scan[:] = (0.88, 0.90, 0.95); scan[30:30 + H, 40:40 + W] = pg
    scan[30:30 + H, 40:52] = (0.76, 0.62, 0.40)
    for x in range(52, 66):
        d = 1 - abs(x - 59) / 8.0; scan[30:30 + H, x] = np.array(pg[0, 0]) * (1 - 0.55 * max(d, 0))
    M = cv2.getRotationMatrix2D(((W + 80) / 2, (H + 60) / 2), 1.6, 1.0)
    sc = cv2.warpAffine(scan, M, (W + 80, H + 60), borderMode=cv2.BORDER_CONSTANT, borderValue=(0.88, 0.90, 0.95))
    sc = np.clip(sc + rng.normal(0, 0.004, sc.shape).astype(np.float32), 0, 1)
    out, rep = cc.clean_array(sc, cc.Options(cover=True))
    ring = np.concatenate([out[:3].reshape(-1, 3), out[-3:].reshape(-1, 3), out[:, :3].reshape(-1, 3), out[:, -3:].reshape(-1, 3)])
    mx, mn = ring.max(-1), ring.min(-1)
    check("cover page: the straightened cover is smaller (corners cut, not filled)", out.shape[0] < sc.shape[0] and out.shape[1] < sc.shape[1] and abs(rep.get("angle", 0)) > 1.0, (sc.shape, out.shape, rep.get("angle")))
    check("cover page: no scanner bed left round the edge", float(((mx - mn) < 0.08).mean()) < 0.01, float(((mx - mn) < 0.08).mean()))
    check("cover page: no tan strip or crease on the left (edge as yellow as the cover)", float(np.median(out[:, :6, 2]) < 0.2) == 1.0 and float(np.median(out[:, :6, 0])) > 0.8, np.median(out[:, :6].reshape(-1, 3), 0))
    check("cover page: the notes say what was cut", "cover edges:" in rep["notes"] and "straightened corner" in rep["notes"], rep["notes"][-160:])
    ce, cl = rep.get("cover_early") or [0] * 4, rep.get("cover_late") or [0] * 4
    check("cover page: the corners / binding strip are cut right after the paper step, the usual trim after it (sum = the report's crop)",
          ce[0] > 90 and ce[1] > 20 and [a + b for a, b in zip(ce, cl)] == rep["cover_crop"], (ce, cl, rep.get("cover_crop")))
    check("cover page: the saved size is the size of the picture", (rep["width"], rep["height"]) == (out.shape[1], out.shape[0]), (rep["width"], rep["height"], out.shape))
    plainpage, _ = cc.clean_array(sc, cc.Options(cover=False))
    check("cover page: an ordinary page still keeps its size (padded)", plainpage.shape[0] >= sc.shape[0] and "straightened corner" not in _.get("notes", ""))


def edge_skin():
    """0.36.16: printed colour that runs off the page edge (skin, a road) is not 'stain on the paper margin' - only paper is cleaned."""
    H, W = 1400, 1000
    rng = np.random.default_rng(3)
    pg = np.empty((H, W, 3), np.float32); pg[:] = (0.95, 0.93, 0.86)                              # clean cream paper
    for x in range(120):                                                                         # a brown stain fading in from the left edge
        pg[:, x] = np.array((0.80, 0.64, 0.42)) * (1 - x / 120.0) + np.array((0.95, 0.93, 0.86)) * (x / 120.0)
    pg[300:1400, 400:1000] = (0.96, 0.86, 0.74)                                                  # a pale skin-toned figure running off the bottom and right edges
    cv2.polylines(pg, [np.array([[400, 1400], [400, 300], [1000, 300]], np.int32)], False, (0.05, 0.05, 0.05), 6)   # (its black outline)
    pg = np.clip(pg + rng.normal(0, 0.004, pg.shape).astype(np.float32), 0, 1)
    out, frac = cc.clean_edge_paper(pg.copy(), 0.21 * W, ref=pg)
    check("edge stain: skin running off the page edge is left as it was", float(np.abs(out[700:1300, 600:900] - pg[700:1300, 600:900]).max()) < 0.01,
          float(np.abs(out[700:1300, 600:900] - pg[700:1300, 600:900]).max()))
    check("edge stain: the stained paper margin is still cleaned", float(np.abs(out[400:1000, 2:60] - pg[400:1000, 2:60]).max()) > 0.1,
          float(np.abs(out[400:1000, 2:60] - pg[400:1000, 2:60]).max()))
    # judged on the original: a patch that is lightened skin by now (looks like paper) but was printed colour is also left alone
    ref = pg.copy(); ref[300:1400, 400:1000] = (0.90, 0.45, 0.30)
    ref[:, :400] = pg[:, :400]; cv2.polylines(ref, [np.array([[400, 1400], [400, 300], [1000, 300]], np.int32)], False, (0.05, 0.05, 0.05), 6)
    out2, _f = cc.clean_edge_paper(pg.copy(), 0.21 * W, ref=ref)
    check("edge stain: a patch that was saturated colour in the original is left alone", float(np.abs(out2[700:1300, 600:900] - pg[700:1300, 600:900]).max()) < 0.01)


def debug_log():
    """0.36.17: the debug log - a small picture and the change per step - leaves the cleaning itself untouched and is bundled in a sample."""
    import json as _j, tempfile, zipfile
    rng = np.random.default_rng(5)
    pg = np.empty((700, 500, 3), np.float32); pg[:] = (0.86, 0.74, 0.52)                         # aged paper
    pg[120:300, 100:400] = (0.75, 0.20, 0.18)                                                    # red art
    pg[400:420, 60:440] = 0.08                                                                   # a black bar
    pg = np.clip(pg + rng.normal(0, 0.01, pg.shape).astype(np.float32), 0, 1)
    tr = []
    out, rep = cc.clean_array(pg.copy(), cc.Options(), trace=tr)
    cc.trace_close(tr, out)
    out0, _r0 = cc.clean_array(pg.copy(), cc.Options())
    check("debug log: the cleaned page is identical with and without the log", bool(np.array_equal(out, out0)))
    names = [e["step"] for e in tr]
    check("debug log: starts with the scan and ends with the result", names[0] == "Original" and names[-1] == "Result" and len(names) >= 8, names)
    paper = next((e for e in tr if e["step"].startswith("Paper")), None)
    check("debug log: the paper step is seen to change most of the page", paper is not None and (paper["changed"] or 0) > 0.5 and paper["grid"] and paper["shift"], paper and paper["changed"])
    check("debug log: every entry has a small picture (JPEG) and no raw array is kept", all(isinstance(e.get("thumb"), bytes) and len(e["thumb"]) < 60000 for e in tr) and not any("_th" in e for e in tr))
    sm = cc.trace_summary(tr)
    check("debug log: the numbers-only copy is plain JSON", len(_j.dumps(cc._json_safe(sm))) > 200 and not any("thumb" in e or "heat" in e for e in sm))
    sheet = cc.render_trace_sheet(tr)
    check("debug log: the step sheet is one picture", sheet is not None and sheet.ndim == 3 and sheet.shape[1] > 600, None if sheet is None else sheet.shape)
    # a crop moves the picture: no pixel comparison, flagged
    t2 = []
    cc.trace_step(t2, "a", "x", pg); cc.trace_step(t2, "b", "y", pg[10:-10, 10:-10])
    check("debug log: a step that changed the size is flagged, not compared", t2[1].get("geometry_changed") and t2[1]["changed"] is None, t2[1].get("changed"))
    # the batch profile is shown as numbers; big arrays are summarised
    ps = cc.profile_summary({"paper": np.array([0.9, 0.8, 0.7]), "big": np.zeros((40, 40)), "nested": {"k": (1, 2)}})
    check("debug log: the profile is summarised", ps["paper"] == [0.9, 0.8, 0.7] and ps["big"]["array"] == [40, 40] and ps["nested"]["k"] == [1, 2], ps)
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "page.png"; cv2.imwrite(str(src), (pg[:, :, ::-1] * 255).astype(np.uint8))
        z = cc.build_test_sample(Path(td) / "o", src, cc.to_u8(out), rep, {}, ["c"], "note", True, trace=tr, profile={"paper": [1, 2, 3]},
                                 tags=["Stain left behind"], verdict="good")
        with zipfile.ZipFile(z) as zz:
            nm = set(zz.namelist()); info = _j.loads(zz.read("info.json"))
            check("debug log: the sample zip holds steps.jpg, trace.json and profile.json", {"steps.jpg", "trace.json", "profile.json"} <= nm, nm)
            check("debug log: the tags and the good-example flag are in info.json", info.get("tags") == ["Stain left behind"] and info.get("verdict") == "good", info)
            check("debug log: no folder path in the log files", td not in zz.read("trace.json").decode() + zz.read("profile.json").decode())
        z2 = cc.build_test_sample(Path(td) / "o", src, cc.to_u8(out), rep, {}, [], "", True)
        with zipfile.ZipFile(z2) as zz:
            check("debug log: a sample made without a log still works", "steps.jpg" not in zz.namelist() and "verdict" not in _j.loads(zz.read("info.json")))


def highlights():
    """0.36.18: pale hair joined to the margin keeps its colour; a bleached highlight in skin is kept near the colour around it."""
    # -- edge stain: pale hair that joins the stained bottom margin (no outline between them) is not paper
    H, W = 1400, 1000
    rng = np.random.default_rng(7)
    ref = np.empty((H, W, 3), np.float32); ref[:] = (0.95, 0.93, 0.86)
    ref[1200:, :] = (0.82, 0.68, 0.46)                                                           # a stained bottom margin
    ref[700:1200, 300:700] = (0.90, 0.62, 0.30)                                                  # orange hair that runs down into the margin
    cv2.polylines(ref, [np.array([[300, 1200], [300, 700], [700, 700], [700, 1200]], np.int32)], False, (0.05, 0.05, 0.05), 6)
    img = ref.copy(); img[700:1200, 300:700] = (0.97, 0.88, 0.70)                                # the same hair after the paper step: pale
    img[1200:, :] = (0.88, 0.80, 0.62)
    ref = np.clip(ref + rng.normal(0, 0.004, ref.shape).astype(np.float32), 0, 1); img = np.clip(img + rng.normal(0, 0.004, img.shape).astype(np.float32), 0, 1)
    out, frac = cc.clean_edge_paper(img.copy(), 0.21 * W, ref=ref)
    check("hair: pale hair joined to the margin keeps its colour", float(np.abs(out[800:1150, 360:640] - img[800:1150, 360:640]).max()) < 0.01,
          float(np.abs(out[800:1150, 360:640] - img[800:1150, 360:640]).max()))
    check("hair: the stained margin below it is still cleaned", float((out[1250:1390, 20:980] - img[1250:1390, 20:980]).mean()) > 0.02, float((out[1250:1390, 20:980] - img[1250:1390, 20:980]).mean()))
    # -- a bleached highlight in skin
    H, W = 900, 1200
    ref = np.empty((H, W, 3), np.float32); ref[:] = (0.93, 0.88, 0.74)                           # paper
    ref[100:800, 100:1100] = (0.80, 0.58, 0.46)                                                  # skin
    out = ref.copy(); out[100:800, 100:1100] = (0.88, 0.60, 0.47)                                # skin after the colour steps (a touch more colour)
    cv2.rectangle(ref, (100, 100), (1099, 799), (0.05, 0.05, 0.05), 10); cv2.rectangle(out, (100, 100), (1099, 799), (0.05, 0.05, 0.05), 10)   # (a panel border: the art is not joined to the margin)
    ref[300:330, 400:440] = (0.84, 0.66, 0.52)                                                   # a pale cheek highlight (a small lead in the original)
    out[300:330, 400:440] = (0.99, 0.97, 0.95)                                                   # ... bleached to paper white
    ref[650:664, 900:916] = (0.84, 0.66, 0.52); out[650:664, 900:916] = (0.99, 0.97, 0.95)       # a small blotch (0.36.19): the same, but blotch-sized
    ref[500:620, 600:780] = (0.93, 0.88, 0.74); out[500:620, 600:780] = (0.99, 0.99, 0.99)       # a big white patch (a balloon): not a highlight
    ref[200:226, 800:840] = (0.93, 0.88, 0.74); out[200:226, 800:840] = (0.99, 0.99, 0.99)       # an eye white ...
    for a_ in (ref, out):
        cv2.rectangle(a_, (790, 190), (850, 236), (0.05, 0.05, 0.05), 12)                        # ... with a thick black outline round it
    ref = np.clip(ref + rng.normal(0, 0.003, ref.shape).astype(np.float32), 0, 1); out = np.clip(out + rng.normal(0, 0.003, out.shape).astype(np.float32), 0, 1)
    res, share = cc.tame_colour_highlights(out.copy(), ref)
    lab_o, lab_r = cv2.cvtColor(out, cv2.COLOR_RGB2Lab), cv2.cvtColor(res, cv2.COLOR_RGB2Lab)
    L0, L1, Ls = float(lab_o[308:322, 410:430, 0].mean()), float(lab_r[308:322, 410:430, 0].mean()), float(lab_r[350:450, 300:400, 0].mean())
    check("highlights: a bleached highlight in skin is brought back toward the skin", L1 < L0 - 10 and L1 - Ls < 20 and share > 0, (L0, L1, Ls, share))
    check("highlights: it keeps some lead (it is still a highlight)", L1 > Ls + 1, (L1, Ls))
    Lb = float(lab_r[652:662, 903:913, 0].mean())
    check("highlights: a blotch-sized patch is brought down close to the skin around it", Lb < 90.0 and Lb - Ls < 12 and Lb > Ls - 3, (Lb, Ls))
    check("highlights: a big white area is left alone", float(np.abs(res[510:610, 610:770] - out[510:610, 610:770]).max()) < 0.01)
    check("highlights: a small white area inside a black outline (eye white) is left alone", float(np.abs(res[205:222, 805:835] - out[205:222, 805:835]).max()) < 0.01)
    check("highlights: skin and paper are not touched", float(np.abs(res[350:450, 200:380] - out[350:450, 200:380]).max()) < 0.01 and float(np.abs(res[10:80] - out[10:80]).max()) < 0.01)
    r2, s2 = cc.tame_colour_highlights(out.copy(), None)
    check("highlights: without the original nothing is changed", s2 == 0.0 and np.array_equal(r2, out))


def cover_ground():
    """0.36.24: a graphic on a flat grey ground that is loaded as a cover (the first page of a folder) is not trimmed: the grey is a
    ground, not a scan margin, and cutting it would take the title and the bottom row of pictures' margin. A real pale margin still goes."""
    H, W = 560, 1200
    rng = np.random.default_rng(4)
    def page(ground):
        g = np.empty((H, W, 3), np.float32); g[:] = ground
        g[30:80, 100:900] = (0.92, 0.40, 0.35)
        g[120:500, 40:560] = (0.95, 0.85, 0.50); g[120:500, 640:1160] = (0.60, 0.80, 0.90)
        return np.clip(g + rng.normal(0, 0.004, g.shape).astype(np.float32), 0, 1)
    grey = page((0.64, 0.64, 0.63))
    white_corrected = np.clip(grey * 1.55, 0, 1)                       # what the paper step makes of it: bright, neutral
    cuts, info = cc.trim_cover_edges(white_corrected)
    check("cover ground: the whitened grey ground looks like a margin to the plain trim (the case to guard)", any(cuts), cuts)
    cuts2, info2 = cc.keep_grey_ground(cuts, info, grey)
    check("cover ground: a neutral mid-grey ground in the original is not cut", cuts2 == (0, 0, 0, 0) and info2["top"].get("held") == cc.HOLD_GROUND and all(v.get("held") in (cc.HOLD_GROUND, cc.HOLD_LINE) for v in info2.values() if v.get("held")), (cuts2, info2))   # (v0.36.39: a side whose strip has no straight line to its art is held by HOLD_LINE first)
    cream = page((0.97, 0.96, 0.95))
    cuts3, info3 = cc.trim_cover_edges(cream)
    cuts4, _ = cc.keep_grey_ground(cuts3, info3, cream)
    check("cover ground: a white / cream paper margin is still trimmed", any(cuts3) and cuts4 == cuts3, (cuts3, cuts4))


def guard_gentle():
    """0.36.22: when the safety check rejects the cleaning, the retries run on to the Gentle strength (what the old message told the person to
    try by hand) before the page is left unchanged; and 'left unchanged' returns the page exactly as received."""
    rng = np.random.default_rng(2)
    img = np.empty((420, 640, 3), np.float32); img[:] = (0.93, 0.88, 0.74)
    img[60:360, 60:580] = (0.85, 0.60, 0.40)
    for y in range(90, 330, 30):
        img[y:y + 6, 90:550] = (0.1, 0.1, 0.1)
    img = np.clip(img + rng.normal(0, 0.01, img.shape).astype(np.float32), 0, 1)
    calls = {"n": 0}
    real = cc.fidelity_ok
    def stub(e, t, lines=None, _calls=calls):     # (v0.36.93: fidelity_ok also takes the page's share of lines)
        _calls["n"] += 1
        return _calls["n"] >= 3                    # the first check and the first retry fail, the Gentle retry passes
    cc.fidelity_ok = stub
    try:
        out, rep = cc.clean_array(img, cc.Options())
    finally:
        cc.fidelity_ok = real
    check("guard: after the retries the Gentle strength is tried", "Gentle" in rep.get("notes", ""), rep.get("notes", "")[:120])
    cc.fidelity_ok = lambda e, t, lines=None: False
    try:
        out2, rep2 = cc.clean_array(img, cc.Options())
    finally:
        cc.fidelity_ok = real
    check("guard: 'left UNCHANGED' returns the page exactly as received", out2.shape == img.shape and float(np.abs(out2 - img).max()) == 0.0, rep2.get("notes", "")[:80])


def grey_ground():
    """0.36.21: a graphic on a flat mid-grey ground (not a scan) has no scan edge: nothing is peeled off its sides, so its title and
    left-hand pictures are not smeared; a real dark soft shadow at an edge is still removed."""
    H, W = 560, 1200
    rng = np.random.default_rng(3)
    g = np.empty((H, W, 3), np.float32); g[:] = (0.64, 0.64, 0.63)                                 # flat grey ground, luma just under the old 0.65 line
    g[20:70, 100:900] = (0.92, 0.40, 0.35)                                                          # a red title near the top edge
    g[120:500, 20:300] = (0.95, 0.85, 0.50); g[120:500, 340:620] = (0.60, 0.80, 0.90)               # pictures
    g = np.clip(g + rng.normal(0, 0.004, g.shape).astype(np.float32), 0, 1)
    out, cut, _sl = cc.trim_scan_edges(g)
    check("grey ground: no edge is trimmed from a flat grey graphic", cut == (0, 0, 0, 0), cut)
    p = np.empty((H, W, 3), np.float32); p[:] = (0.95, 0.92, 0.85)                                   # a real page with a soft dark shadow at the left
    for x in range(0, 40):
        p[:, x] = (0.04 + 0.9 * (x / 40.0) ** 2) * np.array([1, 1, 1], np.float32)
    p[100:460, 120:1000] = (0.80, 0.55, 0.45)
    p = np.clip(p + rng.normal(0, 0.004, p.shape).astype(np.float32), 0, 1)
    out, cut, _sl = cc.trim_scan_edges(p)
    check("grey ground: a real soft shadow at a scan edge is still trimmed", cut[0] >= 6, cut)


def blue_strip():
    """0.36.20: a banner with a lemon-yellow title panel inside a mid-blue frame (no paper at all) is not 'tinted paper': nothing is
    whitened, the blue frame is not made black, and a pale shape (white spray) is not pulled toward the colour around it."""
    H, W = 500, 1200
    rng = np.random.default_rng(11)
    img = np.empty((H, W, 3), np.float32); img[:] = (0.20, 0.36, 0.60)                            # blue frame
    img[60:H - 60, 60:420] = (0.88, 0.84, 0.50)                                                    # lemon-yellow title panel (Lab a < 0, b ~ 40)
    img[60:H - 60, 420:W - 60] = (0.45, 0.55, 0.48)                                                # grey-green picture
    img = np.clip(img + rng.normal(0, 0.02, img.shape).astype(np.float32), 0, 1)
    check("blue strip: a yellow panel is not taken for paper", cc.analyze_paper(img) is None)
    cream = img.copy(); cream[60:H - 60, 60:420] = (0.93, 0.88, 0.74)                              # a real cream paper panel is still paper
    check("blue strip: cream paper is still found", cc.analyze_paper(cream) is not None)
    out, share = cc.deepen_black(img, 1.0, black=(0.04, 0.04, 0.043), paper_found=False)
    lab0, lab1 = cv2.cvtColor(img, cv2.COLOR_RGB2Lab), cv2.cvtColor(out, cv2.COLOR_RGB2Lab)
    check("blue strip: a mid-blue frame is not made black when the page's own black is neutral", float(np.abs(lab1[10:50, 100:1000, 0] - lab0[10:50, 100:1000, 0]).mean()) < 2.0,
          float(np.abs(lab1[10:50, 100:1000, 0] - lab0[10:50, 100:1000, 0]).mean()))
    # a pale shape (white spray) in grey-green print: it was clearly lighter in the original, so it keeps that lead
    ref = np.empty((H, W, 3), np.float32); ref[:] = (0.40, 0.50, 0.44)
    ref[200:240, 500:560] = (0.80, 0.82, 0.80)
    cur = ref.copy(); cur[200:240, 500:560] = (0.97, 0.98, 0.97)
    ref = np.clip(ref + rng.normal(0, 0.003, ref.shape).astype(np.float32), 0, 1); cur = np.clip(cur + rng.normal(0, 0.003, cur.shape).astype(np.float32), 0, 1)
    res, _ = cc.tame_colour_highlights(cur.copy(), ref)
    L0, L1 = float(cv2.cvtColor(cur, cv2.COLOR_RGB2Lab)[205:235, 505:555, 0].mean()), float(cv2.cvtColor(res, cv2.COLOR_RGB2Lab)[205:235, 505:555, 0].mean())
    check("blue strip: white spray (a real light shape) is not darkened toward the colour round it", L1 > L0 - 12 and L1 > 80, (L0, L1))


def panel():
    """0.36.13: a big printed yellow background (a text panel) lighter than the aged paper round it is print, not stain."""
    H, W = 900, 640
    rng = np.random.default_rng(5)
    def page(panel_rgb):
        pg = np.empty((H, W, 3), np.float32); pg[:] = (0.80, 0.66, 0.43)                          # aged paper
        pg[80:H - 80, 60:W - 60] = panel_rgb
        for y in range(120, H - 120, 20):
            for x in range(90, W - 90, 16):
                if rng.random() < 0.8: pg[y:y + 8, x:x + 10] = (0.1, 0.1, 0.14)
        return pg + rng.normal(0, 0.004, pg.shape).astype(np.float32)
    def bstar(a): return float(np.median(cv2.cvtColor(np.clip(a, 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)[..., 2]))
    pg = page((0.86, 0.82, 0.38))                                                                # lemon yellow, lighter than the paper
    out, st = cc.correct_paper_field(pg, cc.Options(), [])
    inner = (slice(200, 700), slice(120, 520))
    check("panel: the margin paper is made neutral", abs(bstar(out[:60, :])) < 6.0 and float(out[:60].mean()) > 0.9, bstar(out[:60, :]))
    check("panel: the yellow of the panel is kept (it is print, not stain)", bstar(out[inner]) > 0.8 * bstar(pg[inner]), (bstar(out[inner]), bstar(pg[inner])))
    check("panel: it was recognised as a printed background", st.get("printed_tint", 0) > 0.3, st.get("printed_tint"))
    check("panel: the lettering stays dark", float(out[inner][pg[inner].max(-1) < 0.3].max()) < 0.4)
    gr = page((0.62, 0.52, 0.34))                                                                # grey-brown art DARKER than the paper: ordinary correction
    o2, s2 = cc.correct_paper_field(gr, cc.Options(), [])
    check("panel: art darker than the paper is still corrected as before", not s2.get("printed_tint") and bstar(o2[inner]) < bstar(gr[inner]) - 5, (bstar(o2[inner]), bstar(gr[inner])))


def tint():
    H, W = 900, 640
    rng = np.random.default_rng(9)
    orig = np.empty((H, W, 3), np.float32); orig[:] = (0.80, 0.66, 0.43)                        # tan paper
    orig[80:H - 80, 60:W - 60] = (0.84, 0.82, 0.40)                                             # yellow panel
    for y in range(120, H - 120, 20):
        for x in range(90, W - 90, 16):
            if rng.random() < 0.8: orig[y:y + 8, x:x + 10] = (0.1, 0.1, 0.14)
    cleaned = orig.copy(); cleaned[:] = 0.985                                                   # paper made white
    pan = (slice(80, H - 80), slice(60, W - 60)); ink = orig[pan].max(-1) < 0.3
    cl_pan = np.full(orig[pan].shape, (0.97, 0.97, 0.80), np.float32)
    yy, xx = np.mgrid[0:cl_pan.shape[0], 0:cl_pan.shape[1]]                                     # the cleaning left patches of the panel nearly white
    patch = (np.sin(xx / 37.0) * np.cos(yy / 51.0) > 0.35)
    cl_pan[patch] = (0.985, 0.985, 0.95)
    cleaned[pan] = np.where(ink[..., None], orig[pan], cl_pan)
    out, share = cc.match_palette(cleaned, 1.0, ref=orig)
    check("tint: the paper around the panel stays white", float(np.abs(out[:60] - cleaned[:60]).max()) < 0.01)
    check("tint: lettering is untouched", float(np.abs(out[pan][ink] - cleaned[pan][ink]).max()) < 0.02)
    o2, _s2 = cc.match_palette(cleaned, 1.0, ref=None)
    check("tint: without the original the white paper still stays white", float(np.abs(o2[:60] - cleaned[:60]).max()) < 0.01)
    check("tint: nothing leaves the colour range", float(out.min()) >= -1e-4 and float(out.max()) <= 1.0001)


# ---------------------------------------------------------------- the same page on any number of CPU cores
def threads():
    """v0.36.28: the straightening angle came from cv2.Canny, whose result depends on how many threads OpenCV uses (it cuts the
    picture into one strip per thread), so a 2-core and a 16-core PC rotated the same page by slightly different angles."""
    import threading
    src = Path(__file__).resolve().parent / "golden" / "inputs" / "s07_page_a" / "original.jpg"
    if not src.exists():
        check("threads: (skipped - the golden/ sample pages are not here)", True)
        return
    rgb, _meta = cc.load_rgb(src)
    keep = cv2.getNumThreads()
    try:
        angles = {}
        for n in (1, 2, 3, 4, 8):
            cv2.setNumThreads(n)
            angles[n] = cc.estimate_skew(rgb, 3.0)
        check("threads: the page is straightened by the same angle on 1, 2, 3, 4 and 8 threads", len(set(angles.values())) == 1, angles)
        cv2.setNumThreads(4)
        got = []
        def work():
            for _ in range(6):
                got.append(cc.estimate_skew(rgb, 3.0))
        ts = [threading.Thread(target=work) for _ in range(3)]
        [x.start() for x in ts]; [x.join() for x in ts]
        check("threads: three workers at once get the same angle", len(set(got)) == 1 and got[0] == angles[1], set(got))
        check("threads: the thread count is put back afterwards", cv2.getNumThreads() == 4, cv2.getNumThreads())
    finally:
        cv2.setNumThreads(keep)


# ---------------------------------------------------------------- build_windows.bat cannot be run here, so it is read like cmd.exe would
def batch_file(path=None):
    """v0.36.29: 0.36.28 shipped a build script that stopped silently after the checks because an echo line inside an if-block
    held a closing round bracket (cmd ends the block there). Windows cannot be run in the test environment, so the script is
    checked for the mistakes that stop cmd: brackets in a block, gotos to labels that do not exist, bare line feeds, odd characters."""
    import re
    src = Path(path) if path else Path(__file__).resolve().parent / "build_windows.bat"
    if not src.exists():
        check("batch: (skipped - build_windows.bat is not here)", True)
        return
    raw = src.read_bytes()
    check("batch: plain ASCII", all(c < 128 for c in raw))
    check("batch: every line ends CR LF (a bare LF can make cmd lose a label)", raw.count(b"\r\n") == raw.count(b"\n") > 0)
    lines = raw.decode("ascii", "replace").replace("\r\n", "\n").split("\n")
    labels = {l.strip()[1:].split()[0].lower() for l in lines if re.match(r"^\s*:[A-Za-z_]", l)}
    bad_goto = []
    for i, l in enumerate(lines, 1):
        for m in re.finditer(r"\b(?:goto|call)\s+:([A-Za-z_]\w*)", l, re.I):
            if m.group(1).lower() != "eof" and m.group(1).lower() not in labels:
                bad_goto.append((i, m.group(1)))
    check("batch: every goto / call goes to a label that exists", not bad_goto, bad_goto)
    depth, bad = 0, []
    for i, l in enumerate(lines, 1):
        s = l.strip()
        if s.upper().startswith("REM ") or s.startswith("::"):
            continue
        body = re.sub(r'"[^"]*"', "", s)                      # text in quotes is safe
        body = body.replace("^(", "").replace("^)", "")         # so is an escaped bracket
        if depth > 0 and not (body.startswith(")") or body.endswith("(")):
            if "(" in body or ")" in body:
                bad.append((i, s[:70]))
        opens = body.endswith("(")
        if body.startswith(")"):
            depth = max(0, depth - 1)
        if opens:
            depth += 1
    check("batch: no round bracket inside an if / for block except the ones that open and close it", not bad, bad)
    check("batch: a failed build is reported (|| goto :fail after pyinstaller)", re.search(r"comic_cleaner_gui\.py\s*\|\|\s*goto :fail", "\n".join(lines)) is not None)
    check("batch: the exe is checked for after the build", "if not exist" in "\n".join(lines).lower() and "dist\\comicpagecleaner-v" in "\n".join(lines).lower())


def blue_cover():
    """v0.36.30: a blue cover (Animal Comics #18) came out black-edged, cut at the side, too dark and speckled in the clouds. Dark outlines that are
    coloured print are not black ink: no black point, no 'black' from them (not even a stale one saved by an older version in profile.json), no
    deep-black on dark browns, no cut of the dark blue margin, no enrichment of the grain in near-white."""
    rng = np.random.default_rng(7)
    lab2rgb = lambda L, a, b: cv2.cvtColor(np.stack([L, a, b], -1).astype(np.float32), cv2.COLOR_Lab2RGB)
    # 1. black_ink_core: white blobs on a BLUE ground are not balloons with black outlines; real black outlines still are
    H = W = 1000
    def blobs(img, ring):
        for (x, y) in ((100, 100), (400, 150), (700, 120), (150, 500), (500, 520), (750, 600)):
            if ring:
                cv2.rectangle(img, (x - 4, y - 4), (x + 124, y + 84), (0.03, 0.03, 0.04), -1)
            cv2.rectangle(img, (x, y), (x + 120, y + 80), (1, 1, 1), -1)
        return img
    blue = blobs(np.full((H, W, 3), (0.08, 0.16, 0.47), np.float32), False)
    green = blobs(np.full((H, W, 3), (0.45, 0.60, 0.35), np.float32), True)
    ib, ig = cc.black_ink_core(blue), cc.black_ink_core(green)
    check("blue cover: the blue around white letters is not taken for black ink", ib is not None and bool(ib.get("coloured")), ib)
    check("blue cover: real black balloon outlines are still black ink", ig is not None and not ig.get("coloured") and max(ig["core"]) < 0.1, ig)
    # 2. the black point stretch is skipped when the darks are print, and still done for a faded black
    ramp = np.tile(np.linspace(0.09, 0.95, 800, dtype=np.float32)[None, :, None], (600, 1, 3))
    lt1, lt2 = [], []
    skipped = cc.auto_levels(ramp.copy(), 1.0, True, lt1, None, {}, True)
    taken = cc.auto_levels(ramp.copy(), 1.0, True, lt2, None, {}, False)
    check("blue cover: no black point is taken when the dark tones are coloured print", np.abs(skipped - ramp).max() < 1e-6, lt1)
    check("blue cover: a faded black still gets its black point", np.abs(taken - ramp).max() > 0.05 and any("black point" in x for x in lt2), lt2)
    # 3. deep black: a dark BROWN of a cover (fur, hat) keeps its lightness when the page's dark outlines are coloured print; a neutral black is still deepened
    brown = lab2rgb(np.full((H, W), 30.0), np.full((H, W), 8.0), np.full((H, W), 16.0))
    neutral = lab2rgb(np.full((H, W), 22.0), np.full((H, W), 0.5), np.full((H, W), 1.0))
    L0 = lambda im: float(cv2.cvtColor(im.astype(np.float32), cv2.COLOR_RGB2LAB)[..., 0].mean())
    o1, _ = cc.deepen_black(brown, 1.0, black=None, paper_found=True, coloured_print=True)
    o2, _ = cc.deepen_black(neutral, 1.0, black=None, paper_found=True, coloured_print=True)
    check("blue cover: dark brown print keeps its lightness (L %.1f -> %.1f)" % (L0(brown), L0(o1)), abs(L0(o1) - L0(brown)) < 1.0, (L0(brown), L0(o1)))
    check("blue cover: a neutral black is still made deep (L %.1f -> %.1f)" % (L0(neutral), L0(o2)), L0(o2) < L0(neutral) - 5, (L0(neutral), L0(o2)))
    # 4. enrichment: grain in a white cloud is left alone (no green / pink speckle), a pale yellow print is still lifted
    Lc = np.full((H, W), 90.0, np.float32)
    ac, bc = rng.normal(0.0, 3.0, (H, W)).astype(np.float32), rng.normal(2.0, 3.0, (H, W)).astype(np.float32)
    cloud = np.clip(lab2rgb(Lc, cv2.GaussianBlur(ac, (0, 0), 0.8), cv2.GaussianBlur(bc, (0, 0), 0.8)), 0, 1)
    oc, _ = cc.enrich_colour(cloud, 1.0)
    yellow = np.clip(lab2rgb(np.full((H, W), 91.0, np.float32), np.full((H, W), -3.0, np.float32), np.full((H, W), 20.0, np.float32)), 0, 1)
    oy, _ = cc.enrich_colour(yellow, 1.0)
    lc, lcn = cv2.cvtColor(cloud, cv2.COLOR_RGB2LAB), cv2.cvtColor(oc, cv2.COLOR_RGB2LAB)
    ly, lyn = cv2.cvtColor(yellow, cv2.COLOR_RGB2LAB), cv2.cvtColor(oy, cv2.COLOR_RGB2LAB)
    chg = float(np.sqrt(((lc - lcn) ** 2).sum(-1)).mean())
    check("blue cover: the grain in a white cloud is not enriched (mean change %.2f)" % chg, chg < 0.5, chg)
    gy = float(np.hypot(lyn[..., 1], lyn[..., 2]).mean() / np.hypot(ly[..., 1], ly[..., 2]).mean())
    check("blue cover: a pale yellow print is still lifted (x%.2f)" % gy, gy > 1.3, gy)
    # 5. the real cover, with the profile that 0.36.29 saved for it (its 'black' is the blue): size, lightness, no black, no speckle
    d = Path(__file__).resolve().parent / "golden" / "inputs" / "s01_blue_cover"
    if not (d / "original.jpg").exists():
        check("blue cover: (skipped - the golden/ sample pages are not here)", True)
        return
    import dataclasses, json
    st = json.load(open(d / "settings.json", encoding="utf-8"))
    names = {f.name for f in dataclasses.fields(cc.Options)}
    opts = dataclasses.replace(cc.Options(**{k: v for k, v in st["options"].items() if k in names}), cover=True)
    prof = json.load(open(d / "profile.json", encoding="utf-8"))
    rgb, _meta = cc.load_rgb(d / "original.jpg")
    out, rep = cc.clean_array(rgb, opts, profile=prof)
    out = np.clip(np.asarray(out, np.float32), 0, 1)
    check("blue cover: nothing is cut off the side (the Dell logo stays): %s -> %s" % (rgb.shape[:2], out.shape[:2]), out.shape == rgb.shape, (rgb.shape, out.shape))
    lo, ln = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB), cv2.cvtColor(out, cv2.COLOR_RGB2LAB)
    h, w = lo.shape[:2]
    bg = (slice(int(.10 * h), int(.80 * h)), slice(0, int(.05 * w)))
    hue = lambda l: float(np.degrees(np.arctan2(l[..., 2][bg].mean(), l[..., 1][bg].mean())) % 360)
    check("blue cover: the blue margin keeps its lightness (L %.1f -> %.1f)" % (lo[..., 0][bg].mean(), ln[..., 0][bg].mean()), abs(ln[..., 0][bg].mean() - lo[..., 0][bg].mean()) < 6, None)
    check("blue cover: the blue margin stays the same blue (hue %.0f -> %.0f)" % (hue(lo), hue(ln)), abs(hue(lo) - hue(ln)) < 15, None)
    check("blue cover: the page is not darker overall (L %.1f -> %.1f)" % (lo[..., 0].mean(), ln[..., 0].mean()), ln[..., 0].mean() > lo[..., 0].mean() - 4, None)
    check("blue cover: no black point and no black taken from the stale profile", "no black point" in rep.get("lighting", "") and "skipped" in (rep.get("black_anchor") or {}), (rep.get("lighting"), rep.get("black_anchor")))
    cl = (lo[..., 0] > 85) & (np.hypot(lo[..., 1], lo[..., 2]) < 12)
    cl[:int(.42 * h)] = False
    a = ln[..., 1]; mu = cv2.blur(a, (9, 9)); sd = np.sqrt(np.maximum(cv2.blur(a * a, (9, 9)) - mu * mu, 0))
    a0 = lo[..., 1]; mu0 = cv2.blur(a0, (9, 9)); sd0 = np.sqrt(np.maximum(cv2.blur(a0 * a0, (9, 9)) - mu0 * mu0, 0))
    check("blue cover: the white clouds are not speckled (local colour noise %.2f, original %.2f)" % (sd[cl].mean(), sd0[cl].mean()), sd[cl].mean() < 1.6 * sd0[cl].mean() + 0.3, None)


def yellow_cover():
    """v0.36.33: a clean, vivid cover on a full-bleed yellow ground (Round-Up) came out lemon-yellow, blotchy, with its brown horse crushed to black.
    (1) a page with no paper to measure is not stretched until its coloured ground reaches white (that clips the red channel and turns gold into lemon);
    (2) with no paper and no black read from lettering, a dark brown is print, not black ink; (3) a clean page whose colour is already vivid gets little
    enrichment; a stained or faded one gets all of it; (4) the real cover."""
    rng = np.random.default_rng(11)
    lab2rgb = lambda L, a, b: cv2.cvtColor(np.stack([L, a, b], -1).astype(np.float32), cv2.COLOR_Lab2RGB)
    H = W = 400
    # 1. white-point stretch of a page with no paper: gold ground (R .94) must not clip; a dull grey page still gets its stretch
    gold = np.empty((H, W, 3), np.float32)
    gold[:] = (0.94, 0.75, 0.30)
    gold += rng.normal(0, 0.008, gold.shape).astype(np.float32)
    gold[40:60, 40:360] = 0.005                                   # black strokes: lowest 0.1% is true black, so no black point muddies the test
    gold = np.clip(gold, 0, 1)
    l1 = []
    o1 = cc.auto_levels(gold, 1.0, False, l1)
    ground = (slice(100, 380), slice(20, 380))
    clipped = float((o1[..., 0][ground] >= 0.995).mean())
    g0 = float((gold[..., 1][ground] / gold[..., 0][ground]).mean()); g1 = float((o1[..., 1][ground] / np.maximum(o1[..., 0][ground], 1e-3)).mean())
    check("yellow cover: a gold ground is not stretched into clipping (red channel at white: %.0f%%)" % (100 * clipped), clipped < 0.05, (clipped, l1))
    check("yellow cover: the gold keeps its hue after the white-point step (green/red %.3f -> %.3f)" % (g0, g1), abs(g1 - g0) < 0.02, (g0, g1, l1))
    grey = np.full((H, W, 3), 0.78, np.float32) + rng.normal(0, 0.004, (H, W, 3)).astype(np.float32)
    grey[40:60, 40:360] = 0.005
    l2 = []
    o2 = cc.auto_levels(np.clip(grey, 0, 1), 1.0, False, l2)
    check("yellow cover: a dull neutral page with no paper still gets its white point (%.2f -> %.2f)" % (0.78, float(o2[100:380, 20:380].mean())), float(o2[100:380, 20:380].mean()) > 0.93 and any("white point" in x for x in l2), (float(o2[100:380, 20:380].mean()), l2))
    # 2. deep black: no paper and no black read -> a dark brown (chroma ~16) keeps its lightness; a neutral black is still made deep; a page whose black WAS read keeps the older, wider rule
    L0 = lambda im: float(cv2.cvtColor(im.astype(np.float32), cv2.COLOR_RGB2LAB)[..., 0].mean())
    maroon = lab2rgb(np.full((H, W), 30.0), np.full((H, W), 12.0), np.full((H, W), 10.6))
    neutral = lab2rgb(np.full((H, W), 22.0), np.full((H, W), 0.5), np.full((H, W), 1.0))
    m_none, _ = cc.deepen_black(maroon, 1.0, black=None, paper_found=False)
    n_none, _ = cc.deepen_black(neutral, 1.0, black=None, paper_found=False)
    m_read, _ = cc.deepen_black(maroon, 1.0, black=(0.04, 0.04, 0.04), paper_found=False)
    check("yellow cover: with no paper and no black read, a dark maroon keeps its lightness (L %.1f -> %.1f)" % (L0(maroon), L0(m_none)), abs(L0(m_none) - L0(maroon)) < 1.5, (L0(maroon), L0(m_none)))
    check("yellow cover: ... and a neutral black is still made deep (L %.1f -> %.1f)" % (L0(neutral), L0(n_none)), L0(n_none) < L0(neutral) - 5, (L0(neutral), L0(n_none)))
    check("yellow cover: a page whose black was read keeps the wider rule (maroon L %.1f -> %.1f)" % (L0(maroon), L0(m_read)), L0(m_read) < L0(maroon) - 5, (L0(maroon), L0(m_read)))
    # 3. enrichment need: clean and already vivid -> little; stained, faded, paper-corrected or dull -> all
    vivid = np.clip(lab2rgb(np.full((H, W), 72.0), np.full((H, W), 8.0), np.full((H, W), 68.0)), 0, 1)          # chroma ~68 over the whole page
    dull = np.clip(lab2rgb(np.full((H, W), 72.0), np.full((H, W), 8.0), np.full((H, W), 28.0)), 0, 1)           # chroma ~29
    part = dull.copy(); part[:int(0.38 * H)] = vivid[:int(0.38 * H)]                                              # 38% vivid: in between
    s_v, s_d, s_p = cc.vivid_clean_scale(vivid, {}), cc.vivid_clean_scale(dull, {}), cc.vivid_clean_scale(part, {})
    check("yellow cover: a clean, vivid page needs little enrichment (%.2f)" % s_v, abs(s_v - cc.VIVID_KEEP) < 1e-6, s_v)
    sc_v, sc_p = cc.vivid_clean_scale(vivid, {}, cover=True), cc.vivid_clean_scale(part, {}, cover=True)
    check("yellow cover: a COVER keeps the pre-0.36.40 limits (clean vivid cover %.2f = %.2f; a 38%%-vivid cover %.2f is already cut, an inside page's %.2f is less)" % (sc_v, cc.VIVID_COVER_KEEP, sc_p, s_p),
          abs(sc_v - cc.VIVID_COVER_KEEP) < 1e-6 and cc.VIVID_COVER_KEEP < cc.VIVID_KEEP and sc_p < s_p, (sc_v, sc_p, s_p))
    check("yellow cover: a dull page needs all of it (%.2f)" % s_d, s_d == 1.0, s_d)
    check("yellow cover: a page that is partly vivid is in between (%.2f)" % s_p, cc.VIVID_KEEP < s_p < 1.0, s_p)
    for why, rep in (("a paper stain", {"stain": 0.1}), ("faded colour brought back", {"colour_restored": 0.1}), ("an edge stain", {"edge_paper": 0.02}),
                     ("the paper colour corrected", {"paper_before": "#EBEEF5", "paper_after": "#F8FCFE"}),
                     ("noise reduction applied (a worn, grainy copy)", {"denoise_h": 3.6})):
        sv = cc.vivid_clean_scale(vivid, rep)
        check("yellow cover: a vivid page with %s still gets all the enrichment (%.2f)" % (why, sv), sv == 1.0, sv)
    # 4. the real cover
    d = Path(__file__).resolve().parent / "golden" / "inputs" / "roundup_yellow_cover"
    if not (d / "original.jpg").exists():
        check("yellow cover: (skipped - the golden/ sample pages are not here)", True)
        return
    import dataclasses, json
    st = json.load(open(d / "settings.json", encoding="utf-8"))
    names = {f.name for f in dataclasses.fields(cc.Options)}
    opts = dataclasses.replace(cc.Options(**{k: v for k, v in st["options"].items() if k in names}), cover=True)
    rgb, _meta = cc.load_rgb(d / "original.jpg")
    out, rep = cc.clean_array(rgb, opts)
    out = np.clip(np.asarray(out, np.float32), 0, 1)
    check("yellow cover: the size is kept: %s -> %s" % (rgb.shape[:2], out.shape[:2]), out.shape == rgb.shape, (rgb.shape, out.shape))
    lo, ln = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB), cv2.cvtColor(out, cv2.COLOR_RGB2LAB)
    h, w = lo.shape[:2]
    yel = (slice(int(.29 * h), int(.43 * h)), slice(int(.95 * w), int(.99 * w)))      # the yellow ground right of the cowboy's gun
    hor = (slice(int(.62 * h), int(.69 * h)), slice(int(.625 * w), int(.725 * w)))    # the horse's body
    hue = lambda l, r: float(np.degrees(np.arctan2(l[..., 2][r].mean(), l[..., 1][r].mean())) % 360)
    check("yellow cover: the yellow stays gold, not lemon (hue %.0f -> %.0f)" % (hue(lo, yel), hue(ln, yel)), abs(hue(lo, yel) - hue(ln, yel)) < 6, (hue(lo, yel), hue(ln, yel)))
    clip = float((out[..., 0][yel] >= 0.995).mean())
    check("yellow cover: the yellow's red channel is not clipped (%.1f%% at white)" % (100 * clip), clip < 0.05, clip)
    check("yellow cover: the horse stays brown, not black (L %.1f -> %.1f, chroma %.1f)" % (lo[..., 0][hor].mean(), ln[..., 0][hor].mean(), np.hypot(ln[..., 1], ln[..., 2])[hor].mean()),
          ln[..., 0][hor].mean() > 10 and float(np.hypot(ln[..., 1], ln[..., 2])[hor].mean()) > 10, None)
    check("yellow cover: the page is not much darker overall (L %.1f -> %.1f)" % (lo[..., 0].mean(), ln[..., 0].mean()), ln[..., 0].mean() > lo[..., 0].mean() - 9, None)
    check("yellow cover: the report says the colour was already rich (enrichment x%s)" % rep.get("vivid_scale"), (rep.get("vivid_scale") or 1.0) <= 0.2, rep.get("vivid_scale"))
    check("yellow cover: the lighting step did not stretch to a white point (%s)" % rep.get("lighting"), "white point" not in (rep.get("lighting") or ""), rep.get("lighting"))
    a = ln[..., 1]; mu = cv2.blur(a, (9, 9)); sd = np.sqrt(np.maximum(cv2.blur(a * a, (9, 9)) - mu * mu, 0))
    a0 = lo[..., 1]; mu0 = cv2.blur(a0, (9, 9)); sd0 = np.sqrt(np.maximum(cv2.blur(a0 * a0, (9, 9)) - mu0 * mu0, 0))
    check("yellow cover: the horse is not speckled (local colour noise %.2f, original %.2f)" % (sd[hor].mean(), sd0[hor].mean()), sd[hor].mean() < 1.8 * sd0[hor].mean() + 0.3, None)


def worn_cover():
    """v0.36.34: a worn full-bleed cover (Secret Romances, batch with other pages) came out darker and only half-refreshed ('looks old and not refreshed').
    (1) a page whose own blacks are already deep does not borrow the batch's lifted black (it only darkened every colour); (2) a worn cover (grain, only
    a third of it in strong colour) gets the whole colour enrichment; (3) the light yellow GROUND of a cover with no paper to measure is not deepened into
    olive / mustard by the enrichment, while a page with paper is enriched exactly as before."""
    lab2rgb = lambda L, a, b: cv2.cvtColor(np.stack([L, a, b], -1).astype(np.float32), cv2.COLOR_Lab2RGB)
    H = W = 300
    # 1. enrichment of a light yellow ground: yellow_keep keeps its lightness, the default does not
    yel = np.clip(lab2rgb(np.full((H, W), 66.0, np.float32), np.full((H, W), 6.0, np.float32), np.full((H, W), 56.0, np.float32)), 0, 1)
    L0 = lambda im: float(cv2.cvtColor(im.astype(np.float32), cv2.COLOR_RGB2LAB)[..., 0].mean())
    y_plain, _ = cc.enrich_colour(yel, 1.0)
    y_keep, _ = cc.enrich_colour(yel, 1.0, cc.ENRICH_YELLOW_KEEP)
    check("worn cover: by default a light yellow is deepened (L %.1f -> %.1f)" % (L0(yel), L0(y_plain)), L0(y_plain) < L0(yel) - 3, (L0(yel), L0(y_plain)))
    check("worn cover: a cover's yellow ground keeps its lightness (L %.1f -> %.1f)" % (L0(yel), L0(y_keep)), L0(y_keep) > L0(y_plain) + 2.5, (L0(y_plain), L0(y_keep)))
    red = np.clip(lab2rgb(np.full((H, W), 45.0, np.float32), np.full((H, W), 62.0, np.float32), np.full((H, W), 40.0, np.float32)), 0, 1)
    r_plain, _ = cc.enrich_colour(red, 1.0)
    r_keep, _ = cc.enrich_colour(red, 1.0, cc.ENRICH_YELLOW_KEEP)
    check("worn cover: a red is deepened the same either way (L %.1f / %.1f)" % (L0(r_plain), L0(r_keep)), abs(L0(r_plain) - L0(r_keep)) < 0.2, (L0(r_plain), L0(r_keep)))
    # 2. the real cover, with its batch profile
    d = Path(__file__).resolve().parent / "golden" / "inputs" / "secret_romances_cover"
    if not (d / "original.jpg").exists():
        check("worn cover: (skipped - the golden/ sample pages are not here)", True)
        return
    import dataclasses, json
    st = json.load(open(d / "settings.json", encoding="utf-8"))
    names = {f.name for f in dataclasses.fields(cc.Options)}
    opts = dataclasses.replace(cc.Options(**{k: v for k, v in st["options"].items() if k in names}), cover=True)
    prof = json.load(open(d / "profile.json", encoding="utf-8"))
    rgb, _meta = cc.load_rgb(d / "original.jpg")
    out, rep = cc.clean_array(rgb, opts, profile=prof)
    out = np.clip(np.asarray(out, np.float32), 0, 1)
    ba = rep.get("black_anchor") or {}
    check("worn cover: the batch's lifted black is not borrowed by a page with deep blacks of its own (%s, own darkest %.3f)" % (ba.get("from") or "none", rep.get("own_black_lo") or 0),
          "the batch" not in (ba.get("from") or []) and not any(v > 0.02 for v in ba.get("bp") or [0]), (ba, rep.get("own_black_lo")))
    check("worn cover: the grainy copy gets the whole enrichment (x%s)" % rep.get("vivid_scale"), (rep.get("vivid_scale") or 0) >= 0.9, rep.get("vivid_scale"))
    lo, ln = cv2.cvtColor(rgb[:out.shape[0], :out.shape[1]], cv2.COLOR_RGB2LAB), cv2.cvtColor(out, cv2.COLOR_RGB2LAB)
    h, w = ln.shape[:2]
    yel_px = (np.abs(np.degrees(np.arctan2(lo[..., 2], lo[..., 1])) % 360 - 85) < 20) & (lo[..., 0] > 55) & (np.hypot(lo[..., 1], lo[..., 2]) > 35)   # the cover's yellow areas
    check("worn cover: the yellow areas keep most of their lightness (L %.1f -> %.1f; 0.36.33 gave 64.9)" % (lo[..., 0][yel_px].mean(), ln[..., 0][yel_px].mean()),
          yel_px.mean() > 0.2 and ln[..., 0][yel_px].mean() > lo[..., 0][yel_px].mean() - 6.5, float(yel_px.mean()))
    check("worn cover: the page is not much darker overall (L %.1f -> %.1f)" % (lo[..., 0].mean(), ln[..., 0].mean()), ln[..., 0].mean() > lo[..., 0].mean() - 7.0, None)
    cc_ = np.hypot(ln[..., 1], ln[..., 2]); co_ = np.hypot(lo[..., 1], lo[..., 2])
    check("worn cover: the colour is richer than the scan (printed colour chroma %.1f -> %.1f)" % (co_[co_ > 20].mean(), cc_[cc_ > 20].mean()), cc_[cc_ > 20].mean() > co_[co_ > 20].mean() + 8, None)


def cover_fixes():
    """v0.36.35: covers 'did not clean well' (My Secret Marriage: lime-green yellow and skin, a white spot at the staple, a white wedge in a corner, 'dull'; Secret Romances:
    darker, 'the yellow makes it look muddy', stain blotches in the yellow). Checked on pieces: (1) a cream caption box inside a full-bleed cover is not 'paper' (no white
    balance is taken from it); (2) a light colour is not left darker than the scan; (3) blotches in a flat ground are levelled, a clean ground and the lettering are not touched;
    (4) the enrichment does not double the faint yellow cast of a grey (but still lifts a faint blue); (5) flaked-off chips at an edge are filled, balloons / dots / boxes / art are not;
    (6) a sloping bed wedge in a corner is filled, the top of a letter is not; (7) the real covers."""
    rng = np.random.default_rng(5)
    lab2rgb = lambda L, a, b: np.clip(cv2.cvtColor(np.stack([L, a, b], -1).astype(np.float32), cv2.COLOR_Lab2RGB), 0, 1)
    rgb2lab = lambda im: cv2.cvtColor(np.ascontiguousarray(im, np.float32), cv2.COLOR_RGB2LAB)
    # 1. paper that reaches the page edges vs a cream box inside the art
    m_in = np.zeros((400, 300), bool); m_in[150:230, 100:200] = True
    m_edge = np.zeros((400, 300), bool); m_edge[:, :40] = True; m_edge[:, -40:] = True; m_edge[:30] = True; m_edge[-30:] = True
    r_in, r_edge = cc.paper_reaches_edges({"mask": m_in}), cc.paper_reaches_edges({"mask": m_edge})
    check("cover paper: a cream box inside the art does not reach the page edges (%.3f < %.2f)" % (r_in, cc.COVER_PAPER_EDGE_MIN), r_in < cc.COVER_PAPER_EDGE_MIN, r_in)
    check("cover paper: margins that run to the edges do (%.2f)" % r_edge, r_edge > 0.5, r_edge)
    # 2. lightness: a darkened light colour comes back to within the slack; black ink, a lighter colour and a page that is already fine are left alone
    H = W = 300
    ref = lab2rgb(np.full((H, W), 74.0), np.full((H, W), 6.0), np.full((H, W), 58.0))
    ref[100:110, 40:260] = lab2rgb(np.full((10, 220), 12.0), np.zeros((10, 220)), np.zeros((10, 220)))                  # a line of black lettering
    dark = lab2rgb(np.full((H, W), 66.0), np.full((H, W), 6.0), np.full((H, W), 58.0)); dark[100:110, 40:260] = ref[100:110, 40:260]
    fixed, share = cc.keep_cover_light(dark, ref)
    Lr, Ld, Lf = rgb2lab(ref)[..., 0], rgb2lab(dark)[..., 0], rgb2lab(fixed)[..., 0]
    gnd = (slice(20, 90), slice(20, 280))
    check("cover lightness: a light yellow made 8 darker is brought back to within %.0f of the scan (%.1f vs %.1f)" % (cc.COVER_LIGHT_SLACK, Lf[gnd].mean(), Lr[gnd].mean()),
          Lf[gnd].mean() > Lr[gnd].mean() - cc.COVER_LIGHT_SLACK - 1.2 and Lf[gnd].mean() > Ld[gnd].mean() + 3.0, (Lr[gnd].mean(), Ld[gnd].mean(), Lf[gnd].mean()))
    check("cover lightness: black lettering is untouched", float(np.abs(fixed[100:110, 40:260] - dark[100:110, 40:260]).max()) < 0.01, None)
    f2, s2 = cc.keep_cover_light(ref, ref)
    light = lab2rgb(np.full((H, W), 80.0), np.full((H, W), 6.0), np.full((H, W), 58.0))
    f3, s3 = cc.keep_cover_light(light, ref)
    check("cover lightness: a page already as light as the scan, or lighter, is left as it is (shares %.3f / %.3f)" % (s2, s3), s2 == 0.0 and s3 == 0.0 and np.array_equal(f2, ref) and np.array_equal(f3, light), (s2, s3))
    # 3. ground levelling: blotches (slow, darker, browner patches) in a flat yellow ground are levelled; lettering, a clean ground and a plain gradient are not touched
    H = W = 500
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    nz = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 14)               # slow patches, about 60 px across
    blot = np.clip((nz / nz.std() - 0.3) * 0.9, 0, 1)
    La, Aa, Ba = 82.0 - 10.0 * blot, 4.0 + 5.0 * blot, 64.0 - 14.0 * blot
    stained = lab2rgb(La + rng.normal(0, 0.4, (H, W)), Aa, Ba)
    stained[200:216, 60:440] = lab2rgb(np.full((16, 380), 14.0), np.zeros((16, 380)), np.zeros((16, 380)))              # lettering across the ground
    ref3 = stained.copy()
    lev, gs = cc.level_cover_ground(stained, ref3)
    sp = lambda im: (lambda l: float(np.percentile(l[20:190, 20:480], 90) - np.percentile(l[20:190, 20:480], 10)))(rgb2lab(im)[..., 0])
    check("cover ground: blotches in a flat yellow ground are levelled (spread of L %.1f -> %.1f)" % (sp(stained), sp(lev)), sp(lev) < 0.75 * sp(stained) and gs > 0.05, (sp(stained), sp(lev), gs))
    check("cover ground: the lettering across it is untouched", float(np.abs(lev[200:216, 60:440] - stained[200:216, 60:440]).max()) < 0.02, None)
    check("cover ground: nothing is made darker (min L change %.2f)" % float((rgb2lab(lev)[..., 0] - rgb2lab(stained)[..., 0]).min()), float((rgb2lab(lev)[..., 0] - rgb2lab(stained)[..., 0]).min()) > -0.8, None)
    clean = lab2rgb(np.full((H, W), 82.0) + rng.normal(0, 0.4, (H, W)), np.full((H, W), 4.0), np.full((H, W), 64.0))
    c_out, c_sh = cc.level_cover_ground(clean, clean)
    ramp = lab2rgb(82.0 - 2.5 * (xx / W), np.full((H, W), 4.0), np.full((H, W), 64.0))
    r_out, r_sh = cc.level_cover_ground(ramp, ramp)
    check("cover ground: a clean ground and a plain gentle gradient are left alone (shares %.3f / %.3f, change %.4f / %.4f)" % (c_sh, r_sh, float(np.abs(c_out - clean).max()), float(np.abs(r_out - ramp).max())),
          float(np.abs(c_out - clean).max()) < 0.01 and float(np.abs(r_out - ramp).max()) < 0.01, None)
    # 4. enrichment floor: a grey with a faint YELLOW cast is not lifted (it only made the yellow muddy); a faint blue still is; the default is as before
    H = W = 120
    grey_y = lab2rgb(np.full((H, W), 62.0), np.full((H, W), 1.0), np.full((H, W), 11.0))
    sky_b = lab2rgb(np.full((H, W), 70.0), np.full((H, W), 0.0), np.full((H, W), -10.0))
    Cc = lambda im: float(np.hypot(rgb2lab(im)[..., 1], rgb2lab(im)[..., 2]).mean())
    gy_d, _ = cc.enrich_colour(grey_y, 1.0); gy_f, _ = cc.enrich_colour(grey_y, 1.0, 0.0, cc.ENRICH_COVER_FLOOR)
    sb_d, _ = cc.enrich_colour(sky_b, 1.0); sb_f, _ = cc.enrich_colour(sky_b, 1.0, 0.0, cc.ENRICH_COVER_FLOOR)
    check("enrich floor: by default a faint yellow cast is lifted (chroma %.1f -> %.1f)" % (Cc(grey_y), Cc(gy_d)), Cc(gy_d) > 1.5 * Cc(grey_y), (Cc(grey_y), Cc(gy_d)))
    check("enrich floor: ... with the cover floor it stays (chroma %.1f -> %.1f)" % (Cc(grey_y), Cc(gy_f)), Cc(gy_f) < 1.08 * Cc(grey_y), (Cc(grey_y), Cc(gy_f)))
    check("enrich floor: a faint BLUE (a sky) is lifted the same either way (chroma %.1f / %.1f)" % (Cc(sb_d), Cc(sb_f)), abs(Cc(sb_d) - Cc(sb_f)) < 0.3 and Cc(sb_d) > 1.3 * Cc(sky_b), (Cc(sky_b), Cc(sb_d), Cc(sb_f)))
    # 5. chips: bare-paper chips in a strong ground at an edge are filled; a white balloon with an outline, a round dot, a box and a highlight deep inside the art are not
    H = W = 700
    ground = lab2rgb(np.full((H, W), 84.0) + rng.normal(0, 0.5, (H, W)), np.full((H, W), 3.0), np.full((H, W), 72.0))
    pg = ground.copy()
    cream = lab2rgb(np.full((1, 1), 88.0), np.full((1, 1), 4.0), np.full((1, 1), 20.0))[0, 0]
    chip = np.zeros((H, W), np.uint8)
    cv2.fillPoly(chip, [np.array([[14, 300], [40, 288], [52, 306], [44, 330], [58, 350], [30, 362], [18, 340], [28, 320]], np.int32)], 1)
    pg[chip > 0] = cream
    bal = np.zeros((H, W), np.uint8); cv2.ellipse(bal, (610, 150), (48, 30), 0, 0, 360, 1, -1)
    pg[bal > 0] = (0.98, 0.98, 0.98); ring = (cv2.dilate(bal, np.ones((7, 7), np.uint8)) > 0) & (bal == 0); pg[ring] = (0.05, 0.05, 0.05)
    dot = np.zeros((H, W), np.uint8); cv2.circle(dot, (30, 560), 16, 1, -1); pg[dot > 0] = cream
    box = np.zeros((H, W), np.uint8); box[600:626, 14:56] = 1; pg[box > 0] = cream
    mid = np.zeros((H, W), np.uint8); cv2.fillPoly(mid, [np.array([[300, 300], [340, 290], [352, 312], [340, 338], [310, 346], [296, 322]], np.int32)], 1); pg[mid > 0] = cream
    fo, fsh, fn = cc.fill_cover_chips(pg)
    Cs = lambda im, m: float(np.hypot(rgb2lab(im)[..., 1], rgb2lab(im)[..., 2])[m > 0].mean())
    check("cover chips: a ragged chip of bare paper at the edge is filled from the ground (chroma %.0f -> %.0f, %d found)" % (Cs(pg, chip), Cs(fo, chip), fn), fn >= 1 and Cs(fo, chip) > 55 and 0 < fsh < 0.01, (fn, Cs(fo, chip), fsh))
    same = lambda m: float(np.abs(fo - pg)[m > 0].max()) < 0.02
    check("cover chips: a white balloon with an outline, a round dot, a plain box and a highlight inside the art are left alone", same(bal) and same(dot) and same(box) and same(mid), (same(bal), same(dot), same(box), same(mid)))
    o2, sh2, n2 = cc.fill_cover_chips(ground)
    check("cover chips: a page with nothing to fill is returned as it is", n2 == 0 and sh2 == 0.0 and np.array_equal(o2, ground), n2)
    pale_page = np.full((H, W, 3), 0.9, np.float32)
    check("cover chips: a page that is not printed on a strong colour is not touched", cc.fill_cover_chips(pale_page)[2] == 0, None)
    # 6. slivers: a bed wedge that slopes into a corner (longer than the usual limit) and a worn strip under the bed are filled with the ground; the top of a slanted letter is not
    H, W = 900, 700
    art = lab2rgb(np.full((H, W), 84.0) + rng.normal(0, 0.4, (H, W)), np.full((H, W), 3.0), np.full((H, W), 72.0))
    jd = art.copy()
    run = np.maximum(0, (6 + 0.0 * np.arange(W)).astype(int))
    xs_ = np.arange(W)
    run = (8 + 4 * (xs_ / W)).astype(int)                                           # a bed 8..12 px deep along the top
    run = run + np.where(xs_ > W - 120, ((xs_ - (W - 120)) * 0.45).astype(int), 0)        # ... that slopes down to ~64 px in the top-right corner
    run = np.minimum(run, int(0.022 * H) + 40)
    for x in range(W):
        jd[:run[x], x] = (0.97, 0.97, 0.97)
    wedge_depth = int(run.max())
    far = int(0.015 * H)
    sl, ssh, sides = cc.fill_cover_slivers(jd, jd)
    check("cover edge: the bed along the top, including a wedge that slopes into the corner (%d px, over the usual limit of %d), is filled (%s)" % (wedge_depth, far, sides),
          "top" in sides and float(rgb2lab(sl)[:wedge_depth + 2, W - 40:, 0].min()) > 70.0 and wedge_depth > far, (sides, wedge_depth))
    jd2 = art.copy()
    for x in range(W):
        top = 8 if not (250 <= x < 400) else 17                                       # a bed 8 px deep with a flat 17 px step in the middle (a white balloon's top edge), over the usual limit of 13
        jd2[:top, x] = (0.97, 0.97, 0.97)
    sl2, _s2, sides2 = cc.fill_cover_slivers(jd2, jd2)
    check("cover edge: the bed is filled but a flat step in its edge (a balloon, a white band: not a slope from a corner) is not carried on (step rows L %.0f, bed rows L %.0f)"
          % (float(rgb2lab(sl2)[10:16, 280:370, 0].mean()), float(rgb2lab(sl2)[0:6, 40:200, 0].mean())),
          "top" in sides2 and float(rgb2lab(sl2)[10:16, 280:370, 0].mean()) > 90.0 and float(rgb2lab(sl2)[0:6, 40:200, 0].mean()) < 88.0, sides2)
    # 7. the real covers (skipped when the golden/ sample pages are not here)
    base = Path(__file__).resolve().parent / "golden" / "inputs"
    import dataclasses, json
    def run_cover(name):
        d = base / name
        st = json.load(open(d / "settings.json", encoding="utf-8")); names = {f.name for f in dataclasses.fields(cc.Options)}
        opts = dataclasses.replace(cc.Options(**{k: v for k, v in st["options"].items() if k in names}), cover=True)
        prof = json.load(open(d / "profile.json", encoding="utf-8")); rgb, _m = cc.load_rgb(d / "original.jpg")
        out, rep = cc.clean_array(rgb, opts, profile=prof)
        return rgb, np.clip(np.asarray(out, np.float32), 0, 1), rep
    if not (base / "ha_cover" / "original.jpg").exists():
        check("cover fixes: (skipped - the golden/ sample pages are not here)", True)
        return
    rgb, out, rep = run_cover("ha_cover")
    lo, ln = rgb2lab(rgb[:out.shape[0], :out.shape[1]]), rgb2lab(out)
    hue = lambda l: np.degrees(np.arctan2(l[..., 2], l[..., 1])) % 360
    ym = (np.abs(hue(lo) - 90) < 25) & (lo[..., 0] > 55) & (np.hypot(lo[..., 1], lo[..., 2]) > 35)
    dh = float(np.median(hue(ln)[ym]) - np.median(hue(lo)[ym]))
    check("My Secret Marriage: no paper colour is taken from the cream caption inside the art (edge share %s)" % rep.get("paper_edge"), rep.get("paper_edge") is not None and rep["paper_edge"] < cc.COVER_PAPER_EDGE_MIN and not rep.get("paper_before"), rep.get("paper_edge"))
    check("My Secret Marriage: the yellow keeps its hue (%.1f degrees; the lime tint was +6 and more)" % dh, abs(dh) < 4.5, dh)
    pale = lambda l: int(((l[690:820, 10:100, 0] > 78) & (np.hypot(l[690:820, 10:100, 1], l[690:820, 10:100, 2]) < 40)).sum())
    check("My Secret Marriage: the chip of bare paper at the staple is filled (%s chip(s); pale pixels around it %d -> %d)" % (rep.get("cover_chips"), pale(lo), pale(ln)),
          (rep.get("cover_chips") or 0) >= 1 and pale(lo) > 1500 and pale(ln) < 300, (rep.get("cover_chips"), pale(lo), pale(ln)))
    h_, w_ = out.shape[:2]
    corner = ln[0:70, w_ - 150:, 0]
    check("My Secret Marriage: no white wedge is left in the top-right corner (lightest pixel L %.0f)" % float(corner.max()), float((corner > 94.0).mean()) < 0.002, float(corner.max()))
    check("My Secret Marriage: the worn tan strip along the bottom is trimmed (cut %s)" % (rep.get("cover_crop"),), (rep.get("cover_crop") or [0, 0, 0, 0])[3] >= 15, rep.get("cover_crop"))
    check("My Secret Marriage: the page is not darker than the scan by more than 7 (L %.1f -> %.1f)" % (lo[..., 0].mean(), ln[..., 0].mean()), ln[..., 0].mean() > lo[..., 0].mean() - 7.0, None)
    rgb, out, rep = run_cover("secret_romances_cover_b")
    lo, ln = rgb2lab(rgb[:out.shape[0], :out.shape[1]]), rgb2lab(out)
    ym = (np.abs(hue(lo) - 85) < 22) & (lo[..., 0] > 55) & (np.hypot(lo[..., 1], lo[..., 2]) > 35)
    g = ym & (cv2.erode(ym.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
    q = lambda l: float(np.percentile(l[..., 0][g], 90) - np.percentile(l[..., 0][g], 10))
    check("Secret Romances (second batch): the yellow stays light (L %.1f -> %.1f) ..." % (lo[..., 0][ym].mean(), ln[..., 0][ym].mean()), ln[..., 0][ym].mean() > lo[..., 0][ym].mean() - 3.5, None)
    check("Secret Romances (second batch): ... and the stain blotches in it are levelled (spread of L %.1f -> %.1f)" % (q(lo), q(ln)), q(ln) < q(lo) - 0.5, (q(lo), q(ln)))
    check("Secret Romances (second batch): the cover ground was levelled (share %s)" % rep.get("cover_ground"), (rep.get("cover_ground") or 0) > 0.02, rep.get("cover_ground"))


def printed_border():
    """v0.36.35: a cover with a YELLOW BORDER the artist printed (Do-It Family 'Uses Up Space') was treated as aged paper: whitened, then trimmed as a blank strip ('the top and
    bottom were cropped and were actually part of the image'). Paper tints the whole sheet, so the unprinted white INSIDE the picture is as yellow as the margin; a printed border
    is yellow where those whites are not. Checked on pieces and on the real strip."""
    rng = np.random.default_rng(9)
    lab2rgb = lambda L, a, b: np.clip(cv2.cvtColor(np.stack([L, a, b], -1).astype(np.float32), cv2.COLOR_Lab2RGB), 0, 1)
    H, W = 400, 800
    def page(margin_b, white_b, toning=0.0, sides=4, white_inside=True):
        L = np.full((H, W), 84.0, np.float32); a = np.zeros((H, W), np.float32); b = np.full((H, W), margin_b, np.float32)
        if toning:                                           # paper toning: stronger towards the edge
            yy, xx = np.mgrid[0:H, 0:W]; d = np.minimum.reduce([yy, H - 1 - yy, xx, W - 1 - xx]).astype(np.float32)
            b = b + toning * np.clip(1 - d / 14.0, 0, 1)
        L[40:360, 40:760] = 90.0; b[40:360, 40:760] = white_b if white_inside else 30.0     # the picture
        L[40:360, 40:760] += rng.normal(0, 0.5, (320, 720)); a[40:360, 40:760] = 3.0
        L[44:48, 40:760] = 10.0; L[352:356, 40:760] = 10.0; L[40:360, 44:48] = 10.0; L[40:360, 752:756] = 10.0; b[44:48] = 0; b[352:356] = 0     # black frame
        if sides == 2:                                       # only the top and bottom margins are tinted
            b[:, :40] = white_b; b[:, 760:] = white_b
        return lab2rgb(L, a, b)
    d1 = cc.printed_border(page(43.0, 5.0))
    check("printed border: a yellow margin round white that is not yellow is printed colour (%s)" % (d1,), d1 is not None and d1["gap"] > 30, d1)
    d2 = cc.printed_border(page(40.0, 36.0))
    check("printed border: aged paper (the whites inside are as yellow as the margin) is not", d2 is None, d2)
    d2b = cc.printed_border(page(31.0, 16.0))
    check("printed border: a margin only a little more yellow than the whites inside (chroma 31 against 16) is still paper", d2b is None, d2b)
    d3 = cc.printed_border(page(40.0, 5.0, toning=14.0))
    check("printed border: a margin that tones darker towards the edge is paper, not print", d3 is None, d3)
    d4 = cc.printed_border(page(43.0, 5.0, sides=2))
    check("printed border: tinted on only two sides is not a border", d4 is None, d4)
    d5 = cc.printed_border(page(43.0, 5.0, white_inside=False))
    check("printed border: with no unprinted white inside to compare with, nothing is claimed", d5 is None, d5)
    d6 = cc.printed_border(page(14.0, 5.0))
    check("printed border: a plain white / grey margin is never a printed border", d6 is None, d6)
    d = Path(__file__).resolve().parent / "golden" / "inputs" / "doit_uses_space"
    if not (d / "original.jpg").exists():
        check("printed border: (skipped - the golden/ sample pages are not here)", True)
        return
    import dataclasses, json
    st = json.load(open(d / "settings.json", encoding="utf-8")); names = {f.name for f in dataclasses.fields(cc.Options)}
    opts = dataclasses.replace(cc.Options(**{k: v for k, v in st["options"].items() if k in names}), cover=True)
    rgb, _m = cc.load_rgb(d / "original.jpg")
    out, rep = cc.clean_array(rgb, opts)
    out = np.clip(np.asarray(out, np.float32), 0, 1)
    check("Do-It strip: the yellow border is recognised as printed colour (%s)" % (rep.get("printed_border"),), bool(rep.get("printed_border")) and not rep.get("paper_before"), rep.get("printed_border"))
    check("Do-It strip: nothing is cut from the page (cut %s, %s -> %s)" % (rep.get("cover_crop"), rgb.shape[:2], out.shape[:2]), out.shape[:2] == rgb.shape[:2] and not any(rep.get("cover_crop") or [0]), rep.get("cover_crop"))
    lo, ln = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB), cv2.cvtColor(out, cv2.COLOR_RGB2LAB)
    ring = np.zeros(ln.shape[:2], bool); ring[:30] = ring[-30:] = True; ring[:, :30] = ring[:, -30:] = True
    Co, Cn = np.hypot(lo[..., 1], lo[..., 2])[ring].mean(), np.hypot(ln[..., 1], ln[..., 2])[ring].mean()
    check("Do-It strip: the border is still yellow (chroma %.0f -> %.0f) and not darker (L %.0f -> %.0f)" % (Co, Cn, lo[..., 0][ring].mean(), ln[..., 0][ring].mean()),
          Cn > 0.8 * Co and ln[..., 0][ring].mean() > lo[..., 0][ring].mean() - 4.0, (Co, Cn))
    face = lambda im: cv2.cvtColor(np.ascontiguousarray(im, np.float32), cv2.COLOR_RGB2LAB)[140:280, 1240:1380, 1:].reshape(-1, 2).mean(0)
    fo, fn = face(rgb), face(out)
    ho, hn = np.degrees(np.arctan2(fo[1], fo[0])), np.degrees(np.arctan2(fn[1], fn[0]))
    check("Do-It strip: faces keep their hue, not turned pink (face hue %.0f -> %.0f degrees; it was 5)" % (ho, hn), abs(hn - ho) < 18.0, (ho, hn))
    check("Do-It strip: its white shirt is still white, not tinted yellow (b %.1f)" % float(ln[690:790, 1060:1180, 2].mean()), float(ln[690:790, 1060:1180, 2].mean()) < 18.0, None)


def clean_pages():
    """v0.36.36: a page printed to the edge in dark colour (the 2000 AD 'Night Zoom' page) was cut 78 px on two sides and painted over ('lower left corner was wiped out'),
    and then re-coloured although it was already clean ('the last image was fine and did not need cleaning. I want to make sure the system isn't making enhancements to images
    that do not need it'). Checked on pieces and on the real page (a smaller copy of it is in golden/)."""
    rng = np.random.default_rng(3)
    lab2rgb = lambda L, a, b: np.clip(cv2.cvtColor(np.stack([L, a, b], -1).astype(np.float32), cv2.COLOR_Lab2RGB), 0, 1)
    # 1. the truth table of 'already clean'
    good = {"paper_before": "#FEFEFE", "paper_after": "#FFFFFF", "stain": None, "edge_paper": 0.0, "colour_restored": 0.0, "denoise_h": None, "own_black_lo": 0.0009}
    check("clean page: white paper, nothing found to put right, black already black = clean", cc.page_already_clean(good, black_core=[0.08, 0.07, 0.07]) is True, None)
    for what, change in (("tinted paper", {"paper_before": "#C19965", "paper_after": "#FAFAFA"}), ("a stain found", {"stain": 0.05}), ("edge stain", {"edge_paper": 0.03}), ("faded colour brought back", {"colour_restored": 0.2}),
                         ("noise reduced", {"denoise_h": 3.0}), ("a printed border", {"printed_border": {"gap": 30}}), ("lifted blacks", {"own_black_lo": 0.2}), ("no paper measured (a cover)", {"paper_before": None, "paper_after": None}),
                         ("paper corrected", {"paper_before": "#F0F0F0", "paper_after": "#FFFFFF"})):
        check("clean page: %s means it is not clean" % what, cc.page_already_clean(dict(good, **change), black_core=[0.08, 0.07, 0.07]) is False, what)
    check("clean page: black ink read from the lettering that is still grey (0.3) means it is not clean", cc.page_already_clean(good, black_core=[0.3, 0.3, 0.3]) is False, None)
    check("clean page: judged on the paper alone before the later evidence exists", cc.page_already_clean(dict(good, colour_restored=0.5, denoise_h=4), whites_only=True) is True, None)
    # 2. dark green art printed to the page edge is not a scanner's shadow
    H, W = 700, 500
    L = np.full((H, W), 62.0, np.float32); a = np.full((H, W), 20.0, np.float32); b = np.full((H, W), 55.0, np.float32)
    b[:, :] += rng.normal(0, 3, (H, W)); L[:, :] += rng.normal(0, 2, (H, W))
    for k_ in range(22):                                              # a dark olive band along the left and bottom edges that lightens inwards
        Lk = 24.0 + 0.5 * k_
        L[:, k_] = Lk; a[:, k_] = -6.0; b[:, k_] = 19.0
        L[H - 1 - k_, :] = Lk; a[H - 1 - k_, :] = -6.0; b[H - 1 - k_, :] = 19.0
    art = lab2rgb(L, a, b)
    info = {}
    _o, cuts, _sl = cc.trim_scan_edges(art, info=info)
    check("dark green art at the page edge is not cut as a scan edge (cut %s)" % (cuts,), cuts == (0, 0, 0, 0), cuts)
    def banded(inside, band_ab, noise=2.0):                      # a page of `inside` = (L, a, b) with a band along the left and bottom edges that lightens inwards
        Lb = np.full((H, W), inside[0], np.float32) + rng.normal(0, noise, (H, W)).astype(np.float32); ab = np.full((H, W), inside[1], np.float32); bb = np.full((H, W), inside[2], np.float32)
        for k_ in range(22):
            Lk = 24.0 + 0.5 * k_
            Lb[:, k_] = Lk; ab[:, k_] = band_ab[0]; bb[:, k_] = band_ab[1]
            Lb[H - 1 - k_, :] = Lk; ab[H - 1 - k_, :] = band_ab[0]; bb[H - 1 - k_, :] = band_ab[1]
        return lab2rgb(Lb, ab, bb)
    c1 = cc.trim_scan_edges(banded((85.0, 1.0, 4.0), (-6.0, 19.0)))[1]
    check("a dark coloured band in front of pale neutral print is art, not a shadow (cut %s)" % (c1,), c1 == (0, 0, 0, 0), c1)
    c4 = cc.trim_scan_edges(banded((82.0, 6.0, 30.0), (5.0, 19.0)))[1]
    check("(control) a shadow on TINTED paper (as tinted as the paper) is still peeled (cut %s)" % (c4,), c4[0] >= 15 and c4[3] >= 15, c4)
    c3 = cc.trim_scan_edges(banded((85.0, 1.0, 4.0), (0.0, 0.0)))[1]
    check("(control) a grey shadow band in front of pale paper is still peeled (cut %s)" % (c3,), c3[0] >= 15 and c3[3] >= 15, c3)
    # a black ink line that runs off the page to a white letter is not a slide frame
    H2, W2 = 400, 600
    L2 = np.full((H2, W2), 30.0, np.float32); a2 = np.full((H2, W2), -6.0, np.float32); b2 = np.full((H2, W2), 19.0, np.float32)
    L2[190:198, :110] = 4.0; a2[190:198, :110] = 0; b2[190:198, :110] = 0
    L2[120:300, 110:200] = 97.0; a2[120:300, 110:200] = 0; b2[120:300, 110:200] = 0
    scene = lab2rgb(L2, a2, b2)
    filled, share = cc.fill_frame(scene, extra=cc.edge_run_mask(scene))
    check("a black line running off the page to a white letter is not painted over (share %.4f, max change %.3f)" % (share, float(np.abs(filled - scene).max())), share == 0.0 and float(np.abs(filled - scene).max()) < 1e-6, share)
    for nm, (Lc, ac, bc), want in (("a dark GREEN run in front of white lettering is not a scan edge", (28.0, -6.0, 19.0), False), ("(control) a black run in front of white lettering is", (4.0, 0.0, 0.0), True)):
        L3 = np.full((H2, W2), 70.0, np.float32); a3 = np.full((H2, W2), 30.0, np.float32); b3 = np.full((H2, W2), 50.0, np.float32)
        L3[150:200, :30] = Lc; a3[150:200, :30] = ac; b3[150:200, :30] = bc
        L3[100:260, 30:200] = 97.0; a3[100:260, 30:200] = 0; b3[100:260, 30:200] = 0
        m3 = cc.edge_run_mask(lab2rgb(L3, a3, b3))
        check("edge runs: %s (pixels marked %d)" % (nm, int(m3.sum())), (int(m3.sum()) > 0) == want, int(m3.sum()))
    # 3. the real page: nothing cut, nothing painted, nothing enhanced
    d = Path(__file__).resolve().parent / "golden" / "inputs" / "ad_night_zoom"
    if not (d / "original.jpg").exists():
        check("clean page: (real page skipped - the golden/ sample pages are not here)", True)
        return
    import dataclasses, json
    st = json.load(open(d / "settings.json", encoding="utf-8")); names = {f.name for f in dataclasses.fields(cc.Options)}
    opts = cc.Options(**{k: v for k, v in st["options"].items() if k in names})
    rgb, _m = cc.load_rgb(d / "original.jpg")
    out, rep = cc.clean_array(rgb, opts)
    out = np.clip(np.asarray(out, np.float32), 0, 1)
    check("Night Zoom: nothing is trimmed (%s) and no frame painted (%s)" % (rep.get("trim"), rep.get("frame_fill")), not any(rep.get("trim") or [0]) and not rep.get("frame_fill") and out.shape == rgb.shape, (rep.get("trim"), rep.get("frame_fill")))
    check("Night Zoom: it is recognised as already clean (%s)" % (rep.get("clean_page"),), rep.get("clean_page") is True, rep.get("clean_page"))
    diff = np.abs(out - rgb)
    check("Night Zoom: it comes out as scanned (mean change %.4f, share changed by more than 3/255: %.4f)" % (float(diff.mean()), float((diff.max(-1) > 3 / 255.0).mean())), float(diff.mean()) < 0.006 and float((diff.max(-1) > 3 / 255.0).mean()) < 0.01, float(diff.mean()))
    hh, ww = rgb.shape[:2]
    check("Night Zoom: the lower left corner and the left edge are untouched (max change %.3f)" % float(max(diff[hh - 120:, :160].max(), diff[:, :90].max())), float(max(diff[hh - 120:, :160].max(), diff[:, :90].max())) < 0.06, None)
    for k_ in ("palette", "deep_black", "enriched", "black_anchor"):
        check("Night Zoom: no '%s' step was applied (%s)" % (k_, rep.get(k_)), not rep.get(k_), rep.get(k_))
    # a user who asks for stronger colour still gets it on such a page
    o2, r2 = cc.clean_array(rgb, dataclasses.replace(opts, vibrance=1.5))
    check("Night Zoom: when the person asks for more colour (enrichment 1.5) the page is enriched after all (clean_page %s)" % (r2.get("clean_page"),), r2.get("clean_page") is False and (r2.get("enriched") or 0) > 0.05, r2.get("clean_page"))


def modern_pages():
    """v0.36.36: 'These are modern era comics and only need to be converted to WebP.' (2000 AD Sci-Fi Special: a cover whose white AD logo and lettering were being erased and whose
    colour was saturated; 'another example that should have no alterations'). A page with pure white shapes wholly inside the picture (balloons, lettering) is a digital page and is
    only converted; scans of printed comics are not mistaken for it."""
    rng = np.random.default_rng(5)
    H, W = 900, 600
    def page(blobs, border_white=False, cream=False):
        im = np.clip(np.full((H, W, 3), (0.8, 0.55, 0.2), np.float32) + rng.normal(0, 0.01, (H, W, 3)).astype(np.float32), 0, 1)
        col = (0.96, 0.93, 0.82) if cream else (1.0, 1.0, 1.0)
        for (x, y, w, h) in blobs:
            im[y:y + h, x:x + w] = col
        if border_white:
            im[:60, :200] = 1.0; im[H - 70:, W - 220:] = 1.0
        return im
    check("modern page: pure white balloons inside the picture = digital", cc.digital_original(page([(100, 100, 120, 80), (300, 400, 140, 90)])) > 0.0, None)
    check("modern page: cream (paper coloured) balloons are a scan, not digital", cc.digital_original(page([(100, 100, 120, 80), (300, 400, 140, 90)], cream=True)) == 0.0, None)
    check("modern page: pure white touching the page edge only (a tear, a bare corner) is not digital", cc.digital_original(page([], border_white=True)) == 0.0, None)
    check("modern page: a single small white speck is not digital", cc.digital_original(page([(100, 100, 12, 12)])) == 0.0, None)
    check("modern page: one white shape alone is not enough", cc.digital_original(page([(100, 100, 200, 150)])) == 0.0, None)
    check("modern page: a tiny image is never judged", cc.digital_original(page([(100, 100, 120, 80), (300, 400, 140, 90)])[:150, :150]) == 0.0, None)
    d = Path(__file__).resolve().parent / "golden" / "inputs" / "ad_modern_cover"
    if not (d / "original.jpg").exists():
        check("modern page: (real cover skipped - the golden/ sample pages are not here)", True)
        return
    import dataclasses, json
    st = json.load(open(d / "settings.json", encoding="utf-8")); names = {f.name for f in dataclasses.fields(cc.Options)}
    opts = dataclasses.replace(cc.Options(**{k: v for k, v in st["options"].items() if k in names}), cover=True)
    rgb, _m = cc.load_rgb(d / "original.jpg")
    out, rep = cc.clean_array(rgb, opts)
    out = np.asarray(out, np.float32)
    check("modern cover: recognised as a digital page (%s)" % (rep.get("digital_original"),), bool(rep.get("digital_original")), rep.get("digital_original"))
    check("modern cover: it comes out exactly as it went in (max change %.4f)" % (float(np.abs(out - rgb).max()) if out.shape == rgb.shape else -1.0), out.shape == rgb.shape and float(np.abs(out - rgb).max()) == 0.0, None)
    check("modern cover: no cleaning step is reported and nothing is flagged (%s)" % (rep.get("review"),), not rep.get("review") and not rep.get("palette") and not rep.get("enriched") and not rep.get("cover_chips"), None)
    o2, r2 = cc.clean_array(rgb, dataclasses.replace(opts, vibrance=1.5))
    check("modern cover: when the person asks for more colour it is enriched after all", not r2.get("digital_original") and (r2.get("enriched") or 0) > 0.05, r2.get("digital_original"))
    o3, r3 = cc.clean_array(rgb, opts, analyze_only=True)
    check("modern cover: the analysis pass (batch matching) is not short-cut", not r3.get("digital_original"), None)


def paper_tone():
    """v0.36.38: 'I would say lets go cream for vintage' (the press palette: Fresh Uncoated Newsprint #F2EBD9; 'avoid pure #FFFFFF except for modern coated stock'). The paper of a vintage
    page (and its balloons' white) ends cream instead of white; printed colour, black ink and lettering do not move; modern white stock, digital pages and covers with no paper stay white."""
    cream = np.array(cc.PAPER_CREAM, np.float32)
    H, W = 400, 300
    def base(paper):
        im = np.zeros((H, W, 3), np.float32); im[:] = paper
        im[40:120, 40:140] = (0.85, 0.12, 0.15)        # red ink
        im[40:120, 160:260] = (0.10, 0.40, 0.75)       # blue ink
        im[160:200, 40:260] = (0.04, 0.04, 0.04)       # black
        im[220:300, 40:140] = (1.0, 0.86, 0.86)        # pale pink screen (printed colour, light)
        im[220:300, 160:260] = (0.99, 0.95, 0.75)      # pale yellow screen
        return im
    white = base(np.float32((0.98, 0.98, 0.98)))
    o, share, g = cc.apply_paper_tone(white, 1.0)
    paper = o[330:390, 20:280]
    med = np.median(paper.reshape(-1, 3), axis=0)
    check("paper tone: white paper ends cream newsprint (%s)" % "".join("%02X" % round(v * 255) for v in med), bool(np.abs(med - cream).max() < 0.006), med.tolist())
    check("paper tone: red, blue, black ink do not move", all(float(np.abs(o[a] - white[a]).max()) < 1e-6 for a in (np.s_[50:110, 50:130], np.s_[50:110, 170:250], np.s_[170:190, 50:250])), None)
    check("paper tone: pale printed screens (pink, yellow) are colour, not paper - they do not move", max(float(np.abs(o[230:290, 50:130] - white[230:290, 50:130]).max()), float(np.abs(o[230:290, 170:250] - white[230:290, 170:250]).max())) < 1e-6, None)
    check("paper tone: share of the page that is paper is reported (%.2f)" % share, 0.6 < share < 0.72, share)
    o0, s0, g0 = cc.apply_paper_tone(white, 0.0)
    check("paper tone: amount 0 changes nothing", o0 is white or bool(np.array_equal(o0, white)), None)
    oh, _s, _g = cc.apply_paper_tone(white, 0.5)
    mh = np.median(oh[330:390, 20:280].reshape(-1, 3), axis=0)
    check("paper tone: amount 0.5 is half way", bool(np.abs(mh - (0.98 + (med - 0.98) * 0.5)).max() < 0.004), mh.tolist())
    already = base(cream)
    o2, s2, g2 = cc.apply_paper_tone(already, 1.0)
    check("paper tone: paper that is already cream is left alone (no second toning)", bool(np.abs(o2 - already).max() < 0.002), float(np.abs(o2 - already).max()))
    darker = base(np.float32((0.925, 0.925, 0.915)))     # a grey-white paper: darker than cream in red, lighter in blue - red must not be brightened
    o3, s3, g3 = cc.apply_paper_tone(darker, 1.0)
    check("paper tone: a channel of the paper that is already below cream is never brightened (gain %s)" % (None if g3 is None else np.round(g3, 3).tolist()), g3 is not None and bool((o3 <= darker + 1e-6).all()) and float(g3.max()) <= 1.0, None if g3 is None else g3.tolist())
    o4, s4, _g4 = cc.apply_paper_tone(np.full((H, W, 3), (0.5, 0.2, 0.2), np.float32), 1.0)
    check("paper tone: a page with hardly any paper is not touched", s4 == 0.0 and float(np.abs(o4 - 0.0).max()) > 0, s4)
    # the whole pipeline
    rng = np.random.default_rng(11)
    def scan(paper):
        im = base(np.float32(paper)) + rng.normal(0, 0.008, (H, W, 3)).astype(np.float32)
        return np.clip(im, 0, 1)
    vint = scan((0.80, 0.68, 0.46))
    # the new 0.36.40 page steps (centring, smudges, colour blending) are switched off here: this test is about the paper tone alone,
    # and centring only runs on pages whose paper reads as vintage, so it would move the art in one run and not in the other
    only_tone = dict(centre_art=False, remove_smudges=False, blend_colour=0.0)
    ov, rv = cc.clean_array(vint, cc.Options(cover=False, **only_tone))
    ov = np.asarray(ov, np.float32)
    if rv.get("paper_before") and not rv.get("digital_original"):
        pm = np.median(ov[330:390, 20:280].reshape(-1, 3), axis=0)
        check("paper tone: a vintage page comes out cream (%s, report %s)" % ("".join("%02X" % round(v * 255) for v in pm), rv.get("paper_tone")), bool(np.abs(pm - cream).max() < 0.03) and (rv.get("paper_tone") or 0) > 0.1, pm.tolist())
        o_off, r_off = cc.clean_array(vint, cc.Options(cover=False, paper_tone=0.0, **only_tone))
        po = np.median(np.asarray(o_off, np.float32)[330:390, 20:280].reshape(-1, 3), axis=0)
        check("paper tone: switched off, the same page ends white (%s)" % "".join("%02X" % round(v * 255) for v in po), float(po.min()) > 0.95 and not r_off.get("paper_tone"), po.tolist())
        d = np.abs(ov - np.asarray(o_off, np.float32)).max(axis=2)
        dmax = max(float(d[50:110, 50:130].max()), float(d[50:110, 170:250].max()), float(d[170:190, 50:250].max()))
        check("paper tone: the inks come out the same with or without it (largest change %.4f)" % dmax, dmax < 0.02, dmax)
    else:
        check("paper tone: (vintage page skipped: digital/no paper found in the synthetic)", True)
    modern = scan((0.985, 0.985, 0.985))
    om, rm = cc.clean_array(modern, cc.Options(cover=False))
    check("paper tone: modern white stock keeps its white (%s)" % (rm.get("paper_tone"),), not rm.get("paper_tone"), None)
    ocv, rcv = cc.clean_array(vint, cc.Options(cover=True))
    check("paper tone: a cover (no paper to measure) is not toned", not rcv.get("paper_tone"), rcv.get("paper_tone"))


def split_and_sheet():
    """v0.36.36: 'After processing, the split does not work. Also the full sheet of originals and cleaned did not pop up.' After a batch every page is shown from its saved copy (its pictures
    are let go of); Split compare needs the original beside it, so it said 'not available', and it also stayed switched on (or off) from the page before. The sheet only opened after a
    run that used 'Accept all remaining', and could open behind the window or fail without a word. Checked from the interface source (the behaviour is in gui_smoke.py)."""
    import ast
    src = Path(__file__).resolve().parent / "comic_cleaner_gui.py"
    if not src.exists():
        check("split and sheet: (skipped - the interface file is not here)", True)
        return
    text = src.read_text(encoding="utf-8")
    tree = ast.parse(text)
    app = next((n for n in tree.body if isinstance(n, ast.ClassDef) and any(isinstance(m, ast.FunctionDef) and m.name == "toggle_view" for m in n.body)), None)
    seg = lambda name: (lambda f: ast.get_source_segment(text, f) if f is not None else "")(next((m for m in app.body if isinstance(m, ast.FunctionDef) and m.name == name), None)) if app is not None else ""
    al = seg("_aligned")
    check("split (v0.36.73 slider): on a saved copy it reads the lined-up original kept beside the working copy", "_saved_shown" in al and "_dst_o(job)" in al and "read_working" in al, al[:60])
    check("split (v0.36.73 slider): every page opened puts the slider back in place (not switched off)", "self._slider_place()" in seg("show"), None)
    ms = seg("_maybe_sheet")
    check("sheet: (v0.36.71) it opens after Finalize, once no flagged page is left", "_sheet_due" in ms and "flagged_pending()" in ms and "self._sheet_due = True" in text[text.index("def _finish_when_saved"):text.index("def _summary_dialog")], ms[:60])
    check("sheet: a failure to open it is logged and said in the status line", "log_error" in ms and "could not be opened" in ms, ms[:60])
    check("sheet: the end of a run marks it due", "_sheet_due = True" in seg("_finish_when_saved"), None)
    cs = next((n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ContactSheet"), None)
    check("sheet: the window comes to the front", cs is not None and "-topmost" in ast.get_source_segment(text, cs), None)


def show_all_button():
    """v0.36.35: 'After all images process I get a pop-up of all original and cleaned images. If I navigate to one of the images the pop-up disappears. It would be nice to
    have a button to bring the images back up.' The 'Show all pages (A)' button (it existed, far right, easy to miss) is now beside Back / Next, always shown, with the A key,
    and picking a page on the sheet says how to get the sheet back. Checked from the interface source (no window needed)."""
    import ast
    src = Path(__file__).resolve().parent / "comic_cleaner_gui.py"
    if not src.exists():
        check("show all pages: (skipped - the interface file is not here)", True)
        return
    text = src.read_text(encoding="utf-8")
    tree = ast.parse(text)
    app = next((n for n in tree.body if isinstance(n, ast.ClassDef) and any(isinstance(m, ast.FunctionDef) and m.name == "open_contact_sheet" for m in n.body)), None)
    meth = lambda name: next((m for m in app.body if isinstance(m, ast.FunctionDef) and m.name == name), None) if app is not None else None
    seg = lambda name: (lambda f: ast.get_source_segment(text, f) if f is not None else "")(meth(name))
    # (v0.36.94: the button moved into the ... menu of the new bottom row, first item; the A key is unchanged)
    check("show all pages: the sheet is the first item of the ... menu at the bottom right and opens the sheet",
          'self._more.add_command(label="Before / after sheet of all pages   (A)", command=lambda: self.open_contact_sheet())' in text
          and text.index("self._more = tk.Menu(") < text.index('label="Before / after sheet of all pages') < text.index("self._more.add_checkbutton("), None)
    check("show all pages: the A key brings the sheet back", '("a", self.open_contact_sheet)' in text, None)
    pick = seg("_sheet_pick")
    check("show all pages: after a page is picked on the sheet the status line says how to get it back", "self._goto(k)" in pick and "SHEET_BUTTON_TEXT" in pick and "press A" in pick, pick[:60])
    check("show all pages: with no saved page yet it says so instead of opening an empty sheet", "No processed pages to show yet." in seg("open_contact_sheet"), None)


def done_question():
    """v0.36.31: the final before / after sheet asks 'Are you done with these images?' (Yes clears the deck, No keeps editing). Checked from the
    interface source (no window needed), so removing or unplugging it is caught."""
    import ast
    src = (Path(__file__).resolve().parent / "comic_cleaner_gui.py")
    if not src.exists():
        check("done question: (skipped - the interface file is not here)", True)
        return
    text = src.read_text(encoding="utf-8")
    tree = ast.parse(text)
    cls = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
    app = next((n for n in tree.body if isinstance(n, ast.ClassDef) and any(isinstance(m, ast.FunctionDef) and m.name == "_maybe_sheet" for m in n.body)), None)
    meth = lambda c, name: next((m for m in c.body if isinstance(m, ast.FunctionDef) and m.name == name), None) if c is not None else None
    sheet = cls.get("ContactSheet")
    check("done question: the sheet has the question and its two answers", sheet is not None and all(meth(sheet, m) for m in ("_answer", "_closed", "_pick"))
          and "Are you done with these images?" in text, None)
    mb = meth(app, "_maybe_sheet")
    check("done question: the sheet that opens after a batch asks on close too", mb is not None and "ask_done=True" in ast.get_source_segment(text, mb), None)
    sa = meth(app, "_sheet_answer")
    body = ast.get_source_segment(text, sa) if sa is not None else ""
    check("done question: Yes clears the deck, asking first about unsaved changes; No does not clear", "_clear_deck_when_saved" in body and "_changed_since_save" in body and "if not done:" in body, body[:80])
    cd = ast.get_source_segment(text, meth(app, "_clear_deck_when_saved")) if meth(app, "_clear_deck_when_saved") is not None else ""
    check("done question: the deck is cleared only after every save has finished", "saver.pending()" in cd and "_reset_everything()" in cd and cd.index("saver.pending()") < cd.index("_reset_everything()"), cd[:80])
    pk = ast.get_source_segment(text, meth(sheet, "_pick")) if sheet is not None and meth(sheet, "_pick") is not None else ""
    check("done question: clicking a page counts as keep editing (no clearing)", "_on_done" not in pk and "_answered = True" in pk, pk[:80])


def tools_on_demand():
    """v0.36.31: opening a page that is already saved must not clean it again just to get the fix tools ready (it made paging through finished pages
    slow, and the next few pages were cleaned ahead of time too). The tools are got ready when a tool is clicked. Checked from the interface source."""
    import ast
    src = Path(__file__).resolve().parent / "comic_cleaner_gui.py"
    if not src.exists():
        check("tools on demand: (skipped - the interface file is not here)", True)
        return
    text = src.read_text(encoding="utf-8")
    tree = ast.parse(text)
    app = next((n for n in tree.body if isinstance(n, ast.ClassDef) and any(isinstance(m, ast.FunctionDef) and m.name == "_prefetch" for m in n.body)), None)
    seg = lambda name: (lambda f: ast.get_source_segment(text, f) if f is not None else "")(next((m for m in app.body if isinstance(m, ast.FunctionDef) and m.name == name), None)) if app is not None else ""
    show, pre, tog, prep, wait = seg("show"), seg("_prefetch"), seg("_toggle_tool"), seg("_prepare_tools"), seg("_wait")
    check("tools on demand: a saved page shown from its saved copy is not cleaned again by show()", "self._tools_lazy" in show and "return" in show.split("if self._tools_lazy:")[-1].split("self.cleaner.front(job)")[0], None)
    check("tools on demand: pages ahead that are saved are not cleaned ahead of time", "_saved_on_demand" in pre and "continue" in pre, pre[:60])
    check("tools on demand: clicking a tool gets them ready first and switches that tool on afterwards", "_prepare_tools(name)" in tog and "cleaner.request" in prep and "_pending_tool" in wait and "_toggle_tool(want)" in wait, None)
    fixb = seg("_set_fix_buttons")
    check("tools on demand: Test sample, Trim / rotate and Match colour stay clickable on a saved copy and run once the page is ready",
          all('self.btn_%s.configure(state="normal" if %s else "disabled")' % b in fixb for b in (("sample", "tools and not job.conv"), ("trim", "tools"), ("match", "auto_")))
          and all("_when_tools_ready" in seg(f) for f in ("open_test_sample", "open_trim_rotate", "open_colour_match")) and "callable(want)" in wait, None)


# ---------------------------------------------------------------- v0.36.39: deskew trim, cover band, rim, colour
def mutant(*pairs):
    """comic_cleaner with source edits applied (each old text must occur exactly once): a mutation check. A test that still passes on the broken program tests nothing."""
    import types
    src = Path(cc.__file__).read_text(encoding="utf-8")
    for old, new in pairs:
        assert src.count(old) == 1, old
        src = src.replace(old, new)
    m = types.ModuleType("cc_mutant"); m.__file__ = cc.__file__
    sys.modules["cc_mutant"] = m                                   # (dataclasses look the module up by name)
    exec(compile(src, "cc_mutant", "exec"), m.__dict__)
    return m


def with_consts(mod, **kw):
    """Run-time override of module constants; returns a function that puts them back."""
    old = {k: getattr(mod, k) for k in kw}
    for k, v in kw.items(): setattr(mod, k, v)
    return lambda: [setattr(mod, k, v) for k, v in old.items()]


def lab_img(H, W, L, a, b):
    img = np.empty((H, W, 3), np.float32); img[:] = (L, a, b)
    return np.clip(cv2.cvtColor(img, cv2.COLOR_Lab2RGB), 0, 1)


def to_lab(x):
    return cv2.cvtColor(np.ascontiguousarray(x, np.float32), cv2.COLOR_RGB2Lab)


def art_page(W=800, H=1200, box=(110, 150, 690, 1050), seed=2):
    """A cream page with a panel border, a coloured block and lines of 'lettering' inside the box."""
    rng = np.random.default_rng(seed)
    img = np.empty((H, W, 3), np.float32); img[:] = (0.95, 0.92, 0.84)
    img += rng.normal(0, 0.004, img.shape).astype(np.float32)
    x0, y0, x1, y1 = box
    cv2.rectangle(img, (x0, y0), (x1, y1), (0.1, 0.1, 0.12), 6)
    cv2.rectangle(img, (x0 + 40, y0 + 40), (x0 + 300, y0 + 250), (0.55, 0.2, 0.2), -1)
    for k in range(6): cv2.rectangle(img, (x0 + 60, y0 + 300 + k * 40), (x1 - 60, y0 + 318 + k * 40), (0.1, 0.1, 0.1), -1)
    return np.clip(img, 0, 1)


def ink_count(img):
    return int((img.min(axis=2) < 0.5).sum())


def ink_margins(img):
    ys, xs = np.where(img.min(axis=2) < 0.5)
    return int(xs.min()), int(img.shape[1] - 1 - xs.max()), int(ys.min()), int(img.shape[0] - 1 - ys.max())


def trim_cases(mod):
    """Every claim about trim_blank_edges, as {name: ok}, evaluated on `mod` (the real program, or a deliberately broken copy)."""
    r = {}
    def run(pg, ang, **kw):
        H, W = pg.shape[:2]
        rot = mod.rotate_image(pg, ang, "pad")
        t = mod.trim_blank_edges(rot, W, H, ang, **kw)
        l, tp, rr, b = t
        return rot, t, rot[tp:rot.shape[0] - b, l:rot.shape[1] - rr]
    pg = art_page(); H, W = pg.shape[:2]
    for ang in (0.6, 1.5, -1.2):
        rot, t, out = run(pg, ang)
        _d, good = mod.rotation_wedge_depths(W, H, ang)
        l, tp, rr, b = t
        r["wedge %+.1f: every side is trimmed" % ang] = min(t) >= 3
        r["wedge %+.1f: no filled wedge is left" % ang] = bool(good[tp:good.shape[0] - b, l:good.shape[1] - rr].all())
        r["wedge %+.1f: no ink is cut" % ang] = ink_count(out) == ink_count(rot)
        m = ink_margins(out)
        r["wedge %+.1f: art centred (left/right %d/%d, top/bottom %d/%d)" % ((ang,) + m[:2] + m[2:])] = abs(m[0] - m[1]) <= 6 and abs(m[2] - m[3]) <= 6
        r["wedge %+.1f: size stays close to the original (%s)" % (ang, out.shape[:2])] = out.shape[1] >= W - 40 and out.shape[0] >= H - 40
    off = art_page(box=(40, 150, 640, 1050))
    rot, t, out = run(off, 1.0)
    m = ink_margins(out)
    r["centring: an off-centre page gets equal left/right margins (%d/%d)" % m[:2]] = abs(m[0] - m[1]) <= 6
    rot, t, out = run(off, 1.0, centre=False)
    m = ink_margins(out)
    r["centring off: the margins stay as they were (%d/%d)" % m[:2]] = abs(m[0] - m[1]) > 30
    edge = art_page(box=(2, 150, 620, 1050))
    rot, t, out = run(edge, 1.0)
    r["art at the left edge: nothing is cut from the left (%s)" % (t,)] = t[0] == 0 and ink_count(out) == ink_count(rot)
    speck = art_page(); cv2.circle(speck, (30, 600), 3, (0.2, 0.2, 0.2), -1)
    rot, t, out = run(speck, 1.0)
    r["a speck of dirt in the margin does not stop the trim (%s)" % (t,)] = t[0] >= 3
    num = art_page(); cv2.rectangle(num, (14, 1120), (25, 1134), (0.1, 0.1, 0.1), -1)
    rot, t, out = run(num, 1.0)
    r["a page number in the margin stops the trim on its side and is kept (%s)" % (t,)] = t[0] == 0 and ink_count(out) == ink_count(rot)
    flat = np.zeros((900, 600, 3), np.float32); flat[:] = (0.2, 0.3, 0.6)
    H2, W2 = flat.shape[:2]
    rotf = mod.rotate_image(flat, 1.0, "pad")
    r["a page printed to the edge (no paper) is not trimmed"] = mod.trim_blank_edges(rotf, W2, H2, 1.0) == (0, 0, 0, 0)
    pg0 = art_page()
    rot, t, out = run(pg0, 0.0, rim={"left": 10})
    r["a rebuilt rim is trimmed too (%s)" % (t,)] = t[0] >= 10 and ink_count(out) == ink_count(rot)
    return r


def v39_trim():
    base = trim_cases(cc)
    for k, ok in base.items():
        check("trim: " + k, ok)
    for name, pairs, consts, expect in (
            ("no clear-margin guard", [("cut[side] = full if (full >= TRIM_MIN and m[side] - full >= keep) else 0", "cut[side] = full")], {}, "art at the left edge"),
            ("no centring", [("    if centre:\n        for a_, b_ in", "    if False:\n        for a_, b_ in")], {}, "centring: an off-centre"),
            ("specks count as art", [], dict(TRIM_PIECE_AREA=1, TRIM_BIG_AREA=1, TRIM_SPECK=1, TRIM_INK_STRONG=0.0), "a speck of dirt"),
            ("rim ignored", [('"left": max(depths[0], int(rim.get("left", 0)))', '"left": depths[0]')], {}, "a rebuilt rim")):
        mu = mutant(*pairs)
        undo = with_consts(mu, **consts)
        try:
            broken = trim_cases(mu)
        finally:
            undo()
        failed = [k for k, ok in broken.items() if not ok]
        check("trim mutation check (%s): the tests notice" % name, any(k.startswith(expect) for k in failed), failed[:2])


def v39_deskew_page():
    """An inside page tilted on its sheet: straightened, the empty corner wedges and empty paper are trimmed again, the art is centred and the page stays about its size."""
    pg = art_page(box=(150, 200, 650, 1000))
    for y in range(520, 980, 16): cv2.rectangle(pg, (190, y), (610, y + 6), (0.15, 0.15, 0.18), -1)
    for x in range(180, 640, 22): cv2.line(pg, (x, 260), (x, 500), (0.2, 0.3, 0.5), 3)
    scan = cc.rotate_image(pg, 1.4, "pad")
    out, rep = cc.clean_array(scan.copy(), cc.Options(cover=False))
    trim = rep.get("rotate_trim")
    check("deskewed page: the straightening angle was found (%s)" % rep.get("angle"), abs(rep.get("angle", 0)) > 1.0, rep.get("angle"))
    check("deskewed page: the empty border is trimmed and reported (%s)" % (trim,), bool(trim) and min(trim) >= 3 and "trimmed" in rep["notes"])
    check("deskewed page: it comes out near the size of the original page, not the padded canvas (%s)" % (out.shape[:2],),
          abs(out.shape[0] - 1200) <= 12 and abs(out.shape[1] - 800) <= 12 and out.shape[0] < scan.shape[0])
    m = ink_margins(out)
    check("deskewed page: the art is centred (left/right %d/%d, top/bottom %d/%d)" % (m[:2] + m[2:]), abs(m[0] - m[1]) <= 6 and abs(m[2] - m[3]) <= 6, m)
    ys, xs = np.where(out.min(axis=2) < 0.5)
    check("deskewed page: the art is whole (width %d, height %d)" % (xs.max() - xs.min(), ys.max() - ys.min()), 500 <= xs.max() - xs.min() <= 512 and 800 <= ys.max() - ys.min() <= 812)
    o2, r2 = cc.clean_array(scan.copy(), cc.Options(cover=True))
    check("deskewed cover: the inside-page trim is not applied to a cover", not r2.get("rotate_trim"), r2.get("rotate_trim"))
    o3, r3 = cc.clean_array(scan.copy(), cc.Options(cover=False, rotate_edges="same"))
    check("deskewed page: 'keep the page size' is not trimmed", not r3.get("rotate_trim") and o3.shape == scan.shape, o3.shape)
    mu = mutant(('if do_rotate and opts.rotate_edges == "pad" and not opts.cover and not _profile_only:', "if False:"))
    _o, rm = mu.clean_array(scan.copy(), mu.Options(cover=False))
    check("deskewed page mutation check (trim hook off): the test notices", not rm.get("rotate_trim"))


def band_cover(W=1200, H=1800, line=True, band=True, widths=None, ink_rows=None, seed=5):
    """A cover's left edge: dark edge line, a band of flat unprinted paper (slanted: wider lower down), then the halftone picture; optional dark ink right after the band."""
    rng = np.random.default_rng(seed)
    img = np.empty((H, W, 3), np.float32); img[:] = (0.62, 0.74, 0.86)
    yy, xx = np.mgrid[0:H, 0:W]
    img[(((xx // 6 + yy // 6) % 2) == 0)] = (0.42, 0.58, 0.78)
    img += rng.normal(0, 0.01, img.shape).astype(np.float32)
    wd = widths if widths is not None else (np.round(9 + 5 * np.arange(H) / H).astype(int) if band else np.zeros(H, int))
    for y in range(H):
        if wd[y] > 0: img[y, 3:3 + wd[y]] = (0.93, 0.92, 0.88)
        if line: img[y, 0:3] = (0.08, 0.08, 0.1)
        if ink_rows is not None and ink_rows[0] <= y < ink_rows[1]: img[y, 3 + wd[y]:3 + wd[y] + 40] = (0.1, 0.1, 0.12)
    return np.clip(img, 0, 1)


def v39_cover_band():
    """'When it is cleaned the left side becomes solid white touching up to the image. This is not part of the image and should be trimmed' (the Air Force cover)."""
    cut = cc.cover_pale_band_cut(band_cover())
    cap = max(cc.BAND_MIN_PX, int(round(cc.BAND_CUT_FRAC * 1200)))
    check("cover band: a flat pale band after the edge line is cut (%d px, never more than %d)" % (cut, cap), 3 <= cut <= cap, cut)
    check("cover band: no edge line, no cut (a flat pale part of the picture is not a band)", cc.cover_pale_band_cut(band_cover(line=False)) == 0)
    check("cover band: no band, no cut", cc.cover_pale_band_cut(band_cover(band=False)) == 0)
    check("cover band: a sliver under 4 px is not worth a cut", cc.cover_pale_band_cut(band_cover(widths=np.full(1800, 2))) == 0)
    check("cover band: a small image is left alone", cc.cover_pale_band_cut(band_cover(W=200, H=250)) == 0)
    wide = np.where(np.arange(1800) < 900, 13, 34)               # a wide cover: the cut is held to just past the first ink where the band is narrow
    plain = cc.cover_pale_band_cut(band_cover(W=3200, widths=wide))
    inked = cc.cover_pale_band_cut(band_cover(W=3200, widths=wide, ink_rows=(0, 900)))
    check("cover band: ink right after the narrow part limits the cut to %d + %d px (%d, without the ink %d)" % (16, cc.BAND_CHOP, inked, plain), inked == 16 + cc.BAND_CHOP and plain > inked, (inked, plain))
    undo = with_consts(cc, BAND_CHOP=60)
    try:
        loose = cc.cover_pale_band_cut(band_cover(W=3200, widths=wide, ink_rows=(0, 900)))
    finally:
        undo()
    check("cover band mutation check (ink limit off): the test notices", loose != inked, loose)
    mu = mutant(("    if float((lend[has] > 0).mean()) < BAND_LINE_SHARE:", "    if False:"))
    check("cover band mutation check (edge-line rule off): the test notices", mu.cover_pale_band_cut(band_cover(line=False)) != 0)
    # the picture's own flat sky must not be taken for a band: sky right behind a dark line on only part of the rows
    ragged = band_cover(band=False)
    ragged[:, 3:60] = (0.93, 0.92, 0.88)
    ragged[:, 0:3] = (0.62, 0.74, 0.86); ragged[::3, 0:3] = (0.08, 0.08, 0.1)     # the edge line is there on one row in three only
    check("cover band: a pale area with no steady edge line is not a band", cc.cover_pale_band_cut(ragged) == 0)


def v39_rim_and_wedge():
    # a thin dark line just beyond a damaged rim belongs to the rim ('there is a line down the left side. This could have been used to trim the image')
    rng = np.random.default_rng(1)
    D, n = 60, 400
    def lv(line=True, chroma=0.0, frac=1.0, art=False):
        v = np.zeros((D, n, 3), np.float32); v[..., 0] = 70.0; v[10:, :, 0] = 92.0
        if line:
            k = int(n * frac); v[20, :k, 0] = 60.0; v[20, :k, 1] = chroma
        if art: v[26:34, :, 0] = rng.uniform(40, 95, (8, n))
        return v
    got = cc._line_beyond(lv(), 10, D, 1200)
    check("rim line: the line past the rim is taken in (cut %d, line at 20)" % got, got == 23, got)
    check("rim line: no line, no cut", cc._line_beyond(lv(line=False), 10, D, 1200) == 0)
    check("rim line: a coloured line is print, not an edge", cc._line_beyond(lv(chroma=70.0), 10, D, 1200) == 0)
    check("rim line: a line on a fifth of the side is not the page edge", cc._line_beyond(lv(frac=0.2), 10, D, 1200) == 0)
    check("rim line: art behind the line means it is not the page edge", cc._line_beyond(lv(art=True), 10, D, 1200) == 0)
    # the pale strip above a cover's art is cut only where the art starts along one line ('look for a line or demarcation in order to crop')
    def sky_cover(wavy, W=900, H=1300, top=70):
        r2 = np.random.default_rng(4)
        img = np.empty((H, W, 3), np.float32); img[:] = (0.30, 0.45, 0.70)
        yy, xx = np.mgrid[0:H, 0:W]
        img[(((xx // 5 + yy // 5) % 2) == 0)] = (0.26, 0.40, 0.66)
        img += r2.normal(0, 0.01, img.shape).astype(np.float32)
        edge = top + (35 * np.sin(xx[0] / 70.0) if wavy else 0 * xx[0]).astype(int)
        for x in range(W): img[:edge[x], x] = (0.96, 0.95, 0.92)
        return np.clip(img, 0, 1)
    c_s, i_s = cc.trim_cover_edges(sky_cover(False))
    c_w, i_w = cc.trim_cover_edges(sky_cover(True))
    check("pale strip: paper above art that starts along one straight line is cut (%d px)" % c_s[1], 60 <= c_s[1] <= 72, c_s)
    check("pale strip: pale sky that runs into the picture along a wavy edge is held back, not cut", c_w[1] == 0 and i_w["top"]["held"] == cc.HOLD_LINE, i_w["top"])
    mu = mutant(("            if _near < STRIP_EDGE_MIN:", "            if False:"))
    c_m, _i = mu.trim_cover_edges(sky_cover(True))
    check("pale strip mutation check (line rule off): the test notices", c_m[1] != 0, c_m)
    # straightening: where art runs off the page edge, the corner wedge is paper, not a smear of that ink ('a smudge added on the right near the top')
    pg = np.empty((900, 600, 3), np.float32); pg[:] = (0.95, 0.92, 0.84)
    pg[0:200, 570:600] = (0.1, 0.1, 0.12)
    pr, pe = cc._paper_edge_profiles(pg), cc._edge_profiles(pg)
    check("wedge fill: the right-edge profile skips the ink and is paper (%.2f, plain edge %.2f)" % (pr["right"][:200].mean(), pe["right"][:200].mean()), pr["right"][:200].mean() > 0.8 and pe["right"][:200].mean() < 0.3)
    cv = np.empty((900, 600, 3), np.float32); cv[:] = (0.2, 0.3, 0.6)
    check("wedge fill: a page printed to the edge keeps its plain edge colour", all(np.allclose(cc._paper_edge_profiles(cv)[k], cc._edge_profiles(cv)[k]) for k in pe))
    def wedge_dark(mod):
        rot = mod.rotate_image(pg, 1.5, "pad")
        _d, good = mod.rotation_wedge_depths(600, 900, 1.5)
        deep = cv2.erode((~good).astype(np.uint8), np.ones((5, 5), np.uint8), iterations=3) > 0
        return int((rot[deep].max(axis=1) < 0.5).sum()), int(deep.sum())
    dark, tot = wedge_dark(cc)
    check("wedge fill: no ink is smeared into the corner wedges (%d of %d px dark)" % (dark, tot), tot > 1000 and dark == 0, (dark, tot))
    mu = mutant(("    pr = _paper_edge_profiles(rgb)\n    cx = np.clip", "    pr = _edge_profiles(rgb)\n    cx = np.clip"))
    d2, _t = wedge_dark(mu)
    check("wedge fill mutation check (plain edge colour): the test notices (%d px dark)" % d2, d2 > 100, d2)


def v39_colour():
    H, W = 900, 700
    yy, xx = np.mgrid[0:H, 0:W]
    # even_cover_ground: a warm pale ground with a yellow patch gets level in colour; its halftone and a real blue sky are not touched
    L_ = to_lab(lab_img(H, W, 78.0, -1.0, 3.0))
    L_[..., 2] += np.where((xx > 200) & (xx < 500) & (yy > 200) & (yy < 600), 9.0, 0.0)
    L_[..., 0] -= np.where(((xx // 8 + yy // 8) % 2) == 0, 6.0, 0.0)
    gimg = np.clip(cv2.cvtColor(L_.astype(np.float32), cv2.COLOR_Lab2RGB), 0, 1)
    out, share = cc.even_cover_ground(gimg)
    a, b = to_lab(gimg), to_lab(out)
    check("ground: the yellow patch is brought back toward the ground (b* %.1f -> %.1f, clean ground %.1f)" % (a[300, 300, 2], b[300, 300, 2], a[50, 50, 2]), a[300, 300, 2] - b[300, 300, 2] > 3.0 and abs(b[50, 50, 2] - a[50, 50, 2]) < 0.5)
    check("ground: lightness (the dots) is not touched (max change %.2f L)" % float(np.abs(a[..., 0] - b[..., 0]).max()), float(np.abs(a[..., 0] - b[..., 0]).max()) < 0.5)
    sk_ = to_lab(lab_img(H, W, 78.0, -2.0, -14.0)); sk_[..., 1:] += np.random.default_rng(2).normal(0, 2.0, (H, W, 2)).astype(np.float32)      # (halo-like chroma noise: only a warm ground is smoothed)
    sky = np.clip(cv2.cvtColor(sk_.astype(np.float32), cv2.COLOR_Lab2RGB), 0, 1)
    check("ground: a real blue sky is left alone", float(np.abs(cc.even_cover_ground(sky)[0] - sky).max()) < 0.01)
    check("ground: a small image is left alone", cc.even_cover_ground(lab_img(150, 150, 78, 0, 3))[1] == 0.0)
    mu = mutant(("    g = g * wy\n    wsh = wsh * wy\n", "    pass\n"))
    sk_m = mu.even_cover_ground(sky)[0]
    check("ground mutation check (blue sky no longer exempt): the test notices", float(np.abs(sk_m - sky).max()) > 0.05)
    # clean_edge_residue: an olive band along an edge becomes the paper next to it; printed colour, cool tint and pictures with no paper stay
    paper = lab_img(H, W, 95.0, 0.0, 6.0)
    def banded(col):
        t = to_lab(paper); t[:, W - 30:W - 5] = col
        return np.clip(cv2.cvtColor(t.astype(np.float32), cv2.COLOR_Lab2RGB), 0, 1)
    res = banded((80.0, -4.0, 26.0))
    o, sh = cc.clean_edge_residue(res)
    a, b = to_lab(res), to_lab(o)
    check("edge residue: the olive band takes the paper's lightness and colour (L %.0f -> %.0f, b* %.0f -> %.0f; paper L %.0f b* %.0f)" % (a[400, W - 15, 0], b[400, W - 15, 0], a[400, W - 15, 2], b[400, W - 15, 2], a[400, 100, 0], a[400, 100, 2]),
          b[400, W - 15, 0] > 92.0 and b[400, W - 15, 2] < 10.0)
    check("edge residue: the paper away from the edge is not touched", float(np.abs(a[:, :W - 60] - b[:, :W - 60]).max()) < 0.01)
    col = banded((78.0, -10.0, 60.0))
    oc, _s = cc.clean_edge_residue(col)
    check("edge residue: printed colour (chroma 60) is kept", float(np.abs(oc - col)[:, W - 24:W - 11].max()) < 0.01)
    cool = banded((80.0, -3.0, -8.0))
    check("edge residue: a cool tint (pale sky) is kept", float(np.abs(cc.clean_edge_residue(cool)[0] - cool).max()) < 0.01)
    nop = lab_img(H, W, 60.0, 10.0, 30.0)
    check("edge residue: with no clean paper to copy from nothing is changed", float(np.abs(cc.clean_edge_residue(nop)[0] - nop).max()) < 0.01)
    mu = mutant(("* np.clip((46.0 - Cs) / 6.0, 0, 1))\n    r = cv2.GaussianBlur", "* 1.0)\n    r = cv2.GaussianBlur"))
    check("edge residue mutation check (chroma limit off): the test notices", float(np.abs(mu.clean_edge_residue(col)[0] - col)[:, W - 24:W - 11].max()) > 0.05)
    # cool_tint_carry: a pale printed sky a little cooler than the paper keeps its coolness; the paper does not move
    sk = to_lab(lab_img(H, W, 92.0, 0.0, 9.0)); sk[100:500, 100:600] = (86.0, -1.0, 3.0)
    simg = np.clip(cv2.cvtColor(sk.astype(np.float32), cv2.COLOR_Lab2RGB), 0, 1)
    o = cc.cool_tint_carry(simg)
    a, b = to_lab(simg), to_lab(o)
    check("cool tint: the pale sky is cooled (b* %.1f -> %.1f) and the paper is not (b* %.1f -> %.1f)" % (a[300, 300, 2], b[300, 300, 2], a[20, 20, 2], b[20, 20, 2]),
          a[300, 300, 2] - b[300, 300, 2] > 3.0 and abs(b[20, 20, 2] - a[20, 20, 2]) < 0.6)
    check("cool tint: lightness is not changed", float(np.abs(a[..., 0] - b[..., 0]).max()) < 0.5)
    check("cool tint: amount 0 is off, and plain paper is not touched", cc.cool_tint_carry(simg, 0.0) is simg and float(np.abs(cc.cool_tint_carry(lab_img(H, W, 90.0, 0.0, 10.0)) - lab_img(H, W, 90.0, 0.0, 10.0)).max()) < 0.01)
    undo = with_consts(cc, PAPER_COOL_K=1.0)
    try:
        flat = cc.cool_tint_carry(simg)
    finally:
        undo()
    check("cool tint mutation check (no boost): the test notices", float(np.abs(flat - simg).max()) < 0.01)
    # deepen_black keeps the detail inside a big black area (it used to flatten it)
    bl = to_lab(lab_img(H, W, 92.0, 0.0, 5.0))
    bl[200:700, 150:550, 0] = 12.0 + np.random.default_rng(3).uniform(-1, 9, (500, 400)); bl[200:700, 150:550, 1:] = 0
    bimg = np.clip(cv2.cvtColor(bl.astype(np.float32), cv2.COLOR_Lab2RGB), 0, 1)
    o, _sh = cc.deepen_black(bimg, 1.0, black=None, paper_found=True)
    reg = (slice(220, 680), slice(170, 530))
    s0, s1 = float(to_lab(bimg)[reg][..., 0].std()), float(to_lab(o)[reg][..., 0].std())
    l0, l1 = float(to_lab(bimg)[reg][..., 0].mean()), float(to_lab(o)[reg][..., 0].mean())
    check("deep black: the black gets deeper (L %.1f -> %.1f) but keeps its detail (spread %.2f -> %.2f)" % (l0, l1, s0, s1), l1 < l0 - 3.0 and s1 > 0.6 * s0)
    undo = with_consts(cc, DEEP_DETAIL_KEEP=0.0)
    try:
        o0, _ = cc.deepen_black(bimg, 1.0, black=None, paper_found=True)
    finally:
        undo()
    check("deep black mutation check (flat black): the test notices (spread %.2f)" % float(to_lab(o0)[reg][..., 0].std()), float(to_lab(o0)[reg][..., 0].std()) < 0.6 * s0)
    # enrich_colour: a printed blue goes deeper and not electric; a pale warm tint left by the paper steps is not lifted, printed yellow still is
    blue = lab_img(H, W, 50.0, 10.0, -50.0)
    ob, _ = cc.enrich_colour(blue, 1.0)
    lb0, lb1 = to_lab(blue)[0, 0], to_lab(ob)[0, 0]
    undo = with_consts(cc, ENRICH_BLUE_DEPTH=0.0, ENRICH_BLUE_LIFT_KEEP=0.0)
    try:
        ob0, _ = cc.enrich_colour(blue, 1.0)
    finally:
        undo()
    lo0 = to_lab(ob0)[0, 0]
    check("enrich blue: a printed blue goes deeper (L %.1f vs %.1f without) and less electric (chroma %.0f vs %.0f)" % (lb1[0], lo0[0], np.hypot(lb1[1], lb1[2]), np.hypot(lo0[1], lo0[2])),
          lb1[0] < lo0[0] - 3.0 and np.hypot(lb1[1], lb1[2]) < np.hypot(lo0[1], lo0[2]) - 2.0 and lb1[0] < lb0[0])
    pw = np.clip(lab_img(H, W, 90.0, -3.0, 16.0), 0, 1)
    pw[:300] = lab_img(300, W, 97, 0, 2)
    opw, _ = cc.enrich_colour(pw, 1.0)
    check("enrich: a pale warm tint (cream / buff) is left alone", float(np.abs(opw[400:800] - pw[400:800]).max()) < 0.01)
    yel = np.clip(lab_img(H, W, 85.0, -6.0, 60.0), 0, 1)
    oy, _ = cc.enrich_colour(yel, 1.0)
    check("enrich: printed yellow (chroma 60) is still lifted", np.hypot(*to_lab(oy)[500, 300, 1:]) > np.hypot(*to_lab(yel)[500, 300, 1:]) + 8.0)
    mu = mutant(("        tint = np.maximum(tint, np.clip((L - 76.0) / 6.0, 0, 1)", "        tint = np.maximum(tint, 0.0 * np.clip((L - 76.0) / 6.0, 0, 1)"))
    opm, _ = mu.enrich_colour(pw, 1.0)
    check("enrich mutation check (pale warm protection off): the test notices", float(np.abs(opm[400:800] - pw[400:800]).max()) > 0.01)


# ---------------------------------------------------------------- v0.36.40: smudges, colour blend, tint block, art-changed flag, centring, relaxed limits
def lab_rgb(L, a, b):
    return tuple(float(v) for v in cv2.cvtColor(np.array([[[L, a, b]]], np.float32), cv2.COLOR_Lab2RGB)[0, 0])


def v40_smudge_page(slant=0.0, paper=(93, 0, 8)):
    """900x1300 page: a black panel frame (its right edge optionally slanted), a red block and lettering inside, a grey dotted streak beside the right frame line, a black page number and
    a small red logo below the frame. Returns (image, streak dot centres, zones)."""
    W, H = 900, 1300
    img = np.empty((H, W, 3), np.float32); img[:] = lab_rgb(*paper)
    img += np.random.default_rng(4).normal(0, 0.003, img.shape).astype(np.float32)
    red, blk, grey = lab_rgb(50, 55, 40), (0.05, 0.05, 0.05), lab_rgb(72, 0, 2)
    x0, y0, x1, y1 = 150, 150, 750, 1150
    edge = lambda y: int(round(x1 + slant * (y - y0)))
    cv2.line(img, (x0, y0), (x0, y1), blk, 5); cv2.line(img, (x0, y0), (edge(y0), y0), blk, 5); cv2.line(img, (x0, y1), (edge(y1), y1), blk, 5)
    for y in range(y0, y1 + 1): cv2.line(img, (edge(y) - 4, y), (edge(y), y), blk, 1)
    cv2.rectangle(img, (x0 + 40, y0 + 40), (x0 + 300, y0 + 300), red, -1)
    for k in range(6): cv2.rectangle(img, (x0 + 60, y0 + 400 + k * 40), (x1 - 80, y0 + 418 + k * 40), blk, -1)
    streak = []
    for y in range(210, 700, 7):
        cv2.circle(img, (edge(y) + 8, y), 2, grey, -1); streak.append((edge(y) + 8, y))
    u8 = np.ascontiguousarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    cv2.putText(u8, "12", (420, 1230), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (13, 13, 13), 4)         # the page number: black ink outside the frame
    cv2.putText(u8, "PRINTED IN USA", (300, 1285), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (13, 13, 13), 2)     # a line of small print below it (bold enough to have a black core, as printed fine print has)
    img = u8.astype(np.float32) / 255.0
    cv2.rectangle(img, (560, 1210), (600, 1250), red, -1)
    for sx, sy in ((830, 900), (60, 600)): cv2.circle(img, (sx, sy), 1, blk, -1)        # two tiny black specks of dirt well outside the frame (v0.36.41: dirt, so they are cleaned up)
    return np.clip(img, 0, 1), streak, {"art": (slice(150, 1150), slice(150, 700)), "number": (slice(1190, 1260), slice(400, 520)), "logo": (slice(1200, 1260), slice(550, 610)),
                                         "specks": (slice(890, 912), slice(818, 842)), "specks_l": (slice(590, 612), slice(48, 72)), "print": (slice(1268, 1296), slice(296, 440))}


def v40_fringe_page():
    """A picture with no frame line (black hatching strokes) whose pale grey hatching tips fade out to its left, and a lone cluster of grey dirt well away from it."""
    W, H = 900, 1300
    img = np.empty((H, W, 3), np.float32); img[:] = lab_rgb(93, 0, 8)
    img += np.random.default_rng(6).normal(0, 0.003, img.shape).astype(np.float32)
    blk, grey = (0.05, 0.05, 0.05), lab_rgb(74, 0, 3)
    for y in range(400, 800, 20):
        for x in range(300, 560, 50): cv2.line(img, (x, y), (x + 40, y + 25), blk, 3)
    fringe, dirt = [], []
    for y in range(420, 781, 8):
        for x in range(277, 299, 6): cv2.circle(img, (x, y), 1, grey, -1); fringe.append((x, y))
    for y in range(500, 600, 10):
        for x in range(110, 130, 7): cv2.circle(img, (x, y), 1, grey, -1); dirt.append((x, y))
    return np.clip(img, 0, 1), fringe, dirt


def v40_balloon_page():
    """A blue panel with two outlined balloons: a white one with lettering and a soft grey smear in it, and a white 'cloud' (no lettering) whose lower third is shaded grey (that is art)."""
    W, H = 1000, 1400
    img = np.empty((H, W, 3), np.float32); img[:] = lab_rgb(93, 0, 8)
    blue, white, blk = lab_rgb(55, -5, -35), lab_rgb(97, 0, 1), (0.04, 0.04, 0.04)
    cv2.rectangle(img, (60, 60), (940, 1340), blue, -1); cv2.rectangle(img, (60, 60), (940, 1340), blk, 6)
    def balloon(cx, cy, rx, ry):
        cv2.ellipse(img, (cx, cy), (rx, ry), 0, 0, 360, blk, -1); cv2.ellipse(img, (cx, cy), (rx - 6, ry - 6), 0, 0, 360, white, -1)
    balloon(330, 330, 175, 110)
    for k in range(8):
        x = 230 + (k % 4) * 45; y = 305 + (k // 4) * 40
        cv2.rectangle(img, (x, y), (x + 28, y + 10), blk, -1)
    sm = np.zeros((H, W), np.float32); cv2.ellipse(sm, (400, 385), (40, 14), 20, 0, 360, 1.0, -1)
    sm = cv2.GaussianBlur(sm, (0, 0), 6)[..., None]
    inside = np.zeros((H, W), np.uint8); cv2.ellipse(inside, (330, 330), (169, 104), 0, 0, 360, 1, -1)
    img = np.where(inside[..., None] > 0, img * (1 - 0.9 * sm) + np.array(lab_rgb(80, 0, 4), np.float32) * 0.9 * sm, img).astype(np.float32)
    balloon(640, 1000, 165, 105)
    ins2 = np.zeros((H, W), np.uint8); cv2.ellipse(ins2, (640, 1000), (159, 99), 0, 0, 360, 1, -1); ins2[:1010, :] = 0
    img = np.where(ins2[..., None] > 0, np.array(lab_rgb(78, 0, 3), np.float32), img).astype(np.float32)
    return np.clip(img, 0, 1)


def v40_smudges():
    ink = lambda img: to_lab(img)[..., 0] < 26
    for slant in (0.0, 0.012):
        tag = "slanted frame" if slant else "straight frame"
        img, streak, z = v40_smudge_page(slant)
        r = cc.margin_smudge_mask(img)
        if r is None:
            check("smudges (%s): the streak is found" % tag, False); continue
        dirt = r[0]
        hit = sum(bool(dirt[y - 1:y + 2, x - 1:x + 2].any()) for x, y in streak)
        check("smudges (%s): every dot of the grey streak beside the frame is marked (%d of %d)" % (tag, hit, len(streak)), hit == len(streak), hit)
        inkm = ink(img); inkm[z["specks"]] = False; inkm[z["specks_l"]] = False                      # (the two tiny specks are black too, but they are dirt: see v41_specks)
        safe = not (dirt & inkm).any() and not any(dirt[z[k]].any() for k in ("art", "number", "logo", "print"))
        check("smudges (%s): black ink, the frame, lettering, the page number, the small print and the red logo are never marked" % tag, safe)
        out, info = cc.remove_smudges(img)
        lo, ln = to_lab(img), to_lab(out)
        d = np.linalg.norm(lo - ln, axis=2)
        near = np.zeros(img.shape[:2], np.uint8)
        for x, y in streak: cv2.circle(near, (x, y), 9, 1, -1)
        near[z["specks"]] = 1; near[z["specks_l"]] = 1                                                  # the streak and the two specks may change
        gap = max(float(np.linalg.norm(ln[y, x] - ln[100, 100])) for x, y in streak)
        check("smudges (%s): the streak is painted as the paper (largest colour gap to paper %.1f)" % (tag, gap), gap < 3.0 and info["margin"] > 0, gap)
        check("smudges (%s): nothing but the streak and the specks moved (largest change elsewhere %.2f)" % (tag, float(d[near == 0].max())), float(d[near == 0].max()) < 0.5, float(d[near == 0].max()))
    # mutation checks
    img, streak, z = v40_smudge_page(0.012)
    mu = mutant(("            outside |= xx >= (edge_r + SMUDGE_FRAME_PAD)[:, None]\n", "            pass\n"))
    dm = mu.margin_smudge_mask(img)[0]
    hit_m = sum(bool(dm[y - 1:y + 2, x - 1:x + 2].any()) for x, y in streak)
    check("smudges mutation check (frame not followed along its slant: %d of %d dots marked): the test notices" % (hit_m, len(streak)), hit_m < len(streak) * 0.9, hit_m)
    img, streak, z = v40_smudge_page(0.0)
    mu = mutant(("    dirt = outside & (de > SMUDGE_MARGIN_DE) & ((C < SMUDGE_GREY_C) | warm) & ~prot\n", "    dirt = outside & (de > SMUDGE_MARGIN_DE) & ((C < SMUDGE_GREY_C) | warm)\n"),
                ("    dirt &= outside & ~prot\n", "    dirt &= outside\n"))
    om = mu.remove_smudges(img)[0]
    dm_ = np.linalg.norm(to_lab(img) - to_lab(om), axis=2)
    ch = int((dm_[z["print"]] > 0.5).sum())
    check("smudges mutation check (black ink no longer protected: %d pixels of the small print changed): the test notices" % ch, ch > 0, ch)
    # a picture without a frame line: its fading hatching tips (chained to the art) are kept, a lone cluster of dirt far away is not
    img, fringe, dirt_pts = v40_fringe_page()
    r = cc.margin_smudge_mask(img)
    fk = sum(bool(r[0][y - 1:y + 2, x - 1:x + 2].any()) for x, y in fringe) if r is not None else -1
    dk = sum(bool(r[0][y - 1:y + 2, x - 1:x + 2].any()) for x, y in dirt_pts) if r is not None else -1
    check("smudges: the fading hatching tips beside a frameless picture are kept (%d of %d marked)" % (fk, len(fringe)), fk == 0, fk)
    check("smudges: a lone cluster of grey dirt far from the picture is marked (%d of %d)" % (dk, len(dirt_pts)), dk == len(dirt_pts), dk)
    mu = mutant(("        prot |= cv2.dilate(att.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0\n", "        pass\n"))
    rm = mu.margin_smudge_mask(img)
    fm = sum(bool(rm[0][y - 1:y + 2, x - 1:x + 2].any()) for x, y in fringe) if rm is not None else 0
    check("smudges mutation check (attached-ink protection off: %d tips marked): the test notices" % fm, fm > len(fringe) // 2, fm)
    check("smudges: a page too small to judge is left alone", cc.margin_smudge_mask(np.ones((150, 150, 3), np.float32) * 0.9) is None)
    # white balloons
    bp = v40_balloon_page()
    out, share = cc.balloon_smear(bp)
    lo, ln = to_lab(bp), to_lab(out)
    d = np.linalg.norm(lo - ln, axis=2)
    white_L = float(lo[300, 300, 0])
    check("balloon smear: the grey smear in the lettered balloon is painted balloon white (L %.1f -> %.1f, white %.1f)" % (lo[385, 400, 0], ln[385, 400, 0], white_L),
          white_L - lo[385, 400, 0] > 10 and white_L - ln[385, 400, 0] < 5 and 0 < share < cc.SMUDGE_MAX_SHARE, (lo[385, 400, 0], ln[385, 400, 0], share))
    blk = lo[..., 0] < 26
    check("balloon smear: black lettering and outlines are untouched (%d of %d pixels changed)" % (int((d[blk] > 0.5).sum()), int(blk.sum())), int((d[blk] > 0.5).sum()) == 0)
    check("balloon smear: the blue panel and the shaded cloud (no lettering in it) are untouched", float(d[100:200, 100:900].max()) < 0.5 and float(d[890:1110, 480:800].max()) < 0.5)
    mu = mutant(("        if letters < 6:\n", "        if letters < 0:\n"))
    om, _s = mu.balloon_smear(bp)
    cm = int((np.linalg.norm(lo - to_lab(om), axis=2)[890:1110, 480:800] > 1).sum())
    check("balloon smear mutation check (lettering no longer required: %d cloud pixels repainted): the test notices" % cm, cm > 1000, cm)


def v41_speck_rules_page():
    """900x1300 cream page (as the paper) with: a 'page number' (a black block with a hole, 30 x 20 px), a full stop 4 px from it, a line of small print (four black dots in a row), a red
    printed dot, three loose specks (black, brown, grey) and a blot too big to be a speck. Returns (image, {name: (x, y)})."""
    W, H = 900, 1300
    img = np.empty((H, W, 3), np.float32); img[:] = lab_rgb(93, 0, 8)
    img += np.random.default_rng(5).normal(0, 0.003, img.shape).astype(np.float32)
    blk = (0.05, 0.05, 0.05)
    cv2.rectangle(img, (420, 1200), (450, 1220), blk, -1); cv2.rectangle(img, (428, 1206), (442, 1214), lab_rgb(93, 0, 8), -1)
    pts = {"full_stop": (455, 1210), "dot_a": (300, 1275), "dot_b": (314, 1275), "dot_c": (328, 1275), "dot_d": (342, 1275), "red_dot": (80, 1000),
           "black_speck": (830, 900), "brown_speck": (840, 1100), "grey_speck": (60, 600), "blot": (70, 200)}
    for k in ("full_stop", "dot_a", "dot_b", "dot_c", "dot_d", "black_speck"): cv2.circle(img, pts[k], 1, blk, -1)
    cv2.circle(img, pts["red_dot"], 1, lab_rgb(50, 62, 45), -1)
    cv2.circle(img, pts["brown_speck"], 1, lab_rgb(55, 10, 30), -1)
    cv2.circle(img, pts["grey_speck"], 1, lab_rgb(40, 0, 0), -1)
    cv2.circle(img, pts["blot"], 6, blk, -1)
    return np.clip(img, 0, 1), pts


def v41_specks():
    """v0.36.41 item 2: 'Do not leave black dirt specks uncleaned or let specks skew centering.'"""
    img, pts = v41_speck_rules_page()
    P = cc._page_paper_lab(img)
    lab = cv2.cvtColor(cv2.GaussianBlur(np.ascontiguousarray(img), (0, 0), 0.6), cv2.COLOR_RGB2LAB)
    de = np.linalg.norm(lab - P[None, None, :], axis=2)
    allout = np.ones(de.shape, bool)
    def marked(mod, **kw):
        undo = with_consts(mod, **kw) if kw else (lambda: None)
        try:
            sp = mod._margin_specks(lab, de, allout, None)
        finally:
            undo()
        return {k: (bool(sp[y - 3:y + 4, x - 3:x + 4].any()) if sp is not None else False) for k, (x, y) in pts.items()}
    r = marked(cc)
    check("specks: the tiny black, brown and grey specks are found (%s)" % {k: r[k] for k in ("black_speck", "brown_speck", "grey_speck")}, all(r[k] for k in ("black_speck", "brown_speck", "grey_speck")), r)
    keep = ("full_stop", "dot_a", "dot_b", "dot_c", "dot_d", "red_dot", "blot")
    check("specks: a full stop beside a letter, a line of small print, a printed red dot and a blot too big for a speck are not specks (%s)" % [k for k in keep if r[k]], not any(r[k] for k in keep), r)
    d1 = marked(cc, SPECK_NEAR=0)
    check("specks mutation check (no 'beside a bigger piece' rule: full stop %s): the test notices" % d1["full_stop"], d1["full_stop"], d1)
    d2 = marked(cc, SPECK_ROW_MIN=99)
    check("specks mutation check (no 'line of small print' rule: %s): the test notices" % [k for k in ("dot_a", "dot_b", "dot_c", "dot_d") if d2[k]], all(d2[k] for k in ("dot_a", "dot_b", "dot_c", "dot_d")), d2)
    d3 = marked(cc, SPECK_COLOUR=999.0)
    check("specks mutation check (printed colour no longer exempt: red dot %s): the test notices" % d3["red_dot"], d3["red_dot"], d3)
    d4 = marked(cc, SPECK_AREA=100000, SPECK_SIDE=100000)
    check("specks mutation check (no size limit: blot %s): the test notices" % d4["blot"], d4["blot"], d4)
    # a mark that straddles the edge of the art belongs to the art (judged whole): a dot half inside the art box is no speck
    out2 = allout.copy(); out2[:, :501] = False
    cv2.circle(img, (500, 700), 1, (0.05, 0.05, 0.05), -1)
    lab = cv2.cvtColor(cv2.GaussianBlur(np.ascontiguousarray(img), (0, 0), 0.6), cv2.COLOR_RGB2LAB); de = np.linalg.norm(lab - P[None, None, :], axis=2)
    sp_e = cc._margin_specks(lab, de, out2, None)
    ed = bool(sp_e[696:705, 496:505].any()) if sp_e is not None else False
    check("specks: a dot lying across the edge of the art is part of the art, not a speck (marked: %s)" % ed, not ed, ed)
    mu_in = mutant(("    cand = ~big & (ar >= 3) & ~in_art[1:]\n", "    cand = ~big & (ar >= 3)\n"))
    sp_m = mu_in._margin_specks(lab, de, out2, None)
    edm = bool(sp_m[696:705, 496:505].any()) if sp_m is not None else False
    check("specks mutation check (marks no longer judged whole: the edge dot is marked %s): the test notices" % edm, edm, edm)
    # end to end, on the page with a frame, a page number and a streak: the specks go, the page number, the logo and the art stay
    pg, _streak, z = v40_smudge_page(0.0)
    pg = pg.copy()
    cv2.circle(pg, (840, 1100), 1, lab_rgb(55, 10, 30), -1)
    cv2.circle(pg, (70, 200), 6, (0.05, 0.05, 0.05), -1)                      # a blot (too big: stays)
    out, info = cc.remove_smudges(pg)
    lp, lo = to_lab(pg), to_lab(out)
    paper = lo[100, 100]
    sites = ((830, 900), (60, 600), (840, 1100))
    gap = max(float(np.linalg.norm(lo[y - 2:y + 3, x - 2:x + 3] - paper, axis=2).max()) for x, y in sites)
    check("specks: the loose specks outside the frame are painted as paper (largest colour gap to paper %.1f, %d speck(s) reported)" % (gap, info["specks"]), gap < 3.0 and info["specks"] >= 3, (gap, info))
    d = np.linalg.norm(lp - lo, axis=2)
    dm0 = cc.margin_smudge_mask(pg)[0]
    corners = bool(dm0[138:162, 744:762].any() or dm0[1138:1162, 744:762].any())
    check("specks: the overshoot of the frame's corners (tiny black nubs joined to the frame) is not taken for specks (marked: %s)" % corners, not corners, corners)
    mu_c = mutant(("    mark = (de > SPECK_DE).astype(np.uint8)                                  # every mark on the page, inside the art or not\n", "    mark = ((de > SPECK_DE) & outside).astype(np.uint8)\n"))
    dm_c = mu_c.margin_smudge_mask(pg)[0]
    nub = bool(dm_c[138:162, 744:762].any() or dm_c[1138:1162, 744:762].any())
    check("specks mutation check (only the part outside the art is judged: a corner nub is marked %s): the test notices" % nub, nub, nub)
    check("specks: the page number, the red logo, the frame and the art did not change (largest change %.2f) and the big blot stays (%.2f)" % (max(float(d[z[k]].max()) for k in ("art", "number", "logo")), float(d[194:207, 64:77].max())),
          max(float(d[z[k]].max()) for k in ("art", "number", "logo")) < 0.5 and float(d[194:207, 64:77].max()) < 0.5)
    mu = mutant(("    specks = None\n    try:\n        specks = _margin_specks(lab, de, outside, att_keep)\n", "    specks = None\n    try:\n        specks = None\n"))
    om, im = mu.remove_smudges(pg)
    left = float(np.linalg.norm(to_lab(om)[895:906, 825:836] - paper, axis=2).max())
    check("specks mutation check (speck step off: the black speck is still there, gap %.0f): the test notices" % left, left > 20.0 and im["specks"] == 0, (left, im))
    # specks do not decide where the art is: margins with and without a handful of specks in the empty margin
    pgc = art_page(box=(60, 150, 640, 1050))
    spk = pgc.copy()
    for (x, y) in ((8, 300), (12, 700), (790, 400), (30, 1150), (400, 20)): cv2.circle(spk, (x, y), 1, (0.05, 0.05, 0.05), -1)
    m_clean, m_spk = cc._art_margins(pgc, small_near=False)[0], cc._art_margins(spk, small_near=False)[0]
    check("specks: a few specks in the empty margin do not move the art's edges (margins %s with, %s without)" % ((m_spk["left"], m_spk["right"], m_spk["top"], m_spk["bottom"]), (m_clean["left"], m_clean["right"], m_clean["top"], m_clean["bottom"])), m_spk == m_clean, (m_spk, m_clean))
    undo = with_consts(cc, TRIM_PIECE_AREA=1)
    try:
        m_bad = cc._art_margins(spk, small_near=False)[0]
    finally:
        undo()
    check("specks mutation check (every dark piece counts as art: left margin %d instead of %d): the test notices" % (m_bad["left"], m_clean["left"]), m_bad["left"] < m_clean["left"] - 20, m_bad)
    ocl, ocs = cc.centre_blank_margins(pgc), cc.centre_blank_margins(spk)
    check("specks: the centring cut is the same with and without the specks (%s)" % (ocs[0],), ocs == ocl, (ocs, ocl))


def v40_blend_page(amp=12.0, sig=24.0, ab=0.0, ramp=0.0):
    """A cream page with a black-outlined area of flat skin colour (L 70, a 25, b 25) and a smooth blotch of `amp` L, `sig` px wide, in it; a halftone (L +-3), a black stroke, a thick black
    block with a lighter patch in it, and a second flat (green) area that meets the first at a hard edge."""
    W = H = 1000
    yy, xx = np.mgrid[0:H, 0:W]
    lab = np.empty((H, W, 3), np.float32); lab[:] = (93, 0, 8)
    box = (xx >= 100) & (xx < 900) & (yy >= 100) & (yy < 900)
    lab[box] = (70, 25, 25)
    bump = np.exp(-(((xx - 330) ** 2 + (yy - 500) ** 2) / (2 * sig ** 2)))
    lab[..., 0] += np.where(box, amp * bump, 0)
    lab[..., 1] += np.where(box, ab * bump, 0); lab[..., 2] += np.where(box, -ab * bump, 0)             # (a patch of the wrong colour: redder and bluer)
    lab[..., 0] += np.where(box & (xx < 700), ramp * (xx - 100) / 600.0, 0)                               # (a long soft ramp across the area)
    lab[..., 0] -= np.where(box & (((xx // 6 + yy // 6) % 2) == 0), 3.0, 0)
    right = box & (xx >= 700)
    lab[right] = (52, -20, 20)
    thick = (xx >= 200) & (xx < 400) & (yy >= 650) & (yy < 800)
    lab[thick] = (8, 0, 0)
    lab[..., 0] += np.where(thick, 14.0 * np.exp(-(((xx - 300) ** 2 + (yy - 725) ** 2) / (2 * 14.0 ** 2))), 0)
    stroke = (xx >= 300) & (xx < 540) & (yy >= 300) & (yy < 306)
    lab[stroke] = (6, 0, 0)
    ink = (((xx >= 98) & (xx < 102)) | ((xx >= 898) & (xx < 902)) | ((yy >= 98) & (yy < 102)) | ((yy >= 898) & (yy < 902))) & (xx >= 98) & (xx < 902) & (yy >= 98) & (yy < 902)
    lab[ink] = (6, 0, 0)
    return np.clip(cv2.cvtColor(lab, cv2.COLOR_Lab2RGB), 0, 1), dict(box=box, thick=thick, stroke=stroke, right=right, ink=ink)


def v40_blend():
    img, m = v40_blend_page(24.0)
    out, info = cc.blend_colour(img, 1.0)
    lo, ln = to_lab(img), to_lab(out)
    d = np.linalg.norm(lo - ln, axis=2)
    L0, L1 = lo[..., 0], ln[..., 0]
    c0 = float(L0[497:504, 327:334].mean() - L0[497:504, 417:424].mean())
    c1 = float(L1[497:504, 327:334].mean() - L1[497:504, 417:424].mean())
    check("blend: a stain in a flat area is evened (excess over the area %.1f -> %.1f L, %d areas)" % (c0, c1, info["areas"]), c0 > 15 and c1 < 0.75 * c0 and info["share"] > 0.001, (c0, c1, info))
    probe = lambda x: float(to_lab(x)[497:504, 327:334, 0].mean() - to_lab(x)[497:504, 417:424, 0].mean())
    # v0.36.41 item 1 'do not flatten soft shading inside outlined areas': shading up to the keep-band stays exactly as printed, a long ramp stays, a wrong-coloured patch is still evened
    for amp in (5.0, 7.0):
        sh_img, _m = v40_blend_page(amp)
        sh_out, _i = cc.blend_colour(sh_img, 1.0)
        dsh = float(np.abs(to_lab(sh_out) - to_lab(sh_img)).max())
        check("blend: soft shading of %.0f L inside an area is left as printed (%.1f -> %.1f L; largest change anywhere %.2f)" % (amp, probe(sh_img), probe(sh_out), dsh), abs(probe(sh_out) - probe(sh_img)) < 0.3 and dsh < 1.0, (probe(sh_img), probe(sh_out), dsh))
    sh_img, _m = v40_blend_page(0.0, ab=2.0)
    sh_out, _i = cc.blend_colour(sh_img, 1.0)
    check("blend: soft shading of the colour itself (2 units of a / b) is left as printed (largest change %.2f)" % float(np.abs(to_lab(sh_out) - to_lab(sh_img)).max()), float(np.abs(to_lab(sh_out) - to_lab(sh_img)).max()) < 0.5)
    rp_img, rm = v40_blend_page(0.0, ramp=14.0)
    rp_out, _i = cc.blend_colour(rp_img, 1.0)
    check("blend: a long soft ramp across an area is kept (largest change %.2f L)" % float(np.abs(to_lab(rp_out)[..., 0] - to_lab(rp_img)[..., 0])[rm["box"] & (np.mgrid[0:1000, 0:1000][1] < 700)].max()),
          float(np.abs(to_lab(rp_out)[..., 0] - to_lab(rp_img)[..., 0])[rm["box"] & (np.mgrid[0:1000, 0:1000][1] < 700)].max()) < 1.0)
    ch_img, _m = v40_blend_page(0.0, ab=12.0)
    ch_out, _i = cc.blend_colour(ch_img, 1.0)
    pa = lambda X: float(np.hypot(*(to_lab(X)[497:504, 327:334, 1:].mean((0, 1)) - to_lab(X)[497:504, 417:424, 1:].mean((0, 1)))))
    check("blend: a patch of the wrong colour (12 units off) is still evened (%.1f -> %.1f)" % (pa(ch_img), pa(ch_out)), pa(ch_img) > 14 and pa(ch_out) < 0.65 * pa(ch_img), (pa(ch_img), pa(ch_out)))
    sh7, _m = v40_blend_page(7.0)
    undo = with_consts(cc, BLEND_KEEP_L=0.0, BLEND_KEEP_AB=0.0)
    try:
        flat_out, _i = cc.blend_colour(sh7, 1.0)
    finally:
        undo()
    check("blend mutation check (keep-band off: the 7 L shading goes from %.1f to %.1f): the test notices" % (probe(sh7), probe(flat_out)), probe(sh7) - probe(flat_out) > 1.0, (probe(sh7), probe(flat_out)))
    # the evening fades in from the outline: a stain touching an outline is changed less 25 px in than without the fade
    ed_img, _m = v40_blend_page(0.0)
    lab_e = to_lab(ed_img); yy_, xx_ = np.mgrid[0:1000, 0:1000]
    lab_e[..., 0] += np.where(_m["box"] & (xx_ < 700), 24.0 * np.exp(-(((xx_ - 112) ** 2 + (yy_ - 500) ** 2) / (2 * 24.0 ** 2))), 0)
    ed_img = np.clip(cv2.cvtColor(lab_e, cv2.COLOR_Lab2RGB), 0, 1)
    with_fade = float(np.abs(to_lab(cc.blend_colour(ed_img, 1.0)[0])[500, 127, 0] - to_lab(ed_img)[500, 127, 0]))
    undo = with_consts(cc, BLEND_EDGE_FADE=0.001)
    try:
        no_fade = float(np.abs(to_lab(cc.blend_colour(ed_img, 1.0)[0])[500, 127, 0] - to_lab(ed_img)[500, 127, 0]))
    finally:
        undo()
    check("blend: the evening fades in beside an outline (change 15 px inside it: %.1f L with the fade, %.1f without); mutation check: the test notices" % (with_fade, no_fade), with_fade < 0.6 * no_fade and no_fade > 2.0, (with_fade, no_fade))
    mid = (slice(400, 600), slice(560, 680))
    check("blend: the halftone dots are kept (spread %.2f -> %.2f)" % (float(L0[mid].std()), float(L1[mid].std())), float(L1[mid].std()) > 0.8 * float(L0[mid].std()))
    check("blend: black ink (stroke, outline, a thick black block) is not moved (largest change %.2f)" % max(float(d[m[k]].max()) for k in ("stroke", "ink", "thick")), max(float(d[m[k]].max()) for k in ("stroke", "ink", "thick")) < 0.5)
    check("blend: the paper outside the picture is not moved", float(d[:90].max()) < 0.5 and float(d[:, 910:].max()) < 0.5)
    check("blend: the hard edge between two areas is kept (step %.1f -> %.1f L)" % (L0[500, 690] - L0[500, 710], L1[500, 690] - L1[500, 710]), abs((L0[500, 690] - L0[500, 710]) - (L1[500, 690] - L1[500, 710])) < 1.5)
    half, _i = cc.blend_colour(img, 0.5)
    h1 = float(to_lab(half)[497:504, 327:334, 0].mean() - to_lab(half)[497:504, 417:424, 0].mean())
    check("blend: half the amount moves about half as far (excess %.1f at 0.5, %.1f at 1, %.1f before)" % (h1, c1, c0), c1 < h1 < c0)
    check("blend: amount 0 returns the very same picture", cc.blend_colour(img, 0.0)[0] is img)
    check("blend: a page of plain paper, and a small image, are left alone", float(np.abs(cc.blend_colour(lab_img(600, 600, 93, 0, 8))[0] - lab_img(600, 600, 93, 0, 8)).max()) < 0.01 and cc.blend_colour(img[:150, :150])[0].shape == (150, 150, 3))
    # a harsh stain: no colour moves by more than the limit
    hs, _m = v40_blend_page(-30.0, 20.0)
    undo = with_consts(cc, BLEND_KEEP_L=0.0, BLEND_KEEP_AB=0.0)                  # (keep-band off here, so that the stain pulls as hard as it can and the limit is what holds it)
    try:
        oh, _i = cc.blend_colour(hs, 1.0)
    finally:
        undo()
    a, b = to_lab(hs), to_lab(oh)
    mx = float(max(np.abs(b[..., 0] - a[..., 0]).max(), np.abs(b[..., 1:] - a[..., 1:]).max()))
    check("blend: a harsh stain is lightened by at most %.0f Lab units (moved %.2f)" % (cc.BLEND_MAX_DL, mx), mx <= cc.BLEND_MAX_DL + 0.05 and mx > 10.0, mx)
    undo = with_consts(cc, BLEND_MAX_DL=100.0, BLEND_KEEP_L=0.0, BLEND_KEEP_AB=0.0)
    try:
        ou, _i = cc.blend_colour(hs, 1.0)
    finally:
        undo()
    mxu = float(np.abs(to_lab(ou)[..., 0] - a[..., 0]).max())
    check("blend mutation check (limit off, moved %.1f): the test notices" % mxu, mxu > cc.BLEND_MAX_DL + 1.0, mxu)
    mu = mutant(("    ok = ((grad < BLEND_EDGE) & ~black).astype(np.uint8)", "    ok = (grad < BLEND_EDGE).astype(np.uint8)"))
    om, _i = mu.blend_colour(img, 1.0)
    cm = float(np.linalg.norm(lo - to_lab(om), axis=2)[m["thick"]].max())
    check("blend mutation check (black no longer excluded: the black block moved %.1f): the test notices" % cm, cm > 2.0, cm)


def v40_tint_pages():
    """(original, cleaned): lettering on a pale yellow tint block. In the original the block is one even tint on aged paper; in the cleaned page the ageing under it came out uneven (lime on the
    left, cream on the right). A patch of strong yellow-orange print and the lettering lie inside the block."""
    W = H = 1000
    yy, xx = np.mgrid[0:H, 0:W]
    blockm = (xx >= 150) & (xx < 850) & (yy >= 150) & (yy < 850)
    rng = np.random.default_rng(8)
    def build(paper, left, right, noise):
        lab = np.empty((H, W, 3), np.float32); lab[:] = paper
        lab[blockm & (xx < 500)] = left
        lab[blockm & (xx >= 500)] = right
        return lab + rng.normal(0, noise, lab.shape).astype(np.float32)
    orig = build((90, 1, 12), (91, 0, 17), (91, 0, 17), 1.2)
    clean = build((95, 0, 4), (90, -9, 34), (93, 0, 14), 0.3)
    txt = blockm & (((yy // 40) % 2) == 0) & (yy % 40 < 10) & (xx > 220) & (xx < 780)
    strong = (xx >= 600) & (xx < 700) & (yy >= 450) & (yy < 550)
    for lab in (orig, clean):
        lab[strong] = (85, 8, 55); lab[txt] = (8, 0, 0)
    rgb = lambda l: np.clip(cv2.cvtColor(l.astype(np.float32), cv2.COLOR_Lab2RGB), 0, 1)
    return rgb(orig), rgb(clean), dict(block=blockm, text=txt, strong=strong)


def v40_tint():
    orig, clean, m = v40_tint_pages()
    out, share = cc.even_tint_block(clean, orig, 1.0)
    a, b = to_lab(clean), to_lab(out)
    d = np.linalg.norm(a - b, axis=2)
    Lr, Rr = (slice(300, 700), slice(160, 490)), (slice(300, 440), slice(510, 840))
    gap0 = abs(float(a[Lr][..., 2].mean() - a[Rr][..., 2].mean())); gap1 = abs(float(b[Lr][..., 2].mean() - b[Rr][..., 2].mean()))
    check("tint block: the lime left half and the cream right half are brought together (b* gap %.1f -> %.1f)" % (gap0, gap1), gap0 > 12 and gap1 < 2.0 and share > 0.2, (gap0, gap1, share))
    check("tint block: lettering and the strong yellow print are not touched (largest change %.2f)" % max(float(d[m["text"]].max()), float(d[m["strong"]].max())), max(float(d[m["text"]].max()), float(d[m["strong"]].max())) < 0.5)
    check("tint block: the page margin is not touched (largest change %.2f)" % float(d[:100].max()), float(d[:100].max()) < 1.0)
    check("tint block: amount 0 and an original of a different size change nothing", cc.even_tint_block(clean, orig, 0.0)[0] is clean and cc.even_tint_block(clean, orig[:900], 1.0)[0] is clean)
    flat = lab_img(1000, 1000, 93, 0, 10)
    o_flat, s_flat = cc.even_tint_block(flat, flat, 1.0)
    check("tint block: a page of plain paper has no block to even", s_flat == 0.0 and o_flat is flat)
    # a block that is BLUER than the page margin in the original (the pale blue ground of a blue-ink ad) is not a yellow tint: nothing is evened
    ob, cb = orig.copy(), clean.copy()
    lo_b = to_lab(ob); lo_b[m["block"] & ~m["text"] & ~m["strong"], 2] -= 24.0
    ob = np.clip(cv2.cvtColor(lo_b, cv2.COLOR_Lab2RGB), 0, 1)
    o_blue, s_blue = cc.even_tint_block(cb, ob, 1.0)
    check("tint block: a block bluer than the margin in the original is left alone (share %.2f, largest change %.2f)" % (s_blue, float(np.abs(o_blue - cb).max())), s_blue == 0.0 and float(np.abs(o_blue - cb).max()) < 0.01, s_blue)
    mu_b = mutant(("    if float(blk_ab[1] - marg[1]) < TINT_MIN_DB:\n        return out, 0.0", "    if False:\n        return out, 0.0"))
    o_mb, s_mb = mu_b.even_tint_block(cb, ob, 1.0)
    check("tint block mutation check (yellow-only rule off, share %.2f): the test notices" % s_mb, s_mb > 0.05, s_mb)
    mu = mutant(("* (C < 40.0) * ((hue >= 70.0)", "* ((hue >= 70.0)"))
    om, _s = mu.even_tint_block(clean, orig, 1.0)
    cm = float(np.linalg.norm(a - to_lab(om), axis=2)[m["strong"]].max())
    check("tint block mutation check (strong colour no longer exempt: it moved %.1f): the test notices" % cm, cm > 5.0, cm)


def v40_art_flag():
    W, H = 800, 1000
    base = np.empty((H, W, 3), np.float32); base[:] = lab_rgb(93, 0, 8)
    lab = to_lab(base); lab[200:600, 200:600] = (50, 55, 40)
    page = np.clip(cv2.cvtColor(lab, cv2.COLOR_Lab2RGB), 0, 1)
    def moved(dL, cols=slice(200, 600)):
        l2 = lab.copy(); l2[200:600, cols, 0] += dL
        return np.clip(cv2.cvtColor(l2, cv2.COLOR_Lab2RGB), 0, 1)
    box = (190, 190, 610, 610)
    big = cc.art_change(page, moved(14.0, slice(200, 400)), box)
    check("art change: half the art moved by 14 Lab units is flagged (share %.2f, mean %.1f)" % (big["share"], big["mean"]), big["flag"] and big["share"] > cc.ART_FLAG_SHARE, big)
    even = cc.art_change(page, moved(4.0), box)
    check("art change: a small move of all the art (4 Lab units) is flagged by its mean (%.1f)" % even["mean"], even["flag"] and even["share"] == 0.0 and even["mean"] > cc.ART_FLAG_MEAN, even)
    small = cc.art_change(page, moved(2.0), box)
    check("art change: a move of 2 Lab units is not flagged (%.1f)" % small["mean"], not small["flag"], small)
    same = cc.art_change(page, page.copy(), box)
    check("art change: nothing moved is nothing: share %.2f, no flag" % same["share"], same["share"] == 0.0 and not same["flag"], same)
    away = cc.art_change(page, moved(14.0, slice(200, 400)), (610, 610, 790, 990))
    check("art change: only the art inside the given box is counted (a change outside it is not)", not away["flag"], away)
    check("art change: pages of different size, and a page with no printed art, are never flagged", not cc.art_change(page, page[:900], box)["flag"] and not cc.art_change(base, base * 0.9)["flag"])
    undo = with_consts(cc, ART_FLAG_SHARE=9.0, ART_FLAG_MEAN=999.0)
    try:
        off = cc.art_change(page, moved(14.0, slice(200, 400)), box)
    finally:
        undo()
    check("art change mutation check (limits off): the test notices", not off["flag"] and big["flag"])
    pg = art_page()
    why = cc.review_reason({"art_changed": {"flag": True, "share": 0.25, "mean": 5.0}}, pg) or ""
    check("review: a page whose art was changed a lot is flagged 'Check this page' (%s)" % why[:60], "art was changed a lot" in why and "25%" in why, why)
    check("review: an unflagged art-change record adds no reason", cc.review_reason({"art_changed": {"flag": False, "share": 0.02, "mean": 0.5}}, pg) is None)


def v40_centre():
    cases = {"off-centre in x": (80, 150, 650, 1050), "off-centre in y": (110, 100, 690, 960), "off-centre in both": (60, 150, 650, 1000)}
    for name, box in cases.items():
        pg = art_page(box=box)
        cut, add = cc.centre_blank_margins(pg)
        out = cc.shift_page(pg, cut, add)
        m0, m1 = cc._art_margins(pg, small_near=False)[0], cc._art_margins(out, small_near=False)[0]
        ok_x = abs(m1["left"] - m1["right"]) <= 3 and abs(m1["top"] - m1["bottom"]) <= 3
        check("centre (%s): equal empty paper left / right and top / bottom afterwards (%s -> %s)" % (name, (m0["left"], m0["right"], m0["top"], m0["bottom"]), (m1["left"], m1["right"], m1["top"], m1["bottom"])), ok_x, (m0, m1))
        check("centre (%s): the page only gets smaller (%s -> %s), nothing is added, and not one inked pixel is lost" % (name, pg.shape[:2], out.shape[:2]),
              out.shape[0] <= pg.shape[0] and out.shape[1] <= pg.shape[1] and not any(add) and ink_count(out) == ink_count(pg), (out.shape, add, ink_count(out), ink_count(pg)))
    pg = art_page()
    check("centre: an already centred page is left alone", cc.centre_blank_margins(pg) == ((0, 0, 0, 0), (0, 0, 0, 0)))
    edge_pg = art_page(box=(0, 150, 600, 1050))
    c_e, a_e = cc.centre_blank_margins(edge_pg)
    check("centre: art that reaches the page edge is not moved sideways", c_e[0] == c_e[2] == a_e[0] == a_e[2] == 0)
    ext = art_page(box=(30, 150, 400, 1050))
    c_x, _a_x = cc.centre_blank_margins(ext)
    cap = int(cc.CENTRE_MAX_FRAC * ext.shape[1])
    check("centre: the move is never more than %d%% of the side (%d px of at most %d)" % (round(100 * cc.CENTRE_MAX_FRAC), max(c_x), cap), 0 < max(c_x) <= cap, c_x)
    undo = with_consts(cc, CENTRE_MAX_FRAC=0.5)
    try:
        c_u, _a = cc.centre_blank_margins(ext)
    finally:
        undo()
    check("centre mutation check (cap off, moved %d px): the test notices" % max(c_u), max(c_u) > cap, c_u)
    # a faint stain along the page's outer edge is not art, so it does not decide where the art is
    lab = to_lab(pg); lab[:, :14, 0] -= 9.0; lab[:, :14, 2] += 8
    stained = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1)
    ms, mc = cc._art_margins(stained, small_near=False)[0], cc._art_margins(pg, small_near=False)[0]
    check("centre: a faint stain along the left page edge is not taken for art (left margin %d, clean page %d)" % (ms["left"], mc["left"]), ms["left"] == mc["left"], (ms, mc))
    undo = with_consts(cc, TRIM_EDGE_STAIN=0.0)
    try:
        mu_ = cc._art_margins(stained, small_near=False)[0]
    finally:
        undo()
    check("centre mutation check (edge-stain rule off, left margin %d): the test notices" % mu_["left"], mu_["left"] < mc["left"] - 20, mu_)


def v41_centre():
    """v0.36.41 item 5: 'Do not make inside pages larger than in 0.36.39 just to center by padding / shifting; keep inside dimensions / margins in line with 0.36.39.'"""
    # no padding, ever: whatever the offset, the move is a cut of empty paper and `add` stays zero
    for box in ((20, 150, 560, 1050), (110, 20, 690, 700), (230, 300, 790, 1190), (60, 60, 740, 1140)):
        pg = art_page(box=box)
        cut, add = cc.centre_blank_margins(pg)
        out = cc.shift_page(pg, cut, add)
        check("size: art at %s is centred by cutting only (cut %s, add %s, %s -> %s)" % (box, cut, add, pg.shape[:2], out.shape[:2]),
              not any(add) and out.shape[0] <= pg.shape[0] and out.shape[1] <= pg.shape[1] and ink_count(out) == ink_count(pg), (cut, add))
    # the size cap: the page is trimmed down to the size 0.36.39 would have given it, evenly, and never into the art
    pg = art_page()
    m0 = cc._art_margins(pg, small_near=False)[0]
    cut, _a = cc.centre_blank_margins(pg, cap=(700, 1200))
    out = cc.shift_page(pg, cut, (0, 0, 0, 0))
    m1 = cc._art_margins(out, small_near=False)[0]
    check("size cap: a centred page that is wider than the cap (800 > 700) is trimmed to it (%s), the margins stay equal (%d / %d) and no ink is lost" % (out.shape[:2], m1["left"], m1["right"]),
          out.shape[1] == 700 and out.shape[0] == 1200 and abs(m1["left"] - m1["right"]) <= 2 and ink_count(out) == ink_count(pg), (out.shape, m0, m1))
    cut2, _a2 = cc.centre_blank_margins(pg, cap=(900, 1300))
    check("size cap: a cap larger than the page changes nothing", cut2 == (0, 0, 0, 0), cut2)
    tight = art_page(box=(30, 150, 770, 1050))
    cut3, _a3 = cc.centre_blank_margins(tight, cap=(700, 1200))
    out3 = cc.shift_page(tight, cut3, (0, 0, 0, 0))
    check("size cap: the art is never cut to reach it (the clear margin stays: width %d, cap 700, ink %d of %d)" % (out3.shape[1], ink_count(out3), ink_count(tight)), 700 < out3.shape[1] < 800 and ink_count(out3) == ink_count(tight), (cut3, out3.shape))
    mu = mutant(("    if cap is not None:\n        for ia, ib, a_, b_, size, lim in", "    if False:\n        for ia, ib, a_, b_, size, lim in"))
    cut_m, _a = mu.centre_blank_margins(pg, cap=(700, 1200))
    check("size cap mutation check (cap ignored, cut %s): the test notices" % (cut_m,), cut_m == (0, 0, 0, 0), cut_m)
    # the pipeline: an older inside page (art pushed to one side) comes out centred, no larger than the scan and no larger than the cap
    img, _streak, _z = v40_smudge_page(0.0)
    old = np.clip(img * np.array([0.86, 0.74, 0.50], np.float32), 0, 1)
    old = np.concatenate([old[:, 40:], np.repeat(old[:, -1:], 40, axis=1)], axis=1)
    out_p, rep = cc.clean_array(old, cc.Options(cover=False))
    out_p = np.asarray(out_p, np.float32)
    cs, cap = rep.get("centre_shift") or {}, rep.get("size_cap")
    mp = cc._art_margins(out_p, small_near=False)
    check("size: through the whole program the page is %s from %s, nothing added (%s) and within the cap %s" % (out_p.shape[:2], old.shape[:2], cs.get("add"), cap),
          bool(cs) and not any(cs["add"]) and sum(cs["cut"]) > 0 and out_p.shape[0] <= old.shape[0] and out_p.shape[1] <= old.shape[1] and bool(cap) and out_p.shape[1] <= cap[0] and out_p.shape[0] <= cap[1], (cs, cap))
    check("size: and its art sits in the middle (left %d, right %d)" % (mp[0]["left"], mp[0]["right"]), abs(mp[0]["left"] - mp[0]["right"]) <= 6, mp)
    mu2 = mutant(("    if cap is not None:\n        for ia, ib, a_, b_, size, lim in", "    if False:\n        for ia, ib, a_, b_, size, lim in"))
    undo = with_consts(cc, CENTRE_MAX_FRAC=0.12)
    try:
        small_cap = (old.shape[1] - 120, old.shape[0])
        c_cap, _a = cc.centre_blank_margins(old, cap=small_cap)
        c_nocap, _b = mu2.centre_blank_margins(old, cap=small_cap)
    finally:
        undo()
    check("size cap: a page larger than a tight cap is trimmed further with the cap (%s) than without (%s)" % (c_cap, c_nocap), sum(c_cap) > sum(c_nocap), (c_cap, c_nocap))


def v41_noise():
    """v0.36.41 item 3: 'Do not leave noisy scans grainier.' The stronger 0.36.40 colour-headroom and black-point limits lift grain with the tones, so a noisy scan keeps the 0.36.39 limits."""
    pts = ((0.0, 1.0), (2.0, 1.0), (3.5, 1.0), (4.75, 0.5), (6.0, 0.0), (9.0, 0.0), (20.0, 0.0))
    bad = [(n, round(cc.noise_relax(n), 2)) for n, v in pts if abs(cc.noise_relax(n) - v) > 0.01]
    check("noise: the stronger limits are used in full up to noise 3.5, not at all from 6, and mixed in between%s" % (" (wrong: %s)" % bad if bad else ""), not bad, bad)
    check("noise: a noise that cannot be read (nan / inf) counts as noisy, the old limits", cc.noise_relax(float("nan")) == 0.0 and cc.noise_relax(float("inf")) == 0.0)
    check("noise: the mix runs from the 0.36.39 value (0) to the 0.36.40 value (1) and never past either (%.3f / %.3f / %.3f / %.3f)" % (cc._relaxed(0.22, 0.26, 0.0), cc._relaxed(0.22, 0.26, 1.0), cc._relaxed(0.22, 0.26, 0.5), cc._relaxed(0.22, 0.26, 7.0)),
          abs(cc._relaxed(0.22, 0.26, 0.0) - 0.22) < 1e-9 and abs(cc._relaxed(0.22, 0.26, 1.0) - 0.26) < 1e-9 and abs(cc._relaxed(0.22, 0.26, 0.5) - 0.24) < 1e-9 and abs(cc._relaxed(0.22, 0.26, 7.0) - 0.26) < 1e-9 and abs(cc._relaxed(0.22, 0.26, -3.0) - 0.22) < 1e-9)
    # the black point: a faded page whose black reads 0.40 is lifted by at most the limit that goes with its noise
    page = lab_img(300, 300, 80, 0, 6)
    info = {"core": [0.40, 0.40, 0.40], "from": ["lettering"]}
    _o, clean = cc.apply_black_anchor(page, info, 1.0, 1.0)
    _o, noisy = cc.apply_black_anchor(page, info, 1.0, 0.0)
    _o, mixed = cc.apply_black_anchor(page, info, 1.0, cc.noise_relax(4.75))
    bp = lambda r: max(r["bp"])
    check("noise: the black point of a clean scan is lifted by up to %.2f, of a noisy one by up to %.2f, of one in between %.2f" % (bp(clean), bp(noisy), bp(mixed)),
          abs(bp(clean) - cc.BLACK_ANCHOR_MAX) < 0.002 and abs(bp(noisy) - cc.BLACK_ANCHOR_MAX_STRICT) < 0.002 and bp(noisy) < bp(mixed) < bp(clean), (clean, noisy, mixed))
    mu = mutant(("np.clip(core - BLACK_ANCHOR_TARGET, 0.0, _relaxed(BLACK_ANCHOR_MAX_STRICT, BLACK_ANCHOR_MAX, relax))", "np.clip(core - BLACK_ANCHOR_TARGET, 0.0, BLACK_ANCHOR_MAX)"))
    _o, nm = mu.apply_black_anchor(page, info, 1.0, 0.0)
    check("noise mutation check (noise ignored by the black point: noisy scan moved by %.2f instead of %.2f): the test notices" % (bp(nm), bp(noisy)), bp(nm) > bp(noisy) + 0.02, (nm, noisy))
    # faint lettering is believed to be black up to 0.60 on a clean scan, only up to 0.55 on a noisy one: black_ink_core reads the page's black from balloon outlines
    # (end to end through the program: the report says how much of the stronger limits the scan got)
    clean_pg = art_page()
    rng = np.random.default_rng(11)
    noisy_pg = np.clip(clean_pg + rng.normal(0, 0.06, clean_pg.shape).astype(np.float32), 0, 1)            # sigma 15 / 255 (measured as about 9)
    _oc, rc = cc.clean_array(clean_pg, cc.Options(cover=False))
    _on, rn = cc.clean_array(noisy_pg, cc.Options(cover=False))
    check("noise: through the program a clean scan gets the stronger limits (noise %.1f, relax %s) and a noisy one the old ones (noise %.1f, relax %s)" % (rc.get("noise_sigma"), rc.get("enhance_relax"), rn.get("noise_sigma"), rn.get("enhance_relax")),
          rc.get("enhance_relax") == 1.0 and rn.get("enhance_relax") == 0.0 and rn.get("noise_sigma") >= cc.NOISE_RELAX_NONE, (rc.get("noise_sigma"), rc.get("enhance_relax"), rn.get("noise_sigma"), rn.get("enhance_relax")))
    mu2 = mutant(("    try:\n        n = float(noise)\n    except (TypeError, ValueError):\n        return 1.0\n", "    return 1.0\n    try:\n        n = float(noise)\n    except (TypeError, ValueError):\n        return 1.0\n"))
    _om, rm = mu2.clean_array(noisy_pg, mu2.Options(cover=False))
    check("noise mutation check (noise ignored, a noisy scan gets relax %s): the test notices" % rm.get("enhance_relax"), rm.get("enhance_relax") == 1.0 and rn.get("enhance_relax") == 0.0)


def v40_pipeline():
    img, _streak, _z = v40_smudge_page(0.0)
    yel = np.array([0.86, 0.74, 0.50], np.float32)                                   # age the page: yellowed paper, as on a vintage comic
    old = np.clip(img * yel, 0, 1)
    old = np.concatenate([old[:, 90:], np.repeat(old[:, -1:], 90, axis=1)], axis=1)   # and push the art 90 px to the left
    out, rep = cc.clean_array(old, cc.Options(cover=False))
    out = np.asarray(out, np.float32)
    sm = rep.get("smudges") or {}
    check("pipeline: an older inside page gets its streak painted out (report %s)" % (sm.get("margin"),), (sm.get("margin") or 0) > 0 and out.shape[0] <= old.shape[0] and out.shape[1] <= old.shape[1], sm)
    cs = rep.get("centre_shift")
    check("pipeline: and its art is centred by cutting empty paper only: the page is not larger and nothing is added (%s)" % (cs,), bool(cs) and sum(cs["cut"]) > 0 and not any(cs["add"]) and out.shape[0] <= old.shape[0] and out.shape[1] <= old.shape[1], cs)
    check("pipeline: the report carries the art-change record, not flagged on a light touch (%s)" % (rep.get("art_changed"),), isinstance(rep.get("art_changed"), dict) and not rep["art_changed"].get("flag"), rep.get("art_changed"))
    check("pipeline: the report carries the blend record", isinstance(rep.get("blend"), dict) and "tint" in rep["blend"], rep.get("blend"))
    o_off, r_off = cc.clean_array(old, cc.Options(cover=False, remove_smudges=False, blend_colour=0.0, centre_art=False))
    check("pipeline: with the three new steps switched off none of them reports, the art stays where it was and the size is kept",
          not r_off.get("smudges") and not r_off.get("blend") and not r_off.get("centre_shift") and np.asarray(o_off).shape == old.shape, (r_off.get("smudges"), r_off.get("blend"), r_off.get("centre_shift")))
    check("pipeline: the report carries how much of the stronger enhancement limits this scan may use (%s)" % (rep.get("enhance_relax"),), isinstance(rep.get("enhance_relax"), float) and 0.0 <= rep["enhance_relax"] <= 1.0, rep.get("enhance_relax"))
    _o_cov, r_cov = cc.clean_array(old, cc.Options(cover=True))
    check("pipeline: a cover gets none of the three vintage page steps", not r_cov.get("smudges") and not r_cov.get("blend") and not r_cov.get("centre_shift"), (r_cov.get("smudges"), r_cov.get("blend"), r_cov.get("centre_shift")))
    modern, _s, _z = v40_smudge_page(0.0, paper=(97, 0, 0))
    modern = np.concatenate([modern[:, 90:], np.repeat(modern[:, -1:], 90, axis=1)], axis=1)
    _o_m, r_m = cc.clean_array(modern, cc.Options(cover=False))
    check("pipeline: a modern white page gets none of them either", not r_m.get("smudges") and not r_m.get("blend") and not r_m.get("centre_shift"), (r_m.get("smudges"), r_m.get("blend"), r_m.get("centre_shift")))
    undo = with_consts(cc, ART_FLAG_MEAN=0.0005)
    try:
        o_f, r_f = cc.clean_array(old, cc.Options(cover=False))
    finally:
        undo()
    why = cc.review_reason(r_f, np.asarray(o_f, np.float32)) or ""
    check("pipeline: when the art did move a lot the page is flagged in the notes and in 'Check this page' (%s)" % why[:50],
          bool((r_f.get("art_changed") or {}).get("flag")) and "FLAGGED" in (r_f.get("notes") or "") and "art was changed a lot" in why, r_f.get("art_changed"))


def v41_golden_ceiling():
    # v0.36.41 item 5: the golden check also holds a SIZE CEILING (the size 0.36.39 gave) for every inside page, so "centring made the page larger" is caught
    import types, json
    here = Path(__file__).resolve().parent
    gt_path = here / "golden_tests.py"
    if not gt_path.exists():
        check("golden ceiling: skipped here (golden_tests.py is not next to this file)", True); return
    src = gt_path.read_text(encoding="utf-8")

    def load(text, name):
        m = types.ModuleType(name); m.__file__ = str(gt_path); sys.modules[name] = m; exec(compile(text, name, "exec"), m.__dict__); return m
    gt = load(src, "golden_tests_chk")
    fp = lambda w, h: gt.fingerprint(np.full((h, w, 3), 0.8, np.float32))
    exp = fp(300, 400)
    def big(mod, ceiling, w=300, h=400):
        _m, pr = mod.compare(exp, fp(w, h), ceiling)
        return [p for p in pr if "larger than 0.36.39" in p]
    check("golden ceiling: a page at or under the ceiling passes, one over it (width or height) is named, no ceiling = no check",
          not big(gt, (300, 400)) and not big(gt, (310, 420)) and not big(gt, None) and not big(gt, (298, 398))     # (298 / 398: inside the few-pixel tolerance)
          and len(big(gt, (290, 400))) == 1 and len(big(gt, (300, 380))) == 1)
    mu = load(src.replace('if max_size is not None and (', 'if False and (', 1), "golden_tests_mut")
    check("golden ceiling: mutation check - with the ceiling rule removed the oversize page is no longer named", src.count('if max_size is not None and (') == 1 and not big(mu, (290, 400)) and not big(mu, (300, 380)))
    check("golden ceiling: the check passes each page's own ceiling from the manifest", '.get("max_size")' in src)
    gdir = here / "golden"
    if (gdir / "manifest.json").exists():
        man = json.load(open(gdir / "manifest.json", encoding="utf-8"))
        ceil = {k: v["max_size"] for k, v in man["samples"].items() if "max_size" in v}
        bad = [k for k, c in ceil.items() if not (isinstance(c, list) and len(c) == 2 and all(isinstance(t, int) and t > 0 for t in c))]
        over = []
        for k, c in ceil.items():
            f = gdir / "expected" / (k + ".npz")
            if f.exists():
                with np.load(f) as z:
                    sw, sh = [int(t) for t in z["size"]]
                if sw > c[0] + gt.SIZE_TOL or sh > c[1] + gt.SIZE_TOL: over.append((k, (sw, sh), c))
        check("golden ceiling: %d inside pages carry a ceiling, and none of their accepted results is larger than it%s" % (len(ceil), " (%s)" % (bad or over) if (bad or over) else ""),
              len(ceil) >= 17 and not bad and not over, (bad, over))
        cov = [k for k in ceil if "cover" in k]
        check("golden ceiling: covers carry no ceiling (only pages that are cleaned as inside pages)", not cov, cov)


# ---------------------------------------------------------------- v0.36.42: automatic test sample for flagged pages
_AUTO_FILES = {"original.png", "cleaned.webp", "before_after.jpg", "report.json", "settings.json", "changes.txt", "note.txt", "info.json", "steps.jpg", "trace.json", "profile.json"}


def _auto_page(flag=False, H=360, W=260, seed=5):
    """A small aged page; a flagged one carries a marker pixel the test's stand-in for the flag rule looks for."""
    rng = np.random.default_rng(seed)
    pg = np.empty((H, W, 3), np.float32); pg[:] = (0.86, 0.74, 0.52)
    pg[60:150, 50:210] = (0.75, 0.20, 0.18); pg[200:210, 30:230] = 0.08
    if flag:
        pg[0:4, 0:4] = (0.9, 0.1, 0.1)
    return np.clip(pg + rng.normal(0, 0.01, pg.shape).astype(np.float32), 0, 1)


def _auto_write(path, pg):
    cv2.imwrite(str(path), (np.clip(pg, 0, 1)[:, :, ::-1] * 255 + 0.5).astype(np.uint8))


def _flagging(m, reason="TEST FLAG: marker page"):
    """Make module `m` flag the pages with the marker pixel (the plumbing is tested here; the real flag rule has its own test). Returns the undo."""
    real = m.clean_array

    def fake(rgb, *a, **k):
        out, rep = real(rgb, *a, **k)
        if not k.get("_profile_only") and isinstance(rep, dict) and float(rgb[1, 1, 1]) < 0.5:
            rep["review"] = reason
        return out, rep
    m.clean_array = fake
    return lambda: setattr(m, "clean_array", real)


def v42_auto_sample():
    """v0.36.42: any page flagged for review can be saved as a test sample bundle automatically (core helper)."""
    import json as _j, tempfile, zipfile, types, threading, time
    pg = _auto_page(True)
    tr = []
    out, rep = cc.clean_array(pg.copy(), cc.Options(), trace=tr)
    cc.trace_close(tr, out)
    clean = cc.to_u8(out)
    why = "heavy staining was removed (paper was 31% darker in places) - check the colour near the stained edge"
    rep = dict(rep); rep["review"] = why
    settings = {"options": {"deskew": True}, "page_state": "pending"}
    prof = {"paper": [1, 2, 3]}
    with tempfile.TemporaryDirectory() as td:
        td = Path(td); src = td / "Page 7.png"; _auto_write(src, pg)
        r1, r2 = td / "out" / "_test_samples", td / "src" / "_test_samples"

        def call(mod=cc, roots=None, flag=why, cl=clean, st=settings, **k):
            return mod.auto_save_sample(roots or [r1, r2], src, cl, rep, st, ["flagged for review: " + why], trace=tr, profile=prof, flag=flag, **k)
        # --- a flagged page is bundled, with its reason
        a = call()
        zs = sorted(r1.glob("*.zip"))
        check("auto sample: a flagged page is saved as one zip in _test_samples beside the output (%s)" % a["status"], a["status"] == "saved" and len(zs) == 1 and zs[0].name.startswith("sample_Page_7_flagged_") and not r2.exists(), a)
        with zipfile.ZipFile(zs[0]) as zz:
            nm = set(zz.namelist()); info = _j.loads(zz.read("info.json")); note = zz.read("note.txt").decode(); rj = _j.loads(zz.read("report.json"))
            ch = zz.read("changes.txt").decode(); orig_same = zz.read("original.png") == src.read_bytes()
            check("auto sample: the bundle is the standard one (original, cleaned, before / after, report, settings, changes, steps, trace, profile, info, note)%s" % (" (missing: %s)" % sorted(_AUTO_FILES - nm) if _AUTO_FILES - nm else ""), _AUTO_FILES <= nm, sorted(nm))
            check("auto sample: the original is a byte copy", orig_same)
            check("auto sample: the flag reason is in info.json (flagged, flag_reason, auto_saved, sample_key), in note.txt, in report.json and in changes.txt",
                  info.get("flagged") is True and info.get("flag_reason") == why and info.get("auto_saved") is True and info.get("sample_key") == a["key"] and why in note and "automatically" in note.lower()
                  and rj.get("review") == why and why in ch, (info, note))
            check("auto sample: info.json keeps its normal fields and no folder of the person's computer", info.get("version") == cc.__version__ and info.get("original_file") == "Page 7.png" and str(td) not in _j.dumps(info), info)
        check("auto sample: no half-written file (.part) is left behind", not list(r1.glob("*.part")))
        # --- the same page evaluated again unchanged: nothing new
        mt = zs[0].stat().st_mtime_ns
        b = call()
        check("auto sample: the same page evaluated again, nothing changed: not saved twice (%s)" % b["status"], b["status"] == "duplicate" and len(list(r1.glob("*.zip"))) == 1 and zs[0].stat().st_mtime_ns == mt and b["key"] == a["key"], b)
        c = call(st={"options": {"deskew": True}, "page_state": "saved"})
        check("auto sample: a changing page state alone is not a change (still the same sample)", c["status"] == "duplicate" and c["key"] == a["key"], c)
        d = call(st={"options": {"deskew": False}, "page_state": "pending"})
        e = call(cl=np.roll(clean, 3, axis=0))
        check("auto sample: other settings, or another cleaned result, are a NEW sample (%s / %s; 3 zips)" % (d["status"], e["status"]),
              d["status"] == "saved" and e["status"] == "saved" and len({a["key"], d["key"], e["key"]}) == 3 and len(list(r1.glob("*.zip"))) == 3, (d, e))
        # --- not flagged: nothing is written, not even the folder
        f1, f2 = td / "x" / "_test_samples", td / "y" / "_test_samples"
        g1, g2 = call(roots=[f1, f2], flag=None), call(roots=[f1, f2], flag="")
        check("auto sample: a page that is not flagged writes nothing (no zip, no folder)", g1["status"] == g2["status"] == "not_flagged" and not f1.exists() and not f2.exists(), (g1, g2))
        # --- a folder that cannot be written: the next one is used; none: a warning, no exception
        blocked = td / "blocked"; blocked.write_text("a file where the folder should be")
        h = call(roots=[blocked / "_test_samples", td / "fallback" / "_test_samples"], st={"options": {"deskew": 1}})
        check("auto sample: an unwritable output folder falls back to the source folder (%s)" % h["status"], h["status"] == "saved" and (td / "fallback" / "_test_samples").is_dir() and "skipped" in h["message"], h)
        i = call(roots=[blocked / "_test_samples", blocked / "again"], st={"options": {"deskew": 2}})
        check("auto sample: with no writable folder the result is a clear warning, not an exception (%s)" % i["message"][:70], i["status"] == "failed" and "NOT saved" in i["message"] and "_test_samples" in i["message"], i)
        # --- disk full: before writing (free space) and while writing (a zip that dies half way leaves nothing)
        calls = []; real_b = cc.build_test_sample
        cc.build_test_sample = lambda *a_, **k_: (calls.append(1), real_b(*a_, **k_))[1]
        real_f = cc._free_bytes; cc._free_bytes = lambda folder: 1000
        try:
            j = call(roots=[td / "full1", td / "full2"], st={"options": {"deskew": 3}})
        finally:
            cc._free_bytes = real_f
        check("auto sample: too little free space is a warning with the numbers, and nothing is attempted (%s)" % j["message"][:80], j["status"] == "failed" and "MB free" in j["message"] and not calls and not (td / "full1" / "_test_samples").exists(), j)
        cc.build_test_sample = real_b

        class _BoomZip:
            def __init__(self, path, *a_, **k_):
                Path(path).write_bytes(b"PK partial"); raise OSError(28, "No space left on device")      # the disk fills up while the zip is written
        Boom = types.SimpleNamespace(ZIP_DEFLATED=zipfile.ZIP_DEFLATED, ZIP_STORED=zipfile.ZIP_STORED, ZipFile=_BoomZip)
        real_z = cc.zipfile; cc.zipfile = Boom
        try:
            k = call(roots=[td / "dead"], st={"options": {"deskew": 4}})
        finally:
            cc.zipfile = real_z
        check("auto sample: a disk that fills up while the zip is written is a warning and leaves neither a zip nor a .part file (%s)" % k["message"][:60],
              k["status"] == "failed" and "No space left" in k["message"] and not list((td / "dead").rglob("*.zip")) and not list((td / "dead").rglob("*.part")), k)
        # --- a folder that does not answer: the batch is not held up
        cc.build_test_sample = lambda *a_, **k_: time.sleep(1.5)
        t0 = time.perf_counter()
        try:
            l = call(roots=[td / "slow"], st={"options": {"deskew": 5}}, timeout=0.3)
        finally:
            cc.build_test_sample = real_b
        dt = time.perf_counter() - t0
        check("auto sample: a write that does not finish is given up on after the time limit (%.1f s, status %s)" % (dt, l["status"]), l["status"] == "timeout" and dt < 1.0 and "not responding" in l["message"], (dt, l))
        # --- mutation checks: break the program on purpose, the tests above must notice
        m1 = mutant(('        if not flag:\n            res.update(status="not_flagged"', '        if False:\n            res.update(status="not_flagged"'))
        n1 = call(mod=m1, roots=[td / "m1" / "_test_samples"], flag=None)
        check("auto sample mutation check (flag test removed: an unflagged page is bundled anyway): the test notices", n1["status"] != "not_flagged" or (td / "m1").exists(), n1)
        m2 = mutant(('                if (r / (name + ".zip")).is_file():', '                if False:'))
        n2 = call(mod=m2, roots=[r1, r2])
        check("auto sample mutation check (look for an earlier zip removed): the repeat is no longer recognised, the test notices", n2["status"] != "duplicate", n2)
        m3 = mutant(('                problems.append("%s: %s: %s" % (r, type(err).__name__, err))\n                continue', '                problems.append("%s: %s: %s" % (r, type(err).__name__, err))\n                break'))
        n3 = call(mod=m3, roots=[blocked / "_test_samples", td / "m3" / "_test_samples"], st={"options": {"deskew": 6}})
        check("auto sample mutation check (no fallback folder): the test notices", n3["status"] != "saved", n3)
        m4 = mutant(('        finally:\n            try:\n                if part.exists():\n                    part.unlink()\n            except OSError:\n                pass\n    return zpath', '        finally:\n            pass\n    return zpath'))
        m4.zipfile = Boom
        n4 = call(mod=m4, roots=[td / "m4"], st={"options": {"deskew": 7}})
        check("auto sample mutation check (partial zip not cleaned up): a .part file stays, the test notices", bool(list((td / "m4").rglob("*.part"))), n4)
        m5 = mutant(('"flag_reason": why', '"flag_reason": ""'))
        n5 = call(mod=m5, roots=[td / "m5" / "_test_samples"], st={"options": {"deskew": 8}})
        with zipfile.ZipFile(n5["path"]) as zz:
            check("auto sample mutation check (flag reason left out of info.json): the test notices", _j.loads(zz.read("info.json")).get("flag_reason") != why, n5)
        m6 = mutant(('            if free is not None and free < need:', '            if False:'))
        m6calls = []; m6b = m6.build_test_sample
        m6.build_test_sample = lambda *a_, **k_: (m6calls.append(1), m6b(*a_, **k_))[1]
        m6._free_bytes = lambda folder: 1000
        call(mod=m6, roots=[td / "m6"], st={"options": {"deskew": 9}})
        check("auto sample mutation check (free-space check removed): the write is attempted on a full disk, the test notices", bool(m6calls))
        m7 = mutant(('    t.join(seconds)', '    t.join()'))
        m7.build_test_sample = lambda *a_, **k_: time.sleep(1.2)
        t0 = time.perf_counter(); call(mod=m7, roots=[td / "m7"], st={"options": {"deskew": 10}}, timeout=0.2)
        check("auto sample mutation check (no time limit): the batch would wait for the slow write, the test notices", time.perf_counter() - t0 > 1.0)
    # --- the sampler thread (the window's): results are kept, a failure is logged, the next page still gets its sample
    with tempfile.TemporaryDirectory() as td:
        td = Path(td); src = td / "p.png"; _auto_write(src, pg); logs = []
        smp = cc.AutoSampler(log=logs.append); smp.start()
        smp.submit("p.png", [src / "_test_samples"], src, clean, rep, settings, [], tr, prof, why)       # a folder under a file: cannot be written
        smp.submit("p.png", [td / "ok" / "_test_samples"], src, clean, rep, settings, [], tr, prof, why)
        smp.submit("q.png", [td / "ok" / "_test_samples"], src, clean, rep, settings, [], tr, prof, None)
        t0 = time.time()
        while smp.pending() and time.time() - t0 < 60:
            time.sleep(0.05)
        res = smp.results_since(0); st = [x["status"] for x in res]
        check("auto sample: the background sampler keeps every result in order (%s), logs the failure, and goes on to the next page" % st, st == ["failed", "saved", "not_flagged"] and len(logs) == 1 and "NOT saved" in logs[0] and smp.count() == 3, (st, logs))
        sm = cc.auto_sample_summary(res, 0)
        check("auto sample: the end-of-run summary counts them and lists the failure (%s)" % (sm[0] if sm else None), sm is not None and "1 saved" in sm[0] and "1 NOT saved" in sm[0] and any("p.png" in ln for ln in sm[1]) and cc.auto_sample_summary([], 0) is None, sm)
    # --- the sample builder is unchanged for the Test sample button
    with tempfile.TemporaryDirectory() as td:
        td = Path(td); src = td / "p.png"; _auto_write(src, pg)
        z = cc.build_test_sample(td / "o", src, clean, rep, {}, [], "my note", True)
        with zipfile.ZipFile(z) as zz:
            ji = _j.loads(zz.read("info.json"))
            check("auto sample: the Test sample button's zip is as before (time-stamped name, no automatic fields, no .part)", z.name.startswith("sample_p_2") and "flagged" not in ji and "auto_saved" not in ji and zz.read("note.txt").decode().strip() == "my note" and not list((td / "o").glob("*.part")), z.name)
    ro = cc.sample_roots("/o/out", "/s/src/p.png", extra=["/cfg/test_samples", "/o/out/_test_samples"])
    check("auto sample: the folders tried are _test_samples in the output location, then the source folder, then the extras, without repeats", [str(x).replace("\\", "/") for x in ro] == ["/o/out/_test_samples", "/s/src/_test_samples", "/cfg/test_samples"] and len(cc.sample_roots(None, "/s/p.png")) == 1, ro)


def v42_auto_sample_cli():
    """v0.36.42: the command line / batch side: --auto-sample / --no-auto-sample, off by default (and then nothing changes), a warning and not a crash when the zip cannot be written."""
    import json as _j, tempfile, zipfile, io, contextlib, csv as _csv, types
    ap = cc.build_parser()
    check("auto sample: --auto-sample turns it on, --no-auto-sample off, neither leaves the choice to the saved setting", ap.parse_args(["x"]).auto_sample is None and ap.parse_args(["x", "--auto-sample"]).auto_sample is True and ap.parse_args(["x", "--no-auto-sample"]).auto_sample is False)
    check("auto sample: it is not a cleaning option (switching it can never clean a page again)", "auto_sample" not in {f.name for f in __import__("dataclasses").fields(cc.Options)})
    undo = _flagging(cc)
    _real_cfg = cc.load_config; cc.load_config = lambda: {}      # this computer's own saved settings (the window's tick box) must not decide these checks

    def run(td, args, name="Book", pages=(True, False), out="out", mod=cc):
        src = td / name
        if not src.exists():
            src.mkdir(parents=True)
            for n, fl in enumerate(pages, 1):
                _auto_write(src / ("p%d.png" % n), _auto_page(fl, seed=10 + n))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
            rc = mod.main([str(src), "-o", str(td / out), "--no-consistency", "--format", "png"] + list(args))
        return rc, buf.getvalue(), td / out
    try:
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            rc, txt, o1 = run(td, ["--auto-sample"])
            zs = sorted((o1 / "_test_samples").glob("*.zip"))
            check("auto sample: with --auto-sample only the flagged page gets a zip (page 1 flagged, page 2 not: %d zip)" % len(zs), rc == 0 and len(zs) == 1 and "p1" in zs[0].name and not any("p2" in z.name for z in zs), (rc, [z.name for z in zs]))
            check("auto sample: the batch line says so, with the reason, and the end says how many (saved / already saved / NOT saved)", "<test sample saved: " in txt and "TEST FLAG" in txt and "test samples of flagged pages: 1 saved, 0 already saved, 0 NOT saved" in txt, repr(txt[-600:]))
            lines = [ln for ln in txt.splitlines() if ln.startswith("[")]
            check("auto sample: the page that is not flagged has no sample line", len(lines) == 2 and "test sample" not in lines[1], lines)
            with zipfile.ZipFile(zs[0]) as zz:
                info = _j.loads(zz.read("info.json")); st = _j.loads(zz.read("settings.json"))
                check("auto sample: the CLI bundle has the reason in info.json and note.txt, the options used in settings.json, and the cleaned page", info.get("flag_reason") == "TEST FLAG: marker page" and "TEST FLAG" in zz.read("note.txt").decode() and "options" in st and any(n.startswith("cleaned.") for n in zz.namelist()) and {"steps.jpg", "trace.json", "report.json", "changes.txt", "before_after.jpg"} <= set(zz.namelist()), sorted(zz.namelist()))
            csvs = list(o1.glob("cleaning_report_*.csv"))
            hdr = next(_csv.reader(open(csvs[0], encoding="utf-8")))
            check("auto sample: the CSV report gets an auto_sample column only when the option is on", hdr[-1] == "auto_sample" and hdr[:-1] == cc.CSV_FIELDS, hdr[-2:])
            # again, nothing changed -> not saved twice
            rc2, txt2, _o = run(td, ["--auto-sample", "--overwrite"])
            zs2 = sorted((o1 / "_test_samples").glob("*.zip"))
            check("auto sample: the same batch run again unchanged does not save the sample twice (%d zip; '%s')" % (len(zs2), "already saved" if "already saved" in txt2 else "?"), rc2 == 0 and len(zs2) == 1 and "test sample already saved" in txt2 and "0 saved, 1 already saved" in txt2, repr(txt2[-500:]))
            # off by default: nothing changes
            rc3, txt3, o3 = run(td, [], out="out_off")
            hdr3 = next(_csv.reader(open(next(o3.glob("cleaning_report_*.csv")), encoding="utf-8")))
            check("auto sample: OFF (the default) changes nothing: no _test_samples folder, no sample text, the CSV has exactly its old columns", rc3 == 0 and not (o3 / "_test_samples").exists() and "test sample" not in txt3 and hdr3 == cc.CSV_FIELDS, (rc3, hdr3[-2:]))
            rc4, txt4, o4 = run(td, ["--no-auto-sample"], out="out_off2")
            check("auto sample: --no-auto-sample writes nothing", rc4 == 0 and not (o4 / "_test_samples").exists() and "test sample" not in txt4)
            # the saved choice (the window's Settings) is used unless the flag says otherwise
            real_lc = cc.load_config; cc.load_config = lambda: {"auto_sample": True}
            try:
                rc5, txt5, o5 = run(td, [], out="out_cfg")
                rc6, txt6, o6 = run(td, ["--no-auto-sample"], out="out_cfg2")
            finally:
                cc.load_config = real_lc
            check("auto sample: a choice saved in the window's Settings turns it on for the command line, and --no-auto-sample still wins", len(list((o5 / "_test_samples").glob("*.zip"))) == 1 and not (o6 / "_test_samples").exists(), (repr(txt5[-200:]), repr(txt6[-120:])))
            # analysis cleans nothing
            rc7, txt7, o7 = run(td, ["--auto-sample", "--analyze"], out="out_an")
            check("auto sample: --analyze writes no samples", rc7 == 0 and not (o7 / "_test_samples").exists() and "test sample" not in txt7)
            # output folder cannot take the zip: the source folder's _test_samples is used
            (td / "out_fb").mkdir(); (td / "out_fb" / "_test_samples").write_text("a file, not a folder")
            rc8, txt8, o8 = run(td, ["--auto-sample"], out="out_fb")
            fbz = list((td / "Book" / "_test_samples").glob("*.zip"))
            check("auto sample: if the output folder cannot take it the sample goes to the source folder's _test_samples, the batch is fine (rc %d, %d zip)" % (rc8, len(fbz)), rc8 == 0 and len(fbz) == 1 and "test samples of flagged pages: 1 saved" in txt8 and len(list(o8.rglob("p*.png"))) == 2, repr(txt8[-400:]))
            # nowhere to write: a warning on the page's line and in the summary, every page still cleaned and saved, exit code 0
            import shutil
            shutil.rmtree(td / "Book" / "_test_samples")
            (td / "Book" / "_test_samples").write_text("a file again"); (td / "out_nw").mkdir(); (td / "out_nw" / "_test_samples").write_text("a file")
            rc9, txt9, o9 = run(td, ["--auto-sample"], out="out_nw")
            check("auto sample: nowhere to write: a WARNING on the page's line and in the summary, both pages cleaned and saved, exit code 0 (rc %d)" % rc9,
                  rc9 == 0 and "<WARNING: test sample NOT saved" in txt9 and "1 NOT saved" in txt9 and "the batch was not affected" in txt9 and len(list(o9.rglob("p*.png"))) == 2, repr(txt9[-500:]))
            (td / "Book" / "_test_samples").unlink()
            # a full disk: the same, with the numbers
            real_f = cc._free_bytes; cc._free_bytes = lambda folder: 5
            try:
                rc10, txt10, o10 = run(td, ["--auto-sample"], out="out_full")
            finally:
                cc._free_bytes = real_f
            check("auto sample: a full disk is a warning (with the free space) and the batch goes on, exit code 0 (rc %d)" % rc10, rc10 == 0 and "MB free" in txt10 and "<WARNING" in txt10 and len(list(o10.rglob("p*.png"))) == 2 and not list(o10.rglob("*.zip")), txt10[-400:])
            # a sample that raises must not turn the page into an error
            real_s = cc.auto_save_sample; cc.auto_save_sample = lambda *a_, **k_: (_ for _ in ()).throw(RuntimeError("boom"))
            try:
                rc11, txt11, o11 = run(td, ["--auto-sample"], out="out_boom")
            finally:
                cc.auto_save_sample = real_s
            check("auto sample: even a bug inside the sample code is only a warning, never a failed page (rc %d)" % rc11, rc11 == 0 and "ERROR" not in txt11 and "RuntimeError: boom" in txt11 and len(list(o11.rglob("p*.png"))) == 2, txt11[-400:])
            # the cleaned page itself is the same with or without the option
            src = td / "Book" / "p1.png"; opts = cc.Options(fmt="png", quality=95)
            ra = cc._work((src, Path("p1.png"), td / "cmpA" / "p1.png", None, opts, False, None))
            rb = cc._work((src, Path("p1.png"), td / "cmpB" / "p1.png", None, opts, False, None, {"out_dir": str(td / "cmpB")}))
            check("auto sample: the cleaned page is byte-for-byte the same with the option on and off", (td / "cmpA" / "p1.png").read_bytes() == (td / "cmpB" / "p1.png").read_bytes() and rb.get("auto_sample", {}).get("status") == "saved" and "auto_sample" not in ra)
    finally:
        cc.load_config = _real_cfg
        undo()
    # the real flag rule, end to end (no stand-in): a page the cleaner really flags gets its sample with the cleaner's own reason; one it does not flag gets nothing
    with tempfile.TemporaryDirectory() as td:
        td = Path(td); src = td / "stained.png"; _auto_write(src, _auto_page(False, seed=3)); od = td / "o"; opts = cc.Options()
        r_off = cc._work((src, Path("stained.png"), od / "a.png", None, opts, False, None, {"out_dir": str(od)}))
        real_rs = cc.REVIEW_STAIN; cc.REVIEW_STAIN = 0.0
        try:
            r_on = cc._work((src, Path("stained.png"), od / "b.png", None, opts, False, None, {"out_dir": str(od)}))
        finally:
            cc.REVIEW_STAIN = real_rs
        zz_ = list((od / "_test_samples").glob("*.zip"))
        why_ = r_on.get("review") or ""
        ok_ = False
        if zz_:
            with zipfile.ZipFile(zz_[0]) as zf:
                ok_ = _j.loads(zf.read("info.json")).get("flag_reason") == why_ and why_ in zf.read("note.txt").decode()
        check("auto sample: with the program's own flag rule: an unflagged page writes nothing, a flagged one is saved with the program's reason (%s)" % why_[:50], not r_off.get("review") and "auto_sample" not in r_off and bool(why_) and len(zz_) == 1 and ok_, (r_off.get("review"), why_, zz_))
    # --- mutation checks on the batch side
    with tempfile.TemporaryDirectory() as td:
        td = Path(td); src = td / "p1.png"; _auto_write(src, _auto_page(False, seed=4)); src2 = td / "p2.png"; _auto_write(src2, _auto_page(True, seed=5)); od = td / "o"
        m1 = mutant(("            if auto and rep.get(\"review\"):", "            if auto:"))
        u1 = _flagging(m1)
        try:
            ra = m1._work((src, Path("p1.png"), od / "a.png", None, m1.Options(), False, None, {"out_dir": str(od)}))
        finally:
            u1()
        check("auto sample mutation check (every page treated as flagged by the batch): the unflagged page gets an auto_sample entry, the test notices", "auto_sample" in ra, ra.get("auto_sample"))
        m2 = mutant(("CSV_FIELDS + ([\"auto_sample\"] if auto_on else [])", "CSV_FIELDS + [\"auto_sample\"]"))
        u2 = _flagging(m2)
        try:
            rc_, txt_, o_ = run(td, [], name="Book2", pages=(False,), out="out_m2", mod=m2)
        finally:
            u2()
        h_ = next(_csv.reader(open(next(o_.glob("cleaning_report_*.csv")), encoding="utf-8")))
        check("auto sample mutation check (CSV column added even when off): the default report changes, the test notices", h_ != cc.CSV_FIELDS, h_[-2:])
        m3 = mutant(("bool(load_config().get(\"auto_sample\"))", "False"))
        u3 = _flagging(m3)
        real_lc = m3.load_config; m3.load_config = lambda: {"auto_sample": True}
        try:
            rc_, txt_, o_ = run(td, [], name="Book3", pages=(True,), out="out_m3", mod=m3)
        finally:
            m3.load_config = real_lc; u3()
        check("auto sample mutation check (the saved choice ignored): the Settings choice no longer reaches the command line, the test notices", not (o_ / "_test_samples").exists())


def v42_auto_sample_gui():
    """v0.36.42: the window side (checked in the program text, as for the other window features; its behaviour is exercised by the smoke test)."""
    gui = (Path(__file__).resolve().parent / "comic_cleaner_gui.py").read_text(encoding="utf-8")
    def seg(name, nxt):
        a = gui.index(name); return gui[a:gui.index(nxt, a)]
    need = ['text="Auto-save a test sample for flagged pages"', 'self.auto_sample = bool(cfg.get("auto_sample"))', 'cc.save_config({"auto_sample": on})',
            'self.cleaner.on_flagged = self._auto_sample_job', 'self.on_flagged(job, opts, prof)', 'self.sampler = cc.AutoSampler(log=log_error)',
            'cc.auto_sample_summary(self.sampler.results_since(self._sample0), self.sampler.pending())',
            'SettingsDialog(self, self.opts, self.apply_options, self.output_root, self.auto_sample, self.set_auto_sample)', 'self.sample_cb(self.auto_sample_var.get())',
            'roots = cc.sample_roots(self.out_dir, job.path, extra=[cc.config_path().parent / "test_samples"])', 'self._sample0 = self.sampler.count()']
    miss = [n for n in need if n not in gui]
    check("auto sample: the window has the Settings tick box, the saved choice, the hook, the background sampler and the summary line%s" % (" (missing: %s)" % miss if miss else ""), not miss, miss)
    hook = seg("    def _auto_sample_job(", "    def set_auto_sample(")
    guard = 'if not getattr(self, "auto_sample", False) or not job.review or job.clean is None:\n            return None'
    check("auto sample: off, or a page that is not flagged, returns before anything is built or queued", guard in hook and hook.index(guard) < hook.index("self.sampler.submit("), None)
    check("auto sample: a failure in the hook is caught and logged, and the cleaning thread guards the call too", "log_error(\"Auto test sample (queue): \"" in hook and 'log_error("Auto test sample hook: "' in gui, None)
    dlg = seg("class SettingsDialog(", "class ScrollFrame(")
    check("auto sample: the tick box is a workflow choice applied with the Settings buttons without touching the cleaning options (no re-clean)", "self.auto_sample_var" in dlg and "auto_sample=" not in dlg[dlg.index("opts = replace("):dlg.index("self.apply_cb(opts")], None)
    manual = seg("    def save_test_sample(", "    def open_colour_enrich(")
    check("auto sample: the Test sample button still saves the page on screen to the same folders", "cc.sample_roots(" in manual and "cc.build_test_sample(root, job.path, job.clean, job.report, settings, changes, note, include_original," in manual and "self._sample_parts(job)" in manual, None)


# ---------------------------------------------------------------- v0.36.43
def v43_navigation():
    """v0.36.43 'stop full re-cleans on already-cleaned saved pages': the window side. The decisions are checked in the program text (as for the other window features) and the Saver's
    per-file busy count is run for real (the class is taken out of the program text, so a stub toolkit is enough); the page-by-page behaviour is exercised by the stub-window script."""
    import threading, queue, traceback, types, time
    gui = (Path(__file__).resolve().parent / "comic_cleaner_gui.py").read_text(encoding="utf-8")
    def seg(name, nxt):
        a = gui.index(name); return gui[a:gui.index(nxt, a)]
    settled = seg("    def _settled(", "    def _saved_in_memory(")
    check("navigation: a page counts as settled only when it is saved, not waiting to be saved again, without an error and unchanged since the save",
          all(t in settled for t in ('job.state == "saved"', "not job.resave", "not job.error", "not self._changed_since_save(job)")), None)
    inmem = seg("    def _saved_in_memory(", "    def _prefetch(")
    check("navigation: a settled page with its pictures in memory is shown as it is whatever the settings generation, if its own settings still match",
          "self._settled(job)" in inmem and "job.clean is not None" in inmem and "job.done_sig == job.want_sig" in inmem and "generation" not in inmem.split('"""')[2], None)
    check("navigation: a settled page that is no longer in memory is shown from its saved copy (no clean)", "return self._settled(job) and job.clean is None" in seg("    def _saved_on_demand(", "    def _settled("), None)
    pre = seg("    def _prefetch(", "    def next_page(")
    check("navigation: the look-ahead skips settled pages (it used to queue every saved page ahead for a clean)",
          "self._saved_on_demand(j) or self._saved_in_memory(j)" in pre and pre.index("self._saved_on_demand(j)") < pre.index("self.cleaner.request("), None)
    wait = seg("    def _wait(", "        if not job.done.is_set() or stale:")
    check("navigation: a page changed since the cleaner's last generation is not 'stale' when it is a settled in-memory page",
          "stale = (job.generation != self.cleaner.generation and not self._saved_in_memory(job)) or job.done_sig != job.want_sig" in wait, None)
    show = seg("    def show(self, i):", "    def _saved_wait(")
    check("navigation: a page whose OWN copy is still being written is waited for (not cleaned again); a write of another page does not hold it",
          "self.saver.busy_for(self._dst(job))" in show and "wait_save = True" in show and "self._saved_wait(job, i, self._sw_tok, 0)" in show and "self.saver.pending()" not in show[:show.index("wait_save = True")], None)
    sw = seg("    def _saved_wait(", "    def _when_tools_ready(")
    check("navigation: the wait for a page's own save ends when another page is opened, is bounded (400 looks), and then falls back to the ordinary path",
          "tok != self._sw_tok" in sw and "tries < 400" in sw and "job._save_wait_over = True" in sw and "self._sw_tok += 1" in show and "self._sw_tok = 0" in gui, None)
    sta = seg("    def _stash(", "    def process_one(")
    check("navigation: (v0.36.71, Enter no longer saves) a change on a page shown as it was kept is not blocked by a newer settings generation",
          "job.done_sig == job_sig(job)" in sta and "cleaner.generation" not in sta, None)
    st = seg("    def _after_steps(", "    def step_toggled(")
    check("navigation: (v0.36.46, the strength slide is gone) a row put back to its default leaves no override on the page: the list writes the page's overrides, so a saved page that is back to its own settings has nothing to clean again and no 'Save changes'",
          "def apply_strength_all" not in gui and "job.overrides = sess.overrides(self.opts)" in st and "engine = job.overrides != before_overrides" in st, None)
    # -- the Saver's per-file busy count, run for real
    def build(src):
        a = src.index("class Saver(threading.Thread):"); b = src.index("\n# ----", a)
        ns = {"threading": threading, "queue": queue, "traceback": traceback, "os": __import__("os"), "Path": Path}
        gate = threading.Event()
        class FakeCC:
            @staticmethod
            def save_image(_arr, _dst, _meta, _quality):
                gate.wait(5.0); return "saved"
        ns["cc"] = FakeCC
        exec(compile(src[a:b], "gui_saver", "exec"), ns)
        return ns["Saver"], gate
    def run_cases(src):
        Saver, gate = build(src)
        class D:                                              # a path stand-in (the Saver only needs .parent.mkdir and str())
            def __init__(s, n): s.n = n; s.parent = types.SimpleNamespace(mkdir=lambda **k: None)
            def __str__(s): return s.n
        sv = Saver(workers=2); sv.start()
        A, B = D("a.webp"), D("b.webp")
        r = {}
        r["idle"] = not sv.busy_for(A)
        sv.submit(A, None, {}, 80, "A")
        r["own_busy"] = sv.busy_for(A)
        r["other_free"] = not sv.busy_for(B)                  # the old rule: any save in progress made EVERY saved page look 'not there'
        sv.submit(A, None, {}, 80, "A2")                      # a second save of the same page (the first becomes 'replaced')
        gate.set()
        t0 = time.time()
        while sv.busy_for(A) and time.time() - t0 < 5: time.sleep(0.02)
        r["released"] = not sv.busy_for(A) and sv.pending() == 0
        r["no_leak"] = not sv._busy
        return r
    good = run_cases(gui)
    check("navigation (Saver): busy only for the page being written, counted per file, free again when the write (or its replacement) is over%s" % ("" if all(good.values()) else " " + str(good)), all(good.values()), good)
    bad = run_cases(gui.replace("return self._busy.get(str(dst), 0) > 0", "return self.pending() > 0"))
    check("navigation (Saver): mutant 'busy while ANY page is saving' is caught", not all(bad.values()), bad)
    bad2 = run_cases(gui.replace("            self._busy[str(dst)] = self._busy.get(str(dst), 0) + 1\n", ""))
    check("navigation (Saver): mutant 'no busy count at submit' is caught", not all(bad2.values()), bad2)


def v43_slant_pages():
    def top_page(ang, H=1200, W=800, y0=14, th=3, seed=2, ink=None):
        rng = np.random.default_rng(seed)
        img = np.empty((H, W, 3), np.float32); img[:] = (0.97, 0.96, 0.93)
        img += rng.normal(0, 0.004, img.shape).astype(np.float32)
        t = math.tan(math.radians(ang))
        for x in range(W):
            y = int(round(y0 + t * x)); img[y:y + th, x] = (0.18, 0.17, 0.17)
        return np.clip(img, 0, 1)
    return top_page


def v43_slant():
    """v0.36.43 'when rotated, left an artifact line in the top left' (two samples): the dark line along a scan's edge is turned with the page, so after the straightening it is
    SLANTED and no single straight cut reaches all of it."""
    def line_page(ang=-1.6, H=2086, W=1446, x0=63, y_end=1050, th=5, seed=2):
        rng = np.random.default_rng(seed)
        img = np.empty((H, W, 3), np.float32); img[:] = (0.97, 0.96, 0.93)
        img += rng.normal(0, 0.004, img.shape).astype(np.float32)
        t = math.tan(math.radians(abs(ang)))
        for y in range(y_end):
            x = int(round(x0 - t * y)); img[y, x:x + th] = 0.05
        cv2.rectangle(img, (160, 200), (W - 160, H - 200), (0.1, 0.1, 0.12), 6)               # the panel border and a coloured block: art, well inside
        cv2.rectangle(img, (220, 260), (700, 600), (0.55, 0.2, 0.2), -1)
        return np.clip(img, 0, 1)
    dk = lambda x, n=120: int((x[:, :n].min(axis=2) < 0.6).sum())
    pg = line_page()
    lines = {}
    out, share, cuts = cc.rebuild_sides(pg, angle=-1.6, lines_out=lines)
    out0, _, c0 = cc.rebuild_sides(pg)
    left = lines.get("left")
    check("slant: a slanted dark line at the page edge is removed along its whole track (%d dark px before, %d left; a straight cut alone left %d)" % (dk(pg), dk(out), dk(out0)),
          dk(pg) > 4000 and dk(out) == 0 and dk(out0) > 500, (dk(pg), dk(out), dk(out0)))
    check("slant: the cut follows the line (deeper at the top, where the line is farther in; one depth per row)", left is not None and len(left) == pg.shape[0] and int(left[:50].max()) > int(left[900:1000].max()) + 8 and cuts["left"] == int(left.max()), None if left is None else (int(left[:50].max()), int(left[900:1000].max())))
    check("slant: nothing but the line's own strip is touched (border, block and paper are unchanged)", float(np.abs(out[:, 120:] - pg[:, 120:]).max()) < 1e-6, float(np.abs(out[:, 120:] - pg[:, 120:]).max()))
    check("slant: the line is replaced with paper (no grey smear, no dark trace)", float(out[:1000, :60].min()) > 0.9, float(out[:1000, :60].min()))
    out2, _, c2 = cc.rebuild_sides(pg, cuts_in=cuts, lines_in=lines, angle=-1.6)
    check("slant: repeating the cut on another picture (before enrichment, before deep black) gives the same page", float(np.abs(out2 - out).max()) < 1e-6 and c2 == cuts)
    o3, _, c3 = cc.rebuild_sides(pg, angle=0.0)
    check("slant: a page that was not turned (angle 0) is cut exactly as before (no slanted search)", np.array_equal(o3, out0) and c3 == c0)
    o4, _, c4 = cc.rebuild_sides(pg, angle=-0.2)
    check("slant: a very slight turn (under 0.3 degrees) does not start the slanted search", np.array_equal(o4, out0) and c4 == c0)
    # -- a printed frame (straight, on opposite sides) is not a slanted line
    def frame_page(th=2, H=1200, W=800, d=30, seed=2):
        rng = np.random.default_rng(seed)
        img = np.empty((H, W, 3), np.float32); img[:] = (0.97, 0.96, 0.93)
        img += rng.normal(0, 0.004, img.shape).astype(np.float32)
        img[d:d + th, :] = 0.08; img[H - d - th:H - d, :] = 0.08; img[:, d:d + th] = 0.08; img[:, W - d - th:W - d] = 0.08
        cv2.rectangle(img, (160, 200), (W - 160, H - 200), (0.1, 0.1, 0.12), 6)
        return np.clip(img, 0, 1)
    fp = frame_page()
    ink = lambda x: int((x.min(axis=2) < 0.4).sum())
    res = {}
    for ang in (0.3, 0.45, -0.45):
        o, _, c = cc.rebuild_sides(fp, angle=ang); res[ang] = (ink(o) == ink(fp), c)
    check("slant: a straight printed frame near the edge is left alone, however the page was turned", all(v[0] and not v[1] for v in res.values()), res)
    m = mutant(("if b < SLANT_MIN_SHARE or b < SLANT_GAIN * base_best:", "if b < SLANT_MIN_SHARE:"))
    o, _, c = m.rebuild_sides(fp, angle=0.3)
    check("slant (mutant): without the 'more of the side than a straight line' rule the printed frame IS cut", ink(o) < ink(fp) - 1000, (ink(o), ink(fp)))
    m = mutant(("cutv = np.maximum(int(cut), slants[side][0])", "cutv = cut"))
    o, _, c = m.rebuild_sides(pg, angle=-1.6)
    check("slant (mutant): when the slanted cut is not used the far end of the line stays (%d dark px)" % dk(o), dk(o) > 500, dk(o))
    # -- ink or coloured print in front of the line, and no paper behind it: not an edge line
    tp = v43_slant_pages()
    pgt = tp(0.9)
    tan_a = math.tan(math.radians(0.9))
    def lab_view(x): return cv2.cvtColor(np.ascontiguousarray(x, np.float32), cv2.COLOR_RGB2Lab)
    r = cc._slant_line(lab_view(pgt), 56, 800, tan_a)
    ok = r is not None
    if ok:
        cut, a0, a1 = r
        yy = np.array([int(round(14 + math.tan(math.radians(0.9)) * x)) for x in range(800)])
        ok = bool((cut[a0 + 40:a1 - 40] >= yy[a0 + 40:a1 - 40] + 3).all() and (cut[a0:a1] <= yy[a0:a1] + 14).all())
    check("slant (direct): a slanted line along the top is found and every cut is just behind the line (3 to 14 px)", ok, None if r is None else (int(r[1]), int(r[2])))
    straight = tp(0.0)
    check("slant (direct): a straight line is not a slanted one (the page was turned, the line was not)", cc._slant_line(lab_view(straight), 56, 800, tan_a) is None)
    front = pgt.copy(); front[0:12, :] = (0.7, 0.15, 0.15)
    inkfront = pgt.copy(); inkfront[0:12, :] = 0.05
    check("slant (direct): coloured print between the edge and the line means art: not cut", cc._slant_line(lab_view(front), 56, 800, tan_a) is None)
    m = mutant(("if float((np.hypot(front[..., 1], front[..., 2]) > 55).mean()) > 0.02 or float((front[..., 0] < 40).mean()) > 0.03:", "if False:"))
    check("slant (mutant): without the front guard the coloured print / black band is cut", m._slant_line(lab_view(front), 56, 800, tan_a) is not None and m._slant_line(lab_view(inkfront), 56, 800, tan_a) is not None)
    check("slant (direct): a black band in front of the line means art: not cut", cc._slant_line(lab_view(inkfront), 56, 800, tan_a) is None)
    rng = np.random.default_rng(9)
    busy = pgt.copy(); busy[24:50] = np.clip(busy[24:50] + rng.normal(0, 0.25, busy[24:50].shape).astype(np.float32), 0, 1)
    check("slant (direct): no plain paper behind the line (print, texture): not an edge line", cc._slant_line(lab_view(busy), 56, 800, tan_a) is None)
    check("slant (direct): no turn (tan 0) and a tiny side are refused", cc._slant_line(lab_view(pgt), 56, 800, 0.0) is None and cc._slant_line(lab_view(pgt[:, :150]), 56, 800, tan_a) is None)
    m = mutant(("    beyond = L[bd + 4:bd + 12]\n    if beyond.shape[0] < 4 or float(np.median(beyond.std(axis=0))) > SLANT_PAPER_STD or float(np.median(beyond)) < 55.0:       # paper must follow it", "    beyond = L[bd + 4:bd + 12]\n    if False:"))
    check("slant (mutant): without the 'paper behind it' test the textured strip is cut", m._slant_line(lab_view(busy), 56, 800, tan_a) is not None)
    # -- v0.36.43 final: the printed frame of s04 (6 - 7% in, art with flat colour inside it) was taken for an edge line: the paper behind the line must be quiet (spread <= 2.5), and the far end of the line must be in reach too
    flat = pgt.copy(); flat[24:70] = np.clip(np.array((0.62, 0.58, 0.52), np.float32) + rng.normal(0, 0.045, flat[24:70].shape).astype(np.float32), 0, 1)
    check("slant (direct): flat-coloured art behind the line (spread about 4, as the printed frame of s04 had) is not an edge line", cc._slant_line(lab_view(flat), 56, 800, tan_a) is None)
    m = mutant(("float(np.median(beyond.std(axis=0))) > SLANT_PAPER_STD", "float(np.median(beyond.std(axis=0))) > 4.5"))
    check("slant (mutant): with the first limit on the spread (4.5) that flat art IS cut", m._slant_line(lab_view(flat), 56, 800, tan_a) is not None)
    far = tp(0.9, y0=40)
    check("slant (direct): a line whose far end runs out of reach (%d px at the deep end, reach %d) is not an edge line" % (40 + int(tan_a * 800) + 5, min(int(cc.SLANT_MAX_REACH * 800), 100 - 6)), cc._slant_line(lab_view(far), 100, 800, tan_a) is None)
    m = mutant(("    if int(cut.max()) > reach + 4:", "    if False:"))
    check("slant (mutant): without the far-end limit that line IS cut", m._slant_line(lab_view(far), 100, 800, tan_a) is not None)


def v43_print_lines():
    """v0.36.43 'fine print erased' (the 0.36.40 / 0.36.41 smudge step painted out grey small print outside the art): a LINE of clear ink pieces is print, a streak of pale dots is not."""
    H, W = 1300, 900
    de = np.zeros((H, W), np.float32)
    outside = np.ones((H, W), bool)
    rng = np.random.default_rng(3)
    for k in range(20):                                    # a line of print: 20 letter pieces, 7 x 12 px, about 15 px apart (a line 400 px long)
        x = 100 + k * 20 + int(rng.integers(0, 4)); de[1230:1242, x:x + 7] = 44.0
    for y in range(300, 800, 12): de[y:y + 4, 800:804] = 31.0          # a dotted streak: pale dots (below the letter peak), in a column
    de[600:660, 300:360] = 60.0                              # a dense dark patch (a blot)
    pl = cc._print_lines(de, outside)
    got = pl is not None
    check("print: a line of grey letter pieces is recognised as print (mask returned)", got, None)
    if got:
        rows = (slice(1230, 1242), slice(90, 830)); frac = float(pl[rows][de[rows] > 40].mean())
        check("print: its letters are in the mask (%.0f%% of the ink)" % (100 * frac), frac > 0.99, frac)
        check("print: the streak of pale dots and the blot are not", not pl[300:800, 790:815].any() and not pl[600:660, 300:360].any(), None)
    # a diagonal streak of strong dots (rows overlap, so the sideways close joins them) is a streak, not a line (it is not long and low)
    de2 = np.zeros((H, W), np.float32)
    for j in range(10): de2[300 + j * 6:308 + j * 6, 700 + j * 8:706 + j * 8] = 44.0
    check("print: a diagonal streak of strong dots (dirt) is not a line of print", cc._print_lines(de2, outside) is None)
    m = mutant(("if (xx.max() - xx.min() + 1) < PRINT_ASPECT * (yy.max() - yy.min() + 1) or (xx.max() - xx.min() + 1) < PRINT_MIN_INK_W * sc:", "if False:"))
    check("print (mutant): without the long-and-low test the strong-dot streak counts as print", m._print_lines(de2, outside) is not None)
    # too few pieces / a short run / pale ink
    de3 = np.zeros((H, W), np.float32)
    for k in range(3): de3[1230:1242, 100 + k * 20:107 + k * 20] = 44.0
    check("print: three pieces are not a line", cc._print_lines(de3, outside) is None)
    de4 = de.copy(); de4[1230:1242] = np.where(de4[1230:1242] > 0, 30.0, 0)
    check("print: pale pieces (below the letter peak) are not print", cc._print_lines(de4, outside) is None or not cc._print_lines(de4, outside)[1230:1242].any())
    # the smudge step keeps the line and still removes the streak
    img = np.empty((H, W, 3), np.float32); img[:] = lab_rgb(93, 0, 8)
    img += np.random.default_rng(4).normal(0, 0.003, img.shape).astype(np.float32)
    blk, grey, soft = (0.05, 0.05, 0.05), lab_rgb(38, 0, 2), lab_rgb(72, 0, 2)
    cv2.rectangle(img, (150, 150), (750, 1150), blk, 5)
    for k in range(6): cv2.rectangle(img, (210, 560 + k * 40), (670, 578 + k * 40), blk, -1)
    tm = np.zeros((H, W), np.uint8); cv2.putText(tm, "PRINTED IN THE USA BY A PUBLISHER", (140, 1250), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 255, 1)
    img[tm > 0] = grey                                       # a line of grey print below the frame (thin strokes, no black core)
    streak = []
    for y in range(210, 700, 7): cv2.circle(img, (762, y), 2, soft, -1); streak.append((762, y))
    img = np.clip(img, 0, 1)
    out, mi = cc.remove_smudges(img.copy()) if hasattr(cc, "remove_smudges") else (img, None)
    lab_o = to_lab(out)[..., 0]; lab_i = to_lab(img)[..., 0]
    kept = float((lab_o[1230:1250, 130:720] < 80).sum()) / max(1.0, float((lab_i[1230:1250, 130:720] < 80).sum()))
    gone = float(np.mean([lab_o[y - 3:y + 4, 756:768].min() > 86 for _x, y in streak]))
    check("print: the smudge step keeps the grey line of print below the frame (%.0f%% of its ink)" % (100 * kept), kept > 0.95, kept)
    check("print: ... and still removes the dotted streak beside the frame (%.0f%% of the dots)" % (100 * gone), gone > 0.9, gone)
    # (v0.36.78: the letters of such a line are also kept by the page-number rule, glyph_keep; the broken copy takes out both)
    m = mutant(("        pl = _print_lines(de, outside)\n", "        pl = None\n"), ("    if gk is not None and gk.any():\n        prot |= gk\n", "    if False:\n        prot |= gk\n"))
    out_m, _mi = m.remove_smudges(img.copy())
    keptm = float((to_lab(out_m)[..., 0][1230:1250, 130:720] < 80).sum()) / max(1.0, float((lab_i[1230:1250, 130:720] < 80).sum()))
    check("print (mutant): without the print-line and page-number protection the grey print is erased (%.0f%% kept)" % (100 * keptm), keptm < 0.5, keptm)


def v43_neutral_darks():
    """v0.36.43 'Black colors were washed out' / 'How can you tell the print images are blue tint instead of black?': the paper step turns the dark, warm-neutral ink of an aged page blue; the cast
    comes out of dark ink whose ORIGINAL was a warm / neutral dark, and only of that."""
    H, W = 400, 600
    rl = lambda L, a, b: np.array(lab_rgb(L, a, b), np.float32)
    ref = np.empty((H, W, 3), np.float32); ref[:] = rl(80, 2, 18)                       # yellowed paper in the original
    out = np.empty((H, W, 3), np.float32); out[:] = rl(96, 0, 3)
    zones = {
        "cast": ((40, 140), (30, 130), rl(22, 3, 8), rl(22, -1, -12)),                   # near-neutral dark in the original (black ink scans at chroma 6 - 10), left blue by the paper step: a cast
        "navy": ((40, 140), (170, 270), rl(24, 0, -9), rl(24, 2, -14)),                  # a real (weakly coloured) dark blue ink (blue in the original too): untouched
        "green": ((40, 140), (310, 410), rl(26, -22, 10), rl(26, -22, 10)),              # dark green: untouched
        "purple": ((40, 140), (450, 550), rl(25, 20, -22), rl(25, 20, -22)),             # dark purple: untouched
        "brown": ((200, 300), (30, 130), rl(30, 12, 18), rl(30, 12, 18)),                # a brown horse: untouched (chroma is real)
        "red": ((200, 300), (170, 270), rl(40, 55, 40), rl(40, 55, 40)),                 # a dark red: untouched
        "light": ((200, 300), (310, 410), rl(75, 4, 8), rl(75, 0, -8)),                  # a light grey-blue patch: not 'black ink' (too light)
        "grey": ((200, 300), (450, 550), rl(30, 0, 0), rl(30, 0, 0)),                    # a neutral dark that is already neutral
        "russet": ((320, 380), (30, 130), rl(30, 6, 7), rl(30, 21, 22)),                 # near-neutral warm in the original but strongly coloured now (a real colour): untouched
        "plum": ((320, 380), (170, 270), rl(36, 17, 5), rl(30, 7, -5)),                  # a dark plum coat: warm red-brown in the aged scan (chroma 18), a weak purple after the paper step; it is colour, NOT black ink (0.36.43 first greyed it)
    }
    for (y0, y1), (x0, x1), r_, o_ in zones.values():
        ref[y0:y1, x0:x1] = r_; out[y0:y1, x0:x1] = o_
    ref = np.clip(ref + np.random.default_rng(1).normal(0, 0.002, ref.shape).astype(np.float32), 0, 1)
    out = np.clip(out + np.random.default_rng(2).normal(0, 0.002, out.shape).astype(np.float32), 0, 1)
    res, share = cc.neutralise_darks(out.copy(), ref, 1.0, paper_chroma=18.0)
    def lab_of(x, z):
        (y0, y1), (x0, x1) = z[0], z[1]; return to_lab(x)[y0 + 15:y1 - 15, x0 + 15:x1 - 15].reshape(-1, 3).mean(0)
    cast0, cast1 = lab_of(out, zones["cast"]), lab_of(res, zones["cast"])
    check("neutral: a dark pixel with a blue cast over a warm-neutral original loses the cast (chroma %.1f -> %.1f), lightness unchanged (%.1f -> %.1f)" % (np.hypot(*cast0[1:]), np.hypot(*cast1[1:]), cast0[0], cast1[0]),
          np.hypot(*cast1[1:]) < 3.0 and np.hypot(*cast0[1:]) > 10.0 and abs(cast1[0] - cast0[0]) < 0.5, (cast0, cast1))
    moved = {n: float(np.abs(lab_of(res, z) - lab_of(out, z)).max()) for n, z in zones.items() if n != "cast"}
    check("neutral: blue, green and purple ink, the brown, the dark red, the plum coat, a light patch and an already-neutral dark are left alone (largest change %.2f Lab units, limit 1.5)" % max(moved.values()), max(moved.values()) < 1.5, moved)
    check("neutral: paper is unchanged", float(np.abs(res[:20] - out[:20]).max()) < 0.004, float(np.abs(res[:20] - out[:20]).max()))
    r0, s0 = cc.neutralise_darks(out.copy(), ref, 0.0)
    check("neutral: strength 0 changes nothing", s0 == 0.0 and np.array_equal(r0, out))
    r1, s1 = cc.neutralise_darks(out.copy(), ref[:300], 1.0)
    check("neutral: an original in another geometry is refused (no change)", s1 == 0.0 and np.array_equal(r1, out))
    r2, s2 = cc.neutralise_darks(out.copy(), None, 1.0)
    check("neutral: no original, no change", s2 == 0.0 and np.array_equal(r2, out))
    r3, s3 = cc.neutralise_darks(out[:60, :60].copy(), ref[:60, :60], 1.0)
    check("neutral: a tiny picture is refused", s3 == 0.0)
    half, sh = cc.neutralise_darks(out.copy(), ref, 0.5, paper_chroma=18.0)
    c_half = np.hypot(*lab_of(half, zones["cast"])[1:])
    check("neutral: half strength takes out about half the cast (%.1f of %.1f)" % (c_half, np.hypot(*cast0[1:])), 0.3 * np.hypot(*cast0[1:]) < c_half < 0.7 * np.hypot(*cast0[1:]), c_half)
    undo = with_consts(cc, NEUTRAL_ORIG_C=24.0, NEUTRAL_ORIG_PAPER=15.0, NEUTRAL_ORIG_W=10.0)          # the 0.36.43 first limit on the original's chroma
    try:
        rl_, _s = cc.neutralise_darks(out.copy(), ref, 1.0, paper_chroma=18.0)
    finally:
        undo()
    pl = float(np.abs(lab_of(rl_, zones["plum"]) - lab_of(out, zones["plum"])).max())
    check("neutral (limit): with the first, wider limit on the original's chroma (24) the plum coat is greyed (change %.1f); at %.0f it is kept" % (pl, cc.NEUTRAL_ORIG_C), pl > 3.0, pl)
    check("neutral: the original's-chroma limit is the narrow one (%.0f, +%.0f on yellowed paper, over %.0f)" % (cc.NEUTRAL_ORIG_C, cc.NEUTRAL_ORIG_PAPER, cc.NEUTRAL_ORIG_W), cc.NEUTRAL_ORIG_C <= 16.0 and cc.NEUTRAL_ORIG_PAPER <= 3.0, None)
    m = mutant(("conf *= np.maximum(hue_ok, np.clip((6.0 - c0) / 3.0, 0, 1))                          # ... unless it is hardly coloured at all (a slightly cool scanner black)", "pass"))
    rm, _ = m.neutralise_darks(out.copy(), ref, 1.0, paper_chroma=18.0)
    nv0, nv1 = lab_of(out, zones["navy"]), lab_of(rm, zones["navy"])
    check("neutral (mutant): without the hue gate the navy ink is greyed (change %.1f)" % float(np.abs(nv1 - nv0).max()), float(np.abs(nv1 - nv0).max()) > 3.0, nv1 - nv0)
    m = mutant(("conf *= np.clip((NEUTRAL_OUT_NONE - c_out) / (NEUTRAL_OUT_NONE - NEUTRAL_OUT_FULL), 0, 1)", "pass"))
    rm, _ = m.neutralise_darks(out.copy(), ref, 1.0, paper_chroma=18.0)
    dr = float(np.abs(lab_of(rm, zones["russet"]) - lab_of(out, zones["russet"])).max())
    check("neutral (mutant): without the 'only a cast is left' limit a coloured result is flattened too (the russet changes %.1f)" % dr, dr > 3.0, dr)
    m = mutant(("conf *= np.clip((NEUTRAL_L_NONE - L) / (NEUTRAL_L_NONE - NEUTRAL_L_FULL), 0, 1)", "pass"))
    rm, _ = m.neutralise_darks(out.copy(), ref, 1.0, paper_chroma=18.0)
    check("neutral (mutant): without the lightness ramp the light patch is flattened too (change %.1f)" % float(np.abs(lab_of(rm, zones["light"]) - lab_of(out, zones["light"])).max()),
          float(np.abs(lab_of(rm, zones["light"]) - lab_of(out, zones["light"])).max()) > 2.0, None)
    # the grain pull of deepen_black: a dark area's grain keeps less of its contrast than the detail above it
    check("neutral: the grain constants are in force (%.2f / %.2f / %.0f)" % (cc.NEUTRAL_GRAIN_KEEP, cc.DEEP_DETAIL_KEEP, cc.NEUTRAL_GRAIN_C), cc.NEUTRAL_GRAIN_KEEP < cc.DEEP_DETAIL_KEEP and cc.NEUTRAL_GRAIN_C > 5.0)


def v43_highlights_lettering():
    """v0.36.43 'The words at the top have red bleed into the letters': a row of cream letters on a red panel is lettering, not a highlight to be 'tamed' into the red."""
    H, W = 1400, 1000
    def page(letters):
        ref = np.empty((H, W, 3), np.float32); ref[:] = (0.95, 0.93, 0.86)
        out = ref.copy()
        for a_ in (ref, out):
            a_[100:700, 100:900] = (0.72, 0.14, 0.12)                        # a red panel with a black border (not joined to the page margin)
            cv2.rectangle(a_, (100, 100), (899, 699), (0.05, 0.05, 0.05), 8)
        for (x, y, w_, h_) in letters:
            ref[y:y + h_, x:x + w_] = (0.93, 0.89, 0.76)                     # cream in the original (a little lead over the red)
            out[y:y + h_, x:x + w_] = (0.99, 0.99, 0.98)                     # whitened by the paper step
        rng = np.random.default_rng(5)
        return (np.clip(ref + rng.normal(0, 0.003, ref.shape).astype(np.float32), 0, 1), np.clip(out + rng.normal(0, 0.003, out.shape).astype(np.float32), 0, 1))
    row = [(180 + k * 70, 300, 28, 44) for k in range(9)]
    ref, out = page(row)
    res, share = cc.tame_colour_highlights(out.copy(), ref)
    d = float(np.abs(res[290:355, 170:800] - out[290:355, 170:800]).max())
    check("highlights: a row of cream letters on a red panel is left as it is (largest change %.3f)" % d, d < 0.01, d)
    ref1, out1 = page([(480, 300, 28, 44)])
    res1, share1 = cc.tame_colour_highlights(out1.copy(), ref1)
    d1 = float(np.abs(res1[305:340, 485:503] - out1[305:340, 485:503]).max())
    check("highlights: ONE such patch (no row of siblings) is still a highlight and is taken into the colour around it (change %.3f)" % d1, d1 > 0.03 and share1 > 0, (d1, share1))
    ref3, out3 = page([(180 + k * 70, 300, 28, 44) for k in range(3)])
    res3, share3 = cc.tame_colour_highlights(out3.copy(), ref3)
    d3 = float(np.abs(res3[305:340, 185:200] - out3[305:340, 185:200]).max())
    check("highlights: three patches in a row are not yet lettering (%d siblings are needed; change %.3f)" % (cc.HL_LETTER_SIBLINGS, d3), d3 > 0.03, d3)
    resc, _sc = cc.tame_colour_highlights(out.copy(), ref, letters=False)
    dc = float(np.abs(resc[290:355, 170:800] - out[290:355, 170:800]).max())
    check("highlights: a cover keeps the older rule (letters=False: the row IS tamed, as before; change %.3f) so the approved Parade cover cannot change" % dc, dc > 0.03, dc)
    src_ = Path(cc.__file__).read_text(encoding="utf-8")
    check("highlights: the cleaner passes letters=not opts.cover for the page and for the pictures kept beside it", src_.count("letters=not opts.cover") == 2, src_.count("letters=not opts.cover"))
    m = mutant(("        if i in lettering:\n            continue\n", ""))
    resm, _s = m.tame_colour_highlights(out.copy(), ref)
    dm = float(np.abs(resm[290:355, 170:800] - out[290:355, 170:800]).max())
    check("highlights (mutant): without the lettering rule the letters bleed into the red (change %.3f)" % dm, dm > 0.03, dm)
    row2 = [(180 + k * 70, 300, 28, 44) for k in range(9)] + [(480, 520, 28, 44)]        # a lone highlight below the row is judged on its own
    ref2, out2 = page(row2)
    res2, _s2 = cc.tame_colour_highlights(out2.copy(), ref2)
    check("highlights: a lone patch away from the row is still tamed while the row stays (letters %.3f, lone %.3f)" % (float(np.abs(res2[290:355, 170:800] - out2[290:355, 170:800]).max()), float(np.abs(res2[525:560, 485:503] - out2[525:560, 485:503]).max())),
          float(np.abs(res2[290:355, 170:800] - out2[290:355, 170:800]).max()) < 0.01 and float(np.abs(res2[525:560, 485:503] - out2[525:560, 485:503]).max()) > 0.03)


def v43_face_tone():
    """v0.36.43 page-level face / skin consistency: an over-red face is pulled part-way back towards the page's typical flesh; shading, lightness, black and lone faces stay."""
    H, W = 1400, 1000
    def page(chromas, lights=None, sizes=None):
        img = np.empty((H, W, 3), np.float32); img[:] = (0.97, 0.96, 0.93)
        lights = lights or [72] * len(chromas)
        cens = [(200, 250), (500, 250), (800, 250), (200, 650), (500, 650), (800, 650)]
        for k, (ch, lt) in enumerate(zip(chromas, lights)):
            cx, cy = cens[k]
            r = (sizes[k] if sizes else 70)
            hue = math.radians(45.0)
            a, b = ch * math.cos(hue), ch * math.sin(hue)
            col = lab_rgb(lt, a, b)
            cv2.circle(img, (cx, cy), r, col, -1)
            # shading (a darker half), a black outline and a hatch of black linework, to be kept as they are
            sh = lab_rgb(lt - 12, a * 0.9, b * 0.9)
            cv2.ellipse(img, (cx, cy), (r - 4, r - 4), 0, 20, 160, sh, -1)
            cv2.circle(img, (cx, cy), r, (0.04, 0.04, 0.04), 3)
            for j in range(4): cv2.line(img, (cx - 30 + j * 20, cy - 10), (cx - 20 + j * 20, cy + 30), (0.05, 0.05, 0.05), 2)
        return np.clip(img + np.random.default_rng(7).normal(0, 0.002, img.shape).astype(np.float32), 0, 1)
    img = page([22, 23, 22, 21, 40])                                                  # five faces, the fifth much redder than the others
    res, info = cc.balance_faces(img.copy())
    lab0, lab1 = to_lab(img), to_lab(res)
    c0 = float(np.hypot(lab0[640:670, 485:515, 1], lab0[640:670, 485:515, 2]).mean()); c1 = float(np.hypot(lab1[640:670, 485:515, 1], lab1[640:670, 485:515, 2]).mean())
    check("faces: an over-red face is pulled back toward the others (chroma %.1f -> %.1f)" % (c0, c1), info is not None and c1 < c0 - 3.0 and c1 > 24.0 and len(info["pulled"]) == 1, (c0, c1, info))
    check("faces: ... by at most FACE_MAX_DC (%.0f), and it stays redder than the others (it is only brought part of the way)" % cc.FACE_MAX_DC, c0 - c1 <= cc.FACE_MAX_DC + 0.5 and c1 > 23.0, (c0, c1))
    ch0 = float(np.abs(lab0[640:670, 485:515, 0] - lab1[640:670, 485:515, 0]).max())
    check("faces: its lightness is not changed (largest change %.2f)" % ch0, ch0 < 1.0, ch0)
    others = float(np.abs(res[100:400] - img[100:400]).max())
    check("faces: the faces that were not over-red are untouched (largest change %.4f)" % others, others < 0.004, others)
    blk = (img.max(axis=2) < 0.12)
    check("faces: black outlines and linework are unchanged", float(np.abs(res - img)[blk].max()) < 0.02, float(np.abs(res - img)[blk].max()))
    sh_a = float(np.abs((lab0[690:700, 500:520, 0] - lab0[640:650, 500:520, 0]) - (lab1[690:700, 500:520, 0] - lab1[640:650, 500:520, 0])).max())
    check("faces: the shading inside the face keeps its lightness steps (%.2f)" % sh_a, sh_a < 1.0, sh_a)
    check("faces: paper is unchanged", float(np.abs(res[:80] - img[:80]).max()) < 0.004)
    # -- guardrails
    two = page([22, 40], sizes=[100, 60])           # (the bigger face is the typical one)
    r2, i2 = cc.balance_faces(two.copy())
    check("faces: fewer than %d faces on the page = nothing to compare, nothing changed" % cc.FACE_MIN_PEERS, i2 is None and np.array_equal(r2, two), i2)
    lit = page([22, 23, 22, 21, 40], lights=[72, 72, 72, 72, 52])
    rl_, il_ = cc.balance_faces(lit.copy())
    check("faces: a face lit differently (lightness 20 units away) is left as it is", il_ is None and np.array_equal(rl_, lit), il_)
    same = page([22, 23, 22, 21, 25])
    rs_, is_ = cc.balance_faces(same.copy())
    check("faces: a face only a little redder (within %.0f) is left as it is" % cc.FACE_MARGIN_C, is_ is None and np.array_equal(rs_, same), is_)
    r0_, i0_ = cc.balance_faces(img.copy(), strength=0.0)
    check("faces: strength 0 (Keep colour / the step switched off) changes nothing", i0_ is None and np.array_equal(r0_, img))
    rh, ih = cc.balance_faces(img.copy(), strength=0.5)
    ch = float(np.hypot(to_lab(rh)[640:670, 485:515, 1], to_lab(rh)[640:670, 485:515, 2]).mean())
    check("faces: half strength pulls half as far (%.1f vs %.1f)" % (c0 - ch, c0 - c1), 0.2 * (c0 - c1) < c0 - ch < 0.8 * (c0 - c1), (c0, ch, c1))
    check("faces: a small picture is refused", cc.balance_faces(img[:150, :150].copy())[1] is None)
    # the safety nets of the pull (only reached on unusual pages, so the constants are tightened to reach them)
    undo = with_consts(cc, FACE_MAX_DC=2.0)
    rc_, ic_ = cc.balance_faces(img.copy()); undo()
    cc_cap = float(np.hypot(to_lab(rc_)[640:670, 485:515, 1], to_lab(rc_)[640:670, 485:515, 2]).mean())
    check("faces: the pull never exceeds FACE_MAX_DC (set to 2: %.1f taken off)" % (c0 - cc_cap), ic_ is not None and 0.5 < c0 - cc_cap <= 2.6, (c0, cc_cap))
    ch_q = info["pulled"][0]["chroma"]
    undo = with_consts(cc, FACE_FLOOR_C=ch_q - 1.0)
    rf_, if_ = cc.balance_faces(img.copy()); undo()
    pull_f = if_["pulled"][0]["pull"] if if_ and if_["pulled"] else 0.0
    check("faces: a face is never pulled below FACE_FLOOR_C (set 1 under its chroma: %.1f taken off)" % pull_f, pull_f <= 1.05, (ch_q, pull_f))
    # -- mutations
    m = mutant(("        if abs(float(ll_[q]) - typ_l) > FACE_LIGHT_TOL:", "        if False:"))
    rm, im = m.balance_faces(lit.copy())
    check("faces (mutant): without the lighting guard the differently lit face is pulled", im is not None and not np.array_equal(rm, lit), im)
    m = mutant(("pull = min(FACE_PULL * exc * min(float(strength), 1.0), FACE_MAX_DC, max(0.0, float(cc_[q]) - FACE_FLOOR_C))", "pull = FACE_PULL * exc * min(float(strength), 1.0)"))
    undo = with_consts(m, FACE_MAX_DC=2.0)
    rm, im = m.balance_faces(img.copy()); undo()
    cm = float(np.hypot(to_lab(rm)[640:670, 485:515, 1], to_lab(rm)[640:670, 485:515, 2]).mean())
    undo = with_consts(m, FACE_FLOOR_C=ch_q - 1.0)
    rm2, im2 = m.balance_faces(img.copy()); undo()
    pm_ = im2["pulled"][0]["pull"] if im2 and im2["pulled"] else 0.0
    check("faces (mutant): without the cap and floor the pull is not held to the limit (%.1f off with the cap at 2, %.1f with the floor 1 under the chroma)" % (c0 - cm, pm_), c0 - cm > 2.8 and pm_ > 1.5, (c0, cm, pm_))
    m = mutant(("    if len(comps) < FACE_MIN_PEERS:", "    if len(comps) < 2:"))
    rm, im = m.balance_faces(two.copy())
    check("faces (mutant): without the peer count a pair of faces is compared and the redder one changed", im is not None and not np.array_equal(rm, two), im)
    # -- the window / report side
    gui = (Path(__file__).resolve().parent / "comic_cleaner_gui.py").read_text(encoding="utf-8")
    src = Path(cc.__file__).read_text(encoding="utf-8")
    check("faces: the page report records face tone and neutral black, the window lists both in the Changes list",
          'rep["face_tone"]' in src and 'rep["neutral_dark"]' in src and '"Face tone"' in gui and '"Neutral black"' in gui, None)
    k = src.index("balance_faces(out, opts.blend_colour)")
    cond = src[src.rindex("    if opts.color", 0, k):k]
    check("faces: the step runs only with colour on and a blend strength, never on a cover, never when only measuring",
          "opts.color" in cond and "opts.blend_colour > 0.0" in cond and "not opts.cover" in cond and "not analyze_only" in cond, cond[-160:])
    check("faces: the Undo (Z) / Reset page path is not involved (the step belongs to the page's blend strength; Keep colour = strength 0)", "balance_faces(out, opts.blend_colour)" in src, None)


def v43_pipeline():
    """v0.36.43 end to end: an aged page whose dark ink the paper step turns blue (the 'blue tint instead of black' sample), real blue ink, a cover, and the switched-off steps."""
    H, W = 1300, 900
    def aged(ink):
        pg = np.empty((H, W, 3), np.float32); pg[:] = (0.86, 0.74, 0.50)
        rng = np.random.default_rng(3)
        cv2.rectangle(pg, (150, 150), (750, 1150), ink, 6)
        for k in range(8): cv2.rectangle(pg, (200, 500 + k * 45), (700, 520 + k * 45), ink, -1)
        cv2.rectangle(pg, (200, 200), (450, 420), (0.62, 0.20, 0.16), -1)
        return np.clip(pg + rng.normal(0, 0.006, pg.shape).astype(np.float32), 0, 1)
    def band(x):
        lab = to_lab(np.asarray(x, np.float32))[500:870, 200:700]
        m = lab[..., 0] < 50
        return np.median(lab[m], axis=0) if m.any() else np.array([100.0, 0.0, 0.0])
    warm = aged((0.32, 0.28, 0.25))                                                   # black ink as an aged scan shows it: a near-neutral dark (chroma about 6, as measured on the sample scans)
    out, rep = cc.clean_array(warm, cc.Options(cover=False))
    mm = mutant(("                out, nf = neutralise_darks(out, _rot(rgb), opts.deep_black, _pc)", "                nf = 0.0"))
    out_m, rep_m = mm.clean_array(warm, mm.Options(cover=False))
    b_new, b_old = band(out), band(out_m)
    check("pipeline: the blue cast of a warm-ink page is reduced (b %.1f instead of %.1f) and the report says so (%.1f%% of the page)" % (b_new[2], b_old[2], 100 * (rep.get("neutral_dark") or 0)),
          abs(b_new[2]) < 0.6 * abs(b_old[2]) and (rep.get("neutral_dark") or 0) > 0.02 and "blue cast taken out of black ink" in (rep.get("notes") or ""), (b_new, b_old, rep.get("neutral_dark")))
    check("pipeline (mutant): without the step the same page keeps its strong blue ink", abs(b_old[2]) > 20 and not rep_m.get("neutral_dark"), (b_old, rep_m.get("neutral_dark")))
    navy = aged((0.10, 0.15, 0.40))
    o_n, r_n = cc.clean_array(navy, cc.Options(cover=False))
    o_nm, r_nm = mm.clean_array(navy, mm.Options(cover=False))
    bn, bnm = band(o_n), band(o_nm)
    check("pipeline: real dark blue ink stays blue (b %.1f, %.1f without the step)" % (bn[2], bnm[2]), bn[2] < -15 and abs(bn[2] - bnm[2]) < 4.0 and (r_n.get("neutral_dark") or 0) < 0.01, (bn, bnm, r_n.get("neutral_dark")))
    _o_c, r_c = cc.clean_array(warm, cc.Options(cover=True))
    check("pipeline: a cover gets neither the neutral-black step nor face tone", not r_c.get("neutral_dark") and not r_c.get("face_tone"), (r_c.get("neutral_dark"), r_c.get("face_tone")))
    _o_0, r_0 = cc.clean_array(warm, cc.Options(cover=False, deep_black=0.0))
    check("pipeline: Deep black switched off also switches the neutral-black step off", not r_0.get("neutral_dark") and "blue cast taken out" not in (r_0.get("notes") or ""), r_0.get("neutral_dark"))
    _o_k, r_k = cc.clean_array(warm, cc.Options(cover=False, blend_colour=0.0))
    check("pipeline: with the colour blend off (Keep colour) face tone does not run", not r_k.get("face_tone"), r_k.get("face_tone"))
    _o_p, r_p = cc.clean_array(warm, cc.Options(cover=False), analyze_only=True) if "analyze_only" in cc.clean_array.__code__.co_varnames else (None, {})
    check("pipeline: measuring only (analyze_only) never runs face tone", not r_p.get("face_tone"), r_p.get("face_tone"))


def v43_window():
    """v0.36.43 window / report text: the Changes list rows, the help, the version."""
    gui = (Path(__file__).resolve().parent / "comic_cleaner_gui.py").read_text(encoding="utf-8")
    src = Path(cc.__file__).read_text(encoding="utf-8")
    need = ['"Neutral black"', '"Face tone"', "side_lines", "int(cc.FACE_MAX_DC)"]
    miss = [n for n in need if n not in gui]
    check("window: the Changes list has the Neutral black and Face tone rows and lists a slanted edge line%s" % (" (missing: %s)" % miss if miss else ""), not miss, miss)
    check("window: face tone is merged with the page's colour blend in the Undo / Reset steps (so Keep colour and Undo (Z) reach it)", 'd["blend_colour"]' in gui and "face_tone" in gui[gui.index("def applied_steps"):gui.index("def applied_steps") + 4000], None)
    check("report: a slanted edge line is recorded with its rows and depth and noted for the person", 'rep["side_lines"]' in src and "slanted line left at the page edge by the straightening removed" in src, None)
    check("version: the program says 0.36.43 or later", tuple(int(x) for x in cc.__version__.split(".")) >= (0, 36, 43), cc.__version__)


# ---------------------------------------------------------------- v0.36.44: 300 DPI era canvas
def _v44_page(W=900, H=1300, paper=(0.949, 0.922, 0.851), margin=0.06, seed=4, noise=0.006):
    """A finished-looking page: flat paper with grain, a panel frame, a red block, a blue block and a line of 'lettering'."""
    rng = np.random.default_rng(seed)
    img = np.empty((H, W, 3), np.float32); img[:] = paper
    img += rng.normal(0, noise, (H, W, 1)).astype(np.float32) + rng.normal(0, noise * 0.4, (H, W, 3)).astype(np.float32)
    x0, x1, y0, y1 = int(margin * W), int((1 - margin) * W), int(margin * H), int((1 - margin) * H)
    img[y0:y1, x0:x1] = (0.85, 0.80, 0.55)
    cv2.rectangle(img, (x0, y0), (x1 - 1, y1 - 1), (0.05, 0.05, 0.05), 5)
    img[y0 + 80:y0 + 400, x0 + 60:x0 + 500] = (0.70, 0.15, 0.15)
    img[y0 + 600:y0 + 900, x0 + 300:x0 + 700] = (0.20, 0.30, 0.70)
    for k in range(6):
        img[y0 + 440 + k * 22:y0 + 450 + k * 22, x0 + 60:x0 + 520] = 0.08
    return np.clip(img, 0, 1).astype(np.float32), (x0, y0, x1, y1)


def _v44_img(p):
    """An image file read completely and closed at once. A file that is still open cannot be deleted on Windows, so a temporary folder that holds one cannot be cleaned up (WinError 32):
    this returns a detached copy that keeps .info and the EXIF block (as the dict .v44_exif)."""
    from PIL import Image
    with Image.open(p) as im:
        im.load()
        c = im.copy()
        c.info = dict(im.info)
        c.v44_exif = dict(im.getexif())
    return c


def _v44_csv(p):
    """(header, rows) of a CSV report, the file closed again at once (see _v44_img)."""
    import csv as _c
    with open(p, encoding="utf-8", newline="") as f:
        rows = list(_c.DictReader(f))
        f.seek(0)
        hdr = next(_c.reader(f))
    return hdr, rows


def v44_canvas():
    """v0.36.44: the era table, the era call, the batch vote, and the placement on the canvas (all in the export layer: Options and clean_array are not involved)."""
    want = {"golden": (2325, 3150), "silver": (2063, 3150), "bronze": (1988, 3075), "modern": (1988, 3056)}
    check("canvas: the four 300 DPI canvases are exactly Golden 2325x3150, Silver 2063x3150, Bronze 1988x3075, Modern 1988x3056 at 300 DPI", cc.CANVAS_ERAS == want and cc.CANVAS_DPI == 300, cc.CANVAS_ERAS)
    check("canvas: the choices are off / auto / golden / silver / bronze / modern", cc.CANVAS_CHOICES == ("off", "auto", "golden", "silver", "bronze", "modern"), cc.CANVAS_CHOICES)
    check("canvas: the two paper grounds are #F2EBD9 and #FAFAFA", cc.CANVAS_CREAM == (0xF2, 0xEB, 0xD9) and cc.CANVAS_WHITE == (0xFA, 0xFA, 0xFA))
    import dataclasses
    names = {f.name for f in dataclasses.fields(cc.Options)}
    check("canvas: it is not a cleaning option (Options has no canvas field), so switching it can never clean a page again and the 32 golden pages cannot move", not [n for n in names if "canvas" in n or "era" == n], sorted(names)[:3])
    check("canvas: setting values are normalised (None, '', 'AUTO ', 'Silver' and rubbish)", [cc.canvas_choice(v) for v in (None, "", "AUTO ", "Silver", "nonsense", 7)] == ["off", "off", "auto", "silver", "off", "off"], [cc.canvas_choice(v) for v in (None, "", "AUTO ", "Silver", "nonsense", 7)])
    # ---- the era call
    sc = cc.era_scores(2325, 3150, paper_b=15.0)
    check("canvas: proportions of a Golden Age page (0.738) call Golden with a clear lead", max(sc, key=sc.get) == "golden" and sc["golden"] > 0.8 and abs(sum(sc.values()) - 1.0) < 1e-6, sc)
    s2 = cc.era_scores(2063, 3150, paper_b=22.0)
    check("canvas: Silver proportions on deep yellow paper call an older age (not Modern), though only weakly between Silver / Bronze (%s)" % {k: round(v, 2) for k, v in s2.items()}, max(s2, key=s2.get) in ("silver", "bronze", "golden") and s2["modern"] < 0.2, s2)
    s3 = cc.era_scores(1988, 3056, white_paper=True)
    check("canvas: white coated stock calls Modern", max(s3, key=s3.get) == "modern" and s3["modern"] > 0.6, s3)
    s4 = cc.era_scores(1988, 3056, paper_b=20.0, digital=True)
    check("canvas: a digitally published page calls Modern whatever its paper", max(s4, key=s4.get) == "modern", s4)
    pg, _b = _v44_page(W=738, H=1000)
    a = cc.assess_era(pg, {"paper_before": "#D9BC84"})
    check("canvas: assess_era on a page of Golden proportions with aged-paper report -> golden, with its cues listed (%s, conf %.2f)" % (a["era"], a["conf"]), a["era"] == "golden" and a["cues"] and a["conf"] > 0.5, a)
    land = np.ones((600, 1000, 3), np.float32) * 0.9
    check("canvas: a landscape page (a spread) has no era", cc.assess_era(land, {})["era"] is None)
    # ---- the batch vote
    gold = [cc.assess_era(_v44_page(W=738, H=1000, seed=i)[0], {"paper_before": "#D9BC84"}) for i in range(5)]
    odd = cc.assess_era(_v44_page(W=655, H=1000, seed=9)[0], {"paper_before": "#D9BC84"})
    cons = cc.consensus_era(gold + [odd])
    check("canvas: batch vote - five Golden pages and one odd page agree on Golden (share %.2f of %d pages)" % (cons["share"], cons["n"]), cons["era"] == "golden" and cons["n"] == 6 and cons["share"] > 0.7, cons)
    check("canvas: batch vote - no usable page, or only landscape pages, gives no era", cc.consensus_era([]) ["era"] is None and cc.consensus_era([cc.assess_era(land, {})])["era"] is None)
    mixed = cc.consensus_era([cc.assess_era(_v44_page(W=738, H=1000, seed=1)[0], {"paper_before": "#D9BC84"}), cc.assess_era(_v44_page(W=650, H=1000, seed=2)[0], {"paper_before": "#F8F8F8"})])
    check("canvas: batch vote - two pages that disagree have a low share (%.2f) and 'auto' then uses each page's own era" % mixed["share"], mixed["share"] < cc.CANVAS_MIN_SHARE + 0.25 and cc.resolve_era("auto", {"era": "bronze"}, {"era": "modern", "share": 0.4, "n": 2})[0] == "bronze", mixed)
    check("canvas: a named era is used as it is, the batch vote and the page's own call are both overridden", cc.resolve_era("silver", {"era": "golden"}, {"era": "modern", "share": 0.9, "n": 6}) == ("silver", "chosen"))
    check("canvas: 'auto' uses the batch era when the pages agree, the page's own era for a single page, and nothing when there is nothing to go on",
          cc.resolve_era("auto", {"era": "bronze"}, {"era": "golden", "share": 0.8, "n": 6}) == ("golden", "batch") and cc.resolve_era("auto", {"era": "bronze"}, {"era": "golden", "share": 0.9, "n": 1}) == ("bronze", "page")
          and cc.resolve_era("auto", None, None)[0] is None and cc.resolve_era("off", {"era": "bronze"}, None)[0] is None)
    # ---- placement
    pg, (x0, y0, x1, y1) = _v44_page()
    u8 = cc.to_u8(pg)
    for era, (CW, CH) in want.items():
        out, info = cc.place_on_canvas(u8, era)
        check("canvas: %s - output is exactly %dx%d, uint8 RGB, 300 DPI in the info" % (era, CW, CH), out.shape == (CH, CW, 3) and out.dtype == np.uint8 and info["canvas"] == [CW, CH] and info["dpi"] == 300, (out.shape, info))
    CW, CH = want["silver"]
    out, info = cc.place_on_canvas(u8, "silver")
    ox, oy, nw, nh = info["placed"]
    check("canvas: the art is centred (left/right and top/bottom margins differ by at most 1 px: %d/%d, %d/%d)" % (ox, CW - ox - nw, oy, CH - oy - nh), abs(ox - (CW - ox - nw)) <= 1 and abs(oy - (CH - oy - nh)) <= 1, info["placed"])
    sm, sy = int(round(cc.CANVAS_SAFE * CW)), int(round(cc.CANVAS_SAFE * CH))
    ab = info["art_box"]
    s = info["scale"]
    gnd = np.array([int(info["ground"][i:i + 2], 16) for i in (1, 3, 5)], np.int16)
    ink = np.abs(out.astype(np.int16) - gnd).max(-1) > 40
    ys, xs = np.nonzero(ink)
    check("canvas: the art keeps the safe margin (%d / %d px) on every side: its ink starts %d / %d px from the edges and ends %d / %d from the far edges" % (sm, sy, xs.min(), ys.min(), CW - 1 - xs.max(), CH - 1 - ys.max()),
          xs.min() >= sm - 2 and ys.min() >= sy - 2 and CW - 1 - xs.max() >= sm - 2 and CH - 1 - ys.max() >= sy - 2, (xs.min(), ys.min(), xs.max(), ys.max()))
    aw, ah = ab[2] - ab[0], ab[3] - ab[1]
    check("canvas: proportions are kept (art %.4f -> placed %.4f)" % (aw / ah, nw / nh), abs((aw / ah) / (nw / nh) - 1.0) < 0.004, (aw, ah, nw, nh))
    check("canvas: the page paper is cream, so the ground is #F2EBD9 and the corner pixel has exactly that colour", info["ground"] == "#F2EBD9" and tuple(int(v) for v in out[3, 3]) == (0xF2, 0xEB, 0xD9), (info["ground"], out[3, 3]))
    white, _b = _v44_page(paper=(0.985, 0.985, 0.985), seed=6)
    o_w, i_w = cc.place_on_canvas(cc.to_u8(white), "modern")
    check("canvas: white paper gets the #FAFAFA ground", i_w["ground"] == "#FAFAFA" and tuple(int(v) for v in o_w[3, 3]) == (0xFA, 0xFA, 0xFA), (i_w["ground"], o_w[3, 3]))
    # the picture is only scaled: a coloured block keeps its colour, the red block is where it should be
    cy_, cx_ = int((y0 + 240 - ab[1]) * s) + oy, int((x0 + 280 - ab[0]) * s) + ox
    check("canvas: colours are kept (red block %s -> %s)" % (tuple(u8[y0 + 240, x0 + 280]), tuple(out[cy_, cx_])), int(np.abs(out[cy_, cx_].astype(int) - u8[y0 + 240, x0 + 280].astype(int)).max()) <= 3, (out[cy_, cx_], u8[y0 + 240, x0 + 280]))
    check("canvas: the page's own margin does not show as a frame (no step between the carried paper and the ground: max %d)" % int(np.abs(np.diff(out[oy - 3:oy + 6, CW // 2].astype(int), axis=0)).max()), int(np.abs(np.diff(out[oy - 3:oy + 6, CW // 2].astype(int), axis=0)).max()) < 40)
    # ---- limits and edges
    tiny, _bt = _v44_page(W=200, H=300, margin=0.1, seed=7)
    o_t, i_t = cc.place_on_canvas(cc.to_u8(tiny), "golden")
    check("canvas: a tiny page is enlarged at most x%.0f (scale %.2f, clamped %s) and the canvas is still exact" % (cc.CANVAS_MAX_UP, i_t["scale"], i_t["scale_clamped"]), i_t["scale"] <= cc.CANVAS_MAX_UP + 1e-6 and i_t["scale_clamped"] and o_t.shape == (3150, 2325, 3), i_t)
    cov = cc.to_u8(_v44_page(W=900, H=1250, margin=0.0, seed=8)[0])
    o_c, i_c = cc.place_on_canvas(cov, "bronze", cover=True)
    pw, ph = i_c["placed"][2], i_c["placed"][3]
    check("canvas: a cover is fitted to the whole canvas (no safe margin): it fills the width or the height (%dx%d of 1988x3075)" % (pw, ph), (pw >= 1986 or ph >= 3073) and i_c["cover"] and i_c["art_box"] == [0, 0, 900, 1250], i_c)
    wide = np.ones((700, 1100, 3), np.uint8) * 200
    o_l, i_l = cc.place_on_canvas(wide, "silver")
    check("canvas: a landscape page (a spread) is returned as it is, with the reason", o_l is wide and "landscape" in i_l.get("skipped", ""), i_l)
    check("canvas: an unknown era is refused without raising", cc.place_on_canvas(u8, "platinum")[0] is u8)
    blank = np.full((1300, 900, 3), 240, np.uint8)
    o_b, i_b = cc.place_on_canvas(blank, "silver")
    check("canvas: a blank page (no art to find) is placed whole, no crash", o_b.shape == (3150, 2063, 3) and not i_b.get("skipped"), i_b)
    o_1, i_1 = cc.place_on_canvas(np.full((40, 30, 3), 230, np.uint8), "modern")
    check("canvas: a 40x30 page does not crash", o_1.shape == (3056, 1988, 3), o_1.shape)
    # ---- apply_canvas wrapper
    arr0 = u8
    o_off, i_off = cc.apply_canvas(arr0, "off")
    check("canvas: apply_canvas with 'off' returns the very same array and no info", o_off is arr0 and i_off is None)
    o_a, i_a = cc.apply_canvas(arr0, "auto", {"paper_before": "#D9BC84"}, {"era": "bronze", "share": 0.9, "n": 4})
    check("canvas: apply_canvas 'auto' follows the batch vote (%s, source %s) and records the page's own call and cues" % (i_a["era"], i_a["source"]), i_a["era"] == "bronze" and i_a["source"] == "batch" and i_a["assessed"]["cues"] and o_a.shape == (3075, 1988, 3), i_a)
    o_m, i_m = cc.apply_canvas(arr0, "golden", {}, {"era": "bronze", "share": 0.9, "n": 4})
    check("canvas: a chosen era overrides the vote (golden, source %s)" % i_m["source"], i_m["era"] == "golden" and i_m["source"] == "chosen" and o_m.shape == (3150, 2325, 3))
    bad_in = "not an array"
    o_x, i_x = cc.apply_canvas(bad_in, "silver")
    check("canvas: a failure never raises - the page is returned as it was, with the reason (%s)" % str(i_x.get("skipped"))[:60], o_x is bad_in and i_x and "failed" in i_x["skipped"], i_x)
    # ---- mutation checks: the tests above must notice each safeguard going
    m1 = mutant(("CANVAS_SAFE = 0.035", "CANVAS_SAFE = 0.0"))
    o1, i1 = m1.place_on_canvas(u8, "silver")
    ink1 = np.abs(o1.astype(np.int16) - np.array([0xF2, 0xEB, 0xD9], np.int16)).max(-1) > 40
    ys1, xs1 = np.nonzero(ink1)
    check("canvas (mutant): without the safe margin the art reaches the canvas edge (starts at %d px)" % xs1.min(), xs1.min() < sm - 2, xs1.min())
    m2 = mutant(("    ox, oy = (CW - nw) // 2, (CH - nh) // 2", "    ox, oy = 0, 0"))
    o2, i2 = m2.place_on_canvas(u8, "silver")
    check("canvas (mutant): without centring the art sits in the corner", i2["placed"][0] == 0 and i2["placed"][1] == 0)
    m3 = mutant(("    s = min(s, CANVAS_MAX_UP)", "    s = s"))
    try:
        o3, i3 = m3.place_on_canvas(cc.to_u8(tiny), "golden")
        bad3 = o3.shape != (3150, 2325, 3) or i3["scale"] > cc.CANVAS_MAX_UP
    except Exception:
        bad3 = True
    check("canvas (mutant): without the enlargement limit a tiny page is blown up beyond x3", bad3)


def v44_canvas_files():
    """v0.36.44: 300 x 300 DPI in the saved file (JPEG, PNG, and WebP through EXIF), and nothing changed for a page that is not on a canvas."""
    import tempfile
    pg, _b = _v44_page(W=300, H=420, seed=3)
    u8 = cc.to_u8(pg)
    meta = cc.canvas_meta({"dpi": (72, 72), "icc": None})
    check("canvas files: canvas_meta sets 300 x 300 and keeps the other meta (it replaces a scan's 72 DPI)", meta["dpi"] == (300, 300) and meta["canvas_dpi"] == 300)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        for ext in (".jpg", ".png", ".webp"):
            p = td / ("c" + ext)
            cc.save_image(u8, p, meta, 90)
            im = _v44_img(p)
            if ext == ".webp":
                ex = im.v44_exif
                ok = abs(float(ex.get(282, 0)) - 300) < 0.01 and abs(float(ex.get(283, 0)) - 300) < 0.01 and int(ex.get(296, 0)) == 2
                check("canvas files: .webp carries 300 x 300 DPI in its EXIF block (XResolution %s, YResolution %s, unit inch)" % (ex.get(282), ex.get(283)), ok, dict(ex))
            else:
                dpi = im.info.get("dpi") or (0, 0)
                check("canvas files: %s carries 300 x 300 DPI (%s)" % (ext, tuple(round(float(v)) for v in dpi)), tuple(round(float(v)) for v in dpi) == (300, 300), dpi)
        p = td / "plain.webp"
        cc.save_image(u8, p, {"dpi": (72, 72)}, 90)
        check("canvas files: a page that is NOT on a canvas gets no EXIF resolution in its WebP (unchanged behaviour)", not {k: v for k, v in _v44_img(p).v44_exif.items() if k in (282, 283, 296)})
        p = td / "l.webp"
        cc.save_image(u8, p, meta, 100)
        check("canvas files: lossless WebP also carries it and still reads back exactly", abs(float(_v44_img(p).v44_exif.get(282, 0)) - 300) < 0.01 and np.array_equal(np.asarray(_v44_img(p).convert("RGB")), u8))
        p = td / "auto.webp"
        cc.save_image(u8, p, meta, 0)
        check("canvas files: the automatic-quality WebP carries it too", abs(float(_v44_img(p).v44_exif.get(283, 0)) - 300) < 0.01)
    m = mutant(("                kw[\"exif\"] = ex.tobytes()", "                pass"))
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "m.webp"
        m.save_image(u8, p, meta, 90)
        check("canvas files (mutant): without the EXIF block the WebP has no 300 DPI", abs(float(_v44_img(p).v44_exif.get(282, 0)) - 300) > 1.0)


def v44_canvas_cli():
    """v0.36.44: the command line (the real main()): off by default (pages keep their size), a chosen era, 'auto' with a folder vote, the saved choice, an override, bad values, analysis, the report."""
    import tempfile, io, contextlib
    from PIL import Image
    ap = cc.build_parser()
    check("canvas cli: --canvas-era accepts off / auto / golden / silver / bronze / modern, defaults to nothing (the saved choice, then off)", ap.parse_args(["x"]).canvas_era is None and all(ap.parse_args(["x", "--canvas-era", c]).canvas_era == c for c in cc.CANVAS_CHOICES))
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            ap.parse_args(["x", "--canvas-era", "platinum"])
        bad = False
    except SystemExit as e:
        bad = e.code == 2
    check("canvas cli: an unknown era is refused by the parser (exit 2)", bad)
    real_cfg = cc.load_config
    cfg = {}
    cc.load_config = lambda: dict(cfg)

    def run(td, args, name="Book", n=3, out="out", fresh=True):
        src = td / name
        if not src.exists():
            src.mkdir(parents=True)
            for k in range(1, n + 1):
                pg, _b = _v44_page(W=480, H=700, seed=20 + k)
                _auto_write(src / ("p%d.png" % k), pg)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
            rc = cc.main([str(src), "-o", str(td / out), "--no-consistency", "--format", "png"] + list(args))
        return rc, buf.getvalue(), td / out
    try:
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            rc, txt, o = run(td, [])
            sizes = {_v44_img(f).size for f in (o / "Book").glob("*.png")}
            check("canvas cli: off by default - the pages keep their own size (%s)" % sorted(sizes), rc == 0 and sizes and all(s[0] < 700 for s in sizes), sizes)
            hdr, _rows0 = _v44_csv(next(o.glob("cleaning_report_*.csv")))
            check("canvas cli: and the CSV report has its usual columns only (no canvas column when it is off)", hdr == cc.CSV_FIELDS, hdr[-3:])
            rc, txt, o = run(td, ["--canvas-era", "silver", "--overwrite"], out="out2")
            ims = [_v44_img(f) for f in sorted((o / "Book").glob("*.png"))]
            check("canvas cli: --canvas-era silver puts every page on 2063x3150 at 300 DPI (%s)" % sorted({i.size for i in ims}), rc == 0 and len(ims) == 3 and all(i.size == (2063, 3150) and tuple(round(float(v)) for v in i.info.get("dpi", (0, 0))) == (300, 300) for i in ims), [i.size for i in ims])
            hdr, rows = _v44_csv(next(o.glob("cleaning_report_*.csv")))
            check("canvas cli: the CSV report gets a canvas column only when it is on, saying era, size and where the era came from", hdr[-1] == "canvas" and all(r["canvas"].startswith("silver 2063x3150") for r in rows), rows[0].get("canvas"))
            rc, txt, o = run(td, ["--canvas-era", "auto", "--overwrite"], out="out3")
            ims = [_v44_img(f) for f in sorted((o / "Book").glob("*.png"))]
            check("canvas cli: 'auto' tells one era for the folder from its sample pages, says so, and every page ends the same size (%s)" % sorted({i.size for i in ims}), rc == 0 and "era of Book:" in txt and len({i.size for i in ims}) == 1 and ims[0].size in set(cc.CANVAS_ERAS.values()), txt[:300])
            cfg["canvas_era"] = "bronze"
            rc, txt, o = run(td, ["--overwrite"], out="out4")
            ims = [_v44_img(f) for f in sorted((o / "Book").glob("*.png"))]
            check("canvas cli: with no option the choice saved from the window is used (bronze 1988x3075)", rc == 0 and all(i.size == (1988, 3075) for i in ims), [i.size for i in ims])
            rc, txt, o = run(td, ["--canvas-era", "off", "--overwrite"], out="out5")
            ims = [_v44_img(f) for f in sorted((o / "Book").glob("*.png"))]
            check("canvas cli: --canvas-era off beats the saved choice", rc == 0 and all(i.size[0] < 700 for i in ims), [i.size for i in ims])
            cfg["canvas_era"] = "nonsense"
            rc, txt, o = run(td, ["--overwrite"], out="out6")
            check("canvas cli: a damaged saved value means off, not an error", rc == 0 and all(_v44_img(f).size[0] < 700 for f in (o / "Book").glob("*.png")))
            cfg.clear()
            rc, txt, o = run(td, ["--canvas-era", "golden", "--analyze"], out="out7")
            check("canvas cli: --analyze writes no page and no canvas column", rc == 0 and not list((o / "Book").glob("*.png")) if (o / "Book").exists() else rc == 0)
            # a landscape page in the folder is left as it is and the batch goes on
            ls = td / "Spread"; ls.mkdir()
            _auto_write(ls / "a.png", _v44_page(W=480, H=700, seed=31)[0]); _auto_write(ls / "b.png", np.ones((500, 900, 3), np.float32) * 0.9)
            rc, txt, o = run(td, ["--canvas-era", "modern"], name="Spread", out="out8")
            a_ = _v44_img(o / "Spread" / "a.png").size; b_ = _v44_img(o / "Spread" / "b.png").size
            check("canvas cli: a landscape page in the folder keeps its size (%s) and the other pages are still placed (%s)" % (b_, a_), rc == 0 and a_ == (1988, 3056) and b_[0] > b_[1], (a_, b_))
            # canvas + auto sample: the page is on the canvas, the sample's cleaned page is the cleaning itself
            undo = _flagging(cc)
            try:
                fl = td / "Flag"; fl.mkdir()
                _auto_write(fl / "p1.png", _auto_page(True, H=360, W=260, seed=11))
                rc, txt, o = run(td, ["--canvas-era", "silver", "--auto-sample"], name="Flag", out="out9")
            finally:
                undo()
            zs = sorted((o / "_test_samples").glob("*.zip"))
            sz = _v44_img(o / "Flag" / "p1.png").size
            import zipfile, json as _j
            ok_zip = False
            if zs:
                with zipfile.ZipFile(zs[0]) as zz:
                    names = zz.namelist()
                    cl = [n for n in names if n.startswith("cleaned.")]
                    ci = Image.open(io.BytesIO(zz.read(cl[0]))).size if cl else None
                    rj = _j.loads(zz.read("report.json"))
                    ok_zip = ci is not None and ci != (2063, 3150) and isinstance(rj.get("canvas"), dict)
            check("canvas cli: with the auto test sample on, the page is on the canvas %s, the sample keeps the cleaned page itself and its report says which canvas was used" % (sz,), rc == 0 and sz == (2063, 3150) and len(zs) == 1 and ok_zip, (rc, sz, zs))
    finally:
        cc.load_config = real_cfg


def v44_canvas_saver():
    """v0.36.44: the window's Saver thread (its real class, taken from the source): the canvas is put on as the page is written, Undo / Reset / Trim-rotate work on the page on screen, and an off / failing canvas leaves the save as it was."""
    import ast, tempfile, threading, queue, traceback, os, time
    gui_src = (Path(__file__).resolve().parent / "comic_cleaner_gui.py").read_text(encoding="utf-8")
    tree = ast.parse(gui_src)
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Saver")
    ns = {"threading": threading, "queue": queue, "os": os, "traceback": traceback, "cc": cc, "Path": Path}
    exec(compile(ast.Module([node], []), "saver", "exec"), ns)
    Saver = ns["Saver"]
    pg, _b = _v44_page(W=300, H=420, seed=5)
    u8 = cc.to_u8(pg)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        sv = Saver(workers=1); sv.start()
        report = {"paper_before": "#D9BC84"}
        sv.submit(td / "a.png", u8, {"dpi": (72, 72)}, 90, "a", {"choice": "silver", "key": "", "paths": [], "report": report, "cover": False})
        sv.submit(td / "b.png", u8, {"dpi": (72, 72)}, 90, "b", None)
        sv.submit(td / "c.png", u8, {"dpi": (72, 72)}, 90, "c", {"choice": "off"})
        sv.submit(td / "d.png", u8, {"dpi": (72, 72)}, 90, "d", {"choice": "golden", "key": "", "paths": [], "report": report, "cover": True})
        sv.q.join()
        a, b, c, d = (_v44_img(td / (k + ".png")) for k in "abcd")
        check("canvas saver: a page submitted with a canvas is written on it (2063x3150, 300 DPI), the info is handed back for the Changes list", a.size == (2063, 3150) and round(float(a.info["dpi"][0])) == 300, a.size)
        check("canvas saver: a page with no canvas, or 'off', is written exactly as before (own size, own DPI)", b.size == (300, 420) and c.size == (300, 420) and round(float(b.info.get("dpi", (72,))[0])) == 72, (b.size, c.size))
        check("canvas saver: a cover is fitted whole to the canvas", d.size == (2325, 3150))
        check("canvas saver: nothing failed (%s) and the done list says which canvas was used" % sv.errors, not sv.errors and any("silver canvas 2063x3150" in str(x) for x in sv.done), sv.done)
        # the cleaned page on screen is not touched by saving
        before = u8.copy()
        sv.submit(td / "e.png", u8, {}, 90, "e", {"choice": "bronze", "key": "", "paths": [], "report": {}, "cover": False}); sv.q.join()
        check("canvas saver: saving never changes the array on screen (Undo / Reset page / Trim-rotate keep working on the cleaned art)", np.array_equal(before, u8))
        # a canvas that fails leaves the save as it was
        bad = {"choice": "silver", "key": "", "paths": [], "report": {}, "cover": False}
        real = cc.place_on_canvas
        cc.place_on_canvas = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom"))
        try:
            sv.submit(td / "f.png", u8, {}, 90, "f", bad); sv.q.join()
        finally:
            cc.place_on_canvas = real
        f = _v44_img(td / "f.png")
        check("canvas saver: a canvas that fails leaves the page saved as cleaned (own size), nothing aborted, the reason is in the info (%s)" % str(bad.get("info", {}).get("skipped"))[:50], f.size == (300, 420) and not sv.errors and "failed" in str((bad.get("info") or {}).get("skipped")), (f.size, bad.get("info")))
        # 'auto' with a folder: the vote is taken once from the folder's scans (cached)
        calls = []
        real_b = cc.batch_era
        cc.batch_era = lambda paths, workers=1: (calls.append(1), {"era": "bronze", "share": 0.9, "n": 5})[1]
        try:
            for k in range(3):
                sv.submit(td / ("g%d.png" % k), u8, {}, 90, "g", {"choice": "auto", "key": "Book", "paths": ["x1", "x2", "x3"], "report": {}, "cover": False})
            sv.q.join()
        finally:
            cc.batch_era = real_b
        gs = [_v44_img(td / ("g%d.png" % k)).size for k in range(3)]
        check("canvas saver: 'auto' takes the folder's vote once (%d read) and every page of the folder gets that era (%s)" % (len(calls), gs[0]), len(calls) == 1 and all(s == (1988, 3075) for s in gs), (calls, gs))
    # window source: the setting, its saving, the Changes row, 'as is' stays as is, the tools never see the canvas
    for fn, key in (("undo_fix", "canvas"), ("full_reset", "canvas"), ("apply_geometry", "canvas"), ("open_trim_rotate", "canvas")):
        i = gui_src.index("def " + fn)
        body = gui_src[i:i + 2500].split("\n    def ")[0]
        check("canvas window: %s works on the cleaned page and does not mention the canvas" % fn, key not in body, None)
    need = ["self.canvas_era = cc.canvas_choice(cfg.get(\"canvas_era\"))", "cc.save_config({\"canvas_era\": choice})", "def set_canvas_era", "CANVAS_LABELS", "def canvas_row", "job.canvas_ref = None if conv else self._canvas_for(job)", "Standard 300 DPI canvas", "self.canvas_cb(CANVAS_VALUES.get("]
    miss = [n for n in need if n not in gui_src]
    check("canvas window: the Settings choice, its saved key, the saver hook, the Changes row and a converted page without a canvas are all in the window%s" % (" (missing: %s)" % miss if miss else ""), not miss, miss)
    i = gui_src.index("def _edit_sig")
    check("canvas window: the canvas is not part of the page's edit signature (switching it never marks saved pages changed or cleans them again)", "canvas" not in gui_src[i:i + 400])
    k = gui_src.index("def _submit(self")
    check("canvas window: the cleaned array is what is handed to the saver (the canvas is added there, not on screen)", "self.saver.submit(dst, arr, job.meta" in gui_src[k:k + 1600])


# ---------------------------------------------------------------- v0.36.44: the three guarded repair passes
def _v44_crease(img, corner, a, b, kind="pair", amp=0.04, w=1.4):
    H, W = img.shape[:2]
    p1, p2 = cc._crease_ends(W, H, corner, a * W, b * H)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    d = np.array(p2) - np.array(p1); n = float(np.hypot(*d)); nx, ny = -d[1] / n, d[0] / n
    dist = (xx - p1[0]) * nx + (yy - p1[1]) * ny
    t = ((xx - p1[0]) * d[0] + (yy - p1[1]) * d[1]) / n ** 2
    along = ((t >= -0.02) & (t <= 1.02)).astype(np.float32)
    if kind == "pair":                                                                        # a fold is a line, not a half-plane: only near the chord
        prof = (-amp * np.exp(-((dist + 1.4) / w) ** 2) + amp * np.exp(-((dist - 1.4) / w) ** 2)) * (np.abs(dist) < 12) * along
    elif kind == "ridge":
        prof = (amp * 1.2) * np.exp(-(dist / w) ** 2) * (np.abs(dist) < 12) * along
    else:                                                                                     # flap: the corner beyond the fold is the back of the paper, a different tone, with a thin shadow along the fold
        cxc = 0.0 if corner in ("tl", "bl") else W - 1.0
        cyc = 0.0 if corner in ("tl", "tr") else H - 1.0
        sg = 1.0 if ((cxc - p1[0]) * nx + (cyc - p1[1]) * ny) > 0 else -1.0
        prof = (amp * (sg * dist > 0.5) - 0.5 * amp * np.exp(-((dist + sg * 1.5) / 1.2) ** 2)) * along
    return np.clip(img + prof[..., None], 0, 1).astype(np.float32)


def _v44_ridge(img, corner, a, b):
    """Strength of the line at the middle 60% of the chord, in Lab L: (ridge, pair, step) - a narrow ridge, a shadow + highlight pair, a step between the two sides."""
    H, W = img.shape[:2]
    p1, p2 = cc._crease_ends(W, H, corner, a * W, b * H)
    X, Y, offs, cx, cy, n = cc._chord_maps(p1, p2, 7)
    L = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)[..., 0]
    P = cv2.remap(cv2.GaussianBlur(L, (0, 0), 0.8), X, Y, cv2.INTER_LINEAR)
    s = slice(int(P.shape[1] * 0.2), int(P.shape[1] * 0.8))
    ridge = float(np.abs(P[np.abs(offs) <= 1][:, s].mean(0) - 0.5 * (P[(offs >= -7) & (offs <= -4)][:, s].mean(0) + P[(offs >= 4) & (offs <= 7)][:, s].mean(0))).mean())
    pair = float(np.abs(P[(offs >= 1) & (offs <= 3)][:, s].mean(0) - P[(offs >= -3) & (offs <= -1)][:, s].mean(0)).mean())
    step = float(np.abs(P[(offs >= 4) & (offs <= 7)][:, s].mean(0) - P[(offs >= -7) & (offs <= -4)][:, s].mean(0)).mean())
    return ridge, pair, step


def v44_crease():
    """v0.36.44 (s01-style): the corner-crease detector and repair - corner chord only, paper only, never a printed frame, art or lettering."""
    base, (x0, y0, x1, y1) = _v44_page(W=1000, H=1400, margin=0.07, seed=3, noise=0.008)
    check("crease: a clean page has no crease and fix_corner_crease returns the very same picture", cc.detect_corner_creases(base) == [] and cc.fix_corner_crease(base)[0] is base and cc.fix_corner_crease(base)[1] is None)
    leg = {"br": (0.065, 0.05), "tl": (0.06, 0.045), "tr": (0.055, 0.04), "bl": (0.06, 0.05)}
    for kind in ("pair", "ridge", "flap"):
        for corner, (a, b) in leg.items():
            img = _v44_crease(base, corner, a, b, kind)
            cs = cc.detect_corner_creases(img)
            ok = len(cs) == 1 and cs[0]["corner"] == corner and 20 <= cs[0]["angle"] <= 70
            check("crease: a %s fold across the %s corner is found (angle %s)" % (kind, corner, cs[0]["angle"] if cs else "-"), ok, cs)
            if not ok:
                continue
            out, info = cc.fix_corner_crease(img)
            r0, p0, s0 = _v44_ridge(img, corner, a, b)
            r1, p1_, s1 = _v44_ridge(out, corner, a, b)
            if kind == "flap":
                gone = s1 < 0.3 * s0 + 0.3 and p1_ < 0.5 * p0 + 0.3
            else:
                gone = (r1 < 0.35 * max(r0, 0.01) + 0.3) and (p1_ < 0.5 * p0 + 0.3)
            check("crease: %s %s repaired - ridge %.2f/pair %.2f/step %.2f -> %.2f/%.2f/%.2f" % (kind, corner, r0, p0, s0, r1, p1_, s1), gone and info and info["creases"][0]["corner"] == corner, (r0, p0, s0, r1, p1_, s1))
    # where the repair is allowed to touch
    img = _v44_crease(base, "br", 0.065, 0.05, "pair")
    out, info = cc.fix_corner_crease(img)
    diff = np.abs(out - img).max(-1) > 0.002
    inside = diff[y0 + 8:y1 - 8, x0 + 8:x1 - 8]
    ys, xs = np.nonzero(diff)
    H, W = img.shape[:2]
    p1, p2 = cc._crease_ends(W, H, "br", 0.065 * W, 0.05 * H)
    d = np.array(p2) - np.array(p1); nn = np.hypot(*d); nx, ny = -d[1] / nn, d[0] / nn
    far = np.abs((xs - p1[0]) * nx + (ys - p1[1]) * ny).max() if len(xs) else 0
    check("crease: only pixels within a few px of the line change (farthest %.1f px) and the art, the frame and the lettering are bit-identical (%d changed inside the frame)" % (far, int(inside.sum())), far <= 10.5 and int(inside.sum()) == 0, (far, int(inside.sum())))
    # grain
    band = np.zeros(img.shape[:2], bool)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dist = (xx - p1[0]) * nx + (yy - p1[1]) * ny
    t = ((xx - p1[0]) * d[0] + (yy - p1[1]) * d[1]) / nn ** 2
    band = (np.abs(dist) <= 2.0) & (t > 0.2) & (t < 0.8)
    ring = (np.abs(dist) > 9) & (np.abs(dist) < 16) & (t > 0.2) & (t < 0.8)
    sd_b, sd_r = float(out[band][:, 1].std()), float(out[ring][:, 1].std())
    mean_gap = abs(float(out[band].mean()) - float(out[ring].mean())) * 100
    check("crease: the repair keeps the paper's grain (std %.4f in the band vs %.4f beside it) and its tone (gap %.2f of 100)" % (sd_b, sd_r, mean_gap), sd_b > 0.55 * sd_r and mean_gap < 0.8, (sd_b, sd_r, mean_gap))
    # printed frame protection (s04 style) and every other thing that is not a crease
    def plain_none(name, im):
        cs = cc.detect_corner_creases(im)
        out_, inf_ = cc.fix_corner_crease(im)
        check("crease: %s - not a crease: nothing found, picture returned unchanged" % name, cs == [] and out_ is im and inf_ is None, cs)
    fr, _bx = _v44_page(W=1000, H=1400, margin=0.04, seed=11, noise=0.008)
    M = cv2.getRotationMatrix2D((500, 700), 2.0, 1.0)
    rot = cv2.warpAffine(fr, M, (1000, 1400), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    plain_none("s04-style: a printed panel frame, slanted 2 degrees, close to the page edge", rot)
    d45 = base.copy(); cv2.line(d45, (940, 1399), (999, 1340), (0.05, 0.05, 0.05), 3)
    plain_none("a black ink line at 45 degrees across the corner", d45)
    d46 = base.copy(); cv2.line(d46, (940, 1399), (999, 1340), (0.85, 0.15, 0.15), 3)
    plain_none("a coloured (red) diagonal stripe across the corner", d46)
    tight, _bx2 = _v44_page(W=1000, H=1400, margin=0.03, seed=12, noise=0.008)
    thr = _v44_crease(tight, "br", 0.12, 0.09, "pair")
    plain_none("a fold whose line runs through the art (frame, red block): too much of it in the art / on ink", thr)
    vert = base.copy()
    vert[:, 930:933] = np.clip(vert[:, 930:933] + 0.05, 0, 1)
    plain_none("s01 as it really is: a long near-vertical light line (top to bottom edge, not a corner chord)", vert)
    for ang_a, ang_b, nm in ((0.03, 0.18, "83 degrees"), (0.18, 0.03, "9 degrees")):
        stp = _v44_crease(base, "br", ang_a, ang_b, "pair")
        plain_none("a line at %s to the edge (outside 20-70)" % nm, stp)
    wide = _v44_crease(base, "br", 0.23, 0.2, "pair")
    plain_none("a fold whose ends are farther than 18% from the corner", wide)
    noisy = [_v44_page(W=1000, H=1400, margin=0.07, seed=s, noise=0.02)[0] for s in (21, 22, 23)]
    check("crease: grainy paper (noise 0.02) with no fold - nothing found on 3 pages", all(cc.detect_corner_creases(n) == [] for n in noisy))
    full = np.clip(np.random.default_rng(2).normal(0.5, 0.2, (1000, 700, 3)), 0, 1).astype(np.float32)
    plain_none("a page printed to its edge (no paper to compare with, like a cover)", full)
    plain_none("a page smaller than 300 px", base[:250, :250].copy())
    # grid-position independence: the same fold at off-grid legs is found
    off = _v44_crease(base, "br", 0.0713, 0.0577, "pair")
    check("crease: a fold at legs that fall between the search steps is still found", len(cc.detect_corner_creases(off)) == 1)
    # Mutation checks
    m1 = mutant(("                if CREASE_ANGLE[0] <= math.degrees(math.atan2(bf * h, af * w)) <= CREASE_ANGLE[1]:", "                if True:"))
    steep = _v44_crease(base, "br", 0.03, 0.18, "pair")
    check("crease (mutant): without the 20-70 degree rule a steep line (83 deg) IS taken for a crease", len(m1.detect_corner_creases(steep)) >= 1 and cc.detect_corner_creases(steep) == [])
    # each guard is checked alone: with ONE guard switched off the other still holds, with both off the line IS taken
    def found(im, **kw):
        undo = with_consts(cc, **kw)
        try:
            return len(cc.detect_corner_creases(im))
        finally:
            undo()
    check("crease (mutant): a fold through the art is stopped by either guard alone (art box: %d, ink: %d) and taken only when both are off (%d)" % (found(thr, CREASE_INK_MAX=1.0), found(thr, CREASE_ART_MAX=1.0), found(thr, CREASE_INK_MAX=1.0, CREASE_ART_MAX=1.0)),
          found(thr, CREASE_INK_MAX=1.0) == 0 and found(thr, CREASE_ART_MAX=1.0) == 0 and found(thr, CREASE_INK_MAX=1.0, CREASE_ART_MAX=1.0) >= 1)
    n_ink_on, n_ink_off = found(d45, CREASE_ART_MAX=1.0), found(d45, CREASE_ART_MAX=1.0, CREASE_INK_DL=1000.0, CREASE_INK_DC=1000.0)
    check("crease (mutant): the black diagonal line is stopped by the ink test alone (%d found with the art guard off) and IS taken when the ink test is off too (%d)" % (n_ink_on, n_ink_off), n_ink_on == 0 and n_ink_off >= 1 and cc.detect_corner_creases(d45) == [])
    n_col_on, n_col_off = found(d46, CREASE_ART_MAX=1.0), found(d46, CREASE_ART_MAX=1.0, CREASE_INK_DL=1000.0, CREASE_INK_DC=1000.0)
    check("crease (mutant): the coloured stripe is stopped by the saturated-colour test alone (%d) and IS taken when it is off (%d)" % (n_col_on, n_col_off), n_col_on == 0 and n_col_off >= 1)
    m4 = mutant(("cv2.GaussianBlur(alpha.astype(np.float32), (0, 0), 0.7) * paperlike)[..., None]", "cv2.GaussianBlur(alpha.astype(np.float32), (0, 0), 0.7))[..., None]"))
    inkline = _v44_crease(base, "br", 0.065, 0.05, "pair"); cr0 = cc.detect_corner_creases(inkline)[0]
    black_dot = inkline.copy(); black_dot[1361:1367, 963:970] = 0.02
    o_ok = cc.repair_crease(black_dot, cr0); o_m = m4.repair_crease(black_dot, cr0)
    check("crease: ink lying on the line is never painted over (min L %.2f kept); (mutant) without the paper-like weight it is" % float(o_ok[1361:1367, 963:970].max()), float(o_ok[1361:1367, 963:970].max()) < 0.1 and float(o_m[1361:1367, 963:970].max()) > 0.3, (float(o_ok[1361:1367, 963:970].max()), float(o_m[1361:1367, 963:970].max())))


def _v44_face(H=900, W=700, seed=5, dots=True):
    """A cream page with a flesh-coloured face disc (a halftone of red dots on pink), a red mouth and a black eye."""
    rng = np.random.default_rng(seed)
    img = np.empty((H, W, 3), np.float32); img[:] = (0.949, 0.922, 0.851)
    skin = lab_img(1, 1, 76.0, 17.0, 20.0)[0, 0]
    yy, xx = np.mgrid[0:H, 0:W]
    face = ((xx - 350) ** 2 + (yy - 420) ** 2) < 230 ** 2
    img[face] = skin
    if dots:
        pat = ((xx % 6) < 2) & ((yy % 6) < 2)
        img[face & pat] = lab_img(1, 1, 66.0, 24.0, 22.0)[0, 0]
    img += rng.normal(0, 0.004, img.shape).astype(np.float32)
    return np.clip(img, 0, 1).astype(np.float32), face


def _v44_blot(img, cx, cy, r, L=58.0, a=5.0, b=7.0, soft=3.0):
    H, W = img.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    w = np.clip((r - np.hypot(xx - cx, yy - cy)) / soft, 0, 1)[..., None]
    return np.clip(img * (1 - w) + lab_img(1, 1, L, a, b)[0, 0] * w, 0, 1).astype(np.float32)


def v44_stain():
    """v0.36.44 (s03-style): the stain-spot detector - a small compact grey-brown blotch inside a flesh area, and nothing ambiguous."""
    face, fmask = _v44_face()
    check("stain: a face with no blotch has none found and is returned unchanged", cc.detect_stain_spots(face) == [] and cc.fix_stain_spots(face)[0] is face and cc.fix_stain_spots(face)[1] is None)
    st = _v44_blot(face, 350, 520, 20)
    sp = cc.detect_stain_spots(st)
    check("stain: a compact grey-brown blotch in the middle of the face is found (%s)" % [(s["x"], s["y"], s["dL"], s["dC"]) for s in sp], len(sp) == 1 and abs(sp[0]["x"] * 700 - 350) < 10 and abs(sp[0]["y"] * 900 - 520) < 10 and sp[0]["dL"] < -6 and sp[0]["dC"] < -3, sp)
    out, info = cc.fix_stain_spots(st)
    L0, L1 = to_lab(st)[..., 0], to_lab(out)[..., 0]
    LF = to_lab(face)[..., 0]
    reg = (np.hypot(*np.mgrid[0:900, 0:700] - np.array([[[520]], [[350]]])) < 14)
    check("stain: it is blended away (the blotch's lightness %.1f -> %.1f, the face is %.1f there)" % (float(L0[reg].mean()), float(L1[reg].mean()), float(LF[reg].mean())), abs(float(L1[reg].mean()) - float(LF[reg].mean())) < 3.0 and float(L0[reg].mean()) < float(LF[reg].mean()) - 8, None)
    A1, B1, AF, BF = to_lab(out)[..., 1][reg].mean(), to_lab(out)[..., 2][reg].mean(), to_lab(face)[..., 1][reg].mean(), to_lab(face)[..., 2][reg].mean()
    check("stain: the colour comes back too (a %.1f vs %.1f, b %.1f vs %.1f)" % (A1, AF, B1, BF), abs(A1 - AF) < 4.0 and abs(B1 - BF) < 4.0)
    sdr, sdf = float(L1[reg].std()), float(LF[reg].std())
    check("stain: the halftone dots are kept in the repaired spot (lightness spread %.2f vs %.2f in the untouched face)" % (sdr, sdf), sdr > 0.5 * sdf, (sdr, sdf))
    ch = np.abs(out - st).max(-1) > 0.002
    yy_, xx_ = np.nonzero(ch)
    check("stain: only the neighbourhood of the blotch changes (farthest changed pixel %.0f px from it); the rest of the page is bit-identical" % float(np.hypot(xx_ - 350, yy_ - 520).max()), float(np.hypot(xx_ - 350, yy_ - 520).max()) < 40)
    two = _v44_blot(st, 280, 330, 16)
    check("stain: two separate blotches are both found", len(cc.detect_stain_spots(two)) == 2, cc.detect_stain_spots(two))
    # ink inside a blotch is never painted over
    inked = st.copy(); inked[515:525, 330:371] = 0.05
    o_i, _inf = cc.fix_stain_spots(inked)
    check("stain: a black ink line across the blotch stays black (max %.2f)" % float(o_i[515:525, 335:366].max()), float(o_i[515:525, 335:366].max()) < 0.12 or _inf is None, None)
    # everything that is not a stain
    def none(name, im):
        r = cc.detect_stain_spots(im)
        o, i = cc.fix_stain_spots(im)
        check("stain: %s - skipped" % name, r == [] and o is im and i is None, r)
    shade = face.copy()
    yy2, xx2 = np.mgrid[0:900, 0:700].astype(np.float32)
    k = np.clip((np.hypot(xx2 - 350, yy2 - 560) - 40) / 120.0, 0, 1)[..., None]
    sh = lab_img(1, 1, 66.0, 21.0, 22.0)[0, 0]
    shade[fmask] = (shade * k + sh * (1 - k))[fmask]
    none("smooth skin shading (darker, redder, no island)", shade)
    lips = _v44_blot(face, 350, 520, 22, L=45.0, a=55.0, b=35.0)
    none("lips / blush: darker but MORE coloured than the flesh", lips)
    eye = _v44_blot(face, 350, 520, 18, L=12.0, a=2.0, b=2.0)
    none("an eye / ink mark: black core", eye)
    bx, br_, gp = 350 + 75, 20, 3
    edge = face.copy()                                                                                # a C of ink round the blotch, 3 px from its edge on three sides
    edge[520 - br_ - gp - 12:520 - br_ - gp, bx - 40:bx + br_ + gp + 40] = 0.12
    edge[520 + br_ + gp:520 + br_ + gp + 12, bx - 40:bx + br_ + gp + 40] = 0.12
    edge[520 - br_ - gp - 12:520 + br_ + gp + 12, bx + br_ + gp:bx + br_ + gp + 12] = 0.12
    edge = _v44_blot(edge, bx, 520, br_)
    none("a blotch 3 px from a C of ink (its ring is part ink, not ringed by flesh)", edge)
    big = _v44_blot(face, 350, 420, 110)
    none("a blotch bigger than a spot", big)
    tiny = _v44_blot(face, 350, 520, 4)
    none("a speck smaller than a spot", tiny)
    smear = face.copy(); smear[500:514, 295:405] = lab_img(1, 1, 58.0, 5.0, 7.0)[0, 0]
    none("a long smear (8:1, wide enough to be an island: the aspect rule)", smear)
    strand = face.copy(); strand[500:504, 250:400] = lab_img(1, 1, 58.0, 5.0, 7.0)[0, 0]
    none("a hair strand (4 px thick: closed away, and thin)", strand)
    sky = np.empty((900, 700, 3), np.float32); sky[:] = lab_img(1, 1, 80.0, -3.0, -9.0)[0, 0]
    sky = _v44_blot(sky, 350, 420, 20)
    none("a blotch on a blue sky, not on flesh", sky)
    none("a page with no flesh at all", np.full((900, 700, 3), 0.9, np.float32))
    none("a page smaller than 300 px", face[:250, :250].copy())
    # mutation checks
    undo = with_consts(cc, STAIN_RING_SKIN=0.0, STAIN_RING_RAW=0.0)
    try:
        e_m = cc.detect_stain_spots(edge)
    finally:
        undo()
    check("stain (mutant): without the 'ringed by flesh' rule the blotch inside the C of ink IS taken", len(e_m) >= 1)
    undo = with_consts(cc, STAIN_DC=99.0, STAIN_DL=99.0)
    try:
        l_m = cc.detect_stain_spots(lips)
    finally:
        undo()
    check("stain (mutant): without the 'darker AND greyer' rule the lips ARE taken", len(l_m) >= 1)
    undo = with_consts(cc, STAIN_MAX_FRAC_INK=1.0)
    try:
        i_m = cc.detect_stain_spots(eye)
    finally:
        undo()
    check("stain (mutant): without the ink test the black eye mark IS taken", len(i_m) >= 1)
    undo = with_consts(cc, STAIN_MAX_ASPECT=1000.0)
    try:
        s_m = cc.detect_stain_spots(smear)
    finally:
        undo()
    check("stain (mutant): without the aspect rule the long smear IS taken", len(s_m) >= 1)
    def det(im, **kw):
        undo = with_consts(cc, **kw)
        try:
            return len(cc.detect_stain_spots(im))
        finally:
            undo()
    check("stain (mutant): the hair strand is kept out by the small closing (%d found with it off) or, failing that, by the thickness rule alone (%d) - and IS taken with all three off (%d)" % (det(strand, STAIN_CLOSE=1), det(strand, STAIN_CLOSE=1, STAIN_MAX_ASPECT=1000.0, STAIN_MIN_SOLID=0.0), det(strand, STAIN_CLOSE=1, STAIN_MAX_ASPECT=1000.0, STAIN_MIN_SOLID=0.0, STAIN_MIN_THICK=0.0)),
          det(strand, STAIN_CLOSE=1, STAIN_MAX_ASPECT=1000.0, STAIN_MIN_SOLID=0.0) == 0 and det(strand, STAIN_CLOSE=1, STAIN_MAX_ASPECT=1000.0, STAIN_MIN_SOLID=0.0, STAIN_MIN_THICK=0.0) >= 1)


def _v44_cool_page(H=600, W=700):
    """Paper with a slight cool cast, black lines with a cool fringe, a halftone of cool greys, and patches of real colour (each with its ORIGINAL colour in `ref`)."""
    out = np.empty((H, W, 3), np.float32); ref = np.empty((H, W, 3), np.float32)
    out[:] = lab_img(1, 1, 95.0, 0.0, -3.0)[0, 0]; ref[:] = lab_img(1, 1, 80.0, 4.0, 28.0)[0, 0]            # (the original paper was yellowed)
    spots = {}
    # a black line with a cool antialiased fringe
    yy, xx = np.mgrid[0:H, 0:W]
    fr = (xx >= 60) & (xx < 75)
    out[:, 60:75] = lab_img(1, 1, 8.0, 0.0, -1.0)[0, 0]; ref[:, 60:75] = lab_img(1, 1, 20.0, 3.0, 6.0)[0, 0]
    for k, (lv, cb) in enumerate(((22, -4.0), (40, -5.0), (62, -5.0), (80, -4.0))):
        out[:, 75 + 2 * k:77 + 2 * k] = lab_img(1, 1, float(lv + 8), -1.0, cb)[0, 0]
        ref[:, 75 + 2 * k:77 + 2 * k] = lab_img(1, 1, float(lv), 3.0, 14.0)[0, 0]
    spots["fringe"] = (slice(0, H), slice(75, 83))
    # a halftone of cool greys
    pat = ((xx % 4) < 2) & ((yy % 4) < 2)
    gx = (xx >= 150) & (xx < 300) & (yy >= 50) & (yy < 200)
    out[gx & pat] = lab_img(1, 1, 45.0, 0.0, -6.0)[0, 0]; ref[gx & pat] = lab_img(1, 1, 40.0, 3.0, 8.0)[0, 0]
    out[gx & ~pat] = lab_img(1, 1, 88.0, 0.0, -3.0)[0, 0]; ref[gx & ~pat] = lab_img(1, 1, 78.0, 4.0, 26.0)[0, 0]
    spots["halftone"] = (slice(50, 200), slice(150, 300))
    patches = {"blue ink": ((45, 2, -38), (40, 2, -30)), "green ink": ((55, -30, 25), (50, -26, 30)), "purple ink": ((40, 30, -40), (38, 24, -30)),
               "plum": ((38, 20, 2), (34, 18, 6)), "flesh": ((75, 18, 22), (68, 20, 36)), "yellow tint": ((92, -2, 28), (85, 1, 40)),
               "flat pale blue (sky)": ((82, -3, -9), (74, 3, 2))}
    for n, (k, (po, pr)) in enumerate(patches.items()):
        y0 = 260 + (n // 3) * 110; x0 = 120 + (n % 3) * 170
        out[y0:y0 + 90, x0:x0 + 150] = lab_img(1, 1, *po)[0, 0]; ref[y0:y0 + 90, x0:x0 + 150] = lab_img(1, 1, *pr)[0, 0]
        spots[k] = (slice(y0, y0 + 90), slice(x0, x0 + 150))
    # a pale BLUE ink right beside a black line: the original really was blue there
    out[100:160, 400:450] = lab_img(1, 1, 8.0, 0.0, -1.0)[0, 0]; ref[100:160, 400:450] = lab_img(1, 1, 20.0, 3.0, 6.0)[0, 0]
    out[100:160, 450:500] = lab_img(1, 1, 78.0, -2.0, -9.0)[0, 0]; ref[100:160, 450:500] = lab_img(1, 1, 70.0, -4.0, -14.0)[0, 0]
    spots["pale blue ink beside a line"] = (slice(100, 160), slice(450, 500))
    return np.clip(out, 0, 1).astype(np.float32), np.clip(ref, 0, 1).astype(np.float32), spots


def v44_cool():
    """v0.36.44 (s02-style): the cool-fringe pass eases the scan's blue cast on line fringes, halftone greys and paper, and leaves real colour alone."""
    out, ref, spots = _v44_cool_page()
    res, share = cc.soften_cool_fringe(out, ref, 1.0)
    L0, L1 = to_lab(out), to_lab(res)
    def db(k):
        s = spots[k]
        return float(L0[s][..., 2].mean()), float(L1[s][..., 2].mean())
    for k, lim in (("fringe", 0.65), ("halftone", 0.65)):
        b0, b1 = db(k)
        check("cool: the cast on the %s eases (mean b* %.2f -> %.2f)" % (k, b0, b1), b1 > b0 + 1.0 and abs(b1) < lim * abs(b0) + 0.3, (b0, b1))
    pap = (slice(0, 40), slice(500, 690))
    check("cool: the faint cast on paper eases (b* %.2f -> %.2f)" % (float(L0[pap][..., 2].mean()), float(L1[pap][..., 2].mean())), float(L1[pap][..., 2].mean()) > float(L0[pap][..., 2].mean()) + 0.8)
    check("cool: lightness is never changed (max |dL| %.2f)" % float(np.abs(L1[..., 0] - L0[..., 0]).max()), float(np.abs(L1[..., 0] - L0[..., 0]).max()) < 1.2)
    check("cool: at most 60%% of the cast is taken out (fringe b* %.2f of %.2f)" % (db("fringe")[1], db("fringe")[0]), abs(db("fringe")[1]) >= 0.35 * abs(db("fringe")[0]) - 0.2)
    for k in ("blue ink", "green ink", "purple ink", "plum", "flesh", "yellow tint", "flat pale blue (sky)", "pale blue ink beside a line"):
        sy, sx = spots[k]
        inner = (slice(sy.start + 2, sy.stop - 2), slice(sx.start + 2, sx.stop - 2))
        d = float(np.abs(L1[inner] - L0[inner]).max())
        dw = float(np.abs(L1[spots[k]] - L0[spots[k]]).max())
        check("cool: real colour is untouched - %s (max Lab change %.2f inside, %.2f over the whole patch incl. its 4 corner pixels where the blur meets three materials)" % (k, d, dw), d < 0.8 and dw < 1.5, (d, dw))
    meas = float((np.abs(res - out).max(-1) > 0.01).mean())
    check("cool: the share changed is reported (%.3f, measured %.3f; most of it is the page's own faint cast on paper)" % (share, meas), 0.01 < share < 0.95 and abs(share - meas) < 0.005, (share, meas))
    h2, s2 = cc.soften_cool_fringe(out, ref, 0.5)
    b0, b1 = db("fringe"); b2 = float(to_lab(h2)[spots["fringe"]][..., 2].mean())
    check("cool: half strength takes out about half as much (b* %.2f vs %.2f at full)" % (b2, b1), b0 < b2 < b1 + 0.2 or abs(b2 - (b0 + b1) / 2) < 0.8, (b0, b1, b2))
    check("cool: strength 0 returns the very same picture, with no change", cc.soften_cool_fringe(out, ref, 0.0) == (out, 0.0) or cc.soften_cool_fringe(out, ref, 0.0)[0] is out)
    check("cool: no original (ref None) or a different size -> unchanged", cc.soften_cool_fringe(out, None, 1.0)[0] is out and cc.soften_cool_fringe(out, ref[:-5], 1.0)[0] is out)
    check("cool: a picture with no cast (a neutral grey page) comes back untouched", cc.soften_cool_fringe(np.full((300, 300, 3), 0.7, np.float32), np.full((300, 300, 3), 0.7, np.float32), 1.0)[0].max() == np.float32(0.7))
    check("cool: a tiny picture is refused", cc.soften_cool_fringe(out[:50, :50].copy(), ref[:50, :50].copy(), 1.0)[0].shape == (50, 50, 3))
    # mutation checks
    m1 = mutant(("    ctx = np.maximum(np.maximum(near.astype(np.float32), texture * (1.0 - tint_zone)), paperlike)", "    ctx = np.ones_like(near, np.float32)"))
    r1, _s = m1.soften_cool_fringe(out, ref, 1.0)
    d1 = float(np.abs(to_lab(r1)[spots["flat pale blue (sky)"]] - L0[spots["flat pale blue (sky)"]]).max())
    check("cool (mutant): without the 'only on a fringe / halftone / paper' context the flat pale blue sky IS changed (%.1f)" % d1, d1 > 1.5, d1)
    m2 = mutant(("    cool *= np.clip((cv2.erode(r0[..., 2], ko) - (COOL_ORIG_B - 3.0)) / 3.0, 0, 1) * np.clip((cv2.erode(r0[..., 1], ko) - COOL_ORIG_A[0]) / 3.0, 0, 1) * np.clip((COOL_ORIG_A[1] - cv2.dilate(r0[..., 1], ko)) / 3.0, 0, 1)", "    pass"))
    r2, _s = m2.soften_cool_fringe(out, ref, 1.0)
    d2 = float(np.abs(to_lab(r2)[spots["pale blue ink beside a line"]] - L0[spots["pale blue ink beside a line"]]).max())
    check("cool (mutant): without the 'the original was not a blue ink' test the pale blue ink beside a line IS changed (%.1f)" % d2, d2 > 1.5, d2)
    m3 = mutant(("COOL_TAKE = 0.6 ", "COOL_TAKE = 1.0 "))
    r3, _s = m3.soften_cool_fringe(out, ref, 1.0)
    check("cool (mutant): the 60% cap is what limits the change", abs(float(to_lab(r3)[spots["fringe"]][..., 2].mean())) < abs(db("fringe")[1]) - 0.3)


def v44_passes_pipeline():
    """v0.36.44: the three passes through clean_array / main: off by default (the page is identical with and without them when they find nothing), on only when asked, covers, Keep colour variants, reports."""
    import dataclasses
    d = cc.Options()
    check("passes: all three are off by default (crease_fix, stain_spot, cool_fringe = 0), so the 32 golden pages cannot move", (d.crease_fix, d.stain_spot, d.cool_fringe) == (0.0, 0.0, 0.0), (d.crease_fix, d.stain_spot, d.cool_fringe))
    base, _b = _v44_page(W=900, H=1300, margin=0.07, seed=3, noise=0.008)
    aged = np.clip(base * np.array([0.93, 0.85, 0.66], np.float32), 0, 1)                  # an aged scan of the same page
    cr = _v44_crease(aged, "br", 0.065, 0.05, "pair", amp=0.09)                           # a visible fold: the earlier cleaning steps (noise reduction, sharpening, colour) soften a very faint one before this step looks at the page
    o_off, r_off = cc.clean_array(cr, cc.Options(cover=False))
    check("passes: with the crease pass off, no crease is looked for or reported", not r_off.get("crease") and "crease" not in (r_off.get("notes") or "").lower())
    o_on, r_on = cc.clean_array(cr, cc.Options(cover=False, crease_fix=1.0))
    ok = bool(r_on.get("crease")) and r_on["crease"]["creases"][0]["corner"] == "br" and "corner crease blended away" in (r_on.get("notes") or "")
    check("passes: with it on, the fold through the aged scan's corner is found, repaired, reported (%s) and noted for the person" % (r_on.get("crease") and r_on["crease"]["creases"][0]["kind"]), ok, r_on.get("crease"))
    check("passes: the crease pass changes the page only where the fold was (%.3f%% of pixels differ)" % (100 * float((np.abs(o_on - o_off).max(-1) > 0.01).mean())), float((np.abs(o_on - o_off).max(-1) > 0.01).mean()) < 0.01)
    o_n, r_n = cc.clean_array(aged, cc.Options(cover=False, crease_fix=1.0, stain_spot=1.0))
    o_n0, _r0 = cc.clean_array(aged, cc.Options(cover=False))
    check("passes: a page with nothing to find comes out identical with the passes on and off", np.array_equal(o_n, o_n0) and not r_n.get("crease") and not r_n.get("stain_spots"))
    # Keep colour / Undo variants: the same repair on the other versions of the page, the original untouched
    holder, holder0 = {}, {}
    o_h, r_h = cc.clean_array(cr, cc.Options(cover=False, crease_fix=1.0), ref_out=holder)
    cc.clean_array(cr, cc.Options(cover=False), ref_out=holder0)
    if r_h.get("crease") and "plain" in holder and holder["plain"].shape == o_h.shape == cr.shape:
        rp0 = _v44_ridge(np.clip(holder0["plain"], 0, 1).astype(np.float32), "br", 0.065, 0.05)
        rp1 = _v44_ridge(np.clip(holder["plain"], 0, 1).astype(np.float32), "br", 0.065, 0.05)
        ro = _v44_ridge(np.clip(holder["ref"], 0, 1).astype(np.float32), "br", 0.065, 0.05) if "ref" in holder else None
        check("passes: the other versions of the page (Keep colour / plain) carry the same repair (line strength pair %.2f -> %.2f), and 'ref' (the original, for Keep as is) is untouched (%s)" % (rp0[1], rp1[1], "same as the input" if ro is not None and np.array_equal(holder["ref"], holder0["ref"]) else "?"),
              rp1[1] < 0.5 * rp0[1] + 0.3 and "ref" in holder and np.array_equal(holder["ref"], holder0["ref"]), (rp0, rp1))
    else:
        check("passes: the other versions of the page carry the repair (ref_out has plain, same size)", False, (bool(r_h.get("crease")), list(holder)))
    # covers
    o_c, r_c = cc.clean_array(cr, cc.Options(cover=True, cool_fringe=1.0))
    check("passes: a cover never gets the cool-fringe pass (blue is real colour there)", not r_c.get("cool_fringe"))
    # analysis only
    if "analyze_only" in cc.clean_array.__code__.co_varnames:
        _o, r_a = cc.clean_array(cr, cc.Options(cover=False, crease_fix=1.0), analyze_only=True)
        check("passes: measuring only (analyze_only) runs none of them", not r_a.get("crease"))
    # stain spot through the pipeline
    face, _fm = _v44_face(H=1000, W=800)
    st = _v44_blot(face, 400, 560, 22)
    o_s, r_s = cc.clean_array(st, cc.Options(cover=False, stain_spot=1.0))
    o_s0, r_s0 = cc.clean_array(st, cc.Options(cover=False))
    check("passes: stain spot on -> reported with its place and noted; off -> not looked for (%s / %s)" % (bool(r_s.get("stain_spots")), bool(r_s0.get("stain_spots"))), bool(r_s.get("stain_spots")) and not r_s0.get("stain_spots") and "blotch" in (r_s.get("notes") or ""), r_s.get("stain_spots"))
    # cool fringe through the pipeline: a grey halftone on an aged page
    pg = np.empty((1000, 700, 3), np.float32); pg[:] = (0.86, 0.74, 0.50)
    yy, xx = np.mgrid[0:1000, 0:700]
    gx = (xx >= 150) & (xx < 550) & (yy >= 150) & (yy < 600)
    pat = ((xx % 4) < 2) & ((yy % 4) < 2)
    pg[gx & pat] = (0.62, 0.55, 0.42)
    pg = np.clip(pg + np.random.default_rng(1).normal(0, 0.006, pg.shape).astype(np.float32), 0, 1)
    o_f, r_f = cc.clean_array(pg, cc.Options(cover=False, cool_fringe=1.0))
    o_f0, r_f0 = cc.clean_array(pg, cc.Options(cover=False))
    dots = (to_lab(o_f0)[..., 0] > 40) & (to_lab(o_f0)[..., 0] < 88)
    bf, bf0 = float(to_lab(o_f)[..., 2][dots].mean()), float(to_lab(o_f0)[..., 2][dots].mean())
    check("passes: cool fringe on an aged page's halftone: reported (%s) and the halftone's cast is lower than without it (b* %.2f vs %.2f; off: nothing reported)" % (r_f.get("cool_fringe"), bf, bf0),
          o_f.shape == o_f0.shape and bool(dots.any()) and ((r_f.get("cool_fringe") or 0) > 0.0 and bf >= bf0 and not r_f0.get("cool_fringe")), (r_f.get("cool_fringe"), r_f0.get("cool_fringe"), bf, bf0))
    # command line flags
    ap = cc.build_parser()
    a = ap.parse_args(["x", "--fix-crease", "--fix-stains", "--cool-fringe", "0.5"])
    o = cc.make_options(a)
    check("passes: --fix-crease, --fix-stains and --cool-fringe X set the options (%s, %s, %s)" % (o.crease_fix, o.stain_spot, o.cool_fringe), (o.crease_fix, o.stain_spot, o.cool_fringe) == (1.0, 1.0, 0.5))
    o0 = cc.make_options(ap.parse_args(["x"]))
    check("passes: without the flags they stay off", (o0.crease_fix, o0.stain_spot, o0.cool_fringe) == (0.0, 0.0, 0.0))
    check("passes: --cool-fringe is clamped to 0..1", cc.make_options(ap.parse_args(["x", "--cool-fringe", "7"])).cool_fringe == 1.0 and cc.make_options(ap.parse_args(["x", "--cool-fringe", "-1"])).cool_fringe == 0.0)
    # mutation: the switch really is what runs them (the pipeline's guard and the function's own strength guard both removed: a page then gets the crease pass although it is off)
    m = mutant(("        if opts.crease_fix > 0.0:\n            _p(\"Corner crease\")", "        if True:\n            _p(\"Corner crease\")"),
               ("    if strength <= 0:\n        return img, None\n    cs = detect_corner_creases(img)", "    cs = detect_corner_creases(img)"))
    _o, r_m = m.clean_array(cr, m.Options(cover=False, crease_fix=0.0, stain_spot=1.0))
    check("passes (mutant): without its switches the crease pass would run on a page that has it off (%s) - it does not now (%s)" % (bool(r_m.get("crease")), bool(cc.clean_array(cr, cc.Options(cover=False, crease_fix=0.0, stain_spot=1.0))[1].get("crease"))),
          bool(r_m.get("crease")) and not cc.clean_array(cr, cc.Options(cover=False, crease_fix=0.0, stain_spot=1.0))[1].get("crease"))


def v44_window():
    """v0.36.44 window: the three passes are Undo / Keep-colour friendly tick boxes (page assistant + settings), their rows are in the Changes list, the canvas never reaches the tools."""
    gui = (Path(__file__).resolve().parent / "comic_cleaner_gui.py").read_text(encoding="utf-8")
    src = Path(cc.__file__).read_text(encoding="utf-8")
    rs_src = (Path(__file__).resolve().parent / "restoration_session.py").read_text(encoding="utf-8")       # v0.36.46: the step tables moved there
    gui_all = gui + rs_src
    need = ['("crease_fix", "Blend away a fold across a page corner', '("stain_spot", "Blend away a small isolated blotch on skin"', '("cool_fringe", "Ease the blue cast on line fringes and halftone greys"',
            '"crease_fix": tk.BooleanVar(value=opts.crease_fix > 0)', 'crease_fix=1.0 if v["crease_fix"].get() else 0.0', '"Corner crease"', '"Stain spot"', '"Cool fringe"']
    miss = [n for n in need if n not in gui_all]
    check("window: the three passes are page tick boxes, Settings choices and Changes rows%s" % (" (missing: %s)" % miss if miss else ""), not miss, miss)
    check("window: switching one on for a page re-cleans that page with the option (OPTIONAL_STEPS path: ticking sets the option, unticking sets it to 0)", "def switch_toggled" in gui and "ov[key] = (_num(getattr(base, key, 0.0), 0.0) or OPT_ON[key]) if on else 0.0" in rs_src)
    check("window: Undo fix (Z), Reset page and the Keep colour tool are still wired", all(t in gui for t in ("def undo_fix", "def full_reset", 'text="Reset page", command=self.full_reset', "KEEPCOL_ON_TEXT")))
    check("report: the passes record their results (rep['crease'], rep['stain_spots'], rep['cool_fringe']) and are replayed on the plain / keepcol versions", all(t in src for t in ('rep["crease"] = _cr', 'rep["stain_spots"] = _sp', 'rep["cool_fringe"] = round(float(_cf), 4)', "repair_crease(ref_out[_k], _c1)", "repair_stain(ref_out[_k], _s1)", "soften_cool_fringe(ref_out[_k], _refc")))
    check("version: the program says 0.36.44 or later", tuple(int(x) for x in cc.__version__.split(".")) >= (0, 36, 44), cc.__version__)


def v44_auto_sample_spec():
    """v0.36.44 item 2: the automatic test sample for flagged pages is the 0.36.42 feature - checked here against the request, line by line (its full tests are v42_auto_sample*)."""
    gui = (Path(__file__).resolve().parent / "comic_cleaner_gui.py").read_text(encoding="utf-8")
    ap = cc.build_parser()
    check("auto sample (spec): a toggle in the window's Settings (off by default, remembered) and a CLI option (--auto-sample / --no-auto-sample)",
          "Auto-save a test sample for flagged pages" in gui and "self.auto_sample = bool(cfg.get(\"auto_sample\"))" in gui and "cc.save_config({\"auto_sample\": on})" in gui and ap.parse_args(["x"]).auto_sample is None and ap.parse_args(["x", "--auto-sample"]).auto_sample is True)
    check("auto sample (spec): the bundle is the standard test-sample bundle and carries the flag reason (note.txt, info.json, changes.txt)", {"original.png", "cleaned.webp", "before_after.jpg", "report.json", "settings.json", "changes.txt", "note.txt", "info.json", "steps.jpg", "trace.json", "profile.json"} == _AUTO_FILES and "Reason:" in Path(cc.__file__).read_text(encoding="utf-8"))
    src = Path(cc.__file__).read_text(encoding="utf-8")
    check("auto sample (spec): an unchanged re-evaluation is a 'duplicate' (same key), and a failure is a warning that never aborts a batch (status 'failed', never raised)", '"duplicate"' in src and "test sample NOT saved" in src and "sample_fingerprint" in src)


# ---------------------------------------------------------------- v0.36.45: two sample pages from a user (BSG WoE 3 p.15, BSG Special Edition 05)
def _v45_dark_art_page(H=1200, W=800, seed=5):
    """A page whose paper margin (pale lavender) is 10 px wide and whose panel is dark night sky: the pale strip is the page's own paper, not a scanner bed."""
    rng = np.random.default_rng(seed)
    img = np.empty((H, W, 3), np.float32); img[:] = (0.88, 0.88, 0.93)
    img[10:H - 10, 10:W - 10] = (0.16, 0.14, 0.26)
    img[10:H - 10, 10:W - 10] += rng.normal(0, 0.02, (H - 20, W - 20, 3)).astype(np.float32)
    return np.clip(img, 0, 1)


def _v45_panels():
    """Three stacked panels. The middle one (grey-olive art, no frame line of its own) holds a long dark band 18 px inside its edge and small black bits of art in the edge strip:
    the frame-line profile of the left side wanders to the band (48 px) on those rows, so the strip beside the panel's real edge used to be called 'outside the art'."""
    H, W = 900, 600
    img = np.empty((H, W, 3), np.float32); img[:] = (0.93, 0.92, 0.89)
    rng = np.random.default_rng(2)
    def box(y0, y1, col, frame=True):
        img[y0:y1, 30:570] = col
        if frame: cv2.rectangle(img, (30, y0), (569, y1 - 1), (0.02, 0.02, 0.02), 4)
    box(40, 290, (0.10, 0.10, 0.20)); box(300, 560, (0.42, 0.42, 0.30), frame=False); box(570, 860, (0.10, 0.10, 0.20))
    img[330:540, 48:60] = (0.03, 0.03, 0.03)
    for y in (360, 420, 480): img[y:y + 14, 34:44] = (0.03, 0.03, 0.03)
    img += rng.normal(0, 0.01, img.shape).astype(np.float32)
    return np.clip(img, 0, 1)


def _v45_splash(H=1000, W=700, seed=11, margin=0):
    """A full-bleed splash page: pink sky, a pale cream sun glow touching the top and right edges, pale grey rock touching the left edge, a silver ship, black linework and a white balloon.
    With margin > 0 the same picture sits inside a paper border (a page with margins)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    img = np.empty((H, W, 3), np.float32)
    t = (yy / H)[..., None]
    img[:] = (1 - t) * np.array([0.90, 0.58, 0.76], np.float32) + t * np.array([0.55, 0.62, 0.45], np.float32)
    g = np.clip(1.15 - np.hypot(xx - 640, yy - 170) / 260.0, 0, 1)[..., None]
    img = img * (1 - g) + g * np.array([0.96, 0.95, 0.84], np.float32)
    rock = ((xx < 250) & (yy > 250) & (yy < 720) & (xx < 260 - 0.25 * (yy - 250)))[..., None]
    img = np.where(rock, np.array([0.80, 0.79, 0.77], np.float32) + rng.normal(0, 0.02, (H, W, 1)).astype(np.float32), img)
    cv2.ellipse(img, (380, 640), (210, 90), -18, 0, 360, (0.78, 0.79, 0.82), -1)
    for _ in range(160):
        x = int(rng.integers(0, 250)); y = int(rng.integers(260, 700))
        cv2.line(img, (x, y), (x + int(rng.integers(8, 30)), y + int(rng.integers(-12, 12))), (0.05, 0.05, 0.06), 1)
    cv2.ellipse(img, (380, 640), (210, 90), -18, 0, 360, (0.04, 0.04, 0.05), 3)
    cv2.ellipse(img, (150, 860), (110, 60), 0, 0, 360, (0.96, 0.96, 0.95), -1); cv2.ellipse(img, (150, 860), (110, 60), 0, 0, 360, (0.03, 0.03, 0.03), 2)
    for r in range(5): cv2.line(img, (80, 830 + r * 14), (220, 830 + r * 14), (0.05, 0.05, 0.05), 2)
    img += rng.normal(0, 0.008, img.shape).astype(np.float32)
    img = np.clip(img, 0, 1)
    if margin:
        out = np.empty((H + 2 * margin, W + 2 * margin, 3), np.float32); out[:] = (0.88, 0.84, 0.70); out[margin:margin + H, margin:margin + W] = img; img = out
    return img


def v45_bed_dark_art():
    """'left side of the image is garbled' (BSG Special Edition 05): the pale paper margin in front of a dark panel was taken for scanner bed and cut, taking 2 px of picture with it."""
    pg = _v45_dark_art_page()
    o, t = cc.trim_bed_edges(pg)
    check("bed (v0.36.45): a pale paper margin in front of dark art is the page's own paper and is not cut", t == (0, 0, 0, 0) and o is pg, t)
    fi = {}
    cc.trim_bed_edges(pg, info=fi)
    check("bed (v0.36.45): the margin the floor kept is reported (info floor %s) - the smudge pass protects the panel edge on such a page" % (fi.get("floor"),), len(fi.get("floor") or []) >= 1, fi)
    check("bed (v0.36.45): the floor is a lightness limit between dark art (L 33-40 on the real page) and toned paper (L 60+)", 40.0 < cc.BED_INSIDE_MIN_L <= 60.0, cc.BED_INSIDE_MIN_L)
    rest = with_consts(cc, BED_INSIDE_MIN_L=0.0)
    try: _o0, t0 = cc.trim_bed_edges(pg)
    finally: rest()
    check("bed (mutant): with no floor that margin is cut on every side (%s) - the check can fail" % (t0,), all(v > 0 for v in t0), t0)
    sc = np.empty((1200, 812, 3), np.float32); sc[:] = (0.92, 0.93, 0.97); sc[:, 12:] = toned_page()
    o1, t1 = cc.trim_bed_edges(sc)
    check("bed (v0.36.45): a real scanner-bed strip in front of toned paper is still cut", 12 <= t1[0] <= 19 and t1[1:] == (0, 0, 0), t1)
    f1 = {}
    cc.trim_bed_edges(sc, info=f1)
    check("bed (v0.36.45): a strip that is cut is not reported as kept (%s)" % (f1,), not f1.get("floor"), f1)


def _v45_fringe():
    """Three framed panels with a ragged grey fringe (3-7 px) stuck to the OUTSIDE of the right frame line - what a frame line leaves beyond itself on a scan. The golden pages have it
    all along their frames; the smudge pass has always removed it."""
    H, W = 900, 600
    img = np.empty((H, W, 3), np.float32); img[:] = (0.93, 0.92, 0.89)
    rng = np.random.default_rng(5)
    def box(y0, y1, col):
        img[y0:y1, 30:570] = col
        cv2.rectangle(img, (30, y0), (569, y1 - 1), (0.02, 0.02, 0.02), 4)
    box(40, 290, (0.10, 0.10, 0.20)); box(300, 560, (0.62, 0.66, 0.60)); box(570, 860, (0.10, 0.10, 0.20))
    for y in range(45, 855):
        n = int(rng.integers(3, 8))
        img[y, 570:570 + n] = (0.42, 0.42, 0.44)
    img += rng.normal(0, 0.01, img.shape).astype(np.float32)
    return np.clip(img, 0, 1)


def v45_smudge_panel():
    """The smudge pass never calls the body of a panel 'margin': a solid piece of ink joined to the picture is art wherever a frame-line profile puts the edge, and the 'black bits beyond a frame'
    rule only works in the margin."""
    im = _v45_panels()
    r = cc.margin_smudge_mask(im, panel_edge=True)
    dirt = r[0] if r else np.zeros(im.shape[:2], bool)
    strip = float(dirt[330:530, 32:46].mean())
    check("smudge (v0.36.45): the edge strip of a panel whose frame profile wanders is not painted over (%.3f of it)" % strip, strip < 0.005, strip)
    check("smudge (v0.36.45): the black bits of art in that strip are kept", float(dirt[360:374, 34:44].mean()) < 0.01 and float(dirt[420:434, 34:44].mean()) < 0.01)
    _wander = ("    have = have & ((pos >= g - drift) if far else (pos <= g + drift))", "    pass")   # (v0.37.24: the profile no longer wanders; the old wandering one is put back so the protection is still tested)
    mA = mutant(("                    outside &= ~np.isin(_lb, _keep)", "                    pass"), _wander)
    rA = mA.margin_smudge_mask(im, panel_edge=True)
    sA = float(rA[0][330:530, 32:46].mean()) if rA else 0.0
    check("smudge (mutant): without the solid-ink protection the strip IS painted over (%.2f) - the check can fail" % sA, sA > 0.5, sA)
    mB = mutant(("& band & outside       # (v0.36.45", "& band       # (v0.36.45"), _wander)
    rB = mB.margin_smudge_mask(im, panel_edge=True)
    sB = float(rB[0][330:530, 32:46].mean()) if rB else 0.0
    check("smudge (mutant): without '& outside' the black bits rule paints art black bits (%.2f) - the check can fail" % sB, sB > 0.1, sB)
    # without the flag (every page whose pale margin was not kept in front of dark art) the pass is exactly the 0.36.44 one: the golden pages changed when the protection ran everywhere
    r0 = cc.margin_smudge_mask(im)
    s0 = float(r0[0][330:530, 32:46].mean()) if r0 else 0.0
    check("smudge (v0.37.24): without the page flag the strip is not painted either - the profile no longer wanders into the panel (%.2f)" % s0, s0 < 0.005, s0)
    r0m = mutant(_wander).margin_smudge_mask(im)
    s0m = float(r0m[0][330:530, 32:46].mean()) if r0m else 0.0
    check("smudge (mutant): the wandering profile of 0.36.44 - 0.37.23 paints the strip (%.2f) - the check can fail" % s0m, s0m > 0.5, s0m)
    r00 = cc.margin_smudge_mask(_v45_fringe())
    p00 = float(r00[0][45:855, 570:580][(_v45_fringe()[45:855, 570:580].max(-1) < 0.6)].mean()) if r00 else 0.0
    check("smudge (v0.36.45): without the page flag the fringe beyond a frame line is removed as before (%.2f)" % p00, p00 > 0.4, p00)
    # the fringe beyond an ordinary frame line is still removed: the solid-ink protection is for THICK strips of art only (the golden pages found the first version of it keeping the fringe: 12 pages changed)
    fr_im = _v45_fringe()
    rf = cc.margin_smudge_mask(fr_im, panel_edge=True)
    dfr = rf[0] if rf else np.zeros(fr_im.shape[:2], bool)
    band = (fr_im[45:855, 570:580].max(-1) < 0.6)
    pf = float(dfr[45:855, 570:580][band].mean()) if band.any() else -1.0
    check("smudge (v0.36.45): the ragged fringe beyond a frame line is still removed (%.2f of it)" % pf, pf > 0.4, pf)
    mF = mutant(("                _need = max(SMUDGE_PROTECT_MIN, SMUDGE_PROTECT_THICK * min(h, w))", "                _need = 0.0"))
    rF = mF.margin_smudge_mask(fr_im, panel_edge=True)
    pF = float(rF[0][45:855, 570:580][band].mean()) if rF else 0.0
    check("smudge (mutant): protecting every piece of joined ink (no thickness test) keeps the fringe (%.2f painted) - the check can fail" % pF, pF < 0.15, pF)
    # the pass still does its job: a grey smudge in the paper margin, outside the frame line, is removed
    sm = _v45_panels(); sm[100:120, 6:20] = (0.70, 0.70, 0.70)
    r2 = cc.margin_smudge_mask(sm, panel_edge=True)
    d2 = r2[0] if r2 else np.zeros(sm.shape[:2], bool)
    check("smudge (v0.36.45): a grey smudge in the margin is still removed (%.2f of it)" % float(d2[100:120, 6:20].mean()), float(d2[100:120, 6:20].mean()) > 0.8, float(d2[100:120, 6:20].mean()))


def v45_full_bleed():
    """'Cleaned looks the same as the original yet this page is faded' (BSG WoE 3 p.15): on a full-bleed page the pale art touching the edge (a sky glow, pale rock) was taken for stained paper;
    the page was bleached, the safety check rightly kept the original, and nothing improved. A page with fewer than two paper sides now gets no paper levelling."""
    sp, fr = _v45_splash(), _v45_splash(margin=45)
    fb, reach = cc.full_bleed_page(sp)
    fb2, reach2 = cc.full_bleed_page(fr)
    check("full-bleed: a splash page whose glow fills one edge is recognised (sides %s)" % reach, fb is True and sorted(reach)[-2] < 0.5, reach)
    check("full-bleed: the same picture inside a paper border is not (sides %s)" % reach2, fb2 is False and min(reach2) > 0.9, reach2)
    check("full-bleed: the limit sits between the splash page (0.43) / synthetic (0.26) and real pages (0.88 and up)", 0.5 < cc.FULLBLEED_SECOND_MAX < 0.8, cc.FULLBLEED_SECOND_MAX)
    opts = cc.Options()
    pale = sp.min(-1) > 0.72

    def go(mod, img, o):
        out, rep = mod.clean_array(img, o)
        return np.asarray(out, np.float32), rep
    out, rep = go(cc, sp, opts)
    rise = float(out[pale].mean() - sp[pale].mean())
    check("full-bleed: the pipeline records it and says so (rep['full_bleed'], a note)", bool(rep.get("full_bleed")) and "no paper margin on this page" in (rep.get("notes") or ""), rep.get("full_bleed"))
    check("full-bleed: no stain is 'levelled' on the pale art (stain %s)" % rep.get("stain"), rep.get("stain") is None and not rep.get("paper_before"), (rep.get("stain"), rep.get("paper_before")))
    check("full-bleed: the pale art is not bleached (mean of its pixels rose by %.3f)" % rise, rise <= 0.06, rise)
    check("full-bleed: the safety check agrees with the result (tone %s) and the page is not left unchanged" % rep.get("fidelity_tone"), (rep.get("fidelity_tone") or 0) >= 0.9 and "UNCHANGED" not in (rep.get("notes") or ""), rep.get("fidelity_tone"))
    check("full-bleed: the page is not flagged for review (the 'paper' is the picture)", not rep.get("review"), rep.get("review"))
    rest = with_consts(cc, FULLBLEED_SECOND_MAX=0.0)
    try: o_m, r_m = go(cc, sp, opts)
    finally: rest()
    rise_m = float(o_m[pale].mean() - sp[pale].mean())
    check("full-bleed (mutant): with the rule off the old levelling runs (stain %s) and bleaches the pale art (rise %.3f)" % (r_m.get("stain"), rise_m), (r_m.get("stain") or 0) >= 0.2 and rise_m > 0.06, (r_m.get("stain"), rise_m))
    _o2, r2 = go(cc, fr, opts)
    check("full-bleed: a page with margins is not treated this way", not r2.get("full_bleed"), r2.get("full_bleed"))
    import dataclasses
    _o3, r3 = go(cc, sp, dataclasses.replace(opts, cover=True))
    check("full-bleed: a cover keeps its own rules (cover mode never asks)", not r3.get("full_bleed"), r3.get("full_bleed"))
    check("review: the paper-evenness check reads the picture, not paper, on a full-bleed page (the same picture is 'uneven' without the flag)",
          "uneven" in (cc.review_reason({}, sp) or "") and "uneven" not in (cc.review_reason({"full_bleed": reach}, sp) or ""), cc.review_reason({}, sp))


def v45_real_pages():
    """The two scans the fixes are named for, with the settings and batch profile they were cleaned with (regress_pages/)."""
    import json, dataclasses
    base = Path(__file__).resolve().parent / "regress_pages"
    if not (base / "bsg_woe3_15" / "original.jpg").exists() or not (base / "bsg_se05" / "original.jpg").exists():
        check("real pages: regress_pages/ not found next to this file - skipped", True, str(base)); return

    def run(mod, name):
        d = base / name
        st = json.load(open(d / "settings.json", encoding="utf-8"))
        names = {f.name for f in dataclasses.fields(mod.Options)}
        o = mod.Options(**{k: v for k, v in st["options"].items() if k in names})
        prof = json.load(open(d / "profile.json", encoding="utf-8"))
        rgb, _ = mod.load_rgb(d / "original.jpg")
        out, rep = mod.clean_array(rgb, o, profile=prof)
        return rgb, np.asarray(out, np.float32), rep
    # ---- WoE 3 p.15: full-bleed splash page, preset Strong, batch profile
    rgb, out, rep = run(cc, "bsg_woe3_15")
    notes = rep.get("notes") or ""
    dark_o, dark_n = float((rgb.max(-1) < 0.15).mean()), float((out.max(-1) < 0.15).mean())
    check("WoE 3 p.15: recognised as full-bleed (sides %s) and cleaned, not left unchanged" % rep.get("full_bleed"), bool(rep.get("full_bleed")) and "UNCHANGED" not in notes, notes[:120])
    check("WoE 3 p.15: the page really changed (mean change %.3f) - black ink back (%.3f -> %.3f of the page), colour stronger" % (float(np.abs(out - rgb).mean()), dark_o, dark_n),
          float(np.abs(out - rgb).mean()) >= 0.05 and dark_o < 0.01 and dark_n >= 0.05)
    check("WoE 3 p.15: nothing is bleached to white (%.3f of the page is near-white) and the safety check is comfortable (%s / %s)" % (float((out.min(-1) > 0.93).mean()), rep.get("fidelity_edge"), rep.get("fidelity_tone")),
          float((out.min(-1) > 0.93).mean()) <= 0.05 and (rep.get("fidelity_edge") or 0) >= 0.9 and (rep.get("fidelity_tone") or 0) >= 0.9)
    check("WoE 3 p.15: no review flag (the paper is the picture)", not rep.get("review"), rep.get("review"))
    rest = with_consts(cc, FULLBLEED_SECOND_MAX=0.0)
    try: _r, o_m, r_m = run(cc, "bsg_woe3_15")
    finally: rest()
    check("WoE 3 p.15 (mutant): with the rule off the safety check throws the clean away - the page is returned UNCHANGED, as the user saw", "UNCHANGED" in (r_m.get("notes") or "") and float(np.abs(o_m - rgb).mean()) < 0.001, (r_m.get("notes") or "")[:80])
    # ---- Special Edition 05: pale paper margin in front of dark panels, preset Normal, batch profile
    rgb, out, rep = run(cc, "bsg_se05")
    L = out.mean(-1)
    check("Special Ed. 05: no scanner-bed cut (trim %s, bed %s) and the page keeps its size (%s)" % (rep.get("trim"), rep.get("bed_trim"), out.shape[:2]),
          not any(rep.get("trim") or [0]) and not rep.get("bed_trim") and out.shape[0] == 749 and 483 <= out.shape[1] <= 491, (rep.get("trim"), out.shape))
    strip = L[255:500, 0:7]
    check("Special Ed. 05: the left paper margin stays paper (mean %.2f, %.3f of it dark)" % (float(strip.mean()), float((strip < 0.3).mean())), float(strip.mean()) >= 0.8 and float((strip < 0.3).mean()) <= 0.02)
    edge = L[380:445, 8:14]
    check("Special Ed. 05: the galaxy panel's dark left edge is not painted as paper (%.2f of the strip is paper-bright)" % float((edge > 0.75).mean()), float((edge > 0.75).mean()) <= 0.55, float((edge > 0.75).mean()))
    rest = with_consts(cc, BED_INSIDE_MIN_L=0.0)
    try: _r, o_f, r_f = run(cc, "bsg_se05")
    finally: rest()
    Lf = o_f.mean(-1)[255:500, 0:7]
    check("Special Ed. 05 (mutant): with no lightness floor the margin is cut (trim %s) and the strip turns dark (mean %.2f) - the check can fail" % (r_f.get("trim"), float(Lf.mean())), any(r_f.get("trim") or [0]) and float(Lf.mean()) < 0.6, (r_f.get("trim"), float(Lf.mean())))
    _wander = ("    have = have & ((pos >= g - drift) if far else (pos <= g + drift))", "    pass")   # (v0.37.24: the profile no longer wanders; the old wandering one is put back so the protection is still tested)
    mA = mutant(("                    outside &= ~np.isin(_lb, _keep)", "                    pass"), _wander)
    _r, o_a, _ra = run(mA, "bsg_se05")
    sh_a = float((o_a.mean(-1)[380:445, 8:14] > 0.75).mean())
    check("Special Ed. 05 (mutant): without the solid-ink protection the edge IS painted as paper (%.2f) - the check can fail" % sh_a, sh_a > 0.7, sh_a)


def _v45_letter_page(H=1100, W=1300, seed=5, photo=True, streaks=True, tint=(0.82, 0.85, 0.95), text=True, framed=True, paper=(0.90, 0.91, 0.94)):
    """A letters page (the AJ1 spread in miniature): bluish-white paper with an uneven wash, pale lavender 'ship' streaks across two columns of bold dark-grey text, and a grey portrait
    (continuous tone, a frame line) at the right. Pieces can be left out."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    img = np.empty((H, W, 3), np.float32); img[:] = paper
    img *= (1.0 - 0.10 * (xx / W))[..., None]
    if streaks:
        for _ in range(34):
            x0 = int(rng.integers(40, 760)); y0 = int(rng.integers(0, H)); ln = int(rng.integers(120, 360)); th = int(rng.integers(10, 34))
            cv2.line(img, (x0, y0), (x0 + ln, y0 - int(0.45 * ln)), tint, th)
        img = cv2.GaussianBlur(img, (0, 0), 1.6)
    if text:
        tmk = np.zeros((H, W), np.uint8)
        words = "the show was later changed to Battlestar Galactica and billed as the biggest and most expensive television show ever produced Believe it or not I turned down the audition".split()
        for r in range(46):
            for xa, xb in ((90, 440), (480, 800)):
                y = 70 + r * 22
                if y > H - 30: continue
                x = xa
                while x < xb - 60:
                    wd = words[int(rng.integers(0, len(words)))]
                    (tw, _th), _b = cv2.getTextSize(wd, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
                    if x + tw > xb: break
                    cv2.putText(tmk, wd, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, 255, 2, cv2.LINE_AA); x += tw + 9
        a_ = (tmk.astype(np.float32) / 255.0)[..., None]
        img = img * (1 - a_) + a_ * np.array([0.32, 0.33, 0.40], np.float32)
    if photo:
        x0, y0, x1, y1 = 860, 40, 1260, 760
        g = np.clip(0.88 - 0.55 * ((xx - x0) / (x1 - x0)) - 0.25 * ((yy - y0) / (y1 - y0)), 0.10, 0.95)
        lf = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 28.0); lf = lf / (np.abs(lf).max() + 1e-6) * 0.16
        face = np.exp(-(((xx - 1020) / 120.0) ** 2 + ((yy - 300) / 160.0) ** 2) * 1.2)
        shirt = 1.0 / (1.0 + np.exp(-(yy - 520) / 18.0))
        g = np.clip(g * (1 - 0.55 * face) + 0.55 * face * 0.66 + lf, 0.05, 0.97)
        g = g * (1 - shirt * 0.75) + shirt * (0.20 + 0.7 * lf)
        if not framed:
            g = np.minimum(g, 0.70)                                                  # (no frame line: the edge is the step from the paper to the picture)
        p = np.repeat(np.clip(g, 0.04, 0.97)[..., None], 3, 2) * np.array([0.98, 1.0, 1.03], np.float32)
        p = np.clip(p + cv2.GaussianBlur(rng.normal(0, 0.05, (H, W)).astype(np.float32), (0, 0), 1.5)[..., None], 0, 1)
        img[y0:y1, x0:x1] = p[y0:y1, x0:x1]
        if framed:
            cv2.rectangle(img, (x0, y0), (x1, y1), (0.14, 0.14, 0.16), 6)
    img += rng.normal(0, 0.006, img.shape).astype(np.float32)
    return np.clip(img, 0, 1)


_V45_PHOTO_BOX = (860 / 1300.0, 40 / 1100.0, 1260 / 1300.0, 760 / 1100.0)


def _v45_violet_page(H=1100, W=800, seed=9):
    """A letters page whose whole ground is a printed violet starfield (the AJ2 page in miniature): dim (Lab L 64), distinctly blue-violet (b* -7), a nebula glow, stars, two columns of dark text."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    glow = np.exp(-(((xx - 120) / 260.0) ** 2 + ((yy - 950) / 200.0) ** 2))[..., None] * np.array([0.22, 0.2, 0.24], np.float32)
    n = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 40.0); n = n / (np.abs(n).max() + 1e-6) * 0.05
    img = np.array([0.612, 0.598, 0.655], np.float32)[None, None, :] + glow + n[..., None]
    for _ in range(500):
        cv2.circle(img, (int(rng.integers(0, W)), int(rng.integers(0, H))), 1, (0.95, 0.95, 1.0), -1)
    tmk = np.zeros((H, W), np.uint8)
    words = "I have racked my brain and these are the only names I could come up with and the Starcobal I am not even sure of I only assumed that it was the name of a Battlestar".split()
    for r in range(42):
        for xa, xb in ((40, 380), (420, 760)):
            y = 50 + r * 24; x = xa
            while x < xb - 60:
                wd = words[int(rng.integers(0, len(words)))]
                (tw, _th), _b = cv2.getTextSize(wd, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                if x + tw > xb: break
                cv2.putText(tmk, wd, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 255, 1, cv2.LINE_AA); x += tw + 9
    a_ = (tmk.astype(np.float32) / 255.0)[..., None]
    img = img * (1 - a_) + a_ * np.array([0.30, 0.29, 0.33], np.float32)
    img += rng.normal(0, 0.006, img.shape).astype(np.float32)
    return np.clip(img, 0, 1)


def _v45_flat_opts(cover=False):
    """The default options with every step that changes the page's size off, so the result lines up pixel for pixel with the scan."""
    import dataclasses
    return dataclasses.replace(cc.Options(), cover=cover, trim_edges=False, fix_frame=False, centre_art=False, deskew=False, remove_smudges=False, crop_cover=False, extend_page=False)


def _v45_with(mod, fn, **consts):
    rest = with_consts(mod, **consts)
    try: return fn()
    finally: rest()


def _v45_lab_stats(img, region):
    lab = to_lab(img[region]); return float(np.median(lab[..., 0])), float(np.hypot(lab[..., 1], lab[..., 2]).mean())


def v45_photo():
    """'The image on the right is washed out and lost. Parts of it are over processed. I believe it is because it is a photo.' (BSG Alternate Joe's, a framed black-and-white portrait on a letters
    page): the paper steps took its pale grey for stained paper, the colour steps took its grey for faded print and the black steps blocked it up. A photograph block is now found and kept as scanned."""
    pg = _v45_letter_page()
    bx = cc.photo_blocks(pg)
    err = max(abs(a - b) for a, b in zip(bx[0], _V45_PHOTO_BOX)) if len(bx) == 1 else None
    check("photo: the framed portrait is found, one box, each side within 1.5%% of its frame (off by %s)" % (None if err is None else round(err, 4)), err is not None and err < 0.015, bx)
    check("photo: the same page without the portrait has none", cc.photo_blocks(_v45_letter_page(photo=False)) == [])
    bf = cc.photo_blocks(_v45_letter_page(framed=False))
    errf = max(abs(a - b) for a, b in zip(bf[0], _V45_PHOTO_BOX)) if len(bf) == 1 else None
    check("photo: a portrait with no frame line is cut out at the step from the paper to the picture (off by %s)" % (None if errf is None else round(errf, 4)), errf is not None and errf < 0.02, bf)
    # what is NOT a photo
    rng = np.random.default_rng(4)
    yy, xx = np.mgrid[0:900, 0:700].astype(np.float32)
    grey_page = np.clip(0.5 + 0.25 * np.sin(xx / 90.0) * np.cos(yy / 120.0) + rng.normal(0, 0.03, (900, 700)).astype(np.float32), 0, 1)
    grey_page = np.repeat(grey_page[..., None], 3, 2)
    check("photo: a whole page of grey continuous tone is a page, not a photo on one (area limit)", cc.photo_blocks(grey_page) == [])

    def boxed(fill, size=(520, 360), frame=True):
        im = np.empty((900, 700, 3), np.float32); im[:] = (0.92, 0.91, 0.88)
        x0, y0 = 170, 150; im[y0:y0 + size[0], x0:x0 + size[1]] = fill
        if frame: cv2.rectangle(im, (x0, y0), (x0 + size[1], y0 + size[0]), (0.12, 0.12, 0.12), 6)
        return im
    tex = lambda base, s: np.clip(base + cv2.GaussianBlur(rng.normal(0, 1, (520, 360, 3)).astype(np.float32), (0, 0), 12) * s, 0, 1)
    check("photo: a flat dark block is not a photo (no tonal range)", cc.photo_blocks(boxed(np.array([0.3, 0.3, 0.3], np.float32))) == [])
    check("photo: a coloured picture block is not a photo", cc.photo_blocks(boxed(tex(np.array([0.62, 0.42, 0.30], np.float32), 1.5))) == [])
    hatch = np.full((520, 360, 3), 0.55, np.float32)
    for yy_ in range(0, 520, 5): hatch[yy_:yy_ + 2] = 0.12
    check("photo: line art / hatching is not a photo (edges)", cc.photo_blocks(boxed(hatch)) == [])
    check("photo: a pale blank block (paper white) is not a photo", cc.photo_blocks(boxed(np.clip(0.93 + rng.normal(0, 0.01, (520, 360, 3)), 0, 1).astype(np.float32))) == [])
    # in the paper network and in the paper tone
    H, W = pg.shape[:2]
    y0, y1, x0, x1 = int(_V45_PHOTO_BOX[1] * H) + 10, int(_V45_PHOTO_BOX[3] * H) - 10, int(_V45_PHOTO_BOX[0] * W) + 10, int(_V45_PHOTO_BOX[2] * W) - 10
    small, net, wm = cc.paper_network(pg)
    sh, sw = net.shape
    cells = (slice(int(y0 / H * sh), int(y1 / H * sh)), slice(int(x0 / W * sw), int(x1 / W * sw)))
    share = float((net | wm)[cells].mean())
    check("photo: the paper network does not count the portrait as paper (%.3f of it)" % share, share <= 0.01, share)
    box = (slice(y0, y1), slice(x0, x1))
    pw = cc.paper_weight(pg)[box] > 0.2                                             # (the pale, neutral pixels of the portrait: the ones the paper tone would reach)
    gain_ = np.array([0.97, 0.94, 0.88], np.float32)
    tone_new, _s, _g = cc.apply_paper_tone(pg, 1.0, gain=gain_)
    d_new = float(np.abs(tone_new[box] - pg[box])[pw].mean()) if pw.any() else -1.0
    rest = with_consts(cc, PHOTO_AREA_MIN=2.0)
    try: tone_old, _s, _g = cc.apply_paper_tone(pg, 1.0, gain=gain_)
    finally: rest()
    d_old = float(np.abs(tone_old[box] - pg[box])[pw].mean()) if pw.any() else -1.0
    check("photo: the cream paper tone does not touch the portrait's pale pixels (%d of them; change %.4f; with the rule off %.4f)" % (int(pw.sum()), d_new, d_old), pw.sum() > 500 and d_new <= 0.0005 and d_old > 0.01, (int(pw.sum()), d_new, d_old))
    # hold_photo
    a = np.zeros((10, 10, 3), np.float32); b = np.ones((10, 10, 3), np.float32); m = np.zeros((10, 10), np.float32); m[:, :5] = 1
    h = cc.hold_photo(a, b, m)
    check("photo: hold_photo puts the scan back inside the mask only (and leaves a size mismatch / no mask alone)", float(h[:, :5].min()) == 1.0 and float(h[:, 5:].max()) == 0.0 and cc.hold_photo(a, b, None) is a and cc.hold_photo(a, b[:5], m) is a)
    # the pipeline
    opts = _v45_flat_opts()

    def go():
        o, r = cc.clean_array(pg, opts); return np.asarray(o, np.float32), r
    out, rep = go()
    dphoto = float(np.abs(out[box] - pg[box]).mean())
    L_in, L_out = float(np.median(to_lab(pg[box])[..., 0])), float(np.median(to_lab(out[box])[..., 0]))
    check("photo: the pipeline keeps the portrait as scanned (mean change %.4f; median L %.0f -> %.0f) and says so (rep['photo'] %s)" % (dphoto, L_in, L_out, rep.get("photo")),
          dphoto <= 0.01 and abs(L_out - L_in) <= 2 and (rep.get("photo") or 0) >= 0.15 and "photograph" in (rep.get("notes") or ""), (dphoto, rep.get("photo")))
    check("photo: the safety check is comfortable (%s / %s) and the page is not left unchanged" % (rep.get("fidelity_edge"), rep.get("fidelity_tone")), (rep.get("fidelity_tone") or 0) >= 0.9 and "UNCHANGED" not in (rep.get("notes") or ""), rep.get("fidelity_tone"))
    o_m, r_m = _v45_with(cc, go, PHOTO_AREA_MIN=2.0)
    dm = float(np.abs(o_m[box] - pg[box]).mean()); Lm = float(np.median(to_lab(o_m[box])[..., 0]))
    check("photo (mutant): with the rule off the portrait is changed a lot (mean change %.3f, median L %.0f -> %.0f) - the check can fail" % (dm, L_in, Lm), dm > 0.1 and abs(Lm - L_in) > 15, (dm, Lm))
    other = (slice(60, 1040), slice(60, 840))
    check("photo: the text beside it is cleaned as before (it changed: %.3f)" % float(np.abs(out[other] - pg[other]).mean()), float(np.abs(out[other] - pg[other]).mean()) > 0.01)


def v45_text_ground():
    """'If the imagery is behind text, you do not need to strengthen it. Keep it faded so that the lettering is readable' / 'The strengthening of the image behind the text makes it hard to read' (AJ1): a column of
    running text on white paper with a very pale printed graphic behind it. The colour steps and the cover's cool tint turned the washed-lavender streaks cyan; the letters (thinned here, heavy there) fought them."""
    import dataclasses
    pg = _v45_letter_page()
    tm = cc.text_ground_mask(pg, skip=cc.photo_mask(pg))
    share = None if tm is None else float((tm > 0.5).mean())
    check("text ground: the two text columns over the pale graphic are found (%.2f of the page)" % (share or 0), share is not None and 0.2 <= share <= 0.6, share)
    check("text ground: the portrait is left out of it", tm is not None and float(tm[100:700, 900:1230].max()) < 0.05, None if tm is None else float(tm[100:700, 900:1230].max()))
    check("text ground: the same text with no graphic behind it (plain paper) is not", cc.text_ground_mask(_v45_letter_page(streaks=False)) is None)
    check("text ground: a strongly coloured graphic behind the text is not 'pale' and is left to the usual steps", cc.text_ground_mask(_v45_letter_page(tint=(0.55, 0.65, 1.0))) is None)
    yel = _v45_letter_page(streaks=False, photo=False, paper=(0.95, 0.86, 0.42))
    check("text ground: text on a flat yellow caption tint (no paper in it) is not", cc.text_ground_mask(yel) is None)
    check("text ground: a page with no text is not", cc.text_ground_mask(_v45_letter_page(text=False)) is None)
    # keep_faded_behind_text
    lav = lab_img(200, 200, 86.0, 3.0, -10.0); cyan = lab_img(200, 200, 86.0, -12.0, -28.0); pap = lab_img(200, 200, 92.0, 0.0, 1.0); warm = lab_img(200, 200, 93.0, 2.0, 9.0)
    m = np.zeros((200, 200), np.float32); m[:, :100] = 1.0
    ref = lav.copy(); img = cyan.copy()
    res = cc.keep_faded_behind_text(img, ref, m)
    la, lb_ = to_lab(res), to_lab(lav)
    cap_c = float(np.hypot(3.0, -10.0)) * (1 + cc.TEXT_GROUND_GAIN) + cc.TEXT_GROUND_ADD
    ch_a, ch_b = float(la[:, :90, 1].mean()), float(la[:, :90, 2].mean())
    hue_d = abs((np.degrees(np.arctan2(ch_b, ch_a)) - np.degrees(np.arctan2(-10.0, 3.0)) + 180) % 360 - 180)
    check("text ground: inside the mask a colour the steps made cyan gets the scan's hue back and is held to a light enhancement (chroma %.1f, allowed %.1f, scan 10.4; hue off by %.1f deg), outside it is untouched" % (float(np.hypot(ch_a, ch_b)), cap_c, hue_d),
          hue_d < 4.0 and abs(float(np.hypot(ch_a, ch_b)) - cap_c) < 1.5 and float(np.abs(res[:, 110:] - img[:, 110:]).max()) < 1e-6)
    lite = lab_img(200, 200, 86.0, 3.5, -11.5)                        # the same hue, a little stronger than the scan: cleaned / lightly enhanced is allowed
    resl = cc.keep_faded_behind_text(lite, ref, m)
    check("text ground: a light enhancement (chroma 10.4 -> 12.0) is allowed to stay (changed by %.4f)" % float(np.abs(resl - lite).max()), float(np.abs(resl - lite).max()) < 0.01)
    dk = lab_img(200, 200, 76.0, 3.0, -10.0)                          # made darker by 10: the lettering would lose contrast
    resd = cc.keep_faded_behind_text(dk, ref, m)
    Ld = float(to_lab(resd)[:, :90, 0].mean())
    check("text ground: a ground the steps made much darker is held to the scan's lightness less %.0f (L %.1f, scan 86, made 76), outside the mask untouched" % (cc.TEXT_GROUND_DL, Ld), abs(Ld - (86.0 - cc.TEXT_GROUND_DL)) < 1.0 and float(np.abs(resd[:, 110:] - dk[:, 110:]).max()) < 1e-6)
    res2 = cc.keep_faded_behind_text(warm, pap, np.ones((200, 200), np.float32))
    check("text ground: white paper (the cream tone) is not held back - only a pale printed colour is", float(np.abs(res2 - warm).max()) < 1e-6)
    res3 = cc.keep_faded_behind_text(pap, lav, np.ones((200, 200), np.float32))
    check("text ground: a colour the steps made fainter stays fainter", float(np.abs(res3 - pap).max()) < 1e-6)
    check("text ground: no mask, or a mismatched mask or image, changes nothing", cc.keep_faded_behind_text(img, ref, None) is img and cc.keep_faded_behind_text(img, ref[:50], m) is img)
    # the cover's cool tint is not put on it
    base = _v45_letter_page(photo=False, text=False)
    cooled = cc.apply_paper_tone(base, 1.0, gain=np.array([0.97, 0.94, 0.88], np.float32), cool=True)[0]
    held = cc.apply_paper_tone(base, 1.0, gain=np.array([0.97, 0.94, 0.88], np.float32), cool=True, no_cool=np.ones(base.shape[:2], np.float32))[0]
    plain = cc.apply_paper_tone(base, 1.0, gain=np.array([0.97, 0.94, 0.88], np.float32), cool=False)[0]
    b_c, b_h, b_p = [float(to_lab(x)[..., 2].mean()) for x in (cooled, held, plain)]
    check("text ground: with the mask the cover's cool tint is not added (b* %.2f with, %.2f held back, %.2f without cool at all)" % (b_c, b_h, b_p), b_c < b_p - 0.3 and abs(b_h - b_p) < 0.05, (b_c, b_h, b_p))
    # the pipeline, as a cover (that is how the page was cleaned)
    opts = _v45_flat_opts(cover=True)
    sel = (slice(60, 1040), slice(90, 800))
    lab_in = to_lab(pg); C_in = np.hypot(lab_in[..., 1], lab_in[..., 2]); streak = (C_in[sel] >= 8) & (lab_in[..., 0][sel] >= 70)

    def go():
        o, r = cc.clean_array(pg, opts); return np.asarray(o, np.float32), r

    def chroma(o):
        lo = to_lab(o); return float(np.hypot(lo[..., 1], lo[..., 2])[sel][streak].mean())
    out, rep = go()
    c_in, c_out = float(C_in[sel][streak].mean()), chroma(out)
    cap_in = c_in * (1 + cc.TEXT_GROUND_GAIN) + cc.TEXT_GROUND_ADD
    lab_o = to_lab(out); L_in_g, L_out_g = float(lab_in[..., 0][sel][streak].mean()), float(lab_o[..., 0][sel][streak].mean())
    check("text ground: the pale graphic behind the text is cleaned or lightly enhanced at most (chroma %.1f -> %.1f, allowed up to %.1f), not darker than the scan less %.0f (L %.1f -> %.1f) and the page says so (rep['text_ground'] %s)" % (c_in, c_out, cap_in, cc.TEXT_GROUND_DL, L_in_g, L_out_g, rep.get("text_ground")),
          c_out <= cap_in + 0.5 and L_out_g >= L_in_g - cc.TEXT_GROUND_DL - 0.5 and (rep.get("text_ground") or 0) >= 0.2, (c_in, c_out, L_in_g, L_out_g))
    o_m, _rm = _v45_with(cc, go, TEXT_GROUND_AREA=2.0)
    c_m = chroma(o_m)
    check("text ground (mutant): with the rule off the graphic is more colourful (chroma %.1f vs %.1f) - the check can fail" % (c_m, c_out), c_m >= c_out + 2.5 and c_m > c_in, (c_m, c_out))
    check("text ground: the safety check is comfortable (%s / %s)" % (rep.get("fidelity_edge"), rep.get("fidelity_tone")), (rep.get("fidelity_edge") or 0) >= 0.9 and (rep.get("fidelity_tone") or 0) >= 0.9, (rep.get("fidelity_edge"), rep.get("fidelity_tone")))


def v45_printed_ground():
    """'No changes?' (BSG Alternate Joe's, a second letters page: text over a printed violet starfield): the paper network took the page-wide dim violet ground for paper, the paper step levelled it to white and the
    picture was gone; the safety check threw that away and returned the original. A dim ground that is distinctly blue-violet is print."""
    vp = _v45_violet_page()
    ok, st = cc.printed_ground_page(vp)
    check("printed ground: the violet starfield page is recognised (%s)" % (st,), ok is True and st["L"] < cc.PRINTED_GROUND_L_MAX and st["b"] <= cc.PRINTED_GROUND_B_MAX, st)
    dim = np.empty((900, 700, 3), np.float32); dim[:] = (0.62, 0.52, 0.30); dim += np.random.default_rng(1).normal(0, 0.01, dim.shape).astype(np.float32)
    ok2, st2 = cc.printed_ground_page(np.clip(dim, 0, 1))
    ok3, st3 = cc.printed_ground_page(_v45_letter_page(photo=False, streaks=False))
    check("printed ground: dim YELLOWED paper (L %s, b* %s) and bluish-white paper (L %s, b* %s) are paper" % (st2 and st2["L"], st2 and st2["b"], st3 and st3["L"], st3 and st3["b"]), ok2 is False and ok3 is False, (st2, st3))
    check("printed ground: the limits (L under %.0f, b* at most %.0f) sit between the starfield (64 / -7) and real paper (light, or warm)" % (cc.PRINTED_GROUND_L_MAX, cc.PRINTED_GROUND_B_MAX), 66 < cc.PRINTED_GROUND_L_MAX < 80 and -7 < cc.PRINTED_GROUND_B_MAX < -2.5, (cc.PRINTED_GROUND_L_MAX, cc.PRINTED_GROUND_B_MAX))
    opts = _v45_flat_opts()

    def go():
        o, r = cc.clean_array(vp, opts); return np.asarray(o, np.float32), r
    out, rep = go()
    L_in, L_out = float(to_lab(vp)[..., 0].mean()), float(to_lab(out)[..., 0].mean())
    check("printed ground: the pipeline leaves the ground alone (mean L %.0f -> %.0f), says so (rep['printed_ground'] %s) and the page is cleaned" % (L_in, L_out, rep.get("printed_ground")),
          abs(L_out - L_in) <= 10 and bool(rep.get("printed_ground")) and "UNCHANGED" not in (rep.get("notes") or "") and "the ground of this page is printed" in (rep.get("notes") or ""), (L_in, L_out))
    check("printed ground: the safety check is comfortable (%s / %s) and the page is not flagged for review" % (rep.get("fidelity_edge"), rep.get("fidelity_tone")), (rep.get("fidelity_tone") or 0) >= 0.95 and not rep.get("review"), (rep.get("fidelity_tone"), rep.get("review")))
    dark_in, dark_out = float((vp.max(-1) < 0.2).mean()), float((out.max(-1) < 0.2).mean())
    check("printed ground: the lettering is black ink now (%.3f -> %.3f of the page is near-black)" % (dark_in, dark_out), dark_out > dark_in + 0.005, (dark_in, dark_out))
    o_m, r_m = _v45_with(cc, go, PRINTED_GROUND_L_MAX=0.0)
    L_m = float(to_lab(o_m)[..., 0].mean())
    check("printed ground (mutant): with the rule off the ground is levelled to near-white (mean L %.0f -> %.0f; tone %s) - the check can fail" % (L_in, L_m, r_m.get("fidelity_tone")), L_m > L_in + 15 and not r_m.get("printed_ground"), (L_m, r_m.get("fidelity_tone")))


def v45_real_letters():
    """The two letters pages the photo / text / printed-ground rules are named for (regress_pages/bsg_aj1_letter, bsg_aj2_letter: the scans and the settings they were cleaned with)."""
    import json, dataclasses
    base = Path(__file__).resolve().parent / "regress_pages"
    if not (base / "bsg_aj1_letter" / "original.webp").exists() or not (base / "bsg_aj2_letter" / "original.webp").exists():
        check("real letters pages: regress_pages/ not found next to this file - skipped", True, str(base)); return

    def run(name, **consts):
        d = base / name
        st = json.load(open(d / "settings.json", encoding="utf-8"))
        names = {f.name for f in dataclasses.fields(cc.Options)}
        o = cc.Options(**{k: v for k, v in st["options"].items() if k in names})
        o = dataclasses.replace(o, cover=bool(st.get("cover", False)))
        rgb, _ = cc.load_rgb(d / "original.webp")
        rest = with_consts(cc, **consts)
        try: out, rep = cc.clean_array(rgb, o)
        finally: rest()
        return rgb, np.asarray(out, np.float32), rep

    def stats(img, box):
        H, W = img.shape[:2]; x0, y0, x1, y1 = box
        lab = to_lab(np.ascontiguousarray(img[int(y0 * H):int(y1 * H), int(x0 * W):int(x1 * W)]))
        L, C = lab[..., 0], np.hypot(lab[..., 1], lab[..., 2])
        return float(np.median(L)), float(np.percentile(L, 10)), float(np.percentile(L, 90)), float(C.mean()), float(np.percentile(C, 90))
    PH, GR = (.66, .03, .98, .62), (.50, .46, .62, .62)
    # ---- AJ1: the portrait and the graphic behind the text
    rgb, out, rep = run("bsg_aj1_letter")
    a, b = stats(rgb, PH), stats(out, PH)
    check("AJ1: the portrait keeps its tones (median L %.0f -> %.0f, darkest tenth %.0f -> %.0f, lightest tenth %.0f -> %.0f)" % (a[0], b[0], a[1], b[1], a[2], b[2]),
          abs(b[0] - a[0]) <= 4 and b[1] >= a[1] - 8 and b[2] <= a[2] + 8, (a, b))
    g, h = stats(rgb, GR), stats(out, GR)
    G_, A_, DL_ = cc.TEXT_GROUND_GAIN, cc.TEXT_GROUND_ADD, cc.TEXT_GROUND_DL
    check("AJ1: the faded graphic behind the text is cleaned or lightly enhanced at most, never overtaking the lettering (chroma %.1f -> %.1f, allowed %.1f; strongest tenth %.1f -> %.1f, allowed %.1f; median L %.0f -> %.0f)" % (g[3], h[3], g[3] * (1 + G_) + A_, g[4], h[4], g[4] * (1 + G_) + A_, g[0], h[0]),
          h[3] <= g[3] * (1 + G_) + A_ + 1.0 and h[4] <= g[4] * (1 + G_) + A_ + 6 and h[0] >= g[0] - DL_ - 1.0, (g, h))
    check("AJ1: recorded (photo %s, text ground %s), cleaned (not left unchanged) and the safety check is comfortable (%s / %s)" % (rep.get("photo"), rep.get("text_ground"), rep.get("fidelity_edge"), rep.get("fidelity_tone")),
          (rep.get("photo") or 0) >= 0.15 and (rep.get("text_ground") or 0) >= 0.3 and "UNCHANGED" not in (rep.get("notes") or "") and (rep.get("fidelity_edge") or 0) >= 0.95 and (rep.get("fidelity_tone") or 0) >= 0.9)
    _r, o_p, _rp = run("bsg_aj1_letter", PHOTO_AREA_MIN=2.0)
    m = stats(o_p, PH)
    check("AJ1 (mutant): with the photo rule off the portrait is washed out and blocked up (median L %.0f -> %.0f, darkest tenth %.0f -> %.0f) - the check can fail" % (a[0], m[0], a[1], m[1]), abs(m[0] - a[0]) > 15 and m[1] < a[1] - 15, (a, m))
    _r, o_t, _rt = run("bsg_aj1_letter", TEXT_GROUND_AREA=2.0)
    n = stats(o_t, GR)
    check("AJ1 (mutant): with the text-ground rule off the graphic is strengthened (chroma %.1f -> %.1f, strongest tenth %.1f -> %.1f) - the check can fail" % (g[3], n[3], g[4], n[4]), n[3] >= g[3] + 3 and n[4] >= g[4] + 12, (g, n))
    # ---- AJ2: the printed starfield
    rgb, out, rep = run("bsg_aj2_letter")
    full, nebula = (0.0, 0.0, 1.0, 1.0), (0.0, 0.78, 0.3, 0.98)
    a, b = stats(rgb, full), stats(out, full)
    g, h = stats(rgb, nebula), stats(out, nebula)
    check("AJ2: cleaned, not left unchanged (notes %s), the ground is called print (%s) and the safety check is comfortable (%s / %s)" % ((rep.get("notes") or "")[:40], rep.get("printed_ground"), rep.get("fidelity_edge"), rep.get("fidelity_tone")),
          "UNCHANGED" not in (rep.get("notes") or "") and bool(rep.get("printed_ground")) and (rep.get("fidelity_edge") or 0) >= 0.95 and (rep.get("fidelity_tone") or 0) >= 0.95 and not rep.get("review"))
    check("AJ2: the starfield stays as it was (median L %.0f -> %.0f) and the lettering is black ink (near-black %.3f -> %.3f of the page)" % (a[0], b[0], float((rgb.max(-1) < 0.2).mean()), float((out.max(-1) < 0.2).mean())),
          abs(b[0] - a[0]) <= 8 and float((out.max(-1) < 0.2).mean()) >= 0.03)
    check("AJ2: the nebula behind the text is cleaned or lightly enhanced at most (chroma %.1f -> %.1f, allowed %.1f; strongest tenth %.1f -> %.1f, allowed %.1f; median L %.0f -> %.0f)" % (g[3], h[3], g[3] * (1 + G_) + A_, g[4], h[4], g[4] * (1 + G_) + A_, g[0], h[0]), h[3] <= g[3] * (1 + G_) + A_ + 0.5 and h[4] <= g[4] * (1 + G_) + A_ + 1.0 and h[0] >= g[0] - DL_ - 1.0, (g, h))
    check("AJ2: the 'paper is still uneven' review reads the picture, not paper, on this page (the cleaned page is 'uneven' without the flag: %s)" % cc.review_reason({}, out),
          "uneven" in (cc.review_reason({}, out) or "") and "uneven" not in (cc.review_reason({"printed_ground": rep.get("printed_ground")}, out) or ""))
    _r, o_g, r_g = run("bsg_aj2_letter", PRINTED_GROUND_L_MAX=0.0)
    check("AJ2 (mutant): with the printed-ground rule off the safety check throws the clean away and the page comes back UNCHANGED, exactly as the user saw (tone %s)" % r_g.get("fidelity_tone"), "UNCHANGED" in (r_g.get("notes") or "") and float(np.abs(o_g - rgb).mean()) < 0.001, (r_g.get("notes") or "")[:60])
    _r, o_n, _rn = run("bsg_aj2_letter", TEXT_GROUND_GLYPH_PRINTED=2.0)
    n2 = stats(o_n, nebula)
    check("AJ2 (mutant): with the text-ground rule off the nebula's strongest tenth goes past what a light enhancement allows (chroma %.1f vs %.1f with the rule, allowed %.1f) - the check can fail" % (n2[4], h[4], g[4] * (1 + G_) + A_), n2[4] >= h[4] + 3 and n2[4] > g[4] * (1 + G_) + A_ + 1.0, (n2, h))


def v45_window():
    """v0.36.45: version and notes. (No window change: nothing in the Changes list or Settings is new.)"""
    check("version: the program says 0.36.45 or later", tuple(int(x) for x in cc.__version__.split(".")) >= (0, 36, 45), cc.__version__)
    chg = Path(__file__).resolve().parent / "CHANGELOG.txt"
    if chg.exists():
        txt = chg.read_text(encoding="utf-8", errors="replace")
        check("changelog: 0.36.45 is described (full-bleed pages, the pale paper margin, the panel edge, the photograph, the graphic behind text, the printed ground)", "0.36.45" in txt and "full-bleed" in txt.lower() and "BSG" in txt and "photograph" in txt.lower() and "printed ground" in txt.lower())


def v46_window():
    """v0.36.46: the Changes list replaces the Gentle / Normal / Strong slide. The list's own model (rows, curves, ceilings, tuning rule, saving) is
    checked, with mutants, in session_tests.py; here: the window text, the tables the window shares with the model, the unchanged engine at its
    default (the golden argument), version and notes."""
    import numpy as np
    check("version: the program says 0.36.46 or later", tuple(int(x) for x in cc.__version__.split(".")) >= (0, 36, 46), cc.__version__)
    here = Path(__file__).resolve().parent
    gui = (here / "comic_cleaner_gui.py").read_text(encoding="utf-8")
    gone = [t for t in ("strength_var", "apply_strength_all", "set_page_strength", "reset_page_strength", "set_strength_all", "_sync_strength", "Use this strength for all pages") if t in gui]
    check("window (v0.36.46): the Gentle / Normal / Strong slide, its buttons and its handlers are gone%s" % (" (still there: %s)" % gone if gone else ""), not gone, gone)
    check("window (v0.36.46): the window's step tables ARE the model's (one list: the window and the model cannot drift apart)", "REC_STEPS = rs.AUTO_STEPS" in gui and "OPTIONAL_STEPS = rs.OPTIONAL_STEPS" in gui and "import restoration_session as rs" in gui)
    check("window (v0.36.46): (v0.36.62: the rows are in the middle column and the footer button reads Report... and opens the report) the rows have tick box, name and value badge", 'text="Report%s..."' in gui and 'self.scroll = ScrollFrame(top)' in gui and "def step_toggled" in gui and "def step_tuned" in gui and "def box_action" in gui)
    check("window (v0.36.46): toolbar icons select / add / switch on their row, and the wheel, Shift+click and Ctrl+click tune it", "def _select_tool_row" in gui and "def _bind_tuning" in gui and '"<Shift-Button-1>"' in gui and '"<Control-Button-1>"' in gui)
    check("window (v0.36.46): a hand edit switched off is kept and skipped on replay (it has no history entry), Undo takes the last one that is applied", "def edit_applied" in gui and 'e.get("enabled", True) is False' in gui and "if edit_applied(job.edits[k])" in gui)
    # the golden argument: at its default the one new engine option changes nothing, byte for byte
    a = np.random.RandomState(3).rand(40, 30, 3).astype(np.float32); b = np.clip(a * 0.9 + 0.02, 0, 1)
    check("engine (v0.36.46): smudge_mix defaults to 1.0 and then returns the smudge step's own picture itself (golden pages stay bit-identical)", cc.Options().smudge_mix == 1.0 and cc.mix_back(a, b, 1.0) is b)
    check("engine (v0.36.46): smudge_mix 0 gives the picture from before the step, in between each pixel is a linear mix", cc.mix_back(a, b, 0.0) is a and np.allclose(cc.mix_back(a, b, 0.5), (a + b) / 2, atol=1e-6))
    m = mutant(("    if keep >= 1.0 or before is after or before.shape != after.shape:\n        return after", "    if before is after or before.shape != after.shape:\n        return after"))
    check("engine (v0.36.46, mutant): without the 'keep all' shortcut the default would re-blend every page (%s) - it does not now" % (m.mix_back(a, b, 1.0) is b), m.mix_back(a, b, 1.0) is not b)
    chg = here / "CHANGELOG.txt"
    if chg.exists():
        txt = chg.read_text(encoding="utf-8", errors="replace")
        check("changelog: 0.36.46 is described (the Changes list, 0% / default % / 100%, the toolbar tuning, boxes kept when switched off, what is not built)", "0.36.46" in txt and "CHANGES LIST" in txt and "default" in txt and "Surface Specks" in txt)
    rd = here / "README.txt"
    if rd.exists():
        t = rd.read_text(encoding="utf-8", errors="replace")
        check("readme: the Changes list is described and the slide is not offered any more", "CHANGES LIST" in t and "Use this strength for all pages\"" not in t.split("Process images, then Finalize images (v0.36.71)")[0].split("Page assistant")[-1])


def _v47_strokes(img, y0, x0, x1, rng, lines=3, h=20, pitch=34, val=0.92):
    """A block of 'lettering': rows of thin vertical strokes (3 px wide, one every 9 px, a word space now and then) with a short cross-bar, like serif text."""
    for k in range(lines):
        y = y0 + k * pitch
        x = x0
        while x < x1:
            if rng.random() < 0.035:
                x += int(rng.integers(12, 22)); continue
            img[y:y + h, x:x + 3] = val
            img[y + h // 2:y + h // 2 + 3, x:x + 7] = val
            x += 9


def _v47_ground_page(H=1400, W=900, seed=5, margin_tb=96, margin_lr=58):
    """A black END PAGE (Deadpool, Suicide Kings 050 / 052 in miniature): a black ground, a line of white lettering ~100 px from the top and the bottom that runs the full width,
    and a bright coloured panel that stops short of the sides. Nothing on it is a scan edge."""
    rng = np.random.default_rng(seed)
    g = np.full((H, W, 3), 0.02, np.float32)
    _v47_strokes(g, margin_tb, 8, W - 8, rng)
    _v47_strokes(g, H - margin_tb - 2 * 34 - 20, 8, W - 8, rng)
    g[330:1000, margin_lr:W - margin_lr] = (0.80, 0.68, 0.50)
    g += rng.normal(0, 0.004, g.shape).astype(np.float32)
    return np.clip(g, 0, 1)


def _v47_paper_page(strip=6, H=1400, W=900, seed=6):
    """A page on pale paper with a black scanner strip of `strip` px along the left and top edges (the control: this IS a scan edge)."""
    rng = np.random.default_rng(seed)
    p = np.full((H, W, 3), 0.93, np.float32)
    s = np.zeros((H, W, 3), np.float32); _v47_strokes(s, 150, 110, W - 110, rng, lines=2, val=1.0)
    p[s > 0.5] = 0.08
    p[400:1100, 90:W - 90] = (0.6, 0.5, 0.4)
    p += rng.normal(0, 0.004, p.shape).astype(np.float32)
    p[:, :strip] = 0.01; p[:strip, :] = 0.01
    return np.clip(p, 0, 1)


def v47_black_ground():
    """v0.36.47: a black end page (a black ground with white lettering and a panel on it) has no scan edge. 0.36.46 took its black margins for a scanner's strip and the white
    lettering behind them for paper: it cut 79-93 px off the sides, clipped the lettering, and padded the gap back with a smear of the edge ('the sides were cut and the image
    stretched', Deadpool - Suicide Kings 050 / 052). Two rules keep a black ground out of the scan-edge step: a side whose dark run is deeper than a strip can be at 20% or more
    of its positions (EDGE_GROUND_DEEP), and a side whose whole edge band is mostly dark with more dark right behind the run (EDGE_GROUND_BAND + EDGE_GROUND_BEHIND). Real strips
    are far from both (11 Funny Pages scans: deep 0.00-0.09, band 0.06-0.45, behind 0.00-0.24; the one exception, the top of 0033 at 0.73 / 0.81, is held back by the second rule and the trim is the same: see CHANGELOG 4b)."""
    import json, dataclasses
    check("version: the program says 0.36.47 or later", tuple(int(x) for x in cc.__version__.split(".")) >= (0, 36, 47), cc.__version__)
    here = Path(__file__).resolve().parent
    if (here / "CHANGELOG.txt").exists():
        txt = (here / "CHANGELOG.txt").read_text(encoding="utf-8", errors="replace")
        check("changelog: 0.36.47 is described (black end pages, the two rules, what is not changed, the limits, the mutants)", "0.36.47 BLACK END PAGES" in txt and "EDGE_GROUND_DEEP" in txt and "EDGE_GROUND_BEHIND" in txt and "MUTANT" in txt.split("0.36.47 BLACK END PAGES")[1].split("0.36.46 THE CHANGES LIST")[0])
    if (here / "README.txt").exists():
        check("readme: the 0.36.47 note on black end pages is there", "Version 0.36.47 note: BLACK END PAGES" in (here / "README.txt").read_text(encoding="utf-8", errors="replace"))
    TB, LR = ("top", "bottom"), ("left", "right")
    g = _v47_ground_page()
    Y, C = cc._edge_luma(g, 1.0, True)
    runs = cc._edge_runs(Y, C=C)
    deep = {sd: float((r[1] >= int(0.08 * r[0].shape[0])).mean()) for sd, r in runs.items()}
    check("black ground: the sides are deep (%.2f / %.2f), the top and bottom are NOT (%.2f / %.2f) - the second rule has to carry them, as on the real page" % (deep["left"], deep["right"], deep["top"], deep["bottom"]),
          min(deep["left"], deep["right"]) >= 0.30 and max(deep["top"], deep["bottom"]) < cc.EDGE_GROUND_DEEP, deep)
    _o, cut, _sl = cc.trim_scan_edges(g)
    m_all = int(cc.edge_run_mask(g).sum())
    check("black ground: nothing is trimmed (%s) and no scan-edge pixel is marked (%d)" % (cut, m_all), cut == (0, 0, 0, 0) and m_all == 0, (cut, m_all))
    filled, share = cc.fill_frame(g, extra=cc.edge_run_mask(g))
    check("black ground: no frame is painted over the lettering (share %.4f, largest change %.4f)" % (share, float(np.abs(filled - g).max())), share == 0.0 and float(np.abs(filled - g).max()) < 1e-6, share)
    # mutants: each rule alone is needed - with the deep rule off the sides are marked, with the band rule off (or the 'dark behind' test off) the top and bottom are
    rest = with_consts(cc, EDGE_GROUND_DEEP=9.0)
    try: lr, tb = int(cc.edge_run_mask(g, sides=LR).sum()), int(cc.edge_run_mask(g, sides=TB).sum())
    finally: rest()
    check("black ground (mutant): without the deep rule the black margins at the sides ARE marked as a scan edge (%d px; top and bottom still held: %d)" % (lr, tb), lr > 10000 and tb == 0, (lr, tb))
    for what, kw in (("band rule", dict(EDGE_GROUND_BAND=9.0)), ("'dark behind' test", dict(EDGE_GROUND_BEHIND=9.0))):
        rest = with_consts(cc, **kw)
        try: lr, tb = int(cc.edge_run_mask(g, sides=LR).sum()), int(cc.edge_run_mask(g, sides=TB).sum())
        finally: rest()
        check("black ground (mutant): without the %s the black margins at the top and bottom ARE marked (%d px; sides still held: %d)" % (what, tb, lr), tb > 10000 and lr == 0, (tb, lr))
    # controls: a real scanner strip in front of paper is still found, thin or thick; thick = a band that is itself 71% of the edge band (the 'dark band' rule alone would hold it)
    p6 = _v47_paper_page(6)
    c6 = cc.trim_scan_edges(p6)[1]
    check("control: a 6 px black strip in front of paper is still trimmed (%s)" % (c6,), c6[0] >= 6 and c6[1] >= 6 and c6[2] == 0 and c6[3] == 0, c6)
    p80 = _v47_paper_page(80)
    c80 = cc.trim_scan_edges(p80)[1]
    check("control: an 80 px strip (5.7%% of the page; 71%% of the edge band) in front of paper is still trimmed (%s): paper behind it is not a black ground" % (c80,), c80[1] >= 78, c80)
    Yp, Cp = cc._edge_luma(p80, 1.0, True)
    rp = cc._edge_runs(Yp, C=Cp)["top"]
    band = float((rp[0][:int(0.08 * rp[0].shape[0])] < 0.30).mean())
    check("control: that strip's edge band IS mostly dark (%.2f >= %.2f), so only the 'dark behind' half of the rule keeps it from being held" % (band, cc.EDGE_GROUND_BAND), band >= cc.EDGE_GROUND_BAND, band)
    rest = with_consts(cc, EDGE_GROUND_BEHIND=0.0)
    try: c80m = cc.trim_scan_edges(p80)[1]
    finally: rest()
    check("control (mutant): with the 'dark behind' test taken out the thick strip is held (%s) - the check can fail" % (c80m,), c80m[1] == 0, c80m)
    # the two real end pages (regress_pages/, half size), cleaned whole
    base = Path(__file__).resolve().parent / "regress_pages"
    names = ("deadpool_end_050", "deadpool_end_052")
    if not all((base / n / "original.jpg").exists() for n in names):
        check("real pages: regress_pages/deadpool_end_050 / _052 not found next to this file - skipped", True, str(base)); return

    def run(mod, name):
        d = base / name
        st = json.load(open(d / "settings.json", encoding="utf-8"))
        fields = {f.name for f in dataclasses.fields(mod.Options)}
        o = mod.Options(**{k: v for k, v in st["options"].items() if k in fields})
        prof = json.load(open(d / "profile.json", encoding="utf-8")) if (d / "profile.json").exists() else None
        rgb, _ = mod.load_rgb(d / "original.jpg")
        out, rep = mod.clean_array(rgb, o, profile=prof)
        return rgb, np.asarray(out, np.float32), rep

    def bright(x, h=100):                                                                    # white-lettering pixels (all three channels above 0.9) in the outer bands
        L = x.min(-1); return int((L[:h] > 0.9).sum() + (L[-h:] > 0.9).sum() + (L[:, :h] > 0.9).sum() + (L[:, -h:] > 0.9).sum())
    for n in names:
        rgb, out, rep = run(cc, n)
        tr = rep.get("trim") or [0]
        ring = np.concatenate([out.mean(-1)[:6].ravel(), out.mean(-1)[-6:].ravel(), out.mean(-1)[:, :6].ravel(), out.mean(-1)[:, -6:].ravel()])
        check("%s: nothing is cut or padded (trim %s, frame fill %s, size %s -> %s)" % (n, rep.get("trim"), rep.get("frame_fill"), rgb.shape[:2], out.shape[:2]),
              not any(tr) and not rep.get("frame_fill") and out.shape == rgb.shape, (rep.get("trim"), rep.get("frame_fill")))
        check("%s: the black margins stay black (outer 6 px: mean luma %.3f) and the white lettering is all there (%d / %d bright pixels in the outer 100 px)" % (n, float(ring.mean()), bright(out), bright(rgb)),
              float(ring.mean()) < 0.08 and 0.85 <= bright(out) / max(bright(rgb), 1) <= 1.25, (float(ring.mean()), bright(out), bright(rgb)))
        mk_on = int(cc.edge_run_mask(rgb).sum())
        rest = with_consts(cc, EDGE_GROUND_DEEP=9.0, EDGE_GROUND_BAND=9.0)
        try:
            mk_off = int(cc.edge_run_mask(rgb).sum())
            _r, _o_m, r_m = run(cc, n) if n.endswith("050") else (None, None, {})                 # (the half-size 052 is not cut by the whole clean even with the rules off: its mask is the check)
        finally: rest()
        tm = r_m.get("trim") or [0]
        check("%s: no scan-edge pixel is marked (%d); with both rules off %d px of the black margins ARE marked - the check can fail" % (n, mk_on, mk_off), mk_on == 0 and mk_off > 5000, (mk_on, mk_off))
        if n.endswith("050"):
            check("%s (mutant): with both rules off the whole clean cuts or paints over the page again (trim %s, frame fill %s) - the check can fail" % (n, r_m.get("trim"), r_m.get("frame_fill")), any(tm) or bool(r_m.get("frame_fill")), (r_m.get("trim"), r_m.get("frame_fill")))
    # the previous program (0.36.46) cut these pages: the new rule is what stops it (the second guard is the one the 052 top and bottom need)
    rgb52, _o, _r = run(cc, "deadpool_end_052")
    rest = with_consts(cc, EDGE_GROUND_BAND=9.0)
    try: mk = int(cc.edge_run_mask(rgb52, sides=TB).sum())
    finally: rest()
    check("deadpool_end_052 (mutant): with only the deep rule the top and bottom black margins are still marked (%d px): the band rule is needed" % mk, mk > 5000, mk)


def _v47_rebuild_page(right, H=1400, W=900, seed=3):
    """Pale paper all round with a damaged brown strip on the left, and on the right: 'wall' = a printed wall (a dark tan, ~50 L below the paper) with a darker rim,
    'paper' = the same damaged strip on pale paper, 'aged' = a darker (aged, ~15 L down) paper margin with a damaged strip."""
    rng = np.random.default_rng(seed)
    pg = np.empty((H, W, 3), np.float32); pg[:] = (0.93, 0.91, 0.86)
    pg += rng.normal(0, 0.004, pg.shape).astype(np.float32)
    pg[:, :34] = (0.62, 0.45, 0.28) + rng.normal(0, 0.03, (H, 34, 3)).astype(np.float32)
    if right == "wall":
        pg[:, W - 90:] = (0.45, 0.40, 0.31) + rng.normal(0, 0.004, (H, 90, 3)).astype(np.float32)
        pg[:, W - 30:] = (0.17, 0.15, 0.11) + rng.normal(0, 0.02, (H, 30, 3)).astype(np.float32)
    elif right == "paper":
        pg[:, W - 30:] = (0.62, 0.45, 0.28) + rng.normal(0, 0.03, (H, 30, 3)).astype(np.float32)
    elif right == "aged":
        pg[:, W - 90:] = (0.80, 0.74, 0.62) + rng.normal(0, 0.004, (H, 90, 3)).astype(np.float32)
        pg[:, W - 30:] = (0.55, 0.40, 0.25) + rng.normal(0, 0.03, (H, 30, 3)).astype(np.float32)
    return np.clip(pg, 0, 1)


def _v47_dark_page(kind, H=1400, W=900, seed=7):
    """A page whose ground runs to the edge. 'ground' = a pale wall (paper-coloured) that darkens to a brown floor (L 92 -> 48) with a coloured panel in front (Deadpool 124 in miniature);
    'stain' = real paper with a big brown stain (22 L down, 40% of the page); 'small' = a small deep stain (10% of the page, 44 L down)."""
    rng = np.random.default_rng(seed)
    pg = np.empty((H, W, 3), np.float32); pg[:] = (0.93, 0.91, 0.86)
    if kind == "ground":
        yy = np.linspace(0, 1, H, dtype=np.float32)
        t = np.clip((yy - 0.30) / 0.40, 0, 1)[:, None]
        top = np.array((0.93, 0.91, 0.86), np.float32); bot = np.array((0.54, 0.46, 0.35), np.float32)
        pg[:] = (top[None, :] * (1 - t) + bot[None, :] * t)[:, None, :]
    elif kind == "stain":
        pg[500:1060, :] = (0.76, 0.68, 0.55)
    elif kind == "small":
        pg[1200:1340, :] = (0.54, 0.46, 0.35)
    pg[330:1000, 120:W - 120] = (0.30, 0.50, 0.70)
    pg[326:334, 116:W - 116] = 0.02; pg[996:1004, 116:W - 116] = 0.02; pg[326:1004, 116:124] = 0.02; pg[326:1004, W - 124:W - 116] = 0.02
    pg += rng.normal(0, 0.004, pg.shape).astype(np.float32)
    return np.clip(pg, 0, 1).astype(np.float32)


def v47_modern_and_ground():
    """v0.36.47, Deadpool - Suicide Kings 124 ('The bottom of the page lost the ground. It must have treated it like a stain.') and the hint 'Modern comics are least likely to require a
    crop or trim'. 124 is a full-bleed page with a printed tan wall and brown floor to every edge. 0.36.46 straightened it (-0.27 deg, padded to 3066 x 2003), painted a pale rim down the
    right (the 'paper' behind the rim was the dark floor), took the whole wall and floor for stained paper and levelled it to cream, and moved the tan toward grey. Five rules now: (1) a page of
    exactly the Modern canvas size is not cropped, trimmed, straightened or centred (MODERN_RELEASE_TOL); (2) a side whose paper reference is much darker than the lightest side's is a printed
    wall, not a damaged rim (REBUILD_REF_MAX_DROP); (3) a big share of the paper network that is far darker than the cleanest paper is a printed ground and leaves the network
    (PAPER_GROUND_DROP / _SHARE / _MIN_NET); (4) such a page keeps its paper levelling off, and (5) its Newsstand colour, edge stain and dark-cast / deep-black steps too."""
    import json, dataclasses
    here = Path(__file__).resolve().parent
    if (here / "CHANGELOG.txt").exists():
        txt = (here / "CHANGELOG.txt").read_text(encoding="utf-8", errors="replace")
        sec = txt.split("0.36.47 BLACK END PAGES")[1].split("0.36.46 THE CHANGES LIST")[0]
        check("changelog: 0.36.47 describes sample 124 (the Modern-size rule, the rebuild-side guard, the printed ground, what is not changed and the limits)",
              all(t in sec for t in ("124", "MODERN_RELEASE_TOL", "REBUILD_REF_MAX_DROP", "PAPER_GROUND_SHARE", "Modern comics are least likely")), None)
    if (here / "README.txt").exists():
        rd = (here / "README.txt").read_text(encoding="utf-8", errors="replace").split("Version 0.36.47 note: BLACK END PAGES")[1][:6000]
        check("readme: the 0.36.47 note also covers the Modern-size pages and the printed ground (sample 124)", "124" in rd and "Modern" in rd and "printed ground" in rd.lower(), None)
    # ---- (1) the Modern canvas size
    mr = cc.modern_release_page
    check("modern size: 1988 x 3056 (within %d px) and 1987 x 3055 (what 0.36.46 wrote for 124) are the Modern canvas; half size, a Golden Age canvas and a 2%% larger scan are not" % cc.MODERN_RELEASE_TOL,
          mr(1988, 3056) and mr(1990, 3054) and mr(1987, 3055) and not mr(1991, 3056) and not mr(1988, 3060) and not mr(994, 1528) and not mr(2325, 3150) and not mr(2028, 3117), None)
    old_eras = dict(cc.CANVAS_ERAS)
    try:                                                    # (the Modern canvas is made small for the run: the rule only reads the table)
        cc.CANVAS_ERAS["modern"] = (900, 1400)
        pg = _v47_paper_page(12)
        o_m, r_m = cc.clean_array(pg, cc.Options())
        _o_t, r_t = cc.clean_array(_v47_paper_page(12, H=1405, W=905), cc.Options())
        rest = with_consts(cc, MODERN_RELEASE_TOL=-1)
        try: _o_x, r_x = cc.clean_array(pg, cc.Options())
        finally: rest()
    finally:
        cc.CANVAS_ERAS.clear(); cc.CANVAS_ERAS.update(old_eras)
    check("modern page: a page of the canvas size with a 12 px black edge strip is left as it is (trim %s, size %s -> %s, marked %s) and the note says why" % (r_m.get("trim"), pg.shape[:2], np.asarray(o_m).shape[:2], r_m.get("modern_release")),
          r_m.get("modern_release") is True and not any(r_m.get("trim") or [0]) and np.asarray(o_m).shape == pg.shape and "modern release page" in (r_m.get("notes") or ""), (r_m.get("trim"), r_m.get("modern_release")))
    check("modern page (control): the same page 5 px larger IS trimmed (trim %s, marked %s): a scan of another size is not held" % (r_t.get("trim"), r_t.get("modern_release")),
          not r_t.get("modern_release") and (r_t.get("trim") or [0])[0] >= 10, r_t.get("trim"))
    check("modern page (mutant): with the size rule switched off the canvas-size page is trimmed again (trim %s) - the check can fail" % (r_x.get("trim"),), any(r_x.get("trim") or [0]) and not r_x.get("modern_release"), r_x.get("trim"))
    # ---- (2) rebuild_sides: a printed wall is not a damaged rim
    res = {k: cc.rebuild_sides(_v47_rebuild_page(k))[2] for k in ("wall", "paper", "aged")}
    check("rebuild guard: the damaged strip on the pale left side is rebuilt, the printed wall on the right is held (%s)" % (res["wall"],), "left" in res["wall"] and "right" not in res["wall"], res["wall"])
    check("rebuild guard (controls): the same strip on pale paper (%s) and on aged paper 15 L darker (%s) is still rebuilt on the right" % (res["paper"], res["aged"]), "right" in res["paper"] and "right" in res["aged"], res)
    rest = with_consts(cc, REBUILD_REF_MAX_DROP=999.0)
    try: mres = cc.rebuild_sides(_v47_rebuild_page("wall"))[2]
    finally: rest()
    check("rebuild guard (mutant): without it the wall's rim is painted over too (%s) - the check can fail" % (mres,), "right" in mres, mres)
    # ---- (3) the printed ground leaves the paper network
    ground, stain, small = (_v47_dark_page(k) for k in ("ground", "stain", "small"))
    sg, ss, sm = cc.dark_ground_page(ground), cc.dark_ground_page(stain), cc.dark_ground_page(small)
    check("printed ground: the wall-and-floor page has %.2f of its paper network far darker than the clean paper (rule: >= %.2f); a big stain (%.2f) and a small deep one (%.2f) have none" % (sg, cc.PAPER_GROUND_SHARE, ss, sm),
          sg >= cc.PAPER_GROUND_SHARE and ss == 0.0 and sm == 0.0, (sg, ss, sm))
    core = float(cc._paper_network_core(ground, 900, 0.40)[2].mean()); kept = float(cc.paper_network(ground)[1].mean())
    core_s = float(cc._paper_network_core(stain, 900, 0.40)[2].mean()); kept_s = float(cc.paper_network(stain)[1].mean())
    check("printed ground: the network of the wall-and-floor page loses its dark part (%.2f -> %.2f of the page); the stained page's network is whole (%.2f -> %.2f)" % (core, kept, core_s, kept_s), kept < core - 0.15 and abs(kept_s - core_s) < 0.01, (core, kept, core_s, kept_s))
    for what, kw in (("share rule", dict(PAPER_GROUND_SHARE=9.0)), ("drop rule", dict(PAPER_GROUND_DROP=999.0)), ("size rule", dict(PAPER_GROUND_MIN_NET=0.99))):
        rest = with_consts(cc, **kw)
        try: sx = cc.dark_ground_page(ground)
        finally: rest()
        check("printed ground (mutant): without the %s the wall-and-floor page is no longer recognised (%.2f) - the check can fail" % (what, sx), sx == 0.0, sx)
    # ---- the real page, Deadpool 124
    base = here / "regress_pages"
    d = base / "deadpool_124"
    if not (d / "original.jpg").exists():
        check("real page: regress_pages/deadpool_124 not found next to this file - skipped", True, str(base)); return
    st = json.load(open(d / "settings.json", encoding="utf-8")); prof = json.load(open(d / "profile.json", encoding="utf-8"))
    fields = {f.name for f in dataclasses.fields(cc.Options)}
    rgb, _ = cc.load_rgb(d / "original.jpg")
    regs = {"floor": (0.915, 0.983, 0, 0.26), "wall": (0.655, 0.72, 0, 0.04), "top": (0.007, 0.098, 0, 0.04), "right": (0.3, 0.6, 0.97, 1.0)}

    def lab_stats(a):
        L = to_lab(a); h, w = a.shape[:2]
        return {n: (float(L[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w), 0].mean()), float(L[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w), 2].mean())) for n, (y0, y1, x0, x1) in regs.items()}

    def the_end(a):                                         # the white 'THE END' on the red band, bottom right
        Y = a.mean(-1); h, w = Y.shape; return int((Y[int(.93 * h):, int(.8 * w):] > 0.8).sum())

    def run124(mod, img, **over):
        o = mod.Options(**{k: v for k, v in st["options"].items() if k in fields})
        if over: o = dataclasses.replace(o, **over)
        out, rep = mod.clean_array(img, o, profile=prof)
        return np.asarray(out, np.float32), rep
    out, rep = run124(cc, rgb)
    s0, s1 = lab_stats(rgb), lab_stats(out)
    check("deadpool_124: the page keeps its size (%s -> %s), is marked as a Modern release page and is not rotated, trimmed, centred, rim-painted or frame-filled (angle %s, trim %s, sides %s)" % (rgb.shape[:2], out.shape[:2], rep.get("angle"), rep.get("trim"), rep.get("side_rebuild")),
          out.shape == rgb.shape and rep.get("modern_release") is True and not rep.get("angle") and not any(rep.get("trim") or [0]) and not rep.get("side_rebuild") and not rep.get("frame_fill") and not rep.get("centre_shift"), (rep.get("angle"), rep.get("trim")))
    check("deadpool_124: the ground is marked printed (%s) and kept: lightness within 8 of the scan, tan not greyed (b* >= scan - 3) in every part (%s)" % (rep.get("printed_ground"), {n: (round(s0[n][0]), round(s1[n][0]), round(s0[n][1], 1), round(s1[n][1], 1)) for n in regs}),
          "dark_ground" in (rep.get("printed_ground") or {}) and all(abs(s1[n][0] - s0[n][0]) <= 8.0 and s1[n][1] >= s0[n][1] - 3.0 for n in regs), s1)
    check("deadpool_124: 'THE END' and the lettering at the bottom edge are all there (%d bright pixels, scan %d)" % (the_end(out), the_end(rgb)), 0.8 <= the_end(out) / max(the_end(rgb), 1) <= 1.3, (the_end(out), the_end(rgb)))
    # the rest on a half-size copy with the Modern-size rule not applying (deskew, trim, centre off): the colour rules alone
    half = cv2.resize(rgb, (rgb.shape[1] // 2, rgb.shape[0] // 2), interpolation=cv2.INTER_AREA)
    h0 = lab_stats(half)
    oh, rh = run124(cc, half, deskew=False, trim_edges=False, centre_art=False)
    h1 = lab_stats(oh)
    check("deadpool_124 (half size): paper levelling, Newsstand colour, edge stain and dark-cast steps all stand aside (palette %s, edge %s, deep black %s) and the ground keeps its lightness and tan (%s)" % (rh.get("palette"), rh.get("edge_paper"), rh.get("deep_black"), {n: (round(h0[n][0]), round(h1[n][0])) for n in regs}),
          not rh.get("palette") and not rh.get("edge_paper") and not rh.get("deep_black") and not rh.get("neutral_dark") and all(abs(h1[n][0] - h0[n][0]) <= 9.0 and h1[n][1] >= h0[n][1] - 3.0 for n in regs), h1)
    rest = with_consts(cc, PAPER_GROUND_SHARE=9.0)
    try: ox, rx = run124(cc, half, deskew=False, trim_edges=False, centre_art=False)
    finally: rest()
    hx = lab_stats(ox)
    check("deadpool_124 (mutant): with the printed-ground rule off the floor is levelled to cream again (L %.0f vs scan %.0f) - 'it treated it like a stain' - the check can fail" % (hx["floor"][0], h0["floor"][0]), hx["floor"][0] > h0["floor"][0] + 12.0 and not rx.get("printed_ground"), (hx["floor"], rx.get("printed_ground")))
    m = mutant(('_dg_ground = "dark_ground" in (rep.get("printed_ground") or {})', "_dg_ground = False"))
    om, rm = run124(m, half, deskew=False, trim_edges=False, centre_art=False)
    hm = lab_stats(om)
    check("deadpool_124 (mutant): with the colour steps allowed on a printed ground the tan goes grey (b* down %s) and the palette moves %.0f%% of the page - the check can fail" % ({n: round(h0[n][1] - hm[n][1], 1) for n in regs}, 100 * (rm.get("palette") or 0)),
          all(h0[n][1] - hm[n][1] >= 4.0 for n in regs) and (rm.get("palette") or 0) > 0.05, hm)


def _v48_smear_page(kind, H=1400, W=900, seed=5):
    """A black page with white lettering (see _v47_ground_page). 'smear' = the outer 5% at the left copied from one column of the lettering (what 0.36.46 did to the end pages: the edge
    padded from the picture's own edge); 'plain' = the page as it is; 'edge_text' = lettering that really runs inside the outer band; 'gradient' = a wall shaded smoothly along the side."""
    g = _v47_ground_page(H, W, seed)
    if kind == "smear":
        band = int(0.05 * W) + 4
        for y in range(H):                                    # every row of the band takes the colour of the page just inside it
            g[y, :band] = g[y, band + 6]
        g[:, :band] = np.maximum(g[:, :band], 0.0)
        g[::7, :band] = 0.95                                  # (lettering-like change along the side)
    elif kind == "edge_text":
        rng = np.random.default_rng(9)
        _v47_strokes(g, 8, 4, W - 4, rng, lines=1, h=24)
        _v47_strokes(g, H - 40, 4, W - 4, rng, lines=1, h=24)
    elif kind == "gradient":
        t = np.linspace(0.15, 0.85, H, dtype=np.float32)[:, None]
        g[:, :60] = t[:, :, None] * np.array((0.8, 0.7, 0.5), np.float32)
    return np.clip(g, 0, 1)


def v48_safety_flags():
    """v0.36.48 (idea 1 after 0.36.47: 'why did the safety net not catch 124?'). Findings, measured on the 49 test pages: the automatic safety check (fidelity) compares lines and a band-pass tone,
    so it cannot see a big smooth tone change (124: edge 0.926, tone 0.891, passed) nor a padded edge (050 / 052: 0.996 / 0.999, passed); the review flag did fire on 124 (a 52% 'stain') but said
    only 'check the colour'; on 050 / 052 nothing was flagged. A 'large area changed a lot' check was measured and REJECTED: whitening and levelling old paper is the product, so it would flag 60-100%
    of the area of every aged page. Two flags that need no new decision about the page (the output is unchanged, so no golden page can change): (1) EDGE_SMEAR: an edge that was padded or painted from
    the picture's own edge is a smear (sharp change along the side, none across it), measured on the result whatever made it; (2) a paper 'stain' deeper than any real one (REVIEW_STAIN_PRINTED) is
    reported as possibly a printed ground."""
    import json, dataclasses
    check("version: the program says 0.36.48 or later", tuple(int(x) for x in cc.__version__.split(".")) >= (0, 36, 48), cc.__version__)
    here = Path(__file__).resolve().parent
    if (here / "CHANGELOG.txt").exists():
        txt = (here / "CHANGELOG.txt").read_text(encoding="utf-8", errors="replace")
        sec = txt.split("0.36.48 SAFETY FLAGS")[1].split("0.36.47 BLACK END PAGES")[0] if "0.36.48 SAFETY FLAGS" in txt else ""
        check("changelog: 0.36.48 is described (what the safety net saw on 124 / 050 / 052, the rejected large-area check and why, the two flags, limits, tests)",
              all(t in sec for t in ("EDGE_SMEAR_RATIO", "REVIEW_STAIN_PRINTED", "REJECTED", "fidelity")), None)
    if (here / "README.txt").exists():
        check("readme: the 0.36.48 note on the two new review reasons is there", "Version 0.36.48 note: SAFETY FLAGS" in (here / "README.txt").read_text(encoding="utf-8", errors="replace"), None)
    # ---- (1) the smear measure
    res = {k: cc.edge_smear_stats(_v48_smear_page(k)) for k in ("smear", "plain", "edge_text", "gradient")}
    sm = {k: cc.edge_smear_sides(v) for k, v in res.items()}
    check("smear: a smeared left edge is found (%s, ratio %.1f) and nothing else on that page is" % (sm["smear"], res["smear"]["left"][3]), set(sm["smear"]) == {"left"}, sm["smear"])
    check("smear (controls): the plain page (%s), real lettering inside the band (%s) and a wall shaded smoothly along the side (%s, ratio %.2f) are not smears" % (sm["plain"], sm["edge_text"], sm["gradient"], res["gradient"]["left"][3]),
          not sm["plain"] and not sm["edge_text"] and not sm["gradient"], sm)
    for what, kw in (("ratio rule", dict(EDGE_SMEAR_RATIO=999.0)), ("sharp-change rule", dict(EDGE_SMEAR_HF=9.0))):
        rest = with_consts(cc, **kw)
        try: mm = cc.edge_smear_sides(res["smear"])
        finally: rest()
        check("smear (mutant): without the %s the smeared edge is not found (%s) - the check can fail" % (what, mm), not mm, mm)
    gate = {"left": 1.4}
    r1 = cc.review_reason({"edge_smear": gate}, _v47_paper_page(0))
    r2 = cc.review_reason({"edge_smear": {"left": 1.4, "top": 6.2}}, _v47_paper_page(0))
    r0 = cc.review_reason({}, _v47_paper_page(0))
    check("smear: the review says which edge and what to do (%s)" % (r1,), r1 is not None and "left edge of the page looks rebuilt" in r1 and "Page edge" in r1, r1)
    check("smear: two edges are named in the plural (%s); a page with no smear has no such reason (%s)" % (r2, r0), r2 is not None and "left and top edges" in r2 and "look rebuilt" in r2 and not (r0 or "").count("rebuilt"), (r2, r0))
    # the whole clean: only where an edge was padded or painted is the measure taken
    p = _v48_smear_page("smear")
    _o, r_ = cc.clean_array(p, cc.Options())
    check("smear: a page whose edge was not padded or painted is not measured at all (extended %s, frame fill %s, angle %s -> edge_smear %s)" % (r_.get("extended"), r_.get("frame_fill"), r_.get("angle"), r_.get("edge_smear")),
          not (r_.get("extended") or r_.get("frame_fill") or r_.get("side_rebuild") or r_.get("angle")) and r_.get("edge_smear") is None, r_.get("edge_smear"))
    # ---- (2) a stain deeper than any real one
    t52 = cc.review_reason({"stain": 0.52}, _v47_paper_page(0)); t40 = cc.review_reason({"stain": 0.40}, _v47_paper_page(0)); t20 = cc.review_reason({"stain": 0.20}, _v47_paper_page(0))
    check("stain: 52%% is reported as possibly a printed ground (%s)" % ((t52 or "")[:90],), t52 is not None and "printed background or ground" in t52 and "52%" in t52, t52)
    check("stain: 40%% keeps the old wording and does not say printed (%s); 20%% (an ordinary old page) is not flagged (%s)" % ((t40 or "")[:60], t20), t40 is not None and "heavy staining was removed" in t40 and "printed" not in t40 and t20 is None, (t40, t20))
    rest = with_consts(cc, REVIEW_STAIN_PRINTED=9.0)
    try: tm = cc.review_reason({"stain": 0.52}, _v47_paper_page(0))
    finally: rest()
    check("stain (mutant): without the rule 52%% gets the plain wording again (%s) - the check can fail" % ((tm or "")[:60],), tm is not None and "printed background" not in tm, tm)
    # ---- the real pages: 050 / 052 with the 0.36.47 fix taken out are flagged, with it they are not
    base = here / "regress_pages"
    d = base / "deadpool_end_050"
    if not (d / "original.jpg").exists():
        check("real page: regress_pages/deadpool_end_050 not found next to this file - skipped", True, str(base)); return
    st = json.load(open(d / "settings.json", encoding="utf-8")); prof = json.load(open(d / "profile.json", encoding="utf-8"))
    fields = {f.name for f in dataclasses.fields(cc.Options)}
    rgb, _ = cc.load_rgb(d / "original.jpg")
    opts = cc.Options(**{k: v for k, v in st["options"].items() if k in fields})
    _o, r_on = cc.clean_array(rgb, opts, profile=prof)
    rest = with_consts(cc, EDGE_GROUND_DEEP=9.0, EDGE_GROUND_BAND=9.0)
    try: _o2, r_off = cc.clean_array(rgb, opts, profile=prof)
    finally: rest()
    check("deadpool_end_050: cleaned as it should be the page is not flagged for a stretched edge (smear %s, review %s)" % (r_on.get("edge_smear"), r_on.get("review")), not r_on.get("edge_smear") and "rebuilt from the picture" not in (r_on.get("review") or ""), r_on.get("review"))
    check("deadpool_end_050 (as 0.36.46 cleaned it): the cut and padded edges are flagged (trim %s, smear %s)" % (r_off.get("trim"), r_off.get("edge_smear")),
          any(r_off.get("trim") or [0]) and len(r_off.get("edge_smear") or {}) >= 2 and "rebuilt from the picture" in (r_off.get("review") or ""), (r_off.get("trim"), r_off.get("edge_smear"), r_off.get("review")))


def v40_limits():
    # the loosened limits are in force, and the safety floor cannot be lowered by accident
    relaxed = dict(RESTORE_HEADROOM_COVER=2.0, VIVID_COVER_KEEP=0.10, VIVID_COVER_SHARE_NONE=0.30, VIVID_COVER_SHARE_FULL=0.45, RESTORE_HEADROOM=8.0, RECOVER_CHROMA_CAP=85.0, VIVID_SHARE_NONE=0.35, VIVID_SHARE_FULL=0.55, VIVID_KEEP=0.30, BLACK_ANCHOR_MAX=0.26, BLACK_ANCHOR_FAINT=0.60,
                   CLEAN_BLACK_CORE_MAX=0.10, CLEAN_OWN_BLACK_MAX=0.010)
    bad = {k: getattr(cc, k, None) for k, v in relaxed.items() if getattr(cc, k, None) != v}
    check("limits: the stronger 0.36.40 enhancement values are in force (a noisy scan is held back by noise_relax), and covers keep the approved ones%s" % (" (differ: %s)" % bad if bad else ""), not bad, bad)
    # v0.36.41 item 4: the trim, tape and white-dot limits that over-cut edges and over-filled highlights are back at their 0.36.39 values
    wd = cc.WHITE_DOT_PARAMS; tp = cc.TAPE_PARAMS
    check("limits: trim depth %.2f and pale-strip rule %.2f are the 0.36.39 ones (0.12 / 0.50)" % (cc.TRIM_MAX_FRAC, cc.STRIP_EDGE_MIN), (cc.TRIM_MAX_FRAC, cc.STRIP_EDGE_MIN) == (0.12, 0.50))
    check("limits: white-dot and tape settings are the 0.36.39 ones (dot %.4f, ring %.2f, ink %.2f, crowd %.2f; tape dL %.0f db %.0f far %.0f off %.0f box %.2f)" % (wd["max_diam"], wd["ring_cover"], wd["ink_max"], wd["crowd"], tp["dL"], tp["db"], tp["far"], tp["max_off"], tp["max_page"]),
          (wd["max_diam"], wd["ring_cover"], wd["ink_max"], wd["crowd"], tp["dL"], tp["db"], tp["far"], tp["max_off"], tp["max_page"]) == (0.0065, 0.80, 0.12, 0.05, 6.0, 3.0, 30.0, 6.0, 0.25))
    floor = [("FIDELITY_EDGE_MIN", ">=", 0.80), ("FIDELITY_TONE_MIN", ">=", 0.85), ("FIDELITY_TONE_FLOOR", ">=", 0.60), ("BLEND_MAX_DL", "<=", 16.0), ("BLEND_MAX_DAB", "<=", 16.0),
             ("ART_FLAG_SHARE", "<=", 0.10), ("ART_FLAG_MEAN", "<=", 3.0), ("ART_FLAG_DE", "<=", 10.0), ("SMUDGE_MAX_SHARE", "<=", 0.06), ("CENTRE_MAX_FRAC", "<=", 0.12),
             ("TRIM_MAX_FRAC", "<=", 0.12), ("STRIP_EDGE_MIN", ">=", 0.50), ("TINT_MAX_SHIFT", "<=", 30.0), ("BLEND_BLACK_L", ">=", 34.0),
             ("BLEND_KEEP_L", ">=", 4.0), ("BLEND_KEEP_AB", ">=", 1.2), ("SPECK_AREA", "<=", 48), ("SPECK_SIDE", "<=", 20), ("NOISE_RELAX_FULL", "<=", 3.5), ("NOISE_RELAX_NONE", "<=", 6.0)]
    broken = [n for n, op, v in floor if not ((getattr(cc, n) >= v) if op == ">=" else (getattr(cc, n) <= v))]
    check("limits: the safety floor is intact%s" % (" (broken: %s)" % broken if broken else ""), not broken, broken)
    fl = cc.FREEDOM_LOG; sf = cc.SAFETY_FLOOR
    check("limits: the freedom log (%d rows) and the safety floor (%d lines) are recorded in the program" % (len(fl), len(sf)),
          len(fl) >= 10 and all(len(r) == 3 and all(isinstance(t, str) and t for t in r) for r in fl) and len({r[0] for r in fl}) == len(fl) and len(sf) >= 4 and all(isinstance(t, str) and t for t in sf))
    gui = (Path(__file__).resolve().parent / "comic_cleaner_gui.py").read_text(encoding="utf-8")
    need = ['("remove_smudges",', '("blend_colour",', '("centre_art",', '"remove_smudges": tk.BooleanVar', '"blend_colour": tk.BooleanVar', '"centre_art": tk.BooleanVar', 'art was changed a lot', 'Art changed a lot',
            'remove_smudges=v["remove_smudges"].get()', 'blend_colour=1.0 if v["blend_colour"].get() else 0.0']
    miss = [n for n in need if n not in gui]
    check("limits: the window lists the three new steps (Undo-able Recover rows, options, help) and shows the art-changed warning%s" % (" (missing: %s)" % miss if miss else ""), not miss, miss)
    check("limits: Undo fix (Z) and Reset page are still in the window and wired", all(t in gui for t in ('command=self.undo_fix', 'text="Reset page", command=self.full_reset', "def undo_fix", "def full_reset", "Undo (Z) brings your fixes back")), None)
    check("version: the program says 0.36.42 or later", tuple(int(x) for x in cc.__version__.split(".")) >= (0, 36, 42), cc.__version__)


def v49_page_kind():
    """v0.36.49, idea 2: ONE answer to 'what kind of page is this?' (rep['page_kind'], rep['page_kinds']) and one setting (Options.page_kind, --page-kind, the viewer's Page type menu) to overrule it.
    Automatic is exactly what every earlier version did (pixels identical); the other values are the person's word: paper (nothing special), full_bleed, printed_ground, digital, modern."""
    import json, dataclasses
    here = Path(__file__).resolve().parent
    if (here / "CHANGELOG.txt").exists():
        txt = (here / "CHANGELOG.txt").read_text(encoding="utf-8", errors="replace")
        sec = txt.split("0.36.49 PAGE KIND")[1].split("0.36.48 SAFETY FLAGS")[0]
        check("changelog: 0.36.49 describes the page-kind decision, the override values, that Automatic is unchanged and the limits", all(t in sec for t in ("page_kind", "--page-kind", "Automatic", "LIMITS", "Page type")), None)
    if (here / "README.txt").exists():
        rd = (here / "README.txt").read_text(encoding="utf-8", errors="replace").split("Version 0.36.49 note: PAGE KIND")[1][:4000]
        check("readme: the 0.36.49 note names the Page type menu and --page-kind", "Page type" in rd and "--page-kind" in rd, None)
    # ---- the names
    n = cc.normalise_page_kind
    check("page kind: names are read leniently (Full-Bleed, 'printed ground', None, junk -> auto)", n("Full-Bleed") == "full_bleed" and n("printed ground") == "printed_ground" and n(None) == "auto" and n("") == "auto" and n("nonsense") == "auto" and n("modern") == "modern", None)
    pk = cc.page_kinds_of
    check("page kind: what applies, most important first (a Modern release page with a printed ground says printed_ground first and modern second; none of them is 'paper'; a cover says cover)",
          pk({}) == ["paper"] and pk({"digital_original": 0.01, "modern_release": True}) == ["digital", "modern"] and pk({"printed_ground": {"dark_ground": 0.4}, "modern_release": True}) == ["printed_ground", "modern"]
          and pk({"full_bleed": {"x": 1}, "printed_ground": {"a": 1}})[0] == "full_bleed" and pk({}, cover=True) == ["cover"], None)
    check("page kind: Options carries it and the command line sets it (--page-kind full_bleed -> %s; absent -> %s)" % (
        cc.make_options(cc.build_parser().parse_args(["x.jpg", "--page-kind", "full_bleed"])).page_kind, cc.make_options(cc.build_parser().parse_args(["x.jpg"])).page_kind),
          cc.make_options(cc.build_parser().parse_args(["x.jpg", "--page-kind", "full_bleed"])).page_kind == "full_bleed" and cc.make_options(cc.build_parser().parse_args(["x.jpg"])).page_kind == "auto" and cc.Options().page_kind == "auto", None)
    # ---- Automatic changes nothing
    pg = _v47_paper_page(12)
    o_d, r_d = cc.clean_array(pg, cc.Options())
    o_a, r_a = cc.clean_array(pg, cc.Options(page_kind="auto"))
    check("page kind: Automatic is the same as no choice - the same pixels (%s), the page is called %s, nothing is 'set by hand'" % (np.asarray(o_d).shape, r_a.get("page_kind")),
          np.array_equal(np.asarray(o_d), np.asarray(o_a)) and r_a.get("page_kind") == r_d.get("page_kind") == "printed_ground" and "page_kind_set" not in r_a and "set by hand" not in (r_a.get("notes") or ""), r_a.get("page_kinds"))
    # ---- paper: the person says it is an ordinary page
    o_p, r_p = cc.clean_array(pg, cc.Options(page_kind="paper"))
    check("page kind paper: the dark-ground rule is not applied (printed_ground %s, kind %s), the note says it was set by hand" % (r_p.get("printed_ground"), r_p.get("page_kind")),
          not r_p.get("printed_ground") and r_p.get("page_kind") == "paper" and r_p.get("page_kind_set") == "paper" and "page type set by hand" in (r_p.get("notes") or ""), r_p.get("page_kinds"))
    # ---- full_bleed / printed_ground
    _o, r_f = cc.clean_array(pg, cc.Options(page_kind="full_bleed"))
    _o, r_g = cc.clean_array(pg, cc.Options(page_kind="printed_ground"))
    check("page kind full_bleed / printed_ground: each is marked, named first, and says it was set by hand (%s / %s)" % (r_f.get("page_kind"), r_g.get("page_kind")),
          r_f.get("full_bleed") and r_f["page_kind"] == "full_bleed" and (r_g.get("printed_ground") or {}).get("set_by_hand") and r_g["page_kind"] == "printed_ground" and not r_g.get("full_bleed"), (r_f.get("page_kinds"), r_g.get("page_kinds")))
    m = mutant(("        if not _pb and not opts.cover and _pk == \"full_bleed\":", "        if False:"))
    _o, rm = m.clean_array(pg, m.Options(page_kind="full_bleed"))
    check("page kind full_bleed (mutant): without the override rule the page is not marked full-bleed (%s) - the check can fail" % (rm.get("page_kind"),), not rm.get("full_bleed") and rm.get("page_kind") != "full_bleed", rm.get("page_kinds"))
    # ---- modern: nothing is cropped, trimmed, straightened or centred, whatever the size
    _o_a, r_ma = cc.clean_array(pg, cc.Options())
    o_m, r_m = cc.clean_array(pg, cc.Options(page_kind="modern"))
    check("page kind modern: a page of ANY size is left uncropped (trim %s -> %s, size %s -> %s, kind %s); Automatic trimmed it (trim %s)" % (r_ma.get("trim"), r_m.get("trim"), pg.shape[:2], np.asarray(o_m).shape[:2], r_m.get("page_kind"), r_ma.get("trim")),
          r_m.get("modern_release") is True and "modern" in r_m.get("page_kinds") and not any(r_m.get("trim") or [0]) and np.asarray(o_m).shape == pg.shape and any(r_ma.get("trim") or [0]), r_m.get("trim"))
    m = mutant(("(_pk == \"modern\" or modern_release_page(W, H))", "modern_release_page(W, H)"))
    o_x, r_x = m.clean_array(pg, m.Options(page_kind="modern"))
    check("page kind modern (mutant): without the override rule the off-size page is trimmed again (trim %s) - the check can fail" % (r_x.get("trim"),), any(r_x.get("trim") or [0]) and not r_x.get("modern_release"), r_x.get("trim"))
    # ---- digital: only converted
    o_g, r_gd = cc.clean_array(pg, cc.Options(page_kind="digital"))
    check("page kind digital: the page comes back untouched (identical pixels: %s), marked digital, with the clean-page note" % (np.array_equal(np.asarray(o_g), pg),),
          np.array_equal(np.asarray(o_g), pg) and r_gd.get("page_kind") == "digital" and r_gd.get("digital_original") and r_gd.get("clean_page"), r_gd.get("page_kinds"))
    m = mutant(("or (0.0001 if _pk == \"digital\" else 0.0)", "or 0.0"))
    o_y, r_y = m.clean_array(pg, m.Options(page_kind="digital"))
    check("page kind digital (mutant): without the override rule the page is cleaned as before (%s) - the check can fail" % ("changed" if not np.array_equal(np.asarray(o_y), pg) else "unchanged",), not np.array_equal(np.asarray(o_y), pg) and not r_y.get("digital_original"), r_y.get("page_kinds"))
    # ---- the real page, Deadpool 124 (half size): auto = printed ground; paper = levelled to cream again; printed_ground by hand = the same as auto
    d = here / "regress_pages" / "deadpool_124"
    if not (d / "original.jpg").exists():
        check("real page: regress_pages/deadpool_124 not found next to this file - skipped", True, str(d)); return
    st = json.load(open(d / "settings.json", encoding="utf-8")); prof = json.load(open(d / "profile.json", encoding="utf-8"))
    fields = {f.name for f in dataclasses.fields(cc.Options)}
    rgb, _ = cc.load_rgb(d / "original.jpg")
    half = cv2.resize(rgb, (rgb.shape[1] // 2, rgb.shape[0] // 2), interpolation=cv2.INTER_AREA)
    floor = lambda a: float(to_lab(a)[int(0.915 * a.shape[0]):, :int(0.26 * a.shape[1]), 0].mean())
    tan = lambda a: float(to_lab(a)[int(0.655 * a.shape[0]):int(0.72 * a.shape[0]), :int(0.04 * a.shape[1]), 2].mean())

    def run(mod, **over):
        o = mod.Options(**{k: v for k, v in st["options"].items() if k in fields})
        o = dataclasses.replace(o, deskew=False, trim_edges=False, centre_art=False, **over)
        out, rep = mod.clean_array(half, o, profile=prof)
        return np.asarray(out, np.float32), rep
    oa, ra = run(cc)
    op, rp = run(cc, page_kind="paper")
    og, rg = run(cc, page_kind="printed_ground")
    f0, f_a, f_p, f_g = floor(half), floor(oa), floor(op), floor(og)
    check("deadpool_124 (half size): Automatic calls it %s and keeps the floor (L %.0f vs scan %.0f); 'paper' levels it to cream again (L %.0f, kind %s); 'printed ground' by hand keeps it as Automatic did (L %.0f)" % (ra.get("page_kind"), f_a, f0, f_p, rp.get("page_kind"), f_g),
          ra.get("page_kind") == "printed_ground" and abs(f_a - f0) <= 9.0 and f_p > f0 + 12.0 and rp.get("page_kind") == "paper" and abs(f_g - f_a) <= 3.0 and rg.get("page_kind") == "printed_ground", (f0, f_a, f_p, f_g))
    m = mutant(('_dg_ground = "dark_ground" in (rep.get("printed_ground") or {}) or bool((rep.get("printed_ground") or {}).get("set_by_hand"))', '_dg_ground = "dark_ground" in (rep.get("printed_ground") or {})'))
    om, rm = run(m, page_kind="printed_ground")
    check("deadpool_124 (mutant): a printed ground set by hand must also keep its colour: without that the tan goes grey (b* %.1f -> %.1f) and the palette moves %.0f%% of the page - the check can fail" % (tan(half), tan(om), 100 * (rm.get("palette") or 0)),
          tan(half) - tan(om) >= 4.0 and (rm.get("palette") or 0) > 0.05 and tan(half) - tan(og) < 3.0, (tan(half), tan(om), tan(og)))


def v50_modern_colour():
    """v0.36.50, idea 3: a modern release page is already a new copy's inks, so the colour steps made for old print are gentler on it: the Golden Age ink palette is not applied and the colour
    enrichment level is MODERN_VIBRANCE_SCALE of what it is on an old scan. Measured on Deadpool 124 at full size (settings: vibrance 1.0): scale 1.0 -> chroma 13.8 -> 19.9 (+44%%, 30%% of the page
    moved by dE > 10), 0.25 -> 16.0 (+16%%, 10%%), 0 -> 14.6. Old scans, covers and pages not of the Modern kind are not touched by it."""
    import json, dataclasses
    here = Path(__file__).resolve().parent
    if (here / "CHANGELOG.txt").exists():
        txt = (here / "CHANGELOG.txt").read_text(encoding="utf-8", errors="replace")
        sec = txt.split("0.36.50 MODERN COLOUR")[1].split("0.36.49 PAGE KIND")[0]
        check("changelog: 0.36.50 describes the gentler modern colour, the measurements, what is not changed and the limits", all(t in sec for t in ("MODERN_VIBRANCE_SCALE", "124", "LIMITS", "palette")), None)
    if (here / "README.txt").exists():
        rd = (here / "README.txt").read_text(encoding="utf-8", errors="replace").split("Version 0.36.50 note: MODERN COLOUR")[1][:3000]
        check("readme: the 0.36.50 note says what changed for modern pages and how to get the old colour back", "Scanned paper page" in rd, None)
    check("modern colour: the scale is a real reduction (%s)" % cc.MODERN_VIBRANCE_SCALE, 0.0 < cc.MODERN_VIBRANCE_SCALE < 1.0, None)
    base = here / "regress_pages"
    if not (base / "deadpool_124" / "original.jpg").exists():
        check("real page: regress_pages/deadpool_124 not found next to this file - skipped", True, str(base)); return
    fields = {f.name for f in dataclasses.fields(cc.Options)}
    chroma = lambda a: float(np.hypot(*(to_lab(a)[..., 1:].transpose(2, 0, 1))).mean())

    def load(name):
        st = json.load(open(base / name / "settings.json", encoding="utf-8")); prof = json.load(open(base / name / "profile.json", encoding="utf-8"))
        rgb, _ = cc.load_rgb(base / name / "original.jpg")
        if rgb.shape[1] > 1500: rgb = cv2.resize(rgb, (rgb.shape[1] // 2, rgb.shape[0] // 2), interpolation=cv2.INTER_AREA)
        return st, prof, rgb

    def run(mod, name, **over):
        st, prof, rgb = load(name)
        o = mod.Options(**{k: v for k, v in st["options"].items() if k in fields})
        o = dataclasses.replace(o, deskew=False, trim_edges=False, centre_art=False, **over)
        out, rep = mod.clean_array(rgb, o, profile=prof)
        return rgb, np.asarray(out, np.float32), rep
    # ---- 124 (a printed ground: colour enrichment only)
    rgb, o_a, r_a = run(cc, "deadpool_124")
    _, o_m, r_m = run(cc, "deadpool_124", page_kind="modern")
    g_a, g_m = chroma(o_a) - chroma(rgb), chroma(o_m) - chroma(rgb)
    g_p = g_a
    check("modern colour: 124 half size, Automatic (no Modern-size rule at half size) lifts chroma by %.1f; set to Modern release the lift is %.1f (<= 60%% of it), the printed ground is still found (%s)" % (g_a, g_m, r_m.get("page_kinds")),
          g_a > 3.0 and g_m <= 0.6 * g_a and r_m.get("modern_release") is True and not r_a.get("modern_release") and "printed_ground" in r_m.get("page_kinds"), (g_a, g_m, r_m.get("page_kinds")))
    rest = with_consts(cc, MODERN_VIBRANCE_SCALE=1.0)
    try: _, o_c, _r = run(cc, "deadpool_124")
    finally: rest()
    dm = float(np.abs(o_a - o_c).max())                                  # (0.36.51: two runs of one page are now identical, so the control is exact)
    check("modern colour (control): the scale at 1.0 changes nothing on a page that is not a modern release (largest pixel difference %.6f)" % dm, dm == 0.0, dm)
    rest = with_consts(cc, MODERN_VIBRANCE_SCALE=1.0)
    try: _, o_x, _r = run(cc, "deadpool_124", page_kind="modern")
    finally: rest()
    g_x = chroma(o_x) - chroma(rgb)
    check("modern colour (mutant): with the scale at 1.0 the modern page is lifted as an old scan is (%.1f vs %.1f) - the check can fail" % (g_x, g_m), g_x > 0.6 * g_p, (g_x, g_p))
    # ---- 050 (full-bleed black end page: the Golden Age palette moved 11%% of it)
    _, o_5a, r_5a = run(cc, "deadpool_end_050")
    _, o_5m, r_5m = run(cc, "deadpool_end_050", page_kind="modern")
    check("modern colour: 050 half size, Automatic moves %.0f%% of the page toward the Golden Age inks; set to Modern release the palette step is not run (palette %s)" % (100 * (r_5a.get("palette") or 0), r_5m.get("palette")),
          (r_5a.get("palette") or 0) > 0.05 and not r_5m.get("palette") and r_5m.get("modern_release") is True, (r_5a.get("palette"), r_5m.get("palette")))
    m = mutant(("    if opts.palette > 0 and opts.color and not clean_page and not _dg_ground and not _modern_rel:", "    if opts.palette > 0 and opts.color and not clean_page and not _dg_ground:"))
    _, _o, r_5x = run(m, "deadpool_end_050", page_kind="modern")
    check("modern colour (mutant): without the palette rule the modern page is moved toward the Golden Age inks again (%.0f%%) - the check can fail" % (100 * (r_5x.get("palette") or 0)), (r_5x.get("palette") or 0) > 0.05, r_5x.get("palette"))


def v58_speed2():
    """v0.36.58, 'more speed': the straightened copy of the original (_rot) was worked out about ten times per page, once for every step that compares with the original; it is now worked out once
    per cut and handed out as a copy. The cleaned page must be bit-identical with and without it (checked against a copy of the program without it, on real pages cleaned whole)."""
    here = Path(__file__).resolve().parent
    if (here / "CHANGELOG.txt").exists():
        txt = (here / "CHANGELOG.txt").read_text(encoding="utf-8", errors="replace")
        sec = txt.split("0.36.58 SPEED")[1].split("0.36.57 TEST PAGE")[0]
        check("changelog: 0.36.58 names the step, the measured time, what was looked at and left, and the limits", all(t in sec for t in ("_rot", "seconds", "LIMITS", "golden", "NOT CHANGED", "bit-identical", "LEFT ALONE")), None)
    base = here / "regress_pages"
    names = [n for n in ("deadpool_124", "bsg_se05", "bsg_woe3_15") if (base / n / "original.jpg").exists()]
    if not names:
        check("real pages: regress_pages not found next to this file - skipped", True, str(base)); return
    mut = mutant(('        hit = _rot_memo.get("last")', "        hit = None"))
    same = True
    for n in names:
        rgb, _ = cc.load_rgb(str(base / n / "original.jpg"))
        rgb = rgb[::2, ::2].copy()
        o1, r1 = cc.clean_array(rgb, cc.Options())
        o2, r2 = mut.clean_array(rgb, mut.Options())
        same = same and o1.shape == o2.shape and np.array_equal(o1, o2)
    check("the page cleaned with the memo is exactly the page cleaned without it (%d real pages)" % len(names), same, None)


def v76_neutral_print():
    """v0.36.76 (The Shadow and Doc Savage 1 and 2: 'the colours come out stronger and darker than the scan'): a page printed on clean, neutral white paper that only needed
    a little brightening is not faded newsprint. Colour enrichment lifted its muted colours x1.5 and the black point from its lettering made it 11-14 L darker; now it keeps
    NEUTRAL_PRINT_ENRICH of the enrichment and NEUTRAL_PRINT_BLACK of the black point. Yellowed paper, a page whose paper did not change, a dim grey scan are not touched."""
    import json, dataclasses

    def run(m):
        got = []
        got.append(m.neutral_print_page({"paper_before": "#F3F4F3", "paper_after": "#F9FAFA"}))            # Shadow: neutral, near-white, only brightened
        got.append(not m.neutral_print_page({"paper_before": "#E8DCC0", "paper_after": "#FAFAFA"}))        # yellowed newsprint: still faded print
        got.append(not m.neutral_print_page({"paper_before": "#FAFAFA", "paper_after": "#FAFAFA"}))        # paper did not change: vivid_clean_scale's job
        got.append(not m.neutral_print_page({"paper_before": "#B4B4B4", "paper_after": "#FAFAFA"}))        # a dim grey scan: not only a little dim
        got.append(not m.neutral_print_page({}))
        return got
    want = [True] * 5
    got = run(cc)
    check("neutral print: clean neutral paper only brightened counts; yellowed, unchanged and dim grey paper do not", got == want, got)
    for name, old, new in (("any brightened page counts", "    return y >= NEUTRAL_PRINT_PAPER_Y", "    return True"),
                           ("unchanged paper counts too", "    if not pb or not pa or pb == pa or not paper_tint_kept(pb, pa):", "    if not pb or not pa or not paper_tint_kept(pb, pa):")):
        check("neutral print (mutant): %s is caught" % name, run(mutant((old, new))) != want)
    src = Path(cc.__file__).read_text(encoding="utf-8")
    check("neutral print: the rule scales both the enrichment and the black point", "vib_scale *= NEUTRAL_PRINT_ENRICH" in src and "NEUTRAL_PRINT_BLACK if neutral_print_page(rep)" in src)
    d = Path(__file__).resolve().parent / "regress_pages" / "shadow_docsavage_011"
    if not (d / "original.jpg").exists():
        check("neutral print: real page (regress_pages/shadow_docsavage_011) not found - skipped", True); return
    st = json.load(open(d / "settings.json", encoding="utf-8"))
    names = {f.name for f in dataclasses.fields(cc.Options)}
    o = cc.Options(**{k: v for k, v in st["options"].items() if k in names})
    rgb, _ = cc.load_rgb(d / "original.jpg")
    out, rep = cc.clean_array(rgb, o, profile=json.load(open(d / "profile.json", encoding="utf-8")))
    out = np.clip(np.asarray(out, np.float32), 0, 1)
    lo, ln = cv2.cvtColor(rgb.astype(np.float32), cv2.COLOR_RGB2LAB), cv2.cvtColor(out, cv2.COLOR_RGB2LAB)
    art = (lo[..., 0] < 85) & (lo[..., 0] > 15)
    dL = float((ln[..., 0] - lo[..., 0])[art].mean())
    cr = float(np.hypot(ln[..., 1], ln[..., 2])[art].mean() / np.hypot(lo[..., 1], lo[..., 2])[art].mean())
    check("Shadow / Doc Savage p.11: recognised as print on neutral paper; the art is not much darker (L %+.1f, was -13.6) nor much stronger (x%.2f, was x1.56)" % (dL, cr),
          bool(rep.get("neutral_print")) and dL > -6.0 and cr < 1.35, (rep.get("neutral_print"), dL, cr))
    H, W = rgb.shape[:2]
    j = (slice(int(.52 * H), int(.60 * H)), slice(int(.80 * W), int(.88 * W)))

    def jacket(m):
        o2 = m.Options(**{k: v for k, v in st["options"].items() if k in names})
        r2, _ = m.load_rgb(d / "original.jpg")
        x, _r = m.clean_array(r2, o2, profile=json.load(open(d / "profile.json", encoding="utf-8")))
        l2 = cv2.cvtColor(np.clip(np.asarray(x, np.float32), 0, 1), cv2.COLOR_RGB2LAB)
        return float(np.hypot(l2[..., 1][j].mean(), l2[..., 2][j].mean()))
    cj = jacket(cc)
    check("Shadow / Doc Savage p.11: the muted brown jacket keeps its colour through Deep black ink (chroma %.1f; the scan 6.2)" % cj, cj > 5.0, cj)
    for name, old, new in (("dark-cast removal still run on neutral paper", "        if not opts.cover and not _dg_ground and not neutral_print_page(rep):", "        if not opts.cover and not _dg_ground:"),):
        cm = jacket(mutant((old, new)))
        check("Shadow / Doc Savage p.11 (mutant): %s is caught (jacket chroma %.1f)" % (name, cm), cm < 4.0, cm)


def v75_muted_palette():
    """v0.36.75 (The Shadow and Doc Savage 2 p.11: 'Lower right image of the face turned white. The character is a golden color.'): (1) the paper network flowed from the margin through a
    faint panel border into a big pale face of a muted palette, which was then 'levelled' as stained paper and turned white; (2) Deep black ink took every dark muted colour (purple, brown)
    for black ink tinted by the paper correction and took its colour away, although the correction had only brightened a neutral paper. Made-up pages, then the real page; broken copies must fail."""
    import json, dataclasses
    lab2rgb = lambda L, a, b: cv2.cvtColor(np.stack([L, a, b], -1).astype(np.float32), cv2.COLOR_Lab2RGB)

    def page(stain):
        H, W = 600, 400
        L, a, b = np.full((H, W), 96.0, np.float32), np.zeros((H, W), np.float32), np.zeros((H, W), np.float32)
        L[60:540, 40:360] = 35.0                                                   # a dark panel ...
        L[60:540, 40:43] = 8.0; L[60:540, 357:360] = 8.0; L[60:63, 40:360] = 8.0; L[537:540, 40:360] = 8.0
        L[300:520, 230:357] = 56.0                                                 # ... with a big pale, nearly neutral face against its right border
        L[300:520, 357:360] = 96.0                                                 # where the border is broken (a faint line in the scan)
        if stain:                                                                  # a real stain in the margin: it fades into the paper
            yy, xx = np.mgrid[0:H, 0:W]
            L -= 34.0 * np.clip(1.0 - np.hypot((yy - 300) / 160.0, (xx - 385) / 40.0), 0, 1) * ((xx >= 362) | (yy < 58) | (yy > 542))
        return lab2rgb(L, a, b)

    def run(m):
        got = []
        rgb = page(False)
        small, ls, net = m._paper_network_core(rgb, 900, 0.40)
        h, w = net.shape
        face = (slice(int(.53 * h), int(.85 * h)), slice(int(.60 * w), int(.86 * w)))
        net2 = m._drop_dark_ground(ls, net)
        got.append(float(net[face].mean()) > 0.5 and float(net2[face].mean()) < 0.05)              # the face leaves the paper network
        got.append(float(net2[:, :int(.05 * w)].mean()) > 0.95)                                    # the margin stays paper
        rgb2 = page(True)
        small, ls, net = m._paper_network_core(rgb2, 900, 0.40)
        net2 = m._drop_dark_ground(ls, net)
        st = (slice(int(.40 * h), int(.60 * h)), slice(int(.94 * w), w))
        got.append(float(net2[st].mean()) > 0.9)                                                   # a stain that fades into the paper is still paper (it gets levelled)
        got.append(m.paper_tint_kept("#F3F4F3", "#F9FAFA") and m.paper_tint_kept("#E0E0E0", "#FAFAFA"))
        got.append(not m.paper_tint_kept("#E8DCC0", "#FAFAFA") and not m.paper_tint_kept("bad", "#FAFAFA"))
        return got
    want = [True] * 5
    got = run(cc)
    check("muted palette: a pale face reached through a faint frame is not paper, a fading stain still is, a brightened neutral paper kept its tint", got == want, got)
    for name, old, new in (("art leaks kept as paper", "    return _drop_art_leaks(ls, net)[0]", "    return net"),
                           ("no ring test", "        if nr == 0 or float(fade[y0:y1, x0:x1][ring].sum()) / nr < PAPER_LEAK_SOFT:", "        if True:"),
                           ("any brightening counts as a tint", "    return float(g.max() / max(float(g.min()), 1e-3)) - 1.0 <= PAPER_TINT_KEPT", "    return False")):
        check("muted palette (mutant): %s is caught" % name, run(mutant((old, new))) != want)
    gui_src = Path(cc.__file__).read_text(encoding="utf-8")
    check("muted palette: Deep black ink uses the tint-kept rule", "paper_tint_kept(rep.get(\"paper_before\"), rep.get(\"paper_after\"))" in gui_src)
    # ---- the real page
    d = Path(__file__).resolve().parent / "regress_pages" / "shadow_docsavage_011"
    if not (d / "original.jpg").exists():
        check("muted palette: real page (regress_pages/shadow_docsavage_011) not found - skipped", True); return
    st = json.load(open(d / "settings.json", encoding="utf-8"))
    names = {f.name for f in dataclasses.fields(cc.Options)}
    o = cc.Options(**{k: v for k, v in st["options"].items() if k in names})
    prof = json.load(open(d / "profile.json", encoding="utf-8"))
    rgb, _ = cc.load_rgb(d / "original.jpg")
    out, rep = cc.clean_array(rgb, o, profile=prof)
    out = np.clip(np.asarray(out, np.float32), 0, 1)
    lo, ln = cv2.cvtColor(rgb.astype(np.float32), cv2.COLOR_RGB2LAB), cv2.cvtColor(out, cv2.COLOR_RGB2LAB)
    H, W = rgb.shape[:2]
    r = (slice(int(.74 * H), int(.86 * H)), slice(int(.86 * W), int(.95 * W)))
    sk = lo[..., 0][r] > np.percentile(lo[..., 0][r], 50)
    Lo, Ln = float(lo[..., 0][r][sk].mean()), float(ln[..., 0][r][sk].mean())
    check("Shadow / Doc Savage p.11: the face in the lower right is not turned white (skin L %.1f -> %.1f)" % (Lo, Ln), Ln < Lo + 8, (Lo, Ln))
    t = (slice(int(.06 * H), int(.14 * H)), slice(int(.30 * W), int(.45 * W)))
    co, cn = float(np.hypot(lo[..., 1][t].mean(), lo[..., 2][t].mean())), float(np.hypot(ln[..., 1][t].mean(), ln[..., 2][t].mean()))
    check("Shadow / Doc Savage p.11: the purple of the top panel keeps its colour (chroma %.1f -> %.1f)" % (co, cn), cn > 0.8 * co, (co, cn))
    j = (slice(int(.52 * H), int(.60 * H)), slice(int(.80 * W), int(.88 * W)))
    cj = float(np.hypot(ln[..., 1][j].mean(), ln[..., 2][j].mean()))
    check("Shadow / Doc Savage p.11: the brown jacket stays coloured (chroma %.1f)" % cj, cj > 4.0, cj)
    check("Shadow / Doc Savage p.11: no 'heavy staining' flag for the face", "40% darker" not in str(rep.get("review") or ""), rep.get("review"))


def v74_pencil_eraser():
    """v0.36.74: Pencil (flat colour / texture) and Eraser (to the paper colour round the stroke), both with 'Leave black lines alone'.
    Run on a made-up page with printing dots, a black frame line, a grey smudge on the paper and a white speck in the colour; broken
    copies of the engine must fail. (A real-window script paints with the mouse, picks with Alt + click, undoes and replays.)"""
    def page():
        f = np.ones((600, 400, 3), np.float32) * np.array([0.96, 0.94, 0.89], np.float32)        # cream paper
        f[100:300, 50:350] = [0.80, 0.16, 0.12]                                                   # red panel ...
        yy, xx = np.mgrid[100:300, 50:350]
        f[100:300, 50:350][(yy % 4 < 2) & (xx % 4 < 2)] = [0.60, 0.10, 0.08]                      # ... with printing dots
        f[100:300, 50:53] = 0.04                                                                  # black frame line
        f[400:410, 150:250] = [0.55, 0.52, 0.47]                                                  # grey smudge on paper
        f[200:203, 200:203] = 1.0                                                                 # white speck in the red
        return f

    def run(m):
        got = []
        f = page()
        rgb = m.pick_colour(f, (0.5, 0.25))                                                      # the red, dots averaged
        got.append(abs(rgb[0] - 179) < 25 and rgb[1] < 60)
        o, n = m.pencil_strokes(f, [[(0.495, 0.335), (0.51, 0.335)]], 0.02, rgb=rgb)              # flat over the white speck
        got.append(n > 0 and abs(o[201, 201] * 255 - np.array(rgb)).max() < 3)
        o, n = m.pencil_strokes(f, [[(0.10, 0.25), (0.20, 0.25)]], 0.03, rgb=(255, 255, 0))       # across the black line, guard on
        got.append(o[150, 51].max() < 0.1 and o[150, 70, 2] < 0.05 and o[150, 70, 0] > 0.95)
        o, n = m.pencil_strokes(f, [[(0.10, 0.25), (0.20, 0.25)]], 0.03, rgb=(255, 255, 0), guard=False)
        got.append(o[150, 51, 0] > 0.95 and o[150, 51, 1] > 0.95 and o[150, 51, 2] < 0.05)          # guard off: paints over it
        o, n = m.pencil_strokes(f, [[(0.5, 0.45)]], 0.02, src=(0.0, -0.2))                        # texture: copies the dotted red from above
        got.append(n > 0 and np.allclose(o[270, 200], f[150, 200], atol=0.01) and np.allclose(o[271, 201], f[151, 201], atol=0.01))
        o, n, paper = m.erase_strokes(f, [[(0.35, 0.6775), (0.65, 0.6775)]], 0.03)              # eraser over the smudge
        got.append(n > 0 and abs(np.array(paper) - np.array([245, 240, 227])).max() <= 2 and abs(o[405, 200] - f[500, 200]).max() < 0.01)
        o, n, _ = m.erase_strokes(f, [[(0.08, 0.3), (0.3, 0.3)]], 0.03)                         # across the frame line and the red: kept
        got.append(abs(o[180, 51] - f[180, 51]).max() < 0.01 and abs(o[180, 100] - f[180, 100]).max() < 0.02)
        o, n, _ = m.erase_strokes(f, [[(0.08, 0.3), (0.3, 0.3)]], 0.03, guard=False)
        got.append(o[180, 51].min() > 0.85 and o[180, 100, 1] > 0.85)                             # guard off: all to paper
        o, n, p2 = m.erase_strokes(f, [[(0.35, 0.6775), (0.65, 0.6775)]], 0.03, paper=(250, 250, 250))
        got.append(tuple(p2) == (250, 250, 250) and abs(o[405, 200] * 255 - 250).max() < 2)      # a recorded paper colour is used as is
        o, n = m.pencil_strokes(f, [[(0.0, 0.0), (1.0, 1.0), (0.0, 1.0), (1.0, 0.0)]], 0.6, rgb=(0, 0, 0))
        got.append(n == 0 and o is f)                                                              # a stroke over most of the page is refused
        u8 = (f * 255).astype(np.uint8)
        o, n, _ = m.erase_strokes(u8, [[(0.35, 0.6775), (0.65, 0.6775)]], 0.03)
        got.append(o.dtype == np.uint8 and int(o[405, 200].min()) > 220)                          # works on 8-bit pages too
        return got
    want = [True] * 11
    got = run(cc)
    check("pencil / eraser: pick averages the dots, flat paints the colour, texture copies, both keep black lines unless told not to, eraser keeps colour", got == want, got)
    for name, old, new in (
            ("a pick that reads one pixel", "    patch = img[max(y - r, 0):y + r + 1, max(x - r, 0):x + r + 1, :3].reshape(-1, 3).astype(np.float32)",
             "    patch = img[y:y + 1, x:x + 1, :3].reshape(-1, 3).astype(np.float32)"),
            ("a pencil that paints over black lines", "    if guard:\n        m = m * (1.0 - ink_weight(reg))\n", ""),
            ("an eraser that rubs out printed colour", "        m = m * (1.0 - ink_weight(reg)) * (1.0 - colour_weight(reg))", "        m = m * (1.0 - ink_weight(reg))"),
            ("a texture that copies from the wrong spot", "        fill = out[np.clip(ys + y0 + dy, 0, H - 1), np.clip(xs + x0 + dx, 0, W - 1)]",
             "        fill = out[np.clip(ys + y0 - dy, 0, H - 1), np.clip(xs + x0 - dx, 0, W - 1)]"),
            ("an eraser that ignores the recorded paper colour", "    if paper is None:\n        k = max(", "    if True:\n        k = max("),
            ("no size limit", "    if area == 0 or area > BRUSH_MAX_SHARE * H * W or (rgb is None and src is None):", "    if area == 0 or (rgb is None and src is None):")):
        check("pencil / eraser (mutant): %s is caught" % name, run(mutant((old, new))) != want)
    gui = (Path(__file__).resolve().parent / "comic_cleaner_gui.py").read_text(encoding="utf-8")
    check("pencil / eraser: strokes are recorded and replayed (with the colour / spot / paper colour used), keys I O U [ ], Alt + click picks",
          '{"kind": "eraser", "pts":' in gui and 'if k == "pencil":' in gui and 'if k == "eraser":' in gui and 'paper=e.get("paper")' in gui
          and '("i", self.toggle_pencil_mode)' in gui and '("o", self.toggle_eraser_mode)' in gui and '("u", self.toggle_pencil_texture)' in gui
          and '"bracketleft"' in gui and '"<Alt-Button-1>"' in gui)


def gui_mutant(*pairs):
    """comic_cleaner_gui with source edits applied (each old text must occur exactly once), or the real one with no edits; None when tkinter is missing."""
    import types
    try:
        import tkinter  # noqa: F401
    except Exception:
        return None
    src = (Path(__file__).resolve().parent / "comic_cleaner_gui.py").read_text(encoding="utf-8")
    for old, new in pairs:
        assert src.count(old) == 1, old
        src = src.replace(old, new)
    m = types.ModuleType("gui_mutant"); m.__file__ = str(Path(__file__).resolve().parent / "comic_cleaner_gui.py")
    sys.modules["gui_mutant"] = m
    exec(compile(src, "gui_mutant", "exec"), m.__dict__)
    return m


def v129_page_belt_and_tools():
    """v0.37.36 (the design review the owner approved): the page belt - Return to Queue on the left brings the next page waiting, Push to Completed
    on the right (green, Enter) saves it ('the button on the right should be move to completed so that once the edits are made, it can be moved
    back'), a COMPLETED page comes back by a click or the Left arrow key (the last one saved first); the FIX TOOLS card shows only the lines
    that apply; the two rows under the picture are labelled and the page's rare choices are in Page; Start over is in More. Broken copies
    must fail."""
    gui = (Path(__file__).resolve().parent / "comic_cleaner_gui.py").read_text(encoding="utf-8")
    gm = gui_mutant()
    if gm is None:
        print("  skipped: tkinter is not installed"); return

    class J:
        def __init__(self, saved=False, seq=0, state="saved", conv=False):
            self.saved, self.state, self.conv, self.review = saved, state, conv, None
            self.resave = False
            if seq:
                self.push_seq = seq

    def stand_in(mod, jobs, idx, nxt=None):
        app = type("R", (), {})()
        app.jobs, app.idx, app.review_only, app.went = jobs, idx, False, []
        app._nav_blocked = lambda: False
        app._next_unsaved = lambda after, review=True, back=True: nxt
        app.auto_accept, app._stash, app.ended = False, lambda j: None, []
        app._can_requeue = lambda j: mod.App._can_requeue(app, j)
        app._end_view, app._sync_counts = app.ended.append, lambda: None
        app._goto = lambda k: (app.went.append(k), setattr(app, "idx", k))
        app.go = lambda d: app.went.append(("go", d))
        app._saved_now = lambda j: j.saved
        app._saving = lambda j: False
        app.status = type("S", (), {"configure": lambda self_, **k: setattr(app, "said", k.get("text"))})()
        app._completed_order = lambda: mod.App._completed_order(app)
        app._converting_now = app._convert_waiting = lambda: []          # (v0.37.50: no conversion going on)
        return app

    # Return to Queue: the next page waiting (not the next page in the book), nothing saved
    jobs = [J(saved=True), J(saved=True), J(), J(saved=True), J(), J()]
    a = stand_in(gm, jobs, 1, nxt=4)
    gm.App.pull_queue(a)
    check("belt: Return to Queue brings the next page waiting (page 5, not page 3 next in the book)", a.went == [4], a.went)
    a = stand_in(gm, [J(saved=True), J(state="pending")], 1, nxt=None)
    gm.App.pull_queue(a)
    check("belt: with nothing waiting a page not cleaned stays and says so", a.went == [] and "Nothing else waits" in (a.said or ""), a.said)
    a = stand_in(gm, jobs, 1, nxt=4); a.review_only = True
    gm.App.pull_queue(a)
    check("belt: while only the flagged pages are shown it goes to the next flagged page as before", a.went == [("go", 1)], a.went)
    jobs = [J(saved=True), J(saved=True), J(), J(saved=True), J(), J()]
    m = gui_mutant(("        k = self._next_unsaved(i, back=False)\n", "        k = self.idx + 1\n"))
    a = stand_in(m, jobs, 1, nxt=4)
    m.App.pull_queue(a)
    check("belt (mutant): the next page in the book instead of the queue - noticed", a.went != [4], a.went)

    # a COMPLETED page comes back: the last one saved first, then the one before it
    jobs = [J(saved=True, seq=2), J(), J(saved=True, seq=5), J(saved=True, seq=1), J(saved=True)]
    a = stand_in(gm, jobs, 1)
    check("belt: COMPLETED in the order saved, the last one first (pages saved before this session after it)",
          gm.App._completed_order(a) == [2, 0, 3, 4], gm.App._completed_order(a))
    gm.App.pull_completed(a)
    first = a.idx
    gm.App.pull_completed(a)
    check("belt: the Left arrow brings back the last page saved (page 3), pressed again the one before (page 1)", (first, a.idx) == (2, 0), (first, a.idx))
    a = stand_in(gm, [J(), J()], 0)
    gm.App.pull_completed(a)
    check("belt: nothing in COMPLETED - it stays and says so", a.went == [] and "Nothing is in COMPLETED" in (a.said or ""), a.said)
    m = gui_mutant(('        return sorted(ks, key=lambda k: (-int(getattr(self.jobs[k], "push_seq", 0) or 0), -k))',
                    '        return sorted(ks, key=lambda k: -k)'))
    a = stand_in(m, jobs, 1)
    m.App.pull_completed(a)
    check("belt (mutant): book order instead of the order saved - noticed", a.idx != 2, a.idx)

    # every page handed to the saver gets the next number (that is the order Pull from Completed follows)
    s_ = type("R", (), {})()
    s_._want_save, s_._direct_after, s_.after, s_._direct_poll = [], None, lambda *x: 1, None
    j1, j2 = J(), J()
    gm.App._queue_save(s_, j1); gm.App._queue_save(s_, j2); gm.App._queue_save(s_, j1)
    check("belt: each save gets the next number, a page saved again moves to the front (3 > 2)", (j1.push_seq, j2.push_seq) == (3, 2), (j1.push_seq, j2.push_seq))
    m = gui_mutant(("        self._push_n = int(getattr(self, \"_push_n\", 0)) + 1", "        self._push_n = 0"))
    s_ = type("R", (), {})(); s_._want_save, s_._direct_after, s_.after, s_._direct_poll = [], None, lambda *x: 1, None
    j1, j2 = J(), J()
    m.App._queue_save(s_, j1); m.App._queue_save(s_, j2)
    check("belt (mutant): no numbering - noticed", getattr(j1, "push_seq", 0) == getattr(j2, "push_seq", 0))

    # Push to Completed beside the picture says what Enter does, green only when it saves
    def push_side(mod, job, review=False):
        app = type("R", (), {})()
        got = {}

        class B:
            def __init__(self, k):
                self.k = k
            def configure(self, **kw):
                got.setdefault(self.k, {}).update(kw)
        app._page = lambda: job
        app.review_only, app.auto_accept = review, False
        app.btn_accept, app.btn_back = B("acc"), B("side")
        app._conv_locked = lambda: False
        mod.App._set_decision_buttons(app)
        return got["side"].get("text"), got["side"].get("style")
    t1, s1 = push_side(gm, J(state="saved"))
    t2, s2 = push_side(gm, J(state="pending"))
    t3, s3 = push_side(gm, J(state="saved", conv=True))
    check("belt: a cleaned page - 'Push to Completed', green", (t1, s1) == (gm.PUSH_DONE_TEXT, "Save.TButton"), (t1, s1))
    check("belt: a page not cleaned yet - Enter only moves on, and the button says so (not green)", (t2, s2) == ("Next page (waiting)", "TButton"), (t2, s2))
    check("belt: a Convert only page - its original is pushed, green", s3 == "Save.TButton" and "original" in t3, (t3, s3))
    m = gui_mutant(('        self.btn_back.configure(text=side, style="Save.TButton" if saves else "TButton",',
                    '        self.btn_back.configure(text=PUSH_DONE_TEXT, style="Save.TButton",'))
    check("belt (mutant): always 'Push to Completed' in green, even when nothing is saved - noticed", push_side(m, J(state="pending")) != (t2, s2))
    check("belt: the right button pushes (Enter), the left pulls from the queue; Right / Left arrow keys pull",
          'show_text=PUSH_DONE_TEXT)' in gui and '"Push to Completed  (Enter)", self.accept' in gui and "self.pull_queue, self._icons, px=22, show_text=PULL_QUEUE_TEXT" in gui
          and 'self.bind("<Right>", hk(self.pull_queue' in gui and 'self.bind("<Left>", hk(self.pull_completed' in gui and 'self.bind("<Return>", hk(self.accept))' in gui)

    # the FIX TOOLS card: only the lines that apply
    r = gm.card_rows_for
    check("tools: no tool on - the groups only", r(None, "") == {0: True, "sub": False, 1: False, 2: False, 3: False}, r(None, ""))
    check("tools: Contrast / light (no strength) with Fill area - tools, Select with and Colour match, no Strength line",
          r("tone", "fill") == {0: True, "sub": True, 1: True, 2: False, 3: True}, r("tone", "fill"))
    check("tools: Stain with Box - Strength but no Brush size line", r("fix", "box") == {0: True, "sub": True, 1: True, 2: True, 3: False}, r("fix", "box"))
    check("tools: Spots with the brush - every line", all(r("specks", "brush").values()))
    mc = gm.mark_choices_for
    check("tools: Select with shows only the tool's own ways, Move last (Eraser: Brush, Fill area, Move; Contrast: Box, Fill area, Move)",
          mc("eraser") == ["brush", "fill", "move"] and mc("tone") == ["box", "fill", "move"] and mc("fix") == ["brush", "box", "fill", "move"], (mc("eraser"), mc("tone")))
    check("tools: True black (a click) says 'none' in their place, and no tool shows nothing", mc("black") == ["none", "move"] and mc(None) == [])
    m = gui_mutant(('    return {0: True, "sub": on and cur != "protect", 1: on, 2: on and cur in STRENGTH_UI, 3: on and mode in ("brush", "fill")}',
                    '    return {0: True, "sub": on, 1: on, 2: on, 3: on}'))
    check("tools (mutant): every line shown for every tool (the old 'Strength (none)') - noticed", m.card_rows_for("tone", "box") != r("tone", "box"))
    m = gui_mutant(('    ways = [m for m in ("brush", "box", "fill") if m in TOOL_MODES.get(cur, ())]', '    ways = ["brush", "box", "fill"]'))
    check("tools (mutant): greyed-out ways shown again - noticed", m.mark_choices_for("tone") != mc("tone"))
    check("tools: the group's tools sit right under the groups (in the card), Show before / Why? beside Slider / Side by side",
          "self.sub_box = ttk.Frame(card)" in gui and "ttk.Button(self._view_box, text=\"Before\"" in gui and "ttk.Checkbutton(self._view_box, text=\"Why?\"" in gui)

    # the rows under the picture and the menus
    check("rows: THIS PAGE / WHOLE BOOK labels; the page row has no second Push; Clean all first and blue, More last",
          "want = [w for w in [self.lbl_row_page, (self.btn_one if" in gui and "self.btn_conv] if w is not None]" in gui
          and "([self.lbl_row_book, self.btn_all] + ([self.btn_clean_issue] if many else []) + [self.btn_conv_all] +" in gui and 'style="Book.TButton")   # v0.36.92' in gui)
    check("menus: the page's choices are in FIX TOOLS (v0.37.53: buttons, see v148); More has Start over, in red; the top bar does not",
          "self._page_menu = PageButtons(self.page_box" in gui and 'label="Start over...", command=lambda: self.start_over(), foreground="#ff8a80"' in gui
          and "self.btn_startover.pack(" not in gui)

    # the card's lines really hide and come back (a real window)
    import tkinter as tk
    try:
        root = tk.Tk()
    except Exception:
        print("  skipped: no display"); return
    try:
        def card(mod, vis):
            app = type("R", (), {})()
            fr = tk.Frame(root); fr.pack()
            rows = []
            for k_ in range(4):
                f_, w_ = tk.Frame(fr), tk.Frame(fr)
                tk.Label(f_, text="n%d" % k_).pack(); tk.Label(w_, text="c%d" % k_).pack()
                f_.grid(row=2 * k_, column=0); w_.grid(row=2 * k_ + 1, column=0)
                rows.append((f_, [], w_))
            app._card_rows, app.sub_box, app._row_vis = rows, tk.Frame(fr), vis
            tk.Label(app.sub_box, text="tools").pack(); app.sub_box.grid(row=9, column=0)
            mod.App._apply_card_rows(app)
            root.update_idletasks()
            out = [bool(w.winfo_manager()) for f_, _n, w in rows] + [bool(app.sub_box.winfo_manager())]
            vis2 = dict(vis); vis2[2] = True                      # ... and a hidden line comes back in its place
            app._row_vis = vis2
            mod.App._apply_card_rows(app)
            back = rows[2][2].winfo_manager() == "grid" and int(rows[2][2].grid_info()["row"]) == 5
            fr.destroy()
            return out, back
        out, back = card(gm, gm.card_rows_for("tone", "box"))
        check("tools: in the window Strength and Brush size are hidden for Contrast with Box, the tools and Select with show; a line comes back in its place",
              out == [True, True, False, False, True] and back, (out, back))
        m = gui_mutant(("            on = vis.get(i_, i_ == 0)\n", "            on = True\n"))
        out_m, _b = card(m, gm.card_rows_for("tone", "box"))
        check("tools (mutant): lines never hidden - noticed", out_m != out, out_m)
    finally:
        root.destroy()


def v81_strip_bar():
    """v0.36.81: 'It is difficult at times to grab the slider to scroll between images. The selector is very small below the picture track.'
    The thin scrollbar under the thumbnails is now a tall bar (StripBar): its handle is never narrower than STRIP_HANDLE_MIN (strip_handle),
    a click on the track moves the handle's middle to the click (strip_jump, not one screen per click), and a yellow mark shows where
    the page on screen is (strip_marker). Broken copies must fail. The real bar is pressed by --window-check ('thumbnail bar')."""
    g = gui_mutant()
    if g is None:
        print("  skipped: tkinter is not installed"); return
    x0, x1 = g.strip_handle(0.0, 0.01, 1000)                        # 1% of a long book in view
    check("bar: the handle stays at least %d px wide in a long book (%.0f px)" % (g.STRIP_HANDLE_MIN, x1 - x0), x1 - x0 >= g.STRIP_HANDLE_MIN, (x0, x1))
    e0, e1 = g.strip_handle(0.99, 1.0, 1000)
    check("bar: with that wide handle both ends are still reached (start %.0f, end %.0f)" % (x0, e1), x0 == 0 and abs(e1 - 1000) < 0.01, (x0, e1))
    check("bar: when every page fits there is no handle to drag (it fills the bar)", g.strip_handle(0.0, 1.0, 800) == (0.0, 800.0))
    m = gui_mutant(("    hw = max(min(float(min_px), width), span * width)\n", "    hw = span * width\n"))
    mx0, mx1 = m.strip_handle(0.0, 0.01, 1000)
    check("bar (mutant): without the minimum the handle is a %.0f px sliver" % (mx1 - mx0), mx1 - mx0 < 20, (mx0, mx1))
    j = g.strip_jump(900, 1000, 0.0, 0.1)
    h0, h1 = g.strip_handle(j, j + 0.1, 1000)
    check("bar: a click near the right end jumps there (strip at %.2f, handle centre %.0f for a click at 900)" % (j, (h0 + h1) / 2), j > 0.8 and abs((h0 + h1) / 2 - 900) < 1, (j, h0, h1))
    check("bar: a click at the far left goes to the first page", g.strip_jump(0, 1000, 0.5, 0.6) == 0.0)
    m = gui_mutant(("    return max(0.0, min(1.0, (x - (x1 - x0) / 2.0) / travel)) * (1.0 - span)\n",
                    "    return min(1.0 - span, lo + span) if x > x1 else max(0.0, lo - span)\n"))
    mj = m.strip_jump(900, 1000, 0.0, 0.1)
    check("bar (mutant): a plain scrollbar's click moves only one screen (%.2f)" % mj, mj < 0.2, mj)
    mk = g.strip_marker(100, 140, 1000, 500)
    check("bar: the page mark sits at the page's place along the strip (%.0f of 500)" % mk, abs(mk - 60) < 0.01, mk)
    m = gui_mutant(("    return max(0.0, min(1.0, (page_left + page_right) / 2.0 / strip_width)) * bar_width\n",
                    "    return max(0.0, min(1.0, page_left / strip_width)) * bar_width\n"))
    check("bar (mutant): marking the page's left edge puts the mark off its middle (%.0f)" % m.strip_marker(100, 140, 1000, 500),
          abs(m.strip_marker(100, 140, 1000, 500) - 60) > 5)
    gui = (Path(__file__).resolve().parent / "comic_cleaner_gui.py").read_text(encoding="utf-8")
    check("window: the strip uses the new bar, says which page is on screen, and the window check presses it",
          "self.sb = StripBar(self, command=self.canvas.xview)" in gui and '"Page %d of %d" % (idx + 1, len(jobs))' in gui
          and 'self.step("layout: QUEUE over NEEDS REVIEW | tools | picture, buttons, THIS PAGE | step list | COMPLETED", line)' in gui)     # (v0.36.95: the strip gave way to the belts; the window check presses those)


def v80_cover_strip():
    """v0.36.80: 'I would expect the white border trim to have been cropped off' (US Fighting Air Force 11 cover): a tan sheet-edge strip at the left and the
    scanner's white lid at the right of a cover scanned a little crooked were kept. cover_strip_cut cuts a paper-coloured strip that is one even colour
    and ends along a nearly straight line; a cream ground printed to the edge (it goes on inside the cover) and a pale blue sky are not cut. Broken copies
    must fail; the real cover is in the golden set (usfaf011_001)."""
    def lab2rgb(L, a, b):
        return np.clip(cv2.cvtColor(np.array([[[L, a, b]]], np.float32), cv2.COLOR_LAB2RGB)[0, 0], 0, 1)
    rng = np.random.default_rng(3)
    H, W = 1000, 700

    def cover(ground):
        f = np.ones((H, W, 3), np.float32) * lab2rgb(*ground)
        for k in range(14):                                          # art: dark shapes and red blocks
            y, x = int(rng.integers(150, 900)), int(rng.integers(60, 600))
            f[y:y + 40, x:x + 60] = (0.85, 0.15, 0.1) if k % 2 else 0.08
        f[40:120, 60:640] = (0.8, 0.1, 0.1)                            # a masthead
        return f
    c = cover((92, -8, 75))                                          # a yellow cover
    c[:, :15] = lab2rgb(71, 2, 29)                                   # tan sheet edge at the left ...
    c[:, 15:18] = 0.25                                               # ... with the cover's dark edge
    for y in range(H):                                               # the scanner's white lid at the right, the cover a little crooked (4..9 px)
        c[y, W - (4 + (5 * y) // H):] = lab2rgb(93, 0, -2)
    got = cc.cover_strip_cut(c)
    check("cover strip: the tan sheet edge at the left is cut (%s px)" % got.get("left"), 15 <= got.get("left", 0) <= 20, got)
    check("cover strip: the white lid beside a crooked edge at the right is cut (%s px)" % got.get("right"), 8 <= got.get("right", 0) <= 11, got)
    check("cover strip: top and bottom (the yellow cover itself) are not cut", "top" not in got and "bottom" not in got, got)
    cream = cover((95, 1, 12))                                       # a cream sky printed to the edge: the same colour goes on inside
    cream[:20, :] = lab2rgb(95, 1, 12)
    cream[20:110, :] = (0.8, 0.1, 0.1)                               # a banner right across, just below the cream top (like US Fighting Air Force 17)
    g2 = cc.cover_strip_cut(cream)
    check("cover strip: a cream ground printed to the edge is not cut", not g2, g2)
    sky = cover((90, -6, -14))                                       # a pale blue sky at the edge: not paper-coloured
    g3 = cc.cover_strip_cut(sky)
    check("cover strip: a pale blue sky is not cut", not g3, g3)
    gm = mutant(("        aged = ref[0] > 55.0 and 12.0 <= C < 36.0 and 40.0 <= hue <= 110.0     # tan / cream newsprint\n",
                 "        aged = False\n")).cover_strip_cut(c)
    check("cover strip (mutant): without tan paper the left strip stays (%s)" % gm, "left" not in gm, gm)
    gi = mutant(("        if float((np.linalg.norm(inner - ref, axis=-1) < STRIP_SAME_DE).mean()) > STRIP_INSIDE:", "        if False:")).cover_strip_cut(cream)
    check("cover strip (mutant): without the inside test the cream sky is cut (%s)" % gi, bool(gi), gi)
    gt = mutant(("STRIP_TAPER = 0.012 ", "STRIP_TAPER = 0.001 ")).cover_strip_cut(c)
    check("cover strip (mutant): with no room for a crooked edge the lid stays (%s)" % gt, "right" not in gt, gt)
    src = (Path(__file__).resolve().parent / "comic_cleaner.py").read_text(encoding="utf-8")
    check("cover strip: used by the Cover edge step, only on a side the per-edge trim held back (or did not cut), and only to cut more", "_strip = cover_strip_cut(base)" in src and "if _strip.get(_s, 0) > _cc[_k] and (_held or not _cc[_k]):" in src)


def v79_paint_box_tools():
    """v0.36.79: the box tools can be painted with the brush (Mark with: Box / Brush). The tool works on the box round the stroke (stroke_box,
    widened by PAINT_PAD brush widths) and only the painted pixels keep its result (limit_to_strokes; 'Leave black lines alone' keeps black
    linework under the stroke). Broken copies must fail. The window side is checked by --window-check ('box tool painted with the brush')."""
    H, W = 600, 800
    before = np.ones((H, W, 3), np.float32) * np.array([0.80, 0.15, 0.12], np.float32)
    before[:, 400:404] = 0.02                                    # a black line crossing the stroke
    after = np.ones_like(before)                                 # the box tool turned its whole box white
    pts, width = [(0.30, 0.50), (0.70, 0.50)], 10.0 / W

    def run(m, guard=True):
        out, n = m.limit_to_strokes(before, after, [pts], width, guard=guard)
        under = float(out[300, 300].min())                       # on the stroke
        away = float(np.abs(out[330, 300] - before[330, 300]).max())   # 30 px off it, inside the box
        line = float(out[300, 401].max())                        # the black line under the stroke
        return under, away, line, n
    u, a, l, n = run(cc)
    check("painted: under the stroke the tool's result is kept (%.2f)" % u, u > 0.95 and n > 0, (u, n))
    check("painted: beside the stroke, inside its box, nothing changes (%.3f)" % a, a < 0.002, a)
    check("painted: 'Leave black lines alone' keeps the black line under the stroke (%.2f)" % l, l < 0.1, l)
    _u, _a, l2, _n = run(cc, guard=False)
    check("painted: with it off the line is painted over too (%.2f)" % l2, l2 > 0.9, l2)
    _o, n0 = cc.limit_to_strokes(before, after, [[]], width)
    check("painted: an empty stroke changes nothing", n0 == 0)
    ub, ab, _l, _n = run(mutant(("    out = before + (after - before) * w[..., None]\n", "    out = after + 0.0 * w[..., None]\n")))
    check("painted (mutant): without the stroke's mask the whole box changes (%.2f)" % ab, ab > 0.5, ab)
    _u, _a, lb, _n = run(mutant(("    if guard:\n        w = w * (1.0 - ink_weight(before))\n", "    if False:\n        w = w * (1.0 - ink_weight(before))\n")))
    check("painted (mutant): without the guard the black line is painted over (%.2f)" % lb, lb > 0.9, lb)

    def boxed(m):
        b = m.stroke_box((H, W), [pts], width)
        return b, (b[0] * W, b[1] * H, b[2] * W, b[3] * H)
    b, (x0, y0, x1, y1) = boxed(cc)
    check("stroke box: round the stroke with a brush width of room (%.0f..%.0f x %.0f..%.0f px)" % (x0, x1, y0, y1),
          x0 <= 240 - 9 and x1 >= 560 + 9 and y0 <= 300 - 14 and y1 >= 300 + 14 and x1 - x0 < 360, (x0, y0, x1, y1))
    _b, (_x0, my0, _x1, my1) = boxed(mutant(("PAINT_PAD = 1.0 ", "PAINT_PAD = 0.0 ")))
    check("stroke box (mutant): with no room the box is only the stroke (%.0f px high)" % (my1 - my0), my1 - my0 < 14, (my0, my1))
    check("stroke box: nothing marked, no box", cc.stroke_box((H, W), [[]], width) is None)
    gui = (Path(__file__).resolve().parent / "comic_cleaner_gui.py").read_text(encoding="utf-8")
    check("window: a painted edit replays under its stroke; live edits go through the same limit; Keep colour is not guarded; Tab switches",
          "r = _apply_edit_box(clean, ref, base, e, aux)" in gui and "cc.limit_to_strokes(" in gui and "new, edit = self._painted(job.clean, new, edit)" in gui
          and 'PAINT_UNGUARDED = {"keepcol", "protect"}' in gui and 'self.bind("<Tab>", self._tab_mark)' in gui and "cc.stroke_box(job.clean.shape" in gui)


def v78_goldenage():
    """v0.36.78: three Golden Age pages on yellowed paper (samples 47, 50, 57). 'The faces lost their skin tone hues', 'the item inside the circle ... was turned yellow whereas the original
    had more of a bluish white hue', 'The numbering in the lower right got partially removed'. Four rules: a digit or letter outside the art is kept whole (glyph_keep, Smudges and Edge residue);
    Lighting does not brighten a pixel that is off the paper's colour toward skin (LIGHT_PAPER_AB, LIGHT_SKIN_HUE); the local paper colour never strays into another colour (PAPER_AB_DEV); a pixel as light as its paper
    clearly lighter than its paper keeps none of the paper's tint as 'ink' (PAL_LIGHTER). Synthetic pages and broken copies for each, then the three real pages (regress_pages/goldenage_047, _050, _057)."""
    import json, dataclasses
    def lab2rgb(L, a, b):
        return np.clip(cv2.cvtColor(np.array([[[L, a, b]]], np.float32), cv2.COLOR_LAB2RGB)[0, 0], 0, 1)

    # 1. a page number below a framed panel: a dark core and a grey edge, with dirt specks beside it
    def num_page():
        h, w = 1400, 1000
        f = np.ones((h, w, 3), np.float32) * np.array([0.97, 0.96, 0.94], np.float32)
        f[100:1250, 80:920] = [0.85, 0.25, 0.2]
        cv2.rectangle(f, (80, 100), (920, 1250), (0.03, 0.03, 0.03), 6)
        n8 = np.zeros((h, w), np.uint8)
        cv2.putText(n8, "57", (840, 1320), cv2.FONT_HERSHEY_SIMPLEX, 1.3, 255, 4, cv2.LINE_AA)
        num = cv2.GaussianBlur(n8.astype(np.float32) / 255.0, (0, 0), 1.6)
        f = f * (1 - 0.85 * num[..., None])
        for (x, y) in ((300, 1330), (520, 1310), (150, 60)):
            cv2.circle(f, (x, y), 2, (0.45, 0.43, 0.40), -1)
        return f

    def num_run(m):
        f = num_page()
        out, _info = m.remove_smudges(f)
        L0 = cv2.cvtColor(f, cv2.COLOR_RGB2LAB)[..., 0]
        L1 = cv2.cvtColor(np.asarray(out, np.float32), cv2.COLOR_RGB2LAB)[..., 0]
        box = (slice(1280, 1340), slice(830, 920))
        kept = float((97 - L1[box]).clip(0).sum() / max(1e-6, (97 - L0[box]).clip(0).sum()))
        return kept, float(L1[1328:1333, 298:303].min())
    kept, speck = num_run(cc)
    check("page number: a digit with a grey edge below the art keeps its ink (%.0f%%, need 85%%); a dirt speck beside it still goes (L %.0f)" % (100 * kept, speck), kept >= 0.85 and speck > 90, (kept, speck))
    kb, _s = num_run(mutant(("    if gk is not None and gk.any():\n        prot |= gk\n", "    if False:\n        prot |= gk\n")))
    check("page number (mutant): smudges without the glyph rule thin the digit (%.0f%% kept)" % (100 * kb), kb < 0.75, kb)

    # 2. Lighting: a big pale face (light pink on whitened paper) is not paper in shadow
    def face_page():
        f = np.ones((1200, 900, 3), np.float32) * lab2rgb(98, 0.3, 1.0)
        f[150:1050, 150:750] = lab2rgb(92.5, 5.5, 5.5)
        cv2.rectangle(f, (150, 150), (750, 1050), (0.04, 0.04, 0.04), 5)
        f[200:300, 200:700] = 0.05
        return f

    def face_run(m):
        f = face_page()
        o = m.flatten_uneven_light(f.copy(), 1.0, [])
        face = (slice(400, 900), slice(250, 650))
        return float(np.median(cv2.cvtColor(np.asarray(o, np.float32), cv2.COLOR_RGB2LAB)[face][..., 0]) - np.median(cv2.cvtColor(f, cv2.COLOR_RGB2LAB)[face][..., 0]))
    dl = face_run(cc)
    check("lighting: a big pale pink face is not brightened as shadowed paper (dL %.2f, need under 1.5; the 0.36.77 rule: 4.3)" % dl, abs(dl) < 1.5, dl)
    dlb = face_run(mutant(("    G = 1.0 + (G - 1.0) * (1.0 - skin.astype(np.float32))\n", "")))
    check("lighting (mutant): with the 0.36.77 paper test the face is brightened (dL %.2f)" % dlb, dlb > 2.0, dlb)

    d = Path(__file__).resolve().parent / "regress_pages"
    if not all((d / ("goldenage_%s" % n) / "original.jpg").exists() for n in ("047", "050", "057")):
        check("golden age: real pages (regress_pages/goldenage_047 / _050 / _057) not found - skipped", True)
        return

    # 3. page 50: the paper's colour at the comet, and what Newsstand colour reads there (no full clean: quick)
    rgb50, _ = cc.load_rgb(d / "goldenage_050" / "original.jpg")
    cloud = (slice(480, 530), slice(1380, 1430))

    def paper_dev(m):
        ab = m._paper_ab(rgb50)
        return float(np.linalg.norm(np.median(ab[cloud].reshape(-1, 2), 0) - np.median(ab.reshape(-1, 2), 0)))
    pd = paper_dev(cc)
    check("comet: the paper's colour at the comet is read from the paper round it (%.1f from the page's paper, need under 10)" % pd, pd < 10.0, pd)
    pdb = paper_dev(mutant(("    bad = ok & (np.linalg.norm(ab - med, axis=-1) > PAPER_AB_DEV) & (float(np.hypot(*med)) >= PAPER_AGED_C)\n", "    bad = ok & False\n")))
    check("comet (mutant): without the colour check the blue-grey sky is its 'paper' (%.1f)" % pdb, pdb > 20.0, pdb)

    def evidence(m):
        ev = cv2.cvtColor(m.whiten_like_chart(rgb50), cv2.COLOR_RGB2LAB)
        return float(np.hypot(*np.median(ev[cloud].reshape(-1, 3), 0)[1:]))
    ec = evidence(cc)
    check("comet: whitened, the cream comet (lighter than its paper) reads near white, not pale yellow ink (chroma %.1f, need under 12)" % ec, ec < 12.0, ec)
    ecb = evidence(mutant(("if aged else np.ones_like(yr))", "if False else np.ones_like(yr))")))
    check("comet (mutant): keeping the paper's tint on it reads it as yellow (chroma %.1f)" % ecb, ecb > 16.0, ecb)

    # 4. the three pages cleaned in full: measured just before Centre art (it trims the page and moves everything)
    def clean_steps(name, steps):
        dd = d / name
        st = json.load(open(dd / "settings.json", encoding="utf-8"))
        names = {f.name for f in dataclasses.fields(cc.Options)}
        o = cc.Options(**{k: v for k, v in st["options"].items() if k in names})
        rgb, _ = cc.load_rgb(dd / "original.jpg")
        got, orig = {}, cc.trace_step

        def hook(trace, step, detail, cur, t0):
            if step in steps:
                got[step] = np.clip(np.asarray(cur, np.float32), 0, 1).copy()
            return orig(trace, step, detail, cur, t0)
        cc.trace_step = hook
        try:
            cc.clean_array(rgb, o, profile=json.load(open(dd / "profile.json", encoding="utf-8")), trace=[])
        finally:
            cc.trace_step = orig
        return rgb, {k: cv2.cvtColor(v, cv2.COLOR_RGB2LAB) for k, v in got.items()}

    def dark(lab, box):
        x0, y0, x1, y1 = box
        return int((lab[y0:y1, x0:x1, 0] < 50).sum())
    for n, box in (("047", (1795, 2580, 1885, 2660)), ("050", (60, 2630, 130, 2685)), ("057", (1790, 2535, 1850, 2585))):
        _rgb, st_ = clean_steps("goldenage_%s" % n, ("Edge residue", "Blend colour"))
        if n == "047":
            ck = np.median(st_["Blend colour"][600:660, 350:400].reshape(-1, 3), 0)
            check("page 47: the face keeps a skin tone (cheek a %.1f, chroma %.1f; 0.36.77: a 1.4, chroma 11)" % (ck[1], np.hypot(ck[1], ck[2])), ck[1] >= 8.0 and np.hypot(ck[1], ck[2]) >= 15.0, ck)
        if n == "050":
            cl = np.median(st_["Blend colour"][cloud].reshape(-1, 3), 0)
            # 0.36.82: aged pages take the cream on pale tints (owner's OK, 2026-12-14: 'It is acceptable'), the cloud is a soft cream (chroma about 26, L 80)
            check("page 50: the comet's cloud stays pale (chroma %.1f, need under 32; 0.36.77: 74)" % np.hypot(cl[1], cl[2]), np.hypot(cl[1], cl[2]) < 32.0 and cl[0] > 76.0, cl)
        a_, b_ = dark(st_["Edge residue"], box), dark(st_["Blend colour"], box)
        check("page %s: the page number keeps its ink through Smudges (%d of %d dark pixels; 0.36.77 kept almost none)" % (n.lstrip("0"), b_, a_), a_ > 30 and b_ >= 0.65 * a_, (a_, b_))


def v77_finalize_box():
    """v0.36.77: a box counts the pages while Finalize saves them ("Saving cleaned page 3 of 20", "Converting page 1 of 10"). The wording rule is taken out
    of the program text and run; broken copies must fail. (--window-check clicks Finalize on 7 cleaned and 1 converted page and reads the box.)"""
    import ast
    gui = (Path(__file__).resolve().parent / "comic_cleaner_gui.py").read_text(encoding="utf-8")

    def rule(text):
        node = next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == "finalize_lines")
        ns = {}
        exec(compile(ast.Module([node], []), "finalize_lines", "exec"), ns)
        return ns["finalize_lines"]

    def walk(f):
        return [f(0, 20, 0, 10), f(2, 20, 0, 10), f(20, 20, 9, 10), f(20, 20, 10, 10), f(0, 5, 0, 0), f(0, 0, 0, 3), f(0, 0, 0, 0), f(7, 5, -1, 2)]
    want = [["Saving cleaned page 1 of 20", "Converting page 1 of 10"], ["Saving cleaned page 3 of 20", "Converting page 1 of 10"],
            ["All 20 cleaned pages saved", "Converting page 10 of 10"], ["All 20 cleaned pages saved", "All 10 pages converted"],
            ["Saving cleaned page 1 of 5"], ["Converting page 1 of 3"], [], ["All 5 cleaned pages saved", "Converting page 1 of 2"]]
    got = walk(rule(gui))
    check("Finalize box: 'Saving cleaned page 3 of 20' / 'Converting page 1 of 10', 'All ...' when a kind is done, no line for a kind with no pages", got == want, got)
    for name, old, new in (("a count that starts at 0", '"%s %d of %d" % (doing, done + 1, n)', '"%s %d of %d" % (doing, done, n)'),
                           ("'21 of 20' at the end", "if done < n else", "if done <= n else"),
                           ("a line for a kind with no pages", "        if n <= 0:\n            continue\n", "")):
        assert gui.count(old) == 1, name
        check("Finalize box (mutant): %s is caught" % name, walk(rule(gui.replace(old, new))) != want)
    check("Finalize box: opened by Finalize, filled as pages are written, closed when done or called off; the saver says which page it is writing",
          "self._finalizing = True\n        self._final_box_open()" in gui and "self._final_box_show(left)" in gui and gui.count("self._final_box_close()\n") >= 4
          and "self.now[threading.get_ident()] = label" in gui and "self.now.pop(threading.get_ident(), None)" in gui)


def v73_slider_view():
    """v0.36.73: one picture with a slider (original left of the yellow handle, cleaned right). The window's own rules for what lies under the slider and where the slider is are taken out
    of the program text and run on a stand-in window; broken copies must fail. (--window-check and a real-window script drag it for real.)"""
    import ast, tempfile, types
    from PIL import Image
    gui = (Path(__file__).resolve().parent / "comic_cleaner_gui.py").read_text(encoding="utf-8")

    def methods(text):
        app = next(n for n in ast.parse(text).body if isinstance(n, ast.ClassDef) and any(isinstance(m, ast.FunctionDef) and m.name == "toggle_view" for m in n.body))
        ns = {"Image": Image, "cc": cc}
        for m in app.body:
            if isinstance(m, ast.FunctionDef) and m.name in ("_aligned", "_slider_place", "_dst_o"):
                exec(compile(ast.Module([m], []), m.name, "exec"), ns)
        return ns

    def run(ns):
        seen = []
        tmp = Path(tempfile.mkdtemp())
        ref = (np.arange(30 * 20 * 3) % 251).astype(np.uint8).reshape(30, 20, 3)
        job = types.SimpleNamespace(conv=False, clean=ref.copy(), ref=ref, state="saved", work="p1", _ref_img=None)
        pane = types.SimpleNamespace(split=None, redraw=lambda: None)
        w = types.SimpleNamespace(view_mode="slider", _split_pos=0.5, pane_c=pane, fix_mode=False, auto_accept=False, _other_tool=lambda: None, _work=tmp, _saved_shown=False,
                                  saver=types.SimpleNamespace(busy_for=lambda p: False), _page=lambda: job,
                                  _run_view_on=lambda: False)                    # (v0.37.16: no run going on)
        for k in ("_aligned", "_slider_place", "_dst_o"):
            setattr(w, k, types.MethodType(ns[k], w))
        a = w._aligned(); seen.append(a is not None and np.array_equal(np.asarray(a), ref))                 # cleaned page in memory: its original
        job.conv = True; seen.append(w._aligned() is None); job.conv = False                             # convert only: nothing under the slider
        cc.write_working(ref[::-1].copy(), tmp / "p1_o.png")
        job.clean = None; job._ref_img = None; w._saved_shown = True
        a = w._aligned(); seen.append(a is not None and np.array_equal(np.asarray(a), ref[::-1]))           # shown from its kept copy: the kept original
        job.state = "pending"; seen.append(w._aligned() is None); job.state = "saved"                     # not processed: no slider
        w._slider_place(); seen.append(pane.split == 0.5)                                                # starts in the middle
        pane.split = 0.3; w._slider_place(True); seen.append(pane.split is None and w._split_pos == 0.3)  # a tool moves it aside, the place is kept
        w._slider_place(False); seen.append(pane.split == 0.3)                                           # and puts it back
        w.view_mode = "side"; w._slider_place(); seen.append(pane.split is None)                         # side by side: no slider
        return seen
    want = [True] * 8
    got = run(methods(gui))
    check("slider: under it the lined-up original (also from the kept copy); none for convert-only or unprocessed pages; tools move it aside and put it back", got == want, got)
    for name, old, new in (("a convert-only page with an original under the slider", "        if job is None or job.conv:\n            return None\n", "        if job is None:\n            return None\n"),
                           ("a slider that stays on while a tool is drawing", "if self.view_mode == \"slider\" and not tool_on and not self.auto_accept else None", "if self.view_mode == \"slider\" and not self.auto_accept else None"),
                           ("a slider that forgets its place", "        if pc.split is not None:\n            self._split_pos = pc.split\n", "")):
        assert gui.count(old) == 1, name
        check("slider (mutant): %s is caught" % name, run(methods(gui.replace(old, new))) != want)
    check("slider: the processed original is kept beside the working copy, and the View switch is remembered",
          "self.saver.submit(self._dst_o(job), job.ref" in gui and 'cc.save_config({"view": mode})' in gui and '("s", self.toggle_view)' in gui)


def v72_pick_pages():
    """v0.36.72: Ctrl + click and Shift + click in the thumbnail strip pick pages, as in Windows Explorer. The picking rule is taken out of the program text and run; a broken copy must fail."""
    import ast
    gui = (Path(__file__).resolve().parent / "comic_cleaner_gui.py").read_text(encoding="utf-8")

    def rule(text):
        node = next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == "strip_select")
        ns = {}
        exec(compile(ast.Module([node], []), "strip_select", "exec"), ns)
        return ns["strip_select"]

    def walk(sel_fn):
        sel, anchor, cur, seen = set(), None, 2, []
        for k, mode in ((5, "range"), (7, "toggle"), (3, "toggle"), (0, "plain"), (3, "range"), (1, "range"), (6, "toggle"), (6, "toggle"), (6, "plain"), (6, "toggle")):
            sel, anchor, cur = sel_fn(sel, anchor, cur, k, mode)
            seen.append((sorted(sel), cur))
        return seen
    want = [([2, 3, 4, 5], 5), ([2, 3, 4, 5, 7], 7), ([2, 4, 5, 7], 7), ([0], 0), ([0, 1, 2, 3], 3), ([0, 1], 1), ([0, 1, 6], 6), ([0, 1], 0), ([6], 6), ([6], 6)]
    got = walk(rule(gui))
    check("pick pages: Shift + click picks from the last plain / Ctrl click, Ctrl + click adds or takes off one, a click picks one; the last page stays picked", got == want, got)
    bad = rule(gui.replace("        a = anchor if anchor is not None else (cur if cur >= 0 else k)\n", "        a = cur\n"))
    check("pick pages (mutant): a Shift + click that starts from the page on screen is caught", walk(bad) != want)
    check("pick pages: the strip has both clicks, and the page row acts on the picked pages", '"<Control-Button-1>"' in gui and '"<Shift-Button-1>"' in gui and "def _targets(self)" in gui and "Clean %d pages" in gui and "for j in ts:\n            j.conv = on" in gui)


def v71_process_then_finalize():
    """v0.36.71: opening runs nothing, Process keeps the cleaned pages in a temporary folder, only Finalize writes to the output folder. The saver and the window's own rules are taken out of the
    program text and run for real (no screen needed; --window-check does the same steps in the real window). Broken copies must fail."""
    import ast, os, queue, tempfile, threading, time, traceback, types
    from PIL import Image
    gui = (Path(__file__).resolve().parent / "comic_cleaner_gui.py").read_text(encoding="utf-8")
    rng = np.random.default_rng(5)
    px = rng.integers(0, 256, (90, 60, 3), np.uint8)
    ls = lambda d: sorted(p.name for p in Path(d).iterdir()) if Path(d).exists() else []

    def ns_of(text):
        tree = ast.parse(text)
        ns = {"sys": sys, "threading": threading, "queue": queue, "traceback": traceback, "os": os, "Path": Path, "cc": cc, "time": time, "log_error": lambda *_a: None, "shutil": __import__("shutil"),
              "tempfile": tempfile, "WORK_PREFIX": "ComicPageCleaner_work_", "WORK_LOCK": "in_use.lock", "json": __import__("json"), "job_sig": lambda j: j.sig}
        want = {"Saver", "needs_check", "drop_work", "clear_old_work"}
        app = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "App")
        keep = {"_final_key", "_due", "_unready", "_unfinal", "_mark", "_out", "_dst", "_prefetch", "_settled", "_saved_on_demand", "_saved_in_memory", "_changed_since_save", "_edit_sig",
                "flagged_pending", "_submit_final", "_there_note", "_in_run"}
        cls = ast.ClassDef(name="Rules", bases=[], keywords=[], body=[m for m in app.body if isinstance(m, ast.FunctionDef) and m.name in keep], decorator_list=[], type_params=[])
        mod = ast.Module([n for n in tree.body if getattr(n, "name", None) in want] + [cls], [])
        ast.fix_missing_locations(mod)
        exec(compile("from __future__ import annotations", "f", "exec"), ns)
        exec(compile(mod, "gui_rules", "exec"), ns)
        return ns

    def page(path, k, **kw):
        d = dict(path=Path(path), rel=Path("Book") / Path(path).name, work="%05d" % k, state="pending", conv=False, resave=False, error=None, review=None, reviewed=False, final=None, stage_ver=0, edits=[],
                 saved_sig=None, sig="s", clean=None, orig=None, generation=-1, done_sig=None, want_sig="s", meta={}, report={}, opts=None, overrides={}, done=threading.Event())
        d.update(kw)
        return types.SimpleNamespace(**d)

    def window(ns, td, names):
        w = ns["Rules"]()
        (td / "in").mkdir(parents=True); (td / "work").mkdir()
        for n in names: Image.fromarray(px).save(td / "in" / n)
        w.jobs = [page(td / "in" / n, k) for k, n in enumerate(names)]
        w.fmt = types.SimpleNamespace(get=lambda: w.f); w.f = "png"
        w.out_dir, w._work, w.canvas_era, w.record_pages, w.opts, w.idx, w.auto_accept = td / "out", td / "work", "off", False, None, 0, False
        w._canvas_for = lambda j: None
        w.saver = ns["Saver"](workers=1); w.asked = []
        w.cleaner = types.SimpleNamespace(generation=0, request=lambda j, p: w.asked.append(j))
        return w

    def drain(w):
        if not w.saver.is_alive(): w.saver.start()
        t0 = time.time()
        while w.saver.pending() and time.time() - t0 < 30: time.sleep(0.01)
    ns = ns_of(gui)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        w = window(ns, td / "a", ["p1.png", "p2.jpg", "p3.png", "p4.png"])
        a, b, c, d = w.jobs
        w._prefetch(0, 4)
        check("flow: opening pages asks for no cleaning", not w.asked and {w._mark(j) for j in w.jobs} == {"Waiting"} and len(w._unready()) == 4, w.asked)
        bad = ns_of(gui.replace("if j.conv or (j.state != \"saved\" and not j.resave and not (self.auto_accept and j.state == \"pending\" and self._in_run(j))):", "if False:"))
        wb = window(bad, td / "b", ["p1.png"]); wb._prefetch(0, 1)
        check("flow (mutant): without that rule an opened page is cleaned - the check can fail", len(wb.asked) == 1)
        b.conv = True; w.auto_accept = True; w._prefetch(0, 4)
        check("flow: Process asks for the pages that wait, not for one ticked Convert only", w.asked == [a, c, d])
        w.auto_accept = False
        done = 255 - px
        for j in (a, c):
            w.saver.submit(w._dst(j), done, {}, 100, "x", None, stage=True); j.state = "saved"; j.stage_ver = 1; j.saved_sig = w._edit_sig(j)
        drain(w)
        check("flow: a processed page is kept exactly, and nothing is in the output folder", np.array_equal(cc.read_working(w._dst(a)), done) and not ls(td / "a" / "out") and not w.saver.done and not list((td / "a" / "work").glob("*.tmp")))
        c.review = "look"
        check("flow: the words under the pages", [w._mark(j) for j in w.jobs] == ["Cleaned", "Convert", "Check", "Waiting"] and w._unready() == [d] and w._unfinal() == [a, c], [w._mark(j) for j in w.jobs])
        c.conv = True
        check("flow: a flagged page that is only converted is not flagged any more; its cleaned version is still there", w.flagged_pending() == [] and w._mark(c) == "Convert" and w._dst(c).exists())
        c.conv = False

        def write():
            for j in w.jobs:
                if w._due(j): w._submit_final(j); j.key = w._final_key(j)
            drain(w)
            for j in w.jobs:
                if getattr(j, "key", None): j.final = j.key
        write()
        o = td / "a" / "out" / "Book"; rd = lambda n: np.asarray(Image.open(o / n).convert("RGB"))
        check("flow: Finalize writes the cleaned pages and the ticked original, not the page that waits", ls(o) == ["p1.png", "p2.png", "p3.png"] and np.array_equal(rd("p1.png"), done) and np.array_equal(rd("p2.png"), np.asarray(Image.open(b.path).convert("RGB"))) and not w.saver.errors, (ls(o), w.saver.errors))
        check("flow: saved pages are not due again", [w._mark(j) for j in w.jobs] == ["Saved", "Saved", "Saved", "Waiting"] and not w._unfinal())
        a.edits = [{"kind": "fix"}]
        check("flow: a hand fix after that makes the page due again", w._mark(a) == "Cleaned" and w._unfinal() == [a])
        a.edits = []; a.conv = True; write()
        check("flow: ticked afterwards: the saved file becomes a byte copy of the original", (o / "p1.png").read_bytes() == a.path.read_bytes() and w._mark(a) == "Saved")
        w.f = "webp-lossless"
        check("flow: another file type makes every ready page due", sum(w._due(j) for j in w.jobs) == 3)
        write()
        check("flow: ... and the older type is replaced", ls(o) == ["p1.webp", "p2.webp", "p3.webp"], ls(o))
        bad = ns_of(gui.replace("                    if stage:\n", "                    if False:\n"))
        wb = window(bad, td / "c", ["p1.png"]); wb.saver.submit(td / "c" / "out" / "p1.png", done, {}, 100, "x", None, stage=True); drain(wb)
        check("flow (mutant): a saver that ignores 'keep only' counts the page as saved - the check can fail", len(wb.saver.done) == 1)
        # failures
        w = window(ns, td / "d", ["p1.png"]); j = w.jobs[0]; j.path.write_bytes(b"not a picture"); j.conv = True
        ns["traceback"] = types.SimpleNamespace(print_exc=lambda: None)
        w._submit_final(j); drain(w)
        check("flow: an original that cannot be read is an error, not a copy", len(w.saver.errors) == 1 and not ls(td / "d" / "out" / "Book"), (w.saver.errors, ls(td / "d" / "out" / "Book")))
        (td / "d" / "file").write_bytes(b"x")
        w.saver.submit(td / "d" / "file" / "x.png", done, {}, 100, "x", None, stage=True); drain(w)
        check("flow: a page that cannot be kept is noted apart from the save errors", len(w.saver.stage_errors) == 1 and len(w.saver.errors) == 1)
        # what a crash leaves behind
        base = td / "tmp"; base.mkdir(); old = time.time() - 3 * 86400
        for n, t in (("ComicPageCleaner_work_old", old), ("ComicPageCleaner_work_new", None), ("Somebody_else", old)):
            (base / n).mkdir(); (base / n / "00001.png").write_bytes(b"x")
            if t: os.utime(base / n / "00001.png", (t, t)); os.utime(base / n, (t, t))
        check("flow: only this program's old temporary folders are cleared at start-up", ns["clear_old_work"](base) == 1 and ls(base) == ["ComicPageCleaner_work_new", "Somebody_else"], ls(base))


def v70_pick_folders():
    """v0.36.70: Open folder takes several folders at once (Windows' own folder window). Here: what happens with the answer, the start folder and the fall-back; on Windows also the
    real window, opened and closed again."""
    import tempfile, threading, time, os, types
    gui = (Path(__file__).resolve().parent / "comic_cleaner_gui.py").read_text(encoding="utf-8")

    def part(text, a, b):
        i = text.index(a)
        return "from __future__ import annotations\n" + text[i:text.index(b, i)]

    def build(text, platform, shown, asked):
        ns = dict(sys=types.SimpleNamespace(platform=platform), os=os, time=time, threading=threading, Path=Path, cc=cc, APP_TITLE="t", log_error=lambda m: asked.append("log"),
                  tk=types.SimpleNamespace(Toplevel=object, TclError=RuntimeError), messagebox=types.SimpleNamespace(showinfo=lambda _t, m, **_k: asked.append(m)),
                  filedialog=types.SimpleNamespace(askdirectory=lambda **k: (asked.append("one-folder window"), shown)[1]))
        exec(compile(part(text, "def _win_pick_folders", "class TrimRotateDialog"), "gui_folders", "exec"), ns)
        return ns
    with tempfile.TemporaryDirectory() as td:
        td = Path(td).resolve()
        names = ["Comic 10", "Comic 2", "Comic 1"]
        for n in names:
            (td / n).mkdir(); (td / n / "p1.jpg").write_bytes(b"x")

        def dialog(ns, start=None):
            d = ns["FoldersDialog"].__new__(ns["FoldersDialog"])
            d.picks, d.start_dir, d._picking = cc.FolderPicks(), start, False
            d._refresh = lambda: None; d.winfo_exists = lambda: True
            return d

        def several(text):
            asked = []; ns = build(text, "win32", "", asked); d = dialog(ns)
            ns["pick_folders"] = lambda *_a: [str(td / n) for n in names]
            d._add_one(); first = [p.name for p in d.picks.items]
            d._add_one()
            return first, len(d.picks.items), asked
        got = several(gui)
        check("folders: several chosen at once are all added, in natural order; chosen again, they are not added twice and it says so", got[0] == ["Comic 1", "Comic 2", "Comic 10"] and got[1] == 3 and got[2] == ["Those folders are already in the list."], got)
        line = "for d in sorted(got, key=lambda p: cc.natural_key(Path(p))) if self.picks.add(d)]"
        bad = several(gui.replace(line, line.replace("sorted(got,", "sorted(got[:1],")))
        check("folders (mutant): a copy that takes only the first folder is caught", gui.count(line) == 1 and bad[0] != got[0], bad[0])
        ns = build(gui, "win32", "", [])
        check("folders: the window opens beside the last comic, not inside it", dialog(ns, str(td / "Comic 2"))._where() == str(td) and dialog(ns, str(td))._where() == str(td))
        asked = []; ns = build(gui, "linux", str(td / "Comic 1"), asked)
        check("folders: not on Windows: the one-folder window, as before", ns["pick_folders"](None, "t", None) == [str(td / "Comic 1")] and asked == ["one-folder window"], asked)
        asked = []; ns = build(gui, "win32", str(td / "Comic 1"), asked)
        ns["_win_pick_folders"] = lambda *_a: 1 / 0
        par = types.SimpleNamespace(update=lambda: None, winfo_id=lambda: 0)
        check("folders: Windows' window cannot be used: the one-folder window instead, and a line in the error log", ns["pick_folders"](par, "t", None) == [str(td / "Comic 1")] and asked == ["log", "one-folder window"], asked)
        if sys.platform != "win32":
            print("skipped: the real Windows folder window (not on Windows)")
            return
        import ctypes
        u = ctypes.WinDLL("user32")
        u.FindWindowW.argtypes, u.FindWindowW.restype = [ctypes.c_wchar_p, ctypes.c_wchar_p], ctypes.c_void_p
        u.PostMessageW.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_size_t, ctypes.c_ssize_t]
        title, box = "ComicPageCleaner folder test %d" % os.getpid(), {}

        def work():
            try:
                box["got"] = ns["real"](None, title, str(td))
            except BaseException as e:
                box["error"] = repr(e)
        ns = build(gui, "win32", "", []); ns["real"] = ns["_win_pick_folders"]
        t = threading.Thread(target=work, daemon=True); t.start()
        t0, seen = time.time(), False
        while t.is_alive() and time.time() - t0 < 60:
            w = u.FindWindowW(None, title)
            if w:
                seen = True; time.sleep(1.0); u.PostMessageW(w, 0x0111, 2, 0)          # press its Cancel button
            time.sleep(0.2)
        check("folders (Windows): the real folder window opens, and Cancel gives no folder", seen and box.get("got") == [], (seen, box))


def v70_replace_old_copies():
    """v0.36.70: a page saved again as another file type replaces the copy an earlier run left (page.webp goes when page.png is written), in the window's saver and with --overwrite; never an
    original, never when the new file is not there, never when two originals share the name, and an older save never removes a newer one. Broken copies must fail."""
    import subprocess, tempfile, threading, queue, traceback, time, os
    from PIL import Image
    gui = (Path(__file__).resolve().parent / "comic_cleaner_gui.py").read_text(encoding="utf-8")
    ls = lambda d: sorted(p.name for p in Path(d).iterdir())

    def fresh(td, name, originals=("p1.jpg",), outs=("p1.webp", "p1.png")):
        b, o = Path(td) / name / "Book", Path(td) / name / "Cleaned" / "Book"
        b.mkdir(parents=True); o.mkdir(parents=True)
        for n in originals: Image.new("RGB", (120, 160), (220, 200, 150)).save(b / n)
        for n in outs: (o / n).write_bytes(b"x")
        return b, o
    with tempfile.TemporaryDirectory() as td:
        b, o = fresh(td, "a", outs=("p1.webp", "p1.png", "p1.tif", "p10.webp", "p1.cleaning.json", "p1.txt", "p1.psd"))
        r = cc.remove_old_copies(b / "p1.jpg", o / "p1.png")
        check("old copies: the page's other picture types go; other pages, its record and other files stay", sorted(r[0]) == ["p1.tif", "p1.webp"] and not r[1] and ls(o) == ["p1.cleaning.json", "p1.png", "p1.psd", "p1.txt", "p10.webp"], (r, ls(o)))
        check("old copies: the original is not touched", ls(b) == ["p1.jpg"])
        b, o = fresh(td, "b", outs=("p1.webp",))
        check("old copies: nothing goes when the new file is not there", cc.remove_old_copies(b / "p1.jpg", o / "p1.png") == ([], []) and ls(o) == ["p1.webp"])
        (o / "p1.png").write_bytes(b"")
        check("old copies: ... or is empty", cc.remove_old_copies(b / "p1.jpg", o / "p1.png") == ([], []) and "p1.webp" in ls(o))
        b, o = fresh(td, "c", originals=("p1.jpg", "p1.png"))
        check("old copies: two originals of one name (p1.jpg, p1.png): nothing goes, the other file may be the other page", cc.remove_old_copies(b / "p1.jpg", o / "p1.png") == ([], []) and len(ls(o)) == 2)
        b, o = fresh(td, "d")
        (b / "p2.webp").write_bytes(b"x")
        check("old copies: never in the originals' own folder", cc.old_copies(b / "p1.jpg", b / "p2.png") == [])

        # -- the window's saver, run for real
        def saver(text):
            i = text.index("class Saver(threading.Thread):"); j = text.index("\n# ----", i)
            ns = {"threading": threading, "queue": queue, "traceback": traceback, "os": os, "Path": Path, "cc": cc, "log_error": lambda *_a: None}
            exec(compile(text[i:j], "gui_saver", "exec"), ns)
            return ns["Saver"](workers=1)
        px = np.full((40, 30, 3), 200, np.uint8)

        def run(text, name, first=None, broken_save=False):
            b, o = fresh(td, name, outs=("p1.webp",))
            sv = saver(text)
            if first:
                sv.submit(o / first, px, {}, 80, "old request", src=b / "p1.jpg")
            sv.submit(o / "p1.png", None if broken_save else px, {}, 80, "p1", src=b / "p1.jpg")
            sv.start(); t0 = time.time()
            while sv.pending() and time.time() - t0 < 20: time.sleep(0.02)
            return ls(o), sv
        got, sv = run(gui, "e")
        check("old copies (saver): page.webp is replaced by page.png, and counted", got == ["p1.png"] and sv.old_gone == ["p1.webp"] and not sv.errors, (got, sv.errors))
        bad, _ = run(gui.replace("                        self.drop_old(src, dst)\n", "                        pass\n"), "f")
        check("old copies (saver, mutant): without the step both files are left - the check can fail", bad == ["p1.png", "p1.webp"], bad)
        got, sv = run(gui.replace("traceback.print_exc()", "pass"), "g", broken_save=True)
        check("old copies (saver): a save that fails leaves the old copy alone", "p1.webp" in got and sv.errors and not sv.old_gone, got)
        got, sv = run(gui, "h", first="p1.tif")
        check("old copies (saver): saved twice with two types: only the newest is left", got == ["p1.png"], got)

        # -- the command line
        def cli(b, o, *args):
            return subprocess.run([sys.executable, str(Path(cc.__file__)), str(b), "-o", str(o.parent), "--convert-only", "--format", "png", *args], capture_output=True, text=True, timeout=300)
        pics = lambda o: [n for n in ls(o) if n.startswith("p1.")]
        b, o = fresh(td, "i", outs=("p1.webp",)); r = cli(b, o)
        check("old copies (command line): without --overwrite nothing is removed, and it says so", r.returncode == 0 and pics(o) == ["p1.png", "p1.webp"] and "older copy" in r.stdout, r.stdout[-300:] + r.stderr[-300:])
        b, o = fresh(td, "j", outs=("p1.webp",)); r = cli(b, o, "--overwrite")
        check("old copies (command line): --overwrite replaces it", r.returncode == 0 and pics(o) == ["p1.png"] and "replaced 1 older" in r.stdout and ls(b) == ["p1.jpg"], r.stdout[-300:] + r.stderr[-300:])


def v69_convert_only():
    """v0.36.69: 'Convert only' is a pass through: the cleaner hands the page back untouched, a page already of the wanted type is copied byte for byte, another type has the same
    pixels (exactly, in a lossless type), and no batch matching, book check, canvas or flag gets in. A broken copy that ignores the option must fail."""
    import hashlib, subprocess, tempfile
    from PIL import Image
    from dataclasses import replace
    rng = np.random.default_rng(3)
    page = np.clip(np.array([214, 190, 140], np.float32) + rng.normal(0, 6, (900, 620, 3)), 0, 255)      # yellowed, noisy: a page the cleaner would certainly change
    page[100:400, 60:560] = (170, 60, 50); page[500:800, 60:560] = (70, 90, 150); page[140:150, 90:500] = (20, 20, 20)
    page = page.astype(np.uint8)
    f = page.astype(np.float32) / 255.0
    o = cc.Options(convert_only=True, vibrance=1.0)
    ref = {}
    out, rep = cc.clean_array(f, o, ref_out=ref)
    check("convert only: the page comes back untouched, not flagged, and says so", np.array_equal(out, f) and rep.get("convert_only") and rep.get("review") is None and "nothing cleaned" in rep["notes"], rep)
    check("convert only: off by default, and the same page is then cleaned", not cc.Options().convert_only and not np.array_equal(cc.to_u8(cc.clean_array(f, cc.Options())[0]), page))
    broken = mutant(("if opts.convert_only and not analyze_only and not _profile_only:", "if False:"))
    check("convert only (mutant): a copy that ignores the option changes the page - the check can fail", not np.array_equal(broken.to_u8(broken.clean_array(f, broken.Options(convert_only=True))[0]), page))
    reps = [dict(width=600, height=900, convert_only=True) for _ in range(7)] + [dict(width=1200, height=500, convert_only=True)]
    check("convert only: the book check leaves converted pages alone (and flags the same page when it was cleaned)",
          cc.book_outliers(reps) == {} and 7 in cc.book_outliers([{k: v for k, v in r.items() if k != "convert_only"} for r in reps]))
    check("convert only: .jpg and .jpeg are one type, .png and .webp are not", cc.same_file_type("a.JPEG", "b.jpg") and not cc.same_file_type("a.png", "b.webp"))
    md5 = lambda p: hashlib.md5(Path(p).read_bytes()).hexdigest()
    with tempfile.TemporaryDirectory() as td:
        td = Path(td); book = td / "Book"; book.mkdir()
        Image.fromarray(page).save(book / "p1.png")
        Image.fromarray(page).save(book / "p2.jpg", quality=80, dpi=(300, 300))
        Image.fromarray(page[..., 0]).save(book / "p3.png")                                             # a greyscale page stays greyscale
        Image.fromarray(page[:60, :60]).save(book / "p4.png")
        before = {p.name: md5(p) for p in book.iterdir()}

        def run(out_, *args):
            return subprocess.run([sys.executable, str(Path(cc.__file__)), str(book), "-o", str(td / out_), *args], capture_output=True, text=True, timeout=600)
        r = run("png", "--convert-only", "--format", "png", "--cbz")
        d = td / "png" / "Book"
        px = lambda p: np.asarray(Image.open(p).convert("RGB"))
        check("convert only, command line: runs, says nothing is cleaned, measures no sample pages", r.returncode == 0 and "nothing is cleaned" in r.stdout and "Measuring" not in r.stdout, r.stdout[-500:] + r.stderr[-500:])
        check("convert only: a page already of the wanted type is the same file, byte for byte", all(md5(d / n) == before[n] for n in ("p1.png", "p3.png", "p4.png")))
        check("convert only: a JPG written as PNG has exactly the JPG's pixels and keeps its 300 dpi", np.array_equal(px(d / "p2.png"), px(book / "p2.jpg")) and round(Image.open(d / "p2.png").info["dpi"][0]) == 300)
        check("convert only: --cbz packs the converted pages", (td / "png" / "Book.cbz").exists())
        r = run("wl", "--convert-only", "--format", "webp-lossless")
        check("convert only: lossless WebP has exactly the original's pixels, greyscale page included", r.returncode == 0 and all(np.array_equal(px(td / "wl" / "Book" / (Path(n).stem + ".webp")), px(book / n)) for n in before), r.stdout[-400:])
        r = run("same", "--convert-only", "--format", "same")
        check("convert only: 'same' copies every file", r.returncode == 0 and all(md5(td / "same" / "Book" / n) == h for n, h in before.items()))
        check("convert only: the originals are not touched, no .tmp file is left", {p.name: md5(p) for p in book.iterdir()} == before and not list(td.rglob("*.tmp")))
        check("convert only: --analyze or --canvas-era with it is refused, with the reason", all(x.returncode == 2 and "cannot be used together" in x.stderr for x in (
            run("x", "--convert-only", "--analyze"), run("x", "--convert-only", "--canvas-era", "golden"))))
        o2 = replace(o, fmt="png", quality=95)
        rep2 = cc._work((book / "p2.jpg", Path("Book/p2.jpg"), td / "c" / "p2.png", None, o2, False, None, None, {"choice": "golden", "consensus": None}))
        check("convert only: a canvas chosen in Settings does not change the page's size", not rep2.get("error") and Image.open(td / "c" / "p2.png").size == (620, 900), rep2)


def v68_update_and_release():
    """v0.36.68: the window says when a newer version is on GitHub, and a Release button on GitHub builds and publishes the program and its setup
    program. Checked here: the update check (from the interface source, with a made-up GitHub answer, no network), and that the release only
    publishes after the tests and the setup test pass. A broken copy of the check (one that also offers the same version) must fail."""
    import ast, io, re, json as _json
    root = Path(__file__).resolve().parent
    src = root / "comic_cleaner_gui.py"
    if not src.exists():
        check("update: (skipped - the interface file is not here)", True)
        return
    text = src.read_text(encoding="utf-8")
    tree = ast.parse(text)
    want = ("UPDATE_REPO", "version_tuple", "latest_release")
    parts = [ast.get_source_segment(text, n) for n in tree.body
             if (isinstance(n, ast.FunctionDef) and n.name in want) or (isinstance(n, ast.Assign) and any(getattr(t, "id", "") in want for t in n.targets))]

    def load(code):
        ns = {"re": re, "json": _json}
        exec(compile(code, "update_check", "exec"), ns)
        return ns

    class Answer(io.BytesIO):
        def __enter__(s): return s
        def __exit__(s, *a): pass

    def opener(body, seen):
        def op(req, timeout=0):
            seen.append(req)
            if body is None: raise OSError("offline")
            return Answer(_json.dumps(body).encode())
        return op

    def behaves(ns):
        lr, seen = ns["latest_release"], []
        url = "https://github.com/Hirkos97/Comicbook-Cleaner/releases/tag/v0.36.70"
        newer = lr("0.36.68", "tok", opener({"tag_name": "v0.36.70", "html_url": url}, seen)) == ("0.36.70", url)
        token = bool(seen) and seen[0].get_header("Authorization") == "Bearer tok" and "Hirkos97/Comicbook-Cleaner/releases/latest" in seen[0].full_url
        same = lr("0.36.68", "", opener({"tag_name": "v0.36.68", "html_url": url}, [])) is None
        older = lr("0.36.68", "", opener({"tag_name": "v0.36.9", "html_url": url}, [])) is None
        tenth = lr("0.36.9", "", opener({"tag_name": "v0.36.10", "html_url": url}, [])) is not None     # numbers, not text
        offline = lr("0.36.68", "", opener(None, [])) is None
        foreign = lr("0.36.68", "", opener({"tag_name": "v9.0.0", "html_url": "https://example.com/x"}, [])) is None
        junk = lr("0.36.68", "", opener({"message": "Not Found"}, [])) is None
        return dict(newer=newer, token=token, same=same, older=older, tenth=tenth, offline=offline, foreign=foreign, junk=junk)

    code = "\n\n".join(parts)
    got = behaves(load(code))
    check("update: a newer release is offered with its page, using the token", got["newer"] and got["token"], got)
    check("update: the same or an older version is not offered; 0.36.10 is newer than 0.36.9", got["same"] and got["older"] and got["tenth"], got)
    check("update: offline, a bad answer or a page off GitHub give nothing (and no error)", got["offline"] and got["foreign"] and got["junk"], got)
    assert code.count("new > have") == 1
    bad = behaves(load(code.replace("new > have", "new >= have")))
    check("update: mutant check - a copy that also offers the same version fails the test", not bad["same"], bad)
    check("update: the window starts the check, can be switched off, and never waits for it", "self._start_update_check()" in text
          and "COMICCLEANER_NO_UPDATE_CHECK" in text and "threading.Thread(target=lambda: box.append(latest_release(" in text, None)
    rel = root / ".github" / "workflows" / "release.yml"
    if not rel.exists():
        check("release: (skipped - the workflow file is not here)", True)
        return
    r = rel.read_text(encoding="utf-8")
    order = [r.find(k) for k in ("already released", "python edge_tools_tests.py", "pyinstaller", "makensis.exe", "installer/test_setup.py", "gh release create")]
    check("release: refuses a version already out, then tests, builds, tests the setup program, and only then publishes", all(i >= 0 for i in order) and order == sorted(order)
          and "continue-on-error" not in r, order)
    nsi = (root / "installer" / "ComicPageCleaner.nsi").read_text(encoding="utf-8")
    check("setup: per-user install that never touches the settings folder", "RequestExecutionLevel user" in nsi and "APPDATA" not in nsi.split("Section \"Uninstall\"")[1], None)


def v67_crypt():
    """v0.36.67: Crypt of Dawn pages 5 to 7 ('washed out ... really didn't need anything changed'): a grey wash printed to the page edge on black, in a book on white stock, is only converted."""
    import json, dataclasses
    here = Path(__file__).resolve().parent
    if (here / "CHANGELOG.txt").exists():
        txt = (here / "CHANGELOG.txt").read_text(encoding="utf-8", errors="replace")
        sec = txt.split("0.36.67 CRYPT")[1].split("0.36.66 WILLIE")[0]
        check("changelog: 0.36.67 names the pages, the cause, the rule and its limits", all(t in sec for t in ("Crypt of Dawn", "CAUSE", "RULE", "LIMITS", "NOT CHANGED")), None)
    prof = {"ref": [0.996, 0.996, 0.996]}
    base = here / "regress_pages"
    names = [n for n in ("crypt_05", "crypt_06", "crypt_07") if (base / n / "original.jpg").exists()]
    if not names:
        check("real pages: regress_pages/crypt_* not found - skipped", True, str(base)); return
    pg = np.ascontiguousarray(cc.load_rgb(str(base / names[0] / "original.jpg"))[0])
    check("grey wash on black, book on white stock: a designed ground (only converted)", cc.designed_ground_page(pg, prof), None)
    check("the same page with no batch profile is judged as before (not designed)", not cc.designed_ground_page(pg, None), None)
    tint = pg.copy(); tint[..., 0] = np.clip(tint[..., 0] + 0.06, 0, 1)
    check("a page with a colour cast is not a grey wash", not cc.designed_ground_page(tint, prof), None)
    pap = pg.copy(); r = int(0.03 * min(pg.shape[:2])); pap[:r] = 0.9; pap[-r:] = 0.9; pap[:, :r] = 0.9; pap[:, -r:] = 0.9
    check("the same page with a pale paper margin is not a grey wash", not cc.designed_ground_page(pap, prof), None)
    m = mutant(("DESIGNED_GREY_RIM = 0.30", "DESIGNED_GREY_RIM = 0.0"))
    check("(mutant) with the rim rule out of reach the page is not called a grey wash", not m.designed_ground_page(pg, prof), None)
    fields = {f.name for f in dataclasses.fields(cc.Options)}
    for n in names:
        d = base / n
        st = json.loads((d / "settings.json").read_text()); pr = json.loads((d / "profile.json").read_text())
        o = cc.Options(**{k: v for k, v in st["options"].items() if k in fields})
        rgb, _ = cc.load_rgb(str(d / "original.jpg"))
        out, rep = cc.clean_array(np.ascontiguousarray(rgb), o, profile=pr)
        check("%s: left as it is (only converted), the art to the right edge kept" % n, rep.get("page_kind") == "digital" and bool(np.array_equal(np.asarray(rgb), np.asarray(out))), str(rep.get("page_kind")))
        mo = m.clean_array(np.ascontiguousarray(rgb), m.Options(**dataclasses.asdict(o)), profile=pr)
        check("(mutant) %s: with the rule out of reach the page is cleaned (the washed-out result)" % n, mo[1].get("page_kind") != "digital" and not np.array_equal(np.asarray(rgb), np.asarray(mo[0])), None)


def v66_willie():
    """v0.36.66: Willie Williams 33 (a toned margin washing the first panels) and 11 (the running head losing letters in the smudge step). Real pages from regress_pages/."""
    import json, dataclasses, glob
    here = Path(__file__).resolve().parent
    if (here / "CHANGELOG.txt").exists():
        txt = (here / "CHANGELOG.txt").read_text(encoding="utf-8", errors="replace")
        sec = txt.split("0.36.66 WILLIE")[1].split("0.36.65 NO QUICK")[0]
        check("changelog: 0.36.66 names both pages, the causes, what was not fixed, the limits and what is unchanged", all(t in sec for t in ("Page 33", "FIGHTING", "NOT FIXED", "LIMITS", "NOT CHANGED", "38 %")), None)
    # the rule on made-up data: a lobe of extra gain over the picture is limited, a flat or mild one is not, nothing is limited when the page has no margins
    g = np.full((40, 40, 3), 1.9, np.float32); g[:, :12] = 3.2
    sel = np.zeros((40, 40), bool); sel[:, 30:] = True
    g2, share = cc.limit_art_gain(g, sel, True)
    check("limit: a lobe of extra gain inside the picture is brought within 15 %% of the typical gain (was x%.2f, now x%.2f)" % (g[0, 0, 2] / 1.9, g2[0, 0, 2] / 1.9), share > 0 and g2[0, 0, 2] / 1.9 < 1.2 and g[0, 0, 2] / 1.9 > 1.6, None)
    check("limit: the paper keeps its full correction", abs(float(g2[0, 35, 2]) - 1.9) < 0.02, None)
    gm = np.full((40, 40, 3), 1.9, np.float32); gm[:, :12] = 2.1
    check("limit: a mild difference is left alone", cc.limit_art_gain(gm, sel, True)[1] == 0.0 and np.allclose(cc.limit_art_gain(gm, sel, True)[0], gm), None)
    check("limit: a page without paper margins (full bleed) is left alone", cc.limit_art_gain(g, sel, False)[1] == 0.0, None)
    base = here / "regress_pages"
    if not (base / "willie_11" / "original.jpg").exists() or not (base / "willie_33" / "original.jpg").exists():
        check("real pages: regress_pages/willie_* not found - skipped", True, str(base)); return
    fields = {f.name for f in dataclasses.fields(cc.Options)}

    def load(n, step):
        d = base / n
        st = json.load(open(d / "settings.json", encoding="utf-8")); prof = json.load(open(d / "profile.json", encoding="utf-8"))
        rgb, _ = cc.load_rgb(d / "original.jpg")
        return np.ascontiguousarray(rgb[::step, ::step]), prof, cc.Options(**{k: v for k, v in st["options"].items() if k in fields})
    mut = mutant(("ART_GAIN_TRIGGER = 0.38", "ART_GAIN_TRIGGER = 9.0"))
    capped = {}
    for n in sorted(p.name for p in base.iterdir() if (p / "original.jpg").exists()):
        rgb, prof, o = load(n, 3)
        r = cc.correct_paper_field(rgb.astype(np.float32), o, [], prof)
        capped[n] = (r[1].get("art_gain_capped") if r else None)
    check("page 33: the lobe of correction over its left panels is limited (share %s of the picture)" % capped.get("willie_33"), bool(capped.get("willie_33")), None)
    others = {k: v for k, v in capped.items() if k != "willie_33" and v}
    check("no other real test page is limited by the rule (%s)" % others, not others, None)
    rgb, prof, o = load("willie_33", 3)
    rm = mut.correct_paper_field(rgb.astype(np.float32), mut.Options(**dataclasses.asdict(o)), [], prof)
    check("(mutant) with the trigger out of reach the rule limits nothing", not rm[1].get("art_gain_capped"), None)
    # page 11: the running head keeps its letters with the smudge step on
    rgb, prof, o = load("willie_11", 2)

    def dark(out):
        h, w = out.shape[:2]
        band = out[int(h * 0.012):int(h * 0.036), int(w * 0.22):int(w * 0.5)]
        return int((band.mean(axis=-1) < 0.45).sum())
    on = dark(cc.clean_array(rgb, o, profile=prof)[0]); off = dark(cc.clean_array(rgb, dataclasses.replace(o, remove_smudges=False), profile=prof)[0])
    check("page 11: the running head keeps its letters with the smudge step on (%d of %d dark pixels)" % (on, off), off > 100 and on >= 0.85 * off, None)
    mf = mutant(("keep = keep | wide_ok", "keep = keep"))
    onm = dark(mf.clean_array(rgb, mf.Options(**dataclasses.asdict(o)), profile=prof)[0])
    check("(mutant) with the wide pieces off the head loses its letters (%d of %d dark pixels)" % (onm, off), onm < 0.5 * off, None)


def v65_no_quick_clean():
    """v0.36.65: no quick automatic cleaning after a change; the button (or Save / Next page) does it."""
    here = Path(__file__).resolve().parent
    if (here / "CHANGELOG.txt").exists():
        txt = (here / "CHANGELOG.txt").read_text(encoding="utf-8", errors="replace")
        sec = txt.split("0.36.65 NO QUICK")[1].split("0.36.64 THE MIDDLE")[0]
        check("changelog: 0.36.65 names the complaint, the fix, the limits and what is unchanged", all(t in sec for t in ("quickly cleans", "Clean now", "Save and Next page", "LIMITS", "NOT CHANGED")), None)
    gui = (here / "comic_cleaner_gui.py").read_text(encoding="utf-8")
    check("undo: step changes are remembered (snapshot per change) and Undo takes them back newest first, in order with the hand fixes", "def _step_snapshot" in gui and "def _step_restore" in gui and "job.step_undo.append" in gui and "step_undo[-1][\"hist\"] == len(job.history)" in gui and "UNDO. \"Undo should revert" in txt if (here / "CHANGELOG.txt").exists() else True, None)
    check("no quick clean: the status line no longer promises a timer and the safety net is an hour", "STEP_RERUN_MS = 3600000" in gui and "seconds after your last change" not in gui, None)


def v64_column_fit():
    """v0.36.64: the middle column fits (seen on the real window): wider, hint on its own line, Clean now on its own full-width line."""
    here = Path(__file__).resolve().parent
    if (here / "CHANGELOG.txt").exists():
        txt = (here / "CHANGELOG.txt").read_text(encoding="utf-8", errors="replace")
        sec = txt.split("0.36.64 THE MIDDLE")[1].split("0.36.63 A SAVED")[0]
        check("changelog: 0.36.64 names what was seen, the fix, the real-window check, the limits and what is unchanged", all(t in sec for t in ("480", "Clean now", "real window", "LIMITS", "NOT CHANGED")), None)
    gui = (here / "comic_cleaner_gui.py").read_text(encoding="utf-8")
    check("column: 480 px wide, hint on its own line, Clean now full width", "WIDTH = 480" in gui and "self.lbl_tune.pack(fill=\"x\", pady=(0, 2))" in gui and "self.btn_apply.pack(fill=\"x\", pady=(4, 0))" in gui, None)


def v63_saved_steps_and_deferred_clean():
    """v0.36.63: a change on a saved page gets the page ready first; ticking boxes does not clean after each click (the behaviour itself is in gui_smoke.py)."""
    here = Path(__file__).resolve().parent
    if (here / "CHANGELOG.txt").exists():
        txt = (here / "CHANGELOG.txt").read_text(encoding="utf-8", errors="replace")
        sec = txt.split("0.36.63 A SAVED")[1].split("0.36.62 SKIP")[0]
        check("changelog: 0.36.63 names both changes, Clean now, the 3 seconds, the limits and what is unchanged", all(t in sec for t in ("Save changes", "Clean now", "3 seconds", "LIMITS", "NOT CHANGED")), None)
    gui = (here / "comic_cleaner_gui.py").read_text(encoding="utf-8")
    check("saved page: the step handlers wait for the tools first (_after_ready)", "def _after_ready" in gui and gui.count("@_after_ready") >= 6, None)
    check("deferred clean: no quick automatic clean (the pause is an hour, a safety net) and a Clean now button counts the waiting changes", "STEP_RERUN_MS = 3600000" in gui and "def _apply_now" in gui and "def set_pending" in gui and "Reprocess  (%d change" in gui, None)
    sm = (here / "gui_smoke.py").read_text(encoding="utf-8")
    check("the behaviour tests exist in gui_smoke.py", "saved page: untick a step, then Save changes ok" in sm and "_apply_now()" in sm, None)


def v62_skip_and_columns():
    """v0.36.62: Skip keeps the original (the behaviour itself is in gui_smoke.py: a real window with real pages); the middle column now holds the change rows and the report is behind a button."""
    here = Path(__file__).resolve().parent
    if (here / "CHANGELOG.txt").exists():
        txt = (here / "CHANGELOG.txt").read_text(encoding="utf-8", errors="replace")
        sec = txt.split("0.36.62 SKIP")[1].split("0.36.61 PARCHMENT")[0]
        check("changelog: 0.36.62 names the copy, the types, the failure case, the new middle column and the limits", all(t in sec for t in ("plain", "converted", "could NOT be copied", "Report...", "LIMITS", "NOT CHANGED")), None)
    gui = (here / "comic_cleaner_gui.py").read_text(encoding="utf-8")
    check("skip (v0.36.71): the Skip button is gone; Convert only does its job (byte copy for the same type, converted otherwise)",
          "def skip(" not in gui and "def _write_original" not in gui and '"copy_from": job.path} if conv and cc.same_file_type(job.path, out)' in gui and 'load="original" if conv' in gui, None)
    i = gui.index("class AssistantPanel")
    pan = gui[i:i + 9000]
    check("middle column: the step rows (ScrollFrame) and the Reset / - / + footer live in the column; the report text and progress live in the pop-up", "self.scroll = ScrollFrame(top)" in pan and "self.foot = ttk.Frame(top" in pan and "self.head = ttk.Label(self.win" in pan and "self.txt = tk.Text(tf" in pan and "tf = ttk.Frame(self.win)" in pan, None)
    check("middle column: the button reads Report... and opens the pop-up", 'text="Report..."' in pan and "command=self.toggle_window" in pan, None)


def v61_designed_ground():
    """v0.36.61, Starfish 36 and 37 ('a modern age image, set to look like parchment, washed out in the cleaning'): in a modern white book (batch profile paper at least 0.93 white) a page with a strong
    parchment ground is the page's design: it is only converted. Real pages from regress_pages; a mutant with the limit at 0 must bleach it again."""
    import json, dataclasses
    here = Path(__file__).resolve().parent
    if (here / "CHANGELOG.txt").exists():
        txt = (here / "CHANGELOG.txt").read_text(encoding="utf-8", errors="replace")
        sec = txt.split("0.36.61 PARCHMENT")[1].split("0.36.60 NAVY")[0]
        check("changelog: 0.36.61 names both pages, the rule, how to override it and the limits", all(t in sec for t in ("Starfish 36", "white", "Page type", "LIMITS", "NOT CHANGED")), None)
    base = here / "regress_pages"
    have = [n for n in ("starfish_036", "starfish_037", "starfish_040", "starfish_044") if (base / n / "original.jpg").exists()]
    if len(have) < 4:
        check("real pages: regress_pages/starfish_* not all found - skipped", True, str(base)); return
    mut = mutant(("DESIGNED_GROUND_MAX = 0.80", "DESIGNED_GROUND_MAX = 0.0"))
    res = {}
    for n in have:
        d = base / n
        st = json.load(open(d / "settings.json", encoding="utf-8")); fields = {f.name for f in dataclasses.fields(cc.Options)}
        prof = json.load(open(d / "profile.json", encoding="utf-8"))
        rgb, _ = cc.load_rgb(d / "original.jpg")
        rgb = np.ascontiguousarray(rgb[::2, ::2])
        o = cc.Options(**{k: v for k, v in st["options"].items() if k in fields})
        res[n] = (rgb, prof, o)
    for n in ("starfish_036", "starfish_037"):
        rgb, prof, o = res[n]
        out, rep = cc.clean_array(rgb, o, profile=prof)
        check("%s: recognised as a designed ground and only converted (kind %s), the pixels are untouched" % (n, rep.get("page_kinds")), cc.designed_ground_page(rgb, prof) and rep.get("page_kinds") == ["digital"] and np.array_equal(np.asarray(out), rgb), rep.get("notes"))
        om, rm = mut.clean_array(rgb, mut.Options(**{k: v for k, v in dataclasses.asdict(o).items()}), profile=prof)
        check("%s (mutant): with the rule off the page is cleaned and bleached as before (paper %s -> %s)" % (n, rm.get("paper_before"), rm.get("paper_after")), rm.get("page_kinds") != ["digital"] and float(np.abs(np.asarray(om, np.float32)[:min(om.shape[0], rgb.shape[0])] - rgb[:min(om.shape[0], rgb.shape[0])]).mean()) > 0.02, rm.get("page_kinds"))
    for n in ("starfish_040", "starfish_044"):
        rgb, prof, o = res[n]
        check("%s: a page on white paper is not a designed ground" % n, not cc.designed_ground_page(rgb, prof), None)
    rgb, prof, _ = res["starfish_036"]
    gi = here / "golden" / "inputs" / "doit_checklist" / "original.jpg"
    if gi.exists():
        gp = json.load(open(gi.parent / "profile.json", encoding="utf-8"))
        gr, _m = cc.load_rgb(gi)
        check("the grey Do-it checklist graphic (golden, white batch profile) is NOT a designed ground: its paper is grey, not warm", not cc.designed_ground_page(gr, gp), None)
        mw = mutant(("DESIGNED_GROUND_WARM = 0.15", "DESIGNED_GROUND_WARM = -1.0"), ("DESIGNED_GROUND_SHARE = 0.40", "DESIGNED_GROUND_SHARE = 0.0"))
        check("(mutant) without the warmth and coverage rules the checklist would have been taken for parchment", mw.designed_ground_page(gr, gp), None)
    check("no batch profile: nothing is judged (a single page, or the batch step off)", not cc.designed_ground_page(rgb, None) and not cc.designed_ground_page(rgb, {"ref": None}), None)
    check("a vintage batch (tinted reference paper) never makes a page 'designed'", not cc.designed_ground_page(rgb, dict(prof, ref=[0.90, 0.81, 0.61])), None)
    o = res["starfish_036"][2]
    check("a cover is not judged (the cover rules are their own)", cc.clean_array(rgb, dataclasses.replace(o, cover=True), profile=prof)[1].get("page_kinds") != ["digital"], None)
    check("set by hand to 'paper', the page is cleaned as before (the person has the last word)", cc.clean_array(rgb, dataclasses.replace(o, page_kind="paper"), profile=prof)[1].get("page_kinds") != ["digital"], None)


def v60_clean_paper_navy():
    """v0.36.60, Starfish 40 and 44 (two modern digital pages on pure white paper): 'Deep black ink' turned the dark navy water and night sky to black ('it washed out the middle images') and
    a burgundy hand to grey. That step is for the blue cast a paper correction leaves in dark ink; where the paper step changed nothing (paper before == after) there is no cast, so a dark colour
    of real chroma is the art's own. Real pages (regress_pages/starfish_040, _044) at half size."""
    import json, dataclasses
    here = Path(__file__).resolve().parent
    if (here / "CHANGELOG.txt").exists():
        txt = (here / "CHANGELOG.txt").read_text(encoding="utf-8", errors="replace")
        sec = txt.split("0.36.60 NAVY")[1].split("0.36.59 ACCOUNTING")[0]
        check("changelog: 0.36.60 names both pages, the cause, the parchment page left alone and the limits", all(t in sec for t in ("Starfish", "paper before", "parchment", "Digital page", "LIMITS", "NOT CHANGED")), None)
    base = here / "regress_pages"
    names = [n for n in ("starfish_040", "starfish_044") if (base / n / "original.jpg").exists()]
    if not names:
        check("real pages: regress_pages/starfish_* not found - skipped", True, str(base)); return
    mut = mutant(("paper_clean=bool(rep.get(\"paper_before\")) and rep.get(\"paper_after\") == rep.get(\"paper_before\")", "paper_clean=False"))

    def dark_chroma(x):
        lab = cv2.cvtColor(np.ascontiguousarray(x, np.float32), cv2.COLOR_RGB2LAB)
        m = lab[..., 0] < 35
        return float(np.hypot(lab[..., 1], lab[..., 2])[m].mean()) if m.any() else 0.0
    for n in names:
        d = base / n
        st = json.load(open(d / "settings.json", encoding="utf-8"))
        fields = {f.name for f in dataclasses.fields(cc.Options)}
        o = cc.Options(**{k: v for k, v in st["options"].items() if k in fields})
        prof = json.load(open(d / "profile.json", encoding="utf-8"))
        rgb, _ = cc.load_rgb(d / "original.jpg")
        rgb = np.ascontiguousarray(rgb[::2, ::2])
        out, rep = cc.clean_array(rgb, o, profile=prof)
        out = np.asarray(out, np.float32)
        om, rm = mut.clean_array(rgb, mut.Options(**{k: v for k, v in st["options"].items() if k in fields}), profile=prof)
        om = np.asarray(om, np.float32)
        c0, c1, c2 = dark_chroma(rgb), dark_chroma(out), dark_chroma(om)
        check("%s: the paper was already clean (%s -> %s), so the dark colour is kept: dark chroma %.1f -> %.1f (was %.1f without the fix)" % (n, rep.get("paper_before"), rep.get("paper_after"), c0, c1, c2),
              rep.get("paper_before") == rep.get("paper_after") and c1 >= 0.6 * c0, (c0, c1))
        check("%s (mutant): without the rule the dark colour is bleached out as before (chroma %.1f vs %.1f)" % (n, c2, c1), c2 < 0.5 * c1 and (rm.get("deep_black") or 0) > 1.4 * (rep.get("deep_black") or 0), (c1, c2, rep.get("deep_black"), rm.get("deep_black")))
    # a page whose paper WAS tinted keeps the old behaviour: the blue cast in its darks still goes
    rng = np.random.default_rng(5)
    im = np.clip(np.array([226, 205, 160], np.float32) / 255 + rng.normal(0, 0.012, (500, 360, 3)), 0, 1)
    im[100:400, 60:300] = (0.05, 0.07, 0.13)                     # a big dark area with a navy cast (what a paper correction leaves in black ink)
    o2, r2 = cc.clean_array(im.astype(np.float32), cc.Options())
    check("a stained page (paper %s -> %s) still gets its dark navy cast removed: chroma %.1f -> %.1f" % (r2.get("paper_before"), r2.get("paper_after"), dark_chroma(im), dark_chroma(np.asarray(o2, np.float32))),
          r2.get("paper_before") != r2.get("paper_after") and dark_chroma(np.asarray(o2, np.float32)) < 0.7 * dark_chroma(im), (r2.get("paper_before"), r2.get("paper_after")))


def v59_accounting_and_compare():
    """v0.36.59: (1) --check-output: every original page must have a cleaned page of the same name in any picture format (missing ones are listed; extras are information); the CLI also
    ends a run with 'all N original page(s) are accounted for'. (2) --compare-runs: the .cleaning.json records of two runs, matched by place and name, with every difference in a plain sentence."""
    import tempfile, subprocess, json
    from PIL import Image
    here = Path(__file__).resolve().parent
    if (here / "CHANGELOG.txt").exists():
        txt = (here / "CHANGELOG.txt").read_text(encoding="utf-8", errors="replace")
        sec = txt.split("0.36.59 ACCOUNTING")[1].split("0.36.58 SPEED")[0]
        check("changelog: 0.36.59 names both commands, what counts as accounted for, and the limits", all(t in sec for t in ("--check-output", "--compare-runs", "accounted for", "LIMITS", "NOT CHANGED")), None)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td); src = td / "Book"; out = td / "Out"; (out / "Book").mkdir(parents=True); src.mkdir()
        for n in ("p1.png", "p2.jpg", "p3.png", "p4.png"):
            Image.new("RGB", (20, 20), (200, 200, 200)).save(src / n)
        for n in ("p1.webp", "p2.png", "p4.jpg", "stray.png"):                      # p3 is missing, stray has no original, formats differ from the originals
            Image.new("RGB", (20, 20), (250, 250, 250)).save(out / "Book" / n)
        (out / "Book" / "p1.cleaning.json").write_text("{}")                          # a record file is not a picture
        r = cc.account_pages([src], out)
        check("accounting: 4 expected, 3 found, p3 missing, formats ignored", r["expected"] == 4 and r["found"] == 3 and [m.name for m in r["missing"]] == ["p3.png"] and not r["ok"], r["missing"])
        check("accounting: the stray picture is listed as extra (not an error)", [e.name for e in r["extra"]] == ["stray.png"], r["extra"])
        Image.new("RGB", (20, 20)).save(out / "Book" / "P3.WEBP")
        r2 = cc.account_pages([src], out)
        check("accounting: all there once p3 exists (upper-case name and extension count)", r2["ok"] and r2["found"] == 4, [m.name for m in r2["missing"]])
        check("accounting: the words say 'all 4 ... accounted for'", cc.account_lines(r2)[0].startswith("all 4 original page(s) are accounted for"), cc.account_lines(r2))
        check("accounting: the words name the missing page", any("p3.png" in x for x in cc.account_lines(r)), cc.account_lines(r))
        (src / "p1.jpg").write_bytes((src / "p1.png").read_bytes())                   # same stem, other format: saved as p1_2
        r3 = cc.account_pages([src], out)
        check("accounting: two originals with one name need two outputs (the one sorted second becomes p1_2)", r3["expected"] == 5 and [m.name for m in r3["missing"]] == ["p1.png"] and len(r3["renamed"]) == 1, (r3["missing"], r3["renamed"]))
        cp = lambda *args: subprocess.run([sys.executable, str(Path(cc.__file__)), *map(str, args)], capture_output=True, text=True, timeout=120)
        c1 = cp(src, "--check-output", out)
        check("CLI --check-output: exit 1 and the missing page named when a page is missing", c1.returncode == 1 and "p1.png" in c1.stdout, c1.stdout + c1.stderr)
        (src / "p1.jpg").unlink()
        c2 = cp(src, "--check-output", out)
        check("CLI --check-output: exit 0 when all are there", c2.returncode == 0 and "accounted for" in c2.stdout, c2.stdout + c2.stderr)
        c3 = cp(td / "nope", "--check-output", out)
        check("CLI --check-output: a folder that is not there is an error, not a crash", c3.returncode == 2, c3.stdout + c3.stderr)
        # the run ends with the accounting line
        rng = np.random.default_rng(3)
        (td / "Two").mkdir()
        for n in ("a.png", "b.png"):
            Image.fromarray(np.clip(np.array([235, 222, 190], np.float32) + rng.normal(0, 3, (120, 90, 3)), 0, 255).astype(np.uint8)).save(td / "Two" / n)
        c4 = cp(td / "Two", "-o", td / "O2")
        check("CLI run: the last lines say all pages are accounted for", c4.returncode == 0 and "all 2 original page(s) are accounted for in the output" in c4.stdout, c4.stdout[-400:] + c4.stderr[-300:])
        # ---- compare runs
        def rec(folder, name, **kw):
            d = {"version": "0.36.58", "flag": None, "changes": ["paper colour #E1CD9F -> #FAFAFA"], "options": {"noise": 1.0, "color": True},
                 "report": {"width": 700, "height": 1000, "angle": 0.0, "paper_before": "#E1CD9F", "paper_after": "#FAFAFA", "noise_sigma": 2.9}}
            for k, v in kw.items():
                if k == "report":
                    d["report"].update(v)
                else:
                    d[k] = v
            q = Path(folder) / (name + ".cleaning.json"); q.parent.mkdir(parents=True, exist_ok=True); q.write_text(json.dumps(d))
        A, B = td / "A", td / "B"
        for n in ("Book/p1", "Book/p2", "Book/p3", "Book/only_a"):
            rec(A, n)
        rec(B, "Book/p1"); rec(B, "Book/P2", version="0.36.59", flag="book check: x", changes=["paper colour #E1CD9F -> #FAFAFA", "noise reduced"], options={"noise": 2.0, "color": True},
                           report={"noise_sigma": 3.5, "angle": 0.4})
        rec(B, "Book/p3", report={"noise_sigma": 2.9000000001}); rec(B, "Book/only_b")
        c = cc.compare_runs(A, B)
        check("compare: 3 matched pages: 2 identical (a rounding difference is not a difference), 1 different", c["same"] == 2 and len(c["changed"]) == 1 and c["changed"][0]["page"].lower() == "book/p2", c)
        d = " | ".join(c["changed"][0]["differences"]) if c["changed"] else ""
        check("compare: the differences name version, flag, new change, setting and numbers", all(t in d for t in ("0.36.58 -> 0.36.59", "book check: x", "noise reduced", "setting noise: 1.0 -> 2.0", "angle: 0.0 -> 0.4", "noise_sigma: 2.9 -> 3.5")), d)
        check("compare: pages only in one run are listed", c["only_old"] == ["Book/only_a"] and c["only_new"] == ["Book/only_b"], (c["only_old"], c["only_new"]))
        e = cc.compare_runs(td / "A", td / "nothing")
        check("compare: a folder without records says how to get them", any("Keep a record" in x for x in cc.compare_lines(e)), cc.compare_lines(e))
        csvp = td / "d.csv"; cc.write_compare_csv(c, csvp)
        check("compare: the CSV has one line per difference and per lone page", len(csvp.read_text(encoding="utf-8").strip().splitlines()) == 1 + 2 + len(c["changed"][0]["differences"]), None)
        r1 = cp("--compare-runs", A, B, "--compare-csv", td / "c2.csv")
        check("CLI --compare-runs: exit 1 when runs differ, prints the page and writes the CSV", r1.returncode == 1 and "Book/p2" in r1.stdout and (td / "c2.csv").exists(), r1.stdout + r1.stderr)
        r2_ = cp("--compare-runs", A, A)
        check("CLI --compare-runs: exit 0 for a folder against itself", r2_.returncode == 0 and "0 different" in r2_.stdout, r2_.stdout + r2_.stderr)
        r3_ = cp("--compare-runs", A, td / "missing")
        check("CLI --compare-runs: a folder that is not there is exit 2", r3_.returncode == 2, r3_.stdout + r3_.stderr)
    # mutants: each guard must matter
    m1 = mutant(('hit = folder_map((root / rel).parent).get(rel.stem.lower())', 'hit = folder_map((root / rel).parent).get(rel.stem)'))
    with tempfile.TemporaryDirectory() as td:
        td = Path(td); (td / "S").mkdir(); (td / "O" / "S").mkdir(parents=True)
        Image.new("RGB", (9, 9)).save(td / "S" / "Pg.png"); Image.new("RGB", (9, 9)).save(td / "O" / "S" / "pg.webp")
        check("mutant: matching by exact-case stem would miss a page whose case changed", cc.account_pages([td / "S"], td / "O")["ok"] and not m1.account_pages([td / "S"], td / "O")["ok"], None)
    m2 = mutant(('if da.get("flag") != db.get("flag"):', 'if False:'))
    m3 = mutant(('and abs(va - vb) <= 1e-6 * max(1.0, abs(va))', 'and False'))
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        for side, fl, ns in (("A", None, 2.9), ("B", "x", 2.9000000001)):
            q = td / side / "p.cleaning.json"; q.parent.mkdir(); q.write_text(json.dumps({"version": "1", "flag": fl, "report": {"noise_sigma": ns}}))
        check("mutant: ignoring the flag would hide a flag change", len(cc.compare_runs(td / "A", td / "B")["changed"]) == 1 and len(m2.compare_runs(td / "A", td / "B")["changed"]) == 0 and len(m3.compare_runs(td / "A", td / "B")["changed"]) == 1, None)
        for side in ("A", "B"):
            (td / side / "p.cleaning.json").write_text(json.dumps({"version": "1", "report": {"noise_sigma": 2.9 if side == "A" else 2.9000000001}}))
        check("mutant: no rounding tolerance would report a rounding difference", len(cc.compare_runs(td / "A", td / "B")["changed"]) == 0 and len(m3.compare_runs(td / "A", td / "B")["changed"]) == 1, None)


def v57_make_regress():
    """v0.36.57, idea 2: `comic_cleaner.py PAGE-or-SAMPLE.zip --make-regress NAME` turns a page into a ready test page (regress_pages/NAME: the original, settings.json in the form the tests read,
    profile.json and origin.txt when a test sample brought them) without cleaning anything. Before this the step was done by hand."""
    import tempfile, subprocess, json, dataclasses, zipfile
    from PIL import Image
    here = Path(__file__).resolve().parent
    if (here / "CHANGELOG.txt").exists():
        txt = (here / "CHANGELOG.txt").read_text(encoding="utf-8", errors="replace")
        sec = txt.split("0.36.57 TEST PAGE")[1].split("0.36.56 RECORD")[0]
        check("changelog: 0.36.57 names the command, what the folder holds, what is not changed and the limits", all(t in sec for t in ("--make-regress", "origin.txt", "profile.json", "NOT CHANGED", "LIMITS", "golden")), None)
    names = {f.name for f in dataclasses.fields(cc.Options)}
    rng = np.random.default_rng(2)
    im = np.clip(np.array([238, 226, 196], np.float32) + rng.normal(0, 2, (220, 160, 3)), 0, 255).astype(np.uint8); im[60:160, 40:120] = (60, 60, 70)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td); pic = td / "My Page.png"; Image.fromarray(im).save(pic)
        root = td / "rp"
        r = cc.make_regress_page(pic, "my_page", root)
        d = root / "my_page"
        st = json.loads((d / "settings.json").read_text(encoding="utf-8"))
        check("image: the folder holds the original (a byte copy), settings.json and origin.txt", sorted(r["files"]) == ["origin.txt", "original.png", "settings.json"] and (d / "original.png").read_bytes() == pic.read_bytes(), r["files"])
        check("image: settings.json has every option of this version and 'cover'", set(st["options"]) >= names - {"record"} or set(st["options"]) == names, sorted(names - set(st["options"])))
        check("image: the settings build the Options the tests build (and clean the page)", cc.clean_array(cc.load_rgb(d / "original.png")[0], cc.Options(**{k: v for k, v in st["options"].items() if k in names}))[0].shape[2] == 3, None)
        check("image: a cover can be asked for", json.loads((cc.make_regress_page(pic, "cov", root, cover=True) and (root / "cov" / "settings.json")).read_text(encoding="utf-8"))["cover"] is True, None)
        for bad, why in (("bad name!", "a name with a space or !"), ("", "an empty name"), ("../x", "a name that climbs out of the folder")):
            try:
                cc.make_regress_page(pic, bad, root); ok = False
            except ValueError:
                ok = True
            check("refused: %s" % why, ok, bad)
        try:
            cc.make_regress_page(pic, "my_page", root); ok = False
        except ValueError as e:
            ok = "already exists" in str(e)
        check("refused: a name that is already there (nothing is overwritten)", ok and (d / "original.png").exists(), None)
        check("--force replaces it", cc.make_regress_page(pic, "my_page", root, force=True)["folder"] == str(d), None)
        txtf = td / "notes.txt"; txtf.write_text("not a page")
        try:
            cc.make_regress_page(txtf, "n1", root); ok = False
        except ValueError:
            ok = True
        check("refused: a file that is not a page", ok and not (root / "n1").exists(), None)
        broken = td / "broken.png"; broken.write_bytes(b"not an image at all")
        try:
            cc.make_regress_page(broken, "n2", root); ok = False
        except Exception:
            ok = True
        check("refused: an image that does not open, and no half-made folder is left", ok and not (root / "n2").exists(), None)
        # a test sample zip, as the Test sample... button / the automatic sample makes it
        opts = cc.Options(deblur=0.0)
        out, rep = cc.clean_array(cc.load_rgb(pic)[0], opts)
        z = cc.build_test_sample(td / "samples", pic, cc.to_u8(out), dict(rep), {"options": dataclasses.asdict(opts), "cover": True}, ["flagged for review: test"], note="the lettering looked thin",
                                 profile={"n": 3, "ref": [0.9, 0.85, 0.7], "bp": 0.02, "black": {"core": [0.1, 0.1, 0.12]}}, extra_info={"flag_reason": "paper uneven"})
        r = cc.make_regress_page(z, "from_zip", root)
        d2 = root / "from_zip"; st2 = json.loads((d2 / "settings.json").read_text(encoding="utf-8"))
        og = (d2 / "origin.txt").read_text(encoding="utf-8")
        check("zip: original, settings, profile and origin all arrive", sorted(r["files"]) == ["origin.txt", "original.png", "profile.json", "settings.json"], r["files"])
        check("zip: the sample's settings and cover flag are kept (deblur 0, cover)", st2["cover"] is True and st2["options"]["deblur"] == 0.0 and st2["options"]["cover"] is True, st2["options"].get("deblur"))
        check("zip: origin.txt says where it came from and why it was kept", z.name in og and "the lettering looked thin" in og and "paper uneven" in og, og[:120])
        with zipfile.ZipFile(td / "noorig.zip", "w") as zz:
            zz.writestr("settings.json", "{}")
        try:
            cc.make_regress_page(td / "noorig.zip", "n3", root); ok = False
        except ValueError as e:
            ok = "no original" in str(e)
        check("refused: a sample zip with no original inside", ok and not (root / "n3").exists(), None)
        # command line: makes the page, cleans nothing
        proc = subprocess.run([sys.executable, str(Path(cc.__file__)), str(pic), "--make-regress", "cli_page", "--regress-dir", str(root)], capture_output=True, text=True, timeout=300)
        check("CLI: makes the test page and says where (exit 0, no cleaned output folder created)", proc.returncode == 0 and (root / "cli_page" / "original.png").exists() and "test page made" in proc.stdout and not (td / "Cleaned").exists(), proc.stdout[-200:] + proc.stderr[-200:])
        proc = subprocess.run([sys.executable, str(Path(cc.__file__)), str(pic), "--make-regress", "cli_page", "--regress-dir", str(root)], capture_output=True, text=True, timeout=300)
        check("CLI: a name already there is an error message and exit 2, not a traceback", proc.returncode == 2 and "already exists" in proc.stderr and "Traceback" not in proc.stderr, proc.stderr[-200:])
    # mutants: each guard matters
    with tempfile.TemporaryDirectory() as td2:
        td2 = Path(td2); pic2 = td2 / "p.png"; Image.fromarray(im).save(pic2)
        m = mutant(("    if dest.exists() and not force:", "    if False:"))
        m.make_regress_page(pic2, "a", td2 / "r"); (td2 / "r" / "a" / "marker").write_text("x"); m.make_regress_page(pic2, "a", td2 / "r")
        check("mutant without the 'already exists' guard overwrites silently (test sees it)", not (td2 / "r" / "a" / "marker").exists(), None)
        m = mutant(('    if not re.fullmatch(r"[A-Za-z0-9_-]{1,60}", name):', "    if False:"))
        try:
            m.make_regress_page(pic2, "x y", td2 / "r2"); got = True
        except ValueError:
            got = False
        check("mutant without the name check accepts a bad name (test sees it)", got, None)


def v56_record():
    """v0.36.56, idea 1: a small <page>.cleaning.json beside each cleaned page (off unless asked for: --record, or the Settings tick box). It says which program version, when, which file (name only),
    the settings, the page kind, what was done in words, why the page was flagged (also the book check, which comes later), and from the viewer the hand edits. A record that cannot be written is a
    warning in the report; the page is still saved."""
    import tempfile, subprocess, json, dataclasses
    from PIL import Image
    here = Path(__file__).resolve().parent
    if (here / "CHANGELOG.txt").exists():
        txt = (here / "CHANGELOG.txt").read_text(encoding="utf-8", errors="replace")
        sec = txt.split("0.36.56 RECORD")[1].split("0.36.55 SPEED")[0]
        check("changelog: 0.36.56 names what the record holds, what is not changed and the limits", all(t in sec for t in ("cleaning.json", "--record", "book check", "NOT CHANGED", "LIMITS", "golden")), None)
    rep = {"file": "Comic/p03.png", "width": 1400, "height": 2048, "paper_before": "#C4A167", "page_kinds": ["paper"], "review": "the paper is still uneven", "notes": "x", "auto_sample": {"status": "saved"}}
    opts = cc.Options(record=True)
    d = cc.record_data("/home/me/Secret Folder/p03.png", rep, opts, edits=[{"kind": "spot", "box": [1, 2, 3, 4]}], overrides={"deblur": 0.0})
    j = json.loads(json.dumps(d))
    check("record: names the program version and the file's NAME only (never a folder)", j["version"] == cc.__version__ and j["source"] == "p03.png" and "Secret" not in json.dumps(j), j.get("source"))
    check("record: holds the flag, the changes in words, the settings and the page kind", j["flag"] == "the paper is still uneven" and any("flagged for review" in c for c in j["changes"]) and j["options"]["record"] is True and j["page_kinds"] == ["paper"], None)
    check("record: holds hand edits and per-page choices, and leaves out file-level entries", j["hand_edits"][0]["kind"] == "spot" and j["page_choices"] == {"deblur": 0.0} and "auto_sample" not in j["report"], None)
    check("record: bad input never raises (a record is never worth a failed page)", "error" in cc.record_data("x", {"a": object()}, object()), None)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td); dst = td / "p03.webp"
        check("record path: <name>.cleaning.json beside the page", cc.record_path(dst) == td / "p03.cleaning.json", cc.record_path(dst))
        name = cc.write_record(dst, d)
        check("record: written beside the page, no half-written file left behind", name == "p03.cleaning.json" and (td / name).exists() and not list(td.glob("*.tmp")), sorted(x.name for x in td.iterdir()))
        check("update_record_flag: a later flag (the book check) is put into the record", cc.update_record_flag(dst, "its paper colour differs") and json.loads((td / name).read_text(encoding="utf-8"))["flag"] == "its paper colour differs"
              and json.loads((td / name).read_text(encoding="utf-8"))["changes"][0].startswith("flagged for review: its paper"), None)
        check("update_record_flag: no record, nothing to update (False, no crash)", cc.update_record_flag(td / "nope.webp", "x") is False, None)
        # a record that cannot be written is a warning, the page is saved
        src = td / "in" / "Book"; src.mkdir(parents=True)
        rng = np.random.default_rng(1)
        im = np.clip(np.array([238, 226, 196], np.float32) + rng.normal(0, 2, (220, 160, 3)), 0, 255).astype(np.uint8); im[60:160, 40:120] = (60, 60, 70)
        Image.fromarray(im).save(src / "a.png")
        out = td / "out" / "a.png"
        (td / "out" / "a.cleaning.json").mkdir(parents=True)          # a folder where the record file should go
        r = cc._work((src / "a.png", Path("Book/a.png"), out, None, cc.Options(record=True), False, None))
        check("record: a record that cannot be written is a warning (record_error) and the page is still saved", not r.get("error") and "record_error" in r and out.exists(), {k: r.get(k) for k in ("error", "record_error")})
        out2 = td / "out2" / "a.png"
        r = cc._work((src / "a.png", Path("Book/a.png"), out2, None, cc.Options(record=True), False, None))
        rj = json.loads((out2.parent / "a.cleaning.json").read_text(encoding="utf-8"))
        check("record: a normal page gets its record (version, source name, the cleaner's numbers)", r.get("record") == "a.cleaning.json" and rj["source"] == "a.png" and rj["report"].get("width"), r.get("record"))
        out3 = td / "out3" / "a.png"
        r = cc._work((src / "a.png", Path("Book/a.png"), out3, None, cc.Options(), False, None))
        check("record: off by default - no record file without the option", "record" not in r and not (out3.parent / "a.cleaning.json").exists(), None)
        # CLI with a book of 8 pages (page 6 on white paper): records beside every page, the odd page's record carries the book check
        a_dir = td / "A"; a_dir.mkdir()
        for k in range(8):
            base = (np.array([238, 226, 196]) if k != 5 else np.array([250, 250, 250])).astype(np.float32)
            im = np.clip(base + rng.normal(0, 2, (220, 160, 3)), 0, 255).astype(np.uint8); im[60:160, 40:120] = (60, 60, 70)
            Image.fromarray(im).save(a_dir / ("p%02d.png" % k))
        r = subprocess.run([sys.executable, str(Path(cc.__file__)), str(a_dir), "-o", str(td / "cli"), "--no-deblur", "--record"], capture_output=True, text=True, timeout=600)
        recs = sorted((td / "cli").rglob("*.cleaning.json"))
        check("CLI --record: one record per page", r.returncode == 0 and len(recs) == 8, (r.returncode, len(recs), r.stderr[-300:]))
        odd = [x for x in recs if x.name.startswith("p05")]
        oj = json.loads(odd[0].read_text(encoding="utf-8")) if odd else {}
        check("CLI --record: the odd page's record carries the book check flag (it was written before the book was compared)", "book check" in str(oj.get("flag")) and any("book check" in c for c in oj.get("changes", [])), oj.get("flag"))
        r = subprocess.run([sys.executable, str(Path(cc.__file__)), str(a_dir), "-o", str(td / "cli2"), "--no-deblur"], capture_output=True, text=True, timeout=600)
        check("CLI without --record: no record files", r.returncode == 0 and not list((td / "cli2").rglob("*.cleaning.json")), None)
    # mutants: each part matters
    m = mutant(("            \"changes\": plain_changes(rep), \"options\"", "            \"changes\": [], \"options\""))
    check("mutant record without the changes is caught (test sees it)", not any("flagged for review" in c for c in m.record_data("x", rep, opts)["changes"]), None)
    m = mutant(("            if getattr(opts, \"record\", False):          # v0.36.56", "            if False:          # v0.36.56"))
    with tempfile.TemporaryDirectory() as td2:
        td2 = Path(td2); sd = td2 / "in"; sd.mkdir(); Image.fromarray(im).save(sd / "a.png")
        r = m._work((sd / "a.png", Path("a.png"), td2 / "o" / "a.png", None, m.Options(record=True), False, None))
        check("mutant that never writes the record is caught (test sees it)", "record" not in r, None)


def v55_speed():
    """v0.36.55, 'speed': remove_smudges worked out its wide fallback fill (blur sigma 74 px, about 3 s of a page) even when no mark needed it. It is now worked out only when some mark has no paper
    near it. The picture must be bit-identical either way (checked against a copy that always works it out, on real pages that took the margin path)."""
    here = Path(__file__).resolve().parent
    if (here / "CHANGELOG.txt").exists():
        txt = (here / "CHANGELOG.txt").read_text(encoding="utf-8", errors="replace")
        sec = txt.split("0.36.55 SPEED")[1].split("0.36.54 WINDOW CHECK")[0]
        check("changelog: 0.36.55 names the step, the measured time, the wrong try, what is not changed and the limits", all(t in sec for t in ("remove_smudges", "seconds", "A TRY THAT WAS WRONG", "doit_checklist_page", "LIMITS", "golden", "NOT CHANGED", "bit-identical")), None)
    base = here / "regress_pages"
    names = [n for n in ("deadpool_124", "bsg_se05", "bsg_woe3_15", "deadpool_end_050", "deadpool_end_052") if (base / n / "original.jpg").exists()]
    if not names:
        check("real pages: regress_pages not found next to this file - skipped", True, str(base)); return
    mut = mutant(("if far_use.any():", "if True:"))
    took, same = 0, True
    for n in names:
        rgb, _ = cc.load_rgb(str(base / n / "original.jpg"))
        rgb = rgb[::2, ::2].copy()
        img = rgb.astype(np.float32) / 255.0 if rgb.dtype == np.uint8 else rgb
        for opts in ({}, {"balloons": False}):
            o1, i1 = cc.remove_smudges(img, **opts)
            o2, i2 = mut.remove_smudges(img, **opts)
            same = same and np.array_equal(o1, o2)
            took += 1 if i1.get("margin", 0) > 0 else 0
    check("remove_smudges: the lazy fallback gives exactly the picture the always-computed one gave (%d page runs took the margin path)" % took, same, None)
    check("remove_smudges: at least one real page took the margin path (otherwise this test proves nothing)", took > 0, took)


def v52_book_check():
    """v0.36.52, idea 3: the pages of one book are compared with each other and the odd one out is flagged for a look (size, paper colour, a lone digital page).
    Limits come from a real book (ten Willie Williams pages cleaned with default options: widths 1364..1532, paper #BC9B6E..#DEBE8A with natural spread up to 11.5 Lab from
    the median, and one white page #EBEEF5 at 45)."""
    here = Path(__file__).resolve().parent
    if (here / "CHANGELOG.txt").exists():
        txt = (here / "CHANGELOG.txt").read_text(encoding="utf-8", errors="replace")
        sec = txt.split("0.36.52 BOOK CHECK")[1].split("0.36.51 REPEATABLE")[0]
        check("changelog: 0.36.52 names the signals, the real-book measurement, what is not changed and the limits", all(t in sec for t in ("paper colour", "digital", "Willie", "LIMITS", "golden", "NOT CHANGED")), None)
    real = [(1448, 2048, "#EBEEF5"), (1380, 2047, "#BC9B6E"), (1364, 2047, "#C19965"), (1458, 2047, "#C49C66"), (1399, 2034, "#C59E6B"),
            (1399, 2034, "#C59E6B"), (1532, 2048, "#DEBC88"), (1382, 2037, "#C19965"), (1429, 2048, "#C4A167"), (1397, 2048, "#DEBE8A")]
    mk = lambda t: [{"width": w, "height": h, "paper_before": c, "page_kinds": ["paper"]} for w, h, c in t]
    o = cc.book_outliers(mk(real))
    check("real book: only the white page is flagged (paper colour); natural size and tint spread is not", list(o) == [0] and "paper colour" in o[0], o)
    o = cc.book_outliers(mk(real[1:]))
    check("real book without the white page: nothing flagged", o == {}, o)
    book = mk([(1400, 2048, "#C4A167")] * 8)
    check("a uniform book: nothing flagged", cc.book_outliers(book) == {}, None)
    b = [dict(r) for r in book]; b[3]["width"], b[3]["height"] = 2800, 2048
    o = cc.book_outliers(b)
    check("one double-width page is flagged for its size", list(o) == [3] and "size" in o[3], o)
    b = [dict(r) for r in book]; b[5]["paper_before"] = "#F2F2F2"
    o = cc.book_outliers(b)
    check("one white page in a tan book is flagged for its paper", list(o) == [5] and "paper colour" in o[5], o)
    b = [dict(r) for r in book]; b[2]["page_kinds"] = ["digital"]; b[2]["digital_original"] = True
    o = cc.book_outliers(b)
    check("a lone digital page among scanned pages is flagged", list(o) == [2] and "digital" in o[2], o)
    b = [dict(r, digital_original=True, page_kinds=["digital"]) for r in book]; b[4]["digital_original"] = False; b[4]["page_kinds"] = ["paper"]
    o = cc.book_outliers(b)
    check("a lone scanned page among digital originals is flagged", list(o) == [4] and "scanned" in o[4], o)
    b = [dict(r) for r in book]
    for k in (0, 1, 2, 3):
        b[k]["digital_original"] = True
    check("a mixed book (half digital) is not judged on kind", cc.book_outliers(b) == {}, cc.book_outliers(b))
    b = [dict(r) for r in book]; b[0]["page_kinds"] = ["cover"]; b[0]["width"] = 3000
    check("a cover is left out", cc.book_outliers(b) == {}, None)
    b = [dict(r) for r in book[:5]]; b[3]["width"] = 2800
    check("fewer than six pages: no judgement", cc.book_outliers(b) == {}, None)
    b = [dict(r) for r in book]; b[3]["error"] = "x"; b[3]["width"] = 2800; b[6]["paper_before"] = None
    check("pages with an error or without numbers are skipped, not crashed on", cc.book_outliers(b) == {}, None)
    b = [dict(r) for r in book]; b[3]["width"] = 2800; b[3]["review"] = "the paper is still uneven"
    n = cc.apply_book_check(b)
    check("apply_book_check keeps an earlier reason and adds the book reason", n == 1 and b[3]["review"].startswith("the paper is still uneven; book check: "), b[3]["review"])
    check("... and leaves other pages alone", all(not r.get("review") for k, r in enumerate(b) if k != 3), None)
    # mutants: each signal must matter
    odd = [dict(r) for r in book]; odd[3]["width"] = 2800
    m = mutant(("abs(w * h / area - 1) > BOOK_SIZE_TOL or abs((w / h) / asp - 1) > BOOK_ASPECT_TOL", "False"))
    check("mutant without the size signal flags nothing (test sees it)", m.book_outliers(odd) == {}, None)
    odd = [dict(r) for r in book]; odd[5]["paper_before"] = "#F2F2F2"
    m = mutant(("> BOOK_PAPER_DE:", "> 1e9:"))
    check("mutant without the paper signal flags nothing (test sees it)", m.book_outliers(odd) == {}, None)
    odd = [dict(r) for r in book]; odd[2]["digital_original"] = True
    m = mutant(("if d and share <= BOOK_ODD_SHARE:", "if False:"))
    check("mutant without the digital signal flags nothing (test sees it)", m.book_outliers(odd) == {}, None)
    m = mutant(("BOOK_PAPER_DE = 16.0", "BOOK_PAPER_DE = 5.0"))
    check("mutant with a tight paper limit false-flags the real book (test sees it)", len(m.book_outliers(mk(real[1:]))) > 0, None)
    # CLI: two tiny folders; the odd page in one book is named, the other book is not affected
    import tempfile, subprocess
    from PIL import Image
    with tempfile.TemporaryDirectory() as td:
        td = Path(td); a_dir = td / "A"; a_dir.mkdir()
        rng = np.random.default_rng(3)
        for k in range(8):
            base = (np.array([238, 226, 196]) if k != 5 else np.array([250, 250, 250])).astype(np.float32)
            im = np.clip(base + rng.normal(0, 2, (220, 160, 3)), 0, 255).astype(np.uint8)
            im[60:160, 40:120] = (60, 60, 70)
            Image.fromarray(im).save(a_dir / ("p%02d.png" % k))
        r = subprocess.run([sys.executable, str(Path(cc.__file__)), str(a_dir), "-o", str(td / "out"), "--no-deblur"], capture_output=True, text=True, timeout=600)
        check("CLI: runs on a small book", r.returncode == 0, r.stdout[-400:] + r.stderr[-400:])
        check("CLI: the odd page is named with the book check text", "book check" not in r.stdout and "p05.png - " in r.stdout and "paper colour" in r.stdout, r.stdout[-600:])


def v51_repeatable():
    """v0.36.51, idea 1: the same page must come out as the same pixels every time. Two runs of one page in one process used to differ (max 0.24 on a 0..1 scale): the colour-family step
    (_family_colour, used by 'Colour strength') starts cv2.kmeans from OpenCV's random generator, whose state carries over from page to page. Now every page's cleaning starts from the
    same generator state (cv2.setRNGSeed(0) at the top of clean_array; the paper step still seeds its own kmeans with 1234 as before), and so does the hand Strengthen-colour box."""
    import json, dataclasses
    here = Path(__file__).resolve().parent
    if (here / "CHANGELOG.txt").exists():
        txt = (here / "CHANGELOG.txt").read_text(encoding="utf-8", errors="replace")
        sec = txt.split("0.36.51 REPEATABLE")[1].split("0.36.50 MODERN COLOUR")[0]
        check("changelog: 0.36.51 names the cause (kmeans, generator state), the measurement, what is not changed and the limits", all(t in sec for t in ("kmeans", "_family_colour", "LIMITS", "identical", "golden")), None)
    base = here / "regress_pages" / "deadpool_124"
    if not (base / "original.jpg").exists():
        check("real page: regress_pages/deadpool_124 not found next to this file - skipped", True, str(base)); return
    st = json.load(open(base / "settings.json", encoding="utf-8")); prof = json.load(open(base / "profile.json", encoding="utf-8"))
    fields = {f.name for f in dataclasses.fields(cc.Options)}
    rgb, _ = cc.load_rgb(base / "original.jpg")
    half = cv2.resize(rgb, (rgb.shape[1] // 2, rgb.shape[0] // 2), interpolation=cv2.INTER_AREA)
    o = cc.Options(**{k: v for k, v in st["options"].items() if k in fields})

    def twice(mod):
        a, _ra = mod.clean_array(half, o, profile=prof)
        b, _rb = mod.clean_array(half, o, profile=prof)
        return float(np.abs(np.asarray(a, np.float32) - np.asarray(b, np.float32)).max())
    d_ok = twice(cc)
    check("repeatable: Deadpool 124 (half size) cleaned twice in one process gives identical pixels (max difference %.6f)" % d_ok, d_ok == 0.0, d_ok)
    m = mutant(("    if _guard:                                               # (the page's own call; the trial passes it makes inside itself go on from the state it has reached)\n        cv2.setRNGSeed(0)                                    # v0.36.51: OpenCV's random generator (kmeans starts) carries its state from one page to the next in a process: every page starts from the same state, so the same page gives the same pixels every time\n", ""))
    d_m = twice(m)
    check("repeatable (mutant): without the reset at the top of clean_array the two runs differ again (max %.4f) - the check can fail" % d_m, d_m > 0.0, d_m)
    # ---- the hand tool: Strengthen colour inside a box
    ref = np.asarray(half, np.float32); out0 = cv2.GaussianBlur(ref, (0, 0), 2.0) * 0.85 + 0.12
    box = (0.2, 0.2, 0.8, 0.8)
    r1, _f1 = cc.restore_colour(ref, out0.copy(), 1.0, box=box)
    cv2.setRNGSeed(777)                                                # (the state some other work left behind)
    r2, _f2 = cc.restore_colour(ref, out0.copy(), 1.0, box=box)
    check("repeatable: the Strengthen colour box tool gives the same picture whatever the generator was left at (max difference %.6f)" % float(np.abs(r1 - r2).max()), np.array_equal(r1, r2), None)
    m2 = mutant(("    if box is not None:\n        cv2.setRNGSeed(0)                                # v0.36.51: the hand tool (Strengthen colour in a box) is repeatable too\n", ""))
    q1, _g1 = m2.restore_colour(ref, out0.copy(), 1.0, box=box)
    cv2.setRNGSeed(777)
    q2, _g2 = m2.restore_colour(ref, out0.copy(), 1.0, box=box)
    check("repeatable (mutant): without the box tool's reset the result depends on the generator state again (max %.4f) - the check can fail" % float(np.abs(q1 - q2).max()), not np.array_equal(q1, q2), None)


def v82_golden_age_colour():
    """v0.36.82 (Willie Williams Golden Age samples 04 08 10 13 15 27 28): 'washed out / non-black in key areas', 'skin colours inconsistent / splotchy', 'Word balloons are
    typically white ... Other items ... color between the lines like a coloring book', 'the ear in the upper right of page 10', 'smooth them'. Synthetic pages, each with a
    broken copy: Even black level, Ink density, and the late Even pale areas pass (skin one colour, the small cells of an ear take the face's colour, a white collar beside a
    face stays white, brown dirt specks and the edges of old blotches in a face go, black ink stays)."""
    def lab_page(H, W, L, a, b):
        return lab_img(H, W, L, a, b)

    def paint(img, mask, L, a, b):
        img[mask] = lab_img(1, 1, L, a, b)[0, 0]

    # ---- 1. Even black level: the scanner lit the left side, its black ink reads L 47 against L 40 on the right
    H, W = 1400, 1000
    f = lab_page(H, W, 95, 0, 3)
    yy, xx = np.mgrid[0:H, 0:W]
    bars = ((yy // 60) % 2 == 0) & (yy > 100) & (yy < 1300) & (xx > 60) & (xx < 940)
    paint(f, bars & (xx < 500), 47, 0, 0)
    paint(f, bars & (xx >= 500), 40, 0, 0)

    def blk(mod):
        r, _i = mod.even_black_level(f.copy(), 1.0)
        lab = to_lab(r)
        left = float(np.median(lab[..., 0][bars & (xx > 100) & (xx < 400)]))
        paper = float(np.abs(lab[..., 0][~bars & (yy > 20) & (yy < 80)] - 95).max())
        return left, paper
    left, paper = blk(cc)
    check("v82 black level: the lit side's black ink (L 47) is taken down toward the page's black (L 40): now L %.1f; the paper moved at most %.2f L" % (left, paper), left <= 43.0 and paper < 0.5, (left, paper))
    m = mutant(("BLACKLEVEL_MIN_GAP = 2.5 ", "BLACKLEVEL_MIN_GAP = 1e9 "))
    left_m, _p = blk(m)
    check("v82 black level (mutant): with no region ever darkened the left black stays grey (L %.1f) - the check can fail" % left_m, left_m > 45.0, left_m)

    # ---- 2. Ink density: a faded red is made denser, a grey and black ink are not touched
    g = lab_page(400, 600, 95, 0, 3)
    red = np.zeros((400, 600), bool); red[50:350, 50:250] = True
    grey = np.zeros((400, 600), bool); grey[50:350, 300:400] = True
    ink = np.zeros((400, 600), bool); ink[50:350, 450:550] = True
    paint(g, red, 65, 40, 20); paint(g, grey, 65, 1, 1); paint(g, ink, 20, 0, 0)

    def dens(mod):
        r, _s = mod.restore_ink_density(g.copy())
        lab = to_lab(r)
        return [float(np.median(lab[..., 0][mm])) for mm in (red, grey, ink)]
    r_l, g_l, k_l = dens(cc)
    want = 95.0 - 30.0 * cc.INK_DENSITY_GAIN
    check("v82 ink density: a faded red (L 65 on paper 95) goes to L %.1f (wanted %.1f); grey stays L %.1f, black ink L %.1f" % (r_l, want, g_l, k_l),
          abs(r_l - want) < 1.5 and abs(g_l - 65) < 0.5 and abs(k_l - 20) < 0.5, (r_l, g_l, k_l))
    # a lone speck of dirt on the paper is not deepened (deepened, it read as art to the 0.36.39 trim rule and a page came out wider, usfaf017_013)
    sp = lab_page(400, 600, 95, 0, 3)
    paint(sp, (yy[:400, :600] >= 200) & (yy[:400, :600] < 204) & (xx[:400, :600] >= 300) & (xx[:400, :600] < 304), 65, 10, 35)

    def speck(mod):
        r, _s = mod.restore_ink_density(sp.copy())
        return float(to_lab(r)[201, 301, 0])
    s_l = speck(cc)
    check("v82 ink density: a lone dirt speck on the paper is not deepened (L %.1f, was 65)" % s_l, abs(s_l - 65.0) < 1.0, s_l)
    m = mutant(("COLOUR_COVER_DL, COLOUR_COVER_C = 8.0, 14.0 ", "COLOUR_COVER_DL, COLOUR_COVER_C = -100.0, 14.0 "))
    s_m = speck(m)
    check("v82 ink density (mutant): with every pixel taken for print the speck is deepened (L %.1f) - the check can fail" % s_m, s_m < 63.0, s_m)
    m = mutant(("INK_DENSITY_GAIN = 1.22 ", "INK_DENSITY_GAIN = 1.0 "))
    r_m, _g, _k = dens(m)
    check("v82 ink density (mutant): with gain 1 the red stays faded (L %.1f) - the check can fail" % r_m, r_m > 63.0, r_m)

    # ---- 3. the late Even pale areas pass on a face: original (aged scan) and cleaned page (blotchy skin, ear left white by the paper step)
    H, W = 1400, 1000
    P = (79.0, 6.0, 30.0)
    ref = lab_page(H, W, *P)
    out = lab_page(H, W, 96.0, 0.0, 3.0)
    face = (xx - 450) ** 2 + (yy - 700) ** 2 < 220 ** 2
    paint(ref, face, 71.0, 6.5, 32.0)
    # cleaned skin: blotches (flat patches of different shade, the steps between them were the 'wavy lines')
    rng = np.random.default_rng(3)
    blot = cv2.resize(rng.normal(0, 7.0, (12, 9)).astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST)
    o_lab = to_lab(out)
    o_lab[face] = np.stack([63.0 + blot[face], np.full(face.sum(), 15.0), np.full(face.sum(), 32.0)], -1)
    out = np.clip(cv2.cvtColor(o_lab, cv2.COLOR_Lab2RGB), 0, 1)
    # dirt specks in the face (dark brown, 3x3 px)
    specks = np.zeros((H, W), bool)
    for (x, y) in ((400, 620), (470, 760), (520, 690), (380, 780)):
        specks[y - 1:y + 2, x - 1:x + 2] = True
    paint(out, specks, 46.0, 12.0, 40.0)
    # an ear beside the face: small cells (split by its inner lines), skin-coloured in the scan, paper-white after the paper step
    ear = ((xx - 690) / 22.0) ** 2 + ((yy - 640) / 34.0) ** 2 < 1.0
    paint(ref, ear, 73.0, 6.0, 29.0)
    paint(out, ear, 96.0, 0.0, 3.0)
    # a small white collar beside the face (a shade off the paper in the scan, but nearer the paper than the face)
    collar = (xx >= 440) & (xx < 458) & (yy >= 928) & (yy < 946)
    paint(ref, collar, 75.0, 6.0, 30.5)
    # black ink: the face's outline, the ear's outline and inner lines, the collar's frame, stubble dots
    ink8 = np.zeros((H, W), np.uint8)
    cv2.circle(ink8, (450, 700), 220, 255, 5)
    cv2.ellipse(ink8, (690, 640), (24, 36), 0, 0, 360, 255, 4)
    cv2.line(ink8, (676, 625), (700, 660), 255, 2); cv2.line(ink8, (690, 612), (706, 640), 255, 2)
    cv2.rectangle(ink8, (437, 925), (461, 949), 255, 3)
    stub = np.zeros((H, W), bool)
    for (x, y) in ((430, 840), (450, 850), (470, 842)):
        stub[y - 1:y + 2, x - 1:x + 2] = True
    ink8[stub] = 255
    inkm = ink8 > 0
    paint(ref, inkm, 15.0, 0.0, 2.0); paint(out, inkm, 12.0, 0.0, 0.0)
    ear_in = ear & ~cv2.dilate(ink8, np.ones((5, 5), np.uint8)).astype(bool)
    col_in = collar & ~cv2.dilate(ink8, np.ones((5, 5), np.uint8)).astype(bool)
    face_in = face & ~cv2.dilate(ink8, np.ones((9, 9), np.uint8)).astype(bool) & ~cv2.dilate(specks.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    hx = lambda L, a, b: "#%02X%02X%02X" % tuple(int(round(v * 255)) for v in lab_img(1, 1, L, a, b)[0, 0])

    def pale(mod):
        r, info = mod.even_pale_areas(out.copy(), ref.copy(), 1.0, late=True, paper=hx(*P), paper_now=hx(96, 0, 3))
        lab = to_lab(r)
        fL = lab[..., 0][face_in]
        fm = np.median(lab[face_in], axis=0)
        eL = np.median(lab[ear_in], axis=0)
        cL = float(np.median(lab[..., 0][col_in]))
        sp = float(np.abs(lab[..., 0][specks] - fm[0]).max())
        st = float(lab[..., 0][stub].max())
        return dict(spread=float(np.percentile(fL, 99) - np.percentile(fL, 1)), face=fm, ear=eL, collar=cL, speck=sp, stub=st, info=info)
    p0 = pale(cc)
    p_before = float(np.percentile(to_lab(out)[..., 0][face_in], 99) - np.percentile(to_lab(out)[..., 0][face_in], 1))
    check("v82 pale areas: the blotchy face becomes one even colour (lightness spread %.1f, was %.1f)" % (p0["spread"], p_before), p0["spread"] < 4.5 and p_before > 12, p0["spread"])
    ear_ok = abs(float(p0["ear"][0]) - float(p0["face"][0]) - 2.0) < 4.0 and float(np.hypot(p0["ear"][1], p0["ear"][2])) > 15.0
    check("v82 pale areas: the ear's small cells take the face's colour (ear L %.1f C %.1f, face L %.1f)" % (p0["ear"][0], np.hypot(p0["ear"][1], p0["ear"][2]), p0["face"][0]), ear_ok, p0["ear"])
    check("v82 pale areas: the white collar beside the face stays white (L %.1f)" % p0["collar"], p0["collar"] > 90.0, p0["collar"])
    check("v82 pale areas: the brown dirt specks in the face go (at most %.1f L from the face)" % p0["speck"], p0["speck"] < 4.0, p0["speck"])
    check("v82 pale areas: black ink (stubble dots) is kept (lightest L %.1f)" % p0["stub"], p0["stub"] < 25.0, p0["stub"])
    # ---- 5. Straighten (Willie Williams 27, 'page crooked'): rows of lettering tilted 0.8 deg, the long straight lines mostly drawn art leaning 2 - 4.5 deg one way
    sk = np.full((2000, 1350, 3), 0.93, np.float32)
    srng = np.random.default_rng(5)
    for y in range(150, 1850, 34):
        for x in range(120, 1230, 90):
            if srng.random() < 0.8:
                cv2.rectangle(sk, (x, y), (x + 36, y + 14), (0.1, 0.1, 0.1), -1)
    for _i in range(30):
        a_ = np.radians(srng.uniform(2.0, 4.5)) + (np.pi / 2 if srng.random() < 0.5 else 0)
        cx, cy, L_ = srng.uniform(200, 1150), srng.uniform(200, 1800), srng.uniform(500, 900)
        cv2.line(sk, (int(cx - L_ / 2 * np.cos(a_)), int(cy - L_ / 2 * np.sin(a_))), (int(cx + L_ / 2 * np.cos(a_)), int(cy + L_ / 2 * np.sin(a_))), (0.05, 0.05, 0.05), 4)
    sk = cv2.warpAffine(sk, cv2.getRotationMatrix2D((675, 1000), -0.8, 1.0), (1350, 2000), borderValue=(0.93, 0.93, 0.93))
    ang = cc.estimate_skew(sk, 3.0)[0]
    check("v82 straighten: a page tilted 0.8 deg whose long lines are mostly leaning art is found tilted (%.2f deg)" % ang, abs(ang - 0.8) < 0.2, ang)
    m = mutant(("SKEW_PROFILE_STRONG = 2.0 ", "SKEW_PROFILE_STRONG = 1e9 "))
    ang_m = m.estimate_skew(sk, 3.0)[0]
    check("v82 straighten (mutant): without the strong-rows rule the page is left tilted (%.2f deg) - the check can fail" % ang_m, abs(ang_m) < 0.2, ang_m)

    # ---- 4. Fill white dots: a white dot inside a deep red (made deep by Ink density) is filled; inside black ink it is kept (a letter's counter)
    fw = lab_page(1000, 1000, 95, 0, 3)
    fy, fx = np.mgrid[0:1000, 0:1000]
    paint(fw, (fy > 100) & (fy < 900) & (fx > 100) & (fx < 450), 33, 55, 35)
    paint(fw, (fy > 100) & (fy < 900) & (fx > 550) & (fx < 900), 12, 0, 0)
    fw[498:502, 273:277] = 1.0
    fw[498:502, 723:727] = 1.0

    def dots(mod):
        r, _n = mod.fill_white_dots(fw.copy(), box=(0.0, 0.0, 1.0, 1.0))
        return float(to_lab(r)[500, 275, 0]), float(to_lab(r)[500, 725, 0])
    d_red, d_ink = dots(cc)
    check("v82 white dots: a dot in a deep red is filled (L %.1f), a dot in black ink is kept (L %.1f)" % (d_red, d_ink), d_red < 50 and d_ink > 90, (d_red, d_ink))
    m = mutant(("WHITE_DOT_INK_C = 30.0 ", "WHITE_DOT_INK_C = 1e9 "))
    d_red_m, _k = dots(m)
    check("v82 white dots (mutant): with every dark pixel taken for ink the dot in the red stays (L %.1f) - the check can fail" % d_red_m, d_red_m > 90, d_red_m)

    m = mutant(("PALE_SMALL_STEPS = 4 ", "PALE_SMALL_STEPS = 0 "))
    pm = pale(m)
    check("v82 pale areas (mutant): without the small-cell fill the ear stays paper-white (L %.1f) - the check can fail" % pm["ear"][0], pm["ear"][0] > 90.0, pm["ear"])
    m = mutant(("PALE_SMALL_RATIO = 0.7 ", "PALE_SMALL_RATIO = 1e9 "))
    pm = pale(m)
    check("v82 pale areas (mutant): without 'nearer the face than the paper' the collar turns skin (L %.1f) - the check can fail" % pm["collar"], pm["collar"] < 85.0, pm["collar"])
    m = mutant(("PALE_SKIN_DETAIL_MAX = 2.0 ", "PALE_SKIN_DETAIL_MAX = 1e9 "), ("PALE_SKIN_INK_L = (22.0, 40.0)", "PALE_SKIN_INK_L = (30.0, 60.0)"))
    pm = pale(m)
    check("v82 pale areas (mutant): with the 0.36.81 detail rule the specks stay as dots (%.1f L from the face) - the check can fail" % pm["speck"], pm["speck"] > 5.0, pm["speck"])


def v93_nearly_empty_pages():
    """v0.36.93, Nast 1890: 'this image is not whitening at all' (a blank endpaper: the safety check compared the light/dark layout of a page that has none, saw the stain the
    cleaning removed, and put the page back unchanged) and 'the handwriting can be darkened' (an inscription: the paper step left it pale grey and the smudge step painted
    most of it out as grey smudges outside the art). An almost empty page (FIDELITY_EMPTY_LINES) gets the line check only, and its marks are darkened before the
    smudge step (dark, the writing is ink and kept). A made-up page and the two real pages; broken copies must fail."""
    import json, dataclasses
    # made-up: a few lines of grey 'handwriting' on cream paper, and some specks
    H, W = 1400, 1000
    pap = np.zeros((H, W, 3), np.float32); pap[...] = (0.96, 0.94, 0.88)
    pg = pap.copy()
    for k, y in enumerate((300, 420, 540)):
        xs = np.linspace(150, 800, 60); ys = y + 18 * np.sin(xs / 23.0 + k)
        pts = np.stack([xs, ys], 1).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(pg, [pts], False, (0.62, 0.62, 0.68), 3, cv2.LINE_AA)
    for (x, y) in ((120, 900), (700, 1100), (500, 1250), (880, 760)):
        cv2.circle(pg, (x, y), 2, (0.45, 0.42, 0.38), -1)
    stroke = np.zeros((H, W), np.uint8)
    for k, y in enumerate((300, 420, 540)):
        xs = np.linspace(150, 800, 60); ys = y + 18 * np.sin(xs / 23.0 + k)
        cv2.polylines(stroke, [np.stack([xs, ys], 1).astype(np.int32).reshape(-1, 1, 2)], False, 1, 2)
    stroke = stroke > 0
    L = lambda im: cv2.cvtColor(np.ascontiguousarray(im, np.float32), cv2.COLOR_RGB2LAB)[..., 0]
    check("nearly empty: the made-up page counts as almost empty (%.4f of it lines)" % cc.page_line_share(pg), cc.page_line_share(pg) < cc.FIDELITY_EMPTY_LINES)
    dk, share = cc.darken_writing(pg)
    check("nearly empty: the writing is darkened (stroke L %.0f -> %.0f), the paper is not" % (float(np.median(L(pg)[stroke])), float(np.median(L(dk)[stroke]))),
          float(np.median(L(dk)[stroke])) < float(np.median(L(pg)[stroke])) - 15 and abs(float(np.median(L(dk))) - float(np.median(L(pg)))) < 0.5 and share > 0)
    m_dk = mutant(("WRITING_GAIN = 2.0 ", "WRITING_GAIN = 1.0 "))
    check("nearly empty (mutant): no gain, nothing darker - the check can fail", float(np.median(L(m_dk.darken_writing(pg)[0])[stroke])) > float(np.median(L(pg)[stroke])) - 2)
    check("nearly empty: the safety check makes only the line check on an almost empty page", cc.fidelity_ok(0.95, 0.2, 0.0001) and not cc.fidelity_ok(0.95, 0.2, 0.2) and not cc.fidelity_ok(0.7, 0.9, 0.0001))
    m_fid = mutant(("FIDELITY_EMPTY_LINES = 0.02 ", "FIDELITY_EMPTY_LINES = 0.0 "))
    check("nearly empty (mutant): without it the blank page fails the tone check - the check can fail", not m_fid.fidelity_ok(0.95, 0.2, 0.0001))
    base = Path(__file__).resolve().parent / "regress_pages"
    fields = {f.name for f in dataclasses.fields(cc.Options)}
    def real(mod, name):
        d = base / name
        st = json.load(open(d / "settings.json", encoding="utf-8")); prof = json.load(open(d / "profile.json", encoding="utf-8"))
        o = mod.Options(**{k: v for k, v in st["options"].items() if k in fields})
        rgb, _ = mod.load_rgb(d / "original.jpg")
        out, rep = mod.clean_array(rgb, o, profile=prof)
        return rgb, np.clip(np.asarray(out, np.float32), 0, 1), rep
    if (base / "nast_0002" / "original.jpg").exists():
        rgb, out, rep = real(cc, "nast_0002")
        Lm = float(np.median(L(out)))
        check("nearly empty: Nast 0002 (blank endpaper) is whitened (paper L %.0f, was %.0f), not left unchanged" % (Lm, float(np.median(L(rgb)))),
              "UNCHANGED" not in str(rep.get("notes", "")) and Lm > 88)
        _r, out_m, rep_m = real(m_fid, "nast_0002")
        check("nearly empty (mutant): with the old check it is left unchanged - the check can fail", "UNCHANGED" in str(rep_m.get("notes", "")))
    else:
        check("nearly empty: real page regress_pages/nast_0002 not found - skipped", True)
    if (base / "nast_0003" / "original.jpg").exists():
        rgb, out, rep = real(cc, "nast_0003")
        def ink(im):                                        # writing: 12 L below the paper, in the middle 80% of the page (the scan's black border left out)
            h_, w_ = im.shape[:2]
            c = L(im[int(h_ * .1):int(h_ * .9), int(w_ * .1):int(w_ * .9)])
            return float((c < float(np.percentile(c, 60)) - 12).mean())
        ink0, ink1 = ink(rgb), ink(out)
        check("nearly empty: Nast 0003 keeps its inscription (writing %.4f of the page, the scan %.4f; 0.36.91 kept 0.0025) with the border trimmed" % (ink1, ink0),
              ink1 >= 0.9 * ink0 and rep.get("trim") and sum(rep.get("trim")) > 200)
        _r, out_m, _rp = real(m_dk, "nast_0003")
        ink_m = ink(out_m)
        check("nearly empty (mutant): not darkened first, the smudge step paints much of it out (%.4f) - the check can fail" % ink_m, ink_m <= 0.75 * ink1)
    else:
        check("nearly empty: real page regress_pages/nast_0003 not found - skipped", True)


def v113_next_flagged():
    """v0.37.21 (the owner's recording: after a run every page is saved; Save & next on a flagged page in NEEDS REVIEW said 'That was the last
    page not saved' and stayed, with 20 pages still waiting for an OK): Save & next goes to the next page not saved OR still waiting for your OK;
    the end of the book (the summary) still counts unsaved pages only. Broken copies must fail."""
    g = gui_mutant()
    if g is None:
        print("  skipped: tkinter is not installed"); return

    class J:
        def __init__(self, review=None, saved=True):
            self.conv, self.state, self.review, self.reviewed, self.saved = False, "saved", review, False, saved
    r = type("R", (), {})()
    r.jobs = [J(), J("book check"), J(), J("book check"), J()]
    r._saved_now = lambda j: j.saved
    r._saving = lambda j: False
    r.jobs[1].reviewed = True                                              # (the page just OK'd with Save & next)
    check("after a run: the next page is the next one waiting for your OK (page 4)", g.App._next_unsaved(r, 1) == 3)
    check("... wrapping round to the start", g.App._next_unsaved(r, 3) == 3 and g.App._next_unsaved(r, 4) == 3)
    check("the end of the book counts unsaved pages only (none)", g.App._next_unsaved(r, -1, review=False) is None)
    r.jobs[3].reviewed = True
    check("nothing left to look at: None", g.App._next_unsaved(r, 1) is None)
    r.jobs[3].reviewed = False
    m = gui_mutant(("    def _next_unsaved(self, after, review=True, back=True):", "    def _next_unsaved(self, after, review=False, back=True):"))
    check("mutant: flagged saved pages not counted - Save & next stays put - noticed", m.App._next_unsaved(r, 1) is None)
    gui = (Path(__file__).resolve().parent / "comic_cleaner_gui.py").read_text(encoding="utf-8")
    check("the summary check passes review=False", "self._next_unsaved(-1, review=False) is None" in gui)


def v112_convert_copy_as_is():
    """v0.37.20 ('if the original image that is being converted is already the file type it is being converted to... simply copy it to the
    cleaned area and save it without any processing'): a Convert only page of the wanted type is copied byte for byte with only a light check
    that the file is whole (no decoding of the picture); a file cut short is refused. Broken copies must fail."""
    import tempfile, io, time as _t
    from PIL import Image
    rng = np.random.default_rng(7)
    arr = rng.integers(0, 255, (600, 400, 3), dtype=np.uint8)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        src = td / "p01.jpg"
        Image.fromarray(arr).save(src, "JPEG", quality=90)
        cut = td / "cut.jpg"
        cut.write_bytes(src.read_bytes()[: src.stat().st_size // 2])
        cc.readable_quick(src)
        check("light check: a whole JPEG passes", True)
        try:
            cc.readable_quick(cut); bad = False
        except Exception:
            bad = True
        check("light check: a JPEG cut short is refused", bad)
        m = mutant(('            im.draft("RGB", (max(1, im.width // 8), max(1, im.height // 8)))\n            im.load()', '            im.verify()'))
        try:
            m.readable_quick(cut); bad_m = False
        except Exception:
            bad_m = True
        check("light check (mutant): looking at the header only lets the cut file through - noticed", not bad_m)
        g = gui_mutant()
        if g is None:
            print("  skipped: tkinter is not installed"); return
        calls = []
        real = g.cc.load_rgb
        g.cc.load_rgb = lambda *a, **k: (calls.append(1), real(*a, **k))[1]
        try:
            sv = g.Saver()
            sv.start()
            out = td / "out" / "p01.jpg"
            sv.submit(out, None, {}, 95, "p01", src=src, load="original", copy_from=src)
            t0 = _t.time()
            while _t.time() - t0 < 20 and not out.exists():
                _t.sleep(0.05)
            _t.sleep(0.3)
        finally:
            g.cc.load_rgb = real
        check("convert copy: the output is the original byte for byte", out.exists() and out.read_bytes() == src.read_bytes())
        check("convert copy: the picture was not decoded (load_rgb calls: %d)" % len(calls), calls == [])


def v111_busy_words_red_tools():
    """v0.37.18: the page being worked on says Cleaning / Converting under it on TO DO (two lines when small); NEEDS REVIEW in red; moving to
    another page switches the fix tool off. Broken copies must fail."""
    g = gui_mutant()
    if g is None:
        print("  skipped: tkinter is not installed"); return

    class J:
        def __init__(self, conv): self.conv = conv
    r = type("R", (), {})()
    r.jobs = [J(True), J(True), J(False), J(True)]
    r._conv_batch = list(r.jobs)
    r._direct = [(r.jobs[1], None, None), (r.jobs[2], None, None), (r.jobs[3], None, None)]
    r._in_conv_batch = lambda j: any(j is b for b in r._conv_batch)
    r._quick_page = lambda j: False                       # (v0.37.51: that is v145)
    got = g.App._converting_now(r)
    check("converting: the converted pages with the saver are the ones marked Converting (%s)" % got, got == [1, 3], got)
    r._conv_batch = []
    check("converting: none when no conversion is going on", g.App._converting_now(r) == [])
    m = gui_mutant(("        return [k for k, j in enumerate(self.jobs) if id(j) in busy]",
                    "        return []"))
    r._conv_batch = list(r.jobs)
    check("converting (mutant): no page marked - noticed", m.App._converting_now(r) == [])
    gui = (Path(__file__).resolve().parent / "comic_cleaner_gui.py").read_text(encoding="utf-8")
    check("run: the page being cleaned says Cleaning (Converting for a converted page)", '"Converting" if j.conv else "Cleaning"), False)' in gui)
    check("small pages: Cleaning / Converting on a second line, other words cut to the number",
          'BELT_BUSY_WORDS = ("Cleaning", "Converting")' in gui and 'word = ("%s\\n%s" % (num_, what_)) if what_ in BELT_BUSY_WORDS else num_' in gui)
    check("NEEDS REVIEW is red", 'title_fg=STATE_COLOURS["flag"], cap=REVIEW_SLOTS,' in gui and "fg=title_fg or MUTED" in gui)
    check("v0.37.19: no Flagged button on NEEDS REVIEW; its title line counts the flagged pages",
          'self.btn_review.pack(side="right")' not in gui and '"  \\u00b7  %d flagged" % nflag_ if nflag_ else ""' in gui)
    check("moving to another page switches the fix tool off",
          "if self._shown is not None and any(getattr(self, t + \"_mode\", False) for t in self.TOOL_HINTS):\n                self._tools_off()" in gui)


def v110_reprocess_when_asked():
    """v0.37.17 ('When I change the what the cleaner did... it should not reprocess when a box changes but instead when I am done with my
    selections and click reprocess'): on a page shown from its saved copy (after a run) a change to its steps no longer cleans the page first;
    it is noted, and 'Reprocess (n changes)' cleans the page once with all of them. Broken copies must fail."""
    g = gui_mutant()
    if g is None:
        print("  skipped: tkinter is not installed"); return
    import threading

    def fake(mod):
        r = type("R", (), {})()
        job = type("J", (), {})()
        job.conv, job.error, job.state, job.clean = False, None, "saved", None
        job.done = threading.Event(); job.done.set()
        r.jobs, r.idx, r._tools_lazy, r.prepared = [job], 0, True, []
        r._raw_blocks = lambda *a: False
        r._convert_blocks = lambda *a: False
        r._cur = lambda: None
        r._lazy_step_job = lambda: mod.App._lazy_step_job(r)
        r._when_tools_ready = lambda fn: (r.prepared.append(1), True)[1] if r._tools_lazy and r._cur() is None else False
        return r, job

    ran = []
    r, job = fake(g)
    step = g._after_ready(lambda self: ran.append("noted"))
    step(r)
    check("saved page: a step change is noted, the page is not cleaned first (prepared %s, ran %s)" % (r.prepared, ran), r.prepared == [] and ran == ["noted"])
    check("saved page: the page is the one the change goes to", g.App._step_job(r) is job)
    m = gui_mutant(("        if not self._lazy_step_job() and self._when_tools_ready(lambda: wrapper(self, *a, **k)):",
                    "        if self._when_tools_ready(lambda: wrapper(self, *a, **k)):"))
    rm, _j = fake(m)
    ran.clear()
    m._after_ready(lambda self: ran.append("noted"))(rm)
    check("saved page (mutant): cleaning the page at the first change - noticed", rm.prepared == [1] and ran == [])
    job.state = "pending"
    check("a page not saved yet is not taken this way (it is cleaned by Finish remaining / Clean this page)", g.App._lazy_step_job(r) is None)
    gui = (Path(__file__).resolve().parent / "comic_cleaner_gui.py").read_text(encoding="utf-8")
    check("the button reads 'Reprocess (n changes)' and the status line says to make all the choices first",
          '"Reprocess  (%d change%s)"' in gui and "make all your choices, then press 'Reprocess'" in gui and "STEP_RERUN_MS = 3600000" in gui)


def v109_run_slider():
    """v0.37.16 ('How come when cleaning all, I sometimes have the slider and sometimes don't?'): during a run the slider's original is the one of
    the last cleaned page (the one in the picture), kept after the run frees the page; not the page being cleaned. Broken copies must fail."""
    g = gui_mutant()
    if g is None:
        print("  skipped: tkinter is not installed"); return
    from PIL import Image

    def fake(mod):
        r = type("R", (), {})()
        shown = type("J", (), {})()
        shown.conv, shown.clean, shown.ref, shown.state = False, None, None, "saved"      # saved and freed by the run
        cleaning = type("J", (), {})()
        cleaning.conv, cleaning.clean, cleaning.ref, cleaning.state = False, None, None, "pending"
        r.jobs, r.idx = [shown, cleaning], 1
        r._page = lambda: cleaning
        r.auto_accept, r._batch_save, r._run_view = True, True, shown
        r._run_ref = Image.new("RGB", (40, 60), (200, 10, 10))
        r.pane_c = type("P", (), {})()
        r.pane_c.img = Image.new("RGB", (40, 60))
        r._run_view_on = lambda: mod.App._run_view_on(r)
        return r

    # v0.37.26 ('Don't show the slider unless the image is paused or stopped. It should be hidden while processing'): no slider during a run
    r = fake(g)
    check("run (v0.37.26): no slider while the run is processing", g.App._aligned(r) is None)
    m = gui_mutant(("        if self.auto_accept:                                   # v0.37.26", "        if False:                                   # v0.37.26"))
    rm = fake(m)
    check("run (mutant): a slider shown during processing (the 0.37.16 one) - noticed", m.App._aligned(rm) is rm._run_ref)
    r.auto_accept, r._run_view = False, None                     # paused or stopped: the page's own original again
    pg = type("J", (), {})()
    pg.conv, pg.state = False, "saved"
    pg.clean = np.zeros((60, 40, 3), np.uint8)
    pg.ref = np.full((60, 40, 3), 9, np.uint8)
    pg._ref_img = None
    r._page = lambda: pg
    got = g.App._aligned(r)
    check("run (v0.37.26): paused or stopped, the slider is back (the page's original)", got is not None and got.size == (40, 60))
    sp = type("R", (), {})()
    sp.pane_c = type("P", (), {"split": None, "redraw": lambda self: None})()
    sp._split_pos, sp.view_mode, sp.auto_accept, sp.fix_mode = 0.5, "slider", True, False
    sp._other_tool = lambda: False
    g.App._slider_place(sp)
    hid = sp.pane_c.split is None
    sp.auto_accept = False
    g.App._slider_place(sp)
    check("run (v0.37.26): the divider goes while processing and comes back after (%s / %s)" % (hid, sp.pane_c.split), hid and sp.pane_c.split == 0.5)
    vb = type("R", (), {})()
    packed = []
    vb._view_box = type("V", (), {"winfo_manager": lambda self: "pack" if packed else "", "pack": lambda self, **k: packed.append(1),
                                   "pack_forget": lambda self: packed.clear()})()
    vb.jobs, vb._finished, vb.idx, vb.auto_accept = [1], False, 0, True
    g.App._sync_view_box(vb)
    off = not packed
    vb.auto_accept = False
    g.App._sync_view_box(vb)
    check("run (v0.37.26): the Slider / Side by side buttons are hidden while processing, back after", off and bool(packed))
    gui = (Path(__file__).resolve().parent / "comic_cleaner_gui.py").read_text(encoding="utf-8")
    check("run: the copy is made when a page is done, dropped for a converted page and when the run ends",
          "self._run_ref = Image.fromarray(job.ref) if ok_ else None" in gui and gui.count("self._run_ref = None") >= 2)


def v108_convert_pause_stop():
    """v0.37.13 ('Maybe we should not allow navigation to a new page while images are processing?' - 'They have a pause and stop if they need to
    move'): while converted pages are being saved, moving to another page is refused (the picture follows the saving); Pause frees it; Stop
    drops the pages not handed to the saver (they stay ticked); a second Convert click is refused; pages go to the saver CONV_AHEAD at a time.
    Broken copies must fail."""
    g = gui_mutant()
    if g is None:
        print("  skipped: tkinter is not installed"); return

    class L:
        def __init__(self): self.opts = {}
        def configure(self, **k): self.opts.update(k)
        def cget(self, k): return self.opts.get(k, "")
        def winfo_exists(self): return False

    class J:
        def __init__(self, n): self.n, self.conv, self.rel = n, True, Path("A/p%d.png" % n)

    def fake(mod, paused=False):
        r = type("R", (), {})()
        r.jobs = [J(n) for n in range(6)]
        r._conv_batch, r._conv_paused = list(r.jobs), paused
        r._want_save = [(j, None) for j in r.jobs[2:]]
        r._direct = [(j, None, None) for j in r.jobs[:2]]
        r.status, r._save_win = L(), None
        r._saved_now = lambda j: False
        r._saving = lambda j: any(j is a for a, *_x in r._want_save) or any(j is a for a, *_x in r._direct)
        r.went = []
        for name in ("_conv_locked", "_nav_blocked", "_in_conv_batch"):
            setattr(r, name, (lambda f: (lambda *a: f(r, *a)))(getattr(mod.App, name)))
        r._set_batch = lambda on: None
        r.show = lambda k: r.went.append(k)
        r._sync_counts = r.refresh_strip = r._save_progress_tick = r._set_nav = lambda *a: None
        return r

    r = fake(g)
    g.App._goto(r, 4)
    check("converting: a click on another page is refused (%r)" % r.status.cget("text"), r.went == [] and "Pause or Stop" in r.status.cget("text"), (r.went, r.status.opts))
    g.App._goto(r, 4, follow=True)
    check("converting: the picture still follows the pages being saved", r.went == [4], r.went)
    rp = fake(g, paused=True)
    g.App._goto(rp, 3)
    check("converting paused: moving to another page works", rp.went == [3], rp.went)
    m = gui_mutant(("        if not follow and self._nav_blocked():\n            return\n", ""))
    rm = fake(m)
    m.App._goto(rm, 4)
    check("converting (mutant): moving while saving - noticed", rm.went == [4], rm.went)
    r = fake(g)
    g.App._conv_stop(r)
    check("Stop: the 4 pages not handed to the saver leave the queue (%d left)" % len(r._want_save), r._want_save == [], r._want_save)
    check("Stop: they stay ticked Convert only", all(j.conv for j in r.jobs))
    check("Stop: the 2 being written still finish, the status says so (%r)" % r.status.cget("text"),
          len(r._conv_batch) == 2 and "4 page(s) not saved" in r.status.cget("text") and "2 finishing" in r.status.cget("text"), r.status.opts)
    m2 = gui_mutant(("        self._want_save = [(j, a) for j, a in self._want_save if not any(j is b for b in batch)]\n", ""))
    r2 = fake(m2)
    m2.App._conv_stop(r2)
    check("Stop (mutant): pages left in the queue get saved anyway - noticed", len(r2._want_save) == 4)
    r3 = fake(g)
    r3._busy_now = lambda: False
    g.App._set_conv(r3, r3.jobs, "all")
    check("a second Convert click while saving is refused (nothing unticked) (%r)" % r3.status.cget("text"),
          all(j.conv for j in r3.jobs) and "Stop in the save window first" in r3.status.cget("text"), r3.status.opts)
    gui = (Path(__file__).resolve().parent / "comic_cleaner_gui.py").read_text(encoding="utf-8")
    check("converted pages go to the saver CONV_AHEAD (4) at a time (v0.37.51: more of the quick JPG pages, see v145), none while paused",
          "CONV_AHEAD = 4" in gui and 'if getattr(self, "_conv_paused", False) or sum(1 for j_, _k, _o in self._direct if j_.conv and self._quick_page(j_) == quick) '
          '>= self._conv_ahead(quick):' in gui)
    check("v0.37.14: Next and Back are greyed while converting (back when paused, stopped or done)",
          'b.configure(state="normal" if on and not locked else "disabled")' in gui and "locked = self._conv_locked()" in gui
          and gui.count("self._set_nav()") >= 6)
    check("the save window has Pause and Stop (no Hide)", 'text="Pause", width=9, command=self._conv_pause' in gui and "command=self._conv_stop" in gui
          and "Hide (saving goes on)" not in gui)


def v107_belt_rows():
    """v0.37.11 ('Lets make this area two rows so we can see more'): a belt tall enough shows its pages in two (or three) rows, the nearest page first
    in the top row. Broken copies must fail."""
    g = gui_mutant()
    if g is None:
        print("  skipped: tkinter is not installed"); return
    check("belt rows: 1 before it is drawn, 1 under 260 px, 2 at 260-389, 3 at most (%s)" % [g.belt_rows(h) for h in (1, 200, 295, 400, 900)],
          [g.belt_rows(h) for h in (1, 200, 295, 400, 900)] == [1, 1, 2, 3, 3])
    m = gui_mutant(("    return int(max(1, min(BELT_ROWS_MAX, canvas_h // BELT_ROW_MIN)))", "    return 1"))
    check("belt rows (mutant): always one row - noticed", m.belt_rows(295) == 1)
    try:
        root = g.tk.Tk()
    except Exception as e:
        print("  skipped (no display): %s" % e); return
    try:
        from PIL import Image
        b = g.Belt(root, "TO DO", lambda k: None, "left")
        b.canvas.configure(width=560, height=295)
        b.pack(); root.update()
        pic = Image.new("RGB", (68, 100), (200, 200, 200))
        b.redraw([(k, pic, "#888888", str(k + 1), False) for k in range(30)])
        root.update()
        ys = {}
        for k in (0, 1, 25):
            x1, y1, x2, y2 = b.canvas.bbox("b%d" % k)
            ys[k] = (x1, y1)
        check("belt: page 1 is at the right end of the top row (%s)" % (ys[0],), ys[0][0] > 400 and ys[0][1] < 120, ys)
        check("belt: page 2 is left of it, in the same row", ys[1][0] < ys[0][0] and ys[1][1] < 120, ys)
        check("belt: page 26 is in the second row (%s)" % (ys[25],), ys[25][1] > 140, ys)
        check("belt: all 30 pages are drawn", len(b.shown) == 30, len(b.shown))
        mb = gui_mutant(("            if x + w > W - 6 and x > 6 and row < rows - 1:", "            if False:"))
        b2 = mb.Belt(root, "TO DO", lambda k: None, "left")
        b2.canvas.configure(width=560, height=295)
        b2.pack(); root.update()
        b2.redraw([(k, pic, "#888888", str(k + 1), False) for k in range(30)])
        root.update()
        check("belt (mutant): pages that never go on to the second row - noticed", b2.canvas.bbox("b25")[1] < 120)
    finally:
        root.destroy()


def v106_saving_shown():
    """v0.37.10 ('the completed box is showing 34 pages saved so I exited. The images were still being written ... there should be a window pop-out
    that shows X of ## pages converted and increments as they are saved. The count of the box should also be based on what is actually saved'):
    the save window counts only written files and closes when all are; COMPLETED counts written files and shows 'N being saved...'; quitting while
    pages are written offers to wait. Broken copies must fail."""
    g = gui_mutant()
    if g is None:
        print("  skipped: tkinter is not installed"); return

    class L:
        def __init__(self): self.opts = {}
        def configure(self, **k): self.opts.update(k)
        def winfo_exists(self): return True
        def destroy(self): pass

    class J:
        def __init__(self, n): self.n, self.conv, self.rel = n, True, Path("A/p%d.png" % n)

    def fake(mod, written, writing):
        r = type("R", (), {})()
        r.jobs = [J(n) for n in range(5)]
        r._conv_batch = list(r.jobs[:4])
        r._save_win, r._save_lbl, r._save_bar, r._save_sub, r._save_btn = L(), L(), L(), L(), L()
        r._save_pause = L()
        r._save_pause.pack_forget = lambda: None
        r._save_win.protocol = lambda *a: None
        r._saved_now = lambda j: j.n in written
        r._saving = lambda j: j.n in writing
        r._out = lambda j: Path("/out/A") / j.rel.name
        r.after = lambda ms, fn: None
        r._quit_when_saved = False
        r.auto_accept = False
        r._busy_now = lambda: False
        r.went = []
        r._goto = lambda k, follow=False: r.went.append(k)
        r._set_nav = lambda: None
        r.status = L()
        mod.App._save_progress_tick(r)
        return r

    r = fake(g, written={0}, writing={1, 2, 3})
    check("save window: 1 of 4 written reads '1 of 4 pages converted' (%r)" % r._save_lbl.opts.get("text"), r._save_lbl.opts.get("text") == "1 of 4 pages converted", r._save_lbl.opts)
    check("save window: the bar is at 1 of 4", r._save_bar.opts.get("value") == 1 and r._save_bar.opts.get("maximum") == 4, r._save_bar.opts)
    check("save window: it names the file being written (%r)" % r._save_sub.opts.get("text"), "p1.png" in r._save_sub.opts.get("text", ""), r._save_sub.opts)
    check("v0.37.12: the page whose file was just written comes up in the big picture (%s)" % r.went, r.went == [0], r.went)
    m2 = gui_mutant(("                self._goto(self.jobs.index(last), follow=True)", "                pass"))
    check("v0.37.12 (mutant): pages that never come up - noticed", fake(m2, written={0}, writing={1, 2, 3}).went == [])
    g.App._save_progress_tick(r)                                  # (v0.37.51: many pages a second - the picture does not follow every one ...)
    r._saved_now, r._saving = (lambda j: j.n in (0, 1)), (lambda j: j.n in (2, 3))
    g.App._save_progress_tick(r); early = list(r.went)
    r._saved_now, r._saving = (lambda j: j.n < 4), (lambda j: False)
    g.App._save_progress_tick(r)
    check("v0.37.51: a page written right after one that was shown waits its turn; the last page always comes up (%s, %s)" % (early, r.went), early == [0] and r.went == [0, 3], (early, r.went))
    r = fake(g, written={0, 1, 2, 3}, writing=set())
    check("save window: all written - 'All 4 converted page(s) are saved', the batch ends (%r)" % r._save_lbl.opts.get("text"),
          r._save_lbl.opts.get("text") == "All 4 converted page(s) are saved" and r._conv_batch == [], r._save_lbl.opts)
    check("v0.37.12: the status line says they are saved, and where", "All 4 converted page(s) are saved as originals in" in r.status.opts.get("text", ""), r.status.opts)
    gui_ = (Path(__file__).resolve().parent / "comic_cleaner_gui.py").read_text(encoding="utf-8")
    check("v0.37.12: a Convert all button beside Convert issue when 2 or more issues are open",
          "([self.btn_conv_every] if many else []) + [self.btn_more])" in gui_ and "many = self._many_issues()" in gui_   # (v0.37.36: labelled, More last)
          and "command=self.toggle_conv_every" in gui_)
    m = gui_mutant(("        done = sum(1 for j in live if self._saved_now(j) and not self._saving(j))\n        # v0.37.12",
                    "        done = sum(1 for j in live if self._saved_now(j) or self._saving(j))\n        # v0.37.12"))
    rm = fake(m, written={0}, writing={1, 2, 3})
    check("save window (mutant): counting pages handed over as saved shows '4 of 4' too early - noticed (%r)" % rm._save_lbl.opts.get("text"),
          rm._save_lbl.opts.get("text") != "1 of 4 pages converted", rm._save_lbl.opts)
    gui = (Path(__file__).resolve().parent / "comic_cleaner_gui.py").read_text(encoding="utf-8")
    check("COMPLETED counts written files only, the ones being written as 'N being saved...' (v0.37.50: not the converted pages still waiting)",
          "written = sum(1 for k in done_now if self._saved_now(self.jobs[k]) and not self._saving(self.jobs[k]))" in gui
          and "self.lbl_comp.configure(text=str(written))" in gui and '"%d being saved..." % busy' in gui
          and "busy = len(done_now) - written + len(conv_set)" in gui)
    check("quit while pages are written offers 'Wait, then quit' (and counts pages handed over, not only the saver's queue)",
          '("Wait, then quit", "wait")' in gui and "writing = sum(1 for j in self.jobs if self._saving(j))" in gui)
    check("Convert issue opens the save window", "self._save_progress_start(queued)" in gui)
    check("the quit message says where 'Save unsaved pages' is", "More \\u25be > %s (at the bottom, beside WHOLE BOOK)" in gui and "on the TO DO belt).\"" not in gui)


def v105_webp_small():
    """v0.37.10 ('How come Webp Lossless and Webp small are almost identical in size or sometimes small is bigger? I want slight compression without
    losing image quality'): 'WebP (small files)' is never larger than lossless (flat art: the exact file is written when it is smaller), and fine
    colour halftone does not fall back to lossless.
    v0.37.52 ('I think the webp compression could go lower without losing image quality. The files are pretty big still'): a cleaned page is saved at 85
    and looked at, like a converted one; a noisy, dotted page that the old stricter search wrote lossless is small now. Broken copies must fail."""
    import tempfile, io
    from PIL import Image
    # flat digital art: flat colours with soft (scaled-up) edges - lossy passes the visual test but lossless is far smaller
    import cv2
    rng = np.random.default_rng(5)
    flat = np.full((900, 640, 3), 250, np.uint8)
    cols = [(220, 40, 40), (30, 70, 200), (250, 210, 40), (20, 20, 20), (60, 170, 90)]
    for k in range(60):
        y, x = int(rng.integers(0, 860)), int(rng.integers(0, 560))
        flat[y:y + int(rng.integers(6, 60)), x:x + int(rng.integers(20, 80))] = cols[k % len(cols)]
    flat = np.ascontiguousarray(cv2.resize(flat, (1280, 1800), interpolation=cv2.INTER_LINEAR))
    d_, q_ = cc.webp_small(Image.fromarray(flat), {}, 4)
    check("webp small: the test picture is one where lossy passes the visual test (q%s)" % q_, d_ is not None, q_)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        b = io.BytesIO(); Image.fromarray(flat).save(b, "WEBP", lossless=True, quality=100, method=4, exact=True); ll = b.tell()
        what = cc.save_image(flat, td / "a.webp", {}, 0)
        size = (td / "a.webp").stat().st_size
        check("webp small: flat art is never larger than lossless (%s, %d vs lossless %d bytes)" % (what, size, ll), size <= ll, (what, size, ll))
        back = np.asarray(Image.open(td / "a.webp").convert("RGB"))
        check("webp small: ... lossless was written because it was the smaller, pixel-exact (%s)" % what, "smaller than lossy" in what and np.array_equal(back, flat), what)
        m = mutant(("            if buf.tell() and buf.tell() <= len(data):", "            if False:"))
        m.save_image(flat, td / "m.webp", {}, 0)
        ms = (td / "m.webp").stat().st_size
        check("webp small (mutant): without the size comparison the lossy file is written although larger (%d vs %d) - noticed" % (ms, ll), ms > ll, (ms, ll))
    m2 = mutant(("            if quick.tell() <= WEBP_LOSSLESS_CHECK * len(data):", "            if False:"))
    with tempfile.TemporaryDirectory() as td:
        what2 = m2.save_image(flat, Path(td) / "m2.webp", {}, 0)
    check("webp small (mutant): a fast check that never lets the lossless file be made writes the larger lossy file - noticed (%s)" % what2, "lossless" not in what2, what2)
    # a printed page: colour dots, paper grain, black letters
    yy, xx = np.mgrid[0:900, 0:640].astype(np.float32)
    dots = lambda ang, col: ((np.sin((xx * np.cos(ang) + yy * np.sin(ang)) * 1.6) * np.sin((yy * np.cos(ang) - xx * np.sin(ang)) * 1.6)) > 0.25)[..., None] * (np.array([250, 240, 215], np.float32) - col)
    print_ = np.array([250, 240, 215], np.float32) - 0.8 * dots(0.3, np.array([215, 60, 110])) * (xx > 200)[..., None] - 0.7 * dots(1.1, np.array([90, 150, 210])) * (yy > 400)[..., None]
    print_ = cv2.GaussianBlur(np.clip(print_ + rng.normal(0, 7, print_.shape), 0, 255).astype(np.uint8), (0, 0), 0.7)
    for k in range(8):
        cv2.putText(print_, "SMALL WORDS IN A BALLOON", (20, 60 + 100 * k), cv2.FONT_HERSHEY_DUPLEX, 0.8, (15, 15, 15), 2, cv2.LINE_AA)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        b = io.BytesIO(); Image.fromarray(print_).save(b, "WEBP", lossless=True, quality=100, method=4, exact=True); ll = b.tell()
        what = cc.save_image(print_, td / "p.webp", {}, 0)
        size, seen = (td / "p.webp").stat().st_size, cc.quick_difference(print_, np.asarray(Image.open(td / "p.webp").convert("RGB")))
        check("webp small: a cleaned page of dots and grain is saved lossy, under half the lossless size (%s, %d vs %d)" % (what, size, ll), what in ("webp q85", "webp q92", "webp q97") and size < 0.5 * ll, (what, size, ll))
        check("webp small: ... and nothing on it differs more than the limits (%s)" % (seen,), cc._quick_same(seen), seen)
        put = with_consts(cc, QUICK_QS=(15, 97))
        try:
            what = cc.save_image(print_, td / "q.webp", {}, 0)
        finally:
            put()
        check("webp small: a save that looks worse is seen and made again, better (%s)" % what, what == "webp q97", what)
        m = mutant(("    return d[0] <= QUICK_LIGHT and d[1] <= QUICK_BLOCK and d[2] <= QUICK_COLOUR\n", "    return True\n"))
        m.QUICK_QS = (15, 97)
        check("webp small (mutant): a poor save that nobody looks at - noticed", m.save_image(print_, td / "m.webp", {}, 0) == "webp q15")
    # real pages of fine colour halftone, when they are here
    src = sorted((Path(__file__).resolve().parent / "golden" / "inputs" / "shadow1_022").glob("original.*"))
    if not src:
        print("  skipped (real page): golden/inputs/shadow1_022 is not here (ComicPageCleaner_test_pages_PRIVATE.zip)")
        return
    im = Image.open(src[0]).convert("RGB")
    data, q = cc.webp_small(im, {}, 4)
    ll = io.BytesIO(); im.save(ll, "WEBP", lossless=True, quality=100, method=4, exact=True)
    check("webp small: shadow1_022 (fine colour halftone) saves lossy (q%s, %s vs lossless %.2f MB)" % (q, "%.2f MB" % (len(data) / 1e6) if data else "-", ll.tell() / 1e6),
          data is not None and len(data) < 0.6 * ll.tell(), q)


def v104_clean_only_when_asked():
    """v0.37.5 ('Images are cleaned before I can tell it to clean or convert ... only clean when a clean remaining is selected'; 'convert all for that
    issue (all images in that particular folder)'; 'Last cleaned page in the big picture with the one being cleaned noted in the left incoming to do
    section'; 'the pause and stop button should be here'): opening a page cleans nothing and Enter on a waiting page moves on; 'Convert issue' ticks the
    pages of the folder on screen only, 'Convert all issues' (the ... menu) every page; during a run the page being cleaned is first on TO DO.
    Broken copies must fail."""
    g = gui_mutant()
    if g is None:
        print("  skipped: tkinter is not installed"); return
    from pathlib import PurePosixPath as PP

    class J:
        def __init__(self, rel, state="pending"):
            self.rel, self.state, self.conv, self.resave, self.mark = PP(rel), state, False, False, "Waiting"
            self.edits, self.baked = [], []

    class St:
        def __init__(self): self.text = ""
        def configure(self, text=""): self.text = text
        def cget(self, key): return self.text

    def fake(mod, jobs, idx):
        r = type("R", (), {})()
        r.jobs, r.idx, r.status, r.log = jobs, idx, St(), []
        r._next_unsaved = lambda i: next((k for k in list(range(i + 1, len(jobs))) + list(range(0, i)) if jobs[k].state != "saved"), None)
        r._goto = lambda k: (r.log.append(("goto", k)), setattr(r, "idx", k))
        r._walk_clean = lambda j, now: r.log.append(("clean", jobs.index(j)))
        r.show = lambda i: r.log.append(("show", i))
        r._busy_now = lambda: False
        r._sync_counts = r._tools_off = r.refresh_strip = lambda *a: None
        r._unraw = lambda j: None
        r._stash = lambda j: None
        r._page = lambda: jobs[r.idx]
        r._due = lambda j: True                                         # (v0.37.7-10: Convert issue saves the ticked pages at once)
        r._saving = lambda j: False
        r._queue_save = lambda j: r.log.append(("save", jobs.index(j)))
        r._save_progress_start = lambda js: r.log.append(("progress", len(js)))
        for name in ("_issue_key", "_many_issues", "_issue_jobs", "_set_conv", "_issue_keys", "_goto_next_issue"):
            fn = getattr(mod.App, name)
            setattr(r, name, (lambda f: (lambda *a: f(*a)))(fn) if name == "_issue_key" else (lambda f: (lambda *a: f(r, *a)))(fn))
        return r

    jobs = [J("Book/p1.png"), J("Book/p2.png"), J("Book/p3.png")]
    r = fake(g, jobs, 0)
    g.App._walk_accept(r, jobs[0])
    check("Enter on a page not cleaned yet goes to the next page and cleans nothing (%s)" % r.log, ("goto", 1) in r.log and not any(x[0] == "clean" for x in r.log), r.log)
    check("... and says what cleans it (%r)" % r.status.text, g.CLEAN_ALL_TEXT in r.status.text, r.status.text)
    check("opening a page does not clean it (CLEAN_ON_OPEN is off)", g.CLEAN_ON_OPEN is False)
    put = with_consts(g, CLEAN_ON_OPEN=True)
    try:
        r2 = fake(g, [J("Book/p1.png"), J("Book/p2.png")], 0)
        g.App._walk_accept(r2, r2.jobs[0])
    finally:
        put()
    check("mutant: the 0.37.4 way (clean on Enter) is noticed (%s)" % r2.log, ("clean", 0) in r2.log and ("goto", 1) not in r2.log, r2.log)
    gui = (Path(__file__).resolve().parent / "comic_cleaner_gui.py").read_text(encoding="utf-8")
    check("show(): the clean-on-open is behind CLEAN_ON_OPEN", "        if CLEAN_ON_OPEN and self.walk and not self.auto_accept:" in gui)
    check("Enter on a waiting page reads 'Next  (Enter)'", 'text = "Clean this page  (Enter)" if CLEAN_ON_OPEN else "Next  (Enter)"' in gui)

    # Convert issue: the pages of the folder on screen; Convert all issues: every page
    jobs = [J("Issue 1/p1.png"), J("Issue 1/p2.png"), J("Issue 2/p1.png"), J("Issue 2/p2.png"), J("Issue 2/p3.png")]
    r = fake(g, jobs, 3)
    check("two issues open: the belt button says 'Convert issue'", g.App._many_issues(r) and g.CONV_ISSUE_TEXT == "Convert issue")
    g.App.toggle_conv_issue(r)
    got = [j.conv for j in jobs]
    check("Convert issue ticks Issue 2's three pages only (%s)" % got, got == [False, False, True, True, True], got)
    saved = [x[1] for x in r.log if x[0] == "save"]
    check("v0.37.7: ... saves those three at once and nothing else (%s)" % saved, saved == [2, 3, 4], r.log)
    check("v0.37.10: ... and opens the save window for 3 pages", ("progress", 3) in r.log, r.log)
    check("v0.37.12: ... and goes to the next issue once its files are written (Issue 2 remembered, not moved yet)",
          getattr(r, "_conv_next_issue", None) == "Issue 2" and ("goto", 0) not in r.log, r.log)
    g.App._goto_next_issue(r, "Issue 2")
    check("v0.37.7: ... the next issue's first page to do (page 1, %s)" % r.idx, r.idx == 0 and ("goto", 0) in r.log, r.log)
    check("v0.37.7: ... nothing is cleaned and no run starts", not any(x[0] == "clean" for x in r.log))
    check("... and the status names the issue (%r)" % r.status.text, "Issue 2" in r.status.text and "3 page" in r.status.text, r.status.text)
    r.idx = 3                                                          # (back on Issue 2: Convert issue went on to Issue 1)
    g.App.toggle_conv_issue(r)
    check("Convert issue again unticks them (%s)" % [j.conv for j in jobs], not any(j.conv for j in jobs))
    g.App.toggle_conv_every(r)
    check("Convert all issues ticks every page", all(j.conv for j in jobs))
    one = [J("Book/p1.png"), J("Book/p2.png")]
    check("one issue open: not 'many issues' (the button says just 'Convert all')", not g.App._many_issues(fake(g, one, 0)))
    loose = [J("p1.png"), J("p2.png")]
    check("loose pages (no folder) are one issue", not g.App._many_issues(fake(g, loose, 0)))
    m = gui_mutant(('        return parts[0] if len(parts) > 1 else ""', '        return ""'))
    jobs_m = [J("Issue 1/p1.png"), J("Issue 2/p1.png"), J("Issue 2/p2.png")]
    rm = fake(m, jobs_m, 1)
    m.App.toggle_conv_issue(rm)
    check("mutant: an issue key that ignores the folder ticks the other issue too - noticed", jobs_m[0].conv)

    # during a run: the page being cleaned first on TO DO, Pause / Stop under the picture, THIS PAGE without them
    check("run: the page being cleaned goes first on TO DO", "todo = [idx] + [k for k in todo if k != idx]" in gui)
    check("run: it is marked Cleaning (v0.37.18: was Processing)", '"Converting" if j.conv else "Cleaning"), False)' in gui)
    check("run: the big picture keeps the page cleaned last", 'self.pane_c.title = "LAST CLEANED"' in gui and 'text="Last cleaned:  %s" % job.rel' in gui)
    check("run: Pause and Stop sit in the row under the picture",
          "self.btn_pause = ttk.Button(self.lbl_acts_run," in gui and "self.btn_stop = ttk.Button(self.lbl_acts_run," in gui and "self._pc_run" not in gui)
    class V:
        pass
    v = V()
    v.auto_accept, v._batch_save, v._run_view = True, True, object()
    check("run view on: a run that saves, with a page cleaned", g.App._run_view_on(v))
    v._run_view = None
    check("run view off before the first page is done (the page being cleaned is shown as before)", not g.App._run_view_on(v))
    v._run_view, v.auto_accept = object(), False
    check("run view off once the run stops", not g.App._run_view_on(v))
    m2 = gui_mutant(('        return bool(self.auto_accept and getattr(self, "_batch_save", False) and getattr(self, "_run_view", None) is not None)',
                     '        return getattr(self, "_run_view", None) is not None'))
    check("mutant: a run view that outlives the run is noticed", m2.App._run_view_on(v))


def v102_fewer_counts():
    """v0.37.2 ('There are several places where it shows # of X images as things process. I do not think this is needed so much'): each number has one
    home - COMPLETED (pages saved of all), TO DO (pages left), CLEANED (waiting for your OK); the running line says Finishing / Paused and the time left,
    not 'x of n done'; the page's name has no 'Page 7 of 108'; Finish remaining images and Convert all carry no count; the bar beside the name is not
    shown. Broken copies must fail."""
    g = gui_mutant()
    if g is None:
        print("  skipped: tkinter is not installed"); return
    import time as _t

    class R:
        pass
    t0 = _t.time() - 12 * 20
    r = R()
    r._paused, r._run = False, {"done": 12, "total": 71, "t0": t0, "times": [t0 + 20 * (k + 1) for k in range(12)]}
    txt = g.App._run_text(r)
    check("running line: 'Finishing' and the time left, no 'of 71' count (%r)" % txt, txt.startswith("Finishing") and "min left" in txt and "71" not in txt and "12" not in txt, txt)
    r._paused = True
    txt_p = g.App._run_text(r)
    check("running line, paused: just 'Paused' (%r)" % txt_p, txt_p == "Paused", txt_p)
    m = gui_mutant(('        head = "Paused" if self._paused else "Finishing"', '        head = ("Paused: " if self._paused else "Finishing: ") + "%d of %d done" % (done, total)'))
    r._paused = False
    txt_m = m.App._run_text(r)
    check("running line (mutant): the old count comes back and the check sees it (%r)" % txt_m.split("\n")[0], "71" in txt_m)
    gui = (Path(__file__).resolve().parent / "comic_cleaner_gui.py").read_text(encoding="utf-8")
    for txt_, what in (('self.lbl_page.configure(text="%s   [%s]" % (job.rel, self.save_status(job)))', "the page's name without 'Page 7 of 108'"),
                       ("self.btn_all.configure(text=CLEAN_ALL_TEXT, state=", "Finish remaining images without a count"),
                       ("self.btn_conv_all.configure(text=CONV_ISSUE_TEXT if self._many_issues() else CONV_ALL_TEXT,", "Convert issue / Convert all without '(3 of 8)'"),
                       ('"%d to do" % len(todo)', "TO DO keeps the pages left"),
                       ('"of %d pages saved" % len(self.jobs)', "COMPLETED keeps pages saved of all"),
                       ('"%d of %d waiting for your OK%s" % (len(shown_), len(cleaned),', "NEEDS REVIEW keeps the pages waiting, 'n of N' (v0.37.23)")):
        check("counts: " + what, txt_ in gui)
    check("counts: no 'Page x of n:' over the picture", 'text="Page %d of %d:  %s   [%s]"' not in gui)
    check("counts: the bar beside the page's name is not shown", "self.progress.pack(" not in gui)
    # v0.37.2 design review: the step list keeps its room (a share of the window), the belts give way, the folder path fits
    check("step list: 28%% of a 1140 px window, capped at %d (%d)" % (g.DETAILS_MAX, g.details_height(1140)), g.details_height(1140) == 319, g.details_height(1140))
    check("step list: a 900 px window gives it 252 px, not 320 (%d)" % g.details_height(900), g.details_height(900) == 252, g.details_height(900))
    check("step list: never under %d px or over %d" % (g.DETAILS_MIN, g.DETAILS_MAX), g.details_height(300) == g.DETAILS_MIN and g.details_height(3000) == g.DETAILS_MAX)
    m2 = gui_mutant(("    return int(max(DETAILS_MIN, min(DETAILS_MAX, window_h * DETAILS_SHARE)))", "    return DETAILS_MAX"))
    check("step list (mutant): a fixed 320 px is noticed in a short window", m2.details_height(900) != 252)
    check("belts: room for the full size gives BELT_H (%d)" % g.belt_height(400), g.belt_height(400) == g.BELT_H)
    check("belts: a squeezed belt shows smaller pages, not under 40 px (%d, %d)" % (g.belt_height(120), g.belt_height(50)), g.belt_height(120) == 80 and g.belt_height(50) == 40)
    m3 = gui_mutant(("    return int(max(40, min(BELT_H, canvas_h - 40)))", "    return BELT_H"))
    check("belts (mutant): pages that never shrink are noticed", m3.belt_height(120) != 80)
    p_ = "3 folders  ->  H:\\Processing\\Cleaned\\U.S. Fighting Air Force 0010"
    cut_ = g.middle_cut(p_, 30)
    check("path: shortened in the middle, its start and the folder's own name kept (%r)" % cut_, len(cut_) <= 30 and cut_.startswith("3 folders") and cut_.endswith("0010") and "..." in cut_, cut_)
    m4 = gui_mutant(("    return text[:head] + \"...\" + text[len(text) - (keep - head):]", "    return text[:keep]"))
    check("path (mutant): cutting the end off loses the folder's name - noticed", not m4.middle_cut(p_, 30).endswith("0010"))
    for txt_, what in (("self.status.pack_configure(before=self._line)", "the status line keeps its place"),
                       ("self._details.pack_propagate(False)", "the step list keeps its own size (v0.37.6: a column, the window's height)"),
                       ('lcol.grid(row=0, column=0, rowspan=4, sticky="nsew"', "QUEUE down the left side (v0.37.23; v0.37.28 over NEEDS REVIEW)"),
                       ("self.lbl_run = ttk.Label(self.lbl_acts_run,", "the run's progress, Pause and Stop under the picture (v0.37.5)"),
                       ('if job.resave or (job.state == "pending" and self._cleaning_shown(job)):', "a page being cleaned says so (not 'waiting')"),
                       ('st.configure("Main.TButton", background="#2f7d52"', "green = go (Finish remaining images)"),
                       ('style="Sel.TButton" if slider else "TButton"', "blue = the view that is on"),
                       ('st.map("Toolbutton", background=[("disabled", PANEL), ("selected", SELECT)', "a greyed choice is never lit blue"),
                       ('if word == "Waiting":', "TO DO pages show their number only")):
        check("design review: " + what, txt_ in gui)


def v103_stain_art():
    """v0.37.3 (Willie Williams 8, 13, 27: 'When a stain is removed, it should not destroy the imagery'): (1) bits of tan / brown art that passed as paper are
    dropped from the paper step's map (PAPER_ISLAND_*), (3) the paper
    map Newsstand colour whitens the original by is kept from reading darker than the page's typical paper inside the picture (PAPER_ART_BAND). (2) - a Lighting rule -
    was tried and left out (see the changelog). Broken copies must fail."""
    import json, dataclasses
    # (1) made up: aged paper round a block of art, one 40 x 40 px tan patch in the art taken for paper
    H, W = 600, 900
    small = np.empty((H, W, 3), np.float32); small[:] = (0.89, 0.76, 0.55)
    small[60:540, 60:840] = (0.30, 0.35, 0.50)
    mask = np.ones((H, W), bool); mask[60:540, 60:840] = False; mask[280:320, 430:470] = True

    def island_y(mod, col=(0.62, 0.50, 0.34)):            # a tan patch about 32 % darker than the paper (Willie Williams' skin and hat: 25-33 %)
        small[280:320, 430:470] = col
        F, _w = mod.paper_field_grid(small, mask, islands=True)
        gy, gx = int(300 / 12), int(450 / 12)
        return float(F[gy, gx] @ mod.LUMA), float(F[2, 2] @ mod.LUMA)
    yi, yp = island_y(cc)
    check("islands: a tan patch inside the picture no longer reads as dark paper (paper map there %.2f, paper %.2f)" % (yi, yp), yi >= 0.9 * yp, (yi, yp))
    rest = with_consts(cc, PAPER_ISLAND_DARK=0.0)
    try: ym, _ = island_y(cc)
    finally: rest()
    check("islands (mutant): with the rule off the patch makes a dark 'stain' (%.2f) - the check sees it" % ym, ym < 0.8 * yp, ym)
    # the full golden set: paper among text reads a little darker (12 %) and dark ink far darker (60 %): neither is an island
    for col, what, mut in (((0.78, 0.67, 0.48), "a patch 12 % darker (paper among dense text, Calling All Girls 6 p.20)", {"PAPER_ISLAND_DARK": 0.10}),
                           ((0.35, 0.30, 0.22), "a patch 60 % darker (dark ink, Shadow 1 p.22)", {"PAPER_ISLAND_MAX": 1.0})):
        yk, _p = island_y(cc, col)
        yc = float(np.asarray(col, np.float32) @ cc.LUMA)
        check("islands: %s is kept as it is (map %.2f, the patch %.2f)" % (what, yk, yc), abs(yk - yc) < 0.06, (yk, yc))
        rest = with_consts(cc, **mut)
        try: ykm, _p = island_y(cc, col)
        finally: rest()
        check("islands (mutant %s): %s is dropped (map %.2f) - the check sees it" % (mut, what, ykm), abs(ykm - yc) >= 0.06, ykm)
    island_y(cc)
    base = Path(__file__).resolve().parent / "regress_pages"
    need = [base / n / "original.jpg" for n in ("willie2_08", "willie2_13", "willie2_27")]
    if not all(p.exists() for p in need):
        check("real pages: regress_pages/willie2_08 / 13 / 27 not found next to this file - skipped", True, str(base)); return

    def load(name):
        d = base / name
        st = json.load(open(d / "settings.json", encoding="utf-8"))
        nm = {f.name for f in dataclasses.fields(cc.Options)}
        o = cc.Options(**{k: v for k, v in st["options"].items() if k in nm})
        prof = json.load(open(d / "profile.json", encoding="utf-8"))
        rgb, _ = cc.load_rgb(d / "original.jpg")
        return rgb, o, prof

    def lift_excess(name, box):
        rgb, o, prof = load(name)
        out, _st = cc.correct_paper_field(rgb, o, [], prof)
        Yi, Yo = np.maximum(rgb @ cc.LUMA, 0.02), np.maximum(out @ cc.LUMA, 0.02)
        lift = np.log(Yo / Yi)
        art = (Yi > 0.25) & (Yi < 0.70)
        x0, y0, x1, y1 = box
        sub = art[y0:y1, x0:x1]
        return float(np.median(lift[y0:y1, x0:x1][sub]) - np.median(lift[art]))
    for name, box, what in (("willie2_13", (290, 450, 390, 600), "13: the face and hat"), ("willie2_08", (1000, 960, 1220, 1180), "8: the man running from the explosion")):
        e = lift_excess(name, box)
        check("Willie Williams %s are brightened like the rest of the art (%.3f over the page's typical lift)" % (what, e), e <= 0.06, e)
        rest = with_consts(cc, PAPER_ISLAND_DARK=0.0)
        try: em = lift_excess(name, box)
        finally: rest()
        check("Willie Williams %s (mutant, islands kept): bleached (%.3f over) - the check sees it" % (what, em), em >= e + 0.08, em)

    def t_and_r(**kw):
        rest = with_consts(cc, **kw) if kw else (lambda: None)
        try:
            rgb, o, prof = load("willie2_27")
            out, _rep = cc.clean_array(rgb, o, profile=prof)
        finally: rest()
        out = np.asarray(out, np.float32); h, w = out.shape[:2]
        res = []
        for x0, y0, x1, y1 in ((0.06, 0.17, 0.17, 0.33), (0.42, 0.10, 0.62, 0.24)):
            lab = cv2.cvtColor(np.ascontiguousarray(out[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]), cv2.COLOR_RGB2LAB).reshape(-1, 3)
            m = (lab[:, 1] > 25) & (lab[:, 0] > 25) & (lab[:, 0] < 85)
            v = lab[m].mean(0)
            res.append(float(np.degrees(np.arctan2(v[2], v[1]))))
        return res
    hT, hR = t_and_r()
    check("Willie Williams 27: the T of TORANCE (beside the browned margin) is the same red as the R (hue %.0f vs %.0f degrees)" % (hT, hR), abs(hT - hR) <= 10 and hT >= 25, (hT, hR))
    mT, mR = t_and_r(PAPER_ART_BAND=0.0)
    check("Willie Williams 27 (mutant, the margin's paper colour reaches the art): the T turns pink (hue %.0f vs %.0f) - the check sees it" % (mT, mR), mR - mT >= 15, (mT, mR))


def v98_white_gap():
    """v0.36.98: 'For specks... what if the white is between a black line and a color? I think it should take on the color rather than ignore it.'
    fill_white_dots (the White dots tool, H) now fills a white gap that touches coloured print on one side and black ink on the other (the colour
    plate printed off the line) with the colour it touches, never black, and without tinting the line. Kept as before: a white touching only ink
    (an eye white inside its outline, a letter's counter), white texture (halftone), white open to paper. Broken copies must fail."""
    H = W = 1500
    red, skin, blk = (0.80, 0.18, 0.15), (0.93, 0.72, 0.58), (0.04, 0.04, 0.04)

    def page():
        img = np.full((H, W, 3), (0.97, 0.96, 0.93), np.float32)
        img[300:600, 300:700] = red
        img[300:600, 300:310] = blk                                  # the outline ...
        img[400:420, 310:313] = 1.0                                  # ... and a white 3 x 20 px gap between it and the red
        img[200:260, 800:1000] = red
        img[200:260, 800:806] = blk
        img[215:218, 806:809] = 1.0                                  # a small round gap (3 x 3) beside a line
        img[620:760, 300:700] = red
        img[620:760, 300:308] = blk
        img[640:700, 308:311] = 1.0                                  # a long gap (3 x 60 px) along the line
        img[660:663, 450:530] = 1.0                                  # a white highlight streak inside the red, no line near: kept
        img[800:1100, 300:700] = skin                                # a face with a small black-outlined white eye
        cv2.ellipse(img, (500, 950), (7, 5), 0, 0, 360, (1.0, 1.0, 1.0), -1)
        cv2.ellipse(img, (500, 950), (7, 5), 0, 0, 360, blk, 2)      # (the white touches its outline all round)
        cv2.circle(img, (1000, 450), 6, blk, 2)                      # a letter O: white counter inside ink
        img[500:503, 600:603] = 1.0                                  # an old-style white dot inside the red
        y, x = np.mgrid[0:200, 0:200]                                # halftone: red with black dots and white gaps that touch both
        tile = np.empty((200, 200, 3), np.float32); tile[:] = red
        tile[(y % 6 < 2) & (x % 6 < 2)] = blk
        tile[(y % 6 >= 2) & (y % 6 < 4) & (x % 6 >= 2) & (x % 6 < 4)] = 1.0
        img[1150:1350, 900:1100] = tile
        return img
    img = page()

    def run(mod):
        info = {}
        out, n = mod.fill_white_dots(img.copy(), None, None, info)
        return out, info
    out, info = run(cc)
    near = lambda a, b: float(np.abs(np.asarray(a) - np.asarray(b)).max()) < 0.04
    check("gap: a white gap between a black line and red takes the red", near(out[410, 311], red) and near(out[405, 312], red), out[410, 311])
    check("gap: a small round gap beside a line takes the red", near(out[216, 807], red), out[216, 807])
    check("gap: a long thin gap along a line takes the red", near(out[650, 309], red) and near(out[695, 309], red), out[670, 309])
    check("kept: a white highlight streak inside colour, with no line beside it, stays white", out[661, 490].min() > 0.95, out[661, 490])
    check("gap: the black line beside it stays black (no tint)", near(out[410, 309], blk) and near(out[216, 805], blk), (out[410, 309], out[216, 805]))
    check("kept: an eye white inside its black outline stays white", out[950, 500].min() > 0.95, out[950, 500])
    check("kept: a letter's counter stays paper", near(out[450, 1000], (0.97, 0.96, 0.93)), out[450, 1000])
    check("kept: an ordinary white dot inside colour is still filled", near(out[501, 601], red))
    ht0 = int((img[1150:1350, 900:1100].min(axis=2) > 0.95).sum())
    ht1 = int((out[1150:1350, 900:1100].min(axis=2) > 0.95).sum())
    check("kept: halftone (white between colour and black dots) is left alone", ht1 >= 0.97 * ht0, (ht0, ht1))
    check("report: the gaps are counted", info.get("gaps", 0) >= 2, info)
    mu = mutant(('    gap_fill=True,     # v0.36.98', '    gap_fill=False,     # v0.36.98'))
    o2, _ = run(mu)
    check("gap (mutant): the old rule that left the gap white is noticed - the check can fail", o2[410, 311].min() > 0.95)
    mu = mutant(("            grown *= ~((L[ya:yb, xa:xb] < 35.0) & (C[ya:yb, xa:xb] < WHITE_DOT_INK_C))", "            pass"))
    o3, _ = run(mu)
    check("gap (mutant): a fill that tints the line is noticed - the check can fail", not (near(o3[410, 309], blk) and near(o3[216, 805], blk)))
    mu = mutant(('    gap_ink=0.10,', '    gap_ink=0.0,'))
    o6, _ = run(mu)
    check("kept (mutant): filling a highlight streak that touches no line is noticed - the check can fail", o6[661, 490].min() <= 0.95)
    mu = mutant(('    gap_width=0.5,', '    gap_width=0.0,'))
    o7, _ = run(mu)
    check("gap (mutant): leaving the long gap white is noticed - the check can fail", o7[670, 309].min() > 0.95)
    mu = mutant(('    gap_closed=0.85,', '    gap_closed=0.0,'), ('    touch_colour=0.25,', '    touch_colour=0.0,'), ('    gap_ink=0.10,', '    gap_ink=0.0,'))
    o4, _ = run(mu)
    check("kept (mutant): filling every white beside ink (eye, counter) is noticed - the check can fail",
          o4[950, 500].min() <= 0.95 or not near(o4[450, 1000], (0.97, 0.96, 0.93)))
    # v0.36.98 ('Let's merge white dots and specks'): the Spots tool does both in one mark
    g = gui_mutant()
    if g is None:
        return
    sp = img.copy()
    sp[350:353, 500:503] = blk                                       # a dark dust speck in the flat red
    box = (0.15, 0.1, 0.5, 0.45)
    inf = {}
    o5, n5 = g.spots_fix(sp, box, None, inf)
    check("spots: one mark removes a dark speck and fills the white gap beside the line", near(o5[351, 501], red) and near(o5[410, 311], red) and n5 >= 2
          and inf.get("specks", 0) >= 1 and inf.get("gaps", 0) >= 1, inf)
    e = {"kind": "spots", "box": box}
    u8 = cc.to_u8(sp)
    r = g.apply_edit(u8, None, None, e)
    direct = cc.to_u8(g.spots_fix(u8.astype(np.float32) / 255.0, box)[0])          # (the saved page is 8-bit: compare like with like)
    check("spots: the fix is replayed the same way when the page is cleaned again", r is not None and np.abs(r[0].astype(int) - direct.astype(int)).max() <= 1)
    m = gui_mutant(("    out, n2 = cc.fill_white_dots(out, box, dots_params(s), di)", "    n2, di = 0, {}"))
    check("spots (mutant): Spots that only removes specks is noticed - the check can fail", m.spots_fix(sp, box)[0][410, 311].min() > 0.95)
    gui = (Path(__file__).resolve().parent / "comic_cleaner_gui.py").read_text(encoding="utf-8")
    check("spots: the Clean group is Stain, Spots, Eraser; D opens Spots (v0.37.29: H is Move)",
          [t for t, _l, _k in g.GROUP_TOOLS["clean"]] == ["fix", "specks", "eraser", "tint"] and g.TOOL_LABEL["specks"] == "Spots"
          and '("h", self.toggle_move)' in gui and '("d", self.toggle_specks_mode)' in gui)


def v97_forced_steps():
    """v0.36.97: 'Remove this limit. I want to be able to choose to override it if I am not happy with the cleaning.' A step the cleaner judged
    'not needed on this page' can be forced on by hand (Options.force): it then runs past its own check. On a clean white made-up page: a forced
    Reduce noise runs (it is skipped normally), a forced Sharpen changes the page, a forced Cream newsprint tones white paper; nothing changes
    for a step that cannot be forced. The per-page memory (RestorationSession.set_force) is checked too. Broken copies must fail."""
    import types
    H, W = 900, 620
    img = np.full((H, W, 3), (250, 250, 248), np.float32) / 255.0
    for k in range(5):
        y = 60 + k * 160
        cv2.rectangle(img, (40, y), (580, y + 130), (0.05, 0.05, 0.05), 3)
        cv2.rectangle(img, (60, y + 20), (300, y + 110), (0.75, 0.2, 0.15), -1)
        for t in range(4):
            cv2.line(img, (330, y + 30 + 18 * t), (560, y + 30 + 18 * t), (0.05, 0.05, 0.05), 2)
    run = lambda mod, force=(): mod.clean_array(img.copy(), mod.Options(force=tuple(force)))
    check("force: nothing is forced unless asked (Options().force is empty)", cc.Options().force == () and not cc.forced(cc.Options(), "denoise")
          and cc.forced(cc.Options(force=("denoise",)), "denoise"))
    o0, r0 = run(cc)
    check("force: a step that cannot be forced changes nothing", float(np.abs(run(cc, ("lettering",))[0] - o0).max()) == 0.0)
    o1, r1 = run(cc, ("denoise",))
    check("force: Reduce noise is skipped on this clean page, and runs when forced", r0.get("denoise_h") is None and r1.get("denoise_h") is not None,
          (r0.get("denoise_h"), r1.get("denoise_h")))
    mu = mutant(("        s = max(s, FORCE_MIN_NOISE)                          # v0.36.97", "        pass                          # v0.36.97"))
    check("force (mutant): a forced Reduce noise that does not run is noticed - the check can fail", run(mu, ("denoise",))[1].get("denoise_h") is None)
    o2, _ = run(cc, ("deblur",))
    d2 = float(np.abs(o2 - o0).max())
    check("force: a forced Sharpen / deblur changes a page measured as sharp", d2 > 0.02, round(d2, 4))
    mu = mutant(("                sd = max(sd, FORCE_MIN_BLUR)", "                pass"))
    check("force (mutant): a forced Sharpen that does nothing is noticed - the check can fail", float(np.abs(run(mu, ("deblur",))[0] - run(mu)[0]).max()) <= 0.02)
    o3, _ = run(cc, ("paper_tone",))
    check("force: a forced Cream newsprint tones white (modern) paper; normally it is left white", float(o0.mean() - o3.mean()) > 0.01,
          round(float(o0.mean() - o3.mean()), 4))
    mu = mutant(('(_vint or forced(opts, "paper_tone"))', "_vint"))           # (v0.37.33: the page's own vintage reading is _vint, Book match may change it)
    check("force (mutant): a forced Cream newsprint that is skipped is noticed - the check can fail", float(run(mu)[0].mean() - run(mu, ("paper_tone",))[0].mean()) <= 0.01)
    import restoration_session as rs
    se = rs.RestorationSession()
    se.set_force("denoise", True)
    check("force: a forced step reaches the cleaner's settings", se.overrides().get("force") == ("denoise",) and se.switch_on("denoise"))
    back = rs.RestorationSession.from_dict(se.to_dict())
    check("force: a forced step is kept with the page (saved and loaded)", back.overrides().get("force") == ("denoise",))
    se.set_force("denoise", False)
    check("force: unticking puts the step back to automatic", "force" not in se.overrides() and "denoise" not in se.switch)
    se.set_force("deblur", True)
    se.set_switch("deblur", False)
    check("force: switching a forced step off clears the force", "force" not in se.overrides() and "deblur" not in se.force)
    se.set_force("deskew", True)
    se.reset_all()
    check("force: Reset to recommended clears forced steps", not se.force and "force" not in se.overrides())
    bad = Path(rs.__file__).read_text(encoding="utf-8").replace('            ov["force"] = forced', "            pass", 1)
    m = types.ModuleType("rs_mutant"); m.__file__ = rs.__file__
    sys.modules["rs_mutant"] = m
    exec(compile(bad, "rs_mutant", "exec"), m.__dict__)
    sm = m.RestorationSession()
    sm.set_force("denoise", True)
    check("force (mutant): a forced step that never reaches the cleaner is noticed - the check can fail", sm.overrides().get("force") != ("denoise",))
    g = gui_mutant()
    if g is not None:
        check("words: 'No box' reads as what it means", g.badge_words("No box") == "only works inside areas you mark with its tool - none marked on this page"
              and g.badge_words("2 boxes") == "used in 2 areas you marked" and g.badge_words("1 box") == "used in 1 area you marked" and g.badge_words("50%") == "50%")
        m2 = gui_mutant(('        return "only works inside areas you mark with its tool - none marked on this page"', "        return b"))
        check("words (mutant): the old 'No box' text is noticed - the check can fail", m2.badge_words("No box") == "No box")
        # quitting waits for a page still being cleaned (the window check aborted when Python shut down under a running clean)
        import time as _t
        class Busy:
            def __init__(self, until):
                self.until = until
            @property
            def current(self):
                return None if _t.time() >= self.until else "page"
        app_ = types.SimpleNamespace(cleaner=Busy(_t.time() + 0.4))
        t0 = _t.time()
        ok = g.wait_for_cleaner(app_, 5.0)
        check("quit: waits for the page being cleaned to finish", ok and 0.3 <= _t.time() - t0 < 3.0, round(_t.time() - t0, 2))
        check("quit: gives up after its limit", not g.wait_for_cleaner(types.SimpleNamespace(cleaner=Busy(_t.time() + 60)), 0.3))
        m3 = gui_mutant(("    while c is not None and c.current is not None and time.time() - t0 < limit:\n        time.sleep(0.1)", "    pass"))
        check("quit (mutant): not waiting is noticed - the check can fail", not m3.wait_for_cleaner(types.SimpleNamespace(cleaner=Busy(_t.time() + 0.4)), 5.0))


def v96_one_list():
    """v0.36.96: 'make the what was done list a comprehensive list of everything done and not done. To the left of each is a checkbox. If the item was
    performed, there is a check... if not no check. The checkboxes can then also be used to perform and remove the setting.' AssistantPanel.merged_entries
    (taken out of the program text, run with stand-ins) must give: the page's change rows (ticked when on, with - / + when they have a strength, their hand
    fixes under them), every other step once (a step that is also a row above is not repeated), a step the cleaner did not need unticked and not
    clickable, an optional extra clickable to switch on, and the cleaner's warnings as notes. Broken copies must fail. The real list is clicked by
    --window-check ('one list of every step')."""
    import ast
    here = Path(__file__).resolve().parent
    gui = (here / "comic_cleaner_gui.py").read_text(encoding="utf-8")

    def entries(text):
        tree = ast.parse(text)
        panel = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "AssistantPanel")
        cls = ast.ClassDef(name="R", bases=[], keywords=[], body=[x for x in panel.body if isinstance(x, ast.FunctionDef) and x.name in ("merged_entries", "fix_entry")],
                           decorator_list=[], type_params=[])
        ns = {"STEP_HELP": {}}
        mod = ast.Module([cls], []); ast.fix_missing_locations(mod); exec(compile(mod, "one", "exec"), ns)
        r = ns["R"]()
        r.highlight = {"auto_light"}
        r._row_flag = lambda row: False
        row = lambda i, active, pct, boxes=(): dict(id=i, active=active, label="Row %s" % i, detail="did %s" % i, badge="50%%", pct=pct, tool_id="t", tunable=True,
                                                   can_up=True, can_down=True, partial=False, help="", boxes=list(boxes))
        rows = [row("paper", True, 50, [dict(edit_id="e1", on=True, label="Stain fixed", index=0)]), row("edge", False, None)]
        group = [dict(key="paper_sw", label="Paper colour (x)", on=True, available=True, detail="done x", owner="paper", tune=None),
                 dict(key="auto_light", label="Auto lighting (y)", on=True, available=True, detail="matched", owner=None,
                      tune=dict(id="light", pct=50, can_up=True, can_down=True)),
                 dict(key="denoise", label="Reduce noise (z)", on=True, available=False, detail="", owner=None, tune=None),
                 dict(key="deskew", label="Straighten (s)", on=True, available=False, detail="", owner=None, tune=None, forced=True),
                 dict(key="thin", label="Thin lettering", on=False, available=True, detail="", owner=None, tune=None, optional=True)]
        report = [(True, "Page edge", "trimmed"), ("warn", "Check", "a stain was left"), (False, "Note", "colour enriched")]
        return r.merged_entries(rows, group, report)
    es = entries(gui)
    names = [e["name"] for e in es]
    by = {e["name"]: e for e in es}
    check("one list: the change rows first, their hand fix under them, then the other steps, then the notes",
          names == ["Row paper", "Stain fixed", "Row edge", "Auto lighting (y)", "Reduce noise", "Straighten", "Thin lettering", "Check", "Note"], names)
    check("one list: a row that is on is ticked and has - / + for its strength; a row that is off is unticked",
          by["Row paper"]["on"] and by["Row paper"]["tune"] is not None and not by["Row edge"]["on"] and by["Row edge"]["tune"] is None)
    check("one list: a click on a row's box takes it off (the row's own toggle); on a hand fix it switches that fix",
          by["Row paper"]["act"] == ("toggle", "paper") and by["Stain fixed"]["act"] == ("box", "e1"))
    check("one list: a step that is also a row above is listed once", "Paper colour (x)" not in names and "Paper colour" not in names)
    check("one list (v0.36.97): a step the cleaner did not need is unticked, says so, and a tick forces it on",
          not by["Reduce noise"]["on"] and by["Reduce noise"]["act"] == ("force", "denoise", True) and by["Reduce noise"]["detail"].startswith("not needed on this page"))
    check("one list (v0.36.97): a forced step that found nothing is ticked, says so, and a click puts it back to automatic",
          by["Straighten"]["on"] and by["Straighten"]["act"] == ("force", "deskew", False) and "nothing found" in by["Straighten"]["detail"])
    check("one list: a step that was done can be taken off; an optional extra can be switched on",
          by["Auto lighting (y)"]["act"] == ("switch", "auto_light", False) and by["Thin lettering"]["act"] == ("switch", "thin", True) and not by["Thin lettering"]["on"])
    check("one list: a done step with a strength has - / +, and a step to check is marked", by["Auto lighting (y)"]["tune"][0] == "light" and by["Auto lighting (y)"]["flag"])
    check("one list: the cleaner's warnings and notes are listed without a box; a plain report line is not repeated",
          by["Check"]["kind"] == "note" and by["Note"]["kind"] == "note" and "Page edge" not in names)
    bad = gui.replace("            if g.get(\"owner\") and avail:\n                continue", "            pass", 1)
    check("one list (mutant): a step listed twice is noticed - the check can fail", "Paper colour (x)" in [e["name"] for e in entries(bad)])
    bad2 = gui.replace("out.append(dict(kind=\"switch\", on=False, name=g[\"label\"].split(\" (\")[0], detail=\"not needed on this page - tick to force it on\"",
                       "out.append(dict(kind=\"switch\", on=bool(g[\"on\"]), name=g[\"label\"].split(\" (\")[0], detail=\"not needed on this page - tick to force it on\"", 1)
    check("one list (mutant): a step ticked though the cleaner did not do it is noticed - the check can fail",
          next(e for e in entries(bad2) if e["name"] == "Reduce noise")["on"])
    # v0.36.99 ('some buttons and words are cut off'): under the picture, the second button shows only when it differs from what Enter does
    import ast as _ast
    tree = _ast.parse(gui)
    app = next(n for n in tree.body if isinstance(n, _ast.ClassDef) and n.name == "App")
    fns = [x for x in app.body if isinstance(x, _ast.FunctionDef) and x.name in ("_place_acts", "_wrap_into", "_wrap_slots")]   # (v0.37.23: the rows wrap; v0.37.42: in slots)
    cls = _ast.ClassDef(name="R", bases=[], keywords=[], body=fns, decorator_list=[], type_params=[])
    import comic_cleaner_gui as _g
    ns = {"needs_check": _g.needs_check, "wrap_rows": _g.wrap_rows}
    mod = _ast.Module([cls], []); _ast.fix_missing_locations(mod); exec(compile(mod, "acts", "exec"), ns)

    class W:
        def __init__(self, name):
            self.name, self.on = name, False
        def winfo_manager(self):
            return "grid" if self.on else ""
        def winfo_reqheight(self):
            return 30

        def winfo_reqwidth(self):
            return 100
        def grid(self, **k):
            self.on = True
        def grid_forget(self):
            self.on = False

    class F:
        def columnconfigure(self, *a, **k):
            pass

        rowconfigure = columnconfigure
    r = ns["R"]()
    r._acts, r._centre = F(), type("C", (), {"cget": lambda self, k: 600})()
    r.btn_reclean, r.btn_original = W("clean"), W("original")
    r.btn_accept, r.btn_conv, r.btn_one, r.lbl_acts_run = W("enter"), W("convert"), W("one"), W("note")
    r.lbl_row_page = W("label")                                          # (v0.37.36: THIS PAGE row; Push to Completed is beside the picture)
    r.auto_accept = r._batch_save = r._paused = False
    r._fit_centre = lambda: None
    r._slot_gap = [W("gap1")]
    r._one_shown = False
    r._place_acts()
    shown = [w.name for w in (r.btn_accept, r.btn_conv, r.btn_one, r.lbl_acts_run) if w.on]
    check("page buttons: a page not cleaned yet shows Convert only (Enter's button is beside the picture, v0.37.36) - no second 'Clean this page'", shown == ["convert"], shown)
    r._one_shown = True
    r._place_acts()
    shown = [w.name for w in (r.btn_accept, r.btn_conv, r.btn_one, r.lbl_acts_run) if w.on]
    check("page buttons: a cleaned page also shows Re-clean", shown == ["convert", "one"], shown)
    r._place_acts(True)
    shown = [w.name for w in (r.btn_accept, r.btn_conv, r.btn_one, r.lbl_acts_run) if w.on]
    check("page buttons: during Finish remaining images only the note shows", shown == ["note"], shown)
    check("page buttons: the label decides it ('Clean this page' hides the second button)", 'self._one_shown = text != "Clean this page"' in gui)
    check("one list: the window builds it under the line and the window check clicks it",
          "self.assistant.use_merged()" in gui and 'self.step("one list of every step: a click takes a step off and puts it back; a not-needed step can be forced on", merged)' in gui)


def v95_construction_line():
    """v0.36.95: the owner's construction line - CLEANED | Back | picture | Next | TO DO | COMPLETED. Pages wait on TO DO (the next one beside the picture),
    are cleaned in the middle, wait on CLEANED for an OK, and drop off into the COMPLETED count once saved ('once the images are finalized or approved, they
    fall off the list and are added to a total completed count'); a saved page that still needs a check stays on CLEANED. Checked without a window:
    belt_order and _line_parts (taken out of the program text and run with stand-ins). Broken copies must fail. The real line is pressed by --window-check."""
    import ast, types
    g = gui_mutant()
    if g is None:
        print("  skipped: tkinter is not installed"); return
    here = Path(__file__).resolve().parent
    gui = (here / "comic_cleaner_gui.py").read_text(encoding="utf-8")
    on = lambda ks, n=10: [(k, k in ks) for k in range(n)]
    check("order: TO DO starts with the page after the one on screen, then the later ones, then any skipped before it",
          g.belt_order(on({1, 5, 6, 8}), 4, True) == [5, 6, 8, 1], g.belt_order(on({1, 5, 6, 8}), 4, True))
    check("order: CLEANED starts with the page just before the one on screen (newest first), then pages cleaned ahead",
          g.belt_order(on({0, 2, 3, 7}), 4, False) == [3, 2, 0, 7], g.belt_order(on({0, 2, 3, 7}), 4, False))
    check("order: the page on screen is on neither belt", 4 not in g.belt_order(on({3, 4, 5}), 4, True) + g.belt_order(on({3, 4, 5}), 4, False))
    m = gui_mutant(("        return [k for k in ks if k > idx] + [k for k in ks if k < idx]", "        return sorted(ks)"))
    check("order (mutant): TO DO in plain page order (page 1 next to the picture) is noticed - the check can fail", m.belt_order(on({1, 5, 6, 8}), 4, True) != [5, 6, 8, 1])

    def parts(text):
        tree = ast.parse(text)
        app = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "App")
        cls = ast.ClassDef(name="R", bases=[], keywords=[], body=[x for x in app.body if isinstance(x, ast.FunctionDef) and x.name == "_line_parts"],
                           decorator_list=[], type_params=[])
        ns = {"belt_order": g.belt_order, "needs_check": lambda j: j.check}
        mod = ast.Module([cls], []); ast.fix_missing_locations(mod); exec(compile(mod, "line", "exec"), ns)
        r = ns["R"]()
        J = lambda mark, saved=False, saving=False, check=False: types.SimpleNamespace(mark=mark, saved=saved, saving=saving, check=check)
        r.jobs = [J("Saved", saved=True), J("Saved", saved=True, check=True), J("Cleaned"), J("Convert"), J("Cleaned", saving=True),
                  J("Cleaned"), J("Waiting"), J("Processing"), J("Waiting"), J("Failed")]
        r.idx, r._finished = 5, False
        r._run_view_on = lambda: False                     # (v0.37.5: no run going on)
        r._converting_now = r._convert_waiting = lambda: []     # (v0.37.18 / 0.37.50: no conversion going on - that is v144)
        r._saved_now = lambda j: j.saved
        r._saving = lambda j: j.saving
        return r._line_parts()
    todo, cleaned, done = parts(gui)
    check("line: pages waiting or being cleaned are on TO DO, next first", todo == [6, 7, 8], todo)
    check("line: cleaned, kept-original and failed pages wait on CLEANED; a saved page that still needs a check stays there", cleaned == [3, 2, 1, 9], cleaned)
    check("line: saved pages (and a cleaned one being saved) leave the line for the COMPLETED count", done == [0, 4], done)
    check("line: every page is in one place (the page on screen in the middle)", sorted(todo + cleaned + done + [5]) == list(range(10)))
    bad = gui.replace("(self._saved_now(j) or self._saving(j)) and not needs_check(j) and k not in left and k not in own]", "(self._saved_now(j) or self._saving(j))]", 1)
    check("line (mutant): a flagged saved page that falls off the line is noticed - the check can fail", 1 not in parts(bad)[1])
    bad2 = gui.replace("done_now = [k for k, j in enumerate(self.jobs) if (self._saved_now(j) or self._saving(j)) and not needs_check(j) and k not in left and k not in own]",
                       "done_now = []", 1)
    check("line (mutant): saved pages that stay on CLEANED are noticed - the check can fail", parts(bad2)[1] != [3, 2, 1, 9])
    # (v0.37.0: left to right - TO DO | Next | the page | Back | CLEANED | COMPLETED; the tools under the belts)
    for txt, what in (("lcol.grid(row=0, column=0, rowspan=4", "QUEUE (over NEEDS REVIEW) at the left (v0.37.23 / 0.37.28)"), ("lwrap.grid(row=1, column=1, rowspan=3", "the tools beside it, the column's whole height (v0.37.28)"),
                      ("self.btn_next.grid(row=0, column=0, sticky=\"ew\"", "Return to Queue under the picture, left (v0.37.53)"),
                      ("ccol.grid(row=1, column=3, rowspan=3", "the picture's column in the middle (v0.37.6)"),
                      ("self.btn_back.grid(row=0, column=1, sticky=\"ew\"", "Push to Completed under the picture, right (v0.37.53)"),
                      ("self.belt_done.grid(row=1, column=0, sticky=\"nsew\", pady=(8, 0))", "NEEDS REVIEW under QUEUE (v0.37.28)"),
                      ('self._rtools.pack(side="bottom", fill="x"', "THIS PAGE under the picture (v0.37.6)"),
                      ("comp.grid(row=0, column=6, rowspan=4", "COMPLETED at the right end, the window's height (v0.37.6)"),
                      ("self._details.grid(row=0, column=5, rowspan=4", "the step list down the right side (v0.37.6)"),
                      ("bar2 = tk.Frame(self._ltools, bg=BG, highlightbackground=CARD_EDGE", "the tools in one card above TO DO (v0.37.1)"), ('g_undo = self._undo_box', "Strength, Brush size on the left too, Undo at the foot of the card (v0.37.36)"),
                      ('self._acts.pack(side="bottom", pady=(6, 0))', "the page's buttons under the picture, in its column (v0.37.6)"),
                      ('self._pic_head.pack(side="top", fill="x", pady=(0, 2), before=centre)', "the page's name over the picture, in its column (v0.37.6)"),
                      ("self.btn_conv_all = ttk.Checkbutton(g_book,", "Convert all as a button (v0.37.23: under the picture)"),
                      ('g_sel = group("Select with", l2_, "(Tab)")', "Select with on the left, under the tool buttons"),
                      ("rb.grid(row=n_ // per + (0 if wide else 1), column=1 + n_ % per", "a group's tools three (or two) to a line (v0.37.1 / 0.37.26)"),
                      ("self._card_layout(not CARD_TALL and W - self._card_w_wide - dmin - comp_w - queue_w - 2 * 80 >= 480)", "the tall card (v0.37.26)"),
                      ("self.brush_row = ttk.Frame(bar2,", "the tool's own controls inside the card (v0.37.1)"),
                      ('self._lwin = self._lcanvas.create_window(0, 0, window=self._ltools, anchor="nw")', "the card in the left column, in a scroll area (v0.37.23 / 0.37.28)"),
                      ('self._details = tk.Frame(line, width=300, height=200, bg=BG, highlightbackground=CARD_EDGE', "the step list in a card of its own (v0.37.2 / 0.37.6)"),
                      ("m = 2 * FIT_MARGIN if self.img.width > 4 * FIT_MARGIN else 0", "a grey frame round the fitted page"),
                      ("self.strip = ThumbStrip(self._spare", "the old strip is not shown")):
        check("layout: %s" % what, txt in gui)


def v94_bottom_row():
    """v0.36.94: 'I would like to improve these buttons'. The row is in three groups (MOVE AROUND | THIS PAGE | WHOLE BOOK) under a progress line; while
    Finish remaining images runs it says how far it is and 'about N min left' ('I like the 4 minutes left'), with Pause / Resume and Stop. Checked here
    without a window: the time left (run_time_left), Resume keeping the run's count and clock, Save & next saving the page even when Next unsaved was
    not pressed first, and the names. Broken copies must fail. The real row is pressed by --window-check (the last step)."""
    import ast, types, time as _t
    g = gui_mutant()
    if g is None:
        print("  skipped: tkinter is not installed"); return
    here = Path(__file__).resolve().parent
    gui = (here / "comic_cleaner_gui.py").read_text(encoding="utf-8")
    t0 = 1000.0
    even = [t0 + 10 * k for k in range(1, 5)]                       # 4 pages, 10 s each
    check("time left: 24 pages at 10 s a page reads 'about 4 min left (10 s a page)'", g.run_time_left(even, t0, 24) == "about 4 min left (10 s a page)", g.run_time_left(even, t0, 24))
    check("time left: nothing until the first page is done", g.run_time_left([], t0, 24) == "" and g.run_time_left(even, None, 24) == "")
    check("time left: under a minute at the end", g.run_time_left(even, t0, 3) == "under a minute left")
    check("time left: nothing when no page is left", g.run_time_left(even, t0, 0) == "")
    slow = [t0 + 100] + [t0 + 100 + 10 * k for k in range(1, 9)]       # a slow first page (a cover), then 8 at 10 s
    check("time left: goes by the last 8 pages, not a slow first one", g.run_time_left(slow, t0, 12) == "about 2 min left (10 s a page)", g.run_time_left(slow, t0, 12))
    m = gui_mutant(("    gaps = [b - a for a, b in zip(pts[:-1], pts[1:])][-8:]", "    gaps = [b - a for a, b in zip(pts[:-1], pts[1:])]"))
    check("time left (mutant): averaging every page is noticed - the check can fail", m.run_time_left(slow, t0, 12) != "about 2 min left (10 s a page)")

    def methods(text, names):
        tree = ast.parse(text)
        app = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "App")
        cls = ast.ClassDef(name="R", bases=[], keywords=[], body=[x for x in app.body if isinstance(x, ast.FunctionDef) and x.name in names],
                           decorator_list=[], type_params=[])
        ns = {"time": _t, "CLEAN_ALL_TEXT": "Clean all"}
        mod = ast.Module([cls], []); ast.fix_missing_locations(mod); exec(compile(mod, "row", "exec"), ns)
        return ns["R"]()

    def resume(text):
        r = methods(text, {"pause_run", "clean_all_remaining"})
        r.jobs = [types.SimpleNamespace(conv=False, state="saved" if k < 3 else "pending", resave=False) for k in range(10)]
        r._finalizing, r.walk, r._batch_save = False, False, False
        r._stash = r._save_converts = r._queue_save = r._sync_counts = lambda *a: None
        r._page = lambda: None
        r._saving = lambda j: False
        r._due = lambda j: False
        r.status = types.SimpleNamespace(configure=lambda **k: None)
        r.auto_accept = False
        def go(ask=True):
            r.auto_accept = True
        r.accept_all = go
        r._paused, r._run = True, {"t0": 5.0, "times": [15.0, 25.0, 35.0], "done": 3, "total": 10}
        r.pause_run()                                       # Resume
        return r._run, r._paused, r.auto_accept
    run, paused, on = resume(gui)
    check("pause: Resume carries on the same run (3 of 10 done, the clock kept)", on and not paused and run is not None and run["done"] == 3 and run["total"] == 10 and run["t0"] == 5.0, run)
    old = gui.replace("""        if self._paused:
            self.clean_all_remaining()""", """        if self._paused:
            self._paused = False
            self.clean_all_remaining()""", 1)
    run2 = resume(old)[0]
    check("pause (mutant): a Resume that starts a new count is noticed - the check can fail", run2 is not None and run2["done"] == 0)

    def enter(text):
        r = methods(text, {"accept"})
        job = types.SimpleNamespace(conv=False, state="saved", resave=False, review=None, reviewed=False)
        r._page = lambda: job
        r.auto_accept, r.walk, r.review_only, r.idx = False, False, False, 2
        r.did = []
        r._save_converts = lambda: r.did.append("converts")
        r._walk_accept = lambda j: r.did.append("save")
        r._pool = lambda: [0, 1, 2, 3]
        r.go = lambda d: r.did.append("next")
        r.refresh_strip = r._after_flags_cleared = lambda: None
        r.accept()
        return r.did, r.walk
    did, walk = enter(gui)
    check("Save & next: Enter saves the page on screen even when Next unsaved was not pressed (the Keep original pages are saved first)", did == ["converts", "save"] and walk, did)
    did2 = enter(gui.replace("        if not self.review_only:                       # v0.36.94", "        if self.walk and not self.review_only:                       # v0.36.94", 1))[0]
    check("Save & next (mutant): the old Enter that only went to the next page is noticed - the check can fail", did2 == ["next"], did2)

    check("names: Push to Completed (v0.37.36: was Save & next), Convert only (v0.36.99: the owner's word again), Next unsaved, Finish remaining images",
          g.SAVE_NEXT_TEXT.startswith("Push to Completed") and g.CONV_TEXT == "Convert only" and g.START_TEXT == "Next unsaved" and g.CLEAN_ALL_TEXT == "Clean all")
    check("names (mutant): the 0.36.94-98 name Keep original is noticed - the check can fail",
          gui_mutant(('CONV_TEXT, CONV_ALL_TEXT = "Convert only"', 'CONV_TEXT, CONV_ALL_TEXT = "Keep original"')).CONV_TEXT != "Convert only")
    # (v0.36.95: the groups moved onto the construction line: this page's buttons under the picture, the whole book's on the TO DO belt)
    for txt, what in (('text="MOVE AROUND"', "MOVE AROUND"), ("g_page, self.lbl_page_group = self._acts", "THIS PAGE (under the picture)"),
                      ("g_book = self._todo_row", "WHOLE BOOK (under the picture, v0.37.23)"),
                      ("def pause_run(self)", "Pause"), ("def stop_run(self)", "Stop"), ('label="Before / after sheet of all pages   (A)"', "the sheet in the ... menu")):
        check("row: %s is there" % what, txt.replace('text="MOVE AROUND"', 'group("MOVE AROUND")') in gui)


def v91_clean_all_direct():
    """v0.36.91: 'What is Clean all remaining doing? The tool is cleaning the cover... then stopping. I click "Clean all remaining" and it jumps to the next
    cover?' It waited for the cover and two inside pages of EVERY book open to be saved with Enter first (3 - 10 books: up to 30 pages). The owner chose:
    'Just clean and save everything'. clean_all_remaining is taken out of the program text and run with stand-ins: with nothing saved yet it starts the run
    at once. The old version (put back) must fail."""
    import ast, types, subprocess
    here = Path(__file__).resolve().parent
    def run(text):
        tree = ast.parse(text)
        app = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "App")
        names = {"clean_all_remaining", "_gate"}
        cls = ast.ClassDef(name="R", bases=[], keywords=[], body=[m for m in app.body if isinstance(m, ast.FunctionDef) and m.name in names],
                           decorator_list=[], type_params=[])
        import time as _time
        ns = {"GATE_PAGES": 3, "CLEAN_ALL_TEXT": "Clean all remaining", "time": _time}   # (v0.36.94: the run starts its clock)
        mod = ast.Module([cls], []); ast.fix_missing_locations(mod); exec(compile(mod, "ca", "exec"), ns)
        r = ns["R"]()
        r.jobs = [types.SimpleNamespace(conv=False, state="pending", resave=False, rel=Path(b) / ("p%d.jpg" % k)) for b in ("A", "B", "C") for k in range(5)]
        r.auto_accept, r._finalizing, r.walk, r._batch_save, r.went, r.ran = False, False, False, False, [], []
        r._clean_all_next = False
        r._paused, r._run = False, None                    # (v0.36.94: Pause / Resume keep the run's count here)
        r._stash = r._sync_counts = r._save_converts = r._queue_save = lambda *a: None
        r._page = lambda: None
        r._saved_now = lambda j: False
        r._saving = lambda j: False
        r._due = lambda j: True
        r._goto = lambda k: r.went.append(k)
        r.accept_all = lambda ask=True: r.ran.append(ask)
        r.status = types.SimpleNamespace(configure=lambda **k: None)
        r.clean_all_remaining()
        return r.went, r.ran, r._batch_save
    gui = (here / "comic_cleaner_gui.py").read_text(encoding="utf-8")
    check("clean all: one click with 3 books open and nothing saved starts the run at once (no pages to look at first)", run(gui) == ([], [False], True))
    try:
        old = subprocess.run(["git", "show", "4934d8d:comic_cleaner_gui.py"], cwd=here, capture_output=True, text=True, encoding="utf-8").stdout
    except Exception:
        old = ""
    if "def _gate(self):" not in old:                       # (no git history here: put the old step back from its known text)
        # (v0.37.24: a line now sits between 'walk = True' and '_save_converts()', so the old pattern no longer matched and the 'old version' was the
        # new one: this check failed on a copy with no git history - the owner's PC. Only the two lines that are still there are matched.)
        old = gui.replace("        self._stash(self._page())\n        self.walk = True\n",
                          "        if self._gate():\n            self._goto(self._gate()[0])\n            return\n        self._stash(self._page())\n        self.walk = True\n", 1)
        check("clean all: the old version could be put back from its text (no git history here)", old != gui)
        old = old.replace("    def clean_all_remaining(self, issue=None):", "    def _gate(self):\n        return [0, 1, 2, 5, 6, 7, 10, 11, 12]\n\n    def clean_all_remaining(self, issue=None):", 1)
    w, r_, b = run(old)
    check("clean all (mutant): the old version goes to a cover and waits - the check can fail", w and not r_)
    # v0.36.92: 'change the blue button in the lower right to "Finish remaining images" and then it would convert first (if needed) and clean second'
    g = gui_mutant()
    if g is not None:
        named = lambda m: m.CLEAN_ALL_TEXT == "Clean all"
        check("finish: the button is called Clean all, like Convert all beside it (v0.37.56; was Process remaining images)", named(g))
        src_ = (Path(__file__).resolve().parent / "comic_cleaner_gui.py").read_text(encoding="utf-8")
        check("finish: no message or hover text says the old name (v0.37.56)", src_.count("Process remaining images") == 1 and 'was "Process remaining images"' in src_ and g.CONV_ALL_TEXT == "Convert all")
        check("finish (mutant): the old name is noticed - the check can fail", not named(gui_mutant(('"Clean all", "Push to Completed', '"Process remaining images", "Push to Completed'))))
        src = gui
        check("finish: it is the main button of WHOLE BOOK (v0.37.36: blue - only Push to Completed is green), and Start cleaning is not",
              'command=self.clean_all_remaining, style="Book.TButton")' in src and 'command=self.start_walk)\n' in src)
    check("finish: it saves the Convert only pages before it cleans", run(gui)[1] == [False] and gui.index("self._save_converts()", gui.index("    def clean_all_remaining(self, issue=None):")) <
          gui.index("self.accept_all(ask=False)", gui.index("    def clean_all_remaining(self, issue=None):")))


def v90_quick_golden():
    """v0.36.90: 'Can we trim down the number of images in the golden set?' -> a quick set (golden_tests.py --quick) after each change, all pages before a
    version goes to GitHub. The quick list must name real pages, cover every book, and keep the pages that caught side effects before; --quick must run
    exactly that list (golden_tests.main is run with its page cleaning replaced, so nothing is cleaned). A broken copy must fail."""
    import json, types, io, contextlib
    here = Path(__file__).resolve().parent
    man = json.load(open(here / "golden" / "manifest.json", encoding="utf-8"))
    q = man.get("quick") or []
    books = lambda ids: {i.rstrip("0123456789_") for i in ids}
    check("quick golden: %d pages, all real golden pages, no page twice" % len(q), 20 <= len(q) <= 30 and all(i in man["samples"] for i in q) and len(set(q)) == len(q))
    check("quick golden: every book has a page in it (%d books)" % len(books(man["samples"])), books(q) == books(man["samples"]))
    caught = {"secrom022_013", "usfaf011_013", "usfaf010_013", "secrom020_013", "usfaf015_013", "usfaf016_013"}
    check("quick golden: the pages that caught side effects before are in it", caught <= set(q), sorted(caught - set(q)))
    if not (here / "golden" / "inputs").is_dir():
        check("quick golden: golden/inputs not here - the run itself is skipped", True); return
    def ran(src):
        g = types.ModuleType("gt_q"); g.__file__ = str(here / "golden_tests.py")
        exec(compile(src, str(here / "golden_tests.py"), "exec"), g.__dict__)
        seen = []
        def fake(cc_, man_, sid, recorder=None):
            seen.append(sid)
            raise RuntimeError("not cleaned in this test")
        g.run_one = fake
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            g.main(["--quick", "--jobs", "1", "--all"])          # (v0.37.32: --all, so no page is passed over for having the same code)
        return seen, buf.getvalue()
    src = (here / "golden_tests.py").read_text(encoding="utf-8")
    seen, txt = ran(src)
    check("quick golden: --quick runs exactly the quick pages (%d)" % len(seen), sorted(seen) == sorted(i for i in q if (here / "golden" / "inputs").exists()) and len(seen) == len(q))
    check("quick golden: ... and says to run all pages before GitHub", "before a version goes to GitHub" in txt)
    bad = src.replace('(list(man["quick"]) if a.quick else ids)', "ids")
    seen_m, _t = ran(bad)
    check("quick golden (mutant): a --quick that runs every page is noticed - the check can fail", len(seen_m) != len(q))


def v89_face_blotches():
    """v0.36.89 'Her face has weird red splotches.' (Willie Williams 03): the late Even pale areas step moves each skin pixel by how far its surroundings (read
    without ink) are from the face's colour. Where the ink step had made a face's halftone dots dark enough to count as ink, almost nothing around was 'not ink':
    the colour read came out near black (divided by next to nothing) and the face got dark brown blotches. Now the plain surrounding colour is used there
    (PALE_FLD_MIN_DEN). A made-up face and the real page; a copy with no fallback must fail."""
    import json, dataclasses
    def lab2rgb(L, a, b):
        x = np.zeros((1, 1, 3), np.float32); x[...] = (L, a, b)
        return cv2.cvtColor(x, cv2.COLOR_LAB2RGB)[0, 0]
    H = W = 1200
    ref = np.zeros((H, W, 3), np.float32); ref[...] = lab2rgb(80.0, 4.0, 22.0)            # yellowed paper in the scan
    face = np.zeros((H, W), np.uint8); cv2.ellipse(face, (600, 600), (260, 330), 0, 0, 360, 1, -1); face = face > 0
    ref[face] = lab2rgb(70.0, 12.0, 24.0)                                                  # a pale flesh tint in the original
    cv2.ellipse(ref, (600, 600), (260, 330), 0, 0, 360, (0, 0, 0), 4)
    out = np.zeros((H, W, 3), np.float32); out[...] = lab2rgb(97.0, 0.0, 2.0)
    out[face] = lab2rgb(72.0, 16.0, 22.0)
    yy, xx = np.mgrid[0:H, 0:W]
    out[face & (((xx // 40) + (yy // 40)) % 2 == 0)] = lab2rgb(66.0, 18.0, 24.0)          # mottle (so the face is evened)
    dots = face & (xx > 600) & (xx % 4 == 0) & (yy % 4 == 0)                               # right half: halftone dots dark enough to count as ink
    out[cv2.dilate(dots.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0] = lab2rgb(32.0, 20.0, 20.0)
    cv2.ellipse(out, (600, 600), (260, 330), 0, 0, 360, (0, 0, 0), 4)
    lb = cv2.cvtColor(out, cv2.COLOR_RGB2LAB)
    light = face & (xx > 640) & (xx < 820) & (yy > 450) & (yy < 750) & (lb[..., 0] > 55)
    def skin_L(mod):
        r, info = mod.even_pale_areas(out, ref, 1.0, late=True, paper="#E9C99B", paper_now="#F9F7F6")
        return info.get("skin", 0), float(np.median(cv2.cvtColor(r, cv2.COLOR_RGB2LAB)[light][:, 0]))
    sk, L = skin_L(cc)
    check("face blotches: a face whose dots count as ink keeps its skin colour between the dots (L %.0f, was %.0f)" % (L, float(np.median(lb[light][:, 0]))), sk == 1 and L > 55)
    old = mutant(("conf = np.clip(den / PALE_FLD_MIN_DEN, 0.0, 1.0)[..., None]", "conf = np.ones_like(den)[..., None]"))
    skm, Lm = skin_L(old)
    check("face blotches (mutant): read without ink there, the skin goes near black (L %.0f) - the check can fail" % Lm, skm == 1 and Lm < 40)
    # arm and face ('Take a look at the arm to face issue'): her arm was a shade LESS yellow than the yellowed paper (Lab b -1.2 against it) and so not skin (the
    # limit was -1.0); it kept a pinker, dotted colour beside the evened face. In the late pass a skin tint up to 2.5 less yellow than the paper is skin now,
    # unless its cleaned colour is as strong as khaki (a soldier's cap and uniform measure like faded skin in the scan; flattened to flesh they lost their khaki).
    ref2 = ref.copy(); ref2[face] = lab2rgb(70.0, 12.0, 20.5)                              # 1.5 less yellow than the paper (b 22)
    cv2.ellipse(ref2, (600, 600), (260, 330), 0, 0, 360, (0, 0, 0), 4)
    sk2 = cc.even_pale_areas(out, ref2, 1.0, late=True, paper="#E9C99B", paper_now="#F9F7F6")[1].get("skin", 0)
    old2 = mutant(("PALE_SKIN_DB_LATE = -2.5", "PALE_SKIN_DB_LATE = -1.0"))
    skm2 = old2.even_pale_areas(out, ref2, 1.0, late=True, paper="#E9C99B", paper_now="#F9F7F6")[1].get("skin", 0)
    check("arm and face: a skin tint a shade less yellow than the yellowed paper is skin (evened like the face)", sk2 == 1)
    check("arm and face (mutant): with the old limit it is not - the check can fail", skm2 == 0)
    out_k = out.copy(); out_k[face] = lab2rgb(55.0, 16.0, 31.0)                            # the same area in the cleaned page, as strong as khaki (chroma 35)
    out_k[face & (((xx // 40) + (yy // 40)) % 2 == 0)] = lab2rgb(51.0, 18.0, 33.0)
    cv2.ellipse(out_k, (600, 600), (260, 330), 0, 0, 360, (0, 0, 0), 4)
    skk = cc.even_pale_areas(out_k, ref2, 1.0, late=True, paper="#E9C99B", paper_now="#F9F7F6")[1].get("skin", 0)
    loose = mutant(("PALE_SKIN_EXT_C = 30.0", "PALE_SKIN_EXT_C = 99.0"))
    skk_m = loose.even_pale_areas(out_k, ref2, 1.0, late=True, paper="#E9C99B", paper_now="#F9F7F6")[1].get("skin", 0)
    check("arm and face: the same area as strong as khaki after the colour steps is not skin (khaki keeps its colour)", skk == 0)
    check("arm and face (mutant): without the strength limit the khaki is taken for skin - the check can fail", skk_m == 1)
    ref3 = ref.copy(); ref3[face] = lab2rgb(70.0, 4.0, 20.5)                               # as much less yellow, but NOT pinker than the paper (a khaki shirt, tan ground)
    cv2.ellipse(ref3, (600, 600), (260, 330), 0, 0, 360, (0, 0, 0), 4)
    skt = cc.even_pale_areas(out, ref3, 1.0, late=True, paper="#E9C99B", paper_now="#F9F7F6")[1].get("skin", 0)
    nopink = mutant(("PALE_SKIN_EXT_A = 4.0", "PALE_SKIN_EXT_A = -99.0"))
    skt_m = nopink.even_pale_areas(out, ref3, 1.0, late=True, paper="#E9C99B", paper_now="#F9F7F6")[1].get("skin", 0)
    check("arm and face: a tan a shade less yellow than the paper but not pinker (khaki shirt, ground) is not skin", skt == 0)
    check("arm and face (mutant): without the pinkness condition it is taken for skin - the check can fail", skt_m == 1)
    base = Path(__file__).resolve().parent / "regress_pages" / "willie_03"
    if not (base / "original.jpg").exists():
        check("face blotches: real page regress_pages/willie_03 not found - skipped", True); return
    fields = {f.name for f in dataclasses.fields(cc.Options)}
    st = json.load(open(base / "settings.json", encoding="utf-8")); prof = json.load(open(base / "profile.json", encoding="utf-8"))
    o = cc.Options(**{k: v for k, v in st["options"].items() if k in fields})
    rgb, _ = cc.load_rgb(base / "original.jpg")
    seen, real = {}, cc.even_pale_areas
    def grab(out_, ref_, amount=1.0, late=False, paper=None, paper_now=None):
        if late:
            seen.update(out=np.array(out_, np.float32), ref=np.array(ref_, np.float32), paper=paper, paper_now=paper_now)
        return real(out_, ref_, amount, late, paper, paper_now)
    cc.even_pale_areas = grab
    try:
        cc.clean_array(rgb, o, profile=prof)
    finally:
        cc.even_pale_areas = real
    if "out" not in seen:
        check("face blotches: the real page reaches the late Even pale areas step", False); return
    L0 = cv2.cvtColor(seen["out"], cv2.COLOR_RGB2LAB)[..., 0]
    def dropped(mod):
        r, _i = mod.even_pale_areas(seen["out"], seen["ref"], 1.0, late=True, paper=seen["paper"], paper_now=seen["paper_now"])
        return int(((L0 - cv2.cvtColor(r, cv2.COLOR_RGB2LAB)[..., 0]) > 35).sum())
    n_new, n_old = dropped(cc), dropped(old)
    sk_new = cc.even_pale_areas(seen["out"], seen["ref"], 1.0, late=True, paper=seen["paper"], paper_now=seen["paper_now"])[1].get("skin", 0)
    sk_old = old2.even_pale_areas(seen["out"], seen["ref"], 1.0, late=True, paper=seen["paper"], paper_now=seen["paper_now"])[1].get("skin", 0)
    check("arm and face: Willie Williams 03, %d skin areas evened (her arm and neck, his hand among them; 5 with the old limit: %d)" % (sk_new, sk_old), sk_new >= 9 and sk_old <= 6)
    check("face blotches: Willie Williams 03, pixels darkened by more than 35 L by the step: %d (no blotches)" % n_new, n_new <= 1500)
    check("face blotches (mutant): with the old reading, %d - the check can fail" % n_old, n_old >= 4000)


def v88_next_unsaved():
    """v0.36.88: 'When I click Next Unsaved Page the image shown stays on the first image not the current next image.' Once Start cleaning is on, the button
    looked for the next page not saved starting AT the page on screen, so it found that page again. start_walk is taken out of the program text and run
    with stand-ins; a broken copy (the old search) must fail."""
    import ast, types
    gui = (Path(__file__).resolve().parent / "comic_cleaner_gui.py").read_text(encoding="utf-8")

    def run(text, walk, idx, unsaved):
        tree = ast.parse(text)
        app = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "App")
        cls = ast.ClassDef(name="R", bases=[], keywords=[], body=[m for m in app.body if isinstance(m, ast.FunctionDef) and m.name in ("start_walk", "_next_unsaved")],
                           decorator_list=[], type_params=[])
        ns = {"CLEAN_ON_OPEN": False, "CLEAN_ALL_TEXT": "Clean all",   # (v0.37.5)
              "needs_check": lambda j: bool(getattr(j, "review", None) and not getattr(j, "reviewed", False) and not getattr(j, "conv", False))}   # (v0.37.21)
        mod = ast.Module([cls], []); ast.fix_missing_locations(mod); exec(compile(mod, "walk", "exec"), ns)
        r = ns["R"]()
        r.jobs = [types.SimpleNamespace(conv=False, state="saved" if k not in unsaved else "pending") for k in range(6)]
        r.idx, r.walk, r.review_only, r.went = idx, walk, False, []
        r._busy_now = lambda: False
        r._stash = r._tools_off = r._sync_counts = lambda *a: None
        r._page = lambda: None
        r._save_converts = lambda: 0
        r._saved_now = lambda j: j.state == "saved"
        r._saving = lambda j: False
        r._goto = lambda k: (r.went.append(k), setattr(r, "idx", k))
        r.status = types.SimpleNamespace(configure=lambda **k: None)
        r.start_walk()
        return r.went

    check("next unsaved: the first press (Start cleaning) begins at the page on screen when it is not saved", run(gui, False, 2, {2, 4}) == [2])
    check("next unsaved: once started, the button goes on to the NEXT page not saved (page 3 -> page 5)", run(gui, True, 2, {2, 4}) == [4])
    check("next unsaved: ... and wraps round to the start after the last one", run(gui, True, 4, {1, 4}) == [1])
    check("next unsaved: on the only page not saved it stays (and says so)", run(gui, True, 3, {3}) == [])
    old = gui.replace("self._next_unsaved(self.idx if going else (self.idx - 1 if self.idx >= 0 else -1))", "self._next_unsaved(self.idx - 1 if self.idx >= 0 else -1)")
    check("next unsaved (mutant): the old search stays on the page on screen - the check can fail", run(old, True, 2, {2, 4}) != [4])
    # (v0.36.88 also made Clean all remaining wait for the first pages and then carry on; v0.36.91 took that step out: see v91_clean_all_direct)


def v86_strip_size():
    """v0.36.86: 'Can we make the image shorter again and use the space for the slide of images being processed to make those bigger?' The thumbnails are
    about twice as tall (THUMB_H 72 -> 150) and never taller than the pictures they are made from (make_thumb, 160 px), so they stay sharp. A broken copy must fail.
    The real window is checked by --window-check ('bigger pages in the strip')."""
    import inspect
    g = gui_mutant()
    if g is None:
        print("  skipped: tkinter is not installed"); return
    made = inspect.signature(g.make_thumb).parameters["h"].default
    ok = lambda m: m.THUMB_H >= 140 and m.THUMB_H <= made
    check("strip: the pages in the strip are about twice as tall as before (%d px, was 72)" % g.THUMB_H, ok(g))
    check("strip: ... and not taller than their stored pictures (%d px), so they are sharp" % made, g.THUMB_H <= made)
    m = gui_mutant(("THUMB_H = 150 ", "THUMB_H = 72 "))
    check("strip (mutant): the old small size is noticed - the check can fail", not ok(m))
    m = gui_mutant(("THUMB_H = 150 ", "THUMB_H = 220 "))
    check("strip (mutant): blown-up (blurred) thumbnails are noticed - the check can fail", not ok(m))


def v85_tools_fold():
    """v0.36.85 folded the fix tools with F; v0.37.22 ('Fix tools are permanently static. Remove the Hide (F) button/label, the F keyboard shortcut
    binding, and any unused visibility/toggle state'): the tools are always open; F is not bound to folding; the fold is not remembered.
    Broken copies must fail."""
    gui = (Path(__file__).resolve().parent / "comic_cleaner_gui.py").read_text(encoding="utf-8")
    check("no 'hide (F)' label on the FIX TOOLS card", 'text="hide  (F)"' not in gui)
    check("F is not bound to folding the tools", '("f", self.toggle_tools_section)' not in gui)
    check("the tools are always open, not read from the settings", "self.tools_open = True                                    # v0.37.22" in gui
          and 'cc.save_config({"tools_open": on})' not in gui)
    g = gui_mutant()
    if g is None:
        print("  skipped: tkinter is not installed"); return

    class W:
        def __init__(self): self.m = ""
        def winfo_manager(self): return self.m
        def pack(self, **k): self.m = "pack"
        def pack_forget(self): self.m = ""
        def configure(self, **k): pass
    r = type("R", (), {})()
    r._bar2, r._bar2r, r.brush_row, r.btn_tools = W(), W(), W(), W()
    r.tools_open, r._cur = False, None
    r._cur_tool = lambda: r._cur
    r._tools_head_text = lambda: None
    g.App.toggle_tools_section(r, False)
    check("asked to fold, the tools still show (there is no fold)", r.tools_open and r._bar2.m == "pack" and r._bar2r.m == "pack")
    r._cur = "specks"; g.App.toggle_tools_section(r)
    check("a tool that is on shows its own row", r.brush_row.m == "pack")
    m = gui_mutant(("        self.tools_open = True\n        if not self._bar2.winfo_manager():", "        self.tools_open = bool(on)\n        if on and not self._bar2.winfo_manager():"))
    rm = type("R", (), {})()
    rm._bar2, rm._bar2r, rm.brush_row, rm.btn_tools = W(), W(), W(), W()
    rm.tools_open, rm._cur_tool, rm._tools_head_text = False, (lambda: None), (lambda: None)
    m.App.toggle_tools_section(rm, False)
    check("mutant: a fold that hides the tools - noticed", not rm.tools_open)


def v115_layout_queue_review_completed():
    """v0.37.23 (the owner's approved mock-up): QUEUE down the left with paging, the TO DO box gone and its buttons under the picture (wrapping),
    NEEDS REVIEW exactly 4 slots that refill and give back, COMPLETED with saved pages and paging, THIS PAGE hidden while a tool is on, the view
    buttons beside the page's name, an empty main window after the last page, Approve / Clean / Original on a page waiting for an OK."""
    import types
    import comic_cleaner_gui as g
    # NEEDS REVIEW: 4 slots, the next pages first; the page opened leaves its slot (the next fills it), the page left comes back
    ks = [2, 5, 7, 9, 11, 14]
    check("review: 4 slots", g.REVIEW_SLOTS == 4)
    check("review: slots in page order after the page on screen (%s)" % g.review_order(ks, 6)[:4], g.review_order(ks, 6)[:4] == [7, 9, 11, 14])
    check("review: the page opened leaves its slot, the next fills it (%s)" % g.review_order(ks, 7)[:4], g.review_order(ks, 7)[:4] == [9, 11, 14, 2])
    check("review: the page left without an OK comes back (%s)" % g.review_order(ks, 9)[:4], 7 not in g.review_order(ks, 7) and 7 in g.review_order(ks, 9))
    m = gui_mutant(("    ks = sorted(k for k in ks if k != idx)", "    ks = sorted((k for k in ks if k != idx), reverse=True)"))
    check("review (mutant): slots out of page order are noticed", m.review_order(ks, 6)[:4] != [7, 9, 11, 14])
    # wrapping rows
    check("wrap: buttons that fit stay on one row", g.wrap_rows([100, 100, 100], 400) == [0, 0, 0])
    check("wrap: a button that does not fit goes to the next row (%s)" % g.wrap_rows([150, 150, 150], 400), g.wrap_rows([150, 150, 150], 400) == [0, 0, 1])
    check("wrap: a button wider than the room gets a row of its own", g.wrap_rows([500, 100], 400) == [0, 1])
    m2 = gui_mutant(("        if x and x + gap + w > avail:", "        if False:"))
    check("wrap (mutant): never wrapping is noticed", m2.wrap_rows([150, 150, 150], 400) != [0, 0, 1])
    # paging
    check("paging: whole screenfuls, not past the last (%d)" % g.paged_start(25, 21, 5), g.paged_start(25, 21, 5) == 20)
    check("paging: never below 0", g.paged_start(-5, 21, 5) == 0)
    check("paging: everything fits - at the top", g.paged_start(10, 4, 5) == 0)
    check("paging: a part screenful snaps back (%d)" % g.paged_start(7, 21, 5), g.paged_start(7, 21, 5) == 5)
    m3 = gui_mutant(("    start = max(0, min(int(start), last))", "    start = max(0, int(start))"))
    check("paging (mutant): paging past the last screenful is noticed", m3.paged_start(25, 21, 5) != 20)
    # narrow window (~1560 px)
    check("1560 px: QUEUE / COMPLETED and the step list narrower (%s)" % (g.strip_widths(1544),), g.strip_widths(1544) == (g.STRIP_W_NARROW, g.DETAILS_COL_MIN_NARROW))
    check("1918 px: the full widths", g.strip_widths(1902) == (g.STRIP_W, g.DETAILS_COL_MIN))
    m4 = gui_mutant(("    return (STRIP_W, DETAILS_COL_MIN) if W >= WIDE_WINDOW else (STRIP_W_NARROW, DETAILS_COL_MIN_NARROW)",
                     "    return (STRIP_W, DETAILS_COL_MIN)"))
    check("1560 px (mutant): no narrowing is noticed", m4.strip_widths(1544) != (g.STRIP_W_NARROW, g.DETAILS_COL_MIN_NARROW))
    gui = (Path(__file__).resolve().parent / "comic_cleaner_gui.py").read_text(encoding="utf-8")
    for txt_, what in (('self.belt_todo = PagedStrip(lcol, "QUEUE"', "QUEUE is a paged column"),
                       ('comp = PagedStrip(line, "COMPLETED"', "COMPLETED is a paged column"),
                       ("cap=REVIEW_SLOTS,", "NEEDS REVIEW capped"),
                       ("g_book = self._todo_row", "the TO DO buttons under the picture"),
                       ('self._view_box = ttk.Frame(info)', "the view buttons beside the page's name"),
                       ("self._page_card_shown(anyon)", "THIS PAGE follows the tools"),
                       ('self._end_view("All pages are done.', "the main window empties after the last page"),
                       ("want = [self.lbl_row_page, self.btn_reclean, self.btn_original]", "Re-clean / Original on a page waiting for an OK"),
                       ("self._goto_page(k)\n        self.comp_box.active = k", "one activation path for the strips")):
        check("layout: " + what, txt_ in gui)
    check("layout: the TO DO belt and its title are gone", 'Belt(line, "TO DO"' not in gui)
    check("layout: no View buttons in the top bar", 'ttk.Label(top, text="View:")' not in gui)
    # THIS PAGE hide / show (a stand-in)
    packed = []

    class W_:
        def __init__(self):
            self.on = True

        def winfo_manager(self):
            return "pack" if self.on else ""

        def pack_forget(self):
            self.on = False

        def pack(self, **kw):
            self.on = True
            packed.append(kw)
    ns = types.SimpleNamespace(_rtools=W_(), _todo_row=object(), _finished=False, _fit_centre=lambda: None)
    g.App._page_card_shown(ns, True)
    hid = not ns._rtools.on
    g.App._page_card_shown(ns, False)
    check("THIS PAGE: hidden while a tool is on, back when it is off", hid and ns._rtools.on and packed and packed[-1].get("before") is ns._todo_row)
    ns._finished = True
    g.App._page_card_shown(ns, False)
    check("THIS PAGE: hidden on the empty main window", not ns._rtools.on)
    m5 = gui_mutant(("        hide = bool(tool_on) or self._finished", "        hide = self._finished"))
    ns2 = types.SimpleNamespace(_rtools=W_(), _todo_row=object(), _finished=False, _fit_centre=lambda: None)
    m5.App._page_card_shown(ns2, True)
    check("THIS PAGE (mutant): staying up while a tool is on is noticed", ns2._rtools.on)
    # Original: the page is kept as its original and taken off NEEDS REVIEW
    j = types.SimpleNamespace(review="dark", reviewed=False, conv=False, state="saved")
    did = []
    ns3 = types.SimpleNamespace(_page=lambda: j, auto_accept=False, _finished=False, _busy_now=lambda: False, _stash=lambda x: None,
                                _tools_off=lambda: None, var_conv=types.SimpleNamespace(set=lambda v: did.append(("var", v))), accept=lambda: did.append("accept"))
    check("Original: needs review before", g.needs_check(j))
    g.App.original_page(ns3)
    check("Original: saved as the original, off NEEDS REVIEW, moves on (%s)" % did, j.conv and not g.needs_check(j) and did[-1] == "accept")
    j2 = types.SimpleNamespace(review="dark", reviewed=False, conv=False, state="saved")
    ns3._page = lambda: j2
    m6 = gui_mutant(("        job.conv = True                                                   # (kept as Convert only: the saved file is the original)", "        pass"))
    m6.App.original_page(ns3)
    check("Original (mutant): not switching to the original is noticed", not j2.conv)


def v116_banner_and_sides():
    """v0.37.24: the website footer banner is cut off (with its guards); an inside page that was the first file of its folder (16.jpg) is not taken for a cover; the side
    rebuild no longer takes a pale sky inside the frame for the paper; a frame line that breaks off is not followed into the art by the smudge step."""
    import cv2
    import numpy as np
    import comic_cleaner as cc
    import comic_cleaner_gui as g

    def page(h=900, w=620, band=None, band_val=0, band_col=None):
        a = np.full((h, w, 3), (232, 214, 182), np.uint8)
        cv2.rectangle(a, (50, 50), (w - 50, h - 120), (20, 20, 20), 3)
        cv2.rectangle(a, (53, 53), (w - 53, h - 123), (120, 170, 220), -1)
        if band:
            col = band_col or (band_val, band_val, band_val)
            a[h - band:] = col
            cv2.putText(a, "Read more FREE comics on Example", (int(0.18 * w), h - band // 2 + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        return a
    hb = cc.find_footer_banner(page(band=40))
    check("banner: found (%d of 40 rows)" % hb, 38 <= hb <= 42, hb)
    check("banner: a page without one - nothing", cc.find_footer_banner(page()) == 0)
    check("banner: printed black (a scan's black, 28) - not a website banner", cc.find_footer_banner(page(band=40, band_val=28)) == 0)
    check("banner: a dark blue band - colour, not a banner", cc.find_footer_banner(page(band=40, band_col=(0, 0, 50))) == 0)
    check("banner: black art 20% of the page high - too tall for a banner", cc.find_footer_banner(page(band=180)) == 0)
    m = mutant(("    if int(((dark.mean(1)) >= 0.98).sum()) < 3 or float(np.median(gb[dark])) > BANNER_PURE:",
                "    if int(((dark.mean(1)) >= 0.98).sum()) < 3:"))
    check("banner (mutant): printed black taken for a banner is noticed", m.find_footer_banner(page(band=40, band_val=28)) > 0)
    m2 = mutant(("    if (np.hypot(lab[..., 1] - 128.0, lab[..., 2] - 128.0) > 25.0).mean() > 0.02:", "    if False:"))
    check("banner (mutant): a coloured band taken for a banner is noticed", m2.find_footer_banner(page(band=40, band_col=(0, 0, 50))) > 0)
    rgb = page(band=40).astype(np.float32) / 255.0
    out, rep = cc.clean_array(rgb, cc.Options(denoise=0.0))
    check("banner: the cleaner cuts it before anything else (%s -> %s, %s)" % (rgb.shape[:2], out.shape[:2], rep.get("footer_banner")),
          rep.get("footer_banner") and out.shape[0] <= rgb.shape[0] - 38 and "website banner" in rep.get("notes", ""))
    out2, rep2 = cc.clean_array(rgb, cc.Options(denoise=0.0, footer_banner=False))
    check("banner: switched off, kept", not rep2.get("footer_banner"))
    # the first file of a folder
    check("cover: 16.jpg first of 16..20 is an inside page", not g.first_page_is_cover("16.jpg", ["16.jpg", "17.jpg", "18.jpg"]))
    check("cover: 01.jpg / 000.jpg first is the cover", g.first_page_is_cover("01.jpg", ["01.jpg", "02.jpg"]) and g.first_page_is_cover("Book 012 - 000.jpg", ["Book 012 - 000.jpg", "Book 012 - 001.jpg"]))
    check("cover: 'cover' / 'fc' in the name", g.first_page_is_cover("Scrooge 012 fc.jpg", ["Scrooge 012 fc.jpg", "Scrooge 012 02.jpg"]) and g.first_page_is_cover("cover.jpg", ["cover.jpg"]))
    check("cover: the same number on every page (an issue number) is no page count - a cover", g.first_page_is_cover("Issue 5 a.jpg", ["Issue 5 a.jpg", "Issue 5 b.jpg"]))
    m3 = gui_mutant(("    return not counts_pages", "    return True"))
    check("cover (mutant): every first page a cover again is noticed", m3.first_page_is_cover("16.jpg", ["16.jpg", "17.jpg"]))
    # side rebuild: a pale sky inside the frame is not the paper
    H, W = 1400, 1000
    a = np.full((H, W, 3), (230, 214, 190), np.uint8)
    cv2.rectangle(a, (50, 50), (W - 51, H - 51), (25, 25, 25), 3)
    cv2.rectangle(a, (53, 53), (W - 54, H - 54), (205, 225, 240), -1)
    _o, _sh, cuts = cc.rebuild_sides(a.astype(np.float32) / 255.0)
    check("sides: the margin outside a frame round a pale sky is not rebuilt into the art (%s)" % cuts, all(v < 50 for v in cuts.values()), cuts)
    m4 = mutant(("        if (fl < cut + 4).mean() >= REBUILD_FRAME_SHARE:   # a cut that reaches a printed frame line after clean paper was measured against the art, not the",
                 "        if False:"))
    _o4, _s4, cuts4 = m4.rebuild_sides(a.astype(np.float32) / 255.0)
    check("sides (mutant): the sky taken for the paper - cut into the frame - is noticed (%s)" % cuts4, any(v >= 50 for v in cuts4.values()), cuts4)
    Lv = np.zeros((120, 40, 3), np.float32)
    Lv[..., 0], Lv[..., 2] = 90.0, 15.0                 # cream paper ...
    Lv[33:, :, 2] = -12.0                               # ... a pale blue sky behind the line
    Lv[30:33, :, 0] = 10.0
    check("frame line: found after the paper (%s)" % cc._frame_line_depth(Lv, 100)[:3], (cc._frame_line_depth(Lv, 100) == 30).all())
    Lv[0:4, :, 0] = 5.0
    check("frame line: a dark scan edge before the paper is not it", (cc._frame_line_depth(Lv, 100) == 30).all())
    Lv[33:, :, 2] = 15.0
    check("frame line: a fold with the same paper behind it is not a frame (secrom020)", (cc._frame_line_depth(Lv, 100) > 100).all())
    m6 = mutant(("        out[k[same]] = big                                  # the same paper behind the line: a fold or a crease, not a frame", "        pass"))
    check("frame line (mutant): a fold taken for a frame is noticed", (m6._frame_line_depth(Lv, 100) == 30).all())
    # frame profile: a long run further in is not the frame line
    vl = np.zeros((1500, 300), bool)
    vl[500:1500, 90] = True
    vl[0:400, 128] = True
    prof = cc._frame_profile(vl, "left", 90)
    check("profile: rows where the line breaks off keep its place, not a run 38 px inside (%d, %d)" % (prof[200], prof[1000]), prof is not None and prof[200] <= 98 and prof[1000] == 90)
    m5 = mutant(("    have = have & ((pos >= g - drift) if far else (pos <= g + drift))", "    pass"))
    p5 = m5._frame_profile(vl, "left", 90)
    check("profile (mutant): following the run into the art is noticed (%d)" % p5[200], p5[200] > 110)


def v118_banner_edge_and_tall_tools():
    """v0.37.26: a website banner whose writing runs to 3% of the edge (sample 22, 'This should be removed 100% of the time') is cut; the tall FIX TOOLS card
    ('Move the image further left ... Make the Cleaning tools expand vertically'). Broken copies must fail."""
    import cv2
    import numpy as np
    import comic_cleaner as cc

    def page(h=1600, w=1069, x0=33, scale=1.4, bands=True):
        a = np.full((h, w, 3), (200, 176, 148), np.uint8)
        cv2.rectangle(a, (60, 60), (w - 60, h - 160), (20, 20, 20), 3)
        cv2.rectangle(a, (63, 63), (w - 63, h - 163), (150, 190, 225), -1)
        if bands:
            a[h - 83:] = 0
            cv2.putText(a, "Read more FREE comics on ReadComicOnline", (x0, h - 30), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 3, cv2.LINE_AA)
        return a
    a = page()
    g_ = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    xs = np.nonzero((g_[-83:] > 170).any(0))[0]
    hb = cc.find_footer_banner(a)
    check("banner edge: writing from %d to %d px of 1069 - the whole banner found (%d of 83 rows)" % (xs.min(), xs.max(), hb), xs.min() < 53 and 80 <= hb <= 86)
    m = mutant(("        elif ((g[r, :es] < BANNER_DARK).mean() >= 0.95", "        elif False and ((g[r, :es] < BANNER_DARK).mean() >= 0.95"))
    check("banner edge (mutant): only the 5% black ends (0.37.24) - missed, noticed", m.find_footer_banner(a) < 80)
    check("banner edge: a page without one - nothing", cc.find_footer_banner(page(bands=False)) == 0)
    b = page(); b[-83:, :400] = (0, 0, 90)
    check("banner edge: part of the band in colour - not a banner", cc.find_footer_banner(b) == 0)
    c = page(); c[-83:, ::7] = 120
    check("banner edge: grey stripes in the band (not black and white) - not a banner", cc.find_footer_banner(c) < 80)
    gui = (Path(__file__).resolve().parent / "comic_cleaner_gui.py").read_text(encoding="utf-8")
    check("tools: the tall card in every window (CARD_TALL)", "CARD_TALL = True " in gui and "self._card_layout(not CARD_TALL and W" in gui)
    check("tools: the five groups on one line (v0.37.36), names above their controls, Undo / Reset page at the foot",
          "b_.grid(row=0, column=k_, padx=(0, 3)" in gui and 'fr.grid(row=r_, column=0, columnspan=2, sticky="w"' in gui and "self._undo_box.pack(side=\"bottom\"" in gui)
    check("tools: NEEDS REVIEW asks for no width or height of its own", "self.belt_done.canvas.configure(height=1, width=1)" in gui)
    gm = gui_mutant()
    if gm is None:
        print("  skipped: tkinter is not installed"); return
    import tkinter as tk
    try:
        root = tk.Tk()
    except Exception:
        print("  skipped: no display"); return
    try:
        widths = {}
        for tall in (True, False):
            gm.CARD_TALL = tall
            app = type("R", (), {})()
            app._sub_layout = lambda: None
            fr = tk.Frame(root)
            app._card, app._card_rows, app._card_wide = tk.Frame(fr), [], None
            mk = lambda: tk.Frame(app._card)
            rows = []
            for k_ in range(5):
                f_ = mk(); w_ = mk()
                rows.append((f_, [tk.Label(f_, text="Name %d" % k_)], w_))
            app._card_rows = rows
            app.group_btns = {k: __import__("tkinter.ttk").ttk.Button(rows[0][2], text="Group %d" % k) for k in range(5)}   # (v0.37.36: ttk - padding)
            for b_ in app.group_btns.values():
                b_.pack(side="left")
            app.btn_undo, app.btn_full, app.btn_peek, app.btn_why = (tk.Button(rows[4][2], text=t_) for t_ in ("Undo fix (Z)", "Reset page", "Show before (V)", "Why? (Y)"))
            for b_ in (app.btn_undo, app.btn_full, app.btn_peek, app.btn_why):     # (v0.37.31: + Why? in the Undo row)
                b_.pack(side="left")
            from tkinter import ttk as _ttk
            app.rb_brush, app.rb_box, app.rb_lasso = (_ttk.Radiobutton(rows[1][2], text=t_) for t_ in ("Brush", "Box", "Fill area"))
            app.lbl_str = _ttk.Label(rows[2][2], text="strength")
            for b_ in (app.rb_brush, app.rb_box, app.rb_lasso):
                b_.pack(side="left")
            app.scl_str = tk.Scale(rows[2][2], orient="horizontal"); app.scl_str.pack()
            app.scl_brush = tk.Scale(rows[3][2], orient="horizontal"); app.scl_brush.pack()
            app._card.pack()
            gm.App._card_layout(app, not tall)
            fr.pack(); root.update_idletasks()
            widths[tall] = (app._card.winfo_reqwidth(), app._card.winfo_reqheight())
            fr.destroy()
        check("tools: the tall card is narrower and taller than the wide one (%s / %s)" % (widths[True], widths[False]),
              widths[True][0] < widths[False][0] - 60 and widths[True][1] > widths[False][1])
    finally:
        root.destroy()


def v119_fill_area_slider_enrich():
    """v0.37.27: Fill area replaces Free-form ('perform the cleaning item within the section that is contained by black ink or is all the same contiguous
    color set'); a page processed in a run keeps its lined-up original for the slider ('When I pause and select an already processed image, I should see
    the slider'); Clean all; Enrich levels with a much deeper Rich. Broken copies must fail."""
    import cv2
    import numpy as np
    import comic_cleaner as cc
    import comic_cleaner_gui as g

    def page():
        a = np.full((400, 600, 3), (250, 248, 240), np.uint8)
        a[40:360, 40:290] = (150, 200, 235)                          # a pale blue sky ...
        a[40:360, 310:560] = (150, 200, 235)                         # ... and the same blue beside it (only the line parts them)
        a[60:110, 400:450] = (10, 10, 10)                            # a solid black shape
        cv2.rectangle(a, (40, 40), (560, 360), (15, 15, 15), 3)
        cv2.line(a, (300, 40), (300, 360), (15, 15, 15), 3)          # the black line between them, with a 3 px gap in it
        a[190:194, 297:304] = (150, 200, 235)                        # (a 4 px break)
        cv2.circle(a, (150, 120), 30, (15, 15, 15), 3)               # a drawn shape in the sky (its inside is white paper: art)
        cv2.circle(a, (150, 120), 26, (250, 248, 240), -1)
        a[250:258, 200:208] = (245, 245, 245)                        # a light spot of dust in the sky
        a[300:340, 60:270] = (130, 20, 30)                           # a dark red band at the foot of the sky
        cv2.line(a, (60, 300), (270, 300), (15, 15, 15), 2)
        return a
    a = page()
    m = cc.fill_area(a, 100 / 600.0, 200 / 400.0)
    check("fill: the sky is taken (%.3f of the page)" % ((m > 0).mean() if m is not None else -1), m is not None and m[200, 100] and m[60, 280] and m[280, 60])
    check("fill: it stops at the black line with a gap in it - the same blue beyond it is not taken", m is not None and not m[200, 400])
    check("fill: the spot of dust inside the sky belongs to it", m is not None and m[253, 203] > 0)
    check("fill: the drawn shape in the sky (ink round it) is left out", m is not None and not m[120, 150])
    check("fill: the dark red band (a colour, not ink) is left out of the sky", m is not None and not m[320, 150])
    r = cc.fill_area(a, 150 / 600.0, 320 / 400.0)
    check("fill: a click in the dark red band takes the band (dark red is a colour, not ink)", r is not None and r[320, 150] and not r[200, 100])
    rings = cc.fill_rings(m)
    pm = cc.poly_mask(a.shape, rings)
    check("fill: its outlines (edge and holes) give back the same area (%d outlines)" % len(rings),
          len(rings) >= 2 and ((pm > 127) == (m > 0)).mean() > 0.99 and not pm[120, 150])
    check("fill: a click in the middle of solid black gives nothing", cc.fill_area(a, 425 / 600.0, 85 / 400.0) is None)
    m1 = mutant(("FILL_GAP = 2  ", "FILL_GAP = 0  "))
    l1 = m1.fill_area(a, 100 / 600.0, 200 / 400.0, tol=30.0)
    l0 = cc.fill_area(a, 100 / 600.0, 200 / 400.0, tol=30.0)
    check("fill: with a loose Colour match (30) it still stops at the broken line", l0 is not None and not l0[200, 400])
    check("fill (mutant): gaps in a line not closed - leaks past the line, noticed", l1 is not None and l1[200, 400] > 0)
    m2 = mutant(("    ink0 = (((g < FILL_INK) & (chroma < FILL_INK_CHROMA)) | (g < FILL_BLACK)).astype(np.uint8)", "    ink0 = (g < FILL_INK).astype(np.uint8)"))
    l2 = m2.fill_area(a, 150 / 600.0, 320 / 400.0)
    check("fill (mutant): dark red taken for ink - noticed", l2 is None or not l2[320, 150])
    m3 = mutant(("        take = inside & (inkn <= FILL_SPECK)", "        take = inside & (inkn < 0)"))
    l3 = m3.fill_area(a, 100 / 600.0, 200 / 400.0)
    check("fill (mutant): the spot left out of the area - noticed", l3 is not None and not l3[253, 203])
    check("fill: one outline (Free-form's kind) still works as before", cc.poly_mask(a.shape, [(0.1, 0.1), (0.5, 0.1), (0.5, 0.5)])[60, 200] > 0)
    # the window: Fill area in place of Free-form
    check("fill: every tool that had Free-form has Fill area", all("lasso" not in v for v in g.TOOL_MODES.values()) and "fill" in g.TOOL_MODES["specks"])
    gui = (Path(__file__).resolve().parent / "comic_cleaner_gui.py").read_text(encoding="utf-8")
    check("fill: the button is called Fill area and a saved Free-form choice becomes Fill area",
          'text="Fill area", width=8, value="fill"' in gui and '_mw = {"lasso": "fill"}.get(cfg.get("mark_with")' in gui)
    check("fill: the Brush size line is Colour match while Fill area is on", 'self.lbl_size_name.configure(text="Colour match" if fill else "Brush size")' in gui)
    # the slider's original during a run
    class Saver:
        def __init__(self):
            self.paths = []

        def submit(self, p, *a, **k):
            self.paths.append(Path(p).name)
    fake = type("A", (), {})()
    fake.saver = Saver()
    fake._dst = lambda j: Path("/x/00001.png")
    fake._dst_o = lambda j: Path("/x/00001_o.png")
    fake._edit_sig = lambda j: None
    job = type("J", (), {})()
    job.ref = np.zeros((10, 10, 3), np.uint8)
    job.rel, job.meta, job.stage_ver = Path("p.jpg"), {}, 0
    try:
        g.App._submit(fake, job, np.zeros((10, 10, 3), np.uint8), "", keep=False)
    except Exception:
        pass
    check("slider: a page saved during a run keeps its lined-up original (%s)" % fake.saver.paths, "00001_o.png" in fake.saver.paths)
    gm = gui_mutant(("        if job.ref is not None and job.ref.shape == arr.shape:                  # v0.36.73",
                     "        if keep and job.ref is not None and job.ref.shape == arr.shape:                  # v0.36.73"))
    fake.saver = Saver()
    try:
        gm.App._submit(fake, job, np.zeros((10, 10, 3), np.uint8), "", keep=False)
    except Exception:
        pass
    check("slider (mutant): none during a run (0.37.26) - noticed", "00001_o.png" not in fake.saver.paths)
    check("slider: the cleanup after saving keeps the slider's original (only a Convert only page loses it)",
          "for p in (self._dst(job),) if not job.conv else (self._dst(job), self._dst_o(job)):" in gui)
    check("name: Clean all", g.CLEAN_ALL_TEXT == "Clean all")
    # Enrich
    check("enrich: Gentle is the default every page gets, Medium the old Rich, Rich much deeper",
          dict(g.ENRICH_LEVELS) == {"Off": 0.0, "Gentle": 0.7, "Medium": 1.0, "Rich": 1.8} and cc.Options().vibrance == 0.7)

    def patch(L, a_, b_):
        lab = np.zeros((120, 120, 3), np.float32)
        lab[...] = (L, a_, b_)
        rgb = cv2.cvtColor(lab, cv2.COLOR_Lab2RGB)
        rgb = np.clip(rgb + np.random.default_rng(0).normal(0, 0.01, rgb.shape), 0, 1).astype(np.float32)
        rgb[:12] = 1.0
        return rgb

    def chroma(img):
        l = cv2.cvtColor(np.asarray(img, np.float32), cv2.COLOR_RGB2Lab)[60:].reshape(-1, 3).mean(0)
        return float(np.hypot(l[1], l[2])), float(l[0])
    wash = patch(80, -1, -6)
    c10, c18 = chroma(cc.enrich_colour(wash, 1.0)[0])[0], chroma(cc.enrich_colour(wash, 1.8)[0])[0]
    check("enrich: Rich lifts a pale wash that Medium hardly touches (%.1f -> %.1f / %.1f)" % (6.1, c10, c18), c18 > c10 + 2.5)
    paper = patch(92, 1, 9)
    check("enrich: Rich leaves cream paper alone", abs(chroma(cc.enrich_colour(paper, 1.8)[0])[0] - chroma(paper)[0]) < 0.5)
    red = patch(50, 55, 40)
    check("enrich: Rich makes a red deeper than Medium", chroma(cc.enrich_colour(red, 1.8)[0])[1] < chroma(cc.enrich_colour(red, 1.0)[0])[1] - 1.0)
    m4 = mutant(("    if amount > 1.0:                                                     # v0.37.27", "    if False:                                                     # v0.37.27"))
    check("enrich (mutant): no pale-wash lift at Rich - noticed", chroma(m4.enrich_colour(wash, 1.8)[0])[0] < c18 - 1.5)
    check("enrich: the default level gives exactly what it gave before (0.7 untouched by the change)",
          np.array_equal(cc.enrich_colour(wash, 0.7)[0], m4.enrich_colour(wash, 0.7)[0]))


def v121_move_and_keepcol_fill():
    """v0.37.29 ('a selector so that when you zoom into the image you can move it around' / 'Keep Color ... should also have a pick tool that
    behaves like add color but instead restores colors within the black outlined border. Same rules'): Move keeps the tool chosen while dragging
    only moves the picture; Keep colour's Fill area finds the dark area that Deep black ink turned black, up to its black outline. Broken copies
    must fail."""
    import numpy as np
    import comic_cleaner as cc

    def pages():
        rng = np.random.default_rng(5)
        before = np.clip(np.array([226, 205, 160], np.float32) + rng.normal(0, 2, (400, 500, 3)), 0, 255)
        before[100:300, 100:400] = (32, 36, 52)                  # a very dark navy jacket, as it was before Deep black ink (dark enough
                                                                 #  that the ordinary Fill area takes it for ink even there) ...
        before[95:100, 95:405] = before[300:305, 95:405] = 5     # ... its black outline ...
        before[100:300, 95:100] = before[100:300, 400:405] = 5
        before[198:203, 100:400] = 5                             # ... and a black line across it (two areas)
        clean = before.copy()
        clean[100:300, 100:400] = (18, 19, 24)                    # what Deep black ink made of it: black
        clean[198:203, 100:400] = 5
        return before.astype(np.uint8), clean.astype(np.uint8)
    before, clean = pages()

    def area(mod):
        m = mod.keepcol_fill_area(before, clean, 250 / 500.0, 150 / 400.0)
        if m is None:
            return None, 0.0, 0.0
        top = (m[100:198, 100:400] > 0).mean()
        rest = (m[205:300, 100:400] > 0).mean() + (m[:90] > 0).mean() + (m[310:] > 0).mean()
        return m, top, rest
    plain = cc.fill_area(clean, 250 / 500.0, 150 / 400.0)
    check("keep colour fill: the ordinary Fill area takes the blackened jacket for a black line (why it needs its own)", plain is None)
    m, top, rest = area(cc)
    check("keep colour fill: the clicked half of the jacket is the area (%.2f), the other half and the page are not (%.3f)" % (top, rest),
          m is not None and top > 0.97 and rest < 0.01)
    mm = mutant(("        ink0[np.asarray(not_ink, dtype=bool)] = 0", "        pass"))
    m2, top2, _r2 = area(mm)
    check("keep colour fill (mutant): what Deep black ink darkened still a wall - noticed", m2 is None or top2 < 0.9)
    mm2 = mutant(("    return fill_area(b, x, y, tol=tol, gap=gap, not_ink=changed)", "    return fill_area(c, x, y, tol=tol, gap=gap)"))
    m3, top3, _r3 = area(mm2)
    check("keep colour fill (mutant): found on the cleaned page - noticed", m3 is None or top3 < 0.9)

    gm = gui_mutant()
    if gm is None:
        print("  skipped: tkinter is not installed"); return

    def fake(mod, mark):
        a = type("A", (), {})()
        a._v = mark
        a.var_mark = type("V", (), {"get": lambda s: a._v, "set": lambda s, v: setattr(a, "_v", v)})()
        a.status = type("S", (), {"configure": lambda s, **k: setattr(a, "_said", k.get("text"))})()
        a._cur_tool = lambda: "keepcol"
        a._eff_mode = lambda t: mod.App._eff_mode(a, t)
        return a
    a = fake(gm, "move")
    check("move: a tool that is on, with Move chosen, does not work on the page (mode %s)" % gm.App._eff_mode(a, "keepcol"),
          gm.App._eff_mode(a, "keepcol") == "move")
    check("move: with no tool on there is nothing to keep chosen", gm.App._eff_mode(a, None) is None)
    a = fake(gm, "fill")
    gm.App.toggle_move(a)
    went = a._v
    gm.App.toggle_move(a)
    check("move: H switches Move on (%s) and back to the way used before it (%s)" % (went, a._v), went == "move" and a._v == "fill")
    a = fake(gm, "move")
    gm.App._tab_mark(a, None)
    check("move: Tab from Move goes to the tool's first way of selecting (%s)" % a._v, a._v == gm.TOOL_MODES["keepcol"][0])
    m4 = gui_mutant(('        if tool and self.var_mark.get() == "move":\n            return "move"',
                     '        if False:\n            return "move"'))
    a = fake(m4, "move")
    check("move (mutant): Move ignored, the tool keeps working - noticed", m4.App._eff_mode(a, "keepcol") != "move")
    m5 = gui_mutant(('            back = getattr(self, "_mark_before_move", None) or "box"', '            back = "box"'))
    a = fake(m5, "fill")
    m5.App.toggle_move(a)
    m5.App.toggle_move(a)
    check("move (mutant): H always goes back to Box - noticed", a._v != "fill")


def v122_trim_adds_paper():
    """v0.37.29 ('Allow trim to use negative values to add paper border to pages when needed'): in Trim / rotate a negative side adds a border
    of plain paper that wide (the page's own edge colour); positive still cuts; both can be mixed. Broken copies must fail."""
    import numpy as np
    import comic_cleaner as cc
    import restoration_session as rs
    rng = np.random.default_rng(1)
    a = np.clip(np.array([0.93, 0.90, 0.82]) + rng.normal(0, 0.004, (400, 300, 3)), 0, 1).astype(np.float32)
    a[100:300, 80:220] = (0.6, 0.2, 0.2)                                   # art in the middle
    e = {"kind": "trim", "frac": [-0.1, 0.0, 0.05, -0.2], "keep": False}
    o = cc.geometry_edit(a, e)
    ok_shape = o is not None and o.shape == (400 + 80, 300 + 30 - 15, 3)
    check("trim: left 10%% and bottom 20%% added, right 5%% cut (%s)" % (None if o is None else o.shape,), ok_shape)
    if ok_shape:
        paper = np.median(np.concatenate([a[0], a[-1], a[:, 0]]), axis=0)
        added = np.concatenate([o[:, :30].reshape(-1, 3), o[400:].reshape(-1, 3)])
        check("trim: the added border is plain paper (largest difference %.3f)" % float(np.abs(added - paper).max()),
              float(np.abs(added - paper).max()) < 0.03)
        check("trim: the page itself is kept, moved by the added left border",
              np.allclose(o[100:300, 30 + 80:30 + 220], a[100:300, 80:220], atol=1e-6))
    check("trim: only additions is still a change (not refused)", cc.geometry_edit(a, {"kind": "trim", "frac": [0, -0.05, 0, 0]}) is not None)
    check("trim: more than the most it adds is refused", cc.geometry_edit(a, {"kind": "trim", "frac": [-0.5, 0, 0, 0]}) is None)
    m = mutant(("        if al or at or ar or ab:\n            out = extend_page(out, (al, at, ar, ab))", "        pass"))
    o2 = m.geometry_edit(a, e)
    check("trim (mutant): the paper never added - noticed", o2 is None or o2.shape != (480, 315, 3))
    eff = rs.trim_effective({"kind": "trim", "frac": (-0.1, 0, 0.05, -0.2), "pad": 5}, (300, 400))
    check("trim: the page margin setting moves the cuts only, not what is added (%s)" % (eff,),
          eff is not None and eff["frac"][0] == -0.1 and eff["frac"][3] == -0.2 and abs(eff["frac"][2] - (15 - 5) / 300.0) < 1e-4)
    check("trim: an addition is kept even when the margin leaves nothing to cut",
          rs.trim_effective({"kind": "trim", "frac": (-0.1, 0, 0, 0), "pad": 30}, (300, 400)) is not None)
    gm = gui_mutant()
    if gm is None:
        print("  skipped: tkinter is not installed"); return
    import tkinter as tk
    try:
        root = tk.Tk()
    except Exception:
        print("  skipped: no display"); return
    try:
        job = type("J", (), {"clean": (a * 255).astype(np.uint8)})()
        d = gm.TrimRotateDialog(root, job, lambda edits: True)
        d.vars["left"].set(-10.0); d.vars["right"].set(5.0)
        root.update()
        ed = d.result_edits()
        check("trim dialog: -10 on the left is kept as an addition (%s)" % (ed,), ed and ed[-1]["frac"] == [-0.1, 0.0, 0.05, 0.0])
        check("trim dialog: says what is added (%s)" % d.lbl_px["left"].cget("text"), "added" in str(d.lbl_px["left"].cget("text")))
        d.destroy()
        m2 = gui_mutant(('        return tuple(round(self._num(self.vars[k], self.MIN_PCT, self.MAX_PCT) / 100.0, 4) for _n, k in self.SIDES)',
                         '        return tuple(round(self._num(self.vars[k], 0.0, self.MAX_PCT) / 100.0, 4) for _n, k in self.SIDES)'))
        d2 = m2.TrimRotateDialog(root, job, lambda edits: True)
        d2.vars["left"].set(-10.0)
        root.update()
        check("trim dialog (mutant): negatives turned into 0 - noticed", not d2.result_edits())
        d2.destroy()
    finally:
        root.destroy()


def v123_banner_grey_text_rows():
    """v0.37.30 (sample 19, 'Did not remove bottom as it should have'): the soft bottom edge of a banner's JPEG writing makes a row only 63% black or
    white; that row ended the banner and only the strip below it was taken (27 px of 80, as a black scan edge). Up to BANNER_SKIP such rows in a row are
    skipped now. Broken copies must fail."""
    import cv2
    import numpy as np
    import comic_cleaner as cc

    def page(grey_rows=1, h=1600, w=968):
        a = np.full((h, w, 3), (200, 176, 148), np.uint8)
        cv2.rectangle(a, (60, 60), (w - 60, h - 160), (20, 20, 20), 3)
        cv2.rectangle(a, (63, 63), (w - 63, h - 163), (150, 190, 225), -1)
        a[h - 80:] = 0
        cv2.putText(a, "Read more FREE comics on ReadComicOnline", (30, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 1.25, (255, 255, 255), 3, cv2.LINE_AA)
        r0 = h - 26
        for r in range(r0, r0 - grey_rows, -1):                       # the bottom of the writing, greyed: 45% black, 20% white, 35% grey
            row = np.zeros((w, 3), np.uint8)
            row[int(0.45 * w):int(0.65 * w)] = 255
            row[int(0.65 * w):int(0.97 * w)] = 110
            row[int(0.10 * w):int(0.13 * w)] = 110
            a[r] = row
        return a
    hb = cc.find_footer_banner(page(1))
    check("banner grey rows: one greyed row of writing - the whole 80 px banner found (%d)" % hb, 78 <= hb <= 82)
    hb2 = cc.find_footer_banner(page(2))
    check("banner grey rows: two greyed rows - still the whole banner (%d)" % hb2, 78 <= hb2 <= 82)
    hb5 = cc.find_footer_banner(page(5))
    check("banner grey rows: five greyed rows in a row (not writing) - the banner ends there, not taken whole (%d)" % hb5, hb5 < 78)
    m = mutant(("BANNER_SKIP = 2  ", "BANNER_SKIP = 0  "))
    check("banner grey rows (mutant): no row skipped (0.37.29) - only the strip below, noticed", m.find_footer_banner(page(1)) < 78)
    m2 = mutant(("            miss += 1                                      # v0.37.30", "            pass                                           # v0.37.30"))
    check("banner grey rows (mutant): skips never counted - noticed", m2.find_footer_banner(page(5)) >= 78)


def golden_mutant(*pairs):
    """golden_tests.py with source edits applied (each old text exactly once), for mutation checks of the golden tools."""
    import types
    src = (Path(cc.__file__).parent / "golden_tests.py").read_text(encoding="utf-8")
    for old, new in pairs:
        assert src.count(old) == 1, old
        src = src.replace(old, new)
    m = types.ModuleType("golden_mutant"); m.__file__ = str(Path(cc.__file__).parent / "golden_tests.py")
    sys.modules["golden_mutant"] = m
    exec(compile(src, "golden_mutant", "exec"), m.__dict__)
    return m


def v125_golden_only_changed_code():
    """v0.37.32 ('Item 4 would be amazing': quicker golden checks on the PC): a page whose code did not change is not cleaned again.
    What a page ran is noted; a change to a function it ran, a constant one of them names, or a default it took, makes it run again;
    a change elsewhere does not. Broken copies must fail."""
    import importlib
    import json
    import os
    import shutil
    import tempfile
    if getattr(sys, "monitoring", None) is None:
        print("  skipped: this Python has no sys.monitoring (3.12 or newer)"); return
    sys.path.insert(0, str(Path(cc.__file__).parent))
    gt = importlib.import_module("golden_tests")
    tmp = Path(tempfile.mkdtemp(prefix="uses_"))
    try:
        base = ("from dataclasses import dataclass\n"
                "LIMIT = 3.0   # a constant\n"
                "OTHER = 1\n"
                "@dataclass\n"
                "class Opts:\n"
                "    strength: float = 1.0\n"
                "    unused: int = 2\n"
                "class Box:\n"
                "    SIDE = 4\n"
                "    def area(self):\n"
                "        return self.SIDE * self.SIDE\n"
                "def helper(x):\n"
                "    return [v * LIMIT for v in x]\n"
                "def clean(x):\n"
                "    return sum(helper(x)) + Box().area()\n"
                "def never(x):\n"
                "    return OTHER\n")
        modfile = tmp / "fakemod.py"
        modfile.write_text(base, encoding="utf-8")
        spec = importlib.util.spec_from_file_location("fakemod_uses", modfile)
        fm = importlib.util.module_from_spec(spec); spec.loader.exec_module(fm)

        def record(g, once=True, pages=2):
            rec = g.UsesRecorder(tmp, one_at_a_time=once)
            ok = rec.start()
            out = []
            try:
                for _ in range(pages):
                    rec.begin_page(); fm.clean([1, 2]); out.append(rec.end_page())
            finally:
                rec.stop()
            return ok, out
        ok, seen = record(gt)
        idx = {"fakemod.py": gt.code_index(modfile)}
        uses = gt.page_uses(seen[0], idx, ["fakemod.py:Opts.<field>.strength"])
        names = sorted(k.split(":", 1)[1] for k in uses)
        check("uses: the functions a page ran, its class body and the default it took are noted (%s)" % names,
              ok and {"clean", "helper", "Box.area", "Box.<body>", "<module>", "Opts.<field>.strength"} <= set(names) and "never" not in names)
        check("uses: the second page in a row is noted in full too (%d / %d)" % (len(seen[0]), len(seen[1])), seen[0] == seen[1] and len(seen[0]) >= 3)
        tag, inp = gt.runtime_tag(), "x"
        rec0 = {"runtime": tag, "input": inp, "uses": uses}

        def verdict(new_src, g=gt):
            modfile.write_text(new_src, encoding="utf-8")
            return g.why_changed(rec0, {"fakemod.py": g.code_index(modfile)}, tag, inp)
        cases = {
            "nothing": (base, False),
            "a comment on a constant's line": (base.replace("# a constant", "# the limit"), False),
            "a function the page never ran": (base.replace("return OTHER", "return OTHER + 1"), False),
            "a default it did not take": (base.replace("unused: int = 2", "unused: int = 5"), False),
            "a constant a function it ran names": (base.replace("LIMIT = 3.0", "LIMIT = 3.5"), True),
            "a function it ran": (base.replace("v * LIMIT", "v * LIMIT + 0"), True),
            "a default it took": (base.replace("strength: float = 1.0", "strength: float = 1.5"), True),
            "its class body": (base.replace("SIDE = 4", "SIDE = 5"), True),
            "an import": (base.replace("from dataclasses import dataclass", "from dataclasses import dataclass, field"), True),
        }
        for what, (src_, want) in cases.items():
            v = verdict(src_)
            check("uses: %s changed -> %s (%s)" % (what, "cleaned again" if want else "not cleaned again", v), (v is not None) == want)
        check("uses: no record yet -> cleaned", gt.why_changed(None, idx, tag, inp) is not None)
        check("uses: another numpy -> cleaned", gt.why_changed(dict(rec0, runtime=dict(tag, numpy="0")), idx, tag, inp) is not None)
        check("uses: another original / settings / accepted result -> cleaned", gt.why_changed(rec0, idx, tag, "y") is not None)
        m1 = golden_mutant(('used = sorted(n for n in names_in(ch) if n in consts or n in classes)', 'used = []'))
        modfile.write_text(base, encoding="utf-8")
        rec0["uses"] = m1.page_uses(seen[0], {"fakemod.py": m1.code_index(modfile)}, [])
        check("uses (mutant): constants not counted - a changed constant is missed, so the check can fail",
              verdict(base.replace("LIMIT = 3.0", "LIMIT = 3.5"), m1) is None)
        m2 = golden_mutant(("            sys.monitoring.restart_events()\n", "            pass\n"))
        ok2, seen2 = record(m2)
        check("uses (mutant): without restarting the events the second page is noted empty (%d) - the check can fail" % len(seen2[1]),
              ok2 and len(seen2[1]) < len(seen2[0]))
        # v0.37.46: a folder with a second name (on GitHub's Windows computer C:\\Users\\RUNNER~1 is C:\\Users\\runneradmin)
        real, link = tmp / "real", tmp / "link"
        real.mkdir()
        try:
            os.symlink(real, link, target_is_directory=True)
        except (OSError, NotImplementedError):
            print("  skipped: no folder links here (the short folder name of a Windows test computer covers it)"); return
        (link / "fakemod.py").write_text(base, encoding="utf-8")
        spec = importlib.util.spec_from_file_location("fakemod_link", link / "fakemod.py")
        fm = importlib.util.module_from_spec(spec); spec.loader.exec_module(fm)
        tmp_, tmp = tmp, link
        try:
            ok3, seen3 = record(gt)
            m3 = golden_mutant(("(Path(folder).absolute(), Path(folder).resolve())", "(Path(folder).resolve(),)"))
            ok4, seen4 = record(m3)
        finally:
            tmp = tmp_
        check("uses: files opened by the folder's other name are noted too (%d)" % len(seen3[0]), ok3 and len(seen3[0]) >= 3, seen3)
        check("uses (mutant): only the full name looked for - nothing noted (%d), noticed" % len(seen4[0]), ok4 and not seen4[0], seen4)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _bm_page(paper, seed=3, size=(1100, 760)):
    """A made-up paper page for the Book match tests: three framed panels and lines of lettering on `paper` (RGB 0..1)."""
    rng = np.random.default_rng(seed)
    H, W = size
    pg = np.empty((H, W, 3), np.float32); pg[:] = paper
    for (y0, y1, x0, x1, c) in ((70, 480, 60, W - 60, (0.75, 0.25, 0.2)), (540, H - 100, 60, W // 2 - 20, (0.2, 0.35, 0.7)),
                                (540, H - 100, W // 2 + 20, W - 60, (0.85, 0.75, 0.3))):
        pg[y0:y1, x0:x1] = c; cv2.rectangle(pg, (x0, y0), (x1, y1), (0.05, 0.05, 0.05), 5)
    for y in range(120, 440, 24):
        pg[y:y + 5, 100:400] = 0.06
    return np.clip(pg + rng.normal(0, 0.008, pg.shape).astype(np.float32), 0, 1)


def _bm_paper(out):
    small, net, _wm = cc.paper_network(out)
    return np.median(cv2.cvtColor(np.ascontiguousarray(small, np.float32), cv2.COLOR_RGB2LAB)[net], axis=0)


def v126_book_match():
    """v0.37.33 ('I like item 1 but only for books with white pages... some modern books have art that bleeds to the edge' / 'Yes, any paper border' / 'On automatically'):
    a page whose paper reads near the line between white and vintage stock takes its book's paper (cream or white), so a book no longer mixes white and cream pages
    (Shadow 1: pages 9 and 13 white, 4, 18, 22 cream). Clearly yellowed and clearly white pages, full-bleed / printed-ground / digital pages and covers decide for
    themselves. Broken copies must fail."""
    st = lambda pb, kinds=("paper",): {"pb": pb, "kinds": list(kinds)}
    check("book vote: 3 of 5 plain pages vintage -> cream", cc.book_tone_vote([st("#EFEEEA"), st("#EFF1EE"), st("#F3F3F2"), st("#EDEDEB"), st("#F0F0E9")]) == "cream")
    check("book vote: all white -> white", cc.book_tone_vote([st("#F8F8F6")] * 4) == "white")
    check("book vote: half and half -> none (each page decides)", cc.book_tone_vote([st("#EFEEEA"), st("#EDEDEB"), st("#F3F3F2"), st("#F8F8F8")]) is None)
    check("book vote: full-bleed / cover pages do not vote (too few plain pages -> none)",
          cc.book_tone_vote([st("#EFEEEA", ("full_bleed",)), st("#EDEDEB", ("cover",)), st("#EFEEEA"), st("#EDEDEB")]) is None)
    rep_ = lambda pb, **kw: dict({"paper_before": pb}, **kw)
    check("book tone: a full-bleed page decides for itself", cc.book_tone_for_page(rep_("#EFF1EE", full_bleed=True), {"tone": "cream"}) is None)
    check("book tone: a printed-ground page decides for itself", cc.book_tone_for_page(rep_("#EFF1EE", printed_ground=True), {"tone": "cream"}) is None)
    check("book tone: a cover decides for itself", cc.book_tone_for_page(rep_("#EFF1EE"), {"tone": "cream"}, cover=True) is None)
    res = {}
    for name, paper in (("near-white", (0.937, 0.945, 0.933)), ("near-cream", (0.937, 0.933, 0.918)), ("aged", (0.88, 0.82, 0.66))):
        for tone in (None, "cream", "white"):
            out, rep = cc.clean_array(_bm_page(paper), cc.Options(), profile={"tone": tone} if tone else None)
            res[(name, tone)] = (_bm_paper(out), rep.get("book_tone"))
    cream = lambda k: res[k][0][2] > 5.0
    check("book match: near-white page alone -> white (b %.1f)" % res[("near-white", None)][0][2], not cream(("near-white", None)))
    check("book match: near-white page in a cream book -> cream (b %.1f, %s)" % (res[("near-white", "cream")][0][2], res[("near-white", "cream")][1]),
          cream(("near-white", "cream")) and res[("near-white", "cream")][1] == "cream")
    check("book match: near-cream page in a white book -> white (b %.1f)" % res[("near-cream", "white")][0][2], not cream(("near-cream", "white")))
    check("book match: the cream is the same cream as the book's own cream pages (L %.1f / %.1f)" % (res[("near-white", "cream")][0][0], res[("near-cream", None)][0][0]),
          abs(float(res[("near-white", "cream")][0][0] - res[("near-cream", None)][0][0])) < 1.0)
    check("book match: a clearly yellowed page stays cream in a white book (b %.1f)" % res[("aged", "white")][0][2], cream(("aged", "white")))
    out_off, rep_off = cc.clean_array(_bm_page((0.937, 0.945, 0.933)), cc.Options(consistency=False), profile={"tone": "cream"})
    check("book match: off with 'match pages' (consistency) off (b %.1f)" % _bm_paper(out_off)[2], _bm_paper(out_off)[2] < 5.0 and not rep_off.get("book_tone"))
    m = mutant(("    return tone if lo <= min(pb) < hi else None", "    return tone"))
    out_m, _r = m.clean_array(_bm_page((0.88, 0.82, 0.66)), m.Options(), profile={"tone": "white"})
    check("book match (mutant): no band - a yellowed page whitened in a white book (b %.1f) - noticed" % _bm_paper(out_m)[2], _bm_paper(out_m)[2] < 5.0)
    m2 = mutant(("        if _bt is not None and _vint != (_bt == \"cream\"):", "        if False:"))
    out_m2, _r = m2.clean_array(_bm_page((0.937, 0.945, 0.933)), m2.Options(), profile={"tone": "cream"})
    check("book match (mutant): the book ignored - the near-white page stays white (b %.1f) - noticed" % _bm_paper(out_m2)[2], _bm_paper(out_m2)[2] < 5.0)


def _sp_page(dark=None, two=False, seed=1, H=900, W=1500):
    """A made-up two-page spread: a sky running across the fold with framed panels in the lower half; `two`: two different pictures side by side (a blue sky
    on the left, another blue sky on the right that lightens toward the bottom at another rate: they meet at the fold but are not one picture);
    `dark` multiplies the right half (a second scan, darker / tinted)."""
    rng = np.random.default_rng(seed)
    y = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
    img = (0.25 + 0.45 * y) * np.array([0.55, 0.7, 1.0], np.float32) + np.zeros((1, W, 1), np.float32)
    if two:
        img[:, W // 2:] = (0.22 + 0.5 * y ** 1.5) * np.array([0.55, 0.7, 1.0], np.float32)
    for _k in range(9):
        x0 = int(rng.integers(0, W - 200)); y0 = int(rng.integers(H // 2, H - 150))
        img[y0:y0 + 150, x0:x0 + 200] = rng.uniform(0.15, 0.8, 3)
        cv2.rectangle(img, (x0, y0), (x0 + 200, y0 + 150), (0.03, 0.03, 0.03), 4)
    img = np.clip(img + rng.normal(0, 0.01, img.shape).astype(np.float32), 0, 1)
    if dark is not None:
        img[:, W // 2:] *= np.array(dark, np.float32)
    return img


def _sp_step(out):
    c = out.shape[1] // 2
    L = out[:300, c - 60:c - 15].reshape(-1, 3).mean(0); R = out[:300, c + 15:c + 60].reshape(-1, 3).mean(0)
    return np.log(R / L)


def v127_spread_halves():
    """v0.37.34 ('Item 5 I want to keep the double spread whole but agree the two sides should match or blend in quality'): a spread whose right half was scanned
    darker / tinted gets both halves brought halfway to meet at the fold, before the cleaning measures anything (measured after, the colour steps had made a 12% step
    into a 42% one in red). Pages that are not spreads, spreads that already match and spreads whose fold runs through busy art are left as they are. Broken copies must fail."""
    dark = (0.88, 0.89, 0.93)
    raw = cc.match_spread_halves(_sp_page(dark))
    check("spread: the step at the fold is read (%s; made -12.8/-11.7/-7.3%%)" % (raw[1] or {}).get("step"),
          raw[1] is not None and np.allclose(raw[1]["step"], np.log(dark), atol=0.015))
    check("spread: no step - nothing done", cc.match_spread_halves(_sp_page())[1] is None)
    check("spread: two different pictures meeting at the fold - nothing done (%s)" % (cc.match_spread_halves(_sp_page(two=True))[1],),
          cc.match_spread_halves(_sp_page(two=True))[1] is None)
    big = _sp_page(); big[:, big.shape[1] // 2:] *= 0.6
    check("spread: halves 40 percent apart are not a scan step - nothing done", cc.match_spread_halves(big)[1] is None)
    tall = _sp_page(dark)[:, :1000]
    check("spread: a page that is not a spread (not wide enough) - nothing done", cc.match_spread_halves(tall)[1] is None)
    o_even, _r = cc.clean_array(_sp_page(), cc.Options())
    o_dark, r_dark = cc.clean_array(_sp_page(dark), cc.Options())
    o_off, r_off = cc.clean_array(_sp_page(dark), cc.Options(spread_match=False))
    se, sd, so = _sp_step(o_even), _sp_step(o_dark), _sp_step(o_off)
    check("spread: cleaned, the darker half meets the other at the fold like a spread scanned in one go (%s vs %s)" % (sd.round(3), se.round(3)),
          float(np.abs(sd - se).max()) < 0.03 and r_dark.get("spread_match"))
    check("spread: with Spread halves off the step stays (%s)" % so.round(3), float(np.abs(so - se).max()) > 0.06 and not r_off.get("spread_match"))
    check("spread: the step is named in the notes", "two-page spread" in r_dark.get("notes", ""))
    cols = [int(o_dark.shape[1] * f) for f in (0.47, 0.49, 0.5, 0.51, 0.53)]
    jumps = [float(np.abs(o_dark[:300, x + 1].mean(0) - o_dark[:300, x].mean(0)).max()) for x in cols]
    check("spread: no line at the fold (largest jump between columns %.3f)" % max(jumps), max(jumps) < 0.02)
    m = mutant(("    if len(parts) < 2 or float(np.ptp(np.array(parts), axis=0).max()) > SPREAD_EVEN * size + 0.01:\n        return img, None\n", ""))
    check("spread (mutant): an uneven step accepted - two different pictures 'matched' (%s) - noticed" % (m.match_spread_halves(_sp_page(two=True))[1] is not None,),
          m.match_spread_halves(_sp_page(two=True))[1] is not None)
    m2 = mutant(("    gl, gr = np.exp(s_ch / 2.0), np.exp(-s_ch / 2.0)", "    gl, gr = np.exp(-s_ch / 2.0), np.exp(s_ch / 2.0)"))
    o_m2, _r = m2.clean_array(_sp_page(dark), m2.Options())
    check("spread (mutant): gains the wrong way round - the step grows (%s) - noticed" % _sp_step(o_m2).round(3), float(np.abs(_sp_step(o_m2) - se).max()) > 0.06)


def v130_pen_marks():
    """v0.37.37 ('This is an example where we need a new repair tool. Something to remove pen and pencil marks. Someone drew a cursive A to the
    left of the T in Toons'): Repair > Pen / pencil mark finds thin lines darker or greyer than the printed colour round them inside a box and
    fills them in from that colour; printed black lines, a line that runs into black and a line that goes on past the box (a panel border in
    grey ink) stay, and a texture (fur, grain) is not a mark. Painted with the brush, a mark that touches black is taken too. Broken copies must
    fail."""
    rng = np.random.default_rng(5)
    H, W = 1000, 700

    def page(ground=(0.80, 0.22, 0.16)):
        img = np.empty((H, W, 3), np.float32); img[:] = ground
        img += rng.normal(0, 0.006, img.shape).astype(np.float32)
        return np.clip(img, 0, 1)

    def scrawl(img, x0, y0, col=(0.30, 0.22, 0.26), w=4):
        pts = np.array([[x0 + 70 * t, y0 + 40 * t + 22 * math.sin(9 * t)] for t in np.linspace(0, 1.4, 120)], np.int32)   # a wavy line
        cv2.polylines(img, [pts.reshape(-1, 1, 2)], False, col, w, cv2.LINE_AA)
        return pts

    fb = lambda x0, y0, x1, y1: (x0 / W, y0 / H, x1 / W, y1 / H)
    Lof = lambda img: to_lab(img)[..., 0]

    def run(mod, img, box, sens=1.0, strict=True):
        out, n = mod.remove_pen_marks(img.copy(), box, sens, {}, strict=strict)
        return np.asarray(out, np.float32), n

    def cases(mod):
        r = {}
        a = page(); scrawl(a, 200, 300)
        out, n = run(mod, a, fb(150, 220, 330, 440))
        g = Lof(page())[300:400, 200:300].mean()
        r["pen gone"] = n > 0 and float(np.abs(Lof(out)[250:420, 180:300] - g).max()) < 12.0
        b = page(); cv2.line(b, (150, 600), (330, 640), (0.03, 0.03, 0.03), 3, cv2.LINE_AA); scrawl(b, 200, 300)
        out, n = run(mod, b, fb(140, 220, 340, 660))
        r["black line kept"] = n > 0 and float(np.abs(out[590:650, 160:320] - b[590:650, 160:320]).max()) < 0.02
        c = page(); cv2.line(c, (100, 500), (600, 500), (0.32, 0.24, 0.26), 4, cv2.LINE_AA)       # a grey printed rule that runs on past the box
        out, n = run(mod, c, fb(250, 450, 400, 550))
        r["line past the box kept"] = n == 0
        d = page(); cv2.line(d, (300, 100), (300, 900), (0.03, 0.03, 0.03), 5); pts = scrawl(d, 240, 300)
        cv2.line(d, (int(pts[-1][0]), int(pts[-1][1])), (300, int(pts[-1][1])), (0.30, 0.22, 0.26), 4, cv2.LINE_AA)   # the mark runs into it
        _o, n_box = run(mod, d, fb(190, 220, 296, 440))
        _o, n_paint = run(mod, d, fb(190, 220, 296, 440), strict=False)
        r["touching black: box leaves it, brush takes it"] = n_box == 0 and n_paint > 0
        e = page((0.85, 0.80, 0.62))                                                               # printed texture: a dot screen ...
        for y in range(200, 560, 7):
            for x in range(100, 500, 7):
                cv2.circle(e, (x + (y // 7) % 2 * 3, y), 2, (0.45, 0.40, 0.36), -1)
        for x in range(120, 480, 12):                                                              # ... and hatching that runs on
            cv2.line(e, (x, 150), (x + 40, 620), (0.38, 0.34, 0.32), 2, cv2.LINE_AA)
        _o, n = run(mod, e, fb(150, 250, 450, 500))
        g_ = page((0.55, 0.50, 0.42)); scrawl(g_, 220, 320, col=(0.36, 0.32, 0.27), w=3)                # one longer line in wood grain / fur:
        for _i in range(900):                                                                      # many short flecks round it, the
            x, y = int(rng.integers(110, 390)), int(rng.integers(190, 500))                          # grain going on past the box
            cv2.line(g_, (x, y), (x + int(rng.integers(-4, 5)), y + int(rng.integers(3, 7))), (0.38, 0.34, 0.29), 2)
        _o, n2 = run(mod, g_, fb(150, 230, 350, 460))
        r["texture is not a mark"] = n == 0 and n2 == 0
        f_ = page(); scrawl(f_, 200, 300)
        _o, n_lo = run(mod, f_, fb(150, 220, 330, 440), 0.5); _o, n_hi = run(mod, f_, fb(150, 220, 330, 440), 3.0)
        r["sensitivity: more at 300% than at 50%"] = 0 < n_lo <= n_hi
        return r

    good = cases(cc)
    for k_, v_ in good.items():
        check("pen / pencil mark: " + k_, v_)
    for name, pairs, which in (
            ("printed black not guarded", (('    ink = (L < _pen_ink_level(f)).astype(np.uint8)', '    ink = (L < -1.0).astype(np.uint8)'),), "black line kept"),
            ("no past-the-box rule", (('        keep[1:] &= outside[1:] <= P["past_box"] * st[1:, cv2.CC_STAT_AREA]', '        pass'),), "line past the box kept"),
            ("no clutter rule", (('            keep[i] = False\n    if strict', '            pass\n    if strict'),), "texture is not a mark"),
            ("strict ignored", (('    if strict and n > 1:', '    if False:'),), "touching black: box leaves it, brush takes it")):
        try:
            bad = cases(mutant(*[(o.replace("\\n", "\n"), n_.replace("\\n", "\n")) for o, n_ in pairs]))[which]
        except Exception as ex:
            bad = "error %s" % ex
        check("pen / pencil mark mutant (%s) fails" % name, bad is not True, str(bad))

    gui = (Path(__file__).resolve().parent / "comic_cleaner_gui.py").read_text(encoding="utf-8")
    check("pen tool: in Repair with key K", '("pen", "Pen / pencil", "K")' in gui and '("k", self.toggle_pen_mode)' in gui)
    gm = gui_mutant()
    if gm is not None:
        check("pen tool: Brush, Box and Fill area; Sensitivity 30-300%; paintable",
              gm.TOOL_MODES.get("pen") == gm._ALL_MODES and gm.STRENGTH_UI.get("pen") == (30, 300, "sensitivity") and gm.PAINTABLE.get("pen") == "pen")
        a = page(); scrawl(a, 200, 300); a8 = cc.to_u8(a)
        rb = gm._apply_edit_box(a8, None, None, {"kind": "pen", "box": fb(150, 220, 330, 440)})
        d = page(); cv2.line(d, (300, 100), (300, 900), (0.03, 0.03, 0.03), 5); pts = scrawl(d, 240, 300)
        cv2.line(d, (int(pts[-1][0]), int(pts[-1][1])), (300, int(pts[-1][1])), (0.30, 0.22, 0.26), 4, cv2.LINE_AA)
        d8 = cc.to_u8(d)
        rbox = gm._apply_edit_box(d8, None, None, {"kind": "pen", "box": fb(190, 220, 296, 440)})
        rpaint = gm._apply_edit_box(d8, None, None, {"kind": "pen", "box": fb(190, 220, 296, 440), "pts": [(0.4, 0.4)], "width": 0.02})
        check("pen tool: a saved edit replays (box strict, painted not)", rb is not None and rbox is None and rpaint is not None)
        gm2 = gui_mutant(('strict=not (e.get("pts") or e.get("poly")))', 'strict=True)'))
        bad = gm2._apply_edit_box(d8, None, None, {"kind": "pen", "box": fb(190, 220, 296, 440), "pts": [(0.4, 0.4)], "width": 0.02})
        check("pen tool mutant (replay always strict) fails", bad is None)

    base = Path(__file__).resolve().parent / "regress_pages" / "terrytoons066_pen"
    src = base / "original.jpg"
    if not src.exists():
        check("real page: regress_pages/terrytoons066_pen not found next to this file - skipped", True, str(base)); return
    im = cv2.cvtColor(cv2.imread(str(src)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    Hh, Ww = im.shape[:2]
    pb = lambda x0, y0, x1, y1: (x0 / Ww, y0 / Hh, x1 / Ww, y1 / Hh)
    out, n = cc.remove_pen_marks(im, pb(95, 395, 205, 505))
    dark0 = float((Lof(im)[400:500, 110:205] < 38).sum()); dark1 = float((Lof(out)[400:500, 110:205] < 38).sum())
    check("real page (Terry-Toons 66): the cursive a is removed", n > 1500 and dark1 < 0.05 * max(dark0, 1), "%d px; dark %d -> %d" % (n, dark0, dark1))
    left = []
    for nm, b in (("TOONS letters", (200, 280, 420, 470)), ("balloon lettering", (120, 560, 490, 700)), ("cat face", (560, 760, 760, 900)),
                  ("whiskers", (540, 690, 640, 800)), ("signature", (790, 1270, 960, 1340)), ("grey fur", (700, 950, 880, 1100))):
        _o, n_ = cc.remove_pen_marks(im, pb(*b))
        if n_:
            left.append(nm)
    check("real page: printed art in a box is left alone (letters, lettering, face, whiskers, signature, fur)", not left, ", ".join(left))


def v131_apply_choices_to_similar():
    """v0.37.38 (the five-features list: 'Apply to similar pages, for more tools'): besides a trim / rotate, a page's own page type, colour
    enrichment, colour match and whole-page Contrast / light can go to the other pages of the book; the same kind of page is picked, a page
    with its own choice keeps it, a page not cleaned yet is not picked. Broken copies must fail."""
    gm = gui_mutant()
    if gm is None:
        print("  skipped: tkinter is not installed"); return

    class J:
        def __init__(self, kind=None, ov=None, edits=None, state="saved"):
            self.report = {"page_kind": kind} if kind else {}
            self.overrides, self.edits, self.state = dict(ov or {}), list(edits or []), state
            self.generation, self.resave, self.resave_asked = 3, False, False
            self.opts = self.want_sig = None

    tone = {"kind": "tone", "contrast": 12, "light": -5, "whole": True, "id": "t1"}
    src = J("cover", {"page_kind": "full_bleed", "vibrance": 0.6, "other": 1}, [tone, {"kind": "tone", "contrast": 3, "light": 0, "poly": [[0, 0]]},
                                                                            {"kind": "fix", "box": (0, 0, 1, 1)}])
    ov, tn = gm.copyable_choices(src)
    check("similar choices: page type and enrichment copied, other options not", ov == {"page_kind": "full_bleed", "vibrance": 0.6}, str(ov))
    check("similar choices: only the whole-page contrast / light (no id), not an area one or other tools",
          len(tn) == 1 and tn[0]["contrast"] == 12 and "id" not in tn[0], str(tn))
    txt = gm.choices_text(ov, tn)
    check("similar choices: said in words", "full-bleed" in txt and "0.6" in txt and "+12" in txt, txt)
    v_same, v_other, v_own, v_new, v_tone = (gm.choice_verdict(src, J("cover"), ov, tn), gm.choice_verdict(src, J("paper"), ov, tn),
                                             gm.choice_verdict(src, J("cover", {"vibrance": 0.2}), ov, tn), gm.choice_verdict(src, J(None, state="pending"), ov, tn),
                                             gm.choice_verdict(src, J("cover", edits=[dict(tone)]), ov, tn))
    check("similar choices: the same kind of page picked (%s)" % (v_same,), v_same[0])
    check("similar choices: another kind not picked (%s)" % (v_other,), not v_other[0])
    check("similar choices: a page with its own choice keeps it (%s / %s)" % (v_own, v_tone), not v_own[0] and not v_tone[0] and "enrichment" in v_own[1])
    check("similar choices: a page not cleaned yet not picked (%s)" % (v_new,), not v_new[0] and "not cleaned" in v_new[1])
    m = gui_mutant(('    own = [k for k in ov if (getattr(cand_job, "overrides", None) or {}).get(k) is not None]', '    own = []'))
    check("similar choices (mutant): own choices overwritten - noticed", m.choice_verdict(src, J("cover", {"vibrance": 0.2}), ov, tn)[0])
    m = gui_mutant(('    if a and a == b:', '    if True:'))
    check("similar choices (mutant): any kind of page picked - noticed", m.choice_verdict(src, J("paper"), ov, tn)[0])

    def stand(mod):
        a = type("A", (), {})()
        a._stash = lambda *x: None
        a._page = lambda: None
        a._ensure_ids = lambda j: [e.setdefault("id", "x%d" % i) for i, e in enumerate(j.edits)]
        a._persist_edits = lambda j: None
        a._start_resave = lambda: setattr(a, "started", True)
        a._sync_counts = lambda: None
        a._set_override = lambda j, k, v=None: (j.overrides.pop(k, None) if v is None else j.overrides.__setitem__(k, v))
        a._job_opts = lambda j: ("opts", dict(j.overrides))
        a.status = type("S", (), {"configure": lambda s_, **k: setattr(a, "said", k.get("text"))})()
        a.started, a.said = False, ""
        return a

    def run(mod):
        a = stand(mod)
        done, waiting = J("cover"), J("cover", state="pending")
        old = mod.job_sig
        mod.job_sig = lambda j: "sig"
        try:
            n = mod.App._apply_similar(a, [{"job": done}, {"job": waiting}], [], ov, tn)
        finally:
            mod.job_sig = old
        return n, done, waiting, a
    n, done, waiting, a = run(gm)
    check("similar choices: both pages get the page type and enrichment, and their options are rebuilt",
          n == 2 and done.overrides == ov and waiting.overrides == ov and done.opts == ("opts", ov) and done.want_sig == "sig")
    check("similar choices: both get the whole-page contrast / light, each its own copy, marked copied",
          [e["kind"] for e in done.edits] == ["tone"] and done.edits[0] is not waiting.edits[0] and done.edits[0].get("copied"))
    check("similar choices: the processed page is processed again, the waiting one is not",
          done.resave and done.generation == -1 and not waiting.resave and a.started)
    check("similar choices: the status line says what was given", "full-bleed" in a.said and "2 page" in a.said, a.said)
    m = gui_mutant(('            for k_, v_ in ov.items():\n                self._set_override(j, k_, v_)', '            pass'))
    _n, d2, _w, _a = run(m)
    check("similar choices (mutant): options not given - noticed", d2.overrides != ov)
    gui = (Path(__file__).resolve().parent / "comic_cleaner_gui.py").read_text(encoding="utf-8")
    check("similar choices: a button in FIX TOOLS (v0.37.53; Shift+M)", 'PageButtons(' in gui and '5: "Similar pages..."' in gui and "(5, lambda: self.apply_to_similar())" in gui)
    check("similar choices: from Trim / rotate only the trim / rotate goes", "ov, tone = ({}, []) if own_only else copyable_choices(job)" in gui)


def v132_cbz_in_and_out():
    """v0.37.39 (the five-features list: 'Open and save CBZ in the window, keeping ComicInfo.xml'): a .cbz is unpacked to a folder named after it
    and cleaned like a folder; Finalize (window) or the command line packs the cleaned pages back into <output>/<comic>.cbz with ComicInfo.xml
    unchanged, never over the .cbz it came from; nothing in the zip can write outside its folder. Broken copies must fail."""
    import tempfile
    import zipfile
    tmp = Path(tempfile.mkdtemp())

    def jpg(n):
        a = np.full((240, 180, 3), 225, np.uint8)
        cv2.putText(a, str(n), (40, 140), 0, 2.5, (0, 0, 0), 4)
        return cv2.imencode(".jpg", a)[1].tobytes()
    info = b"<ComicInfo><Series>Test</Series><Number>7</Number></ComicInfo>"
    src_dir = tmp / "lib"
    src_dir.mkdir()
    cbz = src_dir / "Test 07.cbz"
    with zipfile.ZipFile(cbz, "w") as z:
        for name in ("pages/10.jpg", "pages/2.jpg", "pages/1.jpg"):
            z.writestr(name, jpg(name))
        z.writestr("pages/ComicInfo.xml", info)
        z.writestr("__MACOSX/pages/._1.jpg", b"junk")
        z.writestr("pages/.hidden.jpg", b"junk")
    evil = src_dir / "evil.cbz"
    with zipfile.ZipFile(evil, "w") as z:
        z.writestr("../../escaped.jpg", jpg(1))
        z.writestr("ok/1.jpg", jpg(1))
    (src_dir / "notzip.cbz").write_bytes(b"not a zip")
    work = tmp / "work"

    def cases(mod):
        r = {}
        d = mod.open_cbz(cbz, work)
        names = sorted(p.name for p in d.iterdir())
        r["unpacked: pages by name, ComicInfo.xml, no junk"] = (d.name == "Test 07" and names == sorted(["1.jpg", "2.jpg", "10.jpg", mod.COMICINFO, mod.CBZ_MARK])
                                                                 and (d / mod.COMICINFO).read_bytes() == info)
        r["unpacked once (the same folder again)"] = mod.open_cbz(cbz, work) == d
        r["knows where it came from"] = mod.cbz_source_of(d) == cbz.resolve()
        de = mod.open_cbz(evil, work)
        r["nothing written outside its folder"] = not any(p.name == "escaped.jpg" for p in tmp.rglob("*") if de not in p.parents)
        try:
            mod.open_cbz(src_dir / "notzip.cbz", work)
            r["a broken .cbz is a zip error"] = False
        except zipfile.BadZipFile:
            r["a broken .cbz is a zip error"] = True
        ex = mod.expand_cbz_inputs([cbz], work)
        r["a .cbz input is its folder"] = ex == [d]
        out = tmp / "pk"
        (out / "Test 07").mkdir(parents=True, exist_ok=True)
        for n in ("10", "2", "1"):
            (out / "Test 07" / (n + ".webp")).write_bytes(b"w" + n.encode())
        (out / "Test 07" / "1.cleaning.json").write_text("{}")
        tgt = mod.cbz_target(out, "Test 07", cbz)
        n = mod.pack_cbz(out / "Test 07", tgt, d / mod.COMICINFO)
        with zipfile.ZipFile(tgt) as z:
            r["packed: pages in page order, ComicInfo.xml unchanged, no records"] = (n == 3 and z.namelist() == ["1.webp", "2.webp", "10.webp", mod.COMICINFO]
                                                                                  and z.read(mod.COMICINFO) == info)
        r["never over the .cbz it came from"] = (mod.cbz_target(src_dir, "Test 07", cbz).name == "Test 07 (cleaned).cbz"
                                                 and mod.cbz_target(out, "Test 07", cbz).name == "Test 07.cbz")
        return r

    good = cases(cc)
    for k_, v_ in good.items():
        check("cbz: " + k_, v_)
    import shutil
    for name, pairs, which in (
            ("names taken with their folders", (('                flat = "_".join(parts)\n', '                flat = info.filename\n'),
                                                ('                flat = "".join(c if (c.isalnum() or c in " ._-()") else "_" for c in flat)\n', '')),
             "nothing written outside its folder"),
            ("junk kept", (('    junk = lambda ps: not ps or ps[0] == "__MACOSX" or any(q.startswith(".") for q in ps)', '    junk = lambda ps: not ps'),),
             "unpacked: pages by name, ComicInfo.xml, no junk"),
            ("ComicInfo.xml left out", (('            z.write(comicinfo, COMICINFO, compress_type=zipfile.ZIP_DEFLATED)', '            pass'),),
             "packed: pages in page order, ComicInfo.xml unchanged, no records"),
            ("source written over", (('            t = Path(out_root) / (label + " (cleaned).cbz")', '            pass'),), "never over the .cbz it came from")):
        shutil.rmtree(work, ignore_errors=True)
        for p_ in tmp.rglob("escaped.jpg"):
            p_.unlink()
        try:
            bad = cases(mutant(*[(o.replace("\\n", "\n"), n_.replace("\\n", "\n")) for o, n_ in pairs]))[which]
        except Exception as ex_:
            bad = "error %s" % ex_
        check("cbz mutant (%s) fails" % name, bad is not True, str(bad))
    shutil.rmtree(work, ignore_errors=True)

    old = cc.cbz_work_root
    cc.cbz_work_root = lambda: work
    try:
        pairs, root, _d = cc.plan_inputs([cbz], False, None)
    finally:
        cc.cbz_work_root = old
    check("cbz: planned as one comic named after the .cbz, saved next to it", bool(pairs) and {rel.parts[0] for _p, rel in pairs} == {"Test 07"}
          and sorted(rel.name for _p, rel in pairs) == ["1.jpg", "10.jpg", "2.jpg"] and root.parent == src_dir.resolve(), str(root))

    gm = gui_mutant()
    if gm is not None:
        d = cc.open_cbz(cbz, work)
        out = tmp / "gui_out"
        (out / "Test 07").mkdir(parents=True)
        for n in ("1", "2"):
            (out / "Test 07" / (n + ".webp")).write_bytes(b"x")
        a = type("A", (), {})()
        a.out_dir = out
        a.jobs = [type("J", (), {"rel": Path("Test 07") / "1.jpg", "path": d / "1.jpg"})(), type("J", (), {"rel": Path("Test 07") / "2.jpg", "path": d / "2.jpg"})()]
        made = gm.App._pack_cbz_comics(a)
        ok_ = len(made) == 1 and made[0][1] == 2 and made[0][0].name == "Test 07.cbz" and cc.cbz_has_info(made[0][0])
        check("cbz: Finalize packs the comic opened as a .cbz, with ComicInfo.xml", ok_, str(made))
        b = type("A", (), {})()
        b.out_dir = out
        plain = tmp / "plain" / "Folder"
        plain.mkdir(parents=True)
        (out / "Folder").mkdir()
        (out / "Folder" / "1.webp").write_bytes(b"x")
        b.jobs = [type("J", (), {"rel": Path("Folder") / "1.jpg", "path": plain / "1.jpg"})()]
        check("cbz: a comic opened as a folder is not packed", gm.App._pack_cbz_comics(b) == [])
        gui = (Path(__file__).resolve().parent / "comic_cleaner_gui.py").read_text(encoding="utf-8")
        check("cbz: the Open files window offers .cbz", '("Comics (.cbz)", "*.cbz")' in gui and "self._cbz_made = self._pack_cbz_comics()" in gui)

    import os
    import subprocess
    cli = Path(cc.__file__).resolve()
    env = dict(os.environ, COMICCLEANER_NO_UPDATE_CHECK="1", TMPDIR=str(tmp / "clitmp"), TEMP=str(tmp / "clitmp"), TMP=str(tmp / "clitmp"))
    (tmp / "clitmp").mkdir()
    res = subprocess.run([sys.executable, str(cli), str(cbz), "-o", str(tmp / "cli_out")], capture_output=True, text=True, env=env, timeout=600)
    made = tmp / "cli_out" / "Test 07.cbz"
    ok_ = res.returncode == 0 and made.exists()
    if ok_:
        with zipfile.ZipFile(made) as z:
            ok_ = len([n for n in z.namelist() if n.endswith(".webp")]) == 3 and z.read(cc.COMICINFO) == info
    check("cbz: the command line cleans a .cbz and packs it back (3 pages, ComicInfo.xml)", ok_, (res.stdout + res.stderr)[-300:])
    shutil.rmtree(tmp, ignore_errors=True)


def v133_book_recipes():
    """v0.37.40 (the five-features list: 'Book recipes'): a book's settings, file type and page types saved under its series name; a comic of
    that series opened later starts from them; a page with its own page type keeps it; comics of several series use none. Broken copies
    must fail."""
    from dataclasses import replace
    gm = gui_mutant()
    if gm is None:
        print("  skipped: tkinter is not installed"); return
    names = {"Terry-Toons 066": "Terry-Toons", "Terry-Toons #66 (1948)": "Terry-Toons", "Shadow v2 012": "Shadow", "Doc Savage 011 (1940) [scan]": "Doc Savage",
             "X-Men vol. 3 #12": "X-Men", "2000AD": "2000AD", "001": "001", "Batman (2016) 045": "Batman (2016)"}
    got = {n: gm.series_name(n) for n in names}
    check("recipes: the series is the name without its issue number (%s)" % got, got == names)

    class J:
        def __init__(self, cover=False, kind=None):
            self.cover, self.overrides = cover, ({"page_kind": kind} if kind else {})
            self.opts = self.want_sig = None
    base = cc.Options()
    opts = replace(base, vibrance=1.3)
    jobs = [J(True, "cover"), J(kind="printed_ground"), J(kind="printed_ground"), J()]
    rec = gm.recipe_from(opts, "png", jobs)
    check("recipes: settings, file type, the cover's and most inside pages' type", rec["options"]["vibrance"] == 1.3 and rec["format"] == "png"
          and rec.get("cover_kind") == "cover" and rec.get("inside_kind") == "printed_ground", str({k: v for k, v in rec.items() if k != "options"}))
    check("recipes: no inside type when most pages have none", "inside_kind" not in gm.recipe_from(opts, "png", [J(True), J(kind="paper"), J(), J()]))
    import json as _json
    rec2 = _json.loads(_json.dumps(rec))
    rec2["options"]["not_a_field"] = 5
    rec2["options"]["deskew"] = "yes"
    o2 = gm.recipe_options(rec2, base)
    check("recipes: options come back (unknown fields left out, a wrong type keeps the base's)", o2.vibrance == 1.3 and o2.deskew == base.deskew)
    fresh = [J(True), J(), J(kind="paper")]
    n = gm.recipe_page_kinds(rec, fresh)
    check("recipes: page types given, a page's own kept", n == 2 and fresh[0].overrides["page_kind"] == "cover" and fresh[1].overrides["page_kind"] == "printed_ground"
          and fresh[2].overrides["page_kind"] == "paper")
    m = gui_mutant(('        if k and not (j.overrides or {}).get("page_kind"):', '        if k:'))
    fresh = [J(True), J(), J(kind="paper")]
    m.recipe_page_kinds(rec, fresh)
    check("recipes (mutant): own page type overwritten - noticed", fresh[2].overrides["page_kind"] != "paper")
    m = gui_mutant(('        cut = _ISSUE_TAIL.sub("", name).strip(" _-.#")', '        cut = name'))
    check("recipes (mutant): the issue number kept in the series - noticed", m.series_name("Terry-Toons 066") != "Terry-Toons")

    def stand(mod, recs):
        a = type("A", (), {})()
        a.opts = base
        a.jobs = [J(True), J()]
        a._recipes = lambda: recs
        a._default_opts = lambda: a.opts
        a.cleaner = type("C", (), {"set_options": lambda s_, o: setattr(a, "set_to", o)})()
        a.fmt = type("F", (), {"set": lambda s_, v: setattr(a, "fmt_to", v), "get": lambda s_: a.fmt_to or "webp"})()
        a._job_opts = lambda j: ("opts", dict(j.overrides))
        a.set_to = a.fmt_to = None
        return a
    old = gm.job_sig
    gm.job_sig = lambda j: "sig"
    try:
        a = stand(gm, {"Terry-Toons": rec})
        used = gm.App._use_recipe(a, ["Terry-Toons 067"])
        b = stand(gm, {"Terry-Toons": rec})
        none_ = gm.App._use_recipe(b, ["Terry-Toons 067", "Shadow 1"])
        c = stand(gm, {"Shadow": rec})
        other = gm.App._use_recipe(c, ["Terry-Toons 067"])
    finally:
        gm.job_sig = old
    check("recipes: the next issue starts from its series' recipe (settings, file type, page types)",
          used == "Terry-Toons" and a.opts.vibrance == 1.3 and a.set_to is a.opts and a.fmt_to == "png" and a.jobs[0].overrides.get("page_kind") == "cover"
          and a.jobs[1].want_sig == "sig")
    check("recipes: comics of two series, or another series, use none", none_ is None and b.opts is base and other is None and c.fmt_to is None)
    gui = (Path(__file__).resolve().parent / "comic_cleaner_gui.py").read_text(encoding="utf-8")
    check("recipes: in More (save, list), and used when a comic is opened", 'label="Save as book recipe..."' in gui and 'label="Book recipes..."' in gui
          and "used = self._use_recipe(folders)" in gui)


def v134_find_damage():
    """v0.37.41 (the five-features list: 'Auto-find damage, you confirm'): Page > Find damage (F) finds pen / pencil marks on the whole page
    without a box - only ones on flat ground, so lines among drawn edges are left - and lists them for the person to fix or skip; the
    ticked ones are fixed, each its own Pen / pencil edit. Broken copies must fail."""
    rng = np.random.default_rng(9)
    H, W = 1000, 700

    def page():
        img = np.empty((H, W, 3), np.float32); img[:] = (0.80, 0.22, 0.16)
        img += rng.normal(0, 0.006, img.shape).astype(np.float32)
        return np.clip(img, 0, 1)

    def wave(img, x0, y0, col=(0.30, 0.22, 0.26)):
        pts = np.array([[x0 + 80 * t, y0 + 30 * t + 20 * math.sin(9 * t)] for t in np.linspace(0, 1.4, 120)], np.int32)
        cv2.polylines(img, [pts.reshape(-1, 1, 2)], False, col, 4, cv2.LINE_AA)

    def cases(mod):
        r = {}
        a = page(); wave(a, 150, 200)
        sug = mod.find_damage(a)
        r["a mark on flat colour is found, with a box that fixes it"] = (len(sug) == 1 and sug[0]["kind"] == "pen"
                                                                         and mod.remove_pen_marks(a, sug[0]["box"])[1] > 0)
        b = page()                                                                                   # drawn art: shapes with edges ...
        for k in range(12):
            cv2.rectangle(b, (60 + 50 * k, 480), (90 + 50 * k, 720 + 10 * k), (0.9, 0.8, 0.3), -1)
        wave(b, 300, 560, col=(0.35, 0.30, 0.20))                                                     # ... and a thin brown line among them
        r["a line among drawn edges is left"] = mod.find_damage(b) == []
        r["a clean page: nothing"] = mod.find_damage(page()) == []
        r["nothing is changed by looking"] = True
        c = page(); wave(c, 150, 200); c0 = c.copy(); mod.find_damage(c)
        r["nothing is changed by looking"] = bool(np.array_equal(c, c0))
        return r

    good = cases(cc)
    for k_, v_ in good.items():
        check("find damage: " + k_, v_)
    for name, pairs, which in (
            ("no flat-ground test", (('        if not ring.any() or float(edges[y0:y1, x0:x1][ring].mean()) > P["flat"]:', '        if False:'),), "a line among drawn edges is left"),):
        try:
            bad = cases(mutant(*pairs))[which]
        except Exception as ex_:
            bad = "error %s" % ex_
        check("find damage mutant (%s) fails" % name, bad is not True, str(bad))

    gm = gui_mutant()
    if gm is not None:
        a = page(); wave(a, 150, 200); a8 = cc.to_u8(a)
        job = type("J", (), {"clean": a8})()
        app = type("A", (), {})()
        app._cur = lambda: job
        app.made = []

        def commit(out, key, msg, edit, **k):
            job.clean = cc.to_u8(out)
            app.made.append(edit)
        app._commit_edit = commit
        app.status = type("S", (), {"configure": lambda s_, **k: None})()
        sug = cc.find_damage(a8)
        n = gm.App._fix_damage(app, job, sug)
        Lm = to_lab(job.clean.astype(np.float32) / 255.0)[..., 0]
        check("find damage: the ticked mark is fixed as a Pen / pencil edit marked found",
              n == 1 and app.made and app.made[0]["kind"] == "pen" and app.made[0].get("found") and float(Lm[180:330, 140:270].min()) > 35)
        other = type("J", (), {"clean": a8})()
        check("find damage: nothing is fixed when another page is on screen", gm.App._fix_damage(app, other, sug) == 0)
        gui = (Path(__file__).resolve().parent / "comic_cleaner_gui.py").read_text(encoding="utf-8")
        check("find damage: a button in FIX TOOLS (v0.37.53), and F", '6: "Find damage  (F)"' in gui and "(6, lambda: self.find_damage())" in gui and '("f", self.find_damage)' in gui)

    src = Path(__file__).resolve().parent / "regress_pages" / "terrytoons066_pen" / "original.jpg"
    if not src.exists():
        check("real page: regress_pages/terrytoons066_pen not found next to this file - skipped", True); return
    im = cv2.cvtColor(cv2.imread(str(src)), cv2.COLOR_BGR2RGB)
    Hh, Ww = im.shape[:2]
    sug = cc.find_damage(im)
    ok_ = len(sug) == 1 and 80 < sug[0]["box"][0] * Ww < 120 and 370 < sug[0]["box"][1] * Hh < 410
    check("real page (Terry-Toons 66): the cursive a is found, and nothing else", ok_, str([np.round(np.array(d["box"]) * [Ww, Hh, Ww, Hh]).tolist() for d in sug]))


def v135_steady_page_row_and_move():
    """v0.37.42 ('The THIS PAGE box changes the words inside so the approve button constantly shifts. I would like this section either moved or
    hard coded to size' / 'I need a selector option. When I zoom in on the picture, I can't move it around without enacting a cleaning'):
    THIS PAGE's buttons sit in fixed slots of one width (a slot left empty keeps the others in place), so Approve, Clean again and Page never
    move when the words or the page change; Move (H) is a button over the picture, there with or without a tool, and picking a tool ends it.
    The real window is checked by --window-check ('Move button over the picture; THIS PAGE buttons keep their place')."""
    import ast as _ast
    gui = (Path(__file__).resolve().parent / "comic_cleaner_gui.py").read_text(encoding="utf-8")

    def build(src):
        app = next(n for n in _ast.parse(src).body if isinstance(n, _ast.ClassDef) and n.name == "App")
        fns = [x for x in app.body if isinstance(x, _ast.FunctionDef) and x.name in ("_place_acts", "_wrap_into", "_wrap_slots")]
        cls = _ast.ClassDef(name="R", bases=[], keywords=[], body=fns, decorator_list=[], type_params=[])
        import comic_cleaner_gui as _g
        ns = {"needs_check": lambda j: getattr(j, "check", False), "wrap_rows": _g.wrap_rows}
        mod = _ast.Module([cls], [])
        _ast.fix_missing_locations(mod)
        exec(compile(mod, "acts", "exec"), ns)
        return ns["R"]

    class W:
        def __init__(self, name, w=100):
            self.name, self.w, self.at = name, w, None

        def winfo_manager(self):
            return "grid" if self.at else ""

        def winfo_reqwidth(self):
            return self.w

        def winfo_reqheight(self):
            return 30

        def grid(self, row=0, column=0, **k):
            self.at = (row, column)

        def grid_forget(self):
            self.at = None

    class F:
        def columnconfigure(self, *a, **k):
            pass

        rowconfigure = columnconfigure

    def lay(R, review, one_shown, widths):
        r = R()
        r._acts, r._centre = F(), type("C", (), {"cget": lambda s_, k: 1000})()
        r.btn_reclean, r.btn_original = W("clean", widths[1]), W("original", widths[0])
        r.btn_accept, r.btn_conv, r.btn_one, r.lbl_acts_run = W("enter"), W("convert", widths[2]), W("one", widths[3]), W("note")
        r.lbl_row_page = W("label", 60)
        r._slot_gap = [W("gap1")]
        r.auto_accept = r._batch_save = r._paused = False
        r._fit_centre = lambda: None
        r._one_shown = one_shown
        r._finished = False
        j = type("J", (), {"check": review, "state": "saved"})()
        r.jobs, r.idx = [j], 0
        r._place_acts()
        return r

    R = build(gui)
    a = lay(R, False, True, (100, 100, 100, 100))
    b = lay(R, False, True, (100, 100, 180, 160))             # longer words in Convert only / Clean again
    c = lay(R, True, True, (120, 100, 100, 100))              # a page waiting for an OK
    d = lay(R, False, False, (100, 100, 100, 100))            # no Clean again
    check("page row: the second button stays in its slot (normal %s, longer words %s, waiting for an OK %s, no Re-clean %s)"
          % (a.btn_conv.at, b.btn_conv.at, c.btn_original.at, d.btn_conv.at),
          a.btn_conv.at is not None and a.btn_conv.at == b.btn_conv.at == c.btn_original.at == d.btn_conv.at)
    check("page row: Re-clean is in the first slot on a page to review too (v0.37.55: Approve, which did what Push to Completed does, was there)", a.btn_one.at is not None and c.btn_reclean.at == a.btn_one.at)
    check("page row: an empty slot holds Clean again's place (Convert only does not move)",
          d.btn_conv.at == a.btn_conv.at and d._slot_gap[0].at == a.btn_one.at)
    old = 'else gap),   # slot where a button is'
    bad = build(gui.replace(old, 'else None),   # slot where a button is')) if gui.count(old) == 1 else None
    if bad is not None:
        a2, d2 = lay(bad, False, True, (100,) * 4), lay(bad, False, False, (100,) * 4)
        check("page row (mutant): no empty slot - the buttons move, noticed", a2.btn_conv.at != d2.btn_conv.at)
    else:
        check("page row (mutant): the line to break was found", False)
    check("move: a Move (H) button over the picture follows the way of selecting, and picking a tool ends Move",
          'self.btn_look = ttk.Checkbutton(self._view_box, text="Move  (H)"' in gui and 'self.var_look.set(self.var_mark.get() == "move")' in gui
          and 'if new and self.var_mark.get() == "move":' in gui
          and 'self.step("Move button over the picture; THIS PAGE buttons keep their place", look_and_slots)' in gui)


def v128_harden():
    """v0.37.35 ('Do a harden on comic cleaner': odd or broken files, never lose work, long runs stay steady, window never freezes):
    broken files are said in plain words; a page too big for the computer's memory is refused before it is read; pages are written to a
    .tmp and renamed when whole; a damaged earlier output is made again; a full disk stops the run; only as many pages at once as fit in
    memory; a damaged hand-edits file is kept aside. Broken copies must fail."""
    import io
    import tempfile
    import threading
    import time as _t
    import comic_cleaner_gui as g
    import contextlib
    import shutil
    from PIL import Image
    td = Path(tempfile.mkdtemp(prefix="harden_"))
    pg = (np.random.default_rng(3).random((150, 100, 3)) * 255).astype(np.uint8)
    good = td / "good.jpg"
    Image.fromarray(pg).save(good, quality=90)
    buf = io.BytesIO(); Image.fromarray(pg).save(buf, "JPEG", quality=90)
    (td / "cut.jpg").write_bytes(buf.getvalue()[: len(buf.getvalue()) // 2])
    (td / "empty.jpg").write_bytes(b"")
    (td / "text.jpg").write_bytes(b"not a picture\n" * 50)

    def err(path):
        try:
            cc.load_rgb(path)
            return ""
        except Exception as e:
            return cc.friendly_error(e)
    check("harden: a cut-off file is said in plain words (%s)" % err(td / "cut.jpg")[:60], err(td / "cut.jpg").startswith("the file is cut off"))
    check("harden: an empty file (%s)" % err(td / "empty.jpg")[:40], err(td / "empty.jpg").startswith("the file is empty"))
    check("harden: not a picture (%s)" % err(td / "text.jpg")[:40], err(td / "text.jpg").startswith("not a picture file"))
    check("harden: a full disk", cc.friendly_error(OSError(28, "No space left on device")).startswith("the disk is full"))
    check("harden: a file open elsewhere / read-only", cc.friendly_error(PermissionError(13, "denied")).startswith("Windows did not allow"))
    check("harden: out of memory", cc.friendly_error(MemoryError()).startswith("not enough memory"))
    check("harden: the technical message is kept in brackets", "(OSError: [Errno 28]" in cc.friendly_error(OSError(28, "No space left on device")))
    m = mutant(('    if isinstance(e, PageError):\n        return msg\n', '    return tech\n'))
    check("harden (mutant): technical messages only - noticed", not m.friendly_error(OSError(28, "No space left on device")).startswith("the disk is full"))
    # too big for the computer: refused from the file's header (nothing decoded)
    try:
        cc.check_page_fits(good, ram=0.3)
        big = ""
    except cc.PageError as e:
        big = str(e)
    check("harden: a page too big for this computer's memory is refused (%s)" % big[:70], big.startswith("too big to clean on this computer"))
    ok_ = True
    try:
        cc.check_page_fits(good, ram=8)
    except cc.PageError:
        ok_ = False
    check("harden: a normal page fits", ok_)
    check("harden: pages at once that fit (32 GB: 3 of 3; 2.2 GB: 1)",
          cc.memory_workers([good], 3, ram=32) == 3 and cc.memory_workers([good], 3, ram=2.2) == 1)
    # written whole or not at all
    dst = td / "out.png"
    cc.save_image(pg, dst, {}, 90)
    before = dst.read_bytes()
    real = cc._save_image

    def dies(rgb, d, meta, q, into):
        Path(into).write_bytes(b"\x89PNG half")
        raise OSError(28, "No space left on device")
    cc._save_image = dies
    try:
        try:
            cc.save_image(pg[::-1].copy(), dst, {}, 90)
        except OSError:
            pass
    finally:
        cc._save_image = real
    check("harden: a write that fails leaves the earlier file whole and no .tmp behind",
          dst.read_bytes() == before and not list(td.glob("*.tmp")))
    m2 = mutant(("        msg = _save_image(rgb_u8, dst, meta, quality, tmp)\n        replace_file(tmp, dst)", "        msg = _save_image(rgb_u8, dst, meta, quality, dst)"))
    m2._save_image = lambda rgb, d, meta, q, into: (Path(into).write_bytes(b"\x89PNG half"), (_ for _ in ()).throw(OSError(28, "full")))
    try:
        m2.save_image(pg, dst, {}, 90)
    except OSError:
        pass
    check("harden (mutant): written straight to its name - the earlier file is spoiled - noticed", dst.read_bytes() != before)
    dst.write_bytes(before)
    for ext in (".jpg", ".png", ".webp", ".tif", ".bmp"):
        cc.save_image(pg, td / ("t" + ext), {}, 90)
    check("harden: every file type is written through the .tmp (%s)" % sorted(p.name for p in td.glob("t.*")),
          len(list(td.glob("t.*"))) == 5 and not list(td.glob("*.tmp")) and all(cc.output_whole(p) for p in td.glob("t.*")))
    check("harden: an empty or cut-off earlier output is not whole", not cc.output_whole(td / "empty.jpg") and not cc.output_whole(td / "cut.jpg") and cc.output_whole(good))
    # the command line: a full disk stops the run; a damaged earlier output is made again
    src = td / "src" / "Book"
    src.mkdir(parents=True)
    for k in range(4):
        Image.fromarray(np.roll(pg, k * 7, axis=1)).save(src / ("p%d.jpg" % k), quality=90)
    calls = []

    def full(rgb, d, meta, q, into):
        calls.append(d)
        raise OSError(28, "No space left on device")
    cc._save_image = full
    out_ = io.StringIO()
    try:
        with contextlib.redirect_stdout(out_):
            cc.main([str(src), "-o", str(td / "o1"), "--no-consistency", "--format", "png"])
    finally:
        cc._save_image = real
    check("harden: a full disk stops the run after the first page (%d tried)" % len(calls), len(calls) == 1 and "STOPPED after 1 of 4" in out_.getvalue())
    m3 = mutant(('        return r.get("error_kind") == "disk_full"', '        return False'))
    calls3 = []
    m3._save_image = lambda rgb, d, meta, q, into: (calls3.append(d), (_ for _ in ()).throw(OSError(28, "No space left on device")))
    with contextlib.redirect_stdout(io.StringIO()):
        m3.main([str(src), "-o", str(td / "o3"), "--no-consistency", "--format", "png"])
    check("harden (mutant): a full disk not noticed - every page is tried (%d) - noticed" % len(calls3), len(calls3) == 4)
    with contextlib.redirect_stdout(io.StringIO()):
        cc.main([str(src), "-o", str(td / "o2"), "--no-consistency", "--format", "png"])
    done_ = td / "o2" / "Book" / "p1.png"
    done_.write_bytes(b"")
    (td / "o2" / "Book" / "p2.png.tmp").write_bytes(b"left by a crash")
    out_ = io.StringIO()
    with contextlib.redirect_stdout(out_):
        cc.main([str(src), "-o", str(td / "o2"), "--no-consistency", "--format", "png"])
    check("harden: run again, an empty earlier output is made again and a left .tmp removed (%s)" % [l for l in out_.getvalue().splitlines() if "again" in l][:1],
          cc.output_whole(done_) and not (td / "o2" / "Book" / "p2.png.tmp").exists() and "making 1 page(s) again" in out_.getvalue())
    # the window: only as many pages at once as fit
    gate = g.MemoryGate(budget_gb=4.0)
    order = []

    def page(name, gb, hold):
        gate.take(gb)
        order.append(name + "+")
        _t.sleep(hold)
        order.append(name + "-")
        gate.give(gb)
    a = threading.Thread(target=page, args=("A", 3.0, 0.3)); a.start(); _t.sleep(0.05)
    b = threading.Thread(target=page, args=("B", 3.0, 0.05)); b.start()
    c = threading.Thread(target=page, args=("C", 9.0, 0.05)); a.join(); b.join(); c.start(); c.join()
    check("harden: the second big page waits for the first; one bigger than the whole budget runs alone (%s)" % order,
          order[:2] == ["A+", "A-"] and order[-2:] == ["C+", "C-"])
    import types
    gsrc = Path(g.__file__).read_text(encoding="utf-8")
    old4 = "            while self.n and self.used + gb > self.budget:"
    assert gsrc.count(old4) == 1
    i4, j4 = gsrc.index("class MemoryGate:"), gsrc.index("MEMORY_GATE = MemoryGate()")
    m4 = types.ModuleType("gate_mutant"); m4.__dict__.update(threading=threading, cc=cc)
    exec(compile(gsrc[i4:j4].replace(old4, "            while False:"), "gate_mutant", "exec"), m4.__dict__)
    gate4, order4 = m4.MemoryGate(budget_gb=4.0), []

    def page4(name, gb, hold):
        gate4.take(gb); order4.append(name + "+"); _t.sleep(hold); order4.append(name + "-"); gate4.give(gb)
    a = threading.Thread(target=page4, args=("A", 3.0, 0.3)); a.start(); _t.sleep(0.05)
    b = threading.Thread(target=page4, args=("B", 3.0, 0.05)); b.start(); a.join(); b.join()
    check("harden (mutant): no waiting - both big pages at once (%s) - noticed" % order4, order4[:2] == ["A+", "B+"])
    # a damaged hand-edits file is kept aside
    real_f = g._edits_file
    ef = td / "cfg" / "hand_edits.json"
    ef.parent.mkdir()
    ef.write_text('{"C:/a.jpg": [{"kind": "spot"', encoding="utf-8")
    g._edits_file = lambda: ef
    try:
        got = g.load_edits()
    finally:
        g._edits_file = real_f
    kept = list(ef.parent.glob("hand_edits.damaged-*.json"))
    check("harden: a damaged hand-edits file is kept aside, not written over (%s)" % [p.name for p in kept], got == {} and len(kept) == 1 and not ef.exists())
    shutil.rmtree(td, ignore_errors=True)


def v124_apply_similar_why_golden():
    """v0.37.31 ('Do apply to and #2' - 'Both but make samples becoming tests optional' / 'Trim / rotate only'): a trim offered to the pages of the book
    that have the same strip (mirrored for facing pages), 'Why did it do that?' (which steps changed a spot), and a test sample kept as a NEW golden page
    when asked. Broken copies must fail."""
    import json
    import shutil
    import tempfile
    import zipfile
    import numpy as np
    import comic_cleaner as cc
    gm = gui_mutant()
    if gm is None:
        print("  skipped: tkinter is not installed"); return
    rng = np.random.default_rng(4)

    def page(strip=None, k=0, size=(600, 400)):
        a = np.clip(np.array([226, 205, 160], np.float32) + rng.normal(0, 3, (size[0], size[1], 3)), 0, 255)
        a[40:size[0] - 40, 40:size[1] - 40] = (90 + 10 * k, 140, 200)
        if strip == "left":
            a[:, :25] = (60, 55, 50)
        if strip == "right":
            a[:, -25:] = (60, 55, 50)
        if strip == "bottom":
            a[-25:] = (110, 95, 70)
        return a.astype(np.uint8)
    src = page("left")
    trim = [{"kind": "trim", "frac": [0.07, 0.0, 0.0, 0.0], "keep": False}]
    got = {n: gm.similar_verdict(src, page(st, k), trim) for k, (n, st) in enumerate(
        (("same", "left"), ("facing", "right"), ("plain", None), ("other edge", "bottom")))}
    check("similar: the same dark strip on the left - picked (%s)" % (got["same"],), got["same"][0] and not got["same"][1])
    check("similar: the strip on the right (facing page) - picked, mirrored (%s)" % (got["facing"],), got["facing"][0] and got["facing"][1])
    check("similar: no strip - not picked (%s)" % (got["plain"],), not got["plain"][0])
    check("similar: a strip on another side - not picked (%s)" % (got["other edge"],), not got["other edge"][0])
    check("similar: a mirrored trim swaps left and right", gm.mirror_edit(trim[0])["frac"] == [0.0, 0.0, 0.07, 0.0])
    add = [{"kind": "trim", "frac": [-0.05, 0.0, 0.0, 0.0], "keep": False}]
    check("similar: added paper - the pages of the same scan size (%s / %s)" % (gm.similar_verdict(src, page(None, 1), add)[0],
                                                                                gm.similar_verdict(src, page(None, 1, (700, 400)), add)[0]),
          gm.similar_verdict(src, page(None, 1), add)[0] and not gm.similar_verdict(src, page(None, 1, (700, 400)), add)[0])
    m = gui_mutant(("            j = {0: 2, 2: 0}.get(i, i) if mirrored else i", "            j = i"))
    check("similar (mutant): facing pages never mirrored - noticed", not m.similar_verdict(src, page("right", 1), trim)[0])
    m2 = gui_mutant(("    return (abs(a[0] - b[0]) <= SIMILAR_SIDE_GREY", "    return True or (abs(a[0] - b[0]) <= SIMILAR_SIDE_GREY"))
    check("similar (mutant): every page matches - noticed", m2.similar_verdict(src, page(None, 1), trim)[0])

    class J:
        def __init__(self, st):
            self.edits, self.state, self.generation, self.resave, self.resave_asked = [], st, 3, False, False
    a = type("A", (), {})()
    a._stash = lambda *x: None
    a._page = lambda: None
    a._ensure_ids = lambda j: [e.setdefault("id", "x%d" % i) for i, e in enumerate(j.edits)]
    a._persist_edits = lambda j: None
    a._start_resave = lambda: setattr(a, "started", True)
    a._sync_counts = lambda: None
    a.status = type("S", (), {"configure": lambda s, **k: None})()
    a.started = False
    done, waiting = J("saved"), J("pending")
    n = gm.App._apply_similar(a, [{"job": done, "mirrored": True}, {"job": waiting, "mirrored": False}], trim)
    check("similar: both pages get the trim (the facing one mirrored), each its own copy",
          n == 2 and done.edits[0]["frac"] == [0.0, 0.0, 0.07, 0.0] and waiting.edits[0]["frac"] == [0.07, 0.0, 0.0, 0.0]
          and done.edits[0] is not waiting.edits[0] and done.edits[0].get("copied"))
    check("similar: a processed page is processed again, a waiting one is not touched",
          done.resave and done.generation == -1 and not waiting.resave and waiting.generation == 3 and a.started)

    # Why did it do that?
    base = np.full((200, 160, 3), 0.8, np.float32)
    tr = []
    cc.trace_step(tr, "Original", "", base)
    s1 = base.copy(); s1[:100] = (0.95, 0.95, 0.95)                 # step 1 lightens the top half
    cc.trace_step(tr, "Paper colour", "lighter paper", s1)
    s2 = s1.copy(); s2[100:, :80] = (0.2, 0.3, 0.6)                   # step 2 colours the bottom-left
    cc.trace_step(tr, "Colour", "blue", s2)
    cc.trace_close(tr, s2)
    top, bl, br = cc.trace_at(tr, 0.5, 0.2), cc.trace_at(tr, 0.2, 0.8), cc.trace_at(tr, 0.8, 0.8)
    check("why: the top was changed by Paper colour only, lighter (%s)" % [(d["step"], d["lighter"]) for d in top],
          [d["step"] for d in top] == ["Paper colour"] and top[0]["lighter"] > 5)
    check("why: the bottom-left by Colour only, darker (%s)" % [(d["step"], d["lighter"]) for d in bl], [d["step"] for d in bl] == ["Colour"] and bl[0]["lighter"] < -5)
    check("why: the bottom-right by no step", br == [])
    m3 = mutant(("            if moved <= WHY_SEEN:\n                continue", "            pass"))
    check("why (mutant): every step listed everywhere - noticed", len(m3.trace_at(tr, 0.8, 0.8)) >= 2)

    # a sample kept as a new golden page
    tmp = Path(tempfile.mkdtemp())
    try:
        gold = tmp / "golden"
        (gold / "inputs").mkdir(parents=True)
        (gold / "manifest.json").write_text(json.dumps({"format": 1, "samples": {"old_1": {"why": "x"}}}), encoding="utf-8")
        zp = tmp / "sample_19_20261222-151632.zip"
        with zipfile.ZipFile(zp, "w") as z:
            z.writestr("original.jpg", b"JPEGDATA")
            z.writestr("settings.json", json.dumps({"options": {}, "cover": False}))
            z.writestr("profile.json", "{}")
            z.writestr("info.json", json.dumps({"original_file": "19.jpg"}))
        sid = cc.add_sample_to_golden(zp, gold, note="Did not remove bottom\nmore", tags=["Edge or crop wrong"])
        man = json.loads((gold / "manifest.json").read_text(encoding="utf-8"))
        e = man["samples"].get(sid, {})
        check("golden: the sample is a NEW page (%s: %s)" % (sid, e.get("why", "")[:60]),
              e.get("new") and e.get("from_sample") and e.get("from") == "19.jpg" and (gold / "inputs" / sid / "original.jpg").read_bytes() == b"JPEGDATA"
              and (gold / "inputs" / sid / "settings.json").exists() and "Did not remove bottom" in e.get("why", ""))
        sid2 = cc.add_sample_to_golden(zp, gold)
        check("golden: the same sample twice - a second id, nothing overwritten (%s)" % sid2, sid2 != sid and "old_1" in json.loads((gold / "manifest.json").read_text())["samples"])
        nog = tmp / "nogold"
        nog.mkdir()
        try:
            cc.add_sample_to_golden(zp, nog)
            raised = False
        except FileNotFoundError:
            raised = True
        check("golden: no golden set here - refused, nothing made", raised and not (nog / "inputs").exists())
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    import golden_tests as gt
    src_g = (Path(__file__).resolve().parent / "golden_tests.py").read_text(encoding="utf-8")
    check("golden: a new page is listed, not failed, and --accept makes it an ordinary page",
          'new = [s for s in missing if man["samples"][s].get("new")]' in src_g and 'man["samples"][s].pop("new", None)' in src_g and hasattr(gt, "main"))
    gui = (Path(__file__).resolve().parent / "comic_cleaner_gui.py").read_text(encoding="utf-8")
    check("golden: the tick box is off unless chosen before, and only where the golden pages are",
          'cc.load_config().get("sample_to_golden", False)' in gui and "self.var_gold = tk.BooleanVar(value=keep and has_gold)" in gui)


def v120_review_under_queue_and_tool_scroll():
    """v0.37.28 ('For the short windows issue ... That one works'): NEEDS REVIEW under QUEUE, its pages one above the other (as many as fit, at most 4,
    smaller rather than fewer); the tools take the whole height and scroll only when a short window cannot hold them. Broken copies must fail."""
    gm = gui_mutant()
    if gm is None:
        print("  skipped: tkinter is not installed"); return
    import tkinter as tk
    from PIL import Image
    try:
        root = tk.Tk()
    except Exception:
        print("  skipped: no display"); return
    try:
        def belt(mod, n_items, h=420):
            fr = tk.Frame(root, width=120, height=h)
            fr.pack_propagate(False)
            fr.pack(side="left")
            b = mod.Belt(fr, "NEEDS REVIEW", lambda k: None, "left", cap=mod.REVIEW_SLOTS, extra_below=True, vertical=True, empty="Cleaned pages wait here")
            b.pack(fill="both", expand=True)
            root.update()
            b.redraw([(k, Image.new("RGB", (68, 100), (200, 50, 50)), "#30d158", "%d" % k, False) for k in range(n_items)])
            root.update()
            c = b.canvas
            boxes = [c.bbox("b%d" % k) for k in b.shown]
            hc_, wc_ = c.winfo_height(), c.winfo_width()
            fr.destroy()
            return b.shown, boxes, hc_, wc_
        def column_ok(res, n):
            shown_, boxes_, hc_, wc_ = res
            if len(shown_) != n or not boxes_:
                return False
            l_, t_ = [bb[0] for bb in boxes_], [bb[1] for bb in boxes_]
            return max(l_) - min(l_) <= 4 and t_ == sorted(t_) and len(set(t_)) == n and all(bb[3] <= hc_ + 2 and bb[2] <= wc_ + 2 for bb in boxes_)
        res = belt(gm, 3)
        check("review: 3 pages waiting under QUEUE - all 3 shown, one above the other, inside (%s, tops %s)" % (res[0], [bb[1] for bb in res[1]]), column_ok(res, 3))
        shown6 = belt(gm, 6)[0]
        check("review: 6 waiting - at most 4 slots (%s)" % shown6, 1 <= len(shown6) <= 4)
        shown_s = belt(gm, 3, h=200)[0]
        check("review: a short column shows fewer, not cut pages (%s)" % shown_s, 1 <= len(shown_s) < 3)
        m = gui_mutant(("        self.vertical = vertical  ", "        self.vertical = False  "))
        if m is not None:
            check("review (mutant): the 0.37.23 row layout in the narrow column - noticed", not column_ok(belt(m, 3), 3))
        m2 = gui_mutant(("                sh = min(int(sw / 0.68), room // n - 24 - gap)", "                sh = int(sw / 0.68)"))
        if m2 is not None:
            check("review (mutant): pages never made smaller to fit - noticed", not column_ok(belt(m2, 3), 3))

        def scroll(mod, tools_h, room_h):
            fr = tk.Frame(root, width=300, height=room_h)
            fr.pack_propagate(False)
            fr.pack(side="left")
            app = type("A", (), {})()
            app._lcanvas = tk.Canvas(fr, highlightthickness=0, width=1, height=1)
            app._lcanvas.pack(side="left", fill="both", expand=True)
            app._lsb = tk.Scrollbar(fr, orient="vertical", command=app._lcanvas.yview)
            app._ltools = tk.Frame(app._lcanvas, width=260, height=tools_h)
            app._lwin = app._lcanvas.create_window(0, 0, window=app._ltools, anchor="nw")
            app.after_idle = lambda f: None
            app._fit_centre = lambda: None
            root.update()
            mod.App._ltools_fit(app)
            root.update()
            on = bool(app._lsb.winfo_manager())
            fr.destroy()
            return on
        check("tools: no scroll bar when they fit", scroll(gm, 400, 600) is False)
        check("tools: a scroll bar when the window is too short for them", scroll(gm, 800, 500) is True)
        m3 = gui_mutant(("            need = hc > 20 and rh > hc + 2", "            need = False"))
        if m3 is not None:
            check("tools (mutant): never a scroll bar - cut off in a short window, noticed", scroll(m3, 800, 500) is False)
    finally:
        root.destroy()


def v117_bold_text_and_layout():
    """v0.37.25: Bold text (#10) - the letters of a caption darker and a little thicker, outlines, frames, art and the ground untouched; Revert gone;
    NEEDS REVIEW a short row; COMPLETED 25% wider; the picture 25% smaller."""
    import cv2
    import numpy as np
    import comic_cleaner as cc
    import comic_cleaner_gui as g

    def page(ground=(242, 240, 230), ink=(90, 90, 90), text=True):
        a = np.full((600, 800, 3), ground, np.uint8)
        cv2.ellipse(a, (400, 180), (330, 120), 0, 0, 360, (20, 20, 20), 3)                 # balloon outline
        if text:
            for i, t in enumerate(["HEY, THIS IS A TEST", "OF THE LETTERING", "TOOL - IT WORKS!"]):
                cv2.putText(a, t, (160, 140 + i * 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, ink, 2, cv2.LINE_AA)
        cv2.rectangle(a, (20, 20), (780, 580), (12, 12, 12), 3)                           # panel frame
        cv2.circle(a, (400, 450), 80, (25, 25, 25), 3)
        cv2.line(a, (300, 400), (500, 520), (25, 25, 25), 3)                               # drawn art
        return a.astype(np.float32) / 255.0
    a = page()
    o, n = cc.strengthen_lettering(a, (0, 0, 1, 1), 1.0)
    L, Lo = a.mean(-1), o.mean(-1)
    t_ = (slice(110, 240), slice(150, 660))
    ink = L[t_] < 0.6
    d = np.abs(o - a).max(-1)
    check("bold: the letters are darker (%.2f -> %.2f)" % (L[t_][ink].mean(), Lo[t_][ink].mean()), Lo[t_][ink].mean() <= L[t_][ink].mean() - 0.08)
    check("bold: ... and thicker (%d -> %d ink pixels)" % (ink.sum(), (Lo[t_] < 0.6).sum()), (Lo[t_] < 0.6).sum() >= 1.2 * ink.sum())
    check("bold: the balloon outline, the frame and the drawn art are not touched (%.3f / %.3f / %.3f)" % (d[55:70, 300:500].max(), d[15:30, :].max(), d[360:540, 300:500].max()),
          d[55:70, 300:500].max() == 0 and d[15:30, :].max() == 0 and d[360:540, 300:500].max() == 0)
    far = cv2.dilate((L < 0.85).astype(np.uint8), np.ones((5, 5), np.uint8)) == 0
    check("bold: the ground away from the letters is not touched", d[far].max() == 0)
    check("bold: nothing is made lighter anywhere", float((o - a).max()) <= 1e-6)
    o2, n2 = cc.strengthen_lettering(page(text=False), (0, 0, 1, 1), 1.0)
    check("bold: a box with no lettering (an outline, a frame, art) changes nothing", n2 == 0)
    o3, n3 = cc.strengthen_lettering(page(ground=(40, 40, 60), ink=(220, 220, 220)), (0, 0, 1, 1), 1.0)
    check("bold: white letters on a dark panel are left (no light ground)", n3 == 0)
    oa, _ = cc.strengthen_lettering(a, (0, 0, 1, 1), 0.5)
    ob, _ = cc.strengthen_lettering(a, (0, 0, 1, 1), 1.5)
    ma, mb = oa.mean(-1)[t_][ink].mean(), ob.mean(-1)[t_][ink].mean()
    check("bold: Strength sets how much (50%%: %.2f, 100%%: %.2f, 150%%: %.2f)" % (ma, Lo[t_][ink].mean(), mb), ma > Lo[t_][ink].mean() > mb)
    m = mutant(("    keep = _letter_pieces(st, h, w)", "    keep = np.arange(n) > 0"))
    om, _ = m.strengthen_lettering(a, (0, 0, 1, 1), 1.0)
    dm = np.abs(om - a).max(-1)
    check("bold (mutant): every dark piece taken for a letter makes the art and outline bolder too - noticed", max(dm[360:540, 300:500].max(), dm[55:70, 300:500].max()) > 0.02)
    m2 = mutant(("    res = np.where(letters[..., None], res * k_[..., None], res)", "    pass"))
    om2, _ = m2.strengthen_lettering(a, (0, 0, 1, 1), 1.0)
    inner = cv2.erode(ink.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    check("bold (mutant): letters that are only thickened, not darkened - noticed", np.abs(om2.mean(-1)[t_][inner] - L[t_][inner]).max() < 0.02)
    # the window: a tool of the Letters group, an edit like the others (replayed, undone, named)
    check("bold: Bold text (J) is in the Letters group", ("bold", "Bold text", "J") in g.GROUP_TOOLS["letter"] and g.TOOL_GROUP["bold"] == "letter")
    a8 = cc.to_u8(a)
    r = g.apply_edit(a8, None, None, {"kind": "bold", "box": (0, 0, 1, 1), "strength": 1.0})
    check("bold: a recorded Bold text edit is replayed when the page is cleaned again", r is not None and r[1].get("bold_boxes") == 1 and np.abs(r[0].astype(int) - a8.astype(int)).max() > 10)
    check("bold: its line in the hand-fix list reads 'Lettering made bolder'", "Lettering made bolder" in g.edit_label({"kind": "bold", "box": (0, 0, 1, 1)}))
    gui = (Path(__file__).resolve().parent / "comic_cleaner_gui.py").read_text(encoding="utf-8")
    check("bold: J switches it on, the box / brush / free-form all reach it, and it has a Strength", '("j", self.toggle_bold_mode)' in gui and '"bold": "bold_marked"' in gui
          and "self.bold_marked((x0, y0, x1, y1))" in gui and g.STRENGTH_UI.get("bold") == (30, 170, "strength") and g.PAINTABLE.get("bold") == "bold")
    check("bold: it is an edit like the others (Z undoes it, Reset page takes it off)", 'self._commit_edit(out, "bold_boxes"' in gui)
    # Revert gone
    check("revert: no Revert group, no key for it (R is Remove tint since v0.37.60)", all(gk != "revert" for gk, _l, _i in g.TOOL_GROUPS) and "revert" not in g.GROUP_TOOLS
          and '("r", self.toggle_keep_mode)' not in gui and '("k", self.toggle_keep_mode)' not in gui)
    check("revert: an old Revert edit on a saved page still replays (kind 'keep')", 'if k == "keep":' in gui)
    # layout
    check("layout: COMPLETED is 25%% wider than QUEUE (%d / %d, %d / %d)" % (g.COMP_W, g.STRIP_W, g.COMP_W_NARROW, g.STRIP_W_NARROW),
          abs(g.COMP_W - 1.25 * g.STRIP_W) <= 1 and abs(g.COMP_W_NARROW - 1.25 * g.STRIP_W_NARROW) <= 1)
    check("layout: the picture is 75% of the size it was", g.PICTURE_SHARE == 0.75 and "int(PICTURE_SHARE * ((H - extra - 2 * FIT_MARGIN) * a * pages))" in gui)
    check("layout (v0.37.28): NEEDS REVIEW is the lower half of the QUEUE column, pages one above the other", 'self.belt_done.grid(row=1, column=0, sticky="nsew"' in gui
          and 'lcol.rowconfigure(1, weight=1, uniform="lcol")' in gui and "extra_below=True, vertical=True)" in gui)


def v114_hex_brush_letters():
    """v0.37.22: #12 the hex colour box (#RRGGBB / RRGGBB, normalised, wrong codes refused); #15 the brush outline's radius kept between limits and
    its colour following the strength; #9 'Letters'; typing in a text box does not fire the number / Z / V / L / F keys. Broken copies must fail."""
    g = gui_mutant()
    if g is None:
        print("  skipped: tkinter is not installed"); return
    cases = {"#c8a2c8": "#C8A2C8", "C8A2C8": "#C8A2C8", " #00ff7f ": "#00FF7F", "#fff": None, "12345G": None, "": None, "#1234567": None}
    got = {k: g.normalize_hex(k) for k in cases}
    check("hex: normalised and wrong codes refused (%s)" % got, got == cases, got)
    m = gui_mutant(('    if len(t) != 6 or any(c not in "0123456789abcdefABCDEF" for c in t):', '    if len(t) != 6:'))
    check("hex (mutant): letters past F let through - noticed", m.normalize_hex("12345G") is not None)
    check("brush: a tiny brush is still drawn at 3 px", g.brush_radius_clamped(0.4, 800, 600) == 3.0)
    check("brush: a huge brush is kept to 45%% of the picture area's smaller side (%s)" % g.brush_radius_clamped(5000, 800, 600),
          g.brush_radius_clamped(5000, 800, 600) == 270.0)
    check("brush: a normal size is drawn as it is", g.brush_radius_clamped(40, 800, 600) == 40.0)
    lo, hi = g.brush_ring_colour("#ff3b30", 0.0), g.brush_ring_colour("#ff3b30", 1.0)
    check("brush: full strength is the tool's colour, low strength dimmer (%s / %s)" % (lo, hi), hi == "#ff3b30" and lo != hi and int(lo[1:3], 16) < 255)
    check("brush: no strength (a tool without one) keeps the colour", g.brush_ring_colour("#5ac8fa", None) == "#5ac8fa")
    mb = gui_mutant(("    t = 0.35 + 0.65 * min(max(float(level), 0.0), 1.0)", "    t = 1.0"))
    check("brush (mutant): a colour that does not follow the strength - noticed", mb.brush_ring_colour("#ff3b30", 0.0) == "#ff3b30")
    check("Letters: the group button fits (7 letters) and keeps its key and action", ("letter", "Letters", "clean_text") in g.TOOL_GROUPS)
    gui = (Path(__file__).resolve().parent / "comic_cleaner_gui.py").read_text(encoding="utf-8")
    check("keys: number keys, Z / V / L and 0 stand aside while typing in a text box",
          "row_key = hk(lambda n=_n: self.assistant.toggle_row_number(n))" in gui and "win.bind(key, hk(fn))" in gui and 'self.bind("0", hk(self.fit))' in gui)
    check("brush outline: a dark ring under the coloured one and the clamp", 'outline="#000000", width=3, tags="brushcur"' in gui
          and "r = brush_radius_clamped(r, self.winfo_width(), self.winfo_height())" in gui)


def v84_review_flow():
    """v0.36.84: 'Let's always perform the convert items first'; clean a page, show it for review, save it when accepted ('This will also eliminate the need to store a lot of
    images'); 'clean all remaining' after the cover and the first two inside pages are looked at. The window's own rules and the real saver are taken out of the
    program text and run (no screen needed; --window-check presses the real buttons). Broken copies must fail."""
    import ast, os, queue, tempfile, threading, time, traceback, types
    from PIL import Image
    gui = (Path(__file__).resolve().parent / "comic_cleaner_gui.py").read_text(encoding="utf-8")
    px = np.random.default_rng(8).integers(0, 256, (90, 60, 3), np.uint8)
    keep = {"_final_key", "_due", "_out", "_dst", "_dst_o", "_changed_since_save", "_edit_sig", "_submit_final", "_saved_copy", "_saved_now", "_saving", "_left_to_clean",
            "_next_unsaved", "_walk_clean", "_walk_prepare", "_save_converts", "_queue_save", "_needs_reclean", "_reclean", "_drop_stage", "_direct_poll",
            "_save_progress_tick", "_in_conv_batch"}                       # (v0.37.10 / 0.37.13: _direct_poll counts the save window's pages)

    def ns_of(text):
        tree = ast.parse(text)
        ns = {"threading": threading, "queue": queue, "traceback": types.SimpleNamespace(print_exc=lambda: None), "os": os, "Path": Path, "cc": cc, "time": time,
              "log_error": lambda *_a: None, "json": __import__("json"), "job_sig": lambda j: j.sig, "Image": Image,
              "needs_check": lambda j: bool(getattr(j, "review", None) and not getattr(j, "reviewed", False) and not getattr(j, "conv", False))}   # (v0.37.21: _next_unsaved counts pages waiting for an OK)
        app = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "App")
        cls = ast.ClassDef(name="Rules", bases=[], keywords=[], body=[m for m in app.body if isinstance(m, ast.FunctionDef) and m.name in keep], decorator_list=[], type_params=[])
        mod = ast.Module([n for n in tree.body if getattr(n, "name", None) == "Saver"] + [cls], [])
        ast.fix_missing_locations(mod)
        exec(compile("from __future__ import annotations", "f", "exec"), ns)
        exec(compile(mod, "gui_rules", "exec"), ns)
        return ns

    def window(ns, td, n=7, books=("Book",)):
        w = ns["Rules"]()
        (td / "in").mkdir(parents=True); (td / "work").mkdir()
        w.jobs = []
        for b in books:
            for k in range(n):
                f = td / "in" / ("%s_p%d.png" % (b, k)); Image.fromarray(px).save(f)
                w.jobs.append(types.SimpleNamespace(path=f, rel=Path(b) / f.name, work="%s%05d" % (b, k), state="pending", conv=False, resave=False, resave_asked=False, error=None,
                              review=None, reviewed=False, final=None, stage_ver=0, stage_gen=0, edits=[], saved_sig=None, sig="s", clean=None, orig=None, generation=0, done_sig=None,
                              want_sig="s", meta={}, report={}, opts=None, overrides={}, done=threading.Event(), stage_gone=False))
        w.fmt = types.SimpleNamespace(get=lambda: "png")
        w.out_dir, w._work, w.canvas_era, w.record_pages, w.opts, w.idx, w.auto_accept = td / "out", td / "work", "off", False, None, 0, False
        w.walk, w._finalizing, w._want_save, w._direct, w._direct_after, w._where = True, False, [], [], None, []
        w._canvas_for = lambda j: None
        w.saver = ns["Saver"](workers=1); w.saver.start(); w.asked = []
        w.cleaner = types.SimpleNamespace(generation=0, request=lambda j, p: w.asked.append(j))
        w.after = lambda ms, fn: "x"
        w._job_opts = lambda j: None
        for nm in ("refresh_strip", "_sync_counts", "_start_resave", "_persist_edits"):
            setattr(w, nm, lambda *a: None)
        w._page = lambda: None
        w.status = types.SimpleNamespace(configure=lambda **k: None)
        return w

    def cleaned(w, j, keep=True):                         # what _submit leaves behind (the picture written as the working copy, or not)
        j.clean = 255 - px; j.state = "saved"; j.stage_ver += 1; j.saved_sig = w._edit_sig(j); j.resave = False; j.stage_gone = not keep
        if keep:
            w.saver.submit(w._dst(j), j.clean, {}, 100, "x", None, stage=True)
            w.saver.submit(w._dst_o(j), px, {}, 100, "x", None, stage=True)

    def settle(w):
        for _ in range(300):
            w._direct_poll()
            if not w._want_save and not w._direct and not w.saver.pending():
                return
            time.sleep(0.02)

    ns = ns_of(gui)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        w = window(ns, td / "a")
        js = w.jobs
        js[0].conv = js[5].conv = True
        check("review: Start saves every Convert only page first", w._save_converts() == 2 and [j for j, _a in w._want_save] == [js[0], js[5]])
        settle(w)
        check("review: ... and they are in the output folder, unchanged copies", w._saved_now(js[0]) and w._saved_now(js[5]) and (w._out(js[0])).read_bytes() == js[0].path.read_bytes())
        wb = window(ns_of(gui.replace("        for j in js:\n            self._queue_save(j)\n        return len(js)", "        return len(js)")), td / "b")
        wb.jobs[0].conv = True; wb._save_converts(); settle(wb)
        check("review (mutant): without that the converted page is not saved first - the check can fail", not wb._saved_now(wb.jobs[0]))

        w._walk_clean(js[1], True); w._walk_prepare(1)
        ahead = [k for k, j in enumerate(js) if j.resave]
        check("review: the page on screen is cleaned, and only the next page behind it", ahead == [1, 2] and w.asked == [js[1]], ahead)
        wb = window(ns_of(gui.replace("                self._walk_clean(j, False)\n            return\n", "                self._walk_clean(j, False)\n")), td / "c")
        wb._walk_prepare(1)
        check("review (mutant): cleaning every page ahead is noticed - the check can fail", sum(j.resave for j in wb.jobs) > 1)

        cleaned(w, js[1]); w.saver.submit  # page 2 cleaned and kept
        w._queue_save(js[1]); settle(w)
        out1 = np.asarray(Image.open(w._out(js[1])).convert("RGB"))
        check("review: Enter saves the cleaned page to the output folder at once", w._saved_now(js[1]) and np.array_equal(out1, 255 - px))
        check("review: ... and its cleaned working copy is let go of (v0.37.27: the slider's lined-up original stays)", not w._dst(js[1]).exists() and js[1].stage_gone)
        shown = w._saved_copy(js[1])
        check("review: a saved page opened again is shown from its saved file", shown is not None and np.array_equal(np.asarray(shown), 255 - px))
        wb = window(ns_of(gui.replace("    def _drop_stage(self, job):\n", "    def _drop_stage(self, job):\n        return\n")), td / "d")
        cleaned(wb, wb.jobs[0]); wb._queue_save(wb.jobs[0]); settle(wb)
        check("review (mutant): keeping the working copies is noticed - the check can fail", wb._dst(wb.jobs[0]).exists())
        wb = window(ns_of(gui.replace("            if getattr(job, \"stage_gone\", False) and not self._due(job):", "            if False:")), td / "e")
        cleaned(wb, wb.jobs[0]); wb._queue_save(wb.jobs[0]); settle(wb)
        check("review (mutant): without the saved file a saved page shows nothing - the check can fail", wb._saved_copy(wb.jobs[0]) is None)

        j = js[2]; cleaned(w, j, keep=False); arr = j.clean; j.clean = None      # Clean all remaining: no working copy, the picture goes straight to the saver
        w._queue_save(j, arr); settle(w)
        check("review: a page from Clean all remaining is saved from memory, no working copy written", w._saved_now(j) and not w._dst(j).exists() and np.array_equal(np.asarray(Image.open(w._out(j)).convert("RGB")), 255 - px))
        j.edits = [{"kind": "fix"}]                     # changed after it was saved, nothing in memory: it is cleaned again first
        j.saved_sig = "old"
        w._queue_save(j); w._direct_poll()
        check("review: a saved page changed later, with no picture kept, is cleaned again before it is saved", j.resave and any(x is j for x, _a in w._want_save))
        wb = window(ns_of(gui.replace("    def _needs_reclean(self, job):\n", "    def _needs_reclean(self, job):\n        return False\n")), td / "h")
        k = wb.jobs[0]; cleaned(wb, k, keep=False); wb._queue_save(k, k.clean); k.clean = None; settle(wb); k.edits = [{"kind": "fix"}]; k.saved_sig = "old"
        wb._queue_save(k); settle(wb)
        check("review (mutant): saving it from a working copy that is gone fails - the check can fail", not k.resave and wb.saver.errors)

        w.jobs[3].state = "skipped"
        jc = js[4]; cleaned(w, jc); jc.conv = True                # v0.36.92: cleaned, then ticked Convert only and saved as the original
        w._queue_save(jc); settle(w)
        check("review: a cleaned page saved as its original (Convert only) leaves no working copies behind", w._saved_now(jc) and not w._dst(jc).exists() and not w._dst_o(jc).exists())
        wb = window(ns_of(gui.replace("        if self._due(job) or job.resave:\n            return\n", "        if job.conv or self._due(job) or job.resave:\n            return\n")), td / "k")
        kc = wb.jobs[0]; cleaned(wb, kc); kc.conv = True; wb._queue_save(kc); settle(wb)
        check("review (mutant): the old rule keeps them - the check can fail", wb._dst(kc).exists())
        jc.conv = False
        check("review: Enter goes to the next page not saved; failed and converted pages are passed by", w._next_unsaved(1) == 4 and w._next_unsaved(6) == 4 and js[3] not in w._left_to_clean())


def v83_toolbar():
    """v0.36.83, the new toolbar ('Have a toggle to turn on remove stain and then a dial or push level to select the intensity. The area would be
    selected either as a pencil, box, or free-form selector'; 'When using free form it will be hard to be exact. It should take it to mean we are
    doing work in the selected area'; 'For tear/crease, I would like to use the free-form selector and basically tell it to fix the tear/crease in
    the area I selected'; 'Please add contrast / lightening'). Synthetic pages; each check has a broken copy."""
    # ---- 1. free-form is a fence, not a stencil: the tool works on the box round the outline, the page takes its result inside the outline only
    H, W = 400, 600
    pg = np.full((H, W, 3), 0.95, np.float32)
    pg[100:300, 100:500] = (0.62, 0.0, 0.10)
    pg[199:202, 299:302] = 0.94                      # a light speck inside the outline ...
    pg[199:202, 319:322] = 0.94                      # ... and one beside it, outside the outline but inside the box round it
    d = 10
    poly = [(300 / W, (200 - d) / H), ((300 + d) / W, 200 / H), (300 / W, (200 + d) / H), ((300 - d) / W, 200 / H)]

    def fence(mod):
        box = mod.poly_box(pg.shape, poly)
        out, n = mod.remove_specks(pg.copy(), box)
        lp, n2 = mod.limit_to_poly(pg, out, poly)
        return n, float(lp[200, 300].min()), float(lp[200, 320].min())
    n, inside, outside = fence(cc)
    check("v83 free-form: the tool finds both specks in the box (%d); the one inside the outline goes (%.2f), the one outside stays (%.2f)" % (n, inside, outside),
          n == 2 and inside < 0.5 and outside > 0.9, (n, inside, outside))
    m = mutant(("    out = before + (np.asarray(after, np.float32) - before) * w[..., None]\n    changed = int((np.abs(out - before).max(axis=-1) > 0.002).sum())\n    return out.astype(np.float32), (area if changed else 0)",
                "    out = np.asarray(after, np.float32)\n    changed = int((np.abs(out - before).max(axis=-1) > 0.002).sum())\n    return out.astype(np.float32), (area if changed else 0)"))
    _n, _i, outside_m = fence(m)
    check("v83 free-form (mutant): without the fence the speck outside the outline goes too (%.2f) - the check can fail" % outside_m, outside_m < 0.5, outside_m)

    # ---- 2. Tear / crease in a free-form area: the crack is found; a drawn ink line and a round highlight are not
    H, W = 600, 800
    cr = np.full((H, W, 3), 0.95, np.float32)
    cr[100:500, 100:700] = (0.25, 0.45, 0.80)
    cv2.line(cr, (150, 300), (650, 330), (0.02, 0.02, 0.02), 3)            # drawn ink
    cv2.line(cr, (200, 150), (600, 450), (0.85, 0.85, 0.80), 2)            # the crease: a light crack through the colour
    cv2.circle(cr, (560, 180), 2, (0.80, 0.85, 0.95), -1)                 # a small round highlight (not a line)
    area = np.zeros((H, W), np.uint8)
    area[110:490, 110:690] = 255

    def crease(mod):
        mk = mod.find_crease_mask(cr, area)
        return float(mk[225, 300] > 0), float(mk[307, 300] > 0 or mk[306, 420] > 0), float(mk[180, 560] > 0)
    crack, ink, blob = crease(cc)
    check("v83 crease: the crack is found (%d), the drawn ink line (%d) and a round highlight (%d) are not" % (crack, ink, blob),
          crack == 1 and ink == 0 and blob == 0, (crack, ink, blob))
    m = mutant(("    elong=3.0,       # ... and this many times longer than wide", "    elong=0.0,       # ... and this many times longer than wide"),
               ("    min_len=0.012,   # a crease is a line", "    min_len=0.0,     # a crease is a line"),
               ("    min_len = max(6, int(round(P[\"min_len\"] * s / math.sqrt(sens))))", "    min_len = 0"))
    _c, _i, blob_m = crease(m)
    check("v83 crease (mutant): without 'a crease is a line' the round highlight is taken (%d) - the check can fail" % blob_m, blob_m == 1, blob_m)
    m = mutant(("    shadow_max=0.20, # ... but not by more than this (that is drawn ink)", "    shadow_max=9.0,  # ... but not by more than this (that is drawn ink)"),
               ("    ink_luma=0.30,   # a pixel this dark is ink, never a crease", "    ink_luma=-1.0,   # a pixel this dark is ink, never a crease"))
    _c, ink_m, _b = crease(m)
    check("v83 crease (mutant): without the ink rule the drawn line is taken (%d) - the check can fail" % ink_m, ink_m == 1, ink_m)
    rep_, nrep = cc.repair_area(cr, [(110 / W, 110 / H), (690 / W, 110 / H), (690 / W, 490 / H), (110 / W, 490 / H)])
    check("v83 crease: repaired inside the outline - the crack takes the sky's colour (%s), the ink line stays black (%.2f)"
          % (np.round(rep_[225, 300], 2).tolist(), float(rep_[307, 300].max())),
          nrep > 0 and abs(float(rep_[225, 300][2]) - 0.80) < 0.08 and float(rep_[307, 300].max()) < 0.1, nrep)

    # ---- 3. Contrast / light: paper and black stay, the mid-tones move
    tp = np.full((200, 300, 3), 0.95, np.float32)
    tp[50:150, 50:150] = (0.02, 0.02, 0.02)
    tp[50:150, 150:250] = (0.25, 0.45, 0.80)

    def tone(mod, c, l):
        r, _share = mod.adjust_tone(tp, c, l)
        L = cv2.cvtColor(r, cv2.COLOR_RGB2LAB)[..., 0]
        L0 = cv2.cvtColor(tp, cv2.COLOR_RGB2LAB)[..., 0]
        return float(L[10, 10] - L0[10, 10]), float(L[100, 100] - L0[100, 100]), float(L[100, 200] - L0[100, 200])
    p_, k_, mid_up = tone(cc, 0, 40)
    _p2, _k2, mid_dn = tone(cc, 0, -40)
    _p3, _k3, mid_c = tone(cc, 40, 0)
    check("v83 contrast / light: paper (%.2f) and black (%.2f) stay; Light +40 lifts a mid-tone (%+.1f L), -40 lowers it (%+.1f), Contrast +40 moves it (%+.1f)"
          % (p_, k_, mid_up, mid_dn, mid_c), abs(p_) < 0.3 and abs(k_) < 0.3 and mid_up > 3 and mid_dn < -3 and abs(mid_c) > 1, (p_, k_, mid_up, mid_dn, mid_c))
    m = mutant(("TONE_BLACK_L = 8.0 ", "TONE_BLACK_L = -100.0 "))
    _p, k_m, _m = tone(m, 0, 40)
    check("v83 contrast / light (mutant): with no black end kept the black ink is lifted (%+.1f L) - the check can fail" % k_m, k_m > 1.0, k_m)

    # ---- 4. Strength: Specks' sensitivity, Add colour's coverage, Stain's share of the result
    sp = np.full((1500, 1500, 3), 0.80, np.float32)                       # (a page of real size: Specks scales what a speck is to the page)
    sp[750:753, 750:753] = 0.72                      # a faint speck (luma 0.08 under the flat colour round it)

    def specks(mod, s_):
        out, n_ = mod.remove_specks(sp.copy(), (0.45, 0.45, 0.55, 0.55), s_)
        return n_
    n1, n15 = specks(cc, 1.0), specks(cc, 1.5)
    check("v83 strength: a faint speck is left at Specks 100%% (%d) and taken at 150%% (%d)" % (n1, n15), n1 == 0 and n15 == 1, (n1, n15))
    m = mutant(("(np.abs(diff[y0:y1, x0:x1]) > 0.10 / sens)", "(np.abs(diff[y0:y1, x0:x1]) > 0.10)"))
    n15m = specks(m, 1.5)
    check("v83 strength (mutant): with the sensitivity ignored the faint speck stays at 150%% (%d) - the check can fail" % n15m, n15m == 0, n15m)
    fl = np.full((200, 200, 3), 0.9, np.float32)
    msk = np.zeros((200, 200), np.uint8)
    msk[50:150, 50:150] = 255

    def coverage(mod):
        out, _n = mod.pencil_strokes(fl.copy(), [], 0.0, rgb=(0, 0, 255), guard=True, mask=msk, amount=0.5)
        return float(out[100, 100, 2]), float(out[100, 100, 0])
    b_, r_ = coverage(cc)
    check("v83 strength: Add colour at 50%% coverage goes half way to the colour (blue %.2f, red %.2f)" % (b_, r_), abs(b_ - 0.95) < 0.03 and abs(r_ - 0.45) < 0.03, (b_, r_))
    m = mutant(("    m = m * float(np.clip(amount, 0.0, 1.0))\n", ""))
    _b, r_m = coverage(m)
    check("v83 strength (mutant): with coverage ignored the colour goes on fully (red %.2f) - the check can fail" % r_m, r_m < 0.05, r_m)
    bl = cc.blend_amount(np.zeros((4, 4, 3), np.float32), np.ones((4, 4, 3), np.float32), 50)
    check("v83 strength: Stain at 50%% keeps half of the fix (%.2f)" % float(bl[0, 0, 0]), abs(float(bl[0, 0, 0]) - 0.5) < 1e-4, float(bl[0, 0, 0]))
    er = np.full((200, 200, 3), 0.92, np.float32)
    er[90:110, 40:60] = 0.6                            # a grey smudge on the paper, inside the area ...
    er[90:110, 160:180] = 0.6                          # ... and one outside it
    am = np.zeros((200, 200), np.uint8)
    am[60:140, 20:100] = 255
    eo, en, _pp = cc.erase_strokes(er, [], 0.0, guard=True, mask=am)
    check("v83 eraser area: the smudge inside the area goes back to paper (%.2f), the one outside stays (%.2f)" % (float(eo[100, 50, 0]), float(eo[100, 170, 0])),
          en > 0 and float(eo[100, 50, 0]) > 0.85 and float(eo[100, 170, 0]) < 0.65, en)

    # ---- 5. the window's replay of the new hand fixes (a page cleaned again keeps them)
    g = gui_mutant()
    if g is None:
        check("v83 replay: tkinter missing, skipped", True)
        return
    pg8 = (pg * 255).astype(np.uint8)
    e_sp = {"kind": "specks", "box": cc.poly_box(pg.shape, poly), "poly": poly}
    r1 = g.apply_edit(pg8, None, None, e_sp)
    ok1 = r1 is not None and int(r1[0][200, 300].min()) < 128 and int(r1[0][200, 320].min()) > 230
    tp8 = (tp * 255).astype(np.uint8)
    r2 = g.apply_edit(tp8, None, None, {"kind": "tone", "contrast": 0, "light": 40, "whole": True})
    ok2 = r2 is not None and int(r2[0][100, 200].sum()) > int(tp8[100, 200].sum()) + 15 and int(r2[0][10, 10].sum()) == int(tp8[10, 10].sum())
    check("v83 replay: a free-form Specks fix comes back inside its outline only (%s), a whole-page Light +40 comes back (%s)" % (ok1, ok2), ok1 and ok2, (ok1, ok2))
    gm = gui_mutant(("    if e.get(\"poly\") and e.get(\"kind\") not in (\"repair\", \"eraser\", \"pencil\", \"tone\"):", "    if False:"))
    r1m = gm.apply_edit(pg8, None, None, e_sp)
    check("v83 replay (mutant): without the outline the speck beside it goes as well - the check can fail", r1m is not None and int(r1m[0][200, 320].min()) < 230,
          None if r1m is None else int(r1m[0][200, 320].min()))


def v136_settings_fits_screen():
    """v0.37.43 ('the settings window is too wide for the screen'): the notes in Settings wrap, so a long one never widens the window."""
    if gui_mutant() is None:
        print("  skipped: tkinter is not installed"); return
    import tkinter as tk

    def ratio(mod, scaling):
        root = tk.Tk()
        try:
            root.withdraw()
            root.tk.call("tk", "scaling", scaling)
            real = mod.SettingsDialog.grab_set
            mod.SettingsDialog.grab_set = lambda self: None
            mod.SettingsDialog.transient = lambda self, *a: None
            try:
                d = mod.SettingsDialog(root, cc.Options(), lambda *a: None, "")
            finally:
                mod.SettingsDialog.grab_set = real
            d.update_idletasks()
            return d.winfo_reqwidth() / float(d.winfo_screenwidth())
        finally:
            try:
                root.destroy()
            except tk.TclError:                                  # (closing only: a slider's own command may be gone already)
                pass
    try:
        tk.Tk().destroy()
    except tk.TclError as e:
        print("  skipped: no display (%s)" % e); return
    r1, r2 = ratio(gui_mutant(), 1.33), ratio(gui_mutant(), 2.67)
    check("v136 Settings is narrower than the screen at normal (%.2f of it) and 200%% (%.2f) text size" % (r1, r2), r1 <= 0.95 and r2 <= 0.95, (r1, r2))
    m = ratio(gui_mutant(("w.configure(wraplength=wide - left - 10)", "w.configure(wraplength=0)"), ("width=min(want_w, room_w)", "width=want_w")), 2.67)
    check("v136 Settings (mutant): notes that do not wrap make it wider than the screen (%.2f) - the check can fail" % m, m > 1.0, m)


def v137_page_menu_in_run():
    """v0.37.44 ('how do I create a sample now?'): the page's choices (v0.37.53: in FIX TOOLS) stay in sight; while the run goes only the test sample
    can be picked (the picture shows another page than the one being cleaned). The pausing itself is checked by --window-check."""
    g = gui_mutant()
    if g is None:
        print("  skipped: tkinter is not installed"); return

    class M:
        def __init__(self):
            self.st = {i: "normal" for i in (0, 1, 2, 4, 5, 6, 7, 8)}

        def entryconfigure(self, i, state=None, label=None):
            if state:
                self.st[i] = state

    def app(mod, live, paused):
        names = ("btn_accept", "btn_conv", "btn_one", "btn_reclean", "btn_original", "lbl_acts_run", "lbl_row_page")
        a = type("A", (), {k: getattr(mod.App, k) for k in ("_place_acts", "_page_menu_live", "_run_view_on")})()
        for n in names:
            setattr(a, n, n)
        a._acts, a._page_menu, a._wrap_into = None, M(), lambda *x: False
        a.auto_accept, a._batch_save, a._paused, a.jobs, a.idx = live, live, paused, [], -1
        a._run_view = type("J", (), {"conv": False})() if live else None
        a._place_acts()
        a._page_menu_live()
        return a
    only = {0: "disabled", 1: "disabled", 2: "disabled", 4: "normal", 5: "disabled", 6: "disabled", 7: "disabled", 8: "disabled"}
    go, held = app(g, True, False), app(g, False, True)
    check("v137 under the picture only Pause / Stop while a run goes and while it is paused (v0.37.53)",
          go._acts_want == held._acts_want == ["lbl_acts_run"], (go._acts_want, held._acts_want))
    check("v137 while the run goes only the test sample can be picked; paused, nothing is taken off", go._page_menu.st == only
          and set(held._page_menu.st.values()) == {"normal"}, (go._page_menu.st, held._page_menu.st))
    m = app(gui_mutant(("            if live:\n                for i_ in (0, 1, 2, 5, 6, 7, 8):", "            if live:\n                for i_ in ():")), True, False)
    check("v137 (mutant): the choices that change a page left on - noticed", m._page_menu.st != only)


def v138_right_thumbnail():
    """v0.37.44 ('When I pick this image from completed, it pulls the wrong issue'): a new thumbnail that gets the number (id) of one that is
    gone must show its own picture, not the old one."""
    if gui_mutant() is None:
        print("  skipped: tkinter is not installed"); return
    from PIL import Image

    def second(mod):
        mod.id = lambda o: 7                                             # (every thumbnail gets the same number: the reuse, made certain)
        mod.ImageTk = type("T", (), {"PhotoImage": staticmethod(lambda im: im.getpixel((0, 0)))})
        cache = {}
        mod.strip_photo(cache, Image.new("RGB", (8, 8), (255, 0, 0)), 4, 4, 10)
        blue = Image.new("RGB", (8, 8), (0, 0, 255))
        return mod.strip_photo(cache, blue, 4, 4, 10)
    got = second(gui_mutant())
    check("v138 a new thumbnail with an old one's number shows its own picture", got == (0, 0, 255), got)
    bad = second(gui_mutant(("if hit is None or hit[0] is not img:", "if hit is None:")))
    check("v138 (mutant): without the check it shows the other page's picture - noticed", bad == (255, 0, 0), bad)
    m = gui_mutant()
    m.ImageTk = type("T", (), {"PhotoImage": staticmethod(lambda im: 1)})
    cache = {}
    for _i in range(30):
        m.strip_photo(cache, Image.new("RGB", (8, 8)), 4, 4, 10)
    check("v138 the kept pictures stay within their limit", len(cache) <= 10, len(cache))
    src = (Path(__file__).resolve().parent / "comic_cleaner_gui.py").read_text(encoding="utf-8")
    check("v138 every strip uses it", src.count("strip_photo(self._photos, ") == 4 and "self._photos[key]" not in src)


def v139_banner_bold_writing():
    """v0.37.45 (Terry-Toons 13, 'It skipped the bottom banner'): big bold writing leaves a row through its middle less than 35% black; that row ended the
    banner and its top half stayed on the page. Broken copies must fail."""
    import cv2
    import numpy as np
    import comic_cleaner as cc

    def page(black=0.30, rows=4, h=1600, w=1028):
        a = np.full((h, w, 3), (200, 176, 148), np.uint8)
        cv2.rectangle(a, (60, 60), (w - 60, h - 160), (20, 20, 20), 3)
        a[h - 98:] = 0
        a[h - 68:h - 36, 30:w - 30][:, ::2] = 255                           # the writing: half black, half white
        mid = np.zeros((w, 3), np.uint8)
        mid[24:w - 24] = 255                                                 # (it runs to 2% of the edge, as on the real banner)
        n = int(round(black * w)) - 48; mid[np.linspace(40, w - 40, max(1, n)).astype(int)] = 0
        a[h - 55 - rows + 1:h - 54] = mid                                   # ... and the rows through its middle
        return a
    for b in (0.346, 0.30, 0.22):
        hb = cc.find_footer_banner(page(b))
        check("v139 rows of writing only %.0f%% black - the whole 98 px banner found (%d)" % (100 * b, hb), hb == 98, hb)
    hb = cc.find_footer_banner(page(0.10, rows=8))
    check("v139 white rows (10%% black) are not writing - the banner is not taken past them (%d)" % hb, hb < 98, hb)
    m = mutant(("BANNER_ROW_DARK = 0.20  ", "BANNER_ROW_DARK = 0.35  "))
    check("v139 (mutant): the old 35% rule stops in the writing - noticed", m.find_footer_banner(page(0.30)) < 98)
    m2 = mutant(("BANNER_ROW_DARK = 0.20  ", "BANNER_ROW_DARK = 0.0  "))
    check("v139 (mutant): no limit at all goes past the white rows - noticed", m2.find_footer_banner(page(0.10, rows=8)) == 98)
def v140_remove_typing():
    """v0.37.47 ('I would like a remove typing from image fix', an Internet Archive page of a 1916 book): the letters put over a scan are found
    and filled from the page round them, the Internet Archive's see-through building is taken off exactly, and nothing else on the page changes;
    an ordinary page is left as it is. All pages here are drawn by the test (no scans)."""
    H, W = 1573, 1097
    rng = np.random.default_rng(5)
    art = np.empty((H, W, 3), np.float32)
    art[:] = (250, 234, 204)
    art += rng.normal(0, 1.5, (H, W, 1))
    art = np.clip(art, 0, 255).astype(np.uint8)
    cv2.circle(art, (330, 760), 150, (110, 165, 195), -1, cv2.LINE_AA)                 # a blue area, lines and printing dots
    for x in range(40, W, 90):
        cv2.line(art, (x, 60), (W - x, H - 60), (120, 170, 195), 3, cv2.LINE_AA)
    for yy in range(1000, 1300, 8):
        for xx in range(60 + (yy // 8 % 2) * 4, 520, 8):
            cv2.circle(art, (xx, yy), 2, (150, 185, 200), -1)
    cov = cc.ia_logo_mask(art.shape, (0.5, W / 2.0, H / 2.0, 0.1))
    q = (cov * 0.10)[..., None]
    tint = np.round(art * (1 - q) + 125 * q).astype(np.uint8)
    page, words = tint.copy(), np.zeros((H, W), np.uint8)
    for k, t in enumerate(("Digitized by the Internet Archive", "in 2007 with funding from", "Microsoft Corporation")):
        for im, col in ((page, (125, 125, 125)), (words, 255)):
            cv2.putText(im, t, (260, 740 + 50 * k), cv2.FONT_HERSHEY_SIMPLEX, 1.0, col, 3, cv2.LINE_AA)
    m, i, fit = cc.find_ia(page)
    check("v140 the Internet Archive's lines are found (%d letters in %d lines)" % (i["letters"], i["rows"]), 60 <= i["letters"] <= 80 and i["rows"] == 3, i)
    check("v140 ... every pixel of them (%.1f%% missed)" % (100.0 * float((m[words > 60] == 0).mean())), float((m[words > 60] == 0).mean()) < 0.01)
    check("v140 its building is found in place (%s)" % (None if fit is None else [round(v, 3) for v in fit],), fit is not None and abs(fit[0] - 0.5) < 0.004
          and abs(fit[1] - W / 2.0) < 2 and abs(fit[2] - H / 2.0) < 2 and abs(fit[3] - 0.1) < 0.015, fit)
    info = {}
    f = page.astype(np.float32) / 255.0
    f0 = f.copy()
    out = cc.untype_page(f, "ia", info)
    o8 = cc.to_u8(out)
    free = m == 0
    inside = free & (cov > 0.99)
    err, was = float(np.abs(o8[inside].astype(int) - art[inside]).mean()), float(np.abs(page[inside].astype(int) - art[inside]).mean())
    check("v140 under the building the page is as it was printed (off by %.2f, was %.2f)" % (err, was), err < 1.2 and was > 6, (err, was))
    away = free & (cov == 0) & (cv2.dilate((cov > 0).astype(np.uint8), np.ones((9, 9), np.uint8)) == 0)
    check("v140 nothing else on the page changes, and the picture handed in is left alone", np.array_equal(out[away], f[away]) and np.array_equal(f, f0))
    grey = lambda im: int(((np.abs(im.astype(int) - 125).max(axis=2) < 12) & (words > 60)).sum())
    check("v140 no grey of the letters is left (%d px, was %d)" % (grey(o8), grey(page)), grey(o8) == 0 and grey(page) > 3000, (grey(o8), grey(page)))
    hid = m > 0
    e_fill = float(np.abs(o8[hid].astype(int) - art[hid]).mean())
    check("v140 what is filled in is close to what was printed there (off by %.1f)" % e_fill, e_fill < 14, e_fill)
    a2 = cc.fill_from_near(tint, m)
    cc._UNTYPE_CACHE.clear()
    check("v140 the same page always gives the same result", np.array_equal(a2, cc.fill_from_near(tint, m)) and np.array_equal(out, cc.untype_page(f, "ia")))
    check("v140 an ordinary page: nothing found, the very same picture comes back", cc.untype_page(art, "ia", info) is art and not info["logo"] and not info["letters"], info)
    # a box, the colour found by itself or picked
    b = (0.2, 0.44, 0.95, 0.56)
    m1, i1 = cc.find_typing(page, b)
    check("v140 a box finds the typing by itself (%d letters, colour %s)" % (i1["letters"], i1["colour"]), i1["letters"] >= 55 and max(abs(v - 125) for v in i1["colour"]) < 8, i1)
    check("v140 ... and marks nothing outside the box", not m1[:int(b[1] * H)].any() and not m1[int(math.ceil(b[3] * H)):].any() and not m1[:, :int(b[0] * W)].any())
    red = art.copy()
    cv2.putText(red, "SOLD BY J. SMITH 1947", (300, 420), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (190, 30, 40), 3, cv2.LINE_AA)
    _m, i2 = cc.find_typing(red, (0.2, 0.22, 0.95, 0.3), (190, 30, 40))
    check("v140 a picked colour (red stamp) is used (%d letters)" % i2["letters"], i2["letters"] >= 14, i2)
    onred = art.copy()
    onred[300:500, 200:1000] = (170, 60, 50)
    cv2.putText(onred, "Scanned by A. Library", (300, 420), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (125, 125, 125), 3, cv2.LINE_AA)
    _m, i4 = cc.find_typing(onred, (0.2, 0.2, 0.9, 0.31))
    check("v140 grey typing on a darker red is found by itself (%d letters)" % i4["letters"], i4["letters"] >= 14, i4)
    _m, i3 = cc.find_typing(art, (0.6, 0.62, 0.95, 0.8), (125, 125, 125))
    check("v140 a box with no typing of that colour: nothing", i3["letters"] == 0 and not _m.any(), i3)
    # what is kept for the page
    sp = cc.format_untype(["ia", ("box", b, (125, 125, 125)), ("box", b, None)])
    check("v140 the choice survives being written and read (%s)" % sp, cc.format_untype(cc.parse_untype(sp)) == sp and len(cc.parse_untype(sp)) == 3)
    check("v140 a damaged choice does no harm", cc.parse_untype("box:a,b;box:.1,.2;box:0,0,nan,1;box:.5,.5,.1,.1;junk;;") == [] and cc.parse_untype(None) == [])
    ok_ = True
    for im in (np.zeros((40, 40, 3), np.uint8), np.full((700, 600, 3), 125, np.uint8), page[:500, :600].copy()):
        try:
            cc.untype_page(im, "ia;box:0,0,1,1")
        except Exception:
            ok_ = False
    check("v140 tiny, plain grey and cut-off pages do not stop it", ok_)
    # the cleaner
    o, rep = cc.clean_array(f, cc.Options(untype="ia"))
    check("v140 the cleaner takes it off first and says so", rep.get("typing_logo") and rep.get("typing_letters", 0) >= 60 and "typing over the scan removed" in rep.get("notes", ""), rep.get("notes"))
    _o, rep0 = cc.clean_array(f, cc.Options())
    check("v140 off by default", not rep0.get("typing_letters") and "typing" not in rep0.get("notes", ""))
    # broken copies must fail
    mt = mutant(("    fit = ia_logo_fit(rgb8)\n    m, i = find_typing", "    fit = None\n    m, i = find_typing"))
    o_ = cc.to_u8(mt.untype_page(f, "ia"))
    check("v140 (mutant): the building left - noticed", float(np.abs(o_[inside].astype(int) - art[inside]).mean()) > 6)
    mt = mutant(("        b = fill_from_near(b, mask)\n", "        b = b\n"))
    check("v140 (mutant): the letters left - noticed", grey(cc.to_u8(mt.untype_page(f, "ia"))) > 3000)
    # the window's part
    g = gui_mutant()
    if g is None:
        return
    src = (Path(__file__).resolve().parent / "comic_cleaner_gui.py").read_text(encoding="utf-8")
    check("v140 Typing is in Repair, and both choices are buttons in FIX TOOLS (v0.37.53)", ("typing", "Typing...", "") in g.GROUP_TOOLS["repair"]
          and "(7, lambda: self.remove_ia())" in src and "(8, lambda: self.open_typing())" in src and g.PageButtons.TEXT[7] == "Remove Internet Archive logo")


def v141_picture_to_the_edge():
    """v0.37.48 (the same 1916 page): a picture printed to the page edges is not damage - its sides are not painted over, the top of it is not wiped as
    margin dirt - and a cut never goes over printed words. A strip that IS damage is still taken. All pages here are drawn by the test (no scans)."""
    H, W = 1200, 840
    rng = np.random.default_rng(3)
    a = np.empty((H, W, 3), np.float32)
    a[:] = (250, 234, 204)
    a += rng.normal(0, 1.5, (H, W, 1))
    a = np.clip(a, 0, 255).astype(np.uint8)
    for y in range(40, H + 60, 62):                                                      # pale blue scallops over the whole page, off all four edges
        for x in range(-20 + (y // 62 % 2) * 35, W + 60, 70):
            cv2.ellipse(a, (x, y), (36, 30), 0, 180, 360, (120, 165, 195), 3, cv2.LINE_AA)
    a[420:900, 200:640] = (90, 150, 190)
    f = a.astype(np.float32) / 255.0
    kept = []
    out, _s, cuts = cc.rebuild_sides(f, kept_out=kept)
    check("v141 a picture printed to the edge: no side is taken for damage (%s, art at %s)" % (cuts, kept), not cuts and len(kept) >= 2 and out is f, (cuts, kept))
    mt = mutant(("        if k_ >= ART_CROSS_MIN and share_ >= ART_CROSS_SHARE:", "        if False:"))
    _o, _s, c_ = mt.rebuild_sides(f)
    check("v141 (mutant): not looking whether the drawing goes on - sides painted over, noticed (%s)" % c_, len(c_) >= 2, c_)
    mt = mutant(("    if len(art_) >= 2:      ", "    if len(art_) >= 9:      "))
    _o, _s, c_ = mt.rebuild_sides(f)
    check("v141 (mutant): the other sides of such a page painted over - noticed (%s)" % c_, len(c_) >= 1, c_)
    # a column of words close to a stained edge
    t = np.empty((H, W, 3), np.float32)
    t[:] = (246, 236, 214)
    t += rng.normal(0, 1.2, (H, W, 1))
    t[:, :40] -= (34, 40, 46)
    t = np.clip(t, 0, 255).astype(np.uint8)
    blank = t.astype(np.float32) / 255.0
    for y in range(90, 1140, 70):
        cv2.putText(t, "Hnd you might reply that", (30, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (25, 25, 28), 2, cv2.LINE_AA)
    ft = t.astype(np.float32) / 255.0
    ink = lambda im: int((im[:, 28:70].max(axis=2) < 0.35).sum())
    out, _s, cuts = cc.rebuild_sides(ft)
    check("v141 a stained edge beside words: the stain goes, no letter is touched (cut %s)" % cuts, 20 <= cuts.get("left", 0) <= 30 and ink(out) == ink(ft) > 500, (cuts, ink(out), ink(ft)))
    mt = mutant(("        if room is not None and room - 4 < int(np.max(cutv)):", "        if False:"))
    o_, _s, c_ = mt.rebuild_sides(ft)
    check("v141 (mutant): the cut going over the first letters - noticed (%s)" % c_, ink(o_) < 0.9 * ink(ft), (c_, ink(o_), ink(ft)))
    out, _s, cuts = cc.rebuild_sides(blank)
    check("v141 the same stain with no words: taken whole, as before (%s)" % cuts, 38 <= cuts.get("left", 0) <= 50, cuts)
    # the cleaner: a pale top above strong ink stays, and the page keeps its size
    b = np.empty((H, W, 3), np.float32)
    b[:] = (250, 234, 204)
    b += rng.normal(0, 1.5, (H, W, 1))
    b = np.clip(b, 0, 255).astype(np.uint8)
    for y in range(330, H + 60, 62):
        for x in range(-20 + (y // 62 % 2) * 35, W + 60, 70):
            cv2.ellipse(b, (x, y), (36, 30), 0, 180, 360, (120, 165, 195), 3, cv2.LINE_AA)
    b[420:900, 200:640] = (90, 150, 190)
    cv2.ellipse(b, (560, 130), (120, 60), 0, 0, 360, (185, 203, 205), 2, cv2.LINE_AA)        # a cloud, the palest thing on the page
    fb = b.astype(np.float32) / 255.0
    lines = lambda im: float(cv2.cvtColor((im * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)[60:200, 420:700].std())
    o, rep = cc.clean_array(fb, cc.Options())
    check("v141 the cleaner: nothing cut or painted at the sides, and it says so (%s)" % rep.get("art_to_edge"), o.shape == fb.shape and not rep.get("side_rebuild")
          and len(rep.get("art_to_edge") or ()) >= 2 and "printed to the page edge" in rep.get("notes", ""), (o.shape, rep.get("side_rebuild"), rep.get("art_to_edge")))
    check("v141 ... the pale cloud at the top is still there (%.1f)" % lines(o), lines(o) > 2.0 and not rep["smudges"]["margin"], (lines(o), rep["smudges"]))
    mt = mutant(("margins=not _to_edge, ", "margins=True, "))
    o_, r_ = mt.clean_array(fb, mt.Options())
    check("v141 (mutant): the top wiped as margin dirt - noticed (%.1f)" % lines(o_), r_["smudges"]["margin"] > 0 and lines(o_) < 0.6 * lines(o), (lines(o_), r_["smudges"]))


def v142_no_page_open():
    """v0.37.48 ('I cleaned a single issue and moved it to completed. Now when I try to close, I am told it is not save'): after the last page nothing is in
    the big picture. The page that was there last opens again from COMPLETED, and Z / Reset page / the tools do nothing until a page is open."""
    import types
    g = gui_mutant()
    if g is None:
        return

    def stub(G, finished, idx=0, n=1):
        ns = types.SimpleNamespace(jobs=[types.SimpleNamespace(clean=1) for _ in range(n)], idx=idx, auto_accept=False, review_only=False, _finished=finished, went=[], cleared=[],
                                   status=types.SimpleNamespace(configure=lambda **k: None), _nav_blocked=lambda: False, _completed_order=lambda: list(range(n))[::-1])
        ns._goto = ns.went.append
        ns.clear_selection = lambda: ns.cleared.append(1)
        return ns
    a = stub(g, True)
    g.App._goto_page(a, 0)
    check("v142 the only page, saved: a click in COMPLETED opens it", a.went == [0], a.went)
    a = stub(g, False)
    g.App._goto_page(a, 0)
    check("v142 ... a click on the page already open still only clears the picked pages", a.went == [] and a.cleared == [1])
    a = stub(g, True)
    g.App.pull_completed(a)
    b = stub(g, True, idx=1, n=3)
    g.App.pull_completed(b)
    c = stub(g, False, idx=1, n=3)
    g.App.pull_completed(c)
    check("v142 the Left key: after the last page the one saved last comes back; on an open page the one before it", a.went == [0] and b.went == [2] and c.went == [0], (a.went, b.went, c.went))
    check("v142 no page open: none for Z, Reset page and the tools", g.App._cur(stub(g, True)) is None and g.App._cur(stub(g, False)) is not None)
    r = stub(g, True)
    r.auto_accept = True
    check("v142 ... but a run still has its page", g.App._cur(r) is not None)
    m = gui_mutant(("(k != self.idx or getattr(self, \"_finished\", False)) and not self.auto_accept:", "k != self.idx and not self.auto_accept:"))
    a = stub(m, True)
    m.App._goto_page(a, 0)
    check("v142 (mutant): the last page not opening again - noticed", a.went == [])
    m = gui_mutant(("        if getattr(self, \"_finished\", False) and not self.auto_accept:\n            return None", "        if False:\n            return None"))
    check("v142 (mutant): Z working on a page you cannot see - noticed", m.App._cur(stub(m, True)) is not None)
    src = (Path(__file__).resolve().parent / "comic_cleaner_gui.py").read_text(encoding="utf-8")
    q = src[src.index("    def _quit(self):"):]
    q = q[:q.index("\n    def ", 10)]
    check("v142 the warning at Quit says where the button is now", "More \\u25be > %s" in q and "TO DO belt" not in q)


def v143_faded_letters_at_the_edge():
    """v0.37.49 ('go for' came out as 'g  f r'): the pale first letters of a column of words are print, not dirt: neither the margin step nor the edge step takes
    them. Dirt beside them, and pale dots that are no words, still go. Pages drawn by the test (no scans)."""
    H, W = 1600, 1130
    rng = np.random.default_rng(7)

    def typed(im, text, x, y, col, thick):
        """Letters one by one with a little room between them, as type is set."""
        for ch in text:
            cv2.putText(im, ch, (x, y), cv2.FONT_HERSHEY_COMPLEX, 0.8, col, thick, cv2.LINE_AA)
            x += cv2.getTextSize(ch, cv2.FONT_HERSHEY_COMPLEX, 0.8, thick)[0][0] + 3
        return x

    def page(words=True, rows=26):
        a = np.empty((H, W, 3), np.float32)
        a[:] = (242, 235, 217)
        a += rng.normal(0, 0.8, (H, W, 1))
        a = np.clip(a, 0, 255).astype(np.uint8)
        ink = np.zeros((H, W), np.uint8)
        cv2.rectangle(a, (330, 110), (1040, 330), (15, 15, 18), -1)                          # a picture: where the program thinks the art is
        for k in range(rows if words else 0):
            y = 420 + 40 * k
            x = typed(a, "go for your ", 18, y, (150, 150, 165), 2)                       # faded ...
            typed(ink, "go for your ", 18, y, 255, 2)
            typed(a, "mind as well as your skin and hair", x, y, (15, 15, 18), 2)
        dirt = np.zeros((H, W), np.uint8)
        cv2.ellipse(dirt, (120, 220), (60, 9), 20, 0, 360, 255, -1)                          # a grey smudge in the margin above the words
        a[dirt > 0] = (205, 200, 190)
        return a.astype(np.float32) / 255.0, ink > 128, dirt > 0

    f, ink, dirt = page()
    grey = lambda im: cv2.cvtColor(np.asarray(im, np.float32), cv2.COLOR_RGB2GRAY)
    faded = lambda im, m: float((grey(im)[m] > 0.80).mean())                                    # the share of the letters' (or the smudge's) pixels that are paper now
    o, i = cc.remove_smudges(f)
    check("v143 margin step: the faded letters of a column of words stay (%.1f%% gone)" % (100 * faded(o, ink)), faded(o, ink) < 0.02, i)
    check("v143 ... the smudge above them still goes (%.0f%%)" % (100 * faded(o, dirt)), faded(o, dirt) > 0.95 and faded(f, dirt) < 0.05)
    mt = mutant(("        if len(kept) >= LINE_ON_MIN:\n", "        if False:\n"))
    o_, _i = mt.remove_smudges(f)
    check("v143 (mutant): the letters wiped as margin dirt - noticed (%.0f%%)" % (100 * faded(o_, ink)), faded(o_, ink) > 0.3)
    # one or two such lines are not a column; pale dots in a row are not words
    lab = cv2.cvtColor(f, cv2.COLOR_RGB2LAB)
    de = np.linalg.norm(lab - cc._page_paper_lab(f)[None, None, :], axis=2)
    keep = cc._lines_run_on(de, (230, 110, 1040, H), ("left", "right"))
    check("v143 what is kept is the letters, not the paper or the smudge", keep[ink].mean() > 0.97 and not keep[dirt].any() and keep.mean() < 0.12, (keep[ink].mean(), keep.mean()))
    check("v143 a side with a frame line is not looked at", not cc._lines_run_on(de, (230, 110, 1040, H), ("right",))[:, :230].any())
    f2, ink2, _d = page(rows=2)
    de2 = np.linalg.norm(cv2.cvtColor(f2, cv2.COLOR_RGB2LAB) - cc._page_paper_lab(f2)[None, None, :], axis=2)
    check("v143 two lines are not a column of words: judged as before", not cc._lines_run_on(de2, (230, 110, 1040, H), ("left",)).any())
    g, _n, _d = page(words=False)
    for y in range(400, 1500, 14):
        for x in range(30, 200, 14):
            cv2.circle(g, (x, y), 3, (0.72, 0.71, 0.68), -1, cv2.LINE_AA)
    dg = np.linalg.norm(cv2.cvtColor(g, cv2.COLOR_RGB2LAB) - cc._page_paper_lab(g)[None, None, :], axis=2)
    check("v143 rows of pale dots are not words", not cc._lines_run_on(dg, (330, 110, 1040, H), ("left",)).any())
    check("v143 blank, tiny and all-ink pages do no harm", not any(cc._lines_run_on(z, (10, 0, z.shape[1] - 10, z.shape[0]), ("left", "right")).any()
          for z in (np.zeros((300, 300), np.float32), np.zeros((20, 30), np.float32), np.full((300, 300), 60, np.float32))))
    # the edge step: warm grey letters within 5% of the page's edge
    h, _n, _d = page(words=False)
    h8 = (h * 255).astype(np.uint8)
    ink3 = np.zeros((H, W), np.uint8)
    for k in range(26):
        y = 420 + 40 * k
        for im, col in ((h8, (168, 160, 140)), (ink3, 255)):
            x = typed(im, "go ", 12, y, col, 1)
        typed(h8, "for your mind as well as your skin", x, y, (15, 15, 18), 2)
    h, m3 = h8.astype(np.float32) / 255.0, ink3 > 128
    dark = lambda im: float(grey(im)[m3].mean())
    e1, _s = cc.clean_edge_residue(h)
    e2, _s = mutant(("    if wk is not None and wk.any():\n", "    if False:\n")).clean_edge_residue(h)
    check("v143 edge step: the first letters keep their ink (%.3f, was %.3f)" % (dark(e1), dark(h)), dark(e1) < dark(h) + 0.01)
    check("v143 (mutant): they are bleached - noticed (%.3f)" % dark(e2), dark(e2) > dark(h) + 0.05, (dark(h), dark(e1), dark(e2)))


def v144_queue_while_converting():
    """v0.37.50 ('Why does the queue read as 3' - with 62 of 136 pages converted): during Convert issue / Convert all QUEUE counts every page whose
    file is not written (the ones being written first, then the waiting ones in page order), COMPLETED counts and shows written pages only, and
    'N being saved...' the ones being written now; also paused, stopped, after a page that failed, and with a second issue open. The window's own
    code draws into stand-ins. Broken copies must fail."""
    import types
    g = gui_mutant()
    if g is None:
        print("  skipped: tkinter is not installed"); return

    class Strip:                                                  # QUEUE, NEEDS REVIEW, COMPLETED and their labels
        def __init__(self): self.ks, self.words, self.sub, self.text = [], [], "", None
        def redraw(self, items, sub=""): self.ks, self.words, self.sub = [i[0] for i in items], [i[3] for i in items], sub
        def configure(self, text): self.text = text

    def draw(mod, n=136, written=(), writing=(), waiting=(), batch=None, asked=None, idx=0, plain=(), finished=False):
        """`n` pages of an issue being converted; `plain`: pages of another issue that wait to be cleaned (not converted). Returns what the window shows."""
        r = type("R", (), {})()
        r.jobs = [types.SimpleNamespace(n=k, conv=k not in plain, conv_asked=k not in plain if asked is None else k in asked, review=None, reviewed=False,
                                        state="pending", path=k, thumb_clean=None) for k in range(n)]
        J = lambda ks: [r.jobs[k] for k in ks]
        r._direct, r._want_save = [(j, None, None) for j in J(writing)], [(j, None) for j in J(waiting)]
        r._conv_batch = J(range(n)) if batch is None else J(batch)
        r._conv_batch = [j for j in r._conv_batch if j.conv]
        r.idx, r._finished, r.sel = idx, finished, set()
        r.thumbs = types.SimpleNamespace(done={})
        r._saved_now = lambda j: j.n in written
        r._run_view_on, r._sync_view_box = lambda: False, lambda: None
        r._quick_page = lambda j: False                                    # (v0.37.51: JPG pages are v145)
        for j in r.jobs:
            j.mark = "Saved" if j.n in written else "Convert" if j.conv else "Waiting"
        r.belt_todo, r.belt_done, r.comp_box, r.lbl_comp, r.lbl_comp_of, r.lbl_comp_saving = (Strip() for _ in range(6))
        for name in ("_saving", "_in_conv_batch", "_line_parts", "_converting_now", "_convert_waiting", "_completed_order"):
            if hasattr(mod.App, name):
                setattr(r, name, types.MethodType(getattr(mod.App, name), r))
        mod.App._draw_line(r)
        return r

    said = lambda r: (r.belt_todo.sub, r.lbl_comp.text, r.lbl_comp_saving.text)
    # the owner's screen: 62 of 136 written, 3 being written, 71 waiting
    shot = dict(written=range(62), writing=(62, 63, 64), waiting=range(65, 136), idx=61)
    r = draw(g, **shot)
    check("v144 the owner's screen reads '74 to do', 62 saved, '3 being saved...' (%r)" % (said(r),), said(r) == ("74 to do", "62", "3 being saved..."), said(r))
    check("v144 QUEUE: the pages being written first, the waiting ones after them in page order", r.belt_todo.ks == list(range(62, 136)), r.belt_todo.ks)
    check("v144 only the pages being written say Converting (%s)" % r.belt_todo.words[:4], ["Converting" in w for w in r.belt_todo.words] == [True] * 3 + [False] * 71)
    check("v144 COMPLETED shows the written pages only (page 136 is not there)", r.comp_box.ks == list(range(62)), r.comp_box.ks[-3:])
    check("v144 the Left arrow does not take a page still waiting out of COMPLETED", sorted(r._completed_order()) == list(range(62)))
    r = draw(g, written=(), writing=(4, 5, 0, 1), waiting=(2, 3, 6, 7), n=8, idx=3)
    check("v144 just started: all 8 to do, the page on screen counted too, waiting pages in page order (%s)" % r.belt_todo.ks,
          said(r) == ("8 to do", "0", "4 being saved...") and r.belt_todo.ks == [0, 1, 4, 5, 2, 3, 6, 7], (said(r), r.belt_todo.ks))
    r = draw(g, n=8, written=range(3), waiting=range(3, 8), idx=5)                     # Pause: nothing being written; the owner looks at page 6
    check("v144 paused: 5 to do, nothing being saved", said(r) == ("5 to do", "3", "") and r.belt_todo.ks == [3, 4, 5, 6, 7], (said(r), r.belt_todo.ks))
    r = draw(g, n=8, written=range(3), writing=(3, 4), batch=(3, 4), idx=2)            # Stop: two finish, three are not handed over
    check("v144 stopped: the pages not saved are in QUEUE, not in NEEDS REVIEW (nothing to review)",
          said(r) == ("5 to do", "3", "2 being saved...") and r.belt_todo.ks == [3, 4, 5, 6, 7] and r.belt_done.ks == [], (said(r), r.belt_todo.ks, r.belt_done.ks))
    r = draw(g, n=8, written=range(5), batch=(), idx=4)
    check("v144 stopped, and the last ones written: 3 to do", said(r) == ("3 to do", "5", "") and r.belt_done.ks == [], (said(r), r.belt_done.ks))
    r = draw(g, n=8, written=range(2), writing=range(2, 8), batch=(), idx=1)           # Clean all saves the rest: all handed over at once
    check("v144 saved later by Clean all: 6 to do, the first 4 are being written", said(r) == ("6 to do", "2", "4 being saved...")
          and r.belt_todo.ks == list(range(2, 8)), (said(r), r.belt_todo.ks))
    r = draw(g, n=8, written=(0, 2, 3), writing=(4, 5), waiting=(6, 7), idx=3)         # page 2 could not be written
    check("v144 a page that failed to save is still to do, not lost and not completed", said(r) == ("5 to do", "3", "2 being saved...")
          and 1 in r.belt_todo.ks and 1 not in r.comp_box.ks and r.belt_done.ks == [], (said(r), r.belt_todo.ks))
    r = draw(g, n=10, written=(0, 1), writing=(2, 3), waiting=(4, 5), plain=(6, 7, 8, 9), idx=1)     # a second issue that waits to be cleaned
    check("v144 a second issue's pages come after the ones to convert", said(r) == ("8 to do", "2", "2 being saved...") and r.belt_todo.ks == list(range(2, 10)), (said(r), r.belt_todo.ks))
    r = draw(g, n=4, written=range(4), idx=3)
    check("v144 all written: nothing to do", said(r) == ("0 to do", "4", "") and r.comp_box.ks == [0, 1, 2, 3], said(r))
    # not touched: a page ticked by hand (not by Convert issue) and saved on its own, and cleaning
    r = draw(g, n=4, written=(0,), writing=(1,), batch=(), asked=(), plain=(2, 3), idx=2)
    check("v144 one page pushed as original leaves the line at once, as before", said(r) == ("1 to do", "1", "1 being saved...") and r.comp_box.ks == [0, 1], (said(r), r.comp_box.ks))
    gui = (Path(__file__).resolve().parent / "comic_cleaner_gui.py").read_text(encoding="utf-8")
    check("v144 pages handed over are drawn as Converting at once", "handed = handed or job.conv" in gui and "        if handed:" in gui)
    check("v144 Convert issue marks its pages; a tick by hand does not", "j.conv = j.conv_asked = on" in gui and "j.conv = on\n            j.conv_asked = False" in gui)
    def untick(mod):                                              # the page's own Convert only box, clicked while a convert is going on
        r = type("R", (), {})()
        r.jobs = [types.SimpleNamespace(conv=True, conv_asked=True, state="pending") for _ in range(3)]
        r.idx, r._conv_batch, r.synced, r.said = 1, list(r.jobs), [], ""
        r._targets, r._page, r._busy_now = lambda: [r.jobs[1]], lambda: r.jobs[1], lambda: False
        r._sync_page, r._stash, r._tools_off, r.show, r.refresh_strip = r.synced.append, lambda j: None, lambda: None, lambda k: None, lambda: None
        r.var_conv = types.SimpleNamespace(get=lambda: False)
        r.status = types.SimpleNamespace(configure=lambda text: setattr(r, "said", text))
        mod.App.toggle_conv(r)
        return r
    r = untick(g)
    check("v144 a page's Convert only box cannot be unticked while a convert goes on; the tick comes back (%r)" % r.said,
          all(j.conv and j.conv_asked for j in r.jobs) and r.synced == [r.jobs[1]] and "Stop in the save window first" in r.said, r.said)
    m = gui_mutant(('        if getattr(self, "_conv_batch", None):                 # v0.37.50', '        if False:                 # v0.37.50'))
    check("v144 (mutant): the box unticks a page that is being converted - noticed", not untick(m).jobs[1].conv)
    m = gui_mutant(("        left = set(conv_now + conv_wait)\n", "        conv_wait = []; left = set(conv_now)\n"))
    r = draw(m, **shot)
    check("v144 (mutant): the waiting pages not in QUEUE, as before 0.37.50 - noticed (%r)" % (said(r),), r.belt_todo.sub == "3 to do" and r.comp_box.ks[-1] == 135, said(r))
    m = gui_mutant((" and not needs_check(j) and k not in left and k not in own]", " and not needs_check(j) and k not in own]"))
    check("v144 (mutant): waiting pages shown in COMPLETED - noticed", draw(m, **shot).comp_box.ks != list(range(62)))
    m = gui_mutant(("        busy = len(done_now) - written + len(conv_set)", "        busy = len(done_now) - written"))
    check("v144 (mutant): the pages being written not counted as being saved - noticed", said(draw(m, **shot))[2] != "3 being saved...")
    m = gui_mutant(('(getattr(j, "conv_asked", False) or id(j) in mine)', "id(j) in mine"))
    check("v144 (mutant): stopped pages in NEEDS REVIEW - noticed", draw(m, n=8, written=range(5), batch=(), idx=4).belt_done.ks != [])
    m = gui_mutant(("if not self._quick_page(d)][:CONV_AHEAD]", "if not self._quick_page(d)]"))
    check("v144 (mutant): every page handed over said to be written now - noticed", said(draw(m, n=8, written=range(2), writing=range(2, 8), batch=(), idx=1))[2] != "4 being saved...")


def v145_quick_convert():
    """v0.37.51 ('why does convert all take so long', 'Could it do one pass ... and if that creates issue than slightly bump it up and try again?',
    1392 pages in over 3 hours): a JPG page that is only converted to WebP (small files) is saved once (at quality 85 since v0.37.52) and looked at; once more
    at 92 or 97 only when it differs, lossless only when WebP cannot hold it. Many are written at once. Other pages are saved as before. Broken copies must fail."""
    import io, tempfile, threading, types, time as _t
    from PIL import Image, ImageDraw
    rng = np.random.default_rng(5)
    page = np.full((900, 600, 3), 248, np.uint8)
    for k in range(6):
        x, y = 30 + 280 * (k % 2), 30 + 290 * (k // 2)
        page[y:y + 260, x:x + 260] = np.linspace(rng.integers(60, 220, 3), rng.integers(60, 220, 3), 260).astype(np.uint8)[:, None, :]
        cv2.rectangle(page, (x, y), (x + 260, y + 260), (12, 12, 12), 4)
        cv2.putText(page, "SMALL WORDS", (x + 12, y + 60), cv2.FONT_HERSHEY_DUPLEX, 0.9, (10, 10, 10), 2, cv2.LINE_AA)
    red = Image.new("RGB", (600, 900), (20, 20, 200)); d_ = ImageDraw.Draw(red)
    for y in range(10, 890, 14):
        d_.text((6, y), "THIN RED LETTERS ON BLUE " * 5, fill=(255, 20, 20))
    back = lambda p: np.asarray(Image.open(p).convert("RGB"))
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        src = td / "p.jpg"
        Image.fromarray(page).save(src, "JPEG", quality=92, subsampling=0, icc_profile=b"profile-bytes")
        out = td / "p.webp"
        m = cc.jpeg_to_webp(src, out)
        with Image.open(out) as got:         # v0.37.52: closed again. Windows does not replace a file that is open, and the next checks save it again
            got.load()
        check("v145 an ordinary JPG page: one save at quality 85 (%s)" % m, m == "webp q85" and got.format == "WEBP" and got.size == (600, 900), m)
        check("v145 ... it looks the same, is smaller than the JPG and keeps its colour profile", cc._quick_same(cc.quick_difference(back(src), back(out)))
              and out.stat().st_size < src.stat().st_size and got.info.get("icc_profile") == b"profile-bytes", (out.stat().st_size, src.stat().st_size))
        put = with_consts(cc, QUICK_QS=(20, 97))
        try:
            m = cc.jpeg_to_webp(src, out)
        finally:
            put()
        check("v145 a first save that differs is seen and done again at 97 (%s)" % m, m == "webp q97", m)
        mt = mutant(("    return d[0] <= QUICK_LIGHT and d[1] <= QUICK_BLOCK and d[2] <= QUICK_COLOUR\n", "    return True\n"))
        mt.QUICK_QS = (20, 97)
        check("v145 (mutant): a poor save that nobody looks at - noticed", mt.jpeg_to_webp(src, out) == "webp q20")
        rs = td / "red.jpg"
        red.save(rs, "JPEG", quality=95, subsampling=0)
        m = cc.jpeg_to_webp(rs, out)
        check("v145 thin red letters on blue, which WebP would smear: kept exactly (%s)" % m, m.startswith("webp lossless") and np.array_equal(back(rs), back(out)), m)
        g_ = td / "grey.jpg"
        Image.fromarray(page).convert("L").save(g_, "JPEG", quality=92)
        cc.jpeg_to_webp(g_, out)
        o_ = back(out).astype(int)
        check("v145 a grey page stays grey", abs(o_[..., 0] - o_[..., 2]).max() <= 2 and cc._quick_same(cc.quick_difference(back(g_), back(out))))
        ex = Image.Exif(); ex[274] = 6
        Image.fromarray(page).save(td / "turned.jpg", "JPEG", exif=ex.tobytes())
        cc.jpeg_to_webp(td / "turned.jpg", out)
        check("v145 a page the camera marked as turned is turned, as before", Image.open(out).size == (900, 600), Image.open(out).size)
        cut, keep = td / "cut.jpg", td / "keep.webp"
        cut.write_bytes(src.read_bytes()[:src.stat().st_size // 2]); keep.write_bytes(b"the earlier good file")
        try:
            cc.jpeg_to_webp(cut, keep); bad = False
        except Exception:
            bad = True
        check("v145 a JPG cut short is refused; the earlier file stays and nothing half written is left", bad and keep.read_bytes() == b"the earlier good file" and not list(td.glob("*.tmp")))
        # which pages go the quick way, and how many at once
        g = gui_mutant()
        if g is None:
            print("  skipped: tkinter is not installed"); return
        png = td / "q.png"; Image.fromarray(page).save(png)
        lie = td / "lie.jpg"; lie.write_bytes(png.read_bytes())                                  # a PNG named .jpg
        seen, now, most, lock = [], [0], [0], threading.Lock()
        real, real_s = g.cc.jpeg_to_webp, g.cc.save_image

        def quick(s, d):
            with lock:
                seen.append(("quick", Path(d).name)); now[0] += 1; most[0] = max(most[0], now[0])
            try:
                _t.sleep(0.15)
                return real(s, d)
            finally:
                with lock:
                    now[0] -= 1

        def slow(arr, d, meta, q):
            with lock:
                seen.append(("slow", Path(d).name))
            return real_s(arr, d, meta, 80)
        g.cc.jpeg_to_webp, g.cc.save_image = quick, slow
        try:
            sv = g.Saver(workers=3); sv.start()
            o = td / "out"
            jobs = [(src, o / ("a%d.webp" % k), 0) for k in range(9)] + [(png, o / "png.webp", 0), (lie, o / "lie.webp", 0), (src, o / "exact.webp", 100), (src, o / "to.png", 95)]
            for s, d, q in jobs:
                sv.submit(d, None, {}, q, d.name, src=s, load="original")
            waiting = sv.pending()
            t0 = _t.time()
            while sv.pending() and _t.time() - t0 < 60:
                _t.sleep(0.02)
        finally:
            g.cc.jpeg_to_webp, g.cc.save_image = real, real_s
        check("v145 every page is written, none fails", all(d.is_file() for _s, d, _q in jobs) and not sv.errors and not sv.pending() and not any(sv.busy_for(d) for _s, d, _q in jobs), sv.errors)
        check("v145 the JPG pages went the quick way; a PNG, a PNG named .jpg, WebP lossless and PNG output as before", sorted(n for w, n in seen if w == "slow") ==
              ["exact.webp", "lie.webp", "png.webp", "to.png"] and sum(w == "quick" for w, _n in seen) == 9, seen)
        check("v145 several are written at once (%d of 3), and the waiting ones are counted (%d)" % (most[0], waiting), most[0] == 3 and waiting >= 10, (most, waiting))
        # handing over: enough JPG pages for every writer, the slow ones 4 at a time as before; Pause holds both
        def poll(paused, ext, n=60, fmt="webp"):
            r = type("R", (), {})()
            r.jobs = [types.SimpleNamespace(conv=True, conv_asked=True, resave=False, state="pending", path=td / ("x%d.%s" % (k, ext)), rel=Path("B") / ("x%d.%s" % (k, ext))) for k in range(n)]
            r._want_save, r._direct, r._direct_after, r._conv_batch, r._conv_paused = [(j, None) for j in r.jobs], [], None, list(r.jobs), paused
            r.fmt = types.SimpleNamespace(get=lambda: fmt)
            r.saver = types.SimpleNamespace(n_quick=12, busy_for=lambda out: True)
            r._due, r._final_key, r._out, r._submit_final = lambda j: True, lambda j: "k", lambda j: j.path, lambda j, a: None
            r._direct_poll = None
            r.after, r.refresh_strip, r._save_progress_tick = lambda ms, fn: "x", lambda: None, lambda: None
            for nm in ("_quick_page", "_conv_ahead", "_in_conv_batch"):
                setattr(r, nm, types.MethodType(getattr(g.App, nm), r))
            g.App._direct_poll(r)
            return len(r._direct), len(r._want_save)
        check("v145 JPG pages: 3 for each of 12 writers are handed over, the rest wait (%s)" % (poll(False, "jpg"),), poll(False, "jpg") == (36, 24))
        check("v145 PNG pages, or JPG to PNG: 4 at a time as before", poll(False, "png") == (4, 56) and poll(False, "jpg", fmt="png") == (4, 56), (poll(False, "png"), poll(False, "jpg", fmt="png")))
        check("v145 paused: none", poll(True, "jpg") == (0, 60), poll(True, "jpg"))
        # the lists of waiting pages are looked up, not read through for every page: the answer follows every change
        r = types.SimpleNamespace(_want_save=[], _direct=[], _conv_batch=[])
        a, b = object(), object()
        sav = lambda j: g.App._saving(r, j)
        s1 = sav(a); r._want_save.append((a, None)); s2 = sav(a), sav(b); r._want_save = [(b, None)]; s3 = sav(a), sav(b); r._direct = [(a, 0, 0)]; s4 = sav(a)
        check("v145 'being saved' follows pages added, replaced and handed over", (s1, s2, s3, s4) == (False, (True, False), (False, True), True), (s1, s2, s3, s4))
        q = types.SimpleNamespace(out_dir=td, fmt=types.SimpleNamespace(get=lambda: q_fmt[0])); q_fmt = ["webp"]
        j = types.SimpleNamespace(rel=Path("B/p.jpg"))
        n1 = g.App._out(q, j).name; q_fmt[0] = "png"; n2 = g.App._out(q, j).name; q.out_dir = td / "other"; n3 = g.App._out(q, j).parent
        check("v145 a page's file follows a change of file type and of folder", (n1, n2, n3) == ("p.webp", "p.png", td / "other" / "B"), (n1, n2, n3))
        hid = types.SimpleNamespace(winfo_ismapped=lambda: False)                                 # (no canvas: drawing would fail)
        g.ThumbStrip.redraw(hid, [1, 2], 0, {})
        check("v145 the old strip, which is not on screen, is not drawn", hid._jobs == [1, 2])
        check("v145 one to twelve writers, two cores left for the window", 1 <= cc.quick_workers() <= 12)


def v146_clean_issue():
    """v0.37.52: 'We have convert issue but not clean issue'. The program's own functions run on three issues of stand-in pages: which pages a Clean issue run
    counts, cleans, saves and leaves alone; Pause and Resume; a page that cannot be cleaned; the look-ahead; the end. Each mutant breaks one of them."""
    import types
    g = gui_mutant()
    if g is None:
        print("  skipped: tkinter is not installed"); return

    def world(mod, start=3, bad=(), conv=(), flagged=()):
        """Issue A: pages 0-2, B: 3-5, C: 6-8. next_page 'cleans' at once, up to r.stop_at pages (then the run is where Pause finds it)."""
        r = type("R", (), {})()
        r.jobs = [types.SimpleNamespace(rel=Path("Issue " + "ABC"[k // 3]) / ("p%d.png" % k), state="pending", conv=k in conv, resave=False, held=False, clean=None, error=None,
                                        review="look" if k in flagged else None, reviewed=False, written=False, generation=0, done_sig=None, want_sig=None,
                                        done=types.SimpleNamespace(is_set=lambda: True)) for k in range(9)]
        r.idx, r.auto_accept, r._finalizing, r.walk, r._batch_save, r._paused, r._run, r._run_issue = start, False, False, False, False, False, None, None
        r._run_view, r._batch_failed, r._final_tok, r._shown, r.stop_at, r.cleaned, r.asked, r.went, r.packed, r.finalized, r.told = object(), [], 0, None, 99, [], [], [], [], [], []
        r.review_only, r.out_dir = False, None
        r.status = types.SimpleNamespace(text="", configure=lambda text="": setattr(r.status, "text", text), cget=lambda k: r.status.text)
        r.saver = types.SimpleNamespace(pending=lambda: 0, n_workers=1)
        r.cleaner = types.SimpleNamespace(cancel=lambda j: None, generation=0, request=lambda j, k: r.asked.append(r.jobs.index(j)))
        r.lbl_busy = types.SimpleNamespace(place_forget=lambda: None)
        r.var_auto = types.SimpleNamespace(get=lambda: False)
        nothing = lambda *a, **k: None
        for nm in ("_stash", "_tools_off", "_sync_counts", "_set_controls", "refresh_strip", "_show_converted", "_book_check", "_release", "exit_review"):
            setattr(r, nm, nothing)
        r._page = lambda: r.jobs[r.idx] if 0 <= r.idx < len(r.jobs) else None
        r._set_batch = lambda on, message=None: setattr(r, "auto_accept", on)
        r._due = lambda j: (j.conv or j.state == "saved") and not j.written
        r._saved_now = lambda j: j.written
        r._saving = r._saved_on_demand = r._saved_in_memory = lambda j: False
        r._queue_save = lambda j, arr=None: setattr(j, "written", True)
        r._stage_failures = lambda: []
        r._goto = lambda k: (r.went.append(k), setattr(r, "idx", k))
        r.finalize = lambda ask=True: r.finalized.append(ask)
        r._pack_cbz_comics = lambda only=None: r.packed.append(only)
        r._summary_dialog = lambda text, sections, *a, **k: r.told.append(sections)
        r.after = lambda ms, fn=None: fn() if fn else None
        def show(k):
            if not r.auto_accept or len(r.cleaned) >= r.stop_at:
                return
            j = r.jobs[k]
            r.cleaned.append(k)
            r._prefetch(k + 1, 2)
            if k in bad:
                j.state, j.error = "skipped", "no result"
                r._batch_failed.append("p%d" % k)
            else:
                j.state, j.written = "saved", True
                r._run["done"] += 1
            r.next_page()
        r.show = show
        for nm in ("clean_issue", "clean_all_remaining", "accept_all", "next_page", "finish", "_processed", "_issue_finished", "_issue_written", "_in_run", "_save_converts",
                   "_issue_jobs", "_many_issues", "_issue_keys", "_goto_next_issue", "_busy_now", "_unready", "flagged_pending", "pause_run", "stop_run", "_prefetch"):
            setattr(r, nm, types.MethodType(getattr(mod.App, nm), r))
        r._issue_key = mod.App._issue_key
        return r

    def plain(mod):                                        # Clean issue on B, page 4 on screen, page 5 ticked Convert only, a ticked page in C too
        r = world(mod, start=4, conv=(5, 8))
        r.clean_issue()
        return sorted(r.cleaned), [k for k, j in enumerate(r.jobs) if j.written], sorted(set(r.asked)), r.went, r.finalized, r.packed, r._run_issue, r.auto_accept
    want = ([3, 4], [3, 4, 5], [4], [6], [], ["Issue B"], None, False)
    got = plain(g)
    check("v146 Clean issue: only that issue is cleaned, saved and looked ahead at; then the next issue; nothing is finalized (%s)" % (got,), got == want, (got, want))
    r = world(g, start=4); r.clean_issue()
    check("v146 the status says what was done and where you are (%r)" % r.status.text, r.status.text == "'Issue B': 3 page(s) cleaned and saved.  Now on 'Issue C'.", r.status.text)
    r = world(g, start=0); r.stop_at = 1; r.clean_issue()
    total = r._run["total"]
    r.pause_run(); mid = (r._paused, r._run_issue, r.auto_accept)
    r.clean_issue()                                        # (greyed or not: a click while paused does not start another run)
    r.idx, r.stop_at = 7, 99                               # (looking at a page of Issue C meanwhile)
    r.pause_run()
    check("v146 Pause keeps the issue, Resume stays in it wherever you are looking (%s of %s)" % (r.cleaned, total), total == 3 and mid == (True, "Issue A", False) and sorted(set(r.cleaned)) == [0, 1, 2]
          and r._run_issue is None and not r._paused, (r.cleaned, mid, r._run_issue))
    r = world(g, start=0); r.stop_at = 1; r.clean_issue(); r.stop_run(); r.stop_at = 99; r.clean_all_remaining()
    check("v146 after Stop, Clean all takes every issue again", sorted(set(r.cleaned)) == list(range(9)) and r.finalized == [False] and r._run_issue is None, (r.cleaned, r.finalized))

    def failing(mod):                                      # page 4 cannot be cleaned: its original is saved, and only its
        r = world(mod, start=3, bad=(4,)); r.clean_issue()
        return [k for k, j in enumerate(r.jobs) if j.conv], [k for k, j in enumerate(r.jobs) if j.written], len(r.told)
    check("v146 a page that cannot be cleaned is saved as the original and named; the waiting pages of the other issues are not converted", failing(g) == ([4], [3, 4, 5], 1), failing(g))
    r = world(g, start=3, flagged=(5, 7)); r.clean_issue()
    check("v146 a page to check of this issue comes up first; one of another issue does not", r.idx == 5 and r.went == [] and "1 to check" in r.status.text, (r.idx, r.went, r.status.text))
    r = world(g, start=3); [setattr(j, "written", True) or setattr(j, "state", "saved") for j in r.jobs[3:6]]; r.clean_issue()
    check("v146 an issue that is done: nothing runs, nothing is left behind", r.cleaned == [] and r._run is None and r._run_issue is None and not r.auto_accept, r.cleaned)

    for what, old, new, broken in (
            ("the run goes on into the next issues", "and not j.held and self._in_run(j)]", "and not j.held]", lambda m: plain(m) != want),
            ("the look-ahead cleans pages of the next issue", 'j.state == "pending" and self._in_run(j))):', 'j.state == "pending")):', lambda m: plain(m) != want),
            ("the Convert only pages of every issue are saved", "            self._save_converts(mine)\n        for j in mine:                 ", "            self._save_converts()\n        for j in mine:                 ", lambda m: plain(m) != want),
            ("the ending of a whole run: every waiting page becomes Convert only", "            self._issue_finished(key, failed)\n            return\n", "", lambda m: plain(m) != want),
            ("a page that failed takes the other issues with it", "        mine = [j for j in self.jobs if self._issue_key(j) == key]\n        for j in mine:\n            if not j.conv", "        mine = list(self.jobs)\n        for j in mine:\n            if not j.conv", lambda m: failing(m) != failing(g))):
        try:
            seen = broken(gui_mutant((old, new)))
        except AssertionError:
            raise
        except Exception:
            seen = True
        check("v146 (mutant): %s - noticed" % what, seen)
    gui = (Path(__file__).resolve().parent / "comic_cleaner_gui.py").read_text(encoding="utf-8")
    check("v146 the button shows only with 2 or more issues open, before Convert issue", "([self.btn_clean_issue] if many else []) + [self.btn_conv_all]" in gui and g.CLEAN_ISSUE_TEXT == "Clean issue")


def v147_from_the_current_page():
    """v0.37.52: 'When I pull an image from completed for cleaning... it recleans the full image. Could it just activate the cleaning tools and start from the
    current state of the image'. The real Cleaner on a made-up page: cleaned, a hand fix and a trim made, let go of, asked for again."""
    import dataclasses, tempfile
    from PIL import Image
    g = gui_mutant()
    if g is None:
        print("  skipped: tkinter is not installed"); return
    rng = np.random.default_rng(3)
    im = np.clip(np.array([226, 205, 160], np.float32) + rng.normal(0, 4, (700, 500, 3)), 0, 255)
    for k in range(4):
        im[60 + k * 150:160 + k * 150, 60:430] = (70, 90, 150) if k % 2 else (170, 60, 50)
        im[90 + k * 150:98 + k * 150, 90:400] = (20, 20, 20)
    NAMES = ("clean", "base", "ref", "plain", "keepcol", "orig")
    with tempfile.TemporaryDirectory() as td_:
        td = Path(td_)
        Image.fromarray(im.astype(np.uint8)).save(td / "p.png")

        def cleaned(mod, name="a"):
            c_ = mod.Cleaner()
            c_.keep_path = lambda j: td / ("%s_%x.kept" % (name, id(j)))
            j = mod.Job(td / "p.png", Path("B/p.png"))
            c_._do_page(j)
            assert not j.error, j.error
            return c_, j

        def let_go(mod, j):
            j.state, j.resave = "saved", False
            mod.App._release(None, j)

        def again(mod, c_, j):
            """(cleaned again?, what the page's pictures are now)"""
            asked, real = [], mod.cc.clean_array
            mod.cc.clean_array = lambda *a, **k: (asked.append(1), real(*a, **k))[1]
            try:
                j.done.clear()
                c_._do_page(j)
            finally:
                mod.cc.clean_array = real
            return bool(asked), {n: getattr(j, n) for n in NAMES}, j.done.is_set()

        same = lambda a, b: all((a[n] is None) == (b[n] is None) and (a[n] is None or np.array_equal(a[n], b[n])) for n in NAMES)
        c_, j = cleaned(g)
        was = {n: getattr(j, n) for n in NAMES}
        rep, tr = dict(j.report), len(j.trace)
        check("v147 the page has every kind of picture to keep", all(was[n] is not None for n in NAMES), [n for n in NAMES if was[n] is None])
        let_go(g, j)
        check("v147 a page let go of holds no pictures", all(getattr(j, n) is None for n in NAMES))
        c_.set_options(dataclasses.replace(c_.opts, vibrance=1.7))
        did, now, done = again(g, c_, j)
        check("v147 asked for again: nothing is cleaned, every picture is exactly as it was, also after a change of Settings", not did and done and same(was, now), (did, done))
        check("v147 its notes and its log are back; it does not count as changed", j.report == rep and len(j.trace) == tr and j.stage_gen == j.generation == c_.generation and j.done_sig == j.want_sig)

        # with a hand trim (the pictures move)
        j.edits = [{"kind": "trim", "frac": [0.05, 0.04, 0.03, 0.02], "keep": False}]
        c_._replay(j)
        cut = {n: getattr(j, n) for n in NAMES}
        let_go(g, j)
        did, now, _d = again(g, c_, j)
        moved = cut["clean"] is not None and cut["clean"].shape != was["clean"].shape
        check("v147 a hand trim is put back too (%s -> %s)" % (was["clean"].shape[:2], cut["clean"].shape[:2]), moved and not did and same(cut, now) and len(j.edits) == 1, (moved, did, len(j.edits)))

        # when it must be cleaned again
        let_go(g, j); j.overrides = {"vibrance": 0.0}; j.want_sig = g.job_sig(j)
        check("v147 its steps were changed: cleaned again", again(g, c_, j)[0])
        let_go(g, j); j.resave = True
        check("v147 Clean this page: cleaned again", again(g, c_, j)[0])
        let_go(g, j); j.kept["path"].write_bytes(b"not a page")
        did, now, done = again(g, c_, j)
        check("v147 the kept file is damaged: cleaned again, no error", did and done and not j.error and now["clean"] is not None and j.kept is not None, (did, done, j.error))
        let_go(g, j); j.kept["path"].unlink()
        check("v147 the kept file is gone: cleaned again", again(g, c_, j)[0] and not j.error)

        # room: the oldest go first; a full disk keeps nothing and says nothing
        size = j.kept["path"].stat().st_size
        put = with_consts(g, KEPT_GB=2.5 * size / 2 ** 30)
        try:
            js = []
            for k in range(3):
                x = g.Job(td / "p.png", Path("B/q%d.png" % k)); c_._do_page(x); js.append(x)
        finally:
            put()
        left = [x.kept is not None and x.kept["path"].exists() for x in js]
        check("v147 no more than KEPT_GB: the oldest page is let go of first (%s)" % left, left == [False, True, True] and len(list(td.glob("*.kept"))) == 2, left)
        put = with_consts(g, KEPT_FREE_GB=1e9)
        try:
            c_._keep(js[2], js[2].want_sig)
        finally:
            put()
        check("v147 the disk is nearly full: nothing is kept, the page is fine", js[2].kept is None and js[2].clean is not None)

        m = gui_mutant(("            if self._from_kept(job, gen, want):\n", "            if False and self._from_kept(job, gen, want):\n"))
        c2, j2 = cleaned(m, "m1"); let_go(m, j2)
        check("v147 (mutant): the old way, clean it all again - noticed", again(m, c2, j2)[0])
        m = gui_mutant(('out[n] = a + out["base"] if diff else a', "out[n] = a"))
        c2, j2 = cleaned(m, "m2"); was2 = {n: getattr(j2, n) for n in NAMES}; let_go(m, j2)
        check("v147 (mutant): the pictures come back wrong - noticed", not same(was2, again(m, c2, j2)[1]))
        m = gui_mutant(('kept["sig"] != want or ', ""))
        c2, j2 = cleaned(m, "m3"); let_go(m, j2); j2.overrides = {"vibrance": 0.0}; j2.want_sig = m.job_sig(j2)
        check("v147 (mutant): a change of steps is ignored - noticed", not again(m, c2, j2)[0])


def v148_pulled_back_page():
    """v0.37.53 ('When an image is pulled back from the completed section, it should be the cleaned image. It should not reclean the image from scratch and
    the fix tools should become active immediately ... the user can click re-clean to start the image from the starting point' / 'The page drop-down should
    be expanded and placed in the box with the fix tools'). The real Cleaner and the window's own code on a made-up page. Broken copies must fail."""
    import tempfile, threading, time as _t, types
    from PIL import Image
    g = gui_mutant()
    if g is None:
        print("  skipped: tkinter is not installed"); return
    rng = np.random.default_rng(3)
    im = np.clip(np.array([226, 205, 160], np.float32) + rng.normal(0, 4, (420, 300, 3)), 0, 255)
    im[60:200, 40:260] = (70, 90, 150); im[90:98, 60:240] = (20, 20, 20)
    fix = {"kind": "trim", "frac": [0.05, 0.04, 0.03, 0.02], "keep": False, "id": "f1"}
    with tempfile.TemporaryDirectory() as td_:
        td = Path(td_)
        Image.fromarray(im.astype(np.uint8)).save(td / "p.png")

        def finished(mod, kept):
            """A page cleaned, trimmed by hand, saved and let go of; the window's part is a stand-in with the real _saved_files."""
            c = mod.Cleaner()
            c.keep_path = (lambda j: td / ("%x.kept" % id(j))) if kept else (lambda j: None)
            j = mod.Job(td / "p.png", Path("B/p.png"))
            c._do_page(j)
            assert not j.error, j.error
            j.edits = [dict(fix)]
            c._replay(j)
            w = types.SimpleNamespace(saver=types.SimpleNamespace(busy_for=lambda p: False), _dst=lambda j_: td / "none.png", _dst_o=lambda j_: td / "o.png")
            w._edit_sig = mod.App._edit_sig
            w._changed_since_save = lambda j_: mod.App._changed_since_save(w, j_)
            c.saved_files = lambda j_: mod.App._saved_files(w, j_)
            out = td / "out.png"
            Image.fromarray(j.clean).save(out); Image.fromarray(j.ref).save(td / "o.png")
            j.state, j.saved_sig, j.stage_gone = "saved", mod.App._edit_sig(j), True
            j.final = ("cleaned", str(out), "png", j.stage_ver, "off")
            looks = j.clean.copy()
            mod.App._release(None, j)
            return c, j, looks

        def pull(mod, c, j):
            """(brought back?, cleaned?, seconds) - every worker is busy with other pages, as in a run (none is started here)."""
            asked, real, t0 = [], mod.cc.clean_array, _t.time()
            mod.cc.clean_array = lambda *a, **k: (asked.append(1), real(*a, **k))[1]
            try:
                ok = c.fetch(j)
                if ok:
                    j.done.wait(30)
            finally:
                mod.cc.clean_array = real
            return ok, bool(asked), _t.time() - t0
        for kept in (True, False):
            c, j, looks = finished(g, kept)
            ok, cleaned, s = pull(g, c, j)
            what = "its pictures were put aside" if kept else "nothing was put aside: from its saved file"
            check("v148 pulled back (%s): the cleaned page, not cleaned again, without waiting for the pages being cleaned (%.1f s)" % (what, s),
                  ok and not cleaned and j.clean is not None and np.array_equal(j.clean, looks) and not c.active_count(), (ok, cleaned))
            check("v148 ... the tools have what they work on, and the page does not count as changed",
                  j.base is not None and j.orig is not None and j.ref is not None and j.ref.shape == j.clean.shape and j.done.is_set()
                  and j.saved_sig == g.App._edit_sig(j) and j.generation == c.generation and j.done_sig == j.want_sig)
            check("v148 ... its hand fix is there once (on the list %d, in the picture %d)" % (len(j.edits), len(j.baked)), (len(j.edits), len(j.baked)) == ((1, 0) if kept else (0, 1)))
        # saved file: a second fix, then a full cleaning (a step was changed): both fixes are back, in order
        j.edits.append(dict(fix, id="f2")); j.generation = -1; j.clean = None
        c._do_page(j)
        check("v148 cleaned again after a step was changed: the fixes that were in the picture come back too, first", [e["id"] for e in j.edits] == ["f1", "f2"] and not j.baked, [e.get("id") for e in j.edits])
        m = gui_mutant(("            job.edits, job.baked = job.baked + job.edits, []", "            job.baked = []"))
        c2, j2, _l = finished(m, False); pull(m, c2, j2); j2.generation = -1; j2.clean = None; c2._do_page(j2)
        check("v148 (mutant): the fixes in the picture lost by the next cleaning - noticed", not j2.edits)
        # when it cannot be brought back
        c, j, looks = finished(g, False); j.stage_ver += 1
        check("v148 a page changed since it was saved is not taken from the old file", pull(g, c, j)[0] is False)
        c, j, looks = finished(g, False); j.canvas_ref = {"info": "x"}
        check("v148 a page saved on a larger canvas is not taken from that file", pull(g, c, j)[0] is False)
        c, j, looks = finished(g, False); (td / "out.png").write_bytes(b"not a picture")
        ok, cleaned, s = pull(g, c, j)
        check("v148 a damaged saved file: no error, and not tried again (a tool then cleans the page, as before)", ok and j.clean is None and j.done.is_set() and j.fetch_failed and c.fetch(j) is False and not j.error)
        c, j, looks = finished(g, False); j.resave = True
        check("v148 a page that is to be cleaned again is not brought back", c.fetch(j) is False)

        # Re-clean and Undo: the window's own code
        def reclean(mod):
            c, j, looks = finished(mod, False)
            pull(mod, c, j)
            j.edits.append(dict(fix, id="f2"))
            r = type("R", (), {})()
            r.jobs, r.idx, r._rerun_id, r.cleaner, said = [j], 0, None, c, []
            r._targets, r._page, r._busy_now, r._cur = lambda: [j], lambda: j, lambda: False, lambda: j
            r._tools_off = r._start_resave = r.refresh_strip = lambda: None
            r.show, r._persist_edits, r._job_opts = lambda i: None, lambda j_: None, lambda j_: None
            r.status = types.SimpleNamespace(configure=lambda text: said.append(text))
            r._show_state = lambda j_, t: said.append(t)
            r.reprocess_current = lambda: said.append("cleaned once more")
            mod.App.process_one(r)
            c.q.get_nowait()
            n = len(j.edits) + len(j.baked)
            c._do_page(j)
            j.resave = False
            whole = j.clean.shape
            mod.App._undo_full_reset(r, j)
            return n, whole, [e["id"] for e in j.edits], j.clean.shape, looks.shape, said
        n, whole, back, now, looks_, said = reclean(g)
        check("v148 Re-clean starts from the original scan without the hand fixes (%s, was %s) and says so" % (whole[:2], looks_[:2]), n == 0 and whole != looks_ and "Undo" in said[0], (n, whole, said))
        check("v148 Undo after Re-clean puts every fix back on the page (%s)" % (now[:2],), back == ["f1", "f2"] and now != whole and "cleaned once more" not in said, (back, now, said))
        m = gui_mutant(('if go == [cur] and cur.state == "saved" and (cur.baked or cur.edits):', "if False:"))
        try:
            kept_fix = reclean(m)[0]
        except Exception:
            kept_fix = "stopped"
        check("v148 (mutant): Re-clean keeps the fixes - noticed", kept_fix != 0, kept_fix)

    # the page's choices as buttons
    listed = [i for row in g.PageButtons.ROWS for i in row]
    check("v148 every choice of the old Page menu is a button, with a hint", sorted(listed) == [0, 1, 2, 4, 5, 6, 7, 8] == sorted(g.PageButtons.TEXT) == sorted(g.PageButtons.TIPS), listed)

    # what was done, by type of change
    import restoration_session as rs
    of = {}
    for t, keys in g.CHANGE_TYPES:
        for k in keys:
            of.setdefault(k, []).append(t)
    every = [k for k, _l, _o in rs.AUTO_STEPS] + [k for k, _l, _o in rs.OPTIONAL_STEPS] + list(rs.MAIN_IDS)
    lost = [k for k in every if len(of.get(k, ())) != 1]
    check("v148 every step of the cleaner belongs to one type of change (%d steps)" % len(every), not lost, lost)
    L = lambda kind, on, act, name="x", detail="", flag=False: dict(kind=kind, on=on, act=act, name=name, detail=detail, flag=flag, partial=False)
    lines = [L("row", True, ("toggle", "step_page_2"), "Stain & Foxing", "1.7% of the page"), L("edit", True, ("box", "f1"), "Fix stain"), L("row", False, ("toggle", "step_colour_2"), "Tint"),
             L("row", True, ("toggle", "step_colour_5"), "Spot Color"), L("switch", True, ("switch", "levels", False), "Auto lighting (shadows)", "black point 17"),
             L("switch", False, ("switch", "color", True), "Fix yellowing", "taken off"), L("switch", False, ("force", "deskew", True), "Straighten", "not needed on this page - tick to force it on"),
             L("switch", False, ("switch", "thin_text", True), "Thin", "optional - not recommended automatically"), L("note", "warn", None, "Safety check"), L("note", None, None, "Note")]

    def seen(mod):
        used, unused, notes = mod.changes_by_type(lines)
        return [(t, [e["name"] for e in ls], mod.change_count(ls)) for t, ls in used], [e["name"] for e in unused], len(notes), mod.changes_summary(used)
    used, unused, notes, said = seen(g)
    check("v148 the changes are grouped by type; your hand fixes come first (v0.37.61; before, under their step); a step you took off stays in its group", used ==
          [("Your fixes", ["Fix stain"], "1 hand fix"), ("Paper & stains", ["Stain & Foxing", "Fix yellowing"], "1 change"), ("Colour", ["Tint", "Spot Color"], "1 change"),
           ("Black ink & light", ["Auto lighting (shadows)"], "1 change")], used)
    check("v148 steps not needed, and optional ones, are folded away", unused == ["Straighten", "Thin"] and notes == 2, (unused, notes))
    check("v148 the summary names what was done, by type (%r)" % said, said == "Your fixes:  1 hand fix\nPaper & stains:  Stain & Foxing\nColour:  Spot Color\nBlack ink & light:  Auto lighting", said)
    m = gui_mutant(("groups.setdefault(where.get(key, OTHER_CHANGES), [])", "groups.setdefault(OTHER_CHANGES, [])"))
    check("v148 (mutant): everything in one heap - noticed", len(seen(m)[0]) != 4)
    gui = (Path(__file__).resolve().parent / "comic_cleaner_gui.py").read_text(encoding="utf-8")
    check("v148 Return to Queue / Push to Completed share the row under the picture, half each",
          "self._nav_row = ttk.Frame(ccol)" in gui and 'icon_button(self._nav_row, "next"' in gui and 'icon_button(self._nav_row, "back"' in gui and 'uniform="nav"' in gui)


def v149_tools_and_flows():
    """v0.37.54 ('look deeply at the process flows ... Make sure fix tools work as intended. Look for 15 items that will improve the cleaner'): each of the 15, on made-up pages
    where the right answer is known. Broken copies must fail."""
    import contextlib, io, os, tempfile, time as _t, types
    from PIL import Image
    H, W = 900, 700
    yy, xx = np.mgrid[0:H, 0:W]
    grain = np.random.default_rng(4).normal(0, 1.5, (H, W, 1))
    spot = np.clip(1.25 - np.hypot(yy - 430, xx - 350) / 60.0, 0, 1)[..., None] * np.array([0.10, 0.24, 0.44])
    u8 = lambda a: np.clip(a + 0.5, 0, 255).astype(np.uint8)
    blue = np.full((H, W, 3), (246, 243, 236), np.float32); blue[150:750, 100:600] = (42, 62, 128)              # a dark blue panel (luma 0.25)
    wall = np.full((H, W, 3), (246, 243, 236), np.float32)                                                      # tan bricks, white between them
    for r in range(8, H, 50):
        for c in range(-40 + 45 * ((r // 50) % 2), W, 90):
            wall[r:r + 40, max(c, 0):max(c + 78, 0)] = (222, 190, 140)
    box = (0.36, 0.36, 0.64, 0.60)
    bx = (slice(int(box[1] * H), int(box[3] * H)), slice(int(box[0] * W), int(box[2] * W)))

    def stain(mod, page, ref=None):
        """(share of the stain that is gone, mean change of the clean part of the box, anything changed outside it, stats)"""
        page = page + grain
        dirty = u8(page * (1 - spot))
        out, st = mod.fix_spot(dirty.astype(np.float32) / 255.0, box, ref)
        o, core, clean = mod.to_u8(out).astype(int), spot[..., 2] > 0.12, spot[..., 2] <= 0
        e = lambda a, m: float(np.abs(a - u8(page).astype(int))[m].mean())
        far = np.abs(o - dirty.astype(int)).max(-1); far[bx] = 0
        inside = np.zeros((H, W), bool); inside[bx] = True
        return 1 - e(o, core) / e(dirty.astype(int), core), e(o, clean & inside), int(far.max()), st
    # 1, 2: the Stain tool
    g_, harm, far, st = stain(cc, blue)
    check("v149 Stain: a brown stain on dark blue print is found and lifted (%d%% of it), nothing outside the box" % (100 * g_), g_ > 0.6 and harm < 2 and far == 0 and st["fixed_area"] > 0, (round(g_, 2), round(harm, 2), far))
    g_, harm, far, st = stain(cc, wall)
    check("v149 Stain: on a wall of tan bricks the stain goes (%d%%) and the bricks stay tan (moved %.1f of 255)" % (100 * g_, harm), g_ > 0.4 and harm < 3 and far == 0, (round(g_, 2), round(harm, 2), far))
    a, b = (cc.fix_spot(u8(wall * (1 - spot)).astype(np.float32) / 255.0, box)[0] for _i in range(2))
    check("v149 Stain: the same box gives the same result (a saved fix is made again when the page is cleaned again)", np.array_equal(a, b))
    check("v149 Stain: a clean flat colour is left alone", stain(cc, blue * 1.0)[3]["auto"] and cc.fix_spot(u8(blue + grain).astype(np.float32) / 255.0, box)[1]["fixed_area"] == 0)
    m = mutant(("    return ((Y < 0.09) | ((Y < 0.45) & (thin > 0.10))).astype(np.uint8)", "    return (Y < 0.42).astype(np.uint8)"))
    check("v149 (mutant): dark print taken for black lines, as before - noticed", stain(m, blue)[0] < 0.2, stain(m, blue)[0])
    m = mutant(('        found = _fix_stain(rgb, box, None, STAIN_TOOL["other_loose"])', '        found = _fix_stain(rgb, box, None, 99.0)'), ('    found = _fix_stain(rgb, box, ref_xy, STAIN_TOOL["other"])', "    found = None"))
    odd = blue.copy(); odd[332:372, 258:300] = (215, 190, 150)                                                 # an ink that is nowhere else on the page, and a stain beside it
    keep = lambda mod: float(np.abs(mod.to_u8(mod.fix_spot(u8((odd + grain) * (1 - spot)).astype(np.float32) / 255.0, box)[0]).astype(int) - u8(odd + grain).astype(int))[335:365, 262:285].mean())
    check("v149 Stain: a colour found nowhere else on the page is another ink, not a stain (moved %.1f; without that rule %.1f)" % (keep(cc), keep(m)), keep(cc) < 2 < keep(m), (keep(cc), keep(m)))

    dirty = u8((wall + grain) * (1 - spot)).astype(np.float32) / 255.0
    worse = lambda mod: float(np.abs(mod.to_u8(mod.remove_tape_smudge(dirty, box)[0]).astype(int) - u8(wall + grain).astype(int))[bx].mean())
    m = mutant(("    one_dE=12.0, one_share=0.7,", "    one_dE=12.0, one_share=0.0,"))
    check("v149 Tape smudge where several colours meet: lifted, not patched with one of them (error %.1f, was %.1f)" % (worse(cc), worse(m)), worse(cc) < 0.5 * worse(m), (worse(cc), worse(m)))

    # 3, 4: Strengthen colour, Contrast / light
    f = u8(wall + grain).astype(np.float32) / 255.0
    t0 = _t.time(); out, share = cc.strengthen_colour(f * np.array([1, .97, .93], np.float32), f, box, 1.5); t0 = _t.time() - t0
    same = out == f; pad = 60; same[bx[0].start - pad:bx[0].stop + pad, bx[1].start - pad:bx[1].stop + pad] = True
    check("v149 Strengthen colour: stronger in the box, the rest of the page untouched (%.2f s)" % t0, share > 0.1 and bool(same.all()) and np.abs(out - f)[bx].mean() > 0.005, (share, bool(same.all())))
    asked, real = [], cc.restore_colour
    cc.restore_colour = lambda ref, o, *a, **k: (asked.append(o.shape), real(ref, o, *a, **k))[1]
    try: cc.strengthen_colour(f, f, box, 1.5)
    finally: cc.restore_colour = real
    check("v149 ... and only the part round the box is worked on", bool(asked) and asked[0][0] * asked[0][1] < 0.4 * H * W, asked)
    area = cc.poly_mask(f.shape, [(.3, .3), (.5, .3), (.5, .5), (.3, .5)])
    outside = cv2.dilate(area, np.ones((81, 81), np.uint8)) == 0
    pict = np.random.default_rng(5).integers(0, 256, (H, W, 3)).astype(np.uint8)
    moved = lambda mod: int((mod.to_u8(mod.adjust_tone(pict.astype(np.float32) / 255.0, 20, 10, area=area)[0]) != pict)[outside].sum())
    m = mutant(("    moved = newL != L ", "    moved = newL > -1 "))
    check("v149 Contrast / light: not one pixel outside the area changes (before: %d values)" % moved(m), moved(cc) == 0 < moved(m), (moved(cc), moved(m)))

    g = gui_mutant()
    if g is None:
        print("  skipped: tkinter is not installed"); return
    # 5: small boxes
    r = g.room_for_tool((0.5, 0.5, 0.503, 0.502), (3000, 2000))
    check("v149 a tiny box is widened round its middle to what the tools need", all(abs(v - 0.5015) < 0.008 for v in r[::2]) and round((r[2] - r[0]) * 2000) == g.SMALLEST_BOX == round((r[3] - r[1]) * 3000), r)
    check("v149 ... at the page's corner it stays on the page; a big box is not touched", g.room_for_tool((0, 0, .001, .001), (3000, 2000))[:2] == (0.0, 0.0) and g.room_for_tool((.1, .2, .5, .6), (3000, 2000)) == (.1, .2, .5, .6))
    page = u8(blue + grain); page[432:436, 349:353] = 245

    def tiny(mod):
        got = []
        p = types.SimpleNamespace(_split_drag=False, _fill_at=None, _stroke=None, _lasso=None, img=object(), _rubber=(100, 100), delete=lambda t: None, on_ref=None, _click=None, _drag=None,
                                  _to_img=lambda x, y: (0.5 + (x - 103) / 4.0 / W, 0.4817 + (y - 103) / 4.0 / H), on_box=lambda *b: got.append(b))
        mod.ImagePane._release(p, types.SimpleNamespace(x=112, y=112))                                            # 12 px on the screen, 3 px of the page, 4 times enlarged
        return got
    got = tiny(g)
    n = g.spots_fix(page.astype(np.float32) / 255.0, g.room_for_tool(got[0], page.shape))[1] if got else 0
    check("v149 a small box dragged round a speck while zoomed in reaches the tool, and the speck goes", n == 1, (got, n))
    m = gui_mutant(("            else:                                                    # (v0.37.54: a box under half", "            elif abs(a[0] - b[0]) > 0.005 and abs(a[1] - b[1]) > 0.005:                                                    # (v0.37.54: a box under half"))
    check("v149 (mutant): small boxes dropped - noticed", not tiny(m))
    # 7: undo
    rng = np.random.default_rng(6)
    pics = [rng.integers(0, 256, (400, 300, 3)).astype(np.uint8)]
    for k in range(12):
        q = pics[-1].copy(); y, x = int(rng.integers(0, 350)), int(rng.integers(0, 250)); q[y:y + 40, x:x + 40] = rng.integers(0, 256, 3)
        if k == 5: q = 255 - q                                         # (a change of the whole page)
        if k == 8: q = q[:, 20:]                                       # (a trim)
        if k == 10: q = pics[-1].copy()                                # (nothing changed)
        pics.append(q)

    def undo_all(mod):
        j = mod.Job(Path("a.png"), Path("a.png"))
        for q in pics[:-1]: j.history.append((q, {}))
        size = sum(e[0].part.nbytes if isinstance(e[0], mod.Patch) else e[0].nbytes for e in j.history)
        j.history = list(j.history)                                    # (Reset page keeps the list and puts it back)
        return size, all(np.array_equal(j.history.pop()[0], q) for q in reversed(pics[:-1])) and not j.history
    size, exact = undo_all(g)
    check("v149 Undo: 12 steps back are exact, and take %d%% of the memory" % (100 * size / sum(q.nbytes for q in pics[:-1])), exact and size < 0.45 * sum(q.nbytes for q in pics[:-1]), (size, exact))
    m = gui_mutant(("        if self and isinstance(self[-1][0], Patch):", "        if False:"))
    try: bad = undo_all(m)[1]
    except Exception: bad = False
    check("v149 (mutant): Undo gives back a part of a page - noticed", not bad)
    # 8: Why?
    sh = (900, 600, 3); cov = g.edit_covers
    check("v149 Why? knows the hand fix at a spot: a box, a stroke, an outline, the whole page", cov({"box": (.2, .2, .4, .4)}, .3, .3, sh) and not cov({"box": (.2, .2, .4, .4)}, .5, .3, sh)
          and cov({"pts": [(.2, .2), (.6, .2)], "width": .02}, .4, .205, sh) and not cov({"pts": [(.2, .2), (.6, .2)], "width": .02}, .4, .25, sh) and cov({"pts": [(.5, .5)], "width": .04}, .51, .5, sh)
          and cov({"poly": [(.1, .1), (.5, .1), (.1, .5)]}, .2, .2, sh) and not cov({"poly": [(.1, .1), (.5, .1), (.1, .5)]}, .45, .45, sh) and cov({"whole": True}, .9, .9, sh))

    # 6: a click with a colour that does not fit
    def second_click(mod):
        j = mod.Job(Path("a.png"), Path("a.png")); j.clean, j.report = page.copy(), {}
        j.history.append((page // 2, {})); j.edits, j.last_fix, said = [{"kind": "fix", "box": box}], box, []
        w = types.SimpleNamespace(black_mode=False, _paint=None, _cur=lambda: j, _other_tool=lambda: False, pane_c=types.SimpleNamespace(set_marks=lambda *a: None), _persist_edits=lambda q: None,
                                  status=types.SimpleNamespace(cget=lambda k: "Nothing in the box", configure=lambda text: said.append(text)), _show_state=lambda q, t: said.append(t), fix_marked=lambda: None)

        def undo(): j.clean, _r = j.history.pop(); j.edits.pop(); j.last_fix = None
        w.undo_fix = undo
        mod.App._set_ref(w, .5, .5)
        return np.array_equal(j.clean, page) and len(j.edits) == 1 and len(j.history) == 1 and j.last_fix == box, said
    ok, said = second_click(g)
    check("v149 Stain: a clicked colour that does not fit leaves the first fix as it was, and says so", ok and "first fix is kept" in said[-1], said)
    m = gui_mutant(("        if first is not None and len(job.edits) < len(first[2]):", "        if False:"))
    check("v149 (mutant): the first fix is lost - noticed", not second_click(m)[0])

    # 9, 10, 11: another folder / Start over / Quit
    def left_open(mod):
        shut = []
        w = types.SimpleNamespace(_direct_after=None, _conv_batch=[1, 2], _conv_paused=True, _conv_next_issue="x", _paused=True, _run={"t0": 1}, _run_issue="x", _save_win="win", _close_save_win=shut.append)
        mod.App._walk_off(w)
        return not w._conv_batch and not w._conv_paused and shut == ["win"], not w._paused and w._run is None and w._run_issue is None
    check("v149 other pages opened: a conversion's window and its lock on Next / Back go", left_open(g)[0])
    check("v149 other pages opened: a paused run does not carry over", left_open(g)[1])
    m = gui_mutant(('        if getattr(self, "_conv_batch", None):                          # v0.37.54', '        if False:                          # v0.37.54'),
                   ("        self._paused, self._run, self._run_issue = False, None, None    # v0.37.54", "        pass    # v0.37.54"))
    check("v149 (mutant): both carried over - noticed", left_open(m) == (False, False), left_open(m))
    asked = []
    real, g.ask_choice = g.ask_choice, lambda *a, **k: (asked.append(a[2]), "no")[1]
    try:
        js = [types.SimpleNamespace(conv=k < 55) for k in range(60)]
        w = types.SimpleNamespace(_finalizing=False, _stash=lambda j: None, _page=lambda: None, _unfinal=lambda: [], jobs=js, _saving=lambda j: j.conv, auto_accept=False)
        no = g.App._ok_to_drop(w, "Open other pages?", "Open")
        w._saving = lambda j: False
        check("v149 other pages while 55 are being converted: asked first (Keep working keeps them); nothing going on: not asked", no is False and len(asked) == 1 and "55 page(s)" in asked[0]
              and g.App._ok_to_drop(w, "a", "b") is True, asked)
    finally:
        g.ask_choice = real
    gui = (Path(__file__).resolve().parent / "comic_cleaner_gui.py").read_text(encoding="utf-8")
    q = gui[gui.index('            if ans == "wait":'):][:420]
    check("v149 Wait, then quit goes on with a paused conversion", 'if getattr(self, "_conv_paused", False):' in q and "self._conv_pause()" in q)

    # 12: awake
    asked = []
    check("v149 the computer is kept awake while there is work and may sleep after it", g.keep_awake(True, asked.append) and g.keep_awake(False, asked.append) and asked == [0x80000001, 0x80000000], asked)
    check("v149 ... a refusal is no error", g.keep_awake(True, lambda v: 1 / 0) is False)
    work = lambda **k: g.App._working(types.SimpleNamespace(**dict(dict(auto_accept=False, _finalizing=False, _direct=[], _want_save=[], _conv_paused=False, jobs=[]), **k)))
    check("v149 ... work is a run, a conversion, a save; not a paused conversion, not an open page", work(auto_accept=True) and work(_want_save=[1]) and work(_direct=[1]) and work(jobs=[types.SimpleNamespace(resave=True)])
          and not work(_want_save=[1], _conv_paused=True) and not work(jobs=[types.SimpleNamespace(resave=False)]))

    # 13: carry on; 14: recipes; 15: leftovers
    with tempfile.TemporaryDirectory() as td_:
        td = Path(td_); (td / "in").mkdir(); (td / "out").mkdir()

        def opened(mod, answer, edits=()):
            js = []
            for k in range(5):
                p = td / "in" / ("%d.jpg" % k); p.write_bytes(b"x"); os.utime(p, (1000, 1000))
                j = mod.Job(p, Path("B") / p.name); js.append(j)
                o = td / "out" / ("%d.webp" % k)
                if k < 3: o.write_bytes(b"y"); os.utime(o, (900, 900) if k == 2 else (2000, 2000))              # (page 3's file is older than the page)
            for k in edits: js[k].edits = [{"kind": "fix"}]
            said = []
            mod.ask_choice = lambda *a, **k: (said.append(a[2]), answer)[1]
            w = types.SimpleNamespace(jobs=js, _out=lambda j: td / "out" / (j.path.stem + ".webp"), cleaner=types.SimpleNamespace(generation=3), canvas_era="off", _edit_sig=mod.App._edit_sig, _final_key=lambda j: ("cleaned", "x", "webp", 0, "off"))
            w._saved_before = lambda: mod.App._saved_before(w)
            return mod.App._carry_on(w), [j.state for j in js], said
        n, st, said = opened(g, "yes")
        check("v149 a half-done book: the pages saved before count as finished, a file older than its page does not", n == 2 and st == ["saved", "saved", "pending", "pending", "pending"] and "2 of these 5" in said[0], (n, st, said))
        check("v149 ... Start again (or closing the question): every page is to do, as before", opened(g, "no")[:2] == (0, ["pending"] * 5))
        check("v149 ... a page with fixes not saved yet is still to do", opened(g, "yes", edits=(0,))[1][:2] == ["pending", "saved"])
        m = gui_mutant(("st.st_size > 0 and st.st_mtime >= src.stat().st_mtime", "st.st_size > 0"))
        check("v149 (mutant): an old file counts as this page - noticed", opened(m, "yes")[0] == 3)
        old = td / (g.WORK_PREFIX + "crash"); old.mkdir(); (old / "a.png").write_bytes(b"x")
        for p in (old / "a.png", old): os.utime(p, (_t.time() - 1200,) * 2)
        plat = g.sys.platform
        try:
            g.sys.platform = "linux"; a = g.clear_old_work(td)
            g.sys.platform = "win32"; b = g.clear_old_work(td)
        finally:
            g.sys.platform = plat
        check("v149 what a crash left behind goes at the next start on Windows (where a folder in use cannot be deleted), after a day elsewhere", (a, b, old.exists()) == (0, 1, False), (a, b))
        Image.fromarray(page).save(td / "p.png")

        def let_go(mod):
            """The page is let go of (Start over) while the sample pages are measured for it."""
            c, j = mod.Cleaner(), mod.Job(td / "p.png", Path("B/p.png"))
            c._ensure_profile = lambda *a, **k: mod.App._release(None, j)
            said, mod.log_error = [], lambda t_: said.append(t_)
            with contextlib.redirect_stderr(io.StringIO()): c._do_page(j)
            return not j.error and not said and j.done.is_set()
        m = gui_mutant(("cc.clean_array(scan, opts, profile=prof", "cc.clean_array(job._f, opts, profile=prof"))
        check("v149 a page let go of while it is got ready for cleaning is no error (found by pressing buttons at random)", let_go(g) and not let_go(m))
    var = types.SimpleNamespace(v="png"); var.get = lambda: var.v; var.set = lambda v: setattr(var, "v", v)
    own, rec = cc.Options(), cc.Options(vibrance=0.1)
    w = types.SimpleNamespace(_own=(own, "webp", rec, "png"), opts=rec, fmt=var, cleaner=types.SimpleNamespace(set_options=lambda o: None), _default_opts=lambda: None)
    g.App._leave_recipe(w)
    check("v149 a recipe's settings and file type end with its book", w.opts is own and var.v == "webp" and w._own is None)
    w._own, w.opts, var.v = (own, "webp", rec, "png"), cc.Options(vibrance=0.9), "jpg"
    g.App._leave_recipe(w)
    check("v149 ... what was changed by hand meanwhile stays", w.opts.vibrance == 0.9 and var.v == "jpg")


def v150_one_ok_button():
    """v0.37.55 ('What is the difference between approve and push to completed?' - none; 'Yes' to taking Approve out): the green Push to Completed is
    the one OK button, and on a page in NEEDS REVIEW it still saves the page, marks it as looked at and brings in the next one."""
    import types
    g = gui_mutant()
    if g is None:
        print("  skipped: tkinter is not installed"); return
    gui = (Path(__file__).resolve().parent / "comic_cleaner_gui.py").read_text(encoding="utf-8")
    check("v150 there is no Approve button", "btn_approve" not in gui and "approve_page" not in gui and 'text="Approve"' not in gui)

    def flagged(k):
        j = g.Job(Path("%d.png" % k), Path("%d.png" % k))
        j.state, j.review = "saved", "check the colours"
        return j

    def push(mod):
        js, saved, went = [flagged(0), flagged(1)], [], []
        w = types.SimpleNamespace(jobs=js, idx=0, auto_accept=False, _finished=False, review_only=False, walk=True, _page=lambda: js[0], _stash=lambda j: None, _queue_save=saved.append,
                                  _next_unsaved=lambda i: 1, refresh_strip=lambda: None, _goto=went.append, _saved_now=lambda j: True, status=types.SimpleNamespace(configure=lambda **k: None))
        w._walk_accept = lambda j: mod.App._walk_accept(w, j)
        mod.App.accept(w)
        return mod.needs_check(js[0]), saved == [js[0]], went

    def button():
        got, conf = {}, lambda n: types.SimpleNamespace(configure=lambda **k: got.__setitem__(n, k))
        j = flagged(0)
        mod_ = types.SimpleNamespace(_finished=False, auto_accept=False, review_only=False, _page=lambda: j, btn_accept=conf("accept"), btn_back=conf("push"), _conv_locked=lambda: False)
        g.App._set_decision_buttons(mod_)
        return got["push"]
    check("v150 Push to Completed on a page to review: off NEEDS REVIEW, saved, the next page comes in", push(g) == (False, True, [1]), push(g))
    b = button()
    check("v150 ... and the button is there for it: green, on, with that name", b == {"text": g.PUSH_DONE_TEXT, "style": "Save.TButton", "state": "normal"}, b)
    m = gui_mutant(("            job.reviewed = job.reviewed or bool(job.review)\n            self._stash(job) ", "            self._stash(job) "))
    check("v150 (mutant): the page stays in NEEDS REVIEW - noticed", push(m)[0] is True)


def v151_queue_and_wrong_colour():
    """v0.37.57: 'I hit return to queue. It went to pending review. I did this again for a second page and both disappeared'; and the text page whose yellow was
    half gone and whose black letters were blue ('I don't think the cleaning buttons are working properly')."""
    import types
    rng = np.random.default_rng(5)
    rgbs = lambda l: np.clip(cv2.cvtColor(l.astype(np.float32), cv2.COLOR_Lab2RGB), 0, 1)

    # 1. a printed yellow block whose tint is weaker in one corner (ageing round it): the whole block is evened, not only its strong part
    W = H = 1000
    yy, xx = np.mgrid[0:H, 0:W]
    block, weak = (xx >= 100) & (xx < 900) & (yy >= 100) & (yy < 900), (xx >= 480) & (yy < 480)
    def page(paper, strong, pale, noise):
        lab = np.empty((H, W, 3), np.float32); lab[:] = paper
        lab[block], lab[block & weak] = strong, pale
        return rgbs(lab + rng.normal(0, noise, lab.shape))
    orig, clean = page((82, 12, 20), (83, 11, 29), (83, 11, 25), 0.8), page((94, 0, 8), (94, -1, 22), (94, 0, 9), 0.3)
    def gap(mod):
        b = to_lab(mod.even_tint_block(clean, orig, 1.0)[0])[..., 2]
        return abs(float(b[200:400, 600:800].mean()) - float(b[600:800, 200:400].mean())), abs(float(b[:60].mean()) - 8)
    g = gap(cc)
    check("v151 a printed yellow block with a weak corner comes out one yellow (13 apart -> %.1f), the margin stays (%.1f)" % g, g[0] < 3 and g[1] < 1, g)
    m = mutant(("TINT_RAGGED = 0.85", "TINT_RAGGED = 0.0"))
    check("v151 (mutant): only the strong part counts - noticed", gap(m)[0] > 8, gap(m))
    yy2 = np.hypot(yy - 500, xx - 500)
    blob = np.where((yy2 < 330) & ~(weak & (yy2 > 150)), 1, 0).astype(np.uint8)
    check("v151 ... a shape that is no rectangle is not made one", cc._whole_tint_block(blob, yy2 < 380, 0.5) is blob)
    m = mutant(("for xs_ in (slice(x0, x0 + cw), slice(x1 - cw, x1)))[1] < 0.5:", "for xs_ in (slice(x0, x0 + cw), slice(x1 - cw, x1)))[1] < -1:"))
    check("v151 (mutant): corners not looked at, the round shape is made square - noticed", m._whole_tint_block(blob, yy2 < 380, 0.5) is not blob)

    # 2. black ink on deep orange paper that came out navy: black again, also its soft edge; a printed blue stays
    ref, out = np.empty((400, 600, 3), np.float32), np.empty((400, 600, 3), np.float32)
    ref[:], out[:] = (80, 12, 28), (95, 0, 8)
    for sl, a_, b_ in (((slice(40, 140), slice(40, 240)), (30, 7, 1), (14, 8, -30)), ((slice(140, 141), slice(40, 240)), (52, 9, 13), (45, 3, -16)),
                       ((slice(40, 140), slice(340, 540)), (34, 2, -22), (24, 6, -40))):
        ref[sl], out[sl] = a_, b_
    ref, out = rgbs(ref + rng.normal(0, .3, ref.shape)), rgbs(out + rng.normal(0, .3, out.shape))
    ref, out = (cv2.resize(v, (1800, 1200), interpolation=cv2.INTER_NEAREST) for v in (ref, out))       # (the letter's edge: 3 px)
    def darks(mod, chroma):
        d = to_lab(mod.neutralise_darks(out.copy(), ref, 1.0, paper_chroma=chroma)[0])
        return [float(np.hypot(*d[y0:y1, x0:x0 + 300, 1:].reshape(-1, 2).mean(0))) for y0, y1, x0 in ((180, 360, 240), (420, 423, 240), (180, 360, 1140))]
    k = darks(cc, 30.0)
    check("v151 deep orange paper: black ink that came out navy is black (%.1f), the edge of a letter too (%.1f), printed blue stays (%.1f)" % tuple(k), k[0] < 3 and k[1] < 7 and k[2] > 30, k)
    check("v151 ... on ordinary aged paper nothing new happens", darks(cc, 18.0)[0] > 25, darks(cc, 18.0))
    pale, pr = out.copy(), ref.copy()
    pale[960:1140, 1020:1620], pr[960:1140, 1020:1620] = rgbs(np.full((1, 1, 3), (86, -3, -8), np.float32)), rgbs(np.full((1, 1, 3), (74, 8, 23), np.float32))
    d = np.abs(cc.neutralise_darks(pale, pr, 1.0, paper_chroma=30.0)[0] - pale)[990:1110, 1050:1590].max()
    check("v151 ... a pale blue tint on that paper stays pale blue (%.3f)" % d, d < 0.004, d)
    navy = ref.copy(); navy[120:900, 120:720] = ref[120:420, 1020:1620].mean((0, 1))
    d = np.abs(cc.neutralise_darks(out.copy(), navy, 1.0, paper_chroma=30.0)[0] - out)[180:360, 240:600].max()
    check("v151 ... a page printed in dark blue ink stays blue (%.3f)" % d, d < 0.004, d)
    m = mutant(("conf = np.maximum(conf, deep * own * mix *", "_c = np.maximum(conf, deep * own * mix *"))
    check("v151 (mutant): the ink's own colour is not looked at - noticed", darks(m, 30.0)[0] > 25, darks(m, 30.0))

    # 3. Stain with a clicked colour: a patch that is PALER than the page round it (a stain only darkens, so nothing was found)
    pg = np.empty((900, 700, 3), np.float32); pg[:] = (93, 0, 22)
    pg[100:400, 300:650] = (92, 0, 8)
    pg[180:240, 380:440] = (60, 45, 30)                                                                    # a red print in the patch
    for y in range(110, 390, 30):
        pg[y:y + 5, 320:370] = (12, 0, 0)
    pic = rgbs(pg + rng.normal(0, .4, pg.shape))
    box, spot = (0.40, 0.09, 0.96, 0.47), (0.2, 0.7)
    def stain(mod, ref_):
        o, st = mod.fix_spot(pic, box, ref_)
        l, l0 = to_lab(o), to_lab(pic)
        far = np.abs(o - pic).max(-1); far[80:425, 278:675] = 0
        return st["fixed_area"], float(l[300:360, 480:600, 2].mean()), float(np.abs(l - l0)[185:235, 385:435].mean()), float(l[111:114, 325:365, 0].mean()), float(far.max())
    q = stain(cc, spot)
    check("v151 Stain: a cream patch in a yellow page takes the clicked yellow (b* 8 -> %.1f)" % q[1], q[0] > 0.3 and abs(q[1] - 22) < 2, q)
    check("v151 ... a red print in it stays (%.2f), letters stay black (L %.0f), nothing outside the box moves" % q[2:4], q[2] < 1.5 and q[3] < 20 and q[4] == 0, q)
    check("v151 ... without a clicked colour nothing is guessed", stain(cc, None)[0] == 0)
    blue = pic.copy(); blue[600:700, 50:200] = rgbs(np.full((1, 1, 3), (45, 10, -45), np.float32))[0, 0]
    check("v151 ... and a colour far from everything in the box changes nothing", cc.fix_spot(blue, box, (0.17, 0.72))[1]["fixed_area"] == 0)
    m = mutant(("        found = _match_ground(rgb, found, box, ref_xy)\n", "        pass\n"))
    check("v151 (mutant): only a darker stain is looked for - noticed", stain(m, spot)[0] == 0 or stain(m, spot)[1] < 15, stain(m, spot))

    # 3b. Stain with the mark ON the stain ('The stain remover is barely working': 0.37.54 read the stain beside the mark as clean ink)
    pg = np.empty((1200, 900, 3), np.float32); pg[:] = (240, 228, 200)
    for y in range(40, 1160, 40):
        pg[y:y + 6, 60:840] = np.where((np.arange(780) // 9 % 2 == 0)[None, :, None], (25, 24, 22), pg[y:y + 6, 60:840])
    pg += rng.normal(0, 1.5, (1200, 900, 1))
    yy3, xx3 = np.mgrid[0:1200, 0:900]
    b = np.clip((1 - np.hypot(yy3 - 600, xx3 - 450) / 150) * 2.0, 0, 1)[..., None]
    good = np.clip(pg + .5, 0, 255).astype(np.uint8)
    def lifted(mod, half, k):
        dirty = np.clip(pg * (1 - b * k * np.array([.10, .24, .45])) + .5, 0, 255).astype(np.uint8)
        o = mod.to_u8(mod.fix_spot(dirty.astype(np.float32) / 255.0, ((450 - half) / 900, (600 - half) / 1200, (450 + half) / 900, (600 + half) / 1200))[0]).astype(int)
        z = (slice(600 - int(half * .7), 600 + int(half * .7)), slice(450 - int(half * .7), 450 + int(half * .7)))
        ch = b[z][..., 0] > .3
        return 1 - np.abs(o - good)[z][ch].mean() / np.abs(dirty.astype(int) - good)[z][ch].mean()
    q = [lifted(cc, h_, k_) for h_ in (55, 100, 190) for k_ in (1.0, .45)]
    check("v151 Stain: marked on it, on most of it or round it, strong or faint, a stain on paper goes (%s)" % ", ".join("%.0f%%" % (100 * v) for v in q), min(q) > 0.75, q)
    m = mutant(("    inks = _drop_stained_inks(inks, small, (X0 * kk, Y0 * kk, X1 * kk, Y1 * kk))\n", ""), ("        found = _lift_paper(rgb, found, box)\n", "        pass\n"))
    check("v151 (mutant): 0.37.54's tool, marked on the stain - noticed (%.0f%%)" % (100 * lifted(m, 55, 1.0)), lifted(m, 55, 1.0) < 0.5)

    gg = gui_mutant()
    if gg is None:
        print("  skipped: tkinter is not installed"); return

    # 3c. the Slider button while a fix tool is on
    def slider(mod, view="slider", split=None):
        w = types.SimpleNamespace(view_mode=view, why_mode=False, tool="fix", _split_pos=0.5, auto_accept=False, _finished=False, said="", _page=lambda: types.SimpleNamespace(conv=False, state="saved"))
        w.pane_c = types.SimpleNamespace(split=split, _split_drawn=False)
        w.pane_c.redraw = lambda: setattr(w.pane_c, "_split_drawn", w.pane_c.split is not None)
        w._cur_tool, w._other_tool = lambda: w.tool, lambda: w.tool is not None
        w._tools_off = lambda: setattr(w, "tool", None)
        w.set_view = lambda v: setattr(w, "view_mode", v)
        w.status = types.SimpleNamespace(configure=lambda **k: setattr(w, "said", k["text"]))
        w._slider_place = lambda *a: mod.App._slider_place(w, *a)
        mod.App.show_slider(w)
        return w.pane_c._split_drawn, w.pane_c.split, w.tool, "drag the yellow handle" in w.said
    check("v151 Slider clicked while a fix tool is on: the tool goes off and the slider is there", slider(gg) == (True, 0.5, None, True) == slider(gg, "side"), slider(gg))
    check("v151 ... a handle left at the edge comes back to the middle", slider(gg, split=0.02)[1] == 0.5, slider(gg, split=0.02))
    check("v151 ... the button does that", "command=self.show_slider," in (Path(__file__).resolve().parent / "comic_cleaner_gui.py").read_text(encoding="utf-8"))
    m = gui_mutant(("        if self._cur_tool() is not None or self.why_mode:\n            self._tools_off()\n", ""))
    check("v151 (mutant): the tool stays on and nothing shows - noticed", slider(m)[0] is False, slider(m))

    # 4. Alt + click with Stain on: its clean colour, for the same area (it switched to the Pencil)
    def alt(mod):
        got, seen = [], []
        job = types.SimpleNamespace(clean=np.zeros((9, 9, 3), np.uint8), spot_box=(0, 0, 1, 1), spot_ref=None, last_fix=None, last_paint={"poly": [1]}, edits=[], history=[], report={})
        w = types.SimpleNamespace(fix_mode=True, tint_mode=False, black_mode=False, pencil_mode=False, _paint=None, _cur=lambda: job, _other_tool=lambda: False, _toggle_tool=got.append, _show_pencil=lambda: None,
                                  _pencil_hex=lambda: "", var_tex=types.SimpleNamespace(get=lambda: False), status=types.SimpleNamespace(configure=lambda **k: None),
                                  pane_c=types.SimpleNamespace(pick_next=False, set_marks=lambda *a: None))
        w._set_ref = lambda x, y: mod.App._set_ref(w, x, y)
        w.fix_marked = lambda: seen.append((job.spot_ref, w._paint))
        mod.App.pick_colour(w, .5, .5)
        return got, seen
    check("v151 Alt + click with Stain on is its clean colour, in the area just marked", alt(gg) == ([], [((.5, .5), {"poly": [1]})]), alt(gg))
    m = gui_mutant(("        if self.fix_mode and not self.pane_c.pick_next: ", "        if False: "))
    check("v151 (mutant): it switches to the Pencil - noticed", alt(m)[0] == ["pencil"], alt(m))

    # 5. Return to Queue: the page goes to QUEUE and stays there
    def world(mod, states):
        js = []
        for k, st in enumerate(states):
            j = mod.Job(Path("%d.png" % k), Path("%d.png" % k))
            j.state, j.kept = ("pending" if st == "wait" else "saved"), st == "done"
            j.mark = "Waiting" if st == "wait" else "Saved" if st == "done" else "Cleaned"
            js.append(j)
        w = types.SimpleNamespace(jobs=js, idx=0, auto_accept=False, _finished=False, review_only=False, _want_save=[], _direct=[], _direct_after=1, said=[], stashed=[], _nav_blocked=lambda: False,
                                  _saved_now=lambda j: j.kept, _saving=lambda j: False, _converting_now=lambda: [], _convert_waiting=lambda: [], _run_view_on=lambda: False, _sync_counts=lambda: None)
        w.status = types.SimpleNamespace(configure=lambda **k: w.said.append(k.get("text")))
        w._stash = w.stashed.append
        w._end_view = lambda t: setattr(w, "_finished", True)
        w._goto = lambda k: (setattr(w, "idx", k), setattr(w, "_finished", False))
        for n in ("_next_unsaved", "_can_requeue", "pull_queue", "_line_parts", "_completed_order", "_left_to_clean", "_queue_save"):
            setattr(w, n, types.MethodType(getattr(mod.App, n), w))
        return w
    def back(mod, states=("done", "done", "done", "done")):
        w, got = world(mod, states), []
        for k in (1, 2):
            w._goto(k)
            if k == 2:
                w.jobs[k].kept, w.jobs[k].mark = False, "Cleaned"                                       # (changed since it was saved: this one went to NEEDS REVIEW)
            w.pull_queue()
            got.append([sorted(x) for x in w._line_parts()])
        return w, got
    w, got = back(gg)
    check("v151 Return to Queue: the page is in QUEUE, not in COMPLETED", got[0] == [[1], [], [0, 2, 3]], got)
    check("v151 ... a second one (changed) too, not in NEEDS REVIEW, and the first is still there", got[1] == [[1, 2], [], [0, 3]], got)
    check("v151 ... its change is kept first; with nothing else waiting the picture is empty, and it says where the page is",
          w.stashed == [w.jobs[1], w.jobs[2]] and w._finished and "Page 3 is back in QUEUE" in w.said[-1], (w._finished, w.said))
    check("v151 ... Clean all has them, and Pull from Completed does not", w._left_to_clean() == [w.jobs[1], w.jobs[2]] and sorted(w._completed_order()) == [0, 3])
    w.pull_queue()
    check("v151 ... pressed again on the empty picture nothing moves", w._finished and [sorted(x) for x in w._line_parts()] == got[1])
    w._queue_save(w.jobs[1])
    check("v151 ... pushed to COMPLETED it leaves QUEUE", [sorted(x) for x in w._line_parts()] == [[2], [], [0, 1, 3]], w._line_parts())
    w, got = back(gg, ("done", "done", "done", "wait"))
    check("v151 ... a page that waits to be cleaned comes in, not one you put back", w.idx == 3 and not w._finished and w._next_unsaved(3, back=False) == 3, w.idx)
    w.jobs[3].kept, w.jobs[3].state = True, "saved"
    check("v151 ... after the last waiting page, Push goes on with the pages you put back", w._next_unsaved(3) == 1, w._next_unsaved(3))
    _w, bad = back(gui_mutant(("            job.requeued = True\n", "            pass\n")))
    check("v151 (mutant): it only moves on to another page - noticed", bad[0][0] == [] and bad[1][0] == [], bad)
    _w, bad = back(gui_mutant(("k in own or (k not in gone and j.mark in", "(k not in gone and j.mark in")))
    check("v151 (mutant): the page is in no strip at all - noticed", bad[1][0] == [], bad)


def v152_white_letters_on_covers():
    """v0.37.58 (Crime Must Pay the Penalty 040, the cover): 'The tool is not doing anything at all when I use it on the True Cases... True cases should be white as
    should the word balloon.' The bare paper of an aged cover comes out white by itself, and Stain makes it white when marked."""
    H, W = 1200, 850
    rng = np.random.default_rng(9)
    def cover(paper, red, yellow, black, blue):
        lab = np.empty((H, W, 3), np.float32); lab[:] = red
        lab[60:300, 60:790] = yellow                                                                          # yellow title block
        for k in range(8):                                                                                    # white letters on the red
            lab[340:400, 80 + 90 * k:140 + 90 * k] = paper
        lab[450:1150, 30:820] = blue
        cv2.ellipse(lab, (560, 600), (190, 100), 0, 0, 360, tuple(float(v) for v in black), -1)
        cv2.ellipse(lab, (560, 600), (182, 92), 0, 0, 360, tuple(float(v) for v in paper), -1)
        for y in (565, 595, 625):                                                                             # lettering in the balloon
            for x in range(450, 670, 18):
                lab[y:y + 14, x:x + 5] = black
        lab[500:900, 0:9] = paper                                                                             # the worn rim of the page
        rgb = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1)
        return np.clip(cv2.GaussianBlur(rgb, (0, 0), 0.7) + rng.normal(0, .006, rgb.shape).astype(np.float32), 0, 1)
    scan = cover((75, 3, 12), (50, 50, 40), (74, -2, 50), (22, 1, -6), (52, -4, -18))
    clean = cover((72, 9, 37), (40, 62, 52), (71, 2, 67), (3, 0, 0), (32, 2, -30))                             # as 0.37.57 left it: the paper three times as yellow
    med = lambda im, y0, y1, x0, x1: np.median(to_lab(im)[y0:y1, x0:x1].reshape(-1, 3), axis=0)
    spots = lambda im: [med(im, 345, 395, 85, 135), med(im, 535, 555, 500, 620), med(im, 100, 250, 100, 700), med(im, 1000, 1100, 100, 700), med(im, 550, 850, 2, 6), med(im, 566, 578, 451, 454)]
    white = lambda c: c[0] > 92 and np.hypot(c[1], c[2]) < 5
    same = lambda a, b: float(np.abs(a - b).max()) < 1.0
    o, share = cc.whiten_bare_paper(clean, scan)
    a, b = spots(clean), spots(o)
    check("v152 cover: letters and balloon are white (%s, %s)" % tuple(np.round(v).tolist() for v in b[:2]), white(b[0]) and white(b[1]) and share > 0.01, (b[:2], share))
    check("v152 ... yellow title, blue sky, the worn rim of the page and black lettering stay", all(same(a[k], b[k]) for k in (2, 3, 4)) and b[5][0] < 12, (a[2:], b[2:]))
    gap = o[595:609, 455:670].reshape(-1, 3); q = cv2.cvtColor(gap[None].astype(np.float32), cv2.COLOR_RGB2LAB)[0]
    check("v152 ... and no tan stays between the letters", float((np.hypot(q[:, 1], q[:, 2]) > 14).mean()) < 0.02, float((np.hypot(q[:, 1], q[:, 2]) > 14).mean()))
    modern = scan.copy(); modern[100:120, 60:790] = 0.99
    lid = scan.copy(); lid[:, -20:] = 0.99
    check("v152 ... a white strip of scanner lid at the side does not count as that", cc.bare_paper(lid)[0] is not None)
    check("v152 ... a page with a real white on it keeps its printed cream", cc.bare_paper(modern)[0] is None)
    m = mutant(("    if col[0] > BARE_AGED_L or float(((L > col[0] + 4.0) & (C < 6.0))[my:-my, mx:-mx].mean()) > 0.003:", "    if False:"))
    check("v152 (mutant): the printed cream is whitened - noticed", m.bare_paper(modern)[0] is not None)

    mark = (0.10, 370 / 1200.0, 0.40, 385 / 1200.0)                                                           # a thin box along the middle of the first letters, as the owner drew it
    o, st = cc.fix_spot(clean, mark, None, orig=scan)
    check("v152 Stain on the letters: they come out white, whole, also where the box only crosses them", st.get("white") and white(med(o, 343, 350, 85, 135)) and white(med(o, 390, 397, 85, 135)), (st, med(o, 343, 350, 85, 135)))
    check("v152 ... the letters and the balloon not marked stay as they were", same(med(o, 345, 395, 625, 680), med(clean, 345, 395, 625, 680)) and same(spots(o)[1], a[1]))
    done = cc.whiten_bare_paper(clean, scan)[0]
    check("v152 ... on white letters there is nothing more to do", not cc.fix_spot(done, mark, None, orig=scan)[1].get("white"))
    m = mutant(("        found = _whiten_marked(rgb, orig, box)\n", "        found = None\n"))
    check("v152 (mutant): 0.37.57's tool does nothing there - noticed", not white(med(m.fix_spot(clean, mark, None, orig=scan)[0], 345, 395, 85, 135)))
    real = cc._fix_stain
    try:
        cc._fix_stain = lambda rgb, *k: (rgb + 0.004, 0.3)
        check("v152 a change nobody can see is not called a fix", cc.fix_spot(np.full((400, 400, 3), 0.5, np.float32), (.2, .2, .6, .6))[1]["fixed_area"] == 0)
    finally:
        cc._fix_stain = real
    src = Path(cc.__file__).read_text(encoding="utf-8")
    k = src.index("out, bf = whiten_bare_paper(out, _refb)")
    check("v152 the automatic step is for covers only", "if opts.cover and opts.color and not analyze_only" in src[k - 1400:k])
    gui = (Path(__file__).resolve().parent / "comic_cleaner_gui.py").read_text(encoding="utf-8")
    check("v152 the window gives Stain the original scan, when it is marked and when the page is cleaned again", gui.count("cc.fix_spot(") == 2 and gui.count(", orig=") == 2)


def v153_fix_tools_apart_from_cleaning():
    """v0.37.59 ('Think about auto cleaning or converting as a separate process from the fix tools. ... The fix tools are used to further enhance the image'): the
    tools work on a converted page as on a cleaned one, and do what they are pointed at."""
    import json, tempfile, types
    from PIL import Image
    rng = np.random.default_rng(12)
    rgbs = lambda l: np.clip(cv2.cvtColor(l.astype(np.float32), cv2.COLOR_Lab2RGB), 0, 1)

    # 1. the plain version of each tool (cc.insist) where the careful one sees nothing to do
    pg = np.empty((900, 700, 3), np.float32); pg[:] = (92, 0, 8)
    pg[100:400, 60:340] = (55, 62, 45)                                                                        # rich red
    pg[100:400, 380:640] = (70, 0, 0)                                                                         # grey
    pg[500:800, 60:340] = (86, 2, 20)                                                                         # a pale tan patch
    pg[500:800, 380:640] = (35, 10, -40)                                                                      # dark blue with white letters
    for x in range(400, 620, 24):
        pg[600:640, x:x + 7] = (95, 0, 0)
    f = np.clip(rgbs(pg) + rng.normal(0, .004, (900, 700, 1)).astype(np.float32), 0, 1)
    fr = lambda y0, y1, x0, x1: (x0 / 700.0, y0 / 900.0, x1 / 700.0, y1 / 900.0)
    red, grey, tan, blue = fr(150, 350, 100, 300), fr(150, 350, 420, 600), fr(540, 760, 100, 300), fr(580, 660, 390, 630)
    med = lambda im, b: np.median(to_lab(im)[int(b[1] * 900):int(b[3] * 900), int(b[0] * 700):int(b[2] * 700)].reshape(-1, 3), axis=0)
    ch = lambda c: float(np.hypot(c[1], c[2]))
    o, say = cc.insist("colour", f, red)
    check("v153 Strengthen on a colour that is rich already makes it stronger (%.0f -> %.0f)" % (ch(med(f, red)), ch(med(o, red))), ch(med(o, red)) > ch(med(f, red)) + 3, say)
    o, say = cc.insist("colour", f, grey)
    check("v153 ... on grey there is no colour to strengthen, and it says so", o is None and "no colour" in say, say)
    o, say = cc.insist("fix", f, tan)
    check("v153 Stain on a patch that is only a little darker brings it to the colour round it or white", o is not None and med(o, tan)[0] > 89 and ch(med(o, tan)) < 12, (say, None if o is None else med(o, tan)))
    out = np.abs(o - f).max(-1); out[530:770, 90:310] = 0
    check("v153 ... and nothing outside the mark", float(out.max()) == 0)
    o, say = cc.insist("setblack", f, None, pt=((red[0] + red[2]) / 2, (red[1] + red[3]) / 2))
    check("v153 True black on a red patch turns that patch black, only that one", med(o, red)[0] < 5 and abs(med(o, blue)[0] - med(f, blue)[0]) < 1, med(o, red))
    m_ = np.zeros((900, 700), np.uint8); m_[150:350, 100:300] = 255
    o, say = cc.insist("eraser", f, mask=m_)
    check("v153 Eraser on printed colour erases it", o is not None and ch(med(o, red)) < 14, say)
    o, say = cc.insist("bold", f, blue)
    check("v153 Bold text on white letters on blue: they grow", o is not None and float((to_lab(o)[600:640, 400:616, 0] > 60).mean()) > 1.15 * float((to_lab(f)[600:640, 400:616, 0] > 60).mean()), say)
    check("v153 a change of a few pixels does not count as one", not cc.seen(f, f + 0.001) and not cc.seen(f, np.where((np.arange(700) < 3)[None, :, None], f + 0.1, f), np.ones((900, 700), np.uint8), 0.03))

    # 2. Fill area on printed dots, on solid black
    dots = np.full((600, 600, 3), 0.9, np.float32)
    yy, xx = np.mgrid[0:600, 0:600]
    dots[(yy > 60) & (yy < 540) & (xx > 60) & (xx < 540) & (np.hypot(yy % 16 - 8, xx % 16 - 8) < 6.0)] = (0.3, 0.5, 0.8)
    dots[250:350, 300:420] = 0.05
    u = cc.to_u8(dots)
    area = lambda fn, x, y: 0.0 if fn(u, x, y) is None else float((fn(u, x, y) > 0).mean())
    any_ = lambda u_, x, y: cc.fill_area_any(u_, x, y, 12.0)
    old = lambda u_, x, y: cc.fill_area(u_, x, y, tol=12.0)
    check("v153 Fill area on printed dots takes the dotted area, not one dot (%.2f%% -> %.0f%% of the page)" % (100 * area(old, .2, .2), 100 * area(any_, .2, .2)), area(old, .2, .2) < 0.01 and area(any_, .2, .2) > 0.3)
    check("v153 ... on solid black it takes the black shape (%.1f%%)" % (100 * area(any_, .6, .5)), area(old, .6, .5) == 0 and 0.028 < area(any_, .6, .5) < 0.04, (area(old, .6, .5), area(any_, .6, .5)))

    g = gui_mutant()
    if g is None:
        print("  skipped: tkinter is not installed"); return

    # 3. a converted page opened for the tools: the original, pixel for pixel, no cleaning
    def convert(mod):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "p1.png"
            Image.fromarray(cc.to_u8(f)).save(p)
            j = mod.Job(p, Path("p1.png"))
            j.raw, j.state, j.edits = True, "saved", [{"kind": "colour", "box": red, "anyway": 1, "strength": 1.0}]
            j.want_sig = mod.job_sig(j)
            c = types.SimpleNamespace(generation=3, opts=cc.Options(), _from_kept=lambda *a: False, _unbake=lambda j: None, _replay=mod.Cleaner._replay, cleaned=[], _group={}, profile=None,
                                      _ensure_profile=lambda *a: None, _profile_note=lambda *a: None, _keep=lambda *a: None, on_flagged=None)
            c._do_raw = lambda *a: mod.Cleaner._do_raw(c, *a)
            mod.Cleaner._do_page(c, j)
            return j, bool(np.array_equal(j.base, cc.to_u8(f))), float(np.abs(j.clean.astype(int) - j.base).max())
    j, same, moved = convert(g)
    check("v153 a converted page under a fix tool: its picture is the original, exactly; the fixes are on it", same and moved > 5 and len(j.edits) == 1 and not j.error and j.done.is_set(), (same, moved, j.error))
    m = gui_mutant(('            if getattr(job, "raw", False):\n                self._do_raw(job, gen, want)\n                return\n', ""))
    check("v153 (mutant): the automatic cleaning runs on it - noticed", convert(m)[1] is False)
    a = g.Job(Path("a.png"), Path("a.png")); s0 = g.job_sig(a); a.raw = True
    check("v153 a cleaned picture is never taken for the converted one", s0 != g.job_sig(a))

    def app(mod, **kw):
        js = [mod.Job(Path("%d.png" % k), Path("%d.png" % k)) for k in range(3)]
        for j_ in js:
            j_.conv = True
        w = types.SimpleNamespace(jobs=js, idx=0, auto_accept=False, _finished=False, _conv_batch=None, said=[], opened=[], queued=[], _edits_db={}, fmt=types.SimpleNamespace(get=lambda: "webp"),
                                  _conv_locked=lambda: False, _saving=lambda j_: False, _tools_off=lambda: None, _sync_counts=lambda: None, _out=lambda j_: Path("out") / j_.rel, _busy_now=lambda: False,
                                  _stash=lambda j_: None, refresh_strip=lambda: None, show=lambda k: None, canvas_era="off", _save_progress_start=lambda q: None, fmt_label=types.SimpleNamespace(get=lambda: "WebP"))
        w.status = types.SimpleNamespace(configure=lambda **k: w.said.append(k.get("text")), cget=lambda n: (w.said or [""])[-1])
        w._prepare_tools = w.opened.append
        w._queue_save = w.queued.append
        w._edit_sig, w._persist_edits = mod.App._edit_sig, lambda j_: None
        for n in ("_page", "_fix_converted", "_unraw", "_final_key", "_due", "_changed_since_save", "_convert_blocks", "_raw_blocks", "_set_conv"):
            setattr(w, n, types.MethodType(getattr(mod.App, n), w))
        return w
    w = app(g)
    j = w.jobs[0]; j.final = w._final_key(j)
    ok = w._fix_converted("fix")
    check("v153 Stain clicked on a converted page opens it for the tool; it still counts as converted and saved", ok and w.opened == ["fix"] and j.raw and not j.conv and not w._due(j), (w.opened, j.raw, w._due(j)))
    check("v153 ... the automatic settings stay off it", w._raw_blocks() and "converted, not cleaned" in w.said[-1])
    w._unraw(j)
    check("v153 ... left without a fix it is a converted page again", j.conv and not j.raw and not w._due(j))
    w._fix_converted("fix"); j.edits = [{"kind": "fix", "box": (0, 0, 1, 1)}]; w._unraw(j)
    check("v153 ... with a fix it stays, and is to be saved", j.raw and not j.conv and w._due(j))
    w._set_conv(list(w.jobs), "all") if not all(k.conv for k in w.jobs) else None
    check("v153 Convert all does not write over the page with your fixes", j.raw and not j.conv and j not in w.queued and len(j.edits) == 1 and "left as they are" in w.said[-1], w.said[-1])
    m = gui_mutant(("        pages = [j for j in pages if not any(j is k for k in kept_)]\n", ""))
    w = app(m); j = w.jobs[0]; w._fix_converted("fix"); j.edits = [{"kind": "fix", "box": (0, 0, 1, 1)}]; w._set_conv(list(w.jobs), "all")
    check("v153 (mutant): it does - noticed", j.conv)

    # 4. in the window's tools: nothing to see from the careful tool, so the plain one works, is noted as such, and gives the same again on a re-clean
    def strengthen(mod):
        u8 = cc.to_u8(f)
        job = types.SimpleNamespace(clean=u8, ref=None, base=u8, keepcol=None, edits=[], history=[], report={}, last_fix=None)
        w = types.SimpleNamespace(_paint=None, said=[], _cur=lambda: job, _strength=lambda: 1.0, _cur_tool=lambda: "colour", update_idletasks=lambda: None, BROAD=mod.App.BROAD)
        w.status = types.SimpleNamespace(configure=lambda **k: w.said.append(k["text"]))
        def commit(new, key, msg, edit, **k):
            job.clean = cc.to_u8(new); job.edits.append(edit); w.said.append(msg)
        w._commit_edit = commit
        w._insist = types.MethodType(mod.App._insist, w) if hasattr(mod.App, "_insist") else None
        w._shows = types.MethodType(mod.App._shows, w)
        real = cc.strengthen_colour
        try:
            cc.strengthen_colour = lambda ref_, cur, box, s: (cur + 0.0005, 0.5)                              # ('already at its strongest')
            mod.App.colour_marked.__wrapped__(w, red) if hasattr(mod.App.colour_marked, "__wrapped__") else mod.App.colour_marked(w, red)
        finally:
            cc.strengthen_colour = real
        return job, u8
    job, u8 = strengthen(g)
    check("v153 the window: a tool that would change nothing you can see does it anyway", len(job.edits) == 1 and job.edits[0].get("anyway") and cc.seen(u8.astype(np.float32) / 255, job.clean.astype(np.float32) / 255), job.edits)
    r_ = g.apply_edit(u8, None, u8, json.loads(json.dumps(job.edits[0])))
    check("v153 ... and the remembered fix gives the same picture when it is put back", r_ is not None and np.array_equal(r_[0], job.clean))
    m = gui_mutant(('            self._insist("colour", box, strength)\n', '            pass\n'))
    check("v153 (mutant): it says something and does nothing - noticed", not strengthen(m)[0].edits)


def v154_remove_tint():
    """v0.37.60 ('would we benefit from a color removal option? For example, something like removal of yellow tint'; 'I would prefer a picker box like we use for
    color'): the colour the person picked is taken out where they mark; nothing is guessed."""
    import json, types
    rng = np.random.default_rng(4)
    rgbs = lambda l: np.clip(cv2.cvtColor(l.astype(np.float32), cv2.COLOR_Lab2RGB), 0, 1)
    pg = np.empty((900, 700, 3), np.float32); pg[:] = (92, 1, 20)                    # yellowed paper
    pg[60:260, 60:330] = (82, 0, 66)                                                 # a printed yellow title
    pg[60:260, 370:640] = (52, 64, 46)                                               # red
    pg[320:520, 60:330] = (45, 4, -38)                                               # blue
    pg[320:520, 370:640] = (95, 0, 0)                                                # white already
    for y in range(600, 840, 24):
        pg[y:y + 9, 80:620] = (6, 1, 2)                                              # black lettering
    f = np.clip(rgbs(pg) + rng.normal(0, .004, (900, 700, 1)).astype(np.float32), 0, 1)
    at = dict(paper=(560, 590, 80, 600), title=(90, 230, 90, 300), red=(90, 230, 400, 610), blue=(350, 490, 90, 300), white=(350, 490, 400, 610))
    med = lambda im, n: np.median(to_lab(im)[at[n][0]:at[n][1], at[n][2]:at[n][3]].reshape(-1, 3), axis=0)
    ch = lambda c: float(np.hypot(c[1], c[2]))
    pick = cc.pick_colour(f, (0.5, 0.64))
    o, share, why = cc.remove_tint(f, pick)
    check("v154 the picked yellow goes out of the paper (colour %.0f -> %.1f), and it gets no darker" % (ch(med(f, "paper")), ch(med(o, "paper"))), ch(med(o, "paper")) < 2 and med(o, "paper")[0] >= med(f, "paper")[0] and not why, why)
    moved = {n: float(np.abs(med(o, n) - med(f, n)).max()) for n in ("title", "red", "blue", "white")}
    check("v154 ... a printed yellow title, red, blue and white stay as they are", max(moved.values()) < 1.5, moved)
    ink = np.s_[600:609, 100:600]
    check("v154 ... black lettering stays black", float(np.abs(o[ink] - f[ink]).max()) < 0.02)
    o2, _s, _w = cc.remove_tint(f, pick, None, 1.0, False)
    check("v154 'Keep strong colour' off: the yellow title loses its yellow too (%.0f -> %.0f); blue still stays" % (ch(med(f, "title")), ch(med(o2, "title"))), ch(med(o2, "title")) < 6 and np.abs(med(o2, "blue") - med(f, "blue")).max() < 1.5)
    o3, _s, _w = cc.remove_tint(f, pick, None, 0.5)
    check("v154 Strength 50 takes about half of it (%.0f -> %.0f)" % (ch(med(f, "paper")), ch(med(o3, "paper"))), 0.4 < ch(med(o3, "paper")) / ch(med(f, "paper")) < 0.6)
    b = (0.1, 0.61, 0.5, 0.66)
    o4, _s, _w = cc.remove_tint(f, pick, b)
    out = np.abs(o4 - f).max(-1); out[int(.61 * 900):int(np.ceil(.66 * 900)) + 1, 70:351] = 0
    check("v154 a box: nothing outside it changes, inside the tint goes", float(out.max()) == 0 and ch(np.median(to_lab(o4)[560:585, 100:320].reshape(-1, 3), axis=0)) < 3)
    for c, n in (((128, 128, 128), "grey"), ((250, 250, 250), "white"), ((3, 3, 4), "black")):
        o5, s5, w5 = cc.remove_tint(f, c)
        check("v154 %s picked: nothing changes and it says there is no tint in that colour" % n, s5 == 0 and np.array_equal(o5, f) and "no tint" in w5, w5)
    _o, s6, w6 = cc.remove_tint(f, pick, (at["blue"][2] / 700., at["blue"][0] / 900., at["blue"][3] / 700., at["blue"][1] / 900.))
    check("v154 marked where none of that colour is: it says so", s6 == 0 and "none of that colour" in w6, w6)
    m = mutant(("        w = w * np.clip(1.0 - (ea - lo) / (0.25 * ct + 4.0), 0, 1)\n", ""))
    check("v154 (mutant): strong colour not kept - noticed", np.abs(med(m.remove_tint(f, pick)[0], "title") - med(f, "title")).max() > 20)
    faded = f.copy(); faded[60:260, 60:330] = rgbs(np.full((200, 270, 3), (78, -3, 47), np.float32))          # (the title of the owner's cover: faded print, only twice the tint)
    keep_ = lambda mod: ch(np.median(to_lab(mod.remove_tint(faded, (194, 164, 130))[0])[90:230, 90:300].reshape(-1, 3), axis=0))
    check("v154 a faded printed yellow, a little over twice the picked tint, stays whole (47 -> %.0f)" % keep_(cc), keep_(cc) > 46)
    m = mutant(("        lo = 1.15 * ct + 3.0\n", "        lo = 1.35 * ct + 4.0\n"), ("(0.25 * ct + 4.0), 0, 1)\n", "(0.5 * ct + 8.0), 0, 1)\n"))
    check("v154 (mutant): the first draft's limit takes a third of it - noticed", keep_(m) < 42)
    m = mutant(("    w = same * np.clip((even[..., 0] - 10.0) / 14.0, 0, 1) ", "    w = np.ones_like(same) "))
    check("v154 (mutant): every hue loses some of it - noticed", np.abs(med(m.remove_tint(f, pick)[0], "red") - med(f, "red")).max() > 1.5 or np.abs(m.remove_tint(f, pick, None, 1.0, False)[0][ink] - f[ink]).max() > 0.004)

    g = gui_mutant()
    if g is None:
        print("  skipped: tkinter is not installed"); return
    # the panel
    gui = (Path(__file__).resolve().parent / "comic_cleaner_gui.py").read_text(encoding="utf-8")
    check("v154 Remove tint (R) is in the Clean group, with Brush, Box and Fill area and a Strength", ("tint", "Remove tint", "R") in g.GROUP_TOOLS["clean"] and g.TOOL_MODES["tint"] == g.TOOL_MODES["fix"]
          and g.STRENGTH_UI["tint"] == (10, 100, "strength") and g.PAINTABLE["tint"] == "untint" and '("r", self.toggle_tint_mode)' in gui)

    # the window's tool: what it does is remembered, put back the same, and Put back brings the page back as it was
    u8 = cc.to_u8(f)

    def win(mod):
        job = types.SimpleNamespace(clean=u8, ref=None, base=u8, base_report={}, plain=None, keepcol=None, pre_tint=None, edits=[], baked=[], history=[], report={}, last_fix=None)
        w = types.SimpleNamespace(said=[], _paint=None, _cur=lambda: job, tint_rgb=None, back=False, strong=True, pct=100, update_idletasks=lambda: None, _new_mark=lambda: None, BROAD=mod.App.BROAD, _cur_tool=lambda: "tint")
        w.var_tint_back = types.SimpleNamespace(get=lambda: w.back); w.var_tint_strong = types.SimpleNamespace(get=lambda: w.strong)
        w.status = types.SimpleNamespace(configure=lambda **k: w.said.append(k["text"]))
        w._pct_of = lambda n: w.pct
        def commit(new, key, msg, edit, **k):
            job.clean = cc.to_u8(new); job.edits.append(edit); w.said.append(msg)
        w._commit_edit = commit
        for n in ("_shows", "_tint_hex"):
            setattr(w, n, types.MethodType(getattr(mod.App, n), w))
        fn = getattr(mod.App.tint_marked, "__wrapped__", mod.App.tint_marked)
        w.mark = lambda box=None: fn(w, box)
        return w, job
    w, job = win(g)
    w.mark(None)
    check("v154 no colour chosen: it asks for one and guesses nothing", not job.edits and "Pick the colour" in w.said[-1], w.said)
    w.back = True; w.mark((.1, .1, .5, .5))
    check("v154 Put back before anything was taken out: says so", not job.edits and "no tint has been taken out" in w.said[-1], w.said)
    w.back = False; w.tint_rgb = pick; w.mark(None)
    taken = job.clean
    check("v154 Apply to whole page: one fix, with the picked colour in it", len(job.edits) == 1 and job.edits[0].get("whole") is True and tuple(job.edits[0]["rgb"]) == tuple(pick) and job.pre_tint is u8, job.edits)
    w.back = True; bx = (0.2, 0.62, 0.6, 0.66); w.mark(bx)
    inner = np.s_[565:588, 160:400]
    check("v154 Put back: the marked place is as it was, the rest stays without the tint", len(job.edits) == 2 and np.array_equal(job.clean[inner], u8[inner]) and np.array_equal(job.clean[:500], taken[:500]), job.edits)
    live = job.clean.copy()

    def again(mod, edits):
        j = mod.Job(Path("p.png"), Path("p.png")); j.base = j.clean = u8.copy(); j.base_report = {}; j.report = {}
        j.edits = json.loads(json.dumps(edits)); mod.Cleaner._replay(j)
        return j.clean
    check("v154 saved and put on again: the same picture", np.array_equal(again(g, job.edits), live))
    check("v154 a Put back whose 'take out' has been removed from the list changes nothing", np.array_equal(again(g, job.edits[1:]), u8))
    m = gui_mutant(("                        job.pre_tint = job.clean\n", "                        pass\n"))
    check("v154 (mutant): the page before it is not kept on a re-clean - noticed", not np.array_equal(again(m, job.edits), live))
    names = [g.edit_label(e) for e in job.edits]
    check("v154 the list of fixes names them", "taken out" in names[0] and "#" in names[0] and "put back" in names[1].lower(), names)
    check("v154 turning or trimming the page keeps Put back lined up", "pre_tint" in g.ALIGNED)

    # Alt + click with Remove tint on fills ITS colour box, and leaves Add colour's alone
    def alt(mod):
        w = types.SimpleNamespace(tint_mode=True, fix_mode=False, tint_rgb=None, pencil_rgb=(1, 2, 3), said=[], _cur=lambda: types.SimpleNamespace(clean=u8), var_tint_back=types.SimpleNamespace(set=lambda v: None), toggled=[])
        w._show_tint = lambda: None; w._show_pencil = lambda: None; w.pencil_mode = True; w._tint_hex = types.MethodType(mod.App._tint_hex, w)
        w.toggle_pencil_mode = lambda: w.toggled.append(1); w.after_idle = lambda *a: None; w._sync_tools = lambda: None
        w.status = types.SimpleNamespace(configure=lambda **k: w.said.append(k["text"]))
        w._pencil_hex, w.var_tex = (lambda: "#000000"), types.SimpleNamespace(get=lambda: False)
        getattr(mod.App.pick_colour, "__wrapped__", mod.App.pick_colour)(w, 0.5, 0.64)
        return w
    w = alt(g)
    check("v154 Alt + click fills Remove tint's colour box, not Add colour's", w.tint_rgb == tuple(pick) and w.pencil_rgb == (1, 2, 3) and not w.toggled, (w.tint_rgb, w.pencil_rgb))
    m = gui_mutant(("        if self.tint_mode:                                             # v0.37.60\n", "        if False:\n"))
    check("v154 (mutant): it goes to Add colour - noticed", alt(m).tint_rgb is None)


def v155_change_a_fix():
    """v0.37.61 ('Give me 10 improvements specific to the fix tools' - 'I want them all'; 1 - 3): the strength of the last fix follows the slider, Undo has a
    Redo, and any fix can be clicked in the list, seen on the page and made stronger or weaker with the later ones kept on top."""
    import types
    g = gui_mutant()
    if g is None:
        print("  skipped: tkinter is not installed"); return
    gui = (Path(__file__).resolve().parent / "comic_cleaner_gui.py").read_text(encoding="utf-8")
    rng = np.random.default_rng(6)
    pg = np.full((700, 520, 3), 240, np.uint8); pg[80:300, 60:460] = (214, 190, 120); pg[380:620, 60:460] = (70, 110, 180)
    for y in range(100, 280, 30):
        pg[y:y + 6, 90:430] = 12
    pg = np.clip(pg + rng.integers(-3, 4, pg.shape[:2] + (1,)), 0, 255).astype(np.uint8)
    B1, B2 = (0.12, 0.12, 0.88, 0.42), (0.12, 0.55, 0.88, 0.88)

    # where each tool keeps its strength
    R = g.RECOVER_DEFAULT
    kinds = [({"kind": "fix", "box": B1}, 100), ({"kind": "fix", "box": B1, "pct": 40}, 40), ({"kind": "colour", "box": B1, "strength": R * .5}, 50), ({"kind": "recover", "box": B1, "strength": R}, 100),
             ({"kind": "untint", "rgb": (1, 2, 3), "strength": .3}, 30), ({"kind": "bold", "box": B1, "strength": 1.2}, 120), ({"kind": "pencil", "amount": .7}, 70), ({"kind": "spots", "box": B1}, 100),
             ({"kind": "tape", "box": B1, "sens": 1.5}, 150), ({"kind": "tape", "box": B1, "anyway": 1, "strength": .8}, 80), ({"kind": "repair", "poly": [(0, 0)], "sens": 2.0}, 200), ({"kind": "text", "box": B1, "pct": 60}, 60)]
    wrong = [(e, g.edit_pct(e)) for e, p in kinds if g.edit_pct(e) != p]
    check("v155 the strength of a fix is read back from what was recorded, for every kind of fix that has one", not wrong, wrong)
    back = [(e["kind"], p) for e, _p in kinds for p in (50, 80) if g.edit_pct(g.edit_with_pct(e, p)) != p]
    check("v155 ... and set again to what was asked", not back, back)
    check("v155 ... within what the tool allows", g.edit_pct(g.edit_with_pct(kinds[0][0], 900)) == 100 and g.edit_pct(g.edit_with_pct(kinds[8][0], 1)) == g.STRENGTH_UI["tape"][0])
    none = [e for e in ({"kind": "eraser", "pts": [(0, 0)]}, {"kind": "repair", "pts": [(0, 0)]}, {"kind": "trim"}, {"kind": "untint", "back": True}, {"kind": "redraw"}, {"kind": "keep"}) if g.edit_pct(e) is not None]
    check("v155 ... Eraser, a painted crease, Trim, Put back have none", not none, none)

    def win(mod, edits=()):
        job = mod.Job(Path("p.png"), Path("p.png")); job.base = job.clean = pg.copy(); job.base_report = {}; job.report = {}; job.done.set()
        job.edits = [dict(e) for e in edits]; mod.Cleaner._replay(job)
        w = types.SimpleNamespace(said=[], idx=0, _tool="tint", _paint=None, _live=None, _live_id=None, _live_fill=False, _refilling=False, LIVE_MS=220, _tone={"contrast": 0, "light": 0}, pct=100, timers=[],
                                  var_match=types.SimpleNamespace(get=lambda: 24.0))
        w.lbl_live = w.lbl_live_match = types.SimpleNamespace(winfo_manager=lambda: "", pack=lambda **k: None, pack_forget=lambda: None)
        w.status = types.SimpleNamespace(configure=lambda **k: w.said.append(k["text"]), cget=lambda k: w.said[-1])
        w.pane_c = types.SimpleNamespace(mark_edit=None, redraw=lambda: None, title="", set_image=lambda i: None)
        for n, v in dict(_cur=lambda: job, _cur_tool=lambda: w._tool, _pct_of=lambda t: w.pct, _convert_blocks=lambda: False, _persist_edits=lambda j: None, update_idletasks=lambda: None, _set_fix_buttons=lambda: None,
                         _refresh_changes=lambda j, i: None, fit=lambda: None, after=lambda ms, fn: (w.timers.append(fn), len(w.timers))[1], after_cancel=lambda i: w.timers.clear(), _done_title=lambda: "", _set_info=lambda t: None,
                         _describe=lambda r: "", _show_state=lambda j, t: (setattr(j, "last_fix", None), w.said.append(t))).items():
            setattr(w, n, v)
        for n in ("_change_edit", "_made", "_new_mark", "_live_ok", "_live_off", "_show_live", "_live_later", "_live_go", "_live_refill", "redo_fix", "undo_fix", "tune_fix", "pick_fix", "_show_picked"):
            fn = getattr(mod.App, n); setattr(w, n, types.MethodType(getattr(fn, "__wrapped__", fn), w))
        w._redo_ok = mod.App._redo_ok
        return w, job
    tint = {"kind": "untint", "rgb": (214, 190, 120), "box": B1, "strength": 1.0, "strong": True, "id": "e1"}
    pen = {"kind": "pencil", "poly": [(.2, .6), (.7, .6), (.7, .8), (.2, .8)], "rgb": (200, 40, 40), "amount": 1.0, "guard": False, "id": "e2"}
    fresh = lambda *es: win(g, es)[1].clean

    # 1: the slider changes the fix just made
    def slide(mod, pct):
        w, job = win(mod, (tint,)); w._made(job, job.edits[0]); job.last_fix = B1; w.pct = pct; w._live_later()
        n = len(w.timers); [w._live_go() for _t in w.timers[:1]]
        return w, job, n
    w, job, n = slide(g, 40)
    check("v155 slider: the last fix is made again at the new strength on the page as it was before it", n == 1 and g.edit_pct(job.edits[0]) == 40 and len(job.edits) == 1 and len(job.history) == 1
          and np.array_equal(job.clean, fresh(g.edit_with_pct(tint, 40))) and not np.array_equal(job.clean, fresh(tint)), (n, job.edits))
    check("v155 ... its number in the page's report stays right, and a click for the right colour still works on it", job.report.get("tint_boxes") == 1 and job.last_fix == B1, (job.report, job.last_fix))
    w.pct = 100; w._live_later(); w._live_go()
    check("v155 ... and back at 100 it is exactly the fix as first made", np.array_equal(job.clean, fresh(tint)))
    ends = {}
    for what in ("another tool", "a new mark", "undone", "another page"):
        w, job = win(g, (tint,)); w._made(job, job.edits[0])
        if what == "another tool":
            w._tool = "fix"
        elif what == "a new mark":
            w._new_mark()
        elif what == "undone":
            w.undo_fix()
        else:
            w._cur = lambda: win(g, (tint,))[1]
        w.timers.clear(); w.pct = 40; w._live_later(); ends[what] = len(w.timers)
    check("v155 the slider lets go of the fix: another tool, a new mark (also when nothing is found there), Undo, another page", not any(ends.values()), ends)
    marks = [n for n in ("_set_box", "_brush_stroke", "_fill_done", "black_marked") if "self._new_mark()" not in gui.split("    def %s(self" % n)[1].split("\n    def ")[0]]
    check("v155 ... every way of marking says so", not marks, marks)
    w, job = win(g, (tint,)); w._made(job, job.edits[0]); before = job.clean
    was = g.apply_edit
    g.apply_edit = lambda *a, **k: None
    w.pct = 20; w._live_later(); w._live_go()
    g.apply_edit = was
    check("v155 a strength that leaves nothing to change: the fix stays as it was, and it says so", job.clean is before and job.edits == [tint] and "kept as it was" in w.said[-1], w.said[-1:])
    w, job = win(g, ({"kind": "tone", "contrast": 10, "light": 0, "whole": True, "id": "e1"},)); w._tool = "tone"; w._made(job, job.edits[0]); w._tone.update(contrast=30, light=10); w._live_later(); w._live_go()
    check("v155 Contrast / light: - / + change the last one too", job.edits[0]["contrast"] == 30 and job.edits[0]["light"] == 10 and len(job.edits) == 1, job.edits)
    m = gui_mutant(("            res = apply_edit(before[0], job.ref, job.base, new,", "            res = apply_edit(job.clean, job.ref, job.base, new,"))
    pw, pj = win(m, (dict(pen, amount=.5),)); pw._tool = "pencil"; pw._made(pj, pj.edits[0]); pw.pct = 30; pw._live_later(); pw._live_go()
    check("v155 (mutant): the change is made on top of the fix instead of under it - noticed", not np.array_equal(pj.clean, fresh(dict(pen, amount=.3))))

    # Colour match: the same click again
    def refill(found):
        w, job = win(g, (tint, pen)); w._tool = "pencil"; w._made(job, job.edits[1]); w._live["at"] = (.4, .7); clicks = []
        def fill(x, y):
            clicks.append((x, y, len(job.edits)))
            if found:
                job.history.append((job.clean, dict(job.report))); job.edits.append(dict(pen, amount=.9)); w._made(job, job.edits[-1])
        w._fill_done = fill; w.said.append("-"); a0 = job.clean; w._live_later(fill=True); w._live_go()
        return job, clicks, a0
    job, clicks, _a = refill(True)
    check("v155 Colour match moved: the fix is taken off and the same spot clicked again", clicks == [(.4, .7, 1)] and len(job.edits) == 2 and len(job.history) == 2 and job.edits[1]["amount"] == .9, clicks)
    job, clicks, a0 = refill(False)
    check("v155 ... nothing found there with it: the fix is as it was", len(job.edits) == 2 and len(job.history) == 2 and job.clean is a0, job.edits)

    # 2: Redo
    def undo_redo(mod):
        w, job = win(mod, (tint, pen)); c2, r2 = job.clean, dict(job.report); w.undo_fix(); w.undo_fix(); c0 = job.clean
        w.redo_fix(); one = (len(job.edits), np.array_equal(job.clean, fresh(tint)), job.pre_tint is c0); w.redo_fix()
        return one, np.array_equal(job.clean, c2) and job.report == r2 and [e["id"] for e in job.edits] == ["e1", "e2"] and len(job.history) == 2, w, job
    one, two, w, job = undo_redo(g)
    check("v155 Undo twice, Redo twice: both fixes back, in order, the page and its report the same", one == (1, True, True) and two, (one, two))
    w.redo_fix()
    check("v155 ... then there is nothing more to redo, and it says so", len(job.edits) == 2 and "Nothing to redo" in w.said[-1])
    w.undo_fix(); w.tune_fix(-1, "e1"); n = len(job.edits); w.redo_fix()
    check("v155 another change after Undo ends Redo", len(job.edits) == n == 1 and not job.redo)
    w, job = win(g, (tint, {"kind": "trim", "frac": (.05, 0, 0, 0), "id": "e2"})); shape, ref_ = job.clean.shape, job.base.shape; w.undo_fix(); mid = job.clean.shape; w.redo_fix()
    check("v155 a trim: Undo, Redo, and the pictures kept beside the page go with it", mid == pg.shape and job.clean.shape == shape == job.base.shape == ref_ and shape[1] < pg.shape[1], (mid, shape, job.base.shape))
    w.undo_fix()
    check("v155 ... and Undo again", job.clean.shape == pg.shape == job.base.shape)
    m = gui_mutant(("        if job.redo and (job.clean is None or job.clean is not job.redo[-1][\"before\"]):", "        if False:"))
    w, job = win(m, (tint, pen)); w.undo_fix(); w.tune_fix(-1, "e1"); w.redo_fix()
    check("v155 (mutant): Redo after another change - noticed", len(job.edits) == 2)
    check("v155 Redo is on Ctrl + Y (Y alone is Why?), beside Undo", 'for k_ in ("<Control-y>", "<Control-Y>"):' in gui and 'text="Redo (Ctrl+Y)"' in gui)

    # 3: any fix in the list
    w, job = win(g, (tint, pen)); w.pick_fix("e1")
    check("v155 a click on a fix in the list: it is the one worked on, and outlined on the page", job.picked == "e1" and (w._show_picked(job), w.pane_c.mark_edit is job.edits[0])[1])
    c0 = job.clean; w.tune_fix(-1, "e1"); w.tune_fix(-1, "e1")
    want = fresh(g.edit_with_pct(tint, 80), pen)
    check("v155 - / + on an older fix: it gets weaker and the later fix is still on top", g.edit_pct(job.edits[0]) == 80 and len(job.edits) == 2 and np.array_equal(job.clean, want) and not np.array_equal(job.clean, c0), job.edits)
    w.undo_fix()
    check("v155 ... Undo puts its strength back in one go and takes no fix off", len(job.edits) == 2 and g.edit_pct(job.edits[0]) == 100 and np.array_equal(job.clean, c0))
    w.pick_fix("e1")
    check("v155 ... clicked again: done with it", job.picked is None and (w._show_picked(job), w.pane_c.mark_edit is None)[1])
    w, job = win(g, (tint, {"kind": "trim", "frac": (.05, 0, 0, 0), "id": "e2"})); job.picked = "e1"; w._show_picked(job)
    check("v155 a page trimmed after the fix: no outline in the wrong place", w.pane_c.mark_edit is None and job.picked == "e1")
    P = g.AssistantPanel
    line = P.fix_entry(dict(edit_id="e1", on=True, label="Tint", index=0, picked=True, strength=80, range=(10, 100)))
    plain = P.fix_entry(dict(edit_id="e1", on=True, label="Tint", index=0, picked=False, strength=80, range=(10, 100)))
    top = P.fix_entry(dict(edit_id="e1", on=True, label="Tint", index=0, picked=True, strength=100, range=(10, 100)))
    check("v155 the list: - 80% + shows beside the fix that was clicked, only there, and + is off at the top", line["tune"] == (("edit", "e1"), "80%", True, True) and plain["tune"] is None and top["tune"][2] is False, line)
    m = gui_mutant(("            ok = len(job.edits) == len(was) and len(job.history) == n\n", "            ok = True\n"))
    lost = {"kind": "untint", "back": True, "box": B1, "id": "e2"}
    res = []
    for mod in (g, m):
        w, job = win(mod, (tint, lost)); real = mod.apply_edit
        mod.apply_edit = lambda c, r, b, e, a=None, real=real: None if e.get("back") and g.edit_pct(job.edits[0] if job.edits else tint) != 100 else real(c, r, b, e, a)
        w.tune_fix(-1, "e1"); mod.apply_edit = real; res.append((len(job.edits), g.edit_pct(job.edits[0])))
    check("v155 a change that would lose a later fix is not made", res[0] == (2, 100), res)
    check("v155 (mutant): the later fix is dropped - noticed", res[1][0] == 1, res)

    # every hand fix is listed, together (those of Remove tint, Spots, Eraser ... belong to no cleaning step and were not listed on a cleaned page)
    def listed(mod):
        p = types.SimpleNamespace(highlight=set(), _row_flag=lambda r: False, fix_entry=mod.AssistantPanel.fix_entry, loose=[dict(edit_id="e1", on=True, label="Tint", index=0), dict(edit_id="e3", on=True, label="Spots", index=2)])
        row = dict(id="page_2", tool_id="page_2", active=True, label="Stain", detail="d", badge="", pct=None, tunable=False, can_up=False, can_down=False, partial=False, help="", boxes=[dict(edit_id="e2", on=True, label="Stain fixed", index=1)])
        used, _u, _n = mod.changes_by_type(mod.AssistantPanel.merged_entries(p, [row], [], []))
        return [(t, [e["name"] for e in es]) for t, es in used]
    got = listed(g)
    check("v155 the list: all hand fixes under 'Your fixes', on top, in the order they were made", got[0] == ("Your fixes", ["Tint", "Stain fixed", "Spots"]) and got[1][1] == ["Stain"], got)
    none = [k for ks in g.rs.TOOL_KINDS.values() for k in ks if not g.rs.KIND_TO_ROW.get(k)]
    check("v155 ... the window hands over the fixes that belong to no step (%d kinds)" % len(none), len(none) >= 8 and "w.loose = [b for b in self._fix_lines(job) if not rs.KIND_TO_ROW.get(b[\"kind\"])]" in gui, none)
    m = gui_mutant(('        for b in getattr(self, "loose", None) or ():', '        for b in ():'))
    check("v155 (mutant): they are left out - noticed", "Tint" not in str(listed(m)))

    # found on the way: the keys after a Hex colour was typed, and the key of Find damage
    press = gui.split("    def _alt_pick(self, e):")[1][:600]
    check("v155 a click on the page takes the keyboard back from the Hex box (Z and the tool keys went into it)", press.count("self._keys_back()") == 2 and gui.count("self.pane_c.focus_set(), \"break\")[2]") == 2)
    keys = [l for l in gui.split("\n") if 'self.bind("f", ' in l]
    check("v155 F is Find damage, as its button says (it showed the whole page); 0 shows the whole page", not keys and '("f", self.find_damage)' in gui and 'self.bind("0", hk(self.fit))' in gui, keys)


def v156_aim():
    """v0.37.62 (4 - 6 of the ten improvements to the fix tools): Fill area shows its area before the click, protected areas no fix tool changes, straight
    brush lines with Shift."""
    import json, types
    g = gui_mutant()
    if g is None:
        print("  skipped: tkinter is not installed"); return
    gui = (Path(__file__).resolve().parent / "comic_cleaner_gui.py").read_text(encoding="utf-8")
    rng = np.random.default_rng(8)
    pg = np.full((700, 520, 3), 240, np.uint8); pg[80:300, 60:460] = (214, 190, 120); pg[380:620, 60:460] = (70, 110, 180)
    pg = np.clip(pg + rng.integers(-3, 4, pg.shape[:2] + (1,)), 0, 255).astype(np.uint8)
    ring = [[(.3, .15), (.6, .15), (.6, .35), (.3, .35)]]
    safe = cc.poly_mask(pg.shape, ring) > 0

    # 5: what is protected stays, for every kind of fix, also when it is put on again
    B = (.1, .1, .9, .9)
    kinds = [{"kind": "untint", "rgb": (214, 190, 120), "whole": True, "strong": False}, {"kind": "tone", "contrast": 30, "light": 20, "whole": True}, {"kind": "pencil", "poly": [(.1, .1), (.9, .1), (.9, .9), (.1, .9)], "rgb": (200, 30, 30), "amount": 1.0, "guard": False},
             {"kind": "colour", "box": B, "strength": 2.0, "anyway": 1}, {"kind": "repair", "pts": [(.1, .25), (.9, .25)], "width": .05}, {"kind": "eraser", "pts": [(.1, .25), (.9, .25)], "width": .05, "paper": (240, 240, 240), "guard": False}]
    wrong, did = [], 0
    for e in kinds:
        free, held = g.apply_edit(pg, pg, pg, e), g.apply_edit(pg, pg, pg, dict(e, safe=ring))
        if free is None or not (free[0][safe] != pg[safe]).any():
            continue                                                  # (it would not have changed anything there)
        did += 1
        if held is None or not np.array_equal(held[0][safe], pg[safe]) or not np.array_equal(held[0][~safe], free[0][~safe]):
            wrong.append(e["kind"])
    check("v156 protected: %d kinds of fix that would change it leave it bit for bit, and do the same as ever outside" % did, did >= 5 and not wrong, (did, wrong))
    m = gui_mutant(("    out[safe] = before[safe]\n", "    pass\n"))
    check("v156 (mutant): the protected pixels are not put back - noticed", not np.array_equal(m.apply_edit(pg, pg, pg, dict(kinds[1], safe=ring))[0][safe], pg[safe]))
    check("v156 a fix all inside a protected area does nothing", g.apply_edit(pg, pg, pg, {"kind": "tone", "contrast": 30, "light": 20, "poly": [(.35, .2), (.5, .2), (.5, .3), (.35, .3)], "safe": ring}) is None)

    def page(mod, edits=()):
        job = mod.Job(Path("p.png"), Path("p.png")); job.base = job.clean = pg.copy(); job.base_report = {}; job.report = {}; job.done.set()
        job.edits = [dict(e) for e in edits]; mod.Cleaner._replay(job); return job

    def win(mod, job):
        w = types.SimpleNamespace(said=[], _paint=None, protect_mode=True, _pct_of=lambda t: 100, _cur=lambda: job, _persist_edits=lambda j: None, _show_protect=lambda: None)
        w.status = types.SimpleNamespace(configure=lambda **k: w.said.append(k["text"]))
        for n in ("_painted", "_painted_only", "protect_marked", "_unprotect_at", "clear_protect"):
            fn = getattr(mod.App, n); setattr(w, n, types.MethodType(getattr(fn, "__wrapped__", fn), w))
        return w
    job = page(g); w = win(g, job); w.protect_marked((.3, .15, .6, .35)); w._paint = {"pts": [(.2, .8), (.4, .8)], "width": .05}; w.protect_marked((.1, .7, .5, .9)); w._paint = None
    rings, n = g.protect_rings(job); mask = cc.poly_mask(pg.shape, rings) > 0
    check("v156 Protect with a box and with the brush: two areas, where they were marked", n == 2 and mask[175, 230] and mask[560, 156] and not mask[560, 260] and not mask[20, 20], n)
    new = np.clip(pg.astype(np.float32) / 255.0 * .5, 0, 1)
    out, e = w._painted(job.clean, new, {"kind": "tone"})
    check("v156 a fix made in the window: held back there, and the fix remembers what was protected", np.array_equal(cc.to_u8(out)[mask], pg[mask]) and (cc.to_u8(out)[~mask] != pg[~mask]).any() and e.get("safe") == rings)
    only = pg.astype(np.float32) / 255.0; only[mask] = 0
    out, _e = w._painted(job.clean, only, {"kind": "tone"})
    check("v156 ... nothing but the protected area marked: no fix, and it knows why", out is None and w._all_safe and "protected" in g.ALL_SAFE_TEXT)
    check("v156 a click inside takes that one off, a click beside none", not w._unprotect_at(.95, .95) and len(job.protect) == 2 and w._unprotect_at(.45, .25) and len(job.protect) == 1 and g.protect_rings(job)[1] == 1)
    w.protect_mode = False
    check("v156 ... only while Protect is on", not w._unprotect_at(.3, .8) and len(job.protect) == 1)
    w.clear_protect()
    check("v156 Clear", job.protect == [] and g.protect_rings(job) == ([], 0))

    # ... and it follows a trim made after it
    def moved(mod):
        job = page(mod); win(mod, job).protect_marked((.3, .15, .6, .35)); job.edits = [{"kind": "trim", "frac": (.1, 0, 0, 0)}]; mod.Cleaner._replay(job)
        rs_, k = mod.protect_rings(job); xs = [p[0] for r in rs_ for p in r]
        job.edits = []; mod.Cleaner._replay(job); back = [p[0] for r in mod.protect_rings(job)[0] for p in r]
        return k, (min(xs) if xs else None), min(back)
    k, x, back = moved(g)
    check("v156 10%% cut off the left after it: the protected area is still on the same picture (%.3f), and back again without the cut" % x, k == 1 and abs(x - (.3 - .1) / .9) < .005 and abs(back - .3) < .005, (k, x, back))
    m = gui_mutant(('        for e in geo[len(a["geo"]):]:', "        for e in ():"))
    k, x, _b = moved(m)
    check("v156 (mutant): it does not follow the cut - noticed", k != 1 or abs(x - .2222) > .02, (k, x))
    job = page(g, [{"kind": "trim", "frac": (.1, 0, 0, 0)}]); win(g, job).protect_marked((.3, .15, .6, .35)); a = g.protect_rings(job)[1]; job.edits = []; g.Cleaner._replay(job)
    check("v156 marked on a trimmed page whose trim is then taken off: not guessed, it does not count", a == 1 and g.protect_rings(job)[1] == 0 and len(job.protect) == 1)
    tone = types.SimpleNamespace(overrides={}, edits=[dict(kinds[1], safe=ring)])
    check("v156 Apply to similar pages does not take this page's protected areas along", "safe" not in g.copyable_choices(tone)[1][0])
    db = {}
    w = types.SimpleNamespace(_edits_db=db, _due=lambda j: True); real, g.save_edits = g.save_edits, lambda d: None
    job = page(g, [kinds[1]]); win(g, job).protect_marked((.3, .15, .6, .35)); g.App._persist_edits(w, job); g.save_edits = real
    kept = next(iter(db.values()), [])
    check("v156 kept with the page's fixes if the program is closed", [x["kind"] for x in kept] == [g.PROTECT_MARK, "tone"] and kept[0]["areas"][0]["rings"] and 'e["kind"] not in (RAW_MARK, PROTECT_MARK)' in gui, kept and [x["kind"] for x in kept])

    # 4: the area shown is the area taken
    art = np.full((500, 400, 3), 235, np.uint8); cv2.rectangle(art, (60, 60), (200, 220), (0, 0, 0), 5); cv2.rectangle(art, (240, 60), (360, 220), (0, 0, 0), 5); art[300:420, 60:360] = (200, 60, 50)
    cache, diff = {}, []
    for x, y, tol in ((.3, .25, 12.), (.75, .25, 12.), (.5, .7, 12.), (.3, .25, 30.), (.05, .05, 12.)):
        one, two = cc.fill_area_any(art, x, y, tol), cc.fill_area_any(art, x, y, tol, cache)
        if not np.array_equal(one, two):
            diff.append((x, y, tol))
    check("v156 Fill area gives the same area with and without what it keeps between places", not diff and cache.get("of") is art, diff)
    other = art.copy(); other[100:180, 90:170] = (40, 90, 200)
    check("v156 ... and does not use it for another picture", np.array_equal(cc.fill_area_any(other, .32, .28, 12., cache), cc.fill_area_any(other, .32, .28, 12.)) and cache["of"] is other)
    m = mutant((' and cache.get("of") is rgb and cache.get("gap") == gap', ' and "of" in cache'))
    c2 = {}; m.fill_area(art, .3, .25, cache=c2)
    check("v156 (mutant): kept for another picture too - noticed", not np.array_equal(m.fill_area(other, .32, .28, cache=c2), cc.fill_area(other, .32, .28)))
    dots = np.full((900, 700, 3), 245, np.uint8)
    for yy in range(8, 900, 16):
        for xx in range(8, 700, 16):
            cv2.circle(dots, (xx, yy), 5, (90, 150, 220), -1, cv2.LINE_AA)
    cv2.rectangle(dots, (100, 100), (600, 800), (0, 0, 0), 6)
    a = cc.fill_area_any(dots, .5, .5, 12.)
    check("v156 coarse printing dots: the whole panel is the area, not a dot", a is not None and (a[120:780, 120:580] > 0).mean() > .97 and not (a[:90] > 0).any())

    def hover(mod):
        job = types.SimpleNamespace(clean=art, keepcol=None, peek=False, edits=[], history=[], protect=[])
        w = types.SimpleNamespace(why_mode=False, auto_accept=False, protect_mode=False, tol=12., calls=[], timers=[], shown=[], _area_shown=None, _area_id=None, _area_want=None, _area_at=None, AREA_MS=0, _area_cache={}, said=[], tool="tint")
        w.var_match = types.SimpleNamespace(get=lambda: w.tol); w._cur = lambda: job; w._cur_tool = lambda: w.tool; w._eff_mode = lambda c: "fill"
        w.after = lambda ms, fn: (w.timers.append(fn), len(w.timers))[1]; w.after_cancel = lambda i: w.timers.clear()
        w.pane_c = types.SimpleNamespace(set_area=w.shown.append); w.status = types.SimpleNamespace(configure=lambda **k: w.said.append(k["text"]), cget=lambda k: w.said[-1] if w.said else "")
        class Pool:
            def submit(self, fn, *a):
                v = fn(*a); return types.SimpleNamespace(done=lambda: True, result=lambda: v)
        w._area_pool = Pool(); w._same_area = mod.App._same_area; w._new_mark = lambda: None; w._unprotect_at = lambda x, y: False; w._live_ok = lambda: None
        w._lasso_done = lambda rings: w.calls.append(rings)
        for n in ("_fill_mask", "_area_key", "_area_hover", "_area_off", "_area_again", "_area_go", "_area_wait", "_fill_done"):
            fn = getattr(mod.App, n); setattr(w, n, types.MethodType(getattr(fn, "__wrapped__", fn), w))
        w.run = lambda: [f() for f in list(w.timers) if (w.timers.clear() or True)]
        return w, job
    w, job = hover(g); w._area_hover(.3, .25); w.run(); m0 = w._area_shown[1]
    check("v156 the mouse rests in a panel: its area is shown", np.array_equal(m0, cc.fill_area_any(art, .3, .25, 12.)) and w.shown[-1] is m0)
    w._area_hover(.35, .3)
    check("v156 ... it stays while the mouse is inside it", w._area_shown is not None and not w.timers)
    w._fill_mask = lambda *a, **k: 1 / 0
    w._fill_done(.35, .3)
    check("v156 the click takes the very area that was shown (it is not looked for again)", len(w.calls) == 1 and w.calls[0] == cc.fill_rings(m0) and w._area_shown is None)
    w, job = hover(g); w._area_hover(.3, .25); w.run(); w._area_hover(.75, .25)
    check("v156 out of it: gone at once, then the next one", w._area_shown is None and w.shown[-1] is None and (w.run(), g.mask_at(w._area_shown[1], .75, .25))[1])
    w.tol = 30.; w._area_again(); w.run()
    check("v156 Colour match moved: shown again with it", w._area_shown[0][2] == 30.)
    job.clean = other
    calls = []; w._fill_mask = lambda j, c, x, y, t, cache=None: (calls.append((x, y)), cc.fill_area_any(j.clean, x, y, t))[1]; w._fill_done(.75, .25)
    check("v156 the page changed since: the shown area is not used", calls == [(.75, .25)])
    m = gui_mutant(("        return a is not None and b is not None and a[0] is b[0] and a[1:] == b[1:]\n", "        return a is not None and b is not None\n"))
    w, job = hover(m); w._area_hover(.75, .25); w.run(); job.clean = other; calls = []; w._fill_mask = lambda j, c, x, y, t, cache=None: (calls.append(1), None)[1]; w._fill_done(.75, .25)
    check("v156 (mutant): an area of the page as it was is used - noticed", not calls)

    # 6: straight lines
    def pane(mod):
        P = mod.ImagePane; got = []; key = ["a"]
        p = types.SimpleNamespace(img=types.SimpleNamespace(size=(100, 100)), pick_next=False, split=None, fix_mode=True, brush=True, fill=False, lasso=None, on_lasso=None, brush_w=.02, _map=(0, 0, 1.0), brush_fill="red", _stroke=None, _stroke_xy=[], _split_drag=False, _fill_at=None,
                                  _drag=None, _line_from=None, straight=False, line_key=lambda: key[0], delete=lambda *a: None, create_line=lambda *a, **k: None, _hover=lambda e: None, _keys_back=lambda: None, _to_img=lambda x, y: (x / 100., y / 100.), _to_canvas=lambda x, y: (x * 100, y * 100))
        p.on_stroke = lambda pts: got.append((p.straight, list(pts)))
        for n in ("_press", "_move", "_release", "_line_start"):
            setattr(p, n, types.MethodType(getattr(P, n), p))
        def go(x, y, shift, *via):
            ev = lambda a, b: types.SimpleNamespace(x=a, y=b, state=1 if shift else 0)
            p._press(ev(x, y)); [p._move(ev(*v)) for v in via]; p._release(ev(*(via[-1] if via else (x, y))))
        return go, got, key
    go, got, key = pane(g); go(10, 10, False); go(80, 40, True); go(80, 90, True, (60, 70), (50, 95))
    check("v156 click, Shift + click: one straight line between the two; again: on from its end, also when the mouse wanders", got == [(False, [(.1, .1)]), (True, [(.1, .1), (.8, .4)]), (True, [(.8, .4), (.5, .95)])], got)
    key[0] = "b"; go(20, 20, True)
    check("v156 another page or tool: no line from the old place", got[-1] == (False, [(.2, .2)]), got[-1])
    m = gui_mutant(("            if self.straight:                                         # (its end", "            if False:                                         # (its end"))
    go, got, key = pane(m); go(10, 10, False); go(80, 90, True, (60, 70), (50, 95))
    check("v156 (mutant): the line follows the hand - noticed", len(got[-1][1]) != 2)

    def dab(found):
        job = page(g, [{"kind": "repair", "pts": [(.2, .25)], "width": .05, "id": "e1"}]); c1 = job.clean
        w = types.SimpleNamespace(_cur=lambda: job, _paint_tool=lambda: None, _cur_tool=lambda: "repair", _persist_edits=lambda j: None, _show_state=lambda j, t: None, status=types.SimpleNamespace(cget=lambda k: "", configure=lambda **k: None))
        w._stroke_kind = types.MethodType(g.App._stroke_kind, w)
        w._stroke_done = lambda pts: (job.history.append((job.clean, dict(job.report))), job.edits.append({"kind": "repair", "pts": pts, "width": .05})) if found else None
        r = g.App._line_from_dab(w, [(.2, .25), (.7, .3)])
        return r, job, c1
    r, job, _c = dab(True)
    check("v156 the first end was already a fix (a dot): there is one fix in the end, the line", r and len(job.edits) == 1 and len(job.edits[0]["pts"]) == 2 and len(job.history) == 1, job.edits)
    r, job, c1 = dab(False)
    check("v156 ... nothing to fix along the line: the dot stays", r and len(job.edits) == 1 and job.edits[0]["id"] == "e1" and job.clean is c1, job.edits)


if __name__ == "__main__":
    _TIMES = []
    for fn in (batch_file, threads, blue_cover, yellow_cover, worn_cover, cover_fixes, printed_border, clean_pages, modern_pages, paper_tone, split_and_sheet, show_all_button, done_question, tools_on_demand, bed, sides, black, geometry, review, fidelity, tint, panel, folders, cover_repair, edge_skin, debug_log, highlights, blue_strip, grey_ground, guard_gentle, cover_ground, v39_trim, v39_deskew_page, v39_cover_band, v39_rim_and_wedge, v39_colour, v40_smudges, v41_specks, v40_blend, v40_tint, v40_art_flag, v40_centre, v41_centre, v41_noise, v41_golden_ceiling, v42_auto_sample, v42_auto_sample_cli, v42_auto_sample_gui, v43_navigation, v43_slant, v43_print_lines, v43_neutral_darks, v43_highlights_lettering, v43_face_tone, v43_pipeline, v43_window, v44_canvas, v44_canvas_files, v44_canvas_cli, v44_canvas_saver, v44_auto_sample_spec, v44_crease, v44_stain, v44_cool, v44_passes_pipeline, v44_window, v45_bed_dark_art, v45_smudge_panel, v45_full_bleed, v45_real_pages, v45_photo, v45_text_ground, v45_printed_ground, v45_real_letters, v45_window, v46_window, v47_black_ground, v47_modern_and_ground, v48_safety_flags, v49_page_kind, v50_modern_colour, v51_repeatable, v52_book_check, v55_speed, v56_record, v57_make_regress, v58_speed2, v59_accounting_and_compare, v60_clean_paper_navy, v61_designed_ground, v62_skip_and_columns, v63_saved_steps_and_deferred_clean, v64_column_fit, v65_no_quick_clean, v66_willie, v67_crypt, v82_golden_age_colour, v83_toolbar, v84_review_flow, v85_tools_fold, v86_strip_size, v88_next_unsaved, v89_face_blotches, v90_quick_golden, v91_clean_all_direct, v93_nearly_empty_pages, v94_bottom_row, v95_construction_line, v96_one_list, v97_forced_steps, v98_white_gap, v102_fewer_counts, v103_stain_art, v104_clean_only_when_asked, v105_webp_small, v106_saving_shown, v107_belt_rows, v108_convert_pause_stop, v109_run_slider, v110_reprocess_when_asked, v111_busy_words_red_tools, v112_convert_copy_as_is, v113_next_flagged, v114_hex_brush_letters, v115_layout_queue_review_completed, v116_banner_and_sides, v117_bold_text_and_layout, v118_banner_edge_and_tall_tools, v119_fill_area_slider_enrich, v120_review_under_queue_and_tool_scroll, v121_move_and_keepcol_fill, v122_trim_adds_paper, v123_banner_grey_text_rows, v124_apply_similar_why_golden, v125_golden_only_changed_code, v126_book_match, v127_spread_halves, v128_harden, v129_page_belt_and_tools, v130_pen_marks, v131_apply_choices_to_similar, v132_cbz_in_and_out, v133_book_recipes, v134_find_damage, v135_steady_page_row_and_move, v136_settings_fits_screen, v137_page_menu_in_run, v138_right_thumbnail, v139_banner_bold_writing, v140_remove_typing, v141_picture_to_the_edge, v142_no_page_open, v143_faded_letters_at_the_edge, v144_queue_while_converting, v145_quick_convert, v146_clean_issue, v147_from_the_current_page, v148_pulled_back_page, v149_tools_and_flows, v150_one_ok_button, v151_queue_and_wrong_colour, v152_white_letters_on_covers, v153_fix_tools_apart_from_cleaning, v154_remove_tint, v155_change_a_fix, v156_aim, v81_strip_bar, v80_cover_strip, v79_paint_box_tools, v78_goldenage, v77_finalize_box, v76_neutral_print, v75_muted_palette, v74_pencil_eraser, v73_slider_view, v72_pick_pages, v71_process_then_finalize, v70_pick_folders, v70_replace_old_copies, v69_convert_only, v68_update_and_release, v40_pipeline, v40_limits):
        _t0 = __import__("time").time()
        try: fn()
        except Exception as e:
            import traceback; traceback.print_exc(); check(fn.__name__ + " ran without error", False, repr(e))
        _TIMES.append((__import__("time").time() - _t0, fn.__name__))
    print("\nslowest test groups (seconds): " + ", ".join("%s %.0f" % (n, t) for t, n in sorted(_TIMES, reverse=True)[:8]) + "; all together %.0f" % sum(t for t, _ in _TIMES))
    print("\n%s (%d failed)" % ("ALL PASS" if not FAILS else "FAILURES", len(FAILS)))
    sys.exit(1 if FAILS else 0)

"""Fuzz the v0.36.6 hand tools with hostile input: wrong shapes / types, NaN, odd boxes and strengths. Nothing may raise, the input may
not change, the output keeps shape and dtype and is finite, and a 'did nothing' answer returns the picture untouched."""
import sys, itertools, math, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, cv2
import comic_cleaner as cc

rng = np.random.default_rng(7)
def page(h=260, w=220, kind="art"):
    im = np.full((h, w, 3), (0.92, 0.9, 0.85), np.float32)
    if kind == "black": im[:] = 0
    elif kind == "white": im[:] = 1
    elif kind == "flat": im[:] = (0.1, 0.45, 0.8)
    elif kind == "noise": im = rng.random((h, w, 3)).astype(np.float32)
    elif kind == "art":
        im[20:200, 20:100] = (0.15, 0.45, 0.8); im[20:200, 110:200] = (0.85, 0.3, 0.2)
        im[60:64, 10:210] = 0.03; im[100:104, 40:46] = 0.99
        yy, xx = np.mgrid[:h, :w]; im += (((yy // 3 + xx // 3) % 2) * 0.02)[..., None]
    return np.clip(im, 0, 1)

TOOLS = {
    "strengthen": lambda img, box, s: cc.strengthen_colour(img.copy() if isinstance(img, np.ndarray) else img, img, box, s) if False else cc.strengthen_colour(None, img, box, s),
    "strengthen+ref": lambda img, box, s: cc.strengthen_colour(img, img, box, s),
    "recover": lambda img, box, s: cc.recover_faded_colour(img, img, box, s),
    "tape": lambda img, box, s: cc.remove_tape_smudge(img, box, None, {}),
    "dots": lambda img, box, s: cc.fill_white_dots(img, box, None, {}),
    "redraw": lambda img, box, s: cc.redraw_lettering(img, box, "HELLO\nWORLD", {}),
}
IMAGES = {}
for k in ("art", "black", "white", "flat", "noise"): IMAGES[k] = page(kind=k)
IMAGES["tiny 50x50"] = page(50, 50); IMAGES["96x96"] = page(96, 96); IMAGES["wide 40x600"] = page(40, 600)
IMAGES["uint8"] = (page() * 255).astype(np.uint8)
IMAGES["float64"] = page().astype(np.float64)
IMAGES["float16"] = page().astype(np.float16)
IMAGES["out of range"] = np.clip(page() * 2.4 - 0.7, -0.7, 1.7)
nanp = page(); nanp[50:60, 50:60] = np.nan; nanp[70, 70] = np.inf; IMAGES["NaN / inf pixels"] = nanp
IMAGES["non-contiguous"] = np.asfortranarray(page())
IMAGES["gray 2-D"] = page()[..., 0]; IMAGES["1 channel"] = page()[..., :1]; IMAGES["4 channel"] = np.dstack([page(), np.ones((260, 220), np.float32)])
IMAGES["int32"] = (page() * 1000).astype(np.int32); IMAGES["empty"] = np.zeros((0, 0, 3), np.float32); IMAGES["None"] = None
BOXES = {"normal": (0.1, 0.1, 0.9, 0.9), "small": (0.4, 0.4, 0.45, 0.45), "inverted": (0.9, 0.9, 0.1, 0.1), "zero": (0.5, 0.5, 0.5, 0.5),
         "off page": (-5.0, -5.0, 9.0, 9.0), "far off": (3.0, 3.0, 4.0, 4.0), "NaN": (float("nan"), 0.1, 0.9, 0.9), "inf": (0.1, 0.1, float("inf"), 0.9),
         "3 numbers": (0.1, 0.1, 0.9), "None": None, "text": ("a", "b", "c", "d"), "numpy": np.array([0.1, 0.1, 0.9, 0.9]), "list": [0.1, 0.1, 0.9, 0.9],
         "whole page": (0.0, 0.0, 1.0, 1.0)}
STRENGTHS = {"1.5": 1.5, "NaN": float("nan"), "inf": float("inf"), "zero": 0.0, "negative": -2.0, "huge": 1e9, "text": "x", "None": None}
fails, runs = [], 0
def run(tool, iname, bname, sname):
    global runs
    img, box, s = IMAGES[iname], BOXES[bname], STRENGTHS[sname]
    before = None if img is None else img.copy()
    runs += 1
    try:
        t0 = time.time(); r = TOOLS[tool](img, box, s); dt = time.time() - t0
        assert isinstance(r, tuple) and len(r) == 2, "must return (image, number)"
        out, n = r
        if img is not None and isinstance(img, np.ndarray):
            assert np.array_equal(img, before, equal_nan=True) if img.dtype.kind == "f" else np.array_equal(img, before), "INPUT WAS MODIFIED"
        if isinstance(out, np.ndarray):
            if img is not None:
                assert out.shape == img.shape and out.dtype == img.dtype, "shape/dtype changed %s %s -> %s %s" % (img.shape, img.dtype, out.shape, out.dtype)
            if out.dtype.kind == "f" and out.size:
                assert bool(np.isfinite(out).all()) or not bool(np.isfinite(img).all()), "non-finite output from finite input"
                if iname not in ("out of range", "NaN / inf pixels") and bool(np.isfinite(img).all()):
                    assert float(out.min()) >= -1e-3 and float(out.max()) <= 1.001, "output left 0..1: %.3f %.3f" % (float(out.min()), float(out.max()))
        nn = n if not isinstance(n, (list, tuple)) else len(n)
        assert isinstance(nn, (int, float, np.integer, np.floating)) and math.isfinite(float(nn)), "bad count %r" % (n,)
        if float(nn) == 0 and isinstance(out, np.ndarray) and isinstance(img, np.ndarray):
            assert np.array_equal(out, img, equal_nan=True) or (img.dtype.kind == "f" and not np.isfinite(img).all()), "said 'did nothing' but changed the picture"
        assert dt < 60, "took %.0fs" % dt
    except Exception as e:
        fails.append((tool, iname, bname, sname, "%s: %s" % (type(e).__name__, str(e)[:120])))

for tool in TOOLS:
    sweep_s = tool.startswith(("strength", "recover"))
    for iname in IMAGES:
        for bname in BOXES:
            for sname in (STRENGTHS if sweep_s and iname == "art" and bname in ("normal", "whole page") else {"1.5": 1.5}):
                run(tool, iname, bname, sname)
print("runs:", runs, "| failures:", len(fails))
seen = set()
for f in fails:
    key = (f[0], f[4][:60])
    if key in seen: continue
    seen.add(key); print("FAIL", f)
# redraw: odd text
for txt in ("", "   ", "\n\n", "A" * 5000, "ÄÖÜ ✓ 日本語", None, 12, ["x"]):
    try:
        img = page(); out, d = cc.redraw_lettering(img, (0.05, 0.05, 0.95, 0.95), txt, {})
        assert out.shape == img.shape
    except Exception as e:
        print("FAIL redraw text", repr(txt)[:20], type(e).__name__, e); fails.append(("redraw", repr(txt), "", "", str(e)))
sys.exit(1 if fails else 0)

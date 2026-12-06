"""Checks for the v0.36.6 hand tools in comic_cleaner.py (no GUI needed):
tape smudge removal, fill white dots, Strengthen / Recover colour, Redraw lettering.
Run:  python tools_tests.py        (prints PASS/FAIL lines, exit code 0 when everything passes)"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, cv2
import comic_cleaner as cc

FAILS = []
def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (("  | " + str(detail)) if detail else ""))
    if not ok: FAILS.append(name)

def lab(a): return cv2.cvtColor(np.ascontiguousarray(a, np.float32), cv2.COLOR_RGB2LAB)
def chroma(a, m=None):
    l = lab(a); C = np.hypot(l[..., 1], l[..., 2]); return float(C[m].mean() if m is not None else C.mean())

# ---------------------------------------------------------------- white dots
def white_dots():
    rng = np.random.default_rng(5); H = W = 700
    img = np.full((H, W, 3), 248, np.uint8)
    img[60:640, 60:640] = (26, 115, 204); img[60:640, 330:640] = (217, 77, 64)
    dots = []
    for _ in range(40):
        x = int(rng.integers(80, 620)); y = int(rng.integers(80, 620)); r = int(rng.integers(1, 3))
        if 100 < x < 230 and 90 < y < 170 or 360 < x < 440 and 260 < y < 340 or 110 < x < 310 and 330 < y < 430 \
           or 350 < x < 530 and 470 < y < 540 or 440 < x < 610 and 240 < y < 340: continue
        cv2.circle(img, (x, y), r, (252, 252, 252), -1); dots.append((x, y))
    cv2.rectangle(img, (100, 100), (220, 160), (250, 250, 250), -1)          # caption box
    cv2.circle(img, (400, 300), 30, (252, 252, 252), -1)                      # highlight
    cv2.putText(img, "OOO", (120, 400), cv2.FONT_HERSHEY_SIMPLEX, 3.0, (5, 5, 5), 10)
    cv2.putText(img, "WHITE", (360, 520), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (252, 252, 252), 8)
    cv2.circle(img, (30, 350), 2, (252, 252, 252), -1)                        # dot in the margin
    for yy in range(250, 330, 4):
        for xx in range(450, 600, 4): img[yy:yy + 2, xx:xx + 2] = (252, 252, 252)   # halftone patch
    src = img.astype(np.float32) / 255; info = {}
    out, n = cc.fill_white_dots(src.copy(), None, None, info)
    left = [(x, y) for x, y in dots if out[y - 1:y + 2, x - 1:x + 2].min() > 0.95]
    check("white dots: planted dots filled", n >= len(dots) - 1 and len(left) <= 1, "filled %d of %d, left %d" % (n, len(dots), len(left)))
    for name, (ys, xs) in {"caption box": (slice(100, 160), slice(100, 220)), "highlight": (slice(270, 330), slice(370, 430)),
                           "letters": (slice(330, 420), slice(110, 300)), "white lettering": (slice(480, 530), slice(360, 520)),
                           "halftone patch": (slice(250, 330), slice(450, 600)), "margin dot": (slice(340, 360), slice(20, 40))}.items():
        ch = int((np.abs(out[ys, xs] - src[ys, xs]).max(-1) > 0.02).sum())
        check("white dots: %s untouched" % name, ch == 0, "%d px changed" % ch)
    o2, n2 = cc.fill_white_dots(src.copy(), (0.0, 0.0, 0.5, 0.5), None, {})
    check("white dots: box limits the fill", 0 < n2 < n and np.abs(o2[:, 400:] - src[:, 400:]).max() < 1e-6, "box filled %d" % n2)
    o3, n3 = cc.fill_white_dots(np.full((300, 300, 3), 0.97, np.float32), None, None, {})
    check("white dots: blank page left alone", n3 == 0)

# ------------------------------------------------------- strengthen / recover
def colour():
    rng = np.random.default_rng(3); H, W = 500, 700
    def rgb(L, a, b): return cv2.cvtColor(np.array([[[L, a, b]]], np.float32), cv2.COLOR_Lab2RGB)[0, 0]
    ref = np.tile(rgb(96, 0, 3), (H, W, 1)).astype(np.float32)
    ref[80:420, 60:300] = rgb(55, 42, 30); ref[80:420, 380:640] = rgb(60, 20, 40)
    ref += rng.normal(0, 0.003, ref.shape).astype(np.float32); ref = np.clip(ref, 0, 1)
    l = lab(ref); l[..., 1:3] *= 0.55; faded = np.clip(cv2.cvtColor(l, cv2.COLOR_LAB2RGB), 0, 1).astype(np.float32)
    box = (50 / W, 60 / H, 660 / W, 440 / H); m = np.zeros((H, W), bool); m[80:420, 60:300] = True; m[80:420, 380:640] = True
    c0, c1 = chroma(ref, m), chroma(faded, m)
    r, sh = cc.recover_faded_colour(ref, faded, box, 1.5)
    got = (chroma(r, m) - c1) / (c0 - c1)
    check("recover: clearly visible", got > 0.35, "recovered %.0f%% of the lost chroma (share %.2f)" % (100 * got, sh))
    check("recover: not past the original by much", chroma(r, m) < c0 * 1.25, "%.1f vs original %.1f" % (chroma(r, m), c0))
    clip = lambda a: ((a <= 0.004) | (a >= 0.994)).any(-1).mean()
    check("recover: no new clipping", clip(r) - clip(faded) < 0.005, "%.2f%%" % (100 * (clip(r) - clip(faded))))
    check("recover: outside the box unchanged", np.abs(r[:, :20] - faded[:, :20]).max() < 0.003)
    s, sh2 = cc.strengthen_colour(None, faded, box, 1.5)            # works with no original at all
    check("strengthen: works without an original, visible", chroma(s, m) > c1 * 1.25, "%.1f -> %.1f (share %.2f)" % (c1, chroma(s, m), sh2))
    s2, _ = cc.strengthen_colour(ref, faded, box, 2.5)
    check("strengthen: stronger slider -> stronger colour", chroma(s2, m) > chroma(s, m) - 0.5, "%.1f vs %.1f" % (chroma(s2, m), chroma(s, m)))
    pap = faded[5:40, 5:40]; check("strengthen: paper stays paper", np.abs(s[5:40, 5:40] - pap).max() < 0.01)
    t, sh3 = cc.strengthen_colour(None, np.full((300, 300, 3), 0.95, np.float32), (0, 0, 1, 1), 1.5)
    check("strengthen: blank area reports nothing to do", sh3 == 0.0)

# ---------------------------------------------------------------- tape smudge
def tape():
    rng = np.random.default_rng(9); H, W = 400, 500
    ref = np.zeros((H, W, 3), np.float32); ref[:] = (0.86, 0.62, 0.52)           # flesh tone
    yy, xx = np.mgrid[:H, :W]; ref += (((yy // 3 + xx // 3) % 2) * 0.03)[..., None]  # coarse halftone
    ref += rng.normal(0, 0.004, ref.shape).astype(np.float32); ref = np.clip(ref, 0, 1)
    cv2.line(ref, (0, 200), (W, 230), (0.05, 0.05, 0.05), 3)                      # an ink line crossing the smudge
    dirty = ref.copy(); sm = np.zeros((H, W), np.float32); cv2.ellipse(sm, (250, 210), (70, 35), 20, 0, 360, 1, -1)
    sm = cv2.GaussianBlur(sm, (0, 0), 6)[..., None]; dirty = dirty * (1 - 0.55 * sm) + np.array([0.52, 0.38, 0.22], np.float32) * 0.55 * sm
    box = (160 / W, 150 / H, 340 / W, 270 / H); info = {}
    out, share = cc.remove_tape_smudge(dirty.copy(), box, None, info)
    reg = (slice(170, 250), slice(200, 300)); inkrow = slice(212, 222)
    before = np.abs(dirty[reg] - ref[reg]).mean(); after = np.abs(out[reg] - ref[reg]).mean()
    check("tape: smudge removed", after < before * 0.4, "error %.3f -> %.3f (share %.2f)" % (before, after, share))
    check("tape: far from the box unchanged", np.abs(out[:, :100] - dirty[:, :100]).max() < 0.003 and np.abs(out[330:] - dirty[330:]).max() < 0.003)
    check("tape: texture kept (not smoothed flat)", out[reg].std() > 0.6 * ref[reg].std(), "%.4f vs %.4f" % (out[reg].std(), ref[reg].std()))
    ink = (dirty.sum(-1) < 0.5); check("tape: ink line kept dark", (out.sum(-1)[ink] < 0.7).mean() > 0.9)
    check("tape: no NaN", not np.isnan(out).any())
    o2, s2 = cc.remove_tape_smudge(ref.copy(), box, None, {})
    check("tape: clean area left alone", np.abs(o2 - ref).max() < 0.02 and s2 < 0.05, "max change %.3f share %.2f" % (np.abs(o2 - ref).max(), s2))
    i3 = {}; o3, s3 = cc.remove_tape_smudge(dirty.copy(), (0, 0, 1, 1), None, i3)
    check("tape: whole-page box refused with a message", s3 == 0.0 and np.array_equal(o3, dirty) and i3.get("message"), i3.get("message"))
    check("tape: parameters exposed", all(k in cc.TAPE_PARAMS for k in ("soft", "dark_L", "grow", "feather", "tile", "far", "max_page")))

# ----------------------------------------------------------------- redraw
def redraw():
    img = np.full((260, 640, 3), 250, np.uint8)
    lines = ["JUMPS OVER THE LAZY DOG"] * 3
    for i, t in enumerate(lines): cv2.putText(img, t, (20, 60 + i * 70), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (10, 10, 10), 3, cv2.LINE_AA)
    good = img.copy(); img[75:140, 200:330] = 250
    f = img.astype(np.float32) / 255; info = {}
    out, done = cc.redraw_lettering(f.copy(), (0.02, 0.05, 0.98, 0.95), "\n".join(lines), info)
    check("redraw: no NaN / black block", not np.isnan(out).any() and out[75:140, 200:330].mean() > 0.4, "mean %.2f" % out[75:140, 200:330].mean())
    gap = out[75:140, 200:330]; g0 = good[75:140, 200:330].astype(np.float32) / 255
    check("redraw: damaged line rebuilt", (gap < 0.5).sum() > 0.5 * (g0 < 0.5).sum(), "dark px %d of %d" % ((gap < 0.5).sum(), (g0 < 0.5).sum()))
    d = np.abs(out - f).max(-1)
    check("redraw: other lines untouched", int((d[30:75] > 0.02).sum()) == 0 and int((d[170:215] > 0.02).sum()) == 0)
    o2, n2 = cc.redraw_lettering((good.astype(np.float32) / 255), (0.02, 0.05, 0.98, 0.95), "\n".join(lines), {})
    check("redraw: undamaged page unchanged", int((np.abs(o2 - good / 255.0).max(-1) > 0.02).sum()) == 0)

# ----------------------------------------------------------- safe file writes
def files():
    import json, tempfile
    d = Path(tempfile.mkdtemp()); f = d / "sub" / "x.json"
    cc.write_json_atomic(f, {"a": np.float32(1.5), "b": np.array([1, 2]), "c": (1, 2)}, indent=2)
    check("files: numpy values are written", json.loads(f.read_text()) == {"a": 1.5, "b": [1, 2], "c": [1, 2]})
    class Bad:
        def __str__(self): raise RuntimeError("x")
        __repr__ = __str__
    try: cc.write_json_atomic(f, {"a": Bad()})
    except Exception: pass
    check("files: a failed write keeps the old file and leaves no temp file", json.loads(f.read_text())["a"] == 1.5 and [x.name for x in f.parent.iterdir()] == ["x.json"])

# ---------------------------------------------------------- hostile input
def hostile():
    img = np.full((200, 200, 3), 0.8, np.float32); img[30:150, 30:150] = (0.1, 0.4, 0.8)
    boxes = [None, (float("nan"), 0, 1, 1), (0, 0, float("inf"), 1), (0.1, 0.1, 0.9), ("a", "b", "c", "d"), (0.9, 0.9, 0.1, 0.1), (5, 5, 9, 9)]
    calls = [lambda b: cc.strengthen_colour(None, img, b, 1.5), lambda b: cc.recover_faded_colour(img, img, b, 1.5),
             lambda b: cc.remove_tape_smudge(img, b), lambda b: cc.fill_white_dots(img, b), lambda b: cc.redraw_lettering(img, b, "A\nB", {})]
    ok = True
    for fn in calls:
        for b in boxes:
            try:
                out, n = fn(b); ok &= bool(np.array_equal(out, img))
            except Exception as e:
                ok = False; print("   raised", type(e).__name__, e)
    check("hostile: bad boxes do nothing and never raise", ok)
    bad = [float("nan"), float("inf"), 0.0, -1.0, "x", None]
    ok = True
    for sv in bad:
        for fn in (lambda: cc.strengthen_colour(None, img, (0, 0, 1, 1), sv), lambda: cc.recover_faded_colour(img, img, (0, 0, 1, 1), sv)):
            try: out, n = fn(); ok &= bool(np.array_equal(out, img)) and n == 0.0
            except Exception: ok = False
    check("hostile: bad strengths do nothing", ok)
    u8 = (img * 255).astype(np.uint8)
    o, n = cc.strengthen_colour(None, u8, (0, 0, 1, 1), 1.5)
    check("hostile: 8-bit and 64-bit pictures work and keep their type", o.dtype == np.uint8 and cc.strengthen_colour(None, img.astype(np.float64), (0, 0, 1, 1), 1.5)[0].dtype == np.float64)
    nanimg = img.copy(); nanimg[5, 5] = np.nan
    o, n = cc.fill_white_dots(nanimg, None); check("hostile: NaN pixels do not spread", int(np.isnan(o).sum()) <= 3)

# ------------------------------------------------------------- speed
def speed():
    import time
    rng = np.random.default_rng(1); H, W = 2048, 1346
    im = np.zeros((H, W, 3), np.float32); im[:] = (0.86, 0.62, 0.52)
    yy, xx = np.mgrid[:H, :W]; im += ((((yy // 5 + xx // 5) % 2) * 0.04))[..., None]; im += rng.normal(0, 0.006, im.shape).astype(np.float32); im = np.clip(im, 0, 1)
    sm = np.zeros((H, W), np.float32); cv2.ellipse(sm, (400, 1300), (140, 100), 20, 0, 360, 1, -1); sm = cv2.GaussianBlur(sm, (0, 0), 8)[..., None]
    im = im * (1 - .55 * sm) + np.array([.52, .38, .22], np.float32) * .55 * sm
    t = time.time(); out, share = cc.remove_tape_smudge(im, (240 / W, 1180 / H, 560 / W, 1420 / H))
    dt = time.time() - t
    check("speed: tape smudge on a 2048x1346 page", share > 0.3 and dt < 8, "%.1fs" % dt)
    ht = np.full((H, W, 3), (0.2, 0.5, 0.8), np.float32); ht[(yy % 6 < 2) & (xx % 6 < 2)] = 0.99
    t = time.time(); o, n = cc.fill_white_dots(ht, None); dt = time.time() - t
    check("speed: white dots on a whole halftone page (nothing filled, quickly)", n == 0 and dt < 5, "%.1fs" % dt)

if __name__ == "__main__":
    for fn in (white_dots, colour, tape, redraw, files, hostile, speed):
        try: fn()
        except Exception as e:
            import traceback; traceback.print_exc(); check(fn.__name__ + " ran without error", False, repr(e))
    print("\n%s (%d failed)" % ("ALL PASS" if not FAILS else "FAILURES", len(FAILS)))
    sys.exit(1 if FAILS else 0)

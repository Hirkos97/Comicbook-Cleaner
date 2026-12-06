"""Cover edge trimming (0.36.5): per-edge decisions, guardrail names, no invented margin, CLI treats page 1 as the cover."""
import sys, csv, glob, tempfile, shutil, numpy as np, cv2
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import comic_cleaner as cc

def art(w=700, h=1000, seed=3):
    rng = np.random.default_rng(seed); a = np.zeros((h, w, 3), np.float32)
    a[:] = (0.95, 0.80, 0.15)                                            # yellow print to the edge
    a[40:300, 30:w - 30] = (0.1, 0.5, 0.35)                              # green masthead block, letters' tips near the top
    for x in range(40, w - 40, 60): a[28:60, x:x + 25] = (0.1, 0.5, 0.35)
    a[h // 2:h // 2 + 220, 80:400] = (0.8, 0.2, 0.2)
    a[h - 60:, :] = (0.12, 0.10, 0.10)                                   # dark printed art running to the bottom edge
    return np.clip(a + rng.normal(0, 0.005, a.shape).astype(np.float32), 0, 1)

PAPER = np.array([0.95, 0.94, 0.92], np.float32)
def page(A, m, line=None):
    l, t, r, b = m; H, W = A.shape[0] + t + b, A.shape[1] + l + r
    img = np.ones((H, W, 3), np.float32) * PAPER; img[t:t + A.shape[0], l:l + A.shape[1]] = A
    for side, th, at, v in (line or []):
        sl = {"right": (slice(None), slice(W - at - th, W - at)), "left": (slice(None), slice(at, at + th)),
              "top": (slice(at, at + th), slice(None)), "bottom": (slice(H - at - th, H - at), slice(None))}[side]
        img[sl] = v
    return img

A = art(); ok = 0
def check(name, cond, extra=""):
    global ok
    assert cond, "FAIL " + name + " " + str(extra)
    ok += 1; print("ok  ", name)

# 1. pale margins, every side the same rules
cuts, info = cc.trim_cover_edges(page(A, (30, 30, 30, 0)))
check("pale margin: left/top/right cut to 2 px short of the art", cuts[:3] == (28, 28, 28), cuts)
# 2. thin lines at / near the page edge are margin, on any side
img = page(A, (30, 30, 30, 0), line=[("right", 3, 0, 0.35), ("left", 2, 5, 0.45), ("top", 1, 5, 0.5)])
cuts, info = cc.trim_cover_edges(img)
check("outer lines (edge, 5 px in, thin grey) trimmed with the strip", cuts[:3] == (28, 28, 28) and "outer line" in info["right"]["parts"], (cuts, info))
# 2b. a thin line well inside the paper strip (12 px in) may be a printed keyline: trim to it, name the guardrail
cuts, info = cc.trim_cover_edges(page(A, (30, 30, 30, 0), line=[("left", 2, 12, 0.45)]))
check("thin line deep in the margin stops the cut (border/contrast guardrail)", cuts[0] == 10 and info["left"]["held"] == cc.HOLD_BORDER, info["left"])
# 3. a crisp line hugging the art is a printed border: kept, named
cuts, info = cc.trim_cover_edges(page(A, (3, 3, 3, 0), line=[("right", 2, 0, 0.2)]))
check("border hugging the art is kept (border/contrast guardrail)", cuts[2] == 0 and info["right"]["held"] == cc.HOLD_BORDER, info)
# 4. strip wider than the per-side cap: cut to the cap, named
lim = int(0.08 * min(A.shape[0], A.shape[1] + 260))
cuts, info = cc.trim_cover_edges(page(A, (200, 30, 30, 0), line=[("left", 2, 0, 0.45)]))
check("wide strip with an edge line to go by stops at the cap (max trim cap)", 0 < cuts[0] <= lim and info["left"]["held"] == cc.HOLD_CAP, (cuts, info))   # (0.36.39: see below for the same strip with no line)
cuts, info = cc.trim_cover_edges(page(A, (200, 30, 30, 0)))
check("wide pale strip with no line or demarcation inside the cap is left alone (no demarcation guardrail, 0.36.39: pale sky is not margin)", cuts[0] == 0 and info["left"]["held"] == cc.HOLD_LINE, (cuts, info))
# 5. masthead tips close to the edge are art: never cut into
cuts, info = cc.trim_cover_edges(page(A, (30, 26, 30, 0)))
check("masthead tips: top cut stops before the first tip", cuts[1] <= 26 - 2 + 0, cuts)
check("no cut ever enters the art (all four sides)", all(c <= m for c, m in zip(cuts, (30, 26, 30, 0))), cuts)
# 6. dark print to the bottom edge is art, with or without 'paper' behind it
bot = page(A, (30, 30, 30, 0)); o, tr, _ = cc.trim_scan_edges(bot, cover=True, info=(hh := {}))
check("scan-edge trim leaves dark printed art at a cover's bottom alone", tr[3] == 0 and np.array_equal(o[-60:], bot[-60:]), tr)
# 7. scanner black on a cover IS trimmed, and nothing is added back
blk = page(A, (30, 30, 30, 30)); blk[:12] = 0.03; blk[:, :9] = 0.03
rep_ = {}
out, rep = cc.clean_array(blk, cc.Options(cover=True))
check("cover with black edging: not extended (no invented margin)", not rep.get("extended"), rep.get("extended"))
check("cover with black edging: page shrinks, report names the edges", out.shape[0] < blk.shape[0] and "cover edges:" in rep["notes"], rep.get("notes"))
# 8. same page as a normal page keeps its size (unchanged behaviour)
out2, rep2 = cc.clean_array(blk, cc.Options(cover=False))
check("non-cover page: unchanged behaviour (size kept, no cover note)", "cover edges" not in rep2["notes"], rep2["notes"][:80])
# 9. report text
t = cc.cover_edge_text({"top": {"cut": 22, "parts": ["outer line", "pale strip"], "held": None},
                        "bottom": {"cut": 0, "parts": [], "held": cc.HOLD_ART}, "left": {"cut": 9, "parts": ["pale strip"], "held": cc.HOLD_CAP}})
check("edge text names edge, kind and guardrail", t == "top trimmed 22 px (outer line + pale strip); bottom held back (art/masthead guardrail); left trimmed 9 px (pale strip), stopped by max trim cap", t)
check("empty text when nothing was touched", cc.cover_edge_text({}) == "" and cc.cover_edge_text(None) == "")
# 10. forced safety-check retry on a cover still trims (cuts come from the retry's own page) and stays consistent
real_min, real_floor = cc.FIDELITY_TONE_MIN, cc.FIDELITY_TONE_FLOOR
cc.FIDELITY_TONE_MIN = cc.FIDELITY_TONE_FLOOR = 2.0                                      # impossible: every attempt fails -> page left unchanged
o3, r3 = cc.clean_array(page(A, (30, 30, 30, 30)), cc.Options(cover=True)); cc.FIDELITY_TONE_MIN, cc.FIDELITY_TONE_FLOOR = real_min, real_floor
check("guard that cannot be satisfied leaves the page as it was", "UNCHANGED" in r3["notes"])
# retry path that succeeds: first attempt fails, retry passes
calls = {"n": 0}; real_f = cc.fidelity
def flaky(a, b):
    calls["n"] += 1
    return (0.5, 0.5) if calls["n"] == 1 else real_f(a, b)
cc.fidelity = flaky
o4, r4 = cc.clean_array(page(A, (30, 30, 30, 30)), cc.Options(cover=True)); cc.fidelity = real_f
check("retry path crops the cover from its own cuts, once", "fidelity guard" in r4["notes"] and r4["cover_crop"] == [28, 28, 28, 28] and o4.shape[:2] == (1000 + 4, 700 + 4), (r4["notes"][:60], r4.get("cover_crop"), o4.shape))
# 11. CLI: page 1 is always the cover (--no-cover switches it off)
tmp = Path(tempfile.mkdtemp()); (tmp / "b").mkdir()
for i in (1, 2):
    cv2.imwrite(str(tmp / "b" / ("p%02d.jpg" % i)), cv2.cvtColor((page(A, (30, 30, 30, 30)) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
for flag, expect in ((None, True), ("--no-cover", False)):
    outd = tmp / ("o_" + str(flag)); argv = [str(tmp / "b"), "-o", str(outd), "--format", "jpg", "--no-consistency"] + ([flag] if flag else [])
    rc = cc.main(argv)
    rows = list(csv.DictReader(open(glob.glob(str(outd / "cleaning_report_*.csv"))[0], encoding="utf-8")))
    c1 = "cover edges" in rows[0]["notes"]; c2 = "cover edges" in rows[1]["notes"]
    check("CLI %s: first page cover=%s, second page never" % (flag or "default", expect), rc == 0 and c1 == expect and not c2, (rc, c1, c2))
shutil.rmtree(tmp, ignore_errors=True)
print("cover tests passed:", ok)

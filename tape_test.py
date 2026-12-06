"""Try the tape smudge tool on a picture: python tape_test.py page.png x0 y0 x1 y1 [key=value ...]
x0 y0 x1 y1 are PIXELS of the picture (the box you would drag). Extra key=value pairs override comic_cleaner.TAPE_PARAMS
(for example dL=4 db=2 grow=6). Writes <name>_tape.png: before | smudge mask | after, and prints what was found."""
import sys, time
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, str(Path(__file__).resolve().parent))
import comic_cleaner as cc
from PIL import Image

def main(argv):
    if len(argv) < 5:
        print(__doc__); return 2
    path, (x0, y0, x1, y1) = argv[0], [int(v) for v in argv[1:5]]
    params = {k: float(v) if "." in v else int(v) for k, v in (a.split("=") for a in argv[5:])}
    img = np.asarray(Image.open(path).convert("RGB"), np.float32) / 255
    H, W = img.shape[:2]
    info = {}
    t0 = time.time()
    out, share = cc.remove_tape_smudge(img, (x0 / W, y0 / H, x1 / W, y1 / H), params, info)
    print("smudge share of box %.2f | smoothed-in px %s | %.1fs | %s" % (share, info.get("smoothed_px"), time.time() - t0, info.get("message") or "ok"))
    pad = 30
    a, b, c, d = max(x0 - pad, 0), max(y0 - pad, 0), min(x1 + pad, W), min(y1 + pad, H)
    crop = lambda im: (np.clip(im[b:d, a:c], 0, 1) * 255).astype(np.uint8)
    mk = crop(img).copy()
    if info.get("mask") is not None:
        m = info["mask"][b:d, a:c]
        mk[m] = (mk[m] * 0.4 + np.array([255, 0, 255]) * 0.6).astype(np.uint8)
    vis = np.hstack([crop(img), mk, crop(out)])
    dst = Path(path).with_name(Path(path).stem + "_tape.png")
    Image.fromarray(vis).resize((vis.shape[1] * 3, vis.shape[0] * 3), Image.NEAREST).save(dst)
    print("wrote", dst)
    return 0

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

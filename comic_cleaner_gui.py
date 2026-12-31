#!/usr/bin/env python3
"""
Comic Page Cleaner (GUI)

Pick a folder of comic page images. Pages are cleaned one at a time; for each
page you see the ORIGINAL and the CLEANED result side by side and decide whether
to save it. Originals are never modified - accepted pages are written to a
separate output folder.

Built on comic_cleaner.py (same folder). This file only starts the program; the window is in the folder "window", in parts (see window/__init__.py).
"""
from __future__ import annotations

import importlib
import multiprocessing
import sys
import time

import cv2

from window import PARTS
from window.app import App
from window.check import WindowCheck

# ==== the code ====


def main():
    multiprocessing.freeze_support()
    cv2.setNumThreads(max(1, (multiprocessing.cpu_count() or 2) - 1))
    try:                                   # crisp text on high-DPI Windows displays
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    if "--window-check" in sys.argv:                       # v0.36.54: the real-window check (see WindowCheck)
        i = sys.argv.index("--window-check")
        sys.exit(1 if WindowCheck(sys.argv[i + 1] if len(sys.argv) > i + 1 else None).run() else 0)
    app = App()
    app.mainloop()
    wait_for_cleaner(app)


def wait_for_cleaner(app, limit=30.0):
    """v0.36.97: after the window closes, give a page still being cleaned up to `limit` seconds to finish: Python shutting down under a running
    OpenCV call aborted the program ('terminate called without an active exception'). Returns True when the cleaner was idle in time."""
    t0 = time.time()
    c = getattr(app, "cleaner", None)
    while c is not None and c.current is not None and time.time() - t0 < limit:
        time.sleep(0.1)
    return c is None or c.current is None


def __getattr__(name):
    """What the parts have is found here too: comic_cleaner_gui.ImagePane. For the tests and for looking at one thing; the parts themselves
    import what they need from each other."""
    if not name.startswith("__"):
        for part in PARTS:
            m = importlib.import_module("window." + part)
            if hasattr(m, name):
                return getattr(m, name)
    raise AttributeError("module %r has no attribute %r" % (__name__, name))


if __name__ == "__main__":
    main()

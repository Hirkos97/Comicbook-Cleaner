#!/usr/bin/env python3
"""
comic_cleaner.py - batch-clean scanned / aged comic page images.

Takes a folder of page images and writes cleaned copies to a new place:
<output location>/<name of the original folder>/  (originals are never modified).
The output location is configurable and remembered (see --set-output-root). Each page goes through these steps, each of
which measures the page first and only acts when there is something to fix:

  1. Deskew      small rotations (default max 3 deg) found from panel borders
                 and lettering; skipped when the evidence is weak.
  2. Paper/color yellowed or grey paper is measured from the unprinted areas
                 (balloons, gutters, margins) and neutralised; uneven tone
                 (vignetting, darker edges) is flattened with a smooth fit.
                 Pages with no recognisable paper (full-bleed art) are left alone.
  3. Levels      faded blacks are pulled back to black (never crushed).
  4. Denoise     strength is chosen from noise measured on flat paper; clean
                 pages are skipped. Colour noise is smoothed more than detail.
  5. Deblur      blur is measured from edge profiles; a gentle Richardson-Lucy
                 deconvolution restores only the excess blur, with halo
                 suppression and edge-only blending so noise is not amplified.

Requires: Python 3.9+, numpy, opencv-python, Pillow.

This file only puts the program together: the work is in the folder "cleaning", in parts (see cleaning/__init__.py).
The version is in cleaning/basics.py. For how to use it from the command line: python comic_cleaner.py --help
"""
from __future__ import annotations

import sys
import types

from cleaning import (
    PARTS,
    basics, files, settings, paper, pagekind, colour, straighten, specks, blend, stains, lettering, blacks, sharpen, damage, guard, edges, typing,
    covers, tools, clean_page, book, canvas, samples, cbz, batch, command
)

# ==== the code ====

_parts = [sys.modules["cleaning." + name] for name in PARTS]
_home = {name: part for part in reversed(_parts) for name in vars(part) if not name.startswith("__") or name == "__version__"}


class _Program(types.ModuleType):
    """comic_cleaner.clean_array, comic_cleaner.Options ... answer for the parts, so whoever uses this program (the window, the tests) need not know
    which part has what. Setting a name here (a test that tries another number) sets it in every part that uses it: set in one place only, the
    others would go on with the old one."""

    def __getattr__(self, name):
        if name in _home:
            return getattr(_home[name], name)
        raise AttributeError("module %r has no attribute %r" % (self.__name__, name))

    def __setattr__(self, name, value):
        if name not in _home:
            return super().__setattr__(name, value)
        for part in _parts:
            if name in vars(part):
                setattr(part, name, value)

    def __dir__(self):
        return sorted(set(super().__dir__()) | set(_home))


sys.modules[__name__].__class__ = _Program

if __name__ == "__main__":
    sys.exit(command.main())

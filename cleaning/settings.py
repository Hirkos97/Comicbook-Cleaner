"""What the program remembers between runs: the output location and the last folders."""
from __future__ import annotations

import json
import os
from pathlib import Path

from cleaning.basics import natural_key
from cleaning.files import IMAGE_EXTS, write_json_atomic

# ==== the code ====


DEFAULT_ROOT_NAME = "Cleaned"


def config_path() -> Path:
    base = os.environ.get("APPDATA") or os.path.join(os.path.expanduser("~"), ".config")
    return Path(base) / "ComicPageCleaner" / "settings.json"


def load_config() -> dict:
    try:
        with open(config_path(), "r", encoding="utf-8") as fh:
            d = json.load(fh)
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def save_config(update: dict) -> bool:
    """Remember settings between runs (output location, output format). Never raises."""
    try:
        cfg = load_config()
        cfg.update(update)
        write_json_atomic(config_path(), cfg, indent=2)
        return True
    except Exception:
        return False


def default_output_root(source_folder: Path) -> Path:
    """Used when no output location is configured: a 'Cleaned' folder next to the originals."""
    source_folder = Path(source_folder)
    return source_folder.parent / DEFAULT_ROOT_NAME


class FolderPicks:
    """The folders chosen for one batch (no window code in it, so it can be tested). Every folder is its own comic: its first page is
    the cover and its pages are matched to each other, not to the pages of the other folders."""

    def __init__(self, exclude=None):
        self.items = []                                   # [Path], in the order they were added
        self.exclude = Path(exclude).resolve() if exclude else None      # the output location: never offered as a source folder

    @staticmethod
    def count_images(folder):
        """Pages directly inside `folder` (what a batch would take from it)."""
        try:
            return sum(1 for f in Path(folder).iterdir()
                       if f.suffix.lower() in IMAGE_EXTS and not f.name.startswith("._") and f.is_file())
        except OSError:
            return 0

    def add(self, folder):
        """Add one folder. Returns True when it was added (False: not a folder, or already in the list)."""
        try:
            p = Path(folder).resolve()
            if not p.is_dir() or p in self.items:
                return False
        except (OSError, ValueError, TypeError):
            return False
        self.items.append(p)
        return True

    def add_children(self, parent):
        """Add every sub-folder of `parent` that holds pages (natural order; hidden folders and the output location are left out).
        Returns how many were added."""
        try:
            kids = sorted((k for k in Path(parent).iterdir() if k.is_dir() and not k.name.startswith(".")), key=natural_key)
        except (OSError, TypeError, ValueError):
            return 0
        n = 0
        for k in kids:
            try:
                if self.exclude is not None and k.resolve() == self.exclude:
                    continue
            except OSError:
                continue
            if self.count_images(k) and self.add(k):
                n += 1
        return n

    def remove(self, indexes):
        for i in sorted({int(i) for i in indexes}, reverse=True):
            if 0 <= i < len(self.items):
                del self.items[i]

    def clear(self):
        self.items = []

    def total_pages(self):
        return sum(self.count_images(p) for p in self.items)

    def label(self, i):
        p = self.items[i]
        return "%s     (%d page%s)     %s" % (p.name or str(p), self.count_images(p), "" if self.count_images(p) == 1 else "s", p)

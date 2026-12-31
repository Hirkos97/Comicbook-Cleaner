"""Opening and packing CBZ files, and which files a run will do."""
from __future__ import annotations

import hashlib
import os
import shutil
import zipfile
from pathlib import Path

from cleaning.basics import natural_key
from cleaning.files import IMAGE_EXTS
from cleaning.settings import default_output_root

# ==== the code ====


def collect_images(root: Path, recursive: bool, exclude: Path):
    root, exclude = Path(root).resolve(), Path(exclude).resolve()
    skip = exclude if root in exclude.parents else None     # only when the output sits inside this folder
    it = root.rglob("*") if recursive else root.glob("*")
    files = []
    for p in it:
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS and not p.name.startswith("._"):
            if skip is not None:
                try:
                    p.resolve().relative_to(skip)
                    continue                  # an earlier output, not an original
                except ValueError:
                    pass
            files.append(p)
    return sorted(files, key=natural_key)


CBZ_EXTS = {".cbz"}
CBZ_MARK = ".cbz_source.txt"     # in an unpacked comic's folder: the .cbz it came from
CBZ_MAX_ENTRY = 400 * 1024 * 1024
CBZ_MAX_TOTAL = 4 * 1024 * 1024 * 1024
COMICINFO = "ComicInfo.xml"


# --------------------------------------------------------------------------- #
# v0.37.39 (the five-features list: 'Open and save CBZ in the window, keeping ComicInfo.xml')
# --------------------------------------------------------------------------- #


def cbz_work_root() -> Path:
    """Where .cbz files are unpacked to be cleaned (the temporary folder; one sub-folder per .cbz and version of it)."""
    import tempfile
    return Path(tempfile.gettempdir()) / "ComicPageCleaner_cbz"


def open_cbz(path, work_root=None) -> Path:
    """Unpack the pages (and ComicInfo.xml) of a .cbz into a folder named after it, and return that folder, so the comic is cleaned like any
    folder of pages and comes out under its own name. The same .cbz (same path, size and time) is unpacked once. Only images and
    ComicInfo.xml are taken, by their file name alone (a path inside the zip can never write outside the folder); pages in sub-folders keep
    their order (the sub-folder goes in front of the name). Raises zipfile.BadZipFile for a file that is not a zip."""
    src = Path(path).resolve()
    st = src.stat()
    key = hashlib.sha1(("%s|%d|%d" % (src, st.st_size, int(st.st_mtime))).encode("utf-8", "replace")).hexdigest()[:12]
    dest = Path(work_root or cbz_work_root()) / key / (src.stem or "comic")
    if (dest / CBZ_MARK).exists():
        return dest
    try:
        z = zipfile.ZipFile(src)
    except zipfile.BadZipFile:
        raise zipfile.BadZipFile("%s is not a .cbz (zip) file" % src.name) from None
    dest.mkdir(parents=True, exist_ok=True)
    total, used = 0, set()
    split = lambda i: [q for q in i.filename.replace("\\", "/").split("/") if q and q not in (".", "..")]
    junk = lambda ps: not ps or ps[0] == "__MACOSX" or any(q.startswith(".") for q in ps)
    dirs = [split(i)[:-1] for i in z.infolist() if not i.is_dir() and Path(i.filename).suffix.lower() in IMAGE_EXTS and not junk(split(i))]
    common = 0                                                        # the folder every page sits in ('pages/') is left off their names
    while dirs and all(len(d) > common for d in dirs) and len({d[common] for d in dirs}) == 1:
        common += 1
    with z:
        for info in sorted(z.infolist(), key=lambda i: natural_key(i.filename)):
            parts = split(info)
            if info.is_dir() or junk(parts):
                continue
            base = parts[-1]
            parts = parts[min(common, len(parts) - 1):]
            if base.lower() == COMICINFO.lower():
                out = dest / COMICINFO
            elif Path(base).suffix.lower() in IMAGE_EXTS:
                flat = "_".join(parts)
                flat = "".join(c if (c.isalnum() or c in " ._-()") else "_" for c in flat)
                n, stem_, ext_ = 1, Path(flat).stem, Path(flat).suffix
                while flat.lower() in used:
                    n += 1
                    flat = "%s_%d%s" % (stem_, n, ext_)
                used.add(flat.lower())
                out = dest / flat
            else:
                continue
            if info.file_size > CBZ_MAX_ENTRY or total + info.file_size > CBZ_MAX_TOTAL:
                continue
            total += info.file_size
            with z.open(info) as fi, open(out, "wb") as fo:
                shutil.copyfileobj(fi, fo, 1 << 20)
    (dest / CBZ_MARK).write_text(str(src), encoding="utf-8")
    return dest


def cbz_source_of(folder):
    """The .cbz a folder of pages was unpacked from (open_cbz), or None."""
    try:
        t = (Path(folder) / CBZ_MARK).read_text(encoding="utf-8").strip()
        return Path(t) if t else None
    except OSError:
        return None


def expand_cbz_inputs(paths, work_root=None) -> list:
    """Inputs with each .cbz replaced by the folder it is unpacked to; a folder also brings the .cbz files right inside it (each its own
    comic). Other inputs are kept as they are."""
    out = []
    for p in paths:
        p = Path(p)
        if p.is_file() and p.suffix.lower() in CBZ_EXTS:
            out.append(open_cbz(p, work_root))
            continue
        out.append(p)
        if p.is_dir():
            for c in sorted((c for c in p.iterdir() if c.is_file() and c.suffix.lower() in CBZ_EXTS and not c.name.startswith(".")),
                            key=lambda c: natural_key(c.name)):
                out.append(open_cbz(c, work_root))
    return out


def pack_cbz(page_dir, cbz_path, comicinfo=None) -> int:
    """Pack the cleaned pages in `page_dir` (images only, in page order) into `cbz_path`, with `comicinfo` (a ComicInfo.xml file) added
    unchanged. Written to a temporary name and moved into place, so a half-written .cbz is never left. Returns the number of pages."""
    page_dir, cbz_path = Path(page_dir), Path(cbz_path)
    pages = sorted((p for p in page_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS and not p.name.startswith(".")),
                   key=lambda p: natural_key(p.name))
    if not pages:
        return 0
    tmp = cbz_path.with_name(cbz_path.name + ".part")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:
        for p in pages:
            z.write(p, p.name)
        if comicinfo is not None and Path(comicinfo).is_file():
            z.write(comicinfo, COMICINFO, compress_type=zipfile.ZIP_DEFLATED)
    os.replace(tmp, cbz_path)
    return len(pages)


def cbz_has_info(cbz_path) -> bool:
    """Does the .cbz hold a ComicInfo.xml?"""
    try:
        with zipfile.ZipFile(cbz_path) as z:
            return any(n.split("/")[-1].lower() == COMICINFO.lower() for n in z.namelist())
    except (OSError, zipfile.BadZipFile):
        return False


def cbz_target(out_root, label, source=None) -> Path:
    """Where the cleaned .cbz of comic `label` goes: <out_root>/<label>.cbz, or '<label> (cleaned).cbz' when that would be the .cbz it came
    from (the output folder set to the comic's own folder) - an original is never written over."""
    t = Path(out_root) / (label + ".cbz")
    try:
        if source is not None and t.resolve() == Path(source).resolve():
            t = Path(out_root) / (label + " (cleaned).cbz")
    except OSError:
        pass
    return t


def plan_inputs(inputs, recursive=False, out_root=None):
    """Turn any mix of image files and folders into [(source_path, relative_output_path)].

    Every page is placed in a sub-folder named after the folder it came from, inside the
    output location:  <out_root>/<original folder name>/<page>.  `out_root` defaults to a
    'Cleaned' folder next to the first original folder. Returns (pairs, out_root, description).
    Raises FileNotFoundError / ValueError."""
    paths = [Path(p).resolve() for p in inputs]
    for p in paths:
        if not p.exists():
            raise FileNotFoundError(str(p))
    first = paths[0] if (paths[0].is_dir() or paths[0].suffix.lower() in CBZ_EXTS) else paths[0].parent   # (a .cbz is a comic, like a folder)
    root = Path(out_root).resolve() if out_root else default_output_root(first).resolve()
    paths = [Path(p).resolve() for p in expand_cbz_inputs(paths)]      # v0.37.39: a .cbz is cleaned as the folder it unpacks to

    entries = []                                   # (file, folder it came from, path inside that folder)
    for p in paths:
        if p.is_dir():
            entries += [(f, p, f.relative_to(p)) for f in collect_images(p, recursive, root)]
        else:
            entries.append((p, p.parent, Path(p.name)))

    # one label per distinct source folder; two different folders with the same name stay apart
    labels, used = {}, {}
    for _, folder, _ in entries:
        if folder in labels:
            continue
        base = folder.name or (folder.anchor.rstrip(":\\/") or "root")
        label, n = base, 1
        if label.lower() in used:
            label = "%s (%s)" % (base, folder.parent.name or "root")
        while label.lower() in used:
            n += 1
            label = "%s (%d)" % (base, n)
        used[label.lower()] = folder
        labels[folder] = label

    seen_src, seen_key, pairs = set(), set(), []
    for f, folder, sub in entries:
        if f in seen_src or f.suffix.lower() not in IMAGE_EXTS:
            continue
        seen_src.add(f)
        rel = Path(labels[folder]) / sub
        key = rel.with_suffix("").as_posix().lower()
        n = 1
        while key in seen_key:                     # a.jpg and a.png in one folder would both become a.webp
            n += 1
            rel = rel.with_name("%s_%d%s" % (sub.stem, n, sub.suffix)) if len(sub.parts) == 1 else \
                rel.with_name("%s_%d%s" % (rel.stem, n, rel.suffix))
            key = rel.with_suffix("").as_posix().lower()
        seen_key.add(key)
        pairs.append((f, rel))

    for f, rel in pairs:                           # never write into the folder holding the originals
        if (root / rel).parent == f.parent:
            raise ValueError("That output location would save into the same folder as the originals "
                             "(%s). Choose a different output location." % f.parent)
    desc = str(next(iter(labels))) if len(labels) == 1 else "%d folders" % len(labels)
    return pairs, root, desc

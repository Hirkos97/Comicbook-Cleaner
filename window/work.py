"""The work behind the window: a page (Job) and its history, the thread that cleans (Cleaner), the thread that saves (Saver)."""
from __future__ import annotations

import heapq
import json
import os
import pickle
import sys
import queue
import shutil
import tempfile
import time
import threading
import traceback
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import comic_cleaner as cc
import restoration_session as rs
from window.basics import KEPT_FREE_GB, KEPT_GB, OPEN_BOOKS, WORK_LOCK, WORK_PREFIX, log_error
from window.edits import ALIGNED, GEOM_KINDS, apply_edit, edit_applied, edit_sig, geometry_job, job_sig, merge_report

# ==== the code ====


class Patch:
    """v0.37.54: a picture kept as the part that a later one changed (see History)."""
    def __init__(self, box, part):
        self.box, self.part = box, part

    def on(self, later):
        y0, y1, x0, x1 = self.box
        pic = later.copy()
        pic[y0:y1, x0:x1] = self.part
        return pic


def patch_of(before, later):
    """`before` as a Patch on `later`, or `before` itself when the two have other sizes or differ over most of the page."""
    if before.shape != later.shape:
        return before
    diff = (before != later).any(axis=2)
    ys, xs = np.flatnonzero(diff.any(axis=1)), np.flatnonzero(diff.any(axis=0))
    if not len(ys):
        return Patch((0, 0, 0, 0), before[:0, :0].copy())
    y0, y1, x0, x1 = int(ys[0]), int(ys[-1]) + 1, int(xs[0]), int(xs[-1]) + 1
    if (y1 - y0) * (x1 - x0) > 0.5 * diff.size:
        return before
    return Patch((y0, y1, x0, x1), before[y0:y1, x0:x1].copy())


class History(list):
    """The page as it was before each hand fix, newest last: (picture, report[, geometry]). v0.37.54: every brush stroke kept a whole page (16 MB and up:
    100 strokes, 2 GB). Only the newest entry is a whole picture now; the older ones hold what the next fix changed, and are whole again when Undo gets there."""
    def append(self, entry):
        if self and isinstance(self[-1][0], np.ndarray):
            self[-1] = (patch_of(self[-1][0], entry[0]),) + tuple(self[-1][1:])
        super().append(entry)

    def pop(self):
        entry = super().pop()
        if self and isinstance(self[-1][0], Patch):
            self[-1] = (self[-1][0].on(entry[0]),) + tuple(self[-1][1:])
        return entry


class Job:
    """One page: original + cleaned arrays (uint8 RGB), report, state."""

    @property
    def history(self):
        return self._history

    @history.setter
    def history(self, entries):
        self._history = entries if isinstance(entries, History) else History(entries)

    def __init__(self, path: Path, rel: Path):
        self.path, self.rel = path, rel
        self.orig = self.clean = self.meta = self._f = None
        self.report = {}
        self.error = None
        self.done = threading.Event()
        self.generation = -1          # settings generation used for `clean`
        self.state = "pending"        # pending = waiting; saved = processed, its working copy is written (v0.36.71: NOT in the output folder yet); skipped = it could not be cleaned
        self.conv = False             # v0.36.71: 'Convert only' is ticked: Finalize saves the original in the chosen file type
        self.raw = False              # v0.37.59: a converted page with fix tools on it: the original as it is, nothing cleaned, plus the hand fixes
        self.baked = []               # v0.37.53: hand fixes that are part of the picture itself (the page came back from its saved file)
        self.fetch_failed = False     # ... and its pictures could not be brought back without cleaning
        self.conv_asked = False       # v0.37.50: ... by Convert issue / Convert all: the page stays in QUEUE until its file is written
        self.work = "page"            # the name of its working copy
        self.stage_ver = 0            # how many times its working copy has been written
        self.stage_gen = None         # the settings generation that copy was cleaned with
        self.final = None             # what Finalize last wrote for this page (App._final_key), None = nothing yet
        self.mark = "Waiting"         # the word under its thumbnail (App._mark)
        self.requeued = False         # v0.37.57: put back with Return to Queue: it stays in QUEUE until it is pushed to COMPLETED or Clean all takes it
        self.review = None            # why this page deserves a second look (from the cleaner), or None
        self.plain = None             # the cleaned page before colour enrichment (only kept while enrichment is on)
        self.pre_tint = None          # v0.37.60: the page before the first Remove tint (for its Put back)
        self.keepcol = None           # the page as it would be without Deep black ink (for the Keep colour tool)
        self.held = False             # a batch cleaned this flagged page but did not save it: it waits for your review
        self.reviewed = False         # the person has looked at this flagged page and saved / skipped it
        self.history = []             # earlier versions of `clean` (before each manual spot fix)
        self.protect = []             # v0.37.62: protected areas: [{"id", "rings", "geo" (the trims / turns on the page then), "shape"}]
        self._protect_was = None
        self.redo = []                # v0.37.61: the fixes Undo took off, newest last (see App.redo_fix)
        self.picked = None            # v0.37.61: the id of the hand fix clicked in the list
        self.step_undo = []           # v0.36.65: the step list as it was before each change to it (tick box, - / +, Default, Reset), newest last, so Undo can take them back one by one
        self.reset_snap = None        # what Full reset took away (edits, step choices, strength, picture), so Undo can bring it back
        self._ref_img = None
        self.saved_sig = None                  # edits + settings at the moment the page was saved (to tell if it changed since)
        self.thumb_saved = None      # v0.37.76: a converted page: the small picture of its saved file (ASKED while it is being made)
        self.thumb = self.thumb_clean = None   # small pictures for the strip / contact sheet
        self.cover = False            # the first page of a folder: crop its pale paper strip (covers are printed to the edge)
        self.resave = False           # re-clean finished -> save again (colour matching of an already saved page)
        self.resave_asked = False     # ... and its re-clean has been requested (they are asked for a few at a time)
        self.base_report = {}         # the report of the automatic cleaning (before any hand edit)
        self.edits = []               # the hand edits made on this page, in order (replayed when the page is cleaned again)
        self.replay_msg = ""          # what happened to them after the last cleaning
        self.spot_box = self.spot_ref = None
        self.base = None              # the automatic cleaning, before any hand fix
        self.ref = None               # the original in the same geometry as `clean` (for 'Keep as is')
        self.pre_geom = None          # (ref, base, keepcol, plain) as they were before the first hand trim / rotate (None = none made)
        self.last_fix = None          # box of the last automatic stain fix (a click on a clean spot redoes it with that colour)
        self.last_paint = None        # v0.36.79: the stroke of the last automatic stain fix painted with the brush (redone under it with a clicked colour)
        self.peek = False             # showing the version before the last fix
        self.preset = None            # strength chosen for this page on the main screen (None = same as all pages)
        self.overrides = {}           # option -> value for steps switched off (or on) for this page only
        self.steps = None             # v0.36.46: the page's step list (RestorationSession; created when first needed). `overrides` is derived from it
        self.opts = None              # options used for this page (None = the global options)
        self.recommended = []         # step keys the cleaner recommended for this page (kept even when switched off)
        self.stages = []              # live progress: (step, detail)
        self.want_sig = job_sig(self)
        self.done_sig = None          # want_sig of the last finished run
        self._slow_logged = False     # a very slow page has been written to error.log
        self.kept = None              # v0.37.52: where the pictures of its last cleaning are put aside for the fix tools (Cleaner._keep)
        self.trace = None             # the debug log of the last cleaning: a small picture + numbers per step (goes into a test sample)
        self.profile_used = None      # the batch profile this page was matched to
        self.earlier = False          # v0.37.54: saved in an earlier session (App._carry_on): nothing is known of how it was cleaned
        self.canvas_ref = None        # v0.36.44: what the saver was given for the 300 DPI canvas (its 'info' says what was done; None = canvas off)


def drop_work(folder, fh=None):
    """Remove a temporary folder of processed pages. Never raises (what cannot go now goes at a later start)."""
    try:
        if fh is not None:
            fh.close()
        shutil.rmtree(folder, ignore_errors=True)
    except Exception:
        pass


def open_folders(jobs, out_dir, packed=()):
    """v0.37.76: the folders the open pages are read from and saved to, and the .cbz files they came out of, each once."""
    out = {os.path.abspath(p) for p in packed} if jobs else set()
    for j in list(jobs):
        out.add(os.path.abspath(j.path.parent))
        if out_dir is not None:
            out.add(os.path.abspath(Path(out_dir) / j.rel.parent))
    return sorted(out)


class OpenBooks(threading.Thread):
    """v0.37.76 ('it stopped and wouldn't process and I noticed everything was gone'): keeps a small list of the open books' folders in this window's temporary
    folder, so the Ink & Order Toolkit does not move a book away that is still being worked on. The file is touched every few seconds: one that
    was not (after a crash) counts for nothing. It goes with the temporary folder. `app`: only plain values are read, nothing of the window."""
    EVERY = 3.0

    def __init__(self, app):
        super().__init__(daemon=True)
        self.app, self._was = app, None

    def tell(self):
        work, jobs = self.app._work, self.app.jobs
        if work is None or getattr(self.app, "_closing", False):
            return
        file = Path(work) / OPEN_BOOKS
        now = (str(file), open_folders(jobs, getattr(self.app, "out_dir", None), getattr(self.app, "_packed", ())))
        if now == self._was:
            os.utime(file)
            return
        part = file.with_suffix(".part")
        part.write_text(json.dumps({"program": "Comic Page Cleaner", "folders": now[1]}), encoding="utf-8")
        os.replace(part, file)
        self._was = now

    def run(self):
        while not getattr(self.app, "_closing", False):
            try:
                self.tell()
            except Exception:              # (the folder was just replaced, or the file is being read: the next round writes it)
                self._was = None
            time.sleep(self.EVERY)


def clear_old_work(base=None, max_age=None):
    """At start-up: processed pages that a crash left behind. Only folders with this program's name that are not in use (Windows refuses to delete the lock file of a window that is still
    open) and at least 10 minutes old (elsewhere, where the lock says nothing, a day; v0.37.54: a day on Windows too before: up to several GB stayed on the disk after a crash). Returns how many went; never raises."""
    n = 0
    if max_age is None:
        max_age = 600.0 if sys.platform == "win32" else 86400.0
    try:
        for d in Path(base or tempfile.gettempdir()).glob(WORK_PREFIX + "*"):
            try:
                newest = max([d.stat().st_mtime] + [f.stat().st_mtime for f in d.iterdir()])
                if not d.is_dir() or d.is_symlink() or time.time() - newest < max_age:
                    continue
                (d / WORK_LOCK).unlink(missing_ok=True)
                drop_work(d)
                n += 1
            except OSError:
                continue
    except Exception:
        pass
    return n


def keep_awake(on, call=None):
    """v0.37.54: ask Windows not to put the computer to sleep while pages are cleaned or saved (a long run stopped when it did); `on` False takes that back. The
    screen may still go dark. `call`: for the tests. Returns True when Windows was asked. Never raises."""
    try:
        if call is None:
            if sys.platform != "win32":
                return False
            import ctypes
            call = ctypes.windll.kernel32.SetThreadExecutionState
            call.argtypes, call.restype = [ctypes.c_uint], ctypes.c_uint
        call(0x80000001 if on else 0x80000000)                       # ES_CONTINUOUS (| ES_SYSTEM_REQUIRED); it ends with the program by itself too
        return True
    except Exception:
        return False


def default_workers():
    """How many pages may be cleaned at once: a cleaning needs about 1 GB of memory and several cores, so the number follows the
    computer (one worker on a small machine). COMIC_CLEANER_WORKERS=n in the environment overrides it."""
    try:
        v = int(os.environ.get("COMIC_CLEANER_WORKERS", ""))
        return max(1, min(v, 8))
    except Exception:
        pass
    cpus = os.cpu_count() or 1
    ram_gb = None
    try:
        if sys.platform == "win32":
            import ctypes

            class _MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                            ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong), ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
            ms = _MS()
            ms.dwLength = ctypes.sizeof(_MS)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
                ram_gb = ms.ullTotalPhys / 2 ** 30
        else:
            ram_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30
    except Exception:
        ram_gb = None
    by_cpu = max(1, cpus // 2)
    by_ram = max(1, int((ram_gb - 3.0) // 2.0)) if ram_gb else 1       # leave room for the window, the pictures kept for review and the saver
    return max(1, min(3, by_cpu, by_ram))


class MemoryGate:
    """v0.37.35 (harden: 'long runs stay steady'): the workers clean only as many pages at once as fit in the computer's memory - a big scan
    waits until the others are done instead of running the computer out of memory. A page bigger than the whole budget is cleaned alone."""

    def __init__(self, budget_gb=None):
        ram = cc.ram_gb()
        self.budget = budget_gb if budget_gb is not None else (max(1.0, 0.85 * ram - 2.5) if ram else 1e9)   # (room for the window and its pictures)
        self.used = 0.0
        self.n = 0
        self.cv = threading.Condition()

    def take(self, gb, stop=None):
        with self.cv:
            while self.n and self.used + gb > self.budget:
                if stop is not None and stop.is_set():
                    break
                self.cv.wait(0.5)
            self.used += gb
            self.n += 1

    def give(self, gb):
        with self.cv:
            self.used = max(0.0, self.used - gb)
            self.n = max(0, self.n - 1)
            self.cv.notify_all()


MEMORY_GATE = MemoryGate()


def pack_kept(job):
    """v0.37.52 ('When I pull an image from completed for cleaning... it recleans the full image'): a page as the cleaning left it, before any hand fix, as
    bytes: the pictures the fix tools work on (exact; the others as their difference from the first, which is smaller) and the log of its steps."""
    base = job.base
    def png(a):
        ok, buf = cv2.imencode(".png", a, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if not ok:
            raise ValueError("a picture could not be packed")
        return buf.tobytes()
    pics = {"base": (False, png(base))}
    for n in ("ref", "keepcol", "plain"):
        a = getattr(job, n)
        if a is not None:
            same = a.shape == base.shape
            pics[n] = (same, png(a - base if same else a))      # (uint8: wraps round, and back again in unpack_kept)
    return pickle.dumps({"pics": pics, "trace": job.trace}, protocol=4)


def unpack_kept(data):
    """The pictures and the log of pack_kept: ({"base", "ref", "keepcol", "plain"} - None where there was none, trace)."""
    d = pickle.loads(data)                                      # (written by this window into its own temporary folder a moment ago)
    out = {"ref": None, "keepcol": None, "plain": None}
    for n, (diff, buf) in d["pics"].items():
        a = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
        if a is None:
            raise ValueError("a kept picture could not be read")
        out[n] = a + out["base"] if diff else a
    return out, d["trace"]


class Cleaner(threading.Thread):
    """Processes requested jobs in order. Re-queues work when settings change."""

    def __init__(self):
        super().__init__(daemon=True)
        self.q: "queue.PriorityQueue" = queue.PriorityQueue()
        self.opts = cc.Options()
        self.generation = 0
        self._n = 0
        self._stop_evt = threading.Event()
        self.paths = []               # every page of the current batch (for the consistency profile)
        self.profile = None
        self.profile_failed = False   # the last sample analysis failed (pages are then cleaned without matching)
        self.profile_gen = -1         # generation the profile was measured for
        self.profile_batch = -1
        self._group = {}              # page path -> the folder (comic) it belongs to, when the batch holds several folders
        self._group_paths = {}        # folder -> its page paths: pages are matched to the others of their own folder only
        self._profiles = {}           # folder -> (generation, batch, profile, failed)
        self.batch = 0
        self.note = ""                # short status text the UI can show
        self._active = {}             # worker thread id (or a test's key) -> (page being cleaned, when it started)
        self._alock = threading.RLock()
        self._plock = threading.Lock()   # one worker at a time measures the sample pages (the others wait and then use the result)
        self._deferred = []           # pages a second request for which arrived while another worker was cleaning them
        self.n_workers = default_workers()
        self.keep_path = None         # v0.37.52: called (job): the file its pictures are kept in, or None (set by the window)
        self._kept, self._klock = [], threading.Lock()   # the pages kept, oldest first: (job, file, bytes)
        self.saved_files = None       # v0.37.53: called (job): (cleaned page's file, file of the original lined up with it or None), or None (set by the window)
        self.on_flagged = None        # v0.36.42: called (job, options, profile) when a cleaned page is flagged for review (the window saves its test sample)
        self._extra = []              # the additional worker threads
        self._revived = 0
        self._worker = None           # the thread that is running `run` (the first one, or a revived one)

    # -- what the workers are doing (several pages can be cleaned at once on a computer with the cores and memory for it)
    @property
    def current(self):
        """The page most recently started by a worker (None when all are idle)."""
        with self._alock:
            best = max(self._active.values(), key=lambda v: v[1], default=None)
        return best[0] if best else None

    @current.setter
    def current(self, job):
        with self._alock:
            if job is None:
                self._active.pop("manual", None)
            else:
                self._active["manual"] = (job, time.time())

    def is_active(self, job):
        with self._alock:
            return any(j is job for j, _t in self._active.values())

    def active_since(self, job):
        with self._alock:
            return next((t for j, t in self._active.values() if j is job), 0.0)

    def active_count(self):
        with self._alock:
            return len({id(j) for j, _t in self._active.values()})

    def _claim(self, job):
        """Start work on `job` unless another worker is already on it. Returns False when it is."""
        with self._alock:
            if any(j is job for j, _t in self._active.values()):
                if not any(j is job for j in self._deferred):
                    self._deferred.append(job)
                return False
            self._active[threading.get_ident()] = (job, time.time())
            return True

    def _finish_claim(self, job, key=None):
        """Work on `job` is over. If another request for it arrived meanwhile and its result is out of date, queue it again."""
        again = False
        with self._alock:
            self._active.pop(threading.get_ident() if key is None else key, None)
            if any(j is job for j in self._deferred):
                self._deferred = [j for j in self._deferred if j is not job]
                again = job.generation != self.generation or job.done_sig != job.want_sig or (job.clean is None and not job.error)
        if again:
            self.request(job, -1)

    def start(self):
        """Start the first worker (this thread object) and the additional ones."""
        super().start()
        for _i in range(max(0, self.n_workers - 1)):
            t = threading.Thread(target=self.run, daemon=True, name="cleaner-%d" % (_i + 2))
            self._extra.append(t)
            t.start()

    def set_batch(self, paths, groups=None):
        """`groups` (optional, one folder name per path): a batch of several folders is several comics, each matched to its own pages."""
        self.paths = list(paths)
        self.batch += 1
        self.profile, self.profile_failed = None, False
        self._group, self._group_paths, self._profiles = {}, {}, {}
        if groups is not None and len(set(groups)) > 1 and len(groups) == len(self.paths):
            for p_, g_ in zip(self.paths, groups):
                self._group[p_] = g_
                self._group_paths.setdefault(g_, []).append(p_)

    def set_options(self, opts):
        self.opts = opts
        self.generation += 1

    def _ensure_profile(self, gen, key=None):
        """Measure a few evenly spaced pages so every page is matched to the same paper/black point (those of its own folder when the
        batch has several). Returns the profile (None when matching is off or failed)."""
        paths = self._group_paths.get(key, self.paths) if key is not None else self.paths
        if not (self.opts.consistency and len(paths) > 1):
            self.profile, self.profile_failed = None, False
            self.profile_gen, self.profile_batch = gen, self.batch
            if key is not None:
                self._profiles[key] = (gen, self.batch, None, False)
            return None
        with self._plock:
            if key is None:
                if self.profile_gen == gen and self.profile_batch == self.batch:
                    return self.profile                           # (another worker measured it while this one waited)
            else:
                have = self._profiles.get(key)
                if have and have[0] == gen and have[1] == self.batch:
                    return have[2]
            self.note = "Analysing sample pages so all pages match..."
            prof, failed = None, False
            try:
                prof = cc.build_profile(paths, self.opts, workers=self.n_workers)
            except Exception:
                log_error("Matching pages to each other: " + traceback.format_exc())
                failed = True
            self.profile, self.profile_failed = prof, failed
            self.profile_gen, self.profile_batch = gen, self.batch
            if key is not None:
                self._profiles[key] = (gen, self.batch, prof, failed)
            self.note = ""
            return prof

    def _profile_note(self, rep, opts, prof, key=None):
        """If the sample analysis failed, say so in the page's notes (they show in the Changes list)."""
        failed = self.profile_failed if key is None else bool((self._profiles.get(key) or (0, 0, None, False))[3])
        n = len(self.paths) if key is None else len(self._group_paths.get(key, ()))
        if prof is None and opts.consistency and n > 1 and failed:
            rep["notes"] = (rep.get("notes") + "; " if rep.get("notes") else "") + \
                "pages could not be matched to each other (the sample analysis failed), this page was cleaned on its own"

    def clear(self):
        """Forget all queued work (used when a new batch replaces the old one)."""
        try:
            while True:
                self.q.get_nowait()
        except queue.Empty:
            pass

    def request(self, job: Job, priority: int):
        job.done.clear()
        self._n += 1
        self.q.put((priority, self._n, job))

    def cancel(self, job):
        """Forget every queued request for `job` (it has been let go of; opening it again asks again)."""
        with self.q.mutex:
            keep = [e for e in self.q.queue if e[2] is not job]
            if len(keep) != len(self.q.queue):
                self.q.queue[:] = keep
                heapq.heapify(self.q.queue)

    def front(self, job):
        """`job` is the page on screen: it goes first. Pages that were on screen earlier (asked for at priority -1, one after another as
        you moved through the book) fall back behind everything else, so paging through flagged pages never leaves the page in front of
        you waiting for the ones you have already left. They keep their place in line among themselves and are asked for first again
        if you return to them. A page that is neither being cleaned nor queued gets a first-in-line request (it can never be forgotten)."""
        with self.q.mutex:
            items = list(self.q.queue)
            changed = False
            for k, (p, n, j) in enumerate(items):
                if p < 0 and j is not job:
                    items[k] = (10_000 + n, n, j)
                    changed = True
            if changed:
                self.q.queue[:] = items
                heapq.heapify(self.q.queue)
            has_first = any(p < 0 and j is job for p, n, j in self.q.queue)
        if not has_first and not self.is_active(job) and not job.done.is_set():
            self.request(job, -1)
        return changed

    def ahead(self, job):
        """How many other pages the worker will do before `job`: the one it is busy with, plus every queued page that comes first."""
        try:
            with self.q.mutex:
                entries = list(self.q.queue)
            mine = [(p, n) for p, n, j in entries if j is job]
            first = min(mine) if mine else None
            with self._alock:
                working = {id(j) for j, _t in self._active.values() if j is not job}
            queued = len({id(j) for p, n, j in entries if j is not job and id(j) not in working and (p, n) < first}) if first is not None else 0
            return queued + (1 if working else 0)       # (the workers are busy in parallel: the page waits for the first of them to be free)
        except Exception:
            return 0

    def revive(self):
        """If the worker thread ever died (it should not), start another one on the same queue so a page can never wait for ever."""
        w = self._worker
        if self._stop_evt.is_set() or w is None:
            return False
        revived = False
        for k, t in enumerate(list(self._extra)):          # an additional worker that died is replaced quietly
            if not t.is_alive():
                self._extra[k] = nt = threading.Thread(target=self.run, daemon=True, name=t.name)
                nt.start()
        if w.is_alive():
            return revived
        self._revived += 1
        log_error("The cleaning thread had stopped; starting it again (%d)." % self._revived)
        threading.Thread(target=self.run, daemon=True).start()
        return True

    def run(self):
        if self._worker is None or not self._worker.is_alive():
            self._worker = threading.current_thread()       # (the first thread, or the one that replaced a dead first thread)
        while not self._stop_evt.is_set():
            try:
                _, _, job = self.q.get(timeout=0.2)
            except queue.Empty:
                continue
            claimed = True
            try:
                claimed = self._do(job) is not False
            except BaseException as e:          # nothing may kill the worker: the page gets an error message and the next one carries on
                log_error("Cleaning thread: " + traceback.format_exc())
                try:
                    job.error = cc.friendly_error(e)          # v0.37.35: in plain words
                    job.generation, job.done_sig = self.generation, job.want_sig
                    job.done.set()
                except Exception:
                    pass
            finally:
                if claimed:
                    self._finish_claim(job)

    def _do(self, job):
        """Clean one page. v0.37.35 (harden): only as many pages at once as fit in memory (MEMORY_GATE)."""
        if not self._claim(job):                           # another worker is on this very page: it will say when it is done
            return False
        sz = cc.page_size(job.path)
        need = cc.page_gb(sz[0] * sz[1] / 1e6) if sz else cc.page_gb(4.0)
        MEMORY_GATE.take(need, self._stop_evt)
        try:
            return self._do_page(job)
        finally:
            MEMORY_GATE.give(need)

    def _keep(self, job, want):
        """v0.37.52: put the page's pictures aside, so a fix tool on the finished page starts from them. Never in the way: without room (KEPT_GB, KEPT_FREE_GB) or
        on an error nothing is kept, and the page is cleaned again when a tool asks for it, as before."""
        job.kept = None
        try:
            path = self.keep_path(job) if self.keep_path is not None else None
            if path is None:
                return
            data = pack_kept(job)
            with self._klock:
                self._kept = [e for e in self._kept if e[0] is not job and e[1].parent == path.parent]
                while self._kept and sum(e[2] for e in self._kept) + len(data) > KEPT_GB * 2 ** 30:       # the oldest go first
                    old, p_, _n = self._kept.pop(0)
                    old.kept = None
                    p_.unlink(missing_ok=True)
                if shutil.disk_usage(path.parent).free - len(data) < KEPT_FREE_GB * 2 ** 30:
                    path.unlink(missing_ok=True)
                    return
                path.write_bytes(data)
                self._kept.append((job, path, len(data)))
            job.kept = {"path": path, "sig": want, "report": dict(job.base_report), "profile": job.profile_used}
        except FileNotFoundError:
            pass                                               # (v0.37.54: other pages were opened meanwhile: the folder of these is gone, and so is the use of it)
        except Exception:
            log_error("Keeping a page's pictures: " + traceback.format_exc())

    def _from_kept(self, job, gen, want):
        """v0.37.52: a finished page whose pictures were let go of: the ones put aside when it was cleaned, with its hand fixes put back. Nothing is cleaned, so
        the page is exactly as it was, whatever the Settings say now. False: not possible (its steps were changed, it is to be cleaned again, nothing kept)."""
        kept = getattr(job, "kept", None)
        if not kept or kept["sig"] != want or job.state != "saved" or job.resave or job.clean is not None:
            return False
        try:
            rgb, meta = cc.load_rgb(job.path)
            pics, trace = unpack_kept(kept["path"].read_bytes())
        except Exception:
            log_error("A page's kept pictures: " + traceback.format_exc())
            job.kept = None
            return False
        job.orig, job.meta, job._f = cc.to_u8(rgb), meta, rgb
        job.trace, job.profile_used = trace, kept["profile"]
        job.ref, job.keepcol, job.plain, job.base = pics["ref"], pics["keepcol"], pics["plain"], pics["base"]
        job.base_report, job.report, job.error = dict(kept["report"]), dict(kept["report"]), None
        job.spot_box, job.spot_ref, job.peek, job.pre_geom = None, None, False, None
        self._unbake(job)
        self._replay(job)
        job.replay_msg = ""                                    # (nothing new: the page looks as it did)
        job.generation = job.stage_gen = gen
        job.done_sig = want
        return True

    def fetch(self, job):
        """v0.37.53 ('It should not reclean the image from scratch and the fix tools should become active immediately'): bring a finished page's
        pictures back in a thread of its own, so it never waits for the pages being cleaned: the ones put aside when it was cleaned, or else its
        saved file. True: they are there or on their way (job.done says when). False: the page can only be cleaned again."""
        if job.clean is not None and job.done.is_set():
            return True
        if job.state != "saved" or job.conv or job.resave or job.error or job.fetch_failed:
            return False
        files = self.saved_files(job) if self.saved_files is not None else None
        kept = bool(job.kept) and job.kept["sig"] == job.want_sig
        if getattr(job, "raw", False):                         # (v0.37.59: read anew from the original, which is as quick)
            return False
        key = ("fetch", id(job))
        with self._alock:
            if any(j is job for j, _t in self._active.values()):
                return True
            if not kept and files is None:
                return False
            self._active[key] = (job, time.time())
            job.done.clear()
        threading.Thread(target=self._fetch, args=(job, files, key), daemon=True, name="page-fetch").start()
        return True

    def _fetch(self, job, files, key):
        ok = False
        try:
            gen, want = self.generation, job.want_sig
            ok = self._from_kept(job, gen, want) or (files is not None and self._from_saved(job, gen, want, files))
        except Exception:
            log_error("Bringing a finished page back: " + traceback.format_exc())
        finally:
            job.fetch_failed = not ok
            job.done.set()
            self._finish_claim(job, key)

    def _from_saved(self, job, gen, want, files):
        """v0.37.53: nothing was put aside for this page (a very long session): its saved file, as it is, is what the fix tools go on from. Its earlier hand
        fixes are part of that picture (job.baked); when the page is cleaned again they are put back like any other."""
        def read(p):
            with Image.open(p) as im:
                return np.array(im.convert("RGB"))
        base = read(files[0])
        rgb, meta = cc.load_rgb(job.path)
        ref = read(files[1]) if files[1] is not None else None
        if ref is None or ref.shape != base.shape:             # (without the lined-up original: the scan itself, when the page was not trimmed)
            u8 = cc.to_u8(rgb)
            ref = u8 if u8.shape == base.shape else None
        job.orig, job.meta, job._f = cc.to_u8(rgb), meta, rgb
        job.ref, job.keepcol, job.plain, job.pre_tint, job.base = ref, None, None, None, base
        job.trace = job.profile_used = None
        job.base_report = dict(job.report or {})
        job.spot_box, job.spot_ref, job.peek, job.pre_geom, job.history = None, None, False, None, []
        on = [e for e in job.edits if edit_applied(e)]
        job.baked, job.edits = job.baked + on, [e for e in job.edits if not edit_applied(e)]
        job.saved_sig = edit_sig(job)
        job.clean, job.error, job.replay_msg = base, None, ""
        job.generation = job.stage_gen = gen
        job.done_sig = want
        return True

    @staticmethod
    def _unbake(job):
        """The page starts from a picture without its hand fixes again: the ones that were part of it go back on the list, before the later ones."""
        if job.baked:
            job.edits, job.baked = job.baked + job.edits, []

    def _do_page(self, job):
        if True:
            gen = self.generation
            want = job.want_sig
            if job.generation == gen and job.clean is not None and job.done_sig == want:
                job.done.set()
                return
            if self._from_kept(job, gen, want):
                job.done.set()
                return
            job.stages = []
            if getattr(job, "raw", False):
                self._do_raw(job, gen, want)
                return
            try:
                scan = job._f                                  # (v0.37.54: held here: the page may be let go of (Start over) while the sample pages are measured)
                if job.orig is None or scan is None:
                    scan, meta = cc.load_rgb(job.path)
                    job.orig, job.meta = cc.to_u8(scan), meta
                    job._f = scan
                key = self._group.get(job.path)
                got = self._ensure_profile(gen, key)
                opts = job.opts or self.opts
                if job.cover:
                    opts = replace(opts, cover=True)
                prof = (got if key is not None else self.profile) if opts.consistency else None
                holder = {}
                tr = []
                out, rep = cc.clean_array(scan, opts, profile=prof, ref_out=holder, trace=tr,
                                          progress=lambda step, detail="...", _j=job: _j.stages.append((step, detail)))
                cc.trace_close(tr, out)
                job.trace, job.profile_used = tr, prof
                self._profile_note(rep, opts, prof, key)
                job.ref = cc.to_u8(holder["ref"]) if "ref" in holder else None
                job.plain = cc.to_u8(holder["plain"]) if "plain" in holder else None
                job.keepcol = cc.to_u8(holder["keepcol"]) if "keepcol" in holder else None
                job.clean, job.report, job.error = cc.to_u8(out), rep, None
                job.base = job.clean                           # the automatic result (Revert goes back to it)
                job.base_report = dict(rep)
                job.review, job.history, job.spot_box, job.spot_ref, job.peek = rep.get("review"), [], None, None, False
                job.pre_geom = None                            # the pictures above are fresh: no hand trim / rotate has been made on them
                self._keep(job, want)
                job.fetch_failed = job.earlier = False
                self._unbake(job)
                self._replay(job)
                job.generation = gen
                job.done_sig = want
                if self.on_flagged is not None and job.review and job.clean is not None:
                    try:                                       # a test sample must never stop the cleaning
                        self.on_flagged(job, opts, prof)
                    except Exception:
                        log_error("Auto test sample hook: " + traceback.format_exc())
            except Exception as e:
                job.error = cc.friendly_error(e)              # v0.37.35: in plain words
                job.generation = gen          # settled: don't retry until settings change
                job.done_sig = want
                traceback.print_exc()
                log_error("Cleaning %s: %s" % (job.path, traceback.format_exc()))
            job.done.set()

    def _do_raw(self, job, gen, want):
        """v0.37.59 ('Think about auto cleaning or converting as a separate process from the fix tools'): a converted page the fix tools are used on. No
        automatic step runs: its picture is the original, pixel for pixel, with the hand fixes put on it."""
        try:
            scan, meta = cc.load_rgb(job.path)
            scan, cut = cc.drop_footer_banner(scan)                        # v0.37.66: a website's banner is not part of the page
            job.orig, job.meta, job._f = cc.to_u8(scan), meta, scan
            job.ref, job.plain, job.keepcol, job.trace, job.profile_used = job.orig, None, None, None, None
            job.clean = job.base = job.orig
            job.report = {"raw": True, "notes": "", "width": job.orig.shape[1], "height": job.orig.shape[0], "raw_banner": cut}
            job.base_report, job.error, job.review = dict(job.report), None, None
            job.history, job.spot_box, job.spot_ref, job.peek, job.pre_geom, job._ref_img = [], None, None, False, None, None
            job.fetch_failed = job.earlier = False
            self._unbake(job)
            self._replay(job)
            job.stage_gen = gen if not job.edits else job.stage_gen
        except Exception as e:
            job.error = cc.friendly_error(e)
            traceback.print_exc()
            log_error("Opening a converted page %s: %s" % (job.path, traceback.format_exc()))
        job.generation, job.done_sig = gen, want
        job.done.set()

    @staticmethod
    def _replay(job):
        """Put the page's hand edits back on the fresh cleaning, in the order they were made."""
        old, job.edits, job.replay_msg = job.edits, [], ""
        if job.pre_geom is not None:                           # a hand trim / rotate had moved the aligned pictures: back to the first geometry
            for n, v in zip(ALIGNED, job.pre_geom):
                setattr(job, n, v)
            job.pre_geom, job._ref_img = None, None
        job.clean, job.report, job.history, job.pre_tint = job.base, dict(job.base_report or job.report), [], None
        lost, inactive = 0, 0
        for e in old:
            e.pop("skipped", None)
        for e in old:
            snap = None
            if e.get("enabled", True) is False:                    # switched off in the Changes list: kept (with its settings), not applied
                job.edits.append(e)
                inactive += 1
                continue
            try:
                if e.get("kind") in GEOM_KINDS:
                    ee = rs.trim_effective(e, (job.clean.shape[1], job.clean.shape[0])) if e.get("kind") == "trim" else e
                    if ee is None:                                  # the margin leaves nothing to cut: the edit stays, not applied
                        e["skipped"] = True
                        job.edits.append(e)
                        inactive += 1
                        continue
                    g = geometry_job(job, ee)
                    res, snap = ((g[0], g[1]), g[2]) if g else (None, None)
                else:
                    if e.get("kind") == "untint" and not e.get("back") and job.pre_tint is None:
                        job.pre_tint = job.clean
                    res = apply_edit(job.clean, job.ref, job.base, e, {"keepcol": job.keepcol, "pre_tint": job.pre_tint})
            except Exception:
                traceback.print_exc()
                res = None
            if res is None:
                if inactive:                                        # an earlier edit is switched off: this one may only fail because of that, so it is kept, not applied
                    e["skipped"] = True
                    job.edits.append(e)
                    inactive += 1
                    continue
                lost += 1
                continue
            img, delta = res
            job.history.append((job.clean, dict(job.report)) + ((snap,) if snap is not None else ()))
            job.clean = img
            job.report = merge_report(job.report, delta)
            job.edits.append(e)
        if old:
            kept = len(old) - lost - inactive
            job.replay_msg = ("%d hand fix(es) put back on the new cleaning." % kept) + (
                " %d no longer applied (nothing left to fix where they were made, or the original was not available) and were dropped." % lost if lost else "")

    def stop(self):
        self._stop_evt.set()


class Saver(threading.Thread):
    """Writes pages in the background: the working copies of processed pages, and the finished pages when they are finalized (the WebP quality search takes several seconds per page, so the next page is shown
    without waiting for it). Two threads write at once on a computer with the cores for it, so Accept all is not held up by the saves
    once the cleaning is parallel. A page saved twice in a row ends with the newer copy (writes to one file never overlap)."""

    def __init__(self, workers=None):
        super().__init__(daemon=True)
        self.q: "queue.Queue" = queue.Queue()
        self.done, self.errors = [], []
        self.stage_errors = []       # v0.36.71: processed pages whose working copy could not be written
        self.n_workers = workers if workers is not None else (2 if (os.cpu_count() or 1) >= 4 else 1)
        self.quick = queue.Queue()   # v0.37.51: JPG pages only converted to WebP (small files): one quick save each, on most of the cores
        self.n_quick = workers if workers is not None else cc.quick_workers()
        self._lock = threading.Lock()
        self._seq = 0
        self.old_gone, self.old_left = [], []      # v0.36.70: older copies of another file type that were taken away / could not be
        self._page_latest = {}       # page (the file without its ending) -> number of the newest request for it, whatever the type
        self._latest = {}            # file -> number of the newest request for it
        self._file_locks = {}        # page (the file without its ending) -> lock held while it is written
        self._busy = {}              # file -> writes of it that are queued or running (v0.36.43)
        self._eras = {}              # folder key -> the era its sample pages vote for (v0.36.44: the 300 DPI canvas of 'Auto')
        self.result = {}             # v0.36.53: file -> ("ok" | "error", "HH:MM:SS", text) of the newest write that finished (what the page shows as its save status)
        self.now = {}                # v0.36.77: writer thread -> the finished page it is writing now (shown in the Finalize box)
        self.full = set()            # v0.37.35 (harden): folders found on a full disk: later pages for them fail at once (no encoding), until a new Finalize

    def era_of(self, key, paths):
        """The era the pages of one folder agree on (cached: up to 6 scans are read the first time)."""
        with self._lock:
            have = self._eras.get(key)
        if have is None:
            try:
                have = cc.batch_era(paths)
            except Exception:
                have = {"era": None, "share": 0.0, "n": 0}
            with self._lock:
                self._eras[key] = have
        return have

    def submit(self, dst, arr, meta, quality, label, canvas=None, record=None, copy_from=None, src=None, stage=False, load=None):
        """`stage` (v0.36.71): keep a processed page (`dst` is its working copy, nothing goes to the output folder). `load`: read the picture when its turn comes, from this working copy
        or, with "original", from `src` (a whole book can then be queued without holding it in memory). `src` (v0.36.70): the original page; given, its older copies of another file type are taken away once this one is written. `copy_from` (v0.36.69): write a byte copy of this file instead of encoding `arr` (a page that is only converted and already has the wanted type)."""
        with self._lock:
            if not self._busy:                     # v0.37.35: a new round of saving: try a disk that was full again
                self.full.clear()
            self._seq += 1
            seq = self._seq
            self._latest[str(dst)] = self._page_latest[os.path.splitext(str(dst))[0]] = seq
            self._busy[str(dst)] = self._busy.get(str(dst), 0) + 1
        fast = (load == "original" and copy_from is None and not canvas and quality <= 0 and str(dst).lower().endswith(".webp") and cc.is_jpeg(src))
        (self.quick if fast else self.q).put((dst, arr, meta, quality, label, seq, canvas, record, copy_from, src, stage, load))

    def drop_old(self, src, dst):
        """Take away the page's older copies of another file type (v0.36.70), and keep count for the summary."""
        gone, left = cc.remove_old_copies(src, dst)
        self.old_gone += gone
        self.old_left += [str(Path(dst).with_name(n)) for n in left]

    def _note(self, dst, kind, text):
        """Remember the result of the newest write of a file (v0.36.53). Never raises: a status note must not stop the saver."""
        try:
            import time as _t
            with self._lock:
                self.result[str(dst)] = (kind, _t.strftime("%H:%M:%S"), text)
        except Exception:
            pass

    def pending(self):
        return self.q.unfinished_tasks + self.quick.unfinished_tasks

    def writing(self):
        """v0.36.77: the finished pages being written right now."""
        with self._lock:
            return sorted(self.now.values(), key=cc.natural_key)

    def busy_for(self, dst):
        """True while a write of THIS file is queued or running (v0.36.43: a page's saved copy was treated as 'not there' while ANY page was
        being saved, so paging back through finished pages during a save cleaned them all again)."""
        with self._lock:
            return self._busy.get(str(dst), 0) > 0

    def start(self):
        super().start()
        for _i in range(max(0, self.n_workers - 1)):
            threading.Thread(target=self.run, daemon=True, name="saver-%d" % (_i + 2)).start()
        for _i in range(self.n_quick):
            threading.Thread(target=self.run, args=(self.quick,), daemon=True, name="quick-saver-%d" % (_i + 1)).start()

    def run(self, line=None):
        line = self.q if line is None else line
        while True:
            dst, arr, meta, quality, label, seq, canvas, record, copy_from, src, stage, load = line.get()
            try:
                with self._lock:
                    flock = self._file_locks.setdefault(os.path.splitext(str(dst))[0], threading.Lock())
                with flock:
                    if self._latest.get(str(dst)) != seq:
                        if not stage:
                            self.done.append((label, "replaced by a newer save"))   # a later request for the same file will write it
                        continue
                    if not stage and str(dst.parent) in self.full:
                        raise OSError(28, "No space left on device (found when an earlier page of this folder was written)")
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    if stage:
                        self._note(dst, "ok", cc.write_working(arr, dst))
                        continue
                    with self._lock:
                        self.now[threading.get_ident()] = label
                    cut = cc.footer_banner_px(src) if load == "original" and src is not None else 0      # v0.37.66: a converted page loses a website's banner too
                    if cut and line is not self.quick:
                        rgb, meta = cc.load_rgb(src)
                        arr, copy_from = cc.to_u8(rgb)[:-cut], None
                    elif load is not None and line is not self.quick:
                        if load == "original" and copy_from is not None:
                            cc.readable_quick(copy_from)                   # v0.37.20: a page already of the wanted type is copied as it is - only a light check
                            arr = None                                     # that the file is whole first, no decoding of the picture
                        elif load == "original":
                            rgb, meta = cc.load_rgb(src)
                            arr = cc.to_u8(rgb)
                        else:
                            arr = cc.read_working(load)
                    extra = ", website banner cut off (%d px)" % cut if cut else ""
                    if canvas and cc.canvas_choice(canvas.get("choice")) != "off":
                        # v0.36.44: the 300 DPI era canvas is put on the finished page here, as it is written: the page on screen and every fix tool (Undo, Reset page,
                        # Trim / rotate) keep working on the cleaned art itself. A failure leaves the page as it was cleaned (the reason is in canvas["info"]).
                        cons = self.era_of(canvas.get("key"), canvas.get("paths") or []) if cc.canvas_choice(canvas.get("choice")) == "auto" and len(canvas.get("paths") or []) > 1 else None
                        arr, ci = cc.apply_canvas(arr, canvas.get("choice"), canvas.get("report"), cons, cover=bool(canvas.get("cover")))
                        canvas["info"] = ci
                        if ci and not ci.get("skipped"):
                            meta = cc.canvas_meta(meta)
                            extra += ", %s canvas %dx%d" % (ci["era"], ci["canvas"][0], ci["canvas"][1])
                    _msg = (cc.jpeg_to_webp(src, dst, cut) if line is self.quick else
                            cc.copy_page(copy_from, dst) if copy_from is not None else cc.save_image(arr, dst, meta or {}, quality)) + extra
                    self.done.append((label, _msg))
                    self._note(dst, "ok", _msg)
                    if src is not None and self._page_latest.get(os.path.splitext(str(dst))[0]) == seq:      # (an older request must not remove what a newer one wrote)
                        self.drop_old(src, dst)
                    if record is not None:                          # v0.36.56: the page's record, beside it; a failure here is a warning, never a failed page
                        try:
                            cc.write_record(dst, record)
                        except Exception as _e:
                            self.done.append((label, "record file not written: %s: %s" % (type(_e).__name__, _e)))
                            try:
                                log_error("record file not written for %s: %s: %s" % (label, type(_e).__name__, _e))
                            except Exception:
                                pass
            except Exception as e:
                if isinstance(e, OSError) and getattr(e, "errno", None) == 28:
                    self.full.add(str(Path(dst).parent))
                (self.stage_errors if stage else self.errors).append((label, cc.friendly_error(e)))     # v0.37.35: in plain words
                self._note(dst, "error", cc.friendly_error(e))
                if not (isinstance(e, OSError) and getattr(e, "errno", None) == 28):
                    traceback.print_exc()
            finally:
                with self._lock:
                    self.now.pop(threading.get_ident(), None)
                    n_ = self._busy.get(str(dst), 0) - 1
                    if n_ > 0:
                        self._busy[str(dst)] = n_
                    else:
                        self._busy.pop(str(dst), None)
                line.task_done()


# --------------------------------------------------------------------------- #
# Zoom / pan image pane
# --------------------------------------------------------------------------- #
def shift_held(e):
    """Shift was down during this mouse event."""
    s = getattr(e, "state", 0)
    return isinstance(s, int) and bool(s & 0x0001)

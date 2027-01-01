# ComicPageCleaner - working notes for Claude

Python (OpenCV, Pillow, numpy, tkinter) tool that cleans scanned comic pages. Command line: `comic_cleaner.py`
(puts the program together) and its parts in `cleaning/` (v0.37.71; the list and the order are in `cleaning/__init__.py`). Window: `comic_cleaner_gui.py`
(starts it) and its parts in `window/` (v0.37.69; the list and the order are in `window/__init__.py`). Hand-edit session: `restoration_session.py`. Windows exe is built by `.github/workflows` / `build_windows.bat` (pyinstaller).

## Rules that always apply
- Every iteration bumps `__version__` in `cleaning/basics.py` and adds an entry at the TOP of `CHANGELOG.txt` (ASCII, LF line endings) plus one
  "Version x.y.z note:" line at the top of that list in `README.txt`. `build_windows.bat` stays CRLF.
- Edit the existing files; do not add new source files unless asked.
- The user guide is `docs/USER-GUIDE.md` (v0.37.79). When a button, tool or key changes, change it there too. Its pictures show a comic drawn for the guide; never put a scan of a real comic there.
- The window is in parts (the person asked for this split). A part only imports from the parts before it in `PARTS`. The code of a part starts at the line
  `# ==== the code ====`; `gui_source()` in `edge_tools_tests.py` joins the parts from there, and the tests read and break that joined text. A new method of the
  main window goes in the `app_` file it fits. A new name from another part has to be added to the import at the top (`v165_...` notices when it is missing).
- The cleaning is in parts the same way (`cleaning/`): imports from earlier parts only, `clean_array` stays whole in `clean_page.py`; `program_text()` in `golden_tests.py` joins
  them for the tests and the golden check, and `v167_...` looks at the real files. `comic_cleaner.X = value` sets X in every part that uses it (needed in tests).
- GitHub runs the tests once per version, on its pull request (v0.37.77), not again on main: merge only after that run is green (about 30 minutes). Nothing forces this.
- Before starting: look at the open pull requests and all branches on GitHub, not only main, and at the newest folder in `H:\My Apps\ComicPageCleaner`.
- The person wants short "what I am doing" status messages during long work, and short final messages. Tell them honestly what is not covered (limits).

## Standing workflow for a change
1. Reproduce the problem on a real page. 2. Find the root cause. 3. Fix it without breaking tests or the golden set (golden must show 0 pages changed beyond limits).
4. Add tests, and prove each with a mutant check (`mutant(...)` in `edge_tools_tests.py` runs a broken copy of the code; a test that still passes on it tests nothing).
5. CHANGELOG entry (what was wrong / fix / what is NOT changed / LIMITS / tests / results) and README note.
6. Run all checks (below). 7. Build a zip of the folder and hand it over.

## Checks
- `python lint.py`-style syntax/lint check (not in repo; `python -m pyflakes` or `python -m py_compile` works).
- `python session_tests.py`, `python edge_tools_tests.py` (run from this folder: real-page tests read `regress_pages/` next to the file), `python tools_tests.py`,
  `python cover_tests.py`, `python fuzz_tools.py`, `python comic_cleaner_gui.py --window-check` (real window, needs a display).
- Golden check (v0.37.32): pages whose code did not change since they last passed are not cleaned again (golden/expected/<id>.uses.json); `--all` cleans all.
- Golden set (v0.37.24, the person's choice: 'Limit golden tests. I can do them on the pc'): do NOT run the golden set here by default; the person runs it on their PC. At most check a few named pages with `--only <ids>` when a change touches the cleaning and a page needs a look. Older note: the QUICK set is `python golden_tests.py --quick --jobs 1` (26 pages, about 8 minutes);
  run ALL pages, `python golden_tests.py --jobs 1` (80 pages, about 25-35 minutes; --jobs 2 can run out of memory on the big scans), once before a version goes to GitHub. Rebuilt in 0.36.76 from 80 of the person's own pages
  (H:\Processing) and accepted at 0.36.75 with their OK (the 8 Shadow inside pages re-accepted at 0.36.76); never run `--accept` unless the person says so.

## Test pages are NOT in git
`golden/inputs/`, `golden/expected/` and `regress_pages/*/original.*` are scans of real comics (not ours to publish) and are git-ignored. They are in
ComicPageCleaner_test_pages_PRIVATE.zip (rebuilt in 0.36.78 with the three goldenage_ regress pages; the person keeps it, unzip into the project folder). Without them the golden check prints SKIPPED and real-page tests print "skipped";
that is not a pass. Never commit them or push them to a public repo.

## Facts worth knowing
- Results must be repeatable: `cv2.setRNGSeed(0)` at the top of `clean_array` (outer call only) - do not remove or move it (see CHANGELOG 0.36.51).
- `Options.page_kind` overrides what the page is taken for (auto, paper, full_bleed, printed_ground, digital, modern); detections still run for auto and modern.
- Review flags: `review_reason`, `book_outliers` (0.36.52, compares pages of one folder). A flag is a hint; it never changes a page.
- Window flow (0.36.71): opening runs nothing; Process keeps cleaned pages in a temporary folder (`job.state == "saved"` means processed, `_dst` is that working copy, `_dst_o` the original lined up with it for the 0.36.73 slider); only Finalize writes to the
  output folder (`_out`, `job.final`) and it overwrites files there. The command line skips existing outputs unless `--overwrite`.
- Network access for installs may be off in a session; use what is installed.

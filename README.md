# Comic Page Cleaner

A Windows program that cleans up scanned comic pages. It fixes yellowed paper, stains, faded color, gray blacks, crooked scans and weak lettering, and lets you repair the rest by hand.

Your original scans are never changed. Cleaned pages are saved in a separate folder.

![A page before and after cleaning](docs/images/before-after.webp)

## Download

1. Open the [latest release](https://github.com/Hirkos97/Comicbook-Cleaner/releases/latest).
2. Download **ComicPageCleaner-Setup.exe** and run it. It works on 64-bit Windows 10 and 11 and doesn't need administrator rights.
3. If Windows says "Windows protected your PC", click **More info**, then **Run anyway**.

To update, close the program and run the newer setup file. Your settings are kept.

## Clean your first comic

1. Click **Open folder** and choose a folder of pages, or click **Add images** to open a `.cbz` or single pages.
2. Click **Clean all**. Each page is cleaned and saved, and appears under **COMPLETED**.
3. Look at the pages under **NEEDS REVIEW**. The program wasn't sure about these. Press **Enter** if a page looks right, or fix it first.

Your pages are in a folder named `Cleaned`, next to the originals. You can choose another place in **Settings**.

![The program window](docs/images/window.webp)

## What it can do

- **Clean automatically:** paper color, stains, faded color, blacks, lettering, straightening and dark scan edges.
- **Show every step:** untick a step you don't like, or make it weaker or stronger, for one page.
- **Repair by hand:** stains, spots, tears, tape, pen marks, color and lettering, all with Undo.
- **Work through a whole book:** pages are matched to each other, and a fix can be repeated on similar pages.
- **Convert only:** change the file type of pages that are already clean.
- **Save as** WebP, PNG, JPG or the original file type. A comic opened as a `.cbz` is saved as a `.cbz` too.

## More help

- **[User guide](docs/USER-GUIDE.md):** every part of the window, all the tools and keys, and what to do when a page comes out wrong.
- **[CHANGELOG.txt](CHANGELOG.txt):** what changed in each version.
- **[README.txt](README.txt):** detailed notes on single features and the command line.

## For developers

The program is written in Python, with OpenCV, NumPy, Pillow and tkinter.

```
python -m pip install -r requirements.txt
python comic_cleaner_gui.py                          # the window
python comic_cleaner.py "Issue 01" -o "D:\Cleaned"   # without the window
```

| Where | What |
|---|---|
| `cleaning/` | the cleaning, in parts; `comic_cleaner.py` puts them together |
| `window/` | the window, in parts; `comic_cleaner_gui.py` starts it |
| `restoration_session.py` | remembers the hand fixes of a page |
| `*_tests.py`, `fuzz_tools.py` | the tests, which GitHub runs on each pull request |
| `build_windows.bat` | builds the `.exe` on Windows |
| `installer/` | the setup program |

[CLAUDE.md](CLAUDE.md) holds the working rules for changes. The scans used for some tests belong to their publishers, so they aren't in this project, and those tests are skipped without them.

The comic in the pictures, *The Lamplighters of Pier Nine*, was drawn for this guide.

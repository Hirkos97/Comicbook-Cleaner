Comic Page Cleaner
==================

VERSION: see CHANGELOG.txt. The number is in the window title, the exe name and each report.

TO GET THE WINDOWS PROGRAM (ComicPageCleaner-v<version>.exe, 64-bit)
  1. Unzip this folder on a 64-bit Windows 10/11 PC.
  2. Double-click  build_windows.bat
     (If Python is missing it installs it for you, then asks you to run the file once more.)
  3. When it finishes, your program is at  dist\ComicPageCleaner-v<version>.exe
     Copy that single file anywhere; it needs nothing else installed.

  No Windows PC handy for building? Push this folder to a GitHub repository and run
  the "Build Windows exe" action (Actions tab); it produces ComicPageCleaner-v<version>.exe as a download.

USING IT
  - The app opens empty: choose Open folder... or Add images... when you are ready.
  - Open folder(s)...  loads one folder of pages, or several at once (Ctrl + click them, or add all the sub-folders of a parent
    folder; each folder is cleaned as its own comic).   Add images...  lets you pick any files (Ctrl/Shift).
  - Opening pages runs nothing. Tick "Convert only" (under the picture) on the pages that should only change their file type ("Convert all" in the ... menu ticks every page).
  - Process images  cleans the pages that wait and are not ticked ("Clean this page" does one). Nothing is saved: you see ORIGINAL and
    CLEANED side by side, and can check and fix the pages. The word under each thumbnail says where a page stands: Waiting, Cleaned, Check, Convert, Saved.
  - Finalize images  saves: the cleaned pages, and the originals of the ticked pages, in the "Save as" file type. It is the only button that saves.
    Pages that were neither processed nor ticked are converted without cleaning, after a question. "Finalize when done" saves by itself after Process images.
  - Picking several pages: in the thumbnail strip, Ctrl + click adds or takes off a page and Shift + click picks a range (Ctrl + A: all pages,
    Esc: none). Convert only and "Clean selected" then act on all the picked pages.
  - Enter = looks good, next page (it does not save).  Every page opens fitted to the window. Zoom: click a spot on the picture to zoom in on it
    (click again to go closer), right-click to zoom out, mouse wheel zooms about the cursor, + / - step in and out, F or
    zooming all the way out returns to the whole page. Drag pans. (There are no Fit / 100% buttons any more.)
  - Left / Right arrows (or the Back / Next buttons) step through the pages. Fixes you make on a page are kept
    when you leave it; after Finalize you can still change a page and click Finalize again (only changed pages are written).
  - The Page assistant (Changes button) lists what was changed on the page you are viewing, with tick boxes to leave changes out.
  The program opens maximised; F11 toggles full screen.
  - Auto lighting (Settings): evens out shadows and scanner fall-off, restores faded blacks, and lifts or lowers
    the midtones only if a page is clearly too dark or too bright. Set 'Lighting strength' or untick it to adjust.
  - Consistency across pages (Settings: 'Match pages to each other'): before cleaning a batch, a few evenly spaced
    pages are measured. Every page is then brought to the same paper colour and black point, and stains / toning
    that run across a page (a brown band down one edge, a tan margin) are levelled out. Only paper areas are
    measured; the artwork and lettering are never repainted. If a page's paper is very different from the rest
    (different book, different scan), it is corrected on its own and the report says so. CLI: --no-consistency.
  - Stains on printed colour (Settings: 'Remove stains on printed colour'): where paper staining reaches into the
    artwork (e.g. brown water in a panel), the tint is removed by matching the colour to the SAME ink elsewhere on
    the page. It only removes a brown tint, never changes shapes, words or hues, and does nothing on pages whose
    paper is evenly yellowed. CLI: --no-ink-fix.
  - Pages that need a second look are marked CHECK THIS PAGE. If a stain is still there: click "Fix a stain" (or
    press X), then simply drag a box round the stain on the CLEANED view. The tool finds a clean sample of the same
    colour next to it and fixes the stain at once. If the colour comes out wrong, click a spot that has the correct
    colour and it redoes the fix with that. Drag more boxes for more stains; press X again to stop (dragging pans
    the view again; the right mouse button pans at any time). Z undoes the fix, V shows the page as it was before
    the fix. Nothing is saved until you click Finalize images.
  - Your originals are never changed. Cleaned pages are saved as WebP in a sub-folder named after the
    original folder:   <output location>\<original folder name>\page.webp
  - Output location: choose it any time in
    Settings > 'Save cleaned pages in'. It is remembered. If left empty, a 'Cleaned' folder is created
    next to your originals (e.g.  D:\Comics\Issue 01  ->  D:\Comics\Cleaned\Issue 01).

COMMAND LINE (optional)
  python comic_cleaner.py "Issue 01" --compare
  python comic_cleaner.py --set-output-root "D:\Restored Comics"     (remember the output location)


Straightening (v0.10.0)
-----------------------
Skewed scans are rotated upright. By default the whole page is kept: the canvas grows slightly and the corner
wedges are filled by continuing the page's own edge colour (no art is invented). Change this in Settings >
"After straightening" or with --edges crop|same|pad.

Slide-mount edges (v0.10.1)
---------------------------
Scans of slides often show black wedges at the page corners/sides. They are replaced with the page's own paper
margin so the border is even. Turn off in Settings or with --no-frame-fix.

Printed tints (v0.10.2)
-----------------------
Pale printed colours (cream caption boxes, pale skies) are kept as printed colour and are not whitened as if they
were stained paper. Real stains (darker and yellower than the paper beside them) are still removed.

Thin blobby lettering (v0.11.0)
-------------------------------
If small lettering looks thick or filled in, raise Settings > "Thin blobby lettering" (about 0.4) or run with
--thin-text 0.4. It is off by default. It cannot add detail that is missing from the scan; it only removes the
extra weight. Check each page in the preview; 0.7 and above can make thin strokes look faint.

Page assistant (v0.36.46: the Changes list)
------------------------
The Page assistant opens in its own pop-up window (the "Changes (active/total)..." button; it remembers its size and position). It
follows the page on screen. The old Gentle / Normal / Strong slide is gone: every operation now has its own row instead.
* Upper half - what is being changed on this page and its status, updated live while the page is cleaned.
* Lower half - the CHANGES LIST, one row per operation, in this order: Crop / Trim, Paper Tone, Stain & Foxing, Balloon & Box Fill,
  Halftone Dots, Color & Fade, Tint & Highlights, Shadow Depth, Spot Color, Ink & Lettering. A row shows a tick box, its name and a
  value badge (50%, +10px, "2 boxes" or "No box"). A row is listed when the cleaner used it on this page, when you made a box for it, or when
  you clicked its toolbar icon.
  - TICK BOX: switches the operation off / on for this page only. Nothing is deleted: the boxes you drew and the values you tuned stay,
    and come back when you tick it again. Boxes (hand fixes) are rebuilt at once; a cleaner setting cleans the page again after a short
    wait ("Cleaning again with your choice...", the controls are locked until it is done) - several clicks are one pass.
  - CLICK a row to select it. Then the "-" / "+" stepper under the list, the mouse wheel over its value, or Shift+click (more) / Ctrl+click
    (less) on the row change it in steps of 10%. "Default" puts it back. Crop / Trim steps in 10 px (the margin left around the cut).
  - 0% = off. The row's default % (shown as the badge on an untouched page) is EXACTLY what the page gets today, bit for bit.
    100% = the strongest setting that was checked safe (the 32 golden pages and the 4 regression scans were run at it; the safety
    check never tripped). Default % per row: Paper Tone 50, Stain & Foxing 40, Balloon & Box Fill 50, Halftone Dots 20, Color & Fade 50,
    Tint & Highlights 40, Shadow Depth 40, Spot Color 50, Ink & Lettering 45.
  - Paper Tone, Tint & Highlights, Shadow Depth, Balloon & Box Fill and Halftone Dots have no stronger safe setting: their "+" is greyed
    out at the default (badge "... max") instead of pretending the default is 100%. Paper Tone at its default already is the full
    cream target (no new colour was added).
  - A row with several boxes (the box tools can be used many times per page) lists them under the row, each with its own tick box and,
    for the colour boxes, its own strength. Tuning goes to the selected box; with none selected, to the row's cleaner setting if it has one;
    otherwise to the most recent colour box (nothing is changed, and the status line says why, when there is none).
  - "Other automatic steps" (collapsed): the 20 automatic on / off steps and 4 optional extras. Reduce noise, Sharpen / deblur and Auto
    lighting also have a percent (100% = the old Strong strength: 1.5, 1.5, 1.3).
  - "Reset to recommended" puts every row back to its default and switches every box on again.
* Toolbar: clicking a tool's icon selects its row, adds it when it is not listed yet, or switches it back on when it was ticked off.
  The mouse wheel over an icon (or Shift+click = more, Ctrl+click = less) tunes that row without switching the tool. Remove specks (D),
  Repair tear (B) and Revert (R) have no row yet. Row of each icon: X Fix stain and G Tape = Stain & Foxing; T Clean text = Balloon & Box Fill;
  W Redraw = Ink & Lettering; C Strengthen and E Recover = Color & Fade; N Keep colour and P Set true black = Shadow Depth; H White dots = Halftone
  Dots; M Trim = Crop / Trim.

Process images, then Finalize images (v0.36.71)
-----------------------------------------------
Process images cleans every waiting page with ITS OWN settings (the ticked changes and tuned values you set for that page; other pages use the automatic
recommendation). The button turns into "Stop processing" while it runs. Processed pages are kept as exact copies in a temporary folder until you click
Finalize images. If you close the program, click Start over or open other pages before that, it warns you: cleaned pages that are not finalized are lost
(hand fixes are remembered). Pages the cleaner flagged for a check are outlined in red, with "Check" under them, until you have looked at them (Enter).
After Finalize a summary says what was saved, and the before / after sheet of all pages opens once no flagged page is left; the ... menu at the bottom right or the A key brings it back any time.
At the bottom of that sheet it asks "Are you done with these images?" (v0.36.31). "Yes, I'm done - clear them" clears the deck (the loaded pages,
the strip and the hand edits made to them) so you can open the next folder or add new images; your cleaned pages stay saved, your originals are
never touched and your Settings are kept. If a page still has changes that were never saved you are asked once more before anything is cleared.
"No, keep editing" leaves everything open: click a page in the strip, or in the sheet, to carry on; the before / after sheet (A) asks again when you are
finished. Clicking a page in the sheet counts as "No". Closing the sheet that popped up after a batch with the X asks the same question in a message box.

Look: the interface is black with white text; the original / cleaned views sit on light grey so black borders show up. (Windows' own file-chooser and message boxes keep the system style.)

Window helpers (v0.30.0)
Thumbnail strip (bottom): click any page. Split (S): original | cleaned with a draggable handle. Before / after sheet (A, or the ... menu): before/after
sheet of the processed pages. Hand edits are kept between sessions until the page is finalized.

Newsstand colour (v0.34.0)
A cleaning step, on by default: printed colour close to one of the 125 Golden / Silver Age comic inks (yellow / red / blue at 0, 25,
50, 75 and 100 %) is moved toward it, judged from the original scan with its paper made white (ink keeps half the paper's tint). Halftone stays halftone, paper, black ink
and linework are not touched, odd colours far from any ink are left alone. Untick "Newsstand colour" in the Changes list to
leave it out for a page. Strengthen colour / Recover faded colour remain as manual tools for single areas.

Black from lettering, deep black ink and richer colour (v0.35.0 / v0.35.1)
Lettering and the black outlines of word balloons are always black ink, so the page's black point is set from them ("Black from lettering"):
printed colour is deepened by the amount the scan lifted its blacks, the same on every page. Measured before the lettering step (which darkens
faint letters). Small, soft lettering is not used, but the thicker balloon outlines still are; a page with neither is left alone.
Two cleaning steps, on by default. "Deep black ink" turns large areas of faded navy / grey black (musical notes, shadows, black
hair) into a deep neutral black; thin lines and lettering keep their weight, coloured darks and light areas are untouched.
"Enrich printed colour" now starts at 0.7 and deepens as well as strengthens colour, so colours look new rather than washed out. Untick either in the Changes list
for a page, or use Enrich colour... to change the level (Off keeps it off).

Damaged page sides (v0.36.2)
Part of the "Page edge" step. A torn, shaded or hinge / staple strip along a side of the page, or a sliver of scanner bed, is not part of
the printed page; left in, it turned into black or rust lines. On the finished page, the strip along each side that differs from the blank
paper just inside it is rebuilt as plain paper in one straight cut (the Changes list shows "damaged edge rebuilt as paper (left 84 px ...)").
Art, lettering, coloured print and anything deeper than that strip are never changed, and covers are skipped. Untick "Page edge" for a page to
keep the original sides; the original scan itself is never changed.

Test sample (v0.36.1)
"Test sample..." (bottom bar) saves the page on screen as one zip in a _test_samples folder beside your output: the original scan, the
cleaned page, a before / after picture, the report, your settings, the Changes list and a note you type about what looks wrong.
Only file names are stored. Send that zip to have the page looked at. Clean ORIGINAL scans, not already cleaned pages (a second pass
deepens colour again).
Since v0.36.17 the zip also holds a DEBUG LOG of how that page was cleaned: steps.jpg (the page after every step, with a picture below
each showing where that step changed it - bright = changed - and the share of the page it changed), trace.json (the same as numbers:
share changed, where on a 4x4 grid, the average colour move, seconds per step), profile.json (the paper / black the page was matched
to in its batch) and, in info.json, the problems you ticked and whether you marked the page as "came out RIGHT". Tick "This page came
out RIGHT" on pages that are good: they are kept as examples so a fix for one page can be checked against them. The log is recorded
while each page is cleaned (it costs well under a second a page) and kept only while the page is loaded.

Keep colour (v0.36.0)
Droplet+ring icon (N), in the Colour group. If Deep black ink turned a dark colour (a navy jacket) black, turn it on and drag a box
round it on the CLEANED view: inside the box the page shows the colour it had before Deep black ink (the page's black point and
Enrich colour stay). Z undoes, V compares. Batch: the page's black ink is measured on the sample pages and shared, so pages with no
readable lettering or balloons use the batch's black.

Recover faded colour (v0.33.11)
Droplet+plus icon (E), in the Colour group. A Recover strength slider (Subtle to Strong) appears beside the tools while it is on. Where a panel or area looks washed out, turn it on and drag a box round it on the
CLEANED view. The colour inside is raised toward how rich the same colour is in the rest of the page (never more than double
what is there, never past a fixed ceiling); lightness is not changed, and paper, highlights, black ink, linework and areas
that had no colour in the original are left alone. Nothing outside the box changes. Unlike Strengthen colour (which only
brings back what the cleaning removed, never past the original), this can make colour richer than the original scan showed, so
it is manual and previewed: Z undoes, V compares, the Changes list can remove it. It needs the aligned original and says so
when that is not available (a page that is still cleaning, or one opened again, is cleaned first).

Hand fixes survive re-cleaning (v0.28.0)
Changing a page's strength or steps cleans it again and puts your hand fixes back on the result.

Redraw lettering (v0.27.0)
Pen+A icon (W). Clean the caption first (T), then turn Redraw on, drag a box round the whole caption and type its words, one
line per line. Matching lines stay as scanned; a line with missing letters is redrawn using the letter shapes of the same
page. It cannot draw a letter the page has no example of (it tells you which). Check the result against what you know the
page said; the report lists every redrawn line.

Hand-fix tools (v0.25.0)
Three more icon buttons: droplet+arrow = Strengthen colour (C), dots+broom = Remove specks (D), bandage = Repair tear /
crease (B). Strengthen colour and Remove specks: drag a box on the CLEANED view. Repair: paint along the tear or crease.
Repairs only continue the colours and lines around the damage; they never draw new art or change wording. Z undoes.

Hand-fix tools (v0.24.0)
------------------------
Three icon buttons under the images: picture+broom = Fix stain on art (X), T+broom = Clean text box (T), undo arrow =
Revert (R). Revert: drag a box; hand fixes inside it are undone (back to the automatic cleaning); if there are none,
the original scan shows again there. Z undoes the last action.

Clean text box (v0.23.0; also sharpens soft/faint letters since v0.26.0)
------------------------
Smudged or ghosted caption? Turn on Clean text box (T) and drag a box round it on the CLEANED view. Stains and
show-through behind the lettering are lifted to paper white; the lettering is not changed. Z undoes.

Reviewing flagged pages (v0.22.0)
---------------------------------
When a batch ends you are offered a review of just the pages the cleaner flagged. Pages with no issues are hidden;
Back / Next / First / Last move only between flagged pages. The reason and a suggested fix appear in "Changes made to
this page", with the likely steps outlined in orange. Save or skip a page to remove it from the list. "Flagged" (the All pages | Flagged switch)
in the bottom bar turns this view on or off.

Edge stains vs interior stains (v0.20.0)
----------------------------------------
Stain that starts within 1.4 in of a page edge and bleeds in is removed automatically, even over art. A stain that
starts further in is left for you: use Fix stain on art (X). Page width is assumed to be 6.625 in to convert inches.

Switching steps off for one page (v0.19.0)
------------------------------------------
Lower half of the assistant panel: click a row (or press its number: 1-9 in the Changes window, 1-9 on the main window) to switch that step off or on for this page only. An
orange dot shows what you changed; "Reset to recommended" undoes it. Hover a row to read what the step does.

Marking hard cases (v0.18.0)
----------------------------
Blank paper is cleaned automatically. Where a stain is heavy and overlaps art, or cleaning changed the art, mark it
on the CLEANED view:
  Fix stain on art (X)  drag a box round the stain; the clean colour is found automatically (click a correct spot to
                        change it).
  Keep as is (K)        drag a box round art that cleaning lightened or changed; the original shows again inside it.
Z undoes the last mark, V compares before/after.

Colour strength (v0.17.0)
-------------------------
If cleaning fades a printed colour (skin, sky), the lost colour is added back in the original's hue, never beyond what
the original showed. Switch it off per page in the assistant, in Settings, or with --no-colour-restore.

Readable lettering (v0.14.0)
----------------------------
The tool finds the lettering on each page and checks three things, fixing only what needs it, and only inside the
lettering: blurred letters are sharpened; letters that have bled / filled in are thinned; letters that are too faint
(e.g. brown-grey ink) are darkened toward black. The Page assistant shows which of these happened. Untick
"Make lettering readable" there to leave it out of a page, or use --no-lettering on the command line.


Covers (v0.31.4)
----------------
The first page is always treated as the cover. Each of its four edges is trimmed on its own, by the same rules: a pale paper
strip, a thin line or dark scanner edging in front of the artwork is cut off, stopping just short of the art (up to 8% of the page
per side). A crisp line hugging the artwork is a printed border and is kept; art is never cut and no margin is added back. The same
cut is made to the original view so the two stay aligned. A short note names each edge that was trimmed or held back, with the reason
(art/masthead guardrail, max trim cap, border/contrast guardrail) - in the report / log notes, the page's changes ("Cover edges"),
the status line and the end-of-batch summary. On the command line the first file is the cover; --no-cover switches that off.

Match colour (v0.32.0)
----------------------
"Match colour..." compares each cleaned page with its original and lists pages where cleaning has weakened printed colour.
Tick the pages to fix and they are cleaned again with a wider colour reach; pages already saved are saved again.
Colour is only brought back toward what the original showed.

Enrich colour (v0.33.0)
-----------------------
"Enrich colour..." is a colour-only lift (Off / Gentle / Medium / Rich; on at Gentle since v0.35.0) for scans that look duller than the book did
when new. It changes colour strength only - never shapes, words or lighting - and neutrals (paper, black ink) are left alone.
Choose whether it applies to all pages or to the page under review only. Pages the cleaner flagged are judged before the
lift is applied.

Straightening hand-drawn panels (v0.32.3)
-----------------------------------------
If the printed panel borders are slightly crooked on the page, the page is straightened by them as well.

Safety check (v0.36.3): if the full clean differs too much from the original, the program retries without denoise / sharpen, then also without matching the page to the rest of the batch, and only then leaves the page as it was.


Zoom, Full reset, Match colour (this page), Tape smudge, Fill white dots, stronger colour (v0.36.6)
----------------------------------------------------------------------------------------------
ZOOM: no Fit / 100% buttons. Pages open fitted. Click = zoom in on that spot, right-click = zoom out, wheel = zoom about the cursor,
+ / - = one step, F = whole page. Zooming in past the maximum, or out to the page size, goes back to the whole page, so you cannot get stuck.
(With a fix tool on, a click or drag belongs to the tool, as before.)
FULL RESET (beside Undo): takes every hand fix, step tick-box choice and tuned value off this page and puts it back as first cleaned.
Undo (Z) brings it all back. If you had changed settings, the page is cleaned
once more with its defaults (a few seconds).
MATCH COLOUR: "Only the page I'm reviewing" now always previews the page on screen (ORIGINAL / NOW / MATCHED), follows Back / Next and your fixes, and
works even when the page is not in the list of weak pages.
TAPE SMUDGE (Page group, key G): drag a box tightly round a tape smudge. The smudge is found (darker / browner than the colour around it; ink lines
are excluded) and rebuilt tile by tile from the artwork and paper around it, so halftone dots and line work continue through it. A box covering more
than a quarter of the page is refused. To tune it on a picture: python tape_test.py page.png x0 y0 x1 y1 [dL=4 db=2 grow=6 ...]  - it writes a
before | mask | after image; the settings are TAPE_PARAMS in comic_cleaner.py.
FILL WHITE DOTS (Colour group, key H): drag a box; small isolated white specks inside printed colour are filled from the colour around them.
Left alone: highlights and white shapes bigger than 0.65% of the short side, white lettering, dots touching or next to ink, halftone / crowded
areas, and the page margin.
STRENGTHEN and RECOVER colour: both now use the Strength slider (0.5 to 2.5, default 1.5) and make a clear difference; colour is lifted in
steps that never clip (colours already at the limit of what can be printed cannot go further, and the status line says so). Strengthen works
without the original too.
REDRAW LETTERING: checked, it is a working tool (see v0.36.6 in CHANGELOG.txt); a bug that could paint a black block was fixed.
SPEED (v0.36.7): the tape tool takes about 1-3 seconds on a full-size page (it stops after 10 seconds and smooths in what is left); colour tools under one second for a
small box. tools_tests.py and fuzz_tools.py (in this folder) check the tools, including bad input and speed.
Keys: number key 1 now toggles the first Changes row like 2-9 do.

OPENING A FLAGGED SAVED PAGE (v0.36.8): the page you open is cleaned first; the screen shows the step and seconds, or how many pages are ahead of it. Details of any problem are in error.log next to the settings.

SET TRUE BLACK, TRIM / ROTATE (v0.36.9): "Set true black (P)" - click a spot that should be pure black; the page's darks move so it is (paper, highlights and bright
colours are untouched; a spot that is not dark is refused). "Trim / rotate..." (M) - cut a strip off any side (percent of that side), turn 90 degrees, straighten
with a fine angle. Both are undone with Z, taken off by Full reset, and kept when the page is cleaned again. A pale scanner-bed strip along a side is now trimmed
automatically (the paper margin is added back, so the page size is kept).


SET TRUE BLACK, DARK BLUE / PURPLE / BROWN INK (v0.36.11): if the spot you click is clearly coloured (a navy banner that is black in the original), that ink is turned
into neutral black - the connected area of the same hue, as dark or darker than the click. Paper, light colours, other colours and the same colour elsewhere on the page
are untouched. A grey / lifted black is deepened as before. Click inside the solid area (not on its edge); a colour covering over half the page is refused.

Version 0.36.12 notes: cleaning runs several pages at once (it picks the worker count from your CPU cores and free memory),
already-cleaned pages open instantly, "Trim / rotate" now crops the selected area (tick "keep page size" to fill it with
white instead), and pages are flagged for review only when it is questionable that cleaning improved them.

Version 0.36.13 note: a large printed colour background that is lighter than the paper (for example a yellow text panel) keeps its
colour instead of being washed out in patches by the paper correction.

Version 0.36.14 note: Open folder(s)... takes several folders at once; every folder is its own comic (own cover, own page matching).
Version 0.36.15 note: a damaged cover loses the straightened corner wedges and any binding strip (so it is a little smaller), and a thin sliver of scanner bed is filled from the picture beside it. Nothing is invented; colours are unchanged.
Version 0.36.16 note: skin tones and other printed colour that run off the page edge are no longer mistaken for stained paper (they were whitened).
Version 0.36.17 note: Test sample now includes a step-by-step debug log, the batch profile, problem tags and a "came out right" flag.
Version 0.36.33 note: CLEAN, VIVID COVERS ARE LEFT ALONE. A yellow cover with no stains and strong colour came out lemon-yellow, blotchy and too dark, with a brown horse crushed to black. Fixed in three places: a page with no paper is no longer stretched until its yellow reaches white (that clipped the red and turned gold into lemon); with no paper and no black read from the lettering, a dark brown is no longer taken for black ink; and a page that is already richly coloured and has no stain or fading to put right gets only a little colour enrichment (10%). Stained, faded or dull pages are cleaned as before. The cover is a new golden page and the 14 earlier ones come out the same. If you still want a clean page richer, pick a higher "Enrich colour" level; to leave colour alone, set it to 0.
Version 0.37.78 note: COMPLETED shows a converted page as it was saved (a website's black banner that was cut off no longer shows there). The Ink & Order
Toolkit (2.7.1 and later) is told which books are open here, so Finish a book leaves them where they are.
Version 0.37.77 note: GitHub tests each version once, on its pull request, instead of a second time after the merge. The program itself is the same as 0.37.75.
Version 0.37.75 note: Books on pale tan paper (Girls' Love Stories 75): yellows stay clear instead of turning olive, faces and skies come out even, faded
reds are one red. Books on white or yellowed paper are cleaned as before.
Add colour with Texture paints with the printing dots of the spot you pick and nothing else; it no longer copies the art beside it.
Version 0.37.74 note: New look, the same as the Ink & Order Toolkit: yellow, black and red, with comic lettering. Every button is where it was.
Version 0.37.73 note: Colour > Add colour has a "Skin colours" list: 25 skin colours of old and new comics. Choose one and paint with it.
Version 0.37.72 note: Trim / rotate: paper added with a negative number is now always one plain colour, the page's own paper. Colours from the picture no longer run into it.
Version 0.37.71 note: The cleaning program is split into parts, in the folder "cleaning". Nothing changes on screen or in how pages are cleaned. To run or build from the source files, that folder has to be beside comic_cleaner.py.
Version 0.37.70 note: Skin printed in pink dots (old romance comics) no longer turns red; it stays close to the scan. Other pale pink areas, such as a dress or a cloud, are held back a little too. To see it on a page you cleaned before, clean that page again.
Version 0.37.69 note: The program file of the window is split into parts, in the folder "window". Nothing changes on screen or in how pages are cleaned. To run or build from the source files, that folder has to be beside comic_cleaner_gui.py.
Version 0.37.68 note: The program now tells you when your hand edits can't be remembered for later (for example when the drive is full); before, it said nothing. Old code that nothing used is gone. How pages are cleaned is not changed.
Version 0.37.67 note: Remove tint: just drag a box over the tint. The tint that covers most of the box is taken out, down to the page's own paper; skin, hair and other printed colours stay as they are. Two tints: mark twice. You can still choose the colour yourself (Alt + click or its code); empty the Hex box to let the box decide again.
Version 0.37.66 note: Stain takes stained paper all the way back to the page's clean paper and leaves ink, hair and skin alone. Remove tint stops at the page's own cream instead of grey. Convert cuts off a website's black banner at the bottom. Clean all and Convert all leave an issue that is already cleaned or converted alone. To do a finished issue again, open it and press Clean issue or Convert issue: it asks first.
Version 0.37.65 note: Adverts printed in black ink only: the yellow patches and pink show-through on their paper are taken off, by the Stain tool where you mark them and by the cleaning on the whole page. Clean such pages again.
Version 0.37.64 note: On old covers a printed pale green area is no longer half whitened, bare paper is white right up to the spine, and a pale sky beside a whitened box keeps its colour. Clean such covers again.
Version 0.37.63 note: Find damage (F) also suggests stains, tape and folds; you tick what to fix. Remove tint > Similar pages... gives the same to other pages of the book that have the tint. The colours you use in a book are kept in a row in Remove tint and Add colour.
Version 0.37.62 note: With Fill area on, the area a click will work in shows in blue first. Protect an area (in FIX TOOLS): no fix tool changes what you mark; Clear takes it off. Brush: click one end, Shift + click the other for a straight line.
Version 0.37.61 note: Strength (and Contrast / Light, and Colour match after a Fill area click) now changes the fix you just made, until you mark somewhere new. Redo (Ctrl + Y) puts back what Undo took off. Click a fix in the list to see where it is and change its strength with - / +. F opens Find damage; 0 shows the whole page.
Version 0.37.60 note: New tool in the Clean group: Remove tint (R). Alt + click the colour to take out (or type its code), then mark where, or press Apply to whole page. Printed colour clearly stronger than the picked one stays; Put back brings a place back as it was.
Version 0.37.59 note: The fix tools now work on converted pages too (the original as it is, plus your fixes), and a tool does what you point it at instead of saying there is nothing to do. Strength sets how much, Undo takes it back.
Version 0.37.58 note: On old covers bare paper (white letters, balloons) comes out white instead of yellow, and Fix stain makes it white when you mark it.
Version 0.37.57 note: Fix stain works again when you mark on the stain itself (0.37.54 to 0.37.56 hardly did). Slider shows also while a fix tool is on. Return to Queue now really puts the page in QUEUE, with its changes, and it stays there. Fix stain takes the colour you click also for a patch that is too pale (brush or Fill area: Alt + click the colour). Text pages on a yellow tint come out one colour, with black letters.
Version 0.37.56 note: Process remaining images is now called Clean all, to match Convert all. It does the same as before.
Version 0.37.55 note: The Approve button is gone: it did the same as the green Push to Completed under the picture, which (or Enter) is now the one way to say a page is done.
Version 0.37.54 note: The Stain tool works on dark colours and leaves other colours alone; Tape smudge works where several colours meet; Strengthen colour is quicker; small boxes work when you are zoomed in; Undo needs far less memory; Why? names your fix. A half-done book can be carried on when you open it again. Opening another folder while pages are being converted asks first. The computer stays awake during a run.
Version 0.37.53 note: A page opened from COMPLETED is the cleaned page with the fix tools ready; it is not cleaned again. Re-clean (in FIX TOOLS) starts it from the original scan; Undo (Z) brings your fixes back. The Page menu's choices are buttons in FIX TOOLS. Return to Queue and Push to Completed are under the picture. What was done is listed by type of change; steps the page did not need are folded into one line.
Version 0.37.52 note: Clean issue, beside Convert issue when 2 or more issues are open: it cleans and saves the issue on screen only, then goes to the next one. A fix tool on a page from COMPLETED carries on from the page as it is; the page is no longer cleaned again first (Clean this page still starts from the original scan). WebP (small files) is smaller: a cleaned page is saved at quality 85 and checked against the original (many cleaned pages used to be saved without any loss, 4 to 11 MB each). The safety checks of build_windows.bat pass on Windows again.
Version 0.37.51 note: Convert issue / Convert all of JPG pages to WebP (small files) is many times faster: one save a page (a second only when the first differs from the original), on most of the computer's cores. The files are smaller than the JPGs; before, some books came out bigger. The window no longer slows down with a thousand pages open.
Version 0.37.50 note: During Convert issue / Convert all, QUEUE counts every page not written yet (it showed only the 3 or 4 being written), and COMPLETED shows only pages whose file is written. Also while paused, after Stop, and when a page could not be saved.
Version 0.37.49 note: On a page with columns of words, the pale letters at the left and right edge are kept; before, some were wiped as margin dirt or bleached ('go for' came out as 'g  f r'). They stay a little paler than the rest. Clean such a page again from the original scan.
Version 0.37.48 note: After the last page, a click on it in COMPLETED opens it again (it did nothing when it was the last or only page), and Undo fix, Reset page and the tools are greyed until a page is open; before, Z could change the page you had just saved without showing it, and closing the program then said it was not saved. A picture printed to the edges of the page keeps its sides and its top; before, they could be painted over as damage. Clean such a page again from the original scan.
Version 0.37.47 note: REMOVE TYPING. Repair > Typing opens the original scan: drag a box round typing that was put over it, the letters found turn red, Remove fills them in from the page round them. Page > Remove Internet Archive text and logo does an Internet Archive title page in one click. Z undoes both. What was printed under solid letters is a guess, so look at the result; under the see-through logo it is the scan's own.
Version 0.37.46 note: The automatic tests pass on GitHub again, so a release can be published. The program itself is the same as 0.37.45.
Version 0.37.45 note: A website banner with big bold writing along the bottom is cut off whole; before, the cut could stop halfway through the writing and leave the top half on the page.
Version 0.37.44 note: The Page menu now stays beside Resume / Stop during a run, so you can save a test sample without ending it: during a run it pauses first and takes the page in the picture; Resume carries on. The green Push to Completed button is wider, so its words are not cut off. Fixed: a thumbnail in COMPLETED could show another page's picture (the saved files were right).
Version 0.37.43 note: The Settings window no longer opens wider than the screen: its long notes wrap over several lines. Nothing about the cleaning changed.
Version 0.37.42 note: THIS PAGE's buttons now stay in the same place (Approve is where Clean again is, and Page never moves). New Move (H) button over the picture: turn it on to drag and zoom round the page without any tool changing it. Picking a tool turns it off.
Version 0.37.41 note: Page > Find damage (F) looks for pen and pencil marks on the page for you. It shows each one before and after; untick any that are part of the art and click Fix ticked. Each fix can be undone on its own. (Pen and pencil only for now; tape, creases and stains still need a box.)
Version 0.37.40 note: Book recipes. After a book comes out the way you like, use More > Save as book recipe. It saves the settings, file type and page types under the series name (the comic's name without its issue number). The next issue of that series you open starts from them. More > Book recipes lists them and can delete one.
Version 0.37.39 note: You can open .cbz comics (Open files, or a folder that holds .cbz files). Each is cleaned like a folder, and Finalize saves it back as <comic>.cbz in the output folder with its ComicInfo.xml kept. The original .cbz is never written over.
Version 0.37.38 note: Page > Apply to similar pages (Shift+M) now also copies this page's page type, colour enrichment, colour match and whole-page contrast / light to the pages of the book that are the same kind of page. Untick any you don't want; each page can undo it on its own.
Version 0.37.37 note: New tool Repair > Pen / pencil (K): drag a box round handwriting or a scribble on the printed colour (leave a little room round it) and it is filled in from the colour round it. Printed lines and lettering stay. For a mark that touches a black line, or sits in fur or shading, paint over it with the Brush. Sensitivity takes fainter marks.
Version 0.37.36 note: The page belt: the buttons beside the picture say where the page goes. Return to Queue (left) sends it back unsaved; Push to Completed (right, green, Enter) saves it. Either way the next waiting page comes in. Click any page in QUEUE or COMPLETED to bring it in (the Left arrow brings back the last page saved). The fix tools show only what applies to the tool you picked. Under the picture: THIS PAGE and WHOLE BOOK rows, with a Page menu and a More menu (Start over is in More now).
Version 0.37.35 note: Hardening. Broken files are explained in plain words. A page too big for the computer's memory is refused instead of stopping the run. Pages are only written once they are complete, so a crash never leaves a half file. A full disk stops the run with a clear message. Opening another page during Process now pauses it and says so.
Version 0.37.34 note: Two-page spreads stay whole. When the two halves were scanned differently (one half darker or tinted), they are brought together where they meet at the fold.
Version 0.37.33 note: Book match: pages of one book (folder) now all get the same paper. Before, a book could come out with some pages white and some cream. Full-bleed pages, covers and clearly white or clearly yellowed pages are not changed.
Version 0.37.32 note: The golden check (python golden_tests.py) now cleans only the pages that use code that changed since they last passed; the rest are listed as 'same code'. The first run after updating is a full one. python golden_tests.py --all cleans every page.
Version 0.37.31 note: Trim / rotate has 'Apply + similar pages...' (Shift+M later): the same trim goes on the pages of the book that need it, mirrored for facing pages. Why? (Y): click a spot to see which cleaning steps changed it. Save test sample can also keep the page as a golden test page (optional).
Version 0.37.30 note: The website footer banner (Read more FREE comics ...) is now cut whole even when the bottom of its writing is blurred grey by the JPEG.
Version 0.37.29 note: Select with now starts with Move (H): the tool stays chosen but dragging only moves the zoomed picture. Keep colour's Fill area now works: click inside a dark area that turned black and its colour comes back up to its black outline. Trim / rotate takes negative numbers: they add a border of plain paper on that side.
Version 0.37.28 note: NEEDS REVIEW is now under QUEUE on the left (pages one above the other), so the fix tools have the left column's whole height; on a very short window they scroll.
Version 0.37.27 note: Finish remaining images is now Process remaining images. When paused, a page already processed shows the slider. Free-form is replaced by Fill area: click inside an area and the tool works up to the black lines round it (or where the colour changes); the Brush size slider becomes Colour match. Enrich levels: Gentle = the default, Medium = the old Rich, Rich = much deeper.
Version 0.37.26 note: The slider is hidden while Finish remaining images is running (Pause or Stop brings it back); the fix tools card is narrower and taller so the picture sits further left and What was done is wider; the website footer banner is now cut also when its writing runs close to the edge.
Version 0.37.25 note: Bold text (J) in the Letters tools makes faint lettering darker and a little thicker (letters only; Z undoes). Revert is gone (use Undo fix or Reset page). NEEDS REVIEW is one short row, COMPLETED is wider, the picture is smaller and the step list wider.
Version 0.37.24 note: A website's black banner at the foot of a page ('Read more FREE comics on ...') is cut off; a folder that starts at a later page (16.jpg) no longer has that page trimmed like a cover; the side clean-up no longer paints over the art beside a pale sky.
Version 0.37.23 note: New layout - QUEUE on the left, NEEDS REVIEW shows 4 pages, COMPLETED shows the saved pages (arrows page through), the TO DO buttons are under the picture, Slider / Side by side by the page's name; Approve / Clean / Original on a page waiting for your OK; the main window empties after the last page.
Version 0.37.22 note: Fix tools always open (Hide (F) removed); 'Letters' button; the brush outline follows size and strength; the pencil has a Hex colour box (#RRGGBB).
Version 0.37.21 note: After a run, Save & next goes on to the next page in NEEDS REVIEW (it used to stay on the page, saying it was the last page not saved).
Version 0.37.20 note: A Convert only page that already has the 'Save as' file type is copied as it is, without decoding the picture (only a quick check that the file is whole).
Version 0.37.19 note: The Flagged button on NEEDS REVIEW is gone; its title line counts the flagged pages ('6 waiting for your OK - 2 flagged').
Version 0.37.18 note: The page being worked on says Cleaning or Converting under it on TO DO; NEEDS REVIEW is red; moving to another page switches the fix tool off (pick it again).
Version 0.37.17 note: Changing the steps of a saved page no longer cleans it at the first click: make all your choices, then press 'Reprocess (n changes)' (was 'Clean now').
Version 0.37.16 note: During Finish remaining images the slider stays on the last cleaned page (it used to come and go).
Version 0.37.15 note: The belt of cleaned pages waiting for your OK is now called NEEDS REVIEW (was CLEANED).
Version 0.37.14 note: Next and Back beside the picture are greyed while converted pages are being saved (Pause to use them).
Version 0.37.13 note: Converting has Pause and Stop in its save window; while converted pages are being saved you cannot move to other pages (Pause or Stop first).
Version 0.37.12 note: Converted pages come up in the big picture one by one as they are saved; with several issues open, 'Convert issue' and 'Convert all' are both on the TO DO belt.
Version 0.37.11 note: The TO DO and CLEANED belts show two (or three) rows of pages when there is room.
Version 0.37.10 note: COMPLETED counts only pages whose file is written ('N being saved...' under it); converting shows a 'Saving converted pages' window counting up; quitting while pages are written offers 'Wait, then quit'. Also: 'WebP (small files)' is never larger than lossless, and pages with fine colour dots no longer fall back to lossless (typically a third of the lossless size, no visible change).
Version 0.37.9 note: The window check now checks the new (0.37.6) layout.
Version 0.37.8 note: Convert issue saves that issue's pages as originals right away (nothing is cleaned) and goes to the next issue. 'Issues (n)' in the top bar lists the issues open and goes to one.
Version 0.37.7 note: During a run THIS PAGE now says where the page in the big picture stands (being saved, then saved) instead of 'Waiting, not processed'.
Version 0.37.6 note: New layout - FIX TOOLS, TO DO and CLEANED on the left; the picture with THIS PAGE (two lines) under it in the middle; the step list down the right side with COMPLETED beside it. During a run the big picture also shows the last converted page.
Version 0.37.5 note: Opening a page no longer cleans it; only Finish remaining images (or 'Clean this page') cleans. Enter on a waiting page goes to the next page. 'Convert issue' ticks the pages of the folder on screen ('Convert all issues' is in the ... menu). During a run the last cleaned page stays in the big picture, the page being cleaned is first on TO DO marked Processing, and Pause / Stop are under the picture.
Version 0.37.4 note: The 0.37.3 stain rules now act only on inside pages on aged paper, and only on art 20-40% darker than the paper round it: covers, text pages and dark ink are cleaned as in 0.37.2.
Version 0.37.3 note: Removing a stain no longer bleaches the art under it: bits of tan skin or a brown hat are not taken for stained paper (Willie Williams 8 and 13), and a browned margin no longer makes the ink beside it read as another colour (the T of TORANCE, page 27).
Version 0.37.2 note: Fewer counts (each number has one home); a THIS PAGE panel above CLEANED (where the page stands, why it is flagged, the run's Pause / Stop, what the cleaner did, its buttons); every panel in one card look; green = go, blue = selected, red = Stop / flagged; the step list keeps its room when a tool is open.
Version 0.37.1 note: The fix tools sit in one card titled FIX TOOLS, each name lined up with its controls, buttons of one width, longer Strength and Brush size sliders; the tools of the group that is on, and their hint, are inside the card too. In a narrower window each name sits above its controls.
Version 0.37.0 note: The line runs left to right: pages to do on the left, the page in the middle, cleaned pages and the Completed count on the right. The tool buttons sit under the left belt and Select with ... Undo under the right one.
Version 0.36.99 note: 'Convert only' (under the picture) and 'Convert all' (in the ... menu on the TO DO belt) have their old names back; a page not cleaned yet shows one Clean button.
Version 0.36.98 note: Specks and White dots are now one Clean tool, Spots (D or H). A white gap between a black line and its colour now takes the colour.
Version 0.36.97 note: In the step list, a step marked 'not needed on this page' can now be ticked to force it on for that page (untick to let the cleaner decide again).
Version 0.36.96 note: Under the picture, one list of every cleaning step: ticked = done (with what it did), unticked = not done (with why); click a box to take a step off or put it back, and - / + to set its strength.
Version 0.36.95 note: The window is now a construction line: cleaned pages waiting for your OK on the left, the page in the middle with Back / Next beside it, pages to do on the right, and a Completed count at the end; saved pages drop off the line into that count. The details and the fix tools are under it.
Version 0.36.94 note: The bottom row is redone in three groups (MOVE AROUND | THIS PAGE | WHOLE BOOK) under a progress line; Enter (Save & next) always saves the page; rarely used buttons are in the ... menu; while Finish remaining images runs it shows how far it is and about how many minutes are left, with Pause / Resume and Stop.
Version 0.36.93 note: Almost empty pages: a blank endpaper is now whitened (the safety check no longer puts it back), and handwriting on an inscription page is darkened and kept instead of being cleaned away as smudges.
Version 0.36.92 note: The blue button at the bottom right is now Finish remaining images: it saves the Convert only pages first, then cleans and saves every other page not saved yet.
Version 0.36.91 note: Clean all remaining now cleans and saves every page not saved yet, in all open books, straight away (no pages to look at first). Stop processing stops it.
Version 0.36.90 note: For testing only: python golden_tests.py --quick checks 26 of the 80 golden pages (about 9 minutes); all 80 are checked before a version goes to GitHub. The program is unchanged.
Version 0.36.89 note: Faces on aged pages no longer get dark red-brown blotches, and arms, necks and hands are evened to the same skin colour as the face.
Version 0.36.88 note: Next unsaved page now goes on to the next page that is not saved. Clean all remaining needs one click: save the cover and the first two inside pages with Enter, and the rest is cleaned and saved by itself.
Version 0.36.87 note: Fixes the Windows build: a unit test printed a character the Windows console cannot show. The program is unchanged.
Version 0.36.86 note: The pages in the strip along the bottom are about twice as big; the picture above gave back some of the height it got in 0.36.85.
Version 0.36.85 note: The fix tools fold away: click "Fix tools (F)" at the left of the line under the pictures, or press F. Folded, the pictures are bigger; pressing a tool key opens the tools again. The program remembers your choice.
Version 0.36.84 note: Review as you go. Start cleaning saves the Convert only pages first, then cleans one page at a time and shows it; fix it if you like, then Enter saves it to the output folder and goes on (the next page is already being cleaned). Clean all remaining does the rest by itself once the cover and the first two inside pages are saved. Saved pages leave no temporary copies behind.
Version 0.36.83 note: New hand-fix toolbar: six groups (Clean, Repair, Colour, Lettering, Shape, Revert) with their tools in the row underneath; Select with Brush, Box or Free-form (a rough outline: the tool finds what to fix inside it); a Strength and a Brush size control; Colour gets Add colour (the Pencil) and Contrast / light (Q). All keys work as before.
Version 0.36.82 note: Golden Age pages on yellowed paper (and a crooked page that was left tilted is straightened): cream paper instead of white, blacks even across the page, faded ink made denser, skin one even colour per face (ears too) and other colours flat between the lines like a coloring book; white balloons stay white.
Version 0.36.81 note: the bar under the thumbnails is taller with a wide blue handle; click anywhere on it to jump there, and a yellow mark shows where the page on screen is ('Page 4 of 120' above the strip).
Version 0.36.80 note: on a cover, a plain strip at an edge that is not part of the cover (the tan edge of the sheet, the scanner's white or black lid) is cropped even when the cover was scanned a little crooked.
Version 0.36.79 note: the box tools (Fix stain, Remove specks, Tape smudge, Strengthen colour, Recover faded colour, Keep colour, Fill white dots) can be painted with the brush: switch 'Mark with' to Brush (or press Tab) and paint over the area; only the painted pixels change.
Version 0.36.78 note: Golden Age pages on yellowed paper: faces keep their skin tone instead of turning white, pale art (a comet) is no longer turned bright yellow, and page numbers are no longer thinned or removed as dirt.
Version 0.36.77 note: after you click Finalize images, a small box counts the pages as they are saved ("Saving cleaned page 3 of 20", "Converting page 1 of 10") and shows which page is being written. Hide puts it away; the saving goes on.
Version 0.36.76 note: pages printed on clean, neutral white paper (a muted 1980s-90s palette) keep their colours as printed: they are no longer boosted as if faded or darkened by the black point. The golden check now uses 80 of your own pages again.
Version 0.36.75 note: pages in a muted palette: a big pale face (or other art) behind a faint panel border is no longer whitened as 'stained paper', and dark muted colours (purple, brown) keep their colour. The slider view's picture is a quarter narrower, so the panel on the right has more room.
Version 0.36.74 note: PENCIL (I) AND ERASER (O). Alt + click a spot to take its colour, then paint; U switches between a flat colour and Texture (copies the printing dots). The eraser rubs smudges back to the paper colour. Both keep black lines unless you untick 'Leave black lines alone'. [ ] change the brush size; Z undoes.
Version 0.36.73 note: SLIDER VIEW. One large picture: the original left of the yellow handle, the cleaned page right of it; drag it to compare. The report sits beside the steps when the window is wide. "View: Slider / Side by side" in the top bar (or S) switches back to two pictures.
Version 0.36.72 note: PICK SEVERAL PAGES. In the thumbnail strip, Ctrl + click and Shift + click pick pages (Ctrl + A all, Esc none). Convert only and "Process selected" then act on all of them.
Version 0.36.71 note: PROCESS, CHECK, FINALIZE. Opening a folder no longer cleans anything. "Process images" cleans, "Finalize images" saves, and "Convert only" is now a tick box for each page (with "Convert all"). Enter no longer saves, and the Skip and Save original buttons are gone (Convert only does that). See "Process images, then Finalize images".
Version 0.36.70 note: A page that is cleaned or converted again now replaces its older copy in the output folder even when the file type is different (page_01.webp goes once page_01.png is saved). The question before a batch says how many pages this concerns. Originals are never touched. On the command line this needs --overwrite. Start over now also unticks Convert only. Open folder now takes several folders at once on Windows: hold Ctrl and click each one.
Version 0.36.69 note: CONVERT ONLY. Tick "Convert only" in the top bar (or use --convert-only on the command line) to change the file type and nothing else: no cleaning, no straightening, no cropping. Pages are written as the "Save as" type; a page already of that type is copied byte for byte. It is off each time the program starts. Pages go to the usual output folder, where they replace files of the same name.
Version 0.36.68 note: UPDATES AND A SETUP PROGRAM. The window says in the top bar when a newer version is on GitHub (click it for the download page); it needs the shared read-only token in %APPDATA%\Hirkos97\github_token.txt while the repository is private, and stays quiet without it or offline. ComicPageCleaner-Setup.exe installs or updates the program with a Start menu (and optional desktop) shortcut and an uninstall entry, and keeps your settings. The cleaning is not changed.
Version 0.36.58 note: SPEED (2). A rotated page cleans a few per cent faster (the straightened copy of the original is worked out once instead of ten times). Pictures are exactly the same. The profile shows no other safe saving left: every remaining step is under 12% of a page.
Version 0.36.57 note: TEST PAGE. `python comic_cleaner.py SAMPLE.zip --make-regress NAME` turns a test sample (or a page image) into a ready test page in regress_pages/NAME: the original, its settings and why it was kept. Nothing is cleaned.
Version 0.36.56 note: RECORD FILE. Ask for a small <page>.cleaning.json beside each cleaned page (command line: --record; window: Settings, 'Write a record file beside each saved page'). It says which version cleaned the page, with which settings, what was done, and why the page was flagged. Off unless you turn it on.
Version 0.36.55 note: SPEED. A page with specks in its margin now cleans 5 to 15% faster (for example 25 s to 21 s on a 2-core computer); the pictures are exactly the same as before.
Version 0.36.54 note: WINDOW CHECK. To check that the window really works on your screen, run the program with --window-check (python comic_cleaner_gui.py --window-check, or ComicPageCleaner-v0.36.54.exe --window-check). It makes eight test pages, presses the buttons itself, takes screenshots and writes report.txt (PASS / FAIL per step) in ComicPageCleaner_window_check in your home folder. Takes about a minute; do not click in the window meanwhile.
Version 0.36.53 note: START CLEANING DOES EVERY PAGE. When you load a folder, "Start cleaning" now cleans and saves every page of the folder(s); choose "Review page by page" for the old way (check each page before it is saved). Each saved page shows when it was saved, or SAVE FAILED with the reason, and the "Show all pages" sheet has a "Save all again..." button that writes every saved page again.
Version 0.36.52 note: BOOK CHECK. When a run ends, the pages of each folder are compared with each other; a page whose size, paper colour or kind (a lone digital page among scans) is unlike the rest is flagged 'book check: ...' for a look. Nothing is changed on the page. It needs six or more pages in the folder.
Version 0.36.51 note: REPEATABLE. Cleaning the same page twice with the same settings now gives exactly the same picture (before, a random start in one colour step made two runs differ by a tiny amount). Nothing else changed. Details and limits are in CHANGELOG.txt.
Version 0.36.50 note: MODERN COLOUR. A modern release page (the publisher's own file, 1988 x 3056 px, or a page whose Page type you set to Modern release) is already a new copy, so the colour steps made for old print are gentler on it: the Golden Age ink palette is not applied and the colour lift is a quarter of the usual. Pages that are not modern release pages come out exactly as before. If you want the old colour on such a page, set its Page type to Scanned paper page. Details, the measurements and the limits are in CHANGELOG.txt.
Version 0.36.49 note: PAGE KIND. Every cleaned page now says what the program took it for (digital page, full-bleed art, printed background, modern release, cover, or ordinary paper), and you can overrule it. In the viewer, the Page type menu at the right end of the row under the pictures shows the program's choice, for example "Page type: Automatic (printed ground)"; click another entry (Scanned paper page, Full-bleed art, Printed background, Digital page, Modern release) to clean that page again with your word instead, and Automatic to take it back. It is for one page and is kept with the page's other choices. On the command line, --page-kind paper|full_bleed|printed_ground|digital|modern applies one kind to every page of the run. With Automatic nothing changes: pages come out exactly as in 0.36.48. Details and limits are in CHANGELOG.txt.
Version 0.36.48 note: SAFETY FLAGS. The review list now catches two more kinds of bad result, and the cleaning itself is unchanged (no page comes out different from 0.36.47). (1) A page edge that was padded or painted from the picture's own edge, which looks stretched (the black end pages in 0.36.46), is flagged: "the left and top edges of the page look rebuilt from the picture's own edge (stretched): compare with the original"; switch off the Page edge step for that page if it is wrong. (2) A paper "stain" deeper than any real one (45% or more darker in places) is reported as possibly a printed background that was levelled by mistake. A "large area changed a lot" check was tried and not shipped: cleaning old paper changes most of a page by design, so it would flag nearly every old scan. Details, the measurements and the limits are in CHANGELOG.txt.
Version 0.36.47 note: BLACK END PAGES ARE NOT TRIMMED OR STRETCHED. A page with a black ground (a black end page with white lettering and a panel on it; Deadpool - Suicide Kings 050 / 052) was taken for a page with a black scanner strip: its black margins were cut, the white lettering at the cut was clipped, the frame was painted over and the gap was padded back with a smear of the new edge, so the sides were 'cut and stretched'. The scan-edge step now leaves a side alone where the dark margin is deeper than a scanner strip can be on a fifth or more of it, or where the whole edge band is mostly dark with more dark right behind it (white lettering on black). Real scanner strips in front of paper, thin or thick, are trimmed exactly as before.  Version 0.36.47 also covers Deadpool - Suicide Kings 124 ("the bottom of the page lost the ground. It must have treated it like a stain") and the hint that Modern comics are least likely to need a crop or trim. A page of exactly the Modern canvas size (1988 x 3056 px, within 2 px) is a digital release: it is no longer straightened, trimmed or centred by the cleaner (the hand Trim / Rotate tools still work). A page whose background is a PRINTED GROUND to the edge (a tan wall that darkens to a brown floor round the figures) is no longer taken for stained paper: the side rebuild leaves a wall that is much darker than the page's lightest side alone, the paper network no longer counts the dark ground as paper, and such a page skips the paper and stain levelling, the Newsstand colour, the edge-stain step and the deep-black / dark-cast steps, so the wall and floor keep their lightness and tan. Limits: only a page of exactly the Modern canvas size gets the size rule (a resized modern page is cleaned like any scan, though a printed ground is still recognised); the colour enrichment of the art is unchanged. No window change and no new option; details, the measured limits and the tests are in CHANGELOG.txt.
Version 0.36.46 note: THE CHANGES LIST REPLACES THE STRENGTH SLIDER. The Gentle / Normal / Strong slide, "Reset to default" and "Use this strength for all pages" are gone. Each operation is a row with a tick box and a value (0% off, default % exactly as before, 100% strongest safe); toolbar icons select / add / re-enable the row and the wheel, Shift+click and Ctrl+click tune it in 10% steps; a box switched off is kept and skipped. At default settings every page is cleaned exactly as in 0.36.45 (the cleaning engine and its order are unchanged). The command line keeps --preset. See CHANGELOG.txt for the full list, the mapping of each tool to its row and what is not built yet.
Version 0.36.45 note: SIX FIXES FROM FIVE SAMPLE PAGES, NO NEW OPTIONS (everything else cleans exactly as 0.36.44). (1) FULL-BLEED PAGES: a page whose picture runs to the edge on all sides (a splash page) has no paper to measure; its pale art (a sun glow, pale rock, a silver ship) was taken for stained paper, the page was bleached and the safety check then (rightly) returned the ORIGINAL, so 'cleaned looks the same as the original'. Such a page (fewer than two sides with paper) now skips the paper-colour and stain levelling and gets the rest of the cleaning - black ink, colour strength, sharpening - and the note 'no paper margin on this page' appears in the Changes list; it is no longer flagged for an 'uneven paper' that is really the picture. Covers are not affected. (2) A PALE PAPER MARGIN IN FRONT OF DARK ART is no longer cut as 'scanner bed' (the paper beside the cut must be light enough to be paper), which had taken 2 px of picture, padded the gap with a smear of the picture's edge and turned the left side black. (3) THE EDGE OF A PANEL is no longer painted as paper by the smudge step when the panel has no frame line of its own - on a page whose pale paper margin was kept in front of dark art (the case it was found on); every other page is cleaned exactly as before. (4) A FRAMED BLACK-AND-WHITE PHOTOGRAPH on a letters page (a portrait) was taken for stained paper and faded print and washed out; a big solid rectangle of neutral continuous tone with a frame line or a clear edge is now found and kept as scanned, and left out of the paper measurements (Changes list: 'a photograph ... is kept as scanned'). (5) A PALE GRAPHIC BEHIND RUNNING TEXT (a faded drawing under a column of lettering) may be cleaned or lightly enhanced but is no longer strengthened until it overtakes the text: its colour may rise by at most a quarter plus a little over the scan's, keeps the scan's hue and is never made darker by more than 5 lightness units; the lettering step and the cover's cool tint are not applied inside the block. (6) A PRINTED GROUND (a page printed on a dim blue-violet starfield, with text over it) is no longer taken for paper and levelled to white, which the safety check threw away: 'No changes?'. Such a page now skips the paper levelling like a full-bleed page and is cleaned (black ink, colour, sharpening). The four scans are kept in regress_pages/ with the settings they were cleaned with, and edge_tools_tests.py checks them (and each fix with the fix taken out). Limits are listed in CHANGELOG.txt.
Version 0.36.44 note: FOUR OPTIONAL FEATURES, ALL OFF BY DEFAULT (the cleaning is exactly as in 0.36.43 until you switch one on). (1) STANDARD 300 DPI CANVAS: Settings > "Standard 300 DPI canvas" (or --canvas-era off|auto|golden|silver|bronze|modern). Each saved page is placed, in proportion and centred inside a safe margin, on a Golden (2325 x 3150), Silver (2063 x 3150), Bronze (1988 x 3075) or Modern (1988 x 3056) canvas on cream (#F2EBD9) or white (#FAFAFA) paper, and the file says 300 x 300 DPI. "auto" works out the era from the page's proportions and paper (for a folder, from up to 6 of its pages, so every page of a folder gets the same size); only the Golden Age is told apart reliably, the others are within 1.5% of one another, so choose the era yourself when it matters. It is applied as the page is written, so Undo, Reset page and Trim / rotate work as before; pages already saved keep their size; spreads (landscape pages) are left as they are. (2) AUTO TEST SAMPLE for flagged pages: already in 0.36.42 and checked again against the request; nothing to change. (3) THREE GUARDED REPAIRS, each with its own tick box on the page (and in Settings, or --fix-crease, --fix-stains, --cool-fringe X): CORNER CREASE (a fold or dog-ear across a page corner, in the blank paper only, blended away with the paper's own tone and grain; a printed frame, lettering or linework is never touched, and a line that is not a corner chord is ignored), STAIN SPOT (a small grey-brown blotch wholly inside a face or other flesh area, blended into the flesh around it with its texture; lips, shading, hair, eyes and ink are never touched, and anything unclear is skipped) and COOL FRINGE (the faint blue cast that can remain on line edges, grey halftone and paper; real blue, green, purple and plum ink, skin and warm colours are left alone). All three are listed in the Changes list and the report, are kept by Keep colour, and are undone by Undo (Z) and Reset page. Not caught: the long light fold through the art in sample s01 and the broad wash on the chin in sample s03 (use the Repair brush or Match colour); a very faint fold can be softened away by the earlier cleaning steps before the crease pass looks.
Version 0.36.43 note: PAGING THROUGH SAVED PAGES NO LONGER CLEANS THEM AGAIN; BLACKS, FACES, SMALL PRINT AND EDGE LINES. (1) A page you already saved is shown from its saved copy and is not cleaned again when you page back to it, whether or not other pages are being saved at the time, and whether or not you changed Settings or the cleaning strength in the meantime (those reach a saved page only when you ask: Match colour, Enrich, Save changes). It used to be cleaned again whenever any save was in progress or a setting had changed. (2) The order of the cleaning steps was audited; nothing was moved, because each step needs the result of the one before it (the reasons are in CHANGELOG.txt). (3) New step FACE TONE: a face that came out redder than the other faces on the same page is brought part of the way back (at most 12 chroma units; lightness, shading and linework are kept; a face lit differently is left alone; covers are not touched). It is part of the colour blend, so Keep colour, Undo (Z) and Reset page reach it, and it shows in the Changes list. (4) BLUE BLACKS: the black ink of an older page was turned blue when the yellow of the paper was taken out; the blue cast now comes out of dark ink that was a warm or neutral dark in your scan (real blue, green, purple and brown ink are left alone) and black areas are slightly denser (the 0.36.39 rule that big black areas keep their detail is kept). (5) GREY SMALL PRINT (a credit line, the publisher's notice) is no longer painted out as dirt; dotted streaks are still removed. (6) A slanted dark line left at the page edge by the straightening is removed along its whole length (a printed frame is not touched). (7) Cream lettering on a red ground no longer picks up the red (inside pages; covers keep their rule). Not repaired automatically (use the Repair brush / Match colour): a folded crease across the corner of a cover, and a stain on a face. Thin grey fine print with no clear ink of its own can still be taken for dirt, and a slightly cool halftone can remain in a black area.
Version 0.36.42 note: AUTOMATIC TEST SAMPLES FOR FLAGGED PAGES (optional, off by default). Tick Settings > "Auto-save a test sample for flagged pages" (or run with --auto-sample; --no-auto-sample turns it off for one run) and every page the cleaner flags for review is also saved as a test sample zip in a _test_samples folder next to the cleaned pages (or next to the originals if that folder cannot be written to): the original, the cleaned page, the before / after picture, the step log, report, settings, the Changes list, and the flag reason in the note. A page that is not flagged gets none, and the same page cleaned again with the same result does not get a second zip. If a sample cannot be written (disk full, no permission) you get a clear warning in the log or in the end-of-run summary and the batch carries on as if nothing had happened; a sample is never allowed to stop or slow the cleaning. The cleaned pages are exactly the same with the option on or off, and with it off nothing about a batch changes.
Version 0.36.41 note: FIVE SIDE EFFECTS OF 0.36.40 UNDONE OR TIGHTENED. (1) Soft shading inside an outlined area is no longer flattened: the colour blend now leaves a difference of up to 4 Lab L (1.2 colour units) between a blotch and its area exactly as printed and fades in from the outlines; it still evens stains and off-colour patches (a face paler on one side), but a mild stain under about 8 L stays because it cannot be told from shading. (2) Black / grey / brown dirt specks in the margins (tiny marks outside the art) are now painted out with the smudges, while page numbers, full stops, lines of small print, printed colour and anything bigger than a speck are never touched; specks cannot pin the art's edge when it is centred. (3) Noisy scans are not left grainier: the stronger colour-headroom and black-point limits of 0.36.40 are used in full only on a clean scan and fade back to the 0.36.39 limits as the measured noise rises (full up to noise 3.5, none from 6.0); measured against 0.36.39 on the 17 inside sample pages the grain is within -3% to +5% (luminance) and -26% to +10% (colour). (4) Trim depth (12% of a side), the pale-strip rule, tape-smudge and white-dot fill are back at their 0.36.39 limits, so edges and margins are not over-cut and stray highlights are not over-filled. (5) Inside pages are never made larger to centre the art: centring now only trims the wider empty margin down to the narrower one (nothing is added or shifted) and a page that is still larger than 0.36.39 would have made it is trimmed down to that size, so on the 17 inside samples every page is the same size as 0.36.39 or a little smaller (up to 7%, empty paper only). The smoother colour blend, the tint block, the flesh-tone protection, the smudge and balloon repair, the art-changed flag and the safety floor are kept. Hand tools are unchanged: Tape smudge or Keep colour for a stain the automatic steps leave, Set true black, Trim / rotate for an odd edge, Revert (R) or switching a step off.
Version 0.36.40 note: THE "ORIGINAL ART ONLY" RULE IS LOOSENED; HEAVILY CHANGED PAGES ARE FLAGGED. Older inside pages (yellowed paper) now get three new repairs: (1) grey dotted streaks and smudges OUTSIDE the art (beside the panel frames, in the margins) and smears inside white word balloons are painted as the paper / balloon white around them; (2) "Blend colour" evens out ageing blotches inside each outlined area of flat colour (a face paler on one side) without touching halftone dots, linework, black ink or the edges between areas, and never by more than 16 Lab units; (3) a yellow tint block behind lettering is brought back to one even tint (only when the block is yellower than the margin, so blue-ink pages are never recoloured). The art is also centred more reliably (a faint stain along the page edge is no longer taken for art). If more than a tenth of the printed art moved clearly, the page is marked "Check this page" with the reason, and the Changes list shows a warning. Each new step has a switch (options window, and a row in Recover / Strengthen, so Undo and Reset page still undo it). Covers, modern white pages and digital originals do not get these steps, and the loosened colour limits (colour headroom, enrichment on already vivid pages) and the flesh-tone protection are for inside pages only: covers keep the limits they were approved with. Several limits were also loosened so dull, worn scans improve more (restored colour may be richer than the scan, vivid pages keep more enrichment, the black point may move a little further, tape-smudge and white-dot repair reach further, trims may go 15% deep); the full list, with the old and new values, is in comic_cleaner.py (FREEDOM_LOG) and in CHANGELOG.txt, with the safety floor that was NOT loosened (the check that lettering and lines still match the original, black ink and lettering never repainted, no colour moved more than 16 Lab units by the blend, no new art drawn). Trade-offs: the blend can flatten soft shading inside one outlined area, the evened yellow tint can look slightly lime, black dirt specks are left, and noisy scans can look a little grainier. Where a page still needs a hand: Tape smudge or Keep colour for a stain the automatic steps leave (a chin stain), Set true black for a wrongly pale or deep black, Trim / rotate for an odd edge, Revert (R) or switching a step off if it went too far, Reset page to take everything off.
Version 0.36.39 note: INSIDE PAGES KEEP THEIR SIZE AFTER STRAIGHTENING; COVER EDGE BAND TRIMMED. When an inside page is straightened, the empty corner wedges and the empty paper along the sides are trimmed off again, so the page stays about its original size and the art sits in the middle with equal white space left and right and top and bottom. Nothing but empty paper is ever removed: where the art runs to an edge, that side keeps its border (a badly tilted page keeps the border it needs). Covers are not changed by this. On a cover, a band of unprinted pale paper right inside the cover's edge line (the Air Force cover's white left side) is trimmed by one bounded straight cut that never takes more than 4 px of real ink, so a slanted band may leave a few pixels. The "After straightening" setting now reads "Nothing cut off (trim blank edges)". Also in this version: a pale cover strip is cut only where the art starts along one line, edge ink is no longer smeared into the corner wedges, large black areas keep their detail, printed blues are deeper and less electric, a pale printed sky keeps its cool tint, and olive blotches along a cover's edge are cleaned to paper.
Version 0.36.38 note: CREAM PAPER FOR VINTAGE PAGES. After cleaning, the paper (and the white of balloons) of a vintage page - one whose paper was yellowed or toned - is now cream newsprint, #F2EBD9, the colour fresh uncoated comic paper had, instead of pure white. Only paper-like pixels change: printed colour (even pale tints), black ink and lettering are not touched. Modern white-stock pages, digital pages, clean pages and covers with no paper to measure stay white. To get white paper again, switch off "Cream newsprint paper on vintage pages" in the list of steps, or use --paper-tone 0 (a value between 0 and 1 goes part way).
Version 0.36.37 note: MODERN DIGITAL COMICS ARE ONLY CONVERTED. A page with pure white balloons, lettering or logos wholly inside the picture (a digitally published page; a scan of a printed comic has paper-coloured ones) is returned exactly as it is and just saved as WebP: no trim, no light, no colour, no black, no flag. A 2000 AD cover had its white AD logo and lettering erased and its colour saturated before. Enrich colour above the default, or the strength slider above Normal, still processes such a page. Every other page is cleaned exactly as before.
Version 0.36.36 note: A FULL-BLEED PAGE WAS CUT AND PAINTED OVER; CLEAN PAGES ARE LEFT ALONE; SPLIT AND THE SHEET AFTER PROCESSING. Dark green or blue art printed to the page edge is no longer taken for a scanner's shadow or a slide frame (a 2000 AD page lost 78 px at its lower left and had white painted over its left edge); only grey edges are. A page that is already clean (white paper that needed no correction, no stain, no faded colour, no heavy grain, black ink already black) is now left as scanned: no light or colour steps at all, and the report says so. Enrich colour above the default still enriches it. Split (S) works on pages shown from their saved copy after a batch and switches off when you open another page. The before / after sheet opens at the end of any finished run, in front of the window, and says so in the status line if it cannot open. A page with something to put right is cleaned exactly as before.
Version 0.36.35 note: COVERS THAT DID NOT CLEAN WELL, AND A BUTTON FOR THE BEFORE / AFTER SHEET. "Show all pages (A)" now sits right after Back / Next (it was "All pages..." at the far right, easy to miss) and brings the sheet of every saved page back at any time, also after you clicked a page on it; the A key does the same. On covers printed to the edge the cleaner no longer takes a paper colour from a cream caption box inside the art (it had turned a yellow cover lime and its skin green), fills the bare-paper chip where the colour flaked off at a staple, fills the scanner-bed wedge in a corner and the worn strip under it, and trims a worn tan strip at the bottom. A worn cover's light colours are not left more than 3 L darker than the scan, the blotches in its big flat ground are levelled, and a faint yellow cast in the greys is no longer doubled. A yellow (or other coloured) border the artist printed on a strip or cover is recognised by comparing it with the unprinted white inside the picture (aged paper tints both, a printed border only itself) and is then kept: not whitened, not trimmed. Still not erased: deep mottle and a crease at the edge (use the Fix stain tool). The two sample covers are new golden pages.
Version 0.36.34 note: WORN COVERS ARE STILL FRESHENED; ONLY CLEAN ONES ARE LEFT ALONE. A worn, grainy Secret Romances cover came out dull and slightly darker than the scan. The "clean, vivid cover" rule from 0.36.33 had wrongly treated it as already fresh (it now needs 45% of the page in strong colour, and any page that needed grain removed counts as worn, so it gets the full colour enrichment); a page that already has deep blacks no longer borrows the lifted black of the rest of the batch; and the light yellow of a cover is no longer deepened so far. A clean, vivid cover with no stains (the Round-Up cover) is still left almost alone. Still not removed automatically: brown-yellow mottle in the ground of a full-bleed cover and a crease at its edge, because there is no strip of plain paper to measure them against; use the Fix stain tool on those. The cover is a new golden page and the other 12 earlier pages come out the same.
Version 0.36.32 note: FIX. "Test sample...", "Trim / rotate..." and "Match colour..." are clickable again while you look at saved pages (0.36.31 had left them grey). Click one and the page is got ready for a few seconds, then the window opens by itself. Cleaning itself is unchanged.
Version 0.36.31 note: DONE WITH THESE IMAGES? When the before / after sheet of all pages is on screen it now asks "Are you done with these images?". Yes clears the deck ready for the next images (cleaned pages stay saved); No keeps everything open for more edits. Also: pages you have already saved open at once from their saved copy; the fix tools are got ready only when you click one (no more waiting on "Getting the fix tools ready..." while you page through the cleaned images). Cleaning itself is unchanged (comic_cleaner.py differs from 0.36.30 only in the version number).
Version 0.36.30 note: BLUE COVER FIX. A blue cover (white title letters on a blue ground) was read as having a deep-blue "black", which crushed the blue to black, cut the side off, darkened the browns and speckled the clouds. A black that is really coloured print is now never used as the page's black (also not one saved in an older batch profile), the dark blue margin is no longer cut as a pale strip, brown fur is not taken for black ink, and grain in white clouds is not enriched. The cover is now a golden page. The 12 earlier sample pages come out the same (page s20: a few pale pixels differ). If a page's colour is richer or bluer than you want, pick a lower "Enrich colour" level or switch off "Newsstand colour".
Version 0.36.29 note: BUILD FIX. 0.36.28's build_windows.bat stopped after the checks and never built the exe (a closing bracket in a message ended an if-block, which makes Windows stop the script). Fixed, and the script now says so if the exe was not created. Cleaning itself is unchanged.
Version 0.36.28 note: SAME RESULT ON ANY COMPUTER. The angle used to straighten a page depended on how many CPU cores the computer has (OpenCV's edge finder works in one strip per core); it is now the same everywhere. Two sample pages (s05, s07 page a) rotate by up to 0.03 degrees differently from before - under a pixel. The build check (golden pages) now uses wider limits for small differences between computers (python golden_tests.py --other-computer); the old strict limits are kept for the computer the accepted results were made on.
Version 0.36.27 note: BUILD CHECKS. build_windows.bat now runs the tests and the golden pages (a few minutes) before it builds the exe, and shows passed / FAILED for each. If something fails it asks whether to build anyway; send the checks_*.log files and the golden_report folder if that happens. build_windows.bat nocheck skips the checks. Cleaning itself is unchanged. The .github folder is only used if the project is kept on GitHub; it is safe to ignore or delete.
Version 0.36.26 note: GOLDEN PAGES - a safety net for developers. python golden_tests.py cleans 12 real sample pages (folder golden/) and tells you if any came out different in colour, detail or size from the accepted result; --report DIR writes comparison pictures, --accept takes a deliberate change as the new normal. Cleaning itself is unchanged. Run it before every release; it takes about three minutes.
Version 0.36.25 note: interface review (the cleaning is unchanged). Esc now turns off the tool you are using before it skips a page; Space on a button no longer also saves the page; keyboard focus is visible; greyed toolbar icons look disabled; hover a toolbar icon for a tip beside the pointer; questions have buttons that say what they do; "Full reset" is now "Reset page" (this page only - Start over clears everything); Settings scrolls on a short screen.
Version 0.36.24 note: a flat grey ground around a graphic is no longer trimmed as a cover's scan margin.
Version 0.36.23 note: START OVER (top right) clears the loaded pages and everything done to them and returns to the opening screen, for when you picked the wrong folder. Saved pages stay saved; your Settings are kept.
Version 0.36.22 note: a page the safety check rejects is retried at the Gentle strength before it is left unchanged; a one-page run no longer asks you to open the page you are on.
Version 0.36.21 note: a flat grey ground is no longer peeled as a scan shadow; "page left UNCHANGED" really returns the untouched page.
Version 0.36.20 note: a lemon-yellow printed panel is no longer mistaken for yellowed paper (it used to turn a blue-framed page blue); a blue frame is not made black; white shapes are not darkened by the highlight step.
Version 0.36.19 note: light patches inside skin (a cheek, under an eye) are now pulled fully into the surrounding skin tint and keep only a faint gleam, so the face no longer looks blotchy.
Version 0.36.18 note: pale hair that joins the page margin is no longer whitened; light patches inside skin (a bleached cheek) are kept near the colour around them ("Colour highlights" in the Changes list).

Version 0.36.59 note: ARE ALL PAGES THERE. A run now ends with "all N original page(s) are accounted for in the output" (or names the pages with no cleaned page). To check a finished folder later: comic_cleaner.py ORIGINALS --check-output CLEANED_FOLDER. To see what a change did to a whole book: clean twice with the record on (Settings, or --record), then comic_cleaner.py --compare-runs FIRST_CLEANED SECOND_CLEANED --compare-csv differences.csv.

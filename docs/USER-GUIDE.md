# Comic Page Cleaner: user guide

- [The window](#the-window)
- [Open a comic](#open-a-comic)
- [Clean it](#clean-it)
- [Check the result](#check-the-result)
- [Fix a page by hand](#fix-a-page-by-hand)
- [Work on a whole book](#work-on-a-whole-book)
- [Only change the file type](#only-change-the-file-type)
- [Where the pages are saved](#where-the-pages-are-saved)
- [Settings](#settings)
- [When a page comes out wrong](#when-a-page-comes-out-wrong)
- [Keys](#keys)
- [Use it with the Ink & Order Toolkit](#use-it-with-the-ink--order-toolkit)

## The window

![The window with numbers](images/window-numbered.webp)

| | Part | What it's for |
|---|---|---|
| 1 | Top bar | Open a comic, choose the file type and change settings. **Issues** lists the comics that are open. |
| 2 | **QUEUE** | Pages still to do. |
| 3 | **NEEDS REVIEW** | Cleaned pages the program isn't sure about. |
| 4 | **FIX TOOLS** | The tools for fixing a page by hand. |
| 5 | View buttons | Compare the page with the scan, move the picture, or ask **Why?** |
| 6 | The page | Click to zoom in, right-click to zoom out. The mouse wheel zooms too. |
| 7 | **Return to Queue** and **Push to Completed** | Put a page back, or save it and go on. |
| 8 | This page and whole book | Clean or convert one page, one issue, or everything. |
| 9 | **WHAT WAS DONE ON THIS PAGE** | Every cleaning step, with a tick box. |
| 10 | **COMPLETED** | Pages that are saved. Click one to work on it again. |

The line at the bottom explains the button under your mouse.

## Open a comic

- **Open folder** opens one or more folders. Each folder is treated as its own comic.
- **Add images** opens a `.cbz` or single pages (JPG, PNG, WebP, BMP or TIFF).

Opening a comic doesn't change anything. If some of its pages were saved earlier, the program asks whether to carry on or start again.

A `.cbr` can't be opened. Change it to a `.cbz` first, or unpack it into a folder.

![Open folders](images/folders.webp)

## Clean it

| Button | What it does |
|---|---|
| **Clean all** | Cleans and saves every page of every open issue that isn't saved yet. |
| **Clean issue** | Does the same for the issue on screen. |
| **Re-clean** | Starts the page on screen again from the scan. |

During a run you see how many pages are left. **Pause** stops after the current page. **Stop** ends the run. Pages that are already done stay saved.

Start with the original scan, not a page that was cleaned before. Cleaning twice makes the colors too strong.

## Check the result

- **Slider:** drag the yellow line to compare the scan with the cleaned page.
- **Side by side** (S): shows both next to each other.
- **Before** (V): shows the page before your last fix.
- **Why?** (Y): click a spot to see which step changed it.
- **Before / after sheet** (A): shows all the pages at once.

Press **Enter** when a page is right. It's saved, and the next one comes up.

### Take a step off

The list on the right shows what the program did. To change it for this page only:

1. Find the step, for example **Stain & Foxing**.
2. Untick it to take it off, or use **−** and **+** to make it weaker or stronger.
3. Wait while the page is cleaned again. Your hand fixes stay.

**Reset to recommended** puts every step back.

## Fix a page by hand

![The Clean, Repair, Colour and Letters tools](images/tools.webp)

1. Choose a group at the top of **FIX TOOLS**, then a tool.
2. Choose how to mark the spot under **Select with**: **Brush**, **Box** or **Fill area**.
3. Mark the spot on the page. The fix is made at once.
4. Not right? Press **Z** to undo it, or change **Strength** and try again.

**Protect an area** keeps the fix tools off a part of the page, such as a face.

### Clean: dirt on the page

| Tool | Key | Use it for |
|---|---|---|
| **Stain** | X | A stain. It's replaced with the clean color beside it. |
| **Spots** | D | Dust, and white dots in printed color. |
| **Eraser** | O | Marks on bare paper. |
| **Remove tint** | R | A color cast over an area. |

### Repair: damage to the paper

| Tool | Key | Use it for |
|---|---|---|
| **Tear / crease** | B | Tears and folds. What you paint is filled in from around it. |
| **Tape smudge** | G | Brown or yellow tape stains. |
| **Pen / pencil** | K | Handwriting and scribbles. |
| **Typing...** | | Text that was typed over a scan. It opens its own window. |

### Colour: printed color

| Tool | Key | Use it for |
|---|---|---|
| **Strengthen** | C | Pale color. |
| **Recover faded** | E | An area more washed out than the rest of the page. |
| **Keep colour** | N | Dark color that turned black, such as a navy jacket. |
| **True black** | P | Gray that should be black. Click the spot. |
| **Add colour** | I | Painting in a color. **Alt + click** takes one from the page. **Skin colours** has ready-made ones. |
| **Contrast / light** | Q | An area that's too dark, too light or too flat. |

### Letters: captions and balloons

| Tool | Key | Use it for |
|---|---|---|
| **Clean text** | T | Dirt around lettering. The words stay. |
| **Bold text** | J | Thin or faint lettering. |
| **Redraw** | W | Damaged lettering. Type the words, and they're drawn with letters from the same page. |

### Shape: trim and rotate

**Trim / rotate** (M) cuts a strip off any side, turns the page or straightens it. A negative number adds plain paper.

![Trim and rotate](images/trim.webp)

## Work on a whole book

| Button | What it does |
|---|---|
| **Enrich colour...** | Compares four levels of color, then uses the one you pick on this page or all pages. |
| **Match colour...** | Finds pages whose color became too weak, and strengthens the ones you tick. |
| **Similar pages...** | Repeats a trim, or a tint you removed, on pages that need the same. You choose which. |
| **Find damage** (F) | Looks for pen marks, stains, tape and folds, and lets you tick what to fix. |
| **Remove Internet Archive logo** | Removes the logo that some downloaded scans have. |
| **More > Save as book recipe...** | Remembers the settings for the next issue of the same series. |

![Enrich colour](images/enrich.webp)

## Only change the file type

For pages that are already clean:

1. Choose the file type under **Save as**.
2. Click **Convert issue** or **Convert all**. For a single page, tick **Convert only**.

The pages are saved without cleaning. A website's advert strip along the bottom of a scan is cut off.

## Where the pages are saved

Cleaned pages go into a `Cleaned` folder next to the originals, in a folder with the comic's name:

```
D:\Comics\Issue 01            your scans
D:\Comics\Cleaned\Issue 01    the cleaned pages
```

To use another place, open **Settings** and change **Save cleaned pages in**. A comic opened as a `.cbz` also gets a new `.cbz`.

| Save as | Good for |
|---|---|
| **WebP (small files)** | Reading. The normal choice. |
| **WebP (lossless)** | An exact copy in a smaller file than PNG. |
| **PNG (exact, large)** | Working on the page in another program. |
| **JPG** | Programs that can't open WebP. |
| **Same as the original** | Keeping the type of each scan. |

If you fix a saved page and save it again, the new one replaces the old one in this folder. Your scans aren't touched.

## Settings

**Settings** chooses which cleaning steps run on every page. The normal settings suit most old comics. Some that are useful to know:

- **Centre the art on older pages** makes the empty paper equal on both sides.
- **Also try to remove stains anywhere on printed colour** is off, because it's a guess.
- **Standard 300 DPI canvas** saves every page at the size of a Golden, Silver, Bronze or Modern Age comic.
- **Write a record file beside each saved page** keeps a list of what was done.

Click **Apply to this and later pages** to use your changes.

## When a page comes out wrong

| What you see | What to try |
|---|---|
| The whole page turned blue, and yellow turned white | The program took a printed background for old paper. Set **Page type** to **Printed background**. |
| A modern comic changed too much | Set **Page type** to **Modern release**: it's never cropped or straightened. **Digital page** isn't cleaned at all, only converted. |
| The colors are too strong | Click **Enrich colour...** and choose **Gentle** or **Off**. |
| Dark blue or brown turned black | Use **Keep colour** (N). |
| A stain is still there | Use **Stain** (X). |
| A light color disappeared | Press **Y** and click the spot to see which step did it. Then untick that step. |
| The page is cropped or crooked | Use **Trim / rotate** (M). |
| You want to start over with this page | Click **Reset page**, or **Re-clean from original**. |

This cover has a yellow title band that was taken for paper. **Printed background** fixed it:

![The same cover with the wrong and the right page type](images/page-type.webp)

### Report a page

1. Open the page and click **Test sample...**
2. Tick what looks wrong, and add a note.
3. Save it. You get one zip file with the scan, the result and a log of each step.

The zip contains the scan of the page. Send it privately, and don't post it in public.

### If something goes wrong in the program

The line at the bottom says so. Details are in `error.log`. To find it, type `%APPDATA%\ComicPageCleaner` in the address bar of a folder window and press Enter.

## Keys

| Key | What it does |
|---|---|
| **Enter** | Push to Completed: save the page and go on |
| **Right arrow** | Return to Queue |
| **Left arrow** | Bring back the last saved page |
| **Z** / **Ctrl + Y** | Undo fix / Redo |
| **V** | Before your last fix |
| **S** | Side by side |
| **A** | Before / after sheet |
| **Y** | Why? |
| **H** | Move the picture |
| **+** / **−** / **0** | Zoom in / out / whole page |
| **Tab** | Change between Brush, Box and Fill area |
| **[** / **]** | Smaller / larger brush |
| **F** | Find damage |
| **M** | Trim / rotate |
| **Ctrl + A** | Pick all pages |
| **Esc** | Stop the tool, or pick no pages |
| **F11** | Full screen |

The keys of the tools are in [Fix a page by hand](#fix-a-page-by-hand).

## Use it with the Ink & Order Toolkit

The Ink & Order Toolkit, a companion program for comic collections, can turn a folder of cleaned pages into a named `.cbz` and file it in your library. That is its **Finish a book** page.

Finish a book leaves a comic alone while it's open in Comic Page Cleaner. This needs Comic Page Cleaner 0.37.78 and Toolkit 2.7.1, or later versions of both. When you're done with a comic, close it here first.

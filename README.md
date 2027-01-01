# pazurushi

**pazurushi** (パズル師, "puzzle master"), with a hint of ズルし (*zuru shi*, "cheating").

Computer-assisted assembly of large jigsaw puzzles from flatbed scans.

Scan the loose pieces, and pazurushi works out where each one belongs. It puts the puzzle together
automatically by the outlines of the pieces and the picture on them, with or without a reference image
of the finished puzzle.

Then it helps you build the real puzzle by hand: it shows which piece goes where, which tray to take it
from and how to turn it. If a piece does not fit, reject it or put another one there, and the rest of
the proposed solution is adapted right away.

## How it works

- **Cutting out the pieces:** outlines with sub-pixel accuracy from the scans (adaptive threshold, marching
  squares).
- **Removing the cut edges:** a scan also shows the slanted edge of the cardboard. Its width is measured,
  whatever the scanner, and removed from outlines and images (geometric model of slant and parallax).
- **Frayed cuts:** fibres and flakes that stick out of a piece are cut off (morphological opening). The
  edge of the print is also found by its colour (colour histograms, dynamic programming). Whether it or
  the cut gives the better outlines is tried out on a sample of the seams: frayed cuts need the print.
- **Recognizing the sides:** corners, tabs, blanks and straight edges.
- **Matching the shapes:** every tab is compared with every blank (coarse
  alignment for a pre-selection, then exact ICP).
- **Matching the colours:** the picture has to continue across the seam (colour difference, Mahalanobis
  gradient compatibility).
- **Probabilities instead of scores:** shape and colour are combined into likelihood ratios (logistic
  regression that calibrates itself on the clearest pairs of the puzzle).
- **Repeated die patterns:** large puzzles are often cut several times with the same die. Pieces of the
  same shape are found, and their outlines are averaged, which removes frayed edges and fluff. Pieces that
  differ clearly at one side only are kept apart.
- **Closed loops:** four pieces meet at every inner corner. A true seam closes the loop with three other
  good seams, a wrong one hardly ever does, so the true ones confirm each other (Sinkhorn normalization,
  loop propagation).
- **Learning from the puzzle:** the seams that are certain by then show which differences along a seam are
  normal for this cut and scanner, and all pairs are rated again (Mahalanobis distance of the profile).
- **Locating pieces in the reference image,** if there is a picture of the finished puzzle: by features
  (SIFT, RANSAC), and for pieces with little texture by comparison with every cell (normalized cross-correlation).
- **Checking the picture after the shape:** a piece that fits its neighbours by shape is also rated by how
  well it fits the reference at that very place.
- **Straight borders:** the straight sides of two neighbouring border pieces have to lie on one line. How
  straight a border normally is, is learned from the certain seams.
- **Building islands:** certain seams that form closed loops give the first groups of pieces. Two islands are
  joined if all seams between them together speak for it, and laid on the grid with the help of the
  straight sides and, if there is one, the reference image.
- **Filling the gaps:** always the most certain cell next. Doubtful regions are taken out and filled again,
  and pieces are exchanged or moved if that fits better. A whole block of pieces that ended up a few cells
  off is moved to where good seams outside the solution want it. If the islands do not cover enough of the
  puzzle, it is solved from the reference image or a corner, with lookahead.
- **Telling pieces of the same shape apart:** at the end they are compared directly, by the reference image,
  the colour step across their seams and the straightness of the border. Whole regions can change places
  with their copies (greedy additive edge contraction). Pieces that only look like copies of each other give
  themselves away by lying at an unusual distance, and are compared by their exact outlines. Other pieces
  that fit badly where they lie are compared with each other by outlines and colours. Without any picture on
  them, true copies inside the puzzle cannot be told apart, and either way fits.
- **Missing pieces are allowed:** their cells stay empty instead of being filled with wrong pieces.
- **Special cases:** plain margins without any picture, and sections of a puzzle that is built in parts.

The rest of this page is the user guide:

- [Limitations](#limitations)
- [Requirements](#requirements)
- [Quick start](#quick-start)
- [Scanning](#scanning)
- [puzzle.toml](#puzzletoml)
- [Commands](#commands)
- [Cut edges](#cut-edges)
- [Graphical interface](#graphical-interface)
- [Files](#files)
- [Development](#development)
- [License](#license)

## Limitations

- **Calibrated with only a few puzzles,** from small children's puzzles up to a part of the Ravensburger
  *Historical World Maps* with 18000 pieces. Other pictures, cuts, cardboards or scanners may need
  different settings, see [puzzle.toml](#puzzletoml) and [Cut edges](#cut-edges).
- **A flatbed scanner is needed:** the shapes are compared to within a few hundredths of a millimetre, so the
  scans have to be largely free of distortion. Photos are not: perspective and lens change the shapes
  depending on where a piece lies.
- **Only pieces cut in a grid:** every piece needs four corners, and every side has to be a tab, a blank
  or straight. Free cuts and pieces whose corners meet in other ways do not work.
- **No wavy or straight cuts inside the puzzle:** in many puzzles a few pieces are joined by a wavy line
  instead of a tab and a blank, or by a straight one. Wavy sides are not supported, and a piece with a
  straight side is always taken for a border piece. Support for both is planned.
- **The graphical interface only assists you in building the puzzle by hand** for now. One for solving
  a puzzle completely, from the scans on, is planned for the future.
- **The graphical interface is largely untested.**

We recommend leaving the configuration to an AI coding agent: let it read this page, run the steps, look
at their output and the pictures of `--debug` and `rim`, and adjust `puzzle.toml`.

## Requirements

- [uv](https://docs.astral.sh/uv/), which installs Python 3.13 and the libraries.
- Linux. macOS and Windows are untested, but should work in principle.
- Memory and time grow with the number of pieces. Measured from the scans to the solution, on 16 processor
  cores:

  | Pieces | Time | Largest process |
  |---|---|---|
  | 24 | 10 s | 0.3 GB |
  | 150 | 1 min | 0.9 GB |
  | 1000 | 2 min | 1.4 GB |
  | 4560 | about 30 min | 12 GB (`score`) |

  The time for 4560 pieces is an estimate from separate runs of the steps. The steps use all cores, and
  every process needs memory of its own. While reading A3 scans at 300 dpi, `segment` takes up to 2 GB
  per process: 14 processes reading A4 scans took 21 GB together. If memory runs out, limit the
  processes, for example with `PYTHON_CPU_COUNT=4 uv run pazurushi segment data/<puzzle>`, which
  starts two less than that and is slower. `reference` took 5 GB for a lid scanned in four parts.

## Quick start

Create a directory for the puzzle, for example in `data/`, and put the scans there (see
[Scanning](#scanning)).

```
uv sync --extra gui
uv run pazurushi init data/<puzzle>       # writes puzzle.toml; set piece_count in it
uv run pazurushi info data/<puzzle>       # check the settings

uv run pazurushi segment data/<puzzle>    # cut out the pieces
uv run pazurushi sides data/<puzzle>      # corners, tabs and blanks
uv run pazurushi match data/<puzzle>      # compare the shapes of all sides
uv run pazurushi score data/<puzzle>      # add the colours
uv run pazurushi locate data/<puzzle>     # only with a picture of the finished puzzle
uv run pazurushi solve data/<puzzle>

uv run pazurushi gui data/<puzzle>        # build it
```

Every step reads the results of the steps before it. If you repeat one, repeat all the later ones
too.

## Scanning

- Lay the pieces with the picture side down on the glass and make the background dark, for example with
  something black on top.
- Leave a gap of at least 1–2 mm between them, and keep them off the edge of the scan. Pieces that touch in
  one spot are separated, pieces cut off by the edge are reported and left out.
- Use one resolution for the whole puzzle, about 150–200 px per piece (base rectangle only):
  100 dpi for a children's puzzle, 200 dpi for 1000 pieces, 300 dpi for pieces of 18 × 16 mm.
- Save as PNG or TIFF, one file per tray. The file name is the name of the tray, so keep the
  physical trays apart and labelled: the interface tells you which tray to take a piece from.
- Do not move, rotate or crop single scans afterwards. All scans of a puzzle should come from the
  same scanner with the same settings.

A picture of the finished puzzle is optional but helps a lot. If the box lid does not fit on the
scanner, scan it in overlapping parts named `reference-*.png`; `pazurushi reference` joins them.

## puzzle.toml

`init` writes a template with all images it finds, except those in `pieces/`, `ground_truth/` and
`work/`. An image named `reference` becomes the reference. If there are also scans of the box lid, take
them out of `scans`. Paths are relative to the puzzle directory.

| Key | Meaning |
|---|---|
| `name` | Any name; title of the window. |
| `piece_count` | Number of cells of the complete puzzle, even if pieces are missing. |
| `dpi` | Resolution of the scans. |
| `scans` | List of file patterns, for example `["scans/*.png"]`. |
| `reference` | Optional. Picture of the finished puzzle. Transparent areas are ignored. |
| `rows`, `cols` | Optional. Without them the grid is derived from the pieces. |
| `border` | Optional. Sides with a straight edge, for a section of a larger puzzle, such as `["top", "right"]`. Needs `rows` and `cols`. |
| `width_mm`, `height_mm` | Optional. Finished size, only shown by `info`. |
| `[rim]` | Optional. See [Cut edges](#cut-edges). |
| `[matching]`, `[solve]` | Optional. See below. |

`match` and `score` adapt to the puzzle on their own. The parts can be switched off or tuned:

| Key in `[matching]` | Meaning |
|---|---|
| `twins` | `false`: do not look for pieces cut by a repeated die pattern. |
| `learn` | `false`: do not learn from certain seams how the outlines differ. |
| `loops` | Rounds in which closed loops of four pieces confirm their seams. Default: 8. `0` is off, which switches off `learn` and `border` in `score` as well: both need the seams that the loops made certain. |
| `border` | `false`: do not check whether the straight sides of neighbouring border pieces are on one line. |

`solve` first builds islands, groups of pieces that certainly belong together, joins them and lays them
on the grid. Straight sides have to end up on the border, so it also notices if the reference image is
cut off and its rows or columns are counted wrong. The remaining pieces are filled in around them:

| Key in `[solve]` | Meaning |
|---|---|
| `islands` | `false`: start from the reference image or from a corner instead. |
| `min_share` | Share of the pieces the islands must bring to their place. With less, `solve` starts over from the reference image or a corner. Default: 0.5. |
| `blocks` | `false`: do not move whole blocks of pieces that ended up some cells off. `solve` prints which blocks it moved and by how much the solution got better. |
| `twins` | `false`: do not compare pieces of the same shape, or badly fitting ones, directly at the end. |

## Commands

All of them are called as `uv run pazurushi <command> data/<puzzle>`. `--help` lists every option.

| Command | What it does | Useful options |
|---|---|---|
| `init` | Writes `puzzle.toml` for the images in a directory. | `--dpi` if the images do not contain it, `--force` |
| `info` | Checks `puzzle.toml` and lists the scans. | |
| `reference` | Joins scans of the box lid into `reference.png`. | `--scans GLOB`, `--scale`, `--force`, `--debug` |
| `segment` | Cuts out the pieces and removes their visible cut edges. | `--threshold`, `--debug` |
| `rim` | Previews the removal of the cut edges. Changes no pieces. | |
| `sides` | Finds the corners and tells tabs, blanks and straight edges apart. | `--debug` |
| `match` | Finds the best partners for every side by shape. Pieces cut by the same part of a repeated die pattern share their results. | `--show SIDE` |
| `score` | Adds colours, learns from the certain seams and turns everything into probabilities. | `--features geo` for shape only, `--show SIDE` |
| `locate` | Finds the pieces in the reference image. Pieces without clear features are compared with every cell, and `solve` uses that to check whether a piece that fits by shape also fits the picture there. | `--debug` |
| `solve` | Assembles the puzzle. | `--no-reference`, `--no-islands`, `--threshold`, `--debug` |
| `gui` | Opens the graphical interface. | `--no-reference` if `solve` was run with it |
| `groundtruth` | For tests: finds the pieces in scans of the finished puzzle, so that the other commands can report how often they are right. A solution of `solve` that you have checked by eye serves as well. | `--image`, `--image-dpi`, `--solution FILE`, `--debug` |

For `groundtruth`, scan the picture side of the finished puzzle into `ground_truth/`. If it is larger than
the scanner, scan it in several parts that overlap by about the width of a piece, in places where the
picture has details. The part whose file name sorts first decides how the result is turned: it has to lie
almost straight on the scanner, within 2°. The resolution may differ from that of the pieces: it is read
from the image, or given with `--image-dpi`.

`--debug` writes pictures for checking a step. A side is written as piece and number (0 to 3),
for example `1-04/0`.

`solve --debug` draws the assembled puzzle in `work/debug/solution.png`:

| Mark | Meaning |
|---|---|
| Outline | How sure the placement is: green from 99 %, yellow from 90 %, red below, grey without a value. |
| Dot on a seam | How well the two outlines fit: green below 0.2 mm, yellow below 0.5 mm, red above. |
| Number | Order in which the pieces were placed, starting at 0. |
| Red cross | The piece lies differently in the ground truth. Only drawn if there is one; pieces that it lists as interchangeable are not marked. |

A red outline without a cross means unsure, not wrong. A gap or an overlap at a tab is worth a look
even if everything there is green.

Messages worth acting on:

- **`expected N pieces, found M`**: a piece is missing, cut off or merged with another one. Look at
  `pieces/debug/<tray>.png` (`segment --debug`).
- **`the pieces were cut out before cut edges were removed`** or **`[rim] in puzzle.toml has
  changed`**: run `segment` and all later steps again.
- **`the sides are older than the pieces`**: run `sides` and all later steps again.
- **`… was made from a different …`**: an earlier step has a new result. The command stops; run the step
  that it names and all later ones again.

## Cut edges

A scan shows not only the picture on a piece but also part of its cut edge, a grey rim. How wide it
is depends on the cardboard, on the scanner and on where the piece lay. It would spoil both the
shapes and the colours along the seams.

`segment` therefore always measures the rim on all scans of the puzzle and removes it. The images
of the pieces then show only the picture. Normally there is nothing to do. The output tells what
was removed:

```
cut edge  removed, 2.1 px, at most 10.4 px wide (10542 edges, median deviation 0.32 px)
```

The first number is the width in the middle of the scan, the second the largest one. A median
deviation well below 1 px means that the measurement fits the scans.

### Checking and fine tuning

```
uv run pazurushi rim data/<puzzle>
```

prints the values in use and writes `work/debug/rim.png`: pieces from nine places on the scans, each
with its outlines on the left and the resulting image on the right. Green is the cut line used for
comparing shapes, magenta the edge of the picture.

- **Grey is left at the edge of the pieces:** increase `margin_mm`.
- **Too much of the picture is missing:** decrease `margin_mm`. Negative values are allowed.
- **Grey flakes or fibres are left in some places only:** the cut is frayed, see below.

Put only the values you want to change into `puzzle.toml`. The others are measured to go with them.
Look at the preview again, then run `segment` and all later steps.

```toml
[rim]
margin_mm = 0.15
```

| Key | Meaning |
|---|---|
| `edge` | `"auto"` (default), `"cut"` or `"print"`, see [Frayed cuts](#frayed-cuts). |
| `margin_mm` | How much of the picture is cut off in addition, because the edge is blurred. Default: 1 px. |
| `taper_mm` | How far the bottom of the cardboard sticks out all around. |
| `shift_mm` | `[x, y]`: apparent shift of the bottom in the middle of the scan. |
| `parallax` | `[x, y]`: how much this shift grows per distance from the middle. |
| `remove` | `false` keeps the cut edges. |
| `remove_fluff` | `false` keeps fibres and flakes of cardboard that stick out of a piece. Normally `segment` cuts them off and lists the pieces. |

### Frayed cuts

If the cut is frayed, removing a strip of regular width is not enough. The edge of the picture is then
better found by its colour. For clean cuts, and for grey or dark pictures, this is less accurate.
`segment` tries both and keeps what suits the puzzle:

```
outline   by the edge of the print: best partners fit to 0.048 mm by the cut, 0.030 mm by the print, which tells them apart about as well (t -1.0)
```

It compares some tabs with all blanks and prefers the outlines with which the best partner stands out
more from the others. If that makes no clear difference, the print is used only if the best partners
fit much more closely with it. If you disagree, set `edge = "cut"` or `edge = "print"`; this also saves
the time for the comparison. The preview of `rim` does not show the edge of the print; look at the
pieces in `pieces/` after `segment`.

### If the measurement fails

`segment` stops with `cannot measure the visible cut edges` and writes nothing if there are too few
bright, plain edges, for example in a small or very dark puzzle. Then either

- set `taper_mm`, `shift_mm` and `parallax`, for example to the values that `rim` prints for a
  larger puzzle with similar cardboard from the same scanner, or
- set `remove = false`.

The rim has to be clearly darker than bright parts of the picture. If it is not, it goes unnoticed;
only the preview shows that.

## Graphical interface

`uv run pazurushi gui data/<puzzle>` shows the solution found by `solve` as a proposal. You build the
real puzzle region by region and confirm what fits. Every decision is taken into account: the
solver runs again in the background and corrects the remaining proposal.

### The window

- **Left: the puzzle.** Confirmed pieces are solid, proposed ones faded. The outline of a proposal
  shows how sure it is: green from 99 %, yellow from 90 %, red below, grey without a value. Dashed
  cells are empty.
- **Top right: the tray.** The scan of the tray that holds the selected piece. The piece is outlined
  in yellow, pieces you have already used are darkened. The text above names the piece, its row and
  column, its tray and how far to turn it compared with the scan. The list switches between trays;
  for a selected region it shows how many pieces to take from each.
- **Bottom right: the alternatives** for the selected cell with their probabilities, already turned
  the way they would lie. "now at" means that the piece is currently proposed for another cell.
  Clicking one only previews it on the board.
- **Bottom: status.** Number of confirmed pieces, and "solving …" while the solver is running.

### Building

1. Press **N** to go to a proposal next to what you have already built, or select a cell or a whole
   region.
2. Take the pieces from the trays shown on the right, turn them as described and try them.
3. If everything fits, press **Enter**. With a single cell the next proposal is selected right away.
4. If a piece does not fit, select its cell and press **X**. Or click an alternative, try that
   piece, and press **Enter** if it fits.
5. If you found the right place yourself, drag the piece there, from the board or from the tray.

### Mouse and keyboard

| Input | Button | Effect |
|---|---|---|
| Click | | Select a cell. In the tray: select the cell the piece belongs to. |
| Drag | | Select a region. |
| Ctrl + click, Ctrl + drag | | Add to the selection; a click on a selected cell removes it. |
| Drag the selected piece, or a piece from the tray | | Put it on another cell. This confirms it. |
| Wheel | | Zoom. |
| Middle mouse button | | Move the view. |
| Arrow keys | | Go to the neighbouring cell. |
| Enter | Confirm | The selected pieces fit. |
| X | Reject | The shown piece does not belong here. Also works for an alternative. |
| Del | Take back | The selected pieces are no longer confirmed, but not rejected either. |
| R | Rotate | Turn a confirmed piece to the next rotation that fits. |
| Ctrl + Z | Undo | Undo the last decision, also from earlier sessions. |
| N | Next | Go to the next proposal beside the confirmed pieces. |
| F | Show all | Fit the whole puzzle into the window. |
| P | Proposals | Show or hide the proposals. |

### Saving

There is nothing to save: every decision is written to `session.jsonl` at once, and the next start
continues from there. A puzzle can only be open in one window at a time.

`session.jsonl` refers to the pieces by name. Pieces keep their names when `segment` is run again on
the same scans, also with other settings. After a scan was replaced its pieces are others: a session
that uses them is refused instead of being applied to the wrong pieces.

## Files

| Path in the puzzle directory | Content |
|---|---|
| `puzzle.toml` | Settings |
| `pieces/` | Images and outlines of the pieces, `sides.json` |
| `work/` | Results of `match`, `score`, `locate` and `solve` |
| `work/debug/`, `pieces/debug/` | Pictures for checking |
| `ground_truth/` | Scans of the finished puzzle or a checked solution, for tests |
| `session.jsonl` | What you have built. Cannot be recreated, so back it up. |

Your scans are never changed or deleted. They may be anywhere in the puzzle directory, except in a
`debug/` directory; only the paths in `puzzle.toml` have to match. If a picture that a command did not make
itself is in the way of its output, the command stops and names it.

## Development

```
uv run pytest
uv run ruff check && uv run ruff format --check
```

pazurushi is designed and directed by Philipp Maierhöfer. The code was largely written with
[Claude Code](https://claude.com/claude-code), Anthropic's AI coding agent, and tested on real puzzles.

## License

Copyright (C) 2026 Philipp Maierhöfer

This program is free software: you can redistribute it and/or modify it under the terms of the GNU
General Public License as published by the Free Software Foundation, either version 3 of the License,
or (at your option) any later version.

This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even
the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
[GNU General Public License](LICENSE) for more details.

The libraries it uses are not part of this repository; `uv sync` downloads them from PyPI. They have their
own licenses:

| Library | License |
|---|---|
| [NumPy](https://numpy.org), [SciPy](https://scipy.org), [scikit-image](https://scikit-image.org) | BSD-3-Clause |
| [Pillow](https://python-pillow.github.io) | MIT-CMU |
| [OpenCV](https://opencv.org) | Apache-2.0 |
| [PySide6](https://doc.qt.io/qtforpython-6/) (only for the graphical interface) | LGPL-3.0, GPL-2.0 or GPL-3.0 |

# Puzzle Solving

Take a photo of jigsaw pieces with your phone and see where each one goes on the box picture.

## Status

**Phase 1 — Python prototype** works from the command line, and its results are published as a
view-only website. Photos are processed here and the results pushed to the site.

First test (Yetch *Summer Day on the River*, 501 pieces, one photo of ~500 pieces from far away):
about 70 shapes found, 25–33 placements (borderline matches come and go with small changes to the
photo). Pieces with a landmark (canoe, tree stump, crossed sticks, marked
boulder, red flowers) are placed reliably; plain water/rock pieces mostly aren't yet. The main
limit is detail: in that photo each piece is only ~50 px wide on the box.

## Website

**https://fammyfams.github.io/puzzle-solving/** — view-only: anyone can look, nobody can upload.
Tap a numbered piece to zoom both pictures to the piece and the spot it goes.

To add or update a puzzle:

```bash
# photos/<puzzle-name>/ holds info.json, box.jpg and pieces-1.jpg, pieces-2.jpg, ...
python build_site.py      # runs the matcher, writes site/puzzles.json + images
git push                  # pushing to main publishes site/ via .github/workflows/pages.yml
```

### Design notes

The site follows these skills (read, not vendored):
[frontend-design](https://github.com/anthropics/skills/tree/main/skills/frontend-design) (look and type taken from the puzzle box),
[mobile-responsive-ux](https://github.com/jacob-balslev/skills) and
[mobile-design / touch psychology](https://github.com/davila7/claude-code-templates) (thumb zone, gestures with visible
alternatives, haptics), [platform-design-skills](https://github.com/ehmo/platform-design-skills) (Apple HIG + web rules:
safe areas, skeleton loading, never block the back swipe), [ui-ux-pro-max](https://github.com/nextlevelbuilder/ui-ux-pro-max-skill)
and Vercel's [Web Interface Guidelines](https://github.com/vercel-labs/web-interface-guidelines) (accessibility checklist).

On a phone it is one screen with no scrolling: title bar, the two pictures, and a bar along the bottom edge with the
pieces and the turn hint. Swipe that bar left/right to step through pieces (the arrows do the same). The ⓘ button
opens the details. "Add to Home Screen" opens it full-screen like an app.

Building: after you put a piece in, tap **Placed it**. Its spot is shaded on the box and the next suggestion is a piece
that goes next to the ones you have placed, so the puzzle grows outward from what is done instead of jumping around.
Progress is saved on the phone (localStorage); **Start over** in the ⓘ panel clears it.

## Run it on the command line

```bash
pip install -r requirements.txt
python locate.py box.jpg pieces.jpg -o result.jpg --json result.json
```

`result.jpg` shows your pieces numbered on the left and where they go on the box art on the right.
The terminal lists each placement with a confidence and a turn hint ("turn 90° clockwise").

### Taking good photos

- **Box:** straight on, art filling the frame, no glare from ceiling lights.
- **Pieces:** face-up on a plain **dark** surface, 15–25 per photo, not touching, phone held flat
  about a foot above, no flash.

## How it works

1. **Box art** (`puzzle_solver/reference.py`) — finds the printed puzzle on the box (largest bright,
   colorful region), crops it, and keeps a mask of where pieces can go.
2. **Pieces** (`segment.py`) — cuts pieces out of the dark background by color.
3. **Features** (`features.py`) — SIFT keypoints on both images (contrast-evened, 2× upscaled, RootSIFT).
4. **Match** (`match.py`) — matches keypoints, then RANSAC finds the position, rotation and size most
   matches agree on. Groups of touching pieces get several placements, peeled off one at a time.
   A placement is rejected if it lands off the puzzle or its size disagrees with the other pieces.
5. **Draw** (`render.py`) — numbered outlines in the photo and on the box art.

## Plan

| Phase | What | |
|---|---|---|
| 0 | Research, first test on real photos | done |
| 1 | Python prototype (`locate.py`) | done |
| 2 | Stitch box close-ups into one sharp reference, edge-shape check for plain pieces, top-3 spots when unsure | next |
| 3 | Public results page on GitHub Pages | done |
| 3b | Optional "try it on your own puzzle" in the browser (Pyodide + OpenCV, photos stay on the visitor's phone) | maybe |
| 4 | Live camera mode, sort a whole tray at once | |

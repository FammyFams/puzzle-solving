# Puzzle Solving

Take a photo of jigsaw pieces with your phone and see where each one goes on the box picture.

## Status

**Phase 1 — Python prototype.** Works from the command line on a box photo + a pieces photo.
The phone web page (Phase 3) will run this same Python code in the browser with
[Pyodide](https://pyodide.org), so no server is needed and photos never leave the phone.

First test (Yetch *Summer Day on the River*, 501 pieces, one photo of ~500 pieces from far away):
70 blobs found, 33 placements. Pieces with a landmark (canoe, tree stump, crossed sticks, marked
boulder, red flowers) are placed reliably; plain water/rock pieces mostly aren't yet. The main
limit is detail: in that photo each piece is only ~50 px wide on the box.

## Run it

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
| 3 | Phone web page on GitHub Pages (Pyodide + OpenCV in the browser) | |
| 4 | Live camera mode, sort a whole tray at once | |

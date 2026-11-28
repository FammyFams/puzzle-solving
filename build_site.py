#!/usr/bin/env python3
"""Run the piece finder on every puzzle in photos/ and write the website data into site/.

    photos/<puzzle-name>/info.json      title, maker, pieces, note
    photos/<puzzle-name>/box.jpg        photo of the box
    photos/<puzzle-name>/pieces-*.jpg   photos of loose pieces

site/index.html is the page itself; this script only (re)writes site/puzzles.json
and the images + outlines under site/puzzles/.
"""
import datetime
import json
import pathlib
import shutil

import cv2
import numpy as np

from puzzle_solver import find_pieces, load_reference, locate, numbered, turn_hint

ROOT = pathlib.Path(__file__).resolve().parent
PHOTOS, SITE = ROOT / "photos", ROOT / "site"
MAX_W = 1400  # width of the images published on the site


def save_jpg(img, path):
    s = min(1.0, MAX_W / img.shape[1])
    if s < 1:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return s, [img.shape[1], img.shape[0]]


def outline(contour, M=None, scale=1.0):
    c = cv2.approxPolyDP(contour, 1.5, True).astype(np.float32)
    if M is not None:
        c = cv2.transform(c, M)
    return [[round(float(x) * scale, 1), round(float(y) * scale, 1)] for x, y in c.reshape(-1, 2)]


def build_puzzle(folder: pathlib.Path):
    info = json.loads((folder / "info.json").read_text())
    out = SITE / "puzzles" / folder.name
    out.mkdir(parents=True)
    ref = load_reference(cv2.imread(str(folder / "box.jpg")))
    art_scale, art_size = save_jpg(ref.art, out / "box.jpg")

    photos = []
    for path in sorted(folder.glob("pieces-*.jpg")):
        img = cv2.imread(str(path))
        cv2.setRNGSeed(0)
        mask, contours = find_pieces(img)
        placements = locate(ref, img, mask, contours)
        s, size = save_jpg(img, out / path.name)
        counts = {}
        for p in placements:
            counts[p.status] = counts.get(p.status, 0) + 1
        rows = [dict(n=n, confidence=p.confidence, inliers=p.inliers, in_group=p.in_group,
                     turn=turn_hint(p.rotation_deg),
                     photo_outline=outline(p.contour, None, s),
                     art_outline=outline(p.contour, p.M, art_scale))
                for n, p in numbered(placements)]
        photos.append(dict(photo=path.name, photo_size=size, shapes_found=len(contours),
                           counts=counts, placements=rows))
        print(f"{folder.name}/{path.name}: {len(contours)} shapes, {len(rows)} placed")
    return dict(slug=folder.name, **info, box="box.jpg", box_size=art_size, photos=photos)


def main():
    shutil.rmtree(SITE / "puzzles", ignore_errors=True)
    puzzles = [build_puzzle(d) for d in sorted(PHOTOS.iterdir()) if (d / "info.json").exists()]
    data = dict(updated=datetime.date.today().isoformat(), puzzles=puzzles)
    (SITE / "puzzles.json").write_text(json.dumps(data, separators=(",", ":")))
    print(f"wrote site/puzzles.json ({len(puzzles)} puzzle(s))")


if __name__ == "__main__":
    main()

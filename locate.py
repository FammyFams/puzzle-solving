#!/usr/bin/env python3
"""Show where puzzle pieces go.

    python locate.py BOX_PHOTO PIECES_PHOTO [-o result.jpg] [--json result.json]

BOX_PHOTO     photo of the box picture (straight on, art filling most of the frame)
PIECES_PHOTO  photo of pieces lying face-up on a plain dark surface, not touching
"""
import argparse
import json
import sys
import time

import cv2

from puzzle_solver import draw, find_pieces, load_reference, locate, numbered, turn_hint


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("box")
    ap.add_argument("pieces")
    ap.add_argument("-o", "--out", default="result.jpg", help="output image (default: result.jpg)")
    ap.add_argument("--json", help="also write the placements as JSON")
    ap.add_argument("--crop", help="box art crop x0,y0,x1,y1 in box-photo pixels (default: automatic)")
    ap.add_argument("--min-inliers", type=int, default=6)
    ap.add_argument("--show-rejected", action="store_true", help="outline unplaced pieces in gray")
    a = ap.parse_args(argv)

    box, photo = cv2.imread(a.box), cv2.imread(a.pieces)
    if box is None or photo is None:
        sys.exit(f"could not read {a.box if box is None else a.pieces}")
    cv2.setRNGSeed(0)

    t = time.time()
    ref = load_reference(box, crop=tuple(int(v) for v in a.crop.split(",")) if a.crop else None)
    mask, contours = find_pieces(photo)
    placements = locate(ref, photo, mask, contours, min_inliers=a.min_inliers)
    secs = time.time() - t

    cv2.imwrite(a.out, draw(ref, photo, contours, placements, show_rejected=a.show_rejected))

    counts = {}
    for p in placements:
        counts[p.status] = counts.get(p.status, 0) + 1
    groups = len({p.blob_index for p in placements if p.in_group})
    print(f"{len(contours)} blobs found ({groups} groups of touching pieces), {counts.get('placed', 0)} placed "
          f"({', '.join(f'{k} {v}' for k, v in sorted(counts.items()) if k != 'placed')}) in {secs:.1f}s")
    rows = []
    h, w = ref.art.shape[:2]
    for n, p in numbered(placements):
        c = p.contour
        cx, cy = cv2.transform(c.astype("float32"), p.M).reshape(-1, 2).mean(0)
        rows.append(dict(number=n, confidence=p.confidence, in_group=p.in_group, inliers=p.inliers, matches=p.matches,
                         turn=turn_hint(p.rotation_deg), rotation_deg=round(p.rotation_deg, 1),
                         scale=round(p.scale, 3), on_puzzle=round(p.on_puzzle, 2),
                         art_center=[round(float(cx), 1), round(float(cy), 1)],
                         art_center_frac=[round(float(cx) / w, 3), round(float(cy) / h, 3)]))
        print(f"  #{n:<3} {p.confidence:<6} inliers {p.inliers:<3} {'(in group) ' if p.in_group else ''}{turn_hint(p.rotation_deg)}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(dict(blobs_found=len(contours), groups=groups, counts=counts, placements=rows), f, indent=2)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()

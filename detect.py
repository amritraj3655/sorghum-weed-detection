"""Mark every plant in a photo as CROP or WEED, with its category and confidence.

    python detect.py photo.jpg                       marked photo and table go to sorghum_results/detections
    python detect.py folder_of_photos --conf 0.6     hide plants the model is less than 60% sure of
    python detect.py photo.jpg --weights C2_best.pt  a classifier gives one answer for the whole photo, without boxes
"""
import argparse
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO
from prepare_data import tiles

HERE = Path(__file__).resolve().parent
KIND = [('CROP', 'Sorghum'), ('WEED', 'Grass'), ('WEED', 'Broadleaf')]
COLOUR = [(60, 160, 40), (0, 120, 230), (50, 50, 210)]               # crop green, grass orange, broadleaf red


def join(found):
    """Neighbouring tiles overlap, so one plant can be found twice. found: tile, class, confidence,
    x1, y1, x2, y2, and whether the box is cut off by the edge of its tile."""
    kept = []
    for f in sorted(found, key=lambda f: -f[2]):
        for k in kept:
            if f[0] in k[0]:
                continue                                             # within one tile the model has already removed doubles
            w, h = min(f[5], k[5]) - max(f[3], k[3]), min(f[6], k[6]) - max(f[4], k[4])
            both = max(0, w) * max(0, h)
            a, b = (f[5] - f[3]) * (f[6] - f[4]), (k[5] - k[3]) * (k[6] - k[4])
            if f[1] == k[1] and both > (.2 if f[7] and k[7] else .6) * min(a, b):    # same plant, cut off: use the full extent
                k[3:7] = [min(f[3], k[3]), min(f[4], k[4]), max(f[5], k[5]), max(f[6], k[6])]
                k[0] |= {f[0]}
                break
            if both > .5 * (a + b - both):                           # same place, two categories: keep the more confident one
                break
        else:
            kept.append([{f[0]}, *f[1:]])
    return [k[1:7] for k in kept]


def detect(model, img, conf=.4, n=1):
    """Return a list of [class, confidence, x1, y1, x2, y2]. The whole photo is checked at once, at 832 px. On the validation
    photos this counted plants better than n x n tiles, where one large plant often got several boxes."""
    h, w = img.shape[:2]
    found = []
    for i, (_, tile, _) in enumerate(tiles(img, [], n)):
        x0, y0 = max(0, int((i % n - .1) * w / n)), max(0, int((i // n - .1) * h / n))
        k = min(1, 1280 / max(tile.shape[:2]))                       # training photos were stored at 1280 px
        small = cv2.resize(tile, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else tile
        for b in model.predict(small, imgsz=832 if n == 1 else 416, conf=conf, agnostic_nms=True, device='cpu', verbose=False)[0].boxes:
            x1, y1, x2, y2 = (b.xyxy[0] / k).tolist()
            th, tw = tile.shape[:2]
            cut = (x0 > 0 and x1 < .01 * tw) or (y0 > 0 and y1 < .01 * th) or \
                  (x0 + tw < w and x2 > .99 * tw) or (y0 + th < h and y2 > .99 * th)
            found.append((i, int(b.cls), float(b.conf), x1 + x0, y1 + y0, x2 + x0, y2 + y0, cut))
    return join(found)


def draw(img, plants):
    k = 1600 / max(img.shape[:2])
    out = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    for c, conf, *box in plants:
        x1, y1, x2, y2 = (round(v * k) for v in box)
        cv2.rectangle(out, (x1, y1), (x2, y2), COLOUR[c], 2)
    for c, conf, *box in plants:                                     # labels last, so no box covers them
        text = f'{KIND[c][0]} - {KIND[c][1]} {conf:.2f}'
        (w, h), _ = cv2.getTextSize(text, 0, .5, 1)
        x = max(0, min(round(box[0] * k), out.shape[1] - w - 6))
        y = max(h + 8, round(box[1] * k))
        cv2.rectangle(out, (x, y - h - 8), (x + w + 6, y), COLOUR[c], -1)
        cv2.putText(out, text, (x + 3, y - 5), 0, .5, (255, 255, 255), 1, cv2.LINE_AA)
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('source', type=Path, help='a photo or a folder')
    p.add_argument('--weights', type=Path, default=Path('D2_best.pt'), help='file name in sorghum_results, or a full path')
    p.add_argument('--conf', type=float, default=.4)
    p.add_argument('--tiles', type=int, default=1, help='cut the photo into N x N parts, for very small plants (default: 1, the whole photo)')
    p.add_argument('--out', type=Path, default=HERE / 'sorghum_results' / 'detections')
    a = p.parse_args()
    weights = a.weights if a.weights.exists() else HERE / 'sorghum_results' / a.weights
    if not weights.exists():
        p.error(f'{weights} not found. Train the model first.')
    photos = [a.source] if a.source.is_file() else sorted(
        f for f in a.source.glob('*') if f.suffix.lower() in ('.jpg', '.jpeg', '.png'))
    if not photos:
        p.error(f'no photos in {a.source}')
    model = YOLO(weights)
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in photos:
        img = cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            print(f'{f.name}: cannot be read, skipped')
            continue
        if model.task == 'classify':
            r = model.predict(img, imgsz=224, device='cpu', verbose=False)[0].probs
            rows.append(dict(photo=f.name, type=KIND[r.top1][0], category=KIND[r.top1][1], confidence=round(float(r.top1conf), 3)))
            print(f'{f.name}: {KIND[r.top1][0]} - {KIND[r.top1][1]} {float(r.top1conf):.2f}')
            continue
        plants = detect(model, img, a.conf, a.tiles)
        cv2.imencode('.jpg', draw(img, plants))[1].tofile(a.out / f'{f.stem}_marked.jpg')
        rows += [dict(photo=f.name, plant=i, type=KIND[c][0], category=KIND[c][1], confidence=round(conf, 3),
                      **dict(zip(('x1', 'y1', 'x2', 'y2'), map(round, box)))) for i, (c, conf, *box) in enumerate(plants, 1)]
        count = [sum(q[0] == c for q in plants) for c in range(3)]
        print(f'{f.name}: {count[0]} crop, {count[1] + count[2]} weeds ({count[1]} grass, {count[2]} broadleaf)')
    columns = ['photo', 'type', 'category', 'confidence'] if model.task == 'classify' else \
              ['photo', 'plant', 'type', 'category', 'confidence', 'x1', 'y1', 'x2', 'y2']
    pd.DataFrame(rows, columns=columns).to_csv(a.out / 'plants.csv', index=False)
    print('Saved in', a.out)

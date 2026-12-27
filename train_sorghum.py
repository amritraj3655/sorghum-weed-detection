"""Train and test the sorghum models on this laptop. Stop any time with Ctrl+C; run the same command again to continue.

    python train_sorghum.py --prepare cls        copy the classification photos into YOLO's folder layout
    python train_sorghum.py --prepare det        download the outlined photos (3 GB), make boxes and tiles
    python train_sorghum.py --prepare clean      make the photo set for CD (after cls and det)
    python train_sorghum.py C1 C2                train runs, one after another
    python train_sorghum.py --results            test every finished run

Classifier (one answer per photo)      C1 YOLOv8n   C2 hybrid   (C1_s1, C1_s2, C2_s1, C2_s2 repeat them with other seeds)
                                       CD hybrid, trained without photos from the detector's val and test sets
Detector (a box on every plant)        D1 YOLOv8n   D2 hybrid   D3 hybrid starting from the CD backbone

Most of the outlined photos are also in the classification dataset. D3 therefore starts from CD, not C2:
otherwise it would be tested on photos that its backbone has already seen.
"""
import argparse, ctypes, json, os, random, shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO
import prepare_data

HERE = Path(__file__).resolve().parent
SOURCE = HERE / 'SorghumWeedDataset_Classification' / 'SorghumWeedDataset_Classification'
CLASSES = ['Sorghum', 'Grass', 'Broadleaf']             # class 0 is the crop in both datasets
RUNS = ['C1', 'C2', 'CD', 'D1', 'D2', 'D3', 'C1_s1', 'C2_s1', 'C1_s2', 'C2_s2']


def prepare_cls(a):
    if a.cls.exists():
        raise SystemExit(f'{a.cls} already exists.')
    tmp = a.cls.with_name(a.cls.name + '.part')
    shutil.rmtree(tmp, ignore_errors=True)
    # YOLO needs the name "val". With "Validate" it would silently use the test photos for validation.
    for old, new in (('Train', 'train'), ('Validate', 'val'), ('Test', 'test')):
        shutil.copytree(SOURCE / old, tmp / new)
    tmp.rename(a.cls)
    for folder in sorted(a.cls.glob('*/*')):
        print(folder.relative_to(a.cls), len(list(folder.iterdir())))


def build_tiles(raw, out, n=3):
    """Cut each photo into n x n overlapping tiles. A plant that crosses a tile edge gets a box around its visible part,
    taken from its outline, unless only a small fragment is visible."""
    def one(job):
        split, path, regions = job
        img = cv2.imread(str(path))
        h, w = img.shape[:2]
        plants = []
        for r in regions:                                              # outlines are drawn at quarter size to save memory
            xy = np.stack([r['shape_attributes']['all_points_x'], r['shape_attributes']['all_points_y']], 1)
            mask = np.zeros((h // 4 + 1, w // 4 + 1), np.uint8)
            cv2.fillPoly(mask, [np.round(xy / 4).astype(np.int32)], 1)
            x, y, bw, bh = cv2.boundingRect(mask)
            plants.append((prepare_data.SORGHUM_CLASS[r['region_attributes']['classname']], x, y, mask[y:y + bh, x:x + bw].copy()))
        for i, (name, tile, _) in enumerate(prepare_data.tiles(img, [], n)):
            th, tw = tile.shape[:2]
            x0, y0 = max(0, int((i % n - .1) * w / n)) / 4, max(0, int((i // n - .1) * h / n)) / 4
            lines = []
            for c, x, y, mask in plants:
                ys, xs = np.nonzero(mask)
                xs, ys = xs + x - x0, ys + y - y0
                seen = (xs >= 0) & (ys >= 0) & (xs < tw / 4) & (ys < th / 4)
                if seen.sum() and (seen.mean() >= .4 or seen.sum() >= .004 * tw * th / 16):
                    x1, x2 = xs[seen].min() * 4 / tw, min(1, (xs[seen].max() + 1) * 4 / tw)
                    y1, y2 = ys[seen].min() * 4 / th, min(1, (ys[seen].max() + 1) * 4 / th)
                    lines.append(f'{c} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}')
            k = min(1, prepare_data.MAX_SIDE / max(th, tw))
            stem = f'{path.stem.replace(" ", "")}_{name}'
            cv2.imwrite(str(out / 'images' / split / f'{stem}.jpg'), cv2.resize(tile, None, fx=k, fy=k, interpolation=cv2.INTER_AREA),
                        [cv2.IMWRITE_JPEG_QUALITY, 92])
            (out / 'labels' / split / f'{stem}.txt').write_text('\n'.join(lines))

    jobs = []
    for split, folder in (('train', 'Train'), ('val', 'Validate'), ('test', 'Test')):
        (out / 'images' / split).mkdir(parents=True)
        (out / 'labels' / split).mkdir(parents=True)
        d = raw / 'SorghumWeedDataset_Segmentation' / folder
        jobs += [(split, d / v['filename'], v['regions']) for v in json.loads(next(d.glob('*_json.json')).read_text()).values()]
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(one, jobs))


def prepare_det(a):
    if a.det.exists():
        raise SystemExit(f'{a.det} already exists.')
    raw = a.work / 'raw'
    raw.mkdir(exist_ok=True)
    prepare_data.download_sorghum(raw)
    tmp = a.det.with_name(a.det.name + '.part')
    shutil.rmtree(tmp, ignore_errors=True)
    build_tiles(raw, tmp)
    tmp.rename(a.det)
    label = lambda p: a.det / 'labels' / Path(p).parent.name / (Path(p).stem + '.txt')
    for split in ('train', 'val', 'test'):
        paths = [str(p) for p in sorted((a.det / 'images' / split).glob('*.jpg'))]
        if split == 'train':                            # keep only a few tiles without plants
            empty = [p for p in paths if not label(p).read_text().strip()]
            drop = set(random.Random(0).sample(empty, max(0, len(empty) - 150)))
            paths = [p for p in paths if p not in drop]
        (a.det / f'{split}.txt').write_text('\n'.join(paths))
        boxes = [int(l.split()[0]) for p in paths for l in label(p).read_text().splitlines()]
        print(split, len(paths), 'tiles;', {n: boxes.count(i) for i, n in enumerate(CLASSES)})
    (a.det / 'data.yaml').write_text(f'path: {a.det.as_posix()}\ntrain: train.txt\nval: val.txt\ntest: test.txt\n'
                                     f'nc: 3\nnames: {CLASSES}\n')


def prepare_clean(a):
    """Copy the classification photos, leaving out every train/val photo that is also in the detector's val or test set."""
    if a.clean.exists():
        raise SystemExit(f'{a.clean} already exists.')

    def small(img):
        v = cv2.resize(img, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
        return (v - v.mean()) / (v.std() + 1e-6)

    raw = a.work / 'raw' / 'SorghumWeedDataset_Segmentation'
    held = [p for s in ('Validate', 'Test') for p in sorted((raw / s).iterdir()) if p.suffix.lower() in ('.jpg', '.jpeg', '.png')]
    photos = sorted(a.cls.glob('*/*/*.jp*g'))
    A = np.array([small(cv2.imread(str(p), cv2.IMREAD_REDUCED_COLOR_8)) for p in held])
    B = np.array([small(cv2.imread(str(p))) for p in photos])
    like = (A @ B.T / A.shape[1]).max(0)                               # 1 = identical; different photos stay below about 0.8
    tmp = a.clean.with_name(a.clean.name + '.part')
    shutil.rmtree(tmp, ignore_errors=True)
    left_out = []
    for p, s in zip(photos, like):
        name = p.relative_to(a.cls)
        if s > .85 and name.parts[0] != 'test':
            left_out.append((name.as_posix(), round(float(s), 4)))
            continue
        (tmp / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(p, tmp / name)
    pd.DataFrame(left_out, columns=['photo', 'similarity']).to_csv(tmp / 'left_out.csv', index=False)
    tmp.rename(a.clean)
    print(f'{len(held)} detector val/test photos; {len(left_out)} classification photos left out')
    print('similarity of the kept photos: highest', round(float(like[like <= .85].max()), 3), '; of those left out: lowest',
          min((s for _, s in left_out), default=None))


def train(run, a):
    folder = a.runs / run
    if (folder / 'DONE').exists():
        print(run, 'is already finished')
        return
    last = folder / 'weights' / 'last.pt'
    if last.exists():
        if torch.load(last, map_location='cpu', weights_only=False)['epoch'] >= 0:       # -1 means training had ended
            print('Continuing', run)
            YOLO(last).train(resume=True)
    else:
        kind, seed = run[:2], int(run[-1]) if '_s' in run else 0
        common = dict(device='cpu', workers=2, patience=0, seed=seed, fraction=a.fraction,
                      project=str(a.runs), name=run, exist_ok=True)
        if kind[0] == 'C':
            model = YOLO('yolov8n-cls.yaml' if kind == 'C1' else HERE / 'yolov8n-hybrid-cls.yaml').load('yolov8n-cls.pt')
            model.train(data=str(a.clean if kind == 'CD' else a.cls), epochs=a.epochs or 30, imgsz=224, batch=32, **common)
        else:
            model = YOLO('yolov8n.yaml' if kind == 'D1' else HERE / 'yolov8n-hybrid.yaml').load('yolov8n.pt')
            if kind == 'D3':
                if not (a.runs / 'CD' / 'DONE').exists():
                    raise SystemExit('D3 starts from CD. Train CD first.')
                model.load(a.runs / 'CD' / 'weights' / 'best.pt')
            model.train(data=str(a.det / 'data.yaml'), epochs=a.epochs or 50, imgsz=416, batch=8, **common)
    (folder / 'DONE').touch()


def scores(true, pred):
    m = np.zeros((3, 3), int)
    np.add.at(m, (true, pred), 1)
    precision, recall = m.diagonal() / np.maximum(m.sum(0), 1), m.diagonal() / m.sum(1)
    return m, precision, recall, 2 * precision * recall / np.maximum(precision + recall, 1e-9)


def test_classifiers(a):
    files = sorted((a.cls / 'test').glob('*/*'))
    true = np.array([int(p.parent.name[5]) for p in files])                    # "Class0_Sorghum" is 0
    photos = [cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR) for p in files]
    grey = [cv2.cvtColor(cv2.cvtColor(i, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR) for i in photos]
    rows = []
    for run in [r for r in RUNS if r[0] == 'C' and (a.runs / r / 'DONE').exists()]:
        best = a.runs / run / 'weights' / 'best.pt'
        shutil.copy(best, a.out / f'{run}_best.pt')
        model = YOLO(best)
        prob = {k: np.concatenate([[r.probs.data.numpy() for r in model.predict(x[i:i + 32], imgsz=224, device='cpu', verbose=False)]
                                   for i in range(0, len(x), 32)]) for k, x in (('colour', photos), ('grey', grey))}
        pred = prob['colour'].argmax(1)
        m, p, r, f = scores(true, pred)
        library = model.val(data=str(a.cls), split='test', imgsz=224, batch=32, workers=0, device='cpu',
                            project=str(a.runs / 'tests'), name=run, exist_ok=True, verbose=False)
        row = dict(run=run, accuracy=(pred == true).mean(), library_accuracy=library.top1, macro_F1=f.mean(),
                   grey_accuracy=(prob['grey'].argmax(1) == true).mean(), ms_per_image=library.speed['inference'])
        for i, n in enumerate(CLASSES):
            row.update({f'{n} precision': p[i], f'{n} recall': r[i], f'{n} F1': f[i]})
        rows.append(row)
        pd.DataFrame(m, [f'true {n}' for n in CLASSES], [f'predicted {n}' for n in CLASSES]).to_csv(a.out / f'{run}_confusion.csv')
        pd.DataFrame(dict(photo=[x.name for x in files], true=[CLASSES[i] for i in true], predicted=[CLASSES[i] for i in pred],
                          confidence=prob['colour'].max(1).round(4))).to_csv(a.out / f'{run}_predictions.csv', index=False)
        wrong = [i for i in np.argsort(-prob['colour'].max(1)) if pred[i] != true[i]][:30]                # most confident mistakes first
        cells = []
        for i in wrong:
            cell = np.full((270, 230, 3), 255, np.uint8)
            cell[:224, 3:227] = photos[i]
            cv2.putText(cell, f'is {CLASSES[true[i]]}', (4, 242), 0, .45, (0, 0, 0), 1, cv2.LINE_AA)
            cv2.putText(cell, f'said {CLASSES[pred[i]]} {prob["colour"][i].max():.2f}', (4, 262), 0, .45, (0, 0, 200), 1, cv2.LINE_AA)
            cells.append(cell)
        if cells:
            cells += [np.full_like(cells[0], 255)] * (-len(cells) % 6)
            cv2.imwrite(str(a.out / f'{run}_wrong.jpg'), np.vstack([np.hstack(cells[i:i + 6]) for i in range(0, len(cells), 6)]))
    return rows


def test_detectors(a):
    rows = []
    for run in [r for r in RUNS if r[0] == 'D' and (a.runs / r / 'DONE').exists()]:
        best = a.runs / run / 'weights' / 'best.pt'
        shutil.copy(best, a.out / f'{run}_best.pt')
        for split in ('val', 'test'):
            m = YOLO(best).val(data=str(a.det / 'data.yaml'), split=split, imgsz=416, batch=8, workers=0, device='cpu',
                               project=str(a.runs / 'tests'), name=f'{run}_{split}', exist_ok=True, verbose=False)
            row = dict(run=run, split=split, precision=m.box.mp, recall=m.box.mr, mAP50=m.box.map50, mAP50_95=m.box.map,
                       ms_per_tile=m.speed['inference'])
            for i, c in enumerate(m.box.ap_class_index):
                row.update({f'{CLASSES[c]} precision': m.box.p[i], f'{CLASSES[c]} recall': m.box.r[i], f'{CLASSES[c]} mAP50': m.box.ap50[i]})
            rows.append(row)
    return rows


def results(a):
    a.out.mkdir(exist_ok=True)
    for name, rows in (('classifier', test_classifiers(a)), ('detector', test_detectors(a))):
        if rows:
            table = pd.DataFrame(rows).round(4)
            table.to_csv(a.out / f'{name}_results.csv', index=False)
            print(f'\n{name}\n{table.T.to_string(header=False)}')
            if name == 'classifier':
                s = table.assign(model=table.run.str[:2]).groupby('model')[['accuracy', 'macro_F1', 'grey_accuracy']].agg(['mean', 'std', 'count'])
                print(s.round(4).to_string())


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('run', nargs='*', help=' '.join(RUNS))
    p.add_argument('--work', type=Path, default='C:/weed', help='data and training output, outside OneDrive')
    p.add_argument('--runs', default='runs', help='name of the training output folder')
    p.add_argument('--out', type=Path, default=HERE / 'sorghum_results')
    p.add_argument('--prepare', choices=['cls', 'det', 'clean'])
    p.add_argument('--results', action='store_true')
    p.add_argument('--epochs', type=int, help='default: 30 for classifiers, 50 for detectors')
    p.add_argument('--fraction', type=float, default=1.0, help='share of the training photos, for quick trials')
    a = p.parse_args()
    if unknown := set(a.run) - set(RUNS):
        p.error(f'unknown run {unknown}')
    a.work, a.out = a.work.resolve(), a.out.resolve()
    a.cls, a.det, a.clean, a.runs = a.work / 'sorghum_cls', a.work / 'sorghum_det', a.work / 'sorghum_cls_clean', a.work / a.runs
    os.chdir(a.work)                                                  # keeps downloaded weights out of OneDrive
    if os.name == 'nt':
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)    # no automatic sleep while this runs
    if a.prepare:
        {'cls': prepare_cls, 'det': prepare_det, 'clean': prepare_clean}[a.prepare](a)
    for r in a.run:
        train(r, a)
    if a.results:
        results(a)

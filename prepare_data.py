"""Download both datasets and build YOLO-format training sets.

Run this on Colab or Kaggle, not in OneDrive: the raw data is about 11 GB.
    python prepare_data.py --work /content/data

Images are written in two versions:
    raw   whole images
    norm  sorghum photos cut into 3x3 tiles, so plants are about as large as in the US images
Dataset files (each lists its own train/val/test images):
    all_raw.yaml, all_norm.yaml         all 9 crops, 3 classes
    unseen_raw.yaml, unseen_norm.yaml   train on 8 US crops, test on sorghum, 2 classes
"""
import argparse, collections, json, random, re, shutil, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import numpy as np

API = 'https://data.mendeley.com/public-api/datasets/mthv4ppwyw'
SORGHUM = ('https://data.mendeley.com/public-files/datasets/y9bmtf4xmr/files/'
           '42fb7b7b-0ac2-472c-8c5b-1ce8d665cdb6/file_downloaded')
US_WEEDS = {5, 6, 8, 9, 12}          # horseweed, kochia, ragweed, redroot pigweed, waterhemp: all broadleaf
CROP, GRASS, BROADLEAF = 0, 1, 2
SORGHUM_CLASS = {'Sorghum': CROP, 'Grass': GRASS, 'BLweed': BROADLEAF}
MAX_SIDE = 1280
SPLITS = {'train': .7, 'val': .2, 'test': .1}


def fetch(url, dest=None, tries=4):
    for n in range(tries):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'dataset-prep/1.0'})
            with urllib.request.urlopen(req, timeout=60) as r:
                if dest is None:
                    return json.load(r)
                tmp = dest.with_name(dest.name + '.part')
                with open(tmp, 'wb') as f:
                    shutil.copyfileobj(r, f, 1 << 20)
                tmp.replace(dest)
                return
        except OSError:
            if n == tries - 1:
                raise


def download_us(raw, limit):
    jobs = []
    for folder in fetch(f'{API}/folders/2'):
        if not folder.get('parent_id'):
            continue
        files = fetch(f'{API}/files?folder_id={folder["id"]}&version=2')
        stems = sorted({Path(f['filename']).stem for f in files} - {'classes'})[:limit]
        out = raw / 'us' / folder['name']
        out.mkdir(parents=True, exist_ok=True)
        jobs += [(f['content_details']['download_url'], out / f['filename']) for f in files
                 if Path(f['filename']).stem in stems and not (out / f['filename']).exists()]
    print(f'US dataset: {len(jobs)} files to download')
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(lambda j: fetch(*j), jobs))


def download_sorghum(raw):
    if (raw / 'SorghumWeedDataset_Segmentation').exists():
        return
    z = raw / 'sorghum.zip'
    if not z.exists():
        print('Sorghum dataset: downloading 3 GB')
        fetch(SORGHUM, z)
    with zipfile.ZipFile(z) as f:
        f.extractall(raw)


def split_blocks(files, gap_ms=20000, seed=0):
    """Keep photos taken close together in the same split, so near-duplicates cannot leak into the test set."""
    stamp = lambda p: int(re.search(r'_(\d{13})_', p.name)[1])
    files = sorted(files, key=stamp)
    blocks = [[files[0]]]
    for a, b in zip(files, files[1:]):
        if stamp(b) - stamp(a) > gap_ms:
            blocks.append([])
        blocks[-1].append(b)
    random.Random(seed).shuffle(blocks)
    blocks.sort(key=len, reverse=True)
    out = {s: [] for s in SPLITS}
    for block in blocks:
        s = max(SPLITS, key=lambda k: SPLITS[k] * len(files) - len(out[k]))
        out[s] += block
    return out


def save(img, boxes, root, split, name):
    """boxes: class, x1, y1, x2, y2 in pixels."""
    h, w = img.shape[:2]
    k = min(1, MAX_SIDE / max(h, w))
    if k < 1:
        img = cv2.resize(img, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
    for sub, two in (('3class', False), ('2class', True)):
        ip = root / sub / 'images' / split / f'{name}.jpg'
        lp = root / sub / 'labels' / split / f'{name}.txt'
        ip.parent.mkdir(parents=True, exist_ok=True)
        lp.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(ip), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        lp.write_text('\n'.join(
            f'{min(c, 1) if two else c} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}'
            for c, x1, y1, x2, y2 in boxes))


def tiles(img, boxes, n):
    """Cut into n x n tiles with 10% overlap. Keep a box if at least 40% of it is inside the tile."""
    h, w = img.shape[:2]
    for r in range(n):
        for c in range(n):
            x0, x1 = max(0, int((c - .1) * w / n)), min(w, int((c + 1.1) * w / n))
            y0, y1 = max(0, int((r - .1) * h / n)), min(h, int((r + 1.1) * h / n))
            kept = []
            for k, a, b, d, e in boxes:
                p, q, s, t = max(a, x0), max(b, y0), min(d, x1), min(e, y1)
                if s > p and t > q and (s - p) * (t - q) >= .4 * (d - a) * (e - b):
                    kept.append((k, p - x0, q - y0, s - x0, t - y0))
            yield f't{r}{c}', img[y0:y1, x0:x1], kept


def build_us(raw, out):
    def one(job):
        crop, split, p = job
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        boxes = []
        for line in p.with_suffix('.txt').read_text().splitlines():
            if line.strip():
                k, x, y, bw, bh = map(float, line.split())
                a, b = max(0, x - bw / 2) * w, max(0, y - bh / 2) * h
                d, e = min(1, x + bw / 2) * w, min(1, y + bh / 2) * h
                boxes.append((BROADLEAF if int(k) in US_WEEDS else CROP, a, b, d, e))
        save(img, boxes, out / 'us', split, f'{crop}__{p.stem}')
    jobs = []
    for d in sorted((raw / 'us').iterdir()):
        photos = [p for p in d.iterdir() if p.suffix.lower() == '.jpg' and p.with_suffix('.txt').exists()]
        for split, files in split_blocks(photos).items():
            jobs += [(d.name.replace(' ', '-'), split, p) for p in files]
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(one, jobs))


def build_sorghum(raw, out, n):
    # The COCO file has blank class names, so use the VIA JSON.
    def one(job):
        split, folder, item = job
        path = folder / item['filename']
        if not path.exists():
            return
        img = cv2.imread(str(path))
        boxes = []
        for r in item['regions']:
            x, y = r['shape_attributes']['all_points_x'], r['shape_attributes']['all_points_y']
            boxes.append((SORGHUM_CLASS[r['region_attributes']['classname']], min(x), min(y), max(x), max(y)))
        name = 'Sorghum__' + path.stem.replace(' ', '')
        save(img, boxes, out / 'sorghum_raw', split, name)
        for t, crop, kept in tiles(img, boxes, n):
            save(crop, kept, out / 'sorghum_norm', split, f'{name}_{t}')
    jobs = []
    for split, folder in (('train', 'Train'), ('val', 'Validate'), ('test', 'Test')):
        d = raw / 'SorghumWeedDataset_Segmentation' / folder
        jobs += [(split, d, i) for i in json.loads(next(d.glob('*_json.json')).read_text()).values()]
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(one, jobs))


def listing(out, source, sub, *splits):
    return [str(p.resolve()) for s in splits for p in sorted((out / source / sub / 'images' / s).glob('*.jpg'))]


def balance(paths, seed=0, target=200):
    """Equal images per crop. Sorghum tiles that contain grass weeds are kept first, because grass is rare."""
    groups = collections.defaultdict(list)
    for p in paths:
        groups[Path(p).name.split('__')[0]].append(p)
    rng, chosen = random.Random(seed), []
    for g in groups.values():
        rng.shuffle(g)
        def has_grass(p):
            label = Path(p.replace('images', 'labels')).with_suffix('.txt')
            return any(l.startswith('1 ') for l in label.read_text().splitlines())
        if len(g) > target:
            g.sort(key=has_grass, reverse=True)
        chosen += [g[i % len(g)] for i in range(target)]
    return chosen


def write_sets(out):
    names = {'3class': ['Crop', 'Grass_Weed', 'Broadleaf_Weed'], '2class': ['Crop', 'Weed']}
    for kind in ('raw', 'norm'):
        s = f'sorghum_{kind}'
        us, so = (lambda c, *x: listing(out, 'us', c, *x)), (lambda c, *x: listing(out, s, c, *x))
        sets = {f'all_{kind}': ('3class', us('3class', 'train') + so('3class', 'train'),
                                us('3class', 'val') + so('3class', 'val'), us('3class', 'test') + so('3class', 'test')),
                f'unseen_{kind}': ('2class', us('2class', 'train'), us('2class', 'val'), so('2class', 'train', 'val', 'test'))}
        for name, (c, train, val, test) in sets.items():
            if name == 'all_norm':
                train = balance(train)
            for part, paths in (('train', train), ('val', val), ('test', test)):
                (out / f'{name}_{part}.txt').write_text('\n'.join(paths))
            (out / f'{name}.yaml').write_text(
                f'path: {out.resolve().as_posix()}\ntrain: {name}_train.txt\nval: {name}_val.txt\ntest: {name}_test.txt\n'
                f'nc: {len(names[c])}\nnames: {names[c]}\n')
            print(f'{name}: train {len(train)}, val {len(val)}, test {len(test)}')


def check(out):
    """Report class counts, plant size and near-duplicates between splits; save sample images with boxes drawn."""
    for source in ('us', 'sorghum_raw', 'sorghum_norm'):
        count, size = collections.Counter(), []
        for p in (out / source / '3class' / 'labels').rglob('*.txt'):
            for l in p.read_text().splitlines():
                v = l.split()
                count[int(v[0])] += 1
                size.append((float(v[3]) * float(v[4])) ** .5)
        print(f'{source}: crop {count[0]}, grass {count[1]}, broadleaf {count[2]}, median plant size {np.median(size):.3f} of image')
    hashes = collections.defaultdict(list)
    for source in ('us', 'sorghum_raw'):
        for p in (out / source / '3class' / 'images').rglob('*.jpg'):
            g = cv2.resize(cv2.imread(str(p), 0), (17, 16), interpolation=cv2.INTER_AREA).astype(int)
            hashes[p.parent.name].append(((g[:, 1:] > g[:, :-1]).ravel(), p.name))
    close = []
    for a, b in (('train', 'val'), ('train', 'test'), ('val', 'test')):
        if hashes[a] and hashes[b]:
            A, B = (np.array([h for h, _ in hashes[k]], dtype=np.float32) for k in (a, b))
            d = A @ (1 - B).T + (1 - A) @ B.T
            close += [(int(d[i, j]), hashes[a][i][1], hashes[b][j][1]) for i, j in zip(*np.where(d <= 20))]
    print(f'Possible near-duplicates across splits: {len(close)}')
    for c in sorted(close)[:10]:
        print('  ', *c)
    folder = out / 'check_boxes'
    folder.mkdir(exist_ok=True)
    colours = [(80, 200, 60), (0, 165, 255), (60, 60, 230)]        # crop green, grass orange, broadleaf red
    rng = random.Random(1)
    for source, k in (('us', 24), ('sorghum_raw', 8), ('sorghum_norm', 18)):
        photos = sorted((out / source / '3class' / 'images').rglob('*.jpg'))
        for p in rng.sample(photos, min(k, len(photos))):
            img = cv2.imread(str(p))
            h, w = img.shape[:2]
            for l in Path(str(p).replace('images', 'labels')).with_suffix('.txt').read_text().splitlines():
                c, x, y, bw, bh = map(float, l.split())
                cv2.rectangle(img, (int((x - bw / 2) * w), int((y - bh / 2) * h)),
                              (int((x + bw / 2) * w), int((y + bh / 2) * h)), colours[int(c)], 3)
            cv2.imwrite(str(folder / f'{source}__{p.name}'), img)
    print('Look through the images in', folder)


if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('--work', type=Path, required=True)
    a.add_argument('--tiles', type=int, default=3)
    a.add_argument('--limit', type=int, help='photos per US crop, for a quick test')
    a = a.parse_args()
    raw, out = a.work / 'raw', a.work / 'yolo'
    raw.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise SystemExit(f'{out} already exists. Delete it first if you want to rebuild.')
    download_us(raw, a.limit)
    download_sorghum(raw)
    build_us(raw, out)
    build_sorghum(raw, out, a.tiles)
    write_sets(out)
    check(out)

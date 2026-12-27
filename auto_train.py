"""Unattended training on Colab: prepares the data, trains all six runs, tests them, and retries if something fails.

    from google.colab import drive; drive.mount('/content/drive')
    !python auto_train.py

Everything is saved in Drive under weed_project. If Colab disconnects, run the same thing again and it continues.
Progress and errors: weed_project/runs/status.txt     Final table: weed_project/runs/results.csv
"""
import argparse, json, os, shutil, subprocess, sys, tarfile, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN = {'E1': ('yolov8n.yaml', 'all_raw'), 'U1': ('yolov8n.yaml', 'unseen_raw'), 'U4': ('hybrid', 'unseen_raw'),
       'E4': ('hybrid', 'all_norm'), 'E2': ('hybrid', 'all_raw'), 'E3': ('yolov8n.yaml', 'all_norm')}
EXPECT = {'all_raw': (986, 249, 137), 'unseen_raw': (784, 224, 252), 'all_norm': (1800, 449, 337), 'unseen_norm': (784, 224, 2268)}
STALL = 15 * 60          # restart a job that has printed nothing for this long
BUDGET = 3.3 * 3600      # use 100 epochs only if all six runs should fit in this time

p = argparse.ArgumentParser()
p.add_argument('--work', type=Path, default=Path('/content/data'))
p.add_argument('--drive', type=Path, default=Path('/content/drive/MyDrive/weed_project'))
p.add_argument('--imgsz', type=int, default=640)
p.add_argument('--runs', nargs='*', default=list(RUN))
p.add_argument('--epochs', type=int, help='skip the speed test and use this many')
p.add_argument('--smoke', action='store_true', help='small local test: CPU, any image counts')
p.add_argument('--job', nargs='+', help=argparse.SUPPRESS)
a = p.parse_args()
a.work, a.drive = a.work.resolve(), a.drive.resolve()
DATA, RUNS = a.work / 'yolo', a.drive / 'runs'


def lines(name, part):
    f = DATA / f'{name}_{part}.txt'
    return len(f.read_text().split('\n')) if f.exists() else 0


# ---------- jobs: each runs in its own process, so a crash cannot stop the whole script ----------
def job_train(run, epochs):
    import torch
    from ultralytics import YOLO
    model, data = RUN[run]
    model = str(HERE / 'yolov8n-hybrid.yaml') if model == 'hybrid' else model
    last = RUNS / run / 'weights' / 'last.pt'
    opts = dict(device='cpu' if a.smoke else 0, workers=2, batch=8 if a.smoke else 16, imgsz=a.imgsz, patience=0, seed=0, exist_ok=True)
    if run == 'E1' and epochs == 0:                      # speed test
        YOLO(model).load('yolov8n.pt').train(data=str(DATA / f'{data}.yaml'), epochs=2, project=str(a.work / 'timing'), name='t', plots=False, **opts)
        return
    if last.exists():
        if torch.load(last, map_location='cpu', weights_only=False)['epoch'] != -1:      # -1 means training had finished
            YOLO(last).train(resume=True)
    else:
        # Every E run gets the same number of training steps, although its image lists differ in length.
        n = max(1, round(epochs * lines('all_raw', 'train') / lines(data, 'train'))) if run[0] == 'E' else epochs
        YOLO(model).load('yolov8n.pt').train(data=str(DATA / f'{data}.yaml'), epochs=n, project=str(RUNS), name=run, **opts)
    (RUNS / run / 'DONE').touch()


def job_test(run):
    import pandas as pd
    from ultralytics import YOLO
    out = RUNS / 'tests'
    out.mkdir(exist_ok=True)
    for data in (('all_raw', 'all_norm') if run[0] == 'E' else ('unseen_raw', 'unseen_norm')):
        m = YOLO(RUNS / run / 'weights' / 'best.pt').val(data=str(DATA / f'{data}.yaml'), split='test', imgsz=a.imgsz, batch=8, workers=2,
            device='cpu' if a.smoke else 0, project=str(out), name=f'{run}_{data}', exist_ok=True)
        row = dict(run=run, test=data, precision=m.box.mp, recall=m.box.mr, mAP50=m.box.map50, mAP50_95=m.box.map, ms_per_image=m.speed['inference'])
        row.update({f'mAP50_95 {m.names[c]}': m.box.maps[c] for c in m.box.ap_class_index})
        (out / f'{run}_{data}.json').write_text(json.dumps({k: v if isinstance(v, str) else float(v) for k, v in row.items()}))
    rows = [json.loads(f.read_text()) for f in sorted(out.glob('*.json'))]
    pd.DataFrame(rows).round(3).to_csv(RUNS / 'results.csv', index=False)


# ---------- supervisor ----------
def say(*msg):
    text = time.strftime('%H:%M:%S ') + ' '.join(map(str, msg))
    print(text, flush=True)
    try:
        with open(RUNS / 'status.txt', 'a', encoding='utf8') as f:
            f.write(text + '\n')
    except OSError:
        pass            # a brief Drive error must not stop training


def epoch_rows(folder):
    try:
        return [r.split(',') for r in (folder / 'results.csv').read_text().strip().split('\n')[1:]]
    except OSError:
        return []


def supervise(cmd, name, watch=None):
    """Run a command, report each epoch, and kill it if it hangs. Returns True on success."""
    log = a.work / 'logs' / f'{name}.log'
    log.parent.mkdir(parents=True, exist_ok=True)
    seen = len(epoch_rows(watch)) if watch else 0
    with open(log, 'w', encoding='utf8') as f:
        child = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env={**os.environ, 'PYTHONUNBUFFERED': '1', 'PYTHONIOENCODING': 'utf8'})
        while child.poll() is None:
            time.sleep(1 if a.smoke else 5)
            rows = epoch_rows(watch) if watch else []
            if len(rows) > seen:
                seen = len(rows)
                say(f'{name}: epoch {seen} finished')
            if name != 'data' and time.time() - log.stat().st_mtime > STALL:
                say(name, 'printed nothing for 15 minutes, restarting it')
                child.kill()
                child.wait()
    if child.returncode == 0:
        return True
    tail = log.read_text(encoding='utf8', errors='replace').replace('\r', '\n').strip().split('\n')[-25:]
    say(f'{name} FAILED (code {child.returncode}). Last output:\n    ' + '\n    '.join(t[:300] for t in tail))
    return False


def stop_leftovers(pattern):
    """End jobs of ours that survived an interrupted cell."""
    if shutil.which('pkill'):
        subprocess.run(['pkill', '-f', pattern])
        time.sleep(2)


def job(*args):
    extra = ['--smoke'] if a.smoke else []
    return [sys.executable, str(Path(__file__).resolve()), '--work', str(a.work), '--drive', str(a.drive), '--imgsz', str(a.imgsz), *extra, '--job', *map(str, args)]


def data_ready():
    got = {k: tuple(lines(k, s) for s in ('train', 'val', 'test')) for k in EXPECT}
    return all(all(v) for v in got.values()) if a.smoke else got == EXPECT


def prepare():
    backup = a.drive / 'yolo.tar'
    for attempt in range(5):
        if data_ready():
            break
        stop_leftovers('prepare_data.py')
        shutil.rmtree(DATA, ignore_errors=True)                     # incomplete; rebuilt below
        if backup.exists() and attempt == 0:
            say('Restoring prepared data from Drive')
            try:
                with tarfile.open(backup) as t:
                    t.extractall(a.work, filter='data')
                continue
            except (OSError, tarfile.TarError) as e:
                say('Backup could not be read:', e)
                shutil.rmtree(DATA, ignore_errors=True)
        if (a.work / 'raw' / 'sorghum.zip').exists():               # extraction may have been cut short
            shutil.rmtree(a.work / 'raw' / 'SorghumWeedDataset_Segmentation', ignore_errors=True)
        say('Downloading and preparing data; files already downloaded are kept')
        if not supervise([sys.executable, str(HERE / 'prepare_data.py'), '--work', str(a.work)], 'data'):
            time.sleep(1 if a.smoke else 60)
    if not data_ready():
        say('STOPPED: the data is incomplete. Counts:', {k: tuple(lines(k, s) for s in ('train', 'val', 'test')) for k in EXPECT})
        sys.exit(1)
    say('Data ready')
    if not backup.exists():
        try:
            size = sum(f.stat().st_size for f in DATA.rglob('*') if f.is_file())
            if shutil.disk_usage(a.drive).free < 1.2 * size + 1e9:
                say(f'Drive has too little space for a {size / 1e9:.1f} GB data backup; skipping it')
                return
            part = backup.with_suffix('.part')
            with tarfile.open(part, 'w') as t:
                t.add(DATA, 'yolo')
            part.replace(backup)
            say(f'Saved prepared data to Drive ({size / 1e9:.1f} GB)')
        except OSError as e:
            say('Data backup skipped:', e)


def choose_epochs():
    f = RUNS / 'epochs.txt'
    if f.exists():
        return int(f.read_text())
    started = RUNS / 'E1' / 'args.yaml'
    if a.epochs:
        n = a.epochs
    elif started.exists():
        n = int(next(l for l in started.read_text().split('\n') if l.startswith('epochs:')).split(':')[1])
    else:
        say('Timing two epochs to choose the training length')
        n, folder = 50, a.work / 'timing' / 't'
        if supervise(job('train', 'E1', 0), 'timing', folder):
            r = epoch_rows(folder)
            sec = float(r[1][1]) - float(r[0][1])
            total = lambda e: sec * e * (4 + 2 * lines('unseen_raw', 'train') / lines('all_raw', 'train'))
            n = 100 if total(100) <= BUDGET else 50
            say(f'One epoch takes {sec:.0f} s. Using {n} epochs, about {total(n) / 3600:.1f} hours for all six runs')
    f.write_text(str(n))
    return n


def main():
    sys.stdout.reconfigure(encoding='utf8', errors='replace')
    if not a.smoke and not a.drive.parent.exists():
        sys.exit('Google Drive is not connected. Run: from google.colab import drive; drive.mount("/content/drive")')
    RUNS.mkdir(parents=True, exist_ok=True)
    a.work.mkdir(parents=True, exist_ok=True)
    say('--- started ---')
    if not a.smoke:
        if not shutil.which('nvidia-smi') or subprocess.run(['nvidia-smi', '-L']).returncode:
            say('STOPPED: no GPU. Choose Runtime > Change runtime type > T4 GPU')
            sys.exit(1)
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'ultralytics==8.4.198'])
        stop_leftovers('auto_train.py.*--job')
        for name in ('auto_train.py', 'prepare_data.py', 'yolov8n-hybrid.yaml'):       # so a new session needs only Drive
            if HERE != a.drive:
                shutil.copy(HERE / name, a.drive / name)
    os.chdir(a.work)
    prepare()
    epochs = choose_epochs()
    failed = []
    for run in a.runs:
        folder = RUNS / run
        for attempt in range(1, 6):
            if (folder / 'DONE').exists():
                break
            say(f'{run}: training, attempt {attempt}')
            if not supervise(job('train', run, epochs), run, folder):
                if attempt == 3 and folder.exists():       # the checkpoint itself may be damaged: keep it aside, start fresh
                    folder.rename(RUNS / f'{run}_failed_{int(time.time())}')
                time.sleep(1 if a.smoke else 30)
        if not (folder / 'DONE').exists():
            failed.append(run)
            say(f'{run}: gave up after 5 attempts, moving on')
            continue
        tests = [RUNS / 'tests' / f'{run}_{d}.json' for d in (('all_raw', 'all_norm') if run[0] == 'E' else ('unseen_raw', 'unseen_norm'))]
        if all(t.exists() for t in tests) or any(supervise(job('test', run), f'{run}-test') for _ in range(2)):
            say(f'{run}: trained and tested')
        else:
            failed.append(f'{run} (test only)')
    say('ALL FINISHED' if not failed else f'FINISHED WITH PROBLEMS: {failed}', '- see results.csv')


if __name__ == '__main__':
    if a.job:
        os.chdir(a.work)
        job_train(a.job[1], int(a.job[2])) if a.job[0] == 'train' else job_test(a.job[1])
    else:
        main()

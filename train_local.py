"""Train and test on this laptop. Stop any time with Ctrl+C; run the same command again to continue.

    python train_local.py --work C:/weed E1          train one run
    python train_local.py --work C:/weed E1 U1 U4    train several, one after another
    python train_local.py --work C:/weed --results   test every finished run

E1 YOLOv8n   E2 hybrid   E3 YOLOv8n, size-matched data   E4 hybrid, size-matched data   (all 9 crops)
U1 YOLOv8n   U4 hybrid   (trained on 8 US crops only, tested on sorghum)
Use the same --epochs for every run, or the comparison is not fair.
"""
import argparse, ctypes, os
from pathlib import Path
import pandas as pd
from ultralytics import YOLO

HYBRID = str(Path(__file__).with_name('yolov8n-hybrid.yaml'))
RUN = {'E1': ('yolov8n.yaml', 'all_raw'), 'E2': (HYBRID, 'all_raw'),
       'E3': ('yolov8n.yaml', 'all_norm'), 'E4': (HYBRID, 'all_norm'),
       'U1': ('yolov8n.yaml', 'unseen_raw'), 'U4': (HYBRID, 'unseen_raw')}


def train(run, a):
    model, data = RUN[run]
    folder = a.runs / run
    count = lambda name: len((a.data / f'{name}_train.txt').read_text().split('\n'))
    # Every E run gets the same number of training steps, although its image lists differ in length.
    epochs = max(1, round(a.epochs * count('all_raw') / count(data))) if run[0] == 'E' else a.epochs
    if (folder / 'DONE').exists():
        print(run, 'is already finished')
        return
    last = folder / 'weights' / 'last.pt'
    if last.exists():
        print('Continuing', run)
        YOLO(last).train(resume=True)
    else:
        YOLO(model).load('yolov8n.pt').train(
            data=str(a.data / f'{data}.yaml'), epochs=epochs, imgsz=a.imgsz, batch=8, workers=2, device='cpu',
            patience=0, seed=0, project=str(a.runs), name=run, exist_ok=True)
    (folder / 'DONE').touch()


def results(a):
    rows = []
    for run in RUN:
        if not (a.runs / run / 'DONE').exists():
            continue
        for data in (('all_raw', 'all_norm') if run[0] == 'E' else ('unseen_raw', 'unseen_norm')):
            m = YOLO(a.runs / run / 'weights' / 'best.pt').val(
                data=str(a.data / f'{data}.yaml'), split='test', imgsz=a.imgsz, batch=8, workers=2, device='cpu',
                project=str(a.runs / 'tests'), name=f'{run}_{data}', exist_ok=True)
            row = dict(run=run, test=data, precision=m.box.mp, recall=m.box.mr, mAP50=m.box.map50, mAP50_95=m.box.map,
                       ms_per_image=m.speed['inference'])
            row.update({f'mAP50_95 {m.names[c]}': m.box.maps[c] for c in m.box.ap_class_index})
            rows.append(row)
    if not rows:
        raise SystemExit('No finished runs yet.')
    table = pd.DataFrame(rows).round(3)
    table.to_csv(a.runs / 'results.csv', index=False)
    print(table.to_string(index=False))
    print('Compare models within the same test set only.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('run', nargs='*', choices=[*RUN, []])
    p.add_argument('--work', type=Path, required=True)
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--imgsz', type=int, default=640)
    p.add_argument('--results', action='store_true')
    a = p.parse_args()
    a.work = a.work.resolve()
    a.data, a.runs = a.work / 'yolo', a.work / 'runs'
    os.chdir(a.work)                                                  # keeps downloaded weights out of OneDrive
    if os.name == 'nt':
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)    # no automatic sleep while this runs
    for r in a.run:
        train(r, a)
    if a.results:
        results(a)

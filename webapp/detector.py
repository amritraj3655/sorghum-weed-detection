"""Find the plants in a photo with model.onnx: detector D2 in a format that needs no PyTorch, so it fits a small server.
It gives the same answers as detect.py with sorghum_results/D2_best.pt."""
import os
from pathlib import Path
import cv2
import numpy as np
import onnxruntime

KIND = [('CROP', 'Sorghum'), ('WEED', 'Grass'), ('WEED', 'Broadleaf')]
SIZE, STRIDE = 832, 32
options = onnxruntime.SessionOptions()
if os.environ.get('RENDER'):                                         # small online server: save memory
    options.intra_op_num_threads = 1
    options.enable_cpu_mem_arena = False
session = onnxruntime.InferenceSession(Path(__file__).with_name('model.onnx').read_bytes(), options, providers=['CPUExecutionProvider'])


def detect(img, conf=.4):
    """Return a list of [class, confidence, x1, y1, x2, y2], the most confident first."""
    h, w = img.shape[:2]
    k = min(1, 1280 / max(h, w))                                     # training photos were stored at 1280 px
    small = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else img
    sh, sw = small.shape[:2]
    r = SIZE / max(sh, sw)
    nw, nh = round(sw * r), round(sh * r)
    if (nw, nh) != (sw, sh):
        small = cv2.resize(small, (nw, nh), interpolation=cv2.INTER_LINEAR)
    left, top = round(-nw % STRIDE / 2 - .1), round(-nh % STRIDE / 2 - .1)          # grey border up to a multiple of 32
    x = np.full((nh + -nh % STRIDE, nw + -nw % STRIDE, 3), 114, np.uint8)
    x[top:top + nh, left:left + nw] = small
    x = x[None, :, :, ::-1].transpose(0, 3, 1, 2).astype(np.float32) / 255
    out = session.run(None, {session.get_inputs()[0].name: x})[0][0].T              # rows of centre x, centre y, width, height, 3 scores
    out = out[out[:, 4:].max(1) > conf]
    if not len(out):
        return []
    score, kind = out[:, 4:].max(1), out[:, 4:].argmax(1)
    box = np.concatenate([out[:, :2] - out[:, 2:4] / 2, out[:, :2] + out[:, 2:4] / 2], 1)
    area = (box[:, 2] - box[:, 0]) * (box[:, 3] - box[:, 1])
    order, keep = np.argsort(-score, kind='stable'), []
    while len(order) and len(keep) < 300:                            # drop boxes that overlap a more confident one
        i, order = order[0], order[1:]
        keep.append(i)
        side = np.minimum(box[i, 2:], box[order, 2:]) - np.maximum(box[i, :2], box[order, :2])
        both = side.clip(0).prod(1)
        order = order[both / (area[i] + area[order] - both + 1e-7) <= .7]
    box = (box[keep] - [left, top, left, top]) / r
    box = box.clip(0, [sw, sh, sw, sh]) / k
    return [[int(kind[i]), float(score[i]), *b.tolist()] for i, b in zip(keep, box)]

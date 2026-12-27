"""Weed detection web app.

On this laptop:  python webapp/app.py            then open http://127.0.0.1:8000
On a server:     gunicorn --chdir webapp app:app  (see render.yaml)
"""
import argparse, logging, os, threading, time
os.environ.setdefault('OPENCV_IO_MAX_IMAGE_PIXELS', str(60_000_000))          # refuse enormous pictures; must be set before cv2 loads
from pathlib import Path
import cv2
import numpy as np
from flask import Flask, jsonify, request, send_from_directory
from detector import KIND, detect

HERE = Path(__file__).resolve().parent
MODEL = 'Hybrid (YOLOv8 + transformer)'
LOWEST = .15                       # the page filters from here upwards with its slider
app = Flask(__name__, static_folder=None)
app.config['MAX_CONTENT_LENGTH'] = 40 * 1024 * 1024
lock = threading.Lock()


@app.get('/')
def page():
    return send_from_directory(HERE, 'index.html')


@app.get('/info')
def info():
    return jsonify(model=MODEL, lowest=LOWEST, examples=sorted(p.name for p in (HERE / 'examples').glob('*.jpg')))


@app.get('/examples/<name>')
def example(name):
    return send_from_directory(HERE / 'examples', name)


@app.post('/detect')
def run():
    photo = request.files.get('photo')
    data = np.frombuffer(photo.read(), np.uint8) if photo else np.empty(0, np.uint8)
    try:
        img = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    except cv2.error:                                                # damaged, or more than 60 million pixels
        img = None
    if img is None:
        return jsonify(error='This file could not be read as a photo. Please use a JPG or PNG.'), 400
    start = time.time()
    with lock:                                                       # one photo at a time
        plants = detect(img, LOWEST)
    return jsonify(width=img.shape[1], height=img.shape[0], seconds=round(time.time() - start, 1), plants=[
        dict(type=KIND[c][0], category=KIND[c][1], confidence=round(conf, 3), box=[round(v) for v in box])
        for c, conf, *box in plants])


@app.errorhandler(413)
def too_big(_):
    return jsonify(error='This photo is larger than 40 MB. Please use a smaller one.'), 413


@app.errorhandler(500)
def failed(_):
    return jsonify(error='Something went wrong while checking this photo. The details are in the window where the app was started.'), 500


# The live video sends several pictures a second, so only failed checks are listed.
logging.getLogger('werkzeug').addFilter(lambda r: not ('"POST /detect' in r.getMessage() and '" 200' in r.getMessage()))
detect(np.zeros((640, 640, 3), np.uint8))                            # the first run is slow, so do it now

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--host', default='127.0.0.1', help='0.0.0.0 also lets other devices on your network open the app')
    p.add_argument('--port', type=int, default=8000)
    a = p.parse_args()
    print(f'Model: {MODEL}\nOpen http://127.0.0.1:{a.port}   (Ctrl+C stops the app)', flush=True)
    app.run(host=a.host, port=a.port, threaded=True)

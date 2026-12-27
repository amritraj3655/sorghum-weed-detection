# Sorghum weed detection

Marks every plant in a field photo as **crop** (sorghum) or **weed** (grass or broadleaf), with a confidence score. The detector is a hybrid: YOLOv8n with its last backbone block replaced by a transformer block (C3TR).

![Marked test photo](sorghum_results/detections/TestSorghumWeed%20(21)_marked.jpg)

## Web app

**Try it online: [sorghum-weed-detection.onrender.com](https://sorghum-weed-detection.onrender.com)**. It runs on a free server that sleeps when nobody uses it, so the first visit can take up to a minute to open.

Upload a photo, take one with the camera, or record a video with the boxes drawn live. To run it on your own computer:

```
pip install -r requirements.txt
python webapp/app.py
```

Then open http://127.0.0.1:8000. `render.yaml` holds the settings for hosting it on Render.

## Results

Detectors, on 25 test photos (one training run each):

| Model | mAP50 | mAP50-95 | Whole-photo F1 |
|---|---|---|---|
| D1: YOLOv8n | 0.892 | 0.641 | 0.790 |
| **D2: hybrid (used in the app)** | **0.895** | **0.646** | **0.832** |
| D3: hybrid, backbone pre-trained on the classification photos | 0.891 | 0.607 | 0.794 |

mAP is measured on photo tiles at 416 px, F1 on whole photos at 832 px with a confidence cut-off of 0.40. At that setting D2 finds 262 of 305 plants with the right category (86%), and 262 of its 306 marks are correct (86%). With one run per model, the small differences do not prove that one is better.

Classifiers, one answer per photo, on 431 test photos (mean ± standard deviation of 3 runs):

| Model | Accuracy | Accuracy on greyscale photos |
|---|---|---|
| C1: YOLOv8n-cls | 98.9% ± 0.5 | 71% ± 11 |
| C2: hybrid | 98.8% ± 0.2 | 55% ± 22 |

The two classifiers are tied, and both rely partly on colour.

## Limits

- It knows only sorghum seedlings, grass and broadleaf weeds, from photos of one farm. Other crops, fields or cameras may give poor results.
- Very small sorghum plants are often missed (17 of 30 found when under 3% of the photo's width).
- It can mark things in pictures without plants.

## Files

| File | Purpose |
|---|---|
| `webapp/` | Web app. `model.onnx` is D2 in a format that needs no PyTorch |
| `detect.py` | Marks a photo or a folder of photos from the command line |
| `train_sorghum.py` | Prepares the data, trains and tests all models |
| `yolov8n-hybrid.yaml`, `yolov8n-hybrid-cls.yaml` | Hybrid detector and classifier |
| `prepare_data.py`, `train_local.py`, `auto_train.py`, `train.ipynb` | Multi-crop experiment, not finished |
| `sorghum_results/` | Scores, trained weights and marked test photos |

Training and `detect.py` also need `pip install ultralytics pandas`.

## Data

The datasets are not included. Both are by Michael and Thenmozhi (2023), Mendeley Data:

- [SorghumWeedDataset_Classification](https://data.mendeley.com/datasets/4gkcyxjyss/1), doi:10.17632/4gkcyxjyss.1
- [SorghumWeedDataset_Segmentation](https://data.mendeley.com/datasets/y9bmtf4xmr/1), doi:10.17632/y9bmtf4xmr.1

The photos in `webapp/examples` and `sorghum_results` come from these datasets (CC BY 4.0). They were resized, and boxes or labels were added to the results. The models were trained with [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), which is licensed under AGPL-3.0.

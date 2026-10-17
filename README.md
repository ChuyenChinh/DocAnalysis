# Document layout detection with YOLOv8

## Problem

Document layout analysis locates *where* content lives on a page before OCR or information extraction. This repo trains **YOLOv8** (COCO-pretrained, Ultralytics) on a **YOLO-format PubLayNet subset**. Official PubLayNet test labels are not public; train comes from a subset of the official training set, and val/test are an article-level split of the official validation set.


| YOLO id | Class  |
| ------- | ------ |
| 0       | Text   |
| 1       | Title  |
| 2       | List   |
| 3       | Table  |
| 4       | Figure |


Out of scope: OCR, reading order, DocLayNet 11-class labels, and two-stage / Transformer detectors as production models.

## Repository layout


| Path             | Role                                                                        |
| ---------------- | --------------------------------------------------------------------------- |
| `configs/`       | Dataset, train, and pixel-aug YAML                                          |
| `data/`          | Raw / processed data (gitignored binaries); see `data/README.md` when added |
| `notebooks/`     | EDA, Kaggle training, evaluation                                            |
| `scripts/`       | Download, subset, convert, train, eval, visualize                           |
| `utils/`         | Small helpers used by scripts/notebooks                                     |
| `runs/`          | Ultralytics outputs (gitignored)                                            |
| `reports/`       | Report/slide stubs and exported figures                                     |
| `experiments.md` | Run log (model, aug, sizes, metrics)                                        |




## Setup

Python 3.10+ recommended.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
# source .venv/bin/activate

pip install -r requirements.txt
```

Place PubLayNet COCO (`train.json` / `val.json` + images) under `data/raw/` (or point scripts at a Kaggle input path). Convert to YOLO after an article-aware subset:

```bash
python scripts/make_subset.py
python scripts/coco_to_yolo.py
```

PMC IDs are parsed from filenames; pages from the same article stay in one split. Train / val / test PMC-ID sets must not overlap.

## Training (local)

Configs default to **YOLOv8s**, `imgsz=640`, `epochs=50`, `batch=16`, `patience=15`, `seed=42`, `workers=2`.

```bash
python scripts/train.py
```

Pixel-level augmentation (blur, noise, brightness/contrast, JPEG) is defined in `configs/aug.yaml`. Geometric warps are not used. Required A/B: same model and seed, with vs without extra pixel aug.

## Training on Kaggle

1. Zip the YOLO subset and upload it as a Kaggle dataset.
2. Open `notebooks/02_kaggle_train.ipynb`, attach that dataset, and point `configs/data.yaml` `path` at `/kaggle/input/<dataset>/`.
3. Install `requirements.txt`, confirm GPU, train with `exist_ok=True`, and persist `best.pt`, `results.csv`, and plots under `/kaggle/working`.
4. Disable W&B. If a session dies, resume from `last.pt`.
5. Session budget is about 12 hours on T4/P100.

## Evaluation

```bash
python scripts/evaluate.py
python scripts/evaluate_robustness.py
python scripts/visualize.py
```

Report Precision, Recall, [mAP@0.5](mailto:mAP@0.5), [mAP@0.5](mailto:mAP@0.5):0.95, per-class AP, qualitative overlays, and clean vs corrupted test mAP for the augmentation A/B. Copy Ultralytics plots into `reports/figures/` and log numbers in `experiments.md`.

Target on this **subset** is typically on the order of **0.70–0.85 mAP50** on val if training converges; full-PubLayNet papers use more data and compute.

## License and data

Code in this repository is for the course project. PubLayNet has its own license and must be obtained from the official source; do not commit images or labels.
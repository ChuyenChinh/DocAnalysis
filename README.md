# Document Layout Analysis with YOLOv8

**CO3101 — Group 4** | Vision-based document layout detection using **YOLOv8s** on a leakage-free **PubLayNet** 5-class subset (`Text`, `Title`, `List`, `Table`, `Figure`), featuring a controlled one-factor A/B study comparing clean training (**Run A**) against pixel-level scan/photo augmentation (**Run B**).

## Key Results (990-Page Held-Out Test, 9,979 Instances)

| Model | Pixel Aug | Clean P / R | Clean mAP@0.5 | Clean mAP@0.5:0.95 | `blur` mAP50-95 | `combined_scan` mAP50-95 | Mean 7 Corruptions ($\Delta$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Run A** (`yolov8s_A`) | Off | 0.9502 / **0.9508** | 0.9635 | **0.8987** | 0.4627 | 0.4529 | 0.7450 (`-0.1537`) |
| **Run B** (`yolov8s_B`) | On (`p=0.5`) | **0.9681** / 0.9390 | **0.9646** | 0.8969 | **0.8951** | **0.8743** | **0.8880** (`-0.0089`) |
| **Gain (B − A)** | — | +0.0179 / -0.0118 | **+0.0010** | -0.0018 | **+0.4324** | **+0.4213** | **+0.1430** |

* **Dataset (20k / 3k split):** 20,000 train pages (6,668 articles) / 2,010 val pages (1,352 articles) / 990 test pages (652 articles) with **0 PMC-ID overlap** across splits.
* **Inference speed:** `1.7 ms/img` on NVIDIA Tesla T4 GPU (`~99 ms/img` on CPU) at `imgsz=640`.
* **Takeaway:** Train-time pixel-only augmentation (no geometric warps/mosaic) preserves clean accuracy (`-0.0018` mAP50-95), boosts rare-class `List` AP50-95 by **+2.84%**, and prevents recall collapse under blur, brightness/contrast shifts, and combined scan noise.

## Repository Structure

| Path | Description |
| :--- | :--- |
| `configs/` | `data.yaml` (5 classes), `train.yaml` (shared hyperparams), `aug.yaml` (Run B pixel aug) |
| `scripts/` | `load_dataset.py`, `make_subset.py`, `coco_to_yolo.py`, `train.py`, `evaluate.py`, `evaluate_robustness.py`, `visualize.py` |
| `notebooks/` | `01_eda.ipynb` (EDA), `kaggle_train.ipynb` (Dual-T4 training), `03_evaluate_visualize.ipynb` (plots) |
| `model/` | Trained best checkpoints: `yolov8s_A/best.pt` and `yolov8s_B/best.pt` |
| `reports/` | Exported metrics (`eval_clean.{json,csv}`, `eval_robustness.{json,csv}`) and figures (`figures/`) |
| `report/` | Self-contained Vietnamese LaTeX report (`main.tex`, `sections/*.tex`, `main.pdf`) |
| `tests/` | Unit tests for article-level splitting and COCO-to-YOLO integrity (`test_data_pipeline.py`) |
| `docs/` | Project description and summary (`project-description.md`) |
| `experiments.md` | Detailed training, validation, test, and robustness experiment log |

## Quick Start

### 1. Environment Setup (Python 3.10+)

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

### 2. Data Pipeline (Article-Aware PubLayNet 20k/3k)

```bash
python scripts/load_dataset.py --train-samples 20000 --val-samples 3000
python scripts/make_subset.py --raw-dir data/raw/publaynet --out-dir data/processed/coco_subset --max-train-pages 20000 --test-ratio 0.33 --seed 42
python scripts/coco_to_yolo.py --subset-dir data/processed/coco_subset --raw-img-dir data/raw/publaynet/images --out-dir data/processed/yolo --hardlink
```

### 3. Training (Controlled A/B)

Run `notebooks/kaggle_train.ipynb` on Kaggle Dual-GPU, or invoke locally:

```python
from scripts.train import train

params = dict(model="yolov8s.pt", epochs=50, imgsz=640, batch=16, seed=42)
best_a = train("A", data="configs/data.yaml", **params)  # Baseline (no aug)
best_b = train("B", data="configs/data.yaml", **params)  # Pixel-level aug (configs/aug.yaml)
```

### 4. Evaluation, Robustness & Visualization

```bash
python scripts/evaluate.py --splits val test
python scripts/evaluate_robustness.py
python scripts/visualize.py
```

### 5. Build LaTeX Report

```bash
cd report && pdflatex main.tex && pdflatex main.tex
```

## Team (Group 4)

* **Trần Chuyên Chính** (2410408) — Setup, data ingestion, A/B training pipeline & Kaggle training
* **Nguyễn Nhật Quang Anh** (2410119) — Article-aware splitting, COCO-to-YOLO conversion, visualization & error analysis
* **Nguyễn Hữu Khánh** (2411524) — EDA, clean/robustness evaluation pipelines & experiment logging

*Note: Raw/processed datasets (`data/`) and Ultralytics scratch runs (`runs/`) are gitignored. PubLayNet is subject to its original license.*

# Experiment Log

## 1. Dataset Split Used for Training & Evaluation (Kaggle 20k/3k Subset)

Generated deterministically via [scripts/load_dataset.py](scripts/load_dataset.py), [scripts/make_subset.py](scripts/make_subset.py) (`--test-ratio 0.33 --seed 42`), and [scripts/coco_to_yolo.py](scripts/coco_to_yolo.py) inside [notebooks/kaggle_train.ipynb](notebooks/kaggle_train.ipynb):

| Split | Articles (`PMC ID`) | Pages | Valid YOLO Boxes (Skipped `iscrowd`/degenerate) | Text | Title | List | Table | Figure |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Train** | 6,668 | 20,000 | 193,784 (42 skipped) | 140,003* | 36,959* | 3,788* | 6,636* | 6,440* |
| **Val** | 1,352 | 2,010 | 20,862 (10 skipped) | 14,881 | 3,204 | 997 | 865 | 915 |
| **Test** | 652 | 990 | 9,979 (2 skipped) | 7,025 | 1,505 | 507 | 453 | 489 |

*\*Train per-class counts shown before filtering 42 `iscrowd`/degenerate boxes; Val and Test per-class counts reflect exact valid YOLO instances evaluated.*
* **Article-level leakage verification:** `train ∩ val = 0`, `train ∩ test = 0`, `val ∩ test = 0`.
* *Note:* The initial local EDA in [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb) inspected an `8,000 / 1,500` slice; before Phase 3 evaluation, the full `3,000`-page official validation subset was synced locally to reproduce the exact `2,010 val / 990 test` split with zero overlap against training/validation selection.

---

## 2. Phase 2 — Controlled A/B Training Runs (Kaggle Dual-GPU)

Shared training configuration ([configs/train.yaml](configs/train.yaml) + [scripts/train.py](scripts/train.py)):
* **Architecture:** `yolov8s.pt` (72 fused layers, 11,127,519 parameters, 28.4 GFLOPs)
* **Hyperparameters:** `imgsz=640`, `epochs=50`, `batch=16`, `patience=15`, `seed=42`, `workers=2`, `optimizer=auto` (`MuSGD`), `iou=0.7`, `deterministic=True`, `close_mosaic=0`
* **Disabled Ultralytics defaults:** all geometric warps (`degrees`, `translate`, `scale`, `shear`, `perspective`), flips (`flipud`, `fliplr`), `mosaic`, `mixup`, `cutmix`, `copy_paste`, `multi_scale`, `hsv_*`, `bgr` set to `0.0`.
* **Checkpoint criterion:** best clean validation `metrics/mAP50-95(B)`.

### Overall Validation Summary (`2,010` pages, `20,862` instances)

| Run | Checkpoint | Pixel Aug ([configs/aug.yaml](configs/aug.yaml)) | Stopped / Best Epoch | Train Time | Val Box/Cls/DFL Loss | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | GPU Speed |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Run A** (Baseline) | `model/yolov8s_A/best.pt` | Off (`[]`) | 32 / **17** | 1.599 h | 0.280 / 0.227 / 0.747 | 0.9450 | **0.9458** | 0.9638 | **0.8991** | 1.7 ms/img |
| **Run B** (Pixel-Aug) | `model/yolov8s_B/best.pt` | On (`p=0.5`) | 43 / **28** | 2.710 h | 0.283 / 0.226 / 0.747 | **0.9570** | 0.9425 | **0.9641** | 0.8930 | 1.7 ms/img |

*(Note: Slight +0.003 difference vs. multi-GPU training-end log comes from single-device deterministic FP32 evaluation in [reports/eval_clean.json](reports/eval_clean.json) at `iou=0.7`.)*

### Per-Class Validation Breakdown ([reports/eval_clean.json](reports/eval_clean.json))

| Class | Val Instances | Run A (P / R / AP50 / AP50-95) | Run B (P / R / AP50 / AP50-95) | Delta B − A (AP50-95) |
| :--- | :---: | :--- | :--- | :---: |
| **Text** | 14,881 | **0.9606** / **0.9737** / 0.9848 / **0.9493** | 0.9590 / 0.9652 / **0.9850** / 0.9493 | -0.0001 |
| **Title** | 3,204 | **0.9772** / **0.9637** / **0.9820** / **0.8366** | 0.9493 / 0.9575 / 0.9651 / 0.8106 | -0.0260 |
| **List** | 997 | 0.8830 / **0.8566** / 0.8878 / 0.8478 | **0.9494** / 0.8475 / **0.8970** / **0.8526** | **+0.0047** |
| **Table** | 865 | 0.9590 / 0.9727 / 0.9844 / 0.9523 | **0.9735** / **0.9756** / **0.9889** / **0.9566** | **+0.0044** |
| **Figure** | 915 | 0.9453 / 0.9625 / 0.9802 / **0.9097** | **0.9536** / **0.9665** / **0.9845** / 0.8961 | -0.0136 |

---

## 3. Phase 3 — Clean Test & Robustness Evaluation (`990`-Page Held-Out Test Split)

### Reproduction Commands

```bash
# 1. Sync the 3,000-page official validation set and rebuild the exact 2,010 val / 990 test split
python scripts/load_dataset.py --train-samples 0 --val-samples 3000
python scripts/make_subset.py --raw-dir data/raw/publaynet --out-dir data/processed/coco_subset --max-train-pages 20000 --test-ratio 0.33 --seed 42
python scripts/coco_to_yolo.py --subset-dir data/processed/coco_subset --raw-img-dir data/raw/publaynet/images --out-dir data/processed/yolo --hardlink

# 2. Clean evaluation (exports reports/eval_clean.{json,csv} and plots in reports/figures/)
python scripts/evaluate.py --splits val test

# 3. Offline corruption robustness A/B (exports reports/eval_robustness.{json,csv})
python scripts/evaluate_robustness.py
```

### 3.1 Clean Held-Out Test Results (`990` pages, `9,979` instances — [reports/eval_clean.csv](reports/eval_clean.csv))

| Model | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | CPU Inference |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Run A (`yolov8s_A`)** | 0.9502 | **0.9508** | 0.9635 | **0.8987** | 99.9 ms/img |
| **Run B (`yolov8s_B`)** | **0.9681** | 0.9390 | **0.9646** | 0.8969 | 98.8 ms/img |
| **Delta (B − A)** | **+0.0179** | -0.0118 | **+0.0010** | -0.0018 | — |

#### Per-Class Clean Test Breakdown

| Class | Test Instances | Run A (P / R / AP50 / AP50-95) | Run B (P / R / AP50 / AP50-95) | Delta B − A (AP50 / AP50-95) |
| :--- | :---: | :--- | :--- | :---: |
| **Text** | 7,025 | 0.9489 / **0.9670** / 0.9745 / 0.9393 | **0.9628** / 0.9526 / **0.9756** / **0.9401** | **+0.0011** / **+0.0008** |
| **Title** | 1,505 | **0.9659** / **0.9628** / **0.9780** / **0.8267** | 0.9431 / 0.9435 / 0.9642 / 0.8007 | -0.0138 / -0.0261 |
| **List** | 507 | 0.8811 / **0.8600** / 0.8822 / 0.8369 | **0.9685** / 0.8479 / **0.9002** / **0.8654** | **+0.0180** / **+0.0284** |
| **Table** | 453 | 0.9756 / **0.9823** / 0.9898 / 0.9591 | **0.9871** / 0.9757 / **0.9906** / **0.9622** | **+0.0008** / **+0.0030** |
| **Figure** | 489 | **0.9796** / **0.9819** / **0.9932** / **0.9312** | 0.9793 / 0.9755 / 0.9923 / 0.9161 | -0.0009 / -0.0151 |

**Exported Clean Evaluation Plots (`reports/figures/`):**
* `eval_yolov8s_{A,B}_{val,test}_confusion_matrix.png` & `*_confusion_matrix_normalized.png`
* `eval_yolov8s_{A,B}_{val,test}_BoxPR_curve.png` & `*_BoxF1_curve.png`

---

### 3.2 Robustness Evaluation: Clean vs. Corrupted Test (`seed=42` — [reports/eval_robustness.csv](reports/eval_robustness.csv))

All `990` test pages were deterministically corrupted offline (`CRC32` per-image seed, saved as lossless `.png`) across 7 degradation conditions:

| Condition | Run A mAP50 ($\Delta$) | Run B mAP50 ($\Delta$) | Run A mAP50-95 ($\Delta$) | Run B mAP50-95 ($\Delta$) | Gain B − A (mAP50) | Gain B − A (mAP50-95) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `clean` | 0.9635 (+0.0000) | **0.9646** (+0.0000) | **0.8987** (+0.0000) | 0.8969 (+0.0000) | +0.0010 | -0.0018 |
| `blur` (`k=5..7`) | 0.5617 (-0.4018) | **0.9660** (+0.0015) | 0.4627 (-0.4360) | **0.8951** (-0.0018) | **+0.4043** | **+0.4324** |
| `motion_blur` (`k=5..7`) | 0.9409 (-0.0226) | **0.9639** (-0.0007) | 0.8180 (-0.0807) | **0.8612** (-0.0357) | **+0.0230** | **+0.0432** |
| `gauss_noise` (`std=0.020..0.035`) | 0.9622 (-0.0014) | **0.9640** (-0.0006) | 0.8945 (-0.0042) | **0.8951** (-0.0018) | **+0.0019** | **+0.0006** |
| `iso_noise` (`int=0.25..0.50`) | 0.9641 (+0.0005) | **0.9645** (-0.0001) | **0.8983** (-0.0004) | 0.8970 (+0.0001) | +0.0004 | -0.0013 |
| `brightness_contrast` (`±0.25`) | 0.8969 (-0.0666) | **0.9655** (+0.0010) | 0.7914 (-0.1073) | **0.8967** (-0.0002) | **+0.0686** | **+0.1053** |
| `jpeg_compression` (`Q=20..40`) | 0.9637 (+0.0001) | **0.9653** (+0.0008) | **0.8973** (-0.0014) | 0.8965 (-0.0004) | +0.0016 | -0.0008 |
| `combined_scan` | 0.5435 (-0.4200) | **0.9545** (-0.0101) | 0.4529 (-0.4457) | **0.8743** (-0.0226) | **+0.4110** | **+0.4213** |
| **Mean Across 7 Corruptions** | 0.8333 (-0.1303) | **0.9634** (-0.0012) | 0.7450 (-0.1537) | **0.8880** (-0.0089) | **+0.1301** | **+0.1430** |

#### Per-Class `mAP@0.5:0.95` Under Severe Corruptions (`Run A` vs. `Run B`)

| Condition | Text (A $\to$ B) | Title (A $\to$ B) | List (A $\to$ B) | Table (A $\to$ B) | Figure (A $\to$ B) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `clean` | 0.9393 $\to$ **0.9401** | **0.8267** $\to$ 0.8007 | 0.8369 $\to$ **0.8654** | 0.9591 $\to$ **0.9622** | **0.9312** $\to$ 0.9161 |
| `blur` | 0.6685 $\to$ **0.9344** | 0.5542 $\to$ **0.7977** | 0.3195 $\to$ **0.8631** | 0.3016 $\to$ **0.9644** | 0.4695 $\to$ **0.9160** |
| `motion_blur` | 0.8891 $\to$ **0.9076** | 0.6451 $\to$ **0.6694** | 0.7750 $\to$ **0.8572** | 0.8812 $\to$ **0.9596** | 0.8993 $\to$ **0.9121** |
| `brightness_contrast` | 0.9029 $\to$ **0.9393** | 0.7606 $\to$ **0.7983** | 0.7109 $\to$ **0.8668** | 0.8324 $\to$ **0.9631** | 0.7503 $\to$ **0.9160** |
| `combined_scan` | 0.6272 $\to$ **0.9179** | 0.5201 $\to$ **0.7827** | 0.3749 $\to$ **0.8450** | 0.3190 $\to$ **0.9366** | 0.4235 $\to$ **0.8890** |

---

## 4. Key Experimental Findings

1. **Strong Clean Generalization Without Leakage:** Both `yolov8s_A` and `yolov8s_B` match their validation performance almost identically on the held-out `990`-page test split (`0.9635` and `0.9646 mAP@0.5`; `0.8987` and `0.8969 mAP@0.5:0.95`), confirming zero overfitting to validation articles.
2. **Negligible Clean Trade-Off, Better Rare-Class Precision:** Adding train-time pixel augmentation in Run B costs only `-0.0018` overall clean `mAP@0.5:0.95` (mostly tighter box localization on thin `Title` regions: `0.8267` vs. `0.8007`), while boosting overall Precision by **+1.79%** (`0.9681` vs. `0.9502`) and improving the rarest class `List` by **+2.84% AP50-95** (`0.8654` vs. `0.8369`, Precision `0.9685` vs. `0.8811`).
3. **Dramatic Robustness Gains Under Blur, Illumination Shift, and Realistic Scan Noise:**
   * Without pixel augmentation, **Run A suffers catastrophic recall collapse** when high-frequency glyph/grid edges are blurred or contrast-shifted: `blur` drops `-0.4360 mAP50-95` (Recall `0.9508 -> 0.4914`), `combined_scan` drops `-0.4457 mAP50-95` (Recall `0.4838`), and `brightness_contrast` drops `-0.1073 mAP50-95`. Structural classes `Table` (`0.9591 -> 0.3016`) and `List` (`0.8369 -> 0.3195`) fail most severely in Run A.
   * **Run B preserves accuracy across all 7 corruptions**, losing only `-0.0018 mAP50-95` on `blur` (**+43.24 points higher than Run A**), `-0.0002` on `brightness_contrast` (**+10.53 points higher**), `-0.0357` on `motion_blur` (**+4.32 points higher**), and `-0.0226` on `combined_scan` (**+42.13 points higher**).
   * Averaged across all 7 corruptions, Run B reduces mean `mAP@0.5:0.95` degradation from **`-0.1537` (Run A) down to `-0.0089` (Run B)** — an average gain of **`+0.1430 mAP@0.5:0.95`** (`+0.1301 mAP@0.5`).
4. **Inherent Resilience to Mild Sensor/JPEG Noise:** Both models show `< 0.005` `mAP50-95` shift under standalone `gauss_noise`, `iso_noise`, and `jpeg_compression` (`Q=20..40`), as downsampling full-page images to `640×640` and strided convolutions naturally smooth isolated pixel grain.

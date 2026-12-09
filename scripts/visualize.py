"""Qualitative YOLO visualization helpers and CLI.

The image-level functions require the dataset and Ultralytics checkpoints. Metric
plots in ``notebooks/03_evaluate_visualize.ipynb`` can run from committed reports
without those ignored binaries.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
CLASS_ORDER = ("Text", "Title", "List", "Table", "Figure")
CLASS_COLORS = {
    "Text": "#2563eb", "Title": "#ea580c", "List": "#7c3aed",
    "Table": "#059669", "Figure": "#db2777",
}


def _lazy_ultralytics():
    from ultralytics import YOLO  # type: ignore
    return YOLO


def read_yolo_labels(label_path: Path, image_size: Tuple[int, int], names: Dict[int, str]) -> List[Dict[str, Any]]:
    """Read normalized YOLO labels and return pixel-space box dictionaries."""
    width, height = image_size
    boxes: List[Dict[str, Any]] = []
    if not label_path.exists():
        return boxes
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cls_id, xc, yc, bw, bh = int(float(parts[0])), *(float(v) for v in parts[1:5])
        x1 = max(0.0, (xc - bw / 2) * width)
        y1 = max(0.0, (yc - bh / 2) * height)
        x2 = min(float(width), (xc + bw / 2) * width)
        y2 = min(float(height), (yc + bh / 2) * height)
        if x2 > x1 and y2 > y1:
            boxes.append({"class_id": cls_id, "class_name": names.get(cls_id, str(cls_id)), "box": (x1, y1, x2, y2), "confidence": None})
    return boxes


def predict_boxes(model: Any, image: Image.Image, imgsz: int = 640, conf: float = 0.25, iou: float = 0.7, device: str = "") -> List[Dict[str, Any]]:
    """Run one-image prediction and normalize an Ultralytics result."""
    result = model.predict(source=np.asarray(image), imgsz=imgsz, conf=conf, iou=iou, device=device or None, verbose=False)[0]
    names = {int(k): str(v) for k, v in result.names.items()}
    boxes: List[Dict[str, Any]] = []
    if result.boxes is None:
        return boxes
    xyxy = result.boxes.xyxy.cpu().numpy()
    cls = result.boxes.cls.cpu().numpy().astype(int)
    scores = result.boxes.conf.cpu().numpy()
    for coords, cls_id, score in zip(xyxy, cls, scores):
        boxes.append({"class_id": int(cls_id), "class_name": names.get(int(cls_id), str(cls_id)), "box": tuple(float(v) for v in coords), "confidence": float(score)})
    return boxes


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = a; bx1, by1, bx2, by2 = b
    ix1, iy1, ix2, iy2 = max(ax1, bx1), max(ay1, by1), min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    return inter / (area_a + area_b - inter) if area_a + area_b - inter else 0.0


def match_boxes(gt: Sequence[Dict[str, Any]], pred: Sequence[Dict[str, Any]], iou_threshold: float = 0.5) -> Dict[str, Any]:
    """Greedily match same-class boxes and return TP/FN/FP plus success flag."""
    candidates = sorted((( _iou(g["box"], p["box"]), gi, pi)
                         for gi, g in enumerate(gt) for pi, p in enumerate(pred)
                         if g["class_id"] == p["class_id"] and _iou(g["box"], p["box"]) >= iou_threshold), reverse=True)
    used_g, used_p, matches = set(), set(), []
    for score, gi, pi in candidates:
        if gi not in used_g and pi not in used_p:
            used_g.add(gi); used_p.add(pi); matches.append((gi, pi, score))
    fn = len(gt) - len(used_g); fp = len(pred) - len(used_p)
    return {"matches": matches, "tp": len(matches), "fn": fn, "fp": fp, "success": fn == 0 and fp == 0}


def _draw(ax: Any, image: Image.Image, boxes: Sequence[Dict[str, Any]], title: str, *, dashed: bool = False) -> None:
    ax.imshow(image)
    for item in boxes:
        x1, y1, x2, y2 = item["box"]; name = item["class_name"]; color = CLASS_COLORS.get(name, "white")
        style = "--" if dashed else "-"
        ax.add_patch(patches.Rectangle((x1, y1), x2-x1, y2-y1, fill=False, edgecolor=color, linewidth=2, linestyle=style))
        suffix = f" {item['confidence']:.2f}" if item.get("confidence") is not None else ""
        ax.text(x1, max(0, y1 - 3), f"{name}{suffix}", color="white", fontsize=8, bbox={"facecolor": color, "edgecolor": "none", "pad": 1.2, "alpha": .9})
    ax.set_title(title, fontsize=10, fontweight="bold"); ax.axis("off")


def plot_ground_truth_vs_prediction(image_path: Path, label_path: Path, model: Any, names: Dict[int, str], output_path: Path, *, imgsz: int = 640, conf: float = 0.25, iou: float = 0.7, device: str = "", title: Optional[str] = None) -> Path:
    """Save a side-by-side ground-truth/prediction figure for one page."""
    image = Image.open(image_path).convert("RGB")
    gt = read_yolo_labels(label_path, image.size, names); pred = predict_boxes(model, image, imgsz, conf, iou, device)
    fig, axes = plt.subplots(1, 2, figsize=(14, 8)); _draw(axes[0], image, gt, "Ground Truth", dashed=True); _draw(axes[1], image, pred, "Prediction")
    fig.suptitle(title or image_path.name, fontsize=13, fontweight="bold"); fig.tight_layout(); output_path.parent.mkdir(parents=True, exist_ok=True); fig.savefig(output_path, dpi=300, bbox_inches="tight"); plt.close(fig)
    return output_path


def _gallery(model: Any, image_paths: Sequence[Path], labels_dir: Path, names: Dict[int, str], output_path: Path, *, kind: str, max_items: int = 6, imgsz: int = 640, conf: float = .25, iou: float = .5, device: str = "") -> Path:
    scored = []
    for path in image_paths:
        image = Image.open(path).convert("RGB"); gt = read_yolo_labels(labels_dir / f"{path.stem}.txt", image.size, names); pred = predict_boxes(model, image, imgsz, conf, iou, device); stats = match_boxes(gt, pred, iou)
        if (kind == "success" and stats["success"]) or (kind == "failure" and not stats["success"]):
            scored.append((stats["fn"] + stats["fp"], path, gt, pred, stats))
    scored.sort(key=lambda x: (x[0], x[1].name), reverse=kind == "failure"); chosen = scored[:max_items]
    cols = 3; rows = max(1, math.ceil(len(chosen) / cols)); fig, axes = plt.subplots(rows, cols, figsize=(15, rows * 5)); axes = np.atleast_1d(axes).ravel()
    for ax, (_, path, gt, pred, stats) in zip(axes, chosen): _draw(ax, Image.open(path).convert("RGB"), gt + pred, f"{path.name} | FN={stats['fn']} FP={stats['fp']}")
    for ax in axes[len(chosen):]: ax.axis("off")
    fig.suptitle(f"{kind.title()} cases (IoU ≥ {iou:.2f})", fontsize=14, fontweight="bold"); fig.tight_layout(); output_path.parent.mkdir(parents=True, exist_ok=True); fig.savefig(output_path, dpi=300, bbox_inches="tight"); plt.close(fig)
    return output_path


def create_success_failure_galleries(model: Any, image_paths: Sequence[Path], labels_dir: Path, names: Dict[int, str], output_dir: Path, *, max_items: int = 6, imgsz: int = 640, conf: float = .25, iou: float = .5, device: str = "") -> Dict[str, Path]:
    """Create deterministic success and failure galleries."""
    return {kind: _gallery(model, image_paths, labels_dir, names, output_dir / f"gallery_{kind}.png", kind=kind, max_items=max_items, imgsz=imgsz, conf=conf, iou=iou, device=device) for kind in ("success", "failure")}


def _corrupt(image: Image.Image, condition: str, seed: int) -> Image.Image:
    rng = np.random.default_rng(seed); arr = np.asarray(image).astype(np.float32) / 255.0
    if condition == "blur": return image.filter(ImageFilter.GaussianBlur(3.0))
    if condition == "brightness_contrast": return ImageEnhance.Contrast(ImageEnhance.Brightness(image).enhance(float(rng.uniform(.75, 1.25)))).enhance(float(rng.uniform(.75, 1.25)))
    if condition in ("gauss_noise", "combined_scan"):
        arr = np.clip(arr + rng.normal(0, .035 if condition == "gauss_noise" else .025, arr.shape), 0, 1)
        image = Image.fromarray((arr * 255).astype(np.uint8))
        return image.filter(ImageFilter.GaussianBlur(1.5)) if condition == "combined_scan" else image
    return image


def plot_clean_corrupted_comparison(image_path: Path, label_path: Path, models: Dict[str, Any], names: Dict[int, str], output_path: Path, *, condition: str = "blur", seed: int = 42, imgsz: int = 640, conf: float = .25, iou: float = .7, device: str = "") -> Path:
    """Save four panels: Run A/B predictions on clean and the same corrupted page."""
    clean = Image.open(image_path).convert("RGB"); corrupted = _corrupt(clean, condition, seed); gt = read_yolo_labels(label_path, clean.size, names)
    fig, axes = plt.subplots(2, 2, figsize=(15, 14))
    for col, (run, model) in enumerate(models.items()):
        _draw(axes[0, col], clean, gt + predict_boxes(model, clean, imgsz, conf, iou, device), f"{run} — clean")
        _draw(axes[1, col], corrupted, gt + predict_boxes(model, corrupted, imgsz, conf, iou, device), f"{run} — {condition}")
    fig.suptitle(f"Clean vs. {condition}: {image_path.name}", fontsize=14, fontweight="bold"); fig.tight_layout(); output_path.parent.mkdir(parents=True, exist_ok=True); fig.savefig(output_path, dpi=300, bbox_inches="tight"); plt.close(fig)
    return output_path


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Render qualitative YOLO evaluation figures.")
    parser.add_argument("--data-root", default="data/processed/yolo"); parser.add_argument("--split", default="test"); parser.add_argument("--output-dir", default="reports/figures")
    parser.add_argument("--models", nargs="+", default=["yolov8s_A=model/yolov8s_A/best.pt", "yolov8s_B=model/yolov8s_B/best.pt"])
    parser.add_argument("--max-items", type=int, default=6); parser.add_argument("--condition", default="blur"); parser.add_argument("--imgsz", type=int, default=640); parser.add_argument("--conf", type=float, default=.25); parser.add_argument("--iou", type=float, default=.5); parser.add_argument("--device", default="")
    args = parser.parse_args(); data_root = (ROOT / args.data_root).resolve(); image_dir = data_root / "images" / args.split; labels_dir = data_root / "labels" / args.split; images = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not images: raise FileNotFoundError(f"No images found in {image_dir}")
    names = {i: name for i, name in enumerate(CLASS_ORDER)}; YOLO = _lazy_ultralytics(); loaded = {}
    for spec in args.models:
        name, path = spec.split("=", 1); loaded[name] = YOLO(str((ROOT / path).resolve()))
    out = (ROOT / args.output_dir).resolve(); create_success_failure_galleries(next(iter(loaded.values())), images, labels_dir, names, out, max_items=args.max_items, imgsz=args.imgsz, conf=args.conf, iou=args.iou, device=args.device)
    sample = images[0]; plot_ground_truth_vs_prediction(sample, labels_dir / f"{sample.stem}.txt", next(iter(loaded.values())), names, out / "qualitative_gt_vs_prediction.png", imgsz=args.imgsz, conf=args.conf, iou=args.iou, device=args.device)
    if len(loaded) >= 2: plot_clean_corrupted_comparison(sample, labels_dir / f"{sample.stem}.txt", loaded, names, out / f"qualitative_clean_vs_{args.condition}.png", condition=args.condition, imgsz=args.imgsz, conf=args.conf, iou=args.iou, device=args.device)


if __name__ == "__main__": _cli()

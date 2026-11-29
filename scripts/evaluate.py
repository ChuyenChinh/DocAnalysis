"""Evaluate YOLOv8 checkpoints on clean splits (val / test) and export metrics & plots."""
import argparse
import csv
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.update(WANDB_DISABLED="true", NO_ALBUMENTATIONS_UPDATE="1")
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "runs/.ultralytics"))

import torch
from ultralytics import YOLO, settings

DEFAULT_MODELS = [
    "yolov8s_A=model/yolov8s_A/best.pt",
    "yolov8s_B=model/yolov8s_B/best.pt",
]
CLASS_ORDER = ("Text", "Title", "List", "Table", "Figure")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
EXPECTED_KAGGLE_SPLIT_SIZES = {"val": 2010, "test": 990}
PLOT_FILES = (
    "confusion_matrix.png",
    "confusion_matrix_normalized.png",
    "BoxPR_curve.png",
    "PR_curve.png",
    "BoxF1_curve.png",
    "F1_curve.png",
)


def resolve_device(device_arg: str) -> str:
    """Return explicit device or auto-select CUDA GPU 0 when available, else CPU."""
    if device_arg:
        return device_arg
    return "0" if torch.cuda.is_available() else "cpu"


def resolve_workers(workers_arg: int, device: str) -> int:
    """Auto-select safe worker count (0 on Windows CPU to avoid spawn overhead)."""
    if workers_arg >= 0:
        return workers_arg
    return 0 if (os.name == "nt" and device == "cpu") else 2


def link_or_copy(src: Path, dst: Path) -> None:
    """Hardlink file when possible to avoid duplicating disk usage; fall back to copy."""
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def list_images(img_dir: Path) -> List[Path]:
    """Return sorted image files inside `img_dir`."""
    if not img_dir.exists():
        return []
    return sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def count_split_labels(lbl_dir: Path, image_stems: List[str], names: Dict[int, str]) -> Tuple[int, Dict[str, int]]:
    """Count total and per-class ground-truth boxes for a list of image stems."""
    counts: Dict[str, int] = {names[k]: 0 for k in sorted(names.keys())}
    total = 0
    for stem in image_stems:
        lbl_path = lbl_dir / f"{stem}.txt"
        if not lbl_path.exists():
            continue
        for line in lbl_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if not parts:
                continue
            cls_id = int(parts[0])
            cls_name = names.get(cls_id, str(cls_id))
            counts[cls_name] = counts.get(cls_name, 0) + 1
            total += 1
    return total, counts


def parse_model_specs(model_specs: List[str]) -> List[Tuple[str, Path]]:
    """Parse ['name=path/to/best.pt', ...] into validated [(name, Path), ...]."""
    parsed: List[Tuple[str, Path]] = []
    for spec in model_specs:
        if "=" in spec:
            name, path_str = spec.split("=", 1)
        else:
            p = Path(spec)
            name = p.parent.name if p.name in ("best.pt", "last.pt") and p.parent.name else p.stem
            path_str = spec
        path = Path(path_str)
        if not path.is_absolute():
            path = (ROOT / path).resolve()
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        parsed.append((name.strip(), path))
    return parsed


def load_data_config(data_yaml: Path, data_root_override: Optional[str]) -> Tuple[Path, Dict[int, str]]:
    """Load data.yaml and resolve the YOLO dataset root directory to an absolute Path."""
    if not data_yaml.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {data_yaml}")
    with data_yaml.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if data_root_override:
        data_root = Path(data_root_override)
        if not data_root.is_absolute():
            data_root = (ROOT / data_root).resolve()
    else:
        raw_path = Path(cfg.get("path", "data/processed/yolo"))
        if raw_path.is_absolute():
            data_root = raw_path
        else:
            candidate_yaml = (data_yaml.parent / raw_path).resolve()
            candidate_root = (ROOT / raw_path).resolve()
            data_root = candidate_yaml if candidate_yaml.exists() else candidate_root

    names = {int(k): str(v) for k, v in cfg["names"].items()}
    return data_root, names


def write_resolved_data_yaml(
    data_root: Path,
    names: Dict[int, str],
    out_yaml_path: Path,
    split_entries: Optional[Dict[str, str]] = None,
) -> Path:
    """Write a self-contained data.yaml with an absolute dataset root for Ultralytics."""
    out_yaml_path.parent.mkdir(parents=True, exist_ok=True)
    entries = split_entries or {
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
    }
    payload = {"path": str(data_root.resolve()), **entries, "names": names}
    with out_yaml_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=False)
    return out_yaml_path


def build_isolated_subset(
    source_root: Path,
    split: str,
    max_images: int,
    subset_root: Path,
) -> Path:
    """
    Create an isolated hardlinked subset `<subset_root>/{images,labels}/<split>`
    so Ultralytics never writes a partial `.cache` file into the real dataset folder.
    """
    src_images = list_images(source_root / "images" / split)[:max_images]
    if not src_images:
        raise FileNotFoundError(f"No images found in {source_root / 'images' / split}")

    img_out = subset_root / "images" / split
    lbl_out = subset_root / "labels" / split
    for d in (img_out, lbl_out):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    src_lbl_dir = source_root / "labels" / split
    for src_img in src_images:
        link_or_copy(src_img, img_out / src_img.name)
        src_lbl = src_lbl_dir / f"{src_img.stem}.txt"
        if src_lbl.exists():
            link_or_copy(src_lbl, lbl_out / src_lbl.name)

    return subset_root


def to_repo_relative(path: Path) -> str:
    """Return portable POSIX path relative to repo root when possible."""
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def copy_eval_plots(save_dir: Path, figures_dir: Path, prefix: str) -> List[str]:
    """Copy key Ultralytics plots (confusion matrix, PR/F1 curves) into reports/figures/."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    copied: List[str] = []
    for fname in PLOT_FILES:
        src = save_dir / fname
        if src.exists():
            dst = figures_dir / f"{prefix}_{fname}"
            shutil.copy2(src, dst)
            copied.append(to_repo_relative(dst))
    return copied


def evaluate_checkpoint(
    run_name: str,
    weights_path: Path,
    data_yaml: Path,
    eval_data_root: Path,
    names: Dict[int, str],
    split: str,
    imgsz: int,
    batch: int,
    iou: float,
    conf: Optional[float],
    device: str,
    workers: int,
    project_dir: Path,
    eval_tag: str,
    figures_dir: Optional[Path] = None,
    plots: bool = True,
) -> Dict[str, Any]:
    """Run Ultralytics val() on one checkpoint and extract overall + per-class metrics."""
    settings.update({k: False for k in ("wandb", "mlflow", "comet", "clearml") if k in settings})
    model = YOLO(str(weights_path))
    eval_name = f"{run_name}_{eval_tag}"

    split_images = list_images(eval_data_root / "images" / split)
    total_instances, per_class_instances = count_split_labels(
        eval_data_root / "labels" / split, [p.stem for p in split_images], names
    )

    val_kwargs: Dict[str, Any] = dict(
        data=str(data_yaml),
        split=split,
        imgsz=imgsz,
        batch=batch,
        iou=iou,
        device=device,
        workers=workers,
        project=str(project_dir),
        name=eval_name,
        exist_ok=True,
        plots=plots,
        verbose=True,
    )
    if conf is not None:
        val_kwargs["conf"] = conf

    metrics = model.val(**val_kwargs)

    per_class: Dict[str, Dict[str, Any]] = {}
    for idx, cls_id in enumerate(metrics.ap_class_index):
        cls_name = model.names[int(cls_id)]
        p, r, ap50, ap50_95 = metrics.box.class_result(idx)
        per_class[cls_name] = {
            "instances": per_class_instances.get(cls_name, 0),
            "precision": round(float(p), 5),
            "recall": round(float(r), 5),
            "map50": round(float(ap50), 5),
            "map50_95": round(float(ap50_95), 5),
        }

    save_dir = Path(metrics.save_dir)
    copied_plots: List[str] = []
    if plots and figures_dir is not None:
        copied_plots = copy_eval_plots(save_dir, figures_dir, f"eval_{run_name}_{eval_tag}")

    return {
        "model": run_name,
        "weights": to_repo_relative(weights_path),
        "split": split,
        "condition": eval_tag,
        "num_images": len(split_images),
        "num_instances": total_instances,
        "imgsz": imgsz,
        "iou_thresh": iou,
        "conf_thresh": conf,
        "precision": round(float(metrics.box.mp), 5),
        "recall": round(float(metrics.box.mr), 5),
        "map50": round(float(metrics.box.map50), 5),
        "map50_95": round(float(metrics.box.map), 5),
        "speed_ms": {k: round(float(v), 3) for k, v in getattr(metrics, "speed", {}).items()},
        "per_class": per_class,
        "save_dir": to_repo_relative(save_dir),
        "copied_plots": copied_plots,
    }


def save_results_csv(records: List[Dict[str, Any]], csv_path: Path) -> None:
    """Save flattened overall + per-class evaluation metrics into CSV."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "model", "split", "condition", "num_images", "num_instances",
        "precision", "recall", "map50", "map50_95",
        *[f"{c}_ap50" for c in CLASS_ORDER],
        *[f"{c}_ap50_95" for c in CLASS_ORDER],
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for rec in records:
            row: Dict[str, Any] = {
                k: rec[k]
                for k in (
                    "model", "split", "condition", "num_images", "num_instances",
                    "precision", "recall", "map50", "map50_95",
                )
            }
            for c in CLASS_ORDER:
                cls_metrics = rec["per_class"].get(c, {})
                row[f"{c}_ap50"] = cls_metrics.get("map50", "")
                row[f"{c}_ap50_95"] = cls_metrics.get("map50_95", "")
            writer.writerow(row)


def print_ab_comparison(records: List[Dict[str, Any]]) -> None:
    """Print side-by-side Run B - Run A delta when both models exist for a split."""
    by_split: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for rec in records:
        by_split.setdefault(rec["split"], {})[rec["model"]] = rec

    for split, models in by_split.items():
        if len(models) == 2:
            names = list(models.keys())
            a, b = models[names[0]], models[names[1]]
            print(f"\n  Delta ({names[1]} - {names[0]}) on [{split}]: "
                  f"P={b['precision'] - a['precision']:+.4f}, "
                  f"R={b['recall'] - a['recall']:+.4f}, "
                  f"mAP50={b['map50'] - a['map50']:+.4f}, "
                  f"mAP50-95={b['map50_95'] - a['map50_95']:+.4f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate YOLOv8 checkpoints on clean val/test splits.")
    parser.add_argument(
        "--models", nargs="+", default=DEFAULT_MODELS,
        help="Model specs as name=path/to/best.pt (default: yolov8s_A and yolov8s_B)",
    )
    parser.add_argument("--data", type=str, default="configs/data.yaml", help="Path to data.yaml")
    parser.add_argument("--data-root", type=str, default=None, help="Override dataset root path")
    parser.add_argument("--splits", nargs="+", default=["val", "test"], choices=["train", "val", "test"])
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--iou", type=float, default=0.7, help="NMS IoU threshold (matches Kaggle train_args=0.7)")
    parser.add_argument("--conf", type=float, default=None, help="Optional confidence threshold (None=Ultralytics default 0.001)")
    parser.add_argument("--device", type=str, default="", help="CUDA device ('0', '0,1') or 'cpu' (auto if empty)")
    parser.add_argument("--workers", type=int, default=-1, help="Dataloader workers (-1=auto: 0 on Windows CPU, 2 otherwise)")
    parser.add_argument("--max-images", type=int, default=0, help="Limit images per split in an isolated folder (for dry-runs)")
    parser.add_argument("--out-dir", type=str, default="runs/eval", help="Directory for Ultralytics eval artifacts")
    parser.add_argument("--figures-dir", type=str, default="reports/figures", help="Directory to copy confusion matrix & PR plots")
    parser.add_argument("--json-out", type=str, default="reports/eval_clean.json")
    parser.add_argument("--csv-out", type=str, default="reports/eval_clean.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    workers = resolve_workers(args.workers, device)
    model_specs = parse_model_specs(args.models)
    data_yaml_path = (ROOT / args.data).resolve() if not Path(args.data).is_absolute() else Path(args.data)
    data_root, names = load_data_config(data_yaml_path, args.data_root)

    out_dir = (ROOT / args.out_dir).resolve()
    figures_dir = (ROOT / args.figures_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    eval_roots: Dict[str, Path] = {}
    eval_yamls: Dict[str, Path] = {}
    for split in args.splits:
        img_dir = data_root / "images" / split
        if not img_dir.exists():
            print(f"[WARN] Split directory not found: {img_dir}, skipping '{split}'.")
            continue

        n_imgs = len(list_images(img_dir))
        if args.max_images == 0 and split in EXPECTED_KAGGLE_SPLIT_SIZES:
            expected = EXPECTED_KAGGLE_SPLIT_SIZES[split]
            if n_imgs != expected:
                print(
                    f"[WARN] Split '{split}' has {n_imgs} images, but Kaggle checkpoints were trained on "
                    f"the 20k/3k split (expected {expected} '{split}' images). Sync with "
                    f"`load_dataset.py --train-samples 0 --val-samples 3000` before reporting final numbers!"
                )

        if args.max_images > 0:
            sub_root = build_isolated_subset(data_root, split, args.max_images, out_dir / f"subset_{split}_{args.max_images}")
            eval_roots[split] = sub_root
            eval_yamls[split] = write_resolved_data_yaml(
                sub_root,
                names,
                out_dir / f"data_{split}_subset.yaml",
                split_entries={"train": f"images/{split}", "val": f"images/{split}", "test": f"images/{split}"},
            )
        else:
            eval_roots[split] = data_root
            eval_yamls[split] = write_resolved_data_yaml(data_root, names, out_dir / "resolved_data.yaml")

    results: List[Dict[str, Any]] = []
    print(f"Running clean evaluation | device='{device}' | workers={workers} | iou={args.iou} | data_root='{data_root}'")
    for run_name, weights_path in model_specs:
        for split in args.splits:
            if split not in eval_yamls:
                continue
            rec = evaluate_checkpoint(
                run_name=run_name,
                weights_path=weights_path,
                data_yaml=eval_yamls[split],
                eval_data_root=eval_roots[split],
                names=names,
                split=split,
                imgsz=args.imgsz,
                batch=args.batch,
                iou=args.iou,
                conf=args.conf,
                device=device,
                workers=workers,
                project_dir=out_dir,
                eval_tag=split,
                figures_dir=figures_dir,
                plots=True,
            )
            results.append(rec)

    json_out = (ROOT / args.json_out).resolve()
    csv_out = (ROOT / args.csv_out).resolve()
    json_out.parent.mkdir(parents=True, exist_ok=True)
    with json_out.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    save_results_csv(results, csv_out)

    print("\n=== Clean Evaluation Summary ===")
    for rec in results:
        cls_str = ", ".join(
            f"{c}: {rec['per_class'][c]['map50']:.3f}/{rec['per_class'][c]['map50_95']:.3f}"
            for c in CLASS_ORDER if c in rec["per_class"]
        )
        print(
            f"  {rec['model']:10s} [{rec['split']:4s}, n={rec['num_images']:4d}] | "
            f"P={rec['precision']:.4f} R={rec['recall']:.4f} "
            f"mAP50={rec['map50']:.4f} mAP50-95={rec['map50_95']:.4f} | {cls_str}"
        )
    print_ab_comparison(results)
    print(f"\nSaved JSON -> {json_out}")
    print(f"Saved CSV  -> {csv_out}")


if __name__ == "__main__":
    main()

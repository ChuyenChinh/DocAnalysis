"""Build deterministic offline corrupted test copies and evaluate Run A vs Run B robustness."""
import argparse
import csv
import json
import shutil
import sys
import zlib
from pathlib import Path
from typing import Any, Callable, Dict, List

import albumentations as A
import numpy as np
from PIL import Image

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        return iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.evaluate import (
    CLASS_ORDER,
    DEFAULT_MODELS,
    EXPECTED_KAGGLE_SPLIT_SIZES,
    build_isolated_subset,
    evaluate_checkpoint,
    link_or_copy,
    list_images,
    load_data_config,
    parse_model_specs,
    resolve_device,
    resolve_workers,
    write_resolved_data_yaml,
)


def make_corruption_transform(corruption_name: str, per_image_seed: int) -> A.Compose:
    """
    Build a deterministic pixel-level corruption transform for a single image.
    Mirrors the degradation families in configs/aug.yaml with p=1.0 and fixed
    per-image seed so the same page always receives the identical corruption
    across dry-runs, full evaluations, and visualizations.
    """
    factories: Dict[str, Callable[[], List[Any]]] = {
        "blur": lambda: [A.Blur(blur_limit=(5, 7), p=1.0)],
        "motion_blur": lambda: [A.MotionBlur(blur_limit=(5, 7), p=1.0)],
        "gauss_noise": lambda: [A.GaussNoise(std_range=(0.020, 0.035), mean_range=(0.0, 0.0), p=1.0)],
        "iso_noise": lambda: [A.ISONoise(color_shift=(0.02, 0.05), intensity=(0.25, 0.50), p=1.0)],
        "brightness_contrast": lambda: [
            A.RandomBrightnessContrast(brightness_limit=(-0.25, 0.25), contrast_limit=(-0.25, 0.25), p=1.0)
        ],
        "jpeg_compression": lambda: [A.ImageCompression(quality_range=(20, 40), p=1.0)],
        "combined_scan": lambda: [
            A.Blur(blur_limit=(3, 5), p=1.0),
            A.GaussNoise(std_range=(0.015, 0.030), mean_range=(0.0, 0.0), p=1.0),
            A.RandomBrightnessContrast(brightness_limit=(-0.20, 0.20), contrast_limit=(-0.20, 0.20), p=1.0),
            A.ImageCompression(quality_range=(25, 45), p=1.0),
        ],
    }
    if corruption_name not in factories:
        raise ValueError(f"Unknown corruption '{corruption_name}'. Available: {list(factories.keys())}")
    return A.Compose(factories[corruption_name](), seed=per_image_seed)


ALL_CORRUPTIONS = [
    "blur",
    "motion_blur",
    "gauss_noise",
    "iso_noise",
    "brightness_contrast",
    "jpeg_compression",
    "combined_scan",
]


def derive_image_seed(base_seed: int, corruption_name: str, file_name: str) -> int:
    """Derive a stable 31-bit seed from (base_seed, corruption_name, file_name)."""
    key = f"{base_seed}:{corruption_name}:{file_name}".encode("utf-8")
    return zlib.crc32(key) & 0x7FFFFFFF


def prepare_corrupted_test_split(
    clean_root: Path,
    corrupted_root: Path,
    corruption_name: str,
    base_seed: int,
    max_images: int = 0,
    overwrite: bool = False,
) -> Path:
    """
    Generate `<corrupted_root>/<corruption_name>/{images/test,labels/test}` offline.
    Corrupted images are saved as lossless `.png` so PIL never applies an unintended
    extra JPEG pass on top of Gaussian/ISO noise or ImageCompression artifacts.
    """
    target_root = corrupted_root / corruption_name
    img_out_dir = target_root / "images" / "test"
    lbl_out_dir = target_root / "labels" / "test"
    meta_file = target_root / "corruption_meta.json"

    src_images = list_images(clean_root / "images" / "test")
    if max_images > 0:
        src_images = src_images[:max_images]
    if not src_images:
        raise FileNotFoundError(f"No test images found in {clean_root / 'images' / 'test'}")

    expected_meta = {
        "corruption": corruption_name,
        "base_seed": base_seed,
        "num_images": len(src_images),
        "source_root": str(clean_root.resolve()),
    }
    if not overwrite and meta_file.exists():
        try:
            existing_meta = json.loads(meta_file.read_text(encoding="utf-8"))
            if existing_meta == expected_meta and len(list_images(img_out_dir)) == len(src_images):
                return target_root
        except (OSError, json.JSONDecodeError):
            pass

    for d in (img_out_dir, lbl_out_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    # Clear stale cache files if reusing target directory
    for cache_file in (target_root / "labels").glob("*.cache"):
        cache_file.unlink()

    clean_lbl_dir = clean_root / "labels" / "test"
    for src_img in tqdm(src_images, desc=f"Corrupting [{corruption_name:19s}]", unit="page"):
        arr = np.asarray(Image.open(src_img).convert("RGB"))
        img_seed = derive_image_seed(base_seed, corruption_name, src_img.name)
        transform = make_corruption_transform(corruption_name, img_seed)
        corrupted = transform(image=arr)["image"]

        # Save lossless PNG to preserve exact synthetic noise / compression pixels
        Image.fromarray(corrupted).save(img_out_dir / f"{src_img.stem}.png", compress_level=1)

        src_lbl = clean_lbl_dir / f"{src_img.stem}.txt"
        if src_lbl.exists():
            link_or_copy(src_lbl, lbl_out_dir / src_lbl.name)

    meta_file.write_text(json.dumps(expected_meta, indent=2), encoding="utf-8")
    return target_root


def save_robustness_csv(rows: List[Dict[str, Any]], csv_path: Path) -> None:
    """Save per-condition metrics, clean deltas, and per-class AP50-95 to CSV."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "model", "condition", "num_images", "precision", "recall",
        "map50", "delta_map50_vs_clean", "map50_95", "delta_map50_95_vs_clean",
        *[f"{c}_ap50_95" for c in CLASS_ORDER],
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            out: Dict[str, Any] = {
                k: row[k]
                for k in (
                    "model", "condition", "num_images", "precision", "recall",
                    "map50", "delta_map50_vs_clean", "map50_95", "delta_map50_95_vs_clean",
                )
            }
            for c in CLASS_ORDER:
                out[f"{c}_ap50_95"] = row["per_class"].get(c, {}).get("map50_95", "")
            writer.writerow(out)


def print_robustness_table(rows: List[Dict[str, Any]], model_names: List[str], conditions: List[str]) -> None:
    """Print clean comparison table showing Run A vs Run B and B-A gain per corruption."""
    lookup = {(r["model"], r["condition"]): r for r in rows}
    print("\n=== Robustness Summary (Test Split: Clean vs Corrupted) ===")
    if len(model_names) == 2:
        m_a, m_b = model_names
        header = (
            f"  {'Condition':20s} | {m_a + ' mAP50 (d)':19s} | {m_b + ' mAP50 (d)':19s} | "
            f"{m_a + ' mAP50-95 (d)':21s} | {m_b + ' mAP50-95 (d)':21s} | {'B - A (50-95)':13s}"
        )
        print(header)
        print("  " + "-" * (len(header) - 2))
        for cond in conditions:
            ra, rb = lookup[(m_a, cond)], lookup[(m_b, cond)]
            gain = rb["map50_95"] - ra["map50_95"]
            print(
                f"  {cond:20s} | "
                f"{ra['map50']:.4f} ({ra['delta_map50_vs_clean']:+.4f})   | "
                f"{rb['map50']:.4f} ({rb['delta_map50_vs_clean']:+.4f})   | "
                f"{ra['map50_95']:.4f} ({ra['delta_map50_95_vs_clean']:+.4f})     | "
                f"{rb['map50_95']:.4f} ({rb['delta_map50_95_vs_clean']:+.4f})     | "
                f"{gain:+.4f}"
            )
    else:
        for r in rows:
            print(
                f"  {r['model']:10s} | {r['condition']:20s} | "
                f"mAP50={r['map50']:.4f} ({r['delta_map50_vs_clean']:+.4f}) | "
                f"mAP50-95={r['map50_95']:.4f} ({r['delta_map50_95_vs_clean']:+.4f})"
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Run A vs Run B robustness on corrupted test copies.")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--data", type=str, default="configs/data.yaml")
    parser.add_argument("--data-root", type=str, default=None, help="Override clean YOLO dataset root")
    parser.add_argument("--corruptions", nargs="+", default=ALL_CORRUPTIONS, choices=ALL_CORRUPTIONS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--conf", type=float, default=None)
    parser.add_argument("--device", type=str, default="")
    parser.add_argument("--workers", type=int, default=-1)
    parser.add_argument("--max-images", type=int, default=0, help="Limit test images (for fast dry-runs)")
    parser.add_argument("--overwrite-corrupted", action="store_true", help="Force regenerating corrupted test sets")
    parser.add_argument("--corrupted-dir", type=str, default="data/processed/yolo_corrupted")
    parser.add_argument("--out-dir", type=str, default="runs/robustness")
    parser.add_argument("--json-out", type=str, default="reports/eval_robustness.json")
    parser.add_argument("--csv-out", type=str, default="reports/eval_robustness.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    workers = resolve_workers(args.workers, device)
    model_specs = parse_model_specs(args.models)
    data_yaml_path = (ROOT / args.data).resolve() if not Path(args.data).is_absolute() else Path(args.data)
    clean_root, names = load_data_config(data_yaml_path, args.data_root)

    clean_test_count = len(list_images(clean_root / "images" / "test"))
    if args.max_images == 0 and clean_test_count != EXPECTED_KAGGLE_SPLIT_SIZES["test"]:
        print(
            f"[WARN] Clean test split has {clean_test_count} images, expected {EXPECTED_KAGGLE_SPLIT_SIZES['test']} "
            f"to match the Kaggle 20k/3k training split!"
        )

    corrupted_base = (ROOT / args.corrupted_dir).resolve()
    out_dir = (ROOT / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    condition_roots: Dict[str, Path] = {}
    if args.max_images > 0:
        condition_roots["clean"] = build_isolated_subset(
            clean_root, "test", args.max_images, out_dir / f"clean_subset_{args.max_images}"
        )
    else:
        condition_roots["clean"] = clean_root

    for cname in args.corruptions:
        condition_roots[cname] = prepare_corrupted_test_split(
            clean_root=clean_root,
            corrupted_root=corrupted_base,
            corruption_name=cname,
            base_seed=args.seed,
            max_images=args.max_images,
            overwrite=args.overwrite_corrupted,
        )

    conditions = ["clean"] + list(args.corruptions)
    raw_records: List[Dict[str, Any]] = []
    clean_baselines: Dict[str, Dict[str, float]] = {}

    print(
        f"Running robustness evaluation | device='{device}' | workers={workers} | "
        f"conditions={len(conditions)} | seed={args.seed}"
    )
    for run_name, weights_path in model_specs:
        for cond_name in conditions:
            cond_root = condition_roots[cond_name]
            cond_yaml = write_resolved_data_yaml(
                cond_root,
                names,
                out_dir / f"data_{cond_name}.yaml",
                split_entries={"train": "images/test", "val": "images/test", "test": "images/test"},
            )
            rec = evaluate_checkpoint(
                run_name=run_name,
                weights_path=weights_path,
                data_yaml=cond_yaml,
                eval_data_root=cond_root,
                names=names,
                split="test",
                imgsz=args.imgsz,
                batch=args.batch,
                iou=args.iou,
                conf=args.conf,
                device=device,
                workers=workers,
                project_dir=out_dir,
                eval_tag=cond_name,
                figures_dir=None,
                plots=False,
            )
            if cond_name == "clean":
                clean_baselines[run_name] = {"map50": rec["map50"], "map50_95": rec["map50_95"]}
            raw_records.append(rec)

    table_rows: List[Dict[str, Any]] = []
    for rec in raw_records:
        base = clean_baselines[rec["model"]]
        rec["delta_map50_vs_clean"] = round(rec["map50"] - base["map50"], 5)
        rec["delta_map50_95_vs_clean"] = round(rec["map50_95"] - base["map50_95"], 5)
        table_rows.append(rec)

    json_out = (ROOT / args.json_out).resolve()
    csv_out = (ROOT / args.csv_out).resolve()
    json_out.parent.mkdir(parents=True, exist_ok=True)
    with json_out.open("w", encoding="utf-8") as f:
        json.dump(table_rows, f, indent=2)
    save_robustness_csv(table_rows, csv_out)

    print_robustness_table(table_rows, [m for m, _ in model_specs], conditions)
    print(f"\nSaved JSON -> {json_out}")
    print(f"Saved CSV  -> {csv_out}")


if __name__ == "__main__":
    main()

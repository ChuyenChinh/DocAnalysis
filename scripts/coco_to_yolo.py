import argparse
import json
import os
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        return iterable


# PubLayNet COCO category_id (1..5) -> Ultralytics YOLO class_id (0..4)
CATEGORY_MAP: Dict[int, int] = {
    1: 0,  # Text
    2: 1,  # Title
    3: 2,  # List
    4: 3,  # Table
    5: 4,  # Figure
}


def coco_bbox_to_yolo(
    bbox: List[float],
    img_w: int,
    img_h: int,
    min_pixel_size: float = 1.0,
) -> Optional[Tuple[float, float, float, float]]:
    """
    Convert a COCO bounding box [x_min, y_min, width, height] in pixels
    to normalized YOLO format (x_center, y_center, width, height) in [0.0, 1.0].
    Clips box coordinates to image boundaries and drops degenerate boxes.
    """
    if img_w <= 0 or img_h <= 0 or len(bbox) != 4:
        return None

    x_min, y_min, box_w, box_h = [float(v) for v in bbox]
    if box_w <= 0.0 or box_h <= 0.0:
        return None

    # Clip box corners to image dimensions
    x1 = max(0.0, min(x_min, float(img_w)))
    y1 = max(0.0, min(y_min, float(img_h)))
    x2 = max(0.0, min(x_min + box_w, float(img_w)))
    y2 = max(0.0, min(y_min + box_h, float(img_h)))

    clipped_w = x2 - x1
    clipped_h = y2 - y1
    if clipped_w < min_pixel_size or clipped_h < min_pixel_size:
        return None

    x_center = ((x1 + x2) / 2.0) / float(img_w)
    y_center = ((y1 + y2) / 2.0) / float(img_h)
    w_norm = clipped_w / float(img_w)
    h_norm = clipped_h / float(img_h)

    # Clamp strictly within [0.0, 1.0] against floating-point rounding
    x_center = max(0.0, min(1.0, x_center))
    y_center = max(0.0, min(1.0, y_center))
    w_norm = max(0.0, min(1.0, w_norm))
    h_norm = max(0.0, min(1.0, h_norm))

    return x_center, y_center, w_norm, h_norm


def resolve_raw_image_path(
    img_info: Dict[str, Any],
    default_source_split: str,
    raw_img_root: Path,
) -> Optional[Path]:
    """
    Locate the source image file under `raw_img_root`.
    Checks `images/<source_split>/<file_name>`, `images/val/<file_name>`,
    `images/train/<file_name>`, and `<raw_img_root>/<file_name>`.
    """
    file_name = img_info["file_name"]
    source_split = img_info.get("source_split", default_source_split)

    candidates = [
        raw_img_root / source_split / file_name,
        raw_img_root / "val" / file_name,
        raw_img_root / "train" / file_name,
        raw_img_root / file_name,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def transfer_file(src: Path, dst: Path, use_hardlink: bool = False) -> None:
    if dst.exists():
        dst.unlink()
    if use_hardlink:
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def convert_split(
    split_name: str,
    coco_json_path: Path,
    raw_img_root: Path,
    yolo_out_dir: Path,
    use_hardlink: bool = False,
) -> Dict[str, int]:
    """
    Convert a single split ('train', 'val', or 'test') from COCO JSON to YOLO layout:
      - yolo_out_dir/images/<split_name>/<image_file>
      - yolo_out_dir/labels/<split_name>/<image_stem>.txt
    """
    with open(coco_json_path, "r", encoding="utf-8") as f:
        coco = json.load(f)

    images = coco.get("images", [])
    annotations = coco.get("annotations", [])

    img_to_anns: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for ann in annotations:
        if int(ann.get("iscrowd", 0)) == 1:
            continue
        img_to_anns[int(ann["image_id"])].append(ann)

    img_out_dir = yolo_out_dir / "images" / split_name
    lbl_out_dir = yolo_out_dir / "labels" / split_name

    # Clean old split output to avoid stale files from prior runs
    if img_out_dir.exists():
        shutil.rmtree(img_out_dir)
    if lbl_out_dir.exists():
        shutil.rmtree(lbl_out_dir)

    img_out_dir.mkdir(parents=True, exist_ok=True)
    lbl_out_dir.mkdir(parents=True, exist_ok=True)

    default_source = "train" if split_name == "train" else "val"

    converted_images = 0
    missing_images = 0
    written_boxes = 0
    skipped_boxes = 0

    for img_info in tqdm(images, desc=f"Converting {split_name:5s}", unit="page"):
        src_img_path = resolve_raw_image_path(img_info, default_source, raw_img_root)
        if src_img_path is None:
            missing_images += 1
            continue

        file_name = img_info["file_name"]
        img_w = int(img_info["width"])
        img_h = int(img_info["height"])
        img_id = int(img_info["id"])

        # Copy/link image to YOLO images/<split>/
        dst_img_path = img_out_dir / file_name
        transfer_file(src_img_path, dst_img_path, use_hardlink=use_hardlink)

        # Build YOLO label lines
        yolo_lines: List[str] = []
        for ann in img_to_anns.get(img_id, []):
            cat_id = int(ann["category_id"])
            if cat_id not in CATEGORY_MAP:
                skipped_boxes += 1
                continue

            yolo_cls = CATEGORY_MAP[cat_id]
            yolo_box = coco_bbox_to_yolo(ann["bbox"], img_w, img_h)
            if yolo_box is None:
                skipped_boxes += 1
                continue

            xc, yc, wn, hn = yolo_box
            yolo_lines.append(f"{yolo_cls} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}")
            written_boxes += 1

        # Write label file (empty file if page has 0 valid boxes, per Ultralytics spec)
        stem = Path(file_name).stem
        dst_lbl_path = lbl_out_dir / f"{stem}.txt"
        with open(dst_lbl_path, "w", encoding="utf-8") as lf:
            if yolo_lines:
                lf.write("\n".join(yolo_lines) + "\n")

        converted_images += 1

    return {
        "converted_images": converted_images,
        "missing_images": missing_images,
        "written_boxes": written_boxes,
        "skipped_boxes": skipped_boxes,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert PubLayNet subset COCO JSONs (train/val/test) to Ultralytics YOLO format."
    )
    parser.add_argument(
        "--subset-dir",
        type=str,
        default="data/processed/coco_subset",
        help="Directory containing subset train.json, val.json, and test.json",
    )
    parser.add_argument(
        "--raw-img-dir",
        type=str,
        default="data/raw/publaynet/images",
        help="Root directory of raw images (containing train/ and val/ folders)",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="data/processed/yolo",
        help="Output root directory for Ultralytics YOLO dataset",
    )
    parser.add_argument(
        "--hardlink",
        action="store_true",
        help="Use OS hardlinks instead of copying images to save disk space",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    subset_dir = Path(args.subset_dir)
    raw_img_root = Path(args.raw_img_dir)
    yolo_out_dir = Path(args.out_dir)

    splits = ["train", "val", "test"]
    summary: Dict[str, Dict[str, int]] = {}

    print(f"Converting COCO subset from {subset_dir} -> YOLO format at {yolo_out_dir} ...")
    for split_name in splits:
        coco_json_path = subset_dir / f"{split_name}.json"
        if not coco_json_path.exists():
            print(f"  [WARN] {coco_json_path} not found, skipping '{split_name}' split.")
            continue

        summary[split_name] = convert_split(
            split_name=split_name,
            coco_json_path=coco_json_path,
            raw_img_root=raw_img_root,
            yolo_out_dir=yolo_out_dir,
            use_hardlink=args.hardlink,
        )

    print("\n=== COCO -> YOLO Conversion Summary ===")
    for split_name, stats in summary.items():
        print(
            f"  {split_name.upper():5s}: {stats['converted_images']:5d} images | "
            f"{stats['written_boxes']:6d} YOLO boxes | "
            f"missing imgs: {stats['missing_images']} | "
            f"skipped boxes: {stats['skipped_boxes']}"
        )
    print(f"YOLO dataset ready at: {yolo_out_dir.resolve()}")


if __name__ == "__main__":
    main()

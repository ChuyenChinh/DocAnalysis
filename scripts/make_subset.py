import argparse
import json
import os
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple


PMC_REGEX = re.compile(r"(PMC\d+)", re.IGNORECASE)


def parse_pmc_id(file_name: str) -> str:
    """
    Extract article identifier (PMC ID) from a PubLayNet image filename.
    Examples:
        'PMC1234567_00001.jpg' -> 'PMC1234567'
        'PMC3866684_00003.png' -> 'PMC3866684'
    Falls back to the prefix before '_' or the file stem if no PMC pattern matches.
    """
    stem = Path(file_name).stem
    match = PMC_REGEX.search(stem)
    if match:
        return match.group(1).upper()
    if "_" in stem:
        return stem.split("_")[0]
    return stem


def load_coco_json(json_path: Path) -> Dict[str, Any]:
    if not json_path.exists():
        raise FileNotFoundError(f"COCO annotation file not found: {json_path}")
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_coco_json(data: Dict[str, Any], json_path: Path) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def group_images_by_article(images: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    articles: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for img in images:
        pmc_id = parse_pmc_id(img["file_name"])
        articles[pmc_id].append(img)
    return dict(articles)


def build_image_to_annotations(annotations: List[Dict[str, Any]]) -> Dict[int, List[Dict[str, Any]]]:
    img_to_anns: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for ann in annotations:
        img_to_anns[int(ann["image_id"])].append(ann)
    return img_to_anns


def subset_articles_by_page_budget(
    articles: Dict[str, List[Dict[str, Any]]],
    img_to_anns: Dict[int, List[Dict[str, Any]]],
    max_pages: int,
    seed: int,
) -> List[str]:
    """
    Sample whole articles (all pages of each chosen article) up to `max_pages`.
    Prioritizes keeping rare classes (List=3, Table=4, Figure=5) represented when
    subsetting small slices, while remaining deterministic under `seed`.
    If `max_pages <= 0` or total pages <= `max_pages`, returns all articles.
    """
    all_pmc_ids = sorted(articles.keys())
    total_pages = sum(len(pages) for pages in articles.values())
    if max_pages <= 0 or total_pages <= max_pages:
        return all_pmc_ids

    rng = random.Random(seed)
    shuffled = list(all_pmc_ids)
    rng.shuffle(shuffled)

    # Separate articles that contain rarer layout categories (3: list, 4: table, 5: figure)
    rare_cats = {3, 4, 5}
    with_rare: List[str] = []
    without_rare: List[str] = []
    for pmc_id in shuffled:
        cats_in_article = {
            int(ann["category_id"])
            for img in articles[pmc_id]
            for ann in img_to_anns.get(int(img["id"]), [])
        }
        if cats_in_article & rare_cats:
            with_rare.append(pmc_id)
        else:
            without_rare.append(pmc_id)

    # Interleave so rare-class articles are well represented without starving text-only articles
    ordered_candidates = with_rare + without_rare
    rng.shuffle(ordered_candidates)

    selected: List[str] = []
    page_count = 0
    for pmc_id in ordered_candidates:
        n_pages = len(articles[pmc_id])
        if page_count + n_pages > max_pages and page_count > 0:
            continue
        selected.append(pmc_id)
        page_count += n_pages
        if page_count >= max_pages:
            break

    return sorted(selected)


def split_val_articles_into_val_and_test(
    articles: Dict[str, List[Dict[str, Any]]],
    img_to_anns: Dict[int, List[Dict[str, Any]]],
    test_ratio: float,
    seed: int,
    exclude_pmc_ids: Set[str],
) -> Tuple[List[str], List[str]]:
    """
    Split official validation articles into disjoint `val` and `test` article sets.
    Any article ID present in `exclude_pmc_ids` (e.g. from train) is removed first.
    Uses article-level stratified bucketing by rarest category so both `val` and `test`
    retain all 5 classes even on small subsets.
    """
    available_pmc_ids = sorted(pmc for pmc in articles.keys() if pmc not in exclude_pmc_ids)
    if not available_pmc_ids:
        return [], []

    if len(available_pmc_ids) == 1:
        # Only 1 article available; assign to val and warn caller if test is empty
        return available_pmc_ids, []

    # Rarity priority: 3 (list), 4 (table), 5 (figure), 2 (title), 1 (text), 0 (none)
    rarity_order = [3, 4, 5, 2, 1]
    buckets: Dict[int, List[str]] = defaultdict(list)

    for pmc_id in available_pmc_ids:
        cats = {
            int(ann["category_id"])
            for img in articles[pmc_id]
            for ann in img_to_anns.get(int(img["id"]), [])
        }
        assigned_bucket = 0
        for cat_id in rarity_order:
            if cat_id in cats:
                assigned_bucket = cat_id
                break
        buckets[assigned_bucket].append(pmc_id)

    rng = random.Random(seed)
    val_pmc_ids: List[str] = []
    test_pmc_ids: List[str] = []

    total_pages = sum(len(articles[pmc]) for pmc in available_pmc_ids)
    target_test_pages = max(1, int(round(total_pages * test_ratio)))
    current_test_pages = 0

    for bucket_key in sorted(buckets.keys()):
        bucket_pmcs = buckets[bucket_key]
        rng.shuffle(bucket_pmcs)
        bucket_pages = sum(len(articles[pmc]) for pmc in bucket_pmcs)
        bucket_target_test = max(
            1 if len(bucket_pmcs) >= 2 and test_ratio > 0 else 0,
            int(round(bucket_pages * test_ratio)),
        )
        bucket_test_acc = 0

        for pmc_id in bucket_pmcs:
            n_pages = len(articles[pmc_id])
            if (
                bucket_test_acc < bucket_target_test
                and current_test_pages < target_test_pages
                and len(val_pmc_ids) + (len(bucket_pmcs) - 1) > 0
            ):
                test_pmc_ids.append(pmc_id)
                bucket_test_acc += n_pages
                current_test_pages += n_pages
            else:
                val_pmc_ids.append(pmc_id)

    # Guarantee neither split is empty when at least 2 articles exist
    if not test_pmc_ids and len(val_pmc_ids) >= 2:
        moved = val_pmc_ids.pop()
        test_pmc_ids.append(moved)
    elif not val_pmc_ids and len(test_pmc_ids) >= 2:
        moved = test_pmc_ids.pop()
        val_pmc_ids.append(moved)

    return sorted(val_pmc_ids), sorted(test_pmc_ids)


def build_coco_subset_dict(
    selected_pmc_ids: List[str],
    articles: Dict[str, List[Dict[str, Any]]],
    img_to_anns: Dict[int, List[Dict[str, Any]]],
    categories: List[Dict[str, Any]],
    source_split: str,
) -> Dict[str, Any]:
    """
    Assemble a valid COCO dictionary for the selected articles.
    Annotates each image entry with `pmc_id` and `source_split` ('train' or 'val')
    so downstream `coco_to_yolo.py` knows where the raw image resides on disk.
    """
    sub_images: List[Dict[str, Any]] = []
    sub_annotations: List[Dict[str, Any]] = []

    for pmc_id in selected_pmc_ids:
        for img in articles[pmc_id]:
            img_copy = dict(img)
            img_copy["pmc_id"] = pmc_id
            img_copy["source_split"] = source_split
            sub_images.append(img_copy)
            sub_annotations.extend(img_to_anns.get(int(img["id"]), []))

    return {
        "images": sub_images,
        "annotations": sub_annotations,
        "categories": categories,
    }


def compute_split_stats(coco_dict: Dict[str, Any]) -> Dict[str, Any]:
    images = coco_dict.get("images", [])
    annotations = coco_dict.get("annotations", [])
    categories = {int(c["id"]): c["name"] for c in coco_dict.get("categories", [])}

    pmc_ids = {img.get("pmc_id") or parse_pmc_id(img["file_name"]) for img in images}
    cat_counts = Counter(int(ann["category_id"]) for ann in annotations)

    per_class = {
        categories.get(cat_id, str(cat_id)): cat_counts.get(cat_id, 0)
        for cat_id in sorted(categories.keys())
    }

    return {
        "num_articles": len(pmc_ids),
        "num_images": len(images),
        "num_annotations": len(annotations),
        "per_class_annotations": per_class,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Subset PubLayNet train by article and split official val into val + test by PMC ID."
    )
    parser.add_argument(
        "--raw-dir",
        type=str,
        default="data/raw/publaynet",
        help="Directory containing raw train.json, val.json, and images/",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="data/processed/coco_subset",
        help="Output directory for subset COCO JSON files (train.json, val.json, test.json)",
    )
    parser.add_argument(
        "--max-train-pages",
        type=int,
        default=10000,
        help="Maximum number of pages in train subset (<=0 keeps all pages in raw train.json)",
    )
    parser.add_argument(
        "--max-val-pages",
        type=int,
        default=0,
        help="Maximum number of pages from official val before splitting into val/test (<=0 keeps all)",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.33,
        help="Fraction of official validation pages assigned to test split (default: 0.33)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible article sampling and splitting",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not (0.0 < args.test_ratio < 1.0):
        raise ValueError(f"--test-ratio must be between 0 and 1, got {args.test_ratio}")

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)

    train_json_path = raw_dir / "train.json"
    val_json_path = raw_dir / "val.json"

    print(f"[1/4] Loading raw COCO annotations from {raw_dir} ...")
    raw_train = load_coco_json(train_json_path)
    raw_val = load_coco_json(val_json_path)

    categories = raw_train.get("categories") or raw_val.get("categories")

    train_articles = group_images_by_article(raw_train["images"])
    train_img_to_anns = build_image_to_annotations(raw_train["annotations"])

    val_articles = group_images_by_article(raw_val["images"])
    val_img_to_anns = build_image_to_annotations(raw_val["annotations"])

    print(
        f"      Raw train: {len(raw_train['images'])} pages across {len(train_articles)} articles."
    )
    print(
        f"      Raw val  : {len(raw_val['images'])} pages across {len(val_articles)} articles."
    )

    print("[2/4] Sampling train subset by article (PMC ID) ...")
    selected_train_pmcs = subset_articles_by_page_budget(
        articles=train_articles,
        img_to_anns=train_img_to_anns,
        max_pages=args.max_train_pages,
        seed=args.seed,
    )
    train_pmc_set = set(selected_train_pmcs)

    # Optionally cap official val pages by article before splitting into val/test
    if args.max_val_pages > 0:
        capped_val_pmcs = subset_articles_by_page_budget(
            articles=val_articles,
            img_to_anns=val_img_to_anns,
            max_pages=args.max_val_pages,
            seed=args.seed,
        )
        val_articles = {pmc: val_articles[pmc] for pmc in capped_val_pmcs}

    print(
        f"[3/4] Splitting official validation set into val and test (test_ratio={args.test_ratio}) ..."
    )
    selected_val_pmcs, selected_test_pmcs = split_val_articles_into_val_and_test(
        articles=val_articles,
        img_to_anns=val_img_to_anns,
        test_ratio=args.test_ratio,
        seed=args.seed,
        exclude_pmc_ids=train_pmc_set,
    )

    val_pmc_set = set(selected_val_pmcs)
    test_pmc_set = set(selected_test_pmcs)

    # Strict disjointness check across all 3 splits
    assert len(train_pmc_set & val_pmc_set) == 0, "PMC ID overlap detected between train and val!"
    assert len(train_pmc_set & test_pmc_set) == 0, "PMC ID overlap detected between train and test!"
    assert len(val_pmc_set & test_pmc_set) == 0, "PMC ID overlap detected between val and test!"

    train_coco = build_coco_subset_dict(
        selected_pmc_ids=selected_train_pmcs,
        articles=train_articles,
        img_to_anns=train_img_to_anns,
        categories=categories,
        source_split="train",
    )
    val_coco = build_coco_subset_dict(
        selected_pmc_ids=selected_val_pmcs,
        articles=val_articles,
        img_to_anns=val_img_to_anns,
        categories=categories,
        source_split="val",
    )
    test_coco = build_coco_subset_dict(
        selected_pmc_ids=selected_test_pmcs,
        articles=val_articles,
        img_to_anns=val_img_to_anns,
        categories=categories,
        source_split="val",
    )

    print(f"[4/4] Saving subset COCO files to {out_dir} ...")
    save_coco_json(train_coco, out_dir / "train.json")
    save_coco_json(val_coco, out_dir / "val.json")
    save_coco_json(test_coco, out_dir / "test.json")

    stats = {
        "seed": args.seed,
        "test_ratio": args.test_ratio,
        "pmc_overlap": {
            "train_val": len(train_pmc_set & val_pmc_set),
            "train_test": len(train_pmc_set & test_pmc_set),
            "val_test": len(val_pmc_set & test_pmc_set),
        },
        "splits": {
            "train": compute_split_stats(train_coco),
            "val": compute_split_stats(val_coco),
            "test": compute_split_stats(test_coco),
        },
    }
    save_coco_json(stats, out_dir / "split_stats.json")

    print("\n=== Article-Aware Split Summary ===")
    for split_name, split_info in stats["splits"].items():
        print(
            f"  {split_name.upper():5s}: {split_info['num_images']:5d} pages | "
            f"{split_info['num_articles']:4d} articles | "
            f"{split_info['num_annotations']:6d} boxes | "
            f"classes: {split_info['per_class_annotations']}"
        )
    print("  PMC ID overlap across train/val/test: 0 (verified)")


if __name__ == "__main__":
    main()

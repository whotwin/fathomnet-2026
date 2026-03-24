"""检查 COCO JSON 中 image id 是否连续，以及哪些图片文件缺失。

用法:
    python check_missing.py train_dataset.json --image-dir images
    python check_missing.py train_dataset.json --image-dir images --output missing.json
"""

import argparse
import json
import sys
from pathlib import Path


def check_id_continuity(images: list) -> list[tuple[int, int]]:
    """检查 image id 是否连续，返回所有间隙区间列表。

    Returns:
        List of (start, end) tuples representing missing id ranges (inclusive).
    """
    ids = sorted({img["id"] for img in images})
    if not ids:
        return []

    gaps = []
    for i in range(len(ids) - 1):
        if ids[i + 1] - ids[i] > 1:
            gaps.append((ids[i] + 1, ids[i + 1] - 1))

    return gaps


def check_missing_files(images: list, image_dir: Path) -> list[dict]:
    """检查哪些图片文件在目录中不存在。

    Returns:
        List of image entries with missing files.
    """
    present: set[str] = set()
    for f in image_dir.iterdir():
        if f.is_file() and f.suffix.lower() in (".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp"):
            present.add(f.name)

    missing = [img for img in images if img["file_name"] not in present]
    return missing


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_path", type=str, help="Path to COCO-format dataset JSON file")
    parser.add_argument("--image-dir", "-o", type=str, default="./images",
                        help="Image directory to check against")
    parser.add_argument("--output", "-x", type=str, default=None,
                        help="Output JSON path for missing entries (default: <dataset>_missing.json)")

    args = parser.parse_args()
    json_path = Path(args.dataset_path)
    image_dir = Path(args.image_dir)

    if not json_path.exists():
        print(f"Dataset file not found: {json_path}")
        return 1

    dataset = json.load(open(json_path, encoding="utf-8"))
    images = dataset.get("images", [])
    print(f"Dataset: {json_path.name}")
    print(f"  Image entries: {len(images)}")

    if not images:
        print("  No image entries")
        return 0

    # Check ID continuity
    gaps = check_id_continuity(images)
    all_ids = sorted({img["id"] for img in images})
    print(f"  ID range: {all_ids[0]} ~ {all_ids[-1]}")

    if gaps:
        print(f"\n  [X] ID not continuous, {len(gaps)} gap(s) found:")
        for start, end in gaps:
            print(f"    Missing IDs: {start} ~ {end} ({end - start + 1} IDs)")
    else:
        print(f"\n  [OK] ID is continuous")

    # Check missing files
    if image_dir.exists():
        present_count = sum(
            1 for f in image_dir.iterdir()
            if f.is_file() and f.suffix.lower() in (".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp")
        )
        print(f"\n  Image dir: {image_dir}")
        print(f"  Files in dir: {present_count}")

        missing = check_missing_files(images, image_dir)
        print(f"  Missing files: {len(missing)}")

        if missing:
            print(f"\n  [X] Missing files:")
            for img in missing[:20]:
                print(f"    - {img['file_name']} (id={img['id']})")
            if len(missing) > 20:
                print(f"    ... and {len(missing) - 20} more")

            # Write missing entries to JSON
            output_path = Path(args.output) if args.output else json_path.parent / f"{json_path.stem}_missing.json"

            output_data = {"images": missing}

            if "annotations" in dataset:
                present_ids = {img["id"] for img in images if img["file_name"] not in {m["file_name"] for m in missing}}
                output_data["annotations"] = [
                    ann for ann in dataset["annotations"]
                    if ann["image_id"] in present_ids
                ]
            if "categories" in dataset:
                output_data["categories"] = dataset["categories"]

            output_path.write_text(json.dumps(output_data, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"\n  Missing entries saved to: {output_path}")
        else:
            print(f"\n  [OK] All files exist, no download needed")
    else:
        print(f"\n  Image dir not found: {image_dir}")

    return 0


if __name__ == "__main__":
    sys.exit(main())

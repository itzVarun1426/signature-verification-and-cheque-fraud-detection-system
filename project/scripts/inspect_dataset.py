#!/usr/bin/env python3
"""
Inspect the signature verification dataset.

Scans the dataset directory for user folders and records statistics
including number of users, genuine/forged signatures, image dimensions, formats, etc.

Outputs a summary to stdout and optionally writes a JSON report.
"""
import os
import json
import argparse
from pathlib import Path
from PIL import Image

def scan_user_folders(root: Path):
    """Find user folders under a root; works for both flat and train/test layouts."""
    subdirs = [p for p in root.iterdir() if p.is_dir()]

    # If the root contains exactly 'train' and 'test', treat them as split folders.
    if set(d.name for d in subdirs) == {"train", "test"}:
        split_folders = {}
        for split_name in ["train", "test"]:
            split_folders[split_name] = [
                p for p in (root / split_name).iterdir() if p.is_dir()
            ]
        return split_folders

    # Otherwise treat root itself as the user folder location.
    return {"all": subdirs}


def inspect_dataset(dataset_root: Path):
    """Inspect the dataset and return statistics."""
    stats = {
        "genuine_users": 0,
        "forged_users": 0,
        "genuine_images": 0,
        "forged_images": 0,
        "genuine_exts": {},
        "forged_exts": {},
        "genuine_dimensions": [],
        "forged_dimensions": [],
        "users": [],
        "splits": {},
    }

    split_folders = scan_user_folders(dataset_root)

    for split_name, user_dirs in split_folders.items():
        split_stats = {
            "genuine_users": 0,
            "forged_users": 0,
            "genuine_images": 0,
            "forged_images": 0,
        }

        for user_dir in sorted(user_dirs):
            if not user_dir.is_dir():
                continue
            user_id = user_dir.name
            is_genuine = not user_id.endswith("_forg")
            is_forged = user_id.endswith("_forg")

            images = []
            for img_path in user_dir.iterdir():
                if img_path.is_file():
                    images.append(img_path)

            user_stats = {
                "user_id": user_id,
                "is_genuine": is_genuine,
                "is_forged": is_forged,
                "image_count": len(images),
            }

            if is_genuine:
                split_stats["genuine_users"] += 1
                split_stats["genuine_images"] += len(images)
            elif is_forged:
                split_stats["forged_users"] += 1
                split_stats["forged_images"] += len(images)

            exts = {}
            dimensions = []
            for img_path in images:
                ext = img_path.suffix.lower()
                exts[ext] = exts.get(ext, 0) + 1
                try:
                    with Image.open(img_path) as img:
                        dimensions.append(img.size)
                except Exception as e:
                    print(f"Warning: could not open {img_path}: {e}")

            user_stats["extensions"] = exts
            user_stats["dimensions"] = dimensions
            stats["users"].append(user_stats)

            if is_genuine:
                for ext, cnt in exts.items():
                    stats["genuine_exts"][ext] = stats["genuine_exts"].get(ext, 0) + cnt
            elif is_forged:
                for ext, cnt in exts.items():
                    stats["forged_exts"][ext] = stats["forged_exts"].get(ext, 0) + cnt

            if is_genuine:
                stats["genuine_dimensions"].extend(dimensions)
            elif is_forged:
                stats["forged_dimensions"].extend(dimensions)

        split_stats["users"] = split_stats["genuine_users"] + split_stats["forged_users"]
        stats["splits"][split_name] = split_stats

    # Overall counts from all splits
    stats["genuine_users"] = sum(s["genuine_users"] for s in stats["splits"].values())
    stats["forged_users"] = sum(s["forged_users"] for s in stats["splits"].values())
    stats["genuine_images"] = sum(s["genuine_images"] for s in stats["splits"].values())
    stats["forged_images"] = sum(s["forged_images"] for s in stats["splits"].values())

    return stats


def print_summary(stats: dict):
    """Print a human-readable summary."""
    print("=== Dataset Inspection Summary ===")
    print(f"Genuine users: {stats['genuine_users']}")
    print(f"Forged users: {stats['forged_users']}")
    print(f"Genuine images: {stats['genuine_images']}")
    print(f"Forged images: {stats['forged_images']}")

    for split_name, split_stats in stats["splits"].items():
        print(f"\nSplit: {split_name}")
        print(f"  Genuine users: {split_stats['genuine_users']}")
        print(f"  Forged users: {split_stats['forged_users']}")
        print(f"  Genuine images: {split_stats['genuine_images']}")
        print(f"  Forged images: {split_stats['forged_images']}")

    print("\nExtension counts:")
    print("  Genuine:", stats["genuine_exts"])
    print("  Forged:", stats["forged_exts"])

    def dim_summary(dims, label):
        if not dims:
            return f"{label}: no images"
        widths = [w for w, h in dims]
        heights = [h for w, h in dims]
        return (
            f"{label}: {len(dims)} images, "
            f"width range {min(widths)}-{max(widths)}, "
            f"height range {min(heights)}-{max(heights)}"
        )

    print(dim_summary(stats["genuine_dimensions"], "Genuine dimensions"))
    print(dim_summary(stats["forged_dimensions"], "Forged dimensions"))

    # Show per-user sample stats (optional)
    print("\nPer-user sample (first 5 users):")
    for user in stats["users"][:5]:
        print(f"  {user['user_id']}: {user['image_count']} images, extensions {user['extensions']}")


def write_json_report(stats: dict, output_path: Path):
    """Write the raw statistics to a JSON file."""
    # Convert lists to lists of dicts for JSON serialization
    with open(output_path, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"\nJSON report written to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Inspect signature verification dataset")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("dataset/sign_data/sign_data"),
        help="Root of the dataset (default: dataset/sign_data/sign_data)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional path to write JSON report",
    )
    args = parser.parse_args()

    if not args.dataset_root.exists():
        print(f"Error: dataset root '{args.dataset_root}' does not exist.")
        return

    stats = inspect_dataset(args.dataset_root)
    print_summary(stats)

    if args.output:
        write_json_report(stats, args.output)


if __name__ == "__main__":
    main()
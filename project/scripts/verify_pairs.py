#!/usr/bin/env python3
"""
Verification script for signature pairs dataset.

Checks:
1. Total, genuine, forged, and negative pair counts for train/val/test splits.
2. Label consistency (label=1 for genuine, label=0 for forged/negative).
3. Data leakage between train, validation, and test splits (user IDs & image paths).
4. Physical image file existence for all pairs.
5. Random sampling of 20 pairs and creating a visual grid image (processed/pairs_visualization.png).
"""

import csv
import json
import random
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "processed"
PROCESSED_IMGS_DIR = PROCESSED_DIR / "processed"


def load_pairs_csv(csv_path: Path):
    pairs = []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            row["label"] = int(row["label"])
            pairs.append(row)
    return pairs


def find_image_path(split: str, user_id: str, img_name: str, pair_type: str, is_first: bool = True) -> Path:
    """
    Locate the processed image on disk.
    Genuine images are stored under processed/{split}/genuine/{user}_{img_name}.
    Forged images are under processed/{split}/forged/{user}_{img_name}.
    """
    # Try genuine folder first
    gen_path = PROCESSED_IMGS_DIR / split / "genuine" / f"{user_id}_{img_name}"
    if gen_path.exists():
        return gen_path
    
    # Try forged folder
    forg_path = PROCESSED_IMGS_DIR / split / "forged" / f"{user_id}_{img_name}"
    if forg_path.exists():
        return forg_path
    
    return gen_path  # Return default path even if non-existent for error reporting


def verify_dataset():
    splits = ["train", "val", "test"]
    split_data = {}
    all_users_by_split = {}
    all_img_paths_by_split = {}

    total_pairs_all = 0
    genuine_pairs_all = 0
    forged_pairs_all = 0
    negative_pairs_all = 0
    
    errors = []

    print("==================================================")
    print("VERIFYING SIGNATURE PAIRS DATASET")
    print("==================================================\n")

    for split in splits:
        csv_file = PROCESSED_DIR / f"{split}_pairs.csv"
        if not csv_file.exists():
            errors.append(f"Missing manifest file: {csv_file}")
            continue

        pairs = load_pairs_csv(csv_file)
        split_users = set()
        split_img_paths = set()

        cnt_total = len(pairs)
        cnt_genuine = 0
        cnt_forged = 0
        cnt_negative = 0

        for idx, row in enumerate(pairs):
            label = row["label"]
            u1, u2 = row["user1"], row["user2"]
            img1, img2 = row["img1"], row["img2"]
            ptype = row["pair_type"]

            split_users.add(u1)
            split_users.add(u2)

            # Check label consistency
            if ptype == "genuine":
                cnt_genuine += 1
                if label != 1:
                    errors.append(f"[{split}:{idx}] Genuine pair has label={label} (expected 1)")
                if u1 != u2:
                    errors.append(f"[{split}:{idx}] Genuine pair has user mismatch: {u1} vs {u2}")
            elif ptype == "forged":
                cnt_forged += 1
                if label != 0:
                    errors.append(f"[{split}:{idx}] Forged pair has label={label} (expected 0)")
                if u1 != u2:
                    errors.append(f"[{split}:{idx}] Forged pair has user mismatch: {u1} vs {u2}")
            elif ptype == "negative":
                cnt_negative += 1
                if label != 0:
                    errors.append(f"[{split}:{idx}] Negative pair has label={label} (expected 0)")
                if u1 == u2:
                    errors.append(f"[{split}:{idx}] Negative pair has same user: {u1}")
            else:
                errors.append(f"[{split}:{idx}] Unknown pair_type: {ptype}")

            # Find image paths
            path1 = find_image_path(split, u1, img1, ptype, is_first=True)
            path2 = find_image_path(split, u2, img2, ptype, is_first=False)

            if not path1.exists():
                errors.append(f"[{split}:{idx}] Image 1 missing: {path1}")
            else:
                split_img_paths.add(path1)

            if not path2.exists():
                errors.append(f"[{split}:{idx}] Image 2 missing: {path2}")
            else:
                split_img_paths.add(path2)

        split_data[split] = {
            "total": cnt_total,
            "genuine": cnt_genuine,
            "forged": cnt_forged,
            "negative": cnt_negative,
            "users_count": len(split_users),
            "images_count": len(split_img_paths),
            "pairs": pairs,
        }

        all_users_by_split[split] = split_users
        all_img_paths_by_split[split] = split_img_paths

        total_pairs_all += cnt_total
        genuine_pairs_all += cnt_genuine
        forged_pairs_all += cnt_forged
        negative_pairs_all += cnt_negative

        print(f"--- Split: {split.upper()} ---")
        print(f"  Total pairs     : {cnt_total}")
        print(f"  Genuine (1)     : {cnt_genuine}")
        print(f"  Forged (0)      : {cnt_forged}")
        print(f"  Negative (0)    : {cnt_negative}")
        print(f"  Unique users    : {len(split_users)}")
        print(f"  Unique images   : {len(split_img_paths)}")
        print()

    print("--- OVERALL DATASET SUMMARY ---")
    print(f"  Total pairs across splits   : {total_pairs_all}")
    print(f"  Genuine pairs (label 1)     : {genuine_pairs_all}")
    print(f"  Forged pairs (label 0)      : {forged_pairs_all}")
    print(f"  Negative pairs (label 0)    : {negative_pairs_all}")
    print(f"  Training pairs              : {split_data.get('train', {}).get('total', 0)}")
    print(f"  Validation pairs            : {split_data.get('val', {}).get('total', 0)}")
    print(f"  Test pairs                  : {split_data.get('test', {}).get('total', 0)}")
    print()

    # Data Leakage Checks
    print("--- DATA LEAKAGE CHECKS ---")
    leakage_found = False

    u_train = all_users_by_split.get("train", set())
    u_val = all_users_by_split.get("val", set())
    u_test = all_users_by_split.get("test", set())

    train_val_users = u_train & u_val
    train_test_users = u_train & u_test
    val_test_users = u_val & u_test

    if train_val_users:
        print(f"  [ERROR] User leakage between train & val: {train_val_users}")
        leakage_found = True
    else:
        print("  [OK] Zero user overlap between train & val.")

    if train_test_users:
        print(f"  [ERROR] User leakage between train & test: {train_test_users}")
        leakage_found = True
    else:
        print("  [OK] Zero user overlap between train & test.")

    if val_test_users:
        print(f"  [ERROR] User leakage between val & test: {val_test_users}")
        leakage_found = True
    else:
        print("  [OK] Zero user overlap between val & test.")

    img_train = all_img_paths_by_split.get("train", set())
    img_val = all_img_paths_by_split.get("val", set())
    img_test = all_img_paths_by_split.get("test", set())

    if (img_train & img_val) or (img_train & img_test) or (img_val & img_test):
        print("  [ERROR] Image path leakage detected across splits!")
        leakage_found = True
    else:
        print("  [OK] Zero image path overlap across splits.")

    print()

    # Report Errors
    if errors:
        print(f"[WARNING/ERROR] Total integrity errors found: {len(errors)}")
        for e in errors[:10]:
            print(f"  - {e}")
        if len(errors) > 10:
            print(f"  ... and {len(errors) - 10} more errors.")
    else:
        print("[OK] All label checks and file existence checks PASSED with 0 errors!")

    print("\n==================================================")
    print("GENERATING VISUALIZATION FOR 20 RANDOM PAIRS")
    print("==================================================")

    # Sample 20 random pairs reproducibly
    rng = random.Random(42)

    selected_pairs = []

    # Get sample across splits and pair types
    for s in ["train", "val", "test"]:
        pairs = split_data[s]["pairs"]
        gen_p = [p for p in pairs if p["pair_type"] == "genuine"]
        forg_p = [p for p in pairs if p["pair_type"] == "forged"]
        neg_p = [p for p in pairs if p["pair_type"] == "negative"]

        if s == "train":
            selected_pairs.extend([(s, p) for p in rng.sample(gen_p, min(5, len(gen_p)))])
            selected_pairs.extend([(s, p) for p in rng.sample(forg_p, min(5, len(forg_p)))])
            selected_pairs.extend([(s, p) for p in rng.sample(neg_p, min(2, len(neg_p)))])
        elif s == "val":
            selected_pairs.extend([(s, p) for p in rng.sample(gen_p, min(2, len(gen_p)))])
            selected_pairs.extend([(s, p) for p in rng.sample(forg_p, min(2, len(forg_p)))])
        elif s == "test":
            selected_pairs.extend([(s, p) for p in rng.sample(gen_p, min(2, len(gen_p)))])
            selected_pairs.extend([(s, p) for p in rng.sample(forg_p, min(2, len(forg_p)))])

    # Truncate or pad to exactly 20 pairs
    if len(selected_pairs) > 20:
        selected_pairs = selected_pairs[:20]
    elif len(selected_pairs) < 20:
        extra = [("train", p) for p in rng.sample(split_data["train"]["pairs"], 20 - len(selected_pairs))]
        selected_pairs.extend(extra)

    # Create visualization grid (4 columns x 5 rows)
    # Each cell: Signature A (150x150) + Signature B (150x150) side-by-side (width=300, height=150) + text banner (height 50)
    cell_w, cell_h = 310, 190
    cols, rows_grid = 4, 5
    canvas_w = cols * cell_w + 20
    canvas_h = rows_grid * cell_h + 60

    grid_img = Image.new("RGB", (canvas_w, canvas_h), color=(245, 247, 250))
    draw = ImageDraw.Draw(grid_img)

    # Draw Title
    title = "Signature Pairs Verification (20 Sample Pairs)"
    draw.text((canvas_w // 2 - 180, 15), title, fill=(20, 30, 50))

    for idx, (s, row) in enumerate(selected_pairs):
        r_idx = idx // cols
        c_idx = idx % cols

        x_offset = 10 + c_idx * cell_w
        y_offset = 50 + r_idx * cell_h

        # Draw cell background card
        draw.rectangle([x_offset, y_offset, x_offset + cell_w - 10, y_offset + cell_h - 10], fill=(255, 255, 255), outline=(200, 210, 220), width=1)

        u1, u2 = row["user1"], row["user2"]
        img1, img2 = row["img1"], row["img2"]
        ptype = row["pair_type"]
        lbl = row["label"]

        p1 = find_image_path(s, u1, img1, ptype, True)
        p2 = find_image_path(s, u2, img2, ptype, False)

        try:
            im1 = Image.open(p1).convert("RGB")
            im2 = Image.open(p2).convert("RGB")
        except Exception as err:
            print(f"Error loading image for pair {idx}: {err}")
            continue

        # Paste images side-by-side
        grid_img.paste(im1, (x_offset + 5, y_offset + 5))
        grid_img.paste(im2, (x_offset + 150, y_offset + 5))

        # Color based on label
        lbl_color = (0, 150, 0) if lbl == 1 else (200, 0, 0)
        lbl_str = "GENUINE (1)" if lbl == 1 else f"FORGED/NEG (0) [{ptype}]"

        text_str = f"S:{s} | U1:{u1} U2:{u2}\nLabel: {lbl_str}"
        draw.text((x_offset + 10, y_offset + 158), text_str, fill=lbl_color)

    vis_out = PROCESSED_DIR / "pairs_visualization.png"
    grid_img.save(vis_out)
    print(f"\nVisualization saved successfully to: {vis_out}")

    # Output JSON summary
    summary_report = {
        "total_pairs": total_pairs_all,
        "genuine_pairs": genuine_pairs_all,
        "forged_pairs": forged_pairs_all,
        "negative_pairs": negative_pairs_all,
        "training_pairs": split_data.get("train", {}).get("total", 0),
        "validation_pairs": split_data.get("val", {}).get("total", 0),
        "test_pairs": split_data.get("test", {}).get("total", 0),
        "leakage_detected": leakage_found,
        "errors_count": len(errors),
        "visualization_path": str(vis_out),
    }

    report_out = PROCESSED_DIR / "pair_verification_summary.json"
    with report_out.open("w", encoding="utf-8") as f:
        json.dump(summary_report, f, indent=2)
    print(f"Summary report saved to: {report_out}")


if __name__ == "__main__":
    verify_dataset()

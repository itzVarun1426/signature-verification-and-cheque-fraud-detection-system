#!/usr/bin/env python3
"""
Clean dataset preprocessing and pair generation script.

Produces identity-aware train/validation/test splits and pair CSV manifests
for the Siamese signature verification model.  Each image is preprocessed to
grayscale and resized to a fixed small resolution.

All pairs respect split boundaries so that a single user's signatures are
never leaked between training, validation and test sets.
"""
import argparse
import csv
import os
import random
import shutil
from itertools import combinations, product
from pathlib import Path
from PIL import Image

DEFAULT_TARGET_SIZE = (150, 150)
DEFAULT_SEED = 42


def scan_split(split_dir: Path):
    """Return dictionaries mapping user_id -> list of image paths for a split."""
    genuine = {}
    forged = {}
    if not split_dir.is_dir():
        return genuine, forged
    for entry in sorted(split_dir.iterdir()):
        if not entry.is_dir():
            continue
        name = entry.name
        if name.endswith("_forg"):
            user_id = name[:-5]
            bucket = forged
        else:
            user_id = name
            bucket = genuine
        bucket[user_id] = [p for p in sorted(entry.iterdir()) if p.is_file()]
    return genuine, forged


def deterministic_seed(user_id: str, base: int = 0) -> int:
    """Deterministic seed derived from a user id string."""
    h = sum(ord(c) for c in user_id) + base
    return h % 10000


def split_user_ids(all_users, train_ratio=0.8, val_ratio=0.1, seed=42):
    rng = random.Random(seed)
    ids = list(all_users)
    rng.shuffle(ids)
    n_total = len(ids)
    n_train = int(round(n_total * train_ratio))
    n_val = int(round(n_total * val_ratio))
    n_test = n_total - n_train - n_val
    return ids[:n_train], ids[n_train:n_train + n_val], ids[n_train + n_val:]


def preprocess_image(src: Path, dst: Path, target_size=DEFAULT_TARGET_SIZE):
    with Image.open(src) as img:
        if img.mode != "L":
            img = img.convert("L")
        img = img.resize(target_size, Image.BILINEAR)
    dst.parent.mkdir(parents=True, exist_ok=True)
    img.save(dst)


def sample_pairs(list_a, list_b, max_pairs, seed):
    rng = random.Random(seed)
    if list_a is list_b:
        pairs = list(combinations(list_a, 2))
    else:
        pairs = list(product(list_a, list_b))
    if len(pairs) > max_pairs:
        rng.shuffle(pairs)
        pairs = pairs[:max_pairs]
    return pairs


def build_split(user_list, raw_gn, raw_fr):
    return {u: raw_gn.get(u, []) for u in user_list}, {u: raw_fr.get(u, []) for u in user_list}


def main():
    parser = argparse.ArgumentParser(
        description="Preprocess signature dataset and generate Siamese pairs"
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("dataset/sign_data/sign_data"),
        help="Root containing ``train/`` and ``test/`` sub-folders",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("processed"),
        help="Directory where processed images and CSV manifests will be stored",
    )
    parser.add_argument(
        "--target-size",
        type=int,
        nargs=2,
        default=[150, 150],
        help="Resize signatures to height×width (default 150x150)",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.8,
        help="Fraction of users to keep for training (default 0.8)",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.1,
        help="Fraction of users for validation (default 0.1)",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.1,
        help="Fraction of users for final test (default 0.1)",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed")
    parser.add_argument(
        "--max-genuine-pairs-per-user",
        type=int,
        default=200,
        help="Maximum genuine-genuine pairs generated per user",
    )
    parser.add_argument(
        "--max-forged-pairs-per-user",
        type=int,
        default=200,
        help="Maximum genuine-forged pairs generated per user",
    )
    parser.add_argument(
        "--negative-pairs-per-split",
        type=int,
        default=1000,
        help="Number of negative (different-user) pairs generated per split",
    )
    parser.add_argument(
        "--clear-output",
        action="store_true",
        help="Delete the output directory before creating new files",
    )
    args = parser.parse_args()

    target_size = tuple(args.target_size)
    processed_dir = args.output_root / "processed"
    if args.clear_output and args.output_root.exists():
        shutil.rmtree(args.output_root)

    # ---------------------------------------------------------------------
    # 1) Load the two original splits (train / test)
    # ---------------------------------------------------------------------
    train_path = args.dataset_root / "train"
    test_path = args.dataset_root / "test"

    raw_train_gn, raw_train_fr = scan_split(train_path)
    raw_test_gn, raw_test_fr = scan_split(test_path)

    # Combine images from both original splits for each user so that a user
    # assigned to any synthetic split has access to all of its images.
    combined_gn = {}
    combined_fr = {}
    for src in (raw_train_gn, raw_test_gn):
        for u, imgs in src.items():
            combined_gn[u] = combined_gn.get(u, []) + imgs
    for src in (raw_train_fr, raw_test_fr):
        for u, imgs in src.items():
            combined_fr[u] = combined_fr.get(u, []) + imgs

    all_users = sorted(set(list(combined_gn.keys()) + list(combined_fr.keys())))

    # Identity-aware synthetic splits (no user appears in two splits).
    train_users, val_users, test_users = split_user_ids(
        all_users,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )

    print("=== Synthetic user split ===")
    print(f"train users : {len(train_users)}")
    print(f"validation  : {len(val_users)}")
    print(f"test users  : {len(test_users)}")

    synthetic_splits = {
        "train": build_split(train_users, combined_gn, combined_fr),
        "val": build_split(val_users, combined_gn, combined_fr),
        "test": build_split(test_users, combined_gn, combined_fr),
    }

    # ---------------------------------------------------------------------
    # 2) Preprocess every unique image and record its processed path
    # ---------------------------------------------------------------------
    processed_paths = {}
    for split in ["train", "val", "test"]:
        split_root = processed_dir / split
        genuine_imgs, forged_imgs = synthetic_splits[split]
        for user, imgs in genuine_imgs.items():
            for src in imgs:
                dest = split_root / "genuine" / f"{user}_{src.name}"
                preprocess_image(src, dest, target_size)
                processed_paths[(user, src.name)] = dest
        for user, imgs in forged_imgs.items():
            for src in imgs:
                dest = split_root / "forged" / f"{user}_{src.name}"
                preprocess_image(src, dest, target_size)
                processed_paths[(user, src.name)] = dest

    # ---------------------------------------------------------------------
    # 3) Generate pair manifests for each split
    # ---------------------------------------------------------------------
    pair_counts = {split: {"genuine": 0, "forged": 0, "negative": 0} for split in ["train", "val", "test"]}

    for split in ["train", "val", "test"]:
        rows = []
        genuine_imgs, forged_imgs = synthetic_splits[split]
        users_with_genuine = {u: imgs for u, imgs in genuine_imgs.items() if imgs}
        users_with_forged = forged_imgs

        # Genuine pairs (same user)
        for user, imgs in users_with_genuine.items():
            pairs = sample_pairs(imgs, imgs, args.max_genuine_pairs_per_user, deterministic_seed(user, 1))
            for img1, img2 in pairs:
                rows.append({
                    "label": 1,
                    "user1": user,
                    "user2": user,
                    "img1": img1.name,
                    "img2": img2.name,
                    "pair_type": "genuine",
                })

        # Forged pairs (genuine + forged from same user)
        for user, gen_imgs in users_with_genuine.items():
            forg_imgs = users_with_forged.get(user, [])
            if not forg_imgs:
                continue
            pairs = sample_pairs(gen_imgs, forg_imgs, args.max_forged_pairs_per_user, deterministic_seed(user, 2))
            for img1, img2 in pairs:
                rows.append({
                    "label": 0,
                    "user1": user,
                    "user2": user,
                    "img1": img1.name,
                    "img2": img2.name,
                    "pair_type": "forged",
                })

        # Negative pairs (different users)
        rng = random.Random(deterministic_seed(split, 3))
        gen_users = list(users_with_genuine.keys())
        negative_target = args.negative_pairs_per_split
        negative_count = sum(1 for r in rows if r["pair_type"] == "negative")
        attempts = 0
        while negative_count < negative_target and attempts < negative_target * 10 and len(gen_users) >= 2:
            u1 = rng.choice(gen_users)
            u2 = rng.choice(gen_users)
            attempts += 1
            if u1 == u2:
                continue
            img1 = rng.choice(users_with_genuine[u1])
            img2 = rng.choice(users_with_genuine[u2])
            rows.append({
                "label": 0,
                "user1": u1,
                "user2": u2,
                "img1": img1.name,
                "img2": img2.name,
                "pair_type": "negative",
            })
            negative_count += 1

        manifest_path = args.output_root / f"{split}_pairs.csv"
        with manifest_path.open("w", newline="") as csvfile:
            fieldnames = ["label", "user1", "user2", "img1", "img2", "pair_type"]
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                assert processed_paths[(row["user1"], row["img1"])].exists(), f"Missing processed image {row['img1']} for user {row['user1']}"
                assert processed_paths[(row["user2"], row["img2"])].exists(), f"Missing processed image {row['img2']} for user {row['user2']}"
                writer.writerow(row)

        pair_counts[split]["genuine"] = sum(1 for r in rows if r["pair_type"] == "genuine")
        pair_counts[split]["forged"] = sum(1 for r in rows if r["pair_type"] == "forged")
        pair_counts[split]["negative"] = sum(1 for r in rows if r["pair_type"] == "negative")

        print(f"\n{split} pairs written to {manifest_path}")
        print(pair_counts[split])

    print("\n=== Pair generation complete ===")
    print("CSV manifests:", ", ".join(f"{s}_pairs.csv" for s in ["train", "val", "test"]))
    print("Preprocessed images:", processed_dir)


if __name__ == "__main__":
    main()

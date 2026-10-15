#!/usr/bin/env python3
"""
Simple Inference & Demo Script for Offline Signature Verification.

Loads the trained Siamese CNN model, preprocesses two signature images,
computes their feature distance and similarity score, and compares against
the evaluation threshold to classify as LIKELY GENUINE or SUSPICIOUS/FORGED.
"""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.model import SiameseCNN

DEFAULT_MODEL_PATH = Path("models/siamese_cnn_best.pth")
DEFAULT_REPORT_PATH = Path("models/test_evaluation_report.json")
DEFAULT_THRESHOLD = 0.48  # Default threshold from test evaluation


def preprocess_signature_image(img_path: Path, target_size=(150, 150)) -> torch.Tensor:
    """
    Apply identical preprocessing as dataset pipeline:
    1. Open image
    2. Convert to Grayscale ('L')
    3. Resize to 150x150 (BILINEAR)
    4. Convert to float numpy array normalized to [0.0, 1.0]
    5. Convert to PyTorch Tensor shape (1, 1, 150, 150)
    """
    if not img_path.exists():
        raise FileNotFoundError(f"Signature image file not found: {img_path}")

    with Image.open(img_path) as img:
        img_gray = img.convert("L").resize(target_size, Image.BILINEAR)
        arr = np.array(img_gray, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
    return tensor


def load_model(model_path: Path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not model_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found at: {model_path}")

    checkpoint = torch.load(model_path, map_location=device)
    model = SiameseCNN(embedding_dim=64).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, device


def load_threshold(report_path: Path = DEFAULT_REPORT_PATH, fallback: float = DEFAULT_THRESHOLD) -> float:
    if report_path.exists():
        try:
            with open(report_path, "r", encoding="utf-8") as f:
                report = json.load(f)
                return float(report.get("optimal_threshold", fallback))
        except Exception:
            pass
    return fallback


def verify_pair(img1_path: Path, img2_path: Path, model_path: Path = DEFAULT_MODEL_PATH, threshold: float = None):
    img1_path = Path(img1_path)
    img2_path = Path(img2_path)

    if threshold is None:
        threshold = load_threshold()

    model, device = load_model(model_path)

    # 1. Preprocess both images
    tensor1 = preprocess_signature_image(img1_path).to(device)
    tensor2 = preprocess_signature_image(img2_path).to(device)

    # 2. Run both images through Siamese CNN
    with torch.no_grad():
        emb1, emb2, distance_tensor = model(tensor1, tensor2)
        dist = float(distance_tensor.item())

    # 3. Compute Similarity Percentage & Classification
    # Score 100% when dist = 0, decreases linearly to 0% at max distance
    similarity_pct = max(0.0, min(100.0, (1.0 - (dist / (2.0 * threshold))) * 100.0))

    prediction = "LIKELY GENUINE" if dist < threshold else "SUSPICIOUS/FORGED"

    # 4. Print Formatted Result
    print("==================================================")
    print("SIGNATURE VERIFICATION RESULT")
    print("==================================================")
    print(f"Image 1    : {img1_path}")
    print(f"Image 2    : {img2_path}")
    print(f"Distance   : {dist:.4f}")
    print(f"Threshold  : {threshold:.4f}")
    print(f"Similarity : {similarity_pct:.2f}%")
    print(f"Prediction : {prediction}")
    print("==================================================\n")

    return {
        "image1": str(img1_path),
        "image2": str(img2_path),
        "distance": dist,
        "threshold": threshold,
        "similarity_pct": similarity_pct,
        "prediction": prediction,
    }


def run_demo():
    print("==================================================")
    print("RUNNING SIGNATURE VERIFICATION DEMO")
    print("==================================================\n")

    threshold = load_threshold()

    # Find sample genuine pair and sample forged pair from processed test directory
    test_gen_dir = Path("processed/processed/test/genuine")
    test_forg_dir = Path("processed/processed/test/forged")

    gen_imgs = sorted(list(test_gen_dir.glob("*.PNG")) + list(test_gen_dir.glob("*.png")))
    forg_imgs = sorted(list(test_forg_dir.glob("*.PNG")) + list(test_forg_dir.glob("*.png")))

    # Test 1: Genuine Pair (Same user, two genuine signatures)
    if len(gen_imgs) >= 2:
        print(">>> DEMO TEST 1: GENUINE PAIR (Same User - Genuine vs Genuine)")
        verify_pair(gen_imgs[0], gen_imgs[1], threshold=threshold)

    # Test 2: Genuine vs Forged Pair (Same user, genuine vs forged)
    # Find matching forged signature for user of gen_imgs[0]
    user_prefix = gen_imgs[0].name.split("_")[0]  # e.g., '002'
    matching_forged = [p for p in forg_imgs if p.name.startswith(user_prefix)]

    if matching_forged:
        print(">>> DEMO TEST 2: FORGED PAIR (Same User - Genuine vs Forged)")
        verify_pair(gen_imgs[0], matching_forged[0], threshold=threshold)
    elif forg_imgs:
        print(">>> DEMO TEST 2: SUSPICIOUS/FORGED PAIR")
        verify_pair(gen_imgs[0], forg_imgs[0], threshold=threshold)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify signature pair using trained Siamese CNN")
    parser.add_argument("image1", type=str, nargs="?", help="Path to reference signature image")
    parser.add_argument("image2", type=str, nargs="?", help="Path to questioned signature image")
    parser.add_argument("--model-path", type=str, default=str(DEFAULT_MODEL_PATH), help="Path to model checkpoint")
    parser.add_argument("--threshold", type=float, help="Custom distance threshold")
    parser.add_argument("--demo", action="store_true", help="Run automated demo on sample genuine and forged pairs")
    args = parser.parse_args()

    if args.demo or (not args.image1 and not args.image2):
        run_demo()
    elif args.image1 and args.image2:
        verify_pair(args.image1, args.image2, model_path=Path(args.model_path), threshold=args.threshold)
    else:
        parser.print_help()

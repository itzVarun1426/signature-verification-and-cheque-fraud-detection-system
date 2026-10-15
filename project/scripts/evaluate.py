#!/usr/bin/env python3
"""
Evaluation script for Siamese CNN Signature Verification model on unseen test set.

Loads trained model checkpoint, evaluates all pairs in test_pairs.csv,
sweeps distance thresholds to determine optimal separation,
and calculates Accuracy, Precision, Recall, F1 Score, and Confusion Matrix.
Saves evaluation report to models/test_evaluation_report.json.
"""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.dataset import SignaturePairDataset
from src.model import SiameseCNN


def compute_metrics(y_true, y_pred):
    # y_true: 1 for Genuine, 0 for Forged
    # y_pred: 1 for Genuine, 0 for Forged
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    accuracy = float((tp + tn) / (len(y_true) + 1e-10))
    precision = float(tp / (tp + fp + 1e-10))
    recall = float(tp / (tp + fn + 1e-10))
    f1 = float(2 * precision * recall / (precision + recall + 1e-10))

    return {
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "confusion_matrix": {
            "true_positives": tp,
            "false_positives": fp,
            "true_negatives": tn,
            "false_negatives": fn,
        },
    }


def evaluate_test_set(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("==================================================")
    print("SIAMESE CNN MODEL EVALUATION (UNSEEN TEST SET)")
    print("==================================================")
    print(f"Using device: {device}")

    model_path = Path(args.model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found at: {model_path}")

    # 1. Load Dataset
    test_dataset = SignaturePairDataset(args.test_csv)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    print(f"Loaded test dataset: {len(test_dataset)} pairs.")

    # 2. Load Model Checkpoint
    checkpoint = torch.load(model_path, map_location=device)
    model = SiameseCNN(embedding_dim=64).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print(f"Loaded checkpoint trained up to Epoch {checkpoint.get('epoch', 'N/A')}")
    print(f"Checkpoint Validation Loss: {checkpoint.get('val_loss', 'N/A'):.4f}, Acc: {checkpoint.get('val_acc', 'N/A') * 100:.2f}%\n")

    # 3. Collect Predictions (Distances and Ground Truth Labels)
    distances = []
    y_true = []

    with torch.no_grad():
        for img1, img2, labels in test_loader:
            img1 = img1.to(device)
            img2 = img2.to(device)
            _, _, dist = model(img1, img2)

            distances.extend(dist.cpu().numpy())
            y_true.extend(labels.numpy())

    distances = np.array(distances)
    y_true = np.array(y_true)

    # Separate distances for genuine vs forged
    gen_dist = distances[y_true == 1]
    forg_dist = distances[y_true == 0]

    print("--- DISTANCE STATISTICAL SUMMARY ---")
    print(f"  Genuine Pairs (Label 1)  : Count = {len(gen_dist)}, Mean Dist = {np.mean(gen_dist):.4f}, Std = {np.std(gen_dist):.4f}")
    print(f"  Forged/Neg Pairs (Label 0): Count = {len(forg_dist)}, Mean Dist = {np.mean(forg_dist):.4f}, Std = {np.std(forg_dist):.4f}\n")

    # 4. Sweep Distance Thresholds to find optimal separation
    thresholds = np.arange(0.1, 2.0, 0.02)
    best_t = 0.5
    best_f1 = -1.0
    best_metrics = None

    for t in thresholds:
        # Distance < t => Predict Genuine (1), else Forged (0)
        y_pred = (distances < t).astype(int)
        metrics = compute_metrics(y_true, y_pred)
        if metrics["f1_score"] > best_f1:
            best_f1 = metrics["f1_score"]
            best_t = t
            best_metrics = metrics

    print(f"--- OPTIMAL DISTANCE THRESHOLD: {best_t:.2f} ---")
    print(f"  Accuracy    : {best_metrics['accuracy'] * 100:.2f}%")
    print(f"  Precision   : {best_metrics['precision'] * 100:.2f}%")
    print(f"  Recall      : {best_metrics['recall'] * 100:.2f}%")
    print(f"  F1 Score    : {best_metrics['f1_score']:.4f}")
    print("  Confusion Matrix:")
    print(f"    TP: {best_metrics['confusion_matrix']['true_positives']} | FP: {best_metrics['confusion_matrix']['false_positives']}")
    print(f"    FN: {best_metrics['confusion_matrix']['false_negatives']} | TN: {best_metrics['confusion_matrix']['true_negatives']}")
    print()

    # 5. Save Report
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "test_csv": str(args.test_csv),
        "total_test_pairs": len(test_dataset),
        "optimal_threshold": round(float(best_t), 4),
        "metrics": best_metrics,
        "distance_stats": {
            "genuine": {
                "mean": round(float(np.mean(gen_dist)), 4),
                "std": round(float(np.std(gen_dist)), 4),
                "min": round(float(np.min(gen_dist)), 4),
                "max": round(float(np.max(gen_dist)), 4),
            },
            "forged": {
                "mean": round(float(np.mean(forg_dist)), 4),
                "std": round(float(np.std(forg_dist)), 4),
                "min": round(float(np.min(forg_dist)), 4),
                "max": round(float(np.max(forg_dist)), 4),
            },
        },
    }

    report_path = output_dir / "test_evaluation_report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"Evaluation report saved to: {report_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Siamese CNN on unseen test set")
    parser.add_argument("--test-csv", type=str, default="processed/test_pairs.csv", help="Path to test pairs CSV")
    parser.add_argument("--model-path", type=str, default="models/siamese_cnn_best.pth", help="Path to model checkpoint")
    parser.add_argument("--output-dir", type=str, default="models", help="Directory to save evaluation report")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size for evaluation")
    args = parser.parse_args()

    evaluate_test_set(args)

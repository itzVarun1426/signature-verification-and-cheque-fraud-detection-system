#!/usr/bin/env python3
"""
Training script for Siamese CNN Signature Verification model.

Trains the Siamese CNN model using Contrastive Loss on train_pairs.csv
and validates performance after each epoch on val_pairs.csv.
Saves the best model checkpoint to models/siamese_cnn_best.pth.
"""

import argparse
import json
import time
from pathlib import Path
import torch
from torch.utils.data import DataLoader

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.dataset import SignaturePairDataset
from src.model import SiameseCNN, ContrastiveLoss


def evaluate_model(model, dataloader, criterion, device, margin=1.0):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for img1, img2, labels in dataloader:
            img1 = img1.to(device)
            img2 = img2.to(device)
            labels = labels.to(device)

            _, _, distance = model(img1, img2)
            loss = criterion(distance, labels)
            total_loss += loss.item() * img1.size(0)

            # Predict Genuine (label=1) if distance < 0.5 * margin, else Forged/Negative (label=0)
            preds = (distance < (margin / 2.0)).float()
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    avg_loss = total_loss / total
    accuracy = correct / total
    return avg_loss, accuracy


def train_model(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Datasets and DataLoaders
    train_dataset = SignaturePairDataset(args.train_csv)
    val_dataset = SignaturePairDataset(args.val_csv)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    print(f"Loaded {len(train_dataset)} training pairs and {len(val_dataset)} validation pairs.")

    # 2. Model, Loss, Optimizer
    model = SiameseCNN(embedding_dim=64).to(device)
    criterion = ContrastiveLoss(margin=args.margin).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

    best_val_loss = float("inf")
    history = {
        "epochs": [],
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "lr": [],
        "total_training_time_seconds": 0.0,
    }

    start_time = time.time()

    print("\nStarting Siamese CNN Training...")
    print("=" * 65)

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_total = 0

        for img1, img2, labels in train_loader:
            img1 = img1.to(device)
            img2 = img2.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            _, _, distance = model(img1, img2)
            loss = criterion(distance, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * img1.size(0)
            preds = (distance < (args.margin / 2.0)).float()
            running_correct += (preds == labels).sum().item()
            running_total += labels.size(0)

        epoch_train_loss = running_loss / running_total
        epoch_train_acc = running_correct / running_total

        epoch_val_loss, epoch_val_acc = evaluate_model(model, val_loader, criterion, device, margin=args.margin)
        scheduler.step(epoch_val_loss)

        current_lr = optimizer.param_groups[0]["lr"]

        history["epochs"].append(epoch)
        history["train_loss"].append(round(epoch_train_loss, 4))
        history["train_acc"].append(round(epoch_train_acc, 4))
        history["val_loss"].append(round(epoch_val_loss, 4))
        history["val_acc"].append(round(epoch_val_acc, 4))
        history["lr"].append(current_lr)

        print(f"Epoch [{epoch:02d}/{args.epochs:02d}] | "
              f"Train Loss: {epoch_train_loss:.4f} | Train Acc: {epoch_train_acc * 100:.2f}% | "
              f"Val Loss: {epoch_val_loss:.4f} | Val Acc: {epoch_val_acc * 100:.2f}% | LR: {current_lr:.6f}")

        # Save Best Checkpoint
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            checkpoint_path = output_dir / "siamese_cnn_best.pth"
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": best_val_loss,
                "val_acc": epoch_val_acc,
                "margin": args.margin,
            }, checkpoint_path)

    total_time = round(time.time() - start_time, 2)
    history["total_training_time_seconds"] = total_time

    print("=" * 65)
    print(f"Training completed in {total_time}s.")
    print(f"Best Validation Loss: {best_val_loss:.4f}")
    print(f"Best Checkpoint saved to: {output_dir / 'siamese_cnn_best.pth'}")

    # Save History JSON
    history_path = output_dir / "train_history.json"
    with history_path.open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"Training history saved to: {history_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Siamese CNN for Signature Verification")
    parser.add_argument("--train-csv", type=str, default="processed/train_pairs.csv", help="Path to train pairs CSV")
    parser.add_argument("--val-csv", type=str, default="processed/val_pairs.csv", help="Path to val pairs CSV")
    parser.add_argument("--output-dir", type=str, default="models", help="Directory to save model & logs")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size for training")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay L2 regularization")
    parser.add_argument("--margin", type=float, default=1.0, help="Margin for Contrastive Loss")
    args = parser.parse_args()

    train_model(args)

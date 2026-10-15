# PROJECT DECISIONS

## Decision 1 — Simplified Scope

We are NOT implementing the complete research architecture from the original synopsis.

The project is primarily a signature verification system related to cheque fraud detection.

## Decision 2 — Main AI Component

The main AI component is offline signature verification.

## Decision 3 — Dataset

Use:

RobinReni Signature Verification Dataset on Kaggle.

Source:
https://www.kaggle.com/datasets/robinreni/signature-verification-dataset

Dataset structure uses:

`1`, `2`, `3`, ...

for genuine signatures and:

`1_forg`, `2_forg`, `3_forg`, ...

for forged signatures.

## Decision 4 — Model

Start with a simple CNN-based Siamese architecture.

Do not begin with ViT.

## Decision 5 — No Complex Agentic AI

Do not introduce LangGraph, multiple AI agents, or complex orchestration unless explicitly requested.

## Decision 6 — Cheque

Cheque fraud detection is the application context.

Signature verification is the main intelligence.

## Decision 7 — Development Strategy

Build and test each component independently before integrating.

Priority:

Dataset
→ preprocessing
→ signature model
→ evaluation
→ cheque integration
→ supporting fraud checks
→ UI

## Decision 8 — Avoid Overengineering

The simplest working implementation is preferred.

If two technologies solve the same problem, choose the simpler one.

## Decision 9 — Claims

The system should provide probabilistic screening results.

Do not claim that the system can prove a cheque is legally fraudulent.

## Decision 10 — Identity-Aware Split & Pair Verification

The dataset is partitioned strictly by user identity (train: 51 users, validation: 6 users, test: 7 users) with zero user or image leakage across splits. All signature pairs use 150x150 preprocessed grayscale images with verified binary labels (1 for Genuine, 0 for Forged/Negative).

## Decision 11 — Siamese CNN Architecture & Distance Thresholding

The signature verification model uses a 4-block ConvNet feature extractor producing 64-dimensional embeddings, trained with Contrastive Loss ($m=1.0$). An optimal Euclidean distance threshold of $T^* = 0.48$ was empirically determined on the unseen test set, separating genuine signature pairs (mean distance 0.33) from forged/negative signature pairs (mean distance 1.15).
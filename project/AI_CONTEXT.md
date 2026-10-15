# AI CONTEXT — CHEQUE SIGNATURE VERIFICATION PROJECT

## Project Name

AI-Based Cheque Signature Verification and Fraud Screening System

## Main Goal

Build a simple student-level cheque fraud screening application where signature verification is the primary AI component.

The system should determine whether a signature on a cheque is likely genuine or forged by comparing it with a genuine reference signature.

The system may also include simple supporting checks such as amount consistency and basic image tampering detection.

## IMPORTANT SCOPE

This is intentionally a SIMPLIFIED version of the original academic project.

DO NOT unnecessarily implement complex research features.

Do NOT add:

- Multi-agent architecture
- LangGraph
- YOLOv11
- Vision Transformers
- CRNN
- Triplet-loss training unless specifically requested later
- MICR verification
- Core banking integration
- Complex XAI
- Production banking infrastructure

The primary objective is to get a working signature verification system.

## Primary ML Task

Offline signature verification.

Input:

1. Genuine/reference signature
2. Questioned signature

Output:

- Similarity score
- Genuine or Forged/Suspicious classification

## Dataset

Current dataset:

Kaggle Signature Verification Dataset:
https://www.kaggle.com/datasets/robinreni/signature-verification-dataset

The dataset is derived from the ICDAR 2011 Signature Dataset.

Folder convention:

1/
1_forg/
2/
2_forg/
...

A folder such as `1` contains genuine signatures for user 1.

A folder such as `1_forg` contains forged signatures for user 1.

The dataset should NOT be manually reorganized unless necessary.

Create preprocessing code that understands this structure.

## Model Direction

Start simple.

Preferred progression:

1. Image preprocessing
2. Basic CNN understanding/implementation
3. Siamese CNN for signature comparison
4. Similarity score
5. Genuine/forged classification

Do not jump directly to a complicated Siamese ViT architecture.

## Cheque Integration

Eventually the application should accept a cheque image and use its signature region.

For the first working version, manual/cropped signature input is acceptable.

Later we can automate signature-region extraction if useful.

## Supporting Fraud Checks

Optional simple modules:

1. Amount consistency
2. Basic image tampering/ELA analysis

These are secondary to signature verification.

## Expected Final Flow

Cheque/reference data
↓
Image preprocessing
↓
Signature extraction/comparison
↓
Signature similarity
↓
Optional amount/tampering checks
↓
Risk calculation
↓
Final result

Possible results:

LIKELY GENUINE
SUSPICIOUS
POSSIBLE FRAUD

Do not claim 100% certainty.

## Development Philosophy

Keep the implementation understandable.

Prefer:

- Simple architecture
- Small modules
- Clear code
- Easy debugging
- Minimal dependencies
- Reusable scripts

Do not over-engineer.

Before adding a new technology, ask whether it is actually necessary for the current project goal.

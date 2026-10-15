# PROJECT PLAN

## Phase 1 — Project Setup

- [ ] Create Python environment
- [ ] Install required dependencies
- [ ] Create project structure
- [ ] Verify dataset structure

## Phase 2 — Dataset Processing

- [ ] Scan dataset directories
- [ ] Identify genuine signatures
- [ ] Identify forged signatures
- [ ] Create training/validation/test splits
- [ ] Generate signature pairs
- [ ] Create labels

Pair examples:

Genuine:
user_1_genuine + user_1_genuine → 1

Forgery:
user_1_genuine + user_1_forged → 0

## Phase 3 — Image Preprocessing

- [ ] Convert images to grayscale
- [ ] Crop/remove unnecessary background
- [ ] Resize to fixed dimensions
- [ ] Normalize pixel values
- [ ] Add optional augmentation

## Phase 4 — Signature Model

Start with a simple CNN.

Then implement a Siamese CNN.

Input:

Signature A
Signature B

Output:

Similarity/distance score

## Phase 5 — Model Evaluation

Measure:

- Accuracy
- Precision
- Recall
- F1 score
- Confusion matrix

Also test genuine-vs-forged pairs.

## Phase 6 — Cheque Integration

- [ ] Accept cheque image
- [ ] Obtain/extract signature region
- [ ] Compare against reference signature
- [ ] Display similarity score

Initially manual/cropped signature extraction is acceptable.

## Phase 7 — Supporting Fraud Checks

Optional:

- [ ] Amount consistency
- [ ] Basic ELA/tampering detection

## Phase 8 — Risk Score

Combine available signals.

Example:

Signature similarity → major weight

Amount consistency → secondary weight

Tampering detection → secondary weight

Return:

- Likely Genuine
- Suspicious
- Possible Fraud

## Phase 9 — Application

Backend:

Python/FastAPI

Frontend:

React

The frontend should allow:

- Upload reference signature
- Upload questioned signature OR cheque
- Run verification
- Display similarity
- Display result
- Display supporting checks

## Phase 10 — Testing

Test with:

- Genuine vs genuine signatures
- Genuine vs forged signatures
- Different users
- Different image sizes
- Poor-quality images

## Final Goal

A working student-level demonstration of AI-assisted cheque signature verification.
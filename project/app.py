import io
import json
from pathlib import Path
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import numpy as np
import torch
from PIL import Image

import sys
sys.path.append(str(Path(__file__).resolve().parent))

from src.model import SiameseCNN

MODEL_PATH = Path("models/siamese_cnn_best.pth")
REPORT_PATH = Path("models/test_evaluation_report.json")
DEFAULT_THRESHOLD = 0.48

app = FastAPI(
    title="AI-Based Cheque Signature Verification API",
    description="Offline Signature Verification Backend Service",
    version="1.0.0",
)

# Enable CORS for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for model and threshold
model = None
device = None
threshold = DEFAULT_THRESHOLD


def load_threshold() -> float:
    if REPORT_PATH.exists():
        try:
            with open(REPORT_PATH, "r", encoding="utf-8") as f:
                report = json.load(f)
                return float(report.get("optimal_threshold", DEFAULT_THRESHOLD))
        except Exception:
            pass
    return DEFAULT_THRESHOLD


def load_siamese_model():
    global model, device, threshold
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model checkpoint not found at {MODEL_PATH}")

    checkpoint = torch.load(MODEL_PATH, map_location=device)
    model = SiameseCNN(embedding_dim=64).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    threshold = load_threshold()
    print(f"[Backend] Model loaded from {MODEL_PATH} on {device}. Threshold: {threshold:.4f}")


@app.on_event("startup")
def startup_event():
    load_siamese_model()


def preprocess_image_bytes(image_bytes: bytes) -> torch.Tensor:
    """Preprocess raw image bytes using identical pipeline (Grayscale, 150x150 BILINEAR, float32 [0, 1])."""
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            img_gray = img.convert("L").resize((150, 150), Image.BILINEAR)
            arr = np.array(img_gray, dtype=np.float32) / 255.0
            tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)  # (1, 1, 150, 150)
            return tensor
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image format or unreadable image file: {str(e)}")


@app.get("/")
def root():
    return {
        "status": "online",
        "service": "AI-Based Cheque Signature Verification API",
        "threshold": threshold,
    }


@app.post("/verify")
@app.post("/api/verify")
async def verify_signatures(
    reference: UploadFile = File(..., description="Reference genuine signature image"),
    questioned: UploadFile = File(..., description="Questioned signature image to verify"),
):
    """
    Verification Endpoint:
    Accepts reference signature image and questioned signature image,
    runs both through Siamese CNN, computes distance & similarity,
    and returns screening prediction.
    """
    if model is None:
        load_siamese_model()

    # Read uploaded bytes
    ref_bytes = await reference.read()
    quest_bytes = await questioned.read()

    if not ref_bytes or not quest_bytes:
        raise HTTPException(status_code=400, detail="Both reference and questioned signature files are required.")

    # Preprocess both images
    t1 = preprocess_image_bytes(ref_bytes).to(device)
    t2 = preprocess_image_bytes(quest_bytes).to(device)

    # Inference forward pass
    with torch.no_grad():
        _, _, distance_tensor = model(t1, t2)
        dist = float(distance_tensor.item())

    # Compute similarity percentage
    similarity_pct = round(max(0.0, min(100.0, (1.0 - (dist / (2.0 * threshold))) * 100.0)), 2)

    # Classification using evaluation threshold
    is_genuine = dist < threshold
    prediction = "LIKELY GENUINE" if is_genuine else "SUSPICIOUS / FORGED"

    return JSONResponse(
        content={
            "distance": round(dist, 4),
            "similarity_pct": similarity_pct,
            "threshold": round(threshold, 4),
            "prediction": prediction,
            "is_genuine": is_genuine,
            "reference_filename": reference.filename,
            "questioned_filename": questioned.filename,
            "note": "Result is an AI-based screening prediction and should not be treated as definitive proof of fraud.",
        }
    )

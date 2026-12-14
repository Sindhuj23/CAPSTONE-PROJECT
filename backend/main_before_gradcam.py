
from pathlib import Path

import io
import sys

import torch
from PIL import Image, UnidentifiedImageError
from torchvision import transforms
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

# Project paths
ROOT_DIR = Path(__file__).resolve().parent.parent

CHECKPOINT = Path(
    r"C:\Capstone_Review1\skin_lesion_models_outputs_v2.1"
    r"\skin_lesion_models_outputs_v2.1\models\vit_ham10000_best_model.pth"
)

CONFIG_DIR = CHECKPOINT.parent / "vit_ham10000_finetuned"

# Import the repository's verified model builder
sys.path.insert(0, str(ROOT_DIR))

from src.models import build_archived_vit, LogitsOnly

# Device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Canonical class order
CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]

# ViT's original training order -> canonical order
CLASS_PERMUTATION = [6, 5, 0, 2, 3, 1, 4]

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])

# Disease names
DISEASE_NAMES = {
    "akiec": "Actinic Keratoses",
    "bcc": "Basal Cell Carcinoma",
    "bkl": "Benign Keratosis",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic Nevi",
    "vasc": "Vascular Lesions"
}

# Initialize API
app = FastAPI(
    title="Skin Disease Classification API",
    description="Research prototype using a pretrained ViT model.",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model only once
model = None


@app.on_event("startup")
def load_model():
    global model

    if not CHECKPOINT.is_file():
        raise FileNotFoundError(
            f"ViT checkpoint not found: {CHECKPOINT}"
        )

    if not (CONFIG_DIR / "config.json").is_file():
        raise FileNotFoundError(
            f"ViT config not found: {CONFIG_DIR}"
        )

    network = build_archived_vit(
        num_classes=7,
        config_dir=str(CONFIG_DIR)
    )

    checkpoint_data = torch.load(
        CHECKPOINT,
        map_location=DEVICE,
        weights_only=True
    )

    if isinstance(checkpoint_data, dict):
        if "model" in checkpoint_data:
            checkpoint_data = checkpoint_data["model"]
        elif "state_dict" in checkpoint_data:
            checkpoint_data = checkpoint_data["state_dict"]

    cleaned_state = {}

    for key, value in checkpoint_data.items():
        for prefix in ("module.", "model.", "net."):
            if key.startswith(prefix):
                key = key[len(prefix):]
        cleaned_state[key] = value

    network.load_state_dict(cleaned_state, strict=True)

    model = LogitsOnly(network).to(DEVICE)
    model.eval()

    print(f"ViT model loaded successfully on {DEVICE}")


@app.get("/")
def home():
    return {
        "message": "Skin Disease Classification API is running",
        "model": "ViT-B/16",
        "classes": CLASSES
    }


@app.get("/health")
def health():
    return {
        "status": "healthy" if model is not None else "model_not_loaded",
        "device": str(DEVICE)
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded."
        )

    if file.content_type not in ["image/jpeg", "image/png", "image/webp"]:
        raise HTTPException(
            status_code=400,
            detail="Upload a JPEG, PNG, or WebP image."
        )

    contents = await file.read()

    if len(contents) > 10 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="Image must be smaller than 10 MB."
        )

    try:
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(
            status_code=400,
            detail="Invalid or unsupported image."
        )

    input_tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.inference_mode():
        logits = model(input_tensor)

        raw_probabilities = torch.softmax(logits, dim=1)[0]

        probabilities = raw_probabilities[
            CLASS_PERMUTATION
        ]

    predicted_index = int(torch.argmax(probabilities).item())
    predicted_class = CLASSES[predicted_index]

    class_probabilities = {
        DISEASE_NAMES[class_name]: round(
            float(probabilities[index].item()) * 100, 2
        )
        for index, class_name in enumerate(CLASSES)
    }

    return {
        "predicted_class": predicted_class,
        "predicted_disease": DISEASE_NAMES[predicted_class],
        "score_percent": round(
            float(probabilities[predicted_index].item()) * 100, 2
        ),
        "class_probabilities": class_probabilities,
        "disclaimer": (
            "Research prototype only. This prediction is not a medical "
            "diagnosis. Model scores are not calibrated clinical probabilities. "
            "Consult a qualified dermatologist for medical assessment."
        )
    }


import os
from pathlib import Path
import io
import sys
import re
import base64

import json

import torch
import torch.nn as nn
import numpy as np
import matplotlib.cm as cm

from PIL import Image, UnidentifiedImageError
from torchvision import models, transforms
from safetensors.torch import load_file as safetensors_load
from huggingface_hub import hf_hub_download
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from starlette.staticfiles import StaticFiles


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parent.parent

# --------------------------------------------------
# MODEL IMPORTS
# --------------------------------------------------

sys.path.insert(0, str(ROOT_DIR))

from backend.gradcam import EfficientNetGradCAM, ViTGradCAM

VIT_PATH = Path(
    os.environ.get(
        "VIT_CHECKPOINT_PATH",
        str(ROOT_DIR / "checkpoints" / "vit_ham10000_best_model.pth"),
    )
)


# --------------------------------------------------
# DEVICE AND MODEL CONFIGURATION
# --------------------------------------------------

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CLASSES = [
    "akiec",
    "bcc",
    "bkl",
    "df",
    "mel",
    "nv",
    "vasc",
]

# EfficientNet output order: [MEL, NV, BCC, AKIEC, BKL, DF, VASC]
# Permutation maps EfficientNet indices → canonical CLASSES order above
CLASS_PERMUTATION = [3, 2, 4, 5, 0, 1, 6]

HF_REPO = "adeIaide/skin-lesion-7class-efficientnet"


# --------------------------------------------------
# EFFICIENTNET-B0 ARCHITECTURE
# --------------------------------------------------

class EfficientNetB0(nn.Module):
    def __init__(self, num_classes: int = 7, dropout: float = 0.3) -> None:
        super().__init__()
        network = models.efficientnet_b0(weights=None)
        embedding_dim = network.classifier[1].in_features
        self.encoder = nn.Sequential(
            network.features, network.avgpool, nn.Flatten(1)
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.dropout(self.encoder(x)))


# --------------------------------------------------
# IMAGE PREPROCESSING  (320×320, ImageNet stats)
# --------------------------------------------------

transform = transforms.Compose(
    [
        transforms.Resize((320, 320)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ]
)


# --------------------------------------------------
# DISEASE LABELS
# --------------------------------------------------

DISEASE_NAMES = {
    "akiec": "Actinic Keratoses",
    "bcc": "Basal Cell Carcinoma",
    "bkl": "Benign Keratosis",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic Nevi",
    "vasc": "Vascular Lesions",
}


# --------------------------------------------------
# FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="Skin Disease Classification API",
    description=(
        "Research prototype using a pretrained ViT model, "
        "Grad-CAM explainability, RAG, and a LangGraph agent."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------
# FRONTEND
# --------------------------------------------------

FRONTEND_DIR = ROOT_DIR / "frontend"

if FRONTEND_DIR.is_dir():
    app.mount(
        "/app",
        StaticFiles(directory=str(FRONTEND_DIR), html=True),
        name="frontend",
    )


# --------------------------------------------------
# GLOBAL MODEL OBJECTS
# --------------------------------------------------

model = None
gradcam = None


def load_vit():
    """Load the trained HAM10000 ViT and switch to its preprocessing."""
    global transform, CLASS_PERMUTATION

    from src.models import LogitsOnly, build_archived_vit

    state = torch.load(VIT_PATH, map_location=DEVICE, weights_only=True)
    for wrapper in ("model", "state_dict"):
        if isinstance(state.get(wrapper), dict):
            state = state[wrapper]
    state = {re.sub(r"^((module|model|net)\.)+", "", k): v for k, v in state.items()}

    network = build_archived_vit(num_classes=7, config_dir=str(VIT_PATH.parent / "vit_ham10000_finetuned"))
    network.load_state_dict(state, strict=True)

    # This model was trained with a different image size and class order.
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5] * 3, std=[0.5] * 3),
    ])
    CLASS_PERMUTATION = [6, 5, 0, 2, 3, 1, 4]

    return LogitsOnly(network).to(DEVICE).eval()


# --------------------------------------------------
# LOAD MODEL ON STARTUP
# --------------------------------------------------

@app.on_event("startup")
def load_model():
    global model, gradcam

    if VIT_PATH.is_file():
        model = load_vit()
        gradcam = ViTGradCAM(model)
        print(f"Trained ViT loaded from {VIT_PATH} on {DEVICE}")
        return

    print(f"ViT file not found at {VIT_PATH}. Using EfficientNet-B0 instead.")
    print("Downloading EfficientNet-B0 weights from HuggingFace...")
    config_path = hf_hub_download(HF_REPO, "config.json")
    weights_path = hf_hub_download(HF_REPO, "model.safetensors")

    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))

    network = EfficientNetB0(
        num_classes=int(cfg["num_classes"]),
        dropout=float(cfg["dropout"]),
    )
    network.load_state_dict(safetensors_load(weights_path, device=str(DEVICE)))

    model = network.to(DEVICE)
    model.eval()

    gradcam = EfficientNetGradCAM(model)

    print(f"EfficientNet-B0 loaded (Macro-F1 0.76, Bal-Acc 0.80) on {DEVICE}")
    print("Grad-CAM initialized successfully")


# --------------------------------------------------
# HOME ENDPOINT
# --------------------------------------------------

@app.get("/")
def home():

    return {
        "message": "Skin Disease Classification API is running",
        "model": "ViT-B/16" if VIT_PATH.is_file() else "EfficientNet-B0",
        "classes": CLASSES,
        "endpoints": [
            "/predict",
            "/explain",
            "/agent/analyze",
            "/health",
        ],
    }


# --------------------------------------------------
# HEALTH ENDPOINT
# --------------------------------------------------

@app.get("/health")
def health():

    return {
        "status": (
            "healthy"
            if model is not None
            else "model_not_loaded"
        ),
        "device": str(DEVICE),
        "gradcam": gradcam is not None,
    }


# --------------------------------------------------
# SHARED IMAGE VALIDATION
# --------------------------------------------------

async def read_uploaded_image(file: UploadFile):

    if file.content_type not in [
        "image/jpeg",
        "image/png",
        "image/webp",
    ]:
        raise HTTPException(
            status_code=400,
            detail="Upload a JPEG, PNG, or WebP image.",
        )

    contents = await file.read()

    if len(contents) > 10 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="Image must be smaller than 10 MB.",
        )

    try:

        image = Image.open(
            io.BytesIO(contents)
        ).convert("RGB")

        image.load()

        return image

    except (UnidentifiedImageError, OSError):

        raise HTTPException(
            status_code=400,
            detail="Invalid or unsupported image.",
        )


# --------------------------------------------------
# IMAGE PREDICTION ENDPOINT
# --------------------------------------------------

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded.",
        )

    image = await read_uploaded_image(file)

    input_tensor = (
        transform(image)
        .unsqueeze(0)
        .to(DEVICE)
    )

    with torch.inference_mode():

        logits = model(input_tensor)

        raw_probabilities = torch.softmax(logits, dim=1)[0]

        probabilities = raw_probabilities[CLASS_PERMUTATION]

    predicted_index = int(
        torch.argmax(probabilities).item()
    )

    predicted_class = CLASSES[predicted_index]

    class_probabilities = {
        DISEASE_NAMES[class_name]: round(
            float(probabilities[index].item()) * 100,
            2,
        )
        for index, class_name in enumerate(CLASSES)
    }

    return {
        "predicted_class": predicted_class,
        "predicted_disease": DISEASE_NAMES[predicted_class],
        "score_percent": round(
            float(probabilities[predicted_index].item()) * 100,
            2,
        ),
        "class_probabilities": class_probabilities,
        "disclaimer": (
            "Research prototype only. This prediction is not a "
            "medical diagnosis. Model scores are not calibrated "
            "clinical probabilities. Consult a qualified "
            "dermatologist for medical assessment."
        ),
    }


# --------------------------------------------------
# LESION PREVIEW (background removed, display only)
# --------------------------------------------------

@app.post("/segment")
async def segment(file: UploadFile = File(...)):
    from backend.segment import lesion_preview

    image = await read_uploaded_image(file)
    buffer = io.BytesIO()
    lesion_preview(image).save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return {"image": f"data:image/png;base64,{encoded}"}


# --------------------------------------------------
# GRAD-CAM EXPLANATION ENDPOINT
# --------------------------------------------------

@app.post("/explain")
async def explain(file: UploadFile = File(...)):

    if model is None or gradcam is None:
        raise HTTPException(
            status_code=503,
            detail="Model or Grad-CAM is not initialized.",
        )

    image = await read_uploaded_image(file)

    input_tensor = (
        transform(image)
        .unsqueeze(0)
        .to(DEVICE)
    )

    try:

        # Predict the class
        with torch.no_grad():

            logits = model(input_tensor)

            raw_probabilities = torch.softmax(logits, dim=1)[0]

            probabilities = raw_probabilities[CLASS_PERMUTATION]

        predicted_index = int(
            torch.argmax(probabilities).item()
        )

        predicted_class = CLASSES[predicted_index]

        # Convert canonical index → EfficientNet raw output index
        raw_target_index = CLASS_PERMUTATION[predicted_index]

        # Generate Grad-CAM
        heatmap = gradcam.generate(
            input_tensor,
            raw_target_index,
        )

        heatmap_array = heatmap.numpy()

        heatmap_array = np.clip(
            heatmap_array * 255,
            0,
            255,
        ).astype(np.uint8)

        heatmap_image = Image.fromarray(
            heatmap_array
        ).resize(image.size)

        # Apply color map
        colored_heatmap = cm.jet(
            np.asarray(heatmap_image) / 255.0
        )[:, :, :3]

        colored_heatmap = (
            colored_heatmap * 255
        ).astype(np.uint8)

        colored_image = Image.fromarray(
            colored_heatmap
        )

        # Blend original image and heatmap
        overlay = Image.blend(
            image,
            colored_image,
            alpha=0.4,
        )

        # Convert overlay to Base64
        buffer = io.BytesIO()

        overlay.save(
            buffer,
            format="PNG",
        )

        overlay_base64 = base64.b64encode(
            buffer.getvalue()
        ).decode("utf-8")

        return {
            "predicted_class": predicted_class,
            "predicted_disease": DISEASE_NAMES[predicted_class],
            "score_percent": round(
                float(probabilities[predicted_index].item()) * 100,
                2,
            ),
            "heatmap": (
                f"data:image/png;base64,{overlay_base64}"
            ),
            "explanation": (
                "Grad-CAM highlights image regions associated "
                "with the selected model output. It is an "
                "approximate explanation, not proof of the "
                "model's reasoning."
            ),
            "disclaimer": (
                "Research prototype only. This is not a medical "
                "diagnosis. Consult a qualified dermatologist "
                "for medical assessment."
            ),
        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=(
                "Grad-CAM generation failed: "
                f"{type(error).__name__}: {str(error)}"
            ),
        )


# --------------------------------------------------
# LANGGRAPH AGENT INITIALIZATION
# --------------------------------------------------

_agent_graph = None


def get_agent_graph():
    """Initialize the compiled LangGraph workflow once."""

    global _agent_graph

    if _agent_graph is None:

        from agent.graph import create_agent_graph
        from backend.agent_services import create_image_predictor
        from rag.retriever import create_retriever

        # Initialize Groq response generator.
        # If initialization fails, use deterministic fallback.
        try:

            from backend.groq_service import (
                create_response_generator,
            )

            response_generator = create_response_generator()

            print(
                "Groq response generator initialized successfully."
            )

        except Exception as exc:

            response_generator = None

            print(
                "Groq initialization failed: "
                f"{type(exc).__name__}. "
                "Using deterministic fallback."
            )

        # Initialize RAG retriever
        retriever = create_retriever(
            top_k=4,
        )

        # Create LangGraph workflow
        _agent_graph = create_agent_graph(
            image_predictor=create_image_predictor(
                sys.modules[__name__]
            ),
            retriever=retriever,
            response_generator=response_generator,
        )

        print("LangGraph agent initialized successfully.")

    return _agent_graph


# --------------------------------------------------
# AGENT ANALYSIS ENDPOINT
# --------------------------------------------------

@app.post("/agent/analyze")
async def analyze_with_agent(
    file: UploadFile = File(...),
    question: str = "Explain the image model's prediction.",
):

    if model is None:
        raise HTTPException(
            status_code=503,
            detail="ViT model is not loaded.",
        )

    image = await read_uploaded_image(file)

    # Re-encode validated image as PNG
    buffer = io.BytesIO()

    image.save(
        buffer,
        format="PNG",
    )

    image_bytes = buffer.getvalue()

    try:

        graph = get_agent_graph()

        result = graph.invoke(
            {
                "image_bytes": image_bytes,
                "question": question,
            }
        )

        return result["final_response"]

    except HTTPException:
        raise

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=(
                "Agent workflow failed: "
                f"{type(error).__name__}: {str(error)}"
            ),
        )

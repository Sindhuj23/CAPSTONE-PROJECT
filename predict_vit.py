import os
import torch
from pathlib import Path
from PIL import Image
from torchvision import transforms
from src.models import build_archived_vit, LogitsOnly

DEFAULT_CHECKPOINT = (
    r"C:\Capstone_Review1\skin_lesion_models_outputs_v2.1"
    r"\skin_lesion_models_outputs_v2.1\models\vit_ham10000_best_model.pth"
)

CHECKPOINT = Path(os.environ.get("VIT_CHECKPOINT_PATH", DEFAULT_CHECKPOINT))
CONFIG_DIR = Path(
    os.environ.get(
        "VIT_CONFIG_DIR",
        str(CHECKPOINT.parent / "vit_ham10000_finetuned")
    )
)

if not CHECKPOINT.is_file():
    raise FileNotFoundError(f"ViT checkpoint not found: {CHECKPOINT}")
if not (CONFIG_DIR / "config.json").is_file():
    raise FileNotFoundError(f"ViT config not found: {CONFIG_DIR}")

IMAGE_PATH = Path("test_images/ISIC_0024568.jpg")
CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
device = torch.device("cpu")
print("Loading pretrained ViT model...")
print("Using checkpoint:", CHECKPOINT)
print("Using config dir:", CONFIG_DIR)
model = build_archived_vit(
    num_classes=7,
    config_dir=str(CONFIG_DIR)
)
state = torch.load(
    CHECKPOINT,
    map_location=device,
    weights_only=True
)
if "model" in state and isinstance(state["model"], dict):
    state = state["model"]
elif "state_dict" in state and isinstance(state["state_dict"], dict):
    state = state["state_dict"]
cleaned = {}
for key, value in state.items():
    for prefix in ("module.", "model.", "net."):
        if key.startswith(prefix):
            key = key[len(prefix):]
    cleaned[key] = value
model.load_state_dict(cleaned, strict=True)
model = LogitsOnly(model).to(device)
model.eval()
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])
print("Loading test image...")
image = Image.open(IMAGE_PATH).convert("RGB")
image_tensor = transform(image).unsqueeze(0).to(device)
print("Running prediction...")
with torch.inference_mode():
    logits = model(image_tensor)
    raw_probabilities = torch.softmax(logits, dim=1)[0]
probabilities = raw_probabilities[[6, 5, 0, 2, 3, 1, 4]]
results = sorted(
    zip(CLASSES, probabilities.tolist()),
    key=lambda x: x[1],
    reverse=True
)
print("\n========== PREDICTION RESULTS ==========")
for class_name, probability in results:
    print(f"{class_name:8s}: {probability * 100:.2f}%")
print("\nPredicted class:", results[0][0])
print(f"Top score: {results[0][1] * 100:.2f}%")
print("\nReference metadata diagnosis: Nevus (benign)")
print("Inference completed successfully.")

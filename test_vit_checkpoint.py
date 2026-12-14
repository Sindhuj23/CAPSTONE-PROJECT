import os
import torch
from pathlib import Path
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

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
device = torch.device("cpu")
print("Device:", device)
print("Using checkpoint:", CHECKPOINT)
print("Using config dir:", CONFIG_DIR)
print("Building ViT architecture...")
model = build_archived_vit(
    num_classes=7,
    config_dir=str(CONFIG_DIR)
)
print("Loading checkpoint...")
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
print("SUCCESS: All checkpoint weights loaded strictly.")
print("Testing model with a dummy 224x224 tensor...")
dummy_image = torch.randn(1, 3, 224, 224)
with torch.inference_mode():
    logits = model(dummy_image)
    probabilities = torch.softmax(logits, dim=1)
print("Output shape:", tuple(logits.shape))
print("Number of classes:", len(CLASSES))
print("Model test completed successfully.")

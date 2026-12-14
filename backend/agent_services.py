
"""Reusable services for the LangGraph agent."""

import io
import torch
from PIL import Image, UnidentifiedImageError


def create_image_predictor(backend):
    """Create an image predictor using the existing loaded ViT model."""

    def predict_image(image_bytes: bytes) -> dict:
        if backend.model is None:
            raise RuntimeError("ViT model is not loaded.")

        try:
            image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            image.load()
        except (UnidentifiedImageError, OSError) as exc:
            raise ValueError("Invalid image data.") from exc

        input_tensor = (
            backend.transform(image)
            .unsqueeze(0)
            .to(backend.DEVICE)
        )

        with torch.inference_mode():
            logits = backend.model(input_tensor)
            raw_probabilities = torch.softmax(logits, dim=1)[0]
            probabilities = raw_probabilities[
                backend.CLASS_PERMUTATION
            ]

        predicted_index = int(torch.argmax(probabilities).item())
        predicted_class = backend.CLASSES[predicted_index]

        class_probabilities = {
            backend.DISEASE_NAMES[class_name]: round(
                float(probabilities[index].item()) * 100, 2
            )
            for index, class_name in enumerate(backend.CLASSES)
        }

        return {
            "predicted_class": predicted_class,
            "predicted_disease": backend.DISEASE_NAMES[predicted_class],
            "score_percent": round(
                float(probabilities[predicted_index].item()) * 100, 2
            ),
            "class_probabilities": class_probabilities,
        }

    return predict_image

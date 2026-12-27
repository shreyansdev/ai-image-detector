"""
Shared image preprocessing module for AI Image Detector.

Single source of truth for per-model evaluation/inference transforms matching
each model's training pipeline:
- EfficientNet-B0: Resize(256, bilinear) -> CenterCrop(224) -> ToTensor -> ImageNet Normalize
- ForensicNet:     Resize(240, bilinear) -> CenterCrop(224) -> ToTensor -> ImageNet Normalize

NOTE: EXIF orientation handling is intentionally NOT applied here yet so that
Phase 2 can measure its exact effect on wild phone photos before any change.
"""

import io
from typing import Dict, List

import torch
from PIL import Image, UnidentifiedImageError
from torchvision import transforms

IMAGENET_MEAN: List[float] = [0.485, 0.456, 0.406]
IMAGENET_STD: List[float] = [0.229, 0.224, 0.225]

MODEL_INPUT_SPECS: Dict[str, Dict[str, int]] = {
    "efficientnet": {"resize_size": 256, "crop_size": 224},
    "forensicnet": {"resize_size": 240, "crop_size": 224},
}


def normalize_model_id(model_id: str) -> str:
    """Normalizes model identifier aliases to canonical keys."""
    key = (model_id or "efficientnet").lower().strip()
    if key in {"efficientnet", "efficientnet_b0", "efficientnet-b0", "resnet", "resnet50"}:
        return "efficientnet"
    if key in {"forensicnet", "forensic_net", "forensic-net"}:
        return "forensicnet"
    raise ValueError(
        f"Unknown model_id for preprocessing: '{model_id}'. "
        "Expected 'efficientnet' or 'forensicnet'."
    )


def get_eval_transform(model_id: str = "efficientnet") -> transforms.Compose:
    """Returns the deterministic evaluation/inference transform for a model."""
    canonical = normalize_model_id(model_id)
    spec = MODEL_INPUT_SPECS[canonical]
    return transforms.Compose([
        transforms.Resize(
            spec["resize_size"],
            interpolation=transforms.InterpolationMode.BILINEAR,
        ),
        transforms.CenterCrop(spec["crop_size"]),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


_EVAL_TRANSFORMS: Dict[str, transforms.Compose] = {
    mid: get_eval_transform(mid) for mid in MODEL_INPUT_SPECS
}


def preprocess_pil_image(image: Image.Image, model_id: str = "efficientnet") -> torch.Tensor:
    """Converts a PIL Image to RGB (only if needed) and returns a batched [1, 3, H, W] tensor."""
    canonical = normalize_model_id(model_id)
    if image.mode == "RGB":
        return _EVAL_TRANSFORMS[canonical](image).unsqueeze(0)
    rgb = image.convert("RGB")
    try:
        return _EVAL_TRANSFORMS[canonical](rgb).unsqueeze(0)
    finally:
        rgb.close()


def preprocess_image_bytes(image_bytes: bytes, model_id: str = "efficientnet") -> torch.Tensor:
    """Decodes raw image bytes and applies the model-specific evaluation transform."""
    if not image_bytes:
        raise ValueError("Invalid or corrupted image data.")

    canonical = normalize_model_id(model_id)
    try:
        with Image.open(io.BytesIO(image_bytes)) as image:
            if image.mode == "RGB":
                return _EVAL_TRANSFORMS[canonical](image).unsqueeze(0)
            rgb = image.convert("RGB")
            try:
                return _EVAL_TRANSFORMS[canonical](rgb).unsqueeze(0)
            finally:
                rgb.close()
    except (UnidentifiedImageError, OSError, ValueError, Exception) as exc:
        raise ValueError("Invalid or corrupted image data.") from exc

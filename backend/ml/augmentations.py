#!/usr/bin/env python3
"""
augmentations.py - Training-only robustness augmentations for AI Image Detector.

Applied identically to real and fake training images (NEVER to val or test) so the
model cannot rely on compression quality, PNG-vs-JPEG format, resolution, blur, or
mild camera/ISP/filter shortcuts.

Default recipe (Phase 3 Step B):
- JPEG compression: p=0.5, quality uniformly sampled from [30, 100]
- Gaussian blur:    p=0.5, sigma uniformly sampled from [0.0, 3.0]
- Downscale+upscale: p=0.3, scale in [0.35, 0.85] (min side >= 32px), random interpolation
- Mild color/filter/contrast/saturation/warmth/vignette adjustments (p=0.5)
- Mild sharpening (p=0.25, UnsharpMask)
- Mild denoise (p=0.25, blended MedianFilter)
"""

import io
import random
from typing import Optional, Tuple

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from torchvision import transforms

try:
    from preprocessing import IMAGENET_MEAN, IMAGENET_STD
except ImportError:
    from backend.ml.preprocessing import IMAGENET_MEAN, IMAGENET_STD


class RandomJPEGCompression:
    """Re-encodes a PIL RGB image as JPEG in memory with random quality."""

    def __init__(self, p: float = 0.5, quality_range: Tuple[int, int] = (30, 100)):
        self.p = p
        self.quality_range = quality_range

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return img
        quality = random.randint(self.quality_range[0], self.quality_range[1])
        subsampling = random.choice([0, 1, 2])  # 4:4:4, 4:2:2, 4:2:0
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="JPEG", quality=quality, subsampling=subsampling)
        buf.seek(0)
        with Image.open(buf) as reloaded:
            return reloaded.convert("RGB")

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(p={self.p}, quality_range={self.quality_range})"


class RandomGaussianBlur:
    """Applies Gaussian blur with sigma uniformly sampled from [min_sigma, max_sigma]."""

    def __init__(self, p: float = 0.5, sigma_range: Tuple[float, float] = (0.0, 3.0)):
        self.p = p
        self.sigma_range = sigma_range

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return img
        sigma = random.uniform(self.sigma_range[0], self.sigma_range[1])
        if sigma < 1e-3:
            return img
        return img.filter(ImageFilter.GaussianBlur(radius=sigma))

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(p={self.p}, sigma_range={self.sigma_range})"


class RandomDownscaleUpscale:
    """Downscales an image by a random factor then upscales back to simulate messaging/social resizing."""

    _RESAMPLERS = (
        Image.Resampling.BILINEAR,
        Image.Resampling.BICUBIC,
        Image.Resampling.LANCZOS,
        Image.Resampling.NEAREST,
    )

    def __init__(self, p: float = 0.3, scale_range: Tuple[float, float] = (0.35, 0.85), min_size: int = 32):
        self.p = p
        self.scale_range = scale_range
        self.min_size = min_size

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return img
        w, h = img.size
        scale = random.uniform(self.scale_range[0], self.scale_range[1])
        new_w = max(self.min_size, int(round(w * scale)))
        new_h = max(self.min_size, int(round(h * scale)))
        if new_w >= w and new_h >= h:
            return img
        down_mode = random.choice(self._RESAMPLERS[:3])
        up_mode = random.choice(self._RESAMPLERS)
        small = img.resize((new_w, new_h), down_mode)
        return small.resize((w, h), up_mode)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(p={self.p}, scale_range={self.scale_range}, min_size={self.min_size})"


class RandomMildColorFilter:
    """
    Applies mild phone-camera / social-filter style color adjustments:
    contrast, saturation, brightness, warmth/cool tint, and optional light vignette.
    """

    def __init__(self, p: float = 0.5, vignette_p: float = 0.2):
        self.p = p
        self.vignette_p = vignette_p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return img
        out = img.convert("RGB")
        # Mild brightness, contrast, saturation
        if random.random() < 0.7:
            out = ImageEnhance.Brightness(out).enhance(random.uniform(0.85, 1.15))
        if random.random() < 0.7:
            out = ImageEnhance.Contrast(out).enhance(random.uniform(0.85, 1.20))
        if random.random() < 0.7:
            out = ImageEnhance.Color(out).enhance(random.uniform(0.80, 1.25))

        # Mild warmth / cool tint (channel gain) or subtle vignette
        apply_warmth = random.random() < 0.45
        apply_vignette = random.random() < self.vignette_p
        if apply_warmth or apply_vignette:
            arr = np.asarray(out, dtype=np.float32)
            if apply_warmth:
                shift = random.uniform(-0.06, 0.06)  # +warm, -cool
                arr[:, :, 0] *= 1.0 + shift
                arr[:, :, 2] *= 1.0 - shift
                arr[:, :, 1] *= 1.0 + random.uniform(-0.02, 0.02)
            if apply_vignette:
                h, w = arr.shape[:2]
                yy, xx = np.ogrid[:h, :w]
                cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
                r2 = ((xx - cx) / max(cx, 1.0)) ** 2 + ((yy - cy) / max(cy, 1.0)) ** 2
                strength = random.uniform(0.08, 0.25)
                mask = np.clip(1.0 - strength * r2, 0.6, 1.0)[:, :, None]
                arr *= mask
            out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")

        return out

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(p={self.p}, vignette_p={self.vignette_p})"


class RandomMildSharpen:
    """Applies mild unsharp mask sharpening similar to phone ISP pipelines."""

    def __init__(self, p: float = 0.25):
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return img
        radius = random.uniform(0.5, 1.5)
        percent = random.randint(40, 120)
        threshold = random.randint(1, 5)
        return img.filter(ImageFilter.UnsharpMask(radius=radius, percent=percent, threshold=threshold))

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(p={self.p})"


class RandomMildDenoise:
    """Applies mild smoothing/denoising by blending the image with a 3x3 median filter."""

    def __init__(self, p: float = 0.25, alpha_range: Tuple[float, float] = (0.25, 0.65)):
        self.p = p
        self.alpha_range = alpha_range

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return img
        denoised = img.convert("RGB").filter(ImageFilter.MedianFilter(size=3))
        alpha = random.uniform(self.alpha_range[0], self.alpha_range[1])
        return Image.blend(img.convert("RGB"), denoised, alpha=alpha)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(p={self.p}, alpha_range={self.alpha_range})"


def get_robust_train_transform(
    crop_size: int = 224,
    include_tensor_norm: bool = True,
) -> transforms.Compose:
    """
    Returns the Phase 3 Step B training-only augmentation pipeline.
    Applied identically to real and fake images. NEVER use for validation or test.
    """
    ops = [
        transforms.RandomResizedCrop(crop_size, scale=(0.6, 1.0), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        RandomDownscaleUpscale(p=0.3, scale_range=(0.35, 0.85), min_size=32),
        RandomGaussianBlur(p=0.5, sigma_range=(0.0, 3.0)),
        RandomMildDenoise(p=0.25, alpha_range=(0.25, 0.65)),
        RandomMildSharpen(p=0.25),
        RandomMildColorFilter(p=0.5, vignette_p=0.2),
        RandomJPEGCompression(p=0.5, quality_range=(30, 100)),
    ]
    if include_tensor_norm:
        ops.extend([
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
    return transforms.Compose(ops)


def save_augmented_sample_grid(
    real_paths,
    fake_paths,
    save_path: str,
    n_per_class: int = 6,
    seed: int = 42,
) -> None:
    """
    Saves a visual grid comparing original vs augmented samples for BOTH real and fake:
    Row 0: Real originals   | Row 1: Real augmented
    Row 2: Fake originals   | Row 3: Fake augmented
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    random.seed(seed)
    np.random.seed(seed)
    aug_tf = get_robust_train_transform(crop_size=224, include_tensor_norm=False)
    orig_tf = transforms.Compose([
        transforms.Resize(256, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.CenterCrop(224),
    ])

    real_sel = real_paths[:n_per_class]
    fake_sel = fake_paths[:n_per_class]
    cols = max(len(real_sel), len(fake_sel))

    fig, axes = plt.subplots(4, cols, figsize=(2.4 * cols, 9.6))
    row_titles = ["Real (Clean)", "Real (Augmented)", "Fake (Clean)", "Fake (Augmented)"]

    for c in range(cols):
        for r_idx, (paths, is_aug) in enumerate([
            (real_sel, False),
            (real_sel, True),
            (fake_sel, False),
            (fake_sel, True),
        ]):
            ax = axes[r_idx, c]
            ax.axis("off")
            if c >= len(paths):
                continue
            with Image.open(paths[c]) as im:
                rgb = im.convert("RGB")
                vis = aug_tf(rgb) if is_aug else orig_tf(rgb)
            ax.imshow(vis)
            if c == 0:
                ax.set_ylabel(row_titles[r_idx], fontsize=11, fontweight="bold")
                ax.axis("on")
                ax.set_xticks([])
                ax.set_yticks([])

    fig.suptitle("Phase 3 Step B — Training-Only Augmentations (Real vs Fake)", fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"[SAVED] Augmentation sample grid written to '{save_path}'")


if __name__ == "__main__":
    tf = get_robust_train_transform()
    print("Robust training transform pipeline:")
    print(tf)

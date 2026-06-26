from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def load_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Failed to read image: {path}")
    return image


def preprocess_image(
    image: np.ndarray,
    img_size: tuple[int, int],
    use_grayscale: bool,
    apply_denoise: bool,
    apply_threshold: bool,
) -> np.ndarray:
    if use_grayscale:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if apply_denoise:
            image = cv2.fastNlMeansDenoising(
                image, None, h=10, templateWindowSize=7, searchWindowSize=21
            )
        if apply_threshold:
            _, image = cv2.threshold(
                image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )
    else:
        if apply_denoise:
            image = cv2.fastNlMeansDenoisingColored(
                image, None, h=10, hColor=10, templateWindowSize=7, searchWindowSize=21
            )

    image = cv2.resize(image, img_size, interpolation=cv2.INTER_AREA)
    return image


def save_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), image)


def preprocess_for_model(
    path: Path,
    img_size: tuple[int, int],
    use_grayscale: bool,
    apply_denoise: bool,
    apply_threshold: bool,
    target_channels: int,
) -> np.ndarray:
    image = load_image(path)
    image = preprocess_image(
        image,
        img_size=img_size,
        use_grayscale=use_grayscale,
        apply_denoise=apply_denoise,
        apply_threshold=apply_threshold,
    )

    if image.ndim == 2:
        image = image[:, :, None]

    if target_channels == 3 and image.shape[2] == 1:
        image = np.repeat(image, 3, axis=2)

    image = image.astype("float32") / 255.0
    return image

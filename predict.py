from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf

from config import APPLY_DENOISE, APPLY_THRESHOLD, IMG_SIZE, LABELS_FILE, USE_GRAYSCALE
from preprocessing.image_ops import preprocess_for_model


def load_labels() -> list[str]:
    labels = [line.strip() for line in LABELS_FILE.read_text().splitlines()]
    labels = [label for label in labels if label]
    if not labels:
        raise ValueError("labels.txt is empty. Run preprocessing first.")
    return labels


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Predict a single image.")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--image_path", type=str, required=True)
    parser.add_argument("--top_k", type=int, default=1)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()

    # Load model and labels.
    model = tf.keras.models.load_model(args.model_path)
    labels = load_labels()
    target_channels = model.input_shape[-1]

    # Preprocess input image and run prediction.
    image = preprocess_for_model(
        path=Path(args.image_path),
        img_size=IMG_SIZE,
        use_grayscale=USE_GRAYSCALE,
        apply_denoise=APPLY_DENOISE,
        apply_threshold=APPLY_THRESHOLD,
        target_channels=target_channels,
    )

    preds = model.predict(np.expand_dims(image, axis=0), verbose=0)[0]
    top_k = min(args.top_k, len(labels))
    top_indices = np.argsort(preds)[::-1][:top_k]

    best_idx = int(top_indices[0])
    print(f"Predicted label: {labels[best_idx]}")
    print(f"Confidence: {preds[best_idx]:.4f}")

    if top_k > 1:
        print("Top predictions:")
        for idx in top_indices:
            print(f"  {labels[int(idx)]}: {preds[int(idx)]:.4f}")


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
from pathlib import Path

from config import (
    APPLY_DENOISE,
    APPLY_THRESHOLD,
    IMG_SIZE,
    LABELS_FILE,
    PROCESSED_DIR,
    RAW_DIR,
    SUPPORTED_EXTS,
    USE_GRAYSCALE,
)
from preprocessing.image_ops import load_image, preprocess_image, save_image


def load_or_create_labels(raw_dir: Path, labels_file: Path) -> list[str]:
    if labels_file.exists():
        labels = [line.strip() for line in labels_file.read_text().splitlines()]
        labels = [label for label in labels if label]
        if not labels:
            raise ValueError("labels.txt is empty. Add class names or delete the file.")
        return labels

    labels = sorted([p.name for p in raw_dir.iterdir() if p.is_dir()])
    if not labels:
        raise ValueError("No class folders found in dataset/raw.")

    labels_file.write_text("\n".join(labels))
    return labels


def iter_images(folder: Path) -> list[Path]:
    return [
        path
        for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTS
    ]


def preprocess_dataset(overwrite: bool) -> None:
    # Load class labels and create processed folders.
    labels = load_or_create_labels(RAW_DIR, LABELS_FILE)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    total = 0
    skipped = 0

    for label in labels:
        input_dir = RAW_DIR / label
        output_dir = PROCESSED_DIR / label
        output_dir.mkdir(parents=True, exist_ok=True)

        if not input_dir.exists():
            raise ValueError(f"Missing class folder: {input_dir}")

        for image_path in iter_images(input_dir):
            output_path = output_dir / f"{image_path.stem}.png"
            if output_path.exists() and not overwrite:
                skipped += 1
                continue

            # Apply preprocessing to each raw image.
            image = load_image(image_path)
            processed = preprocess_image(
                image,
                img_size=IMG_SIZE,
                use_grayscale=USE_GRAYSCALE,
                apply_denoise=APPLY_DENOISE,
                apply_threshold=APPLY_THRESHOLD,
            )
            save_image(output_path, processed)
            total += 1

    print(f"Processed images: {total}")
    print(f"Skipped images (already processed): {skipped}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Preprocess raw images.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite already processed images.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    preprocess_dataset(overwrite=args.overwrite)


if __name__ == "__main__":
    main()

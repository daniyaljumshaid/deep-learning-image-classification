from __future__ import annotations

import json
from pathlib import Path

import random

from config import (
    BASE_DIR,
    LABELS_FILE,
    PROCESSED_DIR,
    RANDOM_SEED,
    SUPPORTED_EXTS,
    TEST_SPLIT,
    TRAIN_SPLIT,
    VAL_SPLIT,
    SPLITS_FILE,
)


def load_labels(labels_file: Path) -> list[str]:
    labels = [line.strip() for line in labels_file.read_text().splitlines()]
    labels = [label for label in labels if label]
    if not labels:
        raise ValueError("labels.txt is empty. Run preprocessing first.")
    return labels


def collect_files(labels: list[str]) -> tuple[list[Path], list[str]]:
    file_paths: list[Path] = []
    file_labels: list[str] = []

    for label in labels:
        class_dir = PROCESSED_DIR / label
        if not class_dir.exists():
            raise ValueError(f"Missing processed folder: {class_dir}")

        for path in class_dir.rglob("*"):
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTS:
                file_paths.append(path)
                file_labels.append(label)

    if not file_paths:
        raise ValueError("No processed images found. Run preprocessing first.")

    return file_paths, file_labels


def build_splits() -> dict:
    labels = load_labels(LABELS_FILE)
    file_paths, file_labels = collect_files(labels)

    # Build per-class splits to keep balance even with small class counts.
    rng = random.Random(RANDOM_SEED)
    by_label: dict[str, list[Path]] = {label: [] for label in labels}
    for path, label in zip(file_paths, file_labels):
        by_label[label].append(path)

    train_paths: list[Path] = []
    val_paths: list[Path] = []
    test_paths: list[Path] = []

    for label, paths in by_label.items():
        if not paths:
            raise ValueError(f"No images found for class: {label}")

        rng.shuffle(paths)
        total = len(paths)

        if total < 3:
            raise ValueError(
                f"Not enough images for class '{label}'. Need at least 3, got {total}."
            )

        # Ensure at least one sample in each split for small datasets.
        val_count = max(1, int(round(total * VAL_SPLIT)))
        test_count = max(1, int(round(total * TEST_SPLIT)))
        if val_count + test_count >= total:
            val_count = 1
            test_count = 1

        train_count = total - val_count - test_count
        train_paths.extend(paths[:train_count])
        val_paths.extend(paths[train_count : train_count + val_count])
        test_paths.extend(paths[train_count + val_count :])

    def to_records(paths: list[Path]) -> list[dict]:
        records: list[dict] = []
        for path in paths:
            rel_path = path.relative_to(BASE_DIR).as_posix()
            label = path.parent.name
            records.append({"path": rel_path, "label": label})
        return records

    return {
        "train": to_records(train_paths),
        "val": to_records(val_paths),
        "test": to_records(test_paths),
    }


def main() -> None:
    # Save a stable train/val/test split to JSON.
    splits = build_splits()
    SPLITS_FILE.write_text(json.dumps(splits, indent=2))
    print(f"Saved dataset splits to {SPLITS_FILE}")


if __name__ == "__main__":
    main()

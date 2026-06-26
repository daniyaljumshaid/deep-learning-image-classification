from __future__ import annotations

import json
from pathlib import Path

import tensorflow as tf

from config import BASE_DIR, IMG_SIZE, LABELS_FILE, RANDOM_SEED, SPLITS_FILE, USE_GRAYSCALE

_AUGMENTER = tf.keras.Sequential(
    [
        tf.keras.layers.RandomRotation(0.08),
        tf.keras.layers.RandomZoom(0.1),
        tf.keras.layers.RandomTranslation(0.1, 0.1),
    ],
    name="augmenter",
)


def load_labels(labels_file: Path) -> list[str]:
    labels = [line.strip() for line in labels_file.read_text().splitlines()]
    labels = [label for label in labels if label]
    if not labels:
        raise ValueError("labels.txt is empty. Run preprocessing first.")
    return labels


def load_split(split_name: str) -> tuple[list[str], list[int], dict[str, int]]:
    splits = json.loads(SPLITS_FILE.read_text())
    if split_name not in splits:
        raise ValueError(f"Split '{split_name}' not found in splits.json")

    labels = load_labels(LABELS_FILE)
    label_to_index = {label: idx for idx, label in enumerate(labels)}

    file_paths: list[str] = []
    label_indices: list[int] = []

    for item in splits[split_name]:
        file_paths.append(str(BASE_DIR / item["path"]))
        label_indices.append(label_to_index[item["label"]])

    return file_paths, label_indices, label_to_index


def decode_image(path: tf.Tensor, channels: int) -> tf.Tensor:
    # Read and normalize an image for model input.
    image_bytes = tf.io.read_file(path)
    image = tf.image.decode_image(
        image_bytes, channels=channels, expand_animations=False
    )
    image.set_shape([None, None, channels])
    image = tf.image.resize(image, IMG_SIZE, method=tf.image.ResizeMethod.BILINEAR)
    image = tf.cast(image, tf.float32) / 255.0
    return image


def apply_augmentation(image: tf.Tensor) -> tf.Tensor:
    # Apply data augmentation for better generalization.
    image = _AUGMENTER(image, training=True)
    image = tf.image.random_brightness(image, max_delta=0.15)
    image = tf.clip_by_value(image, 0.0, 1.0)
    return image


def build_dataset(
    split_name: str,
    batch_size: int,
    shuffle: bool,
    augment: bool,
    force_rgb: bool = False,
) -> tuple[tf.data.Dataset, dict[str, int]]:
    file_paths, label_indices, label_to_index = load_split(split_name)

    channels = 1 if USE_GRAYSCALE else 3

    ds = tf.data.Dataset.from_tensor_slices((file_paths, label_indices))
    if shuffle:
        ds = ds.shuffle(len(file_paths), seed=RANDOM_SEED, reshuffle_each_iteration=True)

    def load_fn(path: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        image = decode_image(path, channels=channels)
        if force_rgb and channels == 1:
            image = tf.image.grayscale_to_rgb(image)
        if augment:
            image = apply_augmentation(image)
        return image, label

    ds = ds.map(load_fn, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds, label_to_index

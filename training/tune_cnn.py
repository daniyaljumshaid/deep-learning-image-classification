from __future__ import annotations

import argparse
import csv
from pathlib import Path

import tensorflow as tf

from config import IMG_SIZE, RESULTS_DIR, USE_GRAYSCALE
from models.cnn_model import build_cnn_model
from training.data_pipeline import build_dataset


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Simple CNN hyperparameter tuning.")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=32)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()

    channels = 1 if USE_GRAYSCALE else 3
    input_shape = (IMG_SIZE[0], IMG_SIZE[1], channels)

    train_ds, label_to_index = build_dataset(
        split_name="train",
        batch_size=args.batch_size,
        shuffle=True,
        augment=True,
    )
    val_ds, _ = build_dataset(
        split_name="val",
        batch_size=args.batch_size,
        shuffle=False,
        augment=False,
    )

    search_space = [
        {"learning_rate": 1e-3, "dropout": 0.3},
        {"learning_rate": 5e-4, "dropout": 0.4},
        {"learning_rate": 1e-4, "dropout": 0.2},
    ]

    results = []

    # Train small runs to compare simple hyperparameter choices.
    for params in search_space:
        model = build_cnn_model(
            input_shape=input_shape,
            num_classes=len(label_to_index),
            dropout_rate=params["dropout"],
        )
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=params["learning_rate"]),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )

        history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=args.epochs,
            verbose=0,
        )

        best_val_acc = max(history.history.get("val_accuracy", [0.0]))
        results.append(
            {
                "learning_rate": params["learning_rate"],
                "dropout": params["dropout"],
                "best_val_accuracy": best_val_acc,
            }
        )
        print(
            f"Tuning run lr={params['learning_rate']} dropout={params['dropout']} "
            f"best_val_acc={best_val_acc:.4f}"
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output_dir = RESULTS_DIR / "cnn"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / "tuning_results.csv"

    with output_file.open("w", newline="") as csvfile:
        writer = csv.DictWriter(
            csvfile,
            fieldnames=["learning_rate", "dropout", "best_val_accuracy"],
        )
        writer.writeheader()
        writer.writerows(results)

    print(f"Saved tuning results to {output_file}")


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import tensorflow as tf

from config import IMG_SIZE, MODELS_DIR, RESULTS_DIR, USE_GRAYSCALE
from models.cnn_model import build_cnn_model
from training.data_pipeline import build_dataset


def plot_history(history: dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    plt.figure()
    plt.plot(history.get("accuracy", []), label="train")
    plt.plot(history.get("val_accuracy", []), label="val")
    plt.title("Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "accuracy.png")
    plt.close()

    plt.figure()
    plt.plot(history.get("loss", []), label="train")
    plt.plot(history.get("val_loss", []), label="val")
    plt.title("Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "loss.png")
    plt.close()


def save_history(history: dict, output_path: Path) -> None:
    serializable = {key: [float(v) for v in values] for key, values in history.items()}
    output_path.write_text(json.dumps(serializable, indent=2))


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a custom CNN model.")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.3)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()

    # Build training and validation datasets.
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

    # Create and compile the CNN model.
    model = build_cnn_model(
        input_shape=input_shape,
        num_classes=len(label_to_index),
        dropout_rate=args.dropout,
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output_dir = RESULTS_DIR / "cnn"

    # Train with early stopping and best-model saving.
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(MODELS_DIR / "cnn_best.keras"),
            monitor="val_accuracy",
            save_best_only=True,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=6,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
        ),
    ]

    start_time = time.time()
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
    )
    duration = time.time() - start_time

    # Save training history and plots.
    history_data = history.history
    history_data["training_time_sec"] = [float(duration)]

    output_dir.mkdir(parents=True, exist_ok=True)
    save_history(history_data, output_dir / "history.json")
    plot_history(history_data, output_dir)

    print(f"Training completed in {duration:.2f} seconds")


if __name__ == "__main__":
    main()

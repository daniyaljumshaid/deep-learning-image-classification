from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import tensorflow as tf

from config import IMG_SIZE, MODELS_DIR, RESULTS_DIR, USE_GRAYSCALE
from models.transfer_model import build_transfer_model, unfreeze_from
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


def merge_histories(*histories: tf.keras.callbacks.History) -> dict:
    merged: dict[str, list[float]] = {}
    for history in histories:
        for key, values in history.history.items():
            merged.setdefault(key, [])
            merged[key].extend([float(v) for v in values])
    return merged


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a transfer learning model.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--warmup_epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--fine_tune_lr", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument(
        "--base_model",
        type=str,
        default="MobileNetV2",
        choices=["MobileNetV2", "ResNet50"],
    )
    parser.add_argument(
        "--fine_tune_at",
        type=int,
        default=100,
        help="Layer index to start fine-tuning from.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()

    # Build datasets and force RGB for transfer learning backbones.
    input_shape = (IMG_SIZE[0], IMG_SIZE[1], 3)

    train_ds, label_to_index = build_dataset(
        split_name="train",
        batch_size=args.batch_size,
        shuffle=True,
        augment=True,
        force_rgb=USE_GRAYSCALE,
    )
    val_ds, _ = build_dataset(
        split_name="val",
        batch_size=args.batch_size,
        shuffle=False,
        augment=False,
        force_rgb=USE_GRAYSCALE,
    )

    # Build transfer model and warm up the classifier head.
    model, base_model = build_transfer_model(
        input_shape=input_shape,
        num_classes=len(label_to_index),
        base_name=args.base_model,
        dropout_rate=args.dropout,
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output_dir = RESULTS_DIR / "transfer"

    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        filepath=str(MODELS_DIR / "transfer_best.keras"),
        monitor="val_accuracy",
        save_best_only=True,
    )

    start_time = time.time()
    warmup_history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.warmup_epochs,
        callbacks=[checkpoint],
    )

    if args.epochs > args.warmup_epochs:
        # Fine-tune top layers for better task adaptation.
        unfreeze_from(base_model, args.fine_tune_at)
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=args.fine_tune_lr),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )

        fine_tune_history = model.fit(
            train_ds,
            validation_data=val_ds,
            initial_epoch=args.warmup_epochs,
            epochs=args.epochs,
            callbacks=[
                checkpoint,
                tf.keras.callbacks.EarlyStopping(
                    monitor="val_accuracy",
                    patience=5,
                    restore_best_weights=True,
                ),
                tf.keras.callbacks.ReduceLROnPlateau(
                    monitor="val_loss",
                    factor=0.5,
                    patience=3,
                    min_lr=1e-6,
                ),
            ],
        )

        history_data = merge_histories(warmup_history, fine_tune_history)
    else:
        history_data = merge_histories(warmup_history)

    duration = time.time() - start_time
    history_data["training_time_sec"] = [float(duration)]

    output_dir.mkdir(parents=True, exist_ok=True)
    save_history(history_data, output_dir / "history.json")
    plot_history(history_data, output_dir)

    print(f"Training completed in {duration:.2f} seconds")


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from config import RESULTS_DIR, USE_GRAYSCALE
from training.data_pipeline import build_dataset


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate a trained model.")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=32)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()

    model = tf.keras.models.load_model(args.model_path)
    input_channels = model.input_shape[-1]

    test_ds, label_to_index = build_dataset(
        split_name="test",
        batch_size=args.batch_size,
        shuffle=False,
        augment=False,
        force_rgb=(USE_GRAYSCALE and input_channels == 3),
    )

    # Run predictions on the test set.
    y_true: list[int] = []
    y_pred: list[int] = []

    for images, labels in test_ds:
        probs = model.predict(images, verbose=0)
        preds = np.argmax(probs, axis=1)
        y_true.extend(labels.numpy().tolist())
        y_pred.extend(preds.tolist())

    labels = [label for label, idx in sorted(label_to_index.items(), key=lambda x: x[1])]

    # Compute evaluation metrics.
    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )

    metrics = {
        "accuracy": float(accuracy),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "f1_macro": float(f1),
    }

    output_dir = RESULTS_DIR / args.model_name
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    report_text = classification_report(
        y_true, y_pred, target_names=labels, digits=4, zero_division=0
    )
    (output_dir / "classification_report.txt").write_text(report_text)

    # Save confusion matrix visualization.
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=False, cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix.png")
    plt.close()

    print("Evaluation complete.")
    print(metrics)


if __name__ == "__main__":
    main()

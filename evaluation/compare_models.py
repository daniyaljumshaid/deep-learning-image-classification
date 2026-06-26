from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt

from config import RESULTS_DIR


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def compute_overfit_gap(history: dict) -> float | None:
    train_acc = history.get("accuracy", [])
    val_acc = history.get("val_accuracy", [])
    if not train_acc or not val_acc:
        return None
    return float(train_acc[-1] - val_acc[-1])


def main() -> None:
    # Aggregate metrics from both models for comparison.
    model_names = ["cnn", "transfer"]
    rows = []

    for name in model_names:
        metrics = load_json(RESULTS_DIR / name / "metrics.json")
        history = load_json(RESULTS_DIR / name / "history.json")

        rows.append(
            {
                "model": name,
                "accuracy": metrics.get("accuracy"),
                "f1_macro": metrics.get("f1_macro"),
                "training_time_sec": (history.get("training_time_sec") or [None])[-1],
                "overfit_gap": compute_overfit_gap(history),
            }
        )

    output_csv = RESULTS_DIR / "comparison.csv"
    with output_csv.open("w", newline="") as csvfile:
        writer = csv.DictWriter(
            csvfile,
            fieldnames=[
                "model",
                "accuracy",
                "f1_macro",
                "training_time_sec",
                "overfit_gap",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    labels = [row["model"] for row in rows]
    accuracies = [row["accuracy"] or 0.0 for row in rows]
    f1_scores = [row["f1_macro"] or 0.0 for row in rows]

    x = range(len(labels))
    plt.figure(figsize=(8, 5))
    plt.bar(x, accuracies, width=0.4, label="Accuracy")
    plt.bar([i + 0.4 for i in x], f1_scores, width=0.4, label="F1 Macro")
    plt.xticks([i + 0.2 for i in x], labels)
    plt.ylim(0, 1)
    plt.title("Model Comparison")
    plt.ylabel("Score")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "comparison.png")
    plt.close()

    print(f"Saved comparison to {output_csv}")


if __name__ == "__main__":
    main()

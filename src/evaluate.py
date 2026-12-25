import argparse
import json
import os
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.data import build_datasets


def main():
    parser = argparse.ArgumentParser(description="Evaluate on the held-out PlantVillage test split.")
    parser.add_argument("--model", default="artifacts/plant_disease_model.keras")
    parser.add_argument("--output-dir", default="artifacts")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.is_file():
        parser.error(f"Model not found: {model_path}")

    _, _, test_ds, class_names = build_datasets(args.batch_size)
    model = tf.keras.models.load_model(model_path)
    y_true = np.concatenate([labels.numpy() for _, labels in test_ds])
    probabilities = model.predict(test_ds, verbose=1)
    y_pred = np.argmax(probabilities, axis=1)

    report = classification_report(
        y_true, y_pred, labels=list(range(len(class_names))),
        target_names=class_names, output_dict=True, zero_division=0,
    )
    results = {
        "dataset": "PlantVillage via TensorFlow Datasets",
        "split": "80% train / 10% validation / 10% held-out test",
        "test_images": int(len(y_true)),
        "number_of_classes": len(class_names),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "classification_report": report,
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "evaluation_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )

    summary = (
        "# Plant disease model evaluation\n\n"
        f"- Dataset: PlantVillage ({len(class_names)} classes)\n"
        f"- Held-out test images: {len(y_true)}\n"
        f"- Accuracy: {results['accuracy']:.4f}\n"
        f"- Macro precision: {results['macro_precision']:.4f}\n"
        f"- Macro recall: {results['macro_recall']:.4f}\n"
        f"- Macro F1: {results['macro_f1']:.4f}\n"
        f"- Weighted F1: {results['weighted_f1']:.4f}\n\n"
        "These are measured results for this run; they do not guarantee field performance.\n"
    )
    print(summary)
    summary_target = os.environ.get("GITHUB_STEP_SUMMARY")
    summary_path = Path(summary_target) if summary_target else output_dir / "evaluation_summary.md"
    summary_path.write_text(summary, encoding="utf-8")


if __name__ == "__main__":
    main()

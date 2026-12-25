"""MobileNetV2 transfer-learning training entry point for PlantVillage."""

import argparse
import json
import os
from pathlib import Path

import tensorflow as tf

from src.data import build_datasets
from src.model import build_model


def main():
    parser = argparse.ArgumentParser(description="Train the PlantVillage leaf classifier.")
    parser.add_argument("--output-dir", default="artifacts")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive.")

    train_ds, validation_ds, test_ds, class_names = build_datasets(args.batch_size)
    model = build_model(num_classes=len(class_names))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "plant_disease_model.keras"

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            model_path, monitor="val_accuracy", mode="max", save_best_only=True
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=2, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.2, patience=1, min_lr=1e-6
        ),
    ]

    history = model.fit(
        train_ds,
        validation_data=validation_ds,
        epochs=args.epochs,
        callbacks=callbacks,
    )

    # Save the final in-memory weights as well when early stopping restored
    # the best epoch, ensuring the model and reported history are consistent.
    model.save(model_path)
    (output_dir / "class_names.json").write_text(
        json.dumps(class_names, indent=2), encoding="utf-8"
    )
    metrics = {key: [float(v) for v in values]
               for key, values in history.history.items()}
    (output_dir / "training_history.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    print(f"Training complete. Held-out test batches: {len(test_ds)}")
    print(f"Saved model to: {model_path}")


if __name__ == "__main__":
    main()

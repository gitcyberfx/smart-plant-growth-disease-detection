import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

IMAGE_SIZE = (224, 224)


def prepare_image(image: Image.Image) -> np.ndarray:
    image = image.convert("RGB").resize(IMAGE_SIZE)
    return np.asarray(image, dtype=np.float32)[None, ...]


def predict_image(image: Image.Image, model, class_names: list[str]) -> dict:
    probabilities = model.predict(prepare_image(image), verbose=0)[0]
    best_index = int(np.argmax(probabilities))
    return {
        "class_name": class_names[best_index],
        "confidence": float(probabilities[best_index]),
        "probabilities": {
            name: float(score) for name, score in zip(class_names, probabilities)
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Predict a leaf image category.")
    parser.add_argument("--image", required=True)
    parser.add_argument("--model", default="artifacts/plant_disease_model.keras")
    parser.add_argument("--classes", default="artifacts/class_names.json")
    args = parser.parse_args()

    model_path, classes_path = Path(args.model), Path(args.classes)
    if not model_path.is_file() or not classes_path.is_file():
        parser.error("Model or class names missing. Train the model first.")

    model = tf.keras.models.load_model(model_path)
    class_names = json.loads(classes_path.read_text(encoding="utf-8"))
    with Image.open(args.image) as image:
        result = predict_image(image, model, class_names)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

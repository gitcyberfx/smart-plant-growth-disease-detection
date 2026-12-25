from pathlib import Path
import tensorflow as tf

IMAGE_SIZE = (224, 224)


def build_datasets(data_dir: str | Path, batch_size: int = 16):
    root = Path(data_dir)
    train_dir = root / "train"
    validation_dir = root / "validation"

    if not train_dir.is_dir() or not validation_dir.is_dir():
        raise FileNotFoundError(
            f"Expected '{train_dir}' and '{validation_dir}'. "
            "See README.md for the required dataset layout."
        )

    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir, image_size=IMAGE_SIZE, batch_size=batch_size,
        label_mode="int", shuffle=True, seed=42
    )
    validation_ds = tf.keras.utils.image_dataset_from_directory(
        validation_dir, image_size=IMAGE_SIZE, batch_size=batch_size,
        label_mode="int", shuffle=False
    )

    if train_ds.class_names != validation_ds.class_names:
        raise ValueError("Train and validation folders must contain identical class names.")

    class_names = train_ds.class_names
    autotune = tf.data.AUTOTUNE
    return (
        train_ds.prefetch(autotune),
        validation_ds.prefetch(autotune),
        class_names,
    )

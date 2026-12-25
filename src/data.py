import tensorflow as tf
import tensorflow_datasets as tfds

IMAGE_SIZE = (224, 224)
DATASET_NAME = "plant_village"


def build_datasets(batch_size: int = 32):
    """Load PlantVillage and create deterministic 80/10/10 train/val/test splits."""
    (train_raw, validation_raw, test_raw), info = tfds.load(
        DATASET_NAME,
        split=["train[:80%]", "train[80%:90%]", "train[90%:]"],
        as_supervised=True,
        with_info=True,
        shuffle_files=False,
    )
    class_names = info.features["label"].names

    def prepare(image, label):
        image = tf.image.resize(image, IMAGE_SIZE)
        image = tf.cast(image, tf.float32)
        return image, label

    autotune = tf.data.AUTOTUNE
    train_ds = (
        train_raw
        .map(prepare, num_parallel_calls=autotune)
        .shuffle(10000, seed=42, reshuffle_each_iteration=True)
        .batch(batch_size)
        .prefetch(autotune)
    )
    validation_ds = (
        validation_raw
        .map(prepare, num_parallel_calls=autotune)
        .batch(batch_size)
        .prefetch(autotune)
    )
    test_ds = (
        test_raw
        .map(prepare, num_parallel_calls=autotune)
        .batch(batch_size)
        .prefetch(autotune)
    )
    return train_ds, validation_ds, test_ds, class_names

from PIL import Image
import numpy as np

from src.predict import prepare_image


def test_prepare_image_returns_rgb_batch():
    image = Image.new("RGB", (80, 120), color=(20, 120, 30))
    batch = prepare_image(image)
    assert batch.shape == (1, 224, 224, 3)
    assert batch.dtype == np.float32

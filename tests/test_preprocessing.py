import tempfile
import unittest
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

from scene_project.models import dataset, preprocessing


class PreprocessingTests(unittest.TestCase):
    def test_expected_ranges_and_channel_order(self):
        rgb = tf.constant([[[[10.0, 20.0, 250.0]]]])
        # EfficientNet itself rescales these raw pixels; the pipeline must not.
        np.testing.assert_array_equal(
            preprocessing("efficientnetb0", rgb).numpy(), rgb.numpy()
        )
        expected_bgr_centered = np.array(
            [[[[250.0 - 103.939, 20.0 - 116.779, 10.0 - 123.68]]]]
        )
        for name in ["resnet50", "resnet101", "vgg16"]:
            np.testing.assert_allclose(
                preprocessing(name, rgb).numpy(), expected_bgr_centered, atol=1e-5
            )

    def test_rgb_decode_and_resize_supported_formats(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rows = []
            for extension in ["png", "jpg", "bmp", "webp"]:
                path = root / ("grayscale." + extension)
                Image.new("L", (31, 47), 73).save(path)
                rows.append({"path": path.name, "label": 0})
            images, labels = next(iter(dataset(rows, root, "efficientnetb0", 4, 552)))
            self.assertEqual(tuple(images.shape), (4, 224, 224, 3))
            np.testing.assert_allclose(images.numpy(), 73, atol=1)
            np.testing.assert_array_equal(labels.numpy()[:, 0], np.ones(4))
            np.testing.assert_array_equal(
                images.numpy()[..., 0], images.numpy()[..., 2]
            )


if __name__ == "__main__":
    unittest.main()

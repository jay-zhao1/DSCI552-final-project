"""Regression check for interrupted or incompatible feature-cache shards."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tensorflow as tf

from scene_project.cached import extract


class FeatureCacheTests(unittest.TestCase):
    def test_valid_shard_reused_and_corrupt_shard_recomputed(self):
        with tempfile.TemporaryDirectory() as folder:
            cache = Path(folder)
            rows = [
                {"path": f"{i}.jpg", "label": i, "sha256": str(i)} for i in range(3)
            ]
            expected = np.arange(6, dtype=np.float32).reshape(3, 2)
            options = dict(
                identity={"seed": 552, "weights": "first"},
                dimension=2,
                root=cache,
                model="resnet50",
                batch=3,
                seed=552,
                infer=lambda value: value,
            )
            with patch(
                "scene_project.cached.dataset",
                return_value=[(tf.constant(expected), None)],
            ) as loader:
                initial, first = extract(cache, "validation", rows, options)
                saved = next(cache.rglob("*.npz"))
                # A stale temporary file is never eligible for reuse.
                saved.with_suffix(".tmp").write_bytes(b"incomplete")
                reused, resume = extract(cache, "validation", rows, options)
                self.assertEqual(loader.call_count, 1)
                self.assertEqual(resume["reused_chunks"], 1)
                saved.write_bytes(b"corrupt")
                repaired, recovery = extract(cache, "validation", rows, options)
                self.assertEqual(loader.call_count, 2)
                self.assertEqual(recovery["reused_chunks"], 0)
                changed = {**options, "identity": {"seed": 552, "weights": "second"}}
                _, changed_stats = extract(cache, "validation", rows, changed)
                self.assertEqual(loader.call_count, 3)
                self.assertNotEqual(first["identity"], changed_stats["identity"])
                np.testing.assert_array_equal(initial, reused)
                np.testing.assert_array_equal(reused, repaired)


if __name__ == "__main__":
    unittest.main()

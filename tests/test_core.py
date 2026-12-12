import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from scene_project.data import CLASSES, prepare, resolve_image_path
from scene_project.metrics import classification_metrics


class CoreTests(unittest.TestCase):
    def test_metrics_and_columns(self):
        mapping = dict(zip(CLASSES, range(7)))
        y = np.arange(7)
        scores = np.eye(7) * 0.94 + 0.06 / 7
        result = classification_metrics(y, scores, mapping, CLASSES)
        for name in [
            "precision_macro",
            "recall_macro",
            "f1_macro",
            "roc_auc_ovr_macro",
        ]:
            self.assertEqual(result[name], 1.0)
        with self.assertRaises(ValueError):
            classification_metrics(y, scores, mapping, CLASSES[::-1])
        wrong = np.roll(scores, 1, axis=1)
        result = classification_metrics(y, wrong, mapping, CLASSES)
        self.assertEqual(result["accuracy"], 0.0)
        self.assertEqual(result["f1_macro"], 0.0)

    def test_zip_roots_nested_and_missing_test(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for index, c in enumerate(CLASSES):
                image = root / "image.jpg"
                Image.new("RGB", (10, 12), (index * 30, 1, 2)).save(image)
                with zipfile.ZipFile(root / f"{c}.zip", "w") as archive:
                    archive.writestr("/", b"")
                    for j in range(5):
                        archive.write(image, f"{j}.jpg")
            out = root / "out"
            audit = prepare(root, out)
            self.assertEqual(audit["total_training"], 35)
            self.assertFalse(audit["test_complete"])
            self.assertEqual(audit["total_test"], 0)
            (root / "seg_test.zip").write_bytes(b"not a zip")
            audit = prepare(root, out)
            self.assertFalse(audit["test_complete"])
            self.assertTrue(audit["test_extraction_errors"])
            (root / "seg_test.zip").unlink()
            manifest = json.loads((out / "split_manifest.json").read_text())
            self.assertEqual(len(manifest["validation"]), 7)
            self.assertFalse(
                {r["path"] for r in manifest["train"]}
                & {r["path"] for r in manifest["validation"]}
            )
            with self.assertRaises(ValueError):
                prepare(root, out, seed=553)
            saved = (out / "split_manifest.json").read_bytes()
            prepare(root, out)
            self.assertEqual(saved, (out / "split_manifest.json").read_bytes())
            # Official nested test set discovered separately; one corrupt file blocks scoring.
            for c in CLASSES:
                target = root / "Data" / "seg_test" / "seg_test" / c
                target.mkdir(parents=True)
                Image.new("RGB", (10, 10)).save(target / "test.jpg")
            audit = prepare(root, out)
            self.assertTrue(audit["test_complete"])
            (
                root / "Data" / "seg_test" / "seg_test" / CLASSES[0] / "bad.jpg"
            ).write_bytes(b"broken")
            audit = prepare(root, out)
            self.assertFalse(audit["test_complete"])
            self.assertEqual(len(audit["unreadable_test"]), 1)

    def test_legacy_manifest_resolves_under_relocated_course_folders(self):
        with tempfile.TemporaryDirectory() as folder:
            data_dir = Path(folder)
            for split in ("seg_train", "seg_test"):
                image = data_dir / split / split / "buildings" / "original name.jpg"
                image.parent.mkdir(parents=True)
                image.touch()
                archived = f"Data/{split}/buildings/original name.jpg"
                self.assertEqual(resolve_image_path(data_dir, archived), image)
                self.assertEqual(
                    resolve_image_path(data_dir, image.relative_to(data_dir)), image
                )
            with self.assertRaises(ValueError):
                resolve_image_path(data_dir, "../original name.jpg")


if __name__ == "__main__":
    unittest.main()

"""Проверка загрузки и отбора фотографий."""

import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from image_utils import select_fold
from prepare_data import extract_train


class PotholeImport(unittest.TestCase):
    def test_allowed_members_only(self):
        """Проверяет состав файлов после распаковки."""
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            archive = root / "sample.zip"
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("data.yaml", "project: potholes-detection-d4rma")
                for split in ("train", "test", "reserve"):
                    z.writestr(split + "/images/a.jpg", b"fixture")
                    z.writestr(split + "/labels/a.txt", "0 .5 .5 .2 .2")
            dest = root / "output"
            extract_train(archive, dest, expected=1)
            self.assertEqual(
                {p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file()},
                {"train/images/a.jpg", "train/labels/a.txt"},
            )
            with self.assertRaises(FileExistsError):
                extract_train(archive, dest, expected=1)

    def test_unique_training_groups(self):
        """Проверяет выбор одного снимка из каждой группы."""
        rows = [
            {"group_id": group, "fold": "fold2" if i else "fold1", "selected": "0"}
            for i, group in enumerate("aabbcd")
        ]
        training, validation = select_fold(rows, 1, count=3)
        self.assertEqual({row["group_id"] for row in training}, set("bcd"))
        self.assertEqual(len(validation), 1)
        with self.assertRaises(ValueError):
            select_fold(rows, 1, count=4)

    def test_scene_overlap(self):
        """Исключает кадры одной сцены из разных групп."""
        rows = [
            {"group_id": "a", "fold": "fold1", "selected": "0", "scene": "3"},
            {"group_id": "b", "fold": "fold2", "selected": "1", "scene": "3"},
            {"group_id": "c", "fold": "fold3", "selected": "0", "scene": "4"},
        ]
        training, _ = select_fold(rows, 1, count=1)
        self.assertEqual(training, [rows[2]])

"""Проверка фильтров на небольших примерах."""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import synth_text
import text_utils as text
from common import TEXTS, read_rows

try:
    import image_utils as images
    import numpy as np
    import synth_images
    from PIL import Image
except ImportError:
    images = None


class TextQuality(unittest.TestCase):
    def test_near_source_and_empty(self):
        """Проверяет отбор пустых ответов, отказов и копий."""
        self.assertEqual(
            synth_text.quality("", "Как здорово было сегодня!"), "empty_or_invalid"
        )
        self.assertEqual(
            synth_text.quality("КАК здорово было сегодня.", "Как здорово было сегодня!"),
            "near_source",
        )
        self.assertEqual(
            synth_text.quality(
                "Я не могу помочь с перефразированием.", "Как здорово было сегодня!"
            ),
            "model_refusal",
        )
        self.assertIsNone(
            synth_text.quality(
                "Как же чудесно прошёл этот день!", "Как здорово было сегодня!"
            )
        )

    def test_global_duplicates(self):
        """Проверяет поиск повторов среди разных текстов."""
        ix = text.NearIndex()
        ix.add(text.normalize("Сегодня мы пойдём в кино и будем смотреть новый фильм."))
        self.assertEqual(
            ix.reason(
                text.normalize("СЕГОДНЯ мы пойдём в кино и будем смотреть новый фильм!")
            ),
            "duplicate_exact",
        )
        self.assertEqual(
            ix.reason(
                text.normalize("Сегодня мы пойдем в кино и будем смотреть новый фильмец.")
            ),
            "duplicate_near",
        )
        self.assertIsNone(
            ix.reason(text.normalize("Мы собираемся весь день отдыхать у воды."))
        )

    def test_model_output_id_and_json(self):
        """Проверяет разбор ответа и повторяющиеся номера строк."""
        self.assertEqual(
            synth_text.by_id(
                synth_text.parse_json(
                    '```json\n{"items":[{"id":"7","text":"Привет"}]}\n```'
                )
            )["7"]["text"],
            "Привет",
        )
        self.assertEqual(
            synth_text.by_id([{"id": 1, "text": "a"}, {"id": "1", "text": "b"}]), {"1": {}}
        )

    def test_archive_ids(self):
        """Проверяет чтение номеров из архива."""
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "train.csv"
            src.write_text(
                "id,text,labels\ncedr_train_1,Пример,neutral\n", encoding="utf-8"
            )
            self.assertEqual(text.source_rows(src)[0]["id"], "1")

    @unittest.skipUnless(TEXTS.exists(), "Requires local CEDR train")
    def test_only_official_train(self):
        """Сверяет путь и число исходных текстов."""
        self.assertTrue(TEXTS.as_posix().endswith("data/raw/cedr-m7/train.csv"))
        rows = text.source_rows()
        self.assertEqual(len(rows), 7528)
        self.assertEqual(len({r["id"] for r in rows}), 7528)


@unittest.skipIf(images is None, "Image dependencies not installed")
class ImageQuality(unittest.TestCase):
    def test_fold_membership_and_holdout_precedence(self):
        """Проверяет приоритет запрета на доступ к резерву."""
        self.assertEqual(images.membership({"fold": "fold3"}), "fold3")
        self.assertEqual(images.membership({"fold": "5"}), "fold5")
        for row in [
            {"fold": "fold6"},
            {"split": "test"},
            {"split": "reserve"},
            {"fold": "fold1", "split": "test"},
            {"fold": "fold5", "split": "reserve"},
        ]:
            self.assertIsNone(images.membership(row))

    def test_no_holdout_image_open(self):
        """Проверяет пропуск фото из закрытых выборок."""
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "images").mkdir()
            (root / "labels").mkdir()
            for name in ["a", "b"]:
                (root / "images" / f"{name}.jpg").touch()
                (root / "labels" / f"{name}.txt").touch()
            p = root / "potholes.csv"
            p.write_text(
                "file,fold\nimages/a.jpg,fold1\nimages/b.jpg,fold5\n"
                "missing_test.jpg,test\nmissing_reserve.jpg,reserve\n"
            )
            rows = images.read_sources(read_rows(p), root)
            self.assertEqual([r.file.name for r in rows], ["a.jpg", "b.jpg"])

    def test_box_filters(self):
        """Проверяет отсев мелких рамок и выходов за край."""
        for b in [
            (-0.01, 0.2, 0.3, 0.4),
            (0.1, 0.1, 0.101, 0.3),
            (0.1, 0.2, 1.1, 0.4),
            (0.1, 0.1, 0.2, 0.101),
        ]:
            with self.assertRaises(images.Reject):
                images.check_box(b)
        self.assertEqual(
            list(synth_images.yolo_lines([(0.2, 0.3, 0.4, 0.5)])),
            ["0 0.30000000 0.40000000 0.20000000 0.20000000"],
        )

    def test_copy_paste_uses_polygon_and_preserves_boxes(self):
        """Проверяет перенос по контуру и сохранение рамок."""
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            rng = np.random.default_rng(42)
            im = Image.fromarray(rng.integers(60, 190, size=(300, 400, 3), dtype=np.uint8))
            a = root / "base.png"
            b = root / "donor.png"
            im.save(a)
            im.save(b)
            al = root / "base.txt"
            bl = root / "donor.txt"
            al.write_text("0 .2 .65 .12 .1\n")
            bl.write_text("0 .4 .4 .6 .4 .57 .55 .43 .57\n")
            base = images.Source(a, al, "base.png", "fold1")
            donor = images.Source(b, bl, "donor.png", "fold2")
            result, boxes, params = synth_images.copy_paste(base, donor, 123)
            self.assertEqual(result.size, im.size)
            self.assertEqual(len(boxes), 2)
            self.assertEqual(params["donor_file"], "donor.png")
            synth_images.check_image(result, boxes)
            bl.write_text("0 .5 .5 .2 .2\n")
            with self.assertRaisesRegex(images.Reject, "donor_without_polygon"):
                synth_images.copy_paste(base, donor, 123)

    def test_donor_outside_fold(self):
        """Отбрасывает вставку с донором из проверочной части."""
        row = {
            "file": "images/one.jpg",
            "source_file": "a",
            "method": images.METHODS[0],
            "params": '{"donor_file":"b"}',
        }
        self.assertEqual(images.synthetic_pairs([row], {"a"}), [])
        self.assertEqual(len(images.synthetic_pairs([row], {"a", "b"})), 1)


if __name__ == "__main__":
    unittest.main()

"""Offline checks for Roboflow import and selection of distinct source photos."""
import csv
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from import_potholes import extract_train
from prepare_image_full import originals


class PotholeImport(unittest.TestCase):
    def test_allowed_members_only(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            archive = root / 'sample.zip'
            with zipfile.ZipFile(archive, 'w') as z:
                z.writestr('data.yaml', 'project: potholes-detection-d4rma')
                for split in ('train', 'test', 'reserve'):
                    z.writestr(split + '/images/a.jpg', b'fixture')
                    z.writestr(split + '/labels/a.txt', '0 .5 .5 .2 .2')
            dest = root / 'output'
            extract_train(archive, dest, expected=1)
            self.assertEqual({p.relative_to(dest).as_posix() for p in dest.rglob('*') if p.is_file()},
                             {'train/images/a.jpg', 'train/labels/a.txt'})
            with self.assertRaises(FileExistsError):
                extract_train(archive, dest, expected=1)

    def test_unique_training_groups(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            manifest, train = root / 'splits.csv', root / 'selected.csv'
            with manifest.open('w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['file','label_path','fold','group_id'])
                for i, group in enumerate('aabbcd'):
                    (root / f'{i}.jpg').touch()
                    (root / f'{i}.txt').touch()
                    writer.writerow([f'{i}.jpg', f'{i}.txt', 'fold2' if i else 'fold1', group])
            originals(manifest, root, train, count=3)
            with train.open() as f:
                self.assertEqual({row['group_id'] for row in csv.DictReader(f)}, set('bcd'))
            with self.assertRaises(ValueError):
                originals(manifest, root, train, count=4)

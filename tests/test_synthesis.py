"""Offline unit tests; test fixtures are generated in temp directories, not datasets."""
import csv
import random
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import synth_text as text
try:
    import synth_images as images
    import numpy as np
    from PIL import Image
except ImportError:
    images = None


class TextQuality(unittest.TestCase):
    def test_near_source_and_empty(self):
        self.assertEqual(text.quality('', 'Как здорово было сегодня!'), 'empty_or_invalid')
        self.assertEqual(text.quality('КАК здорово было сегодня.', 'Как здорово было сегодня!'), 'near_source')
        self.assertEqual(text.quality('Я не могу помочь с перефразированием.', 'Как здорово было сегодня!'), 'model_refusal')
        self.assertIsNone(text.quality('Как же чудесно прошёл этот день!', 'Как здорово было сегодня!'))

    def test_global_duplicates(self):
        ix=text.NearIndex(); ix.add(text.normalize('Сегодня мы пойдём в кино и будем смотреть новый фильм.'))
        self.assertEqual(ix.reason(text.normalize('СЕГОДНЯ мы пойдём в кино и будем смотреть новый фильм!')), 'duplicate_exact')
        self.assertEqual(ix.reason(text.normalize('Сегодня мы пойдем в кино и будем смотреть новый фильмец.')), 'duplicate_near')
        self.assertIsNone(ix.reason(text.normalize('Мы собираемся весь день отдыхать у воды.')))

    def test_model_output_id_and_json(self):
        self.assertEqual(text.by_id(text.parse_json('```json\n{"items":[{"id":"7","text":"Привет"}]}\n```'))['7']['text'],'Привет')
        self.assertEqual(text.by_id([{'id':1,'text':'a'},{'id':'1','text':'b'}]),{'1':{}})

    def test_archive_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / 'train.csv'
            src.write_text('id,text,labels\ncedr_train_1,Пример,neutral\n', encoding='utf-8')
            self.assertEqual(text.source_rows(src)[0]['id'], '1')

    @unittest.skipUnless(text.SOURCE.exists(), 'Requires local CEDR train')
    def test_only_official_train(self):
        self.assertTrue(text.SOURCE.as_posix().endswith('data/raw/cedr-m7/train.csv'))
        rows=text.source_rows(); self.assertEqual(len(rows),7528); self.assertEqual(len({r['id'] for r in rows}),7528)


@unittest.skipIf(images is None,'Image dependencies not installed')
class ImageQuality(unittest.TestCase):
    def test_fold_membership_and_holdout_precedence(self):
        self.assertEqual(images.membership({'fold':'fold3'}),'fold3')
        self.assertEqual(images.membership({'fold':'5'}),'fold5')
        for row in [{'fold':'fold6'},{'split':'test'},{'split':'reserve'},{'fold':'fold1','split':'test'},{'fold':'fold5','split':'reserve'}]:
            self.assertIsNone(images.membership(row))

    def test_no_holdout_image_open(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); (root/'images').mkdir(); (root/'labels').mkdir()
            for name in ['a','b']:
                (root/'images'/f'{name}.jpg').touch(); (root/'labels'/f'{name}.txt').touch()
            p=root/'potholes.csv'
            p.write_text('file,fold\nimages/a.jpg,fold1\nimages/b.jpg,fold5\nmissing_test.jpg,test\nmissing_reserve.jpg,reserve\n')
            rows=images.read_sources(p,root)
            self.assertEqual([r.file.name for r in rows],['a.jpg','b.jpg'])

    def test_box_filters(self):
        for b in [(-.01,.2,.3,.4),(.1,.1,.101,.3),(.1,.2,1.1,.4),(.1,.1,.2,.101)]:
            with self.assertRaises(images.Reject): images.check_box(b)
        self.assertEqual(list(images.yolo_lines([(.2,.3,.4,.5)])), ['0 0.30000000 0.40000000 0.20000000 0.20000000'])

    def test_copy_paste_uses_polygon_and_preserves_boxes(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); rng=np.random.default_rng(42)
            im=Image.fromarray(rng.integers(60,190,size=(300,400,3),dtype=np.uint8))
            a=root/'base.png'; b=root/'donor.png'; im.save(a); im.save(b)
            al=root/'base.txt'; bl=root/'donor.txt'
            al.write_text('0 .2 .65 .12 .1\n'); bl.write_text('0 .4 .4 .6 .4 .57 .55 .43 .57\n')
            base=images.Source(a,al,'base.png','fold1'); donor=images.Source(b,bl,'donor.png','fold2')
            result,boxes,params=images.copy_paste(base,donor,123)
            self.assertEqual(result.size,im.size); self.assertEqual(len(boxes),2); self.assertEqual(params['donor_file'],'donor.png')
            images.check_image(result,boxes)
            bl.write_text('0 .5 .5 .2 .2\n')
            with self.assertRaisesRegex(images.Reject,'donor_without_polygon'):
                images.copy_paste(base,donor,123)


if __name__=='__main__': unittest.main()

#!/usr/bin/env python3
"""Verify output schema, provenance and geometry without touching holdouts."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import synth_text as t
ROOT=t.ROOT


def read(path,fields):
    with path.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        if reader.fieldnames!=fields: raise ValueError(f'Unexpected CSV header: {path}')
        return list(reader)


def text_check():
    src={r['id']:r for r in t.source_rows()}; rows=read(t.OUT/'synth.csv',t.FIELDS); index=t.NearIndex(); failures=[]
    for r in src.values(): index.add(t.normalize(r['text']))
    if len({r['id'] for r in rows})!=len(rows): failures.append('duplicate ID')
    for r in rows:
        original=src.get(r['source_id'])
        if not original or original['labels']!=r['labels'] or r['method'] not in t.METHODS:
            failures.append(r['id']+': invalid source, label or method'); continue
        reason=t.quality(r['text'],original['text']) or index.reason(t.normalize(r['text']))
        if reason: failures.append(r['id']+': '+reason)
        index.add(t.normalize(r['text']))
    counts=Counter(r['method'] for r in rows)
    rep=json.loads((t.OUT/'report.json').read_text())
    if rep['accepted_total']!=len(rows): failures.append('report count mismatch')
    return dict(accepted=len(rows),methods=dict(counts),quota_reached=len(rows)>=7528 and all(counts[m]>=3764 for m in t.METHODS),failures=failures)


def image_check():
    import synth_images as im
    from PIL import Image
    directory=im.OUT; source=im.read_sources(ROOT/'splits/potholes.csv',ROOT/'data/raw/potholes'); allowed={s.name:s for s in source}
    rows=read(directory/'manifest.csv',im.FIELDS); counts=Counter(r['method'] for r in rows); failures=[]; expected=set(); index=im.ImageIndex()
    for r in rows:
        name=r['file']; base=allowed.get(r['source_file']); params=json.loads(r['params']); path=directory/name
        if not base or params.get('base_fold')!=base.fold or r['method'] not in im.METHODS: failures.append(name+': invalid source/method')
        if r['method']==im.METHODS[0]:
            donor=allowed.get(params.get('donor_file'))
            if not donor or donor.fold!=params.get('donor_fold') or donor==base: failures.append(name+': invalid donor')
        if name in expected: failures.append(name+': duplicate manifest path')
        expected.add(name)
        if path.parent!=directory/'images': failures.append(name+': invalid image path'); continue
        label=directory/'labels'/(path.stem+'.txt')
        try:
            with Image.open(path) as f: image=f.convert('RGB')
            boxes,polygons=im.read_label(label)
            if polygons: raise ValueError('output requires detection boxes')
            im.check_image(image,boxes)
            reason=index.reason(image)
            if reason: failures.append(name+': '+reason)
            index.add(image)
        except Exception as e: failures.append(name+': '+str(e))
    actual={str(p.relative_to(directory)) for p in (directory/'images').glob('*.jpg')}
    if actual!=expected: failures.append('images vs manifest mismatch')
    if {p.stem for p in (directory/'labels').glob('*.txt')}!={Path(n).stem for n in expected}: failures.append('labels vs manifest mismatch')
    return dict(accepted=len(rows),methods=dict(counts),quota_reached=len(rows)>=3000 and 300<=counts[im.METHODS[1]]<=500,failures=failures)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('kind',choices=['text','images']);a=p.parse_args()
    result=text_check() if a.kind=='text' else image_check();print(json.dumps(result,ensure_ascii=False,indent=2));raise SystemExit(0 if result['quota_reached'] and not result['failures'] else 1)
if __name__=='__main__':main()

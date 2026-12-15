"""Recheck copy-paste candidates and stage deterministic replacements for failed slots."""
import csv
import json
import random
import time
from pathlib import Path
import numpy as np
from PIL import Image
import synth_images as im
from prepare_image_full import TRAIN_SPLITS, FULL_IMAGES, rows

OUT = im.OUT
STAGE = OUT.parent / 'refined_copy_paste'


def guard(image, params):
    w, h = image.size
    x, y = params['paste_xy']
    pw, ph = params['patch_wh']
    if params['hflip']:
        x = w - x - pw
    if y+ph > .86*h or x < .17*w or x+pw > .83*w:
        raise im.Reject('placement_near_road_edge')
    if ph > pw * 1.05 or min(pw, ph) < 22 or pw > .32*w:
        raise im.Reject('patch_proportions')
    gray = np.asarray(image.convert('L'),dtype=np.float32)
    road = gray[y:y+ph, x:x+pw]
    if not 42 < road.mean() < 195 or not 8 < road.std() < 50:
        raise im.Reject('local_contrast_or_exposure')
    # Compare local detail with nearby asphalt. A sharp patch should not float on a blurred frame.
    detail = np.abs(np.diff(gray,axis=1))
    outer = detail[y-18:y+ph+18,x-18:x+pw+18].copy()
    outer[18:-18,18:-18] = np.nan
    texture = np.nanmean(outer)
    if texture < 1.8 or detail[y:y+ph,x:x+pw].mean() > 5*texture:
        raise im.Reject('inconsistent_texture')


def stage():
    start = time.monotonic()
    original = rows(OUT/'manifest.csv')[:2700]
    assert len(original)==2700 and all(r['method']==im.METHODS[0] for r in original)
    flags = json.loads((OUT/'visual_rejects.json').read_text())
    for sub in ('images','labels'):
        (STAGE/sub).mkdir(parents=True,exist_ok=True)
    index=im.ImageIndex()
    eligible, donors = [], []
    for source in im.read_sources(TRAIN_SPLITS, FULL_IMAGES):
        try:
            image, boxes, polys = im.load(source)
            im.check_image(image,boxes)
        except im.Reject:
            continue
        index.add(image)
        eligible.append(source)
        if polys: donors.append(source)
    rejected = {}
    for i, row in enumerate(original,1):
        with Image.open(OUT/row['file']) as image:
            index.add(image)
            try:
                if str(i) in flags: raise im.Reject('visual_'+flags[str(i)])
                guard(image,json.loads(row['params']))
            except im.Reject as exc:
                rejected[i] = str(exc)
    print('Replacing',len(rejected),flush=True)
    events = []
    seed = 42000000
    with (STAGE/'manifest.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=im.FIELDS)
        writer.writeheader()
        for i, row in enumerate(original,1):
            if i not in rejected:
                writer.writerow(row)
                continue
            for _ in range(1500):
                tick=time.monotonic()
                seed+=1
                rng=random.Random(seed)
                base, donor=rng.choice(eligible),rng.choice(donors)
                event=dict(method=im.METHODS[0],seed=seed,source_file=base.name,generated=False,reason=None)
                try:
                    if donor==base: raise im.Reject('same_base_and_donor')
                    image,boxes,params=im.copy_paste(base,donor,seed)
                    event['generated']=True
                    guard(image,params)
                    im.check_image(image,boxes)
                    reason=index.reason(image)
                    if reason: raise im.Reject(reason)
                    path=STAGE/row['file']
                    image.save(path,quality=94,subsampling=0)
                    with Image.open(path) as saved:
                        guard(saved,params)
                        reason=index.reason(saved)
                        if reason: raise im.Reject(reason)
                        index.add(saved)
                    (STAGE/'labels'/(path.stem+'.txt')).write_text('\n'.join(im.yolo_lines(boxes))+'\n')
                    params['quality_status']='geometry_pixels_and_placement'
                    writer.writerow(dict(row,params=json.dumps(params,separators=(',',':')),source_file=base.name,seed=seed))
                except im.Reject as exc:
                    event['reason']=str(exc)
                event['seconds']=time.monotonic()-tick
                events.append(event)
                if not event['reason']: break
            else:
                raise RuntimeError(f'No replacement for {i}')
    (STAGE/'events.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in events))
    (STAGE/'replaced.json').write_text(json.dumps({original[i-1]['seed']:v for i,v in rejected.items()}))
    print(len(events),'attempts in',round(time.monotonic()-start,1),'s')


if __name__=='__main__':
    stage()

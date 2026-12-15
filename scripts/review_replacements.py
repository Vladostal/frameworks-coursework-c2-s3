"""Generate replacements for defects found during the second visual inspection."""
import csv
import json
import random
import time
from PIL import Image
from refine_copy_paste import guard, STAGE, OUT, rows, im, TRAIN_SPLITS, FULL_IMAGES


def main():
    flags = json.loads((STAGE/'issues.json').read_text())
    manifest = rows(STAGE/'manifest.csv')
    assert len(manifest)==2700
    events=[json.loads(line) for line in (STAGE/'events.jsonl').read_text().splitlines()]
    rejects=json.loads((STAGE/'replaced.json').read_text())
    ledger={str(e['seed']):e for e in events}
    seed=events[-1]['seed']
    index=im.ImageIndex()
    eligible, donors=[],[]
    for s in im.read_sources(TRAIN_SPLITS,FULL_IMAGES):
        try:
            image,boxes,polys=im.load(s)
            im.check_image(image,boxes)
        except im.Reject: continue
        index.add(image)
        eligible.append(s)
        if polys: donors.append(s)
    for row in manifest:
        f=STAGE/row['file']
        with Image.open(f if f.exists() else OUT/row['file']) as image: index.add(image)
    for num, why in flags.items():
        row=manifest[int(num)-1]
        if row['seed'] in ledger: ledger[row['seed']]['reason']='visual_'+why
        else: rejects[row['seed']]='visual_'+why
        for _ in range(1500):
            seed+=1
            tick=time.monotonic()
            rng=random.Random(seed)
            base,donor=rng.choice(eligible),rng.choice(donors)
            e=dict(method=im.METHODS[0],seed=seed,source_file=base.name,generated=False,reason=None)
            try:
                if donor==base: raise im.Reject('same_base_and_donor')
                image,boxes,params=im.copy_paste(base,donor,seed)
                e['generated']=True
                guard(image,params)
                im.check_image(image,boxes)
                x,y=params['paste_xy']
                w,h=params['patch_wh']
                if not (.27*image.width<x+w/2<.73*image.width and .5*image.height<y+h/2<.78*image.height):
                    raise im.Reject('outside_central_road')
                reason=index.reason(image)
                if reason: raise im.Reject(reason)
                f=STAGE/row['file']
                image.save(f,quality=94,subsampling=0)
                index.add(image)
                (STAGE/'labels'/(f.stem+'.txt')).write_text('\n'.join(im.yolo_lines(boxes))+'\n')
                params['quality_status']='geometry_pixels_and_placement'
                row.update(source_file=base.name,params=json.dumps(params,separators=(',',':')),seed=str(seed))
            except im.Reject as exc: e['reason']=str(exc)
            e['seconds']=time.monotonic()-tick
            events.append(e)
            if not e['reason']: break
        else: raise RuntimeError(num)
    (STAGE/'replaced.json').write_text(json.dumps(rejects))
    (STAGE/'events.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in events))
    with (STAGE/'manifest.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=im.FIELDS)
        writer.writeheader()
        writer.writerows(manifest)


if __name__=='__main__':
    main()

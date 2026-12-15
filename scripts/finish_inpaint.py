"""Constrain SDXL colour and local contrast to the real pavement, retaining original detail."""
import csv
import json
import random
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageEnhance
import synth_images as im
from prepare_image_full import TRAIN_SPLITS, FULL_IMAGES, rows


def finish(source, result, params, seed):
    original, boxes, polys = im.load(source)
    w,h = original.size
    poly = polys[params['polygon_index']]
    mask = Image.new('L',original.size)
    ImageDraw.Draw(mask).polygon([(x*w,y*h) for x,y in poly],fill=255)
    inside = np.asarray(mask)>127
    rgb = np.asarray(original,dtype=np.float32)
    raw = np.asarray(result.convert('L'),dtype=np.float32)
    deviation = raw[inside].std()
    # Limit the contrast of generated shadows and keep the original gravel at small scales.
    local = np.asarray(original.convert('L').filter(ImageFilter.GaussianBlur(2)),dtype=np.float32)
    signal = np.clip((raw - raw[inside].mean())/max(8,deviation),-2,2)
    shift = np.clip(local[inside].std(),12,30)*signal - 10
    offset = np.clip(shift + local[inside].mean()-local,-48,32)*.55
    alpha = np.asarray(mask.filter(ImageFilter.GaussianBlur(2)),dtype=np.float32)/255
    offset *= alpha * inside
    output = Image.fromarray(np.clip(rgb+offset[:,:,None],0,255).astype('uint8'))
    rng = random.Random(seed+8100)
    # Keep every annotated object inside the new crop.
    left = min(int(w*min(b[0] for b in boxes)),rng.randint(10,48))
    top = min(int(h*min(b[1] for b in boxes)),rng.randint(10,48))
    right = w-min(int(w*(1-max(b[2] for b in boxes))),rng.randint(10,48))
    bottom = h-min(int(h*(1-max(b[3] for b in boxes))),rng.randint(10,48))
    output = output.crop((left,top,right,bottom)).resize((w,h),Image.Resampling.LANCZOS)
    boxes = [((a*w-left)/(right-left),(b*h-top)/(bottom-top),(c*w-left)/(right-left),(d*h-top)/(bottom-top)) for a,b,c,d in boxes]
    output = ImageEnhance.Contrast(ImageEnhance.Brightness(output).enhance(params['brightness'])).enhance(params['contrast'])
    params.update(tone_mapping='masked_luminance_0.55',reframe=[left,top,right,bottom],mean_abs_luma_delta=float(np.abs(offset[inside]).mean()))
    im.check_image(output,boxes)
    return output,boxes


def main():
    directory = im.OUT
    src={s.name:s for s in im.read_sources(TRAIN_SPLITS,FULL_IMAGES)}
    manifest=rows(directory/'manifest.csv')
    raw=directory/'before_refinement'/'raw_sdxl'
    raw.mkdir(exist_ok=True,parents=True)
    for row in manifest:
        if row['method']!=im.METHODS[1]: continue
        path=directory/row['file']
        params=json.loads(row['params'])
        original=raw/path.name
        if not original.exists():
            original.write_bytes(path.read_bytes())
        with Image.open(original) as image:
            output,boxes=finish(src[row['source_file']],image,params,int(row['seed']))
        output.save(path,quality=94,subsampling=0)
        (directory/'labels'/(path.stem+'.txt')).write_text('\n'.join(im.yolo_lines(boxes))+'\n')
        row['params']=json.dumps(params,separators=(',',':'))
    with (directory/'manifest.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=im.FIELDS)
        writer.writeheader()
        writer.writerows(manifest)
    im.review_sample(manifest,directory,142)


if __name__=='__main__':
    main()

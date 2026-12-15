"""Reopen the local detector and recompute validation AP on fold1 only."""
import hashlib
import json
import numpy as np
import torch

import prepare_image_full as full
from train_image_scratch import CenterDetector, load_examples, decode, average_precision, SIZE


def main():
    directory = full.ROOT / 'data/experiments/images_full_scratch'
    metrics = json.loads((directory / 'metrics.json').read_text())
    for name, path in [('train_split', full.TRAIN_SPLITS), ('synthetic_manifest', full.SYNTHETIC/'manifest.csv'),
                       ('fold_manifest', full.FULL_SPLITS)]:
        assert hashlib.sha256(path.read_bytes()).hexdigest() == metrics[name+'_sha256']
    validation = [source for source in full.read_sources(full.FULL_SPLITS,full.FULL_IMAGES)
                  if source.fold==full.VALIDATION_FOLD]
    assert len(validation)==metrics['validation_images']
    assert metrics['pretrained'] is False
    torch.set_num_threads(4)
    state=torch.load(directory/'full.pt',map_location='cpu',weights_only=True)
    assert state['input_size']==SIZE
    model=CenterDetector()
    model.load_state_dict(state['state_dict'])
    model.eval()
    images, boxes=load_examples([(s.file,s.label) for s in validation],encode=False)
    detected=[]
    with torch.inference_mode():
        for batch in images.split(8):
            detected.extend(decode(*model(batch.float()/255)))
    scores=[average_precision(detected,boxes,t) for t in np.linspace(.5,.95,10)]
    check=dict(ap50=scores[0],ap50_95=float(np.mean(scores)))
    for k,v in check.items():
        assert abs(v-metrics['variants']['full'][k])<1e-6
    check['checkpoint_sha256']=hashlib.sha256((directory/'full.pt').read_bytes()).hexdigest()
    (directory/'verified.json').write_text(json.dumps(check,indent=2)+'\n')
    print(check)


if __name__=='__main__':
    main()

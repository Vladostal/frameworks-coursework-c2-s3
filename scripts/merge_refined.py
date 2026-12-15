"""Install reviewed replacements after the generator exits and reconcile its ledger."""
import csv
import json
import shutil
from collections import Counter
import synth_images as im
from refine_copy_paste import OUT, STAGE, rows


def main():
    report=json.loads((OUT/'report.json').read_text())
    assert report['complete']
    manifest=rows(OUT/'manifest.csv')
    refined=rows(STAGE/'manifest.csv')
    rejects=json.loads((STAGE/'replaced.json').read_text())
    assert len(manifest)==3000 and len(refined)==2700
    history=OUT/'before_refinement'
    history.mkdir(exist_ok=True)
    for name in ('manifest.csv','report.json','attempts.jsonl'):
        if not (history/name).exists():
            shutil.copyfile(OUT/name,history/name)
    initial=rows(history/'manifest.csv')
    events=[json.loads(line) for line in (history/'attempts.jsonl').read_text().splitlines()]
    for event in events:
        if str(event['seed']) in rejects:
            event['reason']=rejects[str(event['seed'])]
    events.extend(json.loads(line) for line in (STAGE/'events.jsonl').read_text().splitlines())
    final=refined+initial[2700:]
    assert {int(r['seed']) for r in final}=={e['seed'] for e in events if not e['reason']}
    assert len({r['file'] for r in final})==3000
    for i, row in enumerate(refined):
        if initial[i]['seed'] in rejects:
            assert initial[i]['file']==row['file']
            for name in (row['file'], 'labels/'+im.Path(row['file']).stem+'.txt'):
                shutil.copyfile(STAGE/name, OUT/name)
    for m in im.METHODS:
        relevant=[e for e in events if e['method']==m]
        reasons=Counter(e['reason'] for e in relevant if e['reason'])
        report['methods'][m]=dict(attempted=len(relevant),generated=sum(e['generated'] for e in relevant),
                                  accepted=sum(not e['reason'] for e in relevant),rejected=sum(reasons.values()),
                                  reasons=dict(reasons),seconds=round(sum(e['seconds'] for e in relevant),2))
    report['refined_slots']=len(rejects)
    report['configuration']['actual_folds']=sorted({json.loads(r['params'])['base_fold'] for r in final})
    with (OUT/'manifest.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=im.FIELDS)
        writer.writeheader()
        writer.writerows(final)
    (OUT/'attempts.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in events))
    (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    for row in final:
        label=OUT/'labels'/(im.Path(row['file']).stem+'.txt')
        fixed=[]
        for line in label.read_text().splitlines():
            _,x,y,w,h=map(float,line.split())
            left,top,right,bottom=x-w/2,y-h/2,x+w/2,y+h/2
            if min(left,top,1-right,1-bottom)<-1e-8:
                raise ValueError(f'Outside frame: {label}')
            fixed.extend(im.yolo_lines([(max(0,left),max(0,top),min(1,right),min(1,bottom))]))
        label.write_text('\n'.join(fixed)+'\n')
    im.review_sample(final,OUT,142)


if __name__=='__main__':
    main()

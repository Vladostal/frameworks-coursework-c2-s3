#!/usr/bin/env python3
"""Apply stronger local checks and genuine manual review decisions to a stopped text run."""
import argparse,csv,json,shutil
from collections import Counter
from pathlib import Path
import synth_text as s


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--review',type=Path,default=s.OUT/'manual_review_interim_100.csv');p.add_argument('--snapshot',default='pre_quality_tightening');a=p.parse_args()
    log=s.OUT/'attempts.jsonl'; config=s.OUT/'config.json'; report=s.OUT/'report.json'; dataset=s.OUT/'synth.csv'
    events=[json.loads(l) for l in log.read_text().splitlines() if l.strip()]; conf=json.loads(config.read_text()); oldreport=json.loads(report.read_text()); src={r['id']:r for r in s.source_rows()}
    with a.review.open(encoding='utf-8-sig',newline='') as f: reject={r['id']:r['notes'] for r in csv.DictReader(f) if r['review_status']=='reject'}
    folder=s.OUT/'runs'/a.snapshot;folder.mkdir(exist_ok=False,parents=True)
    for path in (log,config,report,dataset):shutil.copy2(path,folder/path.name)
    kept=[]; removed=Counter(); idx=s.NearIndex()
    for r in src.values():idx.add(s.normalize(r['text']))
    for e in events:
        if not e.get('row'):continue
        row=e['row']; reason='manual_rejected' if row['id'] in reject else s.quality(row['text'],src[row['source_id']]['text']) or idx.reason(s.normalize(row['text']))
        if reason:
            e['removed_id']=row['id'];e['candidate']=row['text'];e['reason']=reason;e.pop('row');removed[reason]+=1
            if row['id'] in reject:e['manual_note']=reject[row['id']]
        else: kept.append(row);idx.add(s.normalize(row['text']))
    temp=log.with_suffix('.tmp');temp.write_text(''.join(json.dumps(e,ensure_ascii=False)+'\n' for e in events),encoding='utf-8');temp.replace(log)
    conf['parameters'].update(source_near_char_ratio=.85,source_near_token_ratio=.80,source_single_token_edit=True,source_bag_token_ratio=.85,judge_output='compact_numeric')
    config.write_text(json.dumps(conf,ensure_ascii=False,indent=2)+'\n')
    temp=dataset.with_suffix('.tmp')
    with temp.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=s.FIELDS);w.writeheader();w.writerows(kept)
    temp.replace(dataset)
    for m in s.METHODS:
        mes=[e for e in events if e['method']==m and not e.get('batch_end')]; rejs=Counter(e['reason'] for e in mes if not e.get('row'))
        oldreport['methods'][m].update(attempted=len(mes),generated=sum(bool(e['generated']) for e in mes),accepted=sum(bool(e.get('row')) for e in mes),rejected=sum(rejs.values()),reasons=dict(rejs))
    oldreport.update(configuration=conf,accepted_total=len(kept),complete=False,error=None,manual_review='assistant_review_100_completed_refill_pending' if a.review.name=='manual_review_100.csv' else 'interim_completed_final_pending',quality_migration={'snapshot':a.snapshot,'removed':dict(removed),'review_file':str(a.review)},labels_by_method={m:dict(Counter(r['labels'] for r in kept if r['method']==m)) for m in s.METHODS})
    report.write_text(json.dumps(oldreport,ensure_ascii=False,indent=2)+'\n');s.save_review(kept,list(src.values()),s.OUT/'manual_review_100.csv',conf['seed']+100)
    print('kept',len(kept),'removed',dict(removed),'archived previous state',folder)

if __name__=='__main__':main()

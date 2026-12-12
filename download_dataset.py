"""Download a balanced adult FairFace subset, preserving original split boundaries.
Dataset labels are annotator-assigned appearance categories, not gender identity.
"""
import argparse, hashlib, json, shutil
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train-per-class', type=int, default=1000)
    p.add_argument('--val-per-class', type=int, default=200)
    p.add_argument('--test-per-class', type=int, default=200)
    p.add_argument('--accept-dataset-terms', action='store_true', help='Confirm institutional approval and review of dataset license and privacy limitations')
    a=p.parse_args()
    if not a.accept_dataset_terms: p.error('Review https://github.com/joojs/fairface and confirm approval with --accept-dataset-terms')
    if min(a.train_per_class,a.val_per_class,a.test_per_class)<1: p.error('Counts must be positive')
    from datasets import load_dataset
    root=Path(__file__).resolve().parent/'data'; dest=root/'fairface'; stage=root/'fairface.partial'
    if dest.exists(): p.error(f'{dest} already exists; move it before downloading again')
    if stage.exists(): shutil.rmtree(stage)
    goals={'train':a.train_per_class,'val':a.val_per_class,'test':a.test_per_class}
    counts={s:[0,0] for s in goals}; seen=set()
    for s in goals:
        for c in range(2): (stage/s/f'class_{c}').mkdir(parents=True)
    def consume(source,targets):
        stream=load_dataset('HuggingFaceM4/FairFace','0.25',split=source,streaming=True).shuffle(seed=42,buffer_size=512)
        for row in stream:
            # Age classes 3+ are 20 years and older; exclude all under-20/ambiguous bins.
            if int(row['age'])<3: continue
            c=int(row['gender'])
            if c not in (0,1): continue
            s=next((t for t in targets if counts[t][c]<goals[t]),None)
            if s is None: continue
            im=row['image'].convert('RGB'); im.thumbnail((224,224))
            digest=hashlib.sha256(im.tobytes()).hexdigest()
            if digest in seen: continue
            seen.add(digest)
            im.save(stage/s/f'class_{c}'/f'{counts[s][c]:06d}.jpg',quality=95)
            counts[s][c]+=1
            if sum(sum(counts[t]) for t in targets)%200==0: print(counts,flush=True)
            if all(counts[t]==[goals[t],goals[t]] for t in targets): return
        raise RuntimeError(f'Source exhausted before target counts: {counts}')
    consume('train',['train']); consume('validation',['val','test'])
    (stage/'dataset_info.json').write_text(json.dumps({'source':'HuggingFaceM4/FairFace','config':'0.25','license':'CC BY 4.0','labels':{'class_0':'Male (dataset annotation)','class_1':'Female (dataset annotation)'},'counts':counts,'age_filter':'20+','seed':42,'limitation':'Exact duplicate pixels filtered; subject identities unavailable, so person-disjoint splits cannot be guaranteed.'},indent=2))
    stage.rename(dest); print('Dataset ready:',dest,counts)
if __name__=='__main__': main()

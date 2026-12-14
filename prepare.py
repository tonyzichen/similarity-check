import argparse, json, unicodedata
from pathlib import Path
from collections import Counter
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

REL = ['语义相同','同模板变式','同知识点不同考查','关联知识点','同学科不同知识点']
COLS = ['原题目'] + REL

def key(s):
    return unicodedata.normalize('NFC', str(s)).strip()

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data-dir',default='data/raw'); p.add_argument('--parts',type=int,default=10); p.add_argument('--output',default='data/splits'); p.add_argument('--seed',type=int,default=42); a=p.parse_args()
    files=[Path(a.data_dir)/f'part_{i:04d}_similarity.csv' for i in range(1,a.parts+1)]
    missing=[str(f) for f in files if not f.is_file()]
    if missing: raise FileNotFoundError('Missing files: '+', '.join(missing))
    parent={}; owner={}; candidates=[]; stats=Counter(); file_stats=[]
    def find(x):
        while parent[x]!=x:
            parent[x]=parent[parent[x]]; x=parent[x]
        return x
    def union(x,y):
        x,y=find(x),find(y)
        if x!=y: parent[y]=x
    for f in files:
        df=pd.read_csv(f,encoding='utf-8-sig',dtype=str,keep_default_na=False)
        if not set(COLS)<=set(df.columns): raise ValueError(f'{f}: expected {COLS}')
        file_stats.append({'file':f.name,'rows':len(df),'complete_rows':int(df[COLS].apply(lambda col:col.str.strip().ne('')).all(axis=1).sum())})
        for i,row in enumerate(df[COLS].itertuples(index=False,name=None),1):
            stats['source_rows']+=1; original=key(row[0]); gid=f'{f.stem}:{i}'
            if not original: stats['empty_original']+=1; continue
            parent[gid]=gid
            for s in (original,*[key(v) for v in row[1:]]):
                if not s: continue
                if s in owner: union(gid,owner[s])
                else: owner[s]=gid
            for rel,v in zip(REL,row[1:]):
                b=key(v); label=int(rel=='语义相同')
                if not b: stats['missing_variant']+=1; continue
                candidates.append({'group_id':gid,'text_a':original,'text_b':b,'relation_type':rel,'label':label})
    # All exact text overlaps (even swapped order) belong to the same component.
    pairs={}; conflicts=set()
    for r in candidates:
        pair=tuple(sorted((r['text_a'],r['text_b'])))
        if pair in pairs and pairs[pair]['label']!=r['label']: conflicts.add(pair)
        if r['text_a']==r['text_b'] and r['label']==0: conflicts.add(pair)
        if pair not in pairs: pairs[pair]=r
    stats['candidate_pairs']=len(candidates); stats['conflicting_unique_pairs']=len(conflicts); stats['duplicate_pair_rows']=len(candidates)-len(pairs)
    clean=[]
    for pair,r in pairs.items():
        if pair in conflicts: continue
        r['split_group']=find(r['group_id']); clean.append(r)
    data=pd.DataFrame(clean)
    if data.empty or data['split_group'].nunique()<3: raise ValueError('Insufficient independent groups for split')
    idx_train,idx_rest=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=a.seed).split(data,groups=data.split_group))
    train,rest=data.iloc[idx_train],data.iloc[idx_rest]
    iv,it=next(GroupShuffleSplit(n_splits=1,test_size=.5,random_state=a.seed).split(rest,groups=rest.split_group))
    splits={'train':train,'val':rest.iloc[iv],'test':rest.iloc[it]}
    out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    summary={'files':file_stats,'cleaning':dict(stats),'largest_component_pairs':int(data.groupby('split_group').size().max()),'splits':{}}
    for name,d in splits.items():
        if d.label.nunique()!=2: raise ValueError(f'{name} does not contain both labels; inspect groups')
        d.to_csv(out/f'{name}.csv',index=False,encoding='utf-8-sig')
        summary['splits'][name]={'pairs':len(d),'groups':int(d.split_group.nunique()),'labels':{str(k):int(v) for k,v in d.label.value_counts().items()},'relations':{str(k):int(v) for k,v in d.relation_type.value_counts().items()}}
    for i,x in enumerate(splits.values()):
        for y in list(splits.values())[i+1:]:
            assert not (set(x.text_a)|set(x.text_b)) & (set(y.text_a)|set(y.text_b)), 'Text leakage'
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    print('NOTE: exact text leakage blocked; near-duplicate and semantic label audits still needed.')
if __name__=='__main__': main()

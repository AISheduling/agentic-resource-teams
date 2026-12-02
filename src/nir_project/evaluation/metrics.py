from collections import Counter
import json
from nir_project.extraction.normalization import clean, normalize_unit

def key(r,strict=False):
    w=r['work']; v=r['resource']; k=(clean(w['name']),r['relation'],clean(v['name']))
    if strict: k+=(json.dumps([w['quantity'],normalize_unit(w['unit']),w['attributes'],{x:(normalize_unit(v[x]) if x in ('unit','per_unit') else v[x]) for x in ('grade','count','quantity','unit','per_quantity','per_unit')},r['conditions'],r['variant_id'] is not None],sort_keys=True,ensure_ascii=False),)
    return k

def score(gold,pred,strict=False):
    tp=fp=fn=0
    for fid,rels in gold.items():
        g=Counter(key(r,strict) for r in rels); p=Counter(key(r,strict) for r in pred[fid]); tp+=sum((g&p).values()); fp+=sum((p-g).values()); fn+=sum((g-p).values())
    return dict(tp=tp,fp=fp,fn=fn,precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None)

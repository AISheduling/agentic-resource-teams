import argparse,json
from pathlib import Path
from nir_project.evaluation.metrics import score
from nir_project.extraction.schema import validate, validate_fragment

def load(path):
    rows=[json.loads(l) for l in Path(path).read_text(encoding='utf-8').splitlines() if l.strip()]; d={r['fragment_id']:r for r in rows}
    if len(d)!=len(rows): raise ValueError('duplicate fragment IDs')
    return d

def main():
    p=argparse.ArgumentParser(); p.add_argument('gold'); p.add_argument('predictions'); a=p.parse_args(); g=load(a.gold); pred=load(a.predictions)
    if g.keys()!=pred.keys(): raise ValueError('fragment IDs differ')
    errors=[]
    for k in g:
        validate_fragment(g[k])
        try: validate(pred[k]['relations'],g[k]['text'])
        except (ValueError, KeyError, TypeError):
            errors.append(k); pred[k]['relations']=[]
    print('invalid_or_failed',len(errors),errors)
    for strict in (False,True): print('strict' if strict else 'basic',score({k:r['relations'] for k,r in g.items()},{k:r['relations'] for k,r in pred.items()},strict))
if __name__=='__main__': main()

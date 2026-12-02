"""Partial lexical baseline, explicit crew counts only."""
import argparse,json,re
from pathlib import Path
from nir_project.extraction.normalization import load_dictionary
from nir_project.extraction.schema import validate

def extract(row):
    text=row['text']; context=row.get('context') or ''; work=None
    for s in (context,text):
        m=re.search(r'кладк[ауи]\s+[^.;:\n]+?(?:стен|перегородок)',s,re.I)
        if m:
            work=re.sub(r'^кладк[ауи]', 'кладка',m.group().lower()); break
    if not work or not re.search(r'исполнител|состав|звено|бригада',text,re.I): return []
    result=[]
    for name,aliases in load_dictionary('construction')['resources']['labor'].items():
        pattern=r'(?<!\w)(?:'+ '|'.join(map(re.escape,[name,*aliases]))+r')\s+(\d+)\s*разряда\s*(?:\([^)]*\)\s*)?[-—–]\s*(\d+)'
        groups={}
        for m in re.finditer(pattern,text,re.I): groups.setdefault(int(m[1]),[]).append(m)
        for g,ms in groups.items():
            result.append(dict(work=dict(name=work,attributes={}),relation='requires_labor',resource=dict(name=name,type='labor',grade=g,count=sum(int(m[2]) for m in ms),quantity=None,unit=None,per_quantity=None,per_unit=None),quote=text[ms[0].start():ms[-1].end()],conditions=None,variant_id=None))
    return validate(result,text)
def main():
    p=argparse.ArgumentParser(); p.add_argument('--input',required=True); p.add_argument('--output',required=True); a=p.parse_args(); out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('w',encoding='utf-8') as f:
        for line in Path(a.input).read_text(encoding='utf-8').splitlines():
            if line.strip():
                r=json.loads(line); f.write(json.dumps(dict(fragment_id=r['fragment_id'],relations=extract(r)),ensure_ascii=False)+'\n')
if __name__=='__main__': main()

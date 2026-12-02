"""Classical lexical baseline. Conservative rules; no model or gold access."""
import argparse,json,re
from pathlib import Path
from nir_project.extraction.normalization import load_dictionary,normalize_unit,parse_number
from nir_project.extraction.schema import validate

def extract(row):
    text=row['text']; context=row.get('context') or ''; work=None
    for s in (context,text):
        m=re.search(r'кладк[ауи]\s+[^.;:\n]+?(?:стен|перегородок)',s,re.I)
        if m: work=re.sub(r'^кладк[ауи]', 'кладка',m.group().lower()); break
    if not work:
        m=re.search(r'возведению\s+(внутренних стен из кирпича)',text,re.I)
        if m: work='кладка внутренних кирпичных стен'
    if not work: return []
    attrs={}; m=re.search(r'толщиной\s+(\d+(?:,\d+)?)\s*(мм|см)',context+' '+text,re.I)
    if m: attrs['thickness_mm']=parse_number(m[1])*(10 if m[2]=='см' else 1)
    base=re.search(r'(?:на|измеритель)\s*(\d+)?\s*(м[23²³])',text,re.I)
    if not base: base=re.search(r'измеритель\s*(\d+)?\s*(м[23²³])',context,re.I)
    q=float(base[1] or 1) if base else None; u=normalize_unit(base[2]) if base else None
    result=[]
    def add(name,typ,quote,grade=None,count=None,quantity=None,unit=None,rate=False):
        relation={'labor':'requires_labor','equipment':'requires_equipment','material':'requires_material','norm':'has_labor_norm'}[typ]
        result.append(dict(work=dict(name=work,quantity=q,unit=u,attributes=attrs.copy()),relation=relation,resource=dict(name=name,type=typ,grade=grade,count=count,quantity=quantity,unit=unit,per_quantity=q if rate else None,per_unit=u if rate else None),quote=quote,conditions=None,variant_id=None))
    if re.search(r'исполнител|состав|звено|бригада|разряда\s*[-—–]\s*\d',text,re.I):
        groups={}
        for m in re.finditer(r'(каменщик|плотник|монтажник-такелажник|стропальщик)\s+(\d+(?:\s*[-–]\s*\d+)?)\s*разряда\s*(?:\([^)]*\)\s*)?(?:[-—–]\s*(\d+))?',text,re.I):
            g=re.sub(r'\s+','',m[2]); g=int(g) if g.isdigit() else g; groups.setdefault((m[1].lower(),g),[]).append(m)
        for (name,g),ms in groups.items(): add(name,'labor',text[ms[0].start():ms[-1].end()],g,sum(int(m[3]) for m in ms) if all(m[3] for m in ms) else None)
    if re.search(r'использу|применя|установить|подготовить|доставля|подач|подают|осуществля',text,re.I) and not re.search(r'это временные устройства',text,re.I):
        seen=set()
        for d in ('masonry','construction'):
            for name,aliases in load_dictionary(d)['resources']['equipment'].items():
                m=re.search(r'(?<!\w)(?:'+'|'.join(map(re.escape,[name,*aliases]))+r')(?!\w)',text,re.I)
                if m and not any(i in seen for i in range(m.start(),m.end())): add(name,'equipment',text); seen.update(range(m.start(),m.end()))
    if re.search(r'расход материалов',text,re.I):
        for m in re.finditer(r'\d\s+([А-Яа-я][^\n]*?)\s+(шт\.|м3|кг)\s+(\d+(?:,\d+)?)(?=\s+\d\s|$)',text):
            name=re.split(r'ГОСТ|По проекту|—',m[1])[0].strip().lower(); add(name,'material',m.group(),quantity=parse_number(m[3]),unit=normalize_unit(m[2]),rate=True)
    m=re.search(r'Затраты труда(?:\s+в)?\s+(?:на\s+\d+\s*м[23]\s+)?чел\.-ч\.?\s*(?:на\s+\d+\s*м[23]\s+)?(\d+(?:,\d+)?)',text,re.I)
    if m: add('затраты труда','norm',m.group(),quantity=parse_number(m[1]),unit='чел.-ч',rate=True)
    return validate(result,text)
def main():
    p=argparse.ArgumentParser(); p.add_argument('--input',required=True); p.add_argument('--output',required=True); a=p.parse_args(); out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('w',encoding='utf-8') as f:
        for line in Path(a.input).read_text(encoding='utf-8').splitlines():
            if line.strip():
                r=json.loads(line); f.write(json.dumps(dict(fragment_id=r['fragment_id'],relations=extract(r)),ensure_ascii=False)+'\n')
if __name__=='__main__': main()

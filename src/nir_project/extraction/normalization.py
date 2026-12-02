import json,re,unicodedata
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
def load_dictionary(name):
    return json.loads((ROOT/'configs/dictionaries'/f'{name}.json').read_text(encoding='utf-8'))
def clean(s):
    return ' '.join(unicodedata.normalize('NFKC',s).casefold().split())
def normalize_unit(s):
    if s is None: return None
    for canonical, aliases in load_dictionary('general')['units'].items():
        if clean(s) in {clean(x) for x in [canonical,*aliases]}: return canonical
    return s
def parse_number(s):
    return float(s.replace(',','.'))
def normalize_rate(quantity,unit,per_quantity,per_unit):
    unit=normalize_unit(unit); per_unit=normalize_unit(per_unit)
    if quantity is None: return quantity,unit,per_quantity,per_unit
    if unit=='1000 шт': quantity*=1000; unit='шт.'
    if per_quantity is not None: quantity/=per_quantity; per_quantity=1
    return quantity,unit,per_quantity,per_unit

"""Structural validation for extraction records (no model required)."""
import math
import re

TYPES = {'requires_labor':'labor','requires_equipment':'equipment','requires_material':'material','has_labor_norm':'norm'}
FIELDS = {'name','type','grade','count','quantity','unit','per_quantity','per_unit'}

def require(ok, message):
    if not ok:
        raise ValueError(message)

def string(v):
    return isinstance(v, str) and bool(v.strip())

def positive(v):
    return type(v) in (int,float) and math.isfinite(v) and v > 0

def grade(v):
    return (type(v) is int and v > 0) or (string(v) and bool(re.fullmatch(r'[1-9]\d*[–-][1-9]\d*',v)) and int(re.split('[–-]',v)[0]) <= int(re.split('[–-]',v)[1]))

def validate(relations, text):
    require(isinstance(text,str), 'invalid text')
    require(isinstance(relations,list), 'relations must be a list')
    for r in relations:
        require(isinstance(r,dict) and isinstance(r.get('relation'),str) and r['relation'] in TYPES, 'invalid relation')
        w,v = r.get('work'),r.get('resource')
        require(isinstance(w,dict) and string(w.get('name')) and isinstance(w.get('attributes'),dict), 'invalid work')
        a=w['attributes']
        for k in ('thickness_mm','volume','area','length','height_mm'):
            if k in a: require(a[k] is None or positive(a[k]), 'invalid '+k)
        for k in ('reinforced','openings'):
            if k in a: require(a[k] is None or type(a[k]) is bool, 'invalid '+k)
        require(isinstance(v,dict) and FIELDS <= v.keys() and v['type']==TYPES[r['relation']] and string(v['name']), 'invalid resource')
        require(v['grade'] is None or (v['type']=='labor' and grade(v['grade'])), 'invalid grade')
        require(v['count'] is None or (type(v['count']) is int and v['count']>0), 'invalid count')
        for k in ('quantity','per_quantity'):
            require(v[k] is None or positive(v[k]), 'invalid '+k)
        for k in ('unit','per_unit'):
            require(v[k] is None or string(v[k]), 'invalid '+k)
        require((v['per_quantity'] is None)==(v['per_unit'] is None), 'incomplete denominator')
        require(v['quantity'] is None or v['unit'] is not None, 'missing quantity unit')
        require(v['per_quantity'] is None or v['quantity'] is not None, 'denominator without quantity')
        require(string(r.get('quote')) and r['quote'] in text, 'quote not in text')
        for k in ('conditions','variant_id'):
            require(k in r and (r[k] is None or string(r[k])), 'invalid '+k)
    return relations

def validate_fragment(row):
    require(isinstance(row,dict), 'invalid fragment')
    for k in ('fragment_id','doc_id','text'):
        require(string(row.get(k)), 'invalid '+k)
    require(type(row.get('page')) is int and row['page']>0, 'invalid page')
    require(row.get('context') is None or isinstance(row['context'],str), 'invalid context')
    return validate(row.get('relations'),row['text'])

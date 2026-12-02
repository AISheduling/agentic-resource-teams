import json,unittest
from pathlib import Path
from nir_project.extraction.normalization import normalize_unit,normalize_rate,parse_number
from nir_project.extraction.schema import validate_fragment
from nir_project.baselines.local_nlp import extract
ROOT=Path(__file__).resolve().parents[1]
class PreparationTests(unittest.TestCase):
    def test_units(self): self.assertEqual(normalize_unit('куб. м'),'м³')
    def test_rate(self): self.assertEqual(normalize_rate(121,'чел-ч',100,'м2'),(1.21,'чел.-ч',1,'м²'))
    def test_thousands(self): self.assertEqual(normalize_rate(.38,'тыс. шт.',1,'м3'),(380,'шт.',1,'м³'))
    def test_decimal(self): self.assertEqual(parse_number('2,86'),2.86)
    def test_split(self):
        a,b=[[json.loads(l) for l in (ROOT/f'data/annotations/{s}.jsonl').read_text(encoding='utf-8').splitlines()] for s in ('dev','test')]
        self.assertFalse({r['doc_id'] for r in a}&{r['doc_id'] for r in b})
        for r in a+b: validate_fragment(r)
    def test_local_synthetic(self):
        r={'context':'Кладка внутренних стен','text':'Исполнитель: каменщик 4 разряда — 1 чел.'}
        self.assertEqual(extract(r)[0]['resource']['grade'],4)

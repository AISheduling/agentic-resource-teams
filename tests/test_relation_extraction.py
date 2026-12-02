import copy
import json
import unittest
from pathlib import Path
from nir_project.extraction.schema import validate_fragment
from nir_project.evaluation.metrics import score

ROOT = Path(__file__).resolve().parents[1]

class ExtractionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = [json.loads(line) for line in (ROOT / 'data/annotations/dev.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]

    def test_gold_valid(self):
        for row in self.rows:
            validate_fragment(row)

    def test_negative_count(self):
        row = copy.deepcopy(next(r for r in self.rows if r['relations']))
        row['relations'][0]['resource']['count'] = -1
        with self.assertRaises(ValueError):
            validate_fragment(row)

    def test_invalid_quote(self):
        row = copy.deepcopy(next(r for r in self.rows if r['relations']))
        row['relations'][0]['quote'] = 'NONEXISTENT_QUOTE_123'
        with self.assertRaises(ValueError):
            validate_fragment(row)

    def test_self_comparison(self):
        gold = {r['fragment_id']: r['relations'] for r in self.rows}
        for strict in (False, True):
            self.assertEqual(score(gold, gold, strict)['f1'], 1.0)

    def test_missing_relations(self):
        gold = {r['fragment_id']: r['relations'] for r in self.rows}
        result = score(gold, {k: [] for k in gold}, True)
        self.assertEqual(result['fn'], sum(map(len, gold.values())))
        self.assertEqual(result['tp'], 0)

"""Regression checks independent of the saved output files."""
import json
import unittest
from decimal import Decimal as D

import reproduce


class AuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.summary = json.loads(reproduce.calculate()['summary.json'])

    def test_flow(self):
        keys = ['records', 'missing_abstracts', 'sql_hits', 'eligible', 'pairs', 'focal_studies']
        self.assertEqual([self.summary[k] for k in keys], [10440, 16, 98, 13, 26, 9])

    def test_coverage(self):
        for key, result in [('primary', '0/9'), ('spider_first', '1/9'), ('matched_bird', '0/5'),
                            ('matched_spider', '1/5'), ('broad_including_exact_match', '1/9')]:
            self.assertEqual(self.summary[key], result)

    def test_enumeration(self):
        self.assertEqual(self.summary['selections'], 2304)
        self.assertEqual(self.summary['frequency'], {'0/9':960, '1/9':960, '0/8':192, '1/8':192})
        self.assertEqual(self.summary['upper_bound'], '1/8')

    def test_paired_suite(self):
        self.assertEqual(self.summary['paired_suite_checks'],
                         [dict(study='ReEx-SQL', split='Spider dev', ex_gap_pp='3.0', ts_gap_pp='2.1')])

    def test_denominator(self):
        # Artificial rows for testing only.
        def pair(score, metric):
            return dict(rl_ex=score, sft_ex='50', second_metric=metric)
        rows = [pair('50', 'TS'), pair('49', 'TS'), pair('51', 'NR'), pair('55', 'EM')]
        self.assertEqual(reproduce.coverage(rows), (0, 2))
        self.assertEqual(reproduce.coverage(rows, broad=True), (1, 2))
        self.assertEqual(reproduce.fraction(reproduce.coverage(rows[:2])), 'undefined')

    def test_ada_sql(self):
        cold = next(r for r in reproduce.read('pairs') if r['study'] == 'Ada-SQL')
        base = next(r for r in reproduce.read('sensitivity') if r['study'] == 'Ada-SQL')
        self.assertEqual(reproduce.difference(cold), D('5.41'))
        self.assertEqual(D(base['candidate']) - D(base['baseline']), D('0.13'))


if __name__ == '__main__':
    unittest.main()

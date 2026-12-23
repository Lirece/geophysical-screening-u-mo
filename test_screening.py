"""Synthetic regression tests. Run from screening with python -m unittest -v."""
import runtime
import csv
from fractions import Fraction
import os
from pathlib import Path
import random
import tempfile
import unittest

import ordering
import numpy as np

HERE = Path(__file__).resolve().parent
FILE = HERE / 'SIMULATED.csv'
os.environ.update(MEASUREMENTS=str(FILE), OUTPUT_DIR='unused', SCREEN_ALL='1', SCREEN_CHOICES='')
import data


class Demo(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / 'input.csv'
        with FILE.open(encoding='utf-8-sig', newline='') as stream:
            self.rows = list(csv.reader(stream))

    def load(self):
        with self.path.open('w', encoding='utf-8-sig', newline='') as out:
            csv.writer(out, quoting=csv.QUOTE_ALL).writerows(self.rows)
        return data.load_parents(self.path)

    def test_splits(self):
        data.preflight()
        self.assertEqual((len(self.rows)-1, data.N, len(data.FOLDS), sum(map(len, data.INNER))),
                         (110, 100, 35, 490))
        for sc in data.units:
            tested = []
            for k, (scheme, held, tr, te) in enumerate(data.FOLDS):
                if sc != scheme:
                    continue
                tested.extend(te)
                labels = data.D[sc].to_numpy()
                self.assertFalse(set(data.G[tr]) & set(data.G[te]))
                bins = [[] for _ in range(4 if sc == 'Coalfield' else 3)]
                for u in sorted(set(labels[tr]), key=lambda u: (-sum(labels[tr] == u), -int(u))):
                    min(bins, key=lambda g: sum(v in g for v in labels[tr])).append(u)
                ref = [([i for i in tr if labels[i] not in g], [i for i in tr if labels[i] == v])
                       for g in bins for v in sorted(g)]
                self.assertEqual(ref, [(a.tolist(), b.tolist()) for a, b in data.INNER[k]])
            self.assertEqual(sorted(tested), list(range(data.N)))

    def test_quotas(self):
        rng = random.Random(42)
        sizes = [[1], [2, 2], [1, 17, 2], [1, 1, 1]]
        sizes.extend([[rng.randint(1, 80) for _ in range(rng.randint(1, 12))] for _ in range(1000)])
        for counts in sizes:
            for pct in data.BUD:
                n = sum(counts)
                q = ordering.budget_count(n, pct)
                self.assertTrue(100*(q-1) < n*pct <= 100*q)
                a = [Fraction(c*q, n) for c in counts]
                expected = list(map(int, a))
                for _ in range(q - sum(expected)):
                    best = max(range(len(a)), key=lambda i: a[i]-expected[i])
                    expected[best] += 1
                got = ordering.weights(list(map(range, counts)), q)
                self.assertEqual(expected, got.tolist())
        self.assertEqual([0, 4, 0], ordering.weights([range(1), range(17), range(2)], 4).tolist())
        self.assertEqual([2, 1], ordering.ranking(np.array([1., 1.]), [9, 4]).tolist())

    def test_labels_and_replicates(self):
        for row in self.rows[1:]:
            row[7] = '01' if row[7] == 'Coal' else '1'
            row[0] = 'NA' if row[1] == '0' else 'sample' + row[1]
        self.rows[1:] = self.rows[:0:-1]
        d, _ = self.load()
        self.assertEqual(set(d.Lithology), {'01', '1'})
        self.assertEqual(d.Sample_ID.iloc[0], 'NA')
        np.testing.assert_allclose(d.DEN, data.D.DEN)
        self.assertAlmostEqual(d.DEN.iloc[0], 2.28749)

    def test_malformed(self):
        for i, j, value in [(0, 2, 'U'), (0, 0, ''), (4, 0, ' '), (5, 7, ' A'),
                            (3, 7, 'B '), (1, 8, 'Inf'), (1, 9, 'NA'), (1, 10, 'NaN'),
                            (1, 14, '1\0'), (1, 15, ''), (1, 1, '0.0'), (2, 7, 'Other')]:
            with self.subTest(i=i, j=j, value=value):
                old = self.rows[i][j]
                self.rows[i][j] = value
                with self.assertRaises(ValueError):
                    self.load()
                self.rows[i][j] = old
        self.rows[3].pop()
        with self.assertRaises(ValueError):
            self.load()

    def test_atomic_failure(self):
        class Parser:
            def error(self, message):
                raise ValueError(message)
        with self.assertRaises(ValueError):
            with runtime.staging(self.path, Parser()) as temp:
                (temp / 'partial').write_text('partial')
                raise ValueError('test')
        self.assertFalse(list(self.path.parent.iterdir()))
        self.path.mkdir()
        with self.assertRaises(ValueError):
            with runtime.staging(self.path, Parser()):
                self.fail()
        self.assertTrue(self.path.is_dir())


if __name__ == '__main__':
    unittest.main()
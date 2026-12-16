import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_main as runtime


class MetricTests(unittest.TestCase):
    def test_mask_and_weighting(self):
        args = SimpleNamespace(metric_aggregation='battery', model='CPMLP', dataset='CALB', seed=42, split_seed=2021, split_json_path='fold.json')
        if runtime.TASK == 'lifetime':
            pred = np.array([115., 140., 200.])
            truth = np.array([100., 100., 200.])
            mask = np.ones(3)
            args.metric_aggregation = 'sample'
            _, metrics = runtime.rows_and_metrics(pred, truth, mask, ['a', 'a', 'b'], [5, 6, 5], args)
            self.assertAlmostEqual(metrics['MAPE'], (0.15 + 0.4) / 3)
            self.assertAlmostEqual(metrics['Acc15'], 2 / 3)
            self.assertAlmostEqual(metrics['RMSE'], math.sqrt((225 + 1600) / 3))
        else:
            pred = np.array([[2., 999.], [1., 999.], [4., 4.]])
            truth = np.array([[1., 1.], [1., 1.], [2., 2.]])
            mask = np.array([[1, 0], [1, 0], [1, 0]])
            _, metrics = runtime.rows_and_metrics(pred, truth, mask, ['a', 'a', 'b'], [5, 6, 5], args)
            self.assertAlmostEqual(metrics['MAPE'], 75.)
            self.assertAlmostEqual(metrics['MAE'], 1.25)
            self.assertAlmostEqual(metrics['RMSE'], 1.5)
            args.metric_aggregation = 'point'
            _, metrics = runtime.rows_and_metrics(pred, truth, mask, ['a', 'a', 'b'], [5, 6, 5], args)
            self.assertAlmostEqual(metrics['MAE'], 1.)
            self.assertAlmostEqual(metrics['RMSE'], math.sqrt(5 / 3))


if __name__ == '__main__':
    unittest.main()

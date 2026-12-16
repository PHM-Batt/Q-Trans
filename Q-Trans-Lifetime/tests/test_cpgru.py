import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_main import DEFAULTS, make_model


class CPGRUTests(unittest.TestCase):
    def test_shared_coordinates_and_identity(self):
        config = dict(DEFAULTS)
        config.update(model='CPGRU', d_model=8, d_ff=16, early_cycle_threshold=6, charge_discharge_length=12, e_layers=1, lstm_layers=1, dropout=0.0)
        baseline = make_model(SimpleNamespace(**config)).eval()
        config['model'] = 'CPGRU+Q-Trans'
        transformed = make_model(SimpleNamespace(**config)).eval()
        missing, unexpected = transformed.load_state_dict(baseline.state_dict(), strict=False)
        self.assertTrue(all(key.startswith('q_trans.') for key in missing))
        self.assertEqual(unexpected, [])
        self.assertEqual(transformed.inter_cycle_GRU.input_size, transformed.inter_cycle_GRU.hidden_size)
        self.assertEqual(transformed.projection.in_features, transformed.q_trans.feature_dim)
        self.assertFalse(hasattr(transformed.q_trans, 'output_coupling'))
        x = torch.randn(2, 6, 3, 12)
        mask = torch.tensor([[1, 1, 1, 1, 1, 1], [1, 1, 1, 0, 0, 0]])
        x = x * mask[:, :, None, None]
        torch.testing.assert_close(baseline(x, mask), transformed(x, mask))


if __name__ == '__main__':
    unittest.main()

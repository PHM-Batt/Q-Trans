import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from layers.qtrans import QTrans


class QTransTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.module = QTrans(4).double()

    def test_identity_and_masked_state(self):
        x = torch.randn(2, 5, 4, dtype=torch.float64)
        mask = torch.tensor([[1, 1, 1, 1, 1], [1, 0, 1, 0, 1]])
        q = self.module.extract_shared_state(x, mask)
        changed = x.clone()
        changed[1, 1] = 1000
        changed[1, 3] = -1000
        torch.testing.assert_close(q, self.module.extract_shared_state(changed, mask))
        torch.testing.assert_close(self.module.input_transform(x, q, mask), x)
        compressed = self.module.extract_shared_state(x[1:2, [0, 2, 4]], torch.ones(1, 3))
        torch.testing.assert_close(q[1:], compressed)

    def test_opposite_phase_decomposition(self):
        x = torch.randn(1, 2, 4, dtype=torch.float64)
        c, d = (x[:, 0] + x[:, 1]) / 2, (x[:, 1] - x[:, 0]) / 2
        phase = self.module.gamma
        expected = phase.cos() * c + phase.sin() * self.module._quarter_turn(d)
        torch.testing.assert_close(self.module.extract_shared_state(x, torch.ones(1, 2)), expected)

    def test_nonzero_coupling_round_trip(self):
        for network in [self.module.coupling.g1, self.module.coupling.g2]:
            torch.nn.init.normal_(network.net[-1].weight, std=0.03)
            torch.nn.init.normal_(network.net[-1].bias, std=0.03)
        x = torch.randn(2, 3, 4, dtype=torch.float64, requires_grad=True)
        mask = torch.ones(2, 3)
        q = self.module.extract_shared_state(x, mask)
        z = self.module.input_transform(x, q, mask)
        torch.testing.assert_close(self.module.output_transform(z, q), x)
        self.module.output_transform(z.square(), q).sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertIsNotNone(self.module.gamma.grad)

    def test_empty_and_single_cycle(self):
        x = torch.randn(1, 3, 4, dtype=torch.float64)
        torch.testing.assert_close(self.module.extract_shared_state(x, torch.zeros(1, 3)), torch.zeros(1, 4, dtype=torch.float64))
        torch.testing.assert_close(self.module.extract_shared_state(x, torch.tensor([[0, 1, 0]])), x[:, 1])


if __name__ == '__main__':
    unittest.main()

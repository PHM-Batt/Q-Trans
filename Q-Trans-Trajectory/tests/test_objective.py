import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_main import forward_batch


class Predictions(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.history = torch.nn.Parameter(torch.zeros(2, 3))
        self.trajectory = torch.nn.Parameter(torch.zeros(2, 4))
        self.rul = torch.nn.Parameter(torch.zeros(2))

    def forward(self, capacity_increment, capacity_mask):
        return self.history, self.trajectory, self.rul


class ObjectiveTests(unittest.TestCase):
    def test_all_supervised_outputs_and_masks(self):
        model = Predictions()
        args = SimpleNamespace(model='IC2ML+Q-Trans', input_mode='capacity_increment', device='cpu')
        history_mask = torch.tensor([[[1.], [1.], [0.]], [[1.], [0.], [0.]]])
        history = torch.tensor([[[1.], [1.], [99.]], [[1.], [99.], [99.]]])
        target_mask = torch.tensor([[0., 1., 1., 0.], [0., 1., 1., 1.]])
        target = torch.where(target_mask.bool(), 1., 99.)
        batch = (torch.zeros(2, 3, 4), history_mask, history, target, target_mask, None, None, None, torch.tensor([100., 200.]), ['a', 'b'])
        _, _, _, loss = forward_batch(model, batch, args)
        self.assertAlmostEqual(loss.item(), 3.25)
        loss.backward()
        for parameter in model.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(parameter.grad.abs().sum().item(), 0.)
        self.assertTrue((model.history.grad[~history_mask.squeeze(-1).bool()] == 0).all())
        self.assertTrue((model.trajectory.grad[~target_mask.bool()] == 0).all())
        model.eval()
        _, _, _, evaluation_loss = forward_batch(model, batch, args)
        self.assertAlmostEqual(evaluation_loss.item(), 1.)


if __name__ == '__main__':
    unittest.main()

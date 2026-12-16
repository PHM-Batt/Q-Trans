import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_main import DEFAULTS, MODELS, TASK, make_model, seed_everything


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='all')
    args_cli = parser.parse_args()
    torch.set_num_threads(2)
    names = MODELS + [m + '+Q-Trans' for m in MODELS] if args_cli.model == 'all' else [args_cli.model]
    for name in names:
        seed_everything(7)
        options = dict(DEFAULTS)
        options.update(model=name, early_cycle_threshold=20, charge_discharge_length=40, seq_len=20, pred_len=128, context=20, horizon=128, d_model=8, d_ff=16, d_ffs=16, d_llm=16, k_dim=8, e_layers=1, e_layers2=1, d_layers=1, n_heads=2, num_slots=8, num_query=2, kernel_size=10, stride=10, batch_size=2, dropout=0.0, device='cpu')
        args = SimpleNamespace(**options)
        model = make_model(args)
        x = torch.randn(2, 20, 3, 40)
        mask = torch.ones(2, 20)
        mask[1, 15:] = 0
        x = x * mask[:, :, None, None]
        if TASK == 'lifetime':
            kwargs = dict(cycle_curve_data=x, curve_attn_mask=mask)
        elif name.startswith('IC2ML'):
            kwargs = dict(capacity_increment=torch.rand(2, 20, 20), capacity_mask=mask[:, :, None])
        else:
            kwargs = dict(cycle_curve_data=x, curve_attn_mask=mask, soh_input=torch.rand(2, 20, 1), aging_condition_embedding=torch.rand(2, 1, 16), soc_input=torch.rand(2, 20, 40), cycle_level_features=torch.rand(2, 20, 2), soh_trajectory=torch.rand(2, 128), trajectory_mask=torch.ones(2, 128), life_labels=torch.ones(2))
        model.train()
        output = model(**kwargs)
        if isinstance(output, tuple):
            prediction = output[1] if name.startswith('IC2ML') else output[0]
        else:
            prediction = output
        target_shape = (2, 1) if TASK == 'lifetime' else (2, 128)
        if tuple(prediction.shape) != target_shape or not torch.isfinite(prediction).all():
            raise AssertionError((name, prediction.shape))
        prediction.square().mean().backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        if not grads or not all(torch.isfinite(g).all() for g in grads):
            raise AssertionError(name + ': invalid gradients')
        model.eval()
        with torch.no_grad():
            result = model(**kwargs)
            result = result[1] if name.startswith('IC2ML') else result
            if tuple(result.shape) != target_shape or not torch.isfinite(result).all():
                raise AssertionError(name + ': invalid evaluation output')
        print(json.dumps(dict(model=name, shape=target_shape, forward='passed', backward='passed', evaluation='passed')), flush=True)


if __name__ == '__main__':
    main()

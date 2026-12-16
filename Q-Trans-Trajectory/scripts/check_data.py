import json
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run_main as runtime


def main():
    args = runtime.read_args()
    os.chdir(ROOT)
    train = runtime.load_data(args, 'train')
    split = runtime.validate_split(train, args)
    report = {}
    for flag in ['train', 'val', 'test']:
        data = train if flag == 'train' else runtime.load_data(args, flag, train.label_scaler, getattr(train, 'life_class_scaler', None))
        batch = next(iter(runtime.make_loader(data, args)))
        items = batch.items() if isinstance(batch, dict) else enumerate(batch)
        shapes = {}
        for key, value in items:
            if isinstance(value, torch.Tensor):
                if not torch.isfinite(value).all():
                    raise ValueError('Non-finite input in ' + flag + ': ' + str(key))
                shapes[str(key)] = list(value.shape)
        report[flag] = dict(batteries=len(split[flag]), samples=len(data), first_batch_shapes=shapes)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()

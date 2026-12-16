import argparse
import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run_main as runtime


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True)
    parser.add_argument('--aggregation', choices=['sample', 'battery', 'point'])
    parser.add_argument('--output')
    args = parser.parse_args()
    folder = Path(args.run)
    metadata = json.loads((folder / 'metrics.json').read_text())
    if metadata['task'] != runtime.TASK:
        raise ValueError('Use the script from the matching task package.')
    settings = SimpleNamespace(model=metadata['model'], dataset=metadata['dataset'], seed=metadata['seed'], split_seed=metadata['split_seed'], split_json_path=metadata['split'], metric_aggregation=args.aggregation or metadata['aggregation'])
    if runtime.TASK == 'lifetime':
        with (folder / 'predictions.csv').open() as f:
            rows = list(csv.DictReader(f))
        pred = np.asarray([float(r['y_pred']) for r in rows])
        truth = np.asarray([float(r['y_true']) for r in rows])
        mask = np.ones_like(truth)
        names = [r['battery'] for r in rows]
        prefixes = [int(r['observed_cycles']) for r in rows]
    else:
        with np.load(folder / 'trajectories.npz', allow_pickle=False) as data:
            pred, truth, mask, names, prefixes = [data[k] for k in ['prediction', 'target', 'valid_mask', 'battery', 'observed_cycles']]
    _, metrics = runtime.rows_and_metrics(pred, truth, mask, names, prefixes, settings)
    text = json.dumps(metrics, indent=2) + '\n'
    if args.output:
        Path(args.output).write_text(text)
    print(text)


if __name__ == '__main__':
    main()

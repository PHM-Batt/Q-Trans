import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--ddof', type=int, choices=[0, 1], default=1)
    parser.add_argument('--pool-splits', action='store_true')
    args = parser.parse_args()
    grouped, cells, identities = defaultdict(list), defaultdict(list), set()
    for path in sorted(Path(args.runs).rglob('metrics.json')):
        result = json.loads(path.read_text())
        identity = (result['task'], result['model'], result['dataset'], result['aggregation'], result['split'], result['seed'])
        if identity in identities:
            raise ValueError('Duplicate run; evaluate exports must not be mixed with training outputs: ' + str(path))
        identities.add(identity)
        key = identity[:4] + (() if args.pool_splits else (result['split'],))
        grouped[key].append(result)
        csv_path = path.parent / 'predictions.csv'
        if result['task'] == 'lifetime' and csv_path.exists():
            for row in csv.DictReader(csv_path.open()):
                cell_key = key + (row['battery'], int(row['observed_cycles']))
                cells[cell_key].append((float(row['y_true']), float(row['y_pred'])))
    if not grouped:
        raise ValueError('No metrics.json files found.')
    summary = []
    for key, runs in grouped.items():
        output = dict(task=key[0], model=key[1], dataset=key[2], aggregation=key[3], split='pooled' if args.pool_splits else key[4], n_runs=len(runs), ddof=args.ddof)
        for metric in ['MAPE', 'MAE', 'RMSE', 'Acc15']:
            if metric not in runs[0]:
                continue
            values = np.array([run[metric] for run in runs])
            output[metric + '_mean'] = float(values.mean())
            output[metric + '_std'] = float(values.std(ddof=args.ddof)) if len(values) > args.ddof else None
        summary.append(output)
    destination = Path(args.output)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    fieldnames = list(dict.fromkeys(k for row in summary for k in row))
    with (destination / 'summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary)
    if cells:
        rows = []
        for key, values in cells.items():
            truths, predictions = np.asarray(values).T
            if not np.allclose(truths, truths[0]):
                raise ValueError('Inconsistent true life for ' + str(key))
            rows.append(dict(task=key[0], model=key[1], dataset=key[2], aggregation=key[3], split='pooled' if args.pool_splits else key[4], battery=key[-2], observed_cycles=key[-1], true_life=float(truths[0]), predicted_mean=float(predictions.mean()), predicted_std=float(predictions.std(ddof=args.ddof)) if len(predictions) > args.ddof else None, n_runs=len(values)))
        with (destination / 'per_battery.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()

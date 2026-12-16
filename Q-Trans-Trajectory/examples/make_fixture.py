import argparse
import json
import pickle
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='./synthetic_data')
    args = parser.parse_args()
    root = Path(args.output)
    if (root / 'split.json').exists():
        raise FileExistsError('Choose a new output directory.')
    for name in ['CALB', 'Life labels', 'processed_SOH/CALB']:
        (root / name).mkdir(parents=True, exist_ok=True)
    files, labels, embeddings = [], {}, {}
    rng = np.random.default_rng(17)
    for i in range(7):
        name = f'CALB_25_example{i:02d}.pkl'
        files.append(name)
        life = 110 + 2 * i
        labels[name] = life
        embeddings[name] = rng.normal(size=16).astype(np.float32)
        cycles = []
        for j in range(20):
            capacity = 1.0 - 0.0005 * j - 0.001 * i
            steps = 24
            charge = np.linspace(0, capacity, steps)
            zero = np.zeros(steps)
            cycles.append(dict(current_in_A=np.r_[-np.ones(steps), np.ones(steps)], voltage_in_V=np.r_[np.linspace(4.2, 3, steps), np.linspace(3, 4.2, steps)], charge_capacity_in_Ah=np.r_[zero, charge], discharge_capacity_in_Ah=np.r_[charge, np.full(steps, capacity)], time_in_s=np.arange(steps * 2) * 60.0))
        with (root / 'CALB' / name).open('wb') as f:
            pickle.dump(dict(nominal_capacity_in_Ah=1.0, SOC_interval=[0, 1], cycle_data=cycles), f)
        with (root / 'processed_SOH/CALB' / name).open('wb') as f:
            pickle.dump(dict(SOH=np.linspace(1.0, 0.9, life)), f)
    (root / 'Life labels/CALB_labels.json').write_text(json.dumps(labels, indent=2))
    with (root / 'condition_embeddings.pkl').open('wb') as f:
        pickle.dump(embeddings, f)
    split = dict(train=files[:3], val=files[3:5], test=files[5:])
    (root / 'split.json').write_text(json.dumps(split, indent=2))
    print('Synthetic pipeline fixture:', root.resolve())


if __name__ == '__main__':
    main()

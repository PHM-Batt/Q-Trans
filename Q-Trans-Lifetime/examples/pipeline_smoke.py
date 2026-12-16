import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--all-models', action='store_true')
    parser.add_argument('--models', nargs='+')
    args = parser.parse_args()
    destination = Path(args.output).resolve()
    if destination.exists():
        raise FileExistsError('Choose a new output directory.')
    destination.mkdir(parents=True)
    os.chdir(ROOT)
    import run_main as runtime
    data = destination / 'data'
    subprocess.run([sys.executable, 'examples/make_fixture.py', '--output', str(data)], check=True)
    models = args.models or (runtime.MODELS + [m + '+Q-Trans' for m in runtime.MODELS] if args.all_models else ['CPMLP', 'CPMLP+Q-Trans'])
    common = ['--dataset', 'CALB', '--root-path', str(data), '--processed-SOH-path', str(data / 'processed_SOH'), '--split-json-path', str(data / 'split.json'), '--prompt-embeddings-path', str(data / 'condition_embeddings.pkl'), '--cache-root', str(destination / 'cache'), '--device', 'cpu', '--early-cycle-threshold', '20', '--charge-discharge-length', '40', '--seq-len', '5' if runtime.TASK == 'lifetime' else '20', '--pred-len', '128', '--d-model', '8', '--d-ff', '16', '--d-ffs', '16', '--d-llm', '16', '--k-dim', '8', '--e-layers', '1', '--e-layers2', '1', '--d-layers', '1', '--n-heads', '2', '--num-slots', '8', '--num-query', '2', '--kernel-size', '10', '--stride', '10', '--batch-size', '2', '--train-epochs', '1', '--least-epochs', '1']
    for model in models:
        for seed in [42, 2021]:
            output = destination / 'runs' / model.replace('+', '_') / str(seed)
            subprocess.run([sys.executable, 'run_main.py', '--model', model, '--seed', str(seed), '--output', str(output)] + common, check=True)
            evaluation = destination / 'evaluation' / model.replace('+', '_') / str(seed)
            subprocess.run([sys.executable, 'run_main.py', '--mode', 'evaluate', '--checkpoint', str(output / 'checkpoint.pt'), '--output', str(evaluation), '--device', 'cpu'], check=True)
            trained = json.loads((output / 'metrics.json').read_text())
            restored = json.loads((evaluation / 'metrics.json').read_text())
            assert trained == restored, (model, seed, trained, restored)
    subprocess.run([sys.executable, 'scripts/summarize.py', '--runs', str(destination / 'runs'), '--output', str(destination / 'summary')], check=True)
    print('Synthetic training, checkpoint restoration, prediction export and aggregation passed.')


if __name__ == '__main__':
    main()

import argparse
import itertools
import json
import shlex
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--models', nargs='+', required=True)
    parser.add_argument('--seeds', nargs='+', type=int, default=[42, 2021, 2024])
    parser.add_argument('--split-seeds', nargs='+', type=int)
    parser.add_argument('--split-files', nargs='+')
    parser.add_argument('--output-root', required=True)
    parser.add_argument('--config', default=str(ROOT / 'configs/paper_protocol.json'))
    parser.add_argument('--dry-run', action='store_true')
    args, remaining = parser.parse_known_args()
    if args.split_seeds and len(args.split_seeds) not in [1, len(args.seeds)]:
        parser.error('Use one fixed split seed or one split seed per training seed.')
    output = Path(args.output_root).resolve()
    commands = []
    for model, index, split_file in itertools.product(args.models, range(len(args.seeds)), args.split_files or ['']):
        seed = args.seeds[index]
        split_seed = args.split_seeds[index if len(args.split_seeds) > 1 else 0] if args.split_seeds else seed
        label = Path(split_file).stem if split_file else 'split' + str(split_seed)
        destination = output / model.replace('+', '_') / label / ('seed' + str(seed))
        command = [sys.executable, str(ROOT / 'run_main.py'), '--config', args.config, '--model', model, '--seed', str(seed), '--split-seed', str(split_seed), '--output', str(destination)]
        if split_file:
            command += ['--split-json-path', str(Path(split_file).resolve())]
        command += remaining
        print(shlex.join(command), flush=True)
        commands.append(command)
        if not args.dry_run:
            subprocess.run(command, check=True)
    if not args.dry_run:
        output.mkdir(parents=True, exist_ok=True)
        (output / 'commands.json').write_text(json.dumps(commands, indent=2) + '\n')


if __name__ == '__main__':
    main()

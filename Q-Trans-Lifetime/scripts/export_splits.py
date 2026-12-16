import argparse
import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    destination = Path(args.output)
    destination.mkdir(parents=True, exist_ok=True)
    if (ROOT / 'data_provider/data_split_recorder.py').exists():
        spec = importlib.util.spec_from_file_location('split_records', ROOT / 'data_provider/data_split_recorder.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        values = vars(module.split_recorder)
        pairs = [(name.removesuffix('_train_files'), {part: values[name.replace('_train_files', '_' + part + '_files')] for part in ['train', 'val', 'test']}) for name in values if name.endswith('_train_files')]
    else:
        pairs = [(p.stem, {k: json.loads(p.read_text())[k] for k in ['train', 'val', 'test']}) for p in (ROOT / 'data_provider/split_json').rglob('*.json')]
    for name, split in pairs:
        for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
            if set(split[a]) & set(split[b]):
                raise ValueError(name + ': overlapping batteries')
        (destination / (name + '.json')).write_text(json.dumps(split, indent=2) + '\n')
    print('Exported', len(pairs), 'fixed splits.')


if __name__ == '__main__':
    main()

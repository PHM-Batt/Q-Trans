import argparse
import csv
import importlib
import json
import math
import os
import platform
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parent
TASK = 'trajectory'
MODELS = ['CPMLP', 'CPGRU', 'CPTransformer'] if TASK == 'lifetime' else ['CPMLP', 'BatteryMFormer', 'IC2ML', 'TimeBridge']
DEFAULTS = dict(model='CPMLP', dataset='CALB', root_path='./dataset', processed_SOH_path='./dataset/processed_SOH', split_json_path='', split_seed=2021, seed=2021, output='./runs/example', device='auto', num_workers=0, batch_size=64, train_epochs=100 if TASK == 'lifetime' else 300, patience=10 if TASK == 'lifetime' else 30, least_epochs=5, learning_rate=0.0001, weight_decay=0.0, early_cycle_threshold=100, charge_discharge_length=300, seq_len=5 if TASK == 'lifetime' else 100, pred_len=5000, d_model=32 if TASK == 'lifetime' else 128, d_ff=64 if TASK == 'lifetime' else 256, d_layers=2, e_layers=2, e_layers2=2, n_heads=4, dropout=0.1, lstm_layers=2, output_num=1, activation='gelu', factor=1, q_gamma_init=1.0, input_mode='current_voltage', data='BatteryLife', weighted_loss=False, cache_root='./.cache', prompt_embeddings_path='', force_reload=False, use_capacity_resample=False, num_segments=3, d_ffs=128, d_llm=1024, k_dim=512, enc_in=3, num_query=8, num_slots=64, top_k=2, temperature=1.0, kernel_size=10, stride=10, cnn_channels=16, lambda_recovery=0.1, lambda_mem=0.1, context=100, horizon=5000, task_name='soh_forecast', metric_aggregation='point' if TASK == 'trajectory' else 'sample', grad_clip=0.0, eval_cycle_min=None, eval_cycle_max=None)

DEFAULTS.update({'d_model': 128, 'd_ff': 256, 'd_ffs': 256, 'd_layers': 1, 'e_layers': 3, 'e_layers2': 3, 'dropout': 0.1, 'n_heads': 4, 'batch_size': 64, 'learning_rate': 0.0001, 'train_epochs': 100, 'patience': 10, 'd_llm': 1024, 'k_dim': 4, 'num_query': 6, 'num_slots': 128, 'top_k': 2, 'temperature': 1.0, 'kernel_size': 10, 'stride': 8, 'cnn_channels': 16, 'lambda_recovery': 0.1, 'lambda_mem': 0.1, 'activation': 'gelu', 'factor': 1})
DEFAULTS.update(train_epochs=300, patience=30)


def read_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config')
    parser.add_argument('--mode', choices=['train', 'evaluate', 'check'], default='train')
    parser.add_argument('--checkpoint')
    for key, value in DEFAULTS.items():
        option = '--' + key.replace('_', '-')
        aliases = [option] if '_' not in key else [option, '--' + key]
        kind = int if key in ['eval_cycle_min', 'eval_cycle_max'] else type(value)
        if isinstance(value, bool):
            parser.add_argument(*aliases, dest=key, action=argparse.BooleanOptionalAction, default=None)
        else:
            parser.add_argument(*aliases, dest=key, type=kind, default=None)
    cli = vars(parser.parse_args())
    config = dict(DEFAULTS)
    if cli['mode'] == 'evaluate':
        if not cli['checkpoint']:
            parser.error('--checkpoint is required.')
        saved = torch.load(cli['checkpoint'], map_location='cpu', weights_only=False)['config']
        config.update({k: v for k, v in saved.items() if k in DEFAULTS})
    if cli['config']:
        supplied = json.loads(Path(cli['config']).read_text(encoding='utf-8'))
        unknown = set(supplied) - set(DEFAULTS) - {'config', 'mode', 'checkpoint', 'task'}
        if unknown:
            parser.error('Unknown configuration keys: ' + ', '.join(sorted(unknown)))
        if supplied.get('task', TASK) != TASK:
            parser.error('Configuration belongs to a different task.')
        config.update({k: v for k, v in supplied.items() if k in DEFAULTS})
    config.update({k: v for k, v in cli.items() if v is not None})
    config['task'] = TASK
    args = SimpleNamespace(**config)
    if args.model not in MODELS + [m + '+Q-Trans' for m in MODELS]:
        parser.error('Unknown model: ' + args.model)
    if args.metric_aggregation not in ['battery', 'sample', 'point']:
        parser.error('metric_aggregation must be battery, sample or point.')
    if args.device == 'auto':
        args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if args.charge_discharge_length % 2 or not 1 <= args.seq_len <= args.early_cycle_threshold:
        parser.error('Use an even charge_discharge_length and 1 <= seq_len <= early_cycle_threshold.')
    if args.weighted_loss:
        parser.error('This runner uses the manuscript MSE objective; weighted_loss is unsupported.')
    if args.mode == 'train' and args.train_epochs < 1:
        parser.error('train_epochs must be positive.')
    if TASK == 'lifetime':
        aliases = {'Li-ion': 'MIX_large', 'Li_ion': 'MIX_large', 'Na-ion': 'NAion', 'NA-ion': 'NAion', 'Zn-ion': 'ZN-coin'}
        args.dataset = aliases.get(args.dataset, args.dataset)
        if args.split_seed in [42, 2024] and args.dataset in ['CALB', 'NAion', 'ZN-coin']:
            args.dataset += str(args.split_seed)
        args.metric_aggregation = 'sample'
    else:
        args.dataset = {'Li-ion': 'Li_ion', 'Na-ion': 'NA-ion', 'Zn-ion': 'ZN-coin'}.get(args.dataset, args.dataset)
        args.context = args.early_cycle_threshold
        args.horizon = args.pred_len
        if args.model.startswith('IC2ML'):
            args.input_mode = 'capacity_increment'
        if not args.split_json_path:
            names = {'Li_ion': 'pure_ood/Liion_split_seed', 'ZN-coin': 'pure_ood/ZNcoin_split_seed'}
            if args.dataset not in names:
                parser.error('CALB and NA-ion require --split-json-path for the held-out condition.')
            args.split_json_path = str(ROOT / 'data_provider/split_json' / (names[args.dataset] + str(args.split_seed) + '.json'))
    if getattr(args, 'checkpoint', None):
        args.checkpoint = str(Path(args.checkpoint).resolve())
    for name in ['root_path', 'processed_SOH_path', 'split_json_path', 'output', 'cache_root', 'prompt_embeddings_path']:
        value = getattr(args, name)
        if value:
            setattr(args, name, str(Path(value).resolve()))
    return args


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def make_model(args):
    module = importlib.import_module('models.' + args.model.replace('+Q-Trans', '_QTrans'))
    model = module.Model(args).float()
    from layers.qtrans import QTrans
    with torch.no_grad():
        for layer in model.modules():
            if isinstance(layer, QTrans):
                layer.gamma.fill_(args.q_gamma_init)
    return model


def load_data(args, flag, scaler=None, life_scaler=None):
    if TASK == 'lifetime':
        from data_provider.data_loader import Dataset_original
        data = Dataset_original(args, flag=flag, label_scaler=scaler, life_class_scaler=life_scaler, eval_cycle_min=args.eval_cycle_min if flag != 'train' else None, eval_cycle_max=args.eval_cycle_max if flag != 'train' else None)
    else:
        from data_provider.data_factory import data_provider_soh
        data, _ = data_provider_soh(args, flag, args.input_mode, scaler)
    if not len(data):
        raise ValueError('No prediction samples in ' + flag)
    return data


def make_loader(data, args, train=False):
    if TASK == 'lifetime':
        collate = None
    else:
        from data_provider.data_loader_soh_optimized import collate_fn_ic2ml, collate_fn_soh
        collate = collate_fn_ic2ml if args.input_mode == 'capacity_increment' else collate_fn_soh
    generator = torch.Generator().manual_seed(args.seed)
    return DataLoader(data, batch_size=args.batch_size, shuffle=train, num_workers=args.num_workers, drop_last=False, collate_fn=collate, generator=generator)


def forward_batch(model, batch, args):
    if TASK == 'lifetime':
        x = batch['cycle_curve_data'].float().to(args.device)
        mask = batch['curve_attn_mask'].float().to(args.device)
        x = x * mask[:, :, None, None]
        target = batch['labels'].float().to(args.device).reshape(-1)
        output = model(x, mask).reshape(-1)
        return output, target, torch.ones_like(target), torch.mean((output - target) ** 2)
    moved = [v.float().to(args.device) if isinstance(v, torch.Tensor) else v for v in batch]
    x, cmask, soh, target, mask, condition, soc, features, life, names = moved
    if args.input_mode == 'capacity_increment':
        history_prediction, output, rul_prediction = model(capacity_increment=x, capacity_mask=cmask)
        auxiliaries = None
    else:
        result = model(cycle_curve_data=x, curve_attn_mask=cmask, soh_input=soh, aging_condition_embedding=condition, soc_input=soc, cycle_level_features=features, soh_trajectory=target if model.training else None, trajectory_mask=mask if model.training else None, life_labels=life if model.training else None)
        output = result[0] if isinstance(result, tuple) else result
        auxiliaries = result if isinstance(result, tuple) else None
    loss = (((output - target) ** 2) * mask).sum() / mask.sum().clamp_min(1)
    if model.training and args.model.startswith('IC2ML'):
        history_mask = cmask.squeeze(-1)
        history_loss = (((history_prediction - soh.squeeze(-1)) ** 2) * history_mask).sum() / history_mask.sum().clamp_min(1)
        rul_loss = torch.mean((rul_prediction.reshape(-1) - life.reshape(-1) / 100.0) ** 2)
        loss = loss + history_loss + 0.5 * rul_loss
    if model.training and args.model.startswith('BatteryMFormer'):
        loss = loss + args.lambda_recovery * auxiliaries[1] + args.lambda_mem * auxiliaries[3]
    return output, target, mask, loss


def rows_and_metrics(pred, truth, mask, names, prefixes, args):
    rows = []
    mape_counts = []
    for i, name in enumerate(names):
        p, t = np.atleast_1d(pred[i]), np.atleast_1d(truth[i])
        keep = np.atleast_1d(mask[i]) > 0
        p, t = p[keep], t[keep]
        if not np.isfinite(p).all() or not np.isfinite(t).all():
            raise ValueError('Non-finite predictions or targets.')
        if TASK == 'lifetime' and (not len(t) or np.any(t <= 0)):
            raise ValueError('Metric computation requires valid positive targets.')
        err = p - t
        valid = t > 0.01 if TASK == 'trajectory' else t > 0
        relative = np.abs(err[valid]) / t[valid]
        mape_counts.append(relative.size)
        mae = float(np.abs(err).mean()) if err.size else 0.0
        mse = float((err ** 2).mean()) if err.size else 0.0
        mape = float(relative.mean() * (100 if TASK == 'trajectory' else 1)) if relative.size else 0.0
        row = dict(battery=name, observed_cycles=int(prefixes[i]), n_valid=int(t.size), MAE=mae, MSE=mse, RMSE=float(np.sqrt((err ** 2).mean())) if err.size else 0.0, MAPE=mape)
        if TASK == 'lifetime':
            row.update(y_true=float(t[0]), y_pred=float(p[0]), Acc15=float((relative <= 0.15).mean()))
        rows.append(row)
    keys = ['MAE', 'MAPE', 'MSE'] + (['Acc15'] if TASK == 'lifetime' else [])
    if args.metric_aggregation == 'battery':
        groups = {}
        for row in rows:
            groups.setdefault(row['battery'], []).append(row)
        values = [{key: np.mean([r[key] for r in rs]) for key in keys} for rs in groups.values()]
        metric = {key: float(np.mean([r[key] for r in values])) for key in keys}
    elif args.metric_aggregation == 'point':
        counts = [r['n_valid'] for r in rows]
        metric = {}
        for key in keys:
            weights = mape_counts if key == 'MAPE' else counts
            metric[key] = float(np.average([r[key] for r in rows], weights=weights)) if any(weights) else 0.0
    else:
        metric = {key: float(np.mean([r[key] for r in rows])) for key in keys}
    metric['RMSE'] = math.sqrt(metric.pop('MSE'))
    metric.update(n_samples=len(rows), n_batteries=len(set(names)), aggregation=args.metric_aggregation, task=TASK, model=args.model, dataset=args.dataset, seed=args.seed, split_seed=args.split_seed, split=Path(args.split_json_path).name if args.split_json_path else args.dataset)
    metric['dataset'] = {'MIX_large': 'Li-ion', 'Li_ion': 'Li-ion', 'NAion': 'Na-ion', 'NAion42': 'Na-ion', 'NAion2024': 'Na-ion', 'NA-ion': 'Na-ion', 'CALB42': 'CALB', 'CALB2024': 'CALB', 'ZN-coin': 'Zn-ion', 'ZN-coin42': 'Zn-ion', 'ZN-coin2024': 'Zn-ion'}.get(args.dataset, args.dataset)
    return rows, metric


def evaluate(model, data, args, destination=None):
    model.eval()
    predictions, targets, masks, names, prefixes = [], [], [], [], []
    with torch.no_grad():
        for batch in make_loader(data, args):
            output, target, mask, _ = forward_batch(model, batch, args)
            predictions.append(output.cpu().numpy())
            targets.append(target.cpu().numpy())
            masks.append(mask.cpu().numpy())
            if TASK == 'lifetime':
                prefixes.extend(batch['curve_attn_mask'].sum(1).int().tolist())
            else:
                names.extend(batch[-1])
                prefixes.extend([int(np.flatnonzero(row > 0)[0]) if np.any(row > 0) else 0 for row in mask.cpu().numpy()])
    pred, truth, mask = [np.concatenate(v) for v in [predictions, targets, masks]]
    if TASK == 'lifetime':
        names = data.sample_files
        pred = data.label_scaler.inverse_transform(pred.reshape(-1, 1)).reshape(-1)
        truth = data.label_scaler.inverse_transform(truth.reshape(-1, 1)).reshape(-1)
    else:
        threshold = 0.9 if args.dataset == 'CALB' else 0.8
        pred = pred * (1 - threshold) + threshold
        truth = truth * (1 - threshold) + threshold
    rows, metrics = rows_and_metrics(pred, truth, mask, names, prefixes, args)
    if destination:
        destination.mkdir(parents=True, exist_ok=True)
        (destination / 'metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')
        with (destination / 'predictions.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        if TASK == 'trajectory':
            np.savez_compressed(destination / 'trajectories.npz', prediction=pred, target=truth, valid_mask=mask, battery=np.asarray(names), observed_cycles=np.asarray(prefixes))
    return metrics


def validate_split(data, args):
    if TASK == 'lifetime':
        split = {k: list(getattr(data, k + '_files')) for k in ['train', 'val', 'test']}
    else:
        split = {k: json.loads(Path(args.split_json_path).read_text())[k] for k in ['train', 'val', 'test']}
    for key, values in split.items():
        if not values or len(values) != len(set(values)):
            raise ValueError('Empty or duplicate battery IDs in ' + key)
    for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
        if set(split[a]) & set(split[b]):
            raise ValueError('Battery overlap between ' + a + ' and ' + b)
    return split


def main():
    args = read_args()
    os.chdir(ROOT)
    seed_everything(args.seed)
    model = make_model(args).to(args.device)
    if args.mode == 'check':
        print(json.dumps(dict(model=args.model, parameters=sum(p.numel() for p in model.parameters()), device=args.device), indent=2))
        return
    out = Path(args.output)
    if args.mode == 'evaluate':
        if not args.checkpoint:
            raise ValueError('--checkpoint is required.')
        checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
        model = make_model(args).to(args.device)
        model.load_state_dict(checkpoint['model'])
        test = load_data(args, 'test', checkpoint['label_scaler'], checkpoint.get('life_class_scaler'))
        print(json.dumps(evaluate(model, test, args, out), indent=2))
        return
    if (out / 'checkpoint.pt').exists():
        raise FileExistsError('Choose a new output directory; a checkpoint already exists.')
    out.mkdir(parents=True, exist_ok=True)
    train = load_data(args, 'train')
    split = validate_split(train, args)
    scaler = train.label_scaler
    life_scaler = getattr(train, 'life_class_scaler', None)
    val = load_data(args, 'val', scaler, life_scaler)
    (out / 'config.json').write_text(json.dumps(vars(args), indent=2) + '\n')
    (out / 'split.json').write_text(json.dumps(split, indent=2) + '\n')
    environment = dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__, device=args.device)
    (out / 'environment.json').write_text(json.dumps(environment, indent=2) + '\n')
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    loader = make_loader(train, args, train=True)
    best, stale, history = float('inf'), 0, []
    for epoch in range(args.train_epochs):
        model.train()
        losses = []
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            _, _, _, loss = forward_batch(model, batch, args)
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite training loss.')
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        metrics = evaluate(model, val, args)
        record = dict(epoch=epoch + 1, train_loss=float(np.mean(losses)), validation=metrics)
        history.append(record)
        print(json.dumps(record), flush=True)
        if metrics['MAPE'] < best:
            best, stale = metrics['MAPE'], 0
            torch.save(dict(model=model.state_dict(), config=vars(args), epoch=epoch + 1, validation=metrics, label_scaler=scaler, life_class_scaler=life_scaler), out / 'checkpoint.pt')
        else:
            stale += 1
        (out / 'history.json').write_text(json.dumps(history, indent=2) + '\n')
        if epoch + 1 >= args.least_epochs and stale >= args.patience:
            break
    checkpoint = torch.load(out / 'checkpoint.pt', map_location=args.device, weights_only=False)
    model.load_state_dict(checkpoint['model'])
    test = load_data(args, 'test', scaler, life_scaler)
    print(json.dumps(evaluate(model, test, args, out), indent=2))


if __name__ == '__main__':
    main()

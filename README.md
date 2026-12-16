# Q-Trans

**A Transform Matters: Q-Trans for Battery Degradation Modeling**

Q-Trans learns cross-cycle degradation evolution under a shared state reference. Mirror-conjugate pairing constructs the state representation `Q`, which conditions paired transformations before and after the backbone.

| Task | Backbones |
| --- | --- |
| Lifetime prediction | CPMLP, CPGRU, CPTransformer |
| Trajectory prediction | CPMLP, BatteryMFormer, IC2ML, TimeBridge |

Append `+Q-Trans` to a backbone name to select its Q-Trans variant. The two packages run independently.

## Quick Start

Use Python 3.12 and PyTorch 2.5.1. Run commands from the root of the corresponding package.

```bash
pip install -r requirements.txt
```

## Running Example

Run the two-cycle example on CPU:

```bash
python examples/running_example.py
```

For cycle embeddings `e_left = (1, 0)` and `e_right = (1, 0.2)`, the shared component `c`, directed change `d`, and state `Q` are

```text
c = (e_left + e_right) / 2 = (1, 0.1)
d = (e_right - e_left) / 2 = (0, 0.1)
J(d) = (-0.1, 0)
Q = cos(theta) c + sin(theta) J(d)
```

`J` rotates a two-dimensional vector by 90 degrees: `J(a, b) = (-b, a)`. With `theta = 0.5`, the state is `Q = (0.829640, 0.087758)`.

The coupling starts as the identity. The example then sets its scale to 2 and shift to `Q[1]`, giving the input transformation `T_Q(x1, x2) = (x1, 2*x2 + Q[1])` and output remapping `T_Q^-1(h1, h2) = (h1, (h2 - Q[1])/2)`. The backbone in this example averages the transformed cycles and adds `(0, 0.2)`. Both transformations use the same `Q`.

| Step | Result |
| --- | --- |
| Input transformation | `(1, 0.087758)`, `(1, 0.487758)` |
| Backbone output | `(1, 0.487758)` |
| Output remapping | `(1, 0.2)` |
| Sum prediction head | `1.2` |

The script prints `c`, `d`, `Q`, the coupling scales and shifts, and the intermediate tensors in the table.

## Data Preparation

Download the processed data from [BatteryLife](https://huggingface.co/datasets/Battery-Life/BatteryLife_Processed) and retain the benchmark filenames and source directories:

```text
dataset/
    CALB/
    NA-ion/
    ZN-coin/
    MATR/
    ...
    Life labels/
    processed_SOH/
```

Lifetime prediction uses the processed curves and `Life labels`. Trajectory prediction additionally uses `processed_SOH/<source>/<battery>.pkl`. The trajectory package includes the condition embeddings in `data_provider/prompt_embeddings/Qwen3_total.pkl`. Use a fixed data snapshot with the packaged splits.

Inputs contain at most 100 valid cycles and 300 points per cycle. Padding is masked. Trajectory targets extend to end of life and are padded to 5,000 positions. The end-of-life threshold is 0.9 for CALB and 0.8 for the other domains.

## Experiments

`configs/paper_protocol.json` contains the common protocol, and `configs/paper_search_space.json` records the manuscript's search ranges. Pass model-specific settings through `--config` or command-line arguments. Each run saves its resolved configuration, split, training history, selected checkpoint and test predictions. Baseline and Q-Trans comparisons use matched configurations, partitions and training seeds.

| Parameter | Lifetime | Trajectory |
| --- | --- | --- |
| Learning rate | `{0.0005, 0.001, 0.005}` | `[0.00002, 0.0002]` |
| Batch size | `{16, 32, 64, 128}` | `{64, 128}` |
| Dropout | `{0, 0.05, 0.1}` | `[0.05, 0.5]` |
| Representation dimension (`d_model`) | `{32, 64, 128, 256}` | `{64, 128, 256}` |

### Lifetime Prediction

Run from `Q-Trans-Lifetime`. The following script trains CPMLP and its Q-Trans variant with the three matched CALB training/partition seeds:

```bash
python scripts/run_experiments.py --models CPMLP CPMLP+Q-Trans --seeds 42 2021 2024 --config configs/paper_protocol.json --dataset CALB --root-path dataset --output-root runs/lifetime
```

Use `--dataset Li-ion`, `Zn-ion`, or `Na-ion` for the other domains. For Li-ion, add `--split-seeds 2021` to keep its fixed partition while varying training seeds. `--seed` controls training randomness; `--split-seed` selects the partition. The fixed battery lists are in `data_provider/data_split_recorder.py`.

### Trajectory Prediction

Run from `Q-Trans-Trajectory`. The following script trains CPMLP and its Q-Trans variant on a CALB held-out condition:

```bash
python scripts/run_experiments.py --models CPMLP CPMLP+Q-Trans --seeds 42 2021 2024 --split-seeds 2021 --split-files data_provider/split_json/loao/CALB_loao_cond396_seed2021.json --config configs/paper_protocol.json --dataset CALB --root-path dataset --processed-SOH-path dataset/processed_SOH --output-root runs/trajectory
```

Replace the model names to run BatteryMFormer, IC2ML or TimeBridge. Training uses at most 300 epochs, patience 30, and validation MAPE for checkpoint selection.

| Domain | Split files under `data_provider/split_json/` |
| --- | --- |
| Li-ion | `pure_ood/Liion_split_seed{42,2021,2024}.json` |
| Zn-ion | `pure_ood/ZNcoin_split_seed{42,2021,2024}.json` |
| CALB | `loao/CALB_loao_cond{396,...,399}_seed2021.json` |
| Na-ion | `loao/NA-ion_loao_cond{400,...,411}_seed2021.json` |

For Li-ion or Zn-ion, set `--dataset` accordingly and omit `--split-files` and `--split-seeds` to match partition seeds to training seeds. For CALB or Na-ion, pass concrete filenames to `--split-files`; multiple files run all specified conditions. Use separate invocations when selected configurations differ by condition.

Add `--dry-run` to print the experiment commands. Data checks and fixed-split export are available through `scripts/check_data.py` and `scripts/export_splits.py`; `--help` lists their arguments.

## Evaluation

### Lifetime

Restore a checkpoint, recompute metrics from its predictions, and summarize repeated runs:

```bash
python run_main.py --mode evaluate --checkpoint runs/lifetime/CPMLP_Q-Trans/split2021/seed2021/checkpoint.pt --output evaluation/lifetime
python scripts/recompute_metrics.py --run runs/lifetime/CPMLP_Q-Trans/split2021/seed2021
python scripts/summarize.py --runs runs/lifetime --output summaries/lifetime --pool-splits --ddof 1
```

### Trajectory

Restore a checkpoint, recompute metrics from its predictions, and summarize repeated runs:

```bash
python run_main.py --mode evaluate --checkpoint runs/trajectory/CPMLP_Q-Trans/CALB_loao_cond396_seed2021/seed2021/checkpoint.pt --output evaluation/trajectory
python scripts/recompute_metrics.py --run runs/trajectory/CPMLP_Q-Trans/CALB_loao_cond396_seed2021/seed2021
python scripts/summarize.py --runs runs/trajectory --output summaries/trajectory --ddof 1
```


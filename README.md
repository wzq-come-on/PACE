# PACE

PACE combines candidate scores from two frozen entity predictors. It aligns
their scores per query, summarizes the paired score distribution and local
ranking geometry, and learns a bounded structural fusion weight. Both
predictors retain their original parameters.

## Method

The global branch averages 64 random Fourier features at bandwidths 0.5, 1,
2 and 4. A fixed seed of 20261202 generates the shared frequencies and phases.
The local branch retains the anchor winner, three Top-15 lists, and up to two
boundary witnesses. Each token contains the structural score, semantic score,
anchor score gap and gap slope. The cache allocates 48 slots and masks
duplicates and unused positions.

The two branches produce a 64-dimensional learned profile. The controller
uses layers of widths 64, 16 and 1, with a ReLU between the affine layers.
Its structural weight is `alpha0 + radius * tanh(controller(profile))`.
The encoder has 16,000 trainable parameters and the controller has 1,057.
The selected weight applies to every candidate in the query.

Training uses a shared negative for both predictors. For each training query,
it selects the highest-scoring legal non-target entity under the fixed anchor
fusion, breaking score ties by candidate index. The anchor and negatives stay
fixed during a fit. The loss combines a pairwise softplus ranking term with
a squared penalty on deviation from the anchor.

## Files

| File | Purpose |
| --- | --- |
| `profiling.py` | Fixed Fourier features, local candidate selection and profile encoder |
| `pace.py` | Query alignment, bounded controller, negatives, fusion and inference |
| `selection.py` | Training-query anchor selection and ranking metrics |
| `data.py` | Score and query-contract loading |
| `train.py` | Joint encoder/controller training and filtered evaluation |
| `experts/` | Frozen K-ON and LBMKGC score exporters and contract builder |
| `configs/` | Expert configuration templates |
| `scripts/` | Contract, score-export and main-training launchers |
| `examples/make_toy_data.py` | Synthetic data for a small execution check |

## Environment

Use Python 3.10 or newer. Install the core dependencies with

```bash
python -m pip install "numpy>=1.24" "torch>=2.0"
```

`requirements.txt` also lists the dependencies used by the expert exporters.
Expert implementations, pretrained weights, datasets and exported score
matrices must be obtained separately. See `experts/README.md` for export
commands and the external code expected by each adapter.

## Score interface

Both predictors must use the same query order, candidate entity IDs and
candidate columns, with larger scores indicating better candidates.

```text
data/{dataset}/{split}_{direction}/
    semantic.npy
    structural.npy
    contract.npz
```

`split` is `train` or `test`. `direction` is `head` or `tail`.

| Field | Shape | Meaning |
| --- | --- | --- |
| `semantic.npy` | `[queries, candidates]` | Finite raw semantic scores |
| `structural.npy` | `[queries, candidates]` | Finite raw structural scores |
| `target` in the contract | `[queries]` | Current target entity ID |
| `filter_offsets` in the contract | `[queries + 1]` | Offsets into the flattened exclusion list |
| `filter_ids` in the contract | `[excluded answers]` | Other known answer IDs to exclude |

The target must remain outside its exclusion list. Both predictors receive
the same exclusions before alignment and profiling. Each query must retain
at least two legal candidates. Stored outputs concatenate head queries and
then tail queries. The contract builder records its chosen filter source.
Choose that source for the intended experiment and preserve it when comparing
methods. The supplied contract launcher uses training facts for training
queries and all known facts for filtered test evaluation.

## Main experiment

The pipeline is contract construction, frozen-score export, then PACE fitting.
The supplied shell scripts expose paths through environment variables.

```bash
bash scripts/00_build_contracts.sh
bash scripts/01_export_kon_scores.sh
bash scripts/02_export_lbmkgc_scores.sh
bash scripts/03_train_pace.sh
```

Configure the expert roots and checkpoint paths described in
`experts/README.md` before exporting scores. The expert YAML files are
templates. Set their base language model path to the actual model used by the
frozen checkpoint before running the exporters. For already-exported scores, run

```bash
python train.py --data-root data --dataset DB15K --output-dir outputs/DB15K --device cuda:0
```

The anchor is selected using training queries over `0.0, 0.1, ..., 1.0`.
The selection utility averages MRR and Hit@1/3/10, breaking ties by MRR,
Hit@1 and then the smaller weight. To use an explicitly fixed anchor,
pass `--anchor-alpha`. The manuscript configurations are

| Dataset | Anchor | Radius |
| --- | --- | --- |
| DB15K | 0.6 | 0.2 |
| MKG-W | 0.7 | 0.3 |
| MKG-Y | 0.8 | 0.2 |

The main launcher selects each anchor on its training scores and supplies the
listed dataset radius. An incompatible anchor/radius pair raises an error.
A single direct invocation defaults to radius `min(0.2, alpha0, 1-alpha0)`.
For example, to set the MKG-W manuscript configuration explicitly, use

```bash
python train.py --data-root data --dataset MKG-W --anchor-alpha 0.7 --gate-radius 0.3 --output-dir outputs/MKG-W --device cuda:0
```

Defaults are Adam, 80 epochs, learning rate 0.001, weight decay 0.0001,
batch size 4096, ranking temperature 0.2 and anchor penalty 0.05.
The launcher uses seeds 20260904, 20260905 and 20260906.
Output directories must be new, which keeps earlier run outputs available.

The training cache contains the Fourier coordinates, local tokens, masks and
two target-negative gaps. Encoder outputs are recomputed during optimization.
At evaluation, the learned weight is applied to the complete legal candidate
set. Test labels are used for evaluation and contract construction, while the
profile and controller receive scores and the shared candidate mask.

Each run writes `controller.pt`, `metrics.json`, `train_negative_ids.npy`,
`test_ranks.npy`, `test_alpha.npy` and `anchor_test_ranks.npy`.
Metrics use fractions, so multiply by 100 for the manuscript table format.
Ranks use pessimistic ties. `metrics.json` records the selected anchor, radius,
negative rule, architecture and training settings. Checkpoints also contain
the actual Fourier frequencies and phases.

## Small CPU example

Run from the repository root with unused output paths

```bash
python examples/make_toy_data.py --output data/Toy
python train.py --data-root data --dataset Toy --anchor-alpha 0.6 --gate-radius 0.2 --output-dir outputs/toy --device cpu --epochs 2
```

This checks the data interface and training path using synthetic scores.
Benchmark reproduction additionally requires the corresponding frozen expert
checkpoints, score exports, query contracts and candidate mappings.

## Inference

```python
from pace import load_checkpoint, predict_scores

model, config = load_checkpoint("outputs/toy/controller.pt", device="cpu")
fused_scores, structural_weights = predict_scores(model, semantic, structural)
```

The two inputs are score tensors on the model's device. Excluded candidates
may be represented by `-inf` in both tensors. The inference API uses scores
and the shared mask without target labels. When computing filtered benchmark
metrics, construct the evaluation exclusions separately as in `train.py`.

## Release scope

This package contains the current distributional/geometric PACE method and
the main frozen-score training workflow. It includes external-expert adapters
and configuration templates. It excludes datasets, checkpoints, cached scores,
experiment logs, ablation launchers, sensitivity sweeps and efficiency studies.
It contains no benchmark result claims generated by the synthetic example.

# PACE

PACE learns how much to rely on structural and semantic predictors for each
multimodal knowledge graph completion query. It uses their score distributions
and local rankings to adjust a shared baseline weight. Both predictors stay frozen.

## Quick start

With Python 3.10 or newer, run a small CPU example using synthetic scores:

```bash
python -m pip install "numpy>=1.24" "torch>=2.0"
python examples/make_toy_data.py --output data/Toy
python train.py --data-root data --dataset Toy --output-dir outputs/toy --device cpu --epochs 2
```

## Benchmarks

For DB15K, MKG-W and MKG-Y, follow the [expert setup guide](experts/README.md)
to prepare the data and export scores from K-ON and LBMKGC. Datasets, expert
checkpoints and score matrices are not included.

Once the scores and query files are ready, run:

```bash
bash scripts/03_train_pace.sh
```

Each run saves a checkpoint, rankings, query weights and evaluation metrics
under `outputs/`. Use a fresh output directory for each run.

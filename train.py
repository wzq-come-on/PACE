"""Fit and evaluate PACE using frozen scores and shared query contracts."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from data import load_part
from pace import PACE, align_block, filter_block, fused_scores, negatives, ranks, validate_interval
from selection import ALPHAS, choose_alpha, metric_dict


def blocks(args, split):
    for direction in ("head", "tail"):
        semantic, structural, contract = load_part(args.data_root, args.dataset, split, direction)
        for start in range(0, len(semantic), args.row_batch):
            stop = min(start + args.row_batch, len(semantic))
            semantic_batch, structural_batch = [
                torch.from_numpy(np.array(values[start:stop], dtype=np.float32, copy=True)).to(args.device)
                for values in (semantic, structural)
            ]
            if not torch.isfinite(semantic_batch).all() or not torch.isfinite(structural_batch).all():
                raise ValueError("Raw scores must be finite; specify exclusions in contract.npz")
            for values in (semantic_batch, structural_batch):
                filter_block(values, contract, start)
            semantic_batch, structural_batch = align_block(semantic_batch, structural_batch)
            if (torch.isfinite(semantic_batch).sum(1) < 2).any():
                raise ValueError("Each query needs at least two legal candidates after filtering")
            target = torch.as_tensor(contract["target"][start:stop], dtype=torch.long, device=args.device)
            yield semantic_batch, structural_batch, target


@torch.no_grad()
def select_training_anchor(args):
    cubes = [np.stack([ranks(fused_scores(semantic, structural, float(alpha)), target).cpu().numpy()
                       for alpha in ALPHAS])
             for semantic, structural, target in blocks(args, "train")]
    cube = np.concatenate(cubes, axis=1)
    anchor, metrics = choose_alpha(cube, np.ones(cube.shape[1], dtype=bool))
    return round(float(anchor), 1), metrics


@torch.no_grad()
def prepare_training(args, model):
    chunks = {name: [] for name in ("global_vec", "tokens", "mask")}
    gaps, negative_ids = [], []
    for semantic, structural, target in blocks(args, "train"):
        cached = model.cache(semantic, structural)
        for name in chunks:
            chunks[name].append(cached[name].cpu())
        negative, pair = negatives(semantic, structural, target, model.anchor)
        negative_ids.append(negative.cpu())
        gaps.append(pair.cpu())
    return ({name: torch.cat(values) for name, values in chunks.items()},
            torch.cat(gaps), torch.cat(negative_ids))


@torch.no_grad()
def evaluate(args, model):
    model.eval()
    all_ranks, all_alpha, anchor_ranks = [], [], []
    for semantic, structural, target in blocks(args, "test"):
        alpha = model(model.cache(semantic, structural))
        all_ranks.append(ranks(fused_scores(semantic, structural, alpha[:, None]), target).cpu().numpy())
        anchor_ranks.append(ranks(fused_scores(semantic, structural, model.anchor), target).cpu().numpy())
        all_alpha.append(alpha.cpu().numpy())
    return np.concatenate(all_ranks), np.concatenate(all_alpha), np.concatenate(anchor_ranks)


def run(args):
    if min(args.epochs, args.batch_size, args.row_batch) < 1:
        raise ValueError("Epochs and batch sizes must be positive")
    numeric = (args.lr, args.weight_decay, args.anchor_penalty, args.loss_temperature)
    if not np.isfinite(numeric).all() or args.lr <= 0 or args.loss_temperature <= 0:
        raise ValueError("Learning rate and temperature must be finite and positive")
    if args.weight_decay < 0 or args.anchor_penalty < 0:
        raise ValueError("Weight decay and anchor penalty must be nonnegative")
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.cpu_threads)
    selection = None
    anchor = args.anchor_alpha
    if anchor is None:
        anchor, selection = select_training_anchor(args)
    radius = args.gate_radius
    if radius is None:
        radius = min(0.2, anchor, 1.0 - anchor)
    validate_interval(anchor, radius)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    model = PACE(anchor, radius).to(args.device)
    cached, gaps, negative_ids = prepare_training(args, model)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    if parameter_count != 17057:
        raise RuntimeError("Unexpected encoder and controller parameter count")
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    orders = torch.Generator().manual_seed(args.seed)
    model.train()
    for epoch in range(args.epochs):
        total_loss = 0.0
        for indices in torch.randperm(len(gaps), generator=orders).split(args.batch_size):
            batch = {name: values[indices].to(args.device) for name, values in cached.items()}
            pair = gaps[indices].to(args.device)
            alpha = model(batch)
            gap = (1 - alpha) * pair[:, 0] + alpha * pair[:, 1]
            loss = F.softplus(-gap / args.loss_temperature).mean()
            loss = loss + args.anchor_penalty * (alpha - anchor).square().mean()
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(indices)
        print(f"epoch={epoch + 1} loss={total_loss / len(gaps):.6f}", flush=True)
    if any(not torch.isfinite(parameter).all() for parameter in model.parameters()):
        raise RuntimeError("Nonfinite trained parameters")
    rank, alpha, anchor_rank = evaluate(args, model)
    config = dict(dataset=args.dataset, seed=args.seed, profile="distributional_geometric",
                  fourier_dimensions=64, bandwidths=[0.5, 1, 2, 4], fourier_seed=20261202,
                  top_k=15, token_slots=48, token_dimensions=4, profile_dimensions=64,
                  controller=[64, 16, 1], parameters=parameter_count,
                  anchor_alpha=anchor, gate_radius=radius, negative_rule="anchor_hard",
                  anchor_selection="train" if args.anchor_alpha is None else "explicit",
                  training_selected_anchor_metrics=selection,
                  epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                  weight_decay=args.weight_decay, anchor_penalty=args.anchor_penalty,
                  loss_temperature=args.loss_temperature,
                  feature_protocol="shared other-answer filter before alignment and profiling",
                  query_order="head_then_tail", tie_policy="pessimistic", metrics_scale="fraction")
    torch.save(dict(state_dict=model.state_dict(), config=config), output / "controller.pt")
    np.save(output / "train_negative_ids.npy", negative_ids.numpy())
    np.save(output / "test_ranks.npy", rank)
    np.save(output / "test_alpha.npy", alpha)
    np.save(output / "anchor_test_ranks.npy", anchor_rank)
    result = dict(config=config, metrics=metric_dict(rank), anchor_metrics=metric_dict(anchor_rank))
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


def parser():
    argument_parser = argparse.ArgumentParser(description=__doc__)
    argument_parser.add_argument("--data-root", type=Path, required=True)
    argument_parser.add_argument("--dataset", required=True)
    argument_parser.add_argument("--output-dir", type=Path, required=True)
    argument_parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    argument_parser.add_argument("--seed", type=int, default=20260904)
    argument_parser.add_argument("--epochs", type=int, default=80)
    argument_parser.add_argument("--batch-size", type=int, default=4096)
    argument_parser.add_argument("--row-batch", type=int, default=128)
    argument_parser.add_argument("--cpu-threads", type=int, default=2)
    argument_parser.add_argument("--lr", type=float, default=0.001)
    argument_parser.add_argument("--weight-decay", type=float, default=0.0001)
    argument_parser.add_argument("--anchor-penalty", type=float, default=0.05)
    argument_parser.add_argument("--loss-temperature", type=float, default=0.2)
    argument_parser.add_argument("--anchor-alpha", type=float,
                                 help="If omitted, select a fixed anchor using training queries")
    argument_parser.add_argument("--gate-radius", type=float,
                                 help="If omitted, use min(0.2, anchor, 1-anchor)")
    return argument_parser


if __name__ == "__main__":
    run(parser().parse_args())

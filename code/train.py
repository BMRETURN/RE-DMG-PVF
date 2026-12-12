from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

try:
    from .data import PreparedData, WindowSplit, load_fuel_cell
    from .model import DMGPVF
except ImportError: 
    from data import PreparedData, WindowSplit, load_fuel_cell
    from model import DMGPVF


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(requested: str) -> torch.device:
    requested = str(requested).lower()
    if requested in {"auto", ""}:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA requested but unavailable; falling back to CPU.")
        return torch.device("cpu")
    return torch.device(requested)


def limited_split(split: WindowSplit, limit: Optional[int]) -> WindowSplit:
    if limit is None or limit <= 0 or len(split) <= limit:
        return split
    end = int(limit)
    return WindowSplit(
        inputs=split.inputs[:end],
        targets=split.targets[:end],
        start_indices=split.start_indices[:end],
    )


def make_loader(split: WindowSplit, batch_size: int, shuffle: bool) -> DataLoader:
    if len(split) == 0:
        raise ValueError(
            "A split contains no windows. Reduce history/horizon or use a "
            "longer source trace."
        )
    inputs = torch.from_numpy(split.inputs.astype(np.float32, copy=False))
    targets = torch.from_numpy(split.targets.astype(np.float32, copy=False))
    return DataLoader(
        TensorDataset(inputs, targets),
        batch_size=max(1, int(batch_size)),
        shuffle=shuffle,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )


def run_epoch(
    model: DMGPVF,
    loader: DataLoader,
    optimizer: Optional[torch.optim.Optimizer],
    device: torch.device,
    max_batches: Optional[int] = None,
) -> Dict[str, float]:
    training = optimizer is not None
    model.train(training)
    totals = {"loss": 0.0, "mean_loss": 0.0, "diffusion_loss": 0.0}
    count = 0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for batch_index, (history, future) in enumerate(loader):
            if max_batches is not None and batch_index >= max_batches:
                break
            history = history.to(device, non_blocking=True)
            future = future.to(device, non_blocking=True)
            result = model.diffusion_loss(history, future)
            if training:
                optimizer.zero_grad(set_to_none=True)
                result["loss"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            batch_size = history.shape[0]
            count += int(batch_size)
            for key in totals:
                totals[key] += float(result[key].detach().cpu()) * batch_size
    if count == 0:
        raise ValueError("No batches were processed")
    return {key: value / count for key, value in totals.items()}


def crps_from_samples(samples: np.ndarray, target: np.ndarray) -> float:
    """Energy-form CRPS for scalar channels averaged over all dimensions."""

    # samples: [batch, samples, horizon, channels]
    target = target[:, None, ...]
    first = np.mean(np.abs(samples - target), axis=1)
    if samples.shape[1] > 1:
        second = 0.5 * np.mean(
            np.abs(samples[:, :, None, ...] - samples[:, None, :, ...]),
            axis=(1, 2),
        )
    else:
        second = 0.0
    return float(np.mean(first - second))


def evaluate(
    model: DMGPVF,
    split: WindowSplit,
    mean: np.ndarray,
    std: np.ndarray,
    device: torch.device,
    num_samples: int,
    batch_size: int,
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    if len(split) == 0:
        raise ValueError("The evaluation split contains no windows")
    model.eval()
    all_samples, all_targets = [], []
    loader = make_loader(split, batch_size=batch_size, shuffle=False)
    with torch.no_grad():
        for history, future in loader:
            history = history.to(device, non_blocking=True)
            samples = model.forecast(history, num_samples=num_samples)
            all_samples.append(samples.cpu().numpy())
            all_targets.append(future.numpy())
    samples = np.concatenate(all_samples, axis=0)
    targets = np.concatenate(all_targets, axis=0)
    scale = std.reshape(1, 1, 1, -1)
    offset = mean.reshape(1, 1, 1, -1)
    samples_original = samples * scale + offset
    targets_original = targets * std.reshape(1, 1, -1) + mean.reshape(1, 1, -1)
    point = samples_original.mean(axis=1)
    mse = float(np.mean(np.square(point - targets_original)))
    crps = crps_from_samples(samples_original, targets_original)
    lower, upper = np.percentile(samples_original, [5.0, 95.0], axis=1)
    coverage = float(np.mean((targets_original >= lower) & (targets_original <= upper)))
    metrics = {
        "mse": mse,
        "crps": crps,
        "prediction_interval_90_coverage": coverage,
        "num_windows": int(len(targets_original)),
        "num_samples": int(num_samples),
    }
    return metrics, samples_original, targets_original


def save_preview(
    output_dir: Path,
    samples: np.ndarray,
    targets: np.ndarray,
    channel: int = 0,
) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    sample = samples[0, :, :, channel]
    target = targets[0, :, channel]
    x = np.arange(target.shape[0])
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.plot(x, target, color="#202124", linewidth=2, label="target")
    ax.plot(x, sample.mean(axis=0), color="#1464a5", linewidth=2, label="mean")
    ax.fill_between(
        x,
        np.percentile(sample, 5, axis=0),
        np.percentile(sample, 95, axis=0),
        color="#77aadd",
        alpha=0.3,
        label="90% interval",
    )
    ax.set_xlabel("forecast step")
    ax.set_ylabel("voltage (V)")
    ax.set_title("RE-DMG-PVF smoke forecast")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_dir / "forecast_preview.png", dpi=140)
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="FC1", choices=["FC1", "FC2"])
    parser.add_argument("--source", default="auto", choices=["auto", "xlsx", "csv"])
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--csv-path", default=None)
    parser.add_argument("--xlsx-path", default=None)
    parser.add_argument("--context", type=int, default=12, help="history length N")
    parser.add_argument("--horizon", type=int, default=3, help="forecast length M")
    parser.add_argument("--interval", type=float, default=0.5)
    parser.add_argument("--sigma", type=float, default=2.0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--diffusion-steps", type=int, default=100)
    parser.add_argument("--embedding-dim", type=int, default=128)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--residual-blocks", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--max-train-windows", type=int, default=0)
    parser.add_argument("--max-val-windows", type=int, default=0)
    parser.add_argument("--max-test-windows", type=int, default=16)
    parser.add_argument("--max-batches", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--output", default=None)
    parser.add_argument("--skip-eval", action="store_true")
    return parser


def main(argv: Optional[Iterable[str]] = None) -> Dict[str, object]:
    args = build_parser().parse_args(argv)
    set_seed(args.seed)
    device = choose_device(args.device)
    print(f"device={device}")
    prepared = load_fuel_cell(
        args.dataset,
        data_dir=args.data_dir,
        source=args.source,
        csv_path=args.csv_path,
        xlsx_path=args.xlsx_path,
        history=args.context,
        horizon=args.horizon,
        interval=args.interval,
        sigma=args.sigma,
    )
    train_split = limited_split(prepared.train, args.max_train_windows)
    val_split = limited_split(prepared.validation, args.max_val_windows)
    test_split = limited_split(prepared.test, args.max_test_windows)
    print(
        f"dataset={prepared.dataset} source={prepared.source_path} "
        f"rows={len(prepared.values)} channels={prepared.channel_names} "
        f"windows={len(train_split)}/{len(val_split)}/{len(test_split)}"
    )
    model = DMGPVF(
        context_length=args.context,
        prediction_length=args.horizon,
        channels=prepared.num_channels,
        embedding_dim=args.embedding_dim,
        num_heads=args.num_heads,
        hidden_dim=args.hidden_dim,
        num_residual_blocks=args.residual_blocks,
        diffusion_steps=args.diffusion_steps,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    train_loader = make_loader(train_split, args.batch_size, shuffle=True)
    val_loader = make_loader(val_split, args.batch_size, shuffle=False)
    history = []
    for epoch in range(1, max(0, args.epochs) + 1):
        train_stats = run_epoch(
            model,
            train_loader,
            optimizer,
            device,
            max_batches=args.max_batches or None,
        )
        val_stats = run_epoch(
            model,
            val_loader,
            None,
            device,
            max_batches=args.max_batches or None,
        )
        row = {"epoch": epoch, **{f"train_{k}": v for k, v in train_stats.items()}, **{f"val_{k}": v for k, v in val_stats.items()}}
        history.append(row)
        print(
            f"epoch={epoch:03d} train_loss={row['train_loss']:.6f} "
            f"val_loss={row['val_loss']:.6f} "
            f"mean={row['train_mean_loss']:.6f} diff={row['train_diffusion_loss']:.6f}"
        )

    output_dir = Path(args.output) if args.output else Path(__file__).resolve().parent / "outputs" / args.dataset.lower()
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "model.pt"
    torch.save(
        {
            "model_state": model.state_dict(),
            "args": vars(args),
            "dataset": prepared.dataset,
            "channel_names": prepared.channel_names,
            "mean": prepared.mean,
            "std": prepared.std,
            "history": history,
        },
        checkpoint_path,
    )
    result: Dict[str, object] = {
        "dataset": prepared.dataset,
        "source": str(prepared.source_path),
        "device": str(device),
        "rows": int(len(prepared.values)),
        "channels": list(prepared.channel_names),
        "window_counts": {
            "train": len(train_split),
            "validation": len(val_split),
            "test": len(test_split),
        },
        "history": history,
        "checkpoint": str(checkpoint_path),
    }
    if not args.skip_eval:
        metrics, samples, targets = evaluate(
            model,
            test_split,
            prepared.mean,
            prepared.std,
            device,
            num_samples=max(1, args.samples),
            batch_size=args.batch_size,
        )
        result["metrics"] = metrics
        save_preview(output_dir, samples, targets)
        print(
            f"test_mse={metrics['mse']:.6g} test_crps={metrics['crps']:.6g} "
            f"coverage90={metrics['prediction_interval_90_coverage']:.3f}"
        )
    with (output_dir / "results.json").open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False, default=str)
    print(f"saved={output_dir}")
    return result


if __name__ == "__main__":
    main()

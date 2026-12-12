"""Train CounTX on FSC-147-D, selecting the best validation MAE."""

import argparse
import json
import math
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler
from tqdm import tqdm

from .dataset import DESCRIPTIONS, FSC147
from .evaluate import evaluate
from .losses import masked_mse
from .model import CounTX
from .schedule import adjust_learning_rate


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/FSC-147"))
    parser.add_argument("--descriptions", type=Path, default=DESCRIPTIONS)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/countx"))
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--clip-weights", type=Path, help="Local LAION ViT-B-16 OpenCLIP weights")
    weights.add_argument("--resume", type=Path, help="Restore only model weights, as in train.py")
    parser.add_argument("--start-epoch", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=6.25e-6)
    parser.add_argument("--min-lr", type=float, default=0.0)
    parser.add_argument("--warmup-epochs", type=int, default=10)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--pin-memory", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def make_optimizer(model, args):
    # timm 0.3.2 optim_factory.add_weight_decay, with an empty skip list.
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if param.requires_grad:
            group = no_decay if param.ndim == 1 or name.endswith(".bias") else decay
            group.append(param)
    groups = [
        {"params": no_decay, "weight_decay": 0.0},
        {"params": decay, "weight_decay": args.weight_decay},
    ]
    return torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.95))


def train_epoch(model, loader, optimizer, scaler, device, epoch, args):
    model.train()
    optimizer.zero_grad()
    total_loss = total_lr = absolute = squared = 0.0
    amp = device.type == "cuda"
    dtype = torch.float16 if amp else torch.float32
    for step, (images, target, text) in enumerate(tqdm(loader, desc=f"Epoch {epoch}")):
        total_lr += adjust_learning_rate(optimizer, epoch + step / len(loader), args)
        images = images.to(device, dtype=dtype, non_blocking=True)
        target = target.to(device, dtype=dtype, non_blocking=True)
        text = text.to(device, non_blocking=True)
        with torch.autocast("cuda", enabled=amp):
            output = model(images, text)
        loss = masked_mse(output, target)
        total_loss += loss.item()
        with torch.no_grad():
            for pred, gt in zip(output, target):
                error = abs((pred / 60).sum().item() - (gt / 60).sum().item())
                absolute += error
                squared += error**2
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()
    return {
        "train_loss": total_loss / len(loader),
        "train_lr": total_lr / len(loader),
        "Current Train MAE": absolute / len(loader.dataset),
        "Current Train RMSE": math.sqrt(squared / len(loader.dataset)),
    }


def main():
    args = parse_args()
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.backends.cudnn.benchmark = False
    device = torch.device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train = FSC147(args.data, "train", args.descriptions)
    val = FSC147(args.data, "val", args.descriptions)
    options = dict(num_workers=args.workers, pin_memory=args.pin_memory)
    train_loader = DataLoader(train, sampler=RandomSampler(train), batch_size=args.batch_size, **options)
    val_loader = DataLoader(val, batch_size=1, **options)

    if args.resume:
        model = CounTX.from_checkpoint(args.resume)
    else:
        model = CounTX(clip_weights=args.clip_weights)
    model.to(device)
    optimizer = make_optimizer(model, args)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best_mae = math.inf
    for epoch in range(args.start_epoch, args.epochs):
        stats = train_epoch(model, train_loader, optimizer, scaler, device, epoch, args)
        mae, rmse = evaluate(model, val_loader, device)
        stats.update({"epoch": epoch, "Current Val MAE": mae, "Current Val RMSE": rmse})
        if mae < best_mae:
            best_mae = mae
            # Official filename and epoch field use the configured total epochs.
            torch.save({
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": args.epochs,
                "scaler": scaler.state_dict(),
                "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            }, args.output_dir / f"checkpoint-{args.epochs}.pth")
        print(stats, flush=True)
        with (args.output_dir / "log.txt").open("a", encoding="utf-8") as log:
            print(json.dumps(stats), file=log)


if __name__ == "__main__":
    main()

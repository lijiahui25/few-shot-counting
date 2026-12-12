"""Pretrain the CounTR MAE or fine-tune a pretrained model on FSC-147."""

import argparse
import math
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, DistributedSampler
from tqdm import tqdm

from .dataset import FSC147
from .evaluate import validate
from .losses import density_loss, reconstruction_loss
from .model import CounTR, MaskedAutoencoder


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("pretrain", "finetune"), default="finetune")
    parser.add_argument("--data", type=Path, default=Path("data/FSC-147"))
    parser.add_argument("--output", type=Path, help="New run directory")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--mae-checkpoint", type=Path, help="Transfer weights from MAE pretraining")
    source.add_argument("--init-checkpoint", type=Path, help="Full Meta MAE or CounTR weights for the selected stage")
    source.add_argument("--resume", type=Path, help="Resume this script's last.pth in its run directory")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--warmup-epochs", type=int, default=10)
    parser.add_argument("--no-augment", action="store_true", help="Disable counting augmentations")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.resume and args.output:
        parser.error("--resume uses the existing run directory")
    pretrain = args.stage == "pretrain"
    if pretrain and args.mae_checkpoint:
        parser.error("--mae-checkpoint transfers FSC-147 MAE weights to the finetune stage")
    if args.epochs is None:
        args.epochs = 300 if pretrain else 1000
    if args.batch_size is None:
        args.batch_size = 16 if pretrain else 8
    if args.lr is None:
        args.lr = 5e-6 if pretrain else 1e-5
    if min(args.epochs, args.batch_size, args.lr) <= 0 or args.warmup_epochs < 0:
        parser.error("Expected positive epochs, batch size and lr, and nonnegative warmup")
    return args


def save_checkpoint(path, state):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def train_epoch(model, loader, optimizer, scaler, epoch, args):
    model.train()
    device = torch.device(args.device)
    total = 0.0
    warmup = min(args.warmup_epochs, args.epochs - 1)
    for step, batch in enumerate(tqdm(loader, desc=f"Epoch {epoch + 1}/{args.epochs}")):
        progress = epoch + step / len(loader)
        if progress < warmup:
            factor = progress / warmup
        else:
            fraction = (progress - warmup) / (args.epochs - warmup)
            factor = 0.5 * (1 + math.cos(math.pi * fraction))
        for group in optimizer.param_groups:
            group["lr"] = args.lr * factor

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, enabled=scaler.is_enabled()):
            if args.stage == "pretrain":
                images = batch.to(device)
                loss = reconstruction_loss(model(images), images)
            else:
                images, boxes, density, mixed = batch
                # A mixed-class mosaic needs an exemplar to identify the target.
                shots = random.randint(1 if mixed.any() else 0, 3)
                dtype = torch.float16 if device.type == "cuda" else torch.float32
                prediction = model(images.to(device, dtype), boxes.to(device, dtype), shots)
                loss = density_loss(prediction, density.to(device))
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at epoch {epoch + 1}, step {step}")
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total += loss.item() * len(images)
    return total / len(loader.dataset)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    pretrain = args.stage == "pretrain"
    device = torch.device(args.device)
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu", weights_only=True, mmap=True)
        if saved["stage"] != args.stage:
            raise ValueError(f"Resume with --stage {saved['stage']}")
        directory = args.resume.parent
    else:
        directory = args.output or Path("runs/countr") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    if args.resume:
        model = MaskedAutoencoder() if pretrain else CounTR()
    elif pretrain:
        path = args.init_checkpoint or Path("checkpoints/mae_pretrain_vit_base_full.pth")
        model = MaskedAutoencoder.from_checkpoint(path)
        print(f"Initialized MAE encoder and decoder from {path}", flush=True)
    elif args.mae_checkpoint:
        model = CounTR()
        model.initialize_from_mae(args.mae_checkpoint)
    else:
        model = CounTR.from_checkpoint(args.init_checkpoint or Path("checkpoints/FSC147.pth"))
    model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    groups = [
        {"params": [p for p in params if p.ndim > 1], "weight_decay": 0.05},
        {"params": [p for p in params if p.ndim == 1], "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.95))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    start, best = 0, math.inf
    if args.resume:
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        if scaler.is_enabled() and saved["scaler"]:
            scaler.load_state_dict(saved["scaler"])
        start, best = saved["epoch"] + 1, saved["best_mae"]
        del saved

    dataset = FSC147(args.data, "train", stage=args.stage, augment=not args.no_augment)
    train_sampler = None if pretrain else DistributedSampler(dataset, num_replicas=1, rank=0, shuffle=True)
    train = DataLoader(dataset, batch_size=args.batch_size, sampler=train_sampler,
                       shuffle=pretrain, num_workers=args.workers)
    if not pretrain:
        validation = FSC147(args.data, "val", stage="validation")
        sampler = DistributedSampler(validation, num_replicas=1, rank=0, shuffle=True)
        val = DataLoader(validation, sampler=sampler, batch_size=args.batch_size, num_workers=args.workers)
    directory.mkdir(parents=True, exist_ok=bool(args.resume))
    print(f"Run directory: {directory}", flush=True)
    for epoch in range(start, args.epochs):
        loss = train_epoch(model, train, optimizer, scaler, epoch, args)
        print(f"Epoch {epoch + 1}  loss {loss:.6f}", flush=True)
        if not pretrain:
            mae, rmse = validate(model, val, device)
            print(f"Val MAE {mae:.4f}  RMSE {rmse:.4f}", flush=True)
            if mae < best:
                best = mae
                save_checkpoint(directory / "CounTR.pth", {"model": model.state_dict(), "val_mae": mae})
        save_checkpoint(directory / "last.pth", {
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(), "epoch": epoch, "stage": args.stage, "best_mae": best,
        })


if __name__ == "__main__":
    main()

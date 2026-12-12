"""Train SAFECount on the FSC-147 training split and select weights by validation MAE."""
import argparse
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dataset import FSC147
from .evaluate import evaluate
from .losses import density_loss
from .model import SAFECount


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/FSC-147"))
    parser.add_argument("--output", type=Path, help="New directory for this run's best checkpoint")
    parser.add_argument("--init-checkpoint", type=Path, help="Initialize from full SAFECount weights")
    parser.add_argument("--accumulate", type=int, default=1,
                        help="Images per optimizer step (default: 1)")
    parser.add_argument("--resume", type=Path, help="Continue from this run's last.pth")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=131)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.resume and (args.output or args.init_checkpoint):
        parser.error("--resume uses the original run directory and initialization")
    if args.accumulate < 1:
        parser.error("--accumulate must be positive")
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    saved = torch.load(args.resume, map_location="cpu", weights_only=True) if args.resume else None
    if saved:
        if (args.accumulate, args.seed) != (saved["accumulate"], saved["seed"]):
            parser.error("Use the original --accumulate and --seed for resume")
        model = SAFECount()
        model.load_state_dict(saved["state_dict"])
    elif args.init_checkpoint:
        model = SAFECount.from_checkpoint(args.init_checkpoint)
    else:
        model = SAFECount(pretrained_backbone=True)
    model = model.to(args.device)
    dataset = FSC147(args.data, "train", augment=True)
    train = DataLoader(dataset, batch_size=1, shuffle=True, num_workers=args.workers)
    val = DataLoader(FSC147(args.data, "val"), batch_size=1, num_workers=args.workers)
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=80, gamma=0.25)
    directory = (args.resume.parent if args.resume else args.output) or Path("runs/safecount") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    directory.mkdir(parents=True, exist_ok=bool(saved))
    checkpoint = directory / "SAFECount.pth"
    print(f"Best checkpoint: {checkpoint}", flush=True)
    best_mae = float("inf")
    start = 1
    if saved:
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        best_mae = saved["best_mae"]
        start = saved["epoch"] + 1
        torch.set_rng_state(saved["torch_rng"])
        random.setstate(saved["python_rng"])
        del saved
    for epoch in range(start, args.epochs + 1):
        model.train()
        total_loss = 0.0
        optimizer.zero_grad(set_to_none=True)
        progress = tqdm(train, desc=f"Epoch {epoch}/{args.epochs}", mininterval=15)
        for step, sample in enumerate(progress):
            if step % args.accumulate == 0:
                group_size = min(args.accumulate, len(train) - step)
            prediction = model(sample["image"].to(args.device), sample["boxes"])
            loss = density_loss(prediction, sample["density"].to(args.device))
            (loss / group_size).backward()
            if (step + 1) % args.accumulate == 0 or step + 1 == len(train):
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            total_loss += loss.item()
        scheduler.step()
        mae, rmse = evaluate(model, val, args.device)
        print(f"Epoch {epoch}  loss {total_loss / len(train):.6f}  val MAE {mae:.4f}  RMSE {rmse:.4f}")
        if mae <= best_mae:
            temporary = checkpoint.with_suffix(".tmp")
            torch.save({"state_dict": model.state_dict(), "epoch": epoch, "val_mae": mae}, temporary)
            temporary.replace(checkpoint)
            best_mae = mae
        last = directory / "last.pth"
        temporary = last.with_suffix(".tmp")
        torch.save({
            "state_dict": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "epoch": epoch, "best_mae": best_mae,
            "torch_rng": torch.get_rng_state(), "python_rng": random.getstate(),
            "seed": args.seed, "accumulate": args.accumulate,
        }, temporary)
        temporary.replace(last)


if __name__ == "__main__":
    main()

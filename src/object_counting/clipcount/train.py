"""Train CLIP-Count on FSC-147 with patch-text pretraining and density regression."""

import argparse
import math
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dataset import FSC147
from .evaluate import evaluate
from .losses import contrastive_loss, density_loss
from .model import CLIPCount


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/FSC-147"))
    parser.add_argument("--output", type=Path, help="New experiment directory")
    parser.add_argument("--clip-weights", type=Path, help="Local OpenAI ViT-B-16.pt")
    parser.add_argument("--decoder-head", type=int, choices=(4, 8),
                        help="Attention heads for a new model (default 8, released checkpoint 4)")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--init-checkpoint", type=Path, help="Start from a trained CLIP-Count model")
    source.add_argument("--resume", type=Path, help="Continue from last.pth")
    parser.add_argument("--contrast-epochs", type=int, help="Default 21, or 0 with --init-checkpoint")
    parser.add_argument("--epochs", type=int, default=199, help="Density regression epochs")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.resume and args.output:
        parser.error("--resume uses the existing run directory")
    if args.decoder_head is not None and (args.resume or args.init_checkpoint):
        parser.error("Checkpoint loading already determines the number of attention heads")
    if args.contrast_epochs is None:
        # Official run.py uses zero-based epoch <= 20 out of 220 total epochs.
        args.contrast_epochs = 0 if args.init_checkpoint else 21
    if min(args.epochs, args.batch_size, args.lr) <= 0 or min(args.contrast_epochs, args.workers, args.weight_decay) < 0:
        parser.error("Invalid training duration, batch size, worker count or optimizer settings")
    return args


def save_checkpoint(path, state):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def save_top_four(output, ranked, model, epoch, mae):
    """Keep the lowest four validation errors and a stable best.pth alias."""
    if not math.isfinite(mae):
        raise FloatingPointError(f"Non-finite validation MAE at epoch {epoch}")
    if len(ranked) == 4 and mae >= ranked[-1][0]:
        return ranked

    filename = f"epoch={epoch:04d}-val_mae={mae:.2f}.pth"
    save_checkpoint(output / filename, {
        "model": model.counting_state(), "model_config": model.config,
        "epoch": epoch, "val_mae": mae,
    })
    updated = sorted([*ranked, (mae, filename)], key=lambda entry: entry[0])
    if updated[0][1] == filename:
        alias = output / "best.pth.tmp"
        alias.unlink(missing_ok=True)
        alias.hardlink_to(output / filename)
        alias.replace(output / "best.pth")
    return updated


def train_epoch(model, loader, optimizer, scaler, device, contrastive):
    model.train()
    total = 0.0
    stage = "Contrastive" if contrastive else "Density"
    for images, prompts, density in tqdm(loader, desc=stage):
        images, density = images.to(device), density.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, enabled=scaler.is_enabled()):
            if contrastive:
                patches, text = model(images, prompts, contrastive=True)
                loss = contrastive_loss(patches, text, density)
            else:
                loss = density_loss(model(images, prompts), density)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite {stage} loss")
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
    device = torch.device(args.device)
    train = FSC147(args.data, "train", augment=not args.no_augment)
    val = FSC147(args.data, "val", crop=True)
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, num_workers=args.workers)
    val_loader = DataLoader(val, batch_size=args.batch_size, num_workers=args.workers)

    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        model = CLIPCount.from_state(state, args.clip_weights)
    elif args.init_checkpoint:
        model = CLIPCount.from_checkpoint(args.init_checkpoint, args.clip_weights)
    else:
        model = CLIPCount(args.clip_weights, decoder_head=args.decoder_head or 8)
    print(f"Model configuration: {model.config}")
    model.to(device)
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=100, gamma=0.33)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    start, ranked = 0, []
    if args.resume:
        output = args.resume.parent
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        if scaler.is_enabled() and state["scaler"]:
            scaler.load_state_dict(state["scaler"])
        start = state["epoch"]
        ranked = state.get("top_four", [])
        if any(Path(name).name != name or not name.endswith(".pth") for _, name in ranked):
            raise ValueError("Invalid checkpoint filename in top_four")
        if not ranked and (output / "best.pth").is_file():
            # Earlier last.pth files only recorded one best score.
            previous = output / "previous-best.pth"
            if not previous.exists():
                previous.hardlink_to(output / "best.pth")
            ranked = [(state["best_mae"], previous.name)]
        args.contrast_epochs = state["contrast_epochs"]
        del state
    else:
        output = args.output or Path("runs/clipcount") / datetime.now().strftime("%Y%m%d-%H%M%S")
        output.mkdir(parents=True, exist_ok=False)
    print(f"Run directory: {output}")
    epochs = args.contrast_epochs + args.epochs
    for epoch in range(start, epochs):
        contrastive = epoch < args.contrast_epochs
        loss = train_epoch(model, train_loader, optimizer, scaler, device, contrastive)
        scheduler.step()
        print(f"Epoch {epoch + 1}/{epochs}  loss {loss:.6f}")
        mae, rmse = evaluate(model, val_loader, device, crops=True)
        print(f"Validation crops  MAE {mae:.4f}  RMSE {rmse:.4f}")
        ranked = save_top_four(output, ranked, model, epoch + 1, mae)
        save_checkpoint(output / "last.pth", {
            "model": model.counting_state(), "model_config": model.config, "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
            "epoch": epoch + 1, "contrast_epochs": args.contrast_epochs, "best_mae": ranked[0][0],
            "top_four": ranked[:4],
        })
        # Commit the new ranking before evicting the old fourth checkpoint.
        if len(ranked) > 4:
            _, expired = ranked.pop()
            (output / expired).unlink(missing_ok=True)


if __name__ == "__main__":
    main()

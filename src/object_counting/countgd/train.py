"""Train CountGD on FSC-147 and save the checkpoint with the lowest validation MAE."""

import argparse
import random
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from . import config
from .cuda_ops import load_cuda_ops
from .dataset import FSC147, collate
from .evaluate import evaluate
from .losses import build_criterion
from .model import build_model, load_weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/FSC-147"))
    parser.add_argument(
        "--text-encoder", required=True, help="Path to the released bert-base-uncased directory"
    )
    parser.add_argument(
        "--init-checkpoint", required=True, type=Path, help="GroundingDINO Swin-B initialization"
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--epochs", type=int, default=config.epochs)
    parser.add_argument("--batch-size", type=int, default=config.batch_size)
    parser.add_argument("--lr", type=float, default=config.lr)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.lr) <= 0 or args.workers < 0:
        parser.error("epochs, batch size and learning rate must be positive, workers nonnegative")
    if torch.device(args.device).type == "cuda":
        print(f"CountGD CUDA extension: {load_cuda_ops().__file__}", flush=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    model = build_model(args.text_encoder)
    load_weights(model, args.init_checkpoint, initialize=True)
    model.to(args.device)
    base, projection = [], []
    for name, param in model.named_parameters():
        if any(key in name for key in config.freeze_keywords):
            param.requires_grad_(False)
        elif param.requires_grad:
            group = projection if any(key in name for key in config.lr_linear_proj_names) else base
            group.append(param)
    criterion = build_criterion().to(args.device)
    optimizer = torch.optim.AdamW(
        [{"params": base}, {"params": projection, "lr": args.lr * 0.1}],
        lr=args.lr,
        weight_decay=config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, config.lr_drop)
    train = DataLoader(
        FSC147(args.data, "train"),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=args.workers,
        collate_fn=collate,
    )
    val = DataLoader(FSC147(args.data, "val"), num_workers=args.workers, collate_fn=collate)
    if not len(train):
        parser.error("batch size exceeds the training split")
    output = args.output or Path("runs/countgd") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output.mkdir(parents=True, exist_ok=False)
    print(f"Best checkpoint: {output / 'CountGD.pth'}", flush=True)
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        progress = tqdm(train, desc=f"Epoch {epoch}/{args.epochs}")
        for images, targets in progress:
            images = images.to(args.device)
            captions = [t["caption"] for t in targets]
            shots = min(len(t["exemplars"]) for t in targets)
            exemplars = [t["exemplars"][:shots].to(args.device) for t in targets]
            labels = [[t["class_index"]] for t in targets]
            supervised = [{k: t[k].to(args.device) for k in ("labels", "boxes")} for t in targets]
            optimizer.zero_grad(set_to_none=True)
            predictions = model(images, exemplars, labels, captions=captions)
            losses = criterion(predictions, supervised, [t["classes"] for t in targets])
            loss = sum(losses[k] * weight for k, weight in criterion.weight_dict.items())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), config.clip_max_norm, error_if_nonfinite=True
            )
            optimizer.step()
            progress.set_postfix(loss=f"{loss.item():.3f}")
        scheduler.step()
        mae, rmse = evaluate(model, val, args.device)
        print(f"Epoch {epoch} validation MAE {mae:.3f} RMSE {rmse:.3f}", flush=True)
        if mae < best:
            best = mae
            tmp = output / "CountGD.pth.tmp"
            torch.save({"model": model.state_dict(), "epoch": epoch, "mae": mae, "rmse": rmse}, tmp)
            tmp.replace(output / "CountGD.pth")


if __name__ == "__main__":
    main()

"""Evaluate a full FamNet or an authors' regressor-only checkpoint on FSC-147."""
import argparse
from copy import deepcopy
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dataset import FSC147
from .losses import adaptation_losses, exemplar_targets
from .model import FamNet
from .runs import latest_checkpoint


def adapted_density(model, image, boxes, steps, lr, weight_mincount, weight_perturbation):
    """Optimize an independent regressor for this image only."""
    features = model.extract_features(image, boxes)
    head = deepcopy(model.regressor).train()
    optimizer = torch.optim.Adam(head.parameters(), lr=lr)
    targets = None
    for _ in range(steps):
        output = model.predict_density(features, head)
        if targets is None:
            targets = exemplar_targets(boxes, output)
        min_count, perturbation = adaptation_losses(output, targets)
        loss = weight_mincount * min_count + weight_perturbation * perturbation
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        return model.predict_density(features, head)


def evaluate(model: FamNet, loader, device, *, steps=0, lr=1e-7,
             weight_mincount=1e-9, weight_perturbation=1e-4):
    model.eval()
    absolute = squared = 0.0
    for sample in tqdm(loader, desc="Evaluate"):
        image, boxes = sample["image"].to(device), sample["boxes"].to(device)
        if steps:
            density = adapted_density(model, image, boxes, steps, lr, weight_mincount, weight_perturbation)
        else:
            with torch.no_grad():
                density = model(image, boxes)
        error = density.sum().item() - sample["count"].item()
        absolute += abs(error)
        squared += error**2
    return absolute / len(loader), (squared / len(loader))**0.5


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/FSC-147"))
    parser.add_argument("--checkpoint", type=Path, help="Checkpoint path (default: latest run with saved weights)")
    parser.add_argument("--backbone", type=Path, help="Local ResNet-50 V1 weights for a regressor-only checkpoint")
    parser.add_argument("--split", default="val", help="Key in the FSC-147 split JSON")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--adapt", action="store_true")
    parser.add_argument("--gradient-steps", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-7)
    parser.add_argument("--weight-mincount", type=float, default=1e-9)
    parser.add_argument("--weight-perturbation", type=float, default=1e-4)
    args = parser.parse_args()
    checkpoint = args.checkpoint or latest_checkpoint()
    print(f"Loading checkpoint from {checkpoint}", flush=True)
    loader = DataLoader(FSC147(args.data, args.split), batch_size=1, num_workers=args.workers)
    model = FamNet.from_checkpoint(checkpoint, backbone_path=args.backbone).to(args.device)
    mae, rmse = evaluate(model, loader, args.device, steps=args.gradient_steps if args.adapt else 0,
                         lr=args.lr, weight_mincount=args.weight_mincount,
                         weight_perturbation=args.weight_perturbation)
    print(f"{args.split} ({len(loader)} images) MAE={mae:.2f} RMSE={rmse:.2f}")


if __name__ == "__main__":
    main()

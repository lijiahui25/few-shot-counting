"""Evaluate an official or locally trained SAFECount checkpoint on FSC-147."""
import argparse
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .dataset import FSC147
from .model import SAFECount


@torch.inference_mode()
def evaluate(model, loader, device):
    """Image-level MAE and RMSE, using the integral of each target density."""
    model.eval()
    absolute = squared = 0.0
    samples = 0
    for sample in loader:
        prediction = model(sample["image"].to(device), sample["boxes"])
        target = sample["density"].to(device)
        error = (prediction.sum() - target.sum()).item()
        absolute += abs(error)
        squared += error * error
        samples += 1
    if not samples:
        raise ValueError("Cannot evaluate an empty split")
    return absolute / samples, math.sqrt(squared / samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/FSC-147"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    model = SAFECount.from_checkpoint(args.checkpoint).to(args.device)
    loader = DataLoader(FSC147(args.data, args.split), batch_size=1, num_workers=args.workers)
    mae, rmse = evaluate(model, loader, args.device)
    print(f"{args.split} ({len(loader.dataset)} images)  MAE {mae:.4f}  RMSE {rmse:.4f}")


if __name__ == "__main__":
    main()

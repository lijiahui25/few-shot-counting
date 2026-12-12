"""Evaluate the official CounTX paper weights or a trained CounTX checkpoint."""

import argparse
import json
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dataset import DESCRIPTIONS, FSC147, preprocess
from .model import CounTX


@torch.no_grad()
def sliding_window(model, image, text):
    """Merge one image's windows in order, as in test_reproduce_paper.py."""
    _, _, height, width = image.shape
    density = torch.zeros((height, width), device=image.device)
    start = previous_end = 0
    while start + 384 <= width:
        end = start + 384
        (output,) = model(preprocess(image[..., start:end]), text)
        # Pairwise averaging, even when three or more windows overlap.
        overlap = previous_end - start
        density[:, start:previous_end] = (
            density[:, start:previous_end] / 2 + output[:, :overlap] / 2
        )
        density[:, previous_end:end] = output[:, overlap:]
        if end == width:
            break
        previous_end = end
        start = min(start + 128, width - 384)
    return density


def evaluate(model, loader, device):
    model.eval()
    absolute = squared = 0.0
    for image, dots, text in tqdm(loader, desc="CounTX", leave=False):
        density = sliding_window(
            model, image.to(device, non_blocking=True), text.to(device, non_blocking=True)
        )
        error = abs((density / 60).sum().item() - dots.shape[1])
        absolute += error
        squared += error**2
    return absolute / len(loader), (squared / len(loader)) ** 0.5


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/FSC-147"))
    parser.add_argument("--descriptions", type=Path, default=DESCRIPTIONS)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/paper-model.pth"))
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/countx/test"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)
    dataset = FSC147(args.data, args.split, args.descriptions)
    loader = DataLoader(dataset, batch_size=1, num_workers=args.workers,
                        pin_memory=device.type == "cuda")
    model = CounTX.from_checkpoint(args.checkpoint).to(device)
    mae, rmse = evaluate(model, loader, device)
    print(f"{args.split} ({len(dataset)} images)  MAE {mae:.4f}  RMSE {rmse:.4f}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "log.txt").open("a", encoding="utf-8") as log:
        print(json.dumps({"split": args.split, "MAE": mae, "RMSE": rmse}), file=log)


if __name__ == "__main__":
    main()

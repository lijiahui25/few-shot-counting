"""Evaluate an official or locally trained CounTR checkpoint on FSC-147."""

import argparse
import math
import random
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dataset import DENSITY_SCALE, FSC147
from .model import CounTR


@torch.inference_mode()
def validate(model, loader, device):
    """Use the fine-tuning protocol: square images and random shots per batch."""
    # The official fine-tuning loop keeps the model in training mode during validation.
    amp = device.type == "cuda"
    dtype = torch.float16 if amp else torch.float32
    absolute = squared = 0.0
    for images, boxes, targets in tqdm(loader, desc="Validation"):
        with torch.autocast(device.type, enabled=amp):
            output = model(images.to(device, dtype), boxes.to(device, dtype), random.randint(0, 3))
        predicted = output.sum((1, 2)) / DENSITY_SCALE
        actual = targets.to(device, dtype).sum((1, 2)) / DENSITY_SCALE
        # Weight each image equally even when the final batch is smaller.
        errors = (predicted - actual).float()
        absolute += errors.abs().sum().item()
        squared += errors.square().sum().item()
    return absolute / len(loader.dataset), math.sqrt(squared / len(loader.dataset))


def sliding_window(model, image, exemplars):
    width = image.shape[-1]
    if width < 384:
        image = F.pad(image, (0, 384 - width))
    last = image.shape[-1] - 384
    density = image.new_zeros(384, image.shape[-1])
    end = 0
    for start in [*range(0, last, 128), last]:
        window = model(image[..., start:start + 384], exemplars)[0].float()
        # Upstream averages each new overlap with the accumulated prediction.
        overlap = end - start
        density[:, start:end].lerp_(window[:, :overlap], 0.5)
        density[:, end:start + 384] = window[:, overlap:]
        end = start + 384
    return density[:, :width] / DENSITY_SCALE


@torch.inference_mode()
def predict_count(model, image, exemplars, positions, *, crop=True, normalize=True):
    """Predict a single [1, 3, 384, W] image. Positions use inclusive yxyx coordinates."""
    height, width = image.shape[-2:]
    small = any(y2 - y1 < 10 and x2 - x1 < 10 for y1, x1, y2, x2 in positions[:3])
    if crop and small:
        count = 0.0
        for column in range(3):
            for row in range(3):
                top, left = row * height // 3, column * width // 3
                tile = image[..., top:top + height // 3, left:left + width // 3]
                tile = F.interpolate(tile, (height, width), mode="bilinear", align_corners=False)
                density = sliding_window(model, tile, exemplars)
                count += density.sum().item()
    else:
        density = sliding_window(model, image, exemplars)
        count = density.sum().item()
    # The released script uses the last tile's map after nine-crop inference.
    if normalize and len(positions):
        masses = [density[y1:y2 + 1, x1:x2 + 1].sum() for y1, x1, y2, x2 in positions]
        # FSC_test_cross uses a fixed divisor even when the exemplar count varies.
        factor = sum(mass.item() for mass in masses) / 3
        if factor > 1.8:
            count /= factor
    return count


@torch.inference_mode()
def evaluate(model, loader, device, *, crop=True, normalize=True):
    model.eval()
    absolute = squared = 0.0
    total = 0
    for image, boxes, positions, target in tqdm(loader, desc="Evaluating"):
        count = predict_count(model, image.to(device), boxes.to(device), positions[0].tolist(),
                              crop=crop, normalize=normalize)
        error = count - target.item()
        absolute += abs(error)
        squared += error ** 2
        total += 1
    return absolute / total, math.sqrt(squared / total)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/FSC-147"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/FSC147.pth"))
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument(
        "--shots", "--box-bound", "--box_bound", type=int, default=-1,
        help="Maximum exemplars per image (negative for all, 0 for zero-shot)",
    )
    parser.add_argument("--no-crop", action="store_true")
    parser.add_argument("--no-normalize", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()

    model = CounTR.from_checkpoint(args.checkpoint).to(args.device)
    dataset = FSC147(args.data, args.split, shots=args.shots)
    loader = DataLoader(dataset, batch_size=1, num_workers=args.workers)
    mae, rmse = evaluate(model, loader, args.device, crop=not args.no_crop, normalize=not args.no_normalize)
    mode = "all exemplars" if args.shots < 0 else f"up to {args.shots} exemplars"
    print(f"{args.split} ({len(dataset)} images, {mode})  MAE {mae:.4f}  RMSE {rmse:.4f}")


if __name__ == "__main__":
    main()

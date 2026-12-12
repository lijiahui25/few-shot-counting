"""Evaluate CLIP-Count on full FSC-147 images using text prompts."""

import argparse
import math
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dataset import DENSITY_SCALE, FSC147
from .model import CLIPCount


@torch.no_grad()
def sliding_window(model, image, prompt):
    """Predict an unscaled density map for a single 3×384×W image."""
    width = image.shape[-1]
    # Upstream adds one extra stride even when the width is divisible by 128.
    padding = max(384 - width, 128 - width % 128)
    padded = F.pad(image, (0, padding))
    windows = padded.unfold(2, 384, 128).permute(2, 0, 1, 3)
    predictions = model(windows, [prompt] * len(windows)).float()
    alpha = torch.linspace(-3, 3, 256, device=image.device).sigmoid()
    density = torch.empty_like(padded[0])
    density[:, :384] = predictions[0]
    for index, patch in enumerate(predictions[1:], start=1):
        start = index * 128
        density[:, start:start + 256].lerp_(patch[:, :256], alpha)
        density[:, start + 256:start + 384] = patch[:, 256:]
    return density[:, :width] / DENSITY_SCALE


@torch.inference_mode()
def evaluate(model, loader, device, *, crops=False):
    model.eval()
    absolute = squared = 0.0
    for images, prompts, target in tqdm(loader, desc="Validation" if crops else "Evaluation"):
        images = images.to(device)
        if crops:
            predicted = model(images, prompts).sum((1, 2)) / DENSITY_SCALE
            counts = target.sum((1, 2)) / DENSITY_SCALE
        else:
            if len(images) != 1:
                raise ValueError("Full-image evaluation requires batch size 1")
            predicted = sliding_window(model, images[0], prompts[0]).sum()
            counts = target
        error = predicted.cpu() - counts
        absolute += error.abs().sum().item()
        squared += error.square().sum().item()
    size = len(loader.dataset)
    return absolute / size, math.sqrt(squared / size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/FSC-147"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/clipcount_pretrained.ckpt"))
    parser.add_argument("--clip-weights", type=Path, help="Local OpenAI ViT-B-16.pt")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    dataset = FSC147(args.data, args.split)
    loader = DataLoader(dataset, batch_size=1, num_workers=args.workers)
    model = CLIPCount.from_checkpoint(args.checkpoint, args.clip_weights).to(args.device)
    mae, rmse = evaluate(model, loader, args.device)
    print(f"{args.split} ({len(dataset)} images)  MAE {mae:.4f}  RMSE {rmse:.4f}")


if __name__ == "__main__":
    main()

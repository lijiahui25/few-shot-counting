import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F


def match_density_size(target: Tensor, output: Tensor) -> Tensor:
    """Resize supervision while preserving each image's count."""
    if target.shape[-2:] == output.shape[-2:]:
        return target
    resized = F.interpolate(target, output.shape[-2:], mode="bilinear", align_corners=False)
    total = resized.sum((-2, -1), keepdim=True)
    factor = target.sum((-2, -1), keepdim=True) / total.clamp_min(torch.finfo(total.dtype).tiny)
    return resized * torch.where(total > 0, factor, 1.0)


def density_loss(output: Tensor, target: Tensor) -> Tensor:
    return F.mse_loss(output, match_density_size(target, output))


def exemplar_targets(boxes: Tensor, output: Tensor, sigma: float = 8):
    """Cache slices and normalized Gaussian targets for one image's adaptation."""
    targets = []
    for _, y1, x1, y2, x2 in boxes.reshape(-1, 5).int().tolist():
        region = (slice(y1, y2), slice(x1, x2))
        h, w = output[0, 0][region].shape
        if not h or not w:
            raise ValueError("Empty exemplar region in adaptation loss")
        y, x = np.ogrid[:h, :w]
        kernel = np.exp(-((y - (h-1)/2)**2 + (x - (w-1)/2)**2) / (2 * sigma**2))
        kernel[kernel < np.finfo(kernel.dtype).eps * kernel.max()] = 0
        targets.append((region, output.new_tensor(kernel / kernel.sum())))
    return targets


def adaptation_losses(output: Tensor, targets) -> tuple[Tensor, Tensor]:
    min_count = output.new_zeros(())
    perturbation = output.new_zeros(())
    for region, gaussian in targets:
        crop = output[0, 0][region]
        min_count = min_count + (1 - crop.sum()).clamp_min(0).square()
        perturbation = perturbation + F.mse_loss(crop, gaussian)
    return min_count, perturbation

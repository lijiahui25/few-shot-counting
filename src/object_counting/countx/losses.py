"""Pixel loss from the official CounTX training loop."""

import numpy as np
import torch


def masked_mse(output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    # One Bernoulli mask shared by the batch. Do not renormalize by retained pixels.
    mask = np.random.binomial(n=1, p=0.8, size=(384, 384))
    mask = torch.from_numpy(mask).to(output.device)
    return (((output - target) ** 2 * mask) / (384 * 384)).sum() / output.shape[0]

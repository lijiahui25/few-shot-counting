"""Patch-text pretraining and masked density regression."""

import torch
from torch.nn import functional as F


def contrastive_loss(patches, text, density, temperature=0.07):
    target = F.interpolate(density[:, None], size=224, mode="nearest")
    positive = F.max_pool2d(target, 16).flatten(1) > 0
    # Compute exponentials in float32 even under autocast.
    scores = F.cosine_similarity(patches.float(), text.float(), dim=-1) / temperature
    weights = scores.exp()
    pos = weights.masked_fill(~positive, 0).sum(1) + 1e-5
    neg = weights.masked_fill(positive, 0).sum(1) + 1e-5
    return ((pos + neg).log() - pos.log()).mean()


def density_loss(prediction, density):
    # Upstream reduces MSE before applying the shared random mask.
    mask = torch.rand(density.shape[-2:], device=density.device) < 0.8
    return F.mse_loss(prediction.float(), density) * mask.float().mean()

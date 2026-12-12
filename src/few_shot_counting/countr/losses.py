"""Objectives used by the two FSC-147 training stages."""

import torch
from torch.nn import functional as F


def reconstruction_loss(prediction, images):
    # CounTR reconstructs all patches, including the visible half.
    patches = images.reshape(-1, 3, 24, 16, 24, 16).permute(0, 2, 4, 3, 5, 1)
    return F.mse_loss(prediction.float(), patches.reshape(-1, 576, 768))


def density_loss(prediction, target):
    # One spatial mask is shared by the entire batch, without renormalisation.
    keep = torch.rand(target.shape[-2:], device=target.device) < 0.8
    return ((prediction.float() - target).square() * keep).mean()

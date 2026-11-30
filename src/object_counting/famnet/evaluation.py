from copy import deepcopy

import torch
from tqdm import tqdm

from .losses import adaptation_losses, exemplar_targets
from .model import FamNet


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

# ------------------------------------------------------------------------
# Grounding DINO
# url: https://github.com/IDEA-Research/GroundingDINO
# Copyright (c) 2023 IDEA. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Conditional DETR model and criterion classes.
# Copyright (c) 2021 Microsoft. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Modified from DETR (https://github.com/facebookresearch/detr)
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from Deformable DETR (https://github.com/fundamentalvision/Deformable-DETR)
# Copyright (c) 2020 SenseTime. All Rights Reserved.
# ------------------------------------------------------------------------
"""CountGD's positive-token focal loss and matched L1 center loss."""

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import sigmoid_focal_loss

from . import config
from .matcher import build_matcher


def positive_tokens(ids, classes, width, device):
    """Mark the noun tokens and the inserted exemplar tokens before each period."""
    spans = torch.zeros(len(classes), width)
    begin = 1
    periods = [i for i, token in enumerate(ids) if token == 1012]
    if len(periods) != len(classes):
        raise ValueError("Prompt and training categories disagree")
    for category, end in enumerate(periods):
        spans[category, begin:end] = 1
        begin = end + 1
    return spans.to(device)


class SetCriterion(nn.Module):
    def __init__(self):
        super().__init__()
        self.matcher = build_matcher(config)
        suffixes = ["", "_interm", *(f"_{i}" for i in range(config.dec_layers - 1))]
        self.weight_dict = {
            key + suffix: weight
            for suffix in suffixes
            for key, weight in [("loss_ce", config.cls_loss_coef), ("loss_bbox", config.bbox_loss_coef)]
        }

    def layer_losses(self, layer, targets, maps, valid):
        logits = layer["pred_logits"]
        boxes = layer["pred_boxes"]
        positive = torch.zeros_like(logits)
        center_loss = boxes.new_zeros(())
        matches = 0
        for i, (target, mapping) in enumerate(zip(targets, maps)):
            sample = {"pred_logits": logits[i : i + 1], "pred_boxes": boxes[i : i + 1]}
            query, obj = self.matcher(sample, [target], mapping)[0]
            positive[i, query] = mapping[target["labels"][obj]]
            center_loss += (boxes[i, query, :2] - target["boxes"][obj, :2]).abs().sum()
            matches += len(query)
        mask = valid[:, None, :].expand_as(logits)
        focal_loss = sigmoid_focal_loss(
            logits[mask],
            positive[mask],
            alpha=config.focal_alpha,
            gamma=config.focal_gamma,
            reduction="sum",
        )
        # Saturated images can have more annotated centers than matched queries.
        return {
            "loss_ce": focal_loss / max(matches, 1),
            "loss_bbox": center_loss / max(sum(len(t["labels"]) for t in targets), 1),
        }

    def forward(self, outputs, targets, classes):
        logits = outputs["pred_logits"]
        maps = [
            positive_tokens(ids, names, logits.size(-1), logits.device)
            for ids, names in zip(outputs["token"]["input_ids"].tolist(), classes)
        ]
        layers = [("", outputs), ("_interm", outputs["interm_outputs"])]
        layers.extend((f"_{i}", layer) for i, layer in enumerate(outputs["aux_outputs"]))
        losses = {}
        for suffix, layer in layers:
            values = self.layer_losses(layer, targets, maps, outputs["text_mask"])
            losses.update({key + suffix: value for key, value in values.items()})
        return losses


def build_criterion():
    return SetCriterion()


# Original DINO helper. SetCriterion uses torchvision’s focal loss above.
def dino_sigmoid_focal_loss(
    inputs, targets, num_boxes, alpha: float = 0.25, gamma: float = 2, no_reduction=False
):
    """
    Loss used in RetinaNet for dense detection: https://arxiv.org/abs/1708.02002.
    Args:
        inputs: A float tensor of arbitrary shape.
                The predictions for each example.
        targets: A float tensor with the same shape as inputs. Stores the binary
                 classification label for each element in inputs
                (0 for the negative class and 1 for the positive class).
        alpha: (optional) Weighting factor in range (0,1) to balance
                positive vs negative examples. Default = -1 (no weighting).
        gamma: Exponent of the modulating factor (1 - p_t) to
               balance easy vs hard examples.
    Returns:
        Loss tensor
    """
    prob = inputs.sigmoid()
    ce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    p_t = prob * targets + (1 - prob) * (1 - targets)
    loss = ce_loss * ((1 - p_t) ** gamma)

    if alpha >= 0:
        alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
        loss = alpha_t * loss

    if no_reduction:
        return loss

    return loss.mean(1).sum() / num_boxes

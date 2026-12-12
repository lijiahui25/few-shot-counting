# ------------------------------------------------------------------------
# DINO
# Copyright (c) 2022 IDEA. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Modules to compute the matching cost and solve the corresponding LSAP.
# Copyright (c) 2021 Microsoft. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Modified from DETR (https://github.com/facebookresearch/detr)
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from Deformable DETR (https://github.com/fundamentalvision/Deformable-DETR)
# Copyright (c) 2020 SenseTime. All Rights Reserved.
# ------------------------------------------------------------------------


import torch
from scipy.optimize import linear_sum_assignment
from torch import nn


class HungarianMatcher(nn.Module):
    def __init__(self, cost_class, cost_bbox, alpha):
        super().__init__()
        self.cost_class = cost_class
        self.cost_bbox = cost_bbox
        self.alpha = alpha

    @torch.no_grad()
    def forward(self, outputs, targets, label_map):
        indices = []
        for logits, boxes, target in zip(outputs["pred_logits"], outputs["pred_boxes"], targets):
            prob = logits.sigmoid()
            negative = (1 - self.alpha) * prob.square() * -(1 - prob + 1e-8).log()
            positive = self.alpha * (1 - prob).square() * -(prob + 1e-8).log()
            # Compute each class cost once, even when hundreds of centers share a prompt.
            weights = label_map / label_map.sum(-1, keepdim=True).clamp(min=1)
            class_cost = (positive @ weights.T - negative @ weights.T)[:, target["labels"]]
            center_cost = torch.cdist(boxes[:, :2], target["boxes"][:, :2], p=1)
            cost = self.cost_class * class_cost + self.cost_bbox * center_cost
            query, obj = linear_sum_assignment(cost.cpu().numpy())
            indices.append(
                (torch.as_tensor(query, device=boxes.device), torch.as_tensor(obj, device=boxes.device))
            )
        return indices


def build_matcher(config):
    return HungarianMatcher(config.set_cost_class, config.set_cost_bbox, config.focal_alpha)

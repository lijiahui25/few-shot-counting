"""FamNet from Learning To Count Everything (Ranjan et al., CVPR 2021)."""
import hashlib
import math
from pathlib import Path
from typing import Self

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torchvision.models import ResNet50_Weights, resnet50


def _correlate(feature: Tensor, boxes: Tensor, stride: int) -> Tensor:
    """Return one three-scale correlation map per exemplar at this feature level."""
    height, width = feature.shape[-2:]
    starts = (boxes[:, 1:3] / stride).floor().clamp_min(0)
    ends = (boxes[:, 3:5] / stride).ceil() + 1
    ends[:, 0].clamp_(max=height)
    ends[:, 1].clamp_(max=width)
    sizes = ends - starts
    if (sizes <= 0).any():
        raise ValueError("Each exemplar must intersect the feature map")
    kernel_h, kernel_w = sizes.amax(0).int().tolist()
    regions = torch.cat((starts, ends), dim=1).int().tolist()
    kernels = []
    for y1, x1, y2, x2 in regions:
        crop = feature[:, :, y1:y2, x1:x2]
        kernels.append(F.interpolate(crop, (kernel_h, kernel_w), mode="bilinear", align_corners=False))
    kernels = torch.cat(kernels)
    maps = []
    for scale in (1.0, 0.9, 1.1):
        h, w = math.ceil(kernel_h * scale), math.ceil(kernel_w * scale)
        scaled = F.interpolate(kernels, (h, w), mode="bilinear", align_corners=False)
        # Upstream puts the extra padding on the left/top for even-sized kernels.
        padded = F.pad(feature, (w // 2, (w - 1) // 2, h // 2, (h - 1) // 2))
        maps.append(F.conv2d(padded, scaled).transpose(0, 1))
    return torch.cat(maps, dim=1)


class FamNet(nn.Module):
    """Map normalized BCHW images and B×1×M×5 boxes to B×1×H'×W' densities.

    Each exemplar is [0, y1, x1, y2, x2] in input pixels. H' and W' are
    rounded up to multiples of eight. Sum the spatial axes to obtain counts.
    """

    def __init__(self, *, pretrained: bool = True, backbone_path: Path | None = None):
        super().__init__()
        weights = ResNet50_Weights.IMAGENET1K_V1 if pretrained and backbone_path is None else None
        resnet = resnet50(weights=weights)
        if backbone_path is not None:
            # torchvision 0.5 shipped this specific ResNet as a legacy tar archive.
            with Path(backbone_path).open("rb") as f:
                legacy = hashlib.sha256(f.read()).hexdigest() == (
                    "19c8e3572231adff6824a2da93fd67b5986919a2e65f8b6007eab4edee220097"
                )
                f.seek(0)
                resnet.load_state_dict(torch.load(f, map_location="cpu", weights_only=not legacy))
        self.backbone = nn.ModuleDict({
            "stride8": nn.Sequential(*list(resnet.children())[:6]),
            "stride16": resnet.layer3,
        }).requires_grad_(False).eval()
        self.regressor = nn.Sequential(
            nn.Conv2d(6, 196, 7, padding=3), nn.ReLU(), nn.UpsamplingBilinear2d(scale_factor=2),
            nn.Conv2d(196, 128, 5, padding=2), nn.ReLU(), nn.UpsamplingBilinear2d(scale_factor=2),
            nn.Conv2d(128, 64, 3, padding=1), nn.ReLU(), nn.UpsamplingBilinear2d(scale_factor=2),
            nn.Conv2d(64, 32, 1), nn.ReLU(), nn.Conv2d(32, 1, 1), nn.ReLU(),
        )
        for layer in self.regressor:
            if isinstance(layer, nn.Conv2d):
                nn.init.normal_(layer.weight, std=0.001)
                nn.init.zeros_(layer.bias)

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        return self

    @torch.no_grad()
    def extract_features(self, images: Tensor, boxes: Tensor) -> Tensor:
        if (boxes.ndim != 4 or boxes.shape[0] != images.shape[0] or boxes.shape[1] != 1
                or boxes.shape[2] == 0 or boxes.shape[3] != 5):
            raise ValueError("Expected boxes of shape (batch, 1, exemplars, 5)")
        low = self.backbone["stride8"](images)
        high = self.backbone["stride16"](low)
        features = []
        for i, exemplars in enumerate(boxes[:, 0]):
            fine = _correlate(low[i:i+1], exemplars, 8)
            coarse = _correlate(high[i:i+1], exemplars, 16)
            coarse = F.interpolate(coarse, fine.shape[-2:], mode="bilinear", align_corners=False)
            features.append(torch.cat((fine, coarse), dim=1))
        return torch.stack(features)

    @staticmethod
    def predict_density(features: Tensor, regressor: nn.Module) -> Tensor:
        return torch.stack([regressor(sample).mean(dim=0) for sample in features])

    def forward(self, images: Tensor, boxes: Tensor) -> Tensor:
        return self.predict_density(self.extract_features(images, boxes), self.regressor)

    @classmethod
    def from_checkpoint(cls, path: Path, *, backbone_path: Path | None = None) -> Self:
        """Load a full state dict or the authors' regressor-only checkpoint."""
        state = torch.load(path, map_location="cpu", weights_only=True)
        if any(key.startswith("backbone.") for key in state):
            model = cls(pretrained=False)
            model.load_state_dict(state)
        else:
            model = cls(backbone_path=backbone_path)
            model.regressor.load_state_dict({k.removeprefix("regressor."): v for k, v in state.items()})
        return model

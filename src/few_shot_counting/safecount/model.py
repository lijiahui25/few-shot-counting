"""SAFECount for the official three-shot FSC-147 configuration."""
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, resnet18


class Backbone(nn.Module):
    def __init__(self, weights):
        super().__init__()
        network = resnet18(weights=weights)
        self.layer0 = nn.Sequential(network.conv1, network.bn1, network.relu, network.maxpool)
        self.layer1 = network.layer1
        self.layer2 = network.layer2
        self.layer3 = network.layer3

    def forward(self, image):
        first = self.layer1(self.layer0(image))
        second = self.layer2(first)
        third = self.layer3(second)
        return torch.cat([
            first, F.interpolate(second, scale_factor=2, mode="bilinear", align_corners=False),
            F.interpolate(third, scale_factor=4, mode="bilinear", align_corners=False),
        ], dim=1)


def crop_exemplars(feature, boxes):
    """Inclusive yxyx boxes, in input pixels; the feature stride is four."""
    scaled = boxes / 4
    starts = scaled[:, :2].floor().clamp_min(0)
    ends = scaled[:, 2:].ceil()
    regions = torch.cat((starts, ends), dim=1).long().tolist()
    return [feature[:, :, top:bottom + 1, left:right + 1] for top, left, bottom, right in regions]


def channel_norm(feature, norm):
    return norm(feature.permute(0, 2, 3, 1).contiguous()).permute(0, 3, 1, 2).contiguous()


class SimilarityWeightedAggregation(nn.Module):
    def __init__(self, channels=256, heads=8):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(channels)
        self.in_conv = nn.Conv2d(channels, channels, 1)
        self.out_conv = nn.Conv2d(channels, channels, 1)

    def forward(self, feature, exemplars):
        _, channels, height, width = feature.shape
        query = channel_norm(self.in_conv(feature), self.norm).reshape(self.heads, -1, height, width)
        values = [self.in_conv(F.adaptive_max_pool2d(roi, (3, 3))) for roi in exemplars]
        scores = []
        for value in values:
            keys = channel_norm(value, self.norm).reshape(self.heads, -1, 3, 3)
            scores.append(torch.cat([
                F.conv2d(q.unsqueeze(0), k.unsqueeze(0), padding=1)
                for q, k in zip(query, keys)
            ]))
        scores = (torch.cat(scores, dim=1) * (channels * 9) ** -0.5).exp()
        spatial = scores / scores.max(2, keepdim=True).values.max(3, keepdim=True).values
        exemplar = scores / scores.sum(1, keepdim=True)
        weights = spatial * exemplar

        result = 0
        for index, value in enumerate(values):
            kernels = value.reshape(self.heads, -1, 3, 3)
            weighted = [
                F.conv2d(weight[None, None], kernel.unsqueeze(1).flip(2, 3), padding=1)
                for weight, kernel in zip(weights[:, index], kernels)
            ]
            result = result + torch.cat(weighted)
        return self.out_conv(result.reshape_as(feature))


class SAFECountBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.aggt = SimilarityWeightedAggregation()
        self.conv1 = nn.Conv2d(256, 1024, 3, padding=1)
        self.conv2 = nn.Conv2d(1024, 256, 3, padding=1)
        self.norm1 = nn.LayerNorm(256)
        self.norm2 = nn.LayerNorm(256)

    def forward(self, feature, exemplars):
        feature = channel_norm(feature + self.aggt(feature, exemplars), self.norm1)
        update = self.conv2(F.leaky_relu(self.conv1(feature)))
        return channel_norm(feature + update, self.norm2)


class SAFECount(nn.Module):
    """Predict a [1, 1, H, W] density map from an image and inclusive yxyx boxes.

    Images are ImageNet-normalized RGB, with height and width divisible by 16.
    The FSC-147 recipe uses one 512 × 512 image per device and three exemplars.
    """
    def __init__(self, *, pretrained_backbone: bool = False):
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained_backbone else None
        self.backbone = Backbone(weights).requires_grad_(False).eval()
        self.in_conv = nn.Conv2d(448, 256, 1)
        self.blocks = nn.ModuleList(SAFECountBlock() for _ in range(4))
        self.regressor = nn.Sequential(
            nn.Conv2d(256, 128, 5, padding=2), nn.LeakyReLU(),
            nn.UpsamplingBilinear2d(scale_factor=2),
            nn.Conv2d(128, 64, 3, padding=1), nn.LeakyReLU(),
            nn.UpsamplingBilinear2d(scale_factor=2),
            nn.Conv2d(64, 32, 1), nn.LeakyReLU(), nn.Conv2d(32, 1, 1), nn.ReLU(),
        )
        for component in (self.in_conv, self.blocks, self.regressor):
            for layer in component.modules():
                if isinstance(layer, nn.Conv2d):
                    nn.init.normal_(layer.weight, std=0.001)
                    nn.init.zeros_(layer.bias)

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, image: Tensor, boxes: Tensor) -> Tensor:
        if image.ndim != 4 or image.shape[:2] != (1, 3):
            raise ValueError("Expected a single RGB image [1, 3, H, W]")
        if boxes.ndim != 3 or boxes.shape[0] != 1 or boxes.shape[2] != 4 or boxes.shape[1] == 0:
            raise ValueError("Expected exemplar boxes [1, K, 4] with K >= 1")
        height, width = image.shape[-2:]
        if min(height, width) < 32 or height % 16 or width % 16:
            raise ValueError("Image dimensions must be multiples of 16 and at least 32")
        boxes = boxes[0].to(dtype=torch.float64, device="cpu")
        feature = self.in_conv(self.backbone(image))
        exemplars = crop_exemplars(feature, boxes)
        for scale in (0.8, 1.2):
            h = int(height * scale) // 16 * 16
            w = int(width * scale) // 16 * 16
            resized = F.interpolate(image, size=(h, w), mode="bilinear", align_corners=False)
            factors = boxes.new_tensor([h / height, w / width, h / height, w / width])
            exemplars.extend(crop_exemplars(self.in_conv(self.backbone(resized)), boxes * factors))
        feature = self.blocks[0](feature, exemplars)
        for block in self.blocks[1:]:
            feature = block(feature, crop_exemplars(feature, boxes))
        return self.regressor(feature)

    @classmethod
    def from_checkpoint(cls, path: Path):
        """Load native weights or the authors' full DataParallel state dict."""
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        state = checkpoint.get("state_dict", checkpoint)
        weights = {}
        for name, tensor in state.items():
            name = name.removeprefix("module.")
            # Upstream also registers the entire ResNet (aliasing layers 0–3),
            # plus an unused fourth stage and classification head.
            if name.startswith(("backbone.resnet.", "backbone.layer4.")):
                continue
            name = name.removeprefix("safecount.").removeprefix("count_regressor.")
            weights[name] = tensor
        model = cls()
        model.load_state_dict(weights, strict=True)
        return model

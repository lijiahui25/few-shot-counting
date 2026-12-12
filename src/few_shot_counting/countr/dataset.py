"""FSC-147 input pipelines for MAE, supervised counting and full-image evaluation."""

import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T
from torchvision.transforms import functional as TF

DENSITY_SCALE = 60.0

pretrain_transform = T.Compose([
    T.RandomResizedCrop(384, scale=(0.2, 1.0), interpolation=T.InterpolationMode.BICUBIC),
    T.RandomHorizontalFlip(),
    T.ToTensor(),
])
appearance = T.Compose([T.ColorJitter(0.25, 0.15, 0.15, 0.15), T.GaussianBlur((7, 9))])


def dot_map(points, size):
    density = np.zeros((size, size), dtype=np.float32)
    inside = ((points >= 0) & (points < size)).all(axis=1)
    x, y = points[inside].astype(int).T
    density[y, x] = 1
    return torch.from_numpy(density)


def augment_image(image, points):
    import imgaug.augmenters as iaa
    from imgaug.augmentables import KeypointsOnImage

    noise = torch.from_numpy(np.random.normal(0, 0.1, image.shape))
    pixels = appearance((image + noise).clamp(0, 1)).permute(1, 2, 0).numpy()
    keypoints = KeypointsOnImage.from_xy_array(points, shape=pixels.shape)
    transform = iaa.Sequential([
        iaa.Affine(rotate=(-15, 15), scale=(0.8, 1.2), shear=(-10, 10),
                   translate_percent={"x": (-0.2, 0.2), "y": (-0.2, 0.2)})
    ])
    pixels, keypoints = transform(image=pixels, keypoints=keypoints)
    image = TF.to_tensor(pixels)
    points = np.floor(keypoints.to_xy_array())
    if random.random() > 0.5:
        image = TF.hflip(image)
        points[:, 0] = image.shape[2] - 1 - points[:, 0]
    return image, points


def blend_tiles(first, second, border, axis):
    """Crossfade the padded margins using the original one-pixel seam offsets."""
    first = first.movedim(axis, -1)
    second = second.movedim(axis, -1)
    left = first[..., border:-border].clone()
    right = second[..., border:-border].clone()
    alpha = torch.arange(1, border + 1, dtype=first.dtype) / (2 * border)
    left[..., -border:] = torch.lerp(left[..., -border:], second[..., 1:border + 1], alpha)
    right[..., :border] = torch.lerp(right[..., :border], first[..., -border - 1:-1], alpha.flip(0))
    return torch.cat((left, right), dim=-1).movedim(-1, axis)


class FSC147(Dataset):
    def __init__(self, root: Path, split: str, *, stage="eval", augment=True, shots=-1):
        if stage not in {"pretrain", "finetune", "validation", "eval"}:
            raise ValueError(f"Unknown CounTR stage: {stage}")
        root = Path(root)
        media = root if (root / "images_384_VarV2").is_dir() else root / "FSC147_384_V2"
        self.images = media / "images_384_VarV2"
        self.ids = json.loads((root / "Train_Test_Val_FSC_147.json").read_text())[split]
        if stage in {"finetune", "validation"}:
            # Mosaic sources are drawn from the original split order.
            self.sources = self.ids.copy()
            random.shuffle(self.ids)
        self.stage = stage
        self.augment = augment
        self.shots = 3 if stage != "eval" else (None if shots < 0 else shots)
        if stage != "pretrain":
            annotations = json.loads((root / "annotation_FSC147_384.json").read_text())
            self.annotations = {name: annotations[name] for name in self.ids}
        if stage == "finetune" and augment:
            lines = (root / "ImageClasses_FSC147.txt").read_text().splitlines()
            self.classes = dict(line.split(maxsplit=1) for line in lines if line.strip())

    def __len__(self):
        return len(self.ids)

    def read_image(self, name):
        with Image.open(self.images / name) as image:
            return image.convert("RGB")

    def resized(self, name):
        image = self.read_image(name)
        w, h = image.size
        if self.stage == "validation":
            height = width = 384
        elif self.stage == "eval":
            height, width = 384, max(16, int(w / h * 24) * 16)
        elif min(h, w) < 384:
            scale = 384 / min(h, w)
            height, width = round(h * scale), round(w * scale)
        else:
            height, width = h // 16 * 16, w // 16 * 16
        image = TF.to_tensor(TF.resize(image, [height, width]))
        scale = np.array([width / w, height / h])
        points = np.asarray(self.annotations[name]["points"]).reshape(-1, 2)
        points = np.clip(np.floor(points * scale), 0, [width - 1, height - 1])
        return image, points, scale

    def mosaic(self, name, image, points):
        mixed = len(points) < 70
        border = random.randint(10, 20)
        target = random.randint(0, 3 if random.random() > 0.25 else 4) if mixed else None
        size = 192 + 2 * border
        tiles, maps = [], []
        for i in range(4):
            source = random.choice(self.sources) if mixed and i != target else name
            if source == name:
                tile, dots = image, points
            else:
                tile, dots, _ = self.resized(source)
            side = random.randint(250 if mixed else 150, 384)
            left = random.randint(0, tile.shape[2] - side)
            top = random.randint(0, tile.shape[1] - side)
            tile = TF.crop(tile, top, left, side, side)
            dots = dots - (left, top)
            tiles.append(TF.resize(tile, [size, size]))
            if self.classes[source] != self.classes[name]:
                dots = dots[:0]
            mask = dot_map(dots * size / side, size)
            maps.append(mask[border:-border, border:-border])
        left = blend_tiles(tiles[0], tiles[1], border, 1)
        right = blend_tiles(tiles[2], tiles[3], border, 1)
        density = torch.cat([torch.cat(maps[:2]), torch.cat(maps[2:])], 1)
        return blend_tiles(left, right, border, 2), density, mixed

    def __getitem__(self, index):
        name = self.ids[index]
        if self.stage == "pretrain":
            image = self.read_image(name)
            return pretrain_transform(TF.resize(image, [image.height // 16 * 16, image.width // 16 * 16]))

        image, points, scale = self.resized(name)
        boxes, positions = [], []
        for box in self.annotations[name]["box_examples_coordinates"][:self.shots]:
            (x1, y1), (x2, y2) = (np.array([box[0], box[2]]) * scale).astype(int)
            positions.append([y1, x1, y2, x2])
            crop = image[:, y1:y2 + 1, x1:x2 + 1]
            boxes.append(TF.resize(crop, [64, 64], antialias=self.stage != "eval"))
        exemplars = torch.stack(boxes) if boxes else torch.empty(0, 3, 64, 64)
        if self.stage == "eval":
            return image, exemplars, torch.tensor(positions).reshape(-1, 4), len(points)

        from scipy.ndimage import gaussian_filter

        if self.stage == "validation":
            density = gaussian_filter(dot_map(points, 384).numpy(), sigma=4, radius=7)
            return image, exemplars, torch.from_numpy(density) * DENSITY_SCALE

        mixed = False
        mosaic = random.random() < 0.25
        if self.augment:
            # Upstream consumes the affine and flip draws even for mosaics,
            # then builds those tiles from the original resized images.
            augmented, transformed = augment_image(image, points)
        if self.augment and mosaic:
            image, density, mixed = self.mosaic(name, image, points)
        else:
            left = random.randint(0, image.shape[2] - 384)
            top = random.randint(0, image.shape[1] - 384) if self.augment else 0
            if self.augment:
                image, points = augmented, transformed
            image = TF.crop(image, top, left, 384, 384)
            density = dot_map(points - (left, top), 384)
        blurred = gaussian_filter(density.numpy(), sigma=1)
        return image.float(), exemplars, torch.from_numpy(blurred) * DENSITY_SCALE, mixed

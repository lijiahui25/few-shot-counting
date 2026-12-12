"""Text-guided FSC-147 samples using class names and point annotations."""

import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter
from torch.utils.data import Dataset
from torchvision import transforms as T
from torchvision.transforms import functional as TF

from few_shot_counting.countr.dataset import DENSITY_SCALE, blend_tiles, dot_map

appearance = T.Compose([T.ColorJitter(0.3, 0.15, 0.2, 0.2), T.GaussianBlur((7, 9))])


def augment_image(image, points):
    """Apply the reference noise, appearance and geometry transforms before cropping."""
    import imgaug as ia
    import imgaug.augmenters as iaa

    noise = torch.from_numpy(np.random.normal(0, 0.1, image.shape))
    pixels = appearance((image + noise).clamp(0, 1)).permute(1, 2, 0).numpy()
    keypoints = ia.KeypointsOnImage.from_xy_array(points, shape=pixels.shape)
    affine = iaa.Sequential([
        iaa.Affine(
            rotate=(-15, 15), scale=(0.8, 1.2), shear=(-10, 10),
            translate_percent={"x": (-0.2, 0.2), "y": (-0.2, 0.2)},
            mode=ia.ALL,
        )
    ])
    pixels, keypoints = affine(image=pixels, keypoints=keypoints)
    image = TF.to_tensor(pixels).float()
    # Upstream rasterizes the transformed points before flipping the binary map.
    points = np.floor(keypoints.to_xy_array())
    if random.random() > 0.5:
        image = TF.hflip(image)
        points[:, 0] = image.shape[2] - 1 - points[:, 0]
    if random.random() > 0.5:
        image = TF.vflip(image)
        points[:, 1] = image.shape[1] - 1 - points[:, 1]
    return image, points


def self_mosaic(image, points):
    """Make four crops of the same class and blend their overlapping edges."""
    border = random.randint(10, 20)
    size = 192 + 2 * border
    tiles, maps = [], []
    for _ in range(4):
        side = random.randint(150, 384)
        left = random.randint(0, image.shape[2] - side)
        top = random.randint(0, image.shape[1] - side)
        tile = TF.crop(image, top, left, side, side)
        # The release appends the resized tile, without the jittered/blurred copy.
        tiles.append(TF.resize(tile, [size, size]))
        dots = points - (left, top)
        mask = dot_map(dots * size / side, size)
        maps.append(mask[border:-border, border:-border])
    left = blend_tiles(tiles[0], tiles[1], border, 1)
    right = blend_tiles(tiles[2], tiles[3], border, 1)
    return blend_tiles(left, right, border, 2), torch.cat([torch.cat(maps[:2]), torch.cat(maps[2:])], 1)


class FSC147(Dataset):
    def __init__(self, root: Path, split: str, *, crop=False, augment=True):
        root = Path(root)
        self.images = root / "images_384_VarV2"
        if not self.images.is_dir():
            self.images = root / "FSC147_384_V2" / "images_384_VarV2"
        dataset = "FSC147"
        if (root / "FSC_147").is_dir():
            root = root / "FSC_147"
            dataset = "FSC_147"
        self.ids = json.loads((root / "Train_Test_Val_FSC_147.json").read_text())[split]
        annotations = json.loads((root / f"annotation_{dataset}_384.json").read_text())
        self.points = {name: np.asarray(annotations[name]["points"]).reshape(-1, 2) for name in self.ids}
        lines = (root / f"ImageClasses_{dataset}.txt").read_text().splitlines()
        self.classes = dict(line.strip().split(maxsplit=1) for line in lines if line.strip())
        self.crop = crop or split == "train"
        self.augment = augment and split == "train"

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        name = self.ids[index]
        prompt = self.classes[name]
        with Image.open(self.images / name) as source:
            w, h = source.size
            width = max(16, int(w / h * 24) * 16)
            image = TF.to_tensor(TF.resize(source.convert("RGB"), [384, width]))
        points = np.floor(self.points[name] * [width / w, 384 / h])
        points = np.clip(points, 0, [width - 1, 383])
        if not self.crop:
            # The reference evaluation constructs a binary dot map before smoothing.
            return image, prompt, len(np.unique(points, axis=0))

        if width < 384:
            image = TF.pad(image, [0, 0, 384 - width, 0])
        chance = random.random() if self.augment else 1.0
        if chance < 0.3:
            image, dots = self_mosaic(image, points)
        else:
            if chance < 0.5:
                image, points = augment_image(image, points)
            left = random.randint(0, image.shape[2] - 384)
            image = image[:, :, left:left + 384]
            dots = dot_map(points - (left, 0), 384)
        density = gaussian_filter(dots.numpy(), sigma=1)
        return image, prompt, torch.from_numpy(density) * DENSITY_SCALE

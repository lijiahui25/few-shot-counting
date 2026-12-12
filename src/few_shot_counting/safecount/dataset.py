"""FSC-147 data and augmentations for the SAFECount training recipe."""
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF


def jitter(image):
    operations = []
    for transform, lower, upper in (
        (TF.adjust_brightness, 0.8, 1.2), (TF.adjust_contrast, 0.8, 1.2),
        (TF.adjust_saturation, 0.8, 1.2), (TF.adjust_hue, -0.2, 0.2),
    ):
        if random.random() < 0.5:
            operations.append((transform, random.uniform(lower, upper)))
    random.shuffle(operations)
    for transform, factor in operations:
        image = transform(image, factor)
    return image


class FSC147(Dataset):
    def __init__(self, root: Path, split: str, *, augment: bool = False):
        root = Path(root)
        media = root if (root / "images_384_VarV2").is_dir() else root / "FSC147_384_V2"
        self.images = media / "images_384_VarV2"
        self.densities = media / "gt_density_map_adaptive_384_VarV2"
        self.ids = json.loads((root / "Train_Test_Val_FSC_147.json").read_text())[split]
        annotations = json.loads((root / "annotation_FSC147_384.json").read_text())
        self.boxes = {
            name: [[b[0][1], b[0][0], b[2][1], b[2][0]]
                   for b in annotations[name]["box_examples_coordinates"]]
            for name in self.ids
        }
        self.augment = augment

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        name = self.ids[index]
        image = cv2.imread(str(self.images / name))
        if image is None:
            raise OSError(f"Cannot read {self.images / name}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        height, width = image.shape[:2]
        image = cv2.resize(image, (512, 512))
        if self.augment and random.random() < 0.5:
            gamma = random.uniform(0.8, 1.25)
            lut = (np.power(np.arange(256) / 255.0, 1 / gamma) * 255).astype(np.uint8)
            image = cv2.LUT(image, lut)
        image = Image.fromarray(image)

        density = np.load((self.densities / name).with_suffix(".npy"))
        count = density.sum()
        density = cv2.resize(density, (512, 512))
        if count != 0:
            density *= count / density.sum()
        density = Image.fromarray(density)
        scale = torch.tensor([512 / height, 512 / width] * 2, dtype=torch.float64)
        boxes = (torch.tensor(self.boxes[name]) * scale).trunc()
        if self.augment:
            if torch.rand(1).item() < 0.5:
                image, density = TF.hflip(image), TF.hflip(density)
                boxes[:, [1, 3]] = 512 - boxes[:, [3, 1]]
            image = jitter(image)
        return {
            "filename": name, "height": height, "width": width, "boxes": boxes,
            "image": TF.normalize(TF.to_tensor(image), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            "density": TF.to_tensor(density),
        }

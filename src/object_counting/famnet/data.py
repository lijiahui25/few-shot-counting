"""FSC-147 V2 preprocessing used by FamNet."""
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF


class FSC147(Dataset):
    def __init__(self, root: Path, split: str, with_density: bool = False):
        root = Path(root)
        splits = json.loads((root / "Train_Test_Val_FSC_147.json").read_text())
        self.ids = splits[split]
        self.annotations = json.loads((root / "annotation_FSC147_384.json").read_text())
        media = root if (root / "images_384_VarV2").is_dir() else root / "FSC147_384_V2"
        self.images = media / "images_384_VarV2"
        self.densities = media / "gt_density_map_adaptive_384_VarV2"
        self.with_density = with_density

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        name = self.ids[index]
        annotation = self.annotations[name]
        with Image.open(self.images / name) as source:
            image = source.convert("RGB")
        width, height = image.size
        scale = min(1.0, 1584 / max(width, height))
        if scale < 1:
            height, width = (8 * int(v * scale / 8) for v in (height, width))
            image = TF.resize(image, [height, width])
        boxes = []
        for corners in annotation["box_examples_coordinates"]:
            x1, y1 = corners[0]
            x2, y2 = corners[2]
            boxes.append([0, *(int(v * scale) for v in (y1, x1, y2, x2))])
        sample = {
            "image": TF.normalize(TF.to_tensor(image), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            "boxes": torch.tensor(boxes, dtype=torch.float32).unsqueeze(0),
            "count": len(annotation["points"]),
        }
        if self.with_density:
            density = np.load((self.densities / name).with_suffix(".npy")).astype(np.float32)
            if scale < 1:
                count = density.sum()
                density = cv2.resize(density, (width, height))
                resized_count = density.sum()
                if resized_count > 0:
                    density *= count / resized_count
            sample["density"] = torch.from_numpy(density).unsqueeze(0)
        return sample

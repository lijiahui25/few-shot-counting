"""FSC-147 with the original per-image FSC-147-D descriptions."""

import json
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

from .tokenizer import tokenize

DESCRIPTIONS = Path(__file__).with_name("FSC-147-D.json")

# The old torchvision antialias="warn" meant False for tensor input.
preprocess = T.Compose([
    T.Resize(224, interpolation=T.InterpolationMode.BICUBIC, antialias=False),
    T.Normalize(
        mean=(0.48145466, 0.4578275, 0.40821073),
        std=(0.26862954, 0.26130258, 0.27577711),
    ),
])


class FSC147(Dataset):
    def __init__(self, root: Path, split: str, descriptions: Path = DESCRIPTIONS):
        root = Path(root)
        base = root / "FSC147_384_V2"
        if not base.is_dir():
            base = root
        self.images = base / "images_384_VarV2"
        self.densities = base / "gt_density_map_adaptive_384_VarV2"
        self.names = json.loads((root / "Train_Test_Val_FSC_147.json").read_text())[split]
        self.annotations = json.loads((root / "annotation_FSC147_384.json").read_text())
        self.descriptions = json.loads(descriptions.read_text())
        self.transform = None
        if split == "train":
            from .augmentation import ProcessTrainImage

            classes = {}
            for line in (root / "ImageClasses_FSC147.txt").read_text().splitlines():
                name, *words = line.split()
                classes[name] = words
            self.transform = ProcessTrainImage(
                self.images, self.annotations, self.descriptions, classes, self.names
            )

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        name = self.names[index]
        text = self.descriptions[name]["text_description"]
        dots = np.array(self.annotations[name]["points"])
        with Image.open(self.images / name) as image:
            if self.transform is not None:
                density = np.load(self.densities / Path(name).with_suffix(".npy"))
                sample = self.transform({
                    "image": image, "text": text, "dots": dots, "id": name,
                    "gt_density": density.astype("float32"),
                })
                return preprocess(sample["image"]), sample["gt_density"], sample["text"]

            width, height = image.size
            resized = T.Resize((height // 16 * 16, width // 16 * 16))(image)
            return T.ToTensor()(resized), dots, tokenize(text).squeeze(0)

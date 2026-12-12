"""FSC-147 points, exemplar boxes and CountGD's released per-image prompts."""

import json
import random
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset

from . import config, transforms as T
from .misc import nested_tensor_from_tensor_list


class FSC147(Dataset):
    def __init__(self, root, split, *, corrected=True):
        root = Path(root)
        self.images = root / "FSC147_384_V2" / "images_384_VarV2"
        self.names = json.loads((root / "Train_Test_Val_FSC_147.json").read_bytes())[split]
        self.training = split == "train"
        raw = dict(
            line.split("\t", 1) for line in (root / "ImageClasses_FSC147.txt").read_text().splitlines()
        )
        prompts = json.loads(Path(__file__).with_name("class_names.json").read_bytes())
        annotations = json.loads((root / "annotation_FSC147_384.json").read_bytes())
        self.records = []
        for name in self.names:
            category = prompts["images"].get(name, prompts["classes"][raw[name]])
            if name == "7611.jpg" and not corrected:
                category = "lego"
            anno = annotations[name]
            exemplars = [b[0] + b[2] for b in anno["box_examples_coordinates"]]
            if not self.training:
                exemplars = exemplars[:3]
            if corrected and name == "7171.jpg" and split == "test":
                exemplars = []
            self.records.append((category, anno["points"], exemplars))
        # FSC-147 train_label_map.json assigns string IDs in alphabetical order.
        self.classes = sorted({category for category, _, _ in self.records})
        self.label_ids = {name: str(i) for i, name in enumerate(self.classes)}
        self.label_index = set(self.label_ids.values())
        normalize = T.Compose([T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        resize = T.RandomResize(config.data_aug_scales, max_size=1333)
        if self.training:
            crop = T.Compose([T.RandomResize([400, 500, 600]), T.RandomSizeCrop(384, 600), resize])
            self.transform = T.Compose(
                [T.RandomHorizontalFlip(), T.RandomSelect(resize, crop), normalize]
            )
        else:
            self.transform = T.Compose([T.RandomResize([800], max_size=1333), normalize])

    def training_classes(self, category):
        # Each FSC-147 image has one positive class. Python 3.11 requires a
        # sequence for random.sample, preserving the ODVG set iteration order.
        labels = [self.label_ids[category]]
        negatives = self.label_index.difference(set(labels))
        count = min(len(negatives), config.max_labels - len(labels))
        if count > 0:
            labels.extend(random.sample(tuple(negatives), count))
        for i in range(len(labels) - 1, 0, -1):
            j = random.randint(0, i)
            labels[i], labels[j] = labels[j], labels[i]
        return [self.classes[int(label)] for label in labels]

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        name = self.names[index]
        category, points, coordinates = self.records[index]
        points = torch.tensor(points, dtype=torch.float32).reshape(-1, 2)
        boxes = torch.cat((points - 1, points + 1), dim=1)
        exemplars = torch.tensor(coordinates, dtype=torch.float32).reshape(-1, 4)
        classes = self.training_classes(category) if self.training else [category]
        label = classes.index(category)
        with Image.open(self.images / name) as source:
            image = source.convert("RGB")
        target = dict(
            name=name,
            caption=" . ".join(classes) + " .",
            classes=classes,
            class_index=label,
            count=len(boxes),
            boxes=boxes,
            exemplars=exemplars,
            labels=torch.full((len(boxes),), label, dtype=torch.long),
            size=torch.tensor([image.height, image.width]),
        )
        return self.transform(image, target)


def collate(batch):
    images, targets = zip(*batch)
    return nested_tensor_from_tensor_list(images), targets

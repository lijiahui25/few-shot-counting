"""Evaluate CountGD on the FSC-147 validation or test split."""

import argparse
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from .cuda_ops import load_cuda_ops
from .dataset import FSC147, collate
from .misc import nested_tensor_from_tensor_list
from .model import build_model, load_weights


def detections(output, index, threshold):
    logits = output["pred_logits"][index].sigmoid()
    end = (output["token"]["input_ids"][index] == 1012).nonzero()[0, 0].item()
    keep = (logits.amax(-1) > threshold) & (logits[:, 1:end] > 0).all(-1)
    return output["pred_boxes"][index, keep, :2]


def windows(length, size, overlap):
    if size <= overlap:
        raise ValueError("CountGD crop size must exceed the overlap")
    # The release enters each axis loop only if the first window ends
    # strictly inside the image. Shift the final window back to the edge.
    if size >= length:
        return []
    last = length - size
    starts = [*range(0, last, size - overlap), last]
    return [(start, start + size) for start in starts]


def cropped_count(model, image, exemplars, caption, threshold):
    height, width = image.shape[-2:]
    obj_w, obj_h = (exemplars[:, 2:] - exemplars[:, :2]).mean(0).int().tolist()
    xs = windows(width, 4 * obj_w, round(1.25 * obj_w))
    ys = windows(height, 4 * obj_h, round(1.25 * obj_h))
    if not xs or not ys:
        raise RuntimeError(
            f"No CountGD crops for {width}x{height} image with {4 * obj_w}x{4 * obj_h} window"
        )
    h, w = ys[0][1], xs[0][1]
    side = min(800, round(1333 * min(h, w) / max(h, w)))
    new_size = [side, int(side * w / h)] if h <= w else [int(side * h / w), side]
    grid = [(row, col) for row in range(len(ys)) for col in range(len(xs))]
    count = 0.0
    for start in range(0, len(grid), 10):
        batch = grid[start:start + 10]
        patches = []
        for row, col in batch:
            top, bottom = ys[row]
            left, right = xs[col]
            patch = image[:, top:bottom, left:right]
            patches.append(TF.resize(patch, new_size, InterpolationMode.BILINEAR))
        output = model(
            nested_tensor_from_tensor_list(patches),
            [exemplars] * len(batch),
            [[0]] * len(batch),
            captions=[caption] * len(batch),
            cropped=True,
            orig_img=image,
            crop_width=w,
            crop_height=h,
        )
        for index, (row, col) in enumerate(batch):
            top, left = ys[row][0], xs[col][0]
            points = detections(output, index, threshold)
            x = points[:, 0] * w
            y = points[:, 1] * h
            # The release assigns each detection 1, 1/2 or 1/4 according
            # to whether its center overlaps a neighbor along each axis.
            overlap_x = torch.zeros_like(x, dtype=torch.bool)
            overlap_y = torch.zeros_like(y, dtype=torch.bool)
            if col > 0:
                overlap_x |= x < xs[col - 1][1] - left
            if col + 1 < len(xs):
                overlap_x |= x >= xs[col + 1][0] - left
            if row > 0:
                overlap_y |= y < ys[row - 1][1] - top
            if row + 1 < len(ys):
                overlap_y |= y >= ys[row + 1][0] - top
            count += ((1 - 0.5 * overlap_x) * (1 - 0.5 * overlap_y)).sum().item()
    return count


def sam_count(predictor, image, exemplars, points, count):
    height, width = image.shape[-2:]
    xy = points.cpu() * torch.tensor([width, height])
    per_exemplar = []
    ready = False
    for box in exemplars.cpu():
        inside = ((xy > box[:2]) & (xy < box[2:])).all(-1).sum().item()
        if inside >= 2:
            if not ready:
                rgb = image.cpu() * torch.tensor([0.229, 0.224, 0.225])[:, None, None]
                rgb += torch.tensor([0.485, 0.456, 0.406])[:, None, None]
                predictor.set_image(
                    (rgb.clamp(0, 1) * 255).byte().permute(1, 2, 0).contiguous().numpy()
                )
                ready = True
            masks, _, _ = predictor.predict(box=box.numpy()[None], multimask_output=False)
            pixels = xy.round().long()
            valid = ((pixels >= 0) & (pixels < torch.tensor([width, height]))).all(-1)
            x, y = pixels[valid].T
            inside = int(masks[0, y.numpy(), x.numpy()].sum())
        per_exemplar.append(inside)
    if sum(n >= 2 for n in per_exemplar) >= 2:
        return count / (sum(per_exemplar) / len(per_exemplar))
    return count


@torch.inference_mode()
def evaluate(
    model, loader, device, *, threshold=0.23, shots=3, no_text=False, crop=False, predictor=None
):
    model.eval()
    abs_error = squared_error = total = 0
    for images, targets in loader:
        # Individual prompts can have different numbers of visual exemplars.
        for image, target in zip(images.to_img_list(), targets):
            image = image.to(device)
            exemplars = target["exemplars"][:shots].to(device)
            caption = " ." if no_text else target["caption"]
            if no_text and not len(exemplars):
                raise ValueError(
                    f"No prompt remains for {target['name']}. Use uncorrected exemplars for exemplar-only evaluation."
                )
            output = model(
                nested_tensor_from_tensor_list([image]), [exemplars], [[0]], captions=[caption]
            )
            points = detections(output, 0, threshold)
            count = len(points)
            if crop and count == model.num_queries and len(exemplars):
                count = cropped_count(model, image, exemplars, caption, threshold)
            # The release calibrates the crop total using detections from the full image.
            if predictor is not None and len(exemplars):
                count = sam_count(predictor, image, exemplars, points, count)
            err = count - target["count"]
            abs_error += abs(err)
            squared_error += err * err
            total += 1
    return abs_error / total, math.sqrt(squared_error / total)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/FSC-147"))
    parser.add_argument("--text-encoder", required=True)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--exemplars", type=int, choices=range(4), default=3)
    parser.add_argument("--no-text", action="store_true")
    parser.add_argument(
        "--uncorrected", action="store_true", help="Use original FSC-147 test prompts and exemplars"
    )
    parser.add_argument("--crop", action="store_true", help="Apply adaptive crops at query saturation")
    parser.add_argument("--sam-checkpoint", type=Path, help="Enable SAM ViT-H test-time normalization")
    parser.add_argument("--threshold", type=float, default=0.23)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.no_text and not args.exemplars:
        parser.error("Choose at least one prompt modality")
    if args.no_text and args.split == "test" and not args.uncorrected:
        parser.error(
            "Exemplar-only testing needs --uncorrected because 7171.jpg has no corrected exemplar"
        )
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1")
    if torch.device(args.device).type == "cuda":
        print(f"CountGD CUDA extension: {load_cuda_ops().__file__}", flush=True)
    model = build_model(args.text_encoder)
    load_weights(model, args.checkpoint)
    model.to(args.device)
    predictor = None
    if args.sam_checkpoint:
        from segment_anything import SamPredictor, sam_model_registry

        sam = sam_model_registry["vit_h"](checkpoint=str(args.sam_checkpoint))
        predictor = SamPredictor(sam.to(args.device).eval())
    dataset = FSC147(args.data, args.split, corrected=not args.uncorrected)
    loader = DataLoader(dataset, num_workers=args.workers, collate_fn=collate)
    mae, rmse = evaluate(
        model,
        loader,
        args.device,
        threshold=args.threshold,
        shots=args.exemplars,
        no_text=args.no_text,
        crop=args.crop,
        predictor=predictor,
    )
    print(f"{args.split} ({len(dataset)} images) MAE {mae:.3f} RMSE {rmse:.3f}")


if __name__ == "__main__":
    main()

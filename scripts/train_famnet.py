"""Train FamNet on FSC-147, selecting the checkpoint by validation MAE."""
import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from object_counting.famnet import FamNet
from object_counting.famnet.data import FSC147
from object_counting.famnet.evaluation import evaluate
from object_counting.famnet.losses import density_loss
from object_counting.famnet.runs import new_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/FSC-147"))
    parser.add_argument("--output", type=Path, help="Explicit checkpoint path (default: a new timestamped run)")
    parser.add_argument("--backbone", type=Path, help="Local ImageNet ResNet-50 V1 weights")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=1500)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()

    train = DataLoader(FSC147(args.data, "train", with_density=True), batch_size=1,
                       shuffle=True, num_workers=args.workers)
    val = DataLoader(FSC147(args.data, "val"), batch_size=1, num_workers=args.workers)
    model = FamNet(backbone_path=args.backbone).to(args.device)
    optimizer = torch.optim.Adam(model.regressor.parameters(), lr=args.lr)
    best = float("inf")
    output = args.output or new_checkpoint()
    print(f"Saving best checkpoint to {output}", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = absolute = squared = 0.0
        for sample in tqdm(train, desc=f"Epoch {epoch}"):
            density = model(sample["image"].to(args.device), sample["boxes"].to(args.device))
            target = sample["density"].to(args.device)
            loss = density_loss(density, target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            error = density.detach().sum().item() - target.sum().item()
            absolute += abs(error)
            squared += error**2
        mae, rmse = evaluate(model, val, args.device)
        if mae <= best:
            best = mae
            temp = output.with_suffix(output.suffix + ".tmp")
            torch.save(model.state_dict(), temp)
            temp.replace(output)
        n = len(train)
        print(f"Epoch {epoch} loss={total_loss/n:.6g} train MAE={absolute/n:.2f} "
              f"RMSE={(squared/n)**0.5:.2f} val MAE={mae:.2f} RMSE={rmse:.2f} best MAE={best:.2f}")


if __name__ == "__main__":
    main()

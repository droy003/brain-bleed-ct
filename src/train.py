import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import CTDataset, build_index, load_labels, patient_split
from .metrics import per_class_metrics
from .model import build_model


def run_epoch(model, loader, loss_fn, device, optimizer=None, scaler=None):
    model.train(optimizer is not None)
    total, truths, probs = 0.0, [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        with torch.set_grad_enabled(optimizer is not None):
            with torch.autocast(device, enabled=device == "cuda"):
                logits = model(x)
                loss = loss_fn(logits, y)
        if optimizer:
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        total += loss.item() * len(x)
        truths.append(y.cpu().numpy())
        probs.append(torch.sigmoid(logits.detach().float()).cpu().numpy())
    return total / len(loader.dataset), np.concatenate(truths), np.concatenate(probs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, help="folder with stage_2_train.csv")
    ap.add_argument("--n-slices", type=int, default=20000, help="0 = all")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--no-pretrained", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data_dir, out = Path(args.data_dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    image_dir = data_dir / "stage_2_train"

    labels = load_labels(data_dir / "stage_2_train.csv")
    index = build_index(labels, image_dir, args.n_slices)
    train_df, val_df = patient_split(index)
    assert not set(train_df.patient) & set(val_df.patient), "patient leakage"
    print(f"device={device} train={len(train_df)} val={len(val_df)}")
    print("train positives:\n", train_df.drop(columns="patient").sum().to_string())

    train_dl = DataLoader(CTDataset(train_df, image_dir, args.size, augment=True),
                          batch_size=args.batch_size, shuffle=True, num_workers=args.workers)
    val_dl = DataLoader(CTDataset(val_df, image_dir, args.size),
                        batch_size=args.batch_size, num_workers=args.workers)

    model = build_model(not args.no_pretrained).to(device)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")

    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        train_loss, _, _ = run_epoch(model, train_dl, loss_fn, device, optimizer, scaler)
        val_loss, y, p = run_epoch(model, val_dl, loss_fn, device)
        print(f"epoch {epoch}: train {train_loss:.4f} val {val_loss:.4f}")
        if val_loss < best:
            best = val_loss
            metrics = per_class_metrics(y, p)
            torch.save({"model": model.state_dict(), "size": args.size}, out / "best.pt")
            (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
            print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

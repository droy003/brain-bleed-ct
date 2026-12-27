import argparse

import torch

from .data import CLASSES, MEAN, STD, load_slice
from .model import build_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dicom")
    ap.add_argument("--weights", default="outputs/best.pt")
    args = ap.parse_args()

    ckpt = torch.load(args.weights, map_location="cpu")
    model = build_model(pretrained=False)
    model.load_state_dict(ckpt["model"])
    model.eval()

    x = torch.from_numpy(load_slice(args.dicom)).permute(2, 0, 1)[None]
    x = torch.nn.functional.interpolate(
        x, size=(ckpt["size"],) * 2, mode="bilinear", align_corners=False)
    with torch.no_grad():
        probs = torch.sigmoid(model((x - MEAN) / STD))[0]
    for name, p in zip(CLASSES, probs):
        print(f"{name:18s}{p:.3f}")
    print("Research demo only. Not for diagnosis.")


if __name__ == "__main__":
    main()

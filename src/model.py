import torch
import torchvision


def build_model(pretrained=True):
    weights = "IMAGENET1K_V2" if pretrained else None
    model = torchvision.models.resnet50(weights=weights)
    model.fc = torch.nn.Linear(model.fc.in_features, 6)
    return model

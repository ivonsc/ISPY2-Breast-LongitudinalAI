"""ResNet18 (torchvision) for the 9- or 10-channel 2.5D input (diagnostic recipes of step 05c)."""
import torch
import torch.nn as nn
import torchvision

GRAY_MEAN, GRAY_STD = 0.449, 0.226      # mean of the ImageNet RGB means / stds


class ResNet18In(nn.Module):
    """ResNet18 with conv1 for `in_ch` channels and one logit. With ImageNet weights, conv1 is initialised with the
    mean of its RGB filters replicated over the input channels; inputs (min-max [0, 1]) are standardised with the
    ImageNet gray mean / std inside the model. dropout > 0: Dropout before the final linear layer."""

    def __init__(self, in_ch=9, pretrained=True, dropout=0.0):
        super().__init__()
        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        net = torchvision.models.resnet18(weights=weights)
        old = net.conv1
        conv = nn.Conv2d(in_ch, old.out_channels, kernel_size=old.kernel_size, stride=old.stride,
                         padding=old.padding, bias=False)
        if pretrained:
            with torch.no_grad():
                conv.weight.copy_(old.weight.mean(dim=1, keepdim=True).repeat(1, in_ch, 1, 1))
        net.conv1 = conv
        fc = nn.Linear(net.fc.in_features, 1)
        net.fc = nn.Sequential(nn.Dropout(dropout), fc) if dropout > 0 else fc
        self.net = net

    def forward(self, x):
        return self.net((x - GRAY_MEAN) / GRAY_STD)

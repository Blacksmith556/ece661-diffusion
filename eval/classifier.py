"""ResNet-20 for CIFAR-10 (He et al., 2016, Sec. 4.2: 3 stages x 3 basic blocks, 16/32/64 channels,
option-A identity shortcuts -> ~0.27M parameters). Written from the paper's description; used to score
class-conditional (CFG) samples by classifier accuracy."""
import torch
import torch.nn as nn
import torch.nn.functional as F

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)


class BasicBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.stride, self.pad = stride, cout - cin   # option A: subsample + zero-pad channels

    def forward(self, x):
        h = F.relu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        sc = x
        if self.stride != 1 or self.pad:
            sc = x[:, :, ::self.stride, ::self.stride]
            sc = F.pad(sc, (0, 0, 0, 0, self.pad // 2, self.pad - self.pad // 2))
        return F.relu(h + sc)


class ResNet20(nn.Module):
    def __init__(self, num_classes=10, n=3):
        super().__init__()
        self.conv = nn.Conv2d(3, 16, 3, 1, 1, bias=False)
        self.bn = nn.BatchNorm2d(16)
        layers, cin = [], 16
        for cout, stride in ((16, 1), (32, 2), (64, 2)):
            for i in range(n):
                layers.append(BasicBlock(cin, cout, stride if i == 0 else 1))
                cin = cout
        self.layers = nn.Sequential(*layers)
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x):
        h = F.relu(self.bn(self.conv(x)))
        h = self.layers(h)
        return self.fc(h.mean(dim=(2, 3)))


def normalize_uint8(x):
    """uint8 [B,3,32,32] -> float32 standardized with CIFAR-10 channel statistics."""
    mean = torch.tensor(CIFAR_MEAN, dtype=torch.float32, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(CIFAR_STD, dtype=torch.float32, device=x.device).view(1, 3, 1, 1)
    return (x.to(torch.float32) / 255.0 - mean) / std


@torch.no_grad()
def accuracy(model, x_uint8, y, batch=256, device="cpu"):
    """Top-1 accuracy of `model` on uint8 images; returns (acc, preds[int64, cpu])."""
    model = model.to(device).eval()
    preds = []
    for i in range(0, x_uint8.shape[0], batch):
        logits = model(normalize_uint8(x_uint8[i:i + batch].to(device)))
        preds.append(logits.argmax(dim=1).cpu())
    preds = torch.cat(preds)
    return (preds == y.cpu()).float().mean().item(), preds

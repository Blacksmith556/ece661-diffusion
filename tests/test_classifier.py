import torch

from eval.classifier import ResNet20, accuracy, normalize_uint8


def test_resnet20_shape_and_param_count():
    net = ResNet20(num_classes=10)
    n = sum(p.numel() for p in net.parameters())
    assert 0.25e6 < n < 0.30e6, n                      # He et al. 2016: ResNet-20 ~0.27M params
    out = net(torch.randn(2, 3, 32, 32))
    assert out.shape == (2, 10)


def test_normalize_uint8_maps_to_standardized_float():
    x = torch.randint(0, 256, (4, 3, 32, 32), dtype=torch.uint8)
    z = normalize_uint8(x)
    assert z.dtype == torch.float32 and z.shape == x.shape
    assert z.abs().max() < 3.5                         # (x/255 - mean) / std with CIFAR stats


def test_accuracy_counts_argmax_matches():
    class Fixed(torch.nn.Module):             # predicts the class written into pixel (0,0,0) of each image
        def forward(self, x):
            cls = ((x[:, 0, 0, 0] * 0.2470 + 0.4914) * 10).round().long()   # inverse of normalize_uint8
            return torch.nn.functional.one_hot(cls.clamp(0, 9), 10).float()
    x = torch.randint(0, 256, (4, 3, 32, 32), dtype=torch.uint8)
    x[:, 0, 0, 0] = (torch.tensor([3, 3, 1, 0]) * 25.5).round().to(torch.uint8)
    y = torch.tensor([3, 2, 1, 0])
    acc, preds = accuracy(Fixed(), x, y, batch=2, device="cpu")   # batch=2 < 4: exercises batching
    assert acc == 0.75 and preds.tolist() == [3, 3, 1, 0]

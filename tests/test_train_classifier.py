import torch

from eval.classifier import ResNet20, accuracy
from eval.train_classifier import fit, augment


def _separable(n=128, seed=0):
    """Two classes: class 1 images are bright, class 0 dark (uint8), separable by a tiny CNN in a few epochs."""
    g = torch.Generator().manual_seed(seed)
    y = torch.arange(n) % 2
    x = (torch.rand(n, 3, 32, 32, generator=g) * 60).to(torch.uint8)
    x[y == 1] += 150
    return x, y


def test_augment_keeps_shape_and_dtype():
    x, _ = _separable(8)
    out = augment(x, torch.Generator().manual_seed(0))
    assert out.shape == x.shape and out.dtype == torch.uint8


def test_fit_learns_separable_data_and_reports_epoch_losses():
    torch.manual_seed(0)
    x, y = _separable()
    model = ResNet20(num_classes=2, n=1)
    losses = fit(model, x, y, epochs=3, batch=32, lr=0.05, device="cpu", seed=0)
    assert len(losses) == 3 and losses[-1] < losses[0]
    acc, _ = accuracy(model, x, y, device="cpu")
    assert acc > 0.9

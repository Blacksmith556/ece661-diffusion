import json

import torch

import eval.cfg_sweep as CS


class Fixed(torch.nn.Module):
    """Predicts class = brightness of pixel (0,0,0) in uint8 // 26 (0..9) after undoing the CIFAR normalization."""

    def forward(self, x):
        px = (x[:, 0, 0, 0] * 0.2470 + 0.4914) * 255
        cls = (px // 26).clamp(0, 9).long()
        return torch.nn.functional.one_hot(cls, 10).float()


def test_sweep_scores_each_scale_with_fid_and_classifier_accuracy(tmp_path, monkeypatch):
    n = 20
    # fake generator: image j encodes its conditioning label (j % 10) in pixel (0,0,0), except at scale 5 where
    # every image claims class 0 -> accuracy 0.1 there and 1.0 elsewhere
    def fake_generate(ckpt, n_, steps, batch, seed, device, guidance=None, classes=None, **kw):
        y = torch.arange(n_) % 10
        if guidance == 5.0:
            y = torch.zeros(n_, dtype=torch.long)
        x = torch.zeros(n_, 3, 32, 32, dtype=torch.uint8)
        x[:, 0, 0, 0] = (y * 26 + 13).to(torch.uint8)
        return x
    monkeypatch.setattr(CS, "generate_uint8", fake_generate)
    monkeypatch.setattr(CS, "compute_fid_is", lambda x: {"fid": 12.5, "is_mean": 7.0, "is_std": 0.1})
    out = tmp_path / "cfg_sweep.json"
    res = CS.sweep("unused.pt", Fixed(), scales=[0.0, 2.0, 5.0], steps=50, n=n, seed=0, device="cpu", out=str(out),
                   meta={"name": "cfg_eps_cosine"})
    d = json.load(open(out))
    assert d["name"] == "cfg_eps_cosine" and d["steps"] == 50 and d["n"] == n
    assert [r["scale"] for r in d["scales"]] == [0.0, 2.0, 5.0]
    assert d["scales"][0]["fid"] == 12.5 and d["scales"][0]["accuracy"] == 1.0
    assert abs(d["scales"][2]["accuracy"] - 0.1) < 1e-6
    assert res == d

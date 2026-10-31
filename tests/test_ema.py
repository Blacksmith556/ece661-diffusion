import torch

from diffusion.ema import EMA


def test_ema_update_rule():
    net = torch.nn.Linear(4, 2)
    ema = EMA(net, decay=0.9)
    with torch.no_grad():
        for p in net.parameters():
            p.add_(1.0)
    before = [p.clone() for p in ema.shadow_parameters()]
    ema.update(net)
    for sb, p, s in zip(before, net.parameters(), ema.shadow_parameters()):
        assert torch.allclose(s, 0.9 * sb + 0.1 * p, atol=1e-6)


def test_ema_shadow_is_not_live_params():
    net = torch.nn.Linear(4, 2)
    ema = EMA(net, decay=0.999)
    with torch.no_grad():
        for p in net.parameters():
            p.fill_(5.0)
    for s in ema.shadow_parameters():
        assert not torch.all(s == 5.0)


def test_ema_state_dict_round_trip_and_copy_to():
    net = torch.nn.Linear(4, 2)
    ema = EMA(net, decay=0.5)
    with torch.no_grad():
        for p in net.parameters():
            p.fill_(2.0)
    ema.update(net)
    sd = ema.state_dict()
    net2 = torch.nn.Linear(4, 2)
    ema2 = EMA(net2, decay=0.5)
    ema2.load_state_dict(sd)
    ema2.copy_to(net2)
    for a, b in zip(ema.shadow_parameters(), net2.parameters()):
        assert torch.equal(a, b)

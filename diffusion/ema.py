"""Exponential moving average of model weights.

The shadow is stored as a full model-compatible state_dict (averaged parameters + copied
buffers), so `model.load_state_dict(ema.state_dict())` gives the EMA model directly.
"""
import torch


class EMA:
    def __init__(self, model: torch.nn.Module, decay: float = 0.9999):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}
        self._param_names = [n for n, _ in model.named_parameters()]

    def shadow_parameters(self):
        return [self.shadow[n] for n in self._param_names]

    @torch.no_grad()
    def update(self, model: torch.nn.Module):
        d = self.decay
        params = dict(model.named_parameters())
        # plain per-tensor ops (no _foreach_*) so the update lowers cleanly on XLA
        for n in self._param_names:
            self.shadow[n].mul_(d).add_(params[n].detach(), alpha=1.0 - d)
        # buffers (if any) are copied, not averaged
        for n, b in model.named_buffers():
            self.shadow[n].copy_(b)

    def state_dict(self):
        return {k: v.clone() for k, v in self.shadow.items()}

    def load_state_dict(self, sd):
        for k in self.shadow:
            self.shadow[k].copy_(sd[k])

    @torch.no_grad()
    def copy_to(self, model: torch.nn.Module):
        model.load_state_dict(self.shadow)

    def to(self, device):
        self.shadow = {k: v.to(device) for k, v in self.shadow.items()}
        return self

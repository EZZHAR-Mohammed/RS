import torch
from torch import Tensor, nn
from torch.nn import functional as F


class Critic(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.state = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.action = nn.Linear(d, d)
        self.exposure = nn.Linear(3, 1, bias=False)

    def forward(self, z: Tensor, e: Tensor, exposure: Tensor) -> Tensor:
        return (self.state(z)[:, None, :] * self.action(e)).sum(-1) / z.size(-1) ** 0.5 + self.exposure(
            exposure
        ).squeeze(-1)


def loss(q, logged, valid, reward, terminal, online_next, target_next, next_valid, gamma, alpha):
    if alpha < 0 or not valid.gather(1, logged[:, None]).all():
        raise ValueError("Action journalisée absente ou alpha négatif")
    with torch.no_grad():
        choice = online_next.masked_fill(~next_valid, -torch.inf).argmax(-1, keepdim=True)
        future = target_next.gather(1, choice).squeeze(-1)
        y = reward + gamma * torch.where(terminal | ~next_valid.any(-1), 0.0, future)
    qa = q.gather(1, logged[:, None]).squeeze(-1)
    td = F.smooth_l1_loss(qa, y)
    cons = (torch.logsumexp(q.masked_fill(~valid, -torch.inf), -1) - qa).mean()
    return td + alpha * cons, td.detach(), cons.detach()


def features(encoder, ahsa, s, ids, model):
    z, e, _, logits, _ = encoder(s, ids)
    if model in ("E1", "E2", "E3"):
        pre = logits.new_zeros((*ids.shape, 3))
        penalty = torch.zeros_like(logits)
    else:
        _, penalty, pre, _, _, _ = ahsa(s, ids, z, e, logits)
    return (z, e, pre), penalty, logits.sigmoid()

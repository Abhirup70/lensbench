"""Evaluation and uncertainty quantification: accuracy/AUC, expected
calibration error, temperature scaling (Guo et al. 2017, arXiv:1706.04599),
and MC dropout (Gal & Ghahramani 2016, arXiv:1506.02142)."""

import torch
from torch import nn


@torch.no_grad()
def collect_logits(model: nn.Module, loader, device) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    logits, labels = [], []
    for x, y in loader:
        logits.append(model(x.to(device)).cpu())
        labels.append(y)
    return torch.cat(logits), torch.cat(labels)


def ece(probs: torch.Tensor, labels: torch.Tensor, n_bins: int = 15) -> float:
    """Expected calibration error, top-label, equal-width confidence bins."""
    conf, pred = probs.max(1)
    correct = pred.eq(labels).float()
    edges = torch.linspace(0, 1, n_bins + 1)
    out = torch.tensor(0.0)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            out += m.float().mean() * (correct[m].mean() - conf[m].mean()).abs()
    return float(out)


class TemperatureScaler(nn.Module):
    """Post-hoc calibration: a single scalar T fit on validation logits."""

    def __init__(self):
        super().__init__()
        self.log_t = nn.Parameter(torch.zeros(1))

    @property
    def temperature(self) -> float:
        return float(self.log_t.detach().exp())

    def fit(self, logits: torch.Tensor, labels: torch.Tensor, max_iter: int = 100) -> "TemperatureScaler":
        opt = torch.optim.LBFGS([self.log_t], lr=0.1, max_iter=max_iter)
        nll = nn.CrossEntropyLoss()

        def closure():
            opt.zero_grad()
            loss = nll(logits / self.log_t.exp(), labels)
            loss.backward()
            return loss

        opt.step(closure)
        return self

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.log_t.exp()


@torch.no_grad()
def mc_dropout_probs(model: nn.Module, loader, device, passes: int = 20):
    """Predictive distribution with dropout active at test time; BN stays frozen."""
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()
    all_probs, labels = [], None
    for _ in range(passes):
        probs, ys = [], []
        for x, y in loader:
            probs.append(model(x.to(device)).softmax(1).cpu())
            ys.append(y)
        all_probs.append(torch.cat(probs))
        labels = torch.cat(ys)
    return torch.stack(all_probs).mean(0), labels


def summarize(logits: torch.Tensor, labels: torch.Tensor, n_classes: int) -> dict:
    from sklearn.metrics import confusion_matrix, roc_auc_score

    probs = logits.softmax(1)
    pred = probs.argmax(1)
    try:
        if probs.shape[1] == 2:
            auc = float(roc_auc_score(labels.numpy(), probs[:, 1].numpy()))
        else:
            auc = float(roc_auc_score(labels.numpy(), probs.numpy(), multi_class="ovr", average="macro"))
    except ValueError:
        auc = float("nan")  # a class can be absent in tiny smoke runs
    return {
        "accuracy": float(pred.eq(labels).float().mean()),
        "macro_auc_ovr": auc,
        "ece": ece(probs, labels),
        "confusion_matrix": confusion_matrix(
            labels.numpy(), pred.numpy(), labels=list(range(n_classes))
        ).tolist(),
    }

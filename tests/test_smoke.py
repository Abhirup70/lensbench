import torch

from lensbench.data import SyntheticLensing
from lensbench.metrics import TemperatureScaler, ece
from lensbench.models import build_model, param_count


def test_synthetic_shapes():
    ds = SyntheticLensing(n=9, size=64)
    x, y = ds[0]
    assert x.shape == (1, 64, 64)
    assert len(ds) == 9 and 0 <= y < 3


def test_forward_and_params():
    m = build_model("compact")
    out = m(torch.randn(4, 1, 64, 64))
    assert out.shape == (4, 3)
    assert param_count(m) < 2_000_000


def test_temperature_scaling_reduces_overconfident_ece():
    g = torch.Generator().manual_seed(0)
    labels = torch.randint(0, 3, (512,), generator=g)
    logits = torch.randn(512, 3, generator=g) * 5  # overconfident noise
    before = ece(logits.softmax(1), labels)
    scaler = TemperatureScaler().fit(logits, labels)
    after = ece(scaler(logits).softmax(1).detach(), labels)
    assert after <= before + 1e-6

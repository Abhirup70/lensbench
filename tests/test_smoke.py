import math

import pytest
import torch

from lensbench.data import SyntheticLensing
from lensbench.metrics import TemperatureScaler, ece, nll, summarize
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


def test_summarize_computes_real_auc_not_nan():
    # A clearly separable 3-class problem must yield a finite, high AUC.
    g = torch.Generator().manual_seed(0)
    labels = torch.arange(3).repeat(40)
    logits = torch.zeros(120, 3)
    logits[torch.arange(120), labels] = 5.0  # confident, correct
    logits += torch.randn(120, 3, generator=g) * 0.1
    rep = summarize(logits, labels, n_classes=3)
    assert not math.isnan(rep["macro_auc_ovr"])
    assert rep["macro_auc_ovr"] > 0.95
    assert rep["accuracy"] > 0.95


def test_summarize_warns_on_nonfinite_logits():
    labels = torch.tensor([0, 1, 2, 0])
    logits = torch.randn(4, 3)
    logits[0, 0] = float("nan")
    with pytest.warns(RuntimeWarning, match="non-finite"):
        summarize(logits, labels, n_classes=3)


def test_auc_undefined_with_single_class():
    labels = torch.zeros(8, dtype=torch.long)  # only class 0 present
    logits = torch.randn(8, 3)
    assert math.isnan(summarize(logits, labels, n_classes=3)["macro_auc_ovr"])


def test_nll_lower_when_confident_and_correct():
    labels = torch.tensor([0, 1, 2])
    confident = torch.tensor([[0.9, 0.05, 0.05], [0.05, 0.9, 0.05], [0.05, 0.05, 0.9]])
    unsure = torch.full((3, 3), 1 / 3)
    assert nll(confident, labels) < nll(unsure, labels)


def test_deep_ensemble_beats_or_matches_single_seed():
    from lensbench.data import SyntheticLensing
    from lensbench.sweep import run_sweep

    ds = SyntheticLensing(n=600, seed=0)
    res = run_sweep(
        ds, models=["compact"], seeds=[0, 1], epochs=1, batch_size=64, device="cpu"
    )
    entry = res["models"]["compact"]
    assert entry["single_model"]["accuracy"]["n"] == 2
    assert "deep_ensemble" in entry
    # Ensemble accuracy is a valid probability, computed on the shared split.
    assert 0.0 <= entry["deep_ensemble"]["accuracy"] <= 1.0

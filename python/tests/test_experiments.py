import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parents[1]))
import experiments as exp
import training


def test_stable_ids():
    ns = dict(
        x=np.arange(80).reshape(40, 2), y=np.arange(40) % 3, ids=np.arange(200, 240)
    )
    names = ["x", "y", "ids"]
    exp.register(ns, names)
    order = np.random.default_rng(7).permutation(40)
    split = []
    for prefix, indices in (("train", order[:30]), ("valid", order[30:])):
        for name in names:
            ns[prefix + name] = ns[name][indices]
            split.append(prefix + name)
    assert exp.audit(ns, split, training.audit)["issues"] == []
    ns["trainy"] = np.roll(ns["trainy"], 1)
    assert exp.verify(ns, split)[0]["kind"] == "target_permutation"
    ns["trainids"][0] = ns["validids"][0]
    assert "both splits" in str(exp.verify(ns, split))
    with pytest.raises(ValueError, match="Duplicate"):
        exp.register(dict(ns, ids=np.zeros(40, dtype=int)), names)
    assert not exp.verify(ns, names)


def test_preflight_preserves_live_training():
    m = torch.nn.Sequential(
        torch.nn.Linear(3, 5),
        torch.nn.BatchNorm1d(5),
        torch.nn.Dropout(),
        torch.nn.Linear(5, 2),
    )
    x = torch.randn(40, 3)
    y = torch.arange(40) % 2
    loss = torch.nn.CrossEntropyLoss()
    loss(m(x), y).backward()
    original = {k: v.clone() for k, v in m.state_dict().items()}
    grads = [p.grad.clone() for p in m.parameters()]
    rng = torch.get_rng_state()
    r = random.getstate()
    nr = np.random.get_state()
    names = ["m", "loss", "x", "y"]
    result = exp.preflight(locals(), names)
    assert result["rows"] == 32 and result["gradients"] == len(grads)
    assert torch.equal(rng, torch.get_rng_state())
    x = torch.randn(40, 2)
    before = torch.get_rng_state()
    with pytest.raises(RuntimeError):
        exp.preflight(locals(), names)
    assert torch.equal(before, torch.get_rng_state())
    assert random.getstate() == r
    assert np.array_equal(np.random.get_state()[1], nr[1])
    for k, v in m.state_dict().items():
        assert torch.equal(v, original[k])
    for p, g in zip(m.parameters(), grads):
        assert torch.equal(p.grad, g)
    x = torch.full((40, 3), float("nan"))
    with pytest.raises(ValueError, match="NaN"):
        exp.preflight(locals(), names)
    x = torch.randn(40, 3)

    def detached(pred, truth):
        return pred.sum().detach()

    with pytest.raises(ValueError, match="differentiable"):
        exp.preflight(locals(), ["m", "detached", "x", "y"])


def test_nonfinite_backward():
    m = torch.nn.Linear(1, 1)
    x = torch.ones(2, 1)
    y = torch.zeros_like(x)

    def singular(pred, target):
        return ((pred - pred.detach()).sqrt() + target).sum()

    with pytest.raises(ValueError, match="Gradient"):
        exp.preflight(locals(), ["m", "singular", "x", "y"])


def test_snapshot_optimizer_and_strided_data():
    m = torch.nn.Linear(3, 1)
    optimizer = torch.optim.Adam(m.parameters(), lr=0.004)
    X = np.arange(120).reshape(12, 10)[:, ::2]
    state = exp.snapshot(locals(), [])
    assert state["optimizers"]["optimizer"]["groups"][0]["lr"] == 0.004
    assert state["datasets"]["X"]["sha256"] == exp.digest(X.copy()).hex()

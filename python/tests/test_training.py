"""Training instrumentation contracts independent of the diagnostic challenge."""

import gc
import json
import sys
import weakref
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parents[1]))
import lens  # noqa: E402
import training  # noqa: E402


@pytest.mark.parametrize(
    "maximize,sign,wrong",
    [(False, -1, False), (True, 1, False), (True, -1, True), (False, 1, True)],
)
def test_objective(maximize, sign, wrong):
    layer = torch.nn.Linear(3, 1)
    layer.bias.requires_grad_(False)
    solver = torch.optim.SGD(layer.parameters(), lr=0.1, maximize=maximize)
    ns = dict(a=layer, copy=layer, stepper=solver)
    lens.begin(
        ns,
        dict(
            mode="visualize", intent={"objective": "max gain", "ownership": "stepper a"}
        ),
    )
    ns["gain"] = layer(torch.ones(4, 3)).mean()
    ref = weakref.ref(ns["gain"])
    torch.autograd.backward(ns["gain"] * sign * 4)
    solver.step()
    solver.zero_grad()
    r = lens.end(ns)
    assert {i["kind"] for i in r["findings"]} == (
        {"objective_direction"} if wrong else set()
    )
    step = r["steps"][0]
    assert step["seeds"] == [sign * 4]
    assert list(step["groups"][0]["params"]) == ["a.weight"]
    assert step["groups"][0]["params"]["a.weight"]["p95"] == 4
    assert (
        not solver._optimizer_step_pre_hooks and not solver._optimizer_step_post_hooks
    )
    assert not ns["gain"]._backward_hooks
    ns.clear()
    gc.collect()
    assert ref() is None
    json.dumps(r, allow_nan=False)


def test_no_direction_claim_for_disconnected_target():
    ns = {
        "x": torch.randn(2, requires_grad=True),
        "score": torch.tensor(1.0, requires_grad=True),
    }
    solver = torch.optim.SGD([ns["x"]], lr=0.01)
    ns["solver"] = solver
    lens.begin(ns, dict(mode="visualize", intent={"objective": "max score"}))
    ns["x"].sum().backward()
    solver.step()
    r = lens.end(ns)
    assert any("unresolved" in item for item in r["evidence"])
    assert not r["findings"]


def test_full_statistics():
    x = torch.nn.Parameter(torch.zeros(10000))
    x.grad = torch.arange(len(x)).float()
    stats = training.gradient_stats(x)
    assert stats["median"] == 4999.5
    assert stats["p95"] == pytest.approx(9499.05)
    assert stats["zeros"] == 0.01
    x.grad[-1] = torch.nan
    assert training.gradient_stats(x)["state"] == "nonfinite"


def test_audit_types_shapes_and_precision():
    x = np.array([[2**54, 0], [2**54 + 1, 0]], dtype=np.int64)
    y = torch.arange(2)
    other = x.reshape(2, 1, 2)
    r = training.audit(locals(), ["x", "y", "other", "y"])
    assert r["splits"][0]["unique"] == 2
    assert {v["kind"] for v in r["issues"]} == {"split_shape", "constant"}
    with pytest.raises(ValueError):
        training.audit(locals(), ["x.reshape(4)"])
    with pytest.raises(ValueError):
        training.audit({"x": np.array([object()])}, ["x"])
    json.dumps(r, allow_nan=False)


def test_explicit_comparison_tolerances():
    ns = {"a": torch.tensor([1.001]), "b": torch.ones(1)}
    assert lens.compare(ns, "a", "b")["mismatches"] == 1
    assert lens.compare(ns, "a", "b", 0, 0.005)["mismatches"] == 0

import gc
import json
import sys
import weakref
from pathlib import Path

import numpy as np
import pytest
import torch

root = Path(__file__).parents[2]
sys.path.insert(0, str(root / "python"))
import lens  # noqa: E402


def example(name):
    return [
        "".join(c["source"])
        for c in json.loads((root / "examples" / (name + ".ipynb")).read_text())[
            "cells"
        ]
        if c["cell_type"] == "code"
    ]


@pytest.mark.parametrize("name", ["makemore", "batchnorm"])
def test_manual(name):
    code = example(name)[0]
    plain = {}
    ns = {}
    exec(code, plain)
    rng = torch.get_rng_state()
    lens.begin(ns, {"mode": "visualize"})
    exec(code, ns)
    t = lens.end(ns)
    assert not t["notice"]
    assert torch.equal(torch.get_rng_state(), rng)
    assert torch.equal(plain["loss"], ns["loss"])
    for a, b in zip(plain["parameters"], ns["parameters"]):
        assert torch.equal(a, b) and torch.equal(a.grad, b.grad)
    assert {"mm", "view", "index", "tanh"} <= {e["op"] for e in t["trace"]}
    assert len([e for e in t["trace"] if e["phase"] == "update"]) == 5
    assert any(e["phase"] == "backward" and e["parents"] for e in t["trace"])
    json.dumps(t, allow_nan=False)
    w = weakref.ref(ns["loss"])
    ns.clear()
    gc.collect()
    assert w() is None


def test_hooks():
    setup, step = example("mlp")
    ns = {}
    exec(setup, ns)
    lens.begin(ns, dict(mode="visualize"))
    exec(step, ns)
    t = lens.end(ns)
    assert any(e.get("lr") == 0.01 for e in t["trace"]), t["notice"]
    assert not ns["model"]._forward_hooks
    assert lens.model(ns["model"])["layers"][1]["output"]["shape"] == [32, 8]
    m = torch.nn.Linear(2, 2)
    assert lens.model(torch.nn.Sequential(m, m))["total"] == 6


def test_limits():
    lens.begin({}, dict(mode="visualize", limit=3))
    for _ in range(50):
        torch.ones(5)
    t = lens.end({})
    assert len(t["trace"]) == 3 and t["notice"]


def test_stats():
    for x in [
        torch.tensor(3),
        torch.ones(0),
        torch.randn(3, 4).T,
        torch.ones(2, dtype=torch.complex64),
        torch.ones(2).to_sparse(),
        np.array([np.nan, np.inf, -np.inf]),
        np.zeros(1000000)[::2],
    ]:
        json.dumps(lens.summary(x), allow_nan=False)
    assert lens.summary(x)["sampled"]
    assert lens.inspect({"a": np.zeros((4, 3, 2))}, {"name": "a", "axes": [2, 1, 0]})[
        "grid"
    ] == [3, 4]

    class Untrusted:
        def __repr__(self):
            raise AssertionError()

    assert lens.variables({"obj": Untrusted()}) == [
        {"name": "obj", "type": "Untrusted"}
    ]
    with pytest.raises(ValueError):
        lens.inspect({}, dict(name="print(3)"))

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
    model = torch.nn.Sequential(
        torch.nn.Linear(4, 8), torch.nn.Tanh(), torch.nn.Linear(8, 2)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    ns = {"model": model, "opt": optimizer}
    lens.begin(ns, dict(mode="visualize"))
    model(torch.randn(32, 4)).square().mean().backward()
    optimizer.step()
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


def test_preflight_choices_are_passive_and_role_specific():
    class Custom(torch.nn.Module):
        def forward(self, *_):
            raise AssertionError("Browsing must not call the model")

    def loss_fn(*_):
        raise AssertionError("Browsing must not call the loss")

    rows = lens.variables(
        {
            "net": Custom(),
            "criterion": torch.nn.CrossEntropyLoss(),
            "fn": loss_fn,
            "features": torch.ones(3, 2),
            "labels": torch.arange(3),
            "ids": np.arange(3),
            "scalar": torch.tensor(0),
            "empty": torch.empty(0, 3),
            "weights": torch.nn.Parameter(torch.ones(2)),
            "Class": Custom,
            "fn()": loss_fn,
        }
    )
    json.dumps(rows)
    assert {
        r["name"]: r["preflight_roles"] for r in rows if "preflight_roles" in r
    } == {
        "net": ["model", "loss"],
        "criterion": ["loss"],
        "fn": ["loss"],
        "features": ["batch"],
        "labels": ["batch", "ids"],
        "ids": ["ids"],
    }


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


@pytest.mark.parametrize("klass", ["SGD", "Adam", "AdamW"])
def test_optimizer(klass):
    torch.manual_seed(23)
    p = torch.nn.Parameter(torch.tensor([1.0, -2.0]))
    opts = {"momentum": 0.9} if klass == "SGD" else {}
    opt = getattr(torch.optim, klass)([p], lr=0.015, **opts)
    expected = torch.nn.Parameter(p.detach().clone())
    baseline = getattr(torch.optim, klass)([expected], lr=0.015, **opts)
    expected.square().sum().backward()
    baseline.step()
    ns = {"p": p, "opt": opt}
    lens.begin(ns, {"mode": "visualize"})
    loss = p.square().sum()
    loss.backward()
    opt.step()
    recording = lens.end(ns)
    assert not recording["notice"]
    assert torch.equal(expected, p) and torch.equal(expected.grad, p.grad)
    assert not opt._optimizer_step_pre_hooks and not opt._optimizer_step_post_hooks
    changes = [e for e in recording["trace"] if e["phase"] == "update"]
    assert changes[-1]["output"]["values"] == p.tolist()
    assert changes[-1]["optimizer"] == klass
    assert (
        "momentum_buffer" in changes[-1] if klass == "SGD" else "exp_avg" in changes[-1]
    )
    graph = lens.inspect(dict(loss=loss, p=p), {"name": "loss"})["graph"]
    assert any(v.get("name") == "p" and v["grad"] for v in graph)


def test_observe_nonleaf_gradients_and_cleanup():
    model = torch.nn.Sequential(torch.nn.Linear(2, 3), torch.nn.Tanh())
    ns = {"model": model}
    lens.begin(ns, {"mode": "inspect"})
    result = model(torch.ones(2, 2))
    result.sum().backward()
    events = lens.end(ns)["trace"]
    assert any(e["phase"] == "backward" and e["op"] == "model.0" for e in events)
    assert not result._backward_hooks
    assert not model._forward_hooks


def test_disconnected_and_budget():
    m = torch.nn.Linear(2, 3)
    assert lens.model(m)["layers"][0]["missing_grad"]
    lens.begin({}, dict(mode="visualize", budget=1, limit=2048))
    for _ in range(300):
        torch.ones(1024)
    snapshot = lens.end({})
    assert snapshot["notice"] and len(snapshot["trace"]) < 300
    assert len(json.dumps(snapshot)) < 1024**2


def test_comparisons_full_tensor_and_safe_selection():
    base = torch.ones(200, 300, requires_grad=True)
    base.sum().backward()
    manual = base.grad.clone()
    ns = {"log_probs": base, "dlogprobs": manual}

    def cmp(name, dt, t):
        raise AssertionError(t.grad)

    ns["cmp"] = cmp
    assert list(lens.gradient_pairs(ns)) == [("dlogprobs", "log_probs.grad")]
    call = "cmp('target', dlogprobs, log_probs)"
    assert lens.inspect(ns, {"name": call})["comparisons"][0]["exact"]
    manual[102, 1] = 0
    failure = lens.inspect(ns, {"name": "cmp", "context": call})["comparisons"][0]
    assert failure["mismatches"] == 1 and failure["index"] == [102, 1]
    assert failure["actual"] == 0 and failure["expected"] == 1
    assert (
        failure["origin"] == [94, 0]
        and failure["difference"]["values"][8 * 16 + 1] == -1
    )
    manual.fill_(42)
    assert lens.compare(ns, "dlogprobs", "log_probs.grad")["scale"] == pytest.approx(42)
    manual[7, 5] = torch.nan
    invalid = lens.compare(ns, "dlogprobs", "log_probs.grad")
    assert invalid["invalid"] == 1 and invalid["index"] == [7, 5]
    json.dumps(invalid, allow_nan=False)
    base.grad = None
    assert (
        "No stored gradient"
        in lens.inspect(ns, {"name": call})["comparisons"][0]["error"]
    )
    assert "error" in lens.compare(ns, "cmp()", "dlogprobs")
    with pytest.raises(ValueError):
        lens.inspect(ns, {"name": "cmp('x', run(), log_probs)"})
    assert (
        "Different shapes"
        in lens.compare({"a": np.zeros((1, 2)), "b": np.zeros(2)}, "a", "b")["error"]
    )
    assert lens.compare({"a": np.zeros(0), "b": np.zeros(0)}, "a", "b")["exact"]


def test_scalar_history_excludes_stale_names_and_uses_no_tensor_ownership():
    ns = {"loss": torch.tensor(8.0), "constant": 2, "measure": np.array([7.0])}
    lens.begin(ns, {"mode": "metrics"})
    ns["measure"][0] = 3.0
    ns.update(score=np.float32(0.5), objective=torch.tensor(0.25), result=1.0)
    data = lens.end(ns)
    assert data["metrics"] == {
        "measure": 3.0,
        "score": 0.5,
        "objective": 0.25,
        "result": 1.0,
    }
    ref = weakref.ref(ns["objective"])
    ns.clear()
    gc.collect()
    assert ref() is None


def test_full_parameter_norm_and_nonfinite_outside_preview():
    p = torch.ones(5000, requires_grad=True)
    p.grad = torch.zeros_like(p)
    p.grad[2] = 2.0
    x = torch.ones(5000)
    x[2] = torch.nan
    ns = dict(p=p, x=x)
    lens.begin(ns, {"mode": "visualize"})
    with torch.no_grad():
        p.add_(p.grad)
    ns["y"] = torch.sin(x)
    ns["values"], ns["ids"] = torch.sort(x)
    data = lens.end(ns)
    events = data["trace"]
    update = next(e for e in events if e["phase"] == "update")
    assert update["update_norm"] == 2.0
    assert update["ratio"] == pytest.approx(2 / np.sqrt(5000))
    assert data["parameters"][0]["norm"] == 2.0
    op = next(e for e in events if e["op"] == "sin")
    assert op["output"]["first_invalid"] == [2] and op["operands"]
    assert (
        next(e for e in events if e["op"] == "sort")["extra_outputs"][0]["dtype"]
        == "torch.int64"
    )
    json.dumps(data, allow_nan=False)


def test_module_edges_are_observed_not_assumed():
    first = torch.nn.Linear(4, 3)
    second = torch.nn.Sigmoid()
    other = torch.nn.Linear(4, 3)
    ns = dict(a=first, b=second, c=other)
    lens.begin(ns, dict(mode="visualize"))
    batch = torch.randn(8, 4)
    h = first(batch)
    other(batch)
    second(h)
    events = lens.end(ns)["trace"]
    layers = {e["op"]: i for i, e in enumerate(events) if e["phase"] == "layer"}
    assert events[layers["b"]]["module_type"] == "Sigmoid"
    assert events[layers["b"]]["parents"] == [layers["a"]]
    assert events[layers["c"]]["parents"] == []
    assert events[layers["b"] - 1]["parents"] != [layers["a"]]


def test_ignore_stale_gradients_from_independent_cells():
    obsolete = torch.tensor(4.0, requires_grad=True)
    obsolete.grad = torch.tensor(float("inf"))
    fresh = torch.tensor(1.0, requires_grad=True)
    ns = dict(obsolete=obsolete, fresh=fresh)
    lens.begin(ns, dict(mode="visualize"))
    (fresh * 2).backward()
    data = lens.end(ns)
    assert [p["name"] for p in data["parameters"]] == ["fresh"]
    assert data["parameters"][0]["norm"] == 2.0
    assert not data["findings"]
    assert not fresh._post_accumulate_grad_hooks
    assert not obsolete._post_accumulate_grad_hooks


def test_fork_join_multiple_outputs_and_shared_layer_snapshots():
    import copy

    class Fork(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = torch.nn.Linear(6, 8)
            self.shared = torch.nn.Linear(4, 4)

        def forward(self, x):
            h = self.stem(x)
            a, b = h.chunk(2, -1)
            left = self.shared(a)
            r = self.shared(b)
            return {"merged": (left.sin() + r) * a, "side": r.detach()}

    torch.manual_seed(971)
    net = Fork()
    plain = copy.deepcopy(net)
    x = torch.randn(3, 6, requires_grad=True)
    expected = []

    def remember(module, args, result):
        result.retain_grad()
        expected.append(result)

    plain.shared.register_forward_hook(remember)
    plain(x).get("merged").square().sum().backward()
    ns = {"predictor": net}
    lens.begin(ns, {"mode": "visualize"})
    out = net(x=x)
    out["merged"].square().sum().backward()
    snap = lens.end(ns)
    assert not snap["notice"]
    events = snap["trace"]
    indices = [i for i, e in enumerate(events) if e["op"] == "predictor.shared"]
    assert len(indices) == 2
    first, second = indices
    split = events[first]["sources"][0][0]
    assert events[first]["sources"] == [[split, 0]]
    assert events[second]["sources"] == [[split, 1]]
    sine = next(i for i, e in enumerate(events) if e["op"] == "sin")
    assert events[sine]["sources"] == [[first, 0]]
    join = next(e for e in events if e["op"] == "add" and e["phase"] == "forward")
    assert join["sources"] == [[sine, 0], [second, 0]]
    for idx, ref in zip(indices, expected):
        e = events[idx]
        assert e["output"]["values"] == ref.detach().flatten().tolist()
        assert e["output"]["gradient_snapshot"]["values"] == ref.grad.flatten().tolist()
        assert (
            e["parameters"]["weight"]["gradient_snapshot"]["values"]
            == plain.shared.weight.grad.flatten().tolist()
        )
        assert e["operands"][0]["gradient_snapshot"]["shape"] == [3, 4]
    outer = next(e for e in events if e["op"] == "predictor")
    assert "gradient_snapshot" in outer["output"]
    assert "gradient_snapshot" not in outer["extra_outputs"][0]
    for p, q in zip(net.parameters(), plain.parameters()):
        assert torch.equal(p.grad, q.grad)
        assert not p._backward_hooks
    assert not net.shared._forward_hooks and not net.shared._forward_pre_hooks
    assert not out["merged"].retains_grad
    json.dumps(snap, allow_nan=False)
    ref = weakref.ref(out["merged"])
    del out
    gc.collect()
    assert ref() is None


def test_unused_branch_and_multiple_steps_keep_separate_gradient_snapshots():
    net = torch.nn.Linear(2, 2, bias=False)
    ns = {"block": net}
    lens.begin(ns, {"mode": "visualize"})
    for scale in (2.0, 7.0):
        net.zero_grad(set_to_none=True)
        x = torch.ones(1, 2)
        y = net(x)
        unused = torch.cos(y.detach())
        (scale * y.sum()).backward()
    snap = lens.end(ns)
    assert not snap["notice"]
    layers = [e for e in snap["trace"] if e["op"] == "block"]
    for e, scale in zip(layers, (2.0, 7.0), strict=True):
        assert e["output"]["gradient_snapshot"]["values"] == [scale] * 2
        assert e["parameters"]["weight"]["gradient_snapshot"]["values"] == [scale] * 4
    assert all(
        "gradient_snapshot" not in e["output"]
        for e in snap["trace"]
        if e["op"] == "cos"
    )
    assert not unused.requires_grad


def test_functional_autograd_grad_root_and_unreached_output():
    x = torch.randn(4, 3, requires_grad=True)
    lens.begin({"x": x}, {"mode": "visualize"})
    a, b = x.sin().chunk(2, dim=0)
    root = a.square().mean()
    (g,) = torch.autograd.grad(root, x)
    snap = lens.end({"x": x, "b": b})
    assert not snap["notice"]
    events = snap["trace"]
    split = next(e for e in events if e["op"] == "split")
    assert "gradient_snapshot" in split["output"]
    assert "gradient_snapshot" not in split["extra_outputs"][0]
    assert next(e for e in events if e["op"] == "mean")["output"]["gradient_snapshot"][
        "values"
    ] == [1.0]
    assert x.grad is None and torch.equal(g[2:], torch.zeros_like(x[2:]))


def test_modules_built_during_recording_and_global_hook_cleanup():
    registry = torch.nn.modules.module
    before = (
        tuple(registry._global_forward_pre_hooks),
        tuple(registry._global_forward_hooks),
    )
    ns = {}
    lens.begin(ns, {"mode": "visualize"})
    net = torch.nn.Sequential(torch.nn.Linear(5, 3), torch.nn.Softplus())
    ns["project"] = net
    result = net(torch.ones(1, 5))
    result.sum().backward()
    snap = lens.end(ns)
    assert not snap["notice"]
    calls = [e for e in snap["trace"] if e["phase"] == "layer"]
    assert [e["op"] for e in calls] == ["project.0", "project.1", "project"]
    assert (
        calls[0]["parameters"]["weight"]["gradient_snapshot"]["values"]
        == net[0].weight.grad.flatten().tolist()
    )
    assert calls[1]["output"]["gradient_snapshot"]["values"] == [1.0] * 3
    assert before == (
        tuple(registry._global_forward_pre_hooks),
        tuple(registry._global_forward_hooks),
    )


def test_recorded_output_gradients_follow_in_place_view_versions():
    import copy

    # A batch-first recurrent layer changes its sequence axes internally.
    # The two outputs have distinct gradients and different memory layouts.
    layer = torch.nn.GRU(6, 8, bidirectional=True, batch_first=True)
    ref = copy.deepcopy(layer)
    x = torch.randn(2, 4, 6)

    def objective(seq, state):
        return (seq[:, -1] * state.permute(1, 0, 2).reshape(2, 16)).square().mean()

    expected = ref(x)
    for tensor in expected:
        tensor.retain_grad()
    objective(*expected).backward()

    ns = {"layer": layer}
    lens.begin(ns, {"mode": "visualize"})
    objective(*layer(x)).backward()
    snap = lens.end(ns)
    assert not snap["notice"]
    event = next(e for e in snap["trace"] if e["op"] == "layer")
    for actual, original in zip(
        [event["output"], *event["extra_outputs"]], expected, strict=True
    ):
        gradient = actual["gradient_snapshot"]
        assert gradient["shape"] == actual["shape"] == list(original.shape)
        assert gradient["values"] == original.grad.flatten().tolist()
    for actual, original in zip(layer.parameters(), ref.parameters(), strict=True):
        assert torch.equal(actual.grad, original.grad)

"""Synthetic eager training, independent of examples and user notebooks."""

import copy
import json
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).parents[1]))
import lens  # noqa: E402


@pytest.fixture(autouse=True)
def deterministic():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(73)
        try:
            yield
        finally:
            torch.set_num_threads(threads)


def workloads():
    yield (
        "cnn",
        nn.Sequential(
            nn.Conv2d(3, 6, 3),
            nn.BatchNorm2d(6),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(54, 4),
        ),
        torch.randn(8, 3, 8, 8),
    )
    yield "lstm", nn.LSTM(6, 8, batch_first=True), torch.randn(3, 5, 6)
    yield "gru", nn.GRU(6, 8, batch_first=True), torch.randn(3, 5, 6)
    yield (
        "transformer",
        nn.TransformerEncoderLayer(16, 4, 32, batch_first=True),
        torch.randn(4, 7, 16),
    )
    yield "sparse", nn.Embedding(50, 6, sparse=True), torch.randint(0, 50, (6, 5))
    yield (
        "mlp",
        nn.Sequential(nn.Linear(8, 32), nn.GELU(), nn.Dropout(0.2), nn.Linear(32, 2)),
        torch.randn(6, 8),
    )
    yield (
        "norm",
        nn.Sequential(nn.Linear(6, 12), nn.LayerNorm(12), nn.SiLU(), nn.Linear(12, 6)),
        torch.randn(4, 6),
    )
    yield "bf16", nn.Linear(8, 5), torch.randn(4, 8)
    yield "mha", nn.MultiheadAttention(16, 4, batch_first=True), torch.randn(2, 6, 16)
    yield (
        "decoder",
        nn.Sequential(nn.ConvTranspose2d(4, 2, 3), nn.GroupNorm(2, 2), nn.Sigmoid()),
        torch.randn(3, 4, 8, 8),
    )


def train(name, m, x, o):
    o.zero_grad()
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=name == "bf16"):
        if name == "mha":
            mask = torch.full((6, 6), float("-inf")).triu(1)
            y = m(x, x, x, attn_mask=mask)
        else:
            y = m(x)
        out = y[0] if isinstance(y, tuple) else y
        if name in ("mlp", "cnn"):
            obj = nn.functional.cross_entropy(
                out, torch.arange(len(out)) % out.shape[-1]
            )
        else:
            obj = (out.float() - 0.5).square().mean()
    obj.backward()
    o.step()
    return obj


@pytest.mark.parametrize(
    "case",
    [
        "cnn",
        "lstm",
        "gru",
        "transformer",
        "sparse",
        "mlp",
        "norm",
        "bf16",
        "mha",
        "decoder",
    ],
)
def test_training_equivalence(case):
    m, x = next((m, x) for name, m, x in workloads() if name == case)
    base = copy.deepcopy(m)
    opt = torch.optim.SGD if case == "sparse" else torch.optim.AdamW
    o = opt(m.parameters(), lr=0.001)
    ref = opt(base.parameters(), lr=0.001)
    ns = {"net": m, "optimizer": o}
    rng = torch.get_rng_state()
    orig = train(case, base, x, ref)
    after = torch.get_rng_state()
    torch.set_rng_state(rng)
    lens.begin(ns, {"mode": "visualize", "limit": 384})
    try:
        ns["objective"] = train(case, m, x, o)
    finally:
        data = lens.end(ns)
    assert torch.equal(after, torch.get_rng_state())
    assert torch.equal(orig, ns["objective"])
    assert not data["notice"] and not data["findings"]
    assert data["metrics"] == {"objective": orig.item()}
    for a, b in zip(base.parameters(), m.parameters(), strict=True):
        assert torch.equal(a, b)
        assert torch.equal(a.grad.to_dense(), b.grad.to_dense())
        assert not b._post_accumulate_grad_hooks
    for key, val in base.state_dict().items():
        assert torch.equal(val, m.state_dict()[key])
    assert all(row["received"] and "norm" in row for row in data["parameters"])
    assert any(e["phase"] == "update" for e in data["trace"])
    json.dumps(data, allow_nan=False)


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        ("detach", "no_backward"),
        ("optimizer_subset", "optimizer_gap"),
        ("clear_before", "cleared_before_step"),
        ("zero_before", "zeroed_grad"),
        ("no_backward", "empty_step"),
        ("softmax", "double_softmax"),
        ("axis", "axis_change"),
        ("zero_lr", "zero_lr"),
        ("nan_hook", "nonfinite_grad"),
        ("clear_after", None),
        ("accumulate_clip", None),
        ("frozen", None),
        ("evaluation", None),
    ],
)
def test_training_diagnosis(case, expected):
    net = nn.Sequential(nn.Linear(6, 8), nn.GELU(), nn.Linear(8, 2))
    x = torch.randn(5, 6)
    if case == "frozen":
        net[0].requires_grad_(False)
    if case == "nan_hook":
        net[0].weight.register_hook(lambda g: g * torch.nan)
    params = net[2].parameters() if case == "optimizer_subset" else net.parameters()
    optimizer = torch.optim.SGD(params, lr=0 if case == "zero_lr" else 0.01)
    ns = dict(model=net, optimizer=optimizer)
    lens.begin(ns, dict(mode="visualize"))
    try:
        if case == "evaluation":
            with torch.no_grad():
                net.eval()(x)
        else:
            h = net[0](x)
            y = net[2](net[1](h.detach() if case == "detach" else h))
            if case in ("softmax", "axis"):
                scores = y.softmax(1) if case == "softmax" else y.log_softmax(0)
                nn.functional.cross_entropy(scores, torch.arange(len(y)) % 2).backward()
            elif case != "no_backward":
                y.square().mean().backward()
            if case == "accumulate_clip":
                net(x).square().mean().backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            if case in ("clear_before", "zero_before"):
                optimizer.zero_grad(set_to_none=case == "clear_before")
            optimizer.step()
            if case == "clear_after":
                optimizer.zero_grad(set_to_none=True)
    finally:
        data = lens.end(ns)
    assert not data["notice"]
    alerts = {e["kind"] for e in data["findings"]}
    if expected is None:
        assert not alerts
    else:
        assert expected in alerts
    if case == "clear_after":
        assert all(p["received"] and not p["grad"] for p in data["parameters"])
    if case in ("detach", "optimizer_subset"):
        assert "model.0.weight" in data["findings"][0]["message"]


@pytest.mark.parametrize(
    "case", ["invalid_mask", "bad_matmul", "bad_target", "overflow"]
)
def test_failed_operations_and_invalid_numbers(case):
    lens.begin({}, dict(mode="visualize"))
    try:
        if case == "invalid_mask":
            probs = torch.softmax(torch.full((3, 5), -torch.inf), dim=-1)
            assert probs.isnan().all()
        elif case == "overflow":
            torch.tensor([0.0, 1000.0]).exp()
        elif case == "bad_matmul":
            with pytest.raises(RuntimeError):
                torch.ones(5, 4) @ torch.ones(3, 7)
        else:
            with pytest.raises(IndexError):
                nn.functional.cross_entropy(torch.randn(2, 3), torch.tensor([0, 4]))
    finally:
        data = lens.end({})
    issue = data["findings"][0]
    assert issue["kind"] == (
        "operation_error" if case.startswith("bad") else "nonfinite"
    )
    assert data["trace"][issue["step"]]["op"] in (
        "mm",
        "nll_loss_forward",
        "exp",
        "full",
    )
    json.dumps(data, allow_nan=False)

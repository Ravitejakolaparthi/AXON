"""Fresh training-intent probes. Run with .venv/bin/python python/evaluate_training.py.

Labels and workload selection stay in this driver. Only the public variable
namespace and optional user expectations go to Lens. No notebook files needed.
"""

import copy
import json
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

import experiments
import lens
import training

# Controls use the same expectations as their faulty counterparts.
INTENTS = {
    "graph": {"prediction": "posterior -1 * 3"},
    "policy": {"objective": "max criterion", "prediction": "posterior -1 * 4"},
    "spectrum": {"objective": "min criterion"},
    "quantile": {"prediction": "forecast * * 3 2"},
    "retrieval": {"ownership": "engine maps"},
    "ode": {"objective": "min criterion"},
    "ratings": {"ownership": "engine maps.0 maps.1"},
}

# Detection requires a relevant finding. An exception or an unrelated warning
# never counts as a hit. Rerun the same faults with expectations withheld.
FAULTS = [
    ("graph", "axis", {"normalization_mismatch", "class_axis"}),
    ("graph", "cut", {"no_backward"}),
    ("policy", "axis", {"class_axis"}),
    ("policy", "inverted", {"objective_direction"}),
    ("spectrum", "inverted", {"objective_direction"}),
    ("quantile", "layout", {"output_shape"}),
    ("quantile", "early_clear", {"cleared_before_step"}),
    ("retrieval", "missing", {"ownership", "optimizer_gap"}),
    ("retrieval", "invalid", {"nonfinite", "nonfinite_grad"}),
    ("ode", "inverted", {"objective_direction"}),
    ("ratings", "extra", {"ownership"}),
    ("ratings", "shuffled", {"alignment", "target_permutation"}),
]


def build(task):
    if task == "ratings":
        return nn.ModuleList(
            [nn.Embedding(13, 6), nn.Embedding(21, 6), nn.Embedding(21, 1)]
        )
    widths = {
        "graph": (5, 3),
        "policy": (5, 4),
        "spectrum": (16, 16),
        "quantile": (5, 6),
        "retrieval": (5, 7),
        "ode": (1, 1),
    }
    a, b = widths[task]
    return nn.Sequential(nn.Linear(a, 12), nn.Tanh(), nn.Linear(12, b))


def iterate(task, defect, ns):
    model = ns["maps"]
    engine = ns["engine"]
    engine.zero_grad()
    x = torch.randn(12, 5)
    if task == "graph":
        # Message passing over a directed ring with extra random edges.
        edges = torch.cat([torch.arange(12).roll(1), torch.randint(12, (12,))])
        h = model[1](model[0](x))
        msg = torch.zeros_like(h).index_add(0, edges, h.repeat(2, 1))
        scores = model[2](msg.detach() if defect == "cut" else msg)
        ns["posterior"] = scores.softmax(0 if defect == "axis" else -1)
        score = F.cross_entropy(scores, torch.arange(12) % 3)
    elif task == "policy":
        # Stochastic contextual bandit with a policy gradient estimator.
        z = model(x)
        probs = z.softmax(0 if defect == "axis" else -1)
        ns["posterior"] = probs
        draw = torch.multinomial(probs, 1)
        advantage = x[:, :4].gather(1, draw)
        score = (z.log_softmax(-1).gather(1, draw) * advantage).mean()
    elif task == "spectrum":
        waveform = torch.randn(12, 16)
        clean = waveform.roll(1, dims=1)
        score = (torch.fft.rfft(model(waveform)) - torch.fft.rfft(clean)).abs().mean()
    elif task == "quantile":
        out = model(x).reshape(12, 3, 2)
        ns["forecast"] = out.transpose(1, 2) if defect == "layout" else out
        residue = torch.randn_like(out) - out
        q = torch.tensor([0.15, 0.85])
        score = torch.maximum(q * residue, (q - 1) * residue).mean()
    elif task == "retrieval":
        a, b = model(x), model(x + 0.3 * torch.randn_like(x))
        distance = (a - b).square().sum(-1)
        if defect == "invalid":
            distance = distance / distance.min().sub(distance.min())
        score = distance.mean() + F.relu(1 - (a - b.roll(1, 0)).square().sum(-1)).mean()
    elif task == "ode":
        t = torch.linspace(0.0, 1.0, 12).reshape(-1, 1).requires_grad_()
        u = model(t)
        du = torch.autograd.grad(u.sum(), t, create_graph=True)[0]
        score = (du + u).square().mean() + (u[0, 0] - 1).square()
    else:
        user = torch.randint(13, (12,))
        item = torch.randint(21, (12,))
        # Fixed item offsets belong to the simulator, not the learned factors.
        offsets = model[2](item).squeeze(-1)
        target = ((user + item) % 5).float()
        if defect == "shuffled":
            target = target.roll(1)
        estimate = (model[0](user) * model[1](item)).sum(1) + offsets
        score = F.smooth_l1_loss(estimate, target)
    ns["criterion"] = score
    root = -score if defect == "inverted" else score
    root.backward()
    if defect == "early_clear":
        engine.zero_grad()
    engine.step()
    return root.detach().item()


def run(task, defect="", guided=True, record=True):
    torch.manual_seed(9147)
    model = build(task)
    params = list(model.parameters())
    if defect == "missing":
        params = params[:2]
    if task == "ratings" and defect != "extra":
        params = params[:2]
    opt = torch.optim.AdamW(params, lr=0.002, maximize=task == "policy")
    ns: dict[str, Any] = dict(maps=model, engine=opt)
    if record:
        lens.begin(ns, dict(mode="visualize", intent=INTENTS[task] if guided else {}))
    states = []
    try:
        for _ in range(4):
            target = iterate(task, defect, ns)
            # Compare identical snapshots in both runs, including RNG consumption.
            states.append(
                (
                    target,
                    copy.deepcopy(model.state_dict()),
                    [
                        None if p.grad is None else p.grad.detach().clone()
                        for p in model.parameters()
                    ],
                    torch.get_rng_state(),
                )
            )
    finally:
        result = lens.end(ns) if record else {}
    json.dumps(result, allow_nan=False)
    assert not opt._optimizer_step_pre_hooks and not opt._optimizer_step_post_hooks
    assert not any(m._forward_hooks for m in model.modules())
    return states, result


def findings(result):
    return {f["kind"] for f in result["findings"]}


def check_controls():
    quiet = parity = targets = automatic = 0
    for task in INTENTS:
        plain, _ = run(task, record=False)
        _, baseline = run(task, guided=False)
        automatic += not findings(baseline) and not baseline["notice"]
        print(task, "automatic control", sorted(findings(baseline)))
        observed, result = run(task)
        try:
            torch.testing.assert_close(plain, observed, rtol=0, atol=0)
            parity += 1
        except AssertionError as error:
            print(str(error)[:300])
        readings = [t["value"] for step in result["steps"] for t in step["targets"]]
        targets += readings == [s[0] for s in plain]
        quiet += not findings(result) and not result["notice"]
        print(task, sorted(findings(result)), result["notice"], result["evidence"])
    print(
        f"Controls ({len(INTENTS)}) · exact training {parity} · exact target histories {targets} · guided quiet {quiet} · automatic quiet {automatic}"
    )


def check_diagnoses():
    for guided in [False, True]:
        hits = 0
        for task, defect, expected in FAULTS:
            _, result = run(task, defect, guided)
            actual = findings(result)
            hit = bool(expected & actual)
            hits += hit
            print(
                task, defect, "hit" if hit else "MISS", sorted(actual), result["notice"]
            )
        print("Guided" if guided else "Automatic", hits, "/", len(FAULTS))


def check_data():
    torch.manual_seed(347)
    train = torch.randn(80, 2, 3, 4)
    valid = torch.randn(20, 2, 3, 4)
    ids = torch.arange(80) % 4
    truth = torch.arange(20) % 4
    cases = [
        (train, ids, valid, truth, None),
        (
            train,
            ids,
            torch.cat([valid, train[-2:]]),
            torch.cat([truth, ids[-2:]]),
            "leakage",
        ),
        (train, ids, valid, truth[:-1], "alignment"),
        (
            torch.cat([train, train[:1]]),
            torch.cat([ids, ids[1:2]]),
            valid,
            truth,
            "conflicts",
        ),
        (train, ids, valid, truth + 1, "unseen_classes"),
        (train, ids, valid.reshape(20, -1), truth, "split_shape"),
        (train, ids, valid * float("inf"), truth, "bad_features"),
        (train, ids.roll(1), valid, truth, "alignment"),
    ]
    hits = 0
    for x, y, u, v, want in cases:
        report = training.audit(dict(x=x, y=y, u=u, v=v), ["x", "y", "u", "v"])
        kinds = {w["kind"] for w in report["issues"]}
        if want:
            hits += want in kinds
        print("Data", want, sorted(kinds))
    print("Data faults", hits, "/", len(cases) - 1)

    # Revisit the ambiguous case with a trusted reference and stable IDs.
    source = dict(x=train, y=ids, keys=torch.arange(len(ids)))
    names = list(source)
    experiments.register(source, names)
    order = torch.randperm(len(ids))
    batch = {name: a[order] for name, a in source.items()}
    assert not experiments.audit(batch, names, training.audit)["issues"]
    batch["y"] = batch["y"].roll(1)
    report = experiments.audit(batch, names, training.audit)
    assert any(issue["kind"] == "target_permutation" for issue in report["issues"])
    print("Registered IDs · joint shuffle passed · independent label shuffle detected")


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(torch.__version__)
    check_controls()
    check_diagnoses()
    check_data()

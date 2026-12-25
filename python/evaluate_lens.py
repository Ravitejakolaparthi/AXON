"""Run with .venv/bin/python python/evaluate_lens.py. Synthetic CPU data only.

Evaluate structured findings separately from PyTorch exceptions and threshold
hints. A hit requires evidence for the injected fault, not any unrelated alert.
These examples are diagnostic probes, not a population accuracy estimate.
"""

import torch
from torch import nn
from torch.nn import functional as F

import lens

# Label each probe before recording. Never pass labels to the recorder.
FAULTS = {
    "ignored_targets": {"nonfinite"},
    "invalid_embedding_id": {"operation_error"},
    "constant_feature_standardization": {"nonfinite"},
    "negative_variance_sqrt": {"nonfinite"},
    "unscaled_fp16_overflow": {"nonfinite", "nonfinite_grad"},
    "uninitialized_optimizer_group": {"optimizer_gap"},
    "accidental_pairwise_broadcast": {"broadcast_error"},
    "wrong_softmax_axis_in_metric": {"metric_axis"},
    "stale_optimizer_after_head_swap": {"optimizer_gap"},
    "wrong_sign_reward": {"objective_direction"},
}
CONTROLS = ["teacher_student", "two_optimizers", "stable_logsumexp", "tied_weights"]


def exercise(case, model, opt, other, table, x, y):
    z = model(x)
    if case == "invalid_embedding_id":
        table(torch.tensor([0, 2, 12]))
    if case == "constant_feature_standardization":
        v = x[:, :1]
        z = z + (v - v.mean()) / v.std()
    if case == "negative_variance_sqrt":
        z = (z.square() - 100).sqrt()
    if case == "unscaled_fp16_overflow":
        z = (z.half() * 1e7).float()
    if case == "wrong_softmax_axis_in_metric":
        # Benchmark specification: each example has a normalized distribution.
        confidence = z.softmax(dim=0)
        assert not torch.allclose(confidence.sum(1), torch.ones(len(z)))
    if case == "teacher_student":
        with torch.no_grad():
            target = table(y)
        objective = (z - target).square().mean()
    elif case == "accidental_pairwise_broadcast":
        # Specification: one residual per example, not all pairs.
        residual = z[:, :1] - x[:, 1]
        assert residual.shape == (len(x), len(x))
        objective = residual.square().mean()
    elif case == "stable_logsumexp":
        objective = torch.logsumexp(z + 1e4, dim=1).mean()
    elif case == "tied_weights":
        objective = (z + model(x.flip(0))).square().mean()
    else:
        labels = torch.full_like(y, -100) if case == "ignored_targets" else y
        objective = F.cross_entropy(z, labels)
    # This task should maximize reward, defined as negative cross-entropy.
    if case == "wrong_sign_reward":
        objective = -objective
    objective.backward()
    opt.step()
    if case == "two_optimizers":
        other.step()


def probe(case):
    torch.manual_seed(319)
    model = nn.Sequential(nn.Linear(5, 7), nn.SiLU(), nn.Linear(7, 3))
    x = torch.randn(16, 5)
    x[:, 0] = 1
    y = torch.randint(3, (len(x),))
    table = nn.Embedding(12, 3)
    partial = case in ("two_optimizers", "uninitialized_optimizer_group")
    opt = torch.optim.Adam((model[0] if partial else model).parameters(), lr=0.001)
    other = torch.optim.SGD(model[2].parameters(), lr=0.01)
    if case == "stale_optimizer_after_head_swap":
        model[2] = nn.Linear(7, 3)
    ns = dict(model=model, opt=opt, other=other, table=table)
    lens.begin(ns, dict(mode="visualize"))
    try:
        exercise(case, model, opt, other, table, x, y)
    except IndexError:
        if case != "invalid_embedding_id":
            raise
    finally:
        result = lens.end(ns)
    if result["notice"]:
        raise RuntimeError(result["notice"])
    return {issue["kind"] for issue in result["findings"]}


if __name__ == "__main__":
    torch.set_num_threads(1)
    print("PyTorch", torch.__version__, "CPU")
    for group in (FAULTS, CONTROLS):
        passed = 0
        for case in group:
            issues = probe(case)
            good = bool(issues & FAULTS[case]) if case in FAULTS else not issues
            passed += int(good)
            print("PASS" if good else "MISS", case, ", ".join(sorted(issues)) or "—")
        print(
            f"{passed}/{len(group)}",
            "faults signaled" if group is FAULTS else "controls quiet",
        )

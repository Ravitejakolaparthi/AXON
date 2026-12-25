"""Training evidence for Neural Lens. Only JSON summaries cross the kernel boundary."""

import hashlib
import math
import sys
from typing import Any


def numeric(x):
    import numpy as np

    torch = sys.modules.get("torch")
    if torch and type(x) in (torch.Tensor, torch.nn.Parameter):
        if x.layout != torch.strided or x.is_complex() or x.is_quantized:
            raise ValueError("Use a dense real tensor.")
        x = x.detach()
        if x.dtype == torch.bfloat16:
            x = x.float()
        x = x.cpu().resolve_neg().numpy()
    if type(x) is not np.ndarray or x.dtype.kind not in "biuf":
        raise ValueError("Select a numeric NumPy array or PyTorch tensor.")
    return x


def audit(ns, names):
    """Compare full rows. Raw values and temporary row keys stay in this call."""
    import numpy as np

    if len(names) not in (1, 2, 4):
        raise ValueError("Enter features, optional labels, then both validation names.")
    arrays = []
    for name in names:
        if not name.isidentifier() or name not in ns:
            raise ValueError(f"Missing variable {name}. Use existing names only.")
        x = numeric(ns[name])
        if x.ndim == 0 or not x.size:
            raise ValueError(f"{name} has no samples or features.")
        arrays.append(x)
    warnings = []
    splits = []

    def rows(x):
        # Keep a digest per row, not Python objects for every pixel. Canonicalize
        # signed zero and numeric dtypes. Preserve integers beyond float64 precision.
        for i, row in enumerate(x.reshape(len(x), -1)):
            if not np.isfinite(row).all():
                continue
            if row.dtype.kind in "iu" and (
                row.max().item() > 2**53 or row.min().item() < -(2**53)
            ):
                key = tuple(row.tolist())
            else:
                dense = row.astype(np.float64, copy=True)
                dense[dense == 0] = 0
                key = hashlib.blake2b(dense.tobytes(), digest_size=24).digest()
            yield i, (x.shape[1:], key)

    def flag(kind, message):
        warnings.append(dict(kind=kind, message=message))

    seen = {}
    for start in range(0, len(names), 2):
        x = arrays[start]
        title = names[start]
        y = arrays[start + 1] if start + 1 < len(arrays) else None
        invalid = int((~np.isfinite(x)).sum())
        if invalid:
            flag("bad_features", f"{title} contains {invalid} non-finite values.")
        if y is not None:
            if len(y) != len(x):
                flag(
                    "alignment",
                    f"{title} has {len(x)} rows but {names[start + 1]} has {len(y)} targets.",
                )
                y = None
            elif not np.isfinite(y).all():
                flag("bad_targets", f"{names[start + 1]} has non-finite targets.")
        local = {}
        conflicts = []
        overlap = []
        duplicate = []
        labels = dict(rows(y)) if y is not None else {}
        for i, key in rows(x):
            if key in local:
                duplicate.append((local[key], i))
            local.setdefault(key, i)
            if start and key in seen and seen[key][0] == 0:
                overlap.append((seen[key][1], i))
            if key not in seen:
                seen[key] = (start, i, labels.get(i))
            else:
                split, first, label = seen[key]
                if i in labels and label is not None and labels[i] != label:
                    conflicts.append(f"{names[split]}[{first}] and {title}[{i}]")
        if duplicate:
            flag(
                "duplicates",
                f"{title} has {len(duplicate)} repeated rows. First pair {duplicate[0]}.",
            )
        if overlap:
            flag(
                "leakage",
                f"{len(overlap)} validation rows also occur in training. First train/validation indices {overlap[0]}.",
            )
        if conflicts:
            flag(
                "conflicts",
                f"{len(conflicts)} repeated inputs have different targets. Check {conflicts[0]}.",
            )
        item = dict(
            name=title,
            shape=list(x.shape),
            unique=len(local),
            duplicates=len(duplicate),
            overlap=len(overlap),
        )
        if x.ndim == 2 and len(x) > 1:
            constant = np.flatnonzero((x == x[0]).all(axis=0))
            if constant.size:
                flag(
                    "constant",
                    f"{title} has {constant.size} constant columns. First indices {constant[:5].tolist()}.",
                )
        if y is not None and y.size == len(y) and y.dtype.kind in "iub":
            categories, counts = np.unique(y, return_counts=True)
            item.update(
                classes=len(categories),
                min_count=int(counts.min()),
                max_count=int(counts.max()),
            )
            if len(categories) == 1:
                flag("one_class", f"{names[start + 1]} contains only one class.")
            if (
                start
                and arrays[1].dtype.kind in "iub"
                and arrays[1].size == len(arrays[1])
            ):
                unseen = np.setdiff1d(categories, np.unique(arrays[1]))
                if len(unseen):
                    flag(
                        "unseen_classes",
                        f"{len(unseen)} validation classes are absent from training.",
                    )
        splits.append(item)
    if len(arrays) == 4:
        for a, b in [(0, 2), (1, 3)]:
            if arrays[a].shape[1:] != arrays[b].shape[1:]:
                flag(
                    "split_shape",
                    f"{names[a]} and {names[b]} have different sample shapes.",
                )
    return dict(splits=splits, issues=warnings)


def gradient_stats(p):
    import numpy as np

    g = p.grad
    if g is None:
        return {"state": "missing"}
    try:
        if g.is_sparse:
            g = g.detach().coalesce().values()
        a = numeric(g).astype(np.float64, copy=False).ravel()
        if not np.isfinite(a).all():
            return {"state": "nonfinite"}
        if not len(a):
            return {"state": "empty"}
        with np.errstate(all="ignore"):
            norm = float(np.linalg.norm(a))
            median, tail = np.percentile(np.abs(a), [50, 95])
        if not all(math.isfinite(v) for v in (norm, median, tail)):
            return {"state": "overflow"}
        return dict(
            state="seen",
            norm=norm,
            median=float(median),
            p95=float(tail),
            zeros=float(100 * (a == 0).mean()),
        )
    except (RuntimeError, TypeError, ValueError):
        return {"state": "unsupported"}


def snapshot(trace, opt):
    """Read gradients just before the optimizer consumes them, before any clearing."""
    groups = []
    for index, group in enumerate(opt.param_groups):
        params = {}
        for p in group["params"]:
            name = trace.param_names.get(id(p))
            if name is not None and p.requires_grad:
                params[name] = gradient_stats(p)
        lr = group.get("lr")
        groups.append(
            dict(
                index=index,
                params=params,
                maximize=group.get("maximize") is True,
                lr=lr if type(lr) in (int, float) and math.isfinite(lr) else None,
            )
        )
    return dict(
        optimizer=trace.optimizer_names[id(opt)],
        groups=groups,
        event=len(trace.events),
        seeds=trace.seeds[:],
        targets=trace.targets[:],
    )


def observe_objective(ns, trace, name):
    """Measure d(backward target)/d(declared scalar), including sign and scaling."""
    import torch

    class Objective(torch.overrides.TorchFunctionMode):
        ns: dict[str, Any]

        def __torch_function__(self, func, types, args=(), kwargs=None):
            if func is torch.autograd.grad and not trace.stopped:
                outputs: Any = args[0] if args else (kwargs or {}).get("outputs")
                for root in outputs if type(outputs) in (list, tuple) else (outputs,):
                    trace.watch_result(root)
                trace.in_backward = True
                try:
                    return func(*args, **(kwargs or {}))
                finally:
                    trace.in_backward = False
            if (
                func is not torch.Tensor.backward
                and func is not torch.autograd.backward
            ):
                return func(*args, **(kwargs or {}))
            if trace.stopped:
                return func(*args, **(kwargs or {}))
            raw: Any = args[0] if args else (kwargs or {}).get("tensors")
            roots = raw if type(raw) in (tuple, list) else (raw,)
            trace.guard = True
            try:
                for root in roots:
                    trace.watch_result(root)
                    if (
                        type(root) not in (torch.Tensor, torch.nn.Parameter)
                        or root.numel() != 1
                        or root.is_complex()
                    ):
                        continue
                    label = next(
                        (
                            k
                            for k, v in self.ns.items()
                            if v is root and type(k) is str and not k.startswith("_")
                        ),
                        None,
                    )
                    v = float(root.detach().item())
                    if math.isfinite(v):
                        trace.targets.append(
                            dict(name=label or "backward target", value=v)
                        )
            except (RuntimeError, TypeError, ValueError):
                pass
            finally:
                trace.guard = False
            x: Any = self.ns.get(name) if name else None
            handle = None

            def observe(g):
                trace.guard = True
                try:
                    value = float(g.detach().item())
                    if math.isfinite(value):
                        trace.seeds.append(value)
                except (ValueError, RuntimeError, TypeError):
                    pass
                finally:
                    trace.guard = False

            if (
                type(x) in (torch.Tensor, torch.nn.Parameter)
                and x.requires_grad
                and x.numel() == 1
                and not x.is_complex()
            ):
                handle = x.register_hook(observe)
            trace.in_backward = True
            try:
                return func(*args, **(kwargs or {}))
            finally:
                trace.in_backward = False
                if handle is not None:
                    handle.remove()

    observer = Objective()
    observer.ns = ns
    return observer


def analyze(ns, trace, issues):
    """Use operator provenance when available. Never guess intent from tensor names."""
    events = trace.events
    goals = trace.goals
    evidence = []

    def issue(kind, message, step=None):
        issues.append(dict(kind=kind, message=message, step=step, severity="review"))

    losses = {e["op"] for e in events if e["phase"] == "forward" and "loss" in e["op"]}
    if losses:
        evidence.append("Loss operations · " + ", ".join(sorted(losses)))
    if trace.steps:
        opts = sorted({s["optimizer"] for s in trace.steps})
        evidence.append(f"{len(trace.steps)} optimizer steps · {', '.join(opts)}")
    target_names = {t["name"] for step in trace.steps for t in step["targets"]}
    target_names.update(t["name"] for t in trace.targets)
    if target_names:
        evidence.append("Backpropagated · " + ", ".join(sorted(target_names)[:5]))
    # Compare only siblings using the very same score tensor. A softmax on a
    # separate attention branch has no bearing on the classifier's class axis.
    supervised = {}
    for e in events:
        if (
            e["phase"] == "forward"
            and e["op"].startswith("nll_loss")
            and e.get("parents")
        ):
            parent = events[e["parents"][0]]
            if (
                parent["op"] == "_log_softmax"
                and parent.get("parents")
                and "axis" in parent
            ):
                supervised[parent["parents"][0]] = parent["axis"]
    if supervised:
        axes = sorted(set(supervised.values()))
        evidence.append(
            f"Categorical supervision · class axis {', '.join(map(str, axes))}"
        )
        for i, e in enumerate(events):
            if (
                e["op"] == "_softmax"
                and e.get("parents")
                and e["parents"][0] in supervised
            ):
                axis = supervised[e["parents"][0]]
                if e.get("axis") != axis and "axis" in e:
                    issue(
                        "normalization_mismatch",
                        f"These scores use axis {axis} in the classification loss and axis {e['axis']} in softmax. Verify that both are intentional.",
                        i,
                    )
    if goals.get("objective"):
        direction, name = goals["objective"].split()
        signs = set()
        for step in trace.steps:
            for group in step["groups"]:
                if group["lr"] == 0 or not any(
                    p["state"] == "seen" for p in group["params"].values()
                ):
                    continue
                for seed in step["seeds"]:
                    signs.add(
                        "flat"
                        if seed == 0
                        else "max"
                        if (seed < 0) != group["maximize"]
                        else "min"
                    )
        if len(signs) == 1:
            actual = next(iter(signs))
            evidence.append(
                f"{name} · requested {direction} · observed {actual} gradient direction"
            )
            if actual != direction:
                issue(
                    "objective_direction",
                    f"{name} has {actual} gradient direction, expected {direction}. Check the sign passed to backward and optimizer maximize.",
                )
        else:
            evidence.append(
                f"{name} · {direction} requested · direction unresolved (mixed or missing gradients)"
            )
    if goals.get("prediction"):
        name, axis, *dims = goals["prediction"].split()
        try:
            output = numeric(ns.get(name))
        except (ValueError, TypeError, RuntimeError):
            evidence.append(f"{name} · no dense output available")
        else:
            shape = list(output.shape)
            ref, index = trace.producer.get(id(ns[name]), (None, None))
            if ref is None or ref() is not ns[name]:
                index = None
            source = "live value" if index is None else "trace"
            evidence.append(f"{name} · {source} · shape {shape}")
            if dims and (
                len(shape) != len(dims)
                or any(d != "*" and int(d) != n for d, n in zip(dims, shape))
            ):
                issue(
                    "output_shape",
                    f"{name} has shape {shape}, expected [{' × '.join(dims)}].",
                    index,
                )
            if axis != "*":
                d = int(axis)
                if not -output.ndim <= d < output.ndim:
                    issue("class_axis", f"Axis {d} does not exist for {shape}.", index)
                else:
                    d %= output.ndim
                    observed = events[index].get("axis") if index is not None else None
                    if observed is None:
                        import numpy as np

                        if (
                            output.size
                            and np.isfinite(output).all()
                            and (output >= 0).all()
                        ):
                            normalized = [
                                j
                                for j in range(output.ndim)
                                if np.allclose(
                                    output.sum(axis=j, dtype=np.float64), 1, rtol=2e-3
                                )
                            ]
                            if len(normalized) == 1:
                                observed = normalized[0]
                    if observed is None:
                        evidence.append(
                            f"{name} · expected class axis {d} · normalization unresolved"
                        )
                    else:
                        evidence.append(f"{name} · normalized on axis {observed}")
                        if observed != d:
                            issue(
                                "class_axis",
                                f"{name} is normalized on axis {observed}. Expected class axis {d}. Check the reduction dimension.",
                                index,
                            )
    if goals.get("ownership"):
        owner, *prefixes = goals["ownership"].split()

        def matches(k):
            return any(k == p or k.startswith(p + ".") for p in prefixes)

        expected = {k for k in trace.trainable if matches(k)}
        actual = {
            k
            for step in trace.steps
            if step["optimizer"] == owner
            for group in step["groups"]
            for k in group["params"]
        }
        if not expected:
            evidence.append(
                "Ownership unresolved · no matching trainable parameters at capture start"
            )
        elif not any(step["optimizer"] == owner for step in trace.steps):
            evidence.append(
                f"{owner} · scope unresolved · no step observed for this optimizer"
            )
        elif not trace.stopped:
            issues[:] = [v for v in issues if v["kind"] != "optimizer_gap"]
            evidence.append(
                f"{owner} · {len(actual & expected)} / {len(expected)} intended parameters"
            )
            for diff, label in [
                (expected - actual, "missing"),
                (actual - expected, "unexpected"),
            ]:
                if diff:
                    issue(
                        "ownership",
                        f"{owner} · {len(diff)} {label} parameters in stepped groups. Check {', '.join(sorted(diff)[:4])}.",
                    )
    return evidence

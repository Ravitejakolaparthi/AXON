"""Executed only on explicit request inside IPython. Return JSON primitives, never objects."""

import ast
import json
import math
import sys
import time
import types
import weakref
from contextlib import ExitStack

if __name__ == "_axon":
    experiments = globals()["_experiments"]
    ml = globals()["_ml"]
    training = globals()["_training"]
else:
    import experiments
    import ml
    import training

_active = None
_observed = {}
_journal_before = {}


def is_tensor(x):
    torch = sys.modules.get("torch")
    return torch is not None and (
        type(x) is torch.Tensor or type(x) is torch.nn.Parameter
    )


def is_array(x):
    np = sys.modules.get("numpy")
    return np is not None and type(x) is np.ndarray


def gradient(t):
    return t.grad if t.is_leaf or t.retains_grad else None


def describe(x):
    info = {"type": type(x).__name__}
    if is_tensor(x):
        info.update(
            shape=list(x.shape),
            device=str(x.device),
            bytes=x.numel() * x.element_size(),
            grad=gradient(x) is not None,
        )
    elif is_array(x):
        info.update(
            shape=list(x.shape), device="cpu", bytes=x.nbytes, dtype=str(x.dtype)
        )
        if x.ndim in (1, 2) and x.dtype.kind in "biufUS":
            info["ml_kind"] = "array"
    elif ml.estimator(x):
        info.update(ml_kind="model", preview=ml.node(x)["status"])
    elif type(x) in (str, int, float, bool, type(None)):
        info["preview"] = repr(x[:120] if type(x) is str else x)[:120]
    elif type(x) in (list, tuple, dict, set):
        info["preview"] = f"{len(x)} entries"
    elif "pandas" in sys.modules and type(x) is sys.modules["pandas"].DataFrame:
        info["shape"] = list(x.shape)
    return info


def preflight_roles(x):
    """Classify names using metadata only. Never invoke a model or callable."""
    torch = sys.modules.get("torch")
    if torch is not None and type(x) is torch.Tensor and x.ndim and len(x):
        roles = ["batch"]
        if x.ndim == 1 and str(x.dtype).startswith(("torch.int", "torch.uint")):
            roles.append("ids")
        return roles
    if is_array(x) and x.ndim == 1 and x.size and x.dtype.kind in "iu":
        return ["ids"]
    if not callable(x) or issubclass(type(x), type):
        return []
    if torch is not None and issubclass(type(x), torch.nn.Module):
        if issubclass(type(x), torch.nn.modules.loss._Loss):
            return ["loss"]
        # A custom loss can itself be a module.
        return ["model", "loss"]
    return ["loss"]


def variables(ns):
    rows = []
    for name, x in tuple(ns.items()):
        if (
            not isinstance(name, str)
            or name.startswith("_")
            or name in ("In", "Out", "exit", "quit", "open", "get_ipython")
            or type(x) is type(sys)
        ):
            continue
        try:
            row = dict(name=name, **describe(x))
            if name.isidentifier() and (roles := preflight_roles(x)):
                row["preflight_roles"] = roles
                if is_tensor(x):
                    row["dtype"] = str(x.dtype)
            rows.append(row)
        except Exception:
            continue
        if len(rows) >= 1000:
            break
    return rows


def sample(x, n):
    """Deterministic strided sample without flattening a full non-contiguous tensor."""
    import numpy as np

    if is_array(x):
        if x.dtype.kind not in "biufc":
            raise ValueError("Only numeric arrays support statistics")
        a = (
            x
            if x.size <= n
            else x[
                np.unravel_index(np.linspace(0, x.size - 1, n, dtype=np.int64), x.shape)
            ]
        )
        return np.asarray(abs(a) if np.iscomplexobj(a) else a, dtype=np.float64).ravel()
    import torch

    t = x.detach()
    if t.layout != torch.strided or t.is_quantized or t.device.type == "meta":
        raise ValueError("Metadata only for sparse, quantized or meta tensors")
    if t.numel() > n:
        idx = (
            torch.arange(n, device=t.device, dtype=torch.long)
            * (t.numel() - 1)
            // max(1, n - 1)
        )
        dims = []
        for d in reversed(t.shape):
            dims.append(idx % d)
            idx = idx // d
        t = t[tuple(reversed(dims))]
    if t.is_complex():
        t = t.abs()
    return t.to(device="cpu", dtype=torch.float64).resolve_neg().numpy().ravel()


def summary(x, limit=16384, preview=256, *, check=False):
    import numpy as np

    info = describe(x)
    info.update(rank=len(x.shape), elements=math.prod(x.shape), dtype=str(x.dtype))
    if is_tensor(x):
        info.update(
            leaf=x.is_leaf,
            requires_grad=x.requires_grad,
            grad_fn=type(x.grad_fn).__name__ if x.grad_fn else None,
            layout=str(x.layout),
            contiguous=x.is_contiguous(),
        )
        if x.layout == sys.modules["torch"].strided:
            info.update(
                strides=list(x.stride()),
                offset=x.storage_offset(),
                storage_bytes=x.untyped_storage().nbytes(),
            )
        complex_ = x.is_complex()
    else:
        info.update(strides_bytes=list(x.strides), contiguous=x.flags.c_contiguous)
        complex_ = np.iscomplexobj(x)
    if complex_:
        info["projection"] = "magnitude"
    try:
        a = sample(x, limit)
    except Exception as e:
        return dict(info, notice=str(e))
    valid = a[np.isfinite(a)]
    info.update(
        sampled=bool(a.size < info["elements"]),
        samples=a.size,
        nan=int(np.isnan(a).sum()),
        pos_inf=int(np.isposinf(a).sum()),
        neg_inf=int(np.isneginf(a).sum()),
    )
    if check and info["elements"] and (info["sampled"] or valid.size != a.size):
        # Preview limits must not hide a bad element. Only the counts and
        # coordinates are recorded, never this working buffer.
        full = sample(x, info["elements"]) if info["sampled"] else a
        bad = ~np.isfinite(full)
        info.update(
            nan=int(np.isnan(full).sum()),
            pos_inf=int(np.isposinf(full).sum()),
            neg_inf=int(np.isneginf(full).sum()),
        )
        if bad.any():
            info["first_invalid"] = [
                int(i) for i in np.unravel_index(bad.argmax(), x.shape)
            ]
    if valid.size:
        with np.errstate(all="ignore"):
            info.update(
                min=float(valid.min()),
                max=float(valid.max()),
                mean=float(valid.mean()),
                std=float(valid.std()),
                median=float(np.median(valid)),
                l1=float(abs(valid).sum()),
                l2=float(np.linalg.norm(valid)),
                zero_pct=float(100 * (valid == 0).mean()),
                abs_gt_097_pct=float(100 * (abs(valid) > 0.97).mean()),
            )
            try:
                info["hist"] = np.histogram(valid, bins=20)[0].tolist()
            except (ValueError, IndexError, OverflowError):
                pass
    info["values"] = [float(v) if math.isfinite(v) else None for v in a[:preview]]
    return {
        k: v if type(v) is not float or math.isfinite(v) else None
        for k, v in info.items()
    }


def layers(root):
    seen = set()
    stack = [("", root)]
    while stack and len(seen) < 512:
        name, x = stack.pop()
        if id(x) in seen:
            continue
        seen.add(id(x))
        d = object.__getattribute__(x, "__dict__")
        yield name, x, d
        for k, v in reversed(list(d.get("_modules", {}).items())):
            if v is not None:
                stack.append(((name + "." + k).strip("."), v))


def model(x):
    rows = []
    seen = set()
    total = trainable = memory = grad_bytes = 0
    for name, module, d in layers(x):
        row = dict(
            name=name or "(root)",
            type=type(module).__name__,
            training=d.get("training"),
            params=0,
        )
        observed = _observed.get(id(module))
        if observed and observed[0]() is module:
            row.update(observed[1])
        for key, p in d.get("_parameters", {}).items():
            if not is_tensor(p):
                continue
            if id(p) in seen:
                row["shared"] = True
                continue
            seen.add(id(p))
            n = p.numel()
            total += n
            trainable += n * p.requires_grad
            memory += n * p.element_size()
            row["params"] += n
            row["device"] = str(p.device)
            if gradient(p) is not None:
                grad_bytes += p.grad.numel() * p.grad.element_size()
            if key == "weight" and len(rows) < 64:
                row["weight"] = summary(p, 256, 64)
                if p.layout == sys.modules["torch"].strided and p.ndim == 2:
                    tile = p.detach()[:8, :8]
                    row["tile"] = summary(tile, 64, 64)
                if p.requires_grad and gradient(p) is None:
                    row["missing_grad"] = True
                if gradient(p) is not None:
                    row["gradient"] = summary(p.grad, 256, 64)
            if key == "bias":
                row["bias"] = True
        for k in ("running_mean", "running_var"):
            buf = d.get("_buffers", {}).get(k)
            if is_tensor(buf) and len(rows) < 64:
                row[k] = summary(buf, 256, 64)
        rows.append(row)
    return dict(
        layers=rows,
        total=total,
        trainable=trainable,
        frozen=total - trainable,
        bytes=memory,
        gradient_bytes=grad_bytes,
    )


def autograd_edges(ns, output):
    """Keep wrappers alive only while enumerating next_functions, never in the result."""
    root = output.grad_fn
    if root is None:
        return []
    names = {
        id(x): k
        for k, x in ns.items()
        if isinstance(k, str) and not k.startswith("_") and is_tensor(x)
    }
    queue = [root]
    ids = {id(root): 0}
    rows = []
    for node in queue:
        item = {"op": type(node).__name__, "parents": []}
        if item["op"] == "AccumulateGrad":
            p = node.variable
            if is_tensor(p):
                item.update(
                    name=names.get(id(p)),
                    shape=list(p.shape),
                    grad=gradient(p) is not None,
                )
        for parent, _ in node.next_functions:
            if parent is None:
                continue
            if id(parent) not in ids:
                if len(queue) >= 256:
                    item["truncated"] = True
                    continue
                ids[id(parent)] = len(queue)
                queue.append(parent)
            item["parents"].append(ids[id(parent)])
        rows.append(item)
    return rows


def operand(ns, name):
    """Only known names and the built-in gradient slot of exact torch tensors."""
    key = name.removesuffix(".grad")
    if not key.isidentifier() or key not in ns:
        raise ValueError(f"Run the cell defining {key} first.")
    x = ns[key]
    if key != name:
        if not is_tensor(x) or gradient(x) is None:
            raise ValueError(
                f"No stored gradient for {key}. For an intermediate, call retain_grad() before backward(). Check when you clear gradients."
            )
        x = gradient(x)
    if not (is_tensor(x) or is_array(x)):
        raise ValueError(f"{name} is not a tensor or NumPy array.")
    return x


def compare(ns, left, right, rtol=1e-5, atol=1e-8):
    import numpy as np

    result = dict(left=left, right=right, rtol=rtol, atol=atol)
    try:
        x, y = operand(ns, left), operand(ns, right)
        result.update(
            shape=list(x.shape),
            reference_shape=list(y.shape),
            dtype=str(x.dtype),
            reference_dtype=str(y.dtype),
        )
        if x.shape != y.shape:
            raise ValueError(
                "Different shapes. Check reductions and keepdim. Broadcasting is disabled."
            )
        if (
            (is_tensor(x) and x.is_complex())
            or (is_tensor(y) and y.is_complex())
            or any(is_array(v) and np.iscomplexobj(v) for v in (x, y))
        ):
            raise ValueError("Compare real or imaginary components separately.")
        n = math.prod(x.shape)
        a, b = sample(x, n), sample(y, n)
        if any(
            v.size and np.max(np.abs(v)) >= 2**53 and "int" in str(t.dtype)
            for v, t in ((a, x), (b, y))
        ):
            raise ValueError("Integer magnitude exceeds the safe comparison range.")
        with np.errstate(all="ignore"):
            invalid = ~np.isfinite(a) | ~np.isfinite(b)
            delta = np.abs(a - b)
            close = np.isclose(a, b, rtol=rtol, atol=atol) & ~invalid
            result.update(
                elements=n,
                mismatches=int((~close).sum()),
                invalid=int(invalid.sum()),
                exact=bool(np.array_equal(a, b) and not invalid.any()),
            )
            if n:
                worst = int(invalid.argmax() if invalid.any() else delta.argmax())

                def number(v):
                    return float(v) if np.isfinite(v) else str(v)

                coord = [int(i) for i in np.unravel_index(worst, x.shape)]
                result.update(
                    index=coord,
                    actual=number(a[worst]),
                    expected=number(b[worst]),
                    max_abs=number(delta[worst]),
                    mean_abs=number(delta.mean()),
                )
                if not invalid.any() and result["mismatches"] and np.any(b):
                    scale = a @ b / (b @ b)
                    if np.isfinite(scale) and scale != 0 and np.allclose(a, scale * b):
                        result["scale"] = float(scale)
                if not result["exact"]:
                    # Always show the worst location, including outside a strided preview.
                    delta_grid = (a - b).reshape(x.shape)
                    origin = coord[:-2] + [
                        max(0, min(i - 8, d - 16))
                        for i, d in zip(coord[-2:], x.shape[-2:], strict=True)
                    ]
                    window = tuple(origin[:-2]) + tuple(
                        slice(i, i + 16) for i in origin[-2:]
                    )
                    result["origin"] = origin
                    result["difference"] = summary(
                        np.asarray(delta_grid[window]), 256, 256
                    )
    except (ValueError, RuntimeError, TypeError, OverflowError) as exc:
        result["error"] = str(exc)
    return result


def gradient_pairs(ns):
    # Infer only unambiguous matches, e.g. dlogprobs and log_probs.grad.
    candidates = {}
    for name, x in ns.items():
        if (
            type(name) is str
            and name.isidentifier()
            and not name.startswith("_")
            and is_tensor(x)
            and gradient(x) is not None
        ):
            candidates.setdefault(name.replace("_", ""), []).append(name)
    for name, x in ns.items():
        if type(name) is str and name.startswith("d") and (is_tensor(x) or is_array(x)):
            matches = candidates.get(name[1:].replace("_", ""), [])
            if len(matches) == 1:
                yield name, matches[0] + ".grad"


def comparison_calls(ns, source):
    """Recognize operands without executing the selection, resolving attributes or calling helpers."""
    try:
        tree = ast.parse(source.strip())
    except (SyntaxError, ValueError, RecursionError):
        return

    def identifier(node):
        if isinstance(node, ast.Name):
            return node.id
        if (
            isinstance(node, ast.Attribute)
            and node.attr == "grad"
            and isinstance(node.value, ast.Name)
        ):
            return node.value.id + ".grad"
        return None

    for stmt in tree.body:
        if not isinstance(stmt, (ast.Expr, ast.Assign, ast.Assert)):
            continue
        call = stmt.test if isinstance(stmt, ast.Assert) else stmt.value
        if not isinstance(call, ast.Call):
            continue
        args = [identifier(arg) for arg in call.args]
        if (
            isinstance(call.func, ast.Attribute)
            and call.func.attr in ("allclose", "isclose", "equal", "array_equal")
            and len(args) >= 2
            and all(args[:2])
        ):
            yield args[0], args[1]
        elif isinstance(call.func, ast.Name):
            helper = ns.get(call.func.id)
            if (
                type(helper) is not types.FunctionType
                or "grad" not in helper.__code__.co_names
            ):
                continue
            names = [v for v in args if v and "." not in v]
            if len(names) == 2 and names[0] != names[1]:
                guessed = [
                    (a, b)
                    for a, b in [names, names[::-1]]
                    if a.startswith("d")
                    and a[1:].replace("_", "") == b.replace("_", "")
                ]
                if len(guessed) == 1:
                    a, b = guessed[0]
                    yield a, b + ".grad"
                    continue
            names = [v for v in names if is_tensor(ns.get(v)) or is_array(ns.get(v))]
            if len(names) == 2:
                refs = [
                    v for v in names if is_tensor(ns[v]) and gradient(ns[v]) is not None
                ]
                if len(refs) == 1:
                    yield next(v for v in names if v != refs[0]), refs[0] + ".grad"


def comparisons(ns, pairs):
    return [compare(ns, a, b) for a, b in dict.fromkeys(pairs)]


def scalar_state(ns):
    state = {}
    for name, x in ns.items():
        if type(name) is not str or name.startswith("_"):
            continue
        if type(x) in (int, float):
            state[name] = (id(x), x)
        elif is_tensor(x) and x.numel() == 1 and not x.is_complex():
            try:
                state[name] = (weakref.ref(x), x._version)
            except RuntimeError:
                state[name] = (weakref.ref(x), None)
        elif is_array(x) and x.size == 1 and x.dtype.kind in "iuf":
            state[name] = (id(x), x.item())
        elif (np := sys.modules.get("numpy")) and issubclass(
            type(x), (np.floating, np.integer)
        ):
            state[name] = (id(x), x.item())
    return state


def metrics(ns, before):
    result = {}
    for name, (identity, value) in scalar_state(ns).items():
        prev = before.get(name)
        if is_tensor(ns[name]):
            if (
                prev
                and type(prev[0]) is weakref.ReferenceType
                and prev[0]() is ns[name]
                and prev[1] == value
            ):
                continue
            try:
                value = ns[name].detach().item()
            except (ValueError, RuntimeError, TypeError):
                continue
        elif prev and type(prev[0]) is int and prev == (identity, value):
            continue
        try:
            result[name] = float(value) if math.isfinite(value) else str(value)
        except (OverflowError, TypeError):
            continue
    return result


def inspect(ns, m: dict):
    name = m["name"].strip()
    if not m.get("explicit"):
        pairs = comparisons(ns, comparison_calls(ns, m.get("context") or name))
        if pairs:
            return dict(name="Comparison", type="Tensor check", comparisons=pairs)
        if name.endswith(".grad"):
            operand(ns, name)
            name = name[:-5]
            m = dict(m, grad=True)
    if m.get("explicit"):
        x = eval(name, ns)
    elif name.isidentifier() and name in ns:
        x = ns[name]
    else:
        raise ValueError("Select one existing variable name")
    info = describe(x)
    if info.get("ml_kind") == "model" and not m.get("explicit"):
        return ml.model(x, name, [])
    if type(x) is types.FunctionType:
        code = x.__code__
        info["preview"] = (
            f"{x.__name__}({', '.join(code.co_varnames[: code.co_argcount])})"
        )
        if "grad" in code.co_names:
            info["comparisons"] = comparisons(ns, gradient_pairs(ns))
    if is_tensor(x) or is_array(x):
        if m.get("grad"):
            if not is_tensor(x) or gradient(x) is None:
                raise ValueError("No retained gradient")
            x = x.grad
        # A broadcast view may represent gigabytes without owning that memory.
        # Keep automatic NumPy inspection bounded even in the tensor tab.
        info = summary(x, check=is_tensor(x) or x.size <= 1_000_000)
        if is_array(x) and x.size > 1_000_000 and "samples" in info:
            info["counts_sampled"] = True
        if is_tensor(x) and x.grad_fn is not None:
            info["graph"] = autograd_edges(ns, x)
        if "notice" not in info and x.ndim >= 2:
            axes = m.get("axes", list(range(x.ndim)))
            if sorted(axes) != list(range(x.ndim)):
                raise ValueError("Invalid axes")
            indices = m.get("indices", [0] * x.ndim)
            view = x.detach().permute(axes) if is_tensor(x) else x.transpose(axes)
            if all(view.shape):
                offsets = [
                    min(max(0, int(i)), d - 1)
                    for i, d in zip(indices, view.shape, strict=True)
                ]
                r, c = offsets[-2:]
                view = view[tuple(offsets[:-2])][r : r + 32, c : c + 32]
                info.update(
                    values=summary(view, 1024, 1024)["values"],
                    grid=list(view.shape),
                    axes=axes,
                    indices=offsets,
                )
    elif "torch" in sys.modules and issubclass(type(x), sys.modules["torch"].nn.Module):
        info.update(model(x))
    return dict(name=name, showing_gradient=bool(m.get("grad")), **info)


def tensors(x, ancestors=()):
    if is_tensor(x):
        yield x
    elif type(x) in (list, tuple, dict) and id(x) not in ancestors:
        for t in x.values() if type(x) is dict else x:
            yield from tensors(t, (*ancestors, id(x)))


def source_line(namespace_id):
    frame = sys._getframe(1)
    while frame:
        if id(frame.f_globals) == namespace_id and frame.f_code.co_name == "<module>":
            return frame.f_lineno
        frame = frame.f_back
    return None


def findings(trace, rows):
    events = trace.events
    issues = []

    def flag(kind, text, step=None):
        severity = (
            "error"
            if kind in ("nonfinite", "operation_error", "nonfinite_grad")
            else "review"
        )
        issues.append(dict(kind=kind, severity=severity, message=text, step=step))

    # Trace -inf only along its consumers. A finite softmax can legitimately
    # absorb a mask. Never suppress NaNs, positive infinity or separate branches.
    consumers = [[] for _ in events]
    for i, e in enumerate(events):
        for p in e.get("parents", ()):
            consumers[p].append(i)
    masked = set()
    for i in reversed(range(len(events))):
        e = events[i]
        out = e.get("output", {})
        if (
            e["op"] in ("_softmax", "_safe_softmax")
            and out.get("nan") == 0
            and "first_invalid" not in out
        ):
            masked.add(i)
        elif (
            out.get("neg_inf")
            and not out.get("nan")
            and not out.get("pos_inf")
            and consumers[i]
            and all(j in masked for j in consumers[i])
        ):
            masked.add(i)
    invalid = False
    for i, e in enumerate(events):
        if "error" in e:
            flag("operation_error", f"Inputs {e['inputs']} · {e['error']}", i)
        if (
            e["phase"] == "forward"
            and e["op"] in ("sub", "rsub", "add", "div", "mul")
            and len(e["inputs"]) == 2
        ):
            left, right = e["inputs"]
            shape = e.get("output", {}).get("shape", [])
            # Opposite singleton axes can silently turn one value per
            # observation into all pairs, even when the batch is nested.
            if len(shape) >= 2 and shape[-1] == shape[-2] and shape[-1] > 1:
                n = shape[-1]
                tails = {tuple(([1] + dims)[-2:]) for dims in (left, right)}
                if tails == {(n, 1), (1, n)}:
                    flag(
                        "broadcast_error",
                        f"{left} and {right} expanded to {shape}. If you wanted one result per example, align the singleton axes.",
                        i,
                    )
        if e["op"] == "_log_softmax" and any(
            events[j]["op"].startswith("nll_loss") for j in consumers[i]
        ):
            for parent in e.get("parents", ()):
                prev = events[parent]
                if prev["op"] == "_softmax":
                    flag(
                        "double_softmax",
                        "Probabilities were normalized again before NLL. Cross-entropy usually expects raw logits.",
                        parent,
                    )
                elif prev["op"] == "_log_softmax" and prev.get("axis") != e.get("axis"):
                    flag(
                        "axis_change",
                        f"Log probabilities normalized along axis {prev.get('axis')} then axis {e.get('axis')}. Check the class axis.",
                        parent,
                    )
        if invalid:
            continue
        for j, out in enumerate([e.get("output", {}), *e.get("extra_outputs", [])]):
            if "first_invalid" in out and not (j == 0 and i in masked):
                flag(
                    "nonfinite",
                    f"First non-finite output #{j + 1} at {out['first_invalid']}. Check inputs and the preceding operation.",
                    i,
                )
                invalid = True
                break

    def group(kind, selection, message):
        affected = [r for r in rows if selection(r)]
        if affected:
            names = ", ".join(r["name"] for r in affected[:4])
            extra = f" and {len(affected) - 4} more" if len(affected) > 4 else ""
            flag(kind, f"{names}{extra} · {message}", affected[0].get("step"))

    group(
        "nonfinite_grad",
        lambda r: r.get("invalid"),
        "Non-finite gradient. Check the loss, scaling and backward inputs.",
    )
    if not trace.stopped:
        group(
            "no_backward",
            lambda r: r.get("called") and not r["received"] and bool(trace.accumulated),
            "Layer ran but no gradient reached these parameters. Check detached paths and unused branches.",
        )
        group(
            "optimizer_gap",
            lambda r: (
                r["received"]
                and r.get("module")
                and bool(trace.stepped)
                and not r.get("stepped")
            ),
            "Received gradients outside the stepped parameter groups. Expected for alternating optimizers. Otherwise check coverage.",
        )
        group(
            "zero_lr",
            lambda r: r.get("lr") == 0 and r["received"],
            "Learning rate was zero at step. Check the scheduler or parameter group.",
        )
        group(
            "cleared_before_step",
            lambda r: r.get("cleared_before_step"),
            "Gradient was computed but missing at step. Check zero_grad ordering.",
        )
        group(
            "empty_step",
            lambda r: (
                r.get("called")
                and r.get("missing")
                and not r["received"]
                and not trace.accumulated
            ),
            "Optimizer saw no gradient from this forward pass. Check whether backward ran before step.",
        )
        group(
            "zeroed_grad",
            lambda r: r.get("zeroed"),
            "Nonzero gradient became all zero before step. Check clipping and zero_grad ordering.",
        )
    return issues


def parameter_report(ns, trace):
    """End-of-cell snapshot. A cleared gradient does not prove disconnection."""
    import torch

    params = {}
    for name, x in tuple(ns.items()):
        if type(name) is not str or name.startswith("_"):
            continue
        if is_tensor(x) and x.is_leaf and x.requires_grad:
            params.setdefault(id(x), (name, x))
        if issubclass(type(x), torch.nn.Module):
            for path, _, info in layers(x):
                for k, p in info.get("_parameters", {}).items():
                    if is_tensor(p) and p.requires_grad:
                        params[id(p)] = (".".join(filter(None, (name, path, k))), p)
    rows = []
    for name, p in params.values():
        g = gradient(p)
        row: dict[str, object] = dict(
            name=name, shape=list(p.shape), grad=g is not None
        )
        key = id(p)
        # A gradient left in the notebook by an unrelated cell must not
        # dominate this trace's chart or trigger a numerical warning.
        if key in trace.param_names and not (
            key in trace.called
            or key in trace.stepped
            or key in trace.updated
            or key in trace.accumulated
        ):
            continue
        row["received"] = key in trace.accumulated
        if key in trace.module_params:
            row["module"] = True
        if key in trace.called:
            row.update(called=True, step=trace.called[key])
        if key in trace.stepped:
            row.update(trace.stepped[key])
        if g is not None:
            try:
                import numpy as np

                if g.is_sparse:
                    g = g.detach().coalesce().values()
                a = sample(g, g.numel())
                if np.isfinite(a).all():
                    norm = float(np.linalg.norm(a))
                    if math.isfinite(norm):
                        row["norm"] = norm
                else:
                    row["invalid"] = True
            except (ValueError, RuntimeError, TypeError):
                pass
        rows.append(row)
    return rows


def begin(ns, m):
    global _active
    if _active:
        raise ValueError("Already recording")
    before = scalar_state(ns)
    if m["mode"] == "metrics":
        _active = (None, "metrics", before, None)
        return
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode

    namespace_id = id(ns)
    _observed.clear()
    cap = max(1, min(4096, m.get("limit", 2048)))
    budget = max(1, min(2048, m.get("budget", 512))) * 1024**2

    class Trace(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.events = []
            self.wires = {}
            self.calls = []
            self.sequence = 0
            self.in_backward = False
            self.producer = {}
            self.layer_producer = {}
            self.handles = []
            self.remaining = budget
            self.stopped = ""
            self.guard = False
            self.rates = {}
            self.param_names = {}
            self.module_params = set()
            self.optimizer_names = {}
            self.trainable = set()
            self.steps = []
            self.goals = m.get("intent") or {}
            self.seeds = []
            self.targets = []
            self.pending_step = None
            self.called = {}
            self.accumulated = set()
            self.updated = set()
            self.nonzero = set()
            self.stepped = {}
            self.writes = {}
            self.optimizers = {}

        def gradient_arrived(self, p):
            key = id(p)
            self.accumulated.add(key)
            self.nonzero.discard(key)
            if self.stopped:
                return
            self.guard = True
            try:
                g = gradient(p)
                if (
                    g is not None
                    and g.layout == torch.strided
                    and g.detach().any().item()
                ):
                    self.nonzero.add(key)
            except (ValueError, RuntimeError, TypeError):
                pass
            finally:
                self.guard = False

        def optimizer_start(self, opt, args, kwargs):
            self.writes.clear()
            self.rates.clear()
            self.optimizers.clear()
            if self.stopped:
                return
            self.guard = True
            try:
                self.pending_step = training.snapshot(self, opt)
                self.seeds.clear()
                self.targets.clear()
            except Exception as exc:
                self.stopped = f"Step snapshot unavailable · {exc}"
            finally:
                self.guard = False
            for group in opt.param_groups:
                for p in group["params"]:
                    if not is_tensor(p):
                        continue
                    key = id(p)
                    self.optimizers[key] = weakref.ref(opt)
                    self.stepped[key] = dict(
                        stepped=True,
                        missing=gradient(p) is None,
                        cleared_before_step=key in self.accumulated
                        and gradient(p) is None,
                    )
                    if type(group.get("lr")) in (int, float) and math.isfinite(
                        group["lr"]
                    ):
                        self.rates[key] = group["lr"]
                        self.stepped[key]["lr"] = group["lr"]

        def optimizer_done(self, opt, args, kwargs):
            if self.pending_step is not None:
                cost = len(json.dumps(self.pending_step)) * 8 + 2048
                if cost <= self.remaining:
                    self.steps.append(self.pending_step)
                    self.remaining -= cost
                else:
                    self.stopped = "Budget reached at optimizer step."
                self.pending_step = None
            self.guard = True
            try:
                for group in opt.param_groups:
                    for p in group["params"]:
                        key = id(p)
                        if key in self.stepped:
                            g = gradient(p)
                            if g is not None:
                                self.stepped[key].update(
                                    missing=False, cleared_before_step=False
                                )
                                if (
                                    key in self.nonzero
                                    and g.layout == torch.strided
                                    and not g.detach().any().item()
                                ):
                                    self.stepped[key]["zeroed"] = True
                        if id(p) not in self.writes:
                            continue
                        event = self.writes[id(p)]
                        state = opt.state.get(p, {})
                        for key in ("momentum_buffer", "exp_avg", "exp_avg_sq"):
                            if is_tensor(state.get(key)):
                                snapshot = summary(state[key], 128, 64)
                                cost = len(json.dumps(snapshot)) * 8 + 2048
                                if cost > self.remaining:
                                    self.stopped = (
                                        "Capture budget reached during optimizer step."
                                    )
                                    return
                                self.remaining -= cost
                                event[key] = snapshot
            except Exception as exc:
                self.stopped = str(exc)
            finally:
                self.guard = False
                self.writes.clear()
                self.rates.clear()
                self.optimizers.clear()

        def record(self, e):
            e["line"] = source_line(namespace_id)
            cost = len(json.dumps(e)) * 8 + 2048
            if self.remaining < cost or len(self.events) >= cap:
                self.stopped = (
                    "Capture limit reached. Remaining operations were not recorded."
                )
                return False
            self.remaining -= cost
            self.events.append(e)
            return True

        def watch(self, tensor, data):
            """Attach a snapshot to this exact tensor version without retaining it."""
            if not tensor.requires_grad or "watching" in data:
                return
            data["watching"] = True

            def save(grad):
                if self.stopped or grad is None or "gradient_snapshot" in data:
                    return
                previous = self.guard
                self.guard = True
                try:
                    value = summary(grad, 512, 128, check=True)
                    cost = len(json.dumps(value)) * 8 + 256
                    if cost > self.remaining:
                        self.stopped = "Capture limit reached during backward."
                        return
                    self.remaining -= cost
                    self.sequence += 1
                    data.update(
                        gradient_snapshot=value,
                        grad_at=len(self.events),
                        grad_order=self.sequence,
                    )
                except Exception as exc:
                    data["grad_notice"] = str(exc)[:256]
                finally:
                    self.guard = previous

            try:
                # The same Python object may be changed in place between
                # dispatches. Bind to this output of this autograd node so
                # later views cannot inherit a hook for an earlier version.
                node = tensor.grad_fn
                if node is None:
                    self.handles.append(tensor.register_hook(save))
                else:
                    slot = tensor.output_nr

                    def on_node(grads):
                        if slot < len(grads):
                            save(grads[slot])

                    self.handles.append(node.register_prehook(on_node))
            except (RuntimeError, TypeError) as exc:
                data["grad_notice"] = str(exc)[:256]

        def watch_result(self, t):
            # Dispatch returns before autograd wraps the result. Observe it at
            # the Python boundary, on consumption, or at backward entry instead.
            ref, index, slot = self.wires.get(id(t), (None, None, None))
            if ref is not None and ref() is t:
                e = self.events[index]
                if (
                    e["phase"] == "forward"
                    and not e.get("internal")
                    and (slot == 0 or "extra_outputs" in e)
                ):
                    self.watch(
                        t, e["output"] if slot == 0 else e["extra_outputs"][slot - 1]
                    )

        def sources(self, inputs):
            result = []
            for t in inputs:
                ref, index, slot = self.wires.get(id(t), (None, None, None))
                if ref is not None and ref() is t and [index, slot] not in result:
                    result.append([index, slot])
            return result

        def enter_layer(self, module, args, kwargs):
            if self.stopped:
                return
            self.guard = True
            try:
                inputs = list(tensors((args, kwargs)))
                values = [summary(x, 256, 64) for x in inputs]
                params = {}
                for x, value in zip(inputs, values):
                    self.watch_result(x)
                    self.watch(x, value)
                for key, p in (
                    object.__getattribute__(module, "__dict__")
                    .get("_parameters", {})
                    .items()
                ):
                    if is_tensor(p):
                        params[key] = summary(p, 256, 64)
                        self.watch(p, params[key])
                self.calls.append(
                    (len(self.events), self.sources(inputs), values, params)
                )
            except Exception as exc:
                self.stopped = str(exc)
            finally:
                self.guard = False

        def hook(self, name):
            def observe(module, args, kwargs, out):
                if self.stopped:
                    return
                self.guard = True
                try:
                    start, incoming, values, params = self.calls.pop()
                    outputs = list(tensors(out))
                    if not outputs:
                        return
                    parents = []
                    for arg in tensors((args, kwargs)):
                        ref, index = self.layer_producer.get(id(arg), (None, None))
                        if ref is not None and ref() is arg and index not in parents:
                            parents.append(index)
                    # Collapse primitive implementations, keeping the raw ATen
                    # stream independent. Composite returns retain functional joins.
                    primitive = type(module).__module__.startswith(
                        "torch.nn.modules."
                    ) and not any(e["phase"] == "layer" for e in self.events[start:])
                    sources = self.sources(outputs)
                    if primitive:
                        for inner in self.events[start:]:
                            inner["internal"] = True
                    previews = [summary(y, 512, 128, check=True) for y in outputs]
                    event = dict(
                        op=name,
                        module_type=type(module).__name__,
                        parents=parents,
                        sources=incoming if primitive or not sources else sources,
                        phase="layer",
                        inputs=[v["shape"] for v in values],
                        operands=values,
                        parameters=params,
                        output=previews[0],
                        extra_outputs=previews[1:],
                    )
                    if self.record(event):
                        idx = len(self.events) - 1
                        for slot, (y, preview) in enumerate(zip(outputs, previews)):
                            if not primitive:
                                self.watch_result(y)
                            self.layer_producer[id(y)] = (weakref.ref(y), idx)
                            self.wires[id(y)] = (weakref.ref(y), idx, slot)
                            self.watch(y, preview)
                            if y.requires_grad and m["mode"] == "inspect":

                                def capture_grad(grad, dims=tuple(y.shape)):
                                    if not self.stopped and grad is not None:
                                        try:
                                            self.record(
                                                dict(
                                                    op=name,
                                                    phase="backward",
                                                    inputs=[list(dims)],
                                                    output=summary(
                                                        grad, 512, 64, check=True
                                                    ),
                                                )
                                            )
                                        except Exception as exc:
                                            self.stopped = str(exc)

                                self.handles.append(y.register_hook(capture_grad))
                        for p in (
                            object.__getattribute__(module, "__dict__")
                            .get("_parameters", {})
                            .values()
                        ):
                            if torch.is_grad_enabled() and is_tensor(p):
                                self.called[id(p)] = idx
                        _observed[id(module)] = (weakref.ref(module), event)
                except Exception as exc:
                    self.stopped = str(exc)
                finally:
                    self.guard = False

            return observe

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            if self.stopped or self.guard:
                return func(*args, **kwargs)
            try:
                inputs = list(tensors(args)) + list(tensors(tuple(kwargs.values())))
                name = str(func).split(".")[1]
                node = torch._C._current_autograd_node()
                phase = "backward" if node is not None else "forward"
                if node is not None and "AccumulateGrad" in node.name():
                    phase = "accumulate"
                parents = []
                for t in inputs:
                    ref, index = self.producer.get(id(t), (None, None))
                    if ref and ref() is t and index not in parents:
                        parents.append(index)
                event: dict[str, object] = dict(
                    op=name,
                    phase=phase,
                    parents=parents,
                    inputs=[list(x.shape) for x in inputs],
                )
                if phase == "forward":
                    if self.in_backward or self.pending_step is not None:
                        event["auxiliary"] = True
                    else:
                        event["sources"] = self.sources(inputs)
                        for t in inputs:
                            self.watch_result(t)
                if (
                    name in ("_softmax", "_log_softmax")
                    and len(args) > 1
                    and inputs
                    and inputs[0].ndim
                ):
                    event["axis"] = int(args[1]) % inputs[0].ndim
                updates = []
                if name.endswith("_") and args and node is None:
                    for p in tensors(args[0]):
                        if p.is_leaf and p.requires_grad and gradient(p) is not None:
                            updates.append(
                                (
                                    p,
                                    summary(p, 256, 256),
                                    summary(p.grad, 256, 64),
                                    sample(p, p.numel()).copy()
                                    if not p.is_complex()
                                    else None,
                                )
                            )
                if not updates:
                    samples = [summary(t, 128, 64) for t in inputs[:3]]
                    event["operands"] = samples
                    if (
                        phase == "forward"
                        and not self.calls
                        and not event.get("auxiliary")
                    ):
                        for t, value in zip(inputs, samples):
                            self.watch(t, value)
            except Exception as exc:
                self.stopped = str(exc)
            start = time.perf_counter()
            try:
                result = func(*args, **kwargs)
            except Exception as exc:
                if not self.stopped:
                    self.record(dict(event, error=str(exc)[:1000]))
                raise
            if self.stopped:
                return result
            try:
                event["host_us"] = round((time.perf_counter() - start) * 1e6, 1)
                outputs = list(tensors(result))
                if not outputs and not updates:
                    return result
                if updates:
                    import numpy as np

                    for p, before, grad, original in updates:
                        self.updated.add(id(p))
                        after = summary(p, 256, 256, check=True)
                        change = dict(
                            event,
                            phase="update",
                            before=before,
                            gradient=grad,
                            output=after,
                        )
                        if id(p) in self.param_names:
                            change["name"] = self.param_names[id(p)]
                        if id(p) in self.rates:
                            change["lr"] = self.rates[id(p)]
                            opt = self.optimizers[id(p)]()
                            if opt is not None:
                                change["optimizer"] = type(opt).__name__
                        if original is not None and original.size == p.numel():
                            with np.errstate(all="ignore"):
                                diff = sample(p, p.numel()) - original
                                norm = float(np.linalg.norm(diff))
                                baseline = float(np.linalg.norm(original))
                                if math.isfinite(norm):
                                    change.update(
                                        delta=diff[:256].tolist(), update_norm=norm
                                    )
                                    if (
                                        baseline
                                        and math.isfinite(baseline)
                                        and math.isfinite(norm / baseline)
                                    ):
                                        change["ratio"] = norm / baseline
                        if self.record(change):
                            if id(p) in self.optimizers:
                                self.writes[id(p)] = change
                            self.producer[id(p)] = (
                                weakref.ref(p),
                                len(self.events) - 1,
                            )
                    return result
                else:
                    if "empty" in name and "is_empty" not in name:
                        event["output"] = dict(
                            describe(outputs[0]), notice="Uninitialized storage"
                        )
                    else:
                        event["output"] = summary(outputs[0], 512, 128, check=True)
                        if len(outputs) > 1:
                            event["extra_outputs"] = [
                                summary(t, 512, 128, check=True) for t in outputs[1:]
                            ]
                    if not self.record(event):
                        return result
                for slot, t in enumerate(outputs):
                    if phase == "forward" and not event.get("auxiliary"):
                        self.wires[id(t)] = (weakref.ref(t), len(self.events) - 1, slot)
                    self.producer[id(t)] = (weakref.ref(t), len(self.events) - 1)
            except Exception as exc:
                self.stopped = str(exc)
            return result

    trace = Trace()
    stack = ExitStack()
    hooked = set()
    try:
        for name, x in tuple(ns.items()):
            if not isinstance(name, str) or name.startswith("_"):
                continue
            if issubclass(type(x), torch.nn.Module):
                for path, layer, data in layers(x):
                    for key, p in data.get("_parameters", {}).items():
                        if is_tensor(p):
                            if p.requires_grad and id(p) not in trace.param_names:
                                trace.handles.append(
                                    p.register_post_accumulate_grad_hook(
                                        trace.gradient_arrived
                                    )
                                )
                            trace.param_names.setdefault(
                                id(p), ".".join(k for k in (name, path, key) if k)
                            )
                            if is_tensor(p) and p.requires_grad:
                                trace.trainable.add(trace.param_names[id(p)])
                    if id(layer) not in hooked:
                        trace.handles.append(
                            layer.register_forward_pre_hook(
                                trace.enter_layer, with_kwargs=True
                            )
                        )
                        trace.handles.append(
                            layer.register_forward_hook(
                                trace.hook((name + "." + path).rstrip(".")),
                                with_kwargs=True,
                                always_call=True,
                            )
                        )
                        hooked.add(id(layer))
            if (
                m["mode"] == "visualize"
                and issubclass(type(x), torch.optim.Optimizer)
                and id(x) not in hooked
            ):
                trace.optimizer_names[id(x)] = name
                trace.handles.append(x.register_step_pre_hook(trace.optimizer_start))
                trace.handles.append(x.register_step_post_hook(trace.optimizer_done))
                hooked.add(id(x))
        trace.module_params = set(trace.param_names)
        for name, x in tuple(ns.items()):
            if (
                type(name) is str
                and not name.startswith("_")
                and is_tensor(x)
                and x.requires_grad
                and x.is_leaf
            ):
                if id(x) not in trace.param_names:
                    trace.handles.append(
                        x.register_post_accumulate_grad_hook(trace.gradient_arrived)
                    )
                trace.param_names.setdefault(id(x), name)
                trace.trainable.add(trace.param_names[id(x)])
        if m["mode"] == "visualize":
            # Models can also be constructed inside the recorded cell. Global
            # profiling hooks are temporary and restricted to this execution thread.
            import threading

            owner = threading.get_ident()
            dynamic = {}

            def discover(module, args):
                if (
                    threading.get_ident() != owner
                    or id(module) in hooked
                    or trace.stopped
                ):
                    return
                ref, _ = dynamic.get(id(module), (None, None))
                if ref is None or ref() is not module:
                    name = next(
                        (
                            key
                            for key, value in tuple(ns.items())
                            if value is module
                            and type(key) is str
                            and not key.startswith("_")
                        ),
                        type(module).__name__,
                    )
                    for path, layer, _ in layers(module):
                        dynamic[id(layer)] = (
                            weakref.ref(layer),
                            (name + "." + path).rstrip("."),
                        )
                trace.enter_layer(module, args, {})

            def discovered(module, args, out):
                if (
                    threading.get_ident() != owner
                    or id(module) in hooked
                    or trace.stopped
                ):
                    return
                ref, name = dynamic.get(id(module), (None, None))
                if ref is not None and ref() is module:
                    trace.hook(name)(module, args, {}, out)

            registry = torch.nn.modules.module
            stack.callback(registry.register_module_forward_pre_hook(discover).remove)
            stack.callback(
                registry.register_module_forward_hook(
                    discovered, always_call=True
                ).remove
            )
            stack.enter_context(trace)
            objective = trace.goals.get("objective")
            observer = training.observe_objective(
                ns, trace, objective.split()[1] if objective else None
            )
            stack.callback(setattr, observer, "ns", None)
            stack.enter_context(observer)
        _active = (trace, m["mode"], before, stack)
    except BaseException:
        stack.close()
        for handle in trace.handles:
            handle.remove()
        raise


def end(ns):
    global _active
    if _active is None:
        raise ValueError("No recording is active")
    trace, mode, before, stack = _active
    _active = None
    if trace is None:
        return dict(
            trace=[], mode=mode, metrics=metrics(ns, before), variables=variables(ns)
        )
    try:
        if stack is not None:
            stack.close()
    finally:
        for handle in trace.handles:
            handle.remove()
    for name, x in tuple(ns.items()):
        if not isinstance(name, str) or name.startswith("_"):
            continue
        ref, index = trace.producer.get(id(x), (None, None))
        if ref and ref() is x and index >= 0:
            trace.events[index].setdefault("name", name)
    parameters = parameter_report(ns, trace)
    issues = findings(trace, parameters)
    evidence = training.analyze(ns, trace, issues)
    return dict(
        findings=issues,
        evidence=evidence,
        steps=trace.steps,
        intent=trace.goals,
        trace=trace.events,
        mode=mode,
        notice=trace.stopped,
        variables=variables(ns),
        metrics=metrics(ns, before),
        parameters=parameters,
    )


def request(ns, m):
    from IPython.display import display

    match m["cmd"]:
        case "ml":
            data = {"ml": ml.inspect(ns, m)}
        case "audit" | "register" | "preflight":
            field = "preflight" if m["cmd"] == "preflight" else "audit"
            try:
                names = m["names"]
                for name in names:
                    if not name.isidentifier() or name not in ns:
                        raise ValueError(
                            f"Missing variable {name}. Use existing names only."
                        )
                if field == "preflight":
                    result = experiments.preflight(ns, names)
                elif m["cmd"] == "register":
                    result = experiments.register(ns, names)
                else:
                    result = experiments.audit(ns, names, training.audit)
                data = {field: result}
            except Exception as exc:
                data = {field: {"error": f"{type(exc).__name__} · {exc}"}}
        case "snapshot":
            global _journal_before
            data = {}
            if m["before"]:
                _journal_before = scalar_state(ns)
            else:
                data["metrics"] = {
                    k: v
                    for k, v in metrics(ns, _journal_before).items()
                    if not experiments.sensitive(k)
                }
                _journal_before = {}
            if m.get("environment"):
                data["environment"] = experiments.environment()
            data["state"] = experiments.snapshot(ns, m["datasets"])
        case "variables":
            data = {"variables": variables(ns)}
        case "inspect":
            if m.get("call_only"):
                pairs = comparisons(ns, comparison_calls(ns, m["context"]))
                if not pairs:
                    return
                data = {
                    "object": dict(
                        name="Comparison", type="Tensor check", comparisons=pairs
                    )
                }
            else:
                data = {"object": inspect(ns, m)}
        case "compare":
            pairs = [(m["left"], m["right"])] if "left" in m else gradient_pairs(ns)
            data = {
                "object": dict(
                    name="Comparison",
                    type="Tensor check",
                    comparisons=[
                        compare(ns, a, b, m.get("rtol", 1e-5), m.get("atol", 1e-8))
                        for a, b in pairs
                    ],
                )
            }
        case "watch":
            pairs = comparisons(ns, comparison_calls(ns, m["code"]))
            if pairs:
                data = {
                    "object": dict(
                        name="Comparison", type="Tensor check", comparisons=pairs
                    )
                }
            elif m.get("watch"):
                data = {"object": inspect(ns, m["watch"])}
            else:
                return
        case "begin":
            return begin(ns, m)
        case "end":
            data = end(ns)
            if m.get("ok"):
                data["comparisons"] = comparisons(ns, comparison_calls(ns, m["code"]))
        case _:
            raise ValueError("Unknown lens command")
    display({"application/vnd.axon+json": data}, raw=True)

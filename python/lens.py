"""Executed only on explicit request inside IPython. Return JSON primitives, never objects."""

import json
import math
import sys
import time
import weakref

_active = None
_observed = {}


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
        info.update(shape=list(x.shape), device="cpu", bytes=x.nbytes)
    elif type(x) in (str, int, float, bool, type(None)):
        info["preview"] = repr(x[:120] if type(x) is str else x)[:120]
    elif type(x) in (list, tuple, dict, set):
        info["preview"] = f"{len(x)} entries"
    elif "pandas" in sys.modules and type(x) is sys.modules["pandas"].DataFrame:
        info["shape"] = list(x.shape)
    return info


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
            rows.append(dict(name=name, **describe(x)))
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


def summary(x, limit=16384, preview=256):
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


def inspect(ns, m):
    name = m["name"]
    if m.get("explicit"):
        x = eval(name, ns)
    elif name.isidentifier() and name in ns:
        x = ns[name]
    else:
        raise ValueError("Select one existing variable name")
    info = describe(x)
    if is_tensor(x) or is_array(x):
        if m.get("grad"):
            if not is_tensor(x) or gradient(x) is None:
                raise ValueError("No retained gradient")
            x = x.grad
        info = summary(x)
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


def tensors(x):
    if is_tensor(x):
        yield x
    elif type(x) in (list, tuple):
        for t in x[:64]:
            yield from tensors(t)


def begin(ns, m):
    global _active
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode

    if _active:
        raise ValueError("Already recording")
    _observed.clear()
    cap = max(1, min(4096, m.get("limit", 512)))
    budget = max(1, min(256, m.get("budget", 256))) * 1024**2

    class Trace(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.events = []
            self.producer = {}
            self.handles = []
            self.remaining = budget
            self.stopped = ""
            self.guard = False
            self.rates = {}
            self.param_names = {}
            self.writes = {}
            self.optimizers = {}

        def optimizer_start(self, opt, args, kwargs):
            self.writes.clear()
            self.rates.clear()
            self.optimizers.clear()
            if self.stopped:
                return
            for group in opt.param_groups:
                for p in group["params"]:
                    self.optimizers[id(p)] = weakref.ref(opt)
                    if type(group.get("lr")) in (int, float):
                        self.rates[id(p)] = group["lr"]

        def optimizer_done(self, opt, args, kwargs):
            self.guard = True
            try:
                for group in opt.param_groups:
                    for p in group["params"]:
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
            cost = len(json.dumps(e)) * 8 + 2048
            if self.remaining < cost or len(self.events) >= cap:
                self.stopped = (
                    "Capture limit reached. Remaining operations were not recorded."
                )
                return False
            self.remaining -= cost
            self.events.append(e)
            return True

        def hook(self, name):
            def observe(module, args, out):
                if self.stopped:
                    return
                self.guard = True
                try:
                    x = next(tensors(args), None)
                    y = next(tensors(out), None)
                    if y is not None:
                        event = dict(
                            op=name,
                            phase="layer",
                            inputs=[list(x.shape)] if x is not None else [],
                            output=summary(y, 512, 64),
                        )
                        if self.record(event):
                            if y.requires_grad and m["mode"] == "inspect":

                                def capture_grad(grad):
                                    if not self.stopped:
                                        try:
                                            self.record(
                                                dict(
                                                    op=name,
                                                    phase="backward",
                                                    inputs=[list(y_shape)],
                                                    output=summary(grad, 512, 64),
                                                )
                                            )
                                        except Exception as exc:
                                            self.stopped = str(exc)

                                y_shape = tuple(y.shape)
                                self.handles.append(y.register_hook(capture_grad))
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
                inputs = list(tensors(args))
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
                updates = []
                if name.endswith("_") and args and node is None:
                    for p in tensors(args[0]):
                        if p.is_leaf and p.requires_grad and gradient(p) is not None:
                            updates.append(
                                (p, summary(p, 256, 256), summary(p.grad, 256, 64))
                            )
                            if len(updates) >= 16:
                                break
                if name in (
                    "mm",
                    "bmm",
                    "addmm",
                    "tanh",
                    "relu",
                    "sigmoid",
                    "index",
                    "embedding",
                    "_softmax",
                    "native_batch_norm",
                    "view",
                    "permute",
                    "cat",
                    "transpose",
                    "nll_loss_forward",
                    "add",
                    "mul",
                    "sum",
                    "mean",
                ):
                    event["operands"] = [summary(t, 128, 64) for t in inputs[:3]]
            except Exception as exc:
                self.stopped = str(exc)
            start = time.perf_counter()
            result = func(*args, **kwargs)
            if self.stopped:
                return result
            try:
                event["host_us"] = round((time.perf_counter() - start) * 1e6, 1)
                outputs = list(tensors(result))
                if not outputs:
                    return result
                if updates:
                    import numpy as np

                    for p, before, grad in updates:
                        after = summary(p, 256, 256)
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
                        a, b = before.get("values", []), after.get("values", [])
                        if a and None not in a + b:
                            diff = np.array(b) - a
                            norm = float(np.linalg.norm(diff))
                            if not math.isfinite(norm):
                                self.stopped = "Non-finite update norm"
                                return result
                            change.update(
                                delta=diff.tolist(),
                                update_norm=norm,
                                ratio=norm / before["l2"] if before.get("l2") else None,
                            )
                        if self.record(change):
                            if id(p) in self.optimizers:
                                self.writes[id(p)] = change
                            self.producer[id(p)] = (
                                weakref.ref(p),
                                len(self.events) - 1,
                            )
                    return result
                else:
                    event["output"] = summary(outputs[0], 512, 128)
                    if not self.record(event):
                        return result
                for t in outputs:
                    self.producer[id(t)] = (weakref.ref(t), len(self.events) - 1)
            except Exception as exc:
                self.stopped = str(exc)
            return result

    trace = Trace()
    hooked = set()
    try:
        for name, x in tuple(ns.items()):
            if not isinstance(name, str) or name.startswith("_"):
                continue
            if issubclass(type(x), torch.nn.Module):
                for path, layer, data in layers(x):
                    for key, p in data.get("_parameters", {}).items():
                        if is_tensor(p):
                            trace.param_names[id(p)] = ".".join(
                                k for k in (name, path, key) if k
                            )
                    if id(layer) not in hooked:
                        trace.handles.append(
                            layer.register_forward_hook(
                                trace.hook((name + "." + path).rstrip("."))
                            )
                        )
                        hooked.add(id(layer))
            if (
                m["mode"] == "visualize"
                and issubclass(type(x), torch.optim.Optimizer)
                and id(x) not in hooked
            ):
                trace.handles.append(x.register_step_pre_hook(trace.optimizer_start))
                trace.handles.append(x.register_step_post_hook(trace.optimizer_done))
                hooked.add(id(x))
        if m["mode"] == "visualize":
            trace.__enter__()
        _active = (trace, m["mode"])
    except BaseException:
        for handle in trace.handles:
            handle.remove()
        raise


def end(ns):
    global _active
    if _active is None:
        raise ValueError("No recording is active")
    trace, mode = _active
    _active = None
    try:
        if mode == "visualize":
            trace.__exit__(None, None, None)
    finally:
        for handle in trace.handles:
            handle.remove()
    for name, x in tuple(ns.items()):
        if not isinstance(name, str) or name.startswith("_"):
            continue
        ref, index = trace.producer.get(id(x), (None, None))
        if ref and ref() is x and index >= 0:
            trace.events[index].setdefault("name", name)
    return dict(trace=trace.events, notice=trace.stopped, variables=variables(ns))


def request(ns, m):
    from IPython.display import display

    match m["cmd"]:
        case "variables":
            data = {"variables": variables(ns)}
        case "inspect":
            data = {"object": inspect(ns, m)}
        case "begin":
            return begin(ns, m)
        case "end":
            data = end(ns)
            if is_tensor(ns.get("loss")) and ns["loss"].numel() == 1:
                data["loss"] = summary(ns["loss"])
        case _:
            raise ValueError("Unknown lens command")
    display({"application/vnd.axon+json": data}, raw=True)

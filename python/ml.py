"""Passive ML snapshots. Only bounded, plain JSON leaves the kernel."""

import math
import sys
from itertools import islice

COLUMNS = 6
ROWS = 10
SAMPLE = 1024


def estimator(x):
    # Don't import sklearn, look up arbitrary attributes or call get_params on
    # notebook objects. Only recognize classes from loaded sklearn modules.
    cls = type(x)
    module = type.__getattribute__(cls, "__module__")
    if type(module) is not str or not module.startswith("sklearn."):
        return False
    base = sys.modules.get("sklearn.base")
    owner = sys.modules.get(module)
    return (
        base is not None
        and owner is not None
        and vars(owner).get(cls.__name__) is cls
        and base.BaseEstimator in cls.__mro__
    )


def scalar(x):
    import numpy as np

    if type.__getattribute__(type(x), "__module__") == "numpy" and issubclass(
        type(x), np.generic
    ):
        x = x.item()
    if type(x) is float:
        return x if math.isfinite(x) else None
    if type(x) is bytes:
        return repr(x[:48])
    if type(x) is str:
        return x[:96]
    if type(x) in (int, bool, type(None)):
        return x
    if type(x) in (list, tuple):
        return f"{type(x).__name__} · {len(x)}"
    return f"<{type(x).__name__}>"


def plain(d, limit=32):
    return {
        k[:64]: scalar(v)
        for k, v in islice(d.items(), limit)
        if type(k) is str and not k.startswith("_") and not k.endswith("_")
    }


def array(ns, name):
    import numpy as np

    if not name.isidentifier() or type(ns.get(name)) is not np.ndarray:
        raise ValueError(f"Choose a live NumPy array for {name[:60]}.")
    x = ns[name]
    if x.ndim not in (1, 2) or not x.size or x.dtype.kind not in "biufUS":
        raise ValueError("Use a nonempty 1D or 2D array of real numbers or strings.")
    if x.dtype.itemsize > 4096:
        raise ValueError("Use arrays with elements of at most 4 KiB.")
    return x


def preview(x, i, start=0):
    if x.ndim == 1:
        return [scalar(x[i])]
    return [scalar(v) for v in x[i, start : start + COLUMNS]]


def profile(ns, name, m):
    import numpy as np

    x = array(ns, name)
    a = x[:, None] if x.ndim == 1 else x
    n, width = a.shape
    start = min(max(0, int(m.get("column", 0))), width - 1)
    offset = min(max(0, int(m.get("offset", 0))), n - 1)
    # Select rows *after* narrowing the view. Never flatten or copy all columns.
    block = a[:, start : start + COLUMNS]
    if n > SAMPLE:
        block = block[np.linspace(0, n - 1, SAMPLE, dtype=np.int64)]
    columns = []
    result = dict(
        ml="array",
        name=name,
        shape=list(x.shape),
        dtype=str(x.dtype),
        bytes=x.nbytes,
        strides=list(x.strides),
        owns=bool(x.flags.owndata),
        writable=bool(x.flags.writeable),
        rows=n,
        width=width,
        sampled=len(block),
        column=start,
        offset=offset,
        preview=[preview(a, i, start) for i in range(offset, min(n, offset + ROWS))],
        columns=columns,
    )
    aliases = []
    for key, other in islice(ns.items(), 1000):
        if (
            type(key) is str
            and key != name
            and not key.startswith("_")
            and type(other) is np.ndarray
            and np.may_share_memory(x, other)
        ):
            aliases.append(key[:64])
            if len(aliases) == 8:
                break
    result["aliases"] = aliases
    numeric = x.dtype.kind in "biuf"
    with np.errstate(all="ignore"):
        for index, col in enumerate(block.T, start):
            finite = col[np.isfinite(col)] if numeric else col
            keys, counts = np.unique(finite, return_counts=True)
            stats: dict = dict(
                index=index, invalid=len(col) - len(finite), unique=len(keys)
            )
            if len(keys) and (len(keys) <= 12 or not numeric):
                stats["frequencies"] = [
                    [scalar(keys[j]), int(counts[j])]
                    for j in np.argsort(-counts, kind="stable")[:8]
                ]
            if numeric and len(finite):
                values = finite.astype(np.float64)
                lo, mid, hi = np.percentile(values, [25, 50, 75])
                fence = 1.5 * (hi - lo)
                stats.update(
                    min=scalar(finite.min()),
                    max=scalar(finite.max()),
                    mean=scalar(values.mean()),
                    std=scalar(values.std()),
                    median=scalar(mid),
                    outliers=int(((values < lo - fence) | (values > hi + fence)).sum()),
                )
                try:
                    stats["hist"] = np.histogram(values, bins=16)[0].tolist()
                except (ValueError, IndexError, OverflowError):
                    pass
            columns.append(stats)
        if numeric and len(columns) > 1:
            valid = block[np.isfinite(block).all(axis=1)]
            result["complete"] = len(valid)
            if len(valid) >= 2:
                result["correlation"] = [
                    [scalar(v) for v in row] for row in np.corrcoef(valid.T)
                ]
    return result


def children(d):
    steps = d.get("steps")
    if type(steps) is list:
        for pair in steps[:32]:
            if type(pair) is tuple and len(pair) == 2 and type(pair[0]) is str:
                yield pair[0][:64], pair[1]
    if "best_estimator_" in d:
        yield "Best estimator", d["best_estimator_"]


def status(x):
    d = vars(x)
    return (
        "Fitted"
        if any(k.endswith("_") and not k.startswith("_") for k in d)
        else "No learned attributes"
    )


def node(x):
    info = {"type": type(x).__name__}
    if not estimator(x):
        return dict(
            info, status="Bypass" if x is None or type(x) is str else "Unsupported"
        )
    d = vars(x)
    info.update(status=status(x), inputs=scalar(d.get("n_features_in_")))
    if "n_components_" in d:
        info["outputs"] = scalar(d["n_components_"])
    if type(d.get("steps")) is list:
        info["status"] = f"{len(d['steps'])} steps"
    return info


def importance(d):
    """Aggregate bounded native tree statistics without invoking model methods."""
    import numpy as np

    tree_module = sys.modules.get("sklearn.tree._tree")
    if tree_module is None:
        return None
    forest = d.get("estimators_")
    if type(forest) is list:
        if len(forest) > 512:
            return None
        trees = [vars(t).get("tree_") for t in forest if estimator(t)]
    else:
        trees = [d.get("tree_")]
    if not trees or any(type(t) is not tree_module.Tree for t in trees):
        return None
    if sum(t.node_count + t.n_features for t in trees) > 1_000_000:
        return None
    values = np.zeros(trees[0].n_features)
    for t in trees:
        if t.n_features != len(values):
            return None
        values += t.compute_feature_importances()
    return values / values.sum() if values.sum() else values


def search(d):
    import numpy as np

    cv = d["cv_results_"]
    scores = cv.get("mean_test_score")
    if type(scores) is not np.ndarray:
        return dict(
            notice="Multiple scoring metrics. Inspect best parameters when available."
        )
    n = min(len(scores), 10000)
    scores = scores[:n]
    valid = np.flatnonzero(np.isfinite(scores))
    ranked = valid[np.argsort(-scores[valid], kind="stable")[:12]]
    return dict(
        total=len(cv["params"]),
        checked=n,
        failed=n - len(valid),
        trials=[
            dict(
                index=int(i),
                score=scalar(scores[i]),
                std=scalar(cv["std_test_score"][i]),
                seconds=scalar(cv["mean_fit_time"][i]),
                params=plain(cv["params"][i], 8),
            )
            for i in ranked
        ],
    )


def model(x, name, path):
    import numpy as np

    trail = [name]
    if len(path) > 8:
        raise ValueError("Pipeline nesting exceeds eight levels.")
    for i in path:
        options = list(children(vars(x)))
        if (
            type(i) is not int
            or not 0 <= i < len(options)
            or not estimator(options[i][1])
        ):
            raise ValueError("Step unavailable. Inspect the pipeline again.")
        label, x = options[i]
        trail.append(label)
    d = vars(x)
    result = dict(ml="model", name=name, path=path, trail=trail, **node(x))
    result["steps"] = [
        dict(name=label, available=estimator(step), **node(step))
        for label, step in children(d)
    ]
    if type(d.get("steps")) is list and len(d["steps"]) > 32:
        result["notice"] = "Showing the first 32 steps."
    result["params"] = plain(
        {k: v for k, v in d.items() if not k.startswith("_") and not k.endswith("_")}
    )
    facts = {}
    for key in (
        "n_features_in_",
        "n_outputs_",
        "n_samples_",
        "n_samples_seen_",
        "n_components_",
        "n_iter_",
        "inertia_",
        "n_splits_",
        "best_score_",
        "refit_time_",
        "oob_score_",
        "loss_",
    ):
        if key in d and type(d[key]) is not np.ndarray:
            facts[key] = scalar(d[key])
    for key in (
        "classes_",
        "intercept_",
        "n_iter_",
        "n_support_",
        "class_count_",
        "feature_names_in_",
    ):
        a = d.get(key)
        if type(a) is np.ndarray:
            values = [scalar(v) for v in a.flat[:16]]
            if a.size > 16:
                values.append("…")
            facts[key] = values
    if type(d.get("estimators_")) in (list, np.ndarray):
        facts["Fitted estimators"] = len(d["estimators_"])
    if type(d.get("best_params_")) is dict:
        result["best"] = plain(d["best_params_"])
    if type(d.get("cv_results_")) is dict:
        result["search"] = search(d)
    for key in (
        "support_vectors_",
        "components_",
        "cluster_centers_",
        "labels_",
        "_fit_X",
    ):
        value = d.get(key)
        if type(value) is np.ndarray:
            facts[("Training data" if key == "_fit_X" else key) + " shape"] = list(
                value.shape
            )
    tree = d.get("tree_")
    module = sys.modules.get("sklearn.tree._tree")
    if module is not None and type(tree) is module.Tree:
        facts["Tree depth"] = int(tree.max_depth)
        facts["Tree nodes"] = int(tree.node_count)
    result["facts"] = facts
    vectors = []
    result["vectors"] = vectors
    names = d.get("feature_names_in_")
    weights = None
    if "tree_" in d or type(x).__name__ in (
        "RandomForestClassifier",
        "RandomForestRegressor",
        "ExtraTreesClassifier",
        "ExtraTreesRegressor",
    ):
        weights = importance(d)
    if weights is None and ("tree_" in d or type(d.get("estimators_")) is list):
        result["notice"] = "Feature importance unavailable for this ensemble or size."
    for key, title in (
        ("importance", "Feature importance"),
        ("coef_", "Coefficients"),
        ("explained_variance_ratio_", "Explained variance ratio"),
        ("cluster_centers_", "Cluster centers"),
        ("components_", "Components"),
        ("mean_", "Mean"),
        ("scale_", "Scale"),
        ("statistics_", "Imputation values"),
        ("class_prior_", "Class priors"),
        ("loss_curve_", "Training loss"),
    ):
        a = weights if key == "importance" else d.get(key)
        if key == "loss_curve_" and type(a) is list:
            a = np.array([scalar(v) for v in a[-64:]])
            title += " · last 64"
        if (
            type(a) is not np.ndarray
            or a.ndim not in (1, 2)
            or a.dtype.kind not in "biuf"
        ):
            continue
        for i, row in enumerate(a[:4] if a.ndim == 2 else (a,)):
            ranked = key in ("importance", "coef_", "components_")
            order = np.arange(len(row) if key == "loss_curve_" else min(len(row), 12))
            if ranked:
                order = np.argsort(-np.abs(row[:10000].astype(float)), kind="stable")[
                    :12
                ]
            use_names = (
                (
                    ranked
                    or key in ("mean_", "scale_", "statistics_", "cluster_centers_")
                )
                and type(names) is np.ndarray
                and names.shape == row.shape
            )
            vectors.append(
                dict(
                    title=title + (f" · row {i}" if a.ndim == 2 else ""),
                    shape=list(a.shape),
                    ranked=ranked,
                    checked=min(10000, len(row)) if ranked else len(order),
                    labels=[scalar(names[j]) if use_names else int(j) for j in order],
                    values=[scalar(row[j]) for j in order],
                )
            )
    return result


def roc(y, scores):
    """Group tied scores before measuring area. Thin the plotted line only."""
    import numpy as np

    positives = int(y.sum())
    negatives = len(y) - positives
    if not positives or not negatives:
        return None
    order = np.argsort(scores)[::-1]
    ranked = scores[order]
    ends = np.flatnonzero(np.r_[ranked[1:] != ranked[:-1], True])
    tp = np.cumsum(y[order], dtype=np.int64)[ends]
    tpr = np.r_[0.0, tp / positives]
    fpr = np.r_[0.0, (ends + 1 - tp) / negatives]
    auc = float(np.sum(np.diff(fpr) * (tpr[:-1] + tpr[1:]) / 2))
    keep = np.linspace(0, len(tpr) - 1, min(256, len(tpr)), dtype=int)
    return dict(auc=auc, points=np.column_stack([fpr[keep], tpr[keep]]).tolist())


def evaluate(ns, m):
    import numpy as np

    names = m["names"]
    if len(names) not in (2, 3):
        raise ValueError(
            "Enter actual and predicted names, optionally followed by a data array."
        )
    arrays = [array(ns, k) for k in names]
    y, pred = arrays[:2]
    n = len(y)
    if any(len(a) != n for a in arrays):
        raise ValueError(
            "Actuals, predictions and optional data must have the same row count."
        )
    if y.size != n or pred.size != n:
        raise ValueError("Select single-output vectors, one value per row.")
    if n > 1_000_000 or y.nbytes + pred.nbytes > 32_000_000:
        raise ValueError(
            "Select up to one million rows and 32 MB of labels and predictions."
        )
    y, pred = y.reshape(-1), pred.reshape(-1)
    for a in (y, pred):
        if a.dtype.kind in "biuf" and not np.isfinite(a).all():
            raise ValueError("Labels and predictions must be finite.")
    task = m["task"]
    result = dict(ml=task, names=names, rows=n)
    if task == "regression":
        if y.dtype.kind not in "biuf" or pred.dtype.kind not in "biuf":
            raise ValueError("Regression needs numeric arrays.")
        with np.errstate(all="ignore"):
            y, pred = y.astype(float), pred.astype(float)
            residual = y - pred
            mse = (residual**2).mean()
            var = y.var()
            if not np.isfinite(mse) or not np.isfinite(var):
                raise ValueError("Rescale inputs to compute finite error statistics.")
            result.update(
                metrics={
                    "MAE": scalar(abs(residual).mean()),
                    "RMSE": scalar(np.sqrt(mse)),
                    "MSE": scalar(mse),
                    "R²": scalar(1 - mse / var) if var else None,
                },
                hist=np.histogram(residual, bins=24)[0].tolist(),
                low=scalar(residual.min()),
                high=scalar(residual.max()),
            )
            keep = np.linspace(0, n - 1, min(256, n), dtype=int)
            result["scatter"] = np.column_stack([y[keep], pred[keep]]).tolist()
            indices = np.argsort(-abs(residual), kind="stable")[:ROWS]
    elif task in ("classification", "probability"):
        if task == "probability":
            threshold = int(m.get("threshold", 50))
            if (
                not 0 <= threshold <= 100
                or y.dtype.kind not in "biuf"
                or pred.dtype.kind not in "biuf"
                or not ((y == 0) | (y == 1)).all()
                or pred.min() < 0
                or pred.max() > 1
            ):
                raise ValueError(
                    "Use 0/1 targets and positive-class probabilities in [0, 1]."
                )
            result["threshold"] = threshold
            result["roc"] = roc(y, pred)
            pred = (pred >= threshold / 100).astype(int)
            labels = np.array([0, 1])
            actual, predicted = y.astype(int), pred
        else:
            if (y.dtype.kind in "US") != (pred.dtype.kind in "US") or (
                y.dtype.kind in "US" and y.dtype.kind != pred.dtype.kind
            ):
                raise ValueError("Choose matching numeric or string label types.")
            for a in (y, pred):
                if a.dtype.kind == "f" and not (a == np.floor(a)).all():
                    raise ValueError(
                        "Use discrete class labels or switch to Probabilities."
                    )
                if a.dtype.kind in "iu" and (
                    int(a.max()) > 2**53 or int(a.min()) < -(2**53)
                ):
                    raise ValueError("Use string labels for very large class IDs.")
            labels, ids = np.unique(np.concatenate([y, pred]), return_inverse=True)
            actual, predicted = ids[:n], ids[n:]
        k = len(labels)
        if k > 24:
            raise ValueError(
                "The matrix supports up to 24 classes. For continuous values choose Regression."
            )
        counts = np.bincount(actual * k + predicted, minlength=k * k).reshape(k, k)
        truth, guesses, correct = counts.sum(1), counts.sum(0), counts.diagonal()
        precision = correct / guesses.clip(min=1)
        recall = correct / truth.clip(min=1)
        f1 = 2 * correct / (truth + guesses).clip(min=1)
        result.update(
            labels=[scalar(v) for v in labels],
            matrix=counts.tolist(),
            metrics={
                "Accuracy": float(correct.sum() / n),
                "Macro F1": float(f1.mean()),
                "Macro precision": float(precision.mean()),
                "Macro recall": float(recall.mean()),
            },
            classes=[
                [int(truth[j]), float(precision[j]), float(recall[j]), float(f1[j])]
                for j in range(k)
            ],
        )
        if "cell" in m:
            i, j = m["cell"]
            if not (0 <= i < k and 0 <= j < k):
                raise ValueError("Choose a cell in the current matrix.")
            result["cell"] = [i, j]
            indices = np.flatnonzero((actual == i) & (predicted == j))
        else:
            indices = np.flatnonzero(actual != predicted)
        offset = min(max(0, int(m.get("offset", 0))), max(0, len(indices) - 1))
        result.update(matches=len(indices), offset=offset)
        indices = indices[offset : offset + ROWS]
    else:
        raise ValueError("Unknown evaluation task.")
    result["examples"] = [
        dict(
            index=int(i),
            actual=scalar(y[i]),
            predicted=scalar(pred[i]),
            values=preview(arrays[2], i) if len(arrays) == 3 else [],
            probability=scalar(arrays[1].flat[i]) if task == "probability" else None,
            error=scalar(residual[i]) if task == "regression" else None,
        )
        for i in indices
    ]
    return result


def inspect(ns, m):
    if "task" in m:
        return evaluate(ns, m)
    name = m["name"]
    if not name.isidentifier() or name not in ns:
        raise ValueError("Choose an existing variable name.")
    if estimator(ns[name]):
        return model(ns[name], name, m.get("path", []))
    return profile(ns, name, m)

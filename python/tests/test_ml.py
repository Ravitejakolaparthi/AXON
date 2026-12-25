import json
import sys
import weakref
from pathlib import Path

import numpy as np
import pytest
from sklearn import metrics
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parents[1]))
import lens  # noqa: E402
import ml  # noqa: E402


def test_array_profile():
    x = np.array([[1, 1, 4], [2, 2, 4], [3, 3, 4], [np.nan, np.inf, 4]])
    data = ml.inspect(dict(X=x, alias=x[:, 0]), dict(name="X"))
    assert data["aliases"] == ["alias"]
    assert data["complete"] == 3
    assert data["correlation"][0] == [1.0, 1.0, None]
    assert data["columns"][0]["mean"] == 2
    assert data["columns"][1]["invalid"] == 1
    assert data["columns"][2]["frequencies"] == [[4, 4]]
    assert data["preview"][-1] == [None, None, 4]
    json.dumps(data, allow_nan=False)
    # A 16 GB logical view must stay bounded, even with reversed strides.
    a = np.broadcast_to(np.arange(2000)[::-1], (1_000_000, 2000))
    info = ml.inspect(dict(a=a), dict(name="a", column=6, offset=999998))
    assert len(json.dumps(info, allow_nan=False)) < 12000
    assert info["sampled"] == 1024
    assert info["preview"] == [[1993, 1992, 1991, 1990, 1989, 1988]] * 2
    assert info["writable"] is False
    text = ml.inspect(dict(a=np.array(["cat", "dog", "dog"])), dict(name="a"))
    assert text["columns"][0]["frequencies"] == [["dog", 2], ["cat", 1]]


@pytest.mark.parametrize("search_cls", [GridSearchCV, RandomizedSearchCV])
def test_search_and_pipeline(search_cls):
    x, y = load_iris(return_X_y=True)
    pipe = make_pipeline(StandardScaler(), PCA(2), LogisticRegression())
    opts = dict(n_iter=2, random_state=10) if search_cls is RandomizedSearchCV else {}
    g = search_cls(pipe, {"pca__n_components": [1, 2]}, cv=3, **opts)
    assert lens.inspect(dict(g=g), dict(name="g"))["status"] == "No learned attributes"
    g.fit(x, y)
    ns = dict(g=g)
    data = lens.inspect(ns, dict(name="g"))
    assert data["search"]["trials"][0]["score"] == pytest.approx(g.best_score_)
    assert data["best"] == g.best_params_
    assert (
        ml.inspect(ns, dict(name="g", path=[0]))["steps"][1]["outputs"]
        == g.best_estimator_[1].n_components_
    )
    pca = ml.inspect(ns, dict(name="g", path=[0, 1]))
    assert pca["vectors"][0]["values"] == pytest.approx(
        g.best_estimator_[1].explained_variance_ratio_
    )
    assert ml.inspect(ns, dict(name="g", path=[0, 2]))["vectors"][0][
        "title"
    ].startswith("Coefficients")
    json.dumps(data, allow_nan=False)


def test_forest_and_safety():
    x, y = load_iris(return_X_y=True)
    forest = RandomForestClassifier(n_estimators=12, random_state=1).fit(x, y)
    expected = forest.feature_importances_

    class Trap:
        def __repr__(self):
            raise AssertionError("repr called")

        def __call__(self, *args, **kwargs):
            raise AssertionError("method called")

        def __array__(self, *args, **kwargs):
            raise AssertionError("coercion called")

    forest.get_params = forest.predict = forest.fit = Trap()
    ns = dict(model=forest)
    assert lens.variables(ns)[0]["ml_kind"] == "model"
    data = lens.inspect(ns, dict(name="model"))
    assert data["facts"]["Fitted estimators"] == 12
    importance = data["vectors"][0]
    assert importance["values"] == pytest.approx(expected[importance["labels"]])
    json.dumps(data, allow_nan=False)
    ref = weakref.ref(forest)
    del ns, forest
    assert ref() is None
    for name in ("a", "a[0]", "a()", "a.foo"):
        with pytest.raises(ValueError):
            ml.inspect(dict(a=np.empty(1, dtype=object)), dict(name=name))


def test_classification_and_paging():
    y = np.array(["A", "B", "C", "C"] * 16)
    p = np.array(["A", "C", "C", "A"] * 16)
    x = np.arange(len(y) * 9).reshape(-1, 9)
    data = ml.inspect(
        dict(y=y, p=p, x=x),
        dict(task="classification", names=["y", "p", "x"], cell=[1, 2], offset=10),
    )
    assert data["matrix"] == metrics.confusion_matrix(y, p).tolist()
    assert data["metrics"]["Macro F1"] == pytest.approx(
        metrics.f1_score(y, p, average="macro", zero_division=0)
    )
    assert data["matches"] == 16 and len(data["examples"]) == 6
    assert data["examples"][0]["index"] == 41
    assert data["examples"][0]["values"] == x[41, :6].tolist()
    json.dumps(data, allow_nan=False)


def test_probabilities_and_regression():
    y = np.array([0, 1, 1, 0])
    p = np.array([0.1, 0.5, 0.95, 0.6])
    ns = dict(y=y[:, None], p=p)
    for threshold in (40, 50, 75):
        result = ml.evaluate(
            ns, dict(names=["y", "p"], task="probability", threshold=threshold)
        )
        assert (
            result["matrix"]
            == metrics.confusion_matrix(y, p >= threshold / 100).tolist()
        )
    r = ml.evaluate(ns, dict(names=["y", "p"], task="regression"))
    assert r["metrics"]["MAE"] == pytest.approx(metrics.mean_absolute_error(y, p))
    assert r["metrics"]["R²"] == pytest.approx(metrics.r2_score(y, p))
    assert r["examples"][0]["index"] == 3
    assert sum(r["hist"]) == 4
    for a in (
        p[:-1],
        np.column_stack([p, p]),
        np.array([np.nan, 0, 1, 0]),
        np.zeros(0),
        np.array([2, 0, 1, 0]),
    ):
        with pytest.raises(ValueError):
            ml.evaluate(dict(y=y, p=a), dict(names=["y", "p"], task="probability"))


def test_roc_and_array_limits():
    y = np.array([1, 1, 0, 1, 0, 0])
    scores = np.array([0.6, 0.3, 0.6, 0.5, 0.2, 0.5])
    data = ml.evaluate(dict(y=y, s=scores), dict(task="probability", names=["y", "s"]))
    assert data["roc"]["auc"] == pytest.approx(metrics.roc_auc_score(y, scores))
    assert data["roc"]["points"][-1] == [1, 1]
    assert data["examples"][0]["probability"] == 0.3
    assert ml.roc(np.ones(10), np.ones(10)) is None
    a = np.broadcast_to(np.arange(1024), (1_000_000, 1024))
    snapshot = lens.inspect(dict(X=a), dict(name="X"))
    assert snapshot["counts_sampled"] and snapshot["grid"] == [32, 32]
    assert snapshot["samples"] == 16384

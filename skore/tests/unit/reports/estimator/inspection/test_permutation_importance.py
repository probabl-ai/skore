import numpy as np
import pandas as pd
import pytest
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.metrics import make_scorer, root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from skore import EstimatorReport, PermutationImportanceDisplay
from skore._utils.skrub import SKRUB_AT_LEAST_0_12
from skore._utils.testing import check_cache_changed


@pytest.mark.parametrize(
    "at_step, expected_features",
    [
        (0, ["Feature #0", "Feature #1", "Feature #2", "Feature #3"]),
        (1, ["x0", "x1", "x2", "x3"]),
        (-1, ["pca0", "pca1"]),
    ],
)
def test_at_step_int(regression_train_test_split, at_step, expected_features):
    X_train, X_test, y_train, y_test = regression_train_test_split
    pipeline = make_pipeline(StandardScaler(), PCA(n_components=2), LinearRegression())
    report = EstimatorReport(
        pipeline, X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test
    )
    display = report.inspection.permutation_importance(seed=42, at_step=at_step)
    assert isinstance(display, PermutationImportanceDisplay)
    assert set(display.importances["feature"]) == set(expected_features)


def test_at_step_str(regression_train_test_split):
    X_train, X_test, y_train, y_test = regression_train_test_split
    pipeline = make_pipeline(StandardScaler(), PCA(n_components=2), LinearRegression())
    report = EstimatorReport(
        pipeline, X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test
    )
    display = report.inspection.permutation_importance(seed=42, at_step="pca")
    assert isinstance(display, PermutationImportanceDisplay)
    assert set(display.importances["feature"]) == {"x0", "x1", "x2", "x3"}


def test_at_step_non_pipeline_int(regression_train_test_split):
    X_train, X_test, y_train, y_test = regression_train_test_split
    report = EstimatorReport(
        LinearRegression(),
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
    )
    display_start = report.inspection.permutation_importance(seed=42, at_step=0)
    display_end = report.inspection.permutation_importance(seed=42, at_step=-1)
    assert len(display_start.importances) == len(display_end.importances)


def test_at_step_non_pipeline_str(regression_train_test_split):
    X_train, X_test, y_train, y_test = regression_train_test_split
    report = EstimatorReport(
        LinearRegression(),
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
    )
    with pytest.raises(
        ValueError,
        match="at_step can only be a string when the estimator is a Pipeline",
    ):
        report.inspection.permutation_importance(seed=42, at_step="StandardScaler")


@pytest.mark.parametrize(
    "at_step, err_msg",
    [
        (8, "at_step must be strictly smaller in magnitude than"),
        (-8, "at_step must be strictly smaller in magnitude than"),
        ("hello", "not in list"),
        (0.5, "at_step must be an integer or a string"),
    ],
)
def test_at_step_value_error(regression_train_test_split, at_step, err_msg):
    X_train, X_test, y_train, y_test = regression_train_test_split
    pipeline = make_pipeline(StandardScaler(), PCA(n_components=2), LinearRegression())
    report = EstimatorReport(
        pipeline, X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test
    )
    with pytest.raises(ValueError, match=err_msg):
        report.inspection.permutation_importance(seed=42, at_step=at_step)


def test_cache_display_stored(regression_train_test_split):
    X_train, X_test, y_train, y_test = regression_train_test_split
    report = EstimatorReport(
        LinearRegression(),
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
    )
    before = len(report._cache)

    with check_cache_changed(report._cache):
        display = report.inspection.permutation_importance(data_source="train", seed=42)

    assert len(report._cache) == before + 1
    cached_display = next(
        v for k, v in report._cache.items() if "permutation_importance" in k
    )
    assert isinstance(cached_display, PermutationImportanceDisplay)
    assert cached_display is display


@pytest.mark.parametrize(
    "param_name, first_value, second_value, use_pipeline",
    [
        ("metric", "r2", make_scorer(root_mean_squared_error), False),
        ("at_step", 0, -1, True),
        ("max_samples", 0.5, 0.8, False),
    ],
)
def test_cache_parameter_in_cache(
    regression_train_test_split, param_name, first_value, second_value, use_pipeline
):
    X_train, X_test, y_train, y_test = regression_train_test_split

    if use_pipeline:
        estimator = make_pipeline(
            StandardScaler(), PCA(n_components=2), LinearRegression()
        )
    else:
        estimator = LinearRegression()

    report = EstimatorReport(
        estimator, X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test
    )

    kwargs = {"data_source": "train", "seed": 42, param_name: first_value}
    report.inspection.permutation_importance(**kwargs)

    with check_cache_changed(report._cache):
        kwargs[param_name] = second_value
        report.inspection.permutation_importance(**kwargs)


def test_cache_seed_none(regression_train_test_split):
    X_train, X_test, y_train, y_test = regression_train_test_split
    report = EstimatorReport(
        LinearRegression(),
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
    )
    before = len(report._cache)

    report.inspection.permutation_importance(data_source="train")
    assert len(report._cache) == before + 1

    display2 = report.inspection.permutation_importance(data_source="train")
    assert len(report._cache) == before + 1
    cached_display = next(
        v for k, v in report._cache.items() if "permutation_importance" in k
    )
    assert cached_display is display2


def test_cache_seed_int(regression_train_test_split):
    X_train, X_test, y_train, y_test = regression_train_test_split
    report = EstimatorReport(
        LinearRegression(),
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
    )
    before = len(report._cache)

    display1 = report.inspection.permutation_importance(data_source="train", seed=42)
    assert len(report._cache) == before + 1

    display2 = report.inspection.permutation_importance(data_source="train", seed=42)
    assert display1.importances.equals(display2.importances)
    assert len(report._cache) == before + 1


def test_sparse_array(regression_train_test_split):
    X_train, X_test, y_train, y_test = regression_train_test_split
    pipeline = make_pipeline(SplineTransformer(sparse_output=True), LinearRegression())
    report = EstimatorReport(
        pipeline, X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test
    )
    display = report.inspection.permutation_importance(seed=42, at_step=-1)
    assert isinstance(display, PermutationImportanceDisplay)
    assert len(display.importances) > 0


def test_feature_names_from_pipeline(regression_train_test_split):
    X_train, X_test, y_train, y_test = regression_train_test_split
    pipeline = make_pipeline(SplineTransformer(), LinearRegression())
    report = EstimatorReport(
        pipeline, X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test
    )
    display = report.inspection.permutation_importance(seed=42, at_step=-1)
    assert isinstance(display, PermutationImportanceDisplay)
    assert "feature" in display.importances.columns
    assert len(display.importances["feature"].unique()) > 0


def test_seed_wrong_type(regression_train_test_split):
    X_train, X_test, y_train, y_test = regression_train_test_split
    report = EstimatorReport(
        LinearRegression(),
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
    )
    with pytest.raises(
        ValueError, match="seed must be an integer or None; got <class 'str'>"
    ):
        report.inspection.permutation_importance(seed="42")


def _skrub_learner_report():
    import skrub
    from sklearn.datasets import make_regression

    X, y = make_regression(n_samples=50, n_features=3, random_state=0)
    X = pd.DataFrame(X, columns=["a", "b", "c"])
    pred = (
        skrub.X(X)
        .skb.apply(StandardScaler())
        .skb.set_name("scaled")
        .skb.apply(LinearRegression(), y=skrub.y(y))
    )
    split = pred.skb.train_test_split(random_state=0)
    learner = pred.skb.make_learner().fit(split["train"])
    return EstimatorReport(learner, test_data=split["test"])


@pytest.mark.skipif(not SKRUB_AT_LEAST_0_12, reason="requires skrub >= 0.12")
@pytest.mark.parametrize("at_step", [None, "scaled"])
def test_skrub_learner(at_step):
    report = _skrub_learner_report()
    display = report.inspection.permutation_importance(
        at_step=at_step, n_repeats=2, seed=0
    )
    assert display.frame()["feature"].tolist() == ["a", "b", "c"]


@pytest.mark.skipif(not SKRUB_AT_LEAST_0_12, reason="requires skrub >= 0.12")
def test_skrub_learner_unaligned_step():
    import skrub

    rng = np.random.default_rng(0)
    n_orders = 20
    order_ids = pd.DataFrame({"order_id": np.arange(n_orders)})
    items = pd.DataFrame(
        {
            "order_id": np.repeat(np.arange(n_orders), 2),
            "a": rng.normal(size=2 * n_orders),
            "b": rng.normal(size=2 * n_orders),
        }
    )
    y = rng.normal(size=n_orders)

    all_items = skrub.var("all_items", items)
    orders = skrub.X(order_ids)
    selected_items = orders.skb.apply_func(
        lambda o, it: it[it["order_id"].isin(o["order_id"])], all_items
    ).skb.set_name("items")
    features = orders.skb.apply_func(
        lambda o, it: o.merge(it.groupby("order_id").mean(), on="order_id").drop(
            columns="order_id"
        ),
        selected_items,
    )
    pred = features.skb.apply(LinearRegression(), y=skrub.y(y))
    split = pred.skb.train_test_split(random_state=0)
    learner = pred.skb.make_learner().fit(split["train"])
    report = EstimatorReport(learner, test_data=split["test"])

    display = report.inspection.permutation_importance(
        at_step="items", n_repeats=2, seed=0
    )
    assert display.frame()["feature"].tolist() == ["order_id", "a", "b"]

    with pytest.raises(
        ValueError,
        match="max_samples cannot be used to subsample rows when they differ",
    ):
        report.inspection.permutation_importance(
            at_step="items", max_samples=0.5, n_repeats=2, seed=0
        )


def test_skrub_learner_old_skrub(monkeypatch):
    if not SKRUB_AT_LEAST_0_12:
        pytest.skip("report creation for skrub learners needs skrub >= 0.12")
    report = _skrub_learner_report()
    monkeypatch.setattr(
        "skore._displays.inspection.permutation_importance.SKRUB_AT_LEAST_0_12", False
    )
    with pytest.raises(ImportError, match="requires skrub >= 0.12.0"):
        report.inspection.permutation_importance(seed=0)


@pytest.mark.parametrize(
    "invalid_metric, err_msg",
    [
        ({1: "r2"}, "Non-string types were found in the keys of the given dict"),
        (123, "metric=123 is not a valid metric"),
        ("invalid_scorer", "metric='invalid_scorer' is not a valid metric"),
    ],
)
def test_metric_invalid(regression_train_test_split, invalid_metric, err_msg):
    X_train, X_test, y_train, y_test = regression_train_test_split
    report = EstimatorReport(
        LinearRegression(),
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
    )
    with pytest.raises(ValueError, match=err_msg):
        report.inspection.permutation_importance(metric=invalid_metric, seed=0)

import pickle
import warnings

import joblib
import numpy as np
import pandas as pd
import pytest
import skrub
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.datasets import make_classification
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut, ShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.utils.fixes import parse_version
from sklearn.utils.validation import check_is_fitted

from skore import Check, CrossValidationReport, EstimatorReport, evaluate
from skore._checks import _BUILTIN_CHECKS
from skore._externals.sklearn_compat import convert_container
from skore._reports.cross_validation.report import _generate_estimator_report
from skore._utils.repr.paginated_metrics import METRICS_HTML_PAGE_SIZE
from skore._utils.testing import MockEstimator


def test_generate_estimator_report(forest_binary_classification_data):
    """Test the behaviour of `_generate_estimator_report`."""
    estimator, X, y = forest_binary_classification_data
    # clone the estimator to avoid a potential side effect even though we check that
    # the report is not altering the estimator
    estimator = clone(estimator)
    train_indices = np.arange(len(X) // 2)
    test_indices = np.arange(len(X) // 2, len(X))
    report = _generate_estimator_report(
        estimator=RandomForestClassifier(n_estimators=2, random_state=42),
        X=X,
        y=y,
        train_indices=train_indices,
        test_indices=test_indices,
        pos_label=1,
    )

    assert isinstance(report, EstimatorReport)
    assert report.estimator_ is not estimator
    assert isinstance(report.estimator_, RandomForestClassifier)
    try:
        check_is_fitted(report.estimator_)
    except NotFittedError as exc:
        raise AssertionError("The estimator in the report should be fitted.") from exc
    np.testing.assert_allclose(report.X_train, X[train_indices])
    np.testing.assert_allclose(report.y_train, y[train_indices])
    np.testing.assert_allclose(report.X_test, X[test_indices])
    np.testing.assert_allclose(report.y_test, y[test_indices])


@pytest.mark.parametrize("cv", [5, 10])
@pytest.mark.parametrize("n_jobs", [1, 2])
@pytest.mark.parametrize(
    "fixture_name",
    ["forest_binary_classification_data", "pipeline_binary_classification_data"],
)
def test_attributes(fixture_name, request, cv, n_jobs):
    """Test the attributes of the cross-validation report."""
    estimator, X, y = request.getfixturevalue(fixture_name)
    report = CrossValidationReport(estimator, X, y, splitter=cv, n_jobs=n_jobs)
    assert isinstance(report, CrossValidationReport)
    assert isinstance(report.reports_, list)
    for estimator_report in report.reports_:
        assert isinstance(estimator_report, EstimatorReport)
    assert report.X is X
    assert report.y is y
    assert report.n_jobs == n_jobs
    assert len(report.reports_) == cv
    if isinstance(estimator, Pipeline):
        assert report.estimator_name_ == estimator[-1].__class__.__name__
    else:
        assert report.estimator_name_ == estimator.__class__.__name__

    with pytest.raises(AttributeError):
        report.estimator_ = LinearRegression()
    with pytest.raises(AttributeError):
        report.X = X
    with pytest.raises(AttributeError):
        report.y = y


@pytest.mark.parametrize(
    "fixture_name, expected_n_keys",
    [
        # expected n keys:
        # (result for 'predict' or 'predict_proba' or 'predict_log_proba' or
        # 'decision_function')
        # x train, test
        ("forest_binary_classification_data", 6),
        ("svc_binary_classification_data", 4),
        ("forest_multiclass_classification_data", 6),
        ("linear_regression_data", 2),
    ],
)
@pytest.mark.parametrize("n_jobs", [None, 1, 2])
def test_cache_predictions(request, fixture_name, expected_n_keys, n_jobs):
    """Check that test predictions are cached at init time."""
    estimator, X, y = request.getfixturevalue(fixture_name)
    report = CrossValidationReport(estimator, X, y, splitter=2, n_jobs=n_jobs)
    for estimator_report in report.reports_:
        assert ("report", "test", "predict", None) in estimator_report._cache
        assert ("report", "train", "predict", None) not in estimator_report._cache


@pytest.mark.parametrize("data_source", ["train", "test"])
@pytest.mark.parametrize(
    "response_method", ["predict", "predict_proba", "decision_function"]
)
@pytest.mark.parametrize("pos_label", [None, 0, 1])
def test_get_predictions(
    data_source, response_method, pos_label, logistic_binary_classification_data
):
    """Check the behaviour of the `get_predictions` method."""
    estimator, X, y = logistic_binary_classification_data
    report = CrossValidationReport(
        estimator,
        X,
        y,
        splitter=2,
        pos_label=pos_label,
    )

    predictions = report.get_predictions(
        data_source=data_source,
        response_method=response_method,
    )
    assert len(predictions) == 2
    for split_idx, split_predictions in enumerate(predictions):
        if data_source == "train":
            expected_len = len(report.reports_[split_idx].y_train)
        else:
            assert data_source == "test"
            expected_len = len(report.reports_[split_idx].y_test)
        if response_method == "predict_proba" and pos_label is None:
            assert split_predictions.shape == (expected_len, 2)
        else:
            assert split_predictions.shape == (expected_len,)


def test_get_predictions_error(
    logistic_binary_classification_data,
):
    """Check that we raise an error when the data source is invalid."""
    estimator, X, y = logistic_binary_classification_data
    report = CrossValidationReport(estimator, X, y, splitter=2)

    with pytest.raises(ValueError, match="Invalid data source"):
        report.get_predictions(data_source="invalid")


def test_pickle(tmp_path, logistic_binary_classification_data):
    """Check that we can pickle an cross-validation report.

    In particular, the progress bar from rich are pickable, therefore we trigger
    the progress bar to be able to test that the progress bar is pickable.
    """
    estimator, X, y = logistic_binary_classification_data
    report = CrossValidationReport(estimator, X, y, splitter=2)
    report._cache_predictions()
    joblib.dump(report, tmp_path / "report.joblib")


@pytest.mark.parametrize("error", [ValueError("No more fitting"), KeyboardInterrupt()])
@pytest.mark.parametrize("n_jobs", [None, 1, 2])
def test_interrupted_propagates_error(binary_classification_data, error, n_jobs):
    """Check that when a split fails during cross-validation, the error propagates."""
    X, y = binary_classification_data

    estimator = MockEstimator(error=error, n_call=0, fail_after_n_clone=8)

    with pytest.raises(type(error), match=str(error) if str(error) else None):
        CrossValidationReport(estimator, X, y, splitter=10, n_jobs=n_jobs)


def test_clustering():
    """Check that we cannot create a report with a clustering model."""
    with pytest.raises(
        ValueError,
        match="Clustering models are not supported yet. "
        "Please use a classification or regression model instead.",
    ):
        CrossValidationReport(KMeans(), X=np.random.rand(10, 5), y=None)


@pytest.mark.parametrize(
    "container_types",
    [("pandas", "series"), ("array", "array"), ("polars", "polars_series")],
)
def test_create_estimator_report(container_types, forest_binary_classification_data):
    """Test the `create_estimator_report` method."""
    estimator, X, y = forest_binary_classification_data
    X = convert_container(X, container_types[0])
    y = convert_container(y, container_types[1])
    X_experiment, X_heldout, y_experiment, y_heldout = train_test_split(
        X, y, test_size=0.2, random_state=42, shuffle=False
    )
    cv_report = CrossValidationReport(estimator, X_experiment, y_experiment, splitter=2)

    est_report_with_test = cv_report.create_estimator_report(
        X_test=X_heldout, y_test=y_heldout
    )

    assert isinstance(est_report_with_test, EstimatorReport)
    assert joblib.hash(est_report_with_test.X_train) == joblib.hash(X_experiment)
    assert joblib.hash(est_report_with_test.y_train) == joblib.hash(y_experiment)
    assert joblib.hash(est_report_with_test.X_test) == joblib.hash(X_heldout)
    assert joblib.hash(est_report_with_test.y_test) == joblib.hash(y_heldout)
    assert est_report_with_test.pos_label == cv_report.pos_label


class _DummyClassifierBadRepr(DummyClassifier):
    def _repr_html_(self):
        raise TypeError("error")


def _assert_cross_validation_report_repr_html(
    html_out: str, expected_estimator_name: str
) -> None:
    assert "skore-cross-validation-report-" in html_out
    assert expected_estimator_name in html_out
    assert "skoreInitEstimatorReport" in html_out
    assert 'class="tree"' in html_out
    assert "CrossValidationReport" in html_out
    assert "docs.skore.probabl.ai" in html_out
    assert "report-tabset" in html_out
    assert "Report for" in html_out
    assert "CrossValidationReport.metrics" in html_out


def test_metrics_summary_html_is_compact(forest_binary_classification_data):
    """Metrics tab HTML must not keep the estimator / Aggregate MultiIndex levels.

    After #3094, frame(verbose_name=True, flat_index=False) returns a named
    MultiIndex on the columns. Without droplevel + rename_axis, to_html emits a
    second header row and a leading index column of level names.
    """
    estimator, X, y = forest_binary_classification_data
    report = CrossValidationReport(estimator, X=X, y=y, splitter=2)
    metrics_html = report._html_repr_fragments()["metrics_summary"]

    thead = metrics_html[metrics_html.find("<thead>") : metrics_html.find("</thead>")]
    tbody = metrics_html[metrics_html.find("<tbody>") : metrics_html.find("</tbody>")]
    assert thead.count("<tr") == 1
    assert "<th>" not in tbody
    assert "Estimator" not in metrics_html
    assert "Aggregate" not in metrics_html

    repr_str = repr(report)
    assert "Estimator" not in repr_str
    assert "Aggregate" not in repr_str


def test_metrics_summary_html_paginates_multiclass(
    forest_multiclass_classification_data,
):
    """Multi-class default metrics exceed one page in the report Results tab."""
    estimator, X, y = forest_multiclass_classification_data
    report = CrossValidationReport(estimator, X=X, y=y, splitter=2)
    html = report._html_repr_fragments()["metrics_summary"]
    n_rows = len(
        report.metrics.summarize(data_source="test").frame(
            verbose_name=True, flat_index=False
        )
    )
    assert n_rows > METRICS_HTML_PAGE_SIZE
    assert "skore-metrics-pager" in html
    tbody = html[html.find("<tbody>") : html.find("</tbody>")]
    assert tbody.count("<tr") == n_rows
    assert 'data-page="1"' in html
    thead = html[html.find("<thead>") : html.find("</thead>")]
    assert thead.count("<tr") == 1
    assert "Estimator" not in html
    assert "Aggregate" not in html
    full = report._repr_html_()
    assert "skoreInitMetricsPagers" in full
    assert ".skore-metrics-pager.is-ready tbody tr" in full


def test_text_repr(forest_binary_classification_data):
    estimator, X, y = forest_binary_classification_data
    report = evaluate(estimator, X, y, splitter=2)
    repr_str = repr(report)
    assert repr_str.startswith("CrossValidationReport:")
    assert report.estimator_name_ in repr_str
    assert "to_markdown()" in repr_str
    assert "Accuracy" in repr_str


def test_to_markdown(forest_binary_classification_data):
    estimator, X, y = forest_binary_classification_data
    report = evaluate(estimator, X, y, splitter=2)
    markdown = report.to_markdown()
    assert markdown.startswith(f"# CrossValidationReport: {report.estimator_name_}")
    for section in ("## Estimator", "## Metrics", "## Checks (fast mode)", "## Data"):
        assert section in markdown
    assert "cross-validation folds: 2" in markdown
    assert "splitter:" in markdown
    assert "full dataset" in markdown
    assert "fit time:" in markdown


@pytest.mark.filterwarnings(
    "ignore:Precision is ill-defined.*:sklearn.exceptions.UndefinedMetricWarning"
)
def test_report_repr_html_binary_classification():
    X, y = make_classification(n_classes=2, random_state=42)
    estimator = DummyClassifier()
    report = CrossValidationReport(estimator, X, y, splitter=2)
    _assert_cross_validation_report_repr_html(report._repr_html_(), "DummyClassifier")


def test_report_repr_html_multiclass_classification(multiclass_classification_data):
    X, y = multiclass_classification_data
    estimator = DummyClassifier(strategy="uniform", random_state=0)
    report = CrossValidationReport(estimator, X, y, splitter=2)
    _assert_cross_validation_report_repr_html(report._repr_html_(), "DummyClassifier")


def test_report_repr_html_regression(regression_data):
    X, y = regression_data
    estimator = DummyRegressor()
    report = CrossValidationReport(estimator, X, y, splitter=2)
    _assert_cross_validation_report_repr_html(report._repr_html_(), "DummyRegressor")


def test_report_repr_html_multioutput_regression(regression_multioutput_data):
    X, y = regression_multioutput_data
    estimator = DummyRegressor()
    report = CrossValidationReport(estimator, X, y, splitter=2)
    _assert_cross_validation_report_repr_html(report._repr_html_(), "DummyRegressor")


@pytest.mark.parametrize("splitter", [2, 3])
@pytest.mark.filterwarnings(
    "ignore:Precision is ill-defined.*:sklearn.exceptions.UndefinedMetricWarning"
)
def test_report_repr_html_sklearn_estimator_bad_html_repr(splitter):
    """HTML repr must still work when the underlying estimator rejects
    ``_repr_html_``."""
    X, y = make_classification(n_classes=2, random_state=42)
    estimator = _DummyClassifierBadRepr()
    report = CrossValidationReport(estimator, X, y, splitter=splitter)
    _assert_cross_validation_report_repr_html(report._repr_html_(), "DummyClassifier")


def test_report_with_data_op():
    X_a, y_a = make_classification(n_samples=10, random_state=42)
    data_op = skrub.X(X_a).skb.apply(LogisticRegression(), y=skrub.y(y_a))
    learner = data_op.skb.make_learner()

    report = CrossValidationReport(learner, data=data_op.skb.get_data())
    accuracy = report.metrics.accuracy(aggregate="mean")
    assert isinstance(accuracy, pd.Series)
    assert accuracy.name.endswith("_mean")

    report = CrossValidationReport(data_op)
    accuracy = report.metrics.accuracy(aggregate="mean")
    assert isinstance(accuracy, pd.Series)
    assert accuracy.name.endswith("_mean")


@pytest.mark.skipif(
    parse_version(skrub.__version__) < parse_version("0.12.dev0"),
    reason="skrub warns about unused environment keys starting in 0.12",
)
def test_report_with_extra_keys_in_data():
    """Extra keys in the data are allowed when building a report from a learner."""
    X, y = make_classification(n_samples=10, random_state=42)
    data_op = (skrub.X() + skrub.var("a")).skb.apply(DummyClassifier(), y=skrub.y())

    # Should not raise a warning
    env = {"X": X, "y": y, "a": 1}
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        CrossValidationReport(data_op.skb.make_learner(), data=env)

    # Should raise a warning about unused keys
    env = {"X": X, "y": y, "a": 1, "something really extra": 0}
    with pytest.raises(UserWarning, match=".*something really extra.*"):
        CrossValidationReport(data_op.skb.make_learner(), data=env)


def test_cross_validation_report_split_indices_from_data_op_cv():
    """CrossValidationReport derives split indices from skrub iter_cv_splits."""
    df = skrub.datasets.toy_products()
    data = skrub.var("df", df)
    groups = data["seller"]
    X = data[["description", "price"]].skb.mark_as_X(
        cv=LeaveOneGroupOut(), split_kwargs={"groups": groups}
    )
    y = data["category"].skb.mark_as_y()
    pred = X.skb.apply(DummyClassifier(), y=y)
    environment = {"df": df}

    expected_indices = tuple(
        (split["row_indices_train"], split["row_indices_test"])
        for split in pred.skb.iter_cv_splits(environment=environment, cv=None)
    )
    report = CrossValidationReport(pred.skb.make_learner(), data=environment)

    assert len(report.split_indices) == len(expected_indices)
    for (train_a, test_a), (train_b, test_b) in zip(
        report.split_indices, expected_indices, strict=True
    ):
        np.testing.assert_array_equal(train_a, train_b)
        np.testing.assert_array_equal(test_a, test_b)


class _CustomCheck(Check):
    code = "TST001"
    title = "Custom check"
    report_types = ["cross-validation"]
    severity = "issue"

    def check_function(self, report):
        return None


def test_from_dict_restores_checks_registry(logistic_binary_classification_data):
    estimator, X, y = logistic_binary_classification_data
    report = CrossValidationReport(estimator, X, y, splitter=2)
    report.checks.remove("SKD001")
    report.checks.add([_CustomCheck()])

    restored = CrossValidationReport.from_dict(report.to_dict())

    codes = [check.code for check in restored._checks_registry]
    assert codes == [check.code for check in report._checks_registry]
    assert "SKD001" not in codes
    assert "TST001" in codes


def test_from_dict_without_checks_registry_uses_builtin_checks(
    logistic_binary_classification_data,
):
    estimator, X, y = logistic_binary_classification_data
    report = CrossValidationReport(estimator, X, y, splitter=2)
    report.checks.remove("SKD001")
    state = report.to_dict()
    state.pop("optional", None)

    restored = CrossValidationReport.from_dict(state)

    assert restored._checks_registry == list(_BUILTIN_CHECKS)


def test_get_from_dict_with_grouped_data_op_cv():
    """Serialization roundtrip preserves grouped CV folds from a DataOp."""
    df = skrub.datasets.toy_products()
    data = skrub.var("df", df)
    groups = data["seller"]
    X = data[["description", "price"]].skb.mark_as_X(
        cv=LeaveOneGroupOut(), split_kwargs={"groups": groups}
    )
    y = data["category"].skb.mark_as_y()
    pred = X.skb.apply(DummyClassifier(), y=y)

    report = CrossValidationReport(pred, data={"df": df})
    expected_accuracy = report.metrics.accuracy()
    expected_preds = report.get_predictions(data_source="test")
    state = report.to_dict()

    restored = CrossValidationReport.from_dict(state)
    restored._clear_cache()
    assert restored.metrics.accuracy().equals(expected_accuracy)
    preds = restored.get_predictions(data_source="test")
    for pred_fold, expected_pred in zip(preds, expected_preds, strict=True):
        np.testing.assert_array_equal(pred_fold, expected_pred)


def test_create_estimator_report_with_data_op():
    """Skrub/DataOp CV reports build a skrub EstimatorReport via
    train_data/test_data."""
    X_a, y_a = make_classification(n_samples=40, random_state=0)
    data_op = skrub.X(X_a).skb.apply(LogisticRegression(random_state=0), y=skrub.y(y_a))
    split = data_op.skb.train_test_split(random_state=0)
    report = CrossValidationReport(data_op, splitter=2)
    final_report = report.create_estimator_report(test_data=split["test"])
    assert isinstance(final_report, EstimatorReport)
    accuracy = final_report.metrics.accuracy()
    assert isinstance(accuracy, (float, np.floating))
    assert 0.0 <= float(accuracy) <= 1.0


def test_from_dict_bypasses_init_and_restores_state(
    monkeypatch, logistic_binary_classification_data
):
    estimator, X, y = logistic_binary_classification_data
    report = CrossValidationReport(estimator, X, y, splitter=2)
    expected_accuracy = report.metrics.accuracy()
    report._cache_predictions()
    state = report.to_dict()

    def _unexpected_init(self, *args, **kwargs):
        raise AssertionError("__init__ should not be called by from_dict")

    monkeypatch.setattr(CrossValidationReport, "__init__", _unexpected_init)

    restored = CrossValidationReport.from_dict(state)

    assert restored.id == report.id
    assert restored.X is report.X
    assert restored.y is report.y
    assert restored.ml_task == report.ml_task
    assert restored.pos_label == report.pos_label
    assert restored._split_indices == report._split_indices
    assert len(restored.reports_) == len(report.reports_)
    assert restored.reports_[0]._cache == report.reports_[0]._cache
    assert state["estimator_reports"][0]["predictions"]
    assert state["estimator_reports"][0]["optional"]["cache"]
    assert restored.metrics.accuracy().equals(expected_accuracy)

    # check new metrics/predictions can be computed:
    restored.metrics.roc_auc()
    _ = report.get_predictions(data_source="test")
    report._cache_predictions()

    # check repr doesn't crash:
    restored._repr_html_()


def test_get_from_dict_with_complex_data_op():
    X, y = make_classification(random_state=0)
    left = pd.DataFrame(
        {
            "row_id": np.arange(len(y)),
            "x0": X[:, 0],
            "x1": X[:, 1],
        }
    )
    right = pd.DataFrame(
        {
            "row_id": np.arange(len(y)),
            "x2": X[:, 2],
            "x3": X[:, 3],
        }
    )

    def _join_features(left, right):
        return left.merge(right, on="row_id").drop(columns="row_id")

    data_op = (
        skrub.var("left", left)
        .skb.apply_func(_join_features, skrub.var("right", right))
        .skb.mark_as_X()
        .skb.apply(LogisticRegression(), y=skrub.y(y))
    )
    report = CrossValidationReport(data_op, splitter=2)
    expected_accuracy = report.metrics.accuracy()
    expected_preds = report.get_predictions(data_source="test")
    state = report.to_dict()

    restored = CrossValidationReport.from_dict(state)

    # check fresh computations still work after restoring from state:
    restored._clear_cache()
    assert restored.metrics.accuracy().equals(expected_accuracy)
    preds = restored.get_predictions(data_source="test")
    for pred, expected_pred in zip(preds, expected_preds, strict=True):
        np.testing.assert_array_equal(pred, expected_pred)

    # check repr doesn't crash:
    restored._repr_html_()


def test_from_dict_rejects_unknown_version(logistic_binary_classification_data):
    estimator, X, y = logistic_binary_classification_data
    report = CrossValidationReport(estimator, X, y, splitter=2)
    state = report.to_dict() | {"version": 999}

    with pytest.raises(ValueError, match="Unexpected state version"):
        CrossValidationReport.from_dict(state)


@pytest.mark.parametrize(
    "estimator",
    [DummyClassifier(), DummyRegressor()],
    ids=["classification", "regression"],
)
@pytest.mark.parametrize("splitter", [0.2, 3], ids=["estimator", "cross-validation"])
def test_state_has_no_unexpected_data_copy(estimator, splitter):
    """``state`` should only reference training data through ``state["data"]``."""

    def state_nbytes_without_data(report):
        state = report.to_dict()
        state.pop("data")
        return len(pickle.dumps(state))

    # Large dataset to increase our chances that X is much larger than all the other
    # report attributes
    # We use a classification-oriented dataset even for regression to avoid making the
    # test more complex
    X, y = make_classification(n_samples=50_000, n_features=30)
    report = evaluate(estimator, X, y, splitter=splitter)

    # If the state "without data" is bigger than X, then this likely means that
    # the state somehow still contains X. This may be a sign that an attribute of the
    # report still holds a reference to the report (e.g. the metrics registry).
    # However, this is a heuristic; if this test fails, it may also be because the state
    # size is no longer dominated by the size of X.
    assert state_nbytes_without_data(report) < X.nbytes


def test_single_split_stays_cross_validation_report(regression_data):
    """A one-split splitter builds a valid CrossValidationReport."""
    X, y = regression_data
    report = CrossValidationReport(
        LinearRegression(),
        X,
        y,
        splitter=ShuffleSplit(n_splits=1, random_state=0),
    )
    assert isinstance(report, CrossValidationReport)
    assert len(report.reports_) == 1


def test_no_data_error():
    X, y = make_classification()
    estimator = DummyClassifier()
    with pytest.raises(TypeError, match="X and y must be provided"):
        CrossValidationReport(estimator, splitter=2)
        CrossValidationReport(estimator, X=X, splitter=2)
        CrossValidationReport(estimator, y=y, splitter=2)


def test_repr_and_html_do_not_raise(forest_binary_classification_data):
    """Report repr and HTML must work with auto/wide metrics frames."""
    estimator, X, y = forest_binary_classification_data
    report = CrossValidationReport(estimator, X=X, y=y, splitter=2)

    repr_str = repr(report)
    assert "CrossValidationReport" in repr_str

    html = report._repr_html_()
    assert isinstance(html, str)
    assert len(html) > 0

    markdown = report.to_markdown()
    assert isinstance(markdown, str)
    assert len(markdown) > 0

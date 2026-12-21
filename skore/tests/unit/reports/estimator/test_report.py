import re
from copy import deepcopy
from io import BytesIO
from uuid import UUID, uuid4

import joblib
import numpy as np
import pytest
import skrub
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.datasets import make_classification, make_regression
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import FixedThresholdClassifier, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.validation import check_is_fitted

from skore import Check, EstimatorReport, evaluate
from skore._checks import _BUILTIN_CHECKS
from skore._utils.repr.paginated_metrics import METRICS_HTML_PAGE_SIZE
from skore._utils.skrub import SKRUB_X_KEY


def test_estimator_not_fitted():
    """Test that an error is raised when trying to create a report from an unfitted
    estimator and no data are provided to fit the estimator.
    """
    estimator = LinearRegression()
    err_msg = "The training data is required to fit the estimator. "
    X, y = make_regression(n_samples=2)
    with pytest.raises(ValueError, match=err_msg):
        EstimatorReport(estimator, X_test=X, y_test=y)


def test_from_unfitted_estimator():
    """Check the general behaviour of passing an unfitted estimator and training
    data."""
    X, y = make_regression(random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
    estimator = LinearRegression()
    report = EstimatorReport(
        estimator, X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test
    )

    check_is_fitted(report.estimator_)
    assert report.estimator_ is not estimator  # the estimator should be cloned

    assert report.X_train is X_train
    assert report.y_train is y_train
    assert report.X_test is X_test
    assert report.y_test is y_test

    with pytest.raises(AttributeError):
        report.estimator_ = LinearRegression()
    with pytest.raises(AttributeError):
        report.X_train = X_train
    with pytest.raises(AttributeError):
        report.y_train = y_train


def test_from_fitted_estimator(forest_binary_classification_with_test):
    """Check the general behaviour of passing a pre-fitted estimator."""
    estimator, X, y = forest_binary_classification_with_test
    report = EstimatorReport(estimator, X_test=X, y_test=y)

    check_is_fitted(report.estimator_)
    assert isinstance(report.estimator_, RandomForestClassifier)

    assert report.X_train is None
    assert report.y_train is None
    assert report.X_test is X
    assert report.y_test is y

    with pytest.raises(AttributeError):
        report.estimator_ = LinearRegression()
    with pytest.raises(AttributeError):
        report.X_train = X
    with pytest.raises(AttributeError):
        report.y_train = y


def test_fitted_estimator_with_training_data_raises(
    forest_binary_classification_with_train_test,
):
    """Passing training data with an already-fitted estimator is rejected."""
    estimator, X_train, X_test, y_train, y_test = (
        forest_binary_classification_with_train_test
    )
    estimator = estimator.fit(X_train, y_train)
    err_msg = "Training data must not be provided when the estimator is already fitted"
    with pytest.raises(ValueError, match=err_msg):
        EstimatorReport(
            estimator,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
        )


def test_fitted_skrub_learner_with_train_data_raises():
    """Passing train_data with an already-fitted SkrubLearner is rejected."""
    X, y = make_classification(n_samples=40, random_state=0)
    data_op = skrub.X(X).skb.apply(LogisticRegression(), y=skrub.y(y))
    split = data_op.skb.train_test_split(random_state=0)
    learner = data_op.skb.make_learner().fit(split["train"])
    err_msg = "Training data must not be provided when the estimator is already fitted"
    with pytest.raises(ValueError, match=err_msg):
        EstimatorReport(learner, train_data=split["train"], test_data=split["test"])


def test_from_fitted_pipeline(pipeline_binary_classification_with_test):
    """Check the general behaviour of passing a pre-fitted pipeline."""
    estimator, X, y = pipeline_binary_classification_with_test
    report = EstimatorReport(estimator, X_test=X, y_test=y)

    check_is_fitted(report.estimator_)
    assert isinstance(report.estimator_, Pipeline)
    assert report.estimator_name_ == estimator[-1].__class__.__name__
    assert report.X_train is None
    assert report.y_train is None
    assert report.X_test is X
    assert report.y_test is y


@pytest.mark.parametrize(
    "estimator, X_test, y_test, supported_plot_methods, not_supported_plot_methods",
    [
        (
            RandomForestClassifier(),
            *make_classification(random_state=42),
            ["roc", "precision_recall"],
            ["prediction_error"],
        ),
        (
            RandomForestClassifier(),
            *make_classification(n_classes=3, n_clusters_per_class=1, random_state=42),
            ["roc", "precision_recall"],
            ["prediction_error"],
        ),
        (
            LinearRegression(),
            *make_regression(random_state=42),
            ["prediction_error"],
            ["roc", "precision_recall"],
        ),
    ],
)
def test_check_support_plot(
    estimator, X_test, y_test, supported_plot_methods, not_supported_plot_methods
):
    """Check that the available plot methods are correctly registered."""
    report = EstimatorReport(
        estimator.fit(X_test, y_test), X_test=X_test, y_test=y_test
    )

    for supported_plot_method in supported_plot_methods:
        assert hasattr(report.metrics, supported_plot_method)

    for not_supported_plot_method in not_supported_plot_methods:
        assert not hasattr(report.metrics, not_supported_plot_method)


@pytest.mark.parametrize(
    "fixture_name, pass_train_data, expected_n_keys",
    [
        # expected n keys:
        # (result for 'predict' or 'predict_proba' or 'predict_log_proba' or
        # 'decision_function')
        # x train, test
        ("forest_binary_classification_with_test", True, 6),
        ("svc_binary_classification_with_test", True, 4),
        ("forest_multiclass_classification_with_test", True, 6),
        ("linear_regression_with_test", True, 2),
        ("forest_binary_classification_with_test", False, 3),
        ("svc_binary_classification_with_test", False, 2),
        ("forest_multiclass_classification_with_test", False, 3),
        ("linear_regression_with_test", False, 1),
    ],
)
def test_cache_predictions(request, fixture_name, pass_train_data, expected_n_keys):
    """Check that calling _cache_predictions fills the cache."""
    estimator, X_test, y_test = request.getfixturevalue(fixture_name)
    if pass_train_data:
        report = EstimatorReport(
            clone(estimator),
            X_train=X_test,
            y_train=y_test,
            X_test=X_test,
            y_test=y_test,
        )
    else:
        report = EstimatorReport(estimator, X_test=X_test, y_test=y_test)

    before = len(report._cache)

    # Default is "test"
    report._cache_predictions(data_source="both")
    assert len(report._cache) == expected_n_keys
    if pass_train_data:
        assert len(report._cache) > before
    else:
        assert len(report._cache) == before


def test_cache_predictions_idempotent(forest_binary_classification_with_test):
    """Calling _cache_predictions with its default arguments on an existing report does
    not change the report (the predictions are cached at init)."""
    estimator, X_test, y_test = forest_binary_classification_with_test
    report = EstimatorReport(estimator, X_test=X_test, y_test=y_test)

    stored_cache = deepcopy(report._cache)
    report._cache_predictions()
    assert report._cache.keys() == stored_cache.keys()


@pytest.mark.parametrize(
    "estimator",
    [
        DummyClassifier(strategy="uniform", random_state=0),
        FixedThresholdClassifier(LogisticRegression(), threshold=0.8),
        Pipeline(
            [
                ("scaler", StandardScaler()),
                ("logisticregression", LogisticRegression()),
            ]
        ),
    ],
)
def test_get_predictions_is_correct_for_special_classifiers(estimator):
    X, y = make_classification(n_samples=100, random_state=42)
    report = evaluate(estimator, X, y, splitter=0.2)
    np.testing.assert_array_equal(
        report.get_predictions(data_source="test"),
        report.estimator_.predict(report.X_test),
    )


def test_pickle(forest_binary_classification_with_test):
    """Check that we can pickle an estimator report.

    In particular, the progress bar from rich are pickable, therefore we trigger
    the progress bar to be able to test that the progress bar is pickable.
    """
    estimator, X_test, y_test = forest_binary_classification_with_test
    report = EstimatorReport(estimator, X_test=X_test, y_test=y_test)
    report._cache_predictions()

    with BytesIO() as stream:
        joblib.dump(report, stream)


def test_get_predictions():
    """Check the behaviour of the `get_predictions` method.

    We use the binary classification because it uses all the parameters of the
    `get_predictions` method.
    """
    X, y = make_classification(n_classes=2, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
    estimator = LogisticRegression()
    report = EstimatorReport(
        estimator, X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test
    )

    # check the `predict` method
    predictions = report.get_predictions(data_source="test")
    np.testing.assert_allclose(predictions, report.estimator_.predict(X_test))
    predictions = report.get_predictions(data_source="train")
    np.testing.assert_allclose(predictions, report.estimator_.predict(X_train))

    # check the validity of the `predict_proba` method
    predictions = report.get_predictions(
        data_source="test", response_method="predict_proba"
    )
    np.testing.assert_allclose(predictions, report.estimator_.predict_proba(X_test))

    # check the validity of the `decision_function` method
    predictions = report.get_predictions(
        data_source="test", response_method="decision_function"
    )
    np.testing.assert_allclose(predictions, report.estimator_.decision_function(X_test))

    # check the behaviour in conjunction of a report `pos_label`
    report = EstimatorReport(
        estimator,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        pos_label=0,
    )
    predictions = report.get_predictions(
        data_source="train", response_method="predict_proba"
    )
    np.testing.assert_allclose(
        predictions, report.estimator_.predict_proba(X_train)[:, 0]
    )


def test_get_predictions_error():
    """Check that we raise an error when the data source is invalid."""
    X, y = make_classification(n_classes=2, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
    estimator = LogisticRegression()
    report = EstimatorReport(
        estimator, X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test
    )

    with pytest.raises(ValueError, match="Invalid data source"):
        report.get_predictions(data_source="invalid")


def test_invalid_pos_label():
    """Check that an invalid `pos_label` raises a helpful error."""
    X, y = make_classification(n_classes=2, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)

    err_msg = r"pos_label='a' is not a valid label\. It should be one of: \[0, 1\]"
    with pytest.raises(ValueError, match=err_msg):
        EstimatorReport(
            LogisticRegression(),
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            pos_label="a",
        )


def test_get_predictions_with_multiclass_ovo_decision_function():
    """Check that multiclass one-vs-one estimators keep correct predictions."""
    X, y = make_classification(n_classes=4, n_informative=6, random_state=42)
    report = evaluate(SVC(decision_function_shape="ovo"), X, y, splitter=0.2)

    np.testing.assert_array_equal(
        report.get_predictions(data_source="test"),
        report.estimator_.predict(report.X_test),
    )

    with pytest.raises(
        ValueError, match=r"Decision function output.*classes; expected 4 but got 6\."
    ):
        report.get_predictions(data_source="test", response_method="decision_function")


def test_clustering():
    """Check that we cannot create a report with a clustering model."""
    with pytest.raises(
        ValueError,
        match="Clustering models are not supported yet. Please use a "
        "classification or regression model instead.",
    ):
        EstimatorReport(KMeans(), X_test=None, y_test=None)


class _DummyClassifierBadRepr(DummyClassifier):
    def _repr_html_(self):
        raise TypeError("error")


def _assert_estimator_report_repr_html(
    html_out: str, expected_estimator_name: str
) -> None:
    assert "skore-estimator-report-" in html_out
    assert expected_estimator_name in html_out
    assert "skoreInitEstimatorReport" in html_out
    assert 'class="tree"' in html_out
    assert "EstimatorReport" in html_out
    assert "docs.skore.probabl.ai" in html_out
    assert "report-tabset" in html_out
    assert "Report for" in html_out
    assert "EstimatorReport.metrics" in html_out


@pytest.mark.parametrize(
    "fixture",
    [
        "binary_classification_train_test_split",
        "multiclass_classification_train_test_split",
        "regression_train_test_split",
        "regression_multioutput_train_test_split",
    ],
)
@pytest.mark.parametrize("with_train", [False, True])
def test_report_repr_html(request, fixture, with_train):
    X_train, X_test, y_train, y_test = request.getfixturevalue(fixture)

    if "classification" in fixture:
        estimator = DummyClassifier(strategy="uniform", random_state=0)
    else:
        estimator = DummyRegressor()

    if with_train:
        report = EstimatorReport(
            estimator,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
        )
    else:
        report = EstimatorReport(
            estimator.fit(X_train, y_train), X_test=X_test, y_test=y_test
        )
    estimator_name = estimator.__class__.__name__
    _assert_estimator_report_repr_html(report._repr_html_(), estimator_name)


@pytest.mark.parametrize("with_train", [False, True])
def test_report_repr_html_sklearn_estimator_bad_html_repr(with_train):
    """HTML repr must still work when the underlying estimator rejects
    ``_repr_html_``."""
    X, y = make_classification(n_classes=2, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
    estimator = _DummyClassifierBadRepr(strategy="uniform", random_state=0)
    if with_train:
        report = EstimatorReport(
            estimator,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
        )
    else:
        report = EstimatorReport(
            estimator.fit(X_train, y_train), X_test=X_test, y_test=y_test
        )
    _assert_estimator_report_repr_html(report._repr_html_(), "DummyClassifier")


@pytest.fixture
def prefit_regression_report_no_train_data():
    X, y = make_regression(random_state=42)
    estimator = LinearRegression().fit(X, y)
    return EstimatorReport(estimator, X_test=X, y_test=y)


def test_prefit_no_train_data_repr_methods(prefit_regression_report_no_train_data):
    repr_str = repr(prefit_regression_report_no_train_data)
    assert "R²" in repr_str
    assert "to_markdown()" in repr_str

    markdown = prefit_regression_report_no_train_data.to_markdown()
    assert markdown.startswith("# EstimatorReport: LinearRegression")
    for section in ("## Estimator", "## Metrics", "## Checks (fast mode)", "## Data"):
        assert section in markdown
    assert "LinearRegression()" in markdown

    fragments = prefit_regression_report_no_train_data._html_repr_fragments()
    assert "R²" in fragments["metrics_summary"]
    assert "skore-metrics-pager" not in fragments["metrics_summary"]


def test_metrics_summary_html_paginates_multiclass(
    forest_multiclass_classification_with_test,
):
    """Multi-class default metrics exceed one page in the report Results tab."""
    estimator, X_test, y_test = forest_multiclass_classification_with_test
    report = EstimatorReport(estimator, X_test=X_test, y_test=y_test)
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
    assert "skore-metrics-pager-next" in html
    full = report._repr_html_()
    assert "skoreInitMetricsPagers" in full
    assert ".skore-metrics-pager.is-ready tbody tr" in full


def test_non_html_reprs_have_no_pager(forest_multiclass_classification_with_test):
    """Pagination is HTML-only: frame, text, and markdown stay complete."""
    estimator, X_test, y_test = forest_multiclass_classification_with_test
    report = EstimatorReport(estimator, X_test=X_test, y_test=y_test)
    display = report.metrics.summarize()
    assert "skore-metrics-pager" not in repr(display)
    assert "skore-metrics-pager" not in repr(report)
    assert "skore-metrics-pager" not in report.to_markdown()
    assert "skore-metrics-pager" not in display.frame().to_string()


def test_text_repr(forest_binary_classification_data):
    estimator, X, y = forest_binary_classification_data
    report = evaluate(estimator, X, y, splitter=0.2)
    repr_str = repr(report)
    assert repr_str.startswith("EstimatorReport:")
    assert report.estimator_name_ in repr_str
    assert "to_markdown()" in repr_str
    assert "Accuracy" in repr_str


def test_to_markdown(forest_binary_classification_data):
    estimator, X, y = forest_binary_classification_data
    report = evaluate(estimator, X, y, splitter=0.2)
    markdown = report.to_markdown()
    assert markdown.startswith(f"# EstimatorReport: {report.estimator_name_}")
    for section in ("## Estimator", "## Metrics", "## Checks (fast mode)", "## Data"):
        assert section in markdown
    assert "test set" in markdown
    assert "fit time:" in markdown
    assert "predict time (on test set):" in markdown


def test_report_get_data_and_y_true_error():
    """Check that we raise the proper error in `_get_data_and_y_true`."""
    X, y = make_classification(n_samples=10, n_classes=2, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)

    estimator = LogisticRegression().fit(X_train, y_train)
    report = EstimatorReport(estimator, X_test=X_test, y_test=y_test)

    err_msg = re.escape(
        "Invalid data source: unknown. Possible values are: test, train."
    )
    with pytest.raises(ValueError, match=err_msg):
        report._get_data_and_y_true(data_source="unknown")

    err_msg = re.escape("No train data were provided when creating the report.")
    with pytest.raises(ValueError, match=err_msg):
        report._get_data_and_y_true(data_source="train")


@pytest.mark.parametrize("data_source", ("train", "test"))
def test_report_get_data_and_y_true(data_source):
    """Check the general behaviour of `_get_data_and_y_true`."""
    X, y = make_classification(n_samples=10, n_classes=2, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)

    report = EstimatorReport(
        LogisticRegression(),
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
    )
    data, y_result = report._get_data_and_y_true(data_source=data_source)

    if data_source == "train":
        np.testing.assert_array_equal(data[SKRUB_X_KEY], X_train)
        np.testing.assert_array_equal(y_result, y_train)
    else:
        assert data_source == "test"
        np.testing.assert_array_equal(data[SKRUB_X_KEY], X_test)
        np.testing.assert_array_equal(y_result, y_test)


def test_report_with_data_op():
    X_a, y_a = make_classification(n_samples=10)
    data_op = skrub.X(X_a).skb.apply(LogisticRegression(), y=skrub.y(y_a))
    learner = data_op.skb.make_learner()
    split = data_op.skb.train_test_split()

    report = EstimatorReport(
        learner, train_data=split["train"], test_data=split["test"]
    )
    assert isinstance(report.metrics.accuracy(), float)

    report = EstimatorReport(data_op)
    assert isinstance(report.metrics.accuracy(), float)


def test_to_dict_after_predict_time(logistic_binary_classification_with_test):
    """to_dict should not fail after `predict_time` was called.

    Non-regression test for https://github.com/probabl-ai/skore/pull/2950
    """
    estimator, X_test, y_test = logistic_binary_classification_with_test
    report = EstimatorReport(estimator, X_test=X_test, y_test=y_test)
    report.metrics.predict_time()
    report.to_dict()


def test_from_dict_bypasses_init_and_restores_state(
    monkeypatch, logistic_binary_classification_with_test
):
    estimator, X_test, y_test = logistic_binary_classification_with_test
    report = EstimatorReport(estimator, X_test=X_test, y_test=y_test, pos_label=1)
    expected_accuracy = report.metrics.accuracy()
    report._cache_predictions()
    report.metrics.add("f1", name="F1")
    state = report.to_dict()
    assert state["metadata"]["report_type"] == report._report_type

    def _unexpected_init(self, *args, **kwargs):
        raise AssertionError("__init__ should not be called by from_dict")

    monkeypatch.setattr(EstimatorReport, "__init__", _unexpected_init)

    restored = EstimatorReport.from_dict(state)

    assert restored.id == report.id
    assert restored._fit_time == report._fit_time
    assert restored.X_test is report.X_test
    assert restored.ml_task == report.ml_task
    assert restored.pos_label == report.pos_label
    assert restored._cache == report._cache
    assert restored.metrics.accuracy() == expected_accuracy
    # check new metrics can be computed, including custom metrics:
    restored.metrics.roc_auc()
    df = restored.metrics.summarize().frame(flat_index=False, verbose_name=True)
    assert "F1" in df.index.get_level_values("Metric").to_numpy()


class _CustomCheck(Check):
    code = "TST001"
    title = "Custom check"
    report_types = ["estimator"]
    severity = "issue"

    def check_function(self, report):
        return None


def test_from_dict_restores_checks_registry(
    logistic_binary_classification_with_test,
):
    estimator, X_test, y_test = logistic_binary_classification_with_test
    report = EstimatorReport(estimator, X_test=X_test, y_test=y_test, pos_label=1)
    report.checks.remove("SKD001")
    report.checks.add([_CustomCheck()])

    restored = EstimatorReport.from_dict(report.to_dict())

    codes = [check.code for check in restored._checks_registry]
    assert codes == [check.code for check in report._checks_registry]
    assert "SKD001" not in codes
    assert "TST001" in codes


def test_from_dict_without_checks_registry_uses_builtin_checks(
    logistic_binary_classification_with_test,
):
    estimator, X_test, y_test = logistic_binary_classification_with_test
    report = EstimatorReport(estimator, X_test=X_test, y_test=y_test, pos_label=1)
    report.checks.remove("SKD001")
    state = report.to_dict()
    state["optional"].pop("checks_registry", None)

    restored = EstimatorReport.from_dict(state)

    assert restored._checks_registry == list(_BUILTIN_CHECKS)


def test_new_report_id_is_uuid7(logistic_binary_classification_with_test):
    estimator, X_test, y_test = logistic_binary_classification_with_test
    report = EstimatorReport(estimator, X_test=X_test, y_test=y_test, pos_label=1)

    assert isinstance(report.id, str)
    assert UUID(report.id).version == 7
    state = report.to_dict()
    assert state["metadata"]["id"] == report.id
    assert EstimatorReport.from_dict(state).id == report.id


def test_from_dict_migrates_legacy_integer_report_id(
    logistic_binary_classification_with_test,
):
    estimator, X_test, y_test = logistic_binary_classification_with_test
    report = EstimatorReport(estimator, X_test=X_test, y_test=y_test, pos_label=1)
    state = report.to_dict()
    legacy_id = uuid4()
    state["metadata"]["id"] = legacy_id.int

    restored = EstimatorReport.from_dict(state)

    assert restored.id == str(legacy_id)


def test_unpickle_migrates_legacy_direct_report_id(
    logistic_binary_classification_with_test,
):
    estimator, X_test, y_test = logistic_binary_classification_with_test
    report = EstimatorReport(estimator, X_test=X_test, y_test=y_test, pos_label=1)
    legacy_id = uuid4()
    state = report.__dict__.copy()
    state.pop("_metadata")
    state["id"] = legacy_id.int

    restored = EstimatorReport.__new__(EstimatorReport)
    restored.__setstate__(state)

    assert restored.id == str(legacy_id)


def test_from_dict_rejects_unknown_version(logistic_binary_classification_with_test):
    estimator, X_test, y_test = logistic_binary_classification_with_test
    report = EstimatorReport(estimator, X_test=X_test, y_test=y_test)
    state = report.to_dict() | {"version": 999}

    with pytest.raises(ValueError, match="Unexpected state version"):
        EstimatorReport.from_dict(state)


def test_learner_report_root_node_not_an_estimator():
    data_op = (
        skrub.X().skb.apply(DummyClassifier(), y=skrub.y()).skb.apply_func(lambda x: x)
    )
    X, y = make_classification()
    split = data_op.skb.train_test_split({"X": X, "y": y})
    report = EstimatorReport(
        data_op.skb.make_learner(), train_data=split["train"], test_data=split["test"]
    )
    report.metrics.summarize(metric="accuracy")


def test_no_data_error():
    X, y = make_classification()
    learner = (
        skrub.X()
        .skb.apply(DummyClassifier(), y=skrub.y())
        .skb.make_learner()
        .fit({"X": X, "y": y})
    )
    with pytest.raises(TypeError, match="test_data must be provided"):
        EstimatorReport(learner)
    estimator = DummyClassifier().fit(X, y)
    with pytest.raises(TypeError, match="Test data must be provided"):
        EstimatorReport(estimator)
        EstimatorReport(estimator, X_test=X)
        EstimatorReport(estimator, y_test=y)

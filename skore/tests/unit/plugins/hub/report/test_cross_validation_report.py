from io import BytesIO
from itertools import chain, repeat

import polars as pl
import skrub
from joblib import dump, hash
from numpy import array, column_stack
from pandas import DataFrame
from pydantic import ValidationError
from pytest import fixture, mark, param, raises
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.datasets import make_classification, make_regression
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import make_scorer, precision_score
from sklearn.model_selection import (
    GroupKFold,
    KFold,
    RepeatedKFold,
    RepeatedStratifiedKFold,
    ShuffleSplit,
    StratifiedKFold,
    StratifiedShuffleSplit,
    TimeSeriesSplit,
)

from skore import CrossValidationReport, EstimatorReport, evaluate
from skore._plugins.hub.artifact.media import (
    ChecksSummary,
    ConfusionMatrixDataFrameTestAll,
    ConfusionMatrixDataFrameTestNone,
    ConfusionMatrixDataFrameTrainAll,
    ConfusionMatrixDataFrameTrainNone,
    EstimatorHtmlRepr,
    ImpurityDecrease,
    PermutationImportanceTest,
    PermutationImportanceTrain,
    PrecisionRecallDataFrameTest,
    PrecisionRecallDataFrameTrain,
    RocDataFrameTest,
    RocDataFrameTrain,
)
from skore._plugins.hub.artifact.media.data import TableReport
from skore._plugins.hub.artifact.serializer import Serializer
from skore._plugins.hub.metric import Metric
from skore._plugins.hub.report import (
    CrossValidationReportPayload,
    EstimatorReportPayload,
)
from skore._plugins.hub.report.cross_validation_report import (
    SPLITTING_STRATEGY_MAX_INDEX_COUNT,
)


class QuantileRegressor(RegressorMixin, BaseEstimator):
    """
    Emulate a regressor that outputs 2D predictions containing quantiles, like TabICL.
    """

    def fit(self, X, y):
        self.regressor_ = DummyRegressor().fit(X, y)
        return self

    def predict(self, X):
        y_pred = self.regressor_.predict(X)
        return column_stack([y_pred - 1, y_pred, y_pred + 1])


def unique(iterable):
    seen = set()

    for x in iterable:
        if x not in seen:
            seen.add(x)
            yield x


def serialize(object: EstimatorReport | CrossValidationReport) -> tuple[bytes, str]:
    reports = [object] + getattr(object, "reports_", [])
    reports_with_cache = [
        (report, report._cache) for report in reports if hasattr(report, "_cache")
    ]
    reports_with_check_results_cache = [
        (report, report._check_results_cache)
        for report in reports
        if hasattr(report, "_check_results_cache")
    ]
    object._clear_cache()
    for report, _ in reports_with_check_results_cache:
        del report._check_results_cache

    try:
        with BytesIO() as stream:
            dump(object, stream)
            pickle_bytes = stream.getvalue()
    finally:
        for report, cache in reports_with_cache:
            report._cache = cache
        for report, check_results_cache in reports_with_check_results_cache:
            report._check_results_cache = check_results_cache

    with Serializer(pickle_bytes) as serializer:
        checksum = serializer.checksum

    return pickle_bytes, checksum


@fixture
def payload(project, small_cv_binary_classification):
    # Force the compute of the permutations
    small_cv_binary_classification.inspection.permutation_importance(
        data_source="train", seed=42
    )
    small_cv_binary_classification.inspection.permutation_importance(
        data_source="test", seed=42
    )

    return CrossValidationReportPayload(
        project=project,
        report=small_cv_binary_classification,
        key="<key>",
    )


def test_y_is_a_polars_series(project):
    # non-regression test for 3263
    X = pl.DataFrame(
        {
            "a": [0.0, 1.0, 0.5, 1.5, 2.0, 0.2, 0.9, 1.1, 0.3, 1.8],
            "b": [1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.5, 0.8, 0.1],
        }
    )
    y = pl.Series("class", ["A", "B", "A", "B", "B", "A", "B", "A", "B", "A"])
    report = CrossValidationReport(LogisticRegression(max_iter=100), X, y, splitter=3)
    CrossValidationReportPayload(
        project=project, report=report, key="<key>"
    ).model_dump()


@mark.respx(assert_all_called=False)
def test_model_dump_with_multicolumn_predictions(project):
    X, y = make_regression(n_samples=20, n_features=3, random_state=0)
    report = evaluate(QuantileRegressor(), X=X, y=y, splitter=2)
    for metric in set(report.metrics.available()) - {"fit_time", "predict_time"}:
        report.metrics.remove(metric)
    payload = CrossValidationReportPayload(project=project, report=report, key="<key>")

    payload_dict = payload.model_dump()

    assert "prediction_error" not in {media["name"] for media in payload_dict["medias"]}


class TestCrossValidationReportPayload:
    @mark.respx(assert_all_called=False)
    def test_dataset_size(self, payload):
        assert payload.dataset_size == 10

    @mark.parametrize(
        ("splitter", "metadata", "expected_splits"),
        [
            param(
                KFold(n_splits=2, shuffle=False),
                {
                    "type": "KFold",
                    "n_splits": 2,
                    "n_repeats": None,
                    "shuffle": False,
                    "random_state": None,
                },
                [
                    [1, 1, 1, 1, 0, 0, 0, 0],
                    [0, 0, 0, 0, 1, 1, 1, 1],
                ],
                id="KFold",
            ),
            param(
                RepeatedKFold(n_splits=2, n_repeats=2, random_state=0),
                {
                    "type": "RepeatedKFold",
                    "n_splits": 2,
                    "n_repeats": 2,
                    "shuffle": True,
                    "random_state": 0,
                },
                [
                    [1, 1, 1, 1, 0, 0, 0, 0],
                    [0, 0, 0, 0, 1, 1, 1, 1],
                ],
                id="RepeatedKFold",
            ),
            param(
                ShuffleSplit(n_splits=2, test_size=0.25, random_state=0),
                {
                    "type": "ShuffleSplit",
                    "n_splits": 2,
                    "n_repeats": None,
                    "shuffle": True,
                    "random_state": 0,
                },
                [
                    [0, 0, 1, 0, 0, 0, 1, 0],
                    [0, 1, 0, 0, 0, 0, 1, 0],
                ],
                id="ShuffleSplit",
            ),
            param(
                TimeSeriesSplit(n_splits=2),
                {
                    "type": "TimeSeriesSplit",
                    "n_splits": 2,
                    "n_repeats": None,
                    "shuffle": False,
                    "random_state": None,
                },
                [
                    [0, 0, 0, 0, 1, 1, -1, -1],
                    [0, 0, 0, 0, 0, 0, 1, 1],
                ],
                id="TimeSeriesSplit",
            ),
        ],
    )
    def test_regression_splitting_strategy(
        self, project, splitter, metadata, expected_splits, monkeypatch
    ):
        monkeypatch.setattr(
            "skore._plugins.hub.report.cross_validation_report.TARGET_DISTRIBUTION_REPR_SAMPLE_COUNT",
            10,
        )

        X, y = make_regression(random_state=42, n_samples=8)
        estimator = LinearRegression()

        report = CrossValidationReport(estimator, X, y, splitter=splitter)
        payload = CrossValidationReportPayload(
            project=project, report=report, key="<key>"
        )

        train_target_distributions = payload.splitting_strategy.pop(
            "train_target_distributions"
        )
        test_target_distributions = payload.splitting_strategy.pop(
            "test_target_distributions"
        )
        for train_distribution, test_distribution in zip(
            train_target_distributions, test_target_distributions, strict=True
        ):
            assert len(train_distribution) == len(test_distribution) == 10
            assert all(0 <= distribution <= 1 for distribution in train_distribution)
            assert all(0 <= distribution <= 1 for distribution in test_distribution)

        train_target_distributions_sample_counts = payload.splitting_strategy.pop(
            "train_target_distributions_sample_counts"
        )
        test_target_distributions_sample_counts = payload.splitting_strategy.pop(
            "test_target_distributions_sample_counts"
        )
        assert len(train_target_distributions_sample_counts) == len(
            test_target_distributions_sample_counts
        )
        assert len(train_target_distributions_sample_counts) == len(
            test_target_distributions_sample_counts
        )

        assert payload.ml_task == "regression"
        assert payload.target_names is None
        assert payload.target_ranges is None
        assert payload.target_range == [y.min(), y.max()]
        assert payload.splitting_strategy == {
            "splitter": metadata,
            "splits": expected_splits,
        }

    @mark.filterwarnings(
        (
            "ignore:scipy.optimize.*The `disp` and `iprint` options of the L-BFGS-B "
            "solver are deprecated:DeprecationWarning"
        ),
    )
    def test_multioutput_regression_splitting_strategy(self, project, monkeypatch):
        """Regression for https://github.com/probabl-ai/skore/issues/3021."""
        monkeypatch.setattr(
            "skore._plugins.hub.report.cross_validation_report.TARGET_DISTRIBUTION_REPR_SAMPLE_COUNT",
            10,
        )

        X, y = make_regression(
            n_samples=100, n_features=10, n_targets=2, random_state=0
        )

        report = CrossValidationReport(
            DummyRegressor(), X, y, splitter=KFold(3, shuffle=False)
        )
        payload = CrossValidationReportPayload(
            project=project, report=report, key="<key>"
        )

        train_target_distributions = payload.splitting_strategy[
            "train_target_distributions"
        ]
        test_target_distributions = payload.splitting_strategy[
            "test_target_distributions"
        ]

        for train_distribution, test_distribution in zip(
            train_target_distributions, test_target_distributions, strict=True
        ):
            assert len(train_distribution) == len(test_distribution) == 20
            assert all(distribution >= 0 for distribution in train_distribution)
            assert all(distribution >= 0 for distribution in test_distribution)

        assert payload.ml_task == "multioutput-regression"
        assert payload.target_names == ["Target 0", "Target 1"]
        assert payload.target_ranges == [
            [float(y[:, 0].min()), float(y[:, 0].max())],
            [float(y[:, 1].min()), float(y[:, 1].max())],
        ]
        assert payload.target_range is None

    @mark.filterwarnings(
        # ignore deprecation warning due to `scikit-learn` misusing `scipy` arguments,
        # raised by `scipy`
        (
            "ignore:scipy.optimize.*The `disp` and `iprint` options of the L-BFGS-B "
            "solver are deprecated:DeprecationWarning"
        ),
    )
    @mark.parametrize(
        ("splitter", "metadata", "expected_splits"),
        [
            param(
                StratifiedKFold(n_splits=2, shuffle=False),
                {
                    "type": "StratifiedKFold",
                    "n_splits": 2,
                    "n_repeats": None,
                    "shuffle": False,
                    "random_state": None,
                },
                [
                    [1, 1, 1, 0, 0, 1, 0, 0],
                    [0, 0, 0, 1, 1, 0, 1, 1],
                ],
                id="StratifiedKFold",
            ),
            param(
                RepeatedStratifiedKFold(n_splits=2, n_repeats=2, random_state=0),
                {
                    "type": "RepeatedStratifiedKFold",
                    "n_splits": 2,
                    "shuffle": True,
                    "n_repeats": 2,
                    "random_state": 0,
                },
                [
                    [1, 1, 1, 0, 0, 1, 0, 0],
                    [0, 0, 0, 1, 1, 0, 1, 1],
                ],
                id="RepeatedStratifiedKFold",
            ),
            param(
                StratifiedShuffleSplit(n_splits=2, test_size=0.25, random_state=0),
                {
                    "type": "StratifiedShuffleSplit",
                    "n_splits": 2,
                    "n_repeats": None,
                    "shuffle": True,
                    "random_state": 0,
                },
                [
                    [1, 0, 0, 0, 0, 0, 0, 1],
                    [1, 0, 0, 0, 0, 0, 1, 0],
                ],
                id="StratifiedShuffleSplit",
            ),
        ],
    )
    def test_classification_splitting_strategy(
        self,
        project,
        splitter,
        metadata,
        expected_splits,
    ):
        X, y = make_classification(random_state=42, n_samples=8, n_classes=2)
        estimator = LogisticRegression(random_state=42)

        report = CrossValidationReport(estimator, X, y, splitter=splitter)
        payload = CrossValidationReportPayload(
            project=project, report=report, key="<key>"
        )

        train_target_distributions = payload.splitting_strategy.pop(
            "train_target_distributions"
        )
        test_target_distributions = payload.splitting_strategy.pop(
            "test_target_distributions"
        )

        for train_distribution, test_distribution in zip(
            train_target_distributions, test_target_distributions, strict=True
        ):
            assert len(train_distribution) == len(test_distribution) == 2

        train_target_distributions_sample_counts = payload.splitting_strategy.pop(
            "train_target_distributions_sample_counts"
        )
        test_target_distributions_sample_counts = payload.splitting_strategy.pop(
            "test_target_distributions_sample_counts"
        )
        assert len(train_target_distributions_sample_counts) == len(
            test_target_distributions
        )
        assert len(train_target_distributions_sample_counts) == len(
            test_target_distributions_sample_counts
        )

        assert payload.splitting_strategy == {
            "splitter": metadata,
            "splits": expected_splits,
        }

    def test_multioutput_regression_do_not_compute_target_range(self, project):
        # non-regression test for https://github.com/probabl-ai/skore/pull/3120
        X = array([0, 1, 2])
        y = DataFrame([[3, 4], [5, 6], [7, 8]])

        class Splitter:
            def split(self, X, y=None, groups=None):
                yield array([0, 1]), array([2])

        report = CrossValidationReport(DummyRegressor(), X, y, splitter=Splitter())
        payload = CrossValidationReportPayload(project=project, report=report, key="-")

        assert report.ml_task == "multioutput-regression"
        assert payload.target_range is None

    def test_splitting_strategy_time_series_split_rescales_gap_and_sizes(self, project):
        X, y = make_regression(n_samples=1000, random_state=0)
        splitter = TimeSeriesSplit(
            n_splits=2, gap=200, max_train_size=400, test_size=100
        )

        report = CrossValidationReport(DummyRegressor(), X, y, splitter=splitter)
        payload = CrossValidationReportPayload(project=project, report=report, key="-")

        splits = payload.splitting_strategy["splits"]

        # scale = SPLITTING_STRATEGY_REPR_SAMPLE_COUNT / n_samples = 100 / 1000 = 0.1
        for split in splits:
            last_train = max(i for i, flag in enumerate(split) if flag == 0)
            first_test = min(i for i, flag in enumerate(split) if flag == 1)

            assert split.count(0) == 40  # max_train_size=400 * scale
            assert split.count(1) == 10  # test_size=100 * scale
            assert first_test - last_train - 1 == 20  # gap=200 * scale

    def test_splitting_do_not_call_get_n_splits(self, project):
        # non-regression test for https://github.com/probabl-ai/skore/pull/3011
        X = array([0, 1, 2, 3, 4])
        y = array([5, 6, 7, 8, 9])

        class Splitter:
            def split(self, X, y=None, groups=None):
                yield array([0, 1]), array([2, 3, 4])

        report = CrossValidationReport(DummyRegressor(), X, y, splitter=Splitter())
        payload = CrossValidationReportPayload(project=project, report=report, key="-")

        assert payload.splitting_strategy["splits"] == [[0, 0, 1, 1, 1]]
        assert payload.splitting_strategy["splitter"] == {
            "type": "Splitter",
            "n_splits": 1,
            "n_repeats": None,
            "shuffle": False,
            "random_state": None,
        }

    def test_splitting_strategy_do_not_call_custom_splitter_constructor(self, project):
        # non-regression test for https://github.com/probabl-ai/skore/pull/3018
        X = array([0, 1, 2, 3, 4])
        y = array([5, 6, 7, 8, 9])

        class Splitter:
            def __init__(self, arg):
                # raise TypeError: missing 1 required positional argument: 'arg'
                pass

            def split(self, X, y=None, groups=None):
                nonlocal calls
                calls += 1
                yield array([0, 1]), array([2, 3, 4])

        calls = 0
        report = CrossValidationReport(DummyRegressor(), X, y, splitter=Splitter(0))
        calls_before_put = calls
        payload = CrossValidationReportPayload(project=project, report=report, key="-")

        assert calls_before_put > 0
        assert calls_before_put == calls
        assert payload.splitting_strategy["splits"] == [[0, 0, 1, 1, 1]]
        assert payload.splitting_strategy["splitter"] == {
            "type": "Splitter",
            "n_splits": 1,
            "n_repeats": None,
            "shuffle": False,
            "random_state": None,
        }

    def test_splitting_strategy_do_not_send_more_than_10_000_samples(self, project):
        # non-regression test for https://github.com/probabl-ai/skore/pull/3018
        assert SPLITTING_STRATEGY_MAX_INDEX_COUNT < 10_001

        X = array(range(10_001))
        y = array(range(10_001, 20_002))

        class Splitter:
            def split(self, X, y=None, groups=None):
                yield array(X[: (len(X) // 2)]), array(X[(len(X) // 2) :])

        report = CrossValidationReport(DummyRegressor(), X, y, splitter=Splitter())
        payload = CrossValidationReportPayload(project=project, report=report, key="-")

        assert payload.splitting_strategy["splits"] == [None]
        assert payload.splitting_strategy["splitter"] == {
            "type": "Splitter",
            "n_splits": 1,
            "n_repeats": None,
            "shuffle": False,
            "random_state": None,
        }

    def test_splitting_strategy_do_not_call_split_with_groups_aware_splitter(
        self, project
    ):
        # non-regression test for https://github.com/probabl-ai/skore/pull/3018
        X = array([0, 1, 2, 3, 4])
        y = array([5, 6, 7, 8, 9])
        groups = array([0, 0, 1, 1, 2])
        data = {"X": X, "y": y, "groups": groups}

        splitter = GroupKFold(n_splits=2)

        def split(X, y=None, groups=None):
            nonlocal calls
            calls += 1
            yield from GroupKFold.split(splitter, X, y, groups=groups)

        splitter.split = split

        X_op = skrub.var("X", X).skb.mark_as_X(
            cv=splitter,
            split_kwargs={"groups": skrub.var("groups", groups)},
        )
        pred = X_op.skb.apply(DummyRegressor(), y=skrub.var("y", y).skb.mark_as_y())

        calls = 0
        report = CrossValidationReport(pred.skb.make_learner(), data=data)
        calls_before_payload = calls
        payload = CrossValidationReportPayload(project=project, report=report, key="-")

        assert isinstance(report.splitter, splitter.__class__)
        assert calls_before_payload > 0
        assert calls_before_payload == calls
        assert payload.splitting_strategy["splits"] == [
            [0, 0, 1, 1, 1],
            [1, 1, 0, 0, 0],
        ]
        assert payload.splitting_strategy["splitter"] == {
            "type": "GroupKFold",
            "n_splits": 2,
            "n_repeats": None,
            "shuffle": False,
            "random_state": None,
        }

    def test_splitting_strategy_with_singleton_split(self, project):
        # non-regression test for https://github.com/probabl-ai/skore/pull/3017
        X = array([0, 1, 2, 3, 4])
        y = array([5, 6, 7, 8, 9])

        class Splitter:
            def split(self, X, y=None, groups=None):
                yield array([0, 1, 2, 3]), array([4])

            def get_n_splits(self, X, y=None, groups=None):
                return 1

        report = CrossValidationReport(DummyRegressor(), X, y, splitter=Splitter())
        payload = CrossValidationReportPayload(
            project=project, report=report, key="<key>"
        )

        splitting_strategy = payload.splitting_strategy

        assert splitting_strategy["test_target_distributions_sample_counts"] == [1]
        assert splitting_strategy["train_target_distributions_sample_counts"] == [4]
        assert splitting_strategy["splits"] == [[0, 0, 0, 0, 1]]
        assert splitting_strategy["splitter"] == {
            "type": "Splitter",
            "n_splits": 1,
            "n_repeats": None,
            "shuffle": False,
            "random_state": None,
        }

    @mark.respx(assert_all_called=False)
    def test_class_names(self, payload):
        assert payload.class_names == ["1", "0"]

    @mark.respx(assert_all_called=False)
    def test_target_range_regression(self, project):
        X, y = make_regression(random_state=42, n_samples=10)
        payload = CrossValidationReportPayload(
            project=project,
            report=CrossValidationReport(
                LinearRegression(),
                X,
                y,
                splitter=KFold(n_splits=2),
            ),
            key="<key>",
        )
        assert payload.target_range == [float(y.min()), float(y.max())]

    @mark.respx(assert_all_called=False)
    def test_target_range_classification(self, payload):
        assert payload.target_range is None

    @mark.filterwarnings(
        # ignore precision warning due to the low number of labels in
        # `small_cv_binary_classification`, raised by `scikit-learn`
        "ignore:Precision is ill-defined*:sklearn.exceptions.UndefinedMetricWarning"
    )
    @mark.respx()
    def test_estimators(self, project, payload):
        payload.report._cache_predictions()

        assert len(payload.estimators) == len(payload.report.reports_)

        for i, estimator in enumerate(payload.estimators):
            # Ensure payload is well constructed
            assert isinstance(estimator, EstimatorReportPayload)
            assert estimator.project == project
            assert estimator.report == payload.report.reports_[i]

            estimator.model_dump()

    @mark.respx()
    def test_pickle(
        self, small_cv_binary_classification, project, payload, upload_mock
    ):
        pickle, checksum = serialize(small_cv_binary_classification)

        # Ensure payload is well constructed
        assert payload.pickle.checksum == checksum

        # Ensure `upload` is well called
        assert upload_mock.called
        assert not upload_mock.call_args.args
        assert upload_mock.call_args.kwargs == {
            "project": project,
            "content": pickle,
            "content_type": "application/octet-stream",
        }

    @mark.respx()
    def test_environment(self, project, payload, upload_mock, monkeypatch):
        from platform import python_version

        import numpy
        import numpy.linalg
        import sklearn
        import sklearn.base

        from skore._plugins import requirements

        monkeypatch.setattr(
            requirements.sys,
            "modules",
            {
                "numpy": numpy,
                "numpy.linalg": numpy.linalg,
                "sklearn": sklearn,
                "sklearn.base": sklearn.base,
            },
        )

        content = f"numpy=={numpy.__version__}\nscikit-learn=={sklearn.__version__}"

        with Serializer(content) as serializer:
            checksum = serializer.checksum

        # Ensure payload is well constructed
        assert payload.environment.checksum == checksum
        assert payload.environment.content_type == "text/plain"
        assert payload.environment.python_version == python_version()

        # Ensure `upload` is well called
        assert upload_mock.called
        assert not upload_mock.call_args.args
        assert upload_mock.call_args.kwargs == {
            "project": project,
            "content": content,
            "content_type": "text/plain",
        }

    @mark.filterwarnings(
        # `small_cv_binary_classification` has too few labels
        "ignore:Precision is ill-defined.*:sklearn.exceptions.UndefinedMetricWarning"
    )
    @mark.respx(assert_all_called=False)
    def test_metrics(self, payload):
        from pytest import approx

        # Float `value`s are wrapped in `approx` to absorb rounding noise on CI.
        # `fit_time` / `predict_time` are wall-clock measurements, so they use an
        # open-ended `approx` (infinite tolerance) that accepts any float.
        assert [m.model_dump() for m in payload.metrics] == [
            {
                "name": "default_score_mean",
                "verbose_name": "Default estimator score - MEAN",
                "data_source": "train",
                "greater_is_better": True,
                "value": approx(1.0, abs=1e-4),
                "label": None,
                "output": None,
                "average": None,
            },
            {
                "name": "default_score_std",
                "verbose_name": "Default estimator score - STD",
                "data_source": "train",
                "greater_is_better": False,
                "value": approx(0.0, abs=1e-4),
                "label": None,
                "output": None,
                "average": None,
            },
            {
                "name": "accuracy_mean",
                "verbose_name": "Accuracy - MEAN",
                "data_source": "train",
                "greater_is_better": True,
                "value": approx(1.0, abs=1e-4),
                "label": None,
                "output": None,
                "average": None,
            },
            {
                "name": "accuracy_std",
                "verbose_name": "Accuracy - STD",
                "data_source": "train",
                "greater_is_better": False,
                "value": approx(0.0, abs=1e-4),
                "label": None,
                "output": None,
                "average": None,
            },
            {
                "name": "precision_mean",
                "verbose_name": "Precision - MEAN",
                "data_source": "train",
                "greater_is_better": True,
                "value": approx(1.0, abs=1e-4),
                "label": "0",
                "output": None,
                "average": None,
            },
            {
                "name": "precision_std",
                "verbose_name": "Precision - STD",
                "data_source": "train",
                "greater_is_better": False,
                "value": approx(0.0, abs=1e-4),
                "label": "0",
                "output": None,
                "average": None,
            },
            {
                "name": "precision_mean",
                "verbose_name": "Precision - MEAN",
                "data_source": "train",
                "greater_is_better": True,
                "value": approx(1.0, abs=1e-4),
                "label": "1",
                "output": None,
                "average": None,
            },
            {
                "name": "precision_std",
                "verbose_name": "Precision - STD",
                "data_source": "train",
                "greater_is_better": False,
                "value": approx(0.0, abs=1e-4),
                "label": "1",
                "output": None,
                "average": None,
            },
            {
                "name": "recall_mean",
                "verbose_name": "Recall - MEAN",
                "data_source": "train",
                "greater_is_better": True,
                "value": approx(1.0, abs=1e-4),
                "label": "0",
                "output": None,
                "average": None,
            },
            {
                "name": "recall_std",
                "verbose_name": "Recall - STD",
                "data_source": "train",
                "greater_is_better": False,
                "value": approx(0.0, abs=1e-4),
                "label": "0",
                "output": None,
                "average": None,
            },
            {
                "name": "recall_mean",
                "verbose_name": "Recall - MEAN",
                "data_source": "train",
                "greater_is_better": True,
                "value": approx(1.0, abs=1e-4),
                "label": "1",
                "output": None,
                "average": None,
            },
            {
                "name": "recall_std",
                "verbose_name": "Recall - STD",
                "data_source": "train",
                "greater_is_better": False,
                "value": approx(0.0, abs=1e-4),
                "label": "1",
                "output": None,
                "average": None,
            },
            {
                "name": "roc_auc_mean",
                "verbose_name": "ROC AUC - MEAN",
                "data_source": "train",
                "greater_is_better": True,
                "value": approx(1.0, abs=1e-4),
                "label": None,
                "output": None,
                "average": None,
            },
            {
                "name": "roc_auc_std",
                "verbose_name": "ROC AUC - STD",
                "data_source": "train",
                "greater_is_better": False,
                "value": approx(0.0, abs=1e-4),
                "label": None,
                "output": None,
                "average": None,
            },
            {
                "name": "log_loss_mean",
                "verbose_name": "Log loss - MEAN",
                "data_source": "train",
                "greater_is_better": False,
                "value": approx(0.17775, abs=1e-4),
                "label": None,
                "output": None,
                "average": None,
            },
            {
                "name": "log_loss_std",
                "verbose_name": "Log loss - STD",
                "data_source": "train",
                "greater_is_better": False,
                "value": approx(0.00232, abs=1e-4),
                "label": None,
                "output": None,
                "average": None,
            },
            {
                "name": "brier_score_mean",
                "verbose_name": "Brier score - MEAN",
                "data_source": "train",
                "greater_is_better": False,
                "value": approx(0.02895, abs=1e-4),
                "label": None,
                "output": None,
                "average": None,
            },
            {
                "name": "brier_score_std",
                "verbose_name": "Brier score - STD",
                "data_source": "train",
                "greater_is_better": False,
                "value": approx(0.00128, abs=1e-4),
                "label": None,
                "output": None,
                "average": None,
            },
            {
                "name": "fit_time_mean",
                "verbose_name": "Fit time (s) - MEAN",
                "data_source": "train",
                "greater_is_better": False,
                "value": approx(0.0, abs=float("inf")),
                "label": None,
                "output": None,
                "average": None,
            },
            {
                "name": "fit_time_std",
                "verbose_name": "Fit time (s) - STD",
                "data_source": "train",
                "greater_is_better": False,
                "value": approx(0.0, abs=float("inf")),
                "label": None,
                "output": None,
                "average": None,
            },
            {
                "name": "predict_time_mean",
                "verbose_name": "Predict time (s) - MEAN",
                "data_source": "train",
                "greater_is_better": False,
                "value": approx(0.0, abs=float("inf")),
                "label": None,
                "output": None,
                "average": None,
            },
            {
                "name": "predict_time_std",
                "verbose_name": "Predict time (s) - STD",
                "data_source": "train",
                "greater_is_better": False,
                "value": approx(0.0, abs=float("inf")),
                "label": None,
                "output": None,
                "average": None,
            },
            {
                "name": "default_score_mean",
                "verbose_name": "Default estimator score - MEAN",
                "data_source": "test",
                "greater_is_better": True,
                "value": approx(0.4, abs=1e-4),
                "label": None,
                "output": None,
                "average": None,
            },
            {
                "name": "default_score_std",
                "verbose_name": "Default estimator score - STD",
                "data_source": "test",
                "greater_is_better": False,
                "value": approx(0.0, abs=1e-4),
                "label": None,
                "output": None,
                "average": None,
            },
            {
                "name": "accuracy_mean",
                "verbose_name": "Accuracy - MEAN",
                "data_source": "test",
                "greater_is_better": True,
                "value": approx(0.4, abs=1e-4),
                "label": None,
                "output": None,
                "average": None,
            },
            {
                "name": "accuracy_std",
                "verbose_name": "Accuracy - STD",
                "data_source": "test",
                "greater_is_better": False,
                "value": approx(0.0, abs=1e-4),
                "label": None,
                "output": None,
                "average": None,
            },
            {
                "name": "precision_mean",
                "verbose_name": "Precision - MEAN",
                "data_source": "test",
                "greater_is_better": True,
                "value": approx(0.2, abs=1e-4),
                "label": "0",
                "output": None,
                "average": None,
            },
            {
                "name": "precision_std",
                "verbose_name": "Precision - STD",
                "data_source": "test",
                "greater_is_better": False,
                "value": approx(0.28284, abs=1e-4),
                "label": "0",
                "output": None,
                "average": None,
            },
            {
                "name": "precision_mean",
                "verbose_name": "Precision - MEAN",
                "data_source": "test",
                "greater_is_better": True,
                "value": approx(0.2, abs=1e-4),
                "label": "1",
                "output": None,
                "average": None,
            },
            {
                "name": "precision_std",
                "verbose_name": "Precision - STD",
                "data_source": "test",
                "greater_is_better": False,
                "value": approx(0.28284, abs=1e-4),
                "label": "1",
                "output": None,
                "average": None,
            },
            {
                "name": "recall_mean",
                "verbose_name": "Recall - MEAN",
                "data_source": "test",
                "greater_is_better": True,
                "value": approx(0.5, abs=1e-4),
                "label": "0",
                "output": None,
                "average": None,
            },
            {
                "name": "recall_std",
                "verbose_name": "Recall - STD",
                "data_source": "test",
                "greater_is_better": False,
                "value": approx(0.70711, abs=1e-4),
                "label": "0",
                "output": None,
                "average": None,
            },
            {
                "name": "recall_mean",
                "verbose_name": "Recall - MEAN",
                "data_source": "test",
                "greater_is_better": True,
                "value": approx(0.5, abs=1e-4),
                "label": "1",
                "output": None,
                "average": None,
            },
            {
                "name": "recall_std",
                "verbose_name": "Recall - STD",
                "data_source": "test",
                "greater_is_better": False,
                "value": approx(0.70711, abs=1e-4),
                "label": "1",
                "output": None,
                "average": None,
            },
            {
                "name": "roc_auc_mean",
                "verbose_name": "ROC AUC - MEAN",
                "data_source": "test",
                "greater_is_better": True,
                "value": approx(0.45833, abs=1e-4),
                "label": None,
                "output": None,
                "average": None,
            },
            {
                "name": "roc_auc_std",
                "verbose_name": "ROC AUC - STD",
                "data_source": "test",
                "greater_is_better": False,
                "value": approx(0.29462, abs=1e-4),
                "label": None,
                "output": None,
                "average": None,
            },
            {
                "name": "log_loss_mean",
                "verbose_name": "Log loss - MEAN",
                "data_source": "test",
                "greater_is_better": False,
                "value": approx(0.90003, abs=1e-4),
                "label": None,
                "output": None,
                "average": None,
            },
            {
                "name": "log_loss_std",
                "verbose_name": "Log loss - STD",
                "data_source": "test",
                "greater_is_better": False,
                "value": approx(0.04497, abs=1e-4),
                "label": None,
                "output": None,
                "average": None,
            },
            {
                "name": "brier_score_mean",
                "verbose_name": "Brier score - MEAN",
                "data_source": "test",
                "greater_is_better": False,
                "value": approx(0.32946, abs=1e-4),
                "label": None,
                "output": None,
                "average": None,
            },
            {
                "name": "brier_score_std",
                "verbose_name": "Brier score - STD",
                "data_source": "test",
                "greater_is_better": False,
                "value": approx(0.03320, abs=1e-4),
                "label": None,
                "output": None,
                "average": None,
            },
            {
                "name": "fit_time_mean",
                "verbose_name": "Fit time (s) - MEAN",
                "data_source": "test",
                "greater_is_better": False,
                "value": approx(0.0, abs=float("inf")),
                "label": None,
                "output": None,
                "average": None,
            },
            {
                "name": "fit_time_std",
                "verbose_name": "Fit time (s) - STD",
                "data_source": "test",
                "greater_is_better": False,
                "value": approx(0.0, abs=float("inf")),
                "label": None,
                "output": None,
                "average": None,
            },
            {
                "name": "predict_time_mean",
                "verbose_name": "Predict time (s) - MEAN",
                "data_source": "test",
                "greater_is_better": False,
                "value": approx(0.0, abs=float("inf")),
                "label": None,
                "output": None,
                "average": None,
            },
            {
                "name": "predict_time_std",
                "verbose_name": "Predict time (s) - STD",
                "data_source": "test",
                "greater_is_better": False,
                "value": approx(0.0, abs=float("inf")),
                "label": None,
                "output": None,
                "average": None,
            },
        ]

    @mark.filterwarnings(
        "ignore:Precision is ill-defined.*:sklearn.exceptions.UndefinedMetricWarning"
    )
    @mark.respx(assert_all_called=False)
    def test_binary_metrics_includes_averaged_rows(self, project):
        X, y = make_classification(random_state=42, n_samples=10)
        report = evaluate(RandomForestClassifier(random_state=42), X, y, splitter=2)

        report.metrics.add(make_scorer(precision_score, average="macro"), name="xxx")

        payload = CrossValidationReportPayload(
            project=project,
            report=report,
            key="<key>",
        )

        precision = [
            m
            for m in payload.metrics
            if m.name == "precision_mean" and m.data_source == "test"
        ]
        assert len(precision) >= 1
        assert all(m.average is None for m in precision)
        assert all(m.label is not None for m in precision)

        custom = [
            m
            for m in payload.metrics
            if m.name == "xxx_mean" and m.data_source == "test"
        ]
        assert len(custom) == 1
        assert custom[0].average == "macro"
        assert custom[0].label is None
        assert custom[0].value is not None

    @mark.filterwarnings(
        "ignore:Precision is ill-defined.*:sklearn.exceptions.UndefinedMetricWarning"
    )
    @mark.respx(assert_all_called=False)
    def test_multiclass_metrics_includes_aggregate_averages(
        self, project, cross_validation_report_multiclass_classification
    ):
        from skore._plugins.hub.report import CrossValidationReportPayload

        payload = CrossValidationReportPayload(
            project=project,
            report=cross_validation_report_multiclass_classification,
            key="<key>",
        )

        for metric_name in (
            "precision_avg_mean",
            "recall_avg_mean",
            "roc_auc_avg_mean",
        ):
            macro_metrics = [
                m
                for m in payload.metrics
                if m.name == metric_name
                and m.average == "macro"
                and m.data_source == "test"
            ]
            assert len(macro_metrics) == 1

    @mark.filterwarnings(
        # `small_cv_binary_classification` has too few labels
        "ignore:Precision is ill-defined.*:sklearn.exceptions.UndefinedMetricWarning"
    )
    @mark.respx(assert_all_called=False)
    def test_metrics_custom(self, project):
        def hello(_estimator, _X, _y):
            return 1

        X, y = make_classification(random_state=42, n_samples=10)
        report = evaluate(RandomForestClassifier(random_state=42), X, y, splitter=2)

        report.metrics.add(hello)

        payload = CrossValidationReportPayload(
            project=project,
            report=report,
            key="<key>",
        )

        assert all(isinstance(m, Metric) for m in payload.metrics)
        assert payload.metrics[0].name == "hello_mean"
        assert [m for m in payload.metrics if "hello" in m.name] == [
            Metric(
                name="hello_mean",
                verbose_name="hello - MEAN",
                data_source="train",
                greater_is_better=True,
                value=1.0,
            ),
            Metric(
                name="hello_std",
                verbose_name="hello - STD",
                data_source="train",
                greater_is_better=False,
                value=0.0,
            ),
            Metric(
                name="hello_mean",
                verbose_name="hello - MEAN",
                data_source="test",
                greater_is_better=True,
                value=1.0,
            ),
            Metric(
                name="hello_std",
                verbose_name="hello - STD",
                data_source="test",
                greater_is_better=False,
                value=0.0,
            ),
        ]

    @mark.filterwarnings(
        # `small_cv_binary_classification` has too few labels
        "ignore:Precision is ill-defined.*:sklearn.exceptions.UndefinedMetricWarning"
    )
    @mark.respx(assert_all_called=False)
    def test_metrics_multimetric_scorer(self, project):
        def my_multi_scorer(_estimator, _X, _y):
            return {"score_a_1": 1.0, "score_b_1": 2.0, "score_c_1": 3.0}

        X, y = make_classification(random_state=42, n_samples=10)
        report = evaluate(RandomForestClassifier(random_state=42), X, y, splitter=2)
        report.metrics.add(my_multi_scorer)

        payload = CrossValidationReportPayload(
            project=project,
            report=report,
            key="<key>",
        )

        custom = [
            m
            for m in payload.metrics
            if m.name.startswith("score_") and m.name.endswith(("_mean", "_std"))
        ]
        assert {m.name for m in custom} == {
            "score_a_1_mean",
            "score_a_1_std",
            "score_b_1_mean",
            "score_b_1_std",
            "score_c_1_mean",
            "score_c_1_std",
        }
        # train + test × mean/std × 3 submetrics
        assert len(custom) == 12
        assert len({m.name for m in custom}) == 6

    @mark.filterwarnings(
        # seaborn's use of pandas
        "ignore:The default of observed=False is deprecated.*:FutureWarning",
    )
    @mark.respx()
    def test_medias(self, payload):
        assert list(map(type, payload.medias)) == [
            ChecksSummary,
            ConfusionMatrixDataFrameTestAll,
            ConfusionMatrixDataFrameTestNone,
            ConfusionMatrixDataFrameTrainAll,
            ConfusionMatrixDataFrameTrainNone,
            EstimatorHtmlRepr,
            ImpurityDecrease,
            PermutationImportanceTest,
            PermutationImportanceTrain,
            PrecisionRecallDataFrameTest,
            PrecisionRecallDataFrameTrain,
            RocDataFrameTest,
            RocDataFrameTrain,
            TableReport,
        ]

    @mark.filterwarnings(
        # ignore precision warning due to the low number of labels in
        # `small_cv_binary_classification`, raised by `scikit-learn`
        "ignore:Precision is ill-defined.*:sklearn.exceptions.UndefinedMetricWarning",
        # ignore deprecation warnings generated by the way `pandas` is used by
        # `searborn` and `skore`
        "ignore:The default of observed=False is deprecated.*:FutureWarning",
    )
    @mark.respx()
    def test_model_dump_classification(self, small_cv_binary_classification, payload):
        small_cv_binary_classification._cache_predictions()

        _, checksum = serialize(small_cv_binary_classification)

        payload_dict = payload.model_dump()

        payload_dict.pop("estimators")
        payload_dict.pop("metrics")
        payload_dict.pop("medias")
        payload_dict.pop("splitting_strategy")
        payload_dict.pop("environment")

        assert payload_dict == {
            "key": "<key>",
            "canonical_report_id": str(small_cv_binary_classification.id),
            "estimator_class_name": "RandomForestClassifier",
            "dataset_fingerprint": hash(small_cv_binary_classification.y),
            "ml_task": "binary-classification",
            "pickle": {
                "checksum": checksum,
                "content_type": "application/octet-stream",
            },
            "dataset_size": 10,
            "class_names": ["1", "0"],
            "groups": None,
            "target_range": None,
            "target_names": None,
            "target_ranges": None,
        }

    @mark.respx()
    def test_model_dump_classification_environment_is_evaluated_last(
        self, project, small_cv_binary_classification, monkeypatch
    ):
        calls = []

        # wrap each computed field to mark calls
        for cls, field in chain(
            zip(
                repeat(EstimatorReportPayload),
                EstimatorReportPayload.model_computed_fields,
            ),
            zip(
                repeat(CrossValidationReportPayload),
                CrossValidationReportPayload.model_computed_fields,
            ),
        ):
            original = getattr(cls, field)

            def mark(self, field=field, original=original):
                calls.append((self.report.id, field))
                return original.__get__(self, type(self))

            monkeypatch.setattr(cls, field, property(mark))

        payload = CrossValidationReportPayload(
            project=project, report=small_cv_binary_classification, key="<key>"
        )

        payload.model_dump()

        # filter properties that have been called multiple times: only keep first call
        assert list(unique(calls)) == [
            (small_cv_binary_classification.id, "ml_task"),
            (small_cv_binary_classification.id, "canonical_report_id"),
            (small_cv_binary_classification.id, "estimator_class_name"),
            (small_cv_binary_classification.id, "dataset_fingerprint"),
            (small_cv_binary_classification.id, "metrics"),
            (small_cv_binary_classification.id, "medias"),
            (small_cv_binary_classification.id, "pickle"),
            (small_cv_binary_classification.id, "dataset_size"),
            (small_cv_binary_classification.id, "splitting_strategy"),
            (small_cv_binary_classification.id, "class_names"),
            (small_cv_binary_classification.id, "target_names"),
            (small_cv_binary_classification.id, "target_ranges"),
            (small_cv_binary_classification.id, "target_range"),
            (small_cv_binary_classification.id, "estimators"),
            # First fold estimator
            (small_cv_binary_classification.reports_[0].id, "canonical_report_id"),
            (small_cv_binary_classification.reports_[0].id, "estimator_class_name"),
            (small_cv_binary_classification.reports_[0].id, "dataset_fingerprint"),
            (small_cv_binary_classification.reports_[0].id, "ml_task"),
            (small_cv_binary_classification.reports_[0].id, "metrics"),
            (small_cv_binary_classification.reports_[0].id, "medias"),
            (small_cv_binary_classification.reports_[0].id, "pickle"),
            (small_cv_binary_classification.reports_[0].id, "environment"),  # <- last
            # Second fold estimator
            (small_cv_binary_classification.reports_[1].id, "canonical_report_id"),
            (small_cv_binary_classification.reports_[1].id, "estimator_class_name"),
            (small_cv_binary_classification.reports_[1].id, "dataset_fingerprint"),
            (small_cv_binary_classification.reports_[1].id, "ml_task"),
            (small_cv_binary_classification.reports_[1].id, "metrics"),
            (small_cv_binary_classification.reports_[1].id, "medias"),
            (small_cv_binary_classification.reports_[1].id, "pickle"),
            (small_cv_binary_classification.reports_[1].id, "environment"),  # <- last
            #
            (small_cv_binary_classification.id, "environment"),  # <- last
        ]

    @mark.respx(assert_all_called=False)
    def test_exception(self, project):
        with raises(ValidationError):
            CrossValidationReportPayload(project=project, report=None, key="<key>")

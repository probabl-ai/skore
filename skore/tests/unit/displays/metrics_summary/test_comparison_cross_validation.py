"""Tests of `ComparisonReport.metrics.summarize`."""

import pandas as pd
from pandas.testing import assert_frame_equal
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import ShuffleSplit

from skore import ComparisonReport, CrossValidationReport


def test_default_is_wide(comparison_cross_validation_reports_binary_classification):
    """Default `frame()` returns wide layout for comparison-cross-validation reports."""
    report = comparison_cross_validation_reports_binary_classification

    result = report.metrics.summarize().frame()

    assert isinstance(result, pd.DataFrame)
    assert isinstance(result.index, pd.Index)
    assert result.columns.tolist() == [
        "mean_dummyclassifier_1",
        "mean_dummyclassifier_2",
        "std_dummyclassifier_1",
        "std_dummyclassifier_2",
    ]


def test_aggregate_none(comparison_cross_validation_reports_binary_classification):
    """Compact format works with ``aggregate=None``."""
    report = comparison_cross_validation_reports_binary_classification
    result = report.metrics.summarize().frame(aggregate=None)

    assert result.columns.to_list() == [
        "dummyclassifier_1_split_0",
        "dummyclassifier_1_split_1",
        "dummyclassifier_2_split_0",
        "dummyclassifier_2_split_1",
    ]
    assert len(result) == 11
    assert isinstance(result.index, pd.Index)


def test_default(comparison_cross_validation_reports_binary_classification):
    """Compact format works with default aggregation."""
    report = comparison_cross_validation_reports_binary_classification
    result = report.metrics.summarize().frame()

    assert result.columns.tolist() == [
        "mean_dummyclassifier_1",
        "mean_dummyclassifier_2",
        "std_dummyclassifier_1",
        "std_dummyclassifier_2",
    ]
    assert len(result) == 11


def test_default_regression(comparison_cross_validation_reports_regression):
    """Compact format works for regression comparison reports."""
    report = comparison_cross_validation_reports_regression
    result = report.metrics.summarize().frame()

    assert result.columns.tolist() == [
        "mean_dummyregressor_1",
        "mean_dummyregressor_2",
        "std_dummyregressor_1",
        "std_dummyregressor_2",
    ]
    assert result.index.tolist() == [
        "default_score",
        "r2",
        "rmse",
        "mae",
        "mape",
        "fit_time",
        "predict_time",
    ]


def test_aggregate_none_regression(comparison_cross_validation_reports_regression):
    """Compact format works with ``aggregate=None`` for regression."""
    report = comparison_cross_validation_reports_regression
    result = report.metrics.summarize().frame(aggregate=None)

    assert isinstance(result.index, pd.Index)
    assert len(result) == 7
    assert len(result.columns) == 4


def test_metric(comparison_cross_validation_reports_binary_classification):
    """Compact format works with the ``metric`` parameter."""
    report = comparison_cross_validation_reports_binary_classification
    result = report.metrics.summarize(metric=["accuracy"]).frame(aggregate=None)

    assert result.columns.tolist() == [
        "dummyclassifier_1_split_0",
        "dummyclassifier_1_split_1",
        "dummyclassifier_2_split_0",
        "dummyclassifier_2_split_1",
    ]
    assert len(result) == 1


def test_favorability(comparison_cross_validation_reports_binary_classification):
    """Compact format works with ``favorability=True``."""
    report = comparison_cross_validation_reports_binary_classification
    result = report.metrics.summarize().frame(favorability=True)

    assert result.columns.tolist() == [
        "mean_dummyclassifier_1",
        "mean_dummyclassifier_2",
        "std_dummyclassifier_1",
        "std_dummyclassifier_2",
        "favorability",
    ]
    assert len(result) == 11


def test_init_with_report_names(binary_classification_data):
    """
    If the estimators are passed as a dict, then the estimator names are the dict keys.
    """
    X, y = binary_classification_data

    report_1 = CrossValidationReport(
        DummyClassifier(strategy="uniform", random_state=1), X=X, y=y
    )
    report_2 = CrossValidationReport(
        DummyClassifier(strategy="uniform", random_state=2), X=X, y=y
    )
    report = ComparisonReport({"model_1": report_1, "model_2": report_2})

    frame = report.metrics.summarize().frame(flat_index=False, aggregate=None)
    assert isinstance(frame.columns, pd.MultiIndex)
    assert set(frame.columns.get_level_values("estimator")) == {"model_1", "model_2"}


def test_cache_poisoning(binary_classification_data):
    """
    Computing metrics for a ComparisonReport should not influence the
    metrics computation for the internal CVReports.

    Non-regression test for https://github.com/probabl-ai/skore/issues/1706
    """
    X, y = binary_classification_data

    report_1 = CrossValidationReport(
        DummyClassifier(strategy="uniform", random_state=1), X=X, y=y
    )
    report_2 = CrossValidationReport(
        DummyClassifier(strategy="uniform", random_state=2), X=X, y=y
    )
    report = ComparisonReport({"model_1": report_1, "model_2": report_2})
    report.metrics.summarize().frame(favorability=True)
    result = report_1.metrics.summarize().frame(aggregate=None, favorability=True)

    assert "favorability" in result.columns


def test_aggregate_sequence_of_one_element(
    comparison_cross_validation_reports_binary_classification,
):
    """Passing a list of one string is the same as passing the string itself."""
    report = comparison_cross_validation_reports_binary_classification
    assert_frame_equal(
        report.metrics.summarize().frame(aggregate="mean"),
        report.metrics.summarize().frame(aggregate=["mean"]),
    )


def test_frame_has_estimator_and_split_columns(
    comparison_cross_validation_reports_binary_classification,
):
    """The wide frame exposes estimator and split levels in column MultiIndex."""
    report = comparison_cross_validation_reports_binary_classification
    frame = report.metrics.summarize().frame(flat_index=False, aggregate=None)

    assert isinstance(frame.index, pd.Index)
    assert isinstance(frame.columns, pd.MultiIndex)
    assert frame.columns.names == ["estimator", "split"]
    assert frame.columns.get_level_values("estimator").nunique() == 2
    assert set(frame.columns.get_level_values("split")) == {"Split #0", "Split #1"}


def test_single_split_estimator_std_is_missing(regression_data):
    """Only estimators with one split get a missing standard deviation."""
    X, y = regression_data
    single = CrossValidationReport(
        LinearRegression(),
        X,
        y,
        splitter=ShuffleSplit(n_splits=1, random_state=0),
    )
    multi = CrossValidationReport(LinearRegression(), X, y, splitter=2)
    report = ComparisonReport({"single": single, "multi": multi})
    frame = report.metrics.summarize().frame(flat_index=False)
    single_std = frame.xs("single", level=1, axis=1)["std"]
    multi_std = frame.xs("multi", level=1, axis=1)["std"]
    assert single_std.dtype == pd.Float64Dtype()
    assert single_std.isna().all()
    assert multi_std.notna().all()


def test_compare_cross_validation_report_for_data_source_both(
    binary_classification_data,
):
    """`data_source='both'` keeps train and test separate for comparison CV reports."""
    X, y = binary_classification_data

    report_1 = CrossValidationReport(
        LogisticRegression(max_iter=1000), X, y, splitter=2
    )
    report_2 = CrossValidationReport(
        LogisticRegression(C=0.01, max_iter=1000), X, y, splitter=2
    )

def test_data_source_both(comparison_cross_validation_reports_binary_classification):
    """``data_source="both"`` keeps train and test columns separate."""
    report = comparison_cross_validation_reports_binary_classification
    result = report.metrics.summarize(data_source="both").frame()

    assert result.columns.tolist() == [
        "mean_dummyclassifier_1_(train)",
        "mean_dummyclassifier_1_(test)",
        "mean_dummyclassifier_2_(train)",
        "mean_dummyclassifier_2_(test)",
        "std_dummyclassifier_1_(train)",
        "std_dummyclassifier_1_(test)",
        "std_dummyclassifier_2_(train)",
        "std_dummyclassifier_2_(test)",
    ]
    ]
import matplotlib as mpl
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from skore import EstimatorReport
from skore._utils.testing import check_cache_unchanged


@pytest.mark.parametrize(
    "task, n_legend_entries",
    [("regression", 1), ("multioutput_regression", 3)],
)
def test_legend(task, n_legend_entries, request):
    """Check the legend of the prediction error plot."""
    figure, _ = request.getfixturevalue(f"estimator_reports_{task}_figure_axes")
    legend = figure.axes[len(figure.axes) // 2].get_legend()
    assert legend is not None
    legend_texts = [t.get_text() for t in legend.get_texts()]
    assert len(legend_texts) == n_legend_entries
    if task == "multioutput_regression":
        assert legend_texts[0] == "Output #0"
        assert legend_texts[1] == "Output #1"
    assert legend_texts[-1] == "Perfect predictions"


@pytest.mark.parametrize(
    "task, n_legend_entries",
    [("regression", 1), ("multioutput_regression", 3)],
)
def test_legend_actual_vs_predicted(task, n_legend_entries, request):
    """Check the legend when kind is actual_vs_predicted."""
    report = request.getfixturevalue(f"estimator_reports_{task}")[0]
    display = report.metrics.prediction_error()
    fig = display.plot(kind="actual_vs_predicted")
    legend = fig.axes[len(fig.axes) // 2].get_legend()
    legend_texts = [t.get_text() for t in legend.get_texts()]
    assert len(legend_texts) == n_legend_entries
    if task == "multioutput_regression":
        assert legend_texts[0] == "Output #0"
        assert legend_texts[1] == "Output #1"
    assert legend_texts[-1] == "Perfect predictions"


@pytest.mark.parametrize(
    "task, valid_values",
    [
        ("regression", ["auto", "None"]),
        ("multioutput_regression", ["auto", "output", "None"]),
    ],
)
def test_invalid_subplot_by(task, valid_values, request):
    """Check that we raise a proper error message when passing an inappropriate
    value for the `subplot_by` argument.
    """
    report = request.getfixturevalue(f"estimator_reports_{task}")[0]
    display = report.metrics.prediction_error()
    with pytest.raises(
        ValueError,
        match=(
            "Invalid `subplot_by` parameter. Valid options are: "
            f"{', '.join(valid_values)}. Got 'invalid' instead."
        ),
    ):
        display.plot(subplot_by="invalid")


@pytest.mark.parametrize(
    "fixture_name, subplot_by_tuples",
    [
        ("estimator_reports_regression", [(None, 0)]),
        (
            "estimator_reports_multioutput_regression",
            [("output", 2), (None, 0)],
        ),
    ],
)
def test_valid_subplot_by(fixture_name, subplot_by_tuples, request):
    """Check that we can pass valid values to `subplot_by`."""
    report = request.getfixturevalue(fixture_name)[0]
    display = report.metrics.prediction_error()
    for subplot_by, expected_len in subplot_by_tuples:
        fig = display.plot(subplot_by=subplot_by)
        axes = fig.axes
        if subplot_by is None:
            assert len(axes) == 1
            assert isinstance(axes[0], mpl.axes.Axes)
        else:
            assert len(axes) == expected_len


@pytest.mark.parametrize("task", ["regression", "multioutput_regression"])
def test_subplot_by_data_source(task, request):
    """Check the behaviour when `subplot_by` is `data_source`."""
    report = request.getfixturevalue(f"estimator_reports_{task}")[0]
    display = report.metrics.prediction_error(data_source="both")
    fig = display.plot(subplot_by="data_source")
    axes = fig.axes
    assert isinstance(axes[0], mpl.axes.Axes)
    assert len(axes) == 2
    legend = fig.axes[len(fig.axes) // 2].get_legend()
    legend_texts = [t.get_text() for t in legend.get_texts()]
    assert len(legend_texts) == 1 if task == "regression" else 2
    assert legend_texts[-1] == "Perfect predictions"
    if task == "multioutput_regression":
        assert legend_texts[0] == "Output #0"
        assert legend_texts[1] == "Output #1"


@pytest.mark.parametrize("task", ["regression", "multioutput_regression"])
def test_source_both(task, request):
    """Check the behaviour of the plot when data_source='both'."""
    report = request.getfixturevalue(f"estimator_reports_{task}")[0]
    display = report.metrics.prediction_error(data_source="both")
    fig = display.plot()
    legend = fig.axes[len(fig.axes) // 2].get_legend()
    assert legend is not None
    legend_texts = [t.get_text() for t in legend.get_texts()]
    assert legend_texts[-1] == "Perfect predictions"
    assert "train" in legend_texts
    assert "test" in legend_texts
    plot_data = display.frame()
    assert "data_source" in plot_data.columns
    assert set(plot_data["data_source"]) == {"train", "test"}
    if task == "multioutput_regression":
        assert "Output #0" in legend_texts
        assert "Output #1" in legend_texts


@pytest.mark.parametrize(
    "params, err_msg",
    [
        ({"subsample": -1}, "When an integer, subsample=-1 should be"),
        ({"subsample": 20.0}, "When a floating-point, subsample=20.0 should be"),
        ({"subsample": -20.0}, "When a floating-point, subsample=-20.0 should be"),
    ],
)
def test_wrong_subsample(params, err_msg, estimator_reports_regression):
    """Check that we raise the proper error when making the parameters validation."""
    report = estimator_reports_regression[0]
    with pytest.raises(ValueError, match=err_msg):
        report.metrics.prediction_error(**params)


@pytest.mark.parametrize("subsample", [99, 0.99])
def test_subsample_without_replacement(subsample):
    """Check that no sample is drawn more than once when subsampling."""
    X = np.arange(200, dtype=float).reshape(-1, 1)
    y = np.arange(200, dtype=float)
    report = EstimatorReport(
        LinearRegression(),
        X_train=X[:100],
        y_train=y[:100],
        X_test=X[100:],
        y_test=y[100:],
    )

    frame = report.metrics.prediction_error(subsample=subsample, seed=0).frame()

    assert len(frame) == 99
    assert frame["y_true"].is_unique


def test_pass_kind_to_plot(estimator_reports_regression):
    """Check that we raise an error when passing an invalid `kind` to plot."""
    report = estimator_reports_regression[0]
    display = report.metrics.prediction_error()
    with pytest.raises(
        ValueError,
        match=(
            "`kind` must be one of actual_vs_predicted, residual_vs_predicted. Got "
            "'invalid' instead."
        ),
    ):
        display.plot(kind="invalid")


def test_seed_none(linear_regression_with_train_test):
    """If seed is None (the default) the call should not be cached."""
    estimator, X_train, X_test, y_train, y_test = linear_regression_with_train_test
    report = EstimatorReport(
        estimator, X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test
    )
    report._cache_predictions()
    with check_cache_unchanged(report._cache):
        report.metrics.prediction_error()


def test_multioutput_regression_dataframe_y(
    linear_regression_multioutput_with_train_test,
):
    """It should work when y is a DataFrame.

    Non-regression test for https://github.com/probabl-ai/skore/pull/2962
    """
    estimator, X_train, X_test, y_train, y_test = (
        linear_regression_multioutput_with_train_test
    )

    report = EstimatorReport(
        estimator,
        X_train=X_train,
        y_train=pd.DataFrame(y_train),
        X_test=X_test,
        y_test=pd.DataFrame(y_test),
    )

    report.metrics.prediction_error()

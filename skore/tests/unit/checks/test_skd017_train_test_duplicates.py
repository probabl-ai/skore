import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline

from skore import EstimatorReport, evaluate
from skore._checks.skd017_train_test_duplicates import CheckTrainTestDuplicates
from skore._checks.utils import CheckNotApplicable
from skore._externals.sklearn_compat import convert_container


@pytest.mark.parametrize("report_type", ["estimator", "cross-validation"])
@pytest.mark.parametrize(
    "x_container,y_container",
    [
        ("array", "array"),
        ("pandas", "series"),
        ("polars", "polars_series"),
    ],
)
@pytest.mark.filterwarnings("ignore:X does not have valid feature names:UserWarning")
def test_duplicates_detected(report_type, regression_data, x_container, y_container):
    """Duplicate rows in the dataset trigger SKD017."""
    X, y = regression_data
    X = np.vstack([X, X[:5]])
    y = np.concatenate([y, y[:5]])
    feature_columns = [str(i) for i in range(X.shape[1])]
    X = convert_container(X, x_container, column_names=feature_columns)
    y = convert_container(y, y_container)
    report = evaluate(
        LinearRegression(), X, y, splitter=0.2 if report_type == "estimator" else 3
    )
    explanation = CheckTrainTestDuplicates().check_function(report)
    assert explanation is not None
    assert "10 row(s)" in explanation
    assert f"{100 * 10 / len(X):.1f}%" in explanation


@pytest.mark.parametrize("report_type", ["estimator", "cross-validation"])
def test_no_duplicates_passes(report_type, regression_data):
    """A dataset with no duplicate rows does not trigger SKD017."""
    X, y = regression_data
    report = evaluate(
        LinearRegression(), X, y, splitter=0.2 if report_type == "estimator" else 3
    )
    assert CheckTrainTestDuplicates().check_function(report) is None


@pytest.mark.parametrize("report_type", ["estimator", "cross-validation"])
def test_duplicates_detected_multi_output(report_type, regression_multioutput_data):
    """Duplicates are detected when the target has several columns."""
    X, y = regression_multioutput_data
    X = np.vstack([X, X[:5]])
    y = np.vstack([y, y[:5]])
    report = evaluate(
        LinearRegression(), X, y, splitter=0.2 if report_type == "estimator" else 3
    )
    explanation = CheckTrainTestDuplicates().check_function(report)
    assert explanation is not None
    assert "10 row(s)" in explanation


def test_not_applicable_when_x_train_is_none(regression_data):
    """SKD017 raises CheckNotApplicable when X_train is unavailable."""
    X, y = regression_data
    n_train = int(0.8 * len(X))
    estimator = LinearRegression().fit(X[:n_train], y[:n_train])
    report = EstimatorReport(estimator, X_test=X[n_train:], y_test=y[n_train:])
    with pytest.raises(CheckNotApplicable, match="Train data is unavailable"):
        CheckTrainTestDuplicates().check_function(report)


@pytest.mark.parametrize("report_type", ["estimator", "cross-validation"])
def test_duplicates_with_nan_are_detected(report_type, regression_data):
    """Duplicate rows containing NaN still count as duplicates."""
    X, y = regression_data
    feature_columns = [str(i) for i in range(X.shape[1])]
    X = convert_container(X, "pandas", column_names=feature_columns)
    X.iloc[0, 0] = np.nan
    X = pd.concat([X, X.iloc[:1]], ignore_index=True)
    y = np.concatenate([y, y[:1]])
    report = evaluate(
        HistGradientBoostingRegressor(),
        X,
        y,
        splitter=0.2 if report_type == "estimator" else 3,
    )
    explanation = CheckTrainTestDuplicates().check_function(report)
    assert explanation is not None
    assert "2 row(s)" in explanation


@pytest.mark.parametrize("report_type", ["estimator", "cross-validation"])
def test_identical_features_different_target_not_counted(report_type, regression_data):
    """Rows sharing features but not target are not counted as duplicates."""
    X, y = regression_data
    X = np.vstack([X, X[:1]])
    y = np.concatenate([y, y[:1] + 1])
    report = evaluate(
        LinearRegression(), X, y, splitter=0.2 if report_type == "estimator" else 3
    )
    assert CheckTrainTestDuplicates().check_function(report) is None


@pytest.mark.parametrize("report_type", ["estimator", "cross-validation"])
def test_not_applicable_when_rows_cannot_be_compared(report_type):
    """Uncomparable (list-valued) cells degrade to CheckNotApplicable."""
    # The transformer drops the list column so the estimator can fit, while the
    # report still stores the raw column that cannot be de-duplicated.
    pipe = make_pipeline(
        ColumnTransformer([("num", "passthrough", ["b"])], remainder="drop"),
        LogisticRegression(),
    )
    X = pd.DataFrame(
        {
            "a": [[1, 2], [3, 4], [5, 6], [7, 8], [9, 10], [11, 12]],
            "b": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        }
    )
    y = np.array([0, 1, 0, 1, 0, 1])
    report = evaluate(pipe, X, y, splitter=0.2 if report_type == "estimator" else 3)
    with pytest.raises(CheckNotApplicable, match="Could not compare rows"):
        CheckTrainTestDuplicates().check_function(report)


@pytest.mark.parametrize("report_type", ["estimator", "cross-validation"])
def test_target_name_collides_with_feature(report_type, regression_data):
    """A target named like a feature column does not break the duplicate check."""
    X, _ = regression_data
    feature_columns = [str(i) for i in range(X.shape[1])]
    X = convert_container(X, "pandas", column_names=feature_columns)
    y = pd.Series(X["0"].to_numpy(), name="0")
    report = evaluate(
        LinearRegression(), X, y, splitter=0.2 if report_type == "estimator" else 3
    )
    assert CheckTrainTestDuplicates().check_function(report) is None

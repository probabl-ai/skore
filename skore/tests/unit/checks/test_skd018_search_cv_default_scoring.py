import pytest
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import log_loss, make_scorer
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from skore import evaluate
from skore._checks.skd018_search_cv_default_scoring import (
    CheckSearchCVDefaultScoring,
)
from skore._checks.utils import CheckNotApplicable


@pytest.mark.parametrize("report_type", ["estimator", "cross-validation"])
@pytest.mark.parametrize(
    "data_fixture",
    ["binary_classification_data", "multiclass_classification_data"],
)
def test_raises_for_default_scoring_in_classification(
    report_type, data_fixture, request
):
    """SKD018 flags when a classification BaseSearchCV uses default scoring=None."""
    X, y = request.getfixturevalue(data_fixture)
    search = GridSearchCV(
        DummyClassifier(),
        param_grid={"strategy": ["prior", "stratified"]},
        cv=2,
    )
    report = evaluate(
        search,
        X,
        y,
        splitter=0.2 if report_type == "estimator" else 3,
    )
    explanation = CheckSearchCVDefaultScoring().check_function(report)
    assert explanation is not None
    assert "GridSearchCV" in explanation
    assert "scoring=None" in explanation
    assert "proper scoring rule" in explanation
    assert "business-driven metric" in explanation


@pytest.mark.parametrize(
    "search",
    [
        GridSearchCV(
            DummyClassifier(),
            param_grid={"strategy": ["prior", "stratified"]},
            cv=2,
        ),
        RandomizedSearchCV(
            DummyClassifier(),
            param_distributions={"strategy": ["prior", "stratified"]},
            n_iter=2,
            cv=2,
            random_state=0,
        ),
        GridSearchCV(
            Pipeline([("scaler", StandardScaler()), ("clf", DummyClassifier())]),
            param_grid={"clf__strategy": ["prior", "stratified"]},
            cv=2,
        ),
    ],
)
def test_raises_for_search_variants_and_prefit(binary_classification_data, search):
    """SKD018 flags GridSearchCV, RandomizedSearchCV, pipelines, and prefit reports."""
    X, y = binary_classification_data
    search.fit(X, y)
    report = evaluate(search, X, y, splitter="prefit")
    explanation = CheckSearchCVDefaultScoring().check_function(report)
    assert explanation is not None
    assert type(search).__name__ in explanation


@pytest.mark.parametrize("report_type", ["estimator", "cross-validation"])
@pytest.mark.parametrize(
    "scoring, refit",
    [
        ("neg_log_loss", True),
        ("roc_auc", True),
        (
            make_scorer(
                log_loss, greater_is_better=False, response_method="predict_proba"
            ),
            True,
        ),
        (["roc_auc", "neg_log_loss"], "neg_log_loss"),
        ({"auc": "roc_auc", "loss": "neg_log_loss"}, "loss"),
    ],
)
def test_passes_when_explicit_scoring_is_provided(
    report_type, scoring, refit, binary_classification_data
):
    """SKD018 passes when scoring is explicitly set (string, callable, list, dict)."""
    X, y = binary_classification_data
    search = GridSearchCV(
        DummyClassifier(),
        param_grid={"strategy": ["prior", "stratified"]},
        scoring=scoring,
        refit=refit,
        cv=2,
    )
    report = evaluate(
        search,
        X,
        y,
        splitter=0.2 if report_type == "estimator" else 3,
    )
    assert CheckSearchCVDefaultScoring().check_function(report) is None


@pytest.mark.parametrize("report_type", ["estimator", "cross-validation"])
def test_not_applicable_for_plain_estimator(report_type, binary_classification_data):
    """SKD018 raises CheckNotApplicable when the estimator is not a BaseSearchCV."""
    X, y = binary_classification_data
    report = evaluate(
        LogisticRegression(),
        X,
        y,
        splitter=0.2 if report_type == "estimator" else 3,
    )
    with pytest.raises(CheckNotApplicable, match="not a BaseSearchCV"):
        CheckSearchCVDefaultScoring().check_function(report)


@pytest.mark.parametrize("report_type", ["estimator", "cross-validation"])
@pytest.mark.parametrize(
    "data_fixture",
    ["regression_data", "regression_multioutput_data"],
)
def test_not_applicable_for_regression(report_type, data_fixture, request):
    """SKD018 raises CheckNotApplicable for regression tasks."""
    X, y = request.getfixturevalue(data_fixture)
    search = GridSearchCV(
        DummyRegressor(),
        param_grid={"strategy": ["mean", "median"]},
        cv=2,
    )
    report = evaluate(
        search,
        X,
        y,
        splitter=0.2 if report_type == "estimator" else 3,
    )
    with pytest.raises(CheckNotApplicable, match="ML task is not classification"):
        CheckSearchCVDefaultScoring().check_function(report)


def test_not_applicable_for_plain_regression_estimator(regression_data):
    """Plain regression estimators also raise CheckNotApplicable."""
    X, y = regression_data
    report = evaluate(Ridge(), X, y, splitter=0.2)
    with pytest.raises(CheckNotApplicable, match="not a BaseSearchCV"):
        CheckSearchCVDefaultScoring().check_function(report)

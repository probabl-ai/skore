"""Check whether a classification search uses default scoring (SKD018)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from sklearn.model_selection._search import BaseSearchCV

from skore._checks.base import Check
from skore._checks.utils import CheckNotApplicable, cast_report, get_fitted_estimator

if TYPE_CHECKING:
    from skore._reports.base import _BaseReport


class CheckSearchCVDefaultScoring(Check):
    """Check whether a classification search uses default scoring (SKD018).

    For :class:`~sklearn.model_selection.BaseSearchCV` estimators on classification
    tasks, flags when ``scoring=None``, which falls back to the estimator's default
    ``score`` method (typically accuracy).
    """

    code = "SKD018"
    title = "Default scoring in hyperparameter search"
    report_types = ["estimator", "cross-validation"]
    docs_url = "skd018-search-cv-default-scoring"
    severity = "issue"

    def check_function(self, report: _BaseReport) -> str | None:
        """Detect when a classification BaseSearchCV relies on default scoring."""
        report = cast_report(report)
        estimator = get_fitted_estimator(report)
        if not isinstance(estimator, BaseSearchCV):
            raise CheckNotApplicable(
                "Estimator is not a BaseSearchCV instance. "
                f"Got {type(estimator).__name__}."
            )
        if "classification" not in report.ml_task:
            raise CheckNotApplicable(
                f"ML task is not classification. Got {report.ml_task}."
            )

        if estimator.scoring is None:
            return (
                f"{type(estimator).__name__} uses the default scoring "
                "(`scoring=None`), which relies on the estimator's default `score` "
                "method (typically accuracy) to select hyperparameters. Accuracy "
                "ignores predicted probabilities and can be misleading, especially "
                "with imbalanced classes or asymmetric error costs. Consider passing "
                "`scoring` explicitly using a proper scoring rule (e.g. "
                "`'neg_log_loss'` or `'neg_brier_score'`), a ranking metric (e.g. "
                "`'roc_auc'`), or a business-driven metric if one applies."
            )
        return None

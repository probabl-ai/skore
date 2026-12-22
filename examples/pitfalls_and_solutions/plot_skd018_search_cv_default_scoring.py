"""
.. _example_skd018_search_cv_default_scoring:

SKD018 - Default scoring in hyperparameter search
=================================================

This example walks through what check
:ref:`SKD018 <skd018-search-cv-default-scoring>` catches on a classification
hyperparameter search and how to fix it.

When ``scoring=None`` (the default), :class:`~sklearn.model_selection.GridSearchCV`
and :class:`~sklearn.model_selection.RandomizedSearchCV` rank candidates using the
estimator's ``score`` method, which defaults to **accuracy** for scikit-learn
classifiers. Accuracy only inspects hard class predictions at a fixed 0.5
cut-off: it ignores probability calibration and ranking quality, and under class
imbalance two candidates with nearly identical accuracy can differ markedly on
log-loss, Brier score, or ROC AUC.

Mitigations from the :ref:`automated_checks` user guide:

- pass ``scoring`` explicitly using a **proper scoring rule** (such as
  ``"neg_log_loss"`` or ``"neg_brier_score"``),
- a **ranking metric** (such as ``"roc_auc"`` or ``"average_precision"``),
- or a **business-driven metric** built with
  :func:`~sklearn.metrics.make_scorer`.

Below, we tune a :class:`~sklearn.ensemble.HistGradientBoostingClassifier` wrapped
in :func:`~skrub.tabular_pipeline` on an imbalanced binary target derived from the
Covertype dataset (forest type 5 vs type 2).
"""

# %%
# Load an imbalanced binary classification dataset
# ================================================
#
# Covertype types 2 (majority) and 5 (minority, ~3.3 % prevalence) give a natural
# rare-event classification task. We take a 6,000-row stratified subsample so the
# hyperparameter grids execute quickly while keeping enough minority examples in
# every fold.

from sklearn.datasets import fetch_covtype
from sklearn.model_selection import train_test_split

df = fetch_covtype(as_frame=True).frame
pair = df.query("Cover_Type.isin([2, 5])")
X_full = pair.drop(columns=["Cover_Type"])
y_full = (pair["Cover_Type"] == 5).astype(int).rename("is_type_5")

X, _, y, _ = train_test_split(
    X_full,
    y_full,
    train_size=6_000,
    stratify=y_full,
    random_state=42,
)

y.value_counts(normalize=True).round(4)

# %%
# Shared pipeline and hyperparameter grid
# =======================================
#
# We search over learning rate and tree depth—the two main complexity knobs so
# :ref:`SKD015 <skd015-hyperparameters-worth-tuning>` stays satisfied—and keep a
# single outer stratified hold-out split via :class:`~skore.TrainTestSplit`.

from sklearn.ensemble import HistGradientBoostingClassifier
from skore import TrainTestSplit
from skrub import tabular_pipeline

splitter = TrainTestSplit(test_size=0.2, random_state=42, stratify=y)

base_pipeline = tabular_pipeline(
    HistGradientBoostingClassifier(max_iter=150, random_state=42)
)

param_grid = {
    "histgradientboostingclassifier__learning_rate": [0.02, 0.05, 0.1, 0.3],
    "histgradientboostingclassifier__max_depth": [2, 4, 8, None],
}

# %%
# Trigger SKD018 - search with default ``scoring=None``
# =====================================================
#
# Leaving ``scoring`` unset causes :class:`~sklearn.model_selection.GridSearchCV`
# to pick ``best_params_`` by mean validation accuracy. Because ~96.7 % of rows
# belong to the majority class, overconfident or poorly calibrated candidates can
# tie or win on accuracy at the 0.5 threshold while hurting probability estimates.

from sklearn.model_selection import GridSearchCV
from skore import evaluate

search_default = GridSearchCV(
    base_pipeline,
    param_grid=param_grid,
    cv=3,
    n_jobs=4,
)

report_default = evaluate(
    search_default,
    X=X,
    y=y,
    pos_label=1,
    splitter=splitter,
)

# %%
# ``SKD018`` appears in the Issues tab because ``GridSearchCV`` used
# ``scoring=None`` on a classification task. (We mute ``SKD008`` to skip
# unrelated soil one-hot correlation noise in Covertype.)

report_default.checks.summarize(fast_mode=True, ignore=["SKD008"])

# %%
report_default.estimator_.best_params_

# %%
# Fix 1 - pass a proper scoring rule (``neg_log_loss``)
# =====================================================
#
# Setting ``scoring="neg_log_loss"`` selects hyperparameters that produce
# well-calibrated predicted probabilities across all probability levels rather
# than optimizing hard labels at 0.5.

search_log_loss = GridSearchCV(
    base_pipeline,
    param_grid=param_grid,
    scoring="neg_log_loss",
    cv=3,
    n_jobs=4,
)

report_log_loss = evaluate(
    search_log_loss,
    X=X,
    y=y,
    pos_label=1,
    splitter=splitter,
)

# %%
# ``SKD018`` moves to the Passed tab now that an explicit scoring criterion was
# configured.

report_log_loss.checks.summarize(fast_mode=True, ignore=["SKD008"])

# %%
report_log_loss.estimator_.best_params_

# %%
# Fix 2 - pass a business-driven cost scorer
# ==========================================
#
# When domain costs are known—for example, missing a minority type-5 stand costs
# 10 times more than a false alarm—you can encode that objective directly with
# :func:`~sklearn.metrics.make_scorer` and let the search optimize expected cost.

from sklearn.metrics import confusion_matrix, make_scorer


def expected_misclassification_cost(y_true, y_pred, fn_cost=10.0, fp_cost=1.0):
    """Compute average per-sample misclassification cost."""
    _, fp, fn, _ = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return (fn_cost * fn + fp_cost * fp) / len(y_true)


cost_scorer = make_scorer(expected_misclassification_cost, greater_is_better=False)

search_business = GridSearchCV(
    base_pipeline,
    param_grid=param_grid,
    scoring=cost_scorer,
    cv=3,
    n_jobs=4,
)

report_business = evaluate(
    search_business,
    X=X,
    y=y,
    pos_label=1,
    splitter=splitter,
)

report_business.checks.summarize(fast_mode=True, ignore=["SKD008"])

# %%
# Compare selected models on hold-out metrics
# ===========================================
#
# Comparing the default accuracy-selected search against the log-loss and
# cost-driven searches highlights why choosing ``scoring`` explicitly matters:
# accuracy stays nearly flat across candidates, whereas log-loss, Brier score,
# and ROC AUC reflect probability and ranking quality.

from skore import compare

comparison = compare(
    {
        "default_accuracy": report_default,
        "neg_log_loss": report_log_loss,
        "business_cost": report_business,
    }
)
comparison.metrics.summarize(
    metric=["accuracy", "roc_auc", "log_loss", "brier_score"],
    data_source="test",
).frame()

# %%
# Conclusion
# ==========
#
# ``SKD018`` flags classification hyperparameter searches left at
# ``scoring=None``. Always pass an explicit ``scoring`` argument aligned with how
# predictions will be used: a proper scoring rule like ``"neg_log_loss"`` or
# ``"neg_brier_score"`` when probability quality matters, a ranking metric like
# ``"roc_auc"`` when ordering matters, or a custom business scorer when error
# costs are known.

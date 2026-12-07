"""
.. _example_skd017_train_test_duplicates:

SKD017 - Duplicate rows across train and test
=============================================

This example shows what check :ref:`SKD017 <skd017-train-test-duplicates>`
catches and how to fix it.

When a row appears more than once in the dataset, a random train/test split can
send identical copies to both sides. The model is then graded on rows it already
saw during training, so the test score looks better than it really is: this is a
form of *data leakage*. SKD017 detects it by counting, in the full dataset before
splitting, how many rows are exact duplicates of another row.

Mitigations from the :ref:`automated_checks` user guide, shown below:

- if the duplicates are **not legitimate**, de-duplicate before splitting;
- if they **are legitimate**, either group identical rows so they stay on the
  same side of the split, or de-duplicate and use sample weights to keep track
  of the repeated rows.
"""

# %%
# Build a dataset with duplicate rows
# ===================================
#
# We use the California housing dataset: 20,640 census blocks described by
# income, house age, and location, where the target is the median house value.
# It has no duplicate rows on its own, so to demonstrate the pitfall we append
# a same-sized sample drawn with replacement.

import pandas as pd
from sklearn.datasets import fetch_california_housing

df = fetch_california_housing(as_frame=True).frame
df = pd.concat([df, df.sample(frac=1, replace=True, random_state=0)], ignore_index=True)
X, y = df.drop(columns="MedHouseVal"), df["MedHouseVal"]

print(
    f"{df.duplicated(keep=False).mean():.1%} of the rows are duplicates of another row."
)

# %%
# Trigger SKD017 - split without de-duplication
# =============================================
#
# We fit a random forest with a plain 5-fold split. Because of the duplicates,
# the same blocks land on both sides of the split.

from sklearn.ensemble import RandomForestRegressor
from skore import evaluate

forest = RandomForestRegressor(random_state=0)

report = evaluate(forest, X=X, y=y, splitter=5)
report

# %%
# Because of the duplication, these test scores must be too optimistic. Below,
# we will see what a more honest evaluation looks like.
#
# SKD017 reports how many rows are duplicates of another row in the full
# dataset.

report.checks.summarize()

# %%
# Fix 1 - de-duplicate before splitting
# =====================================
#
# If the duplicates are not legitimate, drop them so every row is unique, then
# evaluate again. The folds are shuffled: this table is stored in census order,
# so an unshuffled split would score a slice of the state rather than a sample
# of blocks.

unique = df.drop_duplicates()

print(f"Rows before de-duplication: {len(df)}")
print(f"Rows after de-duplication:  {len(unique)}")

from sklearn.model_selection import KFold

report_unique = evaluate(
    forest,
    X=unique.drop(columns="MedHouseVal"),
    y=unique["MedHouseVal"],
    splitter=KFold(5, shuffle=True, random_state=0),
)
report_unique

# %%
# The new test score is lower and more honest: it is computed on blocks the
# forest has never seen.
#
# SKD017 is gone: there are no more duplicate rows to leak across the split.

report_unique.checks.summarize()

# %%
# Fix 2 - keep duplicates but group them
# ======================================
#
# To keep legitimate duplicates, every copy of a row has to fall in the same
# fold. This splitter hashes each row, target included, and delegates to
# :class:`~sklearn.model_selection.GroupKFold`.

import numpy as np
from sklearn.model_selection import GroupKFold


class DuplicateGroupKFold(GroupKFold):
    """5-fold split that keeps identical rows in the same fold."""

    def split(self, X, y, groups=None):
        rows = pd.concat(
            [X, pd.Series(np.asarray(y), index=X.index, name="__target__")], axis=1
        )
        return super().split(X, y, pd.util.hash_pandas_object(rows, index=False))


report_grouped = evaluate(forest, X=X, y=y, splitter=DuplicateGroupKFold(5))
report_grouped

# %%
# Identical rows stay in the same fold, so the leak is gone and the test score
# drops. The forest is no longer graded on blocks it memorized.
#
# SKD017 still flags the duplicates, since they really are in the dataset.

report_grouped.checks.summarize()

# %%
# Fix 3 - de-duplicate and use sample weights
# ===========================================
#
# Another option for legitimate duplicates is to collapse identical rows into a
# single row and weight it by how many times it occurred. The forest sees each
# distinct block once, with a weight that preserves its importance, and no row
# can leak across the split.

weighted = df.value_counts(dropna=False).reset_index(name="weight")

print(
    f"Distinct rows: {len(weighted)}  "
    f"(weight min {weighted['weight'].min()}, max {weighted['weight'].max()})"
)

# %%
# A skrub learner passes the weight into ``fit`` and lets
# :func:`~skore.evaluate` do the split. The weight stays in the table marked as
# ``X`` so each fold subsets it with the rows, then it is forwarded as
# ``sample_weight`` and dropped from the features.

import skrub

data = skrub.var("data")
features = data.drop(columns=["MedHouseVal"]).skb.mark_as_X()
target = data["MedHouseVal"].skb.mark_as_y()
learner = (
    features.drop(columns=["weight"])
    .skb.apply(
        forest,
        y=target,
        fit_kwargs={"sample_weight": features["weight"]},
    )
    .skb.make_learner()
)

report_weighted = evaluate(learner, data={"data": weighted}, splitter=5)
report_weighted

# %%
# Conclusion
# ==========
#
# SKD017 flags duplicate rows before they can leak across a train/test split and
# inflate your scores. If the duplicates are not legitimate, remove them before
# splitting. If they are legitimate, either group identical rows so they never
# split apart, or de-duplicate and carry their count as a sample weight.

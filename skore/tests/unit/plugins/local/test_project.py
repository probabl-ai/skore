import shutil
from pathlib import Path

import pandas as pd
import pytest
import skrub
from pytest import fixture
from sklearn.datasets import make_classification, make_regression
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split

import skore
from skore import Check, CrossValidationReport, EstimatorReport, evaluate
from skore._checks import _BUILTIN_CHECKS
from skore._plugins.local import Project


@fixture(autouse=True)
def delenv_workspace(monkeypatch):
    monkeypatch.delenv("SKORE_WORKSPACE", raising=False)


@fixture(scope="module")
def regression() -> EstimatorReport:
    X, y = make_regression(random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    return EstimatorReport(
        Ridge(random_state=42),
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
    )


@fixture(scope="module")
def regression_dummy(regression) -> EstimatorReport:
    return EstimatorReport(
        DummyRegressor(),
        X_train=regression.X_train,
        y_train=regression.y_train,
        X_test=regression.X_test,
        y_test=regression.y_test,
    )


@fixture(scope="module")
def cv_regression() -> CrossValidationReport:
    X, y = make_regression(random_state=42)

    return CrossValidationReport(Ridge(random_state=42), X, y)


@fixture(scope="module")
def binary_classification() -> EstimatorReport:
    X, y = make_classification(random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    return EstimatorReport(
        RandomForestClassifier(random_state=42),
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
    )


@fixture(scope="module")
def cv_binary_classification() -> CrossValidationReport:
    X, y = make_classification(random_state=42, n_samples=10)

    return CrossValidationReport(
        RandomForestClassifier(random_state=42), X, y, splitter=2
    )


def test_init_delete(tmp_path):
    project = Project(name="regression", workspace=tmp_path)
    Project(name="regression_1", workspace=tmp_path)
    assert (tmp_path / "projects" / "regression").exists()
    project.delete(name="regression", workspace=tmp_path)
    assert not (tmp_path / "projects" / "regression").exists()
    assert (tmp_path / "projects" / "regression_1").exists()


def test_put_get_summarize(tmp_path, regression, regression_dummy, cv_regression):
    project = Project(name="regression", workspace=tmp_path)
    regression.checks.summarize()
    project.put("ridge", regression)
    project.put("dummy", regression_dummy)
    project.put("cv", cv_regression)
    fetched_regression = project.get(str(regression.id))
    fetched_dummy = project.get(regression_dummy.id)
    fetched_cv = project.get(cv_regression.id)
    assert ("report", "test", "predict", None) in fetched_regression._cache
    assert (
        "metrics",
        "test",
        "r2",
        ("mapping", (("multioutput", "raw_values"),)),
    ) in fetched_regression._cache
    assert fetched_regression.metrics.get("r2") == regression.metrics.get("r2")
    assert (fetched_regression.X_train == regression.X_train).all()
    assert len(fetched_regression._check_results_cache) > 0
    assert len(fetched_dummy._check_results_cache) == 0
    assert fetched_dummy.metrics.get("r2") == regression_dummy.metrics.get("r2")
    pd.testing.assert_frame_equal(
        fetched_cv.metrics.summarize().frame(),
        cv_regression.metrics.summarize().frame(),
    )
    summary = project.summarize()
    assert len(summary) == 3
    assert {item["report_id"] for item in summary} == {
        str(regression.id),
        str(regression_dummy.id),
        str(cv_regression.id),
    }
    assert Path(next(iter(summary))["local_path"]).is_relative_to(tmp_path)


@pytest.mark.parametrize("estimator_type", ["sklearn", "skrub"])
def test_put_get_prefit_report(tmp_path, estimator_type):
    """Non-regression test for https://github.com/probabl-ai/skore/issues/3346."""
    X, y = make_classification(random_state=42)
    if estimator_type == "sklearn":
        estimator = RandomForestClassifier(random_state=42).fit(X, y)
        report = evaluate(estimator, X, y, splitter="prefit")
    else:
        learner = (
            skrub.X()
            .skb.apply(RandomForestClassifier(random_state=42), y=skrub.y())
            .skb.make_learner()
            .fit({"X": X, "y": y})
        )
        report = evaluate(learner, data={"X": X, "y": y}, splitter="prefit")

    project = Project(name="prefit", workspace=tmp_path)
    project.put("prefit", report)

    fetched = project.get(str(report.id))

    assert fetched.X_train is None
    assert fetched.metrics.accuracy() == report.metrics.accuracy()


def test_get_uses_last_summary_entry_for_duplicate_id(tmp_path, monkeypatch):
    project = Project(name="regression", workspace=tmp_path)
    reports_path = project.path / "reports"
    first = reports_path / "2026-01-01__id_shared__estimator__first"
    last = reports_path / "2026-01-01__id_shared__estimator__last"
    first.mkdir()
    last.mkdir()
    monkeypatch.setattr(
        skore._plugins.local.project,
        "read_report",
        lambda path: Path(path).name,
    )

    assert project.get("shared") == last.name


def test_permutation_importances(tmp_path, regression_dummy):
    project = Project(name="regression", workspace=tmp_path)
    importances = regression_dummy.inspection.permutation_importance().frame()
    project.put("regression", regression_dummy)
    fetched = project.get(regression_dummy.id)
    assert any(
        k[:3] == ("inspection", "test", "permutation_importance")
        for k in fetched._cache
    )
    pd.testing.assert_frame_equal(
        fetched.inspection.permutation_importance().frame(), importances
    )


class _CustomCheck(Check):
    code = "TST001"
    title = "Custom check"
    report_types = ["estimator", "cross-validation"]
    severity = "issue"

    def check_function(self, report):
        return None


@pytest.mark.parametrize("report_name", ["regression_dummy", "cv_regression"])
def test_put_get_keeps_checks_registry(tmp_path, request, report_name):
    """Non-regression test for https://github.com/probabl-ai/skore/issues/2956."""
    report = request.getfixturevalue(report_name)
    original = list(report._checks_registry)
    report.checks.remove("SKD001")
    report.checks.add([_CustomCheck()])
    try:
        project = Project(name="checks", workspace=tmp_path)
        project.put("checks", report)
        fetched = project.get(str(report.id))
        codes = [check.code for check in fetched._checks_registry]
        assert codes == [check.code for check in report._checks_registry]
        assert "SKD001" not in codes
        assert "TST001" in codes
    finally:
        report._checks_registry = original


def test_get_legacy_report_without_checks_registry(tmp_path, regression_dummy):
    project = Project(name="legacy", workspace=tmp_path)
    path = project.put("legacy", regression_dummy)
    (path / "checks" / "registry.pickle").unlink(missing_ok=True)

    fetched = project.get(str(regression_dummy.id))

    assert fetched._checks_registry == list(_BUILTIN_CHECKS)


def test_init_with_envar(monkeypatch, tmp_path):
    monkeypatch.setenv("SKORE_WORKSPACE", str(tmp_path))
    project = Project("<project>")
    assert project.name == "_project_"
    assert project.path == tmp_path / "projects" / "_project_"


@pytest.mark.parametrize("type", [str, Path])
def test_init_with_workspace(tmp_path, type):
    project = Project("<project>", workspace=type(tmp_path))
    assert project.path == tmp_path / "projects" / "_project_"


def test_find_workspace(tmp_path, monkeypatch):
    """Check the priority order of workspace lookup"""
    env = tmp_path / "env"
    local = tmp_path / "repo"
    pwd = local / "a" / "b"

    pwd.mkdir(parents=True)
    monkeypatch.chdir(pwd)

    # When there is no local workspace and no env variable, use pwd
    assert Project("regression").path == pwd / "skore" / "projects" / "regression"
    shutil.rmtree(pwd / "skore")

    # Create a local workspace in a parent directory of pwd
    Project("abc", workspace=local / "skore")

    # When there is a workspace in a parent of the current directory, prefer
    # that to the global one
    assert Project("regression").path == local / "skore" / "projects" / "regression"
    shutil.rmtree(local / "skore")

    monkeypatch.setattr(skore._plugins.local.project, "git_repo_root", lambda: local)
    # When we are in a git repo, create the workspace at the root of the repo
    # if no skore dir found
    assert Project("regression").path == local / "skore" / "projects" / "regression"

    monkeypatch.setenv("SKORE_WORKSPACE", str(env))

    # When the env variable is set, prefer that to any auto-discovered workspace
    assert Project("regression").path == env / "projects" / "regression"

    # When an explicit workspace parameter is passed, prefer that to the env variable
    assert (
        Project("regression", workspace=tmp_path / "other_dir").path
        == tmp_path / "other_dir" / "projects" / "regression"
    )


def test_get_missing(tmp_path):
    p = Project("regression", workspace=tmp_path)
    with pytest.raises(KeyError, match="17"):
        p.get(17)


def test_project_with_broken_report(tmp_path, regression_dummy):
    project = Project("regression", workspace=tmp_path)
    project.put("dummy", regression_dummy)
    project.put("dummy_1", regression_dummy)
    bad_report = next(iter((project.path / "reports").glob("*estimator__dummy_1")))
    shutil.rmtree(str(bad_report))
    bad_report.mkdir()
    with pytest.warns(match="Failed to load report"):
        assert len(project.summarize()) == 1


def test_workspace_exists(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "skore").mkdir()
    (tmp_path / "skore" / "readme").touch()
    with pytest.raises(FileExistsError, match=f".*{tmp_path.name}"):
        Project("regression")
    Project("regression", workspace=tmp_path / "skore_workspace")

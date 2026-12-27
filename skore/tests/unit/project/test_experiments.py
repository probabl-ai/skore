"""Lifecycle, conflicts, and local storage of project experiments."""

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import mkstemp

import pytest
from sklearn.datasets import make_regression
from sklearn.linear_model import Ridge

from skore import Check, Project, evaluate
from skore._exceptions import JournalConflictError
from skore._project import experiments
from skore.agent import create_experiment


def _project(tmp_path: Path) -> Project:
    return Project(name="experiments", mode="local", workspace=tmp_path)


def _data():
    return make_regression(n_samples=20, n_features=3, random_state=0)


def test_lifecycle(tmp_path):
    """A record moves from aside through backlog and running to history."""
    project = _project(tmp_path)
    experiment = create_experiment(project, " encoding ", " Does encoding help? ")
    assert experiment.name == "encoding"
    assert experiment.question == "Does encoding help?"
    assert experiment.status == "aside"
    assert experiment.version == 1
    assert experiment.notes is None

    noted = experiment.update_notes("try it")
    assert noted.notes == "try it"
    assert noted.version == 2

    discarded = noted.decide("discarded")
    with pytest.raises(ValueError):
        discarded.update_notes("frozen")
    restored = discarded.decide("aside")
    assert restored.status == "aside"

    backlog = restored.promote()
    assert backlog.status == "backlog"
    assert backlog.notes == "try it"
    running = backlog.start()
    released = running.release()
    assert released.status == "backlog"

    running = released.start().update_notes("try it twice")
    assert running.status == "running"
    assert running.notes == "try it twice"

    X, y = _data()
    report = running.run(Ridge(random_state=0), X, y)
    finished = project.experiments.get(experiment.id)
    assert finished.status == "history"
    assert finished.notes == "try it twice"
    assert report.id == experiment.id
    assert project.get(experiment.id).id == experiment.id

    documented = finished.update_notes("try it twice\n\nHeadline: worked")
    assert documented.status == "history"
    assert documented.notes == "try it twice\n\nHeadline: worked"
    assert documented.version == finished.version + 1
    with pytest.raises(JournalConflictError):
        finished.update_notes("stale write")
    assert (
        project.experiments.get(experiment.id).notes
        == "try it twice\n\nHeadline: worked"
    )
    assert project.experiments.get(experiment.id).version == documented.version
    with pytest.raises(ValueError):
        documented.run(Ridge(), X, y)


def test_run_from_backlog_and_abandon(tmp_path):
    """run() starts a backlog record, and abandon freezes the notes."""
    project = _project(tmp_path)
    experiment = create_experiment(
        project,
        "mean",
        "What does the mean predict?",
        status="backlog",
        notes="fit a ridge model",
        source_id="report-1",
        check_code="LowScore",
    )
    assert experiment.status == "backlog"
    assert experiment.source_id == "report-1"
    assert experiment.check_code == "LowScore"

    X, y = _data()
    report = experiment.run(Ridge(random_state=0), X, y)
    finished = project.experiments.get(experiment.id)
    assert finished.status == "history"
    assert report.id == experiment.id

    other = create_experiment(project, "other", "Another question?", status="backlog")
    abandoned = other.start().abandon(" the split leaked ")
    assert abandoned.status == "abandoned"
    assert abandoned.abandon_reason == "the split leaked"
    with pytest.raises(ValueError):
        abandoned.update_notes("too late")
    with pytest.raises(ValueError):
        abandoned.release()


def test_forbidden_transitions(tmp_path):
    """A fresh handle cannot make a transition its status forbids."""
    project = _project(tmp_path)
    aside = create_experiment(project, "name", "question")
    with pytest.raises(ValueError):
        aside.start()
    with pytest.raises(ValueError):
        aside.release()
    with pytest.raises(ValueError):
        aside.abandon("nope")
    with pytest.raises(ValueError):
        aside.decide("backlog")
    X, y = _data()
    with pytest.raises(ValueError):
        aside.run(Ridge(), X, y)

    backlog = aside.promote()
    with pytest.raises(ValueError):
        backlog.decide("discarded")
    running = backlog.start()
    with pytest.raises(ValueError):
        running.promote()
    with pytest.raises(ValueError):
        running.decide("aside")


def test_same_target_decide_and_promote_do_not_write(tmp_path):
    """Deciding or promoting to the current status does not write."""
    project = _project(tmp_path)
    experiment = create_experiment(project, "name", "question", notes="first")
    other = project.experiments.get(experiment.id)

    discarded = experiment.decide("discarded")
    again = other.decide("discarded")
    assert again.status == "discarded"
    assert again.version == discarded.version

    aside = again.decide("aside")
    stale = project.experiments.get(experiment.id)
    promoted = aside.promote(notes="kept")
    ignored = stale.promote(notes="ignored")
    assert ignored.status == "backlog"
    assert ignored.notes == "kept"
    assert ignored.version == promoted.version


def test_start_on_a_running_record_conflicts(tmp_path):
    """A second start conflicts and leaves the running record unchanged."""
    project = _project(tmp_path)
    experiment = create_experiment(project, "name", "question", status="backlog")
    other = project.experiments.get(experiment.id)
    running = experiment.start()

    with pytest.raises(JournalConflictError):
        other.start()

    stored = project.experiments.get(experiment.id)
    assert stored.status == "running"
    assert stored.version == running.version
    with pytest.raises(JournalConflictError):
        running.start()


def test_stale_run_stores_no_second_report(tmp_path):
    """A second run from the handle that already finished stores no report."""
    project = _project(tmp_path)
    experiment = create_experiment(project, "name", "question", status="backlog")
    running = experiment.start()
    X, y = _data()
    running.run(Ridge(random_state=0), X, y)

    with pytest.raises(JournalConflictError):
        running.run(Ridge(random_state=1), X, y)

    assert project.experiments.get(experiment.id).status == "history"
    assert len(project.summarize().frame()) == 1
    assert project.get(experiment.id).estimator_.random_state == 0


def test_stale_notes_and_promote_conflict(tmp_path):
    """A write from a stale handle conflicts with the stored record."""
    project = _project(tmp_path)
    experiment = create_experiment(project, "name", "question")
    other = project.experiments.get(experiment.id)
    noted = experiment.update_notes("one")

    with pytest.raises(JournalConflictError):
        other.update_notes("two")

    assert project.experiments.get(experiment.id).notes == "one"
    assert project.experiments.get(experiment.id).version == noted.version

    readable = project.experiments.get(experiment.id)
    noted.decide("discarded")
    with pytest.raises(JournalConflictError):
        readable.promote()
    assert project.experiments.get(experiment.id).status == "discarded"


def test_duplicate_name_and_check_raise(tmp_path):
    """A repeated name or source and check conflicts with the stored record."""
    project = _project(tmp_path)
    create_experiment(
        project,
        "name",
        "question",
        source_id="report-1",
        check_code="LowScore",
    )

    with pytest.raises(JournalConflictError):
        create_experiment(project, "name", "another question")

    with pytest.raises(JournalConflictError):
        create_experiment(
            project,
            "other",
            "from the same check",
            source_id="report-1",
            check_code="LowScore",
        )

    create_experiment(
        project,
        "different-check",
        "another check",
        source_id="report-1",
        check_code="Other",
    )
    create_experiment(project, "no-check", "no check", source_id="report-1")
    create_experiment(project, "also-no-check", "still no check", source_id="report-1")


def test_blank_fields_and_unknown_status(tmp_path):
    """Blank text fields and a non-triage create status are rejected."""
    project = _project(tmp_path)
    with pytest.raises(ValueError):
        create_experiment(project, "  ", "question")
    with pytest.raises(ValueError):
        create_experiment(project, "name", "  ")
    with pytest.raises(ValueError):
        create_experiment(project, "name", "question", notes="  ")
    with pytest.raises(ValueError):
        create_experiment(project, "name", "question", source_id="  ")
    with pytest.raises(ValueError):
        create_experiment(project, "name", "question", check_code="  ")
    with pytest.raises(ValueError):
        create_experiment(project, "name", "question", status="running")

    experiment = create_experiment(project, "name", "question", status="backlog")
    with pytest.raises(ValueError):
        experiment.update_notes("  ")
    with pytest.raises(ValueError):
        experiment.promote(notes="  ")
    running = experiment.start()
    with pytest.raises(ValueError):
        running.abandon("  ")


def test_failed_run_releases_only_a_record_it_started(tmp_path, monkeypatch):
    """A failed run releases the record only when that run started it."""
    real_evaluate = experiments.evaluate
    project = _project(tmp_path)
    backlog = create_experiment(project, "backlog", "question", status="backlog")
    running = create_experiment(
        project, "running", "question", status="backlog"
    ).start()

    def fail(*args, **kwargs):
        raise RuntimeError("evaluate failed")

    monkeypatch.setattr(experiments, "evaluate", fail)
    with pytest.raises(RuntimeError, match="evaluate failed"):
        backlog.run(Ridge(), *_data())
    assert project.experiments.get(backlog.id).status == "backlog"

    with pytest.raises(RuntimeError, match="evaluate failed"):
        running.run(Ridge(), *_data())
    assert project.experiments.get(running.id).status == "running"

    monkeypatch.setattr(
        experiments,
        "evaluate",
        lambda *args, **kwargs: real_evaluate(Ridge(random_state=0), *_data()),
    )

    def fail_put(key, report):
        raise RuntimeError("store failed")

    monkeypatch.setattr(project, "put", fail_put)
    fresh = create_experiment(project, "stored", "question", status="backlog")
    with pytest.raises(RuntimeError, match="store failed"):
        fresh.run(Ridge(), *_data())
    assert project.experiments.get(fresh.id).status == "backlog"

    monkeypatch.setattr(experiments, "evaluate", lambda *args, **kwargs: "nope")
    typed = create_experiment(project, "typed", "question", status="backlog")
    with pytest.raises(TypeError):
        typed.run(Ridge(), *_data())
    assert project.experiments.get(typed.id).status == "backlog"


def test_put_creates_no_experiments(tmp_path):
    """Storing a report does not create an experiment."""
    project = _project(tmp_path)
    project.put("report", evaluate(Ridge(random_state=0), *_data()))
    assert project.experiments.frame().empty
    with pytest.raises(KeyError):
        project.experiments.get("missing")


def test_frame_is_ordered_by_creation_and_reread(tmp_path):
    """The frame lists experiments by creation time, and get rereads a record."""
    project = _project(tmp_path)
    assert list(project.experiments.frame().columns) == [
        "id",
        "name",
        "status",
        "question",
        "notes",
        "source_id",
        "check_code",
        "abandon_reason",
        "version",
        "created_at",
        "updated_at",
    ]
    first = create_experiment(project, "first", "one")
    assert project.experiments.frame().empty is False
    second = create_experiment(project, "second", "two", notes="do it")
    assert project.experiments.frame()["name"].tolist() == ["first", "second"]
    assert project.experiments.get(first.id) == first
    assert project.experiments.get(second.id).created_at >= first.created_at
    for bad_id in ("*", first.id[:8], f"{first.id[:-1]}?", "../missing"):
        with pytest.raises(KeyError):
            project.experiments.get(bad_id)


def test_similar_names_do_not_collide(tmp_path):
    """Names with matching sanitized values or suffixes stay distinct."""
    project = _project(tmp_path)
    slash = create_experiment(project, "a/b", "slash")
    space = create_experiment(project, "a b", "space")
    compound = create_experiment(project, "foo__bar", "compound")
    suffix = create_experiment(project, "bar", "suffix")
    assert project.experiments.get(slash.id).name == "a/b"
    assert project.experiments.get(space.id).name == "a b"
    assert project.experiments.get(compound.id).name == "foo__bar"
    assert project.experiments.get(suffix.id).name == "bar"


def test_concurrent_start(tmp_path):
    """Two concurrent starts of one record produce one success and one conflict."""
    project = _project(tmp_path)
    experiment = create_experiment(project, "name", "question", status="backlog")

    def start():
        try:
            project._update_experiment(
                {**experiment._record, "status": "running"}, on_same_status="conflict"
            )
        except JournalConflictError:
            return "conflict"
        return "ok"

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(start) for _ in range(2)]
        outputs = [future.result() for future in futures]
    assert sorted(outputs) == ["conflict", "ok"]
    stored = project.experiments.get(experiment.id)
    assert stored.status == "running"
    assert stored.version == 2


def test_storage_rejects_a_bad_record(tmp_path):
    """The store rejects a duplicate id, a missing id, and an illegal move."""
    project = _project(tmp_path)
    experiment = create_experiment(project, "name", "question")
    assert experiment.updated_at

    with pytest.raises(JournalConflictError, match="already exists"):
        project._create_experiment(experiment._record)
    with pytest.raises(KeyError):
        project._update_experiment({**experiment._record, "id": "missing"})
    with pytest.raises(ValueError, match="Cannot move"):
        project._update_experiment({**experiment._record, "status": "running"})
    with pytest.raises(ValueError, match="Unknown experiment status"):
        project._update_experiment({**experiment._record, "status": "nope"})

    running = create_experiment(
        project, "running", "question", status="backlog"
    ).start()
    with pytest.raises(ValueError, match="reason"):
        project._update_experiment({**running._record, "status": "abandoned"})


def test_failed_write_removes_the_temporary_file(tmp_path, monkeypatch):
    """A failed write removes its temporary file and leaves the stored record."""
    project = _project(tmp_path)
    experiment = create_experiment(project, "name", "question")
    directory = project._Project__project.path / "experiments"

    def fail_replace(source, destination):
        raise OSError("replace failed")

    monkeypatch.setattr("skore._plugins.local.project.os.replace", fail_replace)
    with pytest.raises(OSError, match="replace failed"):
        experiment.update_notes("next")
    assert list(directory.glob(".*.tmp")) == []
    assert project.experiments.get(experiment.id).notes is None

    def remove_temp(*args, **kwargs):
        descriptor, temporary = mkstemp(*args, **kwargs)
        os.close(descriptor)
        os.unlink(temporary)
        return descriptor, temporary

    monkeypatch.setattr("skore._plugins.local.project.mkstemp", remove_temp)
    with pytest.raises(OSError):
        experiment.update_notes("next")
    assert project.experiments.get(experiment.id).notes is None


class _FastCustomCheck(Check):
    code = "CST001"
    title = "Custom fast check"
    report_types = ["estimator"]
    docs_url = "cst001"
    slow = False

    def __init__(self) -> None:
        self.calls = 0

    def check_function(self, report) -> str | None:
        self.calls += 1
        return "Custom fast finding."


class _SlowCustomCheck(Check):
    code = "CST002"
    title = "Custom slow check"
    report_types = ["estimator"]
    docs_url = "cst002"
    slow = True

    def __init__(self) -> None:
        self.calls = 0

    def check_function(self, report) -> str | None:
        self.calls += 1
        return "Custom slow finding."


class _FailingCheck(Check):
    code = "CSTERR"
    title = "Failing custom check"
    report_types = ["estimator"]
    docs_url = "csterr"

    def check_function(self, report) -> str | None:
        raise RuntimeError("check boom")


def test_run_executes_slow_checks_when_requested(tmp_path):
    """run(run_checks=True) executes slow checks before storing the report."""
    project = _project(tmp_path)
    X, y = _data()

    default_exp = create_experiment(project, "default-run", "q1", status="backlog")
    default_report = default_exp.run(Ridge(random_state=0), X, y)
    assert getattr(default_report, "_check_results_cache", {}) == {}

    checked_exp = create_experiment(project, "checked-run", "q2", status="backlog")
    checked_report = checked_exp.run(Ridge(random_state=0), X, y, run_checks=True)

    slow_codes = {
        check.code
        for check in checked_report._checks_registry
        if check.slow and checked_report._report_type in check.report_types
    }
    assert slow_codes
    assert slow_codes <= set(checked_report._check_results_cache)

    loaded = project.get(checked_exp.id)
    assert slow_codes <= set(loaded._check_results_cache)


def test_run_registers_and_runs_custom_checks(tmp_path):
    """run(checks=...) registers custom checks and runs them according to run_checks."""
    project = _project(tmp_path)
    X, y = _data()

    fast_check = _FastCustomCheck()
    slow_check = _SlowCustomCheck()
    exp_fast = create_experiment(project, "custom-fast", "q1", status="backlog")
    report_fast = exp_fast.run(
        Ridge(random_state=0),
        X,
        y,
        checks=[fast_check, slow_check],
    )
    assert fast_check.calls == 1
    assert slow_check.calls == 0
    assert "CST001" in report_fast._check_results_cache
    assert report_fast._check_results_cache["CST001"]["explanation"] == (
        "Custom fast finding."
    )
    assert "CST002" not in report_fast._check_results_cache

    loaded_fast = project.get(exp_fast.id)
    assert "CST001" in loaded_fast._check_results_cache

    fast_check_all = _FastCustomCheck()
    slow_check_all = _SlowCustomCheck()
    exp_all = create_experiment(project, "custom-all", "q2", status="backlog")
    report_all = exp_all.run(
        Ridge(random_state=0),
        X,
        y,
        checks=[fast_check_all, slow_check_all],
        run_checks=True,
    )
    assert fast_check_all.calls == 1
    assert slow_check_all.calls == 1
    assert "CST001" in report_all._check_results_cache
    assert "CST002" in report_all._check_results_cache
    assert report_all._check_results_cache["CST002"]["explanation"] == (
        "Custom slow finding."
    )

    loaded_all = project.get(exp_all.id)
    assert "CST001" in loaded_all._check_results_cache
    assert "CST002" in loaded_all._check_results_cache


def test_run_releases_backlog_experiment_when_checks_fail(tmp_path):
    """Invalid or failing checks release a backlog experiment and store no report."""
    project = _project(tmp_path)
    X, y = _data()

    bad_check_exp = create_experiment(project, "bad-check", "q1", status="backlog")
    with pytest.raises(TypeError, match="not a subclass of Check"):
        bad_check_exp.run(Ridge(random_state=0), X, y, checks=["not-a-check"])
    assert project.experiments.get(bad_check_exp.id).status == "backlog"
    assert project.summarize().frame().empty

    failing_exp = create_experiment(project, "failing-check", "q2", status="backlog")
    with pytest.raises(RuntimeError, match="check boom"):
        failing_exp.run(Ridge(random_state=0), X, y, checks=[_FailingCheck()])
    assert project.experiments.get(failing_exp.id).status == "backlog"
    assert project.summarize().frame().empty

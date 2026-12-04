"""Project journal records and the report context."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import mkstemp

import pytest
from sklearn.datasets import make_regression
from sklearn.linear_model import Ridge

from skore import Project
from skore._exceptions import JournalConflictError
from skore.agent import create_experiment


def _project(tmp_path: Path) -> Project:
    return Project(name="journal", mode="local", workspace=tmp_path)


def _data():
    return make_regression(n_samples=20, n_features=3, random_state=0)


def _backend_path(project: Project) -> Path:
    return project._Project__project.path


def test_records_start_empty_and_keep_null_values(tmp_path):
    """A new project has version 0, and None stays in the stored map."""
    project = _project(tmp_path)
    assert project.objective.text == ""
    assert project.objective.version == 0
    assert project.context.version == 0
    assert project.modelling_decisions.status == "missing"
    assert project.modelling_decisions.revised_on is None
    assert project.modelling_decisions.values == {}
    assert not (_backend_path(project) / "journal.json").exists()

    context = project.context
    objective = project.objective.update("Predict prices.")
    assert objective.text == "Predict prices."
    assert objective.version == 1
    stored_context = context.update("The business context.")
    assert stored_context.version == 1
    assert project.objective.text == "Predict prices."

    decisions = project.modelling_decisions.update(
        status="draft",
        values={"metric": "roc_auc", "horizon": None, "baseline_note": ""},
    )
    assert decisions.status == "draft"
    assert decisions.version == 1
    assert decisions.values == {
        "metric": "roc_auc",
        "horizon": None,
        "baseline_note": "",
    }
    dated = decisions.update(status="locked", revised_on=" 2026-11-30 ")
    assert dated.revised_on == "2026-11-30"
    assert dated.values["horizon"] is None
    cleared = dated.update(revised_on=None)
    assert cleared.revised_on is None
    assert cleared.status == "locked"
    assert cleared.version == dated.version + 1
    assert cleared.update().version == cleared.version

    payload = json.loads(
        (_backend_path(project) / "journal.json").read_text(encoding="UTF-8")
    )
    assert payload["modelling_decisions"]["values"]["horizon"] is None
    assert payload["modelling_decisions"]["values"]["baseline_note"] == ""
    assert payload["objective"]["text"] == "Predict prices."


def test_stale_record_writes_conflict(tmp_path):
    """A write from a stale handle conflicts and reports the stored record."""
    project = _project(tmp_path)
    first = project.objective
    second = project.objective
    stored = first.update("one")
    with pytest.raises(JournalConflictError) as caught:
        second.update("two")
    assert caught.value.current["text"] == "one"
    assert caught.value.current["version"] == stored.version
    assert project.objective.text == "one"

    first_context = project.context
    second_context = project.context
    first_context.update("notes")
    with pytest.raises(JournalConflictError) as caught:
        second_context.update("other notes")
    assert caught.value.current["text"] == "notes"
    assert project.context.text == "notes"

    first_decisions = project.modelling_decisions
    second_decisions = project.modelling_decisions
    fresh = first_decisions.update(
        status="draft", values={"metric": "roc_auc", "horizon": None}
    )
    with pytest.raises(JournalConflictError) as caught:
        second_decisions.update(status="locked", values={"metric": "rmse"})
    assert caught.value.current["status"] == "draft"
    assert caught.value.current["values"]["horizon"] is None
    assert project.modelling_decisions.version == fresh.version


def test_invalid_records_are_rejected(tmp_path):
    """Bad types and an unknown status are rejected before a write."""
    project = _project(tmp_path)
    with pytest.raises(TypeError):
        project.objective.update(None)
    with pytest.raises(ValueError, match="status"):
        project.modelling_decisions.update(status="nope")
    with pytest.raises(TypeError):
        project.modelling_decisions.update(revised_on=1)
    with pytest.raises(TypeError):
        project.modelling_decisions.update(values=["metric"])
    with pytest.raises(TypeError):
        project.modelling_decisions.update(values={1: "roc_auc"})
    with pytest.raises(TypeError):
        project.modelling_decisions.update(values={"metric": 1})
    assert project.objective.version == 0
    assert project.modelling_decisions.version == 0


def test_run_copies_the_plan_into_the_report_context(tmp_path):
    """run copies the plan into the report context and leaves the plan in place."""
    project = _project(tmp_path)
    experiment = create_experiment(
        project,
        "encoding",
        "Does encoding help?",
        status="backlog",
        plan="try target encoding",
    )

    X, y = _data()
    report = experiment.run(Ridge(random_state=0), X, y)
    finished = project.experiments.get(experiment.id)
    assert finished.status == "history"
    assert finished.plan == "try target encoding"
    assert project.report_context(report.id) == "try target encoding"
    assert project.get(report.id).id == experiment.id

    project.update_report_context(report.id, "try target encoding\n\nHeadline: ok")
    reread = project.experiments.get(experiment.id)
    assert reread.plan == "try target encoding"
    assert project.report_context(report.id) == "try target encoding\n\nHeadline: ok"
    report_dir = next(
        (_backend_path(project) / "reports").glob(f"*__id_{experiment.id}__*")
    )
    assert (report_dir / "context.md").read_text(encoding="UTF-8") == (
        "try target encoding\n\nHeadline: ok"
    )

    bare = create_experiment(project, "bare", "No plan yet?", status="backlog")
    bare.run(Ridge(random_state=0), X, y)
    assert project.experiments.get(bare.id).plan is None
    assert project.report_context(bare.id) is None

    abandoned = (
        create_experiment(
            project, "dropped", "Was this worth it?", status="backlog", plan="do this"
        )
        .start()
        .abandon("stopped")
    )
    assert abandoned.plan == "do this"
    with pytest.raises(KeyError):
        project.report_context(abandoned.id)

    project.put("loose", project.get(report.id), context="side note")
    loose_dir = next((_backend_path(project) / "reports").glob("*__loose"))
    assert (loose_dir / "context.md").read_text(encoding="UTF-8") == "side note"
    for bad_id in ("missing", "*", "../missing"):
        with pytest.raises(KeyError):
            project.report_context(bad_id)
        with pytest.raises(KeyError):
            project.update_report_context(bad_id, "text")
    with pytest.raises(TypeError):
        project.update_report_context(report.id, None)
    with pytest.raises(TypeError):
        project.put("bad-context", project.get(report.id), context=1)


def test_concurrent_objective_writes(tmp_path):
    """Two concurrent writes at version 0 produce one success and one conflict."""
    project = _project(tmp_path)

    def write():
        try:
            project._write_objective("from thread", 0)
        except JournalConflictError:
            return "conflict"
        return "ok"

    with ThreadPoolExecutor(max_workers=2) as pool:
        outputs = [future.result() for future in [pool.submit(write) for _ in range(2)]]
    assert sorted(outputs) == ["conflict", "ok"]
    assert project.objective.text == "from thread"
    assert project.objective.version == 1


def test_failed_journal_write_removes_the_temporary_file(tmp_path, monkeypatch):
    """A failed write removes its temporary file and leaves the stored text."""
    project = _project(tmp_path)
    project.objective.update("kept")
    directory = _backend_path(project)

    def fail_replace(source, destination):
        raise OSError("replace failed")

    monkeypatch.setattr("skore._plugins.local.project.os.replace", fail_replace)
    with pytest.raises(OSError, match="replace failed"):
        project.objective.update("next")
    assert list(directory.glob(".*.tmp")) == []
    assert project.objective.text == "kept"

    def remove_temp(*args, **kwargs):
        descriptor, temporary = mkstemp(*args, **kwargs)
        os.close(descriptor)
        os.unlink(temporary)
        return descriptor, temporary

    monkeypatch.setattr("skore._plugins.local.project.mkstemp", remove_temp)
    with pytest.raises(OSError):
        project.objective.update("next")
    assert project.objective.text == "kept"

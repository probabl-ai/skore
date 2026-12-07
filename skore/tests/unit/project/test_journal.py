"""Project journal records."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import mkstemp

import pytest

from skore import Project
from skore._exceptions import JournalConflictError


def _project(tmp_path: Path) -> Project:
    return Project(name="journal", mode="local", workspace=tmp_path)


def _backend_path(project: Project) -> Path:
    return project._Project__project.path


def test_records_start_empty_and_keep_null_values(tmp_path):
    """A new project has version 0, and None stays in the stored map."""
    project = _project(tmp_path)
    assert project.objective.text == ""
    assert project.objective.version == 0
    assert project.context.version == 0
    assert project.modelling_decisions.values == {}
    assert project.modelling_decisions.version == 0
    assert not (_backend_path(project) / "journal.json").exists()

    context = project.context
    objective = project.objective.update("Predict prices.")
    assert objective.text == "Predict prices."
    assert objective.version == 1
    stored_context = context.update("The business context.")
    assert stored_context.version == 1
    assert project.objective.text == "Predict prices."

    decisions = project.modelling_decisions.update(
        {"metric": "roc_auc", "horizon": None, "baseline_note": ""}
    )
    assert decisions.version == 1
    assert decisions.values == {
        "metric": "roc_auc",
        "horizon": None,
        "baseline_note": "",
    }
    updated = decisions.update({"metric": "rmse", "horizon": None})
    assert updated.version == 2
    assert updated.values == {"metric": "rmse", "horizon": None}

    payload = json.loads(
        (_backend_path(project) / "journal.json").read_text(encoding="UTF-8")
    )
    assert payload["modelling_decisions"]["values"]["horizon"] is None
    assert payload["modelling_decisions"]["values"]["metric"] == "rmse"
    assert payload["objective"]["text"] == "Predict prices."


def test_stale_record_writes_conflict(tmp_path):
    """A write from a stale handle conflicts and leaves the stored record unchanged."""
    project = _project(tmp_path)
    first = project.objective
    second = project.objective
    stored = first.update("one")
    with pytest.raises(JournalConflictError):
        second.update("two")
    assert project.objective.text == "one"
    assert project.objective.version == stored.version

    first_context = project.context
    second_context = project.context
    first_context.update("notes")
    with pytest.raises(JournalConflictError):
        second_context.update("other notes")
    assert project.context.text == "notes"

    first_decisions = project.modelling_decisions
    second_decisions = project.modelling_decisions
    fresh = first_decisions.update({"metric": "roc_auc", "horizon": None})
    with pytest.raises(JournalConflictError):
        second_decisions.update({"metric": "rmse"})
    assert project.modelling_decisions.values == {"metric": "roc_auc", "horizon": None}
    assert project.modelling_decisions.version == fresh.version


def test_invalid_records_are_rejected(tmp_path):
    """Bad types are rejected before a write."""
    project = _project(tmp_path)
    with pytest.raises(TypeError):
        project.objective.update(None)
    with pytest.raises(TypeError):
        project.modelling_decisions.update(["metric"])
    with pytest.raises(TypeError):
        project.modelling_decisions.update({1: "roc_auc"})
    with pytest.raises(TypeError):
        project.modelling_decisions.update({"metric": 1})
    assert project.objective.version == 0
    assert project.modelling_decisions.version == 0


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

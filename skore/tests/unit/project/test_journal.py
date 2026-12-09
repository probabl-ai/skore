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
    initial = project.journal()
    assert initial["objective"]["text"] == ""
    assert initial["objective"]["version"] == 0
    assert initial["context"]["text"] == ""
    assert initial["context"]["version"] == 0
    assert initial["modelling_decisions"]["values"] == {}
    assert initial["modelling_decisions"]["version"] == 0
    assert not (_backend_path(project) / "journal.json").exists()

    objective = project.set_objective(
        "Predict prices.", version=initial["objective"]["version"]
    )
    assert objective["text"] == "Predict prices."
    assert objective["version"] == 1
    stored_context = project.set_context(
        "The business context.", version=initial["context"]["version"]
    )
    assert stored_context["version"] == 1
    assert project.journal()["objective"]["text"] == "Predict prices."

    decisions = project.set_modelling_decisions(
        {"metric": "roc_auc", "horizon": None, "baseline_note": ""},
        version=initial["modelling_decisions"]["version"],
    )
    assert decisions["version"] == 1
    assert decisions["values"] == {
        "metric": "roc_auc",
        "horizon": None,
        "baseline_note": "",
    }
    updated = project.set_modelling_decisions(
        {"metric": "rmse", "horizon": None}, version=decisions["version"]
    )
    assert updated["version"] == 2
    assert updated["values"] == {"metric": "rmse", "horizon": None}

    payload = json.loads(
        (_backend_path(project) / "journal.json").read_text(encoding="UTF-8")
    )
    assert payload["modelling_decisions"]["values"]["horizon"] is None
    assert payload["modelling_decisions"]["values"]["metric"] == "rmse"
    assert payload["objective"]["text"] == "Predict prices."


def test_stale_record_writes_conflict(tmp_path):
    """A write with a stale version conflicts and leaves the stored record unchanged."""
    project = _project(tmp_path)
    stored = project.set_objective("one", version=0)
    with pytest.raises(JournalConflictError):
        project.set_objective("two", version=0)
    assert project.journal()["objective"]["text"] == "one"
    assert project.journal()["objective"]["version"] == stored["version"]

    project.set_context("notes", version=0)
    with pytest.raises(JournalConflictError):
        project.set_context("other notes", version=0)
    assert project.journal()["context"]["text"] == "notes"

    fresh = project.set_modelling_decisions(
        {"metric": "roc_auc", "horizon": None}, version=0
    )
    with pytest.raises(JournalConflictError):
        project.set_modelling_decisions({"metric": "rmse"}, version=0)
    assert project.journal()["modelling_decisions"]["values"] == {
        "metric": "roc_auc",
        "horizon": None,
    }
    assert project.journal()["modelling_decisions"]["version"] == fresh["version"]


def test_invalid_records_are_rejected(tmp_path):
    """Bad types are rejected before a write."""
    project = _project(tmp_path)
    with pytest.raises(TypeError):
        project.set_objective(None, version=0)
    with pytest.raises(TypeError):
        project.set_context(None, version=0)
    with pytest.raises(TypeError):
        project.set_modelling_decisions(["metric"], version=0)
    with pytest.raises(TypeError):
        project.set_modelling_decisions({1: "roc_auc"}, version=0)
    with pytest.raises(TypeError):
        project.set_modelling_decisions({"metric": 1}, version=0)
    journal = project.journal()
    assert journal["objective"]["version"] == 0
    assert journal["context"]["version"] == 0
    assert journal["modelling_decisions"]["version"] == 0


def test_concurrent_objective_writes(tmp_path):
    """Two concurrent writes at version 0 produce one success and one conflict."""
    project = _project(tmp_path)

    def write():
        try:
            project.set_objective("from thread", version=0)
        except JournalConflictError:
            return "conflict"
        return "ok"

    with ThreadPoolExecutor(max_workers=2) as pool:
        outputs = [future.result() for future in [pool.submit(write) for _ in range(2)]]
    assert sorted(outputs) == ["conflict", "ok"]
    assert project.journal()["objective"]["text"] == "from thread"
    assert project.journal()["objective"]["version"] == 1


def test_failed_journal_write_removes_the_temporary_file(tmp_path, monkeypatch):
    """A failed write removes its temporary file and leaves the stored text."""
    project = _project(tmp_path)
    stored = project.set_objective("kept", version=0)
    directory = _backend_path(project)

    def fail_replace(source, destination):
        raise OSError("replace failed")

    monkeypatch.setattr("skore._plugins.local.project.os.replace", fail_replace)
    with pytest.raises(OSError, match="replace failed"):
        project.set_objective("next", version=stored["version"])
    assert list(directory.glob(".*.tmp")) == []
    assert project.journal()["objective"]["text"] == "kept"

    def remove_temp(*args, **kwargs):
        descriptor, temporary = mkstemp(*args, **kwargs)
        os.close(descriptor)
        os.unlink(temporary)
        return descriptor, temporary

    monkeypatch.setattr("skore._plugins.local.project.mkstemp", remove_temp)
    with pytest.raises(OSError):
        project.set_objective("next", version=stored["version"])
    assert project.journal()["objective"]["text"] == "kept"

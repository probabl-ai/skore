"""Journal and experiment persistence on the hub plugin."""

from __future__ import annotations

import json
from datetime import UTC, datetime

from httpx import HTTPStatusError, Response
from pytest import fixture, mark, raises

from skore._exceptions import JournalConflictError
from skore._plugins.hub.project.project import Project as HubProject


def _record(**overrides):
    now = datetime.now(UTC).isoformat()
    return {
        "id": "0195b46a-8e50-7e39-8bb6-2f4510ba7b0a",
        "name": "name",
        "status": "aside",
        "question": "question",
        "notes": None,
        "source_id": None,
        "check_code": None,
        "abandon_reason": None,
        "version": 1,
        "created_at": now,
        "updated_at": now,
        **overrides,
    }


@fixture
def journal(monkeypatch_project_routes, respx_mock):
    return HubProject(name="name", workspace="workspace", host="http://localhost")


@mark.usefixtures("monkeypatch_hub_client")
class TestJournal:
    @mark.respx()
    def test_journal_reads_empty_records(self, journal, respx_mock):
        empty = {
            "objective": {"text": "", "version": 0, "updated_at": None},
            "context": {"text": "", "version": 0, "updated_at": None},
            "modelling_decisions": {"values": {}, "version": 0, "updated_at": None},
        }
        respx_mock.get("projects/workspace/name/journal").mock(
            Response(200, json={**empty, "experiments": []})
        )

        stored = journal.journal()
        assert stored["objective"]["version"] == 0
        assert stored["context"]["text"] == ""
        assert stored["modelling_decisions"]["values"] == {}

    @mark.respx()
    def test_journal_normalizes_none_text(self, journal, respx_mock):
        respx_mock.get("projects/workspace/name/journal").mock(
            Response(
                200,
                json={
                    "objective": {"text": None, "version": 0, "updated_at": None},
                    "context": {"text": None, "version": 0, "updated_at": None},
                    "modelling_decisions": {
                        "values": {},
                        "version": 0,
                        "updated_at": None,
                    },
                },
            )
        )

        stored = journal.journal()
        assert stored["objective"]["text"] == ""
        assert stored["context"]["text"] == ""

    @mark.respx()
    def test_journal_raises_when_project_absent(self, journal, respx_mock):
        respx_mock.get("projects/workspace/name/journal").mock(Response(404))

        with raises(HTTPStatusError):
            journal.journal()

    @mark.respx()
    def test_journal_raises_on_server_error(self, journal, respx_mock):
        respx_mock.get("projects/workspace/name/journal").mock(Response(500))

        with raises(HTTPStatusError):
            journal.journal()

    @mark.respx()
    def test_write_objective_raises_on_server_error(self, journal, respx_mock):
        respx_mock.put("projects/workspace/name/journal/objective").mock(Response(500))

        with raises(HTTPStatusError):
            journal.write_objective("Predict prices.", version=0)

    @mark.respx()
    def test_write_objective(self, journal, respx_mock):
        route = respx_mock.put("projects/workspace/name/journal/objective").mock(
            Response(200, json={"version": 1})
        )

        stored = journal.write_objective("Predict prices.", version=0)
        assert stored["text"] == "Predict prices."
        assert stored["version"] == 1
        request = route.calls[0].request
        assert json.loads(request.content) == {"text": "Predict prices.", "version": 0}

    @mark.respx()
    def test_write_objective_conflicts(self, journal, respx_mock):
        respx_mock.put("projects/workspace/name/journal/objective").mock(
            Response(409, json={"current": {"text": "Other.", "version": 2}})
        )

        with raises(JournalConflictError, match="objective changed"):
            journal.write_objective("Predict prices.", version=0)

    @mark.respx()
    def test_write_context(self, journal, respx_mock):
        route = respx_mock.put("projects/workspace/name/journal/context").mock(
            Response(200, json={"version": 3})
        )

        stored = journal.write_context("The business context.", version=2)
        assert stored["text"] == "The business context."
        assert stored["version"] == 3
        request = route.calls[0].request
        assert json.loads(request.content) == {
            "text": "The business context.",
            "version": 2,
        }

    @mark.respx()
    def test_write_context_conflicts(self, journal, respx_mock):
        respx_mock.put("projects/workspace/name/journal/context").mock(
            Response(409, json={"current": {"text": "Other.", "version": 2}})
        )

        with raises(JournalConflictError, match="context changed"):
            journal.write_context("The business context.", version=0)

    @mark.respx()
    def test_write_context_raises_on_server_error(self, journal, respx_mock):
        respx_mock.put("projects/workspace/name/journal/context").mock(Response(500))

        with raises(HTTPStatusError):
            journal.write_context("The business context.", version=0)

    @mark.respx()
    def test_write_modelling_decisions(self, journal, respx_mock):
        route = respx_mock.put(
            "projects/workspace/name/journal/modelling-decisions"
        ).mock(Response(200, json={"version": 2}))

        stored = journal.write_modelling_decisions(
            {"metric": "r2", "horizon": None}, version=1
        )
        assert stored["values"] == {"metric": "r2", "horizon": None}
        assert stored["version"] == 2
        request = route.calls[0].request
        assert json.loads(request.content) == {
            "values": {"metric": "r2", "horizon": None},
            "version": 1,
        }

    @mark.respx()
    def test_write_modelling_decisions_conflicts(self, journal, respx_mock):
        respx_mock.put("projects/workspace/name/journal/modelling-decisions").mock(
            Response(409, json={"current": {"values": {}, "version": 2}})
        )

        with raises(JournalConflictError, match="modelling decisions changed"):
            journal.write_modelling_decisions({"metric": "r2"}, version=0)

    @mark.respx()
    def test_write_modelling_decisions_raises_on_server_error(
        self, journal, respx_mock
    ):
        respx_mock.put("projects/workspace/name/journal/modelling-decisions").mock(
            Response(500)
        )

        with raises(HTTPStatusError):
            journal.write_modelling_decisions({"metric": "r2"}, version=0)


@mark.usefixtures("monkeypatch_hub_client")
class TestExperiments:
    @mark.respx()
    def test_experiments_list(self, journal, respx_mock):
        first = _record(name="first")
        second = _record(id="0195b46a-8e50-7e39-8bb6-2f4510ba7b0b", name="second")
        respx_mock.get("projects/workspace/name/experiments").mock(
            Response(200, json=[first, second])
        )

        stored = journal.experiments()
        assert [record["name"] for record in stored] == ["first", "second"]

    @mark.respx()
    def test_get_experiment(self, journal, respx_mock):
        row = _record()
        respx_mock.get(
            "projects/workspace/name/experiments/0195b46a-8e50-7e39-8bb6-2f4510ba7b0a"
        ).mock(Response(200, json=row))

        stored = journal.get_experiment(row["id"])
        assert stored is not None
        assert stored["name"] == "name"

    @mark.respx()
    def test_get_missing_experiment_returns_none(self, journal, respx_mock):
        respx_mock.get(
            "projects/workspace/name/experiments/0195b46a-8e50-7e39-8bb6-2f4510ba7b0a"
        ).mock(Response(404))

        assert journal.get_experiment("0195b46a-8e50-7e39-8bb6-2f4510ba7b0a") is None

    @mark.respx()
    def test_get_experiment_with_non_uuid_id_returns_none(self, journal, respx_mock):
        assert journal.get_experiment("not-a-uuid") is None

    @mark.respx()
    def test_get_experiment_raises_on_server_error(self, journal, respx_mock):
        respx_mock.get(
            "projects/workspace/name/experiments/0195b46a-8e50-7e39-8bb6-2f4510ba7b0a"
        ).mock(Response(500))

        with raises(HTTPStatusError):
            journal.get_experiment("0195b46a-8e50-7e39-8bb6-2f4510ba7b0a")

    @mark.respx()
    def test_create_experiment(self, journal, respx_mock):
        row = _record()
        route = respx_mock.post("projects/workspace/name/experiments").mock(
            Response(201, json=row)
        )

        stored = journal.create_experiment(row)
        assert stored["id"] == row["id"]
        assert stored["version"] == 1
        request = route.calls[0].request
        assert json.loads(request.content) == {
            key: value for key, value in row.items() if key != "version"
        }

    @mark.respx()
    def test_create_experiment_conflicts(self, journal, respx_mock):
        row = _record()
        respx_mock.post("projects/workspace/name/experiments").mock(Response(409))

        with raises(JournalConflictError, match="already exists"):
            journal.create_experiment(row)

    @mark.respx()
    def test_create_experiment_conflicts_with_message(self, journal, respx_mock):
        row = _record()
        respx_mock.post("projects/workspace/name/experiments").mock(
            Response(409, json={"message": "Duplicate source and check."})
        )

        with raises(JournalConflictError, match="Duplicate source and check."):
            journal.create_experiment(row)

    @mark.respx()
    def test_create_experiment_raises_on_server_error(self, journal, respx_mock):
        row = _record()
        respx_mock.post("projects/workspace/name/experiments").mock(Response(500))

        with raises(HTTPStatusError):
            journal.create_experiment(row)

    @mark.respx()
    def test_update_experiment(self, journal, respx_mock):
        row = _record(status="backlog", version=1)
        updated = {**row, "status": "running", "version": 2}
        id = row["id"]
        respx_mock.get(f"projects/workspace/name/experiments/{id}").mock(
            Response(200, json=row)
        )
        route = respx_mock.put(f"projects/workspace/name/experiments/{id}").mock(
            Response(200, json=updated)
        )

        stored = journal.update_experiment({**row, "status": "running"})
        assert stored["status"] == "running"
        assert stored["version"] == 2
        request = route.calls[0].request
        assert json.loads(request.content) == {
            "version": 1,
            "status": "running",
            "notes": None,
            "abandon_reason": None,
        }

    @mark.respx()
    def test_update_experiment_conflicts(self, journal, respx_mock):
        row = _record(status="running", version=2)
        id = row["id"]
        respx_mock.get(f"projects/workspace/name/experiments/{id}").mock(
            Response(200, json=row)
        )
        respx_mock.put(f"projects/workspace/name/experiments/{id}").mock(
            Response(409, json={"current": row})
        )

        with raises(JournalConflictError, match="changed since it was read"):
            journal.update_experiment({**row, "status": "backlog"})

    @mark.respx()
    def test_update_experiment_invalid_transition(self, journal, respx_mock):
        row = _record(status="running", version=2)
        id = row["id"]
        respx_mock.get(f"projects/workspace/name/experiments/{id}").mock(
            Response(200, json=row)
        )
        respx_mock.put(f"projects/workspace/name/experiments/{id}").mock(
            Response(422, json={"current": row})
        )

        with raises(ValueError, match="Cannot move experiment"):
            journal.update_experiment({**row, "status": "discarded"})

    @mark.respx()
    def test_update_experiment_raises_on_server_error(self, journal, respx_mock):
        row = _record(status="running", version=2)
        id = row["id"]
        respx_mock.get(f"projects/workspace/name/experiments/{id}").mock(
            Response(200, json=row)
        )
        respx_mock.put(f"projects/workspace/name/experiments/{id}").mock(Response(500))

        with raises(HTTPStatusError):
            journal.update_experiment({**row, "status": "backlog"})

    @mark.respx()
    def test_update_experiment_missing_record(self, journal, respx_mock):
        id = "0195b46a-8e50-7e39-8bb6-2f4510ba7b0a"
        respx_mock.get(f"projects/workspace/name/experiments/{id}").mock(Response(404))

        with raises(KeyError):
            journal.update_experiment(_record())

    @mark.respx()
    def test_update_experiment_same_status_noop(self, journal, respx_mock):
        row = _record(status="discarded", version=2)
        id = row["id"]
        respx_mock.get(f"projects/workspace/name/experiments/{id}").mock(
            Response(200, json=row)
        )

        stored = journal.update_experiment(
            {**row, "status": "discarded"}, on_same_status="noop"
        )
        assert stored["version"] == 2

    @mark.respx()
    def test_update_experiment_same_status_writes(self, journal, respx_mock):
        row = _record(status="aside", version=2)
        id = row["id"]
        updated = {**row, "version": 3}
        respx_mock.get(f"projects/workspace/name/experiments/{id}").mock(
            Response(200, json=row)
        )
        respx_mock.put(f"projects/workspace/name/experiments/{id}").mock(
            Response(200, json=updated)
        )

        stored = journal.update_experiment({**row, "status": "aside"})
        assert stored["version"] == 3

    @mark.respx()
    def test_update_experiment_same_status_conflicts(self, journal, respx_mock):
        row = _record(status="running", version=2)
        id = row["id"]
        respx_mock.get(f"projects/workspace/name/experiments/{id}").mock(
            Response(200, json=row)
        )

        with raises(JournalConflictError, match="is already running"):
            journal.update_experiment(
                {**row, "status": "running"}, on_same_status="conflict"
            )

    @mark.respx()
    def test_put_experiment(self, journal, respx_mock):
        row = _record(status="history", version=2)
        stored = {**row, "version": 3}
        id = row["id"]
        respx_mock.put(f"projects/workspace/name/experiments/{id}").mock(
            Response(200, json=stored)
        )

        result = journal._put_experiment(row)
        assert result["version"] == 3

    @mark.respx()
    def test_put_experiment_conflicts(self, journal, respx_mock):
        row = _record(status="history", version=2)
        id = row["id"]
        respx_mock.put(f"projects/workspace/name/experiments/{id}").mock(
            Response(409, json={"current": row})
        )

        with raises(JournalConflictError, match="changed since it was read"):
            journal._put_experiment(row)

    @mark.respx()
    def test_put_experiment_invalid_transition(self, journal, respx_mock):
        row = _record(status="history", version=2)
        id = row["id"]
        respx_mock.put(f"projects/workspace/name/experiments/{id}").mock(
            Response(422, json={"current": row})
        )

        with raises(ValueError, match="Cannot move experiment"):
            journal._put_experiment(row)

    @mark.respx()
    def test_put_experiment_raises_on_server_error(self, journal, respx_mock):
        row = _record(status="history", version=2)
        id = row["id"]
        respx_mock.put(f"projects/workspace/name/experiments/{id}").mock(Response(500))

        with raises(HTTPStatusError):
            journal._put_experiment(row)

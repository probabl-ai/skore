"""Parametric contract tests for the public ``skore.Project`` API."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import mlflow
import pytest
from httpx import Request, Response
from sklearn.datasets import make_regression
from sklearn.linear_model import LinearRegression, Ridge

from skore import EstimatorReport, Project, evaluate
from skore._exceptions import JournalConflictError
from skore._plugins.hub.client.client import HUBClient
from skore._project.summary import Summary
from skore.agent import create_experiment


@pytest.fixture
def regression_report() -> EstimatorReport:
    X, y = make_regression(random_state=42)
    return evaluate(Ridge(random_state=42), X, y)


@pytest.fixture
def second_regression_report() -> EstimatorReport:
    X, y = make_regression(random_state=7)
    return evaluate(LinearRegression(), X, y)


class TestLocalProjectContract:
    def test_api_contract(self, tmp_path, regression_report, second_regression_report):
        project = Project(
            name="contract-local",
            mode="local",
            workspace=Path(tmp_path),
        )

        assert project.mode == "local"
        assert project.name == "contract-local"
        assert project.workspace == Path(tmp_path)
        assert project.tracking_uri is None

        project.put("first", regression_report)
        project.put("second", second_regression_report)

        experiment = create_experiment(
            project, "baseline", "What does the mean predict?"
        )
        assert project.experiments.get(experiment.id).status == "aside"
        assert project.experiments.frame()["name"].tolist() == ["baseline"]

        assert project.journal()["objective"]["version"] == 0
        objective = project.set_objective("Predict prices.", version=0)
        assert objective["text"] == "Predict prices."
        assert project.journal()["objective"]["version"] == 1
        decisions = project.set_modelling_decisions(
            {"metric": "r2", "horizon": None}, version=0
        )
        assert decisions["values"]["horizon"] is None
        assert project.journal()["modelling_decisions"]["values"]["metric"] == "r2"

        summary = project.summarize()
        assert isinstance(summary, Summary)
        assert len(summary.frame()) == 2

        dates = summary.frame()["date"].tolist()
        assert dates == sorted(dates)

        for report_id in summary.frame().index.get_level_values("id"):
            retrieved = project.get(report_id)
            assert retrieved.ml_task == "regression"

        Project.delete(
            name="contract-local",
            mode="local",
            workspace=Path(tmp_path),
        )

        with pytest.raises(LookupError):
            Project.delete(
                name="contract-local",
                mode="local",
                workspace=Path(tmp_path),
            )


class TestMlflowProjectContract:
    @pytest.fixture(autouse=True)
    def isolated_mlflow_tracking(self, tmp_path, monkeypatch, mlflow_tracking_uri):
        monkeypatch.chdir(tmp_path)
        previous_tracking_uri = mlflow.get_tracking_uri()
        tracking_uri = mlflow_tracking_uri()
        mlflow.set_tracking_uri(tracking_uri)
        try:
            yield tracking_uri
        finally:
            while mlflow.active_run() is not None:
                mlflow.end_run()
            mlflow.set_tracking_uri(previous_tracking_uri)

    def test_api_contract(
        self, regression_report, second_regression_report, isolated_mlflow_tracking
    ):
        project = Project(
            name="contract-mlflow",
            mode="mlflow",
            tracking_uri=isolated_mlflow_tracking,
        )

        assert project.mode == "mlflow"
        assert project.name == "contract-mlflow"
        assert project.workspace is None
        assert project.tracking_uri == isolated_mlflow_tracking

        with pytest.raises(NotImplementedError):
            project.experiments.frame()
        with pytest.raises(NotImplementedError):
            project.journal()
        with pytest.raises(NotImplementedError):
            project.set_objective("Predict prices.", version=0)
        with pytest.raises(NotImplementedError):
            project.set_context("Context.", version=0)
        with pytest.raises(NotImplementedError):
            project.set_modelling_decisions({"metric": "r2"}, version=0)

        project.put("first", regression_report)
        project.put("second", second_regression_report)

        summary = project.summarize()
        assert len(summary.frame()) == 2

        dates = summary.frame()["date"].tolist()
        assert dates == sorted(dates)

        for report_id in summary.frame().index.get_level_values("id"):
            retrieved = project.get(report_id)
            assert retrieved.ml_task == "regression"

        Project.delete(
            name="contract-mlflow",
            mode="mlflow",
            tracking_uri=isolated_mlflow_tracking,
        )

        with pytest.raises(LookupError):
            Project.delete(
                name="contract-mlflow",
                mode="mlflow",
                tracking_uri=isolated_mlflow_tracking,
            )


class FakeHubJournal:
    """Stateful stand-in for the hub journal and experiment routes.

    The contract test drives the ``skore.Project`` API against these routes,
    so the responses must behave like the approved hub API: versioned writes
    that return ``409`` when the request version is stale, and experiment
    rows that follow the skore ``ExperimentRecord`` shape.
    """

    def __init__(self) -> None:
        self.now = datetime.now(UTC).isoformat()
        self.objective = {"text": "", "version": 0, "updated_at": None}
        self.context = {"text": "", "version": 0, "updated_at": None}
        self.decisions = {"values": {}, "version": 0, "updated_at": None}
        self.experiments: dict[str, dict[str, Any]] = {}

    def get_journal(self, request: Request) -> Response:
        return Response(
            200,
            json={
                "objective": self.objective,
                "context": self.context,
                "modelling_decisions": self.decisions,
                "experiments": sorted(
                    self.experiments.values(), key=lambda row: row["created_at"]
                ),
            },
        )

    def _write_text(self, key: str, text: str, version: int) -> Response:
        current = self.objective if key == "objective" else self.context
        if current["version"] != version:
            return Response(409, json={"current": current})
        written = {"text": text, "version": version + 1, "updated_at": self.now}
        if key == "objective":
            self.objective = written
        else:
            self.context = written
        return Response(200, json={"version": written["version"]})

    def put_objective(self, request: Request) -> Response:
        payload = json.loads(request.read().decode())
        return self._write_text("objective", payload["text"], payload["version"])

    def put_context(self, request: Request) -> Response:
        payload = json.loads(request.read().decode())
        return self._write_text("context", payload["text"], payload["version"])

    def put_decisions(self, request: Request) -> Response:
        payload = json.loads(request.read().decode())
        current = self.decisions
        if current["version"] != payload["version"]:
            return Response(409, json={"current": current})
        written = {
            "values": payload["values"],
            "version": payload["version"] + 1,
            "updated_at": self.now,
        }
        self.decisions = written
        return Response(200, json={"version": written["version"]})

    def list_experiments(self, request: Request) -> Response:
        return Response(
            200,
            json=sorted(self.experiments.values(), key=lambda row: row["created_at"]),
        )

    def create_experiment(self, request: Request) -> Response:
        record = json.loads(request.read().decode())
        record["version"] = 1
        self.experiments[record["id"]] = record
        return Response(201, json=record)

    def get_experiment(self, request: Request) -> Response:
        id = request.url.path.rstrip("/").rsplit("/", 1)[-1]
        row = self.experiments.get(id)
        if row is None:
            return Response(404)
        return Response(200, json=row)

    def update_experiment(self, request: Request) -> Response:
        id = request.url.path.rstrip("/").rsplit("/", 1)[-1]
        payload = json.loads(request.read().decode())
        row = self.experiments.get(id)
        if row is None:
            return Response(404)
        if row["version"] != payload["version"]:
            return Response(409, json={"current": row})
        if row["status"] != payload["status"] and not self._transition_allowed(
            row["status"], payload["status"]
        ):
            return Response(422, json={"current": row})
        row.update(
            {
                "status": payload["status"],
                "notes": payload["notes"],
                "abandon_reason": payload["abandon_reason"],
                "version": row["version"] + 1,
                "updated_at": self.now,
            }
        )
        return Response(200, json=row)

    @staticmethod
    def _transition_allowed(current: str, new: str) -> bool:
        transitions = {
            ("aside", "discarded"),
            ("discarded", "aside"),
            ("aside", "backlog"),
            ("backlog", "running"),
            ("running", "backlog"),
            ("running", "abandoned"),
            ("running", "history"),
        }
        if current == new:
            return current in {"aside", "backlog", "running", "history"}
        return (current, new) in transitions


@pytest.fixture
def monkeypatch_hub_client(monkeypatch):
    monkeypatch.setenv("SKORE_HUB_API_KEY", "<key>")
    monkeypatch.setitem(HUBClient.__init__.__kwdefaults__, "retry", False)


@pytest.mark.respx()
@pytest.mark.usefixtures("monkeypatch_hub_client")
class TestHubProjectContract:
    def test_api_contract(self, regression_report, respx_mock, monkeypatch):
        monkeypatch.setattr(
            "skore._plugins.hub.artifact.media.data.TableReport.content_to_upload",
            lambda self: None,
        )
        fake = FakeHubJournal()
        mocks = [
            ("get", "/projects/workspace", Response(200)),
            (
                "post",
                "/projects/workspace/contract-hub",
                Response(200, json={"id": 42, "url": "http://domain/x"}),
            ),
            (
                "post",
                "projects/workspace/contract-hub/artifacts",
                Response(200, json=[]),
            ),
            (
                "post",
                "projects/workspace/contract-hub/estimator-reports",
                Response(201, json={"id": 42}),
            ),
            (
                "get",
                "projects/workspace/contract-hub/reports",
                Response(200, json={"next_cursor": None, "items": []}),
            ),
            ("delete", "/projects/workspace/contract-hub", Response(204)),
        ]
        for method, url, response in mocks:
            respx_mock.request(method=method, url=url).mock(response)

        journal_routes = {
            ("get", "projects/workspace/contract-hub/journal"): fake.get_journal,
            (
                "put",
                "projects/workspace/contract-hub/journal/objective",
            ): fake.put_objective,
            (
                "put",
                "projects/workspace/contract-hub/journal/context",
            ): fake.put_context,
            (
                "put",
                "projects/workspace/contract-hub/journal/modelling-decisions",
            ): fake.put_decisions,
            (
                "get",
                "projects/workspace/contract-hub/experiments",
            ): fake.list_experiments,
            (
                "post",
                "projects/workspace/contract-hub/experiments",
            ): fake.create_experiment,
        }
        for (method, url), handler in journal_routes.items():
            respx_mock.request(method=method, url=url).mock(side_effect=handler)

        respx_mock.request(
            method="GET",
            url__regex=r"projects/workspace/contract-hub/experiments/.+",
        ).mock(side_effect=fake.get_experiment)
        respx_mock.request(
            method="PUT",
            url__regex=r"projects/workspace/contract-hub/experiments/.+",
        ).mock(side_effect=fake.update_experiment)

        project = Project(
            name="contract-hub",
            mode="hub",
            workspace="workspace",
            host="http://localhost",
        )

        assert project.mode == "hub"
        assert project.name == "contract-hub"
        assert project.workspace == "workspace"
        assert project.tracking_uri is None

        experiment = create_experiment(
            project, "baseline", "What does the mean predict?"
        )
        assert project.experiments.get(experiment.id).status == "aside"
        assert project.experiments.frame()["name"].tolist() == ["baseline"]

        assert project.journal()["objective"]["version"] == 0
        objective = project.set_objective("Predict prices.", version=0)
        assert objective["text"] == "Predict prices."
        assert project.journal()["objective"]["version"] == 1
        context = project.set_context("The business context.", version=0)
        assert context["text"] == "The business context."
        assert project.journal()["context"]["version"] == 1
        decisions = project.set_modelling_decisions(
            {"metric": "r2", "horizon": None}, version=0
        )
        assert decisions["values"]["horizon"] is None
        assert project.journal()["modelling_decisions"]["values"]["metric"] == "r2"

        backlog = project.experiments.get(experiment.id).promote()
        assert backlog.status == "backlog"
        running = backlog.start()
        assert running.status == "running"
        with pytest.raises(JournalConflictError):
            project.experiments.get(experiment.id).start()

        project.put("first", regression_report)

        summary = project.summarize()
        assert isinstance(summary, Summary)

        Project.delete(
            name="contract-hub",
            mode="hub",
            workspace="workspace",
            host="http://localhost",
        )

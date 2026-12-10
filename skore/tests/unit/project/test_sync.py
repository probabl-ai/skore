from itertools import permutations
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock

import mlflow
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from sklearn.datasets import make_regression
from sklearn.linear_model import LinearRegression, Ridge

from skore import EstimatorReport, Project, evaluate
from skore._exceptions import JournalConflictError
from skore._project.sync import synchronize
from skore.agent import create_experiment


class FakeSummary:
    def __init__(self, frame: pd.DataFrame):
        self._frame = frame

    def frame(self) -> pd.DataFrame:
        return self._frame


class FakeProject:
    def __init__(self, mode, records=(), reports=None):
        self.mode = mode
        self.name = "project"
        self.records = list(records)
        self.reports = {} if reports is None else dict(reports)
        self.get = Mock(side_effect=self._get)
        self.put = Mock(side_effect=self._put)

    def _get(self, backend_id):
        return self.reports[backend_id]

    def _put(self, key, report):
        backend_id = f"{self.mode}-{len(self.records)}"
        self.records.append(
            {
                "id": backend_id,
                "report_id": str(report.id),
                "key": key,
                "date": f"2026-01-{len(self.records) + 1:02d}",
            }
        )
        self.reports[backend_id] = report

    def summarize(self) -> FakeSummary:
        frame = pd.DataFrame(sorted(self.records, key=lambda row: row["date"]))
        if not frame.empty:
            frame.index = pd.MultiIndex.from_arrays(
                [
                    pd.RangeIndex(len(frame)),
                    pd.Index(frame.pop("id"), name="id", dtype=str),
                ]
            )
        return FakeSummary(frame)


def record(backend_id, report_id, key, date="2026-01-01"):
    return {
        "id": backend_id,
        "report_id": report_id,
        "key": key,
        "date": date,
    }


def report(report_id):
    return SimpleNamespace(id=report_id)


def report_ids(project):
    return {row["report_id"] for row in project.records}


def test_sync_copies_journal_records(tmp_path):
    """A one-way sync carries the journal records to the destination."""
    source = Project(name="sync-project", mode="local", workspace=tmp_path / "source")
    destination = Project(
        name="sync-project", mode="local", workspace=tmp_path / "destination"
    )
    source.set_objective("Predict prices.", 0)
    source.set_context("The business context.", 0)
    source.set_modelling_decisions({"metric": "rmse"}, 0)

    source.sync(destination)

    assert destination.journal()["objective"]["text"] == "Predict prices."
    assert destination.journal()["context"]["text"] == "The business context."
    assert destination.journal()["modelling_decisions"]["values"] == {"metric": "rmse"}


def test_sync_journal_latest_write_wins(tmp_path):
    """A newer record on either side wins when syncing bidirectionally."""
    left = Project(name="sync-project", mode="local", workspace=tmp_path / "left")
    right = Project(name="sync-project", mode="local", workspace=tmp_path / "right")
    left.set_objective("Newer objective.", 0)
    right.set_context("Newer context.", 0)

    left.sync(right, bidirectional=True)

    assert right.journal()["objective"]["text"] == "Newer objective."
    assert left.journal()["context"]["text"] == "Newer context."


def test_sync_copies_experiments_and_inserts_missing(tmp_path):
    """Rows missing on the destination are inserted, preserving their state."""
    source = Project(name="sync-project", mode="local", workspace=tmp_path / "source")
    destination = Project(
        name="sync-project", mode="local", workspace=tmp_path / "destination"
    )
    create_experiment(source, "target-encoding", "Does it help?", status="backlog")
    create_experiment(source, "aside-idea", "An aside idea?", status="aside")

    source.sync(destination)

    records = {r["name"]: r["status"] for r in destination._experiment_records()}
    assert records == {"target-encoding": "backlog", "aside-idea": "aside"}


def test_sync_experiments_bidirectionally_inserts_missing(tmp_path):
    """A bidirectional sync copies rows that only exist on one side."""
    left = Project(name="sync-project", mode="local", workspace=tmp_path / "left")
    right = Project(name="sync-project", mode="local", workspace=tmp_path / "right")
    create_experiment(left, "left-only", "From the left?", status="backlog")
    create_experiment(right, "right-only", "From the right?", status="backlog")

    left.sync(right, bidirectional=True)

    assert (
        {r["name"] for r in left._experiment_records()}
        == {r["name"] for r in right._experiment_records()}
        == {
            "left-only",
            "right-only",
        }
    )


def test_write_experiment_creates_a_missing_row(tmp_path):
    """The reconcile write inserts a winner row that is not on the target."""
    from skore._project.sync import _write_experiment

    source = Project(name="sync-project", mode="local", workspace=tmp_path / "source")
    destination = Project(
        name="sync-project", mode="local", workspace=tmp_path / "destination"
    )
    experiment = create_experiment(source, "exp", "A question?", status="backlog")

    _write_experiment(destination, source._experiment_record(experiment.id))

    assert destination._experiment_record(experiment.id)["name"] == "exp"


def test_sync_modelling_decisions_bidirectional_destination_wins(tmp_path):
    """A newer destination decisions map is copied back to the source."""
    source = Project(name="sync-project", mode="local", workspace=tmp_path / "source")
    destination = Project(
        name="sync-project", mode="local", workspace=tmp_path / "destination"
    )
    source.set_modelling_decisions({"metric": "rmse"}, 0)
    source.sync(destination)
    destination.set_modelling_decisions({"metric": "log_loss"}, 1)

    source.sync(destination, bidirectional=True)

    assert source.journal()["modelling_decisions"]["values"] == {"metric": "log_loss"}


def test_sync_experiment_bidirectional_destination_wins(tmp_path):
    """A more advanced destination row is written back to the source."""
    source = Project(name="sync-project", mode="local", workspace=tmp_path / "source")
    destination = Project(
        name="sync-project", mode="local", workspace=tmp_path / "destination"
    )
    experiment = create_experiment(source, "exp", "A question?", status="backlog")
    source.sync(destination)
    destination._put_experiment(
        {**destination._experiment_record(experiment.id), "status": "running"}
    )

    source.sync(destination, bidirectional=True)

    assert source._experiment_record(experiment.id)["status"] == "running"


def test_write_experiment_skips_identical_content(tmp_path):
    """The reconcile write is a no-op when the winner matches the target."""
    from skore._project.sync import _write_experiment

    destination = Project(name="sync-project", mode="local", workspace=tmp_path)
    experiment = create_experiment(destination, "exp", "A question?", status="backlog")
    record = destination._experiment_record(experiment.id)

    _write_experiment(destination, record)

    assert destination._experiment_record(experiment.id)["version"] == record["version"]


def test_put_experiment_raises_when_record_is_missing(tmp_path):
    """Sync's write raises KeyError when the id is not on the target."""
    source = Project(name="sync-project", mode="local", workspace=tmp_path / "source")
    destination = Project(
        name="sync-project", mode="local", workspace=tmp_path / "destination"
    )
    experiment = create_experiment(source, "exp", "A question?", status="backlog")

    with pytest.raises(KeyError):
        destination._put_experiment(source._experiment_record(experiment.id))


def test_put_experiment_conflicts_on_stale_version(tmp_path):
    """Sync's write refuses a version that is no longer current."""
    project = Project(name="sync-project", mode="local", workspace=tmp_path)
    experiment = create_experiment(project, "exp", "A question?", status="backlog")
    record = project._experiment_record(experiment.id)

    with pytest.raises(JournalConflictError):
        project._put_experiment({**record, "version": record["version"] + 5})


def test_sync_experiment_advanced_status_wins(tmp_path):
    """A more advanced status on the source wins over the destination's."""
    X, y = make_regression(random_state=42, coef=False)
    X, y = X[:200], y[:200]
    source = Project(name="sync-project", mode="local", workspace=tmp_path / "source")
    destination = Project(
        name="sync-project", mode="local", workspace=tmp_path / "destination"
    )
    experiment = create_experiment(
        source, "baseline", "Fit a baseline?", status="backlog"
    )
    source.sync(destination)
    experiment.run(LinearRegression(), X, y, splitter=0.5)

    source.sync(destination)

    stored = destination._experiment_record(experiment.id)
    assert stored["status"] == "history"


def test_sync_experiment_equal_status_latest_wins(tmp_path):
    """With equal statuses, the latest updated_at wins."""
    source = Project(name="sync-project", mode="local", workspace=tmp_path / "source")
    destination = Project(
        name="sync-project", mode="local", workspace=tmp_path / "destination"
    )
    experiment = create_experiment(source, "exp", "A question?", status="backlog")
    source.sync(destination)

    # Advance the source row to running so it is more recent at the same point.
    source._experiment_record(experiment.id)
    source._update_experiment(
        {**source._experiment_record(experiment.id), "status": "running"}
    )
    source.sync(destination)

    stored = destination._experiment_record(experiment.id)
    assert stored["status"] == "running"


def test_sync_is_stable_after_convergence(tmp_path):
    """Repeated syncs do not keep bumping versions once content converges."""
    source = Project(name="sync-project", mode="local", workspace=tmp_path / "source")
    destination = Project(
        name="sync-project", mode="local", workspace=tmp_path / "destination"
    )
    experiment = create_experiment(source, "exp", "A question?", status="backlog")
    source.sync(destination)
    source._update_experiment(
        {**source._experiment_record(experiment.id), "status": "running"}
    )
    source.sync(destination)
    version_after_first_merge = destination._experiment_record(experiment.id)["version"]

    source.sync(destination)

    merged = destination._experiment_record(experiment.id)["version"]
    assert merged == version_after_first_merge


def test_put_experiment_rejects_a_regression(tmp_path):
    """Sync's write refuses to move a record to a less advanced status."""
    project = Project(name="sync-project", mode="local", workspace=tmp_path)
    experiment = create_experiment(project, "exp", "A question?", status="backlog")

    # Advancement (backlog -> history) is allowed by the reconcile write.
    project._put_experiment(
        {**project._experiment_record(experiment.id), "status": "history"}
    )
    assert project._experiment_record(experiment.id)["status"] == "history"

    # Regression (history -> backlog) is rejected.
    record = project._experiment_record(experiment.id)
    with pytest.raises(ValueError):
        project._put_experiment({**record, "status": "backlog"})


def test_sync_never_regresses_a_status(tmp_path):
    """The more advanced status wins; a less advanced one cannot overwrite it."""
    source = Project(name="sync-project", mode="local", workspace=tmp_path / "source")
    destination = Project(
        name="sync-project", mode="local", workspace=tmp_path / "destination"
    )
    experiment = create_experiment(source, "exp", "A question?", status="backlog")
    source.sync(destination)

    # Advance the destination row to history; the source stays at backlog.
    destination._put_experiment(
        {**destination._experiment_record(experiment.id), "status": "history"}
    )

    source.sync(destination)

    stored = destination._experiment_record(experiment.id)
    assert stored["status"] == "history"


@pytest.mark.parametrize(
    ("source_mode", "destination_mode"),
    tuple(permutations(("local", "hub", "mlflow"), 2)),
)
def test_synchronize_supports_all_mode_pairs(source_mode, destination_mode):
    """Synchronize each distinct pair of project modes."""
    source_report = report("report-1")
    source = FakeProject(
        source_mode,
        [record("source-1", "report-1", "model")],
        {"source-1": source_report},
    )
    destination = FakeProject(destination_mode)

    result = synchronize(source, destination, bidirectional=False, dry_run=False)

    expected = pd.DataFrame(
        {
            "key": ["model"],
            "direction": ["outbound"],
            "status": ["transferred"],
        },
        index=pd.Index(["report-1"], name="report_id"),
        dtype="string",
    )
    assert_frame_equal(result, expected)
    source.get.assert_called_once_with("source-1")
    destination.put.assert_called_once_with("model", source_report)


def test_synchronize_bidirectionally_uses_initial_snapshots():
    """Use initial snapshots for bidirectional synchronization."""
    left = FakeProject(
        "local",
        [
            record("left-1", "report-1", "left-only", "2026-01-01"),
            record("left-2", "report-2", "shared", "2026-01-02"),
        ],
        {
            "left-1": report("report-1"),
            "left-2": report("report-2"),
        },
    )
    right = FakeProject(
        "hub",
        [
            record("right-2", "report-2", "another-key", "2026-01-01"),
            record("right-3", "report-3", "right-only", "2026-01-02"),
        ],
        {
            "right-2": report("report-2"),
            "right-3": report("report-3"),
        },
    )

    result = synchronize(left, right, bidirectional=True, dry_run=False)

    expected = pd.DataFrame(
        {
            "key": ["left-only", "right-only", "shared"],
            "direction": ["outbound", "inbound", pd.NA],
            "status": ["transferred", "transferred", "skipped"],
        },
        index=pd.Index(["report-1", "report-3", "report-2"], name="report_id"),
        dtype="string",
    )
    assert_frame_equal(result, expected)
    assert report_ids(left) == {"report-1", "report-2", "report-3"}
    assert report_ids(right) == {"report-1", "report-2", "report-3"}


def test_synchronize_skips_same_id_without_loading_reports():
    """Skip reports with IDs present in both projects without loading them."""
    left = FakeProject(
        "local",
        [record("left", "report-1", "left-key")],
        {"left": report("report-1")},
    )
    right = FakeProject(
        "hub",
        [record("right", "report-1", "right-key")],
        {"right": report("different-state")},
    )

    result = synchronize(left, right, bidirectional=True, dry_run=False)

    assert result.index.tolist() == ["report-1"]
    assert result.loc["report-1", "key"] == "left-key"
    assert pd.isna(result.loc["report-1", "direction"])
    assert result.loc["report-1", "status"] == "skipped"
    left.get.assert_not_called()
    right.get.assert_not_called()


def test_synchronize_allows_different_ids_with_same_key():
    """Allow distinct reports to share a key."""
    left_report = report("report-1")
    left = FakeProject(
        "local",
        [record("left", "report-1", "model")],
        {"left": left_report},
    )
    right = FakeProject(
        "hub",
        [record("right", "report-2", "model")],
        {"right": report("report-2")},
    )

    synchronize(left, right, bidirectional=False, dry_run=False)

    right.put.assert_called_once_with("model", left_report)


def test_synchronize_uses_latest_source_duplicate():
    """Transfer the most recent source record for duplicate report IDs."""
    latest = report("report-1")
    source = FakeProject(
        "local",
        [
            record("old", "report-1", "old-key", "2026-01-01"),
            record("latest", "report-1", "latest-key", "2026-01-02"),
        ],
        {"old": report("report-1"), "latest": latest},
    )
    destination = FakeProject("hub")

    result = synchronize(source, destination, bidirectional=False, dry_run=False)

    assert result.loc["report-1", "key"] == "latest-key"
    source.get.assert_called_once_with("latest")
    destination.put.assert_called_once_with("latest-key", latest)


def test_synchronize_ignores_missing_report_ids():
    """Ignore records without a report ID."""
    identified_report = report("report-1")
    source = FakeProject(
        "local",
        [
            record("unidentified", None, "legacy", "2026-01-01"),
            record("identified", "report-1", "model", "2026-01-02"),
        ],
        {
            "unidentified": report("legacy-report"),
            "identified": identified_report,
        },
    )
    destination = FakeProject("hub")

    result = synchronize(source, destination, bidirectional=False, dry_run=False)

    assert result.index.tolist() == ["report-1"]
    source.get.assert_called_once_with("identified")
    destination.put.assert_called_once_with("model", identified_report)


def test_synchronize_ignores_missing_report_id_column():
    """Treat summaries without report IDs as empty."""
    source = FakeProject(
        "local",
        [{"id": "legacy", "key": "legacy", "date": "2026-01-01"}],
        {"legacy": report("legacy-report")},
    )
    destination = FakeProject("hub")

    result = synchronize(source, destination, bidirectional=False, dry_run=False)

    expected = pd.DataFrame(
        index=pd.Index([], name="report_id", dtype=object),
        columns=pd.Index(["key", "direction", "status"]),
    ).astype("string")
    assert_frame_equal(result, expected)
    source.get.assert_not_called()
    destination.put.assert_not_called()


def test_synchronize_dry_run_does_not_load_or_store_reports():
    """Plan transfers without loading or storing reports."""
    source = FakeProject(
        "local",
        [record("source", "report-1", "model")],
        {"source": report("report-1")},
    )
    destination = FakeProject("mlflow")

    result = synchronize(source, destination, bidirectional=False, dry_run=True)

    assert result.index.tolist() == ["report-1"]
    assert result.loc["report-1", "direction"] == "outbound"
    assert result.loc["report-1", "status"] == "planned"
    source.get.assert_not_called()
    destination.put.assert_not_called()


def test_synchronize_stops_on_first_transfer_error():
    """Stop on a failed transfer and resume the remaining reports later."""
    source = FakeProject(
        "local",
        [
            record("source-1", "report-1", "first", "2026-01-01"),
            record("source-2", "report-2", "second", "2026-01-02"),
        ],
        {
            "source-1": report("report-1"),
            "source-2": report("report-2"),
        },
    )
    destination = FakeProject("hub")
    put_calls = 0

    def fail_second_put(key, transferred_report):
        nonlocal put_calls
        put_calls += 1
        if put_calls == 2:
            raise RuntimeError("upload failed")
        destination._put(key, transferred_report)

    destination.put.side_effect = fail_second_put

    with pytest.raises(RuntimeError, match="upload failed") as exc_info:
        synchronize(source, destination, bidirectional=False, dry_run=False)

    assert exc_info.value.__notes__ == [
        f"Failed to synchronize report 'report-2' from {source} to {destination}."
    ]
    assert source.get.call_count == 2
    assert destination.put.call_count == 2
    assert report_ids(destination) == {"report-1"}

    source.get.reset_mock()
    destination.put.reset_mock(side_effect=True)
    destination.put.side_effect = destination._put

    result = synchronize(source, destination, bidirectional=False, dry_run=False)

    assert result.index.tolist() == ["report-2", "report-1"]
    assert result.loc["report-2", "status"] == "transferred"
    assert result.loc["report-1", "status"] == "skipped"
    source.get.assert_called_once_with("source-2")


@pytest.fixture
def isolated_mlflow_tracking(tmp_path, monkeypatch, mlflow_tracking_uri):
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


@pytest.mark.filterwarnings(
    r"ignore:codecs\.open\(\) is deprecated:DeprecationWarning:mlflow"
)
def test_sync_local_and_mlflow_bidirectionally(tmp_path, isolated_mlflow_tracking):
    """Synchronize local and MLflow projects in both directions."""
    regression_data = make_regression(random_state=42, coef=False)
    X, y = regression_data[0], regression_data[1]
    local_report = cast(EstimatorReport, evaluate(LinearRegression(), X, y))
    mlflow_report = cast(EstimatorReport, evaluate(Ridge(), X, y))
    local = Project(
        name="sync-project",
        mode="local",
        workspace=tmp_path / "local",
    )
    mlflow_project = Project(
        name="sync-project",
        mode="mlflow",
        tracking_uri=isolated_mlflow_tracking,
    )
    local.put("local-model", local_report)
    mlflow_project.put("mlflow-model", mlflow_report)

    dry_run = local.sync(
        mlflow_project,
        bidirectional=True,
        dry_run=True,
    )

    assert set(dry_run["direction"]) == {"outbound", "inbound"}
    assert set(dry_run["status"]) == {"planned"}
    assert len(local.summarize().frame()) == 1
    assert len(mlflow_project.summarize().frame()) == 1

    result = local.sync(
        mlflow_project,
        bidirectional=True,
    )

    assert set(result["status"]) == {"transferred"}
    expected_ids = {str(local_report.id), str(mlflow_report.id)}
    assert set(local.summarize().frame()["report_id"]) == expected_ids
    assert set(mlflow_project.summarize().frame()["report_id"]) == expected_ids

    repeated = local.sync(
        mlflow_project,
        bidirectional=True,
    )

    assert set(repeated.index) == expected_ids
    assert bool(repeated["direction"].isna().all())
    assert set(repeated["status"]) == {"skipped"}

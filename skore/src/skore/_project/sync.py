"""Project synchronization."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import datetime
from typing import TYPE_CHECKING, Any, Literal, cast

import pandas as pd

from skore._project.experiments import STATUS_RANK, ExperimentRecord

if TYPE_CHECKING:
    from skore._project.project import Project


Direction = Literal["outbound", "inbound"]
Status = Literal["planned", "transferred", "skipped"]


def _snapshot(project: Project) -> pd.DataFrame:
    frame = project.summarize().frame()
    if frame.empty or "report_id" not in frame:
        # Treat legacy summaries from before `report_id` was stored as empty snapshots.
        return pd.DataFrame(
            index=pd.Index([], name="report_id", dtype=object),
            columns=pd.Index(["backend_id", "key"]),
        )

    return (
        frame.reset_index("id")
        .rename(columns={"id": "backend_id"})
        .dropna(subset=["report_id"])
        .drop_duplicates(subset=["report_id"], keep="last")
        .set_index("report_id")
    )


def _transfer(
    reports: pd.DataFrame,
    source: Project,
    destination: Project,
) -> None:
    for report_id, row in reports.iterrows():
        try:
            report = source.get(cast(str, row["backend_id"]))
            destination.put(cast(str, row["key"]), report)
        except Exception as exc:
            exc.add_note(
                f"Failed to synchronize report {report_id!r} "
                f"from {source} to {destination}."
            )
            raise


def _build_result_frame(
    reports: pd.DataFrame,
    *,
    direction: Direction | None,
    status: Status,
) -> pd.DataFrame:
    result = reports.loc[:, ["key"]]
    result["direction"] = pd.NA if direction is None else direction
    result["status"] = status
    return result


def _parse_timestamp(value: str | None) -> datetime | None:
    """Parse an ISO 8601 timestamp, accepting a trailing ``Z``."""
    if not value:
        return None
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _later(first: Mapping[str, Any], second: Mapping[str, Any]) -> bool:
    """Return whether ``first`` was written after ``second``."""
    first_time = _parse_timestamp(first.get("updated_at"))
    second_time = _parse_timestamp(second.get("updated_at"))
    if first_time is None:
        return False
    if second_time is None:
        return True
    return first_time > second_time


def _sync_text_records(
    source: Project,
    destination: Project,
    source_record: Mapping[str, Any],
    destination_record: Mapping[str, Any],
    write: Callable[[Project, str, int], object],
    bidirectional: bool,
) -> None:
    """Copy one journal text record so the latest write wins."""
    if (
        _later(source_record, destination_record)
        and source_record["text"] != destination_record["text"]
    ):
        write(destination, source_record["text"], destination_record["version"])
    if (
        bidirectional
        and _later(destination_record, source_record)
        and destination_record["text"] != source_record["text"]
    ):
        write(source, destination_record["text"], source_record["version"])


def _sync_journal_records(
    source: Project, destination: Project, *, bidirectional: bool
) -> None:
    """Copy the journal records so the latest write on each field wins."""
    source_journal = source.journal()
    destination_journal = destination.journal()

    _sync_text_records(
        source,
        destination,
        source_journal["objective"],
        destination_journal["objective"],
        write=lambda project, text, version: project.set_objective(text, version),
        bidirectional=bidirectional,
    )
    _sync_text_records(
        source,
        destination,
        source_journal["context"],
        destination_journal["context"],
        write=lambda project, text, version: project.set_context(text, version),
        bidirectional=bidirectional,
    )

    source_decisions = source_journal["modelling_decisions"]
    destination_decisions = destination_journal["modelling_decisions"]
    if (
        _later(source_decisions, destination_decisions)
        and source_decisions["values"] != destination_decisions["values"]
    ):
        destination.set_modelling_decisions(
            source_decisions["values"], destination_decisions["version"]
        )
    if (
        bidirectional
        and _later(destination_decisions, source_decisions)
        and destination_decisions["values"] != source_decisions["values"]
    ):
        source.set_modelling_decisions(
            destination_decisions["values"], source_decisions["version"]
        )


def _same_experiment_content(first: ExperimentRecord, second: ExperimentRecord) -> bool:
    """Return whether the merge-relevant fields of two records match."""
    return (
        first["status"],
        first["question"],
        first["notes"],
        first["abandon_reason"],
    ) == (
        second["status"],
        second["question"],
        second["notes"],
        second["abandon_reason"],
    )


def _experiment_wins(first: ExperimentRecord, second: ExperimentRecord) -> bool:
    """Return whether ``first`` should win a merge against ``second``."""
    first_rank = STATUS_RANK[first["status"]]
    second_rank = STATUS_RANK[second["status"]]
    if first_rank != second_rank:
        return first_rank < second_rank
    return _later(first, second)


def _write_experiment(destination: Project, winner: ExperimentRecord) -> None:
    """Store the winning experiment record on ``destination``."""
    current = destination._experiment_record(winner["id"])
    if current is None:
        destination._create_experiment(winner)
        return
    if _same_experiment_content(winner, current):
        return
    destination._put_experiment({**winner, "version": current["version"]})


def _sync_experiments(
    source: Project, destination: Project, *, bidirectional: bool
) -> None:
    """Copy experiment rows so the most advanced record wins on each id."""
    source_records = {record["id"]: record for record in source._experiment_records()}
    destination_records = {
        record["id"]: record for record in destination._experiment_records()
    }
    source_ids = set(source_records)
    destination_ids = set(destination_records)

    for record_id in source_ids - destination_ids:
        destination._create_experiment(source_records[record_id])
    if bidirectional:
        for record_id in destination_ids - source_ids:
            source._create_experiment(destination_records[record_id])

    for record_id in source_ids & destination_ids:
        source_record = source_records[record_id]
        destination_record = destination_records[record_id]
        if _experiment_wins(source_record, destination_record):
            _write_experiment(destination, source_record)
        elif bidirectional and _experiment_wins(destination_record, source_record):
            _write_experiment(source, destination_record)


def _synchronize_journal(
    source: Project, destination: Project, *, bidirectional: bool
) -> None:
    """Copy journal records and experiment rows, skipping backends without them."""
    if "mlflow" in (source.mode, destination.mode):
        return
    if not (hasattr(source, "journal") and hasattr(destination, "journal")):
        return
    _sync_journal_records(source, destination, bidirectional=bidirectional)
    _sync_experiments(source, destination, bidirectional=bidirectional)


def synchronize(
    source: Project,
    destination: Project,
    *,
    bidirectional: bool,
    dry_run: bool,
) -> pd.DataFrame:
    """Synchronize two projects."""
    source_reports = _snapshot(source)
    destination_reports = _snapshot(destination)

    outbound_reports = source_reports.loc[
        source_reports.index.difference(destination_reports.index, sort=False)
    ]
    inbound_reports = destination_reports.loc[
        destination_reports.index.difference(source_reports.index, sort=False)
    ]
    skipped_reports = source_reports.loc[
        source_reports.index.intersection(destination_reports.index, sort=False)
    ]

    if not dry_run:
        _transfer(outbound_reports, source, destination)
        if bidirectional:
            _transfer(inbound_reports, destination, source)
        _synchronize_journal(source, destination, bidirectional=bidirectional)

    transfer_status: Status = "planned" if dry_run else "transferred"
    frames = [
        _build_result_frame(
            outbound_reports,
            direction="outbound",
            status=transfer_status,
        ),
    ]
    if bidirectional:
        frames.append(
            _build_result_frame(
                inbound_reports,
                direction="inbound",
                status=transfer_status,
            )
        )
    frames.append(
        _build_result_frame(skipped_reports, direction=None, status="skipped")
    )

    result = pd.concat(frames).reindex(columns=["key", "direction", "status"])
    result = result.rename_axis("report_id")
    return cast(pd.DataFrame, result.astype("string"))

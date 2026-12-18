"""Render a project's journal as markdown.

``render_journal`` reads the project data through a small duck-typed interface
(``name``, ``journal()``, ``experiments()``, and ``summarize()``). It builds one
structured view of the journal (Goal, Project context, Modelling decisions,
History, Backlog, and Ideas) and formats it as markdown. :meth:`Summary.to_markdown`
builds on it, and the skills site renders the markdown as the project journal.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from skore._project.experiments import ExperimentRecord
    from skore._project.types import JournalRecord

# Order of the modelling-decision rows, from the journal spec. Rows whose value
# is ``None`` are omitted from the rendered table; empty strings are kept.
_MODELLING_DECISIONS_ORDER = (
    "prediction_goal",
    "deployment",
    "horizon",
    "gap",
    "generalize_to",
    "known_at_predict",
    "time_role",
    "metric_role",
    "metric",
    "baseline",
    "baseline_note",
    "folds",
)

_CLASSIFICATION_TASKS = frozenset(
    {
        "binary-classification",
        "classification",
        "multiclass-classification",
        "multioutput-binary-classification",
        "multioutput-multiclass-classification",
    }
)
_REGRESSION_TASKS = frozenset({"regression", "multioutput-regression"})


def _headline(metadata: dict[str, Any]) -> str:
    """Return the headline metric of one report, or an empty string."""
    ml_task = metadata.get("ml_task")
    if ml_task in _REGRESSION_TASKS:
        key: str | None = "rmse"
    elif ml_task in _CLASSIFICATION_TASKS:
        key = "roc_auc"
    else:
        key = next(
            (
                candidate
                for candidate in ("rmse", "roc_auc", "log_loss")
                if metadata.get(f"{candidate}_mean") is not None
                or metadata.get(candidate) is not None
            ),
            None,
        )
    if key is None:
        return ""
    value = metadata.get(f"{key}_mean")
    if value is None:
        value = metadata.get(key)
    if value is None:
        return ""
    try:
        text = f"{float(value):.3g}"
    except (TypeError, ValueError):
        text = str(value)
    return f"{key} {text}"


def _source_label(
    record: ExperimentRecord, reports_by_canonical_id: dict[str, dict[str, Any]]
) -> str:
    """Return the source label for an experiment row.

    Rows raised by a check are labelled ``audit:<report>:checks.<code>``, rows
    that derive from another report ``design:<report>``, and rows typed directly
    by a user ``user``.
    """
    source_id = record.get("source_id")
    if check_code := record.get("check_code"):
        report = _report_name(reports_by_canonical_id, source_id) if source_id else "?"
        return f"audit:{report}:checks.{check_code}"
    if source_id:
        return f"design:{_report_name(reports_by_canonical_id, source_id)}"
    return "user"


def _report_name(
    reports_by_canonical_id: dict[str, dict[str, Any]],
    source_id: str,
) -> str:
    """Return the report key for ``source_id``, falling back to the id."""
    if source_id not in reports_by_canonical_id:
        return source_id

    report = reports_by_canonical_id[source_id]

    return str(report.get("key") or source_id)


def _ordered_decisions(values: dict[str, str | None]) -> list[tuple[str, str]]:
    """Return the modelling decisions in display order, dropping null values."""
    ordered = [key for key in _MODELLING_DECISIONS_ORDER if key in values]
    remaining = [key for key in values if key not in _MODELLING_DECISIONS_ORDER]
    rows: list[tuple[str, str]] = []
    for key in ordered + remaining:
        value = values[key]
        if value is not None:
            rows.append((key, value))
    return rows


def _title(key: str) -> str:
    return key.replace("_", " ").capitalize()


def _cell(value: object) -> str:
    """Escape one table cell for markdown."""
    text = str(value) if value is not None else ""
    return text.replace("|", "\\|").replace("\n", "<br>")


def _inline(value: object) -> str:
    """Collapse whitespace in one inline piece of text."""
    return " ".join(str(value).split())


@dataclass
class _JournalData:
    """Structured journal content rendered by the markdown renderer."""

    name: str
    goal: str
    context: str | None
    modelling_decisions: list[tuple[str, str]]
    history: list[dict]
    backlog: list[dict]
    ideas: list[dict]


def _journal_data(project: Any) -> _JournalData | None:
    """Build the structured journal, or ``None`` for a backend without one."""
    try:
        journal: JournalRecord = project.journal()
    except (AttributeError, NotImplementedError):
        # A backend that stores no journal, such as MLflow, has nothing to show.
        return None
    experiments: list[ExperimentRecord] = project.experiments()
    reports: list[dict[str, Any]] = project.summarize()
    reports_by_canonical_id: dict[str, dict[str, Any]] = {
        str(report.get("report_id") or report.get("id")): report for report in reports
    }

    context = journal["context"]["text"] or None

    modelling_decisions = [
        (_title(key), value)
        for key, value in _ordered_decisions(journal["modelling_decisions"]["values"])
    ]

    history = [
        _history_row(record, reports_by_canonical_id)
        for record in sorted(
            (r for r in experiments if r["status"] in ("history", "abandoned")),
            key=lambda r: r["updated_at"],
            reverse=True,
        )
    ]
    backlog = [
        _backlog_row(record, reports_by_canonical_id)
        for record in sorted(
            (r for r in experiments if r["status"] in ("backlog", "running")),
            key=lambda r: (r["created_at"], r["id"]),
        )
    ]
    ideas = [
        _idea_row(record, reports_by_canonical_id)
        for record in sorted(
            (r for r in experiments if r["status"] in ("aside", "discarded")),
            key=lambda r: (r["created_at"], r["id"]),
        )
    ]

    return _JournalData(
        _inline(project.name),
        _inline(journal["objective"]["text"]),
        context,
        modelling_decisions,
        history,
        backlog,
        ideas,
    )


def _history_row(record: ExperimentRecord, reports: dict[str, dict[str, Any]]) -> dict:
    """Build one History row, using the abandon reason for dropped runs."""
    if record["status"] == "abandoned":
        return {
            "question": record["question"],
            "name": record["name"],
            "status": "abandoned",
            "headline": record.get("abandon_reason") or "",
        }
    report = reports.get(record["id"])
    return {
        "question": record["question"],
        "name": record["name"],
        "status": "done",
        "headline": _headline(report) if report is not None else "",
    }


def _backlog_row(record: ExperimentRecord, reports: dict[str, dict[str, Any]]) -> dict:
    """Build one Backlog row."""
    status = "running" if record["status"] == "running" else "waiting"
    return {
        "question": record["question"],
        "name": record["name"],
        "status": status,
        "source": _source_label(record, reports),
    }


def _idea_row(record: ExperimentRecord, reports: dict[str, dict[str, Any]]) -> dict:
    """Build one Ideas row."""
    return {
        "question": record["question"],
        "name": record["name"],
        "status": record["status"],
        "source": _source_label(record, reports),
    }


def _markdown_goal(goal: str) -> str:
    return f"## Goal\n\n{goal}" if goal else ""


def _markdown_context(context: str | None) -> str:
    return f"## Project context\n\n{context}" if context else ""


def _markdown_decisions(modelling_decisions: list[tuple[str, str]]) -> str:
    if not modelling_decisions:
        return ""
    lines = [
        "## Modelling decisions",
        "",
        "| Decision | Value |",
        "|---|---|",
    ]
    lines.extend(
        f"| {_cell(field)} | {_cell(value)} |" for field, value in modelling_decisions
    )
    return "\n".join(lines)


def _markdown_history(history: list[dict]) -> str:
    if not history:
        return ""
    lines = [
        "## History",
        "",
        "| Question | Name | Status | Headline result |",
        "|---|---|---|---|",
    ]
    lines.extend(
        f"| {_cell(row['question'])} | {_cell(row['name'])} | {row['status']} "
        f"| {_cell(row['headline'])} |"
        for row in history
    )
    return "\n".join(lines)


def _markdown_backlog(backlog: list[dict]) -> str:
    if not backlog:
        return ""
    lines = [
        "## Backlog",
        "",
        "| Question | Name | Status | Source |",
        "|---|---|---|---|",
    ]
    lines.extend(
        f"| {_cell(row['question'])} | {_cell(row['name'])} | {row['status']} "
        f"| {_cell(row['source'])} |"
        for row in backlog
    )
    return "\n".join(lines)


def _markdown_ideas(ideas: list[dict]) -> str:
    if not ideas:
        return ""
    lines = [
        "## Ideas",
        "",
        "| Question | Name | Status | Source |",
        "|---|---|---|---|",
    ]
    lines.extend(
        f"| {_cell(row['question'])} | {_cell(row['name'])} | {row['status']} "
        f"| {_cell(row['source'])} |"
        for row in ideas
    )
    return "\n".join(lines)


def render_journal(project: Any) -> str:
    """Render a project's journal as a markdown document.

    The ``project`` argument is a project backend with ``name``,
    ``journal()``, ``experiments()``, and ``summarize()``, as stored on a
    :class:`~skore.Summary`. The document leads with the project name, followed
    by these sections in order: Goal, Project context, Modelling decisions,
    History, Backlog, Ideas. A section is omitted when it has nothing to show.

    Parameters
    ----------
    project : project backend
        The object holding the project data.

    Returns
    -------
    markdown : str
        The rendered journal.
    """
    data = _journal_data(project)
    if data is None:
        return ""

    sections = [
        f"# {data.name}",
        _markdown_goal(data.goal),
        _markdown_context(data.context),
        _markdown_decisions(data.modelling_decisions),
        _markdown_history(data.history),
        _markdown_backlog(data.backlog),
        _markdown_ideas(data.ideas),
    ]
    return "\n\n".join(section for section in sections if section)

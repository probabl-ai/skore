"""Render a project's journal as markdown and HTML.

``render_journal`` and ``render_journal_html`` read the project data through a
small duck-typed interface (``name``, ``journal()``, ``experiments()``, and
``summarize()``). They build one structured view of the journal (Status,
Project context, Modelling decisions, History, Backlog, and Ideas) and format
it either as markdown or, via a Jinja template, as HTML. :meth:`Summary.to_markdown`
and the summary HTML representation build on them, and the skills site renders
the markdown as the project journal.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from skore._utils.repr.html_repr import render_template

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

# The statuses whose records feed the derived "Status" section.
_LAST_EXPERIMENT_STATUSES = frozenset({"running", "history", "abandoned"})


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
                if metadata.get(candidate) is not None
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
    that derive from another report or experiment ``design:<report>``, and rows
    typed directly by a user ``user``.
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


def _last_experiment(records: list[ExperimentRecord]) -> ExperimentRecord | None:
    """Return the most recently updated terminal or running experiment."""
    candidates = [
        record for record in records if record["status"] in _LAST_EXPERIMENT_STATUSES
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda record: record["updated_at"])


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
    """Structured journal content shared by the markdown and HTML renderers."""

    status: list[tuple[str, str]]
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
    ml_task = reports[0]["ml_task"] if reports else None

    project_line = _inline(project.name)
    if ml_task:
        project_line += f" ({_inline(ml_task)})"
    status = [("Project / dataset", project_line)]
    status.append(("Goal", _inline(journal["objective"]["text"])))
    last = _last_experiment(experiments)
    if last is not None:
        status.append(
            ("Last experiment", f"{_inline(last['name'])} ({last['status']})")
        )
        report = reports_by_canonical_id.get(last["id"])
        if report is not None:
            status.append(("Last result", _headline(report)))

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

    return _JournalData(status, context, modelling_decisions, history, backlog, ideas)


def _history_row(record: ExperimentRecord, reports: dict[str, dict[str, Any]]) -> dict:
    """Build one History row, using the abandon reason for dropped runs."""
    if record["status"] == "abandoned":
        return {
            "name": record["name"],
            "intent": record["question"],
            "status": "abandoned",
            "headline": record.get("abandon_reason") or "",
            "report": "",
            "notes": record.get("notes") or "",
        }
    report = reports.get(record["id"])
    return {
        "name": record["name"],
        "intent": record["question"],
        "status": "done",
        "headline": _headline(report) if report is not None else "",
        "report": record["name"],
        "notes": record.get("notes") or "",
    }


def _backlog_row(record: ExperimentRecord, reports: dict[str, dict[str, Any]]) -> dict:
    """Build one Backlog row."""
    status = "running" if record["status"] == "running" else "waiting"
    return {
        "question": record["question"],
        "status": status,
        "source": _source_label(record, reports),
    }


def _idea_row(record: ExperimentRecord, reports: dict[str, dict[str, Any]]) -> dict:
    """Build one Ideas row."""
    return {
        "question": record["question"],
        "status": record["status"],
        "experiment": record["name"],
        "source": _source_label(record, reports),
    }


def _markdown_status(status: list[tuple[str, str]]) -> str:
    lines = ["## Status"]
    lines.extend(f"- {field}: {_inline(value)}" for field, value in status)
    return "\n".join(lines)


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
        f"| {field} | {_cell(value)} |" for field, value in modelling_decisions
    )
    return "\n".join(lines)


def _markdown_history(history: list[dict]) -> str:
    if not history:
        return ""
    lines = [
        "## History",
        "",
        "| Name | Intent | Status | Headline result | Report | Notes |",
        "|---|---|---|---|---|---|",
    ]
    lines.extend(
        f"| {_cell(row['name'])} | {_cell(row['intent'])} | {row['status']} "
        f"| {_cell(row['headline'])} | {_cell(row['report'])} | {_cell(row['notes'])} |"
        for row in history
    )
    return "\n".join(lines)


def _markdown_backlog(backlog: list[dict]) -> str:
    if not backlog:
        return ""
    lines = [
        "## Backlog",
        "",
        "| Item | Status | Source |",
        "|---|---|---|",
    ]
    lines.extend(
        f"| {_cell(row['question'])} | {row['status']} | {_cell(row['source'])} |"
        for row in backlog
    )
    return "\n".join(lines)


def _markdown_ideas(ideas: list[dict]) -> str:
    if not ideas:
        return ""
    lines = [
        "## Ideas",
        "",
        "| Question | Status | Experiment | Source |",
        "|---|---|---|---|",
    ]
    lines.extend(
        f"| {_cell(row['question'])} | {row['status']} | {_cell(row['experiment'])} "
        f"| {_cell(row['source'])} |"
        for row in ideas
    )
    return "\n".join(lines)


def render_journal(project: Any) -> str:
    """Render a project's journal as a markdown document.

    The ``project`` argument is a project backend with ``name``,
    ``journal()``, ``experiments()``, and ``summarize()``, as stored on a
    :class:`~skore.Summary`. The sections appear in this order: Status,
    Project context, Modelling decisions, History, Backlog, Ideas. A section is
    omitted when it has nothing to show.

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
        _markdown_status(data.status),
        _markdown_context(data.context),
        _markdown_decisions(data.modelling_decisions),
        _markdown_history(data.history),
        _markdown_backlog(data.backlog),
        _markdown_ideas(data.ideas),
    ]
    return "\n\n".join(section for section in sections if section)


def render_journal_html(project: Any) -> str:
    """Render a project's journal as HTML for the summary representation."""
    data = _journal_data(project)
    if data is None:
        return ""
    return render_template(
        "project/journal.html.j2",
        {
            "status": data.status,
            "context": data.context,
            "modelling_decisions": data.modelling_decisions,
            "history": data.history,
            "backlog": data.backlog,
            "ideas": data.ideas,
        },
    )

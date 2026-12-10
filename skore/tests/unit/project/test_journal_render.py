"""Rendering of the project journal."""

from pathlib import Path

from sklearn.datasets import make_regression
from sklearn.linear_model import LinearRegression

from skore import Project
from skore._project.journal import render_journal, render_journal_html
from skore.agent import create_experiment


def _project(tmp_path: Path) -> Project:
    return Project(name="demo", mode="local", workspace=tmp_path)


def _backend(project: Project) -> object:
    return project.summarize().project


def _record(
    record_id: str,
    *,
    status: str = "backlog",
    source_id: str | None = None,
    check_code: str | None = None,
) -> dict:
    return {
        "id": record_id,
        "name": record_id,
        "status": status,
        "question": "A question?",
        "notes": None,
        "source_id": source_id,
        "check_code": check_code,
        "abandon_reason": None,
        "version": 1,
        "created_at": "2026-01-01T00:00:00",
        "updated_at": "2026-01-01T00:00:00",
    }


class _FakeBackend:
    """A duck-typed backend that feeds render_journal without a real project."""

    name = "demo"

    def __init__(self, records: list[dict], reports: list[dict]) -> None:
        self._records = records
        self._reports = reports
        self._journal = {
            "objective": {"text": "", "version": 0, "updated_at": None},
            "context": {"text": "", "version": 0, "updated_at": None},
            "modelling_decisions": {"values": {}, "version": 0, "updated_at": None},
        }

    def journal(self) -> dict:
        return self._journal

    def experiments(self) -> list[dict]:
        return self._records

    def summarize(self) -> list[dict]:
        return self._reports


def _fake_backend(records: list[dict], reports: list[dict]) -> _FakeBackend:
    """Build a duck-typed backend for render_journal unit tests."""
    return _FakeBackend(records, reports)


def test_section_order_and_modelling_decisions(tmp_path):
    """Sections appear in order, null decisions are dropped, blanks stay."""
    project = _project(tmp_path)
    journal = project.journal()
    project.set_objective("Predict prices.", journal["objective"]["version"])
    project.set_context("Business context.", journal["context"]["version"])
    project.set_modelling_decisions(
        {
            "prediction_goal": "estimate",
            "metric": "rmse",
            "horizon": None,
            "baseline_note": "",
        },
        version=journal["modelling_decisions"]["version"],
    )
    create_experiment(project, "todo", "To do?", status="backlog")
    create_experiment(project, "idea", "Idea?", status="aside")
    abandoned = create_experiment(project, "done", "Done?", status="backlog")
    abandoned.start().abandon("No longer relevant.")
    markdown = render_journal(_backend(project))

    status = markdown.index("## Status")
    context = markdown.index("## Project context")
    decisions = markdown.index("## Modelling decisions")
    history = markdown.index("## History")
    backlog = markdown.index("## Backlog")
    ideas = markdown.index("## Ideas")
    assert status < context < decisions < history < backlog < ideas

    # ``horizon`` (None) is omitted, ``baseline_note`` (empty) stays.
    assert "| Horizon |" not in markdown
    assert "| Baseline note |  |" in markdown
    assert "| Metric | rmse |" in markdown
    assert "| Prediction goal | estimate |" in markdown


def test_empty_sections_are_omitted(tmp_path):
    """A project with only an objective shows Status, no other sections."""
    project = _project(tmp_path)
    project.set_objective("Predict prices.", 0)
    markdown = render_journal(_backend(project))
    assert "## Status" in markdown
    assert "- Goal: Predict prices." in markdown
    for section in (
        "Project context",
        "Modelling decisions",
        "History",
        "Backlog",
        "Ideas",
    ):
        assert f"## {section}" not in markdown


def test_status_is_derived_from_project_and_last_experiment(tmp_path):
    """Status shows the project, ml_task, objective, and last experiment."""
    X, y = make_regression(n_samples=200, n_features=5, random_state=0)
    project = _project(tmp_path)
    project.set_objective("Predict prices.", 0)
    experiment = create_experiment(
        project, "baseline", "Fit a baseline?", status="backlog"
    )
    experiment.run(LinearRegression(), X, y, splitter=0.5)

    markdown = render_journal(_backend(project))
    assert "- Project / dataset: demo (regression)" in markdown
    assert "- Goal: Predict prices." in markdown
    assert "- Last experiment: baseline (history)" in markdown
    assert "- Last result: rmse " in markdown


def test_history_abandoned_rows_show_reason(tmp_path):
    """Abandoned experiments show their reason in the headline column."""
    project = _project(tmp_path)
    running = create_experiment(
        project, "drop-me", "Will be dropped?", status="backlog"
    )
    running.start().abandon("Data were unavailable.")

    markdown = render_journal(_backend(project))
    history_table = markdown[markdown.index("## History") :]
    row = "| drop-me | Will be dropped? | abandoned | Data were unavailable. |  |"
    assert row in history_table


def test_backlog_and_ideas_tables(tmp_path):
    """Backlog and ideas list their rows without numbers."""
    project = _project(tmp_path)
    create_experiment(project, "first", "Do the first thing?", status="backlog")
    create_experiment(project, "idea", "Consider an idea?", status="aside")

    markdown = render_journal(_backend(project))
    backlog = markdown[markdown.index("## Backlog") : markdown.index("## Ideas")]
    assert "| Do the first thing? | waiting | user |" in backlog
    ideas = markdown[markdown.index("## Ideas") :]
    assert "| Consider an idea? | aside | idea | user |" in ideas
    # No B<n> backlog numbers.
    assert "B1" not in markdown and "B2" not in markdown


def test_to_markdown_renders_journal_then_reports(tmp_path):
    """Summary.to_markdown renders the journal followed by the report table."""
    X, y = make_regression(n_samples=200, n_features=5, random_state=0)
    project = _project(tmp_path)
    project.set_objective("Predict prices.", 0)
    experiment = create_experiment(
        project, "baseline", "Fit a baseline?", status="backlog"
    )
    experiment.run(LinearRegression(), X, y, splitter=0.5)

    markdown = project.summarize().to_markdown()
    assert "## Status" in markdown
    assert "# Reports" in markdown
    reports = markdown[markdown.index("# Reports") :]
    # Internal columns are not shown.
    assert "local_path" not in reports
    assert "| key |" in reports


def test_html_repr_renders_journal(tmp_path):
    """The HTML representation embeds the rendered journal."""
    project = _project(tmp_path)
    project.set_context("Business context.", 0)
    html = project.summarize()._html_repr()
    assert "Project context" in html
    assert "Business context." in html


def test_headline_uses_roc_auc_for_classification():
    """A classification report headlines its ROC AUC."""
    backend = _fake_backend(
        [_record("e", status="history")],
        [
            {
                "id": "e",
                "report_id": "e",
                "ml_task": "binary-classification",
                "roc_auc": 0.9,
                "roc_auc_mean": None,
                "key": "e",
            }
        ],
    )
    markdown = render_journal(backend)
    assert "- Last result: roc_auc 0.9" in markdown


def test_headline_falls_back_to_first_available_metric_for_unknown_task():
    """An unknown task picks the first metric present on the report."""
    backend = _fake_backend(
        [_record("e", status="history")],
        [
            {
                "id": "e",
                "report_id": "e",
                "ml_task": "clustering",
                "log_loss": 0.5,
                "key": "e",
            }
        ],
    )
    markdown = render_journal(backend)
    assert "- Last result: log_loss 0.5" in markdown


def test_headline_is_empty_when_no_metric_is_known():
    """A report without any known metric leaves the last result blank."""
    backend = _fake_backend(
        [_record("e", status="history")],
        [{"id": "e", "report_id": "e", "ml_task": "clustering", "key": "e"}],
    )
    markdown = render_journal(backend)
    assert "- Last result: " in markdown


def test_headline_is_empty_when_the_metric_value_is_null():
    """A regression report with no rmse value leaves the last result blank."""
    backend = _fake_backend(
        [_record("e", status="history")],
        [{"id": "e", "report_id": "e", "ml_task": "regression", "key": "e"}],
    )
    markdown = render_journal(backend)
    assert "- Last result: " in markdown


def test_headline_keeps_a_ragged_metric_as_text():
    """A metric that is not a number renders as its raw text."""
    backend = _fake_backend(
        [_record("e", status="history")],
        [
            {
                "id": "e",
                "report_id": "e",
                "ml_task": "regression",
                "rmse": "n/a",
                "key": "e",
            }
        ],
    )
    markdown = render_journal(backend)
    assert "- Last result: rmse n/a" in markdown


def test_source_labels_audit_design_and_user():
    """Backlog rows carry their derived source label."""
    backend = _fake_backend(
        [
            _record("a", source_id="report-1", check_code="LowScore"),
            _record("b", source_id="report-1"),
            _record("c"),
        ],
        [],
    )
    markdown = render_journal(backend)
    assert "| audit:report-1:checks.LowScore |" in markdown
    assert "| design:report-1 |" in markdown
    assert "| user |" in markdown


def test_source_label_resolves_the_report_name():
    """A source id that matches a report uses that report's key."""
    backend = _fake_backend(
        [_record("a", source_id="e", check_code="Tip")],
        [
            {
                "id": "e",
                "report_id": "e",
                "ml_task": "regression",
                "rmse": 1.0,
                "key": "my-model",
            }
        ],
    )
    markdown = render_journal(backend)
    assert "| audit:my-model:checks.Tip |" in markdown


def test_source_label_audit_without_source_uses_placeholder():
    """A check with no source id falls back to a placeholder name."""
    backend = _fake_backend([_record("a", check_code="LowScore")], [])
    markdown = render_journal(backend)
    assert "| audit:?:checks.LowScore |" in markdown


def test_render_journal_html_empty_without_journal():
    """A backend with no journal renders nothing, not an error."""
    no_journal = type(
        "NoJournal",
        (),
        {"name": "demo", "experiments": lambda: [], "summarize": lambda: []},
    )()
    assert render_journal(no_journal) == ""
    assert render_journal_html(no_journal) == ""

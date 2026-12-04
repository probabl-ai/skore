"""Experiment collection stored beside a project's reports."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, TypedDict, cast, get_args

from pandas import DataFrame

from skore import CrossValidationReport, EstimatorReport, evaluate
from skore._exceptions import JournalConflictError

if TYPE_CHECKING:
    from skore._project.project import Project

ExperimentStatus = Literal[
    "aside", "discarded", "backlog", "running", "history", "abandoned"
]
OnSameStatus = Literal["noop", "conflict", "write"]


class ExperimentRecord(TypedDict):
    """Stored fields of one experiment.

    An :class:`Experiment` handle holds one record, plus the project and the
    transition methods. Backends exchange this dict. A write returns a new
    handle and leaves the record on the previous handle unchanged.
    """

    id: str
    name: str
    status: ExperimentStatus
    question: str
    plan: str | None
    source_id: str | None
    check_code: str | None
    abandon_reason: str | None
    version: int
    created_at: str
    updated_at: str


EXPERIMENT_COLUMNS = (
    "id",
    "name",
    "status",
    "question",
    "plan",
    "source_id",
    "check_code",
    "abandon_reason",
    "version",
    "created_at",
    "updated_at",
)
TRIAGE_STATUSES = frozenset({"aside", "discarded"})
PLAN_STATUSES = frozenset({"aside", "backlog", "running"})
RUN_STATUSES = frozenset({"backlog", "running"})
_TRANSITIONS = frozenset(
    {
        ("aside", "discarded"),
        ("discarded", "aside"),
        ("aside", "backlog"),
        ("backlog", "running"),
        ("running", "backlog"),
        ("running", "abandoned"),
        ("running", "history"),
    }
)


def normalize_record(
    record: ExperimentRecord | dict[str, Any],
) -> ExperimentRecord:
    """Return the record in stored form, with text stripped and blanks rejected."""
    status = record["status"]
    if status not in get_args(ExperimentStatus):
        raise ValueError(
            f"Unknown experiment status {status!r}. Expected one of "
            f"{sorted(get_args(ExperimentStatus))}."
        )
    name = str(record["name"]).strip()
    question = str(record["question"]).strip()
    if not name:
        raise ValueError("An experiment name is required.")
    if not question:
        raise ValueError("An experiment question is required.")
    optional: dict[str, str | None] = {}
    for key in ("plan", "source_id", "check_code", "abandon_reason"):
        value = record.get(key)
        if value is None:
            optional[key] = None
        else:
            stripped = str(value).strip()
            if not stripped:
                raise ValueError(f"Experiment {key!r} cannot be blank.")
            optional[key] = stripped
    if status == "abandoned" and optional["abandon_reason"] is None:
        raise ValueError("abandon() requires a reason.")
    return {
        "id": str(record["id"]),
        "name": name,
        "status": status,
        "question": question,
        "plan": optional["plan"],
        "source_id": optional["source_id"],
        "check_code": optional["check_code"],
        "abandon_reason": optional["abandon_reason"],
        "version": int(record["version"]),
        "created_at": str(record["created_at"]),
        "updated_at": str(record["updated_at"]),
    }


def is_transition_allowed(current: ExperimentStatus, new: ExperimentStatus) -> bool:
    """Return whether a record in ``current`` may move to ``new``."""
    if current == new:
        return current in PLAN_STATUSES
    return (current, new) in _TRANSITIONS


@dataclass(frozen=True)
class Experiment:
    """One experiment stored in a project.

    Callers do not construct this object. :func:`skore.agent.create_experiment`
    appends a record and returns the handle. :meth:`Experiments.get` returns one
    as well. Each write returns a new handle; the previous one is stale.

    ``status`` is one of ``"aside"``, ``"discarded"``, ``"backlog"``,
    ``"running"``, ``"history"``, and ``"abandoned"``.

    Attributes
    ----------
    id : str
        The UUID7 of this experiment. Once :meth:`run` stores a report, that
        report carries the same id.
    name : str
        The key under which :meth:`run` stores the report.
    status : ExperimentStatus
        Where this experiment sits.
    question : str
        The question this experiment is meant to answer.
    plan : str or None
        How to run this experiment, or ``None`` when it has no plan yet.
    source_id : str or None
        The report or experiment id that raised this record, when one did.
    check_code : str or None
        The check code that raised this record, when one did.
    abandon_reason : str or None
        Why this experiment was abandoned, or ``None`` otherwise.
    version : int
        The version this handle was read from. Writes send it back.
    created_at : str
        When this experiment was created, as an ISO 8601 timestamp.
    updated_at : str
        When this experiment was last written, as an ISO 8601 timestamp.
    """

    _project: Project = field(repr=False, compare=False)
    id: str
    name: str
    status: ExperimentStatus
    question: str
    plan: str | None
    source_id: str | None
    check_code: str | None
    abandon_reason: str | None
    version: int
    created_at: str
    updated_at: str

    @property
    def _record(self) -> ExperimentRecord:
        return cast(
            ExperimentRecord,
            {column: getattr(self, column) for column in EXPERIMENT_COLUMNS},
        )

    def decide(self, status: ExperimentStatus) -> Experiment:
        """Move this experiment between ``aside`` and ``discarded``.

        Moving a record to the status it already has does not write.

        Parameters
        ----------
        status : {"aside", "discarded"}
            The triage status to store.

        Returns
        -------
        experiment : Experiment
            The handle after the call.
        """
        if status not in TRIAGE_STATUSES or self.status not in TRIAGE_STATUSES:
            raise ValueError(
                f"Cannot decide an experiment from {self.status!r} to {status!r}. "
                "decide() only moves between 'aside' and 'discarded'."
            )
        return self._project._update_experiment(
            {**self._record, "status": status}, on_same_status="noop"
        )

    def promote(self, plan: str | None = None) -> Experiment:
        """Move an ``aside`` experiment to the backlog.

        ``plan`` is optional. Promoting a record that is already in the backlog
        does not write, and a plan passed to that call is ignored.

        Parameters
        ----------
        plan : str or None, default=None
            How the experiment will be run. Replaces the stored plan when given.

        Returns
        -------
        experiment : Experiment
            The handle after the call.
        """
        if self.status not in {"aside", "backlog"}:
            raise ValueError(
                f"Cannot promote an experiment from {self.status!r}. "
                "Promote an experiment that is 'aside'."
            )
        record = {**self._record, "status": "backlog"}
        if plan is not None:
            text = plan.strip()
            if not text:
                raise ValueError("promote() does not accept a blank plan.")
            record["plan"] = text
        return self._project._update_experiment(record, on_same_status="noop")

    def update_plan(self, plan: str) -> Experiment:
        """Replace the plan while the experiment is not finished.

        The plan can change in ``aside``, ``backlog``, and ``running``. It is
        frozen once the experiment is ``history`` or ``abandoned``.

        Parameters
        ----------
        plan : str
            The new plan. A blank plan is rejected.

        Returns
        -------
        experiment : Experiment
            The handle after the plan is stored.
        """
        text = plan.strip()
        if not text:
            raise ValueError("A plan cannot be blank.")
        if self.status not in PLAN_STATUSES:
            raise ValueError(
                f"Cannot update the plan of an experiment in status {self.status!r}."
            )
        return self._project._update_experiment({**self._record, "plan": text})

    def start(self) -> Experiment:
        """Move a backlog experiment to ``running``.

        A second start, including one whose handle already says ``running``,
        raises :class:`JournalConflictError`.

        Returns
        -------
        experiment : Experiment
            The handle after the record is running.
        """
        if self.status not in {"backlog", "running"}:
            raise ValueError(
                f"Cannot start an experiment from {self.status!r}. "
                "start() requires the backlog."
            )
        return self._project._update_experiment(
            {**self._record, "status": "running"}, on_same_status="conflict"
        )

    def release(self) -> Experiment:
        """Move a running experiment back to the backlog.

        Returns
        -------
        experiment : Experiment
            The handle after the record is in the backlog.
        """
        if self.status != "running":
            raise ValueError(
                f"Cannot release an experiment from {self.status!r}. "
                "release() requires a running experiment."
            )
        return self._project._update_experiment({**self._record, "status": "backlog"})

    def abandon(self, reason: str) -> Experiment:
        """Move a running experiment to ``abandoned`` and store ``reason``.

        Parameters
        ----------
        reason : str
            Why the experiment was dropped. A blank reason is rejected.

        Returns
        -------
        experiment : Experiment
            The handle after the record is abandoned.
        """
        text = reason.strip()
        if not text:
            raise ValueError("abandon() requires a reason.")
        if self.status != "running":
            raise ValueError(
                f"Cannot abandon an experiment from {self.status!r}. "
                "abandon() requires a running experiment."
            )
        return self._project._update_experiment(
            {**self._record, "status": "abandoned", "abandon_reason": text}
        )

    def run(
        self,
        estimator: Any,
        X: Any = None,
        y: Any = None,
        **evaluate_kwargs: Any,
    ) -> EstimatorReport | CrossValidationReport:
        """Evaluate ``estimator`` and store the report under this experiment's id.

        From the backlog, the record is moved to ``running`` first. A failure of
        evaluation or storage then moves that record back to the backlog. A
        record that was already running stays running when evaluation or
        storage fails. On success the record moves to ``history``. The plan is
        copied into the report context and left unchanged on the record.

        Parameters
        ----------
        estimator : estimator
            The scikit-learn compatible estimator to evaluate.
        X : array-like, default=None
            The data to evaluate on.
        y : array-like, default=None
            The target.
        **evaluate_kwargs : dict
            Extra keyword arguments passed to :func:`~skore.evaluate`.

        Returns
        -------
        report : EstimatorReport or CrossValidationReport
            The report stored in the project. Its id is this experiment's id.
        """
        if self.status not in RUN_STATUSES:
            raise ValueError(
                f"Cannot run an experiment from {self.status!r}. "
                "run() requires the backlog or a running experiment."
            )
        current = self.start() if self.status == "backlog" else self
        stored = current._project.experiments.get(current.id)
        if stored.version != current.version:
            raise JournalConflictError(
                f"Experiment {current.name!r} changed since it was read.",
                current=stored._record,
            )
        try:
            report = evaluate(estimator, X, y, **evaluate_kwargs)
            if not isinstance(report, EstimatorReport | CrossValidationReport):
                raise TypeError("run() stores an estimator or cross-validation report.")
            report._metadata["id"] = current.id
            current._project.put(current.name, report, context=current.plan)
        except Exception:
            if self.status == "backlog":
                current.release()
            raise
        current._project._update_experiment({**current._record, "status": "history"})
        return report


class Experiments:
    """The experiments stored in one project.

    Obtain this collection from :attr:`Project.experiments`. Every read asks
    the backend again.
    """

    def __init__(self, project: Project) -> None:
        self._project = project

    def frame(self) -> DataFrame:
        """Return the stored columns, one row per experiment, ordered by creation time.

        The columns are ``id``, ``name``, ``status``, ``question``, ``plan``,
        ``source_id``, ``check_code``, ``abandon_reason``, ``version``,
        ``created_at``, and ``updated_at``. An empty project returns a frame
        with those columns and no rows.

        Returns
        -------
        frame : pandas.DataFrame
            One row per experiment.
        """
        records = sorted(
            self._project._experiment_records(),
            key=lambda record: (record["created_at"], record["id"]),
        )
        if not records:
            return DataFrame(columns=list(EXPERIMENT_COLUMNS))
        return DataFrame.from_records(records, columns=list(EXPERIMENT_COLUMNS))

    def get(self, id: str) -> Experiment:
        """Get an Experiment by its id.

        Parameters
        ----------
        id : str
            The ``id`` of a stored experiment.

        Returns
        -------
        experiment : Experiment
            The handle for that record.
        """
        record = self._project._experiment_record(str(id))
        if record is None:
            raise KeyError(id)
        return Experiment(self._project, **record)

"""Versioned objective, context, and modelling decisions on a project."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, TypedDict, get_args

if TYPE_CHECKING:
    from skore._project.project import Project

ModellingDecisionsStatus = Literal["missing", "draft", "locked"]


class ProjectTextRecord(TypedDict):
    """One versioned text record, the objective or the context."""

    text: str
    version: int
    updated_at: str | None


class ModellingDecisionsRecord(TypedDict):
    """The modelling decisions stored on a project."""

    status: ModellingDecisionsStatus
    revised_on: str | None
    values: dict[str, str | None]
    version: int
    updated_at: str | None


class JournalRecord(TypedDict):
    """The project-level journal records."""

    objective: ProjectTextRecord
    context: ProjectTextRecord
    modelling_decisions: ModellingDecisionsRecord


class _Missing:
    """Marks a modelling-decision field the caller left out."""


_MISSING = _Missing()


class ProjectText:
    """A versioned text record on a project.

    ``Project.objective`` and ``Project.context`` return this handle. It
    carries the text and version it was read from. ``update`` returns a new
    handle. A write based on a stale version raises ``JournalConflictError``.
    """

    def __init__(
        self,
        project: Project,
        kind: Literal["objective", "context"],
        record: ProjectTextRecord,
    ) -> None:
        self._project = project
        self._kind = kind
        self._record = record

    @property
    def text(self) -> str:
        """The stored text, or ``""`` when nothing has been written."""
        return self._record["text"]

    @property
    def version(self) -> int:
        """The version this handle was read from. Writes send it back."""
        return self._record["version"]

    def update(self, text: str) -> ProjectText:
        """Replace the text and return the handle for the stored record.

        Parameters
        ----------
        text : str
            The text to store. An empty string clears the record.

        Returns
        -------
        record : ProjectText
            The handle after the write.
        """
        if not isinstance(text, str):
            raise TypeError(f"text must be a string (found '{type(text)}').")
        if self._kind == "objective":
            stored = self._project._write_objective(text, self.version)
        else:
            stored = self._project._write_context(text, self.version)
        return ProjectText(self._project, self._kind, stored)


class ModellingDecisions:
    """The modelling decisions stored on a project.

    ``Project.modelling_decisions`` returns this handle. ``values`` maps each
    decision name to a string or ``None``. ``None`` means the field does not
    apply and is kept in the stored map. ``update`` returns a new handle. A
    write based on a stale version raises ``JournalConflictError``.
    """

    def __init__(self, project: Project, record: ModellingDecisionsRecord) -> None:
        self._project = project
        self._record = record

    @property
    def status(self) -> ModellingDecisionsStatus:
        """``"missing"``, ``"draft"``, or ``"locked"``."""
        return self._record["status"]

    @property
    def revised_on(self) -> str | None:
        """The revision date, or ``None`` when the decisions have no date."""
        return self._record["revised_on"]

    @property
    def values(self) -> dict[str, str | None]:
        """A copy of the stored map. ``None`` entries are kept."""
        return dict(self._record["values"])

    @property
    def version(self) -> int:
        """The version this handle was read from. Writes send it back."""
        return self._record["version"]

    def update(
        self,
        *,
        status: ModellingDecisionsStatus | None = None,
        revised_on: str | None | _Missing = _MISSING,
        values: dict[str, str | None] | None = None,
    ) -> ModellingDecisions:
        """Replace the given fields and return the handle for the stored record.

        Omitted fields keep their stored value. Passing ``revised_on=None``
        clears the date. A call with no arguments does not write.

        Parameters
        ----------
        status : {"missing", "draft", "locked"} or None, default=None
            The status to store. ``None`` keeps the stored status.
        revised_on : str or None, optional
            The revision date. Omit it to keep the stored date.
        values : dict or None, default=None
            The map to store. ``None`` as a value is kept. ``None`` as the
            argument keeps the stored map.

        Returns
        -------
        decisions : ModellingDecisions
            The handle after the call.
        """
        if status is None and revised_on is _MISSING and values is None:
            return self
        if status is None:
            new_status = self.status
        elif status not in get_args(ModellingDecisionsStatus):
            raise ValueError(
                f"Unknown modelling decisions status {status!r}. "
                f"Expected one of {sorted(get_args(ModellingDecisionsStatus))}."
            )
        else:
            new_status = status
        if revised_on is _MISSING:
            new_revised = self.revised_on
        elif revised_on is None:
            new_revised = None
        elif isinstance(revised_on, str):
            new_revised = revised_on.strip() or None
        else:
            raise TypeError(
                f"revised_on must be a string or None (found '{type(revised_on)}')."
            )
        if values is None:
            new_values = dict(self._record["values"])
        elif not isinstance(values, dict):
            raise TypeError(f"values must be a dictionary (found '{type(values)}').")
        else:
            new_values = {}
            for key, value in values.items():
                if not isinstance(key, str):
                    raise TypeError(
                        "Modelling decision keys must be strings "
                        f"(found '{type(key)}')."
                    )
                if value is not None and not isinstance(value, str):
                    raise TypeError(
                        "Modelling decision values must be strings or None "
                        f"(found '{type(value)}' for {key!r})."
                    )
                new_values[key] = value
        stored = self._project._write_modelling_decisions(
            {
                "status": new_status,
                "revised_on": new_revised,
                "values": new_values,
                "version": self.version,
                "updated_at": self._record["updated_at"],
            }
        )
        return ModellingDecisions(self._project, stored)

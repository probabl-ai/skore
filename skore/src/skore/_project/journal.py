"""Versioned objective, context, and modelling decisions on a project."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, TypedDict

if TYPE_CHECKING:
    from skore._project.project import Project


class ProjectTextRecord(TypedDict):
    """One versioned text record, the objective or the context."""

    text: str
    version: int
    updated_at: str | None


class ModellingDecisionsRecord(TypedDict):
    """The modelling decisions stored on a project."""

    values: dict[str, str | None]
    version: int
    updated_at: str | None


class JournalRecord(TypedDict):
    """The project-level journal records."""

    objective: ProjectTextRecord
    context: ProjectTextRecord
    modelling_decisions: ModellingDecisionsRecord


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
    def values(self) -> dict[str, str | None]:
        """A copy of the stored map. ``None`` entries are kept."""
        return dict(self._record["values"])

    @property
    def version(self) -> int:
        """The version this handle was read from. Writes send it back."""
        return self._record["version"]

    def update(self, values: dict[str, str | None]) -> ModellingDecisions:
        """Replace the stored map and return the handle for the stored record.

        Parameters
        ----------
        values : dict[str, str or None]
            The map to store. ``None`` values are kept.

        Returns
        -------
        decisions : ModellingDecisions
            The handle after the write.
        """
        if not isinstance(values, dict):
            raise TypeError(f"values must be a dictionary (found '{type(values)}').")
        new_values: dict[str, str | None] = {}
        for key, value in values.items():
            if not isinstance(key, str):
                raise TypeError(
                    f"Modelling decision keys must be strings (found '{type(key)}')."
                )
            if value is not None and not isinstance(value, str):
                raise TypeError(
                    "Modelling decision values must be strings or None "
                    f"(found '{type(value)}' for {key!r})."
                )
            new_values[key] = value
        stored = self._project._write_modelling_decisions(new_values, self.version)
        return ModellingDecisions(self._project, stored)

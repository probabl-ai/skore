"""Custom exceptions."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from skore._project.experiments import ExperimentRecord
    from skore._project.journal import ModellingDecisionsRecord, ProjectTextRecord


class InvalidProjectNameError(Exception):
    """The project name does not fit with one or more of the project name rules.

    - The project name must start with an alphanumeric character, and must not contain
    special characters other than '_' (underscore) and '-' (hyphen).
    - The project name must be at most 255 characters long (including ".skore").
    - The project name must not be a reserved OS file name.
    For example, CON, AUX, NUL... on Windows.
    """


class ProjectCreationError(Exception):
    """Project creation failed."""


class ProjectPermissionError(Exception):
    """Permissions in the directory do not allow creating a file."""


class ProjectLoadError(Exception):
    """Failed to load project."""


class JournalConflictError(RuntimeError):
    """A journal write was based on an outdated record.

    Attributes
    ----------
    current : dict
        The stored record. An experiment record includes ``id``, ``status``,
        ``notes``, and ``version``. A text record includes ``text`` and
        ``version``. Modelling decisions include ``status``, ``revised_on``,
        ``values``, and ``version``.
    """

    def __init__(
        self,
        message: str,
        *,
        current: ExperimentRecord | ProjectTextRecord | ModellingDecisionsRecord,
    ) -> None:
        super().__init__(message)
        self.current = current

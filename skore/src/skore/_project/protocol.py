"""Project backend protocol."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from skore import CrossValidationReport, EstimatorReport
    from skore._project.experiments import ExperimentRecord, OnSameStatus
    from skore._project.journal import (
        JournalRecord,
        ModellingDecisionsRecord,
        ProjectTextRecord,
    )
    from skore._project.types import ReportMetadata


class ProjectBackend(Protocol):
    """Contract implemented by project plugins loaded via entry points."""

    name: str

    def put(
        self,
        key: str,
        report: EstimatorReport | CrossValidationReport,
        *,
        context: str | None = None,
    ) -> None: ...

    def get(self, id: str) -> EstimatorReport | CrossValidationReport: ...

    def summarize(self) -> list[ReportMetadata]: ...

    def experiments(self) -> list[ExperimentRecord]: ...

    def get_experiment(self, id: str) -> ExperimentRecord | None: ...

    def create_experiment(self, record: ExperimentRecord) -> ExperimentRecord: ...

    def update_experiment(
        self,
        record: ExperimentRecord,
        *,
        on_same_status: OnSameStatus = "write",
    ) -> ExperimentRecord: ...

    def journal(self) -> JournalRecord: ...

    def write_objective(self, text: str, version: int) -> ProjectTextRecord: ...

    def write_context(self, text: str, version: int) -> ProjectTextRecord: ...

    def write_modelling_decisions(
        self, record: ModellingDecisionsRecord
    ) -> ModellingDecisionsRecord: ...

    def report_context(self, report_id: str) -> str | None: ...

    def write_report_context(self, report_id: str, text: str) -> None: ...

    @staticmethod
    def delete(**kwargs: Any) -> None: ...

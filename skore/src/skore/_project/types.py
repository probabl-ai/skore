from typing import Literal, TypedDict

ProjectMode = Literal["hub", "local", "mlflow"]
PluginGroup = Literal["skore.plugins.project"]


class ReportMetadata(TypedDict):
    """Metadata and metrics for a single persisted report."""

    # `id` is the backend record locator and can differ from `report_id`, the
    # canonical skore report ID used for synchronization without deserialization.
    id: str
    report_id: str | None
    key: str
    date: str
    learner: str
    ml_task: str
    report_type: str
    dataset: str
    rmse: float | None
    log_loss: float | None
    roc_auc: float | None
    fit_time: float | None
    predict_time: float | None
    rmse_mean: float | None
    log_loss_mean: float | None
    roc_auc_mean: float | None
    fit_time_mean: float | None
    predict_time_mean: float | None
    rmse_std: float | None
    log_loss_std: float | None
    roc_auc_std: float | None
    fit_time_std: float | None
    predict_time_std: float | None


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

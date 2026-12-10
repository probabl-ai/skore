"""Class definition of the ``skore`` hub project."""

from __future__ import annotations

import re
import warnings
from collections.abc import Callable
from datetime import UTC, datetime
from functools import wraps
from re import sub as substitute
from tempfile import TemporaryFile
from typing import TYPE_CHECKING, Any, ParamSpec, TypedDict, TypeVar, cast
from unicodedata import normalize

from httpx import HTTPStatusError, Response, codes
from joblib import load as joblib_load
from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn

from skore import THREADABLE, CrossValidationReport, EstimatorReport, console
from skore._exceptions import JournalConflictError
from skore._plugins import switch_plt_backend
from skore._plugins.hub.authentication.host import ensure_host_is_valid
from skore._plugins.hub.client.client import Client, HUBClient
from skore._plugins.hub.exception import ForbiddenException, NotFoundException
from skore._plugins.hub.json import dumps
from skore._project.experiments import ExperimentRecord

if TYPE_CHECKING:
    from skore._project.experiments import OnSameStatus
    from skore._project.types import (
        JournalRecord,
        ModellingDecisionsRecord,
        ProjectTextRecord,
    )

    P = ParamSpec("P")
    R = TypeVar("R")

    class Metadata(TypedDict):  # noqa: D101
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


def slugify(string: str) -> str:
    """
    Slugify string.

    The string must be lower-case and contain only ASCII letters, digits, and characters
    ``.``, ``-``, and ``_``.

    In order:
    - convert to ASCII and ignore characters in error,
    - replace characters that aren't alphanumerics, dots, dashes or underscores by dash,
    - convert repeated dots to single dots,
    - convert repeated dashes to single dash,
    - convert repeated underscores to single underscore,
    - strip leading and trailing dots, dashes, and underscores.
    """
    string = normalize("NFKD", string).encode("ascii", "ignore").decode("ascii")

    string = string.lower()
    string = substitute(r"[^\w.-]", "-", string)
    string = substitute(r"[.]+", ".", string)
    string = substitute(r"[-]+", "-", string)
    string = substitute(r"[_]+", "_", string)

    return string.strip(".-_")


def ensure_workspace_is_valid(method: Callable[P, R]) -> Callable[P, R]:
    """Ensure workspace is valid before executing any other operation."""

    @wraps(method)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        host = kwargs["host"]
        workspace = kwargs["workspace"]

        assert isinstance(host, str), "ensure_host_is_valid must come first"

        if not isinstance(workspace, str):
            raise ValueError("`workspace` must be a str.")

        # Check the reliability of the workspace prematurely and thus ensure the user is
        # using the registered workspace name provided by the hub.
        #
        # Using this approach, we trust the hub for its slugification of the workspace.
        #
        # We don't have to manually espace/slugify the workspace and remove all
        # characters with specific meaning in the context of URLs (&?#/) that could
        # break URLs when used as path segment.

        with HUBClient() as hub_client:
            try:
                hub_client.request(method="GET", host=host, workspace=workspace)
            except HTTPStatusError as e:
                if e.response.status_code == codes.NOT_FOUND:
                    raise NotFoundException(
                        f"Workspace {workspace} not found."
                    ) from None

                if e.response.status_code == codes.FORBIDDEN:
                    raise ForbiddenException(
                        f"You are not member of the workspace {workspace}."
                    ) from None

                raise

        return method(*args, **kwargs)

    return wrapper


def ensure_name_is_valid(method: Callable[P, R]) -> Callable[P, R]:
    """Ensure name is valid before executing any other operation."""

    @wraps(method)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        name = kwargs.pop("name")

        if not isinstance(name, str):
            raise ValueError("`name` must be a str.")

        kwargs["name"] = slug = slugify(name)

        if slug != name:
            warnings.warn(
                (
                    f"Your project will be created as '{slug}'. "
                    "The project name must be lower-case and contain only ASCII letters"
                    ", digits, and characters '.', '-', and '_'."
                ),
                stacklevel=2,
            )

        if slug == "":
            raise ValueError(
                "Project name must not be empty. "
                "This may happen if the given name contains only non-ASCII characters."
            )

        if len(slug) > 64:
            raise ValueError("Project name must be no more than 64 characters long.")

        return method(*args, **kwargs)

    return wrapper


class Project:
    """
    API to manage a collection of key-report pairs persisted in a hub storage.

    It communicates with the Probabl's ``skore hub`` storage, based on the pickle
    representation. Its constructor initializes a hub project by creating a new
    project or by loading an existing one from a defined workspace.

    The class main methods are :func:`~skore._plugins.hub.Project.put`,
    :func:`~skore._plugins.hub.reports.metadata` and
    :func:`~skore._plugins.hub.reports.get`, respectively to insert a key-report pair
    into the Project, to obtain the reports metadata and to get a specific report.

    Parameters
    ----------
    name : str
        The name of the project.
    workspace : str
        The workspace of the project.

        A workspace is a ``skore hub`` concept that must be configured on the
        ``skore hub`` interface. It represents an isolated entity managing users,
        projects, and resources. It can be a company, organization, or team that
        operates independently within the system.
    host : str, optional
        Hub address (for example ``https://skore.probabl.ai``). If omitted,
        ``SKORE_HUB_URI`` is used.

    Attributes
    ----------
    name : str
        The name of the project.
    workspace : str
        The workspace of the project.
    host : str
        Hub address.
    """

    __REPORT_URN_PATTERN = re.compile(
        r"skore:report:(?P<type>(estimator|cross-validation)):(?P<id>.+)"
    )

    @ensure_host_is_valid
    @ensure_workspace_is_valid
    @ensure_name_is_valid
    def __init__(self, *, name: str, workspace: str, host: str | None = None):
        """
        Initialize a hub project.

        Initialize a hub project by creating a new project or by loading an existing
        one from a defined workspace.

        Parameters
        ----------
        name : str
            The name of the project.
        workspace : str
            The workspace of the project.

            A workspace is a ``skore hub`` concept that must be configured on the
            ``skore hub`` interface. It represents an isolated entity managing users,
            projects, and resources. It can be a company, organization, or team that
            operates independently within the system.
        host : str, optional
            Hub address (for example ``https://skore.probabl.ai``). If omitted,
            ``SKORE_HUB_URI`` is used.
        """
        assert host is not None

        with HUBClient() as hub_client:
            response = hub_client.request(
                method="POST",
                host=host,
                workspace=workspace,
                project=name,
            )

        self.__name = name
        self.__workspace = workspace
        self.__frontend_url = response.json()["url"]
        self.__host = host

    @property
    def name(self) -> str:
        """The name of the project."""
        return self.__name

    @property
    def workspace(self) -> str:
        """The workspace of the project."""
        return self.__workspace

    @property
    def host(self) -> str:
        """The host of the project."""
        return self.__host

    def put(self, key: str, report: EstimatorReport | CrossValidationReport) -> None:
        """
        Put a key-report pair to the hub project.

        If the key already exists, its last report is modified to point to this new
        report, while keeping track of the report history.

        Parameters
        ----------
        key : str
            The key to associate with ``report`` in the hub project.
        report : skore.EstimatorReport | skore.CrossValidationReport
            The report to associate with ``key`` in the hub project.

        Raises
        ------
        TypeError
            If the combination of parameters are not valid.
        """
        import skore
        from skore._plugins.hub.report import (
            CrossValidationReportPayload,
            EstimatorReportPayload,
        )

        if not isinstance(key, str):
            raise TypeError(f"Key must be a string (found '{type(key)}').")

        if not isinstance(report, EstimatorReport | CrossValidationReport):
            raise TypeError(
                f"Report must be a `skore.EstimatorReport` or "
                f"`skore.CrossValidationReport` (found '{type(report)}')."
            )

        payload: EstimatorReportPayload | CrossValidationReportPayload

        if isinstance(report, EstimatorReport):
            payload = EstimatorReportPayload(project=self, key=key, report=report)
            endpoint = "estimator-reports"
            frontend_slug = "estimators"
        else:  # CrossValidationReport
            payload = CrossValidationReportPayload(project=self, key=key, report=report)
            endpoint = "cross-validation-reports"
            frontend_slug = "cross-validations"

        with (
            skore.configuration(show_progress=False),
            switch_plt_backend(),
            Progress(
                SpinnerColumn(),
                TextColumn("{task.description}"),
                TimeElapsedColumn(),
                console=console,
                auto_refresh=THREADABLE,
            ) as progress,
        ):
            task = progress.add_task(
                description=f"[cyan]Putting [bold bright_white on cyan]{key}",
                total=1,
            )

            payload_dict = payload.model_dump()
            # NOTE: `model_dump()` does more than serializing the payload to a
            # JSON-like dict. It also evaluates computed fields with side effects:
            # - `metrics`: computes the metrics
            # - `medias`: computes and uploads displays/artifacts to artifact storage
            # - `pickle`: pickles and uploads the report to artifact storage
            # - `environment`: snapshots inferred requirements (forced last)
            # `payload_dict` does not contain artifact bytes; it contains artifact
            # metadata including the bytes' checksum, which is used as identifier.
            payload_json_bytes = dumps(payload_dict)

            with HUBClient() as hub_client:
                response = hub_client.request(
                    method="POST",
                    host=self.host,
                    workspace=self.workspace,
                    project=self.name,
                    endpoint=endpoint,
                    content=payload_json_bytes,
                    headers={
                        "Content-Length": str(len(payload_json_bytes)),
                        "Content-Type": "application/json",
                    },
                )

            progress.advance(task)
            progress.refresh()

        report_url = f"{self.__frontend_url}/{frontend_slug}/{response.json()['id']}"
        console.print(f"Consult your report at [link={report_url}]{report_url}[/link]")

    def get(self, id: str) -> EstimatorReport | CrossValidationReport:
        """Get a persisted report by its ID (hub URN)."""
        if not (matched := re.match(Project.__REPORT_URN_PATTERN, id)):
            raise ValueError(
                f"Report ID '{id}' format does not match "
                f"'{Project.__REPORT_URN_PATTERN}'."
            )

        # Retrieve presigned URL
        with HUBClient() as hub_client:
            response = hub_client.request(
                method="GET",
                host=self.host,
                workspace=self.workspace,
                project=self.name,
                endpoint=f"{matched['type']}-reports/{matched['id']}",
            )

            metadata = response.json()
            presigned_url = metadata["pickle"]["presigned_url"]

        checks_summary_url = next(
            (
                media["presigned_url"]
                for media in metadata.get("medias") or []
                if media.get("name") == "checks_summary" and media.get("presigned_url")
            ),
            None,
        )

        report: EstimatorReport | CrossValidationReport

        # Download pickled report before unpickling it.
        #
        # It uses streaming responses that do not load the entire response body into
        # memory at once.
        with TemporaryFile(mode="w+b") as tmpfile, Client() as client:
            with client.stream(method="GET", url=presigned_url, timeout=30) as response:
                for data in response.iter_bytes():
                    tmpfile.write(data)

                tmpfile.seek(0)

                report = joblib_load(tmpfile)

            if checks_summary_url is not None:
                from skore._plugins.hub.artifact.media.checks import (
                    check_results_cache_from_summary,
                )

                checks_response = client.get(checks_summary_url, timeout=30)
                report._check_results_cache = check_results_cache_from_summary(
                    report, checks_response.content
                )

        return report

    def summarize(self) -> list[Metadata]:
        """Obtain metadata/metrics for all persisted reports in insertion order."""

        def dto(summary: dict[str, Any], /) -> Metadata:
            metrics = {
                metric["name"]: metric["value"]
                for metric in summary["metrics"]
                if metric["data_source"] in (None, "test")
            }

            return {
                "id": summary["urn"],
                "report_id": summary.get("canonical_report_id"),
                "key": summary["key"],
                "date": summary["created_at"],
                "learner": summary["estimator_class_name"],
                "ml_task": summary["ml_task"],
                "report_type": summary["type"],
                "dataset": summary["dataset_fingerprint"],
                "rmse": metrics.get("rmse"),
                "log_loss": metrics.get("log_loss"),
                "roc_auc": metrics.get("roc_auc"),
                "fit_time": metrics.get("fit_time"),
                "predict_time": metrics.get("predict_time"),
                "rmse_mean": metrics.get("rmse_mean"),
                "log_loss_mean": metrics.get("log_loss_mean"),
                "roc_auc_mean": metrics.get("roc_auc_mean"),
                "fit_time_mean": metrics.get("fit_time_mean"),
                "predict_time_mean": metrics.get("predict_time_mean"),
                "rmse_std": metrics.get("rmse_std"),
                "log_loss_std": metrics.get("log_loss_std"),
                "roc_auc_std": metrics.get("roc_auc_std"),
                "fit_time_std": metrics.get("fit_time_std"),
                "predict_time_std": metrics.get("predict_time_std"),
            }

        cursor: int | None = None
        reports: list[Metadata] = []

        with HUBClient() as client:
            # Get all reports from a paginated endpoint.
            #
            # The skore-hub uses cursor-based pagination: each page is requested using
            # the ``id`` of the last item of the previous page as the cursor, rather
            # than a numeric page offset.
            while True:
                response = client.request(
                    method="GET",
                    host=self.host,
                    workspace=self.workspace,
                    project=self.name,
                    endpoint="reports",
                    params={
                        "cursor": cursor,
                        "limit": 500,
                        "sort": "ASC",
                        "sort_by": "created_at",
                    },
                )

                page = response.json()

                reports.extend(map(dto, page["items"]))

                if (cursor := page["next_cursor"]) is None:
                    break

        return reports

    def __repr__(self) -> str:  # noqa: D105
        return f"Project(name='{self.name}', mode='hub', workspace='{self.workspace}')"

    def _request(
        self,
        method: str,
        endpoint: str,
        *,
        content: Any = None,
    ) -> Response:
        """Send one request to the hub for this project and return the response."""
        if content is None:
            body = None
            headers = None
        else:
            body = dumps(content)
            headers = {"Content-Type": "application/json"}

        with HUBClient() as hub_client:
            return hub_client.request(
                method=method,
                host=self.host,
                workspace=self.workspace,
                project=self.name,
                endpoint=endpoint,
                content=body,
                headers=headers,
            )

    def experiments(self) -> list[ExperimentRecord]:
        """List the experiments stored in this project.

        Returns
        -------
        experiments : list of ExperimentRecord
            The stored records, ordered by creation time.
        """
        response = self._request("GET", "experiments")
        return cast(list[ExperimentRecord], response.json())

    def get_experiment(self, id: str) -> ExperimentRecord | None:
        """Return the experiment record stored for ``id``, or ``None`` when absent."""
        try:
            response = self._request("GET", f"experiments/{id}")
        except HTTPStatusError as exc:
            if exc.response.status_code == codes.NOT_FOUND:
                return None
            raise
        return cast(ExperimentRecord, response.json())

    def create_experiment(self, record: ExperimentRecord) -> ExperimentRecord:
        """Store one new experiment record.

        Parameters
        ----------
        record : ExperimentRecord
            The record to store. The hub assigns the version.

        Returns
        -------
        record : ExperimentRecord
            The stored record.
        """
        body = {key: value for key, value in record.items() if key != "version"}
        try:
            response = self._request("POST", "experiments", content=body)
        except HTTPStatusError as exc:
            if exc.response.status_code == codes.CONFLICT:
                raise JournalConflictError(
                    f"Experiment {record['name']!r} already exists."
                ) from None
            raise
        return cast(ExperimentRecord, response.json())

    def update_experiment(
        self,
        record: ExperimentRecord,
        *,
        on_same_status: OnSameStatus = "write",
    ) -> ExperimentRecord:
        """Replace one experiment record when ``version`` is still current.

        Parameters
        ----------
        record : ExperimentRecord
            The record to store.
        on_same_status : {"noop", "conflict", "write"}, default="write"
            What to do when the stored status is already ``record["status"]``.
            ``"noop"`` returns the stored record, ``"conflict"`` rejects the
            write, and ``"write"`` stores ``record`` after the version check.

        Returns
        -------
        record : ExperimentRecord
            The stored record.
        """
        stored = self.get_experiment(record["id"])
        if stored is None:
            raise KeyError(record["id"])
        if stored["status"] == record["status"]:
            if on_same_status == "noop":
                return stored
            if on_same_status == "conflict":
                raise JournalConflictError(
                    f"Experiment {record['name']!r} is already {stored['status']}."
                )
        body = {
            "version": record["version"],
            "status": record["status"],
            "notes": record["notes"],
            "abandon_reason": record["abandon_reason"],
        }
        try:
            response = self._request("PUT", f"experiments/{record['id']}", content=body)
        except HTTPStatusError as exc:
            if exc.response.status_code == codes.CONFLICT:
                raise JournalConflictError(
                    f"Experiment {record['name']!r} changed since it was read."
                ) from None
            if exc.response.status_code == codes.UNPROCESSABLE_ENTITY:
                raise ValueError(
                    f"Cannot move experiment {record['name']!r} to "
                    f"{record['status']!r}."
                ) from None
            raise
        return cast(ExperimentRecord, response.json())

    def _put_experiment(self, record: ExperimentRecord) -> ExperimentRecord:
        """Install a whole record, mirroring the local backend for sync.

        The hub rejects a transition that is never allowed on its side, so a
        real hub roundtrip that jumps across lifecycle states is not supported
        until the hub endpoint grows an any-status write for sync.
        """
        body = {
            "version": record["version"],
            "status": record["status"],
            "notes": record["notes"],
            "abandon_reason": record["abandon_reason"],
        }
        try:
            response = self._request(
                "PUT", f"experiments/{record['id']}", content=dumps(body)
            )
        except HTTPStatusError as exc:
            if exc.response.status_code == codes.CONFLICT:
                raise JournalConflictError(
                    f"Experiment {record['name']!r} changed since it was read."
                ) from None
            if exc.response.status_code == codes.UNPROCESSABLE_ENTITY:
                raise ValueError(
                    f"Cannot move experiment {record['name']!r} to "
                    f"{record['status']!r}."
                ) from None
            raise
        return cast(ExperimentRecord, response.json())

    @staticmethod
    def _empty_journal() -> JournalRecord:
        """Return the journal of a project that has not stored one."""
        return {
            "objective": {"text": "", "version": 0, "updated_at": None},
            "context": {"text": "", "version": 0, "updated_at": None},
            "modelling_decisions": {
                "values": {},
                "version": 0,
                "updated_at": None,
            },
        }

    def journal(self) -> JournalRecord:
        """Return the objective, context, and modelling decisions.

        Returns
        -------
        journal : JournalRecord
            The stored records, each with its ``version`` and ``updated_at``.
        """
        try:
            response = self._request("GET", "journal")
        except HTTPStatusError as exc:
            if exc.response.status_code == codes.NOT_FOUND:
                return self._empty_journal()
            raise
        payload = response.json()
        return {
            "objective": payload["objective"],
            "context": payload["context"],
            "modelling_decisions": payload["modelling_decisions"],
        }

    def write_objective(self, text: str, version: int) -> ProjectTextRecord:
        """Store the objective when ``version`` is still current.

        Parameters
        ----------
        text : str
            The objective to store.
        version : int
            The version this write is based on.

        Returns
        -------
        record : ProjectTextRecord
            The stored objective.
        """
        try:
            response = self._request(
                "PUT",
                "journal/objective",
                content={"text": text, "version": version},
            )
        except HTTPStatusError as exc:
            if exc.response.status_code == codes.CONFLICT:
                raise JournalConflictError(
                    "The objective changed since it was read."
                ) from None
            raise
        payload = response.json()
        return {
            "text": text,
            "version": payload["version"],
            "updated_at": payload.get("updated_at") or datetime.now(UTC).isoformat(),
        }

    def write_context(self, text: str, version: int) -> ProjectTextRecord:
        """Store the context when ``version`` is still current.

        Parameters
        ----------
        text : str
            The context to store.
        version : int
            The version this write is based on.

        Returns
        -------
        record : ProjectTextRecord
            The stored context.
        """
        try:
            response = self._request(
                "PUT",
                "journal/context",
                content={"text": text, "version": version},
            )
        except HTTPStatusError as exc:
            if exc.response.status_code == codes.CONFLICT:
                raise JournalConflictError(
                    "The context changed since it was read."
                ) from None
            raise
        payload = response.json()
        return {
            "text": text,
            "version": payload["version"],
            "updated_at": payload.get("updated_at") or datetime.now(UTC).isoformat(),
        }

    def write_modelling_decisions(
        self, values: dict[str, str | None], version: int
    ) -> ModellingDecisionsRecord:
        """Store modelling decisions when ``version`` is still current.

        Parameters
        ----------
        values : dict[str, str or None]
            The decisions map to store.
        version : int
            The version this write is based on.

        Returns
        -------
        record : ModellingDecisionsRecord
            The stored decisions.
        """
        try:
            response = self._request(
                "PUT",
                "journal/modelling-decisions",
                content={"values": values, "version": version},
            )
        except HTTPStatusError as exc:
            if exc.response.status_code == codes.CONFLICT:
                raise JournalConflictError(
                    "The modelling decisions changed since they were read."
                ) from None
            raise
        payload = response.json()
        return {
            "values": values,
            "version": payload["version"],
            "updated_at": payload.get("updated_at") or datetime.now(UTC).isoformat(),
        }

    @staticmethod
    @ensure_host_is_valid
    @ensure_workspace_is_valid
    @ensure_name_is_valid
    def delete(*, name: str, workspace: str, host: str | None = None) -> None:
        """
        Delete a hub project.

        Parameters
        ----------
        name : str
            The name of the project.
        workspace : str
            The workspace of the project.

            A workspace is a ``skore hub`` concept that must be configured on the
            ``skore hub`` interface. It represents an isolated entity managing users,
            projects, and resources. It can be a company, organization, or team that
            operates independently within the system.
        host : str, optional
            Hub address (for example ``https://skore.probabl.ai``). If omitted,
            ``SKORE_HUB_URI`` is used.
        """
        assert host is not None

        with HUBClient() as hub_client:
            try:
                hub_client.request(
                    method="DELETE",
                    host=host,
                    workspace=workspace,
                    project=name,
                )
            except HTTPStatusError as e:
                if e.response.status_code == codes.FORBIDDEN:
                    raise ForbiddenException(
                        f"Failed to delete the project '{name}'; "
                        f"please contact the '{workspace}' owner"
                    ) from e
                raise

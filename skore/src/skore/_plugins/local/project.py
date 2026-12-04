import contextlib
import glob
import json
import os
import pickle
import re
import shutil
import warnings
from datetime import UTC, datetime
from pathlib import Path
from tempfile import mkstemp
from typing import Any, Literal, cast

import joblib
import numpy as np
import pandas as pd
from filelock import FileLock

from skore import CrossValidationReport, EstimatorReport
from skore._exceptions import JournalConflictError
from skore._project.experiments import (
    ExperimentRecord,
    OnSameStatus,
    is_transition_allowed,
)
from skore._project.git import git_repo_root
from skore._project.journal import (
    JournalRecord,
    ModellingDecisionsRecord,
    ProjectTextRecord,
)
from skore._utils.cache_key import deep_key_sanitize
from skore._utils.skrub import SKRUB_Y_KEY


def _atomic_write(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` by renaming a temporary file into place."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = mkstemp(dir=path.parent, prefix=".", suffix=".tmp")
    try:
        with os.fdopen(descriptor, "w", encoding="UTF-8") as file:
            file.write(text)
        os.replace(temporary, path)
    except Exception:
        if os.path.exists(temporary):
            os.unlink(temporary)
        raise


def _empty_journal() -> JournalRecord:
    """Return the journal of a project that has not stored one."""
    return {
        "objective": {"text": "", "version": 0, "updated_at": None},
        "context": {"text": "", "version": 0, "updated_at": None},
        "modelling_decisions": {
            "status": "missing",
            "revised_on": None,
            "values": {},
            "version": 0,
            "updated_at": None,
        },
    }


def _check_name(name: Any) -> str:
    return re.sub(r"[^-_.a-zA-Z0-9]", "_", str(name)) or "_"


def init_workspace(workspace_dir: str | Path | None = None) -> Path:
    workspace_dir = (
        (Path(".") / "skore" if workspace_dir is None else Path(workspace_dir))
        .expanduser()
        .resolve()
    )
    if (
        workspace_dir.is_file()
        or workspace_dir.is_dir()
        and not (workspace_dir / ".SKORE_WORKSPACE").exists()
        and any(workspace_dir.iterdir())
    ):
        raise FileExistsError(
            f"Cannot create skore workspace: {workspace_dir} is not empty "
            "but does not appear to be a skore workspace.\n"
            "Please specify a different explicit workspace path (via the `workspace` "
            "parameter or `SKORE_WORKSPACE` env variable)\n"
            "or remove this file or directory."
        )
    new_workspace = not workspace_dir.exists()
    workspace_dir.mkdir(parents=True, exist_ok=True)
    (workspace_dir / ".SKORE_WORKSPACE").touch()
    if new_workspace:
        (workspace_dir / ".gitignore").write_text("*\n")
    (workspace_dir / "projects").mkdir(exist_ok=True)
    (workspace_dir / "datasets").mkdir(exist_ok=True)
    return workspace_dir


def find_workspace() -> Path:
    """
    Find and initialize a local skore workspace.

    - if the SKORE_WORKSPACE environment variable is set, use that.
    - otherwise look in the current working directory and its parent for a
      skore workspace: a directory named 'skore' containing a file named
      '.SKORE_WORKSPACE'. If found, use that.
    - otherwise if we are in a Git repository, create 'skore' at the root
      of the repository.
    - otherwise create 'skore' in the current working directory.

    Returns
    -------
    Path
        The path to the found or created workspace.
    """
    if env_workspace := os.environ.get("SKORE_WORKSPACE"):
        return init_workspace(Path(env_workspace).expanduser().resolve())
    start = Path(".").resolve()
    for candidate in [start, *start.parents[::-1]]:
        workspace = candidate / "skore"
        if workspace.is_dir() and (workspace / ".SKORE_WORKSPACE").exists():
            return init_workspace(workspace)
    if (repo := git_repo_root()) is not None:
        return init_workspace(Path(repo) / "skore")
    return init_workspace(Path(".") / "skore")


def _init_project_dir(workspace: Path, project_name: str) -> Path:
    project_dir = workspace / "projects" / project_name
    (project_dir / "reports").mkdir(parents=True, exist_ok=True)
    return project_dir


def _write_report(
    report: EstimatorReport | CrossValidationReport,
    *,
    workspace: Path | None = None,
    project_name: str = "default",
    name: str | None = None,
) -> Path:
    workspace = find_workspace() if workspace is None else Path(workspace)
    project_dir = _init_project_dir(workspace, project_name)
    reports_dir = project_dir / "reports"
    date_str = str(report._metadata["creation-date"]).replace(":", "-")
    name_str = "" if name is None else _check_name(name)
    filename = "__".join(
        [
            date_str,
            f"id_{report.id}",
            str(report._metadata["report_type"]),
            name_str,
        ]
    )
    output_dir = reports_dir / filename
    output_dir.mkdir(parents=True, exist_ok=True)
    symlink = reports_dir / ("__".join(["latest", name_str]))
    with contextlib.suppress(FileNotFoundError):
        symlink.unlink()
    with contextlib.suppress(OSError):
        symlink.symlink_to(filename)

    if isinstance(report, EstimatorReport):
        _write_estimator_report(report, workspace, output_dir, name=name)
    else:
        _write_report_contents(report, output_dir, workspace, name)
        _write_cv_split_reports(report, output_dir, workspace)
    return output_dir


def _write_cv_split_reports(
    report: CrossValidationReport, output_dir: Path, workspace: Path
) -> None:
    split_reports_dir = output_dir / "reports"
    split_reports_dir.mkdir()
    n_digits = int(np.ceil(np.log10(len(report.reports_))))
    for split, (sub_report, (train_idx, test_idx)) in enumerate(
        zip(report.reports_, report._split_indices, strict=True)
    ):
        split_dir = split_reports_dir / f"split_{{:0>{n_digits}}}".format(split)
        split_dir.mkdir()
        _write_estimator_report(sub_report, workspace, split_dir)
        np.savetxt(split_dir / "train_indices.txt", train_idx, fmt="%d")
        np.savetxt(split_dir / "test_indices.txt", test_idx, fmt="%d")


def _write_metadata(
    report: EstimatorReport | CrossValidationReport,
    output_dir: Path,
    name: str | None = None,
) -> None:
    metadata = report._metadata | {
        "report_id": report.id,
        "ml_task": report._ml_task,
        "learner": repr(report.estimator_),
    }
    if name is not None:
        metadata["name"] = name
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), "UTF-8")


def _write_report_state(
    report: EstimatorReport | CrossValidationReport, output_dir: Path
) -> None:
    state = report.to_dict()
    (output_dir / "state.json").write_text(
        json.dumps(
            {
                k: v
                for k, v in state.items()
                if k
                not in (
                    "estimator",
                    "learner",
                    "data",
                    "predictions",
                    "metric_registry",
                    "optional",
                    "split_indices",
                    "estimator_reports",
                )
            }
            | {"export-format-version": 1}
        ),
        "UTF-8",
    )


def _write_metrics(
    report: EstimatorReport | CrossValidationReport, output_dir: Path
) -> None:
    metrics_dir = output_dir / "metrics"
    metrics_dir.mkdir(exist_ok=True)
    report.metrics.summarize().summary.to_csv(
        metrics_dir / "summarize.csv", index=False
    )
    if isinstance(report, EstimatorReport):
        with open(metrics_dir / "registry.pickle", "wb") as f:
            pickle.dump(report._metric_registry, f)
        available = set(report.metrics.available())
        metrics_cache = {
            k: v
            for k, v in report._cache.items()
            if k[0] == "metrics" and k[2] in available
        }
        with open(metrics_dir / "cache.pickle", "wb") as f:
            pickle.dump(metrics_cache, f)


def _write_datasets(
    report: EstimatorReport | CrossValidationReport, output_dir: Path, workspace: Path
) -> None:
    dataset_refs_dir = output_dir / "data"
    dataset_refs_dir.mkdir(exist_ok=True)

    for subset_name in ["_data", "_train_data", "_test_data"]:
        if (subset := getattr(report, subset_name, None)) is not None:
            subset_refs = {}
            for key, val in subset.items():
                subset_refs[key] = _get_data_ref(val, workspace)
            refs_file = dataset_refs_dir / f"{subset_name.removeprefix('_')}.json"
            refs_file.write_text(json.dumps(subset_refs), "UTF-8")


def _write_estimators(
    report: EstimatorReport | CrossValidationReport, output_dir: Path
) -> None:
    with open(output_dir / "estimator.pickle", "wb") as f:
        pickle.dump(report.estimator, f)
    with open(output_dir / "estimator_.pickle", "wb") as f:
        pickle.dump(report.estimator_, f)
    with open(output_dir / "learner_.pickle", "wb") as f:
        pickle.dump(report.learner_, f)


def _make_user_dir(output_dir: Path) -> None:
    user_dir = output_dir / "user"
    user_dir.mkdir(exist_ok=True)
    (user_dir / "README").write_text(
        "This directory is not used by skore, use it to store arbitrary "
        "additional data or notes attached to this report.\n"
    )


def _write_checks(
    report: EstimatorReport | CrossValidationReport, output_dir: Path
) -> None:
    checks_dir = output_dir / "checks"
    checks_dir.mkdir(exist_ok=True)
    ignore = {c.code for c in report._checks_registry} - set(
        getattr(report, "_check_results_cache", ())
    )
    report.checks.summarize(ignore=list(ignore)).frame().to_csv(
        checks_dir / "summarize.csv", index=False
    )
    with open(checks_dir / "_check_results_cache.json", "w", encoding="UTF-8") as f:
        json.dump(getattr(report, "_check_results_cache", {}), f)


def _write_report_contents(
    report: EstimatorReport | CrossValidationReport,
    output_dir: Path,
    workspace: Path,
    name: str | None,
) -> None:
    _write_metadata(report, output_dir, name=name)
    _write_report_state(report, output_dir)
    _write_estimators(report, output_dir)
    _make_user_dir(output_dir)
    _write_metrics(report, output_dir)
    _write_datasets(report, output_dir, workspace)
    _write_checks(report, output_dir)


def _write_permutation_importances(report: EstimatorReport, output_dir: Path) -> None:
    importances_dir = output_dir / "inspection" / "permutation_importance"
    importances_dir.mkdir(exist_ok=True, parents=True)
    for cache_item in report._cache.items():
        match cache_item:
            case (
                "inspection",
                data_source,
                "permutation_importance",
                ("mapping", kwarg_items),
            ), display:
                kwargs = dict(kwarg_items)
                display_dir = importances_dir / (
                    "__".join(
                        [
                            "permutation_importance",
                            data_source,
                            _check_name(kwargs["at_step"]),
                            _check_name(kwargs["metric"]),
                        ]
                    )
                )
                display_dir.mkdir(exist_ok=True)
                display.importances.to_csv(display_dir / "importances.csv", index=False)
                (display_dir / "kwargs.json").write_text(json.dumps(kwargs), "UTF-8")
                (display_dir / "cache_key.json").write_text(
                    json.dumps(
                        ("inspection", data_source, "permutation_importance", kwargs)
                    )
                )
            case _:
                pass


def _write_estimator_report(
    report: EstimatorReport,
    workspace: Path,
    output_dir: Path,
    name: str | None = None,
) -> Path:
    _write_report_contents(report, output_dir, workspace, name)
    _write_permutation_importances(report, output_dir)
    predictions_dir = output_dir / "predictions"
    predictions_dir.mkdir(exist_ok=True)
    for (_, subset_name, meth_name), val in report.to_dict()["predictions"].items():
        with open(predictions_dir / f"{subset_name}__{meth_name}.joblib", "wb") as f:
            joblib.dump(val, f)

    return output_dir


def read_report_metadata(report_dir: Path | str) -> dict[str, Any]:
    report_dir = Path(report_dir).expanduser().resolve()
    metadata: dict[str, Any] = json.loads(
        (report_dir / "metadata.json").read_text("UTF-8")
    )
    metadata["local_path"] = str(report_dir)
    metadata["date"] = metadata["creation-date"]
    metadata["key"] = metadata["name"]
    if metadata["report_type"] == "cross-validation":
        subset_name = "data"
    else:
        subset_name = "test_data"
    metadata["dataset"] = json.loads(
        (report_dir / "data" / f"{subset_name}.json").read_text("UTF-8")
    )[SKRUB_Y_KEY]["hash"]
    metrics = pd.read_csv(report_dir / "metrics" / "summarize.csv")
    metadata |= metrics.groupby("name")["score"].mean().to_dict()
    return metadata


def read_report(report_dir: Path | str) -> EstimatorReport | CrossValidationReport:
    report_dir = Path(report_dir).expanduser().resolve()
    metadata = json.loads((report_dir / "metadata.json").read_text("UTF-8"))
    state = json.loads((report_dir / "state.json").read_text("UTF-8"))
    with open(report_dir / "estimator.pickle", "rb") as f:
        state["estimator"] = pickle.load(f)
    with open(report_dir / "learner_.pickle", "rb") as f:
        state["learner"] = pickle.load(f)
    data_dict = (
        state
        if metadata["report_type"] == "cross-validation"
        else state.setdefault("data", {})
    )
    for data_info_file in (report_dir / "data").glob("*.json"):
        data_info = json.loads(data_info_file.read_text("UTF-8"))
        loaded_data = {}
        for k, v in data_info.items():
            with open(v["file_path"], "rb") as f:
                loaded_data[k] = joblib.load(f)
        data_dict[data_info_file.stem] = loaded_data

    check_results_cache = json.loads(
        (report_dir / "checks" / "_check_results_cache.json").read_text("UTF-8")
    )
    if metadata["report_type"] == "cross-validation":
        sub_reports = []
        split_indices = []
        for p in sorted((report_dir / "reports").glob("split_*")):
            sub_reports.append(read_report(p).to_dict())
            split_indices.append(
                (
                    np.loadtxt(p / "train_indices.txt", dtype=int),
                    np.loadtxt(p / "test_indices.txt", dtype=int),
                )
            )
        state["estimator_reports"] = sub_reports
        state["split_indices"] = split_indices
        loaded_cv_report = CrossValidationReport.from_dict(state)
        loaded_cv_report._check_results_cache = check_results_cache
        return loaded_cv_report
    state["predictions"] = {}
    for pred_file in (report_dir / "predictions").glob("*.joblib"):
        with open(pred_file, "rb") as f:
            state["predictions"][("report",) + tuple(pred_file.stem.split("__"))] = (
                joblib.load(f)
            )
    with open(report_dir / "metrics" / "registry.pickle", "rb") as f:
        state["metric_registry"] = pickle.load(f)
    with open(report_dir / "metrics" / "cache.pickle", "rb") as f:
        metrics_cache = pickle.load(f)
    state["optional"] = {"cache": metrics_cache}
    for importances_dir in (report_dir / "inspection" / "permutation_importance").glob(
        "permutation_importance__*"
    ):
        key = deep_key_sanitize(
            json.loads((importances_dir / "cache_key.json").read_text("UTF-8"))
        )
        value = pd.read_csv(importances_dir / "importances.csv")
        state["optional"]["cache"][key] = value
    loaded_report = EstimatorReport.from_dict(state)
    loaded_report._check_results_cache = check_results_cache
    return loaded_report


def _get_data_ref(value: Any, workspace: Path) -> dict[str, str]:
    h = joblib.hash(value)
    file_name = f"{h}.joblib"
    target = workspace / "datasets" / file_name
    if not target.is_file():
        with open(target, "wb") as f:
            joblib.dump(value, f)
    return {"hash": h, "file_name": file_name, "file_path": str(target)}


class Project:
    r"""
    Project (collection of reports) in local storage.

    Parameters
    ----------
    name : str
        Project name.

    workspace : directory path or None
        The skore workspace (collection of projects) where this project
        resides. The project is in <workspace>/projects/<project.name>.

        If not provided, a workspace is found or created according to those
        rules (see find_workspace() in this module):

            - if the SKORE_WORKSPACE environment variable is set, use that.
            - otherwise look in the current working directory and its parent for a
              skore workspace: a directory named 'skore' containing a file named
              '.SKORE_WORKSPACE'. If found, use that.
            - otherwise if we are in a Git repository, create 'skore' at the root
              of the repository.
            - otherwise create 'skore' in the current working directory.

    Attributes
    ----------
    name : str
        The project name.
    workspace : Path
        The path to the workspace directory.
    path : Path
        The path to the project's directory (which is workspace / 'projects' / name).
    """

    def __init__(self, name: str, workspace: str | Path | None = None):
        self.name = _check_name(name)
        self.workspace = (
            find_workspace() if workspace is None else init_workspace(workspace)
        )
        self.path = _init_project_dir(self.workspace, self.name)

    def __repr__(self) -> str:
        return (
            f"Project(name='{self.name}', mode='local', workspace='{self.workspace}')"
        )

    def put(
        self,
        key: str,
        report: EstimatorReport | CrossValidationReport,
        *,
        context: str | None = None,
    ) -> Path:
        """
        Put a key-report pair to the local project.

        If the key already exists, its last report is modified to point to this new
        report, while keeping track of the report history.

        Parameters
        ----------
        key : str
            The key to associate with ``report`` in the local project.
        report : skore.EstimatorReport | skore.CrossValidationReport
            The report to associate with ``key`` in the local project.
        context : str or None, default=None
            Text written to ``context.md`` in the report directory. ``None``
            stores nothing.

        Returns
        -------
        Path
            The path to the directory where the report was stored.
        """
        output_dir = _write_report(
            report, workspace=self.workspace, project_name=self.name, name=key
        )
        if context is not None:
            _atomic_write(output_dir / "context.md", context)
        return output_dir

    def get(self, report_id: str) -> EstimatorReport | CrossValidationReport:
        """Get a persisted report by its ID."""
        report_paths = sorted((self.path / "reports").glob(f"*__id_{report_id}__*"))
        if not report_paths:
            raise KeyError(report_id)
        return read_report(report_paths[-1])

    def summarize(self) -> list[dict[str, Any]]:
        """Obtain metadata/metrics for all persisted reports."""
        reports_path = self.path / "reports"
        result = []
        for p in sorted(reports_path.glob("*__id_*")):
            if p.is_symlink():
                continue
            try:
                result.append(read_report_metadata(p))
            except Exception as e:
                warnings.warn(f"Failed to load report at {p}: {e!r}", stacklevel=2)
        return result

    def experiments(self) -> list[ExperimentRecord]:
        """Return every experiment record stored in this project."""
        directory = self.path / "experiments"
        if not directory.is_dir():
            return []
        return [self._read_experiment_file(path) for path in directory.glob("*.json")]

    def get_experiment(self, id: str) -> ExperimentRecord | None:
        """Return the record stored for ``id``, or ``None`` when absent."""
        directory = self.path / "experiments"
        if not directory.is_dir() or "/" in id or "\\" in id:
            return None
        for path in directory.glob(f"{glob.escape(id)}__*.json"):
            record = self._read_experiment_file(path)
            if record["id"] == id:
                return record
        return None

    def create_experiment(self, record: ExperimentRecord) -> ExperimentRecord:
        """Store one new experiment record.

        Parameters
        ----------
        record : ExperimentRecord
            The record to store. Its version is stored as 1.

        Returns
        -------
        record : ExperimentRecord
            The stored record.
        """
        with FileLock(self.path / ".experiments.lock"):
            if (existing := self.get_experiment(record["id"])) is not None:
                raise JournalConflictError(
                    f"Experiment {record['id']!r} already exists.",
                    current=existing,
                )
            if (existing := self._experiment_with_name(record["name"])) is not None:
                raise JournalConflictError(
                    f"An experiment with name {record['name']!r} already exists.",
                    current=existing,
                )
            if (
                record["check_code"] is not None
                and (
                    existing := self._experiment_for_check(
                        record["source_id"], record["check_code"]
                    )
                )
                is not None
            ):
                raise JournalConflictError(
                    "An experiment already exists for "
                    f"source {record['source_id']!r} and check "
                    f"{record['check_code']!r}.",
                    current=existing,
                )
            written = cast(ExperimentRecord, {**record, "version": 1})
            self._write_experiment_file(written)
            return written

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
            The record to store. ``created_at`` is kept from the stored record,
            and ``version`` is incremented.
        on_same_status : {"noop", "conflict", "write"}, default="write"
            What to do when the stored status is already ``record["status"]``.
            ``"noop"`` returns the stored record, ``"conflict"`` rejects the
            write, and ``"write"`` stores ``record`` after the version check.

        Returns
        -------
        record : ExperimentRecord
            The stored record.
        """
        with FileLock(self.path / ".experiments.lock"):
            stored = self.get_experiment(record["id"])
            if stored is None:
                raise KeyError(record["id"])
            if stored["status"] == record["status"]:
                if on_same_status == "noop":
                    return stored
                if on_same_status == "conflict":
                    raise JournalConflictError(
                        f"Experiment {record['name']!r} is already {stored['status']}.",
                        current=stored,
                    )
            if stored["version"] != record["version"]:
                raise JournalConflictError(
                    f"Experiment {record['name']!r} changed since it was read.",
                    current=stored,
                )
            if not is_transition_allowed(stored["status"], record["status"]):
                raise ValueError(
                    f"Cannot move experiment {record['name']!r} from "
                    f"{stored['status']!r} to {record['status']!r}."
                )
            written = cast(
                ExperimentRecord,
                {
                    **record,
                    "version": stored["version"] + 1,
                    "created_at": stored["created_at"],
                    "updated_at": datetime.now(UTC).isoformat(),
                },
            )
            self._write_experiment_file(written)
            return written

    @staticmethod
    def _read_experiment_file(path: Path) -> ExperimentRecord:
        return cast(ExperimentRecord, json.loads(path.read_text(encoding="UTF-8")))

    def _experiment_with_name(self, name: str) -> ExperimentRecord | None:
        directory = self.path / "experiments"
        if not directory.is_dir():
            return None
        for path in directory.glob(f"*__{glob.escape(_check_name(name))}.json"):
            record = self._read_experiment_file(path)
            if record["name"] == name:
                return record
        return None

    def _experiment_for_check(
        self, source_id: str | None, check_code: str
    ) -> ExperimentRecord | None:
        """Scan stored records for one matching ``source_id`` and ``check_code``."""
        for existing in self.experiments():
            if (
                existing["check_code"] == check_code
                and existing["source_id"] == source_id
            ):
                return existing
        return None

    def _write_experiment_file(self, record: ExperimentRecord) -> None:
        """Write this record to its JSON file without exposing a partial write."""
        directory = self.path / "experiments"
        directory.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = mkstemp(dir=directory, prefix=".", suffix=".tmp")
        try:
            with os.fdopen(descriptor, "w", encoding="UTF-8") as file:
                file.write(json.dumps(record, indent=2))
            os.replace(
                temporary,
                directory / f"{record['id']}__{_check_name(record['name'])}.json",
            )
        except Exception:
            if os.path.exists(temporary):
                os.unlink(temporary)
            raise

    def journal(self) -> JournalRecord:
        """Return the objective, context, and modelling decisions."""
        return self._read_journal()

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
        return self._write_text("objective", text, version)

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
        return self._write_text("context", text, version)

    def write_modelling_decisions(
        self, record: ModellingDecisionsRecord
    ) -> ModellingDecisionsRecord:
        """Store modelling decisions when ``record["version"]`` is still current.

        Parameters
        ----------
        record : ModellingDecisionsRecord
            The decisions to store. ``version`` is checked and incremented, and
            ``updated_at`` is replaced.

        Returns
        -------
        record : ModellingDecisionsRecord
            The stored decisions.
        """
        with FileLock(self.path / ".journal.lock"):
            journal = self._read_journal()
            current = journal["modelling_decisions"]
            if current["version"] != record["version"]:
                raise JournalConflictError(
                    "The modelling decisions changed since they were read.",
                    current=current,
                )
            written: ModellingDecisionsRecord = {
                "status": record["status"],
                "revised_on": record["revised_on"],
                "values": record["values"],
                "version": current["version"] + 1,
                "updated_at": datetime.now(UTC).isoformat(),
            }
            journal["modelling_decisions"] = written
            self._write_journal(journal)
            return written

    def report_context(self, report_id: str) -> str | None:
        """Return the context stored beside ``report_id``.

        Parameters
        ----------
        report_id : str
            The id of a stored report.

        Returns
        -------
        context : str or None
            The contents of ``context.md``, or ``None`` when the report has none.
        """
        path = self._report_directory(report_id) / "context.md"
        if not path.is_file():
            return None
        return path.read_text(encoding="UTF-8")

    def write_report_context(self, report_id: str, text: str) -> None:
        """Replace the context stored beside ``report_id``.

        The last write wins. This does not check a version.

        Parameters
        ----------
        report_id : str
            The id of a stored report.
        text : str
            The context to store.
        """
        _atomic_write(self._report_directory(report_id) / "context.md", text)

    def _read_journal(self) -> JournalRecord:
        """Return the stored journal, or an empty one when the file is absent."""
        path = self.path / "journal.json"
        if not path.is_file():
            return _empty_journal()
        return cast(JournalRecord, json.loads(path.read_text(encoding="UTF-8")))

    def _write_journal(self, journal: JournalRecord) -> None:
        """Replace ``journal.json`` without exposing a partial write."""
        _atomic_write(self.path / "journal.json", json.dumps(journal, indent=2))

    def _write_text(
        self, key: Literal["objective", "context"], text: str, version: int
    ) -> ProjectTextRecord:
        """Store one text record when ``version`` is still current."""
        with FileLock(self.path / ".journal.lock"):
            journal = self._read_journal()
            current = journal[key]
            if current["version"] != version:
                raise JournalConflictError(
                    f"The {key} changed since it was read.",
                    current=current,
                )
            written: ProjectTextRecord = {
                "text": text,
                "version": current["version"] + 1,
                "updated_at": datetime.now(UTC).isoformat(),
            }
            journal[key] = written
            self._write_journal(journal)
            return written

    def _report_directory(self, report_id: str) -> Path:
        """Return the directory of the stored report ``report_id``."""
        if "/" in report_id or "\\" in report_id:
            raise KeyError(report_id)
        matches = sorted(
            (self.path / "reports").glob(f"*__id_{glob.escape(report_id)}__*")
        )
        if not matches:
            raise KeyError(report_id)
        return matches[-1]

    @staticmethod
    def delete(*, name: str, workspace: str | Path) -> None:
        """
        Delete a local project.

        Parameters
        ----------
        name : str
            The name of the project.
        workspace : Path-like
            The workspace containing the project.
        """
        workspace = Path(workspace).expanduser().resolve()
        if not (workspace / ".SKORE_WORKSPACE").exists():
            raise ValueError(f"Not a skore workspace: {workspace}")
        path = workspace / "projects" / _check_name(name)
        if not path.exists():
            raise LookupError(name)
        shutil.rmtree(path)

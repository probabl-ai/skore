"""Definition of the payload used to associate the pickled report with the report."""

from collections.abc import Generator
from contextlib import contextmanager
from typing import Literal

import cloudpickle
from pydantic import Field

from skore import CrossValidationReport, EstimatorReport
from skore._plugins.hub.artifact.artifact import Artifact

Report = EstimatorReport | CrossValidationReport


class Pickle(Artifact):
    """
    Payload used to associate the pickled report with the report, using ``cloudpickle``.

    Attributes
    ----------
    project : Project
        The project to which the artifact's payload must be associated.
    content_type : str
        The content-type of the artifact content.
    report : EstimatorReport | CrossValidationReport
        The report to pickled.

    Notes
    -----
    It uploads the pickled report to the artifacts storage in a lazy way.

    The report is uploaded without its prediction/display cache and without its
    checks-results cache, to avoid salting the checksum.
    The report is primarily pickled on disk to reduce RAM footprint.
    """

    report: Report = Field(repr=False, exclude=True)
    content_type: Literal["application/octet-stream"] = "application/octet-stream"

    @contextmanager
    def content_to_upload(self) -> Generator[bytes, None, None]:
        """
        Content of the pickled report.

        Notes
        -----
        The report is pickled without its prediction/display cache and without its
        checks-results cache, to avoid salting the checksum.

        ``cloudpickle`` is used so estimators embedding locally defined functions
        serialize (issue #2792); the stream stays loadable by ``joblib``, which
        the hub project ``get`` uses for previously stored reports as well.
        """
        reports = [self.report] + getattr(self.report, "reports_", [])
        reports_with_cache = [
            (report, report._cache) for report in reports if hasattr(report, "_cache")
        ]
        reports_with_check_results_cache = [
            (report, report._check_results_cache)
            for report in reports
            if hasattr(report, "_check_results_cache")
        ]
        self.report._clear_cache()
        for report, _ in reports_with_check_results_cache:
            del report._check_results_cache

        try:
            yield cloudpickle.dumps(self.report)
        finally:
            for report, cache in reports_with_cache:
                report._cache = cache
            for report, check_results_cache in reports_with_check_results_cache:
                report._check_results_cache = check_results_cache

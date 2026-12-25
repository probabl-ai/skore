import warnings
from typing import Literal

import narwhals as nw

from skore._displays import TableReportDisplay
from skore._externals.pandas_accessors import DirNamesMixin
from skore._reports.base import _BaseAccessor
from skore._reports.estimator.report import EstimatorReport
from skore._utils.dataframe import (
    _align_frame_backend,
    _disambiguate_target_columns,
    _normalize_X_as_dataframe,
    _normalize_y_as_dataframe,
)


class _DataAccessor(_BaseAccessor[EstimatorReport], DirNamesMixin):
    """
    The data accessor helps you to get insights about the train and test datasets.

    It provides methods to create plots and to visualise the datasets.
    """

    def __init__(self, parent: EstimatorReport) -> None:
        super().__init__(parent)

    def _retrieve_data_as_frame(
        self,
        dataset: Literal["train", "test"],
        with_y: bool,
        data_source: Literal["train", "test", "both"],
    ):
        """Retrieve data as DataFrame.

        Parameters
        ----------
        dataset : {"train", "test"}
            The dataset to retrieve.

        with_y : bool
            Whether we should check that `y` is not None.

        data_source : {"train", "test", "both"}
            The dataset to analyze. If "train", only the training set is used.
            If "test", only the test set is used. If "both", both sets are concatenated
            vertically.

        Returns
        -------
        X : DataFrame
            The input data.

        y : DataFrame or None
            The target data.
        """
        err_msg = "{} is required when `data_source={!r}`."
        X = getattr(self._parent, f"X_{dataset}")
        y = getattr(self._parent, f"y_{dataset}")

        if X is None:
            raise ValueError(err_msg.format(f"X_{dataset}", data_source))
        X = _normalize_X_as_dataframe(X)

        if with_y:
            if y is None:
                raise ValueError(err_msg.format(f"y_{dataset}", data_source))

            y = _normalize_y_as_dataframe(y)

        return X, y

    def summarize(
        self,
        *,
        data_source: Literal["train", "test", "both"] = "both",
        with_y: bool = True,
        subsample: int | None = None,
        subsample_strategy: Literal["head", "random"] = "head",
        with_plots: bool = True,
        seed: int | None = None,
    ) -> TableReportDisplay:
        """Plot dataset statistics.

        Parameters
        ----------
        data_source : {"train", "test", "both"}, default="both"
            The dataset to summarize. If "train", only the training set is used.
            If "test", only the test set is used. If "both", both sets are concatenated
            vertically.

        with_y : bool, default=True
            Whether to include the target variable in the analysis. If True, the target
            variable is concatenated horizontally to the features.

        subsample : int, default=None
            The number of points to subsample the dataframe hold by the display, using
            the strategy set by ``subsample_strategy``. It must be a strictly positive
            integer. If ``None``, no subsampling is applied.

        subsample_strategy : {"head", "random"}, default="head"
            The strategy used to subsample the dataframe hold by the display. It only
            has an effect when ``subsample`` is not None.

            - If ``"head"``: subsample by taking the ``subsample`` first points of the
              dataframe, similar to Pandas: ``df.head(n)``.
            - If ``"random"``: randomly subsample the dataframe by using a uniform
              distribution. The random seed is controlled by ``seed``.

        with_plots : bool, default=True
            Whether to compute the TableReport plots, which can be computationally
            expensive.

        seed : int, default=None
            The random seed to use when randomly subsampling. It only has an effect when
            ``subsample`` is not None and ``subsample_strategy='random'``.

        Returns
        -------
        :class:`TableReportDisplay`
            A display object containing the dataset statistics and plots.

        Examples
        --------
        >>> from sklearn.datasets import load_breast_cancer
        >>> from sklearn.linear_model import LogisticRegression
        >>> from skore import evaluate
        >>> X, y = load_breast_cancer(return_X_y=True)
        >>> classifier = LogisticRegression(max_iter=10_000)
        >>> report = evaluate(classifier, X, y, splitter=0.2, pos_label=1)
        >>> report.data.summarize().frame()
        """
        df = self._prepare_dataframe_for_display(
            data_source=data_source,
            with_y=with_y,
            subsample=subsample,
            subsample_strategy=subsample_strategy,
            seed=seed,
        )
        return TableReportDisplay._compute_data_for_display(df, with_plots=with_plots)

    def analyze(self, **kwargs) -> TableReportDisplay:
        """Use :func:`~EstimatorReport.data.summarize` instead.

        This method is a deprecated alias.
        """
        warnings.warn(
            "data.analyze() is deprecated, use data.summarize() instead.",
            FutureWarning,
            stacklevel=2,
        )
        return self.summarize(**kwargs)

    def _prepare_dataframe_for_display(
        self, data_source, with_y, subsample, subsample_strategy, seed
    ):
        if data_source not in (data_source_options := ("train", "test", "both")):
            raise ValueError(
                f"'data_source' options are {data_source_options!r}, got {data_source}."
            )

        if subsample_strategy not in (subsample_strategy_options := ("head", "random")):
            raise ValueError(
                f"'subsample_strategy' options are {subsample_strategy_options!r}, got "
                f"{subsample_strategy}."
            )

        with_y_task_aware = with_y and (self._parent.ml_task != "clustering")

        if data_source == "train":
            X, y = self._retrieve_data_as_frame("train", with_y_task_aware, data_source)
            X = nw.from_native(X)
            if with_y_task_aware:
                y = _align_frame_backend(nw.from_native(y), X)
        elif data_source == "test":
            X, y = self._retrieve_data_as_frame("test", with_y_task_aware, data_source)
            X = nw.from_native(X)
            if with_y_task_aware:
                y = _align_frame_backend(nw.from_native(y), X)
        else:
            X_train, y_train = self._retrieve_data_as_frame(
                "train", with_y_task_aware, data_source
            )
            X_test, y_test = self._retrieve_data_as_frame(
                "test", with_y_task_aware, data_source
            )
            X = nw.concat(
                [nw.from_native(X_train), nw.from_native(X_test)],
                how="vertical",
            )
            if with_y_task_aware:
                y = _align_frame_backend(
                    nw.concat(
                        [nw.from_native(y_train), nw.from_native(y_test)],
                        how="vertical",
                    ),
                    X,
                )

        if with_y_task_aware:
            y = _disambiguate_target_columns(X, y)
            if data_source == "both":
                row_index = "__row_index__"
                df = (
                    X.with_row_index(row_index)
                    .join(y.with_row_index(row_index), on=row_index, how="inner")
                    .drop(row_index)
                )
            else:
                df = nw.concat([X, y], how="horizontal")
        else:
            df = X

        if subsample:
            if subsample_strategy == "head":
                df = df.head(subsample)
            else:  # subsample_strategy == "random":
                df = df.sample(subsample, seed=seed)

        return df.to_native()

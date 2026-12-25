from __future__ import annotations

import numbers
from collections import namedtuple
from typing import TYPE_CHECKING, Literal

import numpy as np
import seaborn as sns
from matplotlib.lines import Line2D
from pandas import DataFrame, Series
from sklearn.utils.validation import _num_samples, check_array

from skore._displays.base import DisplayMixin
from skore._displays.utils import (
    _concat_frames_with_column_data,
    _despine_matplotlib_axis,
    _reorder_categoricals_by_appearance,
    _validate_style_kwargs,
)
from skore._exceptions import PredictionShapeMismatchError
from skore._externals.sklearn_compat import _safe_indexing

if TYPE_CHECKING:
    from matplotlib.artist import Artist
    from matplotlib.figure import Figure
    from numpy.typing import ArrayLike

    from skore._sklearn.types import DataSource, MLTask, ReportType

RangeData = namedtuple("RangeData", ["min", "max"])

MAX_N_LABELS = 6  # 5 + 1 for the perfect model line


class PredictionErrorDisplay(DisplayMixin):
    """Plot the prediction error of a regression model.

    Parameters
    ----------
    prediction_error : DataFrame
        The prediction error data to display. The columns are

        - `estimator`
        - `data_source`
        - `split` (may be null)
        - `output`
        - `y_true`
        - `y_pred`
        - `residuals`.

    range_y_true : RangeData
        Global range of the true values.

    range_y_pred : RangeData
        Global range of the predicted values.

    range_residuals : RangeData
        Global range of the residuals.

    data_source : {"train", "test", "both"}
        The data source used to display the prediction error.

    ml_task : {"regression", "multioutput-regression"}
        The machine learning task.

    report_type : {"comparison-cross-validation", "comparison-estimator", \
            "cross-validation", "estimator"}
        The type of report.

    Attributes
    ----------
    range_y_true : RangeData
        Global range of the true target values.
    range_y_pred : RangeData
        Global range of the predicted values.
    range_residuals : RangeData
        Global range of the residuals.
    data_source : DataSource or "both"
        The data source used for the display.
    ml_task : MLTask
        The machine learning task.
    report_type : ReportType
        The type of report.

    See Also
    --------
    EstimatorReport.metrics.prediction_error : Create this display from a report.
    MetricsSummaryDisplay : Summarize scalar regression metrics.

    Examples
    --------
    >>> from sklearn.datasets import load_diabetes
    >>> from sklearn.linear_model import Ridge
    >>> from skore import evaluate
    >>> X, y = load_diabetes(return_X_y=True)
    >>> classifier = Ridge()
    >>> report = evaluate(classifier, X, y, splitter=0.2)
    >>> display = report.metrics.prediction_error()
    >>> display.plot(kind="actual_vs_predicted")
    """

    _default_relplot_kwargs = {
        "alpha": 0.5,
        "s": 15,
        "marker": "o",
        "aspect": 1.0,
    }
    _default_perfect_model_kwargs = {
        "color": "black",
        "alpha": 0.7,
        "linestyle": "--",
    }

    def __init__(
        self,
        *,
        prediction_error: DataFrame,
        range_y_true: RangeData,
        range_y_pred: RangeData,
        range_residuals: RangeData,
        data_source: DataSource | Literal["both"],
        ml_task: MLTask,
        report_type: ReportType,
    ) -> None:
        self._prediction_error = prediction_error
        self.range_y_true = range_y_true
        self.range_y_pred = range_y_pred
        self.range_residuals = range_residuals
        self.data_source = data_source
        self.ml_task = ml_task
        self.report_type = report_type

    @classmethod
    def _concatenate(
        cls,
        child_displays: list[PredictionErrorDisplay],
        *,
        report_type: ReportType,
        data_source: None | Literal["both"] = None,
        column_data: dict[str, list] | None = None,
    ) -> PredictionErrorDisplay:
        """Build a prediction-error display by concatenating child displays."""
        first_display = child_displays[0]
        return cls(
            prediction_error=_concat_frames_with_column_data(
                [display._prediction_error for display in child_displays],
                column_data,
            ),
            range_y_true=RangeData(
                min(display.range_y_true.min for display in child_displays),
                max(display.range_y_true.max for display in child_displays),
            ),
            range_y_pred=RangeData(
                min(display.range_y_pred.min for display in child_displays),
                max(display.range_y_pred.max for display in child_displays),
            ),
            range_residuals=RangeData(
                min(display.range_residuals.min for display in child_displays),
                max(display.range_residuals.max for display in child_displays),
            ),
            data_source=data_source or first_display.data_source,
            ml_task=first_display.ml_task,
            report_type=report_type,
        )

    @DisplayMixin.style_plot
    def plot(
        self,
        *,
        subplot_by: (
            Literal["auto", "data_source", "split", "estimator", "output"] | None
        ) = "auto",
        kind: Literal[
            "actual_vs_predicted", "residual_vs_predicted"
        ] = "residual_vs_predicted",
        despine: bool = True,
    ) -> Figure:
        """Plot the prediction error.

        Parameters
        ----------
        subplot_by : {"auto", "data_source", "split", "estimator", "output"} or \
                None, default="auto"
            The variable to use for creating subplots:

            - "auto" creates subplots by estimator for comparison reports, otherwise
              uses a single plot.
            - "data_source" creates subplots by data source (train/test).
            - "split" creates subplots by cross-validation split.
            - "estimator" creates subplots by estimator.
            - "output" creates subplots by output target.
            - None creates a single plot.

        kind : {"actual_vs_predicted", "residual_vs_predicted"}, \
                default="residual_vs_predicted"
            The type of plot to draw:

            - "actual_vs_predicted" draws the observed values (y-axis) vs.
              the predicted values (x-axis).
            - "residual_vs_predicted" draws the residuals, i.e. difference
              between observed and predicted values, (y-axis) vs. the predicted
              values (x-axis).

        despine : bool, default=True
            Whether to remove the top and right spines from the plot.

        Returns
        -------
        matplotlib.figure.Figure
            Figure containing the prediction error plot.

        Examples
        --------
        >>> from sklearn.datasets import load_diabetes
        >>> from sklearn.linear_model import Ridge
        >>> from skore import evaluate
        >>> X, y = load_diabetes(return_X_y=True)
        >>> classifier = Ridge()
        >>> report = evaluate(classifier, X, y, splitter=0.2)
        >>> display = report.metrics.prediction_error()
        >>> display.plot(kind="actual_vs_predicted")
        """
        return self._plot(
            subplot_by=subplot_by,
            kind=kind,
            despine=despine,
        )

    def _plot_matplotlib(
        self,
        *,
        subplot_by: (
            Literal["auto", "data_source", "split", "estimator", "output"] | None
        ) = "auto",
        kind: Literal[
            "actual_vs_predicted", "residual_vs_predicted"
        ] = "residual_vs_predicted",
        despine: bool = True,
    ) -> Figure:
        """Matplolib implementation of the `plot` method."""
        expected_kind = ("actual_vs_predicted", "residual_vs_predicted")
        if kind not in expected_kind:
            raise ValueError(
                f"`kind` must be one of {', '.join(expected_kind)}. "
                f"Got {kind!r} instead."
            )

        if kind == "actual_vs_predicted":
            xlabel, ylabel = "Predicted values", "Actual values"
            y_plot = "y_true"
            min_value = min(self.range_y_pred.min, self.range_y_true.min)
            max_value = max(self.range_y_pred.max, self.range_y_true.max)
            x_range_perfect_pred = [min_value - 0.1, max_value + 0.1]
            y_range_perfect_pred = [min_value - 0.1, max_value + 0.1]
            y_line = y_range_perfect_pred
        else:  # kind == "residual_vs_predicted"
            xlabel, ylabel = "Predicted values", "Residuals (actual - predicted)"
            y_plot = "residuals"
            x_range_perfect_pred = [
                self.range_y_pred.min - 0.1,
                self.range_y_pred.max + 0.1,
            ]
            y_range_perfect_pred = [
                self.range_residuals.min - 0.1,
                self.range_residuals.max + 0.1,
            ]
            y_line = [0, 0]

        plot_data = (
            self.frame().copy()
        )  # Ensure a fresh DataFrame since `frame()` returns a slice
        col, hue, style = self._get_plot_columns(subplot_by)
        plot_data = _reorder_categoricals_by_appearance(plot_data, [col, hue, style])
        relplot_kwargs = {
            "col": col,
            "hue": hue,
            "style": style,
            **self._default_relplot_kwargs,
        }
        if hue:
            relplot_kwargs["hue_order"] = plot_data[hue].unique().tolist()
        if style == "data_source":
            relplot_kwargs["style_order"] = ["train", "test"]

        facet = sns.relplot(
            data=plot_data,
            x="y_pred",
            y=y_plot,
            kind="scatter",
            **_validate_style_kwargs(relplot_kwargs, {}),
        )
        figure, axes = facet.figure, facet.axes.flatten()

        title = "Prediction Error"
        if "comparison" not in self.report_type:
            title += f" for {self._prediction_error['estimator'].cat.categories.item()}"
        info_data_source = (
            f"Data source: {self.data_source.capitalize()} set"
            if self.data_source in ("train", "test")
            else "Data source: Train and Test"
            if self.data_source == "both"
            else None
        )
        if info_data_source is not None:
            title += f"\n{info_data_source}"
        figure.suptitle(title)

        for ax in axes:
            ax.plot(
                x_range_perfect_pred,
                y_line,
                **self._default_perfect_model_kwargs,
            )
            ax.set(
                xlabel=xlabel,
                ylabel=ylabel,
                xlim=x_range_perfect_pred,
                ylim=y_range_perfect_pred,
                xticks=np.linspace(
                    x_range_perfect_pred[0], x_range_perfect_pred[1], num=5
                ),
                yticks=np.linspace(
                    y_range_perfect_pred[0], y_range_perfect_pred[1], num=5
                ),
            )

            if despine:
                _despine_matplotlib_axis(
                    ax, x_range=ax.get_xlim(), y_range=ax.get_ylim()
                )

        # Add the perfect model line to the legend
        # We retrieve the legend elements created by seaborn, add the perfect model line
        # and create a new legend manually.
        handles: list[Artist] = []
        labels: list[str] = []
        if facet._legend is not None:
            handles, labels = self._format_relplot_legend(
                facet._legend.legend_handles,
                [t.get_text() for t in facet._legend.get_texts()],
                hue=hue,
                style=style,
                plot_data=plot_data,
            )
            facet._legend.remove()
        handles.append(
            Line2D([0], [0], **self._default_perfect_model_kwargs)  # type: ignore[arg-type]
        )

        labels.append("Perfect predictions")

        axes[len(axes) // 2].legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.3),
            ncol=1,
            frameon=True,
        )

        w, h = figure.get_size_inches()
        figure.set_size_inches(w, h + 0.25 * len(labels))

        return figure

    def _get_plot_columns(
        self,
        subplot_by: Literal["auto", "estimator", "data_source", "split", "output"]
        | None,
    ) -> tuple[str | None, str | None, str | None]:
        """Validate the `subplot_by` parameter.

        Parameters
        ----------
        subplot_by : {"auto", "estimator", "data_source", "split", "output"} or \
                None, default="auto"
            The variable to use for subplotting.

        Returns
        -------
        tuple of (str or None, str or None, str or None)
            A tuple containing (col, hue, style) where:
            - col: Column variable for subplots
            - hue: Variable for color encoding
            - style: Variable for marker style
        """
        is_comparison = "comparison" in self.report_type
        is_crossvalidation = "cross-validation" in self.report_type
        is_multioutput = self.ml_task == "multioutput-regression"
        has_both_sources = self.data_source == "both"
        allow_extra_dims = not (is_multioutput and is_comparison)

        valid_subplot_by: list[str | None] = ["auto"]
        hue_candidates = []

        if has_both_sources and allow_extra_dims:
            valid_subplot_by.append("data_source")
        if is_multioutput:
            valid_subplot_by.append("output")
            hue_candidates.append("output")
        if is_crossvalidation and allow_extra_dims:
            valid_subplot_by.append("split")
            hue_candidates.append("split")
        if is_comparison:
            valid_subplot_by.append("estimator")
            hue_candidates.append("estimator")
        else:
            valid_subplot_by.append(None)

        if subplot_by not in valid_subplot_by:
            raise ValueError(
                f"Invalid `subplot_by` parameter. Valid options are: "
                f"{', '.join(str(s) for s in valid_subplot_by)}. "
                f"Got '{subplot_by}' instead."
            )

        if subplot_by == "auto":
            col = "estimator" if is_comparison else None
        else:
            col = subplot_by
        hue = hue[0] if (hue := [c for c in hue_candidates if c != col]) else None
        style = "data_source" if has_both_sources and col != "data_source" else None

        return col, hue, style

    @staticmethod
    def _format_relplot_legend(
        handles: list[Artist],
        labels: list[str],
        *,
        hue: str | None,
        style: str | None,
        plot_data: DataFrame,
    ) -> tuple[list[Artist], list[str]]:
        """Filter seaborn legend entries and format hue labels."""
        hue_values = (
            {str(value) for value in plot_data[hue].unique()}
            if hue is not None
            else set()
        )
        formatted_handles = []
        formatted_labels = []
        for handle, label in zip(handles, labels, strict=True):
            if (hue is not None and label == hue) or (
                style is not None and label == style
            ):
                continue
            if hue == "split" and label in hue_values:
                label = f"Split #{label}"
            elif hue == "output" and label in hue_values:
                label = f"Output #{label}"
            formatted_handles.append(handle)
            formatted_labels.append(label)
        return formatted_handles, formatted_labels

    @classmethod
    def _compute_data_for_display(
        cls,
        y_true: ArrayLike,
        y_pred: ArrayLike,
        *,
        report_type: ReportType,
        estimator_name: str,
        ml_task: MLTask,
        data_source: DataSource,
        subsample: float | int | None = 1_000,
        seed: int | None = None,
        **kwargs,
    ) -> PredictionErrorDisplay:
        """Plot the prediction error given the true and predicted targets.

        Parameters
        ----------
        y_true : array-like of shape (n_samples,) or (n_samples, n_outputs)
            True target values.

        y_pred : array-like of shape (n_samples,) or (n_samples, n_outputs)
            Predicted target values.

        estimator_name : str
            The estimator name to attach to the display data.

        report_type : {"comparison-cross-validation", "comparison-estimator", \
                "cross-validation", "estimator"}
            The type of report.

        estimators : list of estimator instances
            The estimators from which `y_pred` is obtained.

        ml_task : {"regression", "multioutput-regression"}
            The machine learning task.

        data_source : {"train", "test"}
            The data source used to compute the prediction error curve.

        subsample : float, int or None, default=1_000
            Sampling the samples to be shown on the scatter plot. If `float`,
            it should be between 0 and 1 and represents the proportion of the
            original dataset. If `int`, it represents the number of samples
            display on the scatter plot. If `None`, no subsampling will be
            applied. by default, 1000 samples or less will be displayed.

        seed : int, default=None
            The seed used to initialize the random number generator used for the
            subsampling.

        **kwargs : dict
            Additional keyword arguments that are ignored for compatibility with
            other metrics displays. Here, `estimators` is ignored.

        Returns
        -------
        display : PredictionErrorDisplay
        """
        rng = np.random.default_rng(seed)
        if isinstance(subsample, numbers.Integral):
            if subsample <= 0:
                raise ValueError(
                    f"When an integer, subsample={subsample} should be positive."
                )
        elif isinstance(subsample, numbers.Real) and (subsample <= 0 or subsample >= 1):
            raise ValueError(
                f"When a floating-point, subsample={subsample} should be in the "
                "(0, 1) range."
            )

        if ml_task not in ["regression", "multioutput-regression"]:  # pragma: no cover
            raise ValueError(
                "The machine learning task must be 'regression' or"
                f" 'multioutput-regression'. Got {ml_task} instead."
            )

        n_samples = _num_samples(y_true)
        if subsample is None:
            subsample_ = n_samples
        elif isinstance(subsample, numbers.Integral):
            subsample_ = subsample
        else:  # subsample is a float
            subsample_ = int(n_samples * subsample)

        if subsample_ < n_samples:
            indices = rng.choice(np.arange(n_samples), size=subsample_, replace=False)
            y_true_sample = check_array(
                _safe_indexing(y_true, indices, axis=0), ensure_2d=False
            )
            y_pred_sample = check_array(
                _safe_indexing(y_pred, indices, axis=0), ensure_2d=False
            )
        else:
            y_true_sample = check_array(y_true, ensure_2d=False)
            y_pred_sample = check_array(y_pred, ensure_2d=False)

        # In some cases estimators output a prediction with a different shape
        # than y, e.g. predicting multiple quantiles. We cannot compute this
        # display because we don't know how to interpret the prediction
        # (scikit-learn has no API for predicting distributions in regression).
        # We raise a custom error so it can easily be caught, for example to
        # skip this display while uploading to the hub.
        if ml_task == "multioutput-regression":
            if y_true_sample.ndim != 2 or y_pred_sample.shape != y_true_sample.shape:
                raise PredictionShapeMismatchError(
                    "Prediction error display requires multi-output predictions to "
                    "have the same shape as the targets; got y_true with shape "
                    f"{y_true_sample.shape} and y_pred with shape "
                    f"{y_pred_sample.shape}."
                )
        elif y_true_sample.ndim != 1 or y_pred_sample.ndim != 1:
            raise PredictionShapeMismatchError(
                "Prediction error display requires single-output predictions to be "
                "one-dimensional; got y_true with shape "
                f"{y_true_sample.shape} and y_pred with shape "
                f"{y_pred_sample.shape}."
            )

        residuals_sample = y_true_sample - y_pred_sample
        n = len(y_true_sample)

        def repeat_category(value: object, n_repeats: int) -> object:
            return Series([value], dtype="category").repeat(n_repeats).array

        if ml_task == "multioutput-regression":
            n_outputs = y_true_sample.shape[1]
            prediction_error_data = {
                "output": (
                    Series(np.arange(n_outputs), dtype="category").repeat(n).array
                ),
                "y_true": y_true_sample.reshape(-1, order="F"),
                "y_pred": y_pred_sample.reshape(-1, order="F"),
                "residuals": residuals_sample.reshape(-1, order="F"),
            }
        else:
            prediction_error_data = {
                "output": repeat_category(np.nan, n),
                "y_true": y_true_sample,
                "y_pred": y_pred_sample,
                "residuals": residuals_sample,
            }

        n_display = len(prediction_error_data["y_true"])
        prediction_error = DataFrame(
            {
                "estimator": repeat_category(estimator_name, n_display),
                "data_source": repeat_category(data_source, n_display),
                "split": repeat_category(None, n_display),
                **prediction_error_data,
            }
        )

        range_y_true = RangeData(min=np.min(y_true_sample), max=np.max(y_true_sample))
        range_y_pred = RangeData(min=np.min(y_pred_sample), max=np.max(y_pred_sample))
        range_residuals = RangeData(
            min=np.min(residuals_sample), max=np.max(residuals_sample)
        )

        return cls(
            prediction_error=prediction_error,
            range_y_true=range_y_true,
            range_y_pred=range_y_pred,
            range_residuals=range_residuals,
            data_source=data_source,
            ml_task=ml_task,
            report_type=report_type,
        )

    def frame(self) -> DataFrame:
        """Get the data used to create the prediction error plot.

        Returns
        -------
        DataFrame
            A DataFrame containing the prediction error data with columns depending on
            the report type:

            - `estimator`: Name of the estimator (when comparing estimators)
            - `split`: Cross-validation split ID (when doing cross-validation)
            - `data_source` : train or test set (when displaying both data sources)
            - `output`: Index of the output target (for multioutput-regression)
            - `y_true`: True target values
            - `y_pred`: Predicted target values
            - `residuals`: Difference between true and predicted values
              `(y_true - y_pred)`


        Examples
        --------
        >>> from sklearn.datasets import load_diabetes
        >>> from sklearn.linear_model import Ridge
        >>> from skore import evaluate
        >>> X, y = load_diabetes(return_X_y=True)
        >>> reg = Ridge()
        >>> report = evaluate(reg, X, y, splitter=0.2)
        >>> display = report.metrics.prediction_error()
        >>> df = display.frame()
        """
        statistical_columns = ["y_true", "y_pred", "residuals"]

        if self.data_source == "both":
            statistical_columns = ["data_source"] + statistical_columns
        if self.ml_task == "multioutput-regression":
            statistical_columns = ["output"] + statistical_columns

        if self.report_type == "estimator":
            columns = statistical_columns
        elif self.report_type == "cross-validation":
            columns = ["split"] + statistical_columns
        elif self.report_type == "comparison-estimator":
            columns = ["estimator"] + statistical_columns
        else:  # self.report_type == "comparison-cross-validation"
            columns = ["estimator", "split"] + statistical_columns

        return self._prediction_error[columns]

    # ignore the type signature because we override kwargs by specifying the name of
    # the parameters for the user.
    def set_style(  # type: ignore[override]
        self,
        *,
        policy: Literal["override", "update"] = "update",
        relplot_kwargs: dict | None = None,
        perfect_model_kwargs: dict | None = None,
    ):
        """Set the style parameters for the display.

        Parameters
        ----------
        policy : {"override", "update"}, default="update"
            Policy to use when setting the style parameters.
            If "override", each provided group replaces the previous value.
            Omitted groups are left unchanged.
            If "update", merge provided values into the existing settings.
            Passed keys replace the previous value. Nested dictionaries are
            merged the same way, so omitted keys are kept.

        relplot_kwargs : dict, default=None
            Additional keyword arguments to be passed to :func:`seaborn.relplot` for
            rendering the scatter plot(s). Common options include `palette`, `alpha`,
            `s`, `marker`, etc.

        perfect_model_kwargs : dict, default=None
            Additional keyword arguments to be passed to :func:`matplotlib.pyplot.plot`
            for drawing the perfect prediction line. Common options include `color`,
            `alpha`, `linestyle`, etc.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If a style parameter is unknown.
        """
        return super().set_style(
            policy=policy,
            relplot_kwargs=relplot_kwargs,
            perfect_model_kwargs=perfect_model_kwargs,
        )

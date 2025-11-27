from __future__ import annotations

from functools import reduce
from typing import TYPE_CHECKING
from typing import Any
from typing import Callable
from typing import Iterable

from narwhals import dtypes
from narwhals._expression_parsing import parse_into_exprs
from narwhals._pandas_like.dataframe import PandasLikeDataFrame
from narwhals._pandas_like.expr import PandasLikeExpr
from narwhals._pandas_like.selectors import PandasSelectorNamespace
from narwhals._pandas_like.series import PandasLikeSeries
from narwhals._pandas_like.utils import create_native_series
from narwhals._pandas_like.utils import horizontal_concat
from narwhals._pandas_like.utils import vertical_concat
from narwhals.utils import flatten

if TYPE_CHECKING:
    from narwhals._pandas_like.typing import IntoPandasLikeExpr
    from narwhals._pandas_like.utils import Implementation


class PandasLikeNamespace:
    Int64 = dtypes.Int64
    Int32 = dtypes.Int32
    Int16 = dtypes.Int16
    Int8 = dtypes.Int8
    UInt64 = dtypes.UInt64
    UInt32 = dtypes.UInt32
    UInt16 = dtypes.UInt16
    UInt8 = dtypes.UInt8
    Float64 = dtypes.Float64
    Float32 = dtypes.Float32
    Boolean = dtypes.Boolean
    Object = dtypes.Object
    Unknown = dtypes.Unknown
    Categorical = dtypes.Categorical
    Enum = dtypes.Enum
    String = dtypes.String
    Datetime = dtypes.Datetime
    Duration = dtypes.Duration
    Date = dtypes.Date

    @property
    def selectors(self) -> PandasSelectorNamespace:
        """Return the selector namespace."""
        return PandasSelectorNamespace(self._implementation)

    def __init__(self, implementation: Implementation, backend_version: tuple[int, ...]) -> None:
        """Initialize the namespace with the given implementation and version."""
        self._implementation = implementation
        self._backend_version = backend_version

    def _create_expr_from_callable(self, func: Callable[[PandasLikeDataFrame], list[PandasLikeSeries]], *, depth: int, function_name: str, root_names: list[str] | None, output_names: list[str] | None) -> PandasLikeExpr:
        """Create an expression from a callable function."""
        return PandasLikeExpr(
            self._implementation,
            func,
            depth=depth,
            function_name=function_name,
            root_names=root_names,
            output_names=output_names,
        )

    def _create_series_from_scalar(self, value: Any, series: PandasLikeSeries) -> PandasLikeSeries:
        """Create a series from a scalar value."""
        native_series = create_native_series(self._implementation, [value] * len(series), series.dtype)
        return PandasLikeSeries(native_series, implementation=self._implementation)

    def _create_expr_from_series(self, series: PandasLikeSeries) -> PandasLikeExpr:
        """Create an expression from a series."""
        return PandasLikeExpr.from_series(self._implementation, series)

    def _create_compliant_series(self, value: Any) -> PandasLikeSeries:
        """Create a series that complies with the implementation."""
        native_series = create_native_series(self._implementation, value)
        return PandasLikeSeries(native_series, implementation=self._implementation)

    def col(self, *column_names: str | Iterable[str]) -> PandasLikeExpr:
        """Select one or more columns."""
        names = flatten(column_names)
        return self._create_expr_from_callable(
            lambda df: [df._series[name] for name in names],
            depth=0,
            function_name="col",
            root_names=names,
            output_names=names,
        )

    def all(self) -> PandasLikeExpr:
        """Select all columns."""
        return self._create_expr_from_callable(
            lambda df: list(df._series.values()),
            depth=0,
            function_name="all",
            root_names=None,
            output_names=None,
        )

    def lit(self, value: Any, dtype: dtypes.DType | None = None) -> PandasLikeExpr:
        """Create a literal expression."""
        def func(df: PandasLikeDataFrame) -> list[PandasLikeSeries]:
            series = next(iter(df._series.values())) if df._series else None
            if series is None:
                native_series = create_native_series(self._implementation, [value], dtype)
                return [PandasLikeSeries(native_series, implementation=self._implementation)]
            return [self._create_series_from_scalar(value, series)]
        return self._create_expr_from_callable(
            func,
            depth=0,
            function_name="lit",
            root_names=None,
            output_names=None,
        )

    def sum(self, *column_names: str) -> PandasLikeExpr:
        """Compute the sum of columns."""
        return self._create_expr_from_callable(
            lambda df: [df._series[name].sum() for name in column_names],
            depth=1,
            function_name="sum",
            root_names=column_names,
            output_names=column_names,
        )

    def mean(self, *column_names: str) -> PandasLikeExpr:
        """Compute the mean of columns."""
        return self._create_expr_from_callable(
            lambda df: [df._series[name].mean() for name in column_names],
            depth=1,
            function_name="mean",
            root_names=column_names,
            output_names=column_names,
        )

    def max(self, *column_names: str) -> PandasLikeExpr:
        """Compute the maximum of columns."""
        return self._create_expr_from_callable(
            lambda df: [df._series[name].max() for name in column_names],
            depth=1,
            function_name="max",
            root_names=column_names,
            output_names=column_names,
        )

    def min(self, *column_names: str) -> PandasLikeExpr:
        """Compute the minimum of columns."""
        return self._create_expr_from_callable(
            lambda df: [df._series[name].min() for name in column_names],
            depth=1,
            function_name="min",
            root_names=column_names,
            output_names=column_names,
        )

    def len(self) -> PandasLikeExpr:
        """Get the length of the dataframe."""
        return self._create_expr_from_callable(
            lambda df: [self._create_compliant_series(len(df))],
            depth=1,
            function_name="len",
            root_names=None,
            output_names=None,
        )

    def sum_horizontal(self, *exprs: IntoPandasLikeExpr) -> PandasLikeExpr:
        """Compute the horizontal sum of expressions."""
        parsed_exprs = parse_into_exprs(self._implementation, *exprs)
        return reduce(lambda a, b: a + b, parsed_exprs)

    def all_horizontal(self, *exprs: IntoPandasLikeExpr) -> PandasLikeExpr:
        """Compute the horizontal all of expressions."""
        parsed_exprs = parse_into_exprs(self._implementation, *exprs)
        return reduce(lambda a, b: a & b, parsed_exprs)

    def concat(self, items: Iterable[PandasLikeDataFrame], *, how: str = 'vertical') -> PandasLikeDataFrame:
        """Concatenate dataframes."""
        items = list(items)
        if how == 'vertical':
            return vertical_concat(self._implementation, items)
        elif how == 'horizontal':
            return horizontal_concat(self._implementation, items)
        else:
            raise ValueError(f"Invalid how argument: {how}")

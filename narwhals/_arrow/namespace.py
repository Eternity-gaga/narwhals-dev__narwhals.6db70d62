from __future__ import annotations

from functools import reduce
from typing import TYPE_CHECKING
from typing import Any
from typing import Iterable

from narwhals import dtypes
from narwhals._arrow.expr import ArrowExpr
from narwhals._expression_parsing import parse_into_exprs
from narwhals.dependencies import get_pyarrow
from narwhals.utils import flatten

if TYPE_CHECKING:
    from typing import Callable

    from narwhals._arrow.dataframe import ArrowDataFrame
    from narwhals._arrow.expr import ArrowExpr
    from narwhals._arrow.series import ArrowSeries
    from narwhals._arrow.typing import IntoArrowExpr


class ArrowNamespace:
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

    def _create_expr_from_callable(self, func: Callable[[ArrowDataFrame],
        list[ArrowSeries]], *, depth: int, function_name: str, root_names:
        (list[str] | None), output_names: (list[str] | None)) -> ArrowExpr:
        return ArrowExpr._from_callable(
            func,
            depth=depth,
            function_name=function_name,
            root_names=root_names,
            output_names=output_names,
        )

    def _create_expr_from_series(self, series: ArrowSeries) -> ArrowExpr:
        return ArrowExpr._from_series(series)

    def _create_series_from_scalar(self, value: Any, series: ArrowSeries
        ) -> ArrowSeries:
        pa = get_pyarrow()
        return series.__class__(
            pa.array([value] * len(series._series), type=series._series.type),
            implementation=series._implementation,
        )

    def _create_compliant_series(self, value: Any) -> ArrowSeries:
        pa = get_pyarrow()
        from narwhals._arrow.series import ArrowSeries
        return ArrowSeries(pa.array([value]), implementation="arrow")

    def __init__(self, *, backend_version: tuple[int, ...]) -> None:
        self._backend_version = backend_version

    def col(self, *column_names: (str | Iterable[str])) -> ArrowExpr:
        from narwhals._arrow.expr import ArrowExpr

        _column_names = flatten(column_names)
        return ArrowExpr._from_column_selection(_column_names)

    def all(self) -> ArrowExpr:
        return ArrowExpr._from_aggregation("all")

    def all_horizontal(self, *exprs: IntoArrowExpr) -> ArrowExpr:
        parsed_exprs = parse_into_exprs(*exprs, implementation="arrow")
        return reduce(lambda a, b: a & b, parsed_exprs)

    def sum_horizontal(self, *exprs: IntoArrowExpr) -> ArrowExpr:
        parsed_exprs = parse_into_exprs(*exprs, implementation="arrow")
        return reduce(lambda a, b: a + b, parsed_exprs)

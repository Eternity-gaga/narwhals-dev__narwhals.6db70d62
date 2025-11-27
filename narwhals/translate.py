from __future__ import annotations

from functools import wraps
from typing import TYPE_CHECKING
from typing import Any
from typing import Callable
from typing import Literal
from typing import TypeVar
from typing import overload

from narwhals.dependencies import get_cudf
from narwhals.dependencies import get_modin
from narwhals.dependencies import get_pandas
from narwhals.dependencies import get_polars
from narwhals.dependencies import get_pyarrow

if TYPE_CHECKING:
    from narwhals.dataframe import DataFrame
    from narwhals.dataframe import LazyFrame
    from narwhals.series import Series
    from narwhals.typing import IntoDataFrameT
    from narwhals.typing import IntoFrameT

T = TypeVar("T")


@overload
def to_native(
    narwhals_object: DataFrame[IntoDataFrameT], *, strict: Literal[True] = ...
) -> IntoDataFrameT: ...
@overload
def to_native(
    narwhals_object: LazyFrame[IntoFrameT], *, strict: Literal[True] = ...
) -> IntoFrameT: ...
@overload
def to_native(narwhals_object: Series, *, strict: Literal[True] = ...) -> Any: ...
@overload
def to_native(narwhals_object: Any, *, strict: bool) -> Any: ...


def to_native(
    narwhals_object: DataFrame[IntoFrameT] | LazyFrame[IntoFrameT] | Series,
    *,
    strict: bool = True,
) -> IntoFrameT | Any:
    """
    Convert Narwhals object to native one.

    Arguments:
        narwhals_object: Narwhals object.
        strict: whether to raise on non-Narwhals input.

    Returns:
        Object of class that user started with.
    """
    from narwhals.dataframe import BaseFrame
    from narwhals.series import Series

    if isinstance(narwhals_object, BaseFrame):
        return (
            narwhals_object._compliant_frame
            if narwhals_object._is_polars
            else narwhals_object._compliant_frame._native_dataframe
        )
    if isinstance(narwhals_object, Series):
        return (
            narwhals_object._compliant_series
            if narwhals_object._is_polars
            else narwhals_object._compliant_series._native_series
        )

    if strict:
        msg = f"Expected Narwhals object, got {type(narwhals_object)}."
        raise TypeError(msg)
    return narwhals_object


@overload
def from_native(
    native_object: Any,
    *,
    strict: Literal[False],
    eager_only: Literal[True],
    series_only: None = ...,
    allow_series: Literal[True],
) -> Any: ...


@overload
def from_native(
    native_object: IntoDataFrameT | T,
    *,
    strict: Literal[False],
    eager_only: Literal[True],
    series_only: None = ...,
    allow_series: None = ...,
) -> DataFrame[IntoDataFrameT] | T: ...


@overload
def from_native(
    native_object: Any,
    *,
    strict: Literal[False],
    eager_only: None = ...,
    series_only: None = ...,
    allow_series: Literal[True],
) -> Any: ...


@overload
def from_native(
    native_object: Any,
    *,
    strict: Literal[False],
    eager_only: None = ...,
    series_only: Literal[True],
    allow_series: None = ...,
) -> Any: ...


@overload
def from_native(
    native_object: IntoFrameT | T,
    *,
    strict: Literal[False],
    eager_only: None = ...,
    series_only: None = ...,
    allow_series: None = ...,
) -> DataFrame[IntoFrameT] | LazyFrame[IntoFrameT] | T: ...


@overload
def from_native(
    native_object: Any,
    *,
    strict: Literal[True] = ...,
    eager_only: Literal[True],
    series_only: None = ...,
    allow_series: Literal[True],
) -> DataFrame[Any] | Series:
    """
    from_native(df, strict=False)
    """


@overload
def from_native(
    native_object: IntoDataFrameT,
    *,
    strict: Literal[True] = ...,
    eager_only: Literal[True],
    series_only: None = ...,
    allow_series: None = ...,
) -> DataFrame[IntoDataFrameT]:
    """
    from_native(df, strict=True, eager_only=True, allow_series=True)
    from_native(df, eager_only=True, allow_series=True)
    """


@overload
def from_native(
    native_object: Any,
    *,
    strict: Literal[True] = ...,
    eager_only: None = ...,
    series_only: None = ...,
    allow_series: Literal[True],
) -> DataFrame[Any] | LazyFrame[Any] | Series:
    """
    from_native(df, strict=True, eager_only=True)
    from_native(df, eager_only=True)
    """


@overload
def from_native(
    native_object: Any,
    *,
    strict: Literal[True] = ...,
    eager_only: None = ...,
    series_only: Literal[True],
    allow_series: None = ...,
) -> Series:
    """
    from_native(df, strict=True, series_only=True)
    from_native(df, series_only=True)
    """


@overload
def from_native(
    native_object: IntoFrameT,
    *,
    strict: Literal[True] = ...,
    eager_only: None = ...,
    series_only: None = ...,
    allow_series: None = ...,
) -> DataFrame[IntoFrameT] | LazyFrame[IntoFrameT]:
    """
    from_native(df, strict=True)
    from_native(df)
    """


# All params passed in as variables
@overload
def from_native(
    native_object: Any,
    *,
    strict: bool,
    eager_only: bool | None,
    series_only: bool | None,
    allow_series: bool | None,
) -> Any: ...


def from_native(native_object: Any, *, strict: bool=True, eager_only: (bool |
    None)=None, series_only: (bool | None)=None, allow_series: (bool | None
    )=None) ->Any:
    """
    Convert dataframe/series to Narwhals DataFrame, LazyFrame, or Series.

    Arguments:
        native_object: Raw object from user.
            Depending on the other arguments, input object can be:

            - pandas.DataFrame
            - polars.DataFrame
            - polars.LazyFrame
            - anything with a `__narwhals_dataframe__` or `__narwhals_lazyframe__` method
            - pandas.Series
            - polars.Series
            - anything with a `__narwhals_series__` method
        strict: Whether to raise if object can't be converted (default) or
            to just leave it as-is.
        eager_only: Whether to only allow eager objects.
        series_only: Whether to only allow series.
        allow_series: Whether to allow series (default is only dataframe / lazyframe).

    Returns:
        narwhals.DataFrame or narwhals.LazyFrame or narwhals.Series
    """
    from narwhals.dataframe import DataFrame
    from narwhals.dataframe import LazyFrame
    from narwhals.series import Series

    # Handle series conversion
    if hasattr(native_object, '__narwhals_series__'):
        if series_only is not None and not series_only:
            if strict:
                raise TypeError("Series input not allowed when series_only=False")
            return native_object
        return Series(native_object.__narwhals_series__())

    # Handle dataframe/lazyframe conversion
    if hasattr(native_object, '__narwhals_dataframe__'):
        if series_only is not None and series_only:
            if strict:
                raise TypeError("DataFrame input not allowed when series_only=True")
            return native_object
        if eager_only:
            return DataFrame(native_object.__narwhals_dataframe__())
        return DataFrame(native_object.__narwhals_dataframe__())

    if hasattr(native_object, '__narwhals_lazyframe__'):
        if series_only is not None and series_only:
            if strict:
                raise TypeError("LazyFrame input not allowed when series_only=True")
            return native_object
        if eager_only:
            if strict:
                raise TypeError("LazyFrame input not allowed when eager_only=True")
            return native_object
        return LazyFrame(native_object.__narwhals_lazyframe__())

    # Handle pandas/polars objects
    pd = get_pandas()
    pl = get_polars()
    if pd is not None and isinstance(native_object, (pd.DataFrame, pd.Series)):
        if isinstance(native_object, pd.Series):
            if series_only is not None and not series_only:
                if strict:
                    raise TypeError("Series input not allowed when series_only=False")
                return native_object
            return Series(native_object)
        else:  # DataFrame
            if series_only is not None and series_only:
                if strict:
                    raise TypeError("DataFrame input not allowed when series_only=True")
                return native_object
            if eager_only is not None and not eager_only:
                return DataFrame(native_object)
            return DataFrame(native_object)

    if pl is not None and isinstance(native_object, (pl.DataFrame, pl.LazyFrame, pl.Series)):
        if isinstance(native_object, pl.Series):
            if series_only is not None and not series_only:
                if strict:
                    raise TypeError("Series input not allowed when series_only=False")
                return native_object
            return Series(native_object)
        elif isinstance(native_object, pl.DataFrame):
            if series_only is not None and series_only:
                if strict:
                    raise TypeError("DataFrame input not allowed when series_only=True")
                return native_object
            if eager_only is not None and not eager_only:
                return DataFrame(native_object)
            return DataFrame(native_object)
        else:  # LazyFrame
            if series_only is not None and series_only:
                if strict:
                    raise TypeError("LazyFrame input not allowed when series_only=True")
                return native_object
            if eager_only:
                if strict:
                    raise TypeError("LazyFrame input not allowed when eager_only=True")
                return native_object
            return LazyFrame(native_object)

    # Handle other cases
    if not strict:
        return native_object
    raise TypeError(f"Cannot convert {type(native_object)} to Narwhals object")


def get_native_namespace(obj: Any) -> Any:
    """
    Get native namespace from object.

    Examples:
        >>> import polars as pl
        >>> import pandas as pd
        >>> import narwhals as nw
        >>> df = nw.from_native(pd.DataFrame({"a": [1, 2, 3]}))
        >>> nw.get_native_namespace(df)
        <module 'pandas'...>
        >>> df = nw.from_native(pl.DataFrame({"a": [1, 2, 3]}))
        >>> nw.get_native_namespace(df)
        <module 'polars'...>
    """
    return obj.__native_namespace__()


def narwhalify(
    func: Callable[..., Any] | None = None,
    *,
    strict: bool = False,
    eager_only: bool | None = False,
    series_only: bool | None = False,
    allow_series: bool | None = True,
) -> Callable[..., Any]:
    """
    Decorate function so it becomes dataframe-agnostic.

    `narwhalify` will try to convert any dataframe/series-like object into the narwhal
    respective DataFrame/Series, while leaving the other parameters as they are.

    Similarly, if the output of the function is a narwhals DataFrame or Series, it will be
    converted back to the original dataframe/series type, while if the output is another
    type it will be left as is.

    By setting `strict=True`, then every input and every output will be required to be a
    dataframe/series-like object.

    Instead of writing

    ```python
    import narwhals as nw


    def func(df_any):
        df = nw.from_native(df_any, strict=False)
        df = df.group_by("a").agg(nw.col("b").sum())
        return nw.to_native(df)
    ```

    you can just write

    ```python
    import narwhals as nw


    @nw.narwhalify
    def func(df):
        return df.group_by("a").agg(nw.col("b").sum())
    ```

    You can also pass in extra arguments, e.g.

    ```python
    @nw.narhwalify(eager_only=True)
    ```

    that will get passed down to `nw.from_native`.

    Arguments:
        func: Function to wrap in a `from_native`-`to_native` block.
        strict: Whether to raise if object can't be converted or to just leave it as-is
            (default).
        eager_only: Whether to only allow eager objects.
        series_only: Whether to only allow series.
        allow_series: Whether to allow series (default is only dataframe / lazyframe).
    """

    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            args = [
                from_native(
                    arg,
                    strict=strict,
                    eager_only=eager_only,
                    series_only=series_only,
                    allow_series=allow_series,
                )
                for arg in args
            ]  # type: ignore[assignment]

            kwargs = {
                name: from_native(
                    value,
                    strict=strict,
                    eager_only=eager_only,
                    series_only=series_only,
                    allow_series=allow_series,
                )
                for name, value in kwargs.items()
            }

            backends = {
                b()
                for v in [*args, *kwargs.values()]
                if (b := getattr(v, "__native_namespace__", None))
            }

            if len(backends) > 1:
                msg = "Found multiple backends. Make sure that all dataframe/series inputs come from the same backend."
                raise ValueError(msg)

            result = func(*args, **kwargs)

            return to_native(result, strict=strict)

        return wrapper

    if func is None:
        return decorator
    else:
        # If func is not None, it means the decorator is used without arguments
        return decorator(func)


__all__ = [
    "get_native_namespace",
    "to_native",
    "narwhalify",
]

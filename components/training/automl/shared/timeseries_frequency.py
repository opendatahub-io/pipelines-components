"""Conservative frequency inference for panels with missing observations."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

MAX_GAP_EXPANSION = 10


def _frequency_grid_size(first, last, offset):
    """Estimate resampling rows without allocating a grid, conservatively for calendar offsets."""
    if isinstance(offset, pd.offsets.Tick):
        origin = int(first.normalize().value)
        return (int(last.value) - origin) // offset.nanos - (int(first.value) - origin) // offset.nanos + 1

    # Calendar resamplers compare bin boundaries at midnight. End-anchored
    # offsets include the entire boundary day in the bin to its left.
    closed_right = pd.Grouper(freq=offset).closed == "right"
    first = offset.rollforward(first.normalize()) if closed_right else offset.rollback(first.normalize())
    last = last.normalize()
    business_hour = isinstance(offset, pd.offsets.BusinessHour)
    if business_hour:
        # Pandas builds business-hour edges through the normalized end plus one offset.
        last += offset

    def reaches_last(steps):
        try:
            boundary = first + offset * steps
            return boundary >= last if closed_right else boundary > last
        except (OverflowError, pd.errors.OutOfBoundsDatetime):
            return True

    lower, upper = 0, 1
    while not reaches_last(upper):
        lower, upper = upper, upper * 2
    while lower < upper:
        middle = (lower + upper) // 2
        if reaches_last(middle):
            upper = middle
        else:
            lower = middle + 1
    if business_hour:
        # The search ends at the first edge past the range. The last included edge closes the final bin.
        return lower - 1
    return lower + 1 if closed_right else lower


def _resampling_memory_budget() -> int:
    """Reserve 75% of task memory for inputs, resampling copies and model fitting."""
    limits = [os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")]
    # The pipeline sets 64Gi (speed/balanced) or 128Gi (quality); read the
    # enforced container limit so overrides also determine this budget.
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            limit = int(Path(path).read_text().strip())
        except (OSError, ValueError):
            continue
        if limit > 0:
            limits.append(limit)
    return min(limits) // 4


def _validate_resampling_memory(data, projected_rows, freq, name):
    # Account for the index and numeric columns promoted to float64 for gaps.
    bytes_per_row = max(data.memory_usage(index=True, deep=True).sum() / max(len(data), 1), 16 + 8 * len(data.columns))
    projected_bytes = projected_rows * bytes_per_row
    budget = _resampling_memory_budget()
    if projected_bytes > budget:
        raise ValueError(
            f"Frequency {freq!r} would resample {name} to approximately {projected_rows} rows "
            f"({projected_bytes / 2**30:.3g} GiB), exceeding the task resampling budget "
            f"({budget / 2**30:.3g} GiB). Choose a coarser freq."
        )


def _timestamps_by_item(data):
    timestamps = pd.DatetimeIndex(data.index.get_level_values("timestamp")).as_unit("ns")
    series = pd.Series(timestamps, index=data.index.get_level_values("item_id"))
    return series.groupby(level=0, sort=False, observed=True)


def _matches_grid(timestamps, offset):
    first = timestamps[0]
    if isinstance(offset, pd.offsets.Tick):
        # AutoGluon uses pandas' default origin (the first day's midnight).
        return (timestamps.asi8 % offset.nanos == first.normalize().value % offset.nanos).all()
    return timestamps.isin(pd.date_range(first, timestamps[-1], freq=offset)).all()


def validate_frequency_expansion(data: pd.DataFrame, freq: str, name: str = "data", max_expansion: int = 1000) -> None:
    """Bound resampling without requiring grid or midnight alignment."""
    offset = pd.tseries.frequencies.to_offset(freq)
    extents = _timestamps_by_item(data).agg(["min", "max", "size", "count"])
    projected_rows = 0
    for item_id, first, last, size, count in extents.itertuples():
        if size != count:
            raise ValueError(f"Series {item_id!r} in {name} has missing timestamps.")
        expected_rows = _frequency_grid_size(first, last, offset)
        projected_rows += expected_rows
        expansion = expected_rows / size
        if expansion > max_expansion:
            raise ValueError(
                f"Frequency {freq!r} would expand series {item_id!r} in {name} by approximately {expansion:.6g}x "
                f"({expected_rows} rows from {size}), exceeding the {max_expansion}x limit."
            )
    _validate_resampling_memory(data, projected_rows, freq, name)


def infer_frequency_from_gaps(data: pd.DataFrame, max_expansion: int = MAX_GAP_EXPANSION) -> str:
    """Infer a shared observation grid without moving or aggregating timestamps.

    Each series with at least three observations must support the same step with
    a strict majority of its gaps. Remaining gaps must be whole multiples of it.
    Month-start/end data is measured in calendar months, other data in elapsed
    time. Shorter series are validated against the candidate without voting.
    Timestamps must be timezone-naive, as required by AutoGluon.

    Ambiguous panels, off-grid timestamps and grids exceeding ``max_expansion``
    times the observed rows in any series require an explicit user frequency.
    This heuristic identifies a grid, not the business meaning of the time axis.
    """
    error = "Cannot infer a common frequency from timestamp gaps. Set freq explicitly to the expected pandas frequency."

    def dominant_step(gaps):
        counts = pd.Series(gaps).value_counts()
        if counts.empty or counts.iloc[0] * 2 <= len(gaps):
            raise ValueError(error)
        step = int(counts.index[0])
        if step <= 0 or (gaps % step != 0).any():
            raise ValueError(error)
        return step

    indexes = []
    candidates = set()
    for _, series in _timestamps_by_item(data):
        timestamps = pd.DatetimeIndex(series).sort_values()
        if timestamps.tz is not None:
            raise ValueError("AutoGluon requires timezone-naive timestamps.")
        if timestamps.hasnans or timestamps.has_duplicates:
            raise ValueError(error)
        indexes.append(timestamps)
        if len(timestamps) < 3:
            continue
        midnight = timestamps.equals(timestamps.normalize())
        if midnight and (timestamps.is_month_start.all() or timestamps.is_month_end.all()):
            months = timestamps.year.to_numpy(dtype="int64") * 12 + timestamps.month.to_numpy(dtype="int64")
            step = dominant_step(months[1:] - months[:-1])
            suffix = "MS" if timestamps.is_month_start.all() else "ME"
            candidate = pd.tseries.frequencies.to_offset(f"{step}{suffix}")
        else:
            deltas = timestamps.asi8[1:] - timestamps.asi8[:-1]
            step = dominant_step(deltas)
            candidate = pd.tseries.frequencies.to_offset(pd.Timedelta(step, unit="ns"))
        candidates.add(candidate.freqstr)

    if len(candidates) != 1:
        raise ValueError(error)
    freq = candidates.pop()
    offset = pd.tseries.frequencies.to_offset(freq)
    for timestamps in indexes:
        first, last = timestamps[0], timestamps[-1]
        if isinstance(offset, pd.offsets.Tick):
            expected_rows = (int(last.value) - int(first.value)) // offset.nanos + 1
            # Missing weekends cannot distinguish a daily from a business-day grid.
            if offset == pd.offsets.Day() and (timestamps.dayofweek < 5).all() and last - first >= pd.Timedelta(days=7):
                raise ValueError(error)
        else:
            expected_rows = ((last.year - first.year) * 12 + last.month - first.month) // offset.n + 1
        if expected_rows > max_expansion * len(timestamps):
            raise ValueError(
                f"Automatic frequency {freq!r} would expand a series by more than {max_expansion}x. {error}"
            )
        if not _matches_grid(timestamps, offset):
            raise ValueError(error)
    return freq


def validate_frequency_grid(
    data: pd.DataFrame, freq: str, name: str = "data", max_expansion: int = MAX_GAP_EXPANSION
) -> None:
    """Bound resampling on an inferred gap grid without moving or aggregating observations."""
    error = f"{name} has timestamps incompatible with automatic frequency {freq!r}. Set freq explicitly."
    indexes = [pd.DatetimeIndex(series).sort_values() for _, series in _timestamps_by_item(data)]
    if any(timestamps.tz is not None for timestamps in indexes):
        raise ValueError(f"{name}: AutoGluon requires timezone-naive timestamps.")
    offset = pd.tseries.frequencies.to_offset(freq)
    # AutoGluon skips resampling when the whole panel already matches, even at noon.
    # Short series also need compatible index metadata for AutoGluon to skip resampling.
    candidate_freq = data.index.levels[data.index.names.index("timestamp")].freq
    if all(
        pd.infer_freq(timestamps) == offset.freqstr
        if len(timestamps) >= 3
        else (
            candidate_freq == offset
            and not timestamps.hasnans
            and timestamps.equals(pd.date_range(timestamps[0], periods=len(timestamps), freq=offset))
        )
        for timestamps in indexes
    ):
        return
    projected_rows = 0
    for timestamps in indexes:
        if timestamps.hasnans or timestamps.has_duplicates:
            raise ValueError(error)
        first, last = timestamps[0], timestamps[-1]
        if not isinstance(offset, pd.offsets.Tick) and offset.rollforward(first.normalize()) != first:
            raise ValueError(error)
        expected_rows = _frequency_grid_size(first, last, offset)
        projected_rows += expected_rows
        if expected_rows > max_expansion * len(timestamps):
            raise ValueError(
                f"Automatic frequency {freq!r} would expand a series by more than {max_expansion}x in {name}."
            )
        if not _matches_grid(timestamps, offset):
            raise ValueError(error)
    _validate_resampling_memory(data, projected_rows, freq, name)

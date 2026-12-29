"""Turn a hospital's stays into the daily-counts table. This is the step that would run
on the hospital's own machine: patient-level rows go in, only daily totals come out."""

import numpy as np
import pandas as pd

from mediflow.data.network import Hospital, OxygenConfig
from mediflow.data.schema import COLUMNS

DAY = pd.Timedelta(days=1)


def midnight_census(stays: pd.DataFrame, dates: pd.DatetimeIndex) -> np.ndarray:
    """Patients in a bed at the midnight that ends each day."""
    n = len(dates)
    first = ((stays["start"] - dates[0]) // DAY).clip(0, n)
    last = ((stays["stop"] - dates[0]) // DAY).clip(0, n)
    change = np.bincount(first, minlength=n + 1) - np.bincount(last, minlength=n + 1)
    return change.cumsum()[:n]


def patient_days(stays: pd.DataFrame, dates: pd.DatetimeIndex) -> np.ndarray:
    """Patient time on each day, in days: a patient present for 6 hours adds 0.25."""
    n = len(dates)
    total = np.zeros(n + 1)
    # Whole days from the first day, plus the leftover fraction at each end.
    for column, sign in (("start", 1), ("stop", -1)):
        position = ((stays[column] - dates[0]) / DAY).clip(0, n).to_numpy(dtype=float)
        day = np.floor(position).astype(int)
        total += sign * np.bincount(day, minlength=n + 1).cumsum()
        total -= sign * np.bincount(day, weights=position - day, minlength=n + 1)
    return total[:n]


def oxygen_cylinders(
    stays: pd.DataFrame, dates: pd.DatetimeIndex, oxygen: OxygenConfig
) -> np.ndarray:
    """Cylinders needed per day, rounded up to whole cylinders."""
    icu, respiratory = stays["icu"], stays["respiratory"]
    litres = (
        24
        * 60
        * (
            oxygen.ward_respiratory_lpm * patient_days(stays[~icu & respiratory], dates)
            + oxygen.icu_respiratory_lpm * patient_days(stays[icu & respiratory], dates)
            + oxygen.icu_other_lpm * patient_days(stays[icu & ~respiratory], dates)
        )
    )
    # Rounding first stops float dust from adding a cylinder.
    return np.ceil(np.round(litres / oxygen.cylinder_litres, 6)).astype(int)


def oxygen_stock(
    demand: np.ndarray, dates: pd.DatetimeIndex, capacity: int, oxygen: OxygenConfig
) -> np.ndarray:
    """Full cylinders left at the end of each day; delivery days start with a full store."""
    left = capacity
    stock = np.empty(len(dates), dtype=int)
    for i, (used, weekday) in enumerate(zip(demand, dates.day_of_week, strict=True)):
        if weekday in oxygen.delivery_weekdays:
            left = capacity
        left = max(left - int(used), 0)
        stock[i] = left
    return stock


def daily_counts(
    stays: pd.DataFrame, hospital: Hospital, oxygen: OxygenConfig, dates: pd.DatetimeIndex
) -> pd.DataFrame:
    """The daily-counts table for one hospital: one row per day and resource."""
    tables = []

    def add(resource: str, demand: np.ndarray, capacity: int, stock: np.ndarray) -> None:
        tables.append(
            pd.DataFrame(
                {
                    "hospital_id": hospital.id,
                    "date": dates.as_unit("ns"),
                    "resource": resource,
                    "demand": demand,
                    "capacity": capacity,
                    "stock": stock,
                }
            )
        )

    for resource, in_icu, capacity in [
        ("bed", False, hospital.beds),
        ("icu_bed", True, hospital.icu_beds),
    ]:
        demand = midnight_census(stays[stays["icu"] == in_icu], dates)
        add(resource, demand, capacity, np.maximum(capacity - demand, 0))

    cylinders = oxygen_cylinders(stays, dates, oxygen)
    capacity = int(np.ceil(np.median(cylinders) * oxygen.storage_days))
    add("oxygen_cylinder", cylinders, capacity, oxygen_stock(cylinders, dates, capacity, oxygen))
    counts = pd.concat(tables, ignore_index=True)[COLUMNS]
    return counts.astype({"demand": "int64", "capacity": "int64", "stock": "int64"})

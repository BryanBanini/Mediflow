"""The daily-counts table every hospital sends, and the checks it must pass.

- demand: patients needing a bed at midnight, or oxygen cylinders used that day. Demand
  can exceed capacity; that is a shortage.
- capacity: staffed beds, or the most full cylinders the hospital can store.
- stock: what is left at the end of the day (free beds, or full cylinders).
"""

import pandas as pd
import pandera.pandas as pa

RESOURCES = ("bed", "icu_bed", "oxygen_cylinder")
COLUMNS = ["hospital_id", "date", "resource", "demand", "capacity", "stock"]
KEY = ["hospital_id", "resource", "date"]


class DailyCountsError(ValueError):
    """Raised for an invalid table. `problems` has one row per failure."""

    def __init__(self, problems: pd.DataFrame):
        self.problems = problems
        lines = [
            f"  row {p.row}: {p.problem}" if p.row is not None else f"  {p.problem}"
            for p in problems.head(20).itertuples()
        ]
        if len(problems) > 20:
            lines.append(f"  ... and {len(problems) - 20} more")
        super().__init__("Daily counts are not valid:\n" + "\n".join(lines))


def _no_date_gaps(df: pd.DataFrame) -> pd.Series:
    """False on a row whose previous row in the series is more than one day earlier."""
    ordered = df.sort_values(KEY)
    step = ordered.groupby(["hospital_id", "resource"])["date"].diff()
    return (step.isna() | (step <= pd.Timedelta(days=1))).reindex(df.index)


def _count(**kwargs) -> pa.Column:
    return pa.Column(int, pa.Check.ge(0, error="must not be negative"), **kwargs)


DAILY_COUNTS = pa.DataFrameSchema(
    {
        "hospital_id": pa.Column(
            str, pa.Check.str_matches(r"^[a-z][a-z0-9_-]*$", error="is not a valid hospital id")
        ),
        "date": pa.Column(
            "datetime64[ns]",
            pa.Check(lambda s: s == s.dt.normalize(), error="must be a date without a time"),
        ),
        "resource": pa.Column(
            str, pa.Check.isin(RESOURCES, error=f"must be one of {', '.join(RESOURCES)}")
        ),
        "demand": _count(),
        "capacity": _count(),
        "stock": _count(),
    },
    checks=[
        pa.Check(lambda df: df["stock"] <= df["capacity"], error="stock is above capacity"),
        pa.Check(
            lambda df: ~df.duplicated(KEY, keep="first"),
            error="repeats an earlier hospital, resource and date",
        ),
        pa.Check(_no_date_gaps, error="there is a gap in the dates before this row"),
    ],
    strict=True,
    ordered=False,
)


def validate_daily_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Return the table in standard column order, or raise with every problem listed."""
    df = df.reset_index(drop=True)
    if "date" in df and pd.api.types.is_datetime64_dtype(df["date"]):
        df["date"] = df["date"].astype("datetime64[ns]")
    try:
        return DAILY_COUNTS.validate(df, lazy=True)[COLUMNS]
    except pa.errors.SchemaErrors as error:
        raise DailyCountsError(_problems(error.failure_cases, df)) from None


def _problems(cases: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    found = []
    for case in cases.itertuples():
        row = None if pd.isna(case.index) else int(case.index)
        if case.check == "column_in_dataframe":
            text = f"column {case.failure_case!r} is missing"
        elif case.check == "column_in_schema":
            text = f"column {case.failure_case!r} is not expected"
        elif case.check == "not_nullable":
            text = f"{case.column} is empty"
        elif str(case.check).startswith("dtype"):
            text = f"{case.column} has type {case.failure_case}, expected {case.check}"
        elif case.schema_context == "Column":
            text = f"{case.column} {case.check} (got {df.loc[row, case.column]})"
        else:
            text = str(case.check)
        found.append((row, text))
    # A table-wide check reports once per column; keep one line per row and problem.
    return pd.DataFrame(found, columns=["row", "problem"], dtype=object).drop_duplicates(
        ignore_index=True
    )

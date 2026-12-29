"""Calibrate against real hospitals: the US HHS weekly capacity series (2020 to 2024).

For each simulated hospital we pick a real US facility with a similar number of beds and
copy its occupancy levels and the size of its yearly swing. We do not copy when the
swing peaks, because US winter flu timing does not apply in Ghana.
"""

import json
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from mediflow.data.network import Hospital

HHS_URL = "https://healthdata.gov/resource/anag-cw7u.json"
# After the Omicron wave, up to the end of mandatory reporting.
FIRST_WEEK, LAST_WEEK = "2022-04-01", "2024-04-26"
MIN_WEEKS = 90
SUPPRESSED = -999999
SERIES = {
    "inpatient_beds_7_day_avg": "beds",
    "inpatient_beds_used_7_day_avg": "beds_used",
    "total_icu_beds_7_day_avg": "icu_beds",
    "icu_beds_used_7_day_avg": "icu_used",
}
TARGETS_FILE = Path(__file__).with_name("hhs_targets.json")


def _query(**params: str) -> pd.DataFrame:
    url = f"{HHS_URL}?{urllib.parse.urlencode({f'${k}': v for k, v in params.items()})}"
    with urllib.request.urlopen(url, timeout=120) as response:
        return pd.DataFrame(json.load(response))


def fetch_facilities() -> pd.DataFrame:
    """Average size of each short-term hospital with a near-complete, unsuppressed series."""
    positive = " AND ".join(f"{c} > 0" for c in SERIES)
    df = _query(
        select="hospital_pk, count(*) AS weeks, "
        "avg(inpatient_beds_7_day_avg) AS beds, avg(total_icu_beds_7_day_avg) AS icu_beds",
        where=f"collection_week between '{FIRST_WEEK}' and '{LAST_WEEK}' "
        f"AND hospital_subtype = 'Short Term' AND {positive}",
        group="hospital_pk",
        having=f"count(*) >= {MIN_WEEKS}",
        limit="10000",
    )
    return df.astype({"weeks": int, "beds": float, "icu_beds": float})


def match_facilities(hospitals: list[Hospital], facilities: pd.DataFrame) -> dict[str, str]:
    """The closest unused facility to each hospital, by bed and ICU bed count."""
    free = facilities.set_index("hospital_pk")
    matches = {}
    for h in hospitals:
        distance = np.log(free["beds"] / h.beds).abs() + np.log(free["icu_beds"] / h.icu_beds).abs()
        matches[h.id] = distance.idxmin()
        free = free.drop(index=matches[h.id])
    return matches


def fetch_series(facility: str) -> pd.DataFrame:
    df = _query(
        select=", ".join(["collection_week", *SERIES]),
        where=f"hospital_pk = '{facility}' "
        f"AND collection_week between '{FIRST_WEEK}' and '{LAST_WEEK}'",
        order="collection_week",
        limit="1000",
    )
    return clean_series(df)


def clean_series(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns={"collection_week": "week", **SERIES})
    df["week"] = pd.to_datetime(df["week"])
    values = df[list(SERIES.values())].apply(pd.to_numeric)
    df[list(SERIES.values())] = values.mask(values == SUPPRESSED)
    return df.dropna().sort_values("week", ignore_index=True)


def seasonal_amplitude(weeks: pd.Series, values: pd.Series) -> float:
    """Size of the best-fitting yearly wave, as a share of the average."""
    phase = 2 * np.pi * weeks.dt.day_of_year / 365.25
    design = np.column_stack([np.ones(len(weeks)), np.cos(phase), np.sin(phase)])
    level, a, b = np.linalg.lstsq(design, values.to_numpy(dtype=float), rcond=None)[0]
    return float(np.hypot(a, b) / level)


def targets_from_series(series: pd.DataFrame) -> dict[str, float]:
    return {
        "bed_occupancy": round(series["beds_used"].sum() / series["beds"].sum(), 3),
        "icu_occupancy": round(series["icu_used"].sum() / series["icu_beds"].sum(), 3),
        "seasonal_amplitude": round(seasonal_amplitude(series["week"], series["beds_used"]), 3),
    }


def calibrate(hospitals: list[Hospital]) -> tuple[dict[str, dict], dict[str, pd.DataFrame]]:
    """Targets and reference series for each hospital, from its matched US facility."""
    matches = match_facilities(hospitals, fetch_facilities())
    series = {hospital_id: fetch_series(facility) for hospital_id, facility in matches.items()}
    return {hospital_id: targets_from_series(s) for hospital_id, s in series.items()}, series


def load_targets(path: Path = TARGETS_FILE) -> dict[str, dict[str, float]] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def save_targets(targets: dict, path: Path = TARGETS_FILE) -> None:
    path.write_text(json.dumps(targets, indent=2) + "\n", encoding="utf-8")

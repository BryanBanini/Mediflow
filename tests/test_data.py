import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from mediflow.data import hhs
from mediflow.data.aggregate import daily_counts, midnight_census, oxygen_stock, patient_days
from mediflow.data.network import load_network, travel_table
from mediflow.data.privacy import suppress_small_counts
from mediflow.data.schema import DailyCountsError, validate_daily_counts
from mediflow.data.simulate import daily_multipliers, simulate_stays
from mediflow.data.storage import Store
from mediflow.data.synthea import load_stays

DATES = pd.date_range("2025-01-01", "2025-01-04")


@pytest.fixture(scope="module")
def network():
    return load_network()


def make_stays(*rows):
    df = pd.DataFrame(rows, columns=["start", "stop", "icu", "respiratory"])
    df["start"], df["stop"] = pd.to_datetime(df["start"]), pd.to_datetime(df["stop"])
    return df.assign(stay_id=[str(i) for i in range(len(df))])


@pytest.fixture
def stays():
    return make_stays(
        ("2025-01-01 12:00", "2025-01-03 12:00", False, False),
        ("2025-01-02 00:00", "2025-01-03 00:00", False, True),
        ("2025-01-02 06:00", "2025-01-02 18:00", False, False),  # gone before midnight
        ("2025-01-03 00:00", "2025-01-04 00:00", True, True),
        ("2024-12-20 00:00", "2025-01-10 00:00", True, False),  # spans the whole window
    )


@pytest.fixture
def counts(stays, network):
    return daily_counts(stays, network.hospitals[0], network.oxygen, DATES)


@pytest.fixture(scope="module")
def simulated(network):
    """Simulated stays from a made-up template pool, so the test needs no Java."""
    rng = np.random.default_rng(0)
    n = 400
    start = pd.Timestamp("2020-01-01") + pd.to_timedelta(rng.uniform(0, 1500, n), unit="D")
    templates = pd.DataFrame(
        {
            "stay_id": [str(i) for i in range(n)],
            "start": start,
            "stop": start + pd.to_timedelta(rng.exponential(4, n) + 0.2, unit="D"),
            "icu": rng.random(n) < 0.3,
            "respiratory": rng.random(n) < 0.3,
        }
    )
    return templates, {h.id: simulate_stays(templates, h, network) for h in network.hospitals}


# Aggregation


def test_midnight_census(stays):
    assert midnight_census(stays[~stays["icu"]], DATES).tolist() == [1, 2, 0, 0]
    assert midnight_census(stays[stays["icu"]], DATES).tolist() == [1, 1, 2, 1]


def test_patient_days_counts_part_days(stays):
    assert patient_days(stays[~stays["icu"]], DATES).tolist() == [0.5, 2.5, 0.5, 0.0]


def test_daily_counts_by_hand(counts, network):
    by = counts.set_index(["resource", "date"])
    assert by.loc["bed", "demand"].tolist() == [1, 2, 0, 0]
    assert by.loc["bed", "stock"].tolist() == [399, 398, 400, 400]
    assert by.loc["icu_bed", "demand"].tolist() == [1, 1, 2, 1]
    # Litres: ICU other 7,200 a day; +14,400 for the ward respiratory patient on day 2;
    # +43,200 for the ICU respiratory patient on day 3. Cylinders hold 6,800.
    assert by.loc["oxygen_cylinder", "demand"].tolist() == [2, 4, 8, 2]
    validate_daily_counts(counts)


def test_shortage_shows_as_demand_above_capacity(network):
    full = make_stays(*[("2025-01-01", "2025-01-03", True, False)] * 25)
    table = daily_counts(full, network.hospitals[0], network.oxygen, DATES)
    first = table[table["resource"] == "icu_bed"].iloc[0]
    assert (first["demand"], first["capacity"], first["stock"]) == (25, 20, 0)


def test_oxygen_stock_refills_on_delivery_days(network):
    dates = pd.date_range("2025-01-06", periods=5)  # Monday; next delivery Thursday
    stock = oxygen_stock(np.array([4, 4, 4, 1, 1]), dates, 10, network.oxygen)
    assert stock.tolist() == [6, 2, 0, 9, 8]


# Schema


def test_schema_accepts_good_table(counts):
    pd.testing.assert_frame_equal(validate_daily_counts(counts), counts)


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("demand", -1, "row 2: demand must not be negative (got -1)"),
        ("resource", "blood", "row 2: resource must be one of"),
        ("stock", 9999, "row 2: stock is above capacity"),
        ("date", pd.Timestamp("2025-01-02"), "row 2: repeats an earlier hospital"),
        ("date", pd.Timestamp("2025-01-03 08:00"), "row 2: date must be a date without a time"),
    ],
)
def test_schema_names_the_bad_row(counts, column, value, message):
    counts.loc[2, column] = value
    with pytest.raises(DailyCountsError) as error:
        validate_daily_counts(counts)
    assert message in str(error.value)


def test_schema_rejects_date_gap_and_missing_column(counts):
    with pytest.raises(DailyCountsError, match="row 2: there is a gap in the dates"):
        validate_daily_counts(counts.drop(index=2))
    with pytest.raises(DailyCountsError, match="column 'stock' is missing"):
        validate_daily_counts(counts.drop(columns="stock"))


def test_schema_rejects_empty_cell(counts):
    counts["demand"] = counts["demand"].astype(float)
    counts.loc[2, "demand"] = np.nan
    with pytest.raises(DailyCountsError, match="demand"):
        validate_daily_counts(counts)


# Simulation


def test_simulation_is_repeatable_and_differs_by_hospital(simulated, network):
    templates, runs = simulated
    first = network.hospitals[0]
    pd.testing.assert_frame_equal(simulate_stays(templates, first, network), runs[first.id])
    assert len(runs["nyansapo"]) != len(runs["funtumfunefu"])


def test_simulated_occupancy_is_near_target(simulated, network):
    dates = pd.date_range(network.simulation.start, network.simulation.end)
    for h in network.hospitals:
        stays = simulated[1][h.id]
        # Shocks push the average a little above the target, never far below it.
        occupancy = midnight_census(stays[~stays["icu"]], dates).mean() / h.beds
        assert -0.04 < occupancy - h.bed_occupancy < 0.12, h.id


def test_outbreak_hits_only_its_hospitals(network):
    peak = pd.DatetimeIndex([pd.Timestamp(date(2025, 2, 15))])
    by_id = {h.id: h for h in network.hospitals}
    quiet = network.with_targets({"dwennimmen": {"seasonal_amplitude": 0.12}})
    hit = daily_multipliers(by_id["dwennimmen"], quiet, peak, respiratory=True)
    missed = daily_multipliers(by_id["akoma"], quiet, peak, respiratory=True)
    assert hit[0] / missed[0] == pytest.approx(4.0, rel=0.01)


def test_too_few_templates_is_an_error(network):
    few = make_stays(*[("2025-01-01", "2025-01-02", i % 2 == 0, False) for i in range(30)])
    with pytest.raises(ValueError, match="raise synthea_population"):
        simulate_stays(few, network.hospitals[0], network)


def test_load_stays_reads_synthea_csv(tmp_path):
    head = "Id,START,STOP,ENCOUNTERCLASS,CODE,REASONCODE\n"
    (tmp_path / "encounters.csv").write_text(
        head
        + "a,2025-01-01T10:00:00Z,2025-01-02T10:00:00Z,inpatient,305351004,840539006\n"
        + "b,2025-01-03T10:00:00Z,2025-01-04T10:00:00Z,inpatient,32485007,\n"
        + "c,2025-01-05T10:00:00Z,2025-01-06T10:00:00Z,inpatient,185347001,\n"
        + "d,2025-01-07T10:00:00Z,2025-01-07T11:00:00Z,emergency,50849002,\n"
    )
    (tmp_path / "conditions.csv").write_text("ENCOUNTER,CODE\nb,233604007\n")
    (tmp_path / "procedures.csv").write_text("ENCOUNTER,CODE\nd,371908008\n")
    stays = load_stays(tmp_path)
    assert stays["stay_id"].tolist() == ["a", "b", "c"]
    assert stays["icu"].tolist() == [True, False, False]
    assert stays["respiratory"].tolist() == [True, True, False]


# Privacy and storage


def test_small_counts_are_hidden_and_cannot_be_worked_back():
    df = pd.DataFrame({"demand": [0, 4, 5], "capacity": [8, 8, 8], "stock": [8, 4, 3]})
    masked = suppress_small_counts(df)
    assert masked["suppressed"].tolist() == [True, True, False]
    assert masked["demand"].isna().tolist() == [True, True, False]
    assert masked["stock"].isna().tolist() == [True, True, False]


def test_store_keeps_hospitals_apart(tmp_path, counts):
    store = Store(tmp_path)
    store.write_daily_counts("adinkra", counts)
    store.write_daily_counts("akoma", counts.assign(hospital_id="akoma"))
    pd.testing.assert_frame_equal(store.read_daily_counts("adinkra"), counts)
    shared = store.read_shared()
    assert set(shared["hospital_id"]) == {"adinkra", "akoma"}
    assert not (shared["demand"].dropna() < 5).any()
    with pytest.raises(ValueError, match="only that hospital"):
        store.write_daily_counts("sankofa", counts)
    with pytest.raises(ValueError, match="valid hospital id"):
        store.read_daily_counts("../adinkra")


# Network and calibration


def test_network_is_six_hospitals_with_symmetric_travel(network):
    assert len(network.hospitals) == 6
    travel = travel_table(network).set_index(["from_hospital_id", "to_hospital_id"])["road_km"]
    assert len(travel) == 30
    assert travel["adinkra", "nyansapo"] == travel["nyansapo", "adinkra"]
    assert 15 < travel["adinkra", "nyansapo"] < 30


def test_hhs_targets_recover_a_known_series():
    weeks = pd.date_range("2022-04-01", periods=104, freq="7D")
    wave = 1 + 0.1 * np.cos(2 * np.pi * (weeks.day_of_year - 15) / 365.25)
    raw = pd.DataFrame(
        {
            "collection_week": weeks.strftime("%Y-%m-%dT00:00:00.000"),
            "inpatient_beds_7_day_avg": "200",
            "inpatient_beds_used_7_day_avg": (150 * wave).astype(str),
            "total_icu_beds_7_day_avg": "10",
            "icu_beds_used_7_day_avg": "6",
        }
    )
    raw.loc[3, "icu_beds_used_7_day_avg"] = "-999999"
    series = hhs.clean_series(raw)
    assert len(series) == 103
    targets = hhs.targets_from_series(series)
    assert targets["bed_occupancy"] == pytest.approx(0.75, abs=0.01)
    assert targets["icu_occupancy"] == 0.6
    assert targets["seasonal_amplitude"] == pytest.approx(0.1, abs=0.005)


def test_hhs_matching_uses_each_facility_once(network):
    facilities = pd.DataFrame(
        {
            "hospital_pk": list("abcdefg"),
            "beds": [100, 90, 95, 400, 210, 130, 140],
            "icu_beds": [4, 4, 5, 22, 12, 7, 8],
        }
    )
    matches = hhs.match_facilities(network.hospitals, facilities)
    assert matches["adinkra"] == "d"
    assert len(set(matches.values())) == 6


def test_targets_file_round_trip(tmp_path, network):
    path = tmp_path / "targets.json"
    assert hhs.load_targets(path) is None
    hhs.save_targets({"akoma": {"bed_occupancy": 0.5}}, path)
    assert json.loads(path.read_text())
    updated = network.with_targets(hhs.load_targets(path))
    assert [h.bed_occupancy for h in updated.hospitals if h.id == "akoma"] == [0.5]

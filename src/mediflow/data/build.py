"""Build every hospital's data, from Synthea to the shared table."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict

import pandas as pd

from mediflow.data.aggregate import daily_counts
from mediflow.data.network import Hospital, Network, travel_table
from mediflow.data.simulate import simulate_stays
from mediflow.data.storage import Store
from mediflow.data.synthea import EXPORT_FILES, SYNTHEA_VERSION, ensure_jar, load_stays, run_synthea


def ensure_synthea(network: Network, store: Store, workers: int = 2) -> None:
    """Run Synthea for each hospital that has no output for its current settings."""
    end = pd.Timestamp(network.simulation.end)

    def settings(h: Hospital) -> str:
        return f"{SYNTHEA_VERSION} seed={h.synthea_seed} population={h.synthea_population} {end:%F}"

    def is_current(h: Hospital) -> bool:
        marker = store.raw_dir(h.id) / "settings.txt"
        return marker.exists() and marker.read_text(encoding="utf-8") == settings(h)

    todo = [h for h in network.hospitals if not is_current(h)]
    if not todo:
        return
    jar = ensure_jar(store.root / "cache")

    def run(h: Hospital) -> None:
        print(f"Synthea: {h.id} ({h.synthea_population:,} people)", flush=True)
        folder = store.raw_dir(h.id)
        csv_dir = run_synthea(h, jar, folder, end)
        if missing := [f for f in EXPORT_FILES if not (csv_dir / f).exists()]:
            raise RuntimeError(f"Synthea wrote no {', '.join(missing)} for {h.id}")
        (folder / "settings.txt").write_text(settings(h), encoding="utf-8")

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(run, todo))


def build_hospital(hospital: Hospital, network: Network, store: Store) -> pd.DataFrame:
    templates = load_stays(store.raw_dir(hospital.id) / "csv")
    first_year = pd.Timestamp(network.simulation.end) - pd.DateOffset(years=10)
    templates = templates[templates["start"] >= first_year]
    stays = simulate_stays(templates, hospital, network)
    dates = pd.date_range(network.simulation.start, network.simulation.end)
    counts = daily_counts(stays, hospital, network.oxygen, dates)
    store.write_stays(hospital.id, stays)
    store.write_daily_counts(hospital.id, counts)
    return counts


def build(network: Network, store: Store, calibrated: bool) -> pd.DataFrame:
    """Build all hospitals and return a summary with one row per hospital and resource."""
    ensure_synthea(network, store)
    counts = pd.concat([build_hospital(h, network, store) for h in network.hospitals])
    store.write_network(
        pd.DataFrame([asdict(h) for h in network.hospitals]),
        travel_table(network),
        {
            "synthea": SYNTHEA_VERSION,
            "seed": network.simulation.seed,
            "occupancy_source": "HHS facilities" if calibrated else "assumed in network.toml",
        },
    )
    return summarise(counts)


def summarise(counts: pd.DataFrame) -> pd.DataFrame:
    return (
        counts.assign(
            short=counts["demand"].gt(counts["capacity"])
            | (counts["resource"].eq("oxygen_cylinder") & counts["stock"].eq(0)),
            hidden=counts["demand"] < 5,
        )
        .groupby(["hospital_id", "resource"], sort=False)
        .agg(
            mean_demand=("demand", "mean"),
            max_demand=("demand", "max"),
            capacity=("capacity", "first"),
            shortage_days=("short", "sum"),
            hidden_share=("hidden", "mean"),
        )
        .round(2)
        .reset_index()
    )

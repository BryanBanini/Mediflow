"""The simulated hospital network: hospitals, shocks and travel between sites."""

import tomllib
from dataclasses import dataclass, field, replace
from datetime import date
from importlib import resources
from pathlib import Path

import numpy as np
import pandas as pd

EARTH_RADIUS_KM = 6371.0


@dataclass(frozen=True)
class Hospital:
    id: str
    name: str
    town: str
    lat: float
    lon: float
    beds: int
    icu_beds: int
    bed_occupancy: float
    icu_occupancy: float
    seasonal_amplitude: float
    synthea_seed: int
    synthea_population: int


@dataclass(frozen=True)
class Shock:
    name: str
    peak: date
    width_days: float
    respiratory: float
    other: float
    hospitals: tuple[str, ...] | None = None  # None means the whole network

    def hits(self, hospital_id: str) -> bool:
        return self.hospitals is None or hospital_id in self.hospitals


@dataclass(frozen=True)
class SimulationConfig:
    start: date
    end: date
    seed: int
    weekday_weights: list[float]
    season_peak_day: int


@dataclass(frozen=True)
class OxygenConfig:
    ward_respiratory_lpm: float
    icu_respiratory_lpm: float
    icu_other_lpm: float
    cylinder_litres: float
    storage_days: float
    delivery_weekdays: list[int]


@dataclass(frozen=True)
class TravelConfig:
    road_factor: float
    speed_kmh: float
    fixed_cost_ghs: float
    cost_per_km_ghs: float


@dataclass(frozen=True)
class Network:
    simulation: SimulationConfig
    oxygen: OxygenConfig
    travel: TravelConfig
    hospitals: list[Hospital]
    shocks: list[Shock] = field(default_factory=list)

    def with_targets(self, targets: dict[str, dict[str, float]]) -> "Network":
        """Replace occupancy settings with calibrated ones, keyed by hospital id."""
        return replace(
            self, hospitals=[replace(h, **targets.get(h.id, {})) for h in self.hospitals]
        )


def load_network(path: Path | None = None) -> Network:
    source = path or resources.files("mediflow.data") / "network.toml"
    raw = tomllib.loads(source.read_text(encoding="utf-8"))
    hospitals = [Hospital(**h) for h in raw["hospitals"]]
    ids = [h.id for h in hospitals]
    if len(set(ids)) != len(ids):
        raise ValueError("hospital ids must be unique")
    shocks = []
    for s in raw.get("shocks", []):
        hit = s.pop("hospitals", None)
        if unknown := set(hit or []) - set(ids):
            raise ValueError(f"shock {s['name']!r} names unknown hospitals: {sorted(unknown)}")
        shocks.append(Shock(**s, hospitals=None if hit is None else tuple(hit)))
    return Network(
        simulation=SimulationConfig(**raw["simulation"]),
        oxygen=OxygenConfig(**raw["oxygen"]),
        travel=TravelConfig(**raw["travel"]),
        hospitals=hospitals,
        shocks=shocks,
    )


def travel_table(network: Network) -> pd.DataFrame:
    """Estimated road distance, time and cost of one trip between each ordered pair."""
    cfg = network.travel
    rows = []
    for a in network.hospitals:
        for b in network.hospitals:
            if a.id == b.id:
                continue
            lat1, lon1, lat2, lon2 = np.radians([a.lat, a.lon, b.lat, b.lon])
            h = (
                np.sin((lat2 - lat1) / 2) ** 2
                + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
            )
            km = 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(h)) * cfg.road_factor
            rows.append(
                {
                    "from_hospital_id": a.id,
                    "to_hospital_id": b.id,
                    "road_km": round(km, 1),
                    "minutes": round(km / cfg.speed_kmh * 60),
                    "cost_ghs": round(cfg.fixed_cost_ghs + cfg.cost_per_km_ghs * km, 2),
                }
            )
    return pd.DataFrame(rows)

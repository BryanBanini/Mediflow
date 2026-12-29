"""Scale a small Synthea population up to a working hospital's admissions.

Synthea yields roughly 50 inpatient stays per 1,000 people a year, so filling a 400-bed
hospital directly would need hundreds of thousands of patients. Instead each Synthea
stay is a template: it supplies the ward/ICU split, the respiratory share and the length
of stay. The number of admissions per day comes from the hospital's target occupancy
(admissions = occupied beds / mean stay), shaped by weekday, season, noise and shocks.
"""

import numpy as np
import pandas as pd

from mediflow.data.network import Hospital, Network
from mediflow.data.synthea import STAY_COLUMNS

DAY = pd.Timedelta(days=1)
MAX_STAY_DAYS = 60
MIN_TEMPLATES = 10
RESPIRATORY_SEASON_BOOST = 3.0  # respiratory admissions swing this much more with season
NOISE_SD = 0.08
NOISE_PERSISTENCE = 0.8


def daily_multipliers(
    hospital: Hospital, network: Network, dates: pd.DatetimeIndex, respiratory: bool
) -> np.ndarray:
    """Expected admissions relative to an average day, before noise."""
    sim = network.simulation
    weekday = np.array(sim.weekday_weights) / np.mean(sim.weekday_weights)
    amplitude = hospital.seasonal_amplitude * (RESPIRATORY_SEASON_BOOST if respiratory else 1.0)
    phase = 2 * np.pi * (dates.day_of_year.to_numpy() - sim.season_peak_day) / 365.25
    result = weekday[dates.day_of_week] * (1 + min(amplitude, 0.9) * np.cos(phase))
    for shock in network.shocks:
        if shock.hits(hospital.id):
            distance = (dates - pd.Timestamp(shock.peak)) / DAY
            size = shock.respiratory if respiratory else shock.other
            result = result * (1 + (size - 1) * np.exp(-0.5 * (distance / shock.width_days) ** 2))
    return np.asarray(result)


def _noise(rng: np.random.Generator, n: int) -> np.ndarray:
    """Slow-moving lognormal noise with mean 1, so good and bad weeks cluster."""
    steps = rng.normal(0, NOISE_SD * np.sqrt(1 - NOISE_PERSISTENCE**2), n)
    level = np.empty(n)
    level[0] = rng.normal(0, NOISE_SD)
    for i in range(1, n):
        level[i] = NOISE_PERSISTENCE * level[i - 1] + steps[i]
    return np.exp(level - NOISE_SD**2 / 2)


def simulate_stays(templates: pd.DataFrame, hospital: Hospital, network: Network) -> pd.DataFrame:
    """Simulated stays for one hospital, in the same format as `load_stays`."""
    sim = network.simulation
    # Begin early so the first reported day already has a full set of patients.
    dates = pd.date_range(pd.Timestamp(sim.start) - MAX_STAY_DAYS * DAY, sim.end)
    # Seeded by hospital, so adding a hospital never changes another one's data.
    rng = np.random.default_rng([sim.seed, hospital.synthea_seed])
    noise = _noise(rng, len(dates))

    templates = templates.assign(length=templates["stop"] - templates["start"])
    templates = templates[
        (templates["length"] > pd.Timedelta(0)) & (templates["length"] <= MAX_STAY_DAYS * DAY)
    ]
    parts = []
    for icu, target in [
        (False, hospital.beds * hospital.bed_occupancy),
        (True, hospital.icu_beds * hospital.icu_occupancy),
    ]:
        unit = templates[templates["icu"] == icu]
        admissions = target / (unit["length"].mean() / DAY)
        for respiratory in (False, True):
            pool = unit[unit["respiratory"] == respiratory]
            if len(pool) < MIN_TEMPLATES:
                kind = f"{'ICU' if icu else 'ward'}, respiratory={respiratory}"
                raise ValueError(
                    f"{hospital.id}: only {len(pool)} Synthea stays for {kind}; "
                    "raise synthea_population"
                )
            expected = (
                admissions
                * (len(pool) / len(unit))
                * daily_multipliers(hospital, network, dates, respiratory)
                * noise
            )
            counts = rng.poisson(expected)
            picked = pool.iloc[rng.integers(len(pool), size=counts.sum())]
            time_of_day = (picked["start"] - picked["start"].dt.normalize()).to_numpy()
            start = dates.repeat(counts).to_numpy() + time_of_day
            parts.append(
                pd.DataFrame(
                    {
                        "start": start,
                        "stop": start + picked["length"].to_numpy(),
                        "icu": icu,
                        "respiratory": respiratory,
                    }
                )
            )
    stays = pd.concat(parts).sort_values("start", ignore_index=True, kind="stable")
    stays["stay_id"] = [f"{hospital.id}-{i:06d}" for i in range(len(stays))]
    return stays[STAY_COLUMNS]

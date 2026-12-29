# Mediflow

Mediflow forecasts demand for hospital beds, ICU beds and oxygen cylinders across a small
network of hospitals, and will suggest who should lend what to whom.

> **This is a demo on synthetic data.** The six hospitals are made up, and no real patient
> data is used. Mediflow is not compliant with Ghana's Data Protection Act, 2012 (Act 843)
> or with HIPAA, and must not be used for care decisions.

**Status:** the data foundation is built. Forecasting, optimisation, the API and the
Streamlit dashboard come next.

![Weekly bed occupancy for the six simulated hospitals](docs/figures/occupancy.png)

## Quick start

You need [uv](https://docs.astral.sh/uv/) and Java 17 or newer.

```sh
uv sync
uv run mediflow build   # downloads Synthea (about 200 MB), then generates all six hospitals
uv run mediflow plot    # redraws the chart above
uv run pytest
```

The first build takes about 7 minutes on 4 cores. Later builds reuse Synthea's output and
take seconds, and give identical files for the same settings.

## How the data is made

1. **Synthea** generates a separate synthetic population for each hospital.
2. **Scaling.** Synthea gives about 50 inpatient stays per 1,000 people a year, far too few
   to fill a hospital. Its stays are used as templates: they set the length of stay and the
   mix of ward, ICU and respiratory patients. Admission numbers come from each hospital's
   target occupancy, with weekday, seasonal and random variation.
3. **Shocks.** Three flu seasons hit every hospital, and two respiratory outbreaks hit
   Mampong and the Obuasi/Bekwai area.
4. **Aggregation** turns stays into daily counts. Oxygen use is derived from respiratory and
   ICU stays.
5. **Validation** checks every table and names each bad row.
6. **Masking** hides demand below 5, and the matching stock, before a table is shared.

Hospitals, shocks, oxygen rates and travel costs are all set in
[`network.toml`](src/mediflow/data/network.toml).

### Daily-counts table

One row per hospital, day and resource.

| Column | Meaning |
|---|---|
| `hospital_id` | For example `adinkra` |
| `date` | Day, with no gaps in a series |
| `resource` | `bed`, `icu_bed` or `oxygen_cylinder` |
| `demand` | Patients needing a bed at midnight, or cylinders used that day. Can exceed capacity |
| `capacity` | Staffed beds, or the most full cylinders the hospital can store |
| `stock` | Free beds, or full cylinders left, at the end of the day |

`bed` excludes ICU patients. The shared copy also has a `suppressed` column.

### Where it is stored

Each hospital has its own folder, so models can later be trained site by site (federated
learning). Nothing under `data/` is committed.

```
data/hospitals/<id>/   stays and full daily counts, which stay on site
data/shared/<id>/      masked daily counts, safe to send
data/network/          hospital list, travel table, build record
```

## Limits to know about

- **Patients are American.** Synthea's demographics and diseases are based on Massachusetts
  by default, so conditions common in Ghana, such as malaria, are missing or rare. Most of
  its respiratory stays are COVID-19.
- **Occupancy is assumed for now.** Bed counts, occupancy, seasonal swing, weekday pattern,
  shocks and travel costs are plausible guesses, not Ghanaian statistics.
- **Oxygen use is probably high.** It assumes every respiratory patient needs oxygen all day
  at early WHO COVID-19 planning rates (10 L/min on the ward, 30 L/min in ICU), which
  [have not been validated](https://opencriticalcare.org/encyclopedia/oxygen-quantification-forecasting/).
- **Small ICUs are mostly hidden when shared.** With 4 ICU beds, over 80% of days fall below
  the masking threshold.

### Calibrating against real hospitals

`uv run mediflow calibrate` matches each hospital to a similar-sized US hospital in the
[HHS capacity data](https://healthdata.gov/d/anag-cw7u) and copies its occupancy and the size
of its seasonal swing. It writes `src/mediflow/data/hhs_targets.json`, which the next build
uses, and the chart then shows the reference series too. This has only been tested on sample
data so far, not against the live site.

## Licence

[MIT](LICENSE). Synthea is Apache-2.0 and is downloaded, not included. MIMIC files must not be
added to this repository, because their licence (ODbL) has share-alike terms.

"""Run Synthea for one hospital and turn its CSV export into inpatient stays."""

import hashlib
import shutil
import subprocess
import urllib.request
from pathlib import Path

import pandas as pd

from mediflow.data.network import Hospital

SYNTHEA_VERSION = "v4.0.0"
SYNTHEA_URL = (
    "https://github.com/synthetichealth/synthea/releases/download/"
    f"{SYNTHEA_VERSION}/synthea-with-dependencies.jar"
)
SYNTHEA_SHA256 = "ed43c20ad40ba5c3bc724503a5af032715fe3c491620b766148e7c2361e6ecc1"

HISTORY_YEARS = 10
EXPORT_FILES = ("encounters.csv", "conditions.csv", "procedures.csv")

# SNOMED CT codes, as Synthea writes them.
ICU_ENCOUNTERS = {
    "305351004",  # Admission to intensive care unit
    "397821002",  # Patient transfer to intensive care unit
}
RESPIRATORY_CONDITIONS = {
    "840539006",  # COVID-19
    "233604007",  # Pneumonia
    "389087006",  # Hypoxemia
    "271825005",  # Respiratory distress
    "65710008",  # Acute respiratory failure
    "67782005",  # Acute respiratory distress syndrome
    "706870000",  # Acute pulmonary embolism
    "87433001",  # Pulmonary emphysema
    "185086009",  # Chronic obstructive bronchitis
    "195967001",  # Asthma
    "233678006",  # Childhood asthma
}
OXYGEN_PROCEDURES = {
    "371908008",  # Oxygen administration by mask
    "243150007",  # Assist control ventilation
}

STAY_COLUMNS = ["stay_id", "start", "stop", "icu", "respiratory"]


def ensure_jar(cache_dir: Path) -> Path:
    """Download the pinned Synthea release once and check its hash."""
    jar = cache_dir / f"synthea-{SYNTHEA_VERSION}.jar"
    if not jar.exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
        partial = jar.with_suffix(".part")
        with urllib.request.urlopen(SYNTHEA_URL, timeout=60) as response, partial.open("wb") as out:
            shutil.copyfileobj(response, out)
        partial.replace(jar)
    with jar.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != SYNTHEA_SHA256:
        raise RuntimeError(f"{jar} does not match the expected Synthea hash; delete it and retry")
    return jar


def run_synthea(hospital: Hospital, jar: Path, out_dir: Path, end: pd.Timestamp) -> Path:
    """Generate this hospital's patients. Returns the folder holding the CSV files."""
    day = f"{end:%Y%m%d}"
    command = [
        "java", "-jar", str(jar.resolve()),
        "-p", str(hospital.synthea_population),
        "-s", str(hospital.synthea_seed),
        "-cs", str(hospital.synthea_seed),
        "-r", day,
        "-e", day,
        "--exporter.fhir.export=false",
        "--exporter.csv.export=true",
        f"--exporter.csv.included_files={','.join(EXPORT_FILES)}",
        f"--exporter.years_of_history={HISTORY_YEARS}",
        f"--exporter.baseDirectory={out_dir.resolve()}",
    ]  # fmt: skip
    out_dir.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(command, cwd=out_dir, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"Synthea failed for {hospital.id}:\n{result.stderr[-2000:]}")
    return out_dir / "csv"


def load_stays(csv_dir: Path) -> pd.DataFrame:
    """One row per inpatient encounter, flagged as ICU and/or respiratory.

    Synthea records an ICU transfer as its own encounter, so each row is entirely
    ward or entirely ICU.
    """
    codes = {"CODE": str, "REASONCODE": str}
    encounters = pd.read_csv(csv_dir / "encounters.csv", dtype=codes)
    conditions = pd.read_csv(csv_dir / "conditions.csv", dtype=codes)
    procedures = pd.read_csv(csv_dir / "procedures.csv", dtype=codes)

    inpatient = encounters[encounters["ENCOUNTERCLASS"] == "inpatient"]
    breathing = set(
        conditions.loc[conditions["CODE"].isin(RESPIRATORY_CONDITIONS), "ENCOUNTER"]
    ) | set(procedures.loc[procedures["CODE"].isin(OXYGEN_PROCEDURES), "ENCOUNTER"])
    stays = pd.DataFrame(
        {
            "stay_id": inpatient["Id"],
            "start": pd.to_datetime(inpatient["START"], utc=True).dt.tz_localize(None),
            "stop": pd.to_datetime(inpatient["STOP"], utc=True).dt.tz_localize(None),
            "icu": inpatient["CODE"].isin(ICU_ENCOUNTERS),
            "respiratory": inpatient["REASONCODE"].isin(RESPIRATORY_CONDITIONS)
            | inpatient["Id"].isin(breathing),
        }
    )
    return stays.sort_values(["start", "stay_id"], ignore_index=True)[STAY_COLUMNS]

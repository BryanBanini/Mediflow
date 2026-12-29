"""Files on disk, one folder per hospital.

    data/
      raw/<hospital_id>/                         Synthea output
      hospitals/<hospital_id>/stays.parquet      patient-level, stays on site
      hospitals/<hospital_id>/daily_counts.parquet
      shared/<hospital_id>/daily_counts.parquet  small counts hidden, safe to send
      network/                                   hospital list, travel table, build record

Only `shared/` and `network/` are ever read across hospitals. Keeping the rest apart
leaves room to train on each site separately (federated learning) later.
"""

import json
import re
from pathlib import Path

import pandas as pd

from mediflow.data.privacy import suppress_small_counts
from mediflow.data.schema import validate_daily_counts


class Store:
    def __init__(self, root: Path):
        self.root = Path(root)

    def _folder(self, area: str, hospital_id: str) -> Path:
        if not re.fullmatch(r"[a-z][a-z0-9_-]*", hospital_id):
            raise ValueError(f"not a valid hospital id: {hospital_id!r}")
        return self.root / area / hospital_id

    def raw_dir(self, hospital_id: str) -> Path:
        return self._folder("raw", hospital_id)

    def write_stays(self, hospital_id: str, stays: pd.DataFrame) -> None:
        _write(stays, self._folder("hospitals", hospital_id) / "stays.parquet")

    def read_stays(self, hospital_id: str) -> pd.DataFrame:
        return pd.read_parquet(self._folder("hospitals", hospital_id) / "stays.parquet")

    def write_daily_counts(self, hospital_id: str, counts: pd.DataFrame) -> None:
        """Validate, then write the full table on site and the masked copy to share."""
        counts = validate_daily_counts(counts)
        if set(counts["hospital_id"]) != {hospital_id}:
            raise ValueError(f"table for {hospital_id} must hold only that hospital's rows")
        _write(counts, self._folder("hospitals", hospital_id) / "daily_counts.parquet")
        _write(
            suppress_small_counts(counts),
            self._folder("shared", hospital_id) / "daily_counts.parquet",
        )

    def read_daily_counts(self, hospital_id: str) -> pd.DataFrame:
        return pd.read_parquet(self._folder("hospitals", hospital_id) / "daily_counts.parquet")

    def read_shared(self) -> pd.DataFrame:
        """Masked daily counts for every hospital."""
        files = sorted((self.root / "shared").glob("*/daily_counts.parquet"))
        if not files:
            raise FileNotFoundError(f"no shared data in {self.root}; run `mediflow build` first")
        return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)

    def write_network(self, hospitals: pd.DataFrame, travel: pd.DataFrame, record: dict) -> None:
        folder = self.root / "network"
        folder.mkdir(parents=True, exist_ok=True)
        hospitals.to_csv(folder / "hospitals.csv", index=False)
        travel.to_csv(folder / "travel.csv", index=False)
        (folder / "build.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def _write(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)

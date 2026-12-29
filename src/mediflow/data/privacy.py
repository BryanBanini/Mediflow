"""Hide small counts before a table leaves the hospital."""

import pandas as pd

SMALL_COUNT = 5


def suppress_small_counts(df: pd.DataFrame, threshold: int = SMALL_COUNT) -> pd.DataFrame:
    """Blank out demand below the threshold and mark those rows as suppressed.

    Stock is blanked on the same rows, because capacity minus stock would give the
    hidden count straight back.
    """
    small = df["demand"] < threshold
    return df.assign(
        demand=df["demand"].astype("Int64").mask(small),
        stock=df["stock"].astype("Int64").mask(small),
        suppressed=small,
    )

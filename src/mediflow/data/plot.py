"""Chart each hospital's weekly bed occupancy, beside its HHS reference when we have one."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.dates import DateFormatter, YearLocator
from matplotlib.ticker import PercentFormatter

from mediflow.data.network import Network
from mediflow.data.storage import Store

BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def plot_occupancy(network: Network, store: Store, reference_dir: Path, out: Path) -> None:
    fig, axes = plt.subplots(3, 2, figsize=(11, 8.5), sharex=True, sharey=True)
    references = False
    for ax, hospital in zip(axes.flat, network.hospitals, strict=False):
        counts = store.read_daily_counts(hospital.id)
        beds = counts[counts["resource"] == "bed"].set_index("date")
        weekly = (beds["demand"] / beds["capacity"]).resample("W").mean()
        ax.plot(weekly.index, weekly, color=BLUE, lw=2, label="Simulated")
        reference = reference_dir / f"{hospital.id}.csv"
        if reference.exists():
            references = True
            real = pd.read_csv(reference, parse_dates=["week"])
            # Moved two years later, so both lines share one axis.
            weeks = real["week"] + pd.DateOffset(years=2)
            label = "US reference hospital (HHS), moved 2 years later"
            ax.plot(weeks, real["beds_used"] / real["beds"], color=ORANGE, lw=2, label=label)
        ax.axhline(1, color=MUTED, lw=1, ls=(0, (4, 3)))
        ax.set_title(f"{hospital.name} ({hospital.beds} beds)", loc="left", fontsize=10, color=INK)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(AXIS)
        ax.tick_params(colors=MUTED, labelsize=9, length=0)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.xaxis.set_major_locator(YearLocator())
        ax.xaxis.set_major_formatter(DateFormatter("%Y"))
    axes[0, 0].set_ylim(0, None)
    axes[0, 0].annotate(
        "All beds full", (0.01, 1), xycoords=("axes fraction", "data"),
        xytext=(0, 3), textcoords="offset points", fontsize=8, color=MUTED,
    )  # fmt: skip
    fig.suptitle("Weekly bed occupancy, simulated data", x=0.01, ha="left", color=INK, fontsize=13)
    fig.tight_layout(rect=(0, 0.03 if references else 0, 1, 0.98))
    if references:
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower left", ncols=2, frameon=False, fontsize=9)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)

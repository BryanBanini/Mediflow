"""Command line: `mediflow build`, `mediflow calibrate`, `mediflow plot`."""

import argparse
from pathlib import Path

from mediflow.data import hhs
from mediflow.data.build import build
from mediflow.data.network import load_network
from mediflow.data.storage import Store


def main() -> None:
    parser = argparse.ArgumentParser(prog="mediflow", description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"), help="data folder")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("build", help="generate every hospital's data (needs Java 17+)")
    commands.add_parser("calibrate", help="set occupancy from matched US hospitals (HHS data)")
    plot = commands.add_parser("plot", help="chart each hospital's occupancy")
    plot.add_argument("--out", type=Path, default=Path("docs/figures/occupancy.png"))
    args = parser.parse_args()

    store = Store(args.data)
    network = load_network()
    targets = hhs.load_targets()

    if args.command == "calibrate":
        targets, series = hhs.calibrate(network.hospitals)
        hhs.save_targets(targets)
        folder = args.data / "reference"
        folder.mkdir(parents=True, exist_ok=True)
        for hospital_id, table in series.items():
            table.to_csv(folder / f"{hospital_id}.csv", index=False)
        print(f"Wrote {hhs.TARGETS_FILE}. Run `mediflow build` to use it.")
        return

    network = network.with_targets(targets or {})
    if args.command == "build":
        print(build(network, store, calibrated=targets is not None).to_string(index=False))
    else:
        from mediflow.data.plot import plot_occupancy

        plot_occupancy(network, store, args.data / "reference", args.out)
        print(f"Wrote {args.out}")

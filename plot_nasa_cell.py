"""Plot evenly spaced charge and discharge records for NASA cells."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from data_nasa import load_nasa


def main() -> None:
    """Save a plot for each cell in the selected NASA collection."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "data/nasa/1. BatteryAgingARC-FY08Q4",
        help="NASA collection directory (default: folder 1)",
    )
    parser.add_argument("--output", type=Path, help="output directory for PNG files")
    args = parser.parse_args()

    for battery in load_nasa(args.data_dir):
        fig, axes = plt.subplots(
            3, 2, figsize=(12, 10), sharex="col", constrained_layout=True
        )
        axes[2, 1].sharey(axes[2, 0])
        fields = ("measured_voltage_v", "measured_current_a", "measured_temperature_c")
        ylabels = ("Voltage (V)", "Current (A)", "Temperature (°C)")
        for col, operation in enumerate(("charge", "discharge")):
            cycles = [cycle for cycle in battery.cycles if cycle["type"] == operation]
            if len(cycles) < 10:
                parser.error(f"{battery.cell} has fewer than ten {operation} records")
            for index in np.linspace(0, len(cycles) - 1, 10, dtype=int):
                data = cycles[index]["data"]
                label = f"#{index + 1}"
                if operation == "discharge":
                    capacity_ah = data["capacity_ah"]
                    label = f"#{index + 1} = {capacity_ah:.3f}Ah"
                for row, field in enumerate(fields):
                    axes[row, col].plot(
                        data["elapsed_time_s"], data[field], label=label
                    )
            axes[0, col].set_title(operation.title())
            axes[-1, col].set_xlabel("Elapsed time (s)")
        for row, ylabel in enumerate(ylabels):
            axes[row, 0].set_ylabel(ylabel)
            for ax in axes[row]:
                ax.grid(True, alpha=0.3)
        axes[0, 1].legend(fontsize="small")
        fig.suptitle(f"NASA {battery.cell}: 10 evenly spaced records")
        output_dir = args.output or Path(__file__).resolve().parent / "plots/nasa"
        output = output_dir / f"{battery.cell}_cycles.png"
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=150)
        plt.close(fig)
        print(f"Saved {output}")


if __name__ == "__main__":
    main()

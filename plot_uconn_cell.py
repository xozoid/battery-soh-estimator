"""Plot evenly spaced UConn charge pulses for a cell, grouped by segment and SOC."""

import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from numpy.typing import NDArray

from data_uconn import RPTPulse, load_cell, raw_r0_ohm, raw_transition_resistance_ohm
from data_uconn_training import NOMINAL_CAPACITY_AH, PRE_PULSE_BASELINE_SAMPLES


def pulse_measurements(
    pulse: RPTPulse,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Combine recorded preceding and pulse samples on their source clock."""
    time = np.concatenate((pulse.context_elapsed_time_s, pulse.elapsed_time_s))
    voltage = np.concatenate((pulse.context_voltage_v, pulse.voltage_v))
    current = np.concatenate((pulse.context_current_a, pulse.current_a))
    return time - pulse.elapsed_time_s[0], voltage, current


def resistance_estimate(
    time: NDArray[np.float64],
    voltage: NDArray[np.float64],
    current: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Estimate dV/dI at current transitions, masking changes under 0.01 A.

    Retain the final recorded sample at duplicate timestamps so that both
    derivatives use strictly increasing times. Values between current steps
    are undefined and omitted; small changes are dominated by measurement noise.
    """
    time = np.round(time, 6)
    if np.any(np.diff(time) < 0):
        raise ValueError("Pulse timestamps are not ordered")
    keep = np.r_[np.diff(time) > 0, True]
    time, voltage, current = time[keep], voltage[keep], current[keep]
    dt = np.diff(time)
    dv = np.diff(voltage)
    di = np.diff(current)
    valid = (dt > 0) & (np.abs(di) >= 0.01) & np.isfinite(dv) & np.isfinite(di)
    return time[1:][valid], (dv[valid] / di[valid]) * 1000


def main() -> None:
    """Save a figure for each pulse segment in the requested cell."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cell", help="cell number, for example 02")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "data/uconn",
        help="UConn dataset directory",
    )
    parser.add_argument("--output", type=Path, help="output directory for PNG files")
    parser.add_argument(
        "--all-traces",
        action="store_true",
        help="plot every trace, colored by capacity / nominal capacity (SOH)",
    )
    args = parser.parse_args()

    cell = load_cell(args.cell, args.data_dir)
    if not cell.charge_pulses:
        parser.error(f"Cell {cell.name} has no charge pulses")
    groups: dict[str, dict[float, list[RPTPulse]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for pulse in cell.charge_pulses:
        if not np.isfinite(pulse.soc):
            parser.error(f"Cell {cell.name} has a pulse with missing SOC")
        groups[pulse.segment_key][pulse.soc].append(pulse)

    output_dir = args.output or Path(__file__).resolve().parent / "plots/uconn"
    output_dir.mkdir(parents=True, exist_ok=True)
    for segment, soc_groups in sorted(groups.items()):
        sorted_groups = sorted(soc_groups.items())
        columns = len(sorted_groups) + 1
        fig, axes = plt.subplots(
            3,
            columns,
            figsize=(5 * columns, 10),
            squeeze=False,
            sharex="col",
            constrained_layout=True,
        )
        combined_col = columns - 1
        missing_r0 = [0] * columns
        axes[0, combined_col].set_title("All SOC groups")
        color_maps = ("Blues", "Oranges", "Greens", "Purples", "Reds")
        color_scale = Normalize(vmin=0.0, vmax=1.0, clip=True)
        soh_colors = plt.get_cmap("viridis")
        if args.all_traces:
            sohs = [
                pulse.capacity_ah / NOMINAL_CAPACITY_AH
                for _, pulses in sorted_groups
                for pulse in pulses
                if np.isfinite(pulse.capacity_ah)
            ]
            if not sohs:
                parser.error(
                    f"Cell {cell.name} {segment} has no finite capacity values"
                )
            color_scale = Normalize(vmin=min(min(sohs), 0.99), vmax=1.0, clip=True)
            fig.colorbar(
                ScalarMappable(norm=color_scale, cmap=soh_colors),
                ax=axes.ravel().tolist(),
                label="SOH (capacity / 1.2 Ah)",
                shrink=0.8,
            )
        for col, (soc, pulses) in enumerate(sorted_groups):
            count = len(pulses) if args.all_traces else min(10, len(pulses))
            color_map = plt.get_cmap(color_maps[col % len(color_maps)])
            for trace_number, index in enumerate(
                np.linspace(0, len(pulses) - 1, count, dtype=int)
            ):
                pulse = pulses[int(index)]
                if not pulse.elapsed_time_s.size:
                    continue
                time, voltage, current = pulse_measurements(pulse)
                label = f"#{index + 1} = {pulse.capacity_ah:.3f} Ah"
                if args.all_traces:
                    soh = pulse.capacity_ah / NOMINAL_CAPACITY_AH
                    color = soh_colors(color_scale(soh)) if np.isfinite(soh) else "gray"
                else:
                    color = color_map(0.45 + 0.5 * trace_number / max(1, count - 1))
                esr_time, esr_mohm = resistance_estimate(time, voltage, current)
                preceding = pulse.context_voltage_v
                if len(preceding) < PRE_PULSE_BASELINE_SAMPLES or not np.all(
                    np.isfinite(preceding[-PRE_PULSE_BASELINE_SAMPLES:])
                ):
                    raise ValueError(
                        f"Cell {cell.name} {segment} SOC {soc:g}% record {index + 1} "
                        f"lacks {PRE_PULSE_BASELINE_SAMPLES} finite preceding voltage samples"
                    )
                offset = float(np.mean(preceding[-PRE_PULSE_BASELINE_SAMPLES:]))
                resistance_ohm = raw_r0_ohm(pulse)
                if resistance_ohm is not None:
                    corrected_mv = (voltage - offset - current * resistance_ohm) * 1000
                    # Display the raw step estimates used in their average.
                    for step in (30.0, 40.0):
                        raw_resistance = raw_transition_resistance_ohm(pulse, step)
                        assert raw_resistance is not None
                        at_step = np.abs(esr_time - step) <= 0.2
                        esr_mohm[at_step] = raw_resistance * 1000
                else:
                    corrected_mv = None
                for target in (col, combined_col):
                    legend_label = (
                        label
                        if target == col
                        else (f"SOC {soc:g}%" if trace_number == 0 else "_nolegend_")
                    )
                    axes[0, target].plot(time, voltage, label=legend_label, color=color)
                    axes[1, target].plot(
                        esr_time,
                        esr_mohm,
                        linestyle="none",
                        marker="o",
                        markersize=3,
                        color=color,
                    )
                    if corrected_mv is None:
                        missing_r0[target] += 1
                    else:
                        axes[2, target].plot(time, corrected_mv, color=color)
            axes[0, col].set_title(f"SOC {soc:g}%")
        for col in range(columns):
            if not args.all_traces:
                axes[0, col].legend(fontsize="small")
            axes[2, col].set_xlabel("Time since pulse start (s)")
            if missing_r0[col]:
                axes[2, col].text(
                    0.02,
                    0.98,
                    f"Missing 30 or 40 s step: {missing_r0[col]} traces omitted",
                    transform=axes[2, col].transAxes,
                    va="top",
                    fontsize="small",
                )
            for ax in axes[:, col]:
                ax.grid(True, alpha=0.3)
        axes[0, 0].set_ylabel("Voltage (V)")
        axes[1, 0].set_ylabel("ΔV/ΔI (mΩ)")
        axes[2, 0].set_ylabel("V − V₀ − I·R₀ (mV)")
        fig.suptitle(
            f"UConn cell {cell.name}: {segment} charge pulses\n"
            "Resistance shown at current changes ≥ 0.01 A; R₀ from mean of 30 and 40 s steps; V₀ from preceding 5 samples"
        )
        suffix = "_all_traces" if args.all_traces else ""
        output = output_dir / f"{cell.name}_{segment}{suffix}.png"
        fig.savefig(output, dpi=150)
        plt.close(fig)
        print(f"Saved {output}")


if __name__ == "__main__":
    main()

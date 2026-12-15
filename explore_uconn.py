"""Compare raw slow-pulse resistance estimates across SOC and current steps.

The four SOC selections are 20%, 50%, 90%, and all three pooled. The four
step selections are 0, 30, 40 seconds and their per-pulse mean. Each step is
the raw voltage jump divided by the raw current jump at that transition.
A cell-centered linear fit removes the common within-cell SOH trend before
summarizing between-cell and within-cell variability. This is a descriptive
comparison, not a measurement of absolute ESR accuracy.
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from numpy.typing import NDArray

from data_uconn import RPTPulse, load_cell, raw_r0_ohm, raw_transition_resistance_ohm
from data_uconn_training import (
    NOMINAL_CAPACITY_AH,
    PRE_PULSE_BASELINE_SAMPLES,
    discover_cells,
)
from plot_uconn_cell import pulse_measurements

_DATA_DIR = Path(__file__).resolve().parent / "data/uconn"
_SOCS = (20.0, 50.0, 90.0)
_STEPS = (0, 30, 40)
_REFERENCE_SOH = 0.9
TAU_CANDIDATES_S = {
    (0, 30): np.linspace(3.09, 9.16, 5),
    (30, 40): np.linspace(1.63, 3.30, 5),
    (40, 100): np.linspace(12.19, 14.05, 5),
}


class Observation(NamedTuple):
    """One raw pulse transition or per-pulse combination."""

    cell: str
    soc: float
    soh: float
    step: str
    resistance_mohm: float


class Waveform(NamedTuple):
    """Raw pulse waveform after applying the plot's mean 30- and 40-second ESR correction."""

    time_s: NDArray[np.float64]
    voltage_mv: NDArray[np.float64]
    soh: float


class ScalarObservation(NamedTuple):
    """Baseline-adjusted pulse features for one cell and SOC."""

    cell: str
    soc: float
    soh: float
    maximum_mv: float
    r0_mohm: float
    mean_mv: float
    integral_mv_s: float
    energy_mj: float
    final_mean_mv: float
    b_low: float
    m_low: float
    a_low: float
    tau_low: float
    b_high: float
    m_high: float
    a_high: float
    tau_high: float
    b_rest: float
    a_rest: float
    tau_rest: float


class Comparison(NamedTuple):
    """Equal-cell variability summary after removing the shared SOH trend."""

    soc: str
    step: str
    cells: int
    observations: int
    soh_slope_mohm: float
    within_rms_mohm: float
    between_sd_mohm: float
    separation: float
    corrected_cell_means: NDArray[np.float64]


def pulse_resistances(pulse: RPTPulse) -> dict[int, float]:
    """Calculate milliohm values at each raw step without resampling."""
    result: dict[int, float] = {}
    for step in _STEPS:
        resistance = raw_transition_resistance_ohm(pulse, float(step))
        if resistance is not None:
            result[step] = resistance * 1000
    return result


def collect_observations(
    data_dir: Path,
) -> tuple[list[Observation], list[Waveform], list[ScalarObservation]]:
    """Load raw pulses, ESR estimates, and corrected waveforms for every cell."""
    result: list[Observation] = []
    waveforms: list[Waveform] = []
    scalars: list[ScalarObservation] = []
    omitted = 0
    for name in discover_cells(data_dir):
        cell = load_cell(name, data_dir)
        count = 0
        for pulse in cell.charge_pulses:
            if pulse.segment_key != "slowpulse":
                continue
            waveform = corrected_waveform(pulse)
            if waveform is None:
                omitted += 1
            else:
                waveforms.append(waveform)
            if (
                pulse.soc not in _SOCS
                or not np.isfinite(pulse.capacity_ah)
                or pulse.capacity_ah <= 0
            ):
                continue
            soh = pulse.capacity_ah / NOMINAL_CAPACITY_AH
            features = pulse_scalars(name, pulse)
            if features is not None:
                scalars.append(features)
            estimates = pulse_resistances(pulse)
            for step, resistance in estimates.items():
                result.append(Observation(name, pulse.soc, soh, str(step), resistance))
                count += 1
            if all(step in estimates for step in _STEPS):
                result.append(
                    Observation(
                        name,
                        pulse.soc,
                        soh,
                        "combined",
                        float(np.mean(list(estimates.values()))),
                    )
                )
        print(f"Cell {name}: {count} valid transition estimates", flush=True)
    if not result:
        raise ValueError("No usable UConn slow-pulse resistance measurements")
    print(
        f"Waveform overlay: {len(waveforms)} traces; {omitted} omitted without both 30 and 40 s ESR estimates or preceding samples"
    )
    return result, waveforms, scalars


def corrected_waveform(pulse: RPTPulse) -> Waveform | None:
    """Match the per-cell bottom-right panel, using the same raw ESR estimate."""
    if not pulse.elapsed_time_s.size:
        return None
    preceding = pulse.context_voltage_v
    if len(preceding) < PRE_PULSE_BASELINE_SAMPLES or not np.all(
        np.isfinite(preceding[-PRE_PULSE_BASELINE_SAMPLES:])
    ):
        return None
    time, voltage, current = pulse_measurements(pulse)
    r0 = raw_r0_ohm(pulse)
    if r0 is None:
        return None
    offset = float(np.mean(preceding[-PRE_PULSE_BASELINE_SAMPLES:]))
    return Waveform(
        time,
        (voltage - offset - current * r0) * 1000,
        float(pulse.capacity_ah / NOMINAL_CAPACITY_AH),
    )


def pulse_scalars(cell: str, pulse: RPTPulse) -> ScalarObservation | None:
    """Compute time-weighted features from the pulse after subtracting V₀.

    V₀ is the mean of the five preceding context samples, matching the
    waveform plot. Energy integrates (V − V₀) * I, so it describes the
    baseline-adjusted contribution rather than total electrical energy.
    """
    time = pulse.elapsed_time_s
    voltage = pulse.voltage_v
    current = pulse.current_a
    preceding = pulse.context_voltage_v
    if (
        len(time) < 2
        or len(voltage) != len(time)
        or len(current) != len(time)
        or len(preceding) < PRE_PULSE_BASELINE_SAMPLES
        or not np.all(np.isfinite(preceding[-PRE_PULSE_BASELINE_SAMPLES:]))
        or not np.all(np.isfinite(time))
        or not np.all(np.isfinite(voltage))
        or not np.all(np.isfinite(current))
        or np.any(np.diff(time) < 0)
    ):
        return None
    time = time - time[0]
    if time[-1] < 5:
        return None
    adjusted_mv = (voltage - np.mean(preceding[-PRE_PULSE_BASELINE_SAMPLES:])) * 1000
    # Retain both sides of repeated timestamps: their zero-width interval
    # contributes nothing, while adjacent intervals use the correct step side.
    integral = float(np.trapz(adjusted_mv, time))
    energy = float(np.trapz(adjusted_mv * current, time))
    start = time[-1] - 5
    index = int(np.searchsorted(time, start, side="right"))
    if index == len(time):
        return None
    start_voltage = float(np.interp(start, time, adjusted_mv))
    final_time = np.concatenate(([start], time[index:]))
    final_voltage = np.concatenate(([start_voltage], adjusted_mv[index:]))
    fits = (
        fit_segment(time, adjusted_mv, 0, 30, linear=True)
        + fit_segment(time, adjusted_mv, 30, 40, linear=True)
        + fit_segment(time, adjusted_mv, 40, 100, linear=False)
    )
    r0 = raw_r0_ohm(pulse)
    return ScalarObservation(
        cell,
        pulse.soc,
        float(pulse.capacity_ah / NOMINAL_CAPACITY_AH),
        float(np.max(adjusted_mv)),
        float("nan") if r0 is None else r0 * 1000,
        integral / float(time[-1]),
        integral,
        energy,
        float(np.trapz(final_voltage, final_time) / 5),
        *fits,
    )


def fit_segment(
    time: NDArray[np.float64],
    voltage_mv: NDArray[np.float64],
    start: float,
    end: float,
    *,
    linear: bool,
) -> tuple[float, ...]:
    """Fit a segment using its five candidate time constants.

    Time is relative to the segment start. At repeated transition timestamps,
    use the sample after the step at the start and before the step at the end.
    Solve the linear parameters exactly for each candidate tau.
    """
    missing = (float("nan"),) * (4 if linear else 3)
    time = np.round(time, 6)
    first = int(np.searchsorted(time, start, side="right")) - 1
    last = int(np.searchsorted(time, end, side="left"))
    if first < 0 or last >= len(time) or time[first] != start or time[last] != end:
        return missing
    t = time[first : last + 1] - start
    v = voltage_mv[first : last + 1]
    if len(np.unique(t)) < (5 if linear else 4):
        return missing

    best_error = float("inf")
    best_params = None
    best_tau = float("nan")
    candidates = (40, 100) if (start, end) == (40, 99) else (start, end)
    for tau in TAU_CANDIDATES_S[candidates]:
        exponential = np.exp(-t / tau)
        columns = (
            (np.ones_like(t), t, 1 - exponential)
            if linear
            else (np.ones_like(t), exponential)
        )
        matrix = np.column_stack(columns)
        params, _, _, _ = np.linalg.lstsq(matrix, v, rcond=None)
        residual = matrix @ params - v
        rmse = float(np.sqrt(np.mean(residual**2)))
        if np.isfinite(rmse) and rmse < best_error:
            best_error = rmse
            best_params = params
            best_tau = float(tau)
    if best_params is None:
        return missing
    return (*map(float, best_params), best_tau)


def plot_scalar_observations(
    observations: list[ScalarObservation], output: Path
) -> None:
    """Save pulse features and plot them against SOH, colored by SOC."""
    if not observations:
        raise ValueError("No usable slow-pulse scalar observations")
    features = (
        ("r0_mohm", "Mean 30/40 s R₀ (mΩ)"),
        ("mean_mv", "Mean ΔV (mV)"),
        ("integral_mv_s", "∫ ΔV dt (mV·s)"),
        ("energy_mj", "∫ ΔV I dt (mJ)"),
        ("final_mean_mv", "Final 5 s mean ΔV (mV)"),
        ("b_low", "Low: b (mV)"),
        ("m_low", "Low: m (mV/s)"),
        ("a_low", "Low: A (mV)"),
        ("tau_low", "Low: τ (s)"),
        ("b_high", "High: b (mV)"),
        ("m_high", "High: m (mV/s)"),
        ("a_high", "High: A (mV)"),
        ("tau_high", "High: τ (s)"),
        ("b_rest", "Rest: b (mV)"),
        ("a_rest", "Rest: A (mV)"),
        ("tau_rest", "Rest: τ (s)"),
    )
    colors = ("tab:blue", "tab:orange", "tab:green")
    fig, axes = plt.subplots(
        4,
        4,
        figsize=(20, 17),
        sharey=True,
        constrained_layout=True,
        squeeze=False,
    )
    for i, soc in enumerate(_SOCS):
        rows = [row for row in observations if row.soc == soc]
        for j, (field, label) in enumerate(features):
            ax = axes.flat[j]
            ax.scatter(
                [getattr(row, field) for row in rows],
                [row.soh for row in rows],
                s=13,
                alpha=0.25,
                color=colors[i],
                label=f"SOC {soc:g}%",
            )
            ax.set_xlabel(label)
            if j % 4 == 0:
                ax.set_ylabel("SOH (capacity / 1.2 Ah)")
            ax.grid(True, alpha=0.25)
    for ax in list(axes.flat)[len(features) :]:
        ax.set_visible(False)
    axes[0, 0].legend()
    fig.suptitle("Slow charge pulses: baseline-adjusted voltage features vs SOH")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "scalar_features.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)
        writer.writerow(ScalarObservation._fields)
        writer.writerows(observations)
    path = output / "scalar_features_by_soc.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path} ({len(observations)} traces)")


def plot_all_waveforms(waveforms: list[Waveform], output: Path) -> None:
    """Overlay all corrected traces with the same SOH colors and alpha 0.2."""
    if not waveforms:
        raise ValueError("No waveforms have pre-pulse samples and both 30 and 40 s ESR")
    finite_sohs = [trace.soh for trace in waveforms if np.isfinite(trace.soh)]
    if not finite_sohs:
        raise ValueError("No waveforms have a finite SOH")
    normalization = Normalize(vmin=min(min(finite_sohs), 0.99), vmax=1.0, clip=True)
    color_map = plt.get_cmap("viridis")
    colors = [
        (
            color_map(normalization(trace.soh))
            if np.isfinite(trace.soh)
            else (0.5, 0.5, 0.5, 1.0)
        )
        for trace in waveforms
    ]
    segments = [
        np.column_stack((trace.time_s, trace.voltage_mv)) for trace in waveforms
    ]
    fig, ax = plt.subplots(figsize=(12, 7), constrained_layout=True)
    ax.add_collection(
        LineCollection(segments, colors=colors, alpha=0.2, linewidths=0.8)
    )
    ax.autoscale_view()
    ax.set(
        xlabel="Time since pulse start (s)",
        ylabel="V − V₀ − I·R₀ (mV)",
        title=f"All cells and SOCs: {len(waveforms)} slow charge pulses",
    )
    ax.grid(True, alpha=0.3)
    fig.colorbar(
        ScalarMappable(norm=normalization, cmap=color_map),
        ax=ax,
        label="SOH (capacity / 1.2 Ah)",
    )
    output.mkdir(parents=True, exist_ok=True)
    path = output / "all_cells_all_soc_waveforms.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


def compare(observations: list[Observation], soc: str, step: str) -> Comparison:
    """Fit SOH slope within cells, then compare corrected cell distributions.

    Each cell contributes equally to the slope and to within-cell RMS. The
    between-cell spread is the sample SD of corrected cell means. The
    separation ratio is descriptive and can reflect protocol or group effects.
    """
    selected = [
        o
        for o in observations
        if o.step == step and (soc == "all" or o.soc == float(soc))
    ]
    grouped: dict[str, list[Observation]] = defaultdict(list)
    for obs in selected:
        grouped[obs.cell].append(obs)
    if len(grouped) < 2:
        raise ValueError(f"Need at least two cells for SOC {soc}, step {step}")
    numerator = denominator = 0.0
    arrays: list[tuple[NDArray[np.float64], NDArray[np.float64]]] = []
    for cell in sorted(grouped):
        values = grouped[cell]
        soh = np.array([o.soh for o in values], dtype=np.float64)
        resistance = np.array([o.resistance_mohm for o in values], dtype=np.float64)
        x = soh - soh.mean()
        y = resistance - resistance.mean()
        numerator += float(np.mean(x * y))
        denominator += float(np.mean(x * x))
        arrays.append((soh, resistance))
    if denominator == 0:
        raise ValueError(f"No within-cell SOH variation for SOC {soc}, step {step}")
    slope = numerator / denominator
    corrected = [r - slope * (soh - _REFERENCE_SOH) for soh, r in arrays]
    means = np.array([r.mean() for r in corrected], dtype=np.float64)
    within = float(np.sqrt(np.mean([np.mean((r - r.mean()) ** 2) for r in corrected])))
    between = float(np.std(means, ddof=1))
    return Comparison(
        soc,
        step,
        len(grouped),
        len(selected),
        slope,
        within,
        between,
        between / within if within > 0 else float("nan"),
        means,
    )


def write_results(
    observations: list[Observation], comparisons: list[Comparison], output: Path
) -> None:
    """Save raw measurements, candidate statistics, and a histogram grid."""
    output.mkdir(parents=True, exist_ok=True)
    with (output / "esr_observations.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)
        writer.writerow(Observation._fields)
        writer.writerows(observations)
    with (output / "esr_summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(Comparison._fields[:-1])
        writer.writerows(row[:-1] for row in comparisons)
    fig, axes = plt.subplots(
        4, 4, figsize=(18, 13), constrained_layout=True, squeeze=False
    )
    lookup = {(row.soc, row.step): row for row in comparisons}
    edges = np.histogram_bin_edges(
        np.concatenate([row.corrected_cell_means for row in comparisons]), bins=20
    )
    for i, soc in enumerate(("20", "50", "90", "all")):
        for j, step in enumerate(("0", "30", "40", "combined")):
            ax = axes[i, j]
            row = lookup[soc, step]
            ax.hist(
                row.corrected_cell_means,
                bins=edges,
                color="steelblue",
                edgecolor="white",
            )
            step_label = "step mean" if step == "combined" else f"{step} s"
            ax.set_title(
                f"SOC {soc}{'%' if soc != 'all' else ''}, {step_label}\n"
                f"between/within={row.separation:.2f}  cells={row.cells}"
            )
            ax.set_xlabel("SOH-adjusted cell mean (mΩ)")
            ax.set_ylabel("Cells")
            ax.grid(True, alpha=0.2)
    fig.suptitle("Slow-pulse resistance by SOC and step, adjusted to SOH 0.9")
    path = output / "esr_histogram_grid.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved results to {output}")


def main() -> None:
    """Compare all available cells and save the candidate grid."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=_DATA_DIR)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("plots/uconn/exploration")
    )
    args = parser.parse_args()
    observations, waveforms, scalars = collect_observations(args.data_dir)
    plot_scalar_observations(scalars, args.output_dir)
    plot_all_waveforms(waveforms, args.output_dir)
    comparisons = [
        compare(observations, soc, step)
        for soc in ("20", "50", "90", "all")
        for step in ("0", "30", "40", "combined")
    ]
    write_results(observations, comparisons, args.output_dir)
    print("\nSOC   Step      Cells  Within mΩ  Between mΩ  Ratio  SOH slope mΩ/SOH")
    for row in sorted(comparisons, key=lambda r: -r.separation):
        print(
            f"{row.soc:5} {row.step:9} {row.cells:5d} {row.within_rms_mohm:10.3f} "
            f"{row.between_sd_mohm:11.3f} {row.separation:6.2f} {row.soh_slope_mohm:18.3f}"
        )
    print(
        "\nHigher ratio indicates greater between-cell spread relative to within-cell variation; "
        "it does not establish absolute ESR accuracy or remove all SOC and group effects."
    )


if __name__ == "__main__":
    main()

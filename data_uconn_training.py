"""Prepare and cache per-cell UConn training examples."""

import os
import re
import tempfile
from hashlib import sha256
from pathlib import Path
from typing import Any, NamedTuple
from zipfile import BadZipFile

import numpy as np
from numpy.typing import NDArray

from data_uconn import Cell, load_cell

FEATURE_NAMES = (
    "R₀ at high step (mΩ)",
    "R₀ at rest step (mΩ)",
    "Mean ΔV (mV)",
    "Integral |ΔV·I| (mJ)",
    "Final 5 s mean ΔV (mV)",
    "b_low",
    "m_low",
    "a_low",
    "tau_low",
    "b_high",
    "m_high",
    "a_high",
    "tau_high",
    "b_rest",
    "a_rest",
    "tau_rest",
)
NOMINAL_CAPACITY_AH = 1.2
MIN_PRE_PULSE_SAMPLES = 5
PRE_PULSE_BASELINE_SAMPLES = 5


class CellExamples(NamedTuple):
    """One cell's scalar and curve-fit inputs and relative capacities."""

    x: NDArray[np.float32]
    y: NDArray[np.float32]
    soc: NDArray[np.float64]


def fit_segment_float32(
    voltage_counts: NDArray[np.uint16],
    start: int,
    end: int,
    taus: NDArray[np.float32],
    *,
    linear: bool,
) -> NDArray[np.float32]:
    """Fit one MCU segment with float32 modified Gram-Schmidt and SSE."""
    columns = 3 if linear else 2
    missing = np.full(4 if linear else 3, np.nan, dtype=np.float32)
    count = end - start
    if start < 0 or end > 100 or count < (5 if linear else 4):
        return missing
    t = np.arange(count, dtype=np.float32)
    voltage = voltage_counts[start:end].astype(np.float32) * np.float32(0.25)
    best_error = np.float32(np.inf)
    best = missing
    for tau in taus:
        exponential = np.exp(-t / tau)
        q = np.zeros((columns, count), dtype=np.float32)
        q[0] = 1
        q[1] = t if linear else exponential
        if linear:
            q[2] = np.float32(1) - exponential
        r = np.zeros((columns, columns), dtype=np.float32)
        projected = np.zeros(columns, dtype=np.float32)
        valid = True
        for col in range(columns):
            for prev in range(col):
                r[prev, col] = np.cumsum(q[prev] * q[col], dtype=np.float32)[-1]
                q[col] -= r[prev, col] * q[prev]
            r[col, col] = np.sqrt(np.cumsum(q[col] * q[col], dtype=np.float32)[-1])
            if not r[col, col] > np.float32(1e-6):
                valid = False
                break
            q[col] /= r[col, col]
            projected[col] = np.cumsum(q[col] * voltage, dtype=np.float32)[-1]
        if not valid:
            continue
        coeff = np.zeros(columns, dtype=np.float32)
        for col in range(columns - 1, -1, -1):
            value = projected[col]
            for j in range(col + 1, columns):
                value = np.float32(value - r[col, j] * coeff[j])
            coeff[col] = value / r[col, col]
        if linear:
            predicted = (
                coeff[0] + coeff[1] * t + coeff[2] * (np.float32(1) - exponential)
            )
        else:
            predicted = coeff[0] + coeff[1] * exponential
        residual = predicted - voltage
        error = np.cumsum(residual * residual, dtype=np.float32)[-1]
        if np.isfinite(error) and error < best_error:
            best_error = error
            best = np.asarray((*coeff, tau), dtype=np.float32)
    return best


def examples_for_cell(
    cell: Cell, fixed_taus: dict[str, float] | None = None
) -> CellExamples:
    """Extract MCU-equivalent features from quantized 1 Hz slow pulses."""
    from explore_uconn import TAU_CANDIDATES_S

    taus = {
        segment: np.asarray(
            [fixed_taus[segment]]
            if fixed_taus is not None
            else TAU_CANDIDATES_S[interval],
            dtype=np.float32,
        )
        for segment, interval in (
            ("low", (0, 30)),
            ("high", (30, 40)),
            ("rest", (40, 100)),
        )
    }
    pulses = [pulse for pulse in cell.charge_pulses if pulse.segment_key == "slowpulse"]
    if not pulses:
        raise ValueError(f"Cell {cell.name} has no slow charge pulses")
    features: list[NDArray[np.float32]] = []
    targets: list[float] = []
    socs: list[float] = []
    for pulse_number, pulse in enumerate(pulses, start=1):
        preceding = pulse.context_voltage_v
        if len(preceding) < MIN_PRE_PULSE_SAMPLES or not np.all(np.isfinite(preceding)):
            raise ValueError(
                f"Cell {cell.name} slow charge pulse {pulse_number} (SOC {pulse.soc:g}%) "
                f"requires at least {MIN_PRE_PULSE_SAMPLES} finite preceding context-voltage samples"
            )
        time, voltage, current = pulse.elapsed_time_s, pulse.voltage_v, pulse.current_a
        if (
            len(time) < 2
            or len(voltage) != len(time)
            or len(current) != len(time)
            or not np.all(np.isfinite(time))
            or not np.all(np.isfinite(voltage))
            or not np.all(np.isfinite(current))
            or not np.isfinite(pulse.soc)
            or not np.isfinite(pulse.capacity_ah)
            or pulse.capacity_ah <= 0
        ):
            continue
        elapsed = time - time[0]
        if np.any(np.diff(elapsed) < 0) or elapsed[-1] < 99:
            continue
        sample_times = np.arange(100, dtype=np.float64)
        relative_mv = (
            voltage - np.mean(preceding[-PRE_PULSE_BASELINE_SAMPLES:])
        ) * 1000
        voltage_values = np.rint(np.interp(sample_times, elapsed, relative_mv) / 0.25)
        current_values = np.rint(np.interp(sample_times, elapsed, current) / 0.0001)
        soc_count = np.rint(pulse.soc / 0.5)
        if (
            np.any((voltage_values < 0) | (voltage_values > 65535))
            or np.any((current_values < 0) | (current_values > 65535))
            or not 0 <= soc_count <= 65535
        ):
            raise ValueError(
                f"Cell {cell.name} slow charge pulse {pulse_number} exceeds the serial range"
            )
        voltage_counts = voltage_values.astype(np.uint16)
        current_counts = current_values.astype(np.uint16)
        voltage_int = voltage_counts.astype(np.int64)
        current_int = current_counts.astype(np.int64)
        delta_i = np.diff(current_int)
        # Stable ordering matches the MCU's strict greater-than tie handling.
        steps = np.argsort(-np.abs(delta_i), kind="stable")[:2]
        if np.any(delta_i[steps] == 0):
            continue
        steps.sort()
        high_start, rest_start = map(int, steps + 1)
        fit = np.concatenate(
            (
                fit_segment_float32(
                    voltage_counts, 0, high_start, taus["low"], linear=True
                ),
                fit_segment_float32(
                    voltage_counts, high_start, rest_start, taus["high"], linear=True
                ),
                fit_segment_float32(
                    voltage_counts, rest_start, 100, taus["rest"], linear=False
                ),
            )
        )
        if not np.all(np.isfinite(fit)):
            continue
        delta_v = np.diff(voltage_int)[steps].astype(np.float32)
        resistances = ((delta_v * np.float32(250)) * np.float32(1000)) / (
            delta_i[steps].astype(np.float32) * np.float32(100)
        )
        weights = np.ones(100, dtype=np.int64) * 2
        weights[[0, -1]] = 1
        voltage_sum = int(weights @ voltage_int)
        power_sum = int(weights @ (voltage_int * current_int))
        final_sum = int(
            voltage_int[94] + voltage_int[99] + 2 * voltage_int[95:99].sum()
        )
        mean_mv = np.float32((voltage_sum * 250 + 99) // 198) / np.float32(1000)
        energy_mj = np.float32((power_sum + 40) // 80) / np.float32(1000)
        final_mean_mv = np.float32((final_sum * 250 + 5) // 10) / np.float32(1000)
        features.append(
            np.concatenate(
                (
                    resistances,
                    np.asarray((mean_mv, energy_mj, final_mean_mv), dtype=np.float32),
                    fit,
                )
            )
        )
        targets.append(pulse.capacity_ah / NOMINAL_CAPACITY_AH)
        socs.append(float(soc_count * 0.5))
    if not features:
        raise ValueError(f"Cell {cell.name} has no valid slow charge traces")
    return CellExamples(
        np.stack(features),
        np.asarray(targets, dtype=np.float32),
        np.asarray(socs, dtype=np.float64),
    )


def discover_cells(data_dir: Path) -> list[str]:
    """Find the cell identifiers in the extracted RPT partition names."""
    names = set()
    for path in (data_dir / "rpt_data").glob("rpt_cell_*_part*.csv"):
        match = re.fullmatch(r"rpt_cell_(\d+)_part\d+\.csv", path.name)
        if match:
            names.add(match.group(1))
    if not names:
        raise FileNotFoundError(f"No UConn RPT partitions found in {data_dir}")
    return sorted(names)


def _dataset_fingerprint(data_dir: Path) -> str:
    """Fingerprint input metadata and preprocessing code without reading large CSVs.

    File size and nanosecond modification and change times detect normal
    edits, replacement, addition, and removal of source partitions. Cycling
    parameters and loader code are small and are hashed by content.
    """
    digest = sha256()
    digest.update(repr(FEATURE_NAMES).encode())
    digest.update(Path(__file__).read_bytes())
    digest.update(Path(__file__).with_name("data_uconn.py").read_bytes())
    digest.update(Path(__file__).with_name("explore_uconn.py").read_bytes())
    digest.update((data_dir / "CyclingParameters.csv").read_bytes())
    for path in sorted((data_dir / "rpt_data").glob("rpt_cell_*_part*.csv")):
        stat = path.stat()
        digest.update(
            f"{path.name}\0{stat.st_size}\0{stat.st_mtime_ns}\0{stat.st_ctime_ns}\n".encode()
        )
    return digest.hexdigest()


def load_training_data(
    data_dir: Path,
) -> tuple[dict[str, CellExamples], dict[str, str]]:
    """Load prepared examples from cache or build them from cell data.

    The per-cell examples retain the information needed for SOC-specific
    splits and held-out plots. Splitting and scaling still occur after loading.
    """
    data_dir = Path(data_dir)
    names = discover_cells(data_dir)
    fingerprint = _dataset_fingerprint(data_dir)
    cache_path = data_dir.parent / ".cache" / "uconn-training-v1" / f"{fingerprint}.npz"
    if cache_path.exists():
        try:
            with np.load(cache_path, allow_pickle=False) as archive:
                cached_names = archive["names"].tolist()
                if cached_names != names:
                    raise ValueError("Cached cell names do not match source files")
                cells: dict[str, CellExamples] = {}
                groups: dict[str, str] = {}
                for name in names:
                    x = archive[f"{name}/x"]
                    y = archive[f"{name}/y"]
                    soc = archive[f"{name}/soc"]
                    if x.shape != (len(y), len(FEATURE_NAMES)) or soc.shape != y.shape:
                        raise ValueError(f"Invalid cached examples for cell {name}")
                    cells[name] = CellExamples(x, y, soc)
                    groups[name] = str(archive[f"{name}/group"].item())
            print(f"Loaded prepared training data from {cache_path}", flush=True)
            return cells, groups
        except (OSError, ValueError, KeyError, EOFError, BadZipFile):
            print(f"Rebuilding invalid training cache {cache_path}", flush=True)

    cells = {}
    groups = {}
    for name in names:
        cell = load_cell(name, data_dir)
        groups[name] = cell.group
        cells[name] = examples_for_cell(cell)
        print(
            f"Loaded cell {name} ({cell.group}): {len(cells[name].y)} traces",
            flush=True,
        )
    if _dataset_fingerprint(data_dir) != fingerprint:
        raise RuntimeError(
            "UConn source data changed while preparing the training cache"
        )
    arrays: dict[str, NDArray[Any]] = {"names": np.asarray(names)}
    for name, data in cells.items():
        arrays[f"{name}/x"] = data.x
        arrays[f"{name}/y"] = data.y
        arrays[f"{name}/soc"] = data.soc
        arrays[f"{name}/group"] = np.asarray(groups[name])
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=cache_path.parent, suffix=".npz", delete=False
    ) as temp:
        temp_path = Path(temp.name)
        try:
            np.savez_compressed(temp, **arrays)
            temp.flush()
            os.replace(temp_path, cache_path)
        finally:
            temp_path.unlink(missing_ok=True)
    print(f"Saved prepared training data to {cache_path}", flush=True)
    return cells, groups

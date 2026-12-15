"""Load the UConn LFP/graphite aging CSV partitions.

Call load_cell() to combine a cell's RPT partitions into charge pulses.
See data/uconn/README.txt for experiment and field descriptions.
"""

import csv
import os
import re
import tempfile
from dataclasses import dataclass
from hashlib import file_digest, sha256
from itertools import pairwise
from pathlib import Path
from typing import Literal, cast
from zipfile import BadZipFile

import numpy as np
import pandas as pd
from numpy.typing import NDArray

_UCONN_DIR = Path(__file__).resolve().parent / "data" / "uconn"
R0_STEPS_S = (30.0, 40.0)

_FILE_PATTERN = re.compile(r"(rpt|cycling)_cell_(\d+)_part(\d+)\.csv")


@dataclass
class RPTPulse:

    # Maximum capacity given current aging
    capacity_ah: float

    # Pulse executed at this SoC
    soc: float

    # Type of pulse
    segment_key: Literal[
        "ref_chg",
        "ref_dchg",
        "slowpulse",
        "fastpulse",
        "ultrafastpulse",
    ]

    # Time series data
    elapsed_time_s: NDArray[np.float64]
    voltage_v: NDArray[np.float64]
    current_a: NDArray[np.float64]

    # Up to 10 consecutive rest-voltage samples immediately before the pulse.
    pre_pulse_voltage_v: NDArray[np.float64]
    pre_pulse_elapsed_time_s: NDArray[np.float64]

    # Recorded context may include an active step rather than rest.
    context_elapsed_time_s: NDArray[np.float64]
    context_voltage_v: NDArray[np.float64]
    context_current_a: NDArray[np.float64]


def raw_transition_resistance_ohm(pulse: RPTPulse, step_s: float) -> float | None:
    """Return raw ΔV/ΔI at a current step, or None when no step is recorded.

    Use adjacent original readings, including repeated timestamps. Choose the
    largest current change within 0.2 seconds of the requested transition,
    requiring at least 0.1 A. No resampling enters the resistance estimate.
    """
    if not pulse.elapsed_time_s.size:
        return None
    time = np.concatenate((pulse.context_elapsed_time_s, pulse.elapsed_time_s))
    voltage = np.concatenate((pulse.context_voltage_v, pulse.voltage_v))
    current = np.concatenate((pulse.context_current_a, pulse.current_a))
    if not (len(time) == len(voltage) == len(current)) or len(time) < 2:
        raise ValueError("Pulse has mismatched measurements")
    elapsed = time - pulse.elapsed_time_s[0]
    delta_i = np.diff(current)
    delta_v = np.diff(voltage)
    valid = (
        (np.abs(elapsed[1:] - step_s) <= 0.2 + 1e-6)
        & np.isfinite(delta_i)
        & np.isfinite(delta_v)
        & (np.abs(delta_i) >= 0.1)
    )
    indices = np.flatnonzero(valid)
    if not indices.size:
        return None
    index = int(indices[np.argmax(np.abs(delta_i[indices]))])
    return float(delta_v[index] / delta_i[index])


def raw_r0_ohm(pulse: RPTPulse) -> float | None:
    """Average the raw 30- and 40-second step resistances, if both exist."""
    first = raw_transition_resistance_ohm(pulse, R0_STEPS_S[0])
    second = raw_transition_resistance_ohm(pulse, R0_STEPS_S[1])
    if first is None or second is None:
        return None
    return (first + second) / 2


@dataclass
class Cell:

    name: str
    kind: str
    group: str
    charge_pulses: list[RPTPulse]


def load_cell(name: str, data_dir: Path = _UCONN_DIR) -> Cell:
    """Load a cell's RPT charge pulses across all partitions.

    A pulse is a contiguous region with the same RPT number, segment key,
    pulse type and intended SOC. All its samples, including rest and reverse
    current steps, are retained. Times are seconds since the RPT protocol
    began. Up to 10 preceding rest-voltage samples are retained separately;
    pulses without an immediately preceding rest have an empty array. Capacity
    is the maximum recorded reference-discharge capacity in
    that RPT; it is NaN if no reference discharge was recorded. SOC is the
    source's intended percentage (0 to 100), not a fraction. A cache in
    data/.cache is invalidated when any partition changes.
    """
    if not re.fullmatch(r"\d+", name):
        raise ValueError(f"Invalid UConn cell ID: {name!r}")
    data_dir = Path(data_dir)
    paths: list[tuple[int, Path]] = []
    for path in (data_dir / "rpt_data").glob("rpt_cell_*_part*.csv"):
        match = _FILE_PATTERN.fullmatch(path.name)
        if match and int(match.group(2)) == int(name):
            paths.append((int(match.group(3)), path))
    if not paths:
        raise FileNotFoundError(
            f"No UConn RPT partitions for cell {name} in {data_dir}"
        )
    paths.sort()
    parts = [part for part, _ in paths]
    if parts != list(range(parts[-1] + 1)):
        raise ValueError(
            f"Missing or duplicate RPT partitions for cell {name}: {parts}"
        )

    cell_name = _FILE_PATTERN.fullmatch(paths[0][1].name)
    assert cell_name is not None
    cell_id = cell_name.group(2)
    group = _cell_group(data_dir, int(cell_id))
    digest = sha256()
    for part, path in paths:
        digest.update(f"{part}:".encode())
        with path.open("rb") as source:
            digest.update(file_digest(source, "sha256").digest())
    cache_path = (
        data_dir.parent / ".cache" / "uconn-v4" / f"{cell_id}-{digest.hexdigest()}.npz"
    )
    if cache_path.exists():
        try:
            return _read_cache(cache_path, cell_id, group)
        except (OSError, ValueError, KeyError, EOFError, BadZipFile):
            pass

    columns = [
        "RPT Number",
        "State",
        "Segment Key",
        "Pulse Type",
        "Pulse SOC",
        "Capacity (Ah)",
        "Time (s)",
        "Voltage (V)",
        "Current (A)",
    ]
    frames = [pd.read_csv(path, usecols=columns) for _, path in paths]
    frame = pd.concat(frames, ignore_index=True)
    del frames
    capacities = (
        frame.loc[frame["Segment Key"] == "ref_dchg"]
        .groupby("RPT Number", sort=False)["Capacity (Ah)"]
        .max()
    )
    keys = ["RPT Number", "Segment Key", "Pulse Type", "Pulse SOC"]
    # Comparing with shift handles partition boundaries and separates repeated
    # segments when any intervening rows have a different label.
    labels = frame[keys].fillna("")
    starts = np.asarray(labels.ne(labels.shift()).any(axis=1), dtype=np.bool_)
    boundaries = np.append(np.flatnonzero(starts), len(frame))
    pulses: list[RPTPulse] = []
    for start, stop in pairwise(boundaries):
        row = frame.iloc[start]
        segment = str(row["Segment Key"])
        if row["Pulse Type"] != "chg" or segment not in (
            "slowpulse",
            "fastpulse",
            "ultrafastpulse",
        ):
            continue
        samples = frame.iloc[start:stop]
        # Retain only immediately preceding, same-RPT rest samples. A gap or
        # active-current row terminates the available pre-pulse history.
        preceding = frame.iloc[max(0, start - 10) : start]
        context_time: list[float] = []
        context_voltage: list[float] = []
        context_current: list[float] = []
        next_time = float(row["Time (s)"])
        for _, prior in preceding.iloc[::-1].iterrows():
            prior_time = float(prior["Time (s)"])
            prior_voltage = float(prior["Voltage (V)"])
            prior_current = float(prior["Current (A)"])
            if (
                prior["RPT Number"] != row["RPT Number"]
                or not all(
                    np.isfinite(value)
                    for value in (prior_time, prior_voltage, prior_current)
                )
                or not -1e-5 <= next_time - prior_time <= 2.0 + 1e-5
            ):
                break
            context_time.append(prior_time)
            context_voltage.append(prior_voltage)
            context_current.append(prior_current)
            next_time = prior_time
        context_time.reverse()
        context_voltage.reverse()
        context_current.reverse()
        pre_voltage: list[float] = []
        pre_time: list[float] = []
        next_time = float(row["Time (s)"])
        for _, prior in preceding.iloc[::-1].iterrows():
            prior_time = float(prior["Time (s)"])
            if (
                prior["RPT Number"] != row["RPT Number"]
                or prior["State"] != "Rest"
                or abs(float(prior["Current (A)"])) > 1e-6
                or not np.isfinite(prior_time)
                or not np.isfinite(prior["Voltage (V)"])
                or not -1e-5 <= next_time - prior_time <= 2.0 + 1e-5
            ):
                break
            pre_voltage.append(float(prior["Voltage (V)"]))
            pre_time.append(prior_time)
            next_time = prior_time
        pre_voltage.reverse()
        pre_time.reverse()
        pulses.append(
            RPTPulse(
                capacity_ah=float(capacities.get(row["RPT Number"], np.nan)),
                soc=float(row["Pulse SOC"]),
                segment_key=segment,
                elapsed_time_s=samples["Time (s)"].to_numpy(
                    dtype=np.float64, copy=True
                ),
                voltage_v=samples["Voltage (V)"].to_numpy(dtype=np.float64, copy=True),
                current_a=samples["Current (A)"].to_numpy(dtype=np.float64, copy=True),
                pre_pulse_voltage_v=np.asarray(pre_voltage, dtype=np.float64),
                pre_pulse_elapsed_time_s=np.asarray(pre_time, dtype=np.float64),
                context_elapsed_time_s=np.asarray(context_time, dtype=np.float64),
                context_voltage_v=np.asarray(context_voltage, dtype=np.float64),
                context_current_a=np.asarray(context_current, dtype=np.float64),
            )
        )
    cell = Cell(name=cell_id, kind="rpt", group=group, charge_pulses=pulses)
    _write_cache(cache_path, cell)
    return cell


def _write_cache(path: Path, cell: Cell) -> None:
    """Atomically save pulse data in a pickle-free NumPy archive."""
    arrays = {"count": np.asarray(len(cell.charge_pulses))}
    for index, pulse in enumerate(cell.charge_pulses):
        prefix = f"{index}/"
        arrays[prefix + "capacity_ah"] = np.asarray(pulse.capacity_ah)
        arrays[prefix + "soc"] = np.asarray(pulse.soc)
        arrays[prefix + "segment_key"] = np.asarray(pulse.segment_key)
        arrays[prefix + "elapsed_time_s"] = pulse.elapsed_time_s
        arrays[prefix + "voltage_v"] = pulse.voltage_v
        arrays[prefix + "current_a"] = pulse.current_a
        arrays[prefix + "pre_pulse_voltage_v"] = pulse.pre_pulse_voltage_v
        arrays[prefix + "pre_pulse_elapsed_time_s"] = pulse.pre_pulse_elapsed_time_s
        arrays[prefix + "context_elapsed_time_s"] = pulse.context_elapsed_time_s
        arrays[prefix + "context_voltage_v"] = pulse.context_voltage_v
        arrays[prefix + "context_current_a"] = pulse.context_current_a
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, suffix=".npz", delete=False
    ) as temp:
        temp_path = Path(temp.name)
        try:
            np.savez_compressed(temp, **arrays)
            temp.flush()
            os.replace(temp_path, path)
        finally:
            temp_path.unlink(missing_ok=True)


def _read_cache(path: Path, cell_id: str, group: str) -> Cell:
    """Restore a cached cell without permitting pickle execution."""
    pulses: list[RPTPulse] = []
    with np.load(path, allow_pickle=False) as archive:
        for index in range(int(archive["count"])):
            prefix = f"{index}/"
            segment = str(archive[prefix + "segment_key"].item())
            if segment not in ("slowpulse", "fastpulse", "ultrafastpulse"):
                raise ValueError(f"Invalid segment in cache {path}: {segment}")
            pulses.append(
                RPTPulse(
                    capacity_ah=float(archive[prefix + "capacity_ah"]),
                    soc=float(archive[prefix + "soc"]),
                    segment_key=cast(
                        Literal["slowpulse", "fastpulse", "ultrafastpulse"], segment
                    ),
                    elapsed_time_s=archive[prefix + "elapsed_time_s"],
                    voltage_v=archive[prefix + "voltage_v"],
                    current_a=archive[prefix + "current_a"],
                    pre_pulse_voltage_v=archive[prefix + "pre_pulse_voltage_v"],
                    pre_pulse_elapsed_time_s=archive[
                        prefix + "pre_pulse_elapsed_time_s"
                    ],
                    context_elapsed_time_s=archive[prefix + "context_elapsed_time_s"],
                    context_voltage_v=archive[prefix + "context_voltage_v"],
                    context_current_a=archive[prefix + "context_current_a"],
                )
            )
    return Cell(name=cell_id, kind="rpt", group=group, charge_pulses=pulses)


def _cell_group(data_dir: Path, cell_id: int) -> str:
    """Look up the cell's cycling group in the dataset parameters."""
    path = data_dir / "CyclingParameters.csv"
    with path.open(newline="", encoding="utf-8-sig") as source:
        matches = [
            row for row in csv.DictReader(source) if int(row["Cell ID"]) == cell_id
        ]
    if len(matches) != 1 or not matches[0]["Group Number"]:
        raise ValueError(f"Expected one cycling group for cell {cell_id} in {path}")
    return f"Group {matches[0]['Group Number']}"

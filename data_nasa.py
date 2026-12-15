"""Load every extracted NASA cell and cache decoded cycle measurements.

Call load_nasa() to iterate files in data/nasa, including repeated cell IDs
from separate experiment collections. Each file has collection README context.
Caches are stored in data/.cache and invalidated by source content changes.
"""

import os
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import Any, TypedDict, cast
from zipfile import BadZipFile

import numpy as np
from numpy.typing import NDArray

_NASA_DIR = Path(__file__).resolve().parent / "data" / "nasa"


class NASAData(TypedDict):
    """Measurements present in NASA charge, discharge, or impedance records.

    All keys are present. Unavailable arrays are empty and unavailable scalar
    values are NaN. Impedance measurements can contain complex values. Charge records
    contain measured voltage (V), current (A), temperature (C), charger
    current and voltage, and elapsed time (s). Discharge records replace the
    charger fields with load current and voltage and add capacity (Ah).
    Impedance records contain sense and battery currents (A), their ratio,
    battery and rectified impedance (ohms), and electrolyte and charge-transfer
    resistances (ohms). Available measurements vary by operation type.
    """

    measured_voltage_v: NDArray[np.float64]
    measured_current_a: NDArray[np.float64]
    measured_temperature_c: NDArray[np.float64]
    charger_current_a: NDArray[np.float64]
    charger_voltage_v: NDArray[np.float64]
    load_current_a: NDArray[np.float64]
    load_voltage_v: NDArray[np.float64]
    elapsed_time_s: NDArray[np.float64]
    capacity_ah: np.float64
    sense_current_a: NDArray[np.complex128]
    battery_current_a: NDArray[np.complex128]
    current_ratio: NDArray[np.complex128]
    battery_impedance_ohm: NDArray[np.complex128]
    rectified_impedance_ohm: NDArray[np.complex128]
    electrolyte_resistance_ohm: np.float64
    charge_transfer_resistance_ohm: np.float64


class NASACycle(TypedDict):
    """One NASA operation and its recorded measurements."""

    type: str
    ambient_temperature: float
    time: NDArray[np.float64]
    data: NASAData


class NASACollection(TypedDict):
    """Experiment group and its source description from NASA's README."""

    name: str
    readme: str
    description: str


@dataclass
class NASABatteryFile:
    """A NASA cell, its archive source, and its ordered cycles."""

    source: str
    cell: str
    cycles: list[NASACycle]
    collection: NASACollection


_SCALAR_FIELDS = {
    "capacity_ah",
    "electrolyte_resistance_ohm",
    "charge_transfer_resistance_ohm",
}
_CHARGE_START_CURRENT_A = 0.5
_DISCHARGE_START_CURRENT_A = -0.5
_CHARGE_END_CURRENT_A = 0.05


def _measurement(key: str, value: Any) -> NDArray[Any] | np.float64:
    """Normalize scalar measurements consistently for source and cached data."""
    array = np.asarray(value)
    if key not in _SCALAR_FIELDS:
        return array
    # Empty MATLAB scalar fields represent missing measurements.
    if array.size == 0:
        return np.float64(np.nan)
    if array.size != 1:
        raise ValueError(f"Expected scalar for {key}, found {array.size} values")
    return np.float64(array.reshape(-1)[0])


def _complete_measurements(
    measurements: dict[str, NDArray[Any] | np.float64],
) -> NASAData:
    """Fill fields absent from a particular operation with empty values."""
    data = NASAData(
        measured_voltage_v=np.empty(0, dtype=np.float64),
        measured_current_a=np.empty(0, dtype=np.float64),
        measured_temperature_c=np.empty(0, dtype=np.float64),
        charger_current_a=np.empty(0, dtype=np.float64),
        charger_voltage_v=np.empty(0, dtype=np.float64),
        load_current_a=np.empty(0, dtype=np.float64),
        load_voltage_v=np.empty(0, dtype=np.float64),
        elapsed_time_s=np.empty(0, dtype=np.float64),
        capacity_ah=np.float64(np.nan),
        sense_current_a=np.empty(0, dtype=np.complex128),
        battery_current_a=np.empty(0, dtype=np.complex128),
        current_ratio=np.empty(0, dtype=np.complex128),
        battery_impedance_ohm=np.empty(0, dtype=np.complex128),
        rectified_impedance_ohm=np.empty(0, dtype=np.complex128),
        electrolyte_resistance_ohm=np.float64(np.nan),
        charge_transfer_resistance_ohm=np.float64(np.nan),
    )
    # Known fields have been normalized by _measurement; retain unknown source fields too.
    result = dict(data)
    result.update(measurements)
    return cast(NASAData, cast(object, result))


def _decode_nasa(content: bytes, cell: str) -> list[NASACycle]:
    """Decode a MATLAB cell into arrays without discarding complex values."""
    from scipy.io import loadmat

    matlab = loadmat(BytesIO(content), simplify_cells=True)
    cycles: list[NASACycle] = []
    for cycle in matlab[cell]["cycle"]:
        names = {
            "Voltage_measured": "measured_voltage_v",
            "Current_measured": "measured_current_a",
            "Temperature_measured": "measured_temperature_c",
            "Current_charge": "charger_current_a",
            "Voltage_charge": "charger_voltage_v",
            "Current_load": "load_current_a",
            "Voltage_load": "load_voltage_v",
            "Time": "elapsed_time_s",
            "Capacity": "capacity_ah",
            "Sense_current": "sense_current_a",
            "Battery_current": "battery_current_a",
            "Current_ratio": "current_ratio",
            "Battery_impedance": "battery_impedance_ohm",
            "Rectified_Impedance": "rectified_impedance_ohm",
            "Re": "electrolyte_resistance_ohm",
            "Rct": "charge_transfer_resistance_ohm",
        }
        measurements = {
            names.get(key, key): _measurement(names.get(key, key), value)
            for key, value in cycle["data"].items()
        }
        cycles.append(
            NASACycle(
                type=str(cycle["type"]),
                ambient_temperature=float(cycle["ambient_temperature"]),
                time=np.asarray(cycle["time"]),
                data=_complete_measurements(measurements),
            )
        )
    return cycles


def _write_nasa_cache(path: Path, cycles: list[NASACycle]) -> None:
    """Atomically save cycle arrays without using pickle."""
    arrays: dict[str, NDArray[Any]] = {"count": np.asarray(len(cycles))}
    for index, cycle in enumerate(cycles):
        prefix = f"{index}/"
        arrays[prefix + "type"] = np.asarray(cycle["type"])
        arrays[prefix + "ambient_temperature"] = np.asarray(
            cycle["ambient_temperature"]
        )
        arrays[prefix + "time"] = cycle["time"]
        for key, value in cycle["data"].items():
            arrays[prefix + "data/" + key] = np.asarray(value)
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


def _read_nasa_cache(path: Path) -> list[NASACycle]:
    """Read cached cycle arrays without allowing pickle execution."""
    cycles: list[NASACycle] = []
    with np.load(path, allow_pickle=False) as archive:
        for index in range(int(archive["count"])):
            prefix = f"{index}/"
            data_prefix = prefix + "data/"
            measurements = {
                key.removeprefix(data_prefix): _measurement(
                    key.removeprefix(data_prefix), archive[key]
                )
                for key in archive.files
                if key.startswith(data_prefix)
            }
            cycles.append(
                NASACycle(
                    type=str(archive[prefix + "type"].item()),
                    ambient_temperature=float(archive[prefix + "ambient_temperature"]),
                    time=archive[prefix + "time"],
                    data=_complete_measurements(measurements),
                )
            )
    return cycles


def _trim_cycle(cycle: NASACycle) -> None:
    """Trim aligned measurements to the current-defined operating interval."""
    operation = cycle["type"]
    if operation not in ("charge", "discharge"):
        return
    data = cycle["data"]
    current_a = data["measured_current_a"]
    active = (
        current_a > _CHARGE_START_CURRENT_A
        if operation == "charge"
        else current_a < _DISCHARGE_START_CURRENT_A
    )
    starts = np.flatnonzero(active)
    if not starts.size:
        start, stop = 0, 0
    else:
        start = int(starts[0])
        stop = len(current_a)
        if operation == "discharge":
            ends = np.flatnonzero(~active[start:])
            if ends.size:
                stop = start + int(ends[0])
        else:
            # Include the first sample at the near-zero cutoff.
            ends = np.flatnonzero(current_a[start:] <= _CHARGE_END_CURRENT_A)
            if ends.size:
                stop = start + int(ends[0]) + 1
    fields = (
        "measured_voltage_v",
        "measured_current_a",
        "measured_temperature_c",
        "charger_current_a",
        "charger_voltage_v",
        "load_current_a",
        "load_voltage_v",
        "elapsed_time_s",
    )
    # Work on the mapping so every available time series gets the same slice.
    values = dict(data)
    for field in fields:
        series = values[field]
        if not isinstance(series, np.ndarray) or not series.size:
            continue
        if series.ndim != 1 or len(series) != len(current_a):
            raise ValueError(f"Mismatched {field} in {operation} record")
        values[field] = series[start:stop]
    cycle["data"] = cast(NASAData, cast(object, values))


def load_nasa(data_dir: Path = _NASA_DIR) -> Iterator[NASABatteryFile]:
    """Yield every extracted NASA MATLAB file, preserving collection provenance.

    The cache is keyed by the contents of each MATLAB file, so duplicate
    extractions reuse it while their distinct source paths remain visible.
    Charge starts above 0.5 A and ends at the first sample at or below 0.05 A.
    Discharge starts below -0.5 A and ends before current returns to -0.5 A.
    """
    data_dir = Path(data_dir)
    paths = sorted(data_dir.rglob("*.mat"))
    if not paths:
        raise FileNotFoundError(f"No NASA MATLAB files found in {data_dir}")
    for path in paths:
        cell = path.stem
        content = path.read_bytes()
        if content.startswith(b"version https://git-lfs.github.com/spec/v1\n"):
            raise ValueError(
                f"{path} is a Git LFS pointer, not MATLAB data. "
                "Run 'git lfs pull' to download the data files."
            )
        digest = sha256(content).hexdigest()
        cache_path = data_dir.parent / ".cache" / "nasa-v3" / f"{cell}-{digest}.npz"
        if cache_path.exists():
            try:
                cycles = _read_nasa_cache(cache_path)
            except (OSError, ValueError, KeyError, EOFError, BadZipFile):
                cycles = _decode_nasa(content, cell)
                _write_nasa_cache(cache_path, cycles)
        else:
            cycles = _decode_nasa(content, cell)
            _write_nasa_cache(cache_path, cycles)
        for cycle in cycles:
            _trim_cycle(cycle)
        yield NASABatteryFile(
            source=str(path),
            cell=cell,
            cycles=cycles,
            collection=_collection_for(path),
        )


def _collection_for(path: Path) -> NASACollection:
    """Find the source README describing this file's experiment group."""
    readmes = sorted(path.parent.glob("README*.txt"))
    matching = [
        readme for readme in readmes if path.name in readme.read_text(errors="replace")
    ]
    if len(matching) != 1:
        raise ValueError(
            f"Expected one experiment description for {path}, found {len(matching)}"
        )
    readme = matching[0]
    text = readme.read_text(errors="replace")
    description = text.partition("Data Description:")[2].partition("Files:")[0].strip()
    return NASACollection(
        name=path.parent.name, readme=str(readme), description=description
    )

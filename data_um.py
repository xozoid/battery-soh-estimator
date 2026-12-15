"""Load and cache University of Maryland A123 LiFePO4 test workbooks.

The OCV and DST/US06/FUDS archives include multiple cells and temperatures.
Each channel is returned as NumPy arrays. Caches are keyed by workbook
content and do not use pickle.
"""

import os
import re
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import Any, TypedDict, cast
from zipfile import BadZipFile, ZipFile

import numpy as np
import pandas as pd
from numpy.typing import NDArray

_DATA_DIR = Path(__file__).resolve().parent / "data"


class UMData(TypedDict):
    """Channel measurements; numerical fields use NaN for missing readings."""

    data_point: NDArray[np.float64]
    test_time_s: NDArray[np.float64]
    date_time: NDArray[np.datetime64]
    step_time_s: NDArray[np.float64]
    step_index: NDArray[np.float64]
    cycle_index: NDArray[np.float64]
    current_a: NDArray[np.float64]
    voltage_v: NDArray[np.float64]
    charge_capacity_ah: NDArray[np.float64]
    discharge_capacity_ah: NDArray[np.float64]
    charge_energy_wh: NDArray[np.float64]
    discharge_energy_wh: NDArray[np.float64]
    voltage_rate_v_per_s: NDArray[np.float64]
    internal_resistance_ohm: NDArray[np.float64]
    is_fc_data: NDArray[np.float64]
    ac_impedance_ohm: NDArray[np.float64]
    ac_phase_angle_deg: NDArray[np.float64]
    temperature_1_c: NDArray[np.float64]
    temperature_2_c: NDArray[np.float64]


class UMCollection(TypedDict):
    """Archive experiment type and nominal test temperature."""

    archive: str
    profile: str
    temperature_c: int


@dataclass
class UMBatteryFile:
    """A workbook with its source, test group, and measurement channels."""

    source: str
    cell: str
    collection: UMCollection
    channels: dict[str, UMData]


_COLUMNS = {
    "Data_Point": "data_point",
    "Test_Time(s)": "test_time_s",
    "Date_Time": "date_time",
    "Step_Time(s)": "step_time_s",
    "Step_Index": "step_index",
    "Cycle_Index": "cycle_index",
    "Current(A)": "current_a",
    "Voltage(V)": "voltage_v",
    "Charge_Capacity(Ah)": "charge_capacity_ah",
    "Discharge_Capacity(Ah)": "discharge_capacity_ah",
    "Charge_Energy(Wh)": "charge_energy_wh",
    "Discharge_Energy(Wh)": "discharge_energy_wh",
    "dV/dt(V/s)": "voltage_rate_v_per_s",
    "Internal_Resistance(Ohm)": "internal_resistance_ohm",
    "Is_FC_Data": "is_fc_data",
    "AC_Impedance(Ohm)": "ac_impedance_ohm",
    "ACI_Phase_Angle(Deg)": "ac_phase_angle_deg",
    "Temperature (C)_1": "temperature_1_c",
    "Temperature (C)_2": "temperature_2_c",
}


def _collection(path: Path) -> UMCollection:
    """Identify the profile and nominal temperature from the archive name."""
    match = re.fullmatch(
        r"A123_(?:OCV(-?\d+)-\d+|DST-US06-FUDS-(N?\d+))\.zip", path.name
    )
    if match is None:
        raise ValueError(f"Unrecognized Maryland archive: {path}")
    temp = match.group(1) or match.group(2)
    temperature_c = -int(temp[1:]) if temp.startswith("N") else int(temp)
    return UMCollection(
        archive=str(path),
        profile="OCV" if match.group(1) else "DST-US06-FUDS",
        temperature_c=temperature_c,
    )


def _decode(content: bytes) -> dict[str, UMData]:
    """Decode measurement channels from a workbook."""
    channels: dict[str, UMData] = {}
    with pd.ExcelFile(BytesIO(content)) as workbook:
        for name in workbook.sheet_names:
            if name.startswith("Channel_") and name != "Channel_Chart":
                frame = pd.read_excel(workbook, sheet_name=name)
                arrays: dict[str, NDArray[Any]] = {}
                for column in frame.columns:
                    key = _COLUMNS.get(str(column), str(column))
                    if key == "date_time":
                        arrays[key] = np.asarray(
                            pd.to_datetime(frame[column], errors="coerce"),
                            dtype="datetime64[ns]",
                        )
                    elif str(column) in _COLUMNS:
                        arrays[key] = np.asarray(
                            pd.to_numeric(frame[column], errors="coerce"),
                            dtype=np.float64,
                        )
                    else:
                        # Preserve unexpected columns as text rather than discard them.
                        arrays[key] = (
                            frame[column].fillna("").astype(str).to_numpy(dtype=str)
                        )
                channels[name] = cast(UMData, cast(object, arrays))
    if not channels:
        raise ValueError("Workbook contains no measurement channel")
    return channels


def _write_cache(path: Path, channels: dict[str, UMData]) -> None:
    """Write measurement channels atomically, without pickle."""
    arrays: dict[str, NDArray[Any]] = {}
    for name, data in channels.items():
        for key, value in data.items():
            arrays[f"channel/{name}/{key}"] = cast(NDArray[Any], value)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, suffix=".npz", delete=False
    ) as temp:
        temporary = Path(temp.name)
        try:
            np.savez_compressed(temp, **arrays)
            temp.flush()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def _read_cache(path: Path) -> dict[str, UMData]:
    """Read a cached workbook without allowing pickle."""
    channels_raw: dict[str, dict[str, NDArray[Any]]] = {}
    with np.load(path, allow_pickle=False) as archive:
        for key in archive.files:
            if key.startswith("channel/"):
                _, name, field = key.split("/", 2)
                channels_raw.setdefault(name, {})[field] = archive[key]
    if not channels_raw:
        raise ValueError("Cache contains no measurement channel")
    return {
        name: cast(UMData, cast(object, data)) for name, data in channels_raw.items()
    }


def load_um(data_dir: Path = _DATA_DIR) -> Iterator[UMBatteryFile]:
    """Yield every A123 workbook, including separate tests of the same cell."""
    paths = sorted(Path(data_dir).glob("A123_*.zip"))
    if not paths:
        raise FileNotFoundError(f"No Maryland A123 archives found in {data_dir}")
    for path in paths:
        collection = _collection(path)
        with ZipFile(path) as archive:
            for member in sorted(archive.namelist()):
                if not member.lower().endswith((".xls", ".xlsx")) or Path(
                    member
                ).name.startswith("~$"):
                    continue
                match = re.search(r"A1-\d+", Path(member).name)
                if match is None:
                    raise ValueError(f"No cell identifier in {member}")
                content = archive.read(member)
                digest = sha256(content).hexdigest()
                cache = Path(data_dir) / ".cache" / "um-v2" / f"{digest}.npz"
                if cache.exists():
                    try:
                        channels = _read_cache(cache)
                    except (OSError, ValueError, KeyError, EOFError, BadZipFile):
                        channels = _decode(content)
                        _write_cache(cache, channels)
                else:
                    channels = _decode(content)
                    _write_cache(cache, channels)
                yield UMBatteryFile(
                    source=f"{path}!{member}",
                    cell=match.group(),
                    collection=collection,
                    channels=channels,
                )

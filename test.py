"""Send UConn test-cell slow pulses to an STM32 and record SOH responses.

Each frame is ASCII: ^, 100 four-digit hexadecimal voltage values, 100 current
values, one SOC value, a two-digit XOR checksum, and ?. Voltage is relative to the mean of the five
preceding context readings, at 0.25 mV/LSB; current is at 0.1 mA/LSB and
SOC is at 0.5 percentage point/LSB.

The board acknowledges every complete 32-byte chunk with ``+``.
Input XOR covers the ASCII ^ and value digits. Response XOR covers the entire
ASCII response body, excluding its final $checksum and newline.
"""

import argparse
import csv
import json
import math
import re
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np
import serial
from tqdm import tqdm

from data_uconn import load_cell

TEST_CELLS = ("05", "58", "64", "13", "19", "21", "31", "34", "43", "45", "54")
NOMINAL_CAPACITY_AH = 1.2
SERIAL_CHUNK_BYTES = 32


class Sample(NamedTuple):
    """One slow-pulse trace and its reference SOH."""

    cell: str
    pulse: int
    soc: float
    voltage_mv: np.ndarray
    current_a: np.ndarray
    actual_soh: float


class Response(NamedTuple):
    """One inference result and the board's timing and RAM measurements."""

    estimate: float | None
    processing_us: int
    scalars_us: int
    curves_us: int
    normalize_us: int
    inference_us: int | None
    stack_peak_bytes: int | None
    ram_peak_bytes: int | None
    stack_capped: bool | None
    scalars_stack_bytes: int | None
    curves_stack_bytes: int | None
    normalize_stack_bytes: int | None
    inference_stack_bytes: int | None
    scalars_stack_extra_bytes: int | None
    curves_stack_extra_bytes: int | None
    normalize_stack_extra_bytes: int | None
    inference_stack_extra_bytes: int | None
    error: str
    raw: str


def load_samples(data_dir: Path, cell_names=TEST_CELLS):
    """Yield slow charge pulses resampled evenly over their recorded duration."""
    for name in cell_names:
        cell = load_cell(name, data_dir)
        pulses = [p for p in cell.charge_pulses if p.segment_key == "slowpulse"]
        if not pulses:
            raise ValueError(f"Cell {name}: no slow charge pulses")
        for number, pulse in enumerate(pulses, 1):
            context = pulse.context_voltage_v
            voltage = pulse.voltage_v
            current = pulse.current_a
            elapsed = (
                pulse.elapsed_time_s - pulse.elapsed_time_s[0]
                if len(pulse.elapsed_time_s)
                else np.array([])
            )
            prefix = f"Cell {name} pulse {number}"
            if len(context) < 5 or not np.all(np.isfinite(context)):
                raise ValueError(f"{prefix}: fewer than five finite context readings")
            if (
                len(elapsed) < 2
                or len(voltage) != len(elapsed)
                or len(current) != len(elapsed)
            ):
                raise ValueError(
                    f"{prefix}: missing or mismatched time-series readings"
                )
            if not all(
                np.all(np.isfinite(values)) for values in (voltage, current, elapsed)
            ):
                raise ValueError(f"{prefix}: non-finite time-series readings")
            if np.any(np.diff(elapsed) < 0):
                raise ValueError(f"{prefix}: time decreases")
            if not math.isfinite(pulse.soc) or not 0 <= pulse.soc <= 100:
                raise ValueError(f"{prefix}: invalid SOC")
            if not math.isfinite(pulse.capacity_ah) or pulse.capacity_ah <= 0:
                raise ValueError(f"{prefix}: invalid reference capacity")
            relative_mv = (voltage - np.mean(context[-5:])) * 1000
            sample_times = np.arange(100, dtype=float)
            if elapsed[-1] < 99:
                raise ValueError(f"{prefix}: pulse is shorter than 99 seconds")
            sampled_mv = np.interp(sample_times, elapsed, relative_mv)
            sampled_current = np.interp(sample_times, elapsed, current)
            yield Sample(
                name,
                number,
                pulse.soc,
                sampled_mv,
                sampled_current,
                pulse.capacity_ah / NOMINAL_CAPACITY_AH,
            )


def xor_checksum(data: bytes) -> int:
    """XOR all bytes in a wire-format message body."""
    value = 0
    for byte in data:
        value ^= byte
    return value


def encode_frame(sample: Sample) -> bytes:
    """Encode voltage, current, and SOC as fixed-width ASCII hexadecimal."""
    if sample.voltage_mv.shape != (100,) or sample.current_a.shape != (100,):
        raise ValueError(
            f"Invalid trace length for cell {sample.cell} pulse {sample.pulse}"
        )
    values = np.concatenate(
        (sample.voltage_mv / 0.25, sample.current_a / 0.0001, [sample.soc / 0.5])
    )
    if not np.all(np.isfinite(values)):
        raise ValueError(f"Invalid values for cell {sample.cell} pulse {sample.pulse}")
    quantized = np.rint(values)
    if np.any((quantized < 0) | (quantized > 65535)):
        raise ValueError(
            f"Values out of 16-bit range for cell {sample.cell} pulse {sample.pulse}"
        )
    body = ("^" + "".join(f"{int(value):04X}" for value in quantized)).encode("ascii")
    return body + f"{xor_checksum(body):02X}?".encode("ascii")


def read_response(port, timeout_s: float) -> Response:
    """Decode an SOH or error response and the board's measurements."""
    deadline_s = time.monotonic() + timeout_s
    payload = bytearray()
    while time.monotonic() < deadline_s:
        byte = port.read(1)
        if not byte:
            continue
        if byte == b"\n":
            wire_response = bytes(payload).removesuffix(b"\r")
            body, separator, checksum = wire_response.rpartition(b"$")
            if not separator or re.fullmatch(rb"[0-9a-fA-F]{2}", checksum) is None:
                raise ValueError(f"Missing response checksum: {wire_response!r}")
            if xor_checksum(body) != int(checksum, 16):
                raise ValueError(f"Response checksum mismatch: {wire_response!r}")
            response = body.decode("ascii")
            match = re.fullmatch(
                r"([0-9a-fA-F]{4}|ERR:[^$]+)\$(\d+)\$(\d+)\$(\d+)\$(\d+)\$(\d+|-)\$(\d+|-)\$(\d+|-)\$([01-])\$(\d+|-)\$(\d+|-)\$(\d+|-)\$(\d+|-)\$(\d+|-)\$(\d+|-)\$(\d+|-)\$(\d+|-)",
                response,
            )
            if match is None:
                raise ValueError(f"Invalid SOH response: {response!r}")
            (
                value,
                total,
                scalars,
                curves,
                normalize,
                inference,
                stack,
                ram,
                capped,
                scalar_stack,
                curve_stack,
                normalize_stack,
                inference_stack,
                scalar_extra,
                curve_extra,
                normalize_extra,
                inference_extra,
            ) = match.groups()
            if (stack == "-") != (ram == "-") or (stack == "-") != (capped == "-"):
                raise ValueError(f"Incomplete RAM measurement: {response!r}")
            error = value[4:] if value.startswith("ERR:") else ""
            return Response(
                None if error else int(value, 16) / 32768,
                int(total),
                int(scalars),
                int(curves),
                int(normalize),
                None if inference == "-" else int(inference),
                None if stack == "-" else int(stack),
                None if ram == "-" else int(ram),
                None if capped == "-" else capped == "1",
                None if scalar_stack == "-" else int(scalar_stack),
                None if curve_stack == "-" else int(curve_stack),
                None if normalize_stack == "-" else int(normalize_stack),
                None if inference_stack == "-" else int(inference_stack),
                None if scalar_extra == "-" else int(scalar_extra),
                None if curve_extra == "-" else int(curve_extra),
                None if normalize_extra == "-" else int(normalize_extra),
                None if inference_extra == "-" else int(inference_extra),
                error,
                wire_response.decode("ascii"),
            )
        payload.extend(byte)
        if len(payload) > 256:
            raise ValueError("SOH response exceeds 256 bytes")
    raise TimeoutError(
        f"Timed out waiting for an SOH response; received {bytes(payload)!r}"
    )


def send_frame(port, frame: bytes, timeout_s: float) -> Response:
    """Send a frame in acknowledged chunks and read its response."""
    for start in range(0, len(frame), SERIAL_CHUNK_BYTES):
        chunk = frame[start : start + SERIAL_CHUNK_BYTES]
        if port.write(chunk) != len(chunk):
            raise OSError(f"Incomplete serial write at byte {start}")
        if start + len(chunk) == len(frame):
            break
        deadline = time.monotonic() + timeout_s
        while True:
            ack = port.read(1)
            if ack == b"+":
                break
            if ack:
                raise ValueError(
                    f"Unexpected serial acknowledgment {ack!r} at byte {start}"
                )
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Timed out waiting for acknowledgment at byte {start + len(chunk)}"
                )
    response = read_response(port, timeout_s)
    if response.error == "invalid frame":
        raise ValueError("Board rejected an incomplete or invalid frame")
    return response


def main() -> None:
    """Stream the test cells and write response records to a CSV file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--port", required=True, help="serial port, for example /dev/ttyACM0"
    )
    parser.add_argument("--baud", type=int, default=115200, help="serial baud rate")
    parser.add_argument(
        "--timeout", type=float, default=5.0, help="response timeout in seconds"
    )
    parser.add_argument(
        "--data-dir", type=Path, default=Path(__file__).resolve().parent / "data/uconn"
    )
    parser.add_argument("--output", type=Path, default=Path("uconn_soh.csv"))
    parser.add_argument(
        "--metadata",
        type=Path,
        help="selected model metadata containing held-out test_cells",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=3,
        help="retries after a serial transport failure (default: 3)",
    )
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be finite and positive")
    if args.retries < 0:
        parser.error("--retries must be nonnegative")

    cell_names = TEST_CELLS
    if args.metadata:
        metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
        cell_names = metadata["test_cells"]
        if not cell_names or len(set(cell_names)) != len(cell_names):
            parser.error("metadata must contain unique held-out test cells")
    samples = list(load_samples(args.data_dir, cell_names))

    with (
        serial.Serial(args.port, args.baud, timeout=min(args.timeout, 0.1)) as port,
        args.output.open("x", newline="") as file,
    ):
        writer = csv.writer(file)
        writer.writerow(
            (
                "cell",
                "pulse",
                "soc",
                "actual_soh",
                "estimated_soh",
                "processing_us",
                "scalars_us",
                "curves_us",
                "normalize_us",
                "inference_us",
                "stack_peak_bytes",
                "ram_peak_bytes",
                "stack_capped",
                "scalars_stack_bytes",
                "curves_stack_bytes",
                "normalize_stack_bytes",
                "inference_stack_bytes",
                "scalars_stack_extra_bytes",
                "curves_stack_extra_bytes",
                "normalize_stack_extra_bytes",
                "inference_stack_extra_bytes",
                "error",
                "response",
            )
        )
        for sample in tqdm(samples, desc="Pulses", unit="pulse"):
            frame = encode_frame(sample)
            response = None
            for attempt in range(args.retries + 1):
                try:
                    if attempt:
                        port.reset_input_buffer()
                    response = send_frame(port, frame, args.timeout)
                    break
                except (
                    TimeoutError,
                    ValueError,
                    OSError,
                    serial.SerialException,
                ) as exc:
                    if attempt == args.retries:
                        writer.writerow(
                            [sample.cell, sample.pulse, sample.soc, sample.actual_soh]
                            + [""] * 17
                            + [f"serial transfer failed: {exc}", ""]
                        )
                        file.flush()
                        raise RuntimeError(
                            f"Serial transfer failed for cell {sample.cell} pulse {sample.pulse} "
                            f"after {attempt + 1} attempts: {exc}"
                        ) from exc
                    tqdm.write(
                        f"Retrying cell {sample.cell} pulse {sample.pulse}: {exc}"
                    )
            if response is None:
                raise TimeoutError(
                    f"Cell {sample.cell} pulse {sample.pulse} failed after {args.retries} retries"
                )
            writer.writerow(
                (
                    sample.cell,
                    sample.pulse,
                    sample.soc,
                    sample.actual_soh,
                    response.estimate,
                    response.processing_us,
                    response.scalars_us,
                    response.curves_us,
                    response.normalize_us,
                    response.inference_us,
                    response.stack_peak_bytes,
                    response.ram_peak_bytes,
                    response.stack_capped,
                    response.scalars_stack_bytes,
                    response.curves_stack_bytes,
                    response.normalize_stack_bytes,
                    response.inference_stack_bytes,
                    response.scalars_stack_extra_bytes,
                    response.curves_stack_extra_bytes,
                    response.normalize_stack_extra_bytes,
                    response.inference_stack_extra_bytes,
                    response.error,
                    response.raw,
                )
            )
            file.flush()
            if response.error or response.estimate is None:
                raise RuntimeError(
                    f"STM32 prediction failed for cell {sample.cell} pulse {sample.pulse}: {response.error or 'missing prediction'}"
                )
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()

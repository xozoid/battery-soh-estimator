"""Analyze a run-identified STM32 log against saved desktop FP32 weights."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data_uconn_training import FEATURE_NAMES, fit_segment_float32
from test import load_samples

WAVEFORM_FEATURES = tuple(f"ΔV at {second} s (mV)" for second in range(100)) + (
    "SOC (%)",
)


def feature_vector(sample, metadata):
    """Reconstruct the selected model's quantized pulse inputs."""
    voltage = np.rint(sample.voltage_mv / 0.25).astype(np.uint16)
    current = np.rint(sample.current_a / 0.0001).astype(np.uint16)
    soc = np.float32(np.rint(sample.soc / 0.5) * 0.5)
    names = metadata["input_features"]
    if names == list(WAVEFORM_FEATURES):
        return np.append(voltage.astype(np.float32) * np.float32(0.25), soc)
    feature_names = [*FEATURE_NAMES, "SOC (%)"]
    fixed_names = [name for name in feature_names if not name.startswith("tau_")]
    normalized_names = names
    if normalized_names not in (feature_names, fixed_names):
        raise ValueError("Unsupported feature ordering")
    v = voltage.astype(np.int64)
    i = current.astype(np.int64)
    di = np.diff(i)
    steps = np.argsort(-np.abs(di), kind="stable")[:2]
    if np.any(di[steps] == 0):
        raise ValueError("Missing current steps")
    steps.sort()
    start, end = (int(x + 1) for x in steps)
    candidates = metadata["curve_fit_tau_candidates_s"]
    fits = []
    for segment, legacy, left, right, linear in (
        ("low", "0-30", 0, start, True),
        ("high", "30-40", start, end, True),
        ("rest", "40-100", end, 100, False),
    ):
        tau = np.asarray(
            candidates.get(segment, candidates.get(legacy)), dtype=np.float32
        )
        fits.extend(fit_segment_float32(voltage, left, right, tau, linear=linear))
    resistance = (
        np.diff(v)[steps].astype(np.float32)
        * np.float32(250000)
        / (di[steps].astype(np.float32) * np.float32(100))
    )
    weights = np.full(100, 2, dtype=np.int64)
    weights[[0, -1]] = 1
    mean = np.float32((int(weights @ v) * 250 + 99) // 198) / np.float32(1000)
    energy = np.float32((int(weights @ (v * i)) + 40) // 80) / np.float32(1000)
    final = np.float32(
        (int(v[94] + v[99] + 2 * v[95:99].sum()) * 250 + 5) // 10
    ) / np.float32(1000)
    result = np.asarray(
        [*resistance, mean, energy, final, *fits, soc], dtype=np.float32
    )
    if normalized_names == fixed_names:
        result = result[
            [
                index
                for index, name in enumerate(feature_names)
                if not name.startswith("tau_")
            ]
        ]
    if not np.all(np.isfinite(result)):
        raise ValueError("Non-finite reconstructed features")
    return result


def metrics(rows):
    """Return SOH error metrics for successful predictions."""
    actual = np.asarray([float(row["actual_soh"]) for row in rows])
    predicted = np.asarray([float(row["estimated_soh"]) for row in rows])
    error = predicted - actual
    return {
        "n": len(rows),
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "mape_percent": float(100 * np.mean(np.abs(error / actual))),
    }


def analyze(log, metadata_path, output):
    """Create per-record, grouped, and timing results from a board log."""
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    architecture = json.loads(
        metadata_path.with_name(metadata["model"] + ".architecture.json").read_text(
            encoding="utf-8"
        )
    )
    layers = [
        layer
        for layer in architecture["config"]["layers"]
        if layer["class_name"] == "Dense"
    ]
    with np.load(
        metadata_path.with_name(metadata["model"] + ".weights.npz"), allow_pickle=False
    ) as archive:
        weights = [archive[f"arr_{i}"].copy() for i in range(len(archive.files))]
    samples = {
        (sample.cell, sample.pulse): sample
        for sample in load_samples(
            Path(__file__).resolve().parent / "data/uconn", metadata["test_cells"]
        )
    }
    with log.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f"No records in {log}")
    groups = defaultdict(list)
    soc_groups = defaultdict(list)
    enriched = []
    failures = []
    for row in rows:
        key = (row["cell"], int(row["pulse"]))
        if key not in samples or row["error"] or not row["estimated_soh"]:
            failures.append(
                {
                    "cell": key[0],
                    "pulse": key[1],
                    "reason": row["error"] or "missing sample or prediction",
                }
            )
            continue
        sample = samples[key]
        if (
            abs(sample.actual_soh - float(row["actual_soh"])) > 1e-6
            or abs(sample.soc - float(row["soc"])) > 1e-6
        ):
            raise ValueError(f"Reference mismatch for {key}")
        try:
            features = feature_vector(sample, metadata)
        except ValueError as exc:
            failures.append({"cell": key[0], "pulse": key[1], "reason": str(exc)})
            continue
        x = (features - np.asarray(metadata["input_mean"], np.float32)) / np.asarray(
            metadata["input_std"], np.float32
        )
        for index, layer in enumerate(layers):
            x = x @ weights[index * 2] + weights[index * 2 + 1]
            activation = layer["config"]["activation"]
            if activation == "tanh":
                x = np.tanh(x)
            elif activation == "relu":
                x = np.maximum(x, 0)
            elif activation != "linear":
                raise ValueError(f"Unsupported activation {activation}")
        desktop = float(x[0])
        stm = float(row["estimated_soh"])
        enriched.append(
            {
                **row,
                "desktop_fp32": desktop,
                "absolute_error": abs(stm - float(row["actual_soh"])),
                "absolute_discrepancy": abs(stm - desktop),
                **{
                    f"feature_{index:03d}": float(value)
                    for index, value in enumerate(features)
                },
            }
        )
        groups[row["cell"]].append(row)
        soc_groups[row["soc"]].append(row)
    if not enriched:
        raise ValueError("No successful predictions")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=enriched[0].keys())
        writer.writeheader()
        writer.writerows(enriched)
    cell = {name: metrics(group) for name, group in sorted(groups.items())}
    soc = {
        name: metrics(group)
        for name, group in sorted(soc_groups.items(), key=lambda x: float(x[0]))
    }
    times = np.asarray([float(row["processing_us"]) for row in enriched])
    discrepancies = np.asarray([row["absolute_discrepancy"] for row in enriched])
    summary = {
        "records": len(rows),
        "successful": len(enriched),
        "failures": failures,
        "macro": {
            key: float(np.mean([value[key] for value in cell.values()]))
            for key in ("mae", "rmse", "mape_percent")
        },
        "per_cell": cell,
        "per_soc": soc,
        "latency_us": {
            "mean": float(np.mean(times)),
            "median": float(np.median(times)),
            "p95": float(np.percentile(times, 95)),
            "p99": float(np.percentile(times, 99)),
            "max": float(np.max(times)),
        },
        "stage_mean_us": {
            key: float(np.mean([float(row[key]) for row in enriched if row[key] != ""]))
            for key in ("scalars_us", "curves_us", "normalize_us", "inference_us")
        },
        "throughput_pulses_per_s": float(1e6 / np.mean(times)),
        "ram_peak_bytes": max(
            int(row["ram_peak_bytes"]) for row in enriched if row["ram_peak_bytes"]
        ),
        "ram_capacity_bytes": 327680,
        "stack_peak_bytes": max(
            int(row["stack_peak_bytes"]) for row in enriched if row["stack_peak_bytes"]
        ),
        "stack_capped": any(row["stack_capped"].lower() == "true" for row in enriched),
        "discrepancy_mean": float(np.mean(discrepancies)),
        "discrepancy_max": float(np.max(discrepancies)),
        "parameters": sum(value.size for value in weights),
        "fp32_parameter_bytes": sum(value.size for value in weights) * 4,
    }
    (output / "metrics.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    with (output / "group_metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["group", "name", "n", "mae", "rmse", "mape_percent"])
        for kind, values in (("cell", cell), ("soc", soc)):
            for name, value in values.items():
                writer.writerow(
                    [
                        kind,
                        name,
                        value["n"],
                        value["mae"],
                        value["rmse"],
                        value["mape_percent"],
                    ]
                )
    return summary, enriched


def plot_accuracy(rows, output):
    """Plot held-out accuracy, errors, and latency from the recorded rows."""
    actual = np.asarray([float(row["actual_soh"]) for row in rows])
    prediction = np.asarray([float(row["estimated_soh"]) for row in rows])
    soc = np.asarray([float(row["soc"]) for row in rows])
    error = prediction - actual
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.2), constrained_layout=True)
    scatter = axes[0, 0].scatter(actual, prediction, c=soc, s=5, alpha=0.5)
    limits = [min(actual.min(), prediction.min()), max(actual.max(), prediction.max())]
    axes[0, 0].plot(limits, limits, "k--", linewidth=0.8)
    axes[0, 0].set(xlabel="Actual SOH", ylabel="STM32 SOH")
    fig.colorbar(scatter, ax=axes[0, 0], label="SOC (%)")
    axes[0, 1].scatter(actual, error, s=5, alpha=0.4)
    axes[0, 1].axhline(0, color="black", linewidth=0.7)
    axes[0, 1].set(xlabel="Actual SOH", ylabel="Prediction error")
    ordered = np.sort(np.abs(error))
    axes[1, 0].plot(ordered, np.arange(1, len(ordered) + 1) / len(ordered))
    axes[1, 0].set(xlabel="Absolute SOH error", ylabel="Empirical CDF")
    axes[1, 1].hist([float(row["processing_us"]) for row in rows], bins=30)
    axes[1, 1].set(xlabel="Processing latency (µs)", ylabel="Pulse count")
    for ax in axes.flat:
        ax.grid(alpha=0.2)
    for suffix in ("pdf", "png"):
        fig.savefig(output.with_suffix("." + suffix), dpi=180)
    plt.close(fig)

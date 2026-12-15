"""Export an explicit selected UConn model and preprocessing for STM32."""

import argparse
import csv
import json
import math
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
SEGMENTS = ("low", "high", "rest")
INPUT_FEATURES = (
    "R₀ at high step (mΩ)",
    "R₀ at rest step (mΩ)",
    "Mean ΔV (mV)",
    "Integral |ΔV·I| (mJ)",
    "Final 5 s mean ΔV (mV)",
    "b_low",
    "m_low",
    "a_low",
    "b_high",
    "m_high",
    "a_high",
    "b_rest",
    "a_rest",
    "SOC (%)",
)


def latest_model(summary: Path) -> tuple[str, str, str]:
    """Return the last model row, ignoring baseline and non-data rows."""
    latest = None
    with summary.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or not {"run_id", "soc_percent", "model"} <= set(
            reader.fieldnames
        ):
            raise ValueError(f"Missing model columns in {summary}")
        for row in reader:
            run, soc, model = (
                row.get("run_id"),
                row.get("soc_percent"),
                row.get("model"),
            )
            if not run or not soc or not model or model == "mean_training_soh":
                continue
            if (
                not re.fullmatch(r"[a-fA-F0-9]{32}", run)
                or not re.fullmatch(r"(?:all|\d+(?:\.\d+)?)", soc)
                or not re.fullmatch(r"[A-Za-z0-9_]+", model)
            ):
                continue
            latest = (run, soc, model)
    if latest is None:
        raise ValueError(f"No model rows in {summary}")
    return latest


def export(
    summary: Path, models_dir: Path, output: Path, run_id: str | None = None
) -> None:
    """Write preprocessing, dense weights, and inference for the selected model."""
    if run_id is None:
        run, soc, model = latest_model(summary)
    else:
        if not re.fullmatch(r"[a-fA-F0-9]{32}", run_id):
            raise ValueError("Invalid run ID")
        selections = list((models_dir / run_id).glob("soc_*/selected.json"))
        if len(selections) != 1:
            raise ValueError("Run must contain exactly one selected SOC model")
        selection = json.loads(selections[0].read_text(encoding="utf-8"))
        run, soc, model = run_id, selections[0].parent.name[4:], selection["model"]
        with summary.open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        if not any(
            row.get("run_id") == run
            and row.get("model") == model
            and row.get("soc_percent") == soc
            and row.get("split") == "Test"
            for row in rows
        ):
            raise ValueError("Selected model has no completed test summary")
    metadata_path = models_dir / run / f"soc_{soc}" / f"{model}.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if (
        str(metadata.get("run_id")),
        str(metadata.get("soc_percent")),
        str(metadata.get("model")),
    ) != (run, soc, model):
        raise ValueError(f"Model metadata does not match {metadata_path}")
    candidates = metadata["curve_fit_tau_candidates_s"]
    lines = [
        "#pragma once",
        "",
        f"// Run: {run}; SOC: {soc}; model: {model}",
        "// Curve-fit tau candidates in seconds.",
    ]
    for segment in SEGMENTS:
        values = candidates[segment]
        if (
            not isinstance(values, list)
            or len(values) != 1
            or any(
                isinstance(v, bool)
                or not isinstance(v, (int, float))
                or not math.isfinite(v)
                or v <= 0
                for v in values
            )
        ):
            raise ValueError(
                f"Expected one positive finite fixed tau for {segment} in {metadata_path}"
            )
        numbers = ", ".join(f"{value:.9e}f" for value in values)
        lines.append(
            f"static constexpr float tau_candidates_{segment}[1] = {{{numbers}}};"
        )
    metadata_features = metadata.get("input_features")
    if metadata_features != list(INPUT_FEATURES):
        raise ValueError(f"Unexpected model input features in {metadata_path}")
    lines.append(
        f"\nstatic constexpr unsigned SOH_INPUT_COUNT = {len(INPUT_FEATURES)};"
    )
    for key, name in (("input_mean", "soh_input_mean"), ("input_std", "soh_input_std")):
        values = metadata[key]
        if (
            not isinstance(values, list)
            or len(values) != len(INPUT_FEATURES)
            or any(
                isinstance(v, bool)
                or not isinstance(v, (int, float))
                or not math.isfinite(v)
                or (key == "input_std" and v <= 0)
                for v in values
            )
        ):
            raise ValueError(f"Invalid {key} in {metadata_path}")
        numbers = ", ".join(f"{value:.9e}f" for value in values)
        lines.append(f"static constexpr float {name}[SOH_INPUT_COUNT] = {{{numbers}}};")
    architecture_path = metadata_path.with_name(f"{model}.architecture.json")
    weights_path = metadata_path.with_name(f"{model}.weights.npz")
    architecture = json.loads(architecture_path.read_text(encoding="utf-8"))
    if architecture.get("class_name") != "Sequential":
        raise ValueError(f"Only sequential models are supported: {architecture_path}")
    layers = architecture["config"]["layers"]
    if layers and layers[0].get("class_name") == "InputLayer":
        layers = layers[1:]
    if not layers or any(layer.get("class_name") != "Dense" for layer in layers):
        raise ValueError(f"Only dense layers are supported: {architecture_path}")
    with np.load(weights_path, allow_pickle=False) as archive:
        if set(archive.files) != {f"arr_{i}" for i in range(2 * len(layers))}:
            raise ValueError(f"Unexpected weight arrays in {weights_path}")
        weights = [archive[f"arr_{i}"].copy() for i in range(2 * len(layers))]
    widths = [len(INPUT_FEATURES)]
    activations = []
    for index, layer in enumerate(layers):
        config = layer["config"]
        units = config["units"]
        activation = config["activation"]
        if (
            not isinstance(units, int)
            or units <= 0
            or not config.get("use_bias")
            or activation not in ("relu", "tanh", "linear")
        ):
            raise ValueError(f"Unsupported dense layer in {architecture_path}")
        kernel, bias = weights[2 * index : 2 * index + 2]
        if (
            kernel.shape != (widths[-1], units)
            or bias.shape != (units,)
            or not np.isfinite(kernel).all()
            or not np.isfinite(bias).all()
        ):
            raise ValueError(
                f"Invalid dense weights for layer {index} in {weights_path}"
            )
        for name, array in (
            (f"soh_weights_{index}", kernel),
            (f"soh_bias_{index}", bias),
        ):
            numbers = ", ".join(f"{float(value):.9e}f" for value in array.flat)
            lines.append(f"static constexpr float {name}[] = {{{numbers}}};")
        widths.append(units)
        activations.append(activation)
    if widths[-1] != 1 or activations[-1] != "linear":
        raise ValueError(f"Model must have a single linear output: {architecture_path}")
    lines += [
        "",
        "// Input is already normalized using soh_input_mean and soh_input_std.",
        "static __attribute__((noinline)) float soh_predict(const float *input) {",
        f"  float a[{max(widths)}], b[{max(widths)}];",
        "  for (unsigned i = 0; i < SOH_INPUT_COUNT; ++i) a[i] = input[i];",
    ]
    for index, (n_in, n_out, activation) in enumerate(
        zip(widths, widths[1:], activations)
    ):
        lines += [
            f"  for (unsigned j = 0; j < {n_out}; ++j) {{",
            f"    float value = soh_bias_{index}[j];",
            f"    for (unsigned k = 0; k < {n_in}; ++k) value += a[k] * soh_weights_{index}[k * {n_out} + j];",
        ]
        if activation == "relu":
            lines.append("    if (value < 0.0f) value = 0.0f;")
        elif activation == "tanh":
            lines.append("    value = tanhf(value);")
        lines += [
            "    b[j] = value;",
            "  }",
            f"  for (unsigned j = 0; j < {n_out}; ++j) a[j] = b[j];",
        ]
    lines += ["  return a[0];", "}"]
    lines.insert(1, "#include <math.h>")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Exported {model} (run {run}, SOC {soc}) to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary", type=Path, default=ROOT / "results/uconn_fixed_tau_summary.csv"
    )
    parser.add_argument(
        "--models-dir", type=Path, default=ROOT / "results/uconn_fixed_tau_models"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "stm32/src/soh_model.h")
    parser.add_argument(
        "--run-id",
        default="aabdfab21b7a4e50b1f1848b13df45fb",
        help="completed training run ID (defaults to the fixed-tau primary model)",
    )
    args = parser.parse_args()
    export(args.summary, args.models_dir, args.output, args.run_id)


if __name__ == "__main__":
    main()

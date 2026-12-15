"""Train a dense SOH model on UConn slow charge-pulse voltage traces.

Each example uses SOC, five pulse scalars, and eight curve coefficients fitted
with training-set mean time constants. SOH is reference-discharge capacity divided by the
nominal 1.2 Ah. Cells are split by cycling group, and feature scaling is fitted
on training cells only.
"""

import argparse
import csv
import json
import os
from collections.abc import Callable
from importlib import import_module
from pathlib import Path
from time import perf_counter
from typing import NamedTuple
from uuid import uuid4

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import keras
import numpy as np
import tensorflow as tf
from numpy.typing import NDArray

from data_uconn import load_cell
from data_uconn_training import (
    FEATURE_NAMES as PULSE_FEATURE_NAMES,
)
from data_uconn_training import (
    MIN_PRE_PULSE_SAMPLES,
    NOMINAL_CAPACITY_AH,
    PRE_PULSE_BASELINE_SAMPLES,
    CellExamples,
    examples_for_cell,
    load_training_data,
)

SEED = 42
INITIALIZATION_SEEDS = tuple(range(SEED, SEED + 10))
ARCHITECTURES = ("dense_5x32_tanh", "dense_5x8_tanh")
HYPERPARAMETERS = {"learning_rate": 0.001, "batch_size": 32, "weight_decay": 0.0001}
FEATURE_INDICES = tuple(
    i for i, name in enumerate(PULSE_FEATURE_NAMES) if not name.startswith("tau_")
)
FEATURE_NAMES = (*(PULSE_FEATURE_NAMES[i] for i in FEATURE_INDICES), "SOC (%)")
_DATA_DIR = Path(__file__).resolve().parent / "data/uconn"


def split_cells(groups: dict[str, str]) -> tuple[list[str], list[str], list[str]]:
    """Hold out one test and one validation cell per group reproducibly."""
    grouped: dict[str, list[str]] = {}
    for name, group in groups.items():
        grouped.setdefault(group, []).append(name)
    if not grouped:
        raise ValueError("No cells available for splitting")
    rng = np.random.default_rng(SEED)
    train: list[str] = []
    val: list[str] = []
    test: list[str] = []
    for group, names in sorted(grouped.items()):
        if len(names) < 3:
            raise ValueError(f"{group} requires at least three cells for the split")
        shuffled = rng.permutation(sorted(names)).tolist()
        test.append(shuffled[0])
        val.append(shuffled[1])
        train.extend(shuffled[2:])
    return train, val, test


def combine(cells: dict[str, CellExamples], names: list[str]) -> CellExamples:
    """Combine examples from the selected cells."""
    return CellExamples(
        np.concatenate([cells[name].x for name in names]),
        np.concatenate([cells[name].y for name in names]),
        np.concatenate([cells[name].soc for name in names]),
    )


def training_mean_taus(
    cells: dict[str, CellExamples], names: list[str]
) -> dict[str, float]:
    """Average previously selected tau values over training pulses only."""
    values = np.concatenate([cells[name].x for name in names])
    return {
        segment: float(
            np.float32(
                np.mean(
                    values[:, PULSE_FEATURE_NAMES.index("tau_" + segment)],
                    dtype=np.float64,
                )
            )
        )
        for segment in ("low", "high", "rest")
    }


def preprocess(
    x: NDArray[np.float32],
    offset: NDArray[np.float32],
    scale: NDArray[np.float32],
) -> NDArray[np.float32]:
    """Standardize each scalar using statistics from training cells."""
    return (x - offset) / scale


def model_inputs(
    data: CellExamples, offset: NDArray[np.float32], scale: NDArray[np.float32]
) -> NDArray[np.float32]:
    """Return standardized pulse features and SOC."""
    x = np.column_stack((data.x[:, FEATURE_INDICES], data.soc)).astype(np.float32)
    return preprocess(x, offset, scale)


class Metrics(NamedTuple):
    """Per-cell SOH error metrics; MAPE is expressed as a percentage."""

    mae: float
    rmse: float
    mape: float


def calculate_metrics(
    y: NDArray[np.float32], prediction: NDArray[np.float32]
) -> Metrics:
    """Calculate errors across one cell's traces."""
    if y.size == 0 or y.shape != prediction.shape or np.any(y <= 0):
        raise ValueError(
            "Metrics require matching nonempty predictions and positive SOH"
        )
    error = prediction.astype(np.float64) - y.astype(np.float64)
    return Metrics(
        mae=float(np.mean(np.abs(error))),
        rmse=float(np.sqrt(np.mean(error**2))),
        mape=float(100 * np.mean(np.abs(error) / y)),
    )


def mean_metrics(values: list[Metrics]) -> Metrics:
    """Average each metric across cells, assigning equal weight to each cell."""
    if not values:
        raise ValueError("Cannot summarize metrics without cells")
    return Metrics(
        mae=float(np.mean([value.mae for value in values])),
        rmse=float(np.mean([value.rmse for value in values])),
        mape=float(np.mean([value.mape for value in values])),
    )


def report(name: str, metrics: Metrics) -> None:
    """Print SOH error metrics."""
    print(
        f"{name}: MAE={metrics.mae:.4f} RMSE={metrics.rmse:.4f} MAPE={metrics.mape:.2f}%"
    )


def plot_predictions(
    cell: str,
    soc: str,
    data: CellExamples,
    predictions: dict[str, NDArray[np.float32]],
    baseline_soh: float,
    normalized_inputs: NDArray[np.float32],
    output_dir: Path = Path("plots/uconn"),
) -> None:
    """Save held-out SOH predictions and every model input."""
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    records = np.arange(1, len(data.y) + 1)
    if normalized_inputs.shape != (len(data.y), len(FEATURE_NAMES)):
        raise ValueError(
            f"Unexpected model input shape for cell {cell}: {normalized_inputs.shape}"
        )
    fig, (ax, scalar_ax) = plt.subplots(
        2,
        1,
        figsize=(10, 9),
        sharex=True,
        constrained_layout=True,
        height_ratios=(2, 1),
    )
    ax.plot(records, data.y, label="Actual SOH", color="black", linewidth=2)
    for name, prediction in predictions.items():
        ax.plot(records, prediction, label=name, alpha=0.8)
    ax.axhline(baseline_soh, label="Mean training SOH", linestyle="--")
    ax.set_ylabel("State of health")
    ax.set_title(f"UConn {cell}: held-out slow charge pulses, SOC {soc}")
    ax.grid(True, alpha=0.3)
    ax.legend()
    for index, label in enumerate(FEATURE_NAMES):
        scalar_ax.plot(records, normalized_inputs[:, index], label=label)
    scalar_ax.set_xlabel("Slow charge pulse record (chronological)")
    scalar_ax.set_ylabel("Standardized value")
    scalar_ax.set_title("Scalar, curve-fit, and SOC model inputs")
    scalar_ax.grid(True, alpha=0.3)
    scalar_ax.legend(fontsize="small", ncol=2)
    output = output_dir / f"{cell}_soc_{soc}_soh_predictions.png"
    fig.savefig(output, dpi=150)
    plt.close(fig)
    print(f"Saved {output}")


def main() -> None:
    """Train on one cell split and report validation and test errors."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=_DATA_DIR)
    parser.add_argument(
        "--summary-csv",
        type=Path,
        default=Path("results/uconn_fixed_tau_summary.csv"),
        help="append summary rows to this CSV (default: results/uconn_fixed_tau_summary.csv)",
    )
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        default=Path("results/uconn_fixed_tau_models"),
        help="directory for saved models, scalers, and loss curves",
    )
    args = parser.parse_args()

    keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)
    cells, groups = load_training_data(args.data_dir)
    train_names, val_names, test_names = split_cells(groups)
    fixed_taus = training_mean_taus(cells, train_names)
    print(f"Training-pulse mean selected taus (s): {fixed_taus}", flush=True)
    for name in cells:
        original = cells[name]
        fixed = examples_for_cell(load_cell(name, args.data_dir), fixed_taus)
        if not np.array_equal(original.y, fixed.y) or not np.array_equal(
            original.soc, fixed.soc
        ):
            raise ValueError(
                f"Fixed-tau preprocessing changed accepted pulses for cell {name}"
            )
        cells[name] = fixed
    for split, members in (
        ("Train", train_names),
        ("Validation", val_names),
        ("Test", test_names),
    ):
        print(
            f"{split} cells ({len(members)}): "
            + ", ".join(f"{name} ({groups[name]})" for name in members),
            flush=True,
        )

    summary_file = SummaryCSV(args.summary_csv)
    print(f"Saving summary rows to {summary_file.path} (run {summary_file.run_id})")
    summary = train_soc(
        "all",
        cells,
        train_names,
        val_names,
        test_names,
        summary_file,
        args.artifact_dir,
        fixed_taus,
    )
    print_summary(summary)


class SummaryRow(NamedTuple):
    """Equal-cell evaluation for an SOC selection, model, and data split."""

    soc: str
    model: str
    split: str
    metrics: Metrics
    training_time_s: float | None


class SummaryCSV:
    """Append and sync each summary row, preserving prior runs."""

    columns = (
        "run_id",
        "soc_percent",
        "model",
        "split",
        "mae",
        "rmse",
        "mape_percent",
        "training_time_s",
    )

    def __init__(self, path: Path) -> None:
        self.path = path
        self.run_id = uuid4().hex
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a+", newline="", encoding="utf-8") as file:
            file.seek(0)
            header = next(csv.reader(file), None)
            if header is None:
                csv.writer(file).writerow(self.columns)
                file.flush()
                os.fsync(file.fileno())
            elif header != list(self.columns):
                raise ValueError(f"Unexpected summary CSV header in {path}")

    def append(self, row: SummaryRow) -> None:
        """Persist one row before proceeding with the next result."""
        with self.path.open("a", newline="", encoding="utf-8") as file:
            csv.writer(file).writerow(
                (
                    self.run_id,
                    row.soc,
                    row.model,
                    row.split,
                    row.metrics.mae,
                    row.metrics.rmse,
                    row.metrics.mape,
                    row.training_time_s,
                )
            )
            file.flush()
            os.fsync(file.fileno())


def print_summary(rows: list[SummaryRow]) -> None:
    """Print the per-cell mean metrics for every model and SOC."""
    headers = ("SOC", "Model", "Split", "MAE", "RMSE", "MAPE", "Train time (s)")
    values = [
        (
            row.soc,
            row.model,
            row.split,
            f"{row.metrics.mae:.4f}",
            f"{row.metrics.rmse:.4f}",
            f"{row.metrics.mape:.2f}%",
            f"{row.training_time_s:.2f}" if row.training_time_s is not None else "—",
        )
        for row in rows
    ]
    widths = [max(len(value) for value in col) for col in zip(headers, *values)]
    print("\nSummary (equal weight per cell)")
    print("  ".join(value.ljust(width) for value, width in zip(headers, widths)))
    print("  ".join("-" * width for width in widths))
    try:
        colorama = import_module("colorama")
    except ModuleNotFoundError as exc:
        if exc.name != "colorama":
            raise
        green, reset = "\033[32m", "\033[0m"
    else:
        colorama.just_fix_windows_console()
        green, reset = colorama.Fore.GREEN, colorama.Style.RESET_ALL
    best: dict[tuple[str, str, int], float] = {}
    for row in rows:
        for column, score in enumerate((*row.metrics, row.training_time_s), start=3):
            if score is None or not np.isfinite(score):
                continue
            key = (row.soc, row.split, column)
            best[key] = min(best.get(key, score), score)
    for row, formatted in zip(rows, values):
        fields = []
        scores = (*row.metrics, row.training_time_s)
        for index, (value, width) in enumerate(zip(formatted, widths)):
            padded = value.ljust(width)
            if (
                index >= 3
                and scores[index - 3] is not None
                and best.get((row.soc, row.split, index)) == scores[index - 3]
            ):
                padded = f"{green}{padded}{reset}"
            fields.append(padded)
        print("  ".join(fields))


def save_model(model: keras.Model, directory: Path, name: str) -> None:
    """Save a Keras architecture and pickle-free NumPy weights for inference."""
    (directory / f"{name}.architecture.json").write_text(model.to_json() + "\n")
    np.savez_compressed(directory / f"{name}.weights.npz", *model.get_weights())


def load_saved_model(directory: Path, name: str) -> keras.Model:
    """Restore a saved architecture and weights without retraining."""
    model = keras.models.model_from_json(
        (directory / f"{name}.architecture.json").read_text()
    )
    with np.load(directory / f"{name}.weights.npz", allow_pickle=False) as weights:
        arrays = [weights[f"arr_{index}"] for index in range(len(weights.files))]
    model.set_weights(arrays)
    return model


class ValidationMacroMAE(keras.callbacks.Callback):
    """Log validation MAE with equal weight per cell for epoch selection."""

    def __init__(
        self,
        validation_cells: list[CellExamples],
        offset: NDArray[np.float32],
        scale: NDArray[np.float32],
    ) -> None:
        super().__init__()
        self.validation_cells = validation_cells
        self.offset = offset
        self.scale = scale

    def on_epoch_end(self, epoch: int, logs: dict[str, float] | None = None) -> None:
        if logs is None or self.model is None:
            raise RuntimeError("Validation callback requires model and epoch logs")
        model = self.model
        scores = []
        for data in self.validation_cells:
            predictions = (
                np.asarray(
                    model(
                        model_inputs(data, self.offset, self.scale),
                        training=False,
                    )
                )
                .reshape(-1)
                .astype(np.float32)
            )
            scores.append(calculate_metrics(data.y, predictions).mae)
        logs["val_macro_mae"] = float(np.mean(scores))


class ReduceLearningRateOnPlateau(keras.callbacks.Callback):
    """Reduce learning rate after validation macro MAE stops improving.

    Read the TensorFlow variable directly to support Keras with NumPy 1.x.
    The threshold matches Keras ReduceLROnPlateau's default min_delta.
    """

    def __init__(
        self, factor: float = 0.5, patience: int = 10, min_delta: float = 1e-4
    ) -> None:
        super().__init__()
        self.factor = factor
        self.patience = patience
        self.min_delta = min_delta
        self.best = float("inf")
        self.wait = 0

    def on_train_begin(self, logs: dict[str, float] | None = None) -> None:
        self.best = float("inf")
        self.wait = 0

    def on_epoch_end(self, epoch: int, logs: dict[str, float] | None = None) -> None:
        if self.model is None or logs is None or "val_macro_mae" not in logs:
            raise ValueError("Learning-rate scheduler requires validation macro MAE")
        current = logs["val_macro_mae"]
        learning_rate = self.model.optimizer.learning_rate
        logs["learning_rate"] = float(learning_rate.numpy())
        if current < self.best - self.min_delta:
            self.best = current
            self.wait = 0
        else:
            self.wait += 1
            if self.wait >= self.patience:
                learning_rate.assign(float(learning_rate.numpy()) * self.factor)
                self.wait = 0


def plot_loss_curves(
    history: dict[str, list[float]],
    path: Path,
    model_name: str,
    soc: str,
    baseline_mse: float,
) -> None:
    """Plot losses and mark the epoch chosen by validation macro MAE."""
    import matplotlib.pyplot as plt

    loss = np.asarray(history["loss"], dtype=float)
    val_loss = np.asarray(history["val_loss"], dtype=float)
    macro = np.asarray(history["val_macro_mae"], dtype=float)
    epochs = np.arange(1, len(loss) + 1)
    best = int(np.argmin(macro))
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    ax.plot(epochs, loss, label="Training MSE")
    ax.plot(epochs, val_loss, label="Validation MSE")
    ax.axhline(
        baseline_mse, color="gray", linestyle=":", label="Training mean baseline MSE"
    )
    ax.axvline(
        best + 1, color="black", linestyle="--", label="Best validation macro MAE"
    )
    ax.set(
        xlabel="Epoch", ylabel="Mean squared error", title=f"{model_name}, SOC {soc}"
    )
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    if not np.all(np.isfinite(loss)) or not np.all(np.isfinite(val_loss)):
        assessment = "non-finite loss indicates an optimization problem"
    elif len(loss) > 1 and val_loss[-1] > 1.2 * np.min(val_loss) and loss[-1] < loss[0]:
        assessment = (
            "validation loss rose while training loss fell: possible overfitting"
        )
    elif loss[best] >= 0.9 * baseline_mse:
        assessment = "training MSE remains near the mean baseline: possible underfitting or optimization trouble"
    else:
        assessment = "no clear failure from these simple loss checks"
    print(
        f"Saved {path}; best validation macro MAE at epoch {best + 1}. "
        f"MSE at that epoch: train={loss[best]:.6g}, validation={val_loss[best]:.6g}; "
        f"{assessment}. Inspect the curves for context."
    )


def train_soc(
    soc: str,
    cells: dict[str, CellExamples],
    train_names: list[str],
    val_names: list[str],
    test_names: list[str],
    summary_file: SummaryCSV,
    artifact_dir: Path,
    fixed_taus: dict[str, float],
) -> list[SummaryRow]:
    """Train and evaluate models and baseline across all SOC groups."""
    train, val, test = (
        combine(cells, group) for group in (train_names, val_names, test_names)
    )
    if not all(len(data.y) for data in (train, val, test)):
        raise ValueError(f"SOC {soc} has an empty train, validation, or test split")
    print(f"\nSOC {soc}", flush=True)
    raw_train_x = np.column_stack((train.x[:, FEATURE_INDICES], train.soc)).astype(
        np.float32
    )
    mean = raw_train_x.mean(axis=0)
    std = raw_train_x.std(axis=0)
    std[std == 0] = 1
    train_x, val_x = (model_inputs(data, mean, std) for data in (train, val))
    baseline_soh = float(train.y.mean())
    model_factories: dict[str, Callable[[], keras.Model]] = {
        "dense_8": lambda: keras.Sequential(
            [
                keras.layers.Input(shape=(len(FEATURE_NAMES),)),
                keras.layers.Dense(8, activation="relu"),
                keras.layers.Dense(1),
            ]
        ),
        "dense_5x8": lambda: keras.Sequential(
            [
                keras.layers.Input(shape=(len(FEATURE_NAMES),)),
                keras.layers.Dense(8, activation="relu"),
                keras.layers.Dense(8, activation="relu"),
                keras.layers.Dense(8, activation="relu"),
                keras.layers.Dense(8, activation="relu"),
                keras.layers.Dense(8, activation="relu"),
                keras.layers.Dense(1),
            ]
        ),
        "dense_16": lambda: keras.Sequential(
            [
                keras.layers.Input(shape=(len(FEATURE_NAMES),)),
                keras.layers.Dense(16, activation="relu"),
                keras.layers.Dense(1),
            ]
        ),
        "dense_2x16": lambda: keras.Sequential(
            [
                keras.layers.Input(shape=(len(FEATURE_NAMES),)),
                keras.layers.Dense(16, activation="relu"),
                keras.layers.Dense(16, activation="relu"),
                keras.layers.Dense(1),
            ]
        ),
        "dense_32": lambda: keras.Sequential(
            [
                keras.layers.Input(shape=(len(FEATURE_NAMES),)),
                keras.layers.Dense(32, activation="relu"),
                keras.layers.Dense(1),
            ]
        ),
        "dense_3x32": lambda: keras.Sequential(
            [
                keras.layers.Input(shape=(len(FEATURE_NAMES),)),
                keras.layers.Dense(32, activation="relu"),
                keras.layers.Dense(32, activation="relu"),
                keras.layers.Dense(32, activation="relu"),
                keras.layers.Dense(1),
            ]
        ),
        "dense_5x32": lambda: keras.Sequential(
            [
                keras.layers.Input(shape=(len(FEATURE_NAMES),)),
                keras.layers.Dense(32, activation="relu"),
                keras.layers.Dense(32, activation="relu"),
                keras.layers.Dense(32, activation="relu"),
                keras.layers.Dense(32, activation="relu"),
                keras.layers.Dense(32, activation="relu"),
                keras.layers.Dense(1),
            ]
        ),
        "dense_8_tanh": lambda: keras.Sequential(
            [
                keras.layers.Input(shape=(len(FEATURE_NAMES),)),
                keras.layers.Dense(8, activation="tanh"),
                keras.layers.Dense(1),
            ]
        ),
        "dense_5x8_tanh": lambda: keras.Sequential(
            [
                keras.layers.Input(shape=(len(FEATURE_NAMES),)),
                keras.layers.Dense(8, activation="tanh"),
                keras.layers.Dense(8, activation="tanh"),
                keras.layers.Dense(8, activation="tanh"),
                keras.layers.Dense(8, activation="tanh"),
                keras.layers.Dense(8, activation="tanh"),
                keras.layers.Dense(1),
            ]
        ),
        "dense_16_tanh": lambda: keras.Sequential(
            [
                keras.layers.Input(shape=(len(FEATURE_NAMES),)),
                keras.layers.Dense(16, activation="tanh"),
                keras.layers.Dense(1),
            ]
        ),
        "dense_2x16_tanh": lambda: keras.Sequential(
            [
                keras.layers.Input(shape=(len(FEATURE_NAMES),)),
                keras.layers.Dense(16, activation="tanh"),
                keras.layers.Dense(16, activation="tanh"),
                keras.layers.Dense(1),
            ]
        ),
        "dense_32_tanh": lambda: keras.Sequential(
            [
                keras.layers.Input(shape=(len(FEATURE_NAMES),)),
                keras.layers.Dense(32, activation="tanh"),
                keras.layers.Dense(1),
            ]
        ),
        "dense_3x32_tanh": lambda: keras.Sequential(
            [
                keras.layers.Input(shape=(len(FEATURE_NAMES),)),
                keras.layers.Dense(32, activation="tanh"),
                keras.layers.Dense(32, activation="tanh"),
                keras.layers.Dense(32, activation="tanh"),
                keras.layers.Dense(1),
            ]
        ),
        "dense_5x32_tanh": lambda: keras.Sequential(
            [
                keras.layers.Input(shape=(len(FEATURE_NAMES),)),
                keras.layers.Dense(32, activation="tanh"),
                keras.layers.Dense(32, activation="tanh"),
                keras.layers.Dense(32, activation="tanh"),
                keras.layers.Dense(32, activation="tanh"),
                keras.layers.Dense(32, activation="tanh"),
                keras.layers.Dense(1),
            ]
        ),
    }
    print(f"Mean training SOH baseline: {baseline_soh:.4f}")
    summary: list[SummaryRow] = []
    soc_dir = artifact_dir / summary_file.run_id / f"soc_{soc}"
    soc_dir.mkdir(parents=True, exist_ok=True)
    validation_cells = [cells[name] for name in val_names]
    if any(not len(data.y) for data in validation_cells):
        raise ValueError(f"A validation cell has no traces at SOC {soc}")
    if any(not len(cells[name].y) for name in test_names):
        raise ValueError(f"A test cell has no traces at SOC {soc}")

    def evaluate(
        model_name: str,
        model: keras.Model | None,
        duration: float | None,
        split: str,
        names: list[str],
    ) -> tuple[Metrics, dict[str, NDArray[np.float32]]]:
        scores: list[Metrics] = []
        predictions: dict[str, NDArray[np.float32]] = {}
        for name in names:
            data = cells[name]
            if model is None:
                prediction = np.full_like(data.y, baseline_soh)
            else:
                prediction = (
                    np.asarray(
                        model(
                            model_inputs(data, mean, std),
                            training=False,
                        )
                    )
                    .reshape(-1)
                    .astype(np.float32)
                )
            predictions[name] = prediction
            score = calculate_metrics(data.y, prediction)
            scores.append(score)
            report(f"{split} cell {name} {model_name}", score)
        average = mean_metrics(scores)
        row = SummaryRow(soc, model_name, split, average, duration)
        summary_file.append(row)
        summary.append(row)
        report(f"{split} mean across {len(names)} cells, {model_name}", average)
        return average, predictions

    evaluate("mean_training_soh", None, None, "Validation", val_names)
    validation_scores: dict[str, float] = {}
    training_times: dict[str, float] = {}
    selected_seeds: dict[str, int] = {}
    models: dict[str, keras.Model] = {}
    for model_name, build_model in model_factories.items():
        if model_name not in ARCHITECTURES:
            continue
        best_score = float("inf")
        best_model = None
        best_history: dict[str, list[float]] = {}
        best_seed = SEED
        attempts = []
        duration = 0.0
        for attempt, seed in enumerate(INITIALIZATION_SEEDS):
            keras.utils.set_random_seed(seed)
            candidate = build_model()
            output_layer = candidate.layers[-1]
            if (
                not isinstance(output_layer, keras.layers.Dense)
                or output_layer.bias is None
            ):
                raise ValueError(f"{model_name} must end with a biased dense output")
            output_layer.bias.assign(np.full((1,), baseline_soh, dtype=np.float32))
            candidate.compile(
                optimizer=keras.optimizers.Adam(
                    learning_rate=HYPERPARAMETERS["learning_rate"],
                    weight_decay=HYPERPARAMETERS["weight_decay"],
                ),
                loss="mse",
                metrics=["mae"],
            )
            callbacks = [
                ValidationMacroMAE(validation_cells, mean, std),
                keras.callbacks.EarlyStopping(
                    monitor="val_macro_mae",
                    mode="min",
                    patience=30,
                    restore_best_weights=True,
                ),
                ReduceLearningRateOnPlateau(factor=0.5, patience=10),
            ]
            start = perf_counter()
            history = candidate.fit(
                train_x,
                train.y,
                validation_data=(val_x, val.y),
                epochs=500,
                batch_size=HYPERPARAMETERS["batch_size"],
                callbacks=callbacks,
                verbose=0,
            )
            elapsed_s = perf_counter() - start
            duration += elapsed_s
            candidate_history = {
                key: [float(value) for value in values]
                for key, values in history.history.items()
            }
            score = min(candidate_history["val_macro_mae"])
            attempts.append(
                {
                    "seed": seed,
                    "validation_macro_mae": score,
                    "training_time_s": elapsed_s,
                }
            )
            print(
                f"{model_name} initialization {attempt + 1}/{len(INITIALIZATION_SEEDS)} seed={seed}: validation MAE={score:.6f}",
                flush=True,
            )
            if np.isfinite(score) and score < best_score:
                best_score = score
                best_model = candidate
                best_history = candidate_history
                best_seed = seed
        if best_model is None:
            raise ValueError(f"{model_name} produced no finite validation scores")
        model = best_model
        models[model_name] = model
        selected_seeds[model_name] = best_seed
        training_times[model_name] = duration
        save_model(model, soc_dir, model_name)
        history_data = best_history
        best_epoch = int(np.argmin(history_data["val_macro_mae"])) + 1
        metadata = {
            "run_id": summary_file.run_id,
            "soc_percent": soc,
            "soc_groups_percent": sorted(
                {float(value) for data in cells.values() for value in data.soc}
            ),
            "model": model_name,
            "input_features": list(FEATURE_NAMES),
            "input_mean": mean.tolist(),
            "input_std": std.tolist(),
            "soc_input": True,
            "sampling": "1 Hz at seconds 0 through 99, quantized to serial input resolution",
            "voltage_baseline": "mean of the last preceding context samples",
            "scalar_voltage_baseline": "mean of the last preceding context samples",
            "power_integral": "time integral of absolute voltage change times current, mJ",
            "final_voltage": "time-weighted mean voltage change from seconds 94 to 99, mV",
            "esr_steps": "high and rest transitions: two largest absolute current steps in the 1 Hz trace, in time order",
            "voltage_baseline_samples": PRE_PULSE_BASELINE_SAMPLES,
            "minimum_pre_pulse_samples": MIN_PRE_PULSE_SAMPLES,
            "curve_fit": "low and high: b + m*t + A*(1-exp(-t/tau)); rest: b + A*exp(-t/tau); boundaries are the detected current steps",
            "curve_fit_tau_candidates_s": {
                segment: [value] for segment, value in fixed_taus.items()
            },
            "fixed_tau_method": "Mean selected five-candidate tau across training pulses only; coefficients refit at that mean.",
            "fixed_tau_training_pulses": len(train.y),
            "nominal_capacity_ah": NOMINAL_CAPACITY_AH,
            "seed": best_seed,
            "hyperparameters": HYPERPARAMETERS,
            "initializations": attempts,
            "train_cells": train_names,
            "validation_cells": val_names,
            "test_cells": test_names,
            "best_epoch": best_epoch,
            "best_validation_macro_mae": min(history_data["val_macro_mae"]),
            "training_time_s": duration,
            "history": history_data,
        }
        (soc_dir / f"{model_name}.json").write_text(
            json.dumps(metadata, indent=2) + "\n"
        )
        plot_loss_curves(
            history_data,
            soc_dir / f"{model_name}_loss.png",
            model_name,
            soc,
            float(np.mean((train.y - baseline_soh) ** 2)),
        )
        validation, _ = evaluate(model_name, model, duration, "Validation", val_names)
        validation_scores[model_name] = validation.mae

    selected_name = min(validation_scores, key=validation_scores.__getitem__)
    print(
        f"SOC {soc} selected {selected_name} using validation macro MAE {validation_scores[selected_name]:.4f}"
    )
    (soc_dir / "selected.json").write_text(
        json.dumps(
            {
                "model": selected_name,
                "seed": selected_seeds[selected_name],
                "hyperparameters": HYPERPARAMETERS,
                "validation_macro_mae": validation_scores[selected_name],
                "architecture_file": f"{selected_name}.architecture.json",
                "weights_file": f"{selected_name}.weights.npz",
                "metadata_file": f"{selected_name}.json",
            },
            indent=2,
        )
        + "\n"
    )
    evaluate("mean_training_soh", None, None, "Test", test_names)
    _, test_predictions = evaluate(
        selected_name,
        models[selected_name],
        training_times[selected_name],
        "Test",
        test_names,
    )
    for name in test_names:
        data = cells[name]
        plot_predictions(
            name,
            soc,
            data,
            {selected_name: test_predictions[name]},
            baseline_soh,
            model_inputs(data, mean, std),
            output_dir=soc_dir / "test_plots",
        )
    return summary


if __name__ == "__main__":
    main()

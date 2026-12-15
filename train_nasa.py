"""Train and evaluate baseline models on NASA battery discharge data."""

import os
import warnings
from pathlib import Path
from typing import NamedTuple

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")

import numpy as np
import tensorflow as tf
from numpy.typing import NDArray

from data_nasa import NASACycle, load_nasa


class Dataset(NamedTuple):
    """Training and held-out cell features and SOH targets."""

    train_x: NDArray[np.float32]
    train_y: NDArray[np.float32]
    test_x: NDArray[np.float32]
    test_y: NDArray[np.float32]


def discharge_features(
    cycle: NASACycle,
    cycle_number: int,
    window_s: float,
    cell: str,
    window_start_s: float = 0,
) -> dict[str, float] | None:
    """Extract features from a complete early discharge window, if valid."""
    data = cycle["data"]
    time_s = np.asarray(data["elapsed_time_s"]).reshape(-1)
    voltage_v = np.asarray(data["measured_voltage_v"]).reshape(-1)
    current_a = np.asarray(data["measured_current_a"]).reshape(-1)
    temperature_c = np.asarray(data["measured_temperature_c"]).reshape(-1)
    if not (len(time_s) == len(voltage_v) == len(current_a) == len(temperature_c)):
        raise ValueError(f"Mismatched measurements for {cell}")
    if (
        len(time_s) < 2
        or not np.all(np.isfinite(time_s))
        or np.any(np.diff(time_s) <= 0)
    ):
        return None
    start_s = time_s[0] + window_start_s
    end_s = start_s + window_s
    mask = (time_s >= start_s) & (time_s <= end_s)
    if time_s[-1] < end_s or mask.sum() < 2:
        return None
    charge_mask = time_s < end_s
    charge_time_s = np.append(time_s[charge_mask], end_s)
    charge_current_a = np.append(
        current_a[charge_mask], np.interp(end_s, time_s, current_a)
    )
    if not np.all(np.isfinite(charge_current_a)):
        return None
    charge_c = -float(np.trapz(charge_current_a, charge_time_s))
    time_s, voltage_v, current_a, temperature_c = (
        array[mask] for array in (time_s, voltage_v, current_a, temperature_c)
    )
    if not all(
        np.all(np.isfinite(array)) for array in (voltage_v, current_a, temperature_c)
    ):
        return None
    return {
        "Mean voltage": float(voltage_v.mean()),
        # "Mean current": float(current_a.mean()),
        "Mean temperature": float(temperature_c.mean() + 273.15),
        "Voltage change": float(voltage_v[-1] - voltage_v[0]),
        "Discharge charge (C)": charge_c,
        # "Current change": float(current_a[-1] - current_a[0]),
        "Temperature change": float(temperature_c[-1] - temperature_c[0]),
        # "Charge change": float(np.trapz(current_a, time_s)),
        "Cycle number": float(cycle_number),
    }


class CellData(NamedTuple):
    """Features and SOH targets for one cell."""

    x: NDArray[np.float32]
    y: NDArray[np.float32]
    cycle_numbers: NDArray[np.float32]
    feature_names: tuple[str, ...]
    window_starts_s: NDArray[np.float32]


def load_cells(
    data_dir: Path,
    window_s: float,
    window_start_s: float = 0,
    stride_s: float = 15,
    stride_cap: int = 4,
) -> dict[str, CellData]:
    """Extract discharge examples separately for each cell."""
    cells: dict[str, CellData] = {}
    feature_names: tuple[str, ...] | None = None
    for battery in load_nasa(data_dir):
        if battery.cell in cells:
            raise ValueError(f"Duplicate cell ID: {battery.cell}")
        discharges = [cycle for cycle in battery.cycles if cycle["type"] == "discharge"]
        if not discharges:
            raise ValueError(f"No discharge records for {battery.cell}")
        nominal_ah = float(discharges[0]["data"]["capacity_ah"])
        if not np.isfinite(nominal_ah) or nominal_ah <= 0:
            raise ValueError(f"Invalid first capacity for {battery.cell}")
        x, y, cycle_numbers, window_starts_s = [], [], [], []
        for cycle_number, cycle in enumerate(discharges, start=1):
            capacity_ah = float(cycle["data"]["capacity_ah"])
            for offset in range(stride_cap):
                sample_start_s = window_start_s + offset * stride_s
                features = discharge_features(
                    cycle, cycle_number, window_s, battery.cell, sample_start_s
                )
                if features is None or not np.isfinite(capacity_ah):
                    continue
                names = tuple(features)
                if feature_names is None:
                    feature_names = names
                elif names != feature_names:
                    raise ValueError(f"Inconsistent feature names for {battery.cell}")
                x.append(list(features.values()))
                y.append(capacity_ah / nominal_ah)
                cycle_numbers.append(cycle_number)
                window_starts_s.append(sample_start_s)
        if not x:
            raise ValueError(f"No valid discharge examples for {battery.cell}")
        assert feature_names is not None
        cells[battery.cell] = CellData(
            np.asarray(x, dtype=np.float32),
            np.asarray(y, dtype=np.float32),
            np.asarray(cycle_numbers, dtype=np.float32),
            feature_names,
            np.asarray(window_starts_s, dtype=np.float32),
        )
    if len(cells) < 2:
        raise ValueError("Leave-one-cell-out validation requires at least two cells")
    return cells


def make_fold(cells: dict[str, CellData], test_cell: str) -> Dataset:
    """Hold out one cell and fit feature scaling on the remaining cells."""
    train_cells = [cell for name, cell in cells.items() if name != test_cell]
    train_x = np.concatenate([cell.x for cell in train_cells])
    train_y = np.concatenate([cell.y for cell in train_cells])
    test = cells[test_cell]
    mean = train_x.mean(axis=0)
    std = train_x.std(axis=0)
    std[std == 0] = 1
    return Dataset((train_x - mean) / std, train_y, (test.x - mean) / std, test.y)


class FoldMetrics(NamedTuple):
    """Error metrics and predictions for one held-out cell."""

    mae: float
    rmse: float
    predictions: NDArray[np.float64]
    model: tf.keras.Model | None = None


class BestModel(NamedTuple):
    """Selected architecture, training data, and cross-validation result."""

    name: str
    model: tf.keras.Model
    cells: dict[str, CellData]
    held_out: str
    window_s: int
    window_start_s: int
    score: float


def train_models(
    models: dict[str, tf.keras.Model], cells: dict[str, CellData]
) -> dict[str, dict[str, FoldMetrics]]:
    """Evaluate fresh model instances on every held-out cell and average folds."""
    results: dict[str, dict[str, FoldMetrics]] = {}
    for name, template in models.items():
        results[name] = {}
        for test_cell in cells:
            dataset = make_fold(cells, test_cell)
            # A fresh model and optimizer prevent weights leaking between folds.
            tf.keras.utils.set_random_seed(42)
            model = tf.keras.models.clone_model(template)
            model.compile(
                optimizer="adam",
                loss="mse",
                steps_per_execution=128,
                metrics=["mae", tf.keras.metrics.RootMeanSquaredError(name="rmse")],
            )
            model.fit(
                dataset.train_x, dataset.train_y, epochs=50, batch_size=32, verbose=0
            )
            predictions = (
                model(dataset.test_x, training=False)
                .numpy()
                .reshape(-1)
                .astype(np.float64)
            )
            error = predictions - dataset.test_y
            scores = FoldMetrics(
                float(np.mean(np.abs(error))),
                float(np.sqrt(np.mean(error**2))),
                predictions,
                model,
            )
            results[name][test_cell] = scores
            print(
                f"{name} held out {test_cell}: MAE={scores.mae:.4f}, RMSE={scores.rmse:.4f}"
            )
    return results


def evaluate_baselines(cells: dict[str, CellData]) -> dict[str, dict[str, FoldMetrics]]:
    """Evaluate simple predictors using the same held-out folds as the networks."""
    scores: dict[str, dict[str, FoldMetrics]] = {
        "constant_soh": {},
        "mean_training_soh": {},
        "cycle_count_regression": {},
    }
    for test_cell, cell in cells.items():
        dataset = make_fold(cells, test_cell)
        train_cycle = np.concatenate(
            [c.cycle_numbers for name, c in cells.items() if name != test_cell]
        ).astype(np.float64)
        test_cycle = cell.cycle_numbers.astype(np.float64)
        design = np.column_stack((np.ones(len(train_cycle)), train_cycle))
        intercept, slope = np.linalg.lstsq(design, dataset.train_y, rcond=None)[0]
        predictions = {
            "constant_soh": np.ones_like(dataset.test_y),
            "mean_training_soh": np.full_like(dataset.test_y, dataset.train_y.mean()),
            "cycle_count_regression": intercept + slope * test_cycle,
        }
        for name, prediction in predictions.items():
            error = prediction - dataset.test_y
            mae = float(np.mean(np.abs(error)))
            rmse = float(np.sqrt(np.mean(error**2)))
            scores[name][test_cell] = FoldMetrics(
                mae, rmse, prediction.astype(np.float64)
            )
            print(f"{name} held out {test_cell}: MAE={mae:.4f}, RMSE={rmse:.4f}")
    return scores


def plot_predictions(
    window_s: int,
    window_start_s: int,
    cells: dict[str, CellData],
    results: dict[str, dict[str, FoldMetrics]],
) -> None:
    """Save SOH predictions and scaled input features for each held-out cell."""
    import matplotlib.pyplot as plt

    output_dir = Path("plots/nasa")
    output_dir.mkdir(parents=True, exist_ok=True)
    for cell, data in cells.items():
        fig, (ax, feature_ax) = plt.subplots(
            2, 1, figsize=(10, 9), sharex=True, constrained_layout=True
        )
        cycle_number = data.cycle_numbers
        ax.plot(cycle_number, data.y, label="Actual SOH", color="black", linewidth=2)
        for name, folds in results.items():
            color = None
            for offset_index, start_s in enumerate(np.unique(data.window_starts_s)):
                mask = data.window_starts_s == start_s
                (line,) = ax.plot(
                    cycle_number[mask],
                    folds[cell].predictions[mask],
                    label=name if offset_index == 0 else None,
                    color=color,
                    alpha=1.0 if offset_index == 0 else 0.4,
                )
                color = line.get_color()
        ax.set_ylabel("State of health")
        ax.set_title(f"{cell} held out, {window_s} s window, start {window_start_s} s")
        ax.grid(True, alpha=0.3)
        ax.legend()
        features = make_fold(cells, cell).test_x
        for index, label in enumerate(data.feature_names):
            color = None
            for offset_index, start_s in enumerate(np.unique(data.window_starts_s)):
                mask = data.window_starts_s == start_s
                (line,) = feature_ax.plot(
                    cycle_number[mask],
                    features[mask, index],
                    label=label if offset_index == 0 else None,
                    color=color,
                    alpha=1.0 if offset_index == 0 else 0.4,
                )
                color = line.get_color()
        feature_ax.set_xlabel("Cycle number")
        feature_ax.set_ylabel("Standardized feature value")
        feature_ax.grid(True, alpha=0.3)
        feature_ax.legend()
        output = output_dir / f"{cell}_soh_{window_s}s_start_{window_start_s}s.png"
        fig.savefig(output, dpi=150)
        plt.close(fig)
        print(f"Saved {output}")


def print_summary(
    results: dict[tuple[int, int], dict[str, dict[str, FoldMetrics]]],
) -> None:
    """Print fold averages and held-out cell MAE for each model."""
    cells = sorted(
        {
            cell
            for models in results.values()
            for folds in models.values()
            for cell in folds
        }
    )
    headers = [
        "Name",
        "Window (s)",
        "Start (s)",
        "Mean MAE",
        "Mean RMSE",
        *(f"{cell} MAE" for cell in cells),
    ]
    rows = []
    mae_values = []
    for (window_s, window_start_s), models in results.items():
        for name, folds in models.items():
            mae_values.append(
                [
                    float(np.mean([fold.mae for fold in folds.values()])),
                    *(folds[cell].mae if cell in folds else None for cell in cells),
                ]
            )
            rows.append(
                [
                    name,
                    str(window_s),
                    str(window_start_s),
                    f"{np.mean([fold.mae for fold in folds.values()]):.4f}",
                    f"{np.mean([fold.rmse for fold in folds.values()]):.4f}",
                    *(
                        f"{folds[cell].mae:.4f}" if cell in folds else "-"
                        for cell in cells
                    ),
                ]
            )
    widths = [max(len(value) for value in column) for column in zip(headers, *rows)]
    print("\nSummary")
    print("  ".join(value.ljust(width) for value, width in zip(headers, widths)))
    print("  ".join("-" * width for width in widths))
    for row, row_mae in zip(rows, mae_values):
        formatted = []
        for index, (value, width) in enumerate(zip(row, widths)):
            padded = value.ljust(width)
            if (index == 3 or index >= 5) and value != "-":
                mae = row_mae[0 if index == 3 else index - 4]
                assert mae is not None
                color = "32" if mae < 0.05 else "33" if mae <= 0.10 else None
                if color:
                    padded = f"\033[{color}m{padded}\033[0m"
            formatted.append(padded)
        print("  ".join(formatted))


def main() -> None:
    """Configure TensorFlow and run the NASA folder 1 baseline."""
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)
    tf.keras.utils.set_random_seed(42)
    results: dict[tuple[int, int], dict[str, dict[str, FoldMetrics]]] = {}
    best: BestModel | None = None
    for window_s in (60, 5 * 60):
        for window_start_s in (0, 15):
            print(f"\nWindow: {window_s} s, start: {window_start_s} s")
            cells = load_cells(
                Path("data/nasa/1. BatteryAgingARC-FY08Q4"),
                window_s,
                window_start_s,
                stride_s=15,
                stride_cap=100,
            )
            input_size = next(iter(cells.values())).x.shape[1]
            models = {
                "dense_8": tf.keras.Sequential(
                    [
                        tf.keras.layers.Input(shape=(input_size,)),
                        tf.keras.layers.Dense(8, activation="relu"),
                        tf.keras.layers.Dense(1),
                    ]
                ),
                "dense_2x8": tf.keras.Sequential(
                    [
                        tf.keras.layers.Input(shape=(input_size,)),
                        tf.keras.layers.Dense(8, activation="relu"),
                        tf.keras.layers.Dense(8, activation="relu"),
                        tf.keras.layers.Dense(1),
                    ]
                ),
                "dense_16": tf.keras.Sequential(
                    [
                        tf.keras.layers.Input(shape=(input_size,)),
                        tf.keras.layers.Dense(16, activation="relu"),
                        tf.keras.layers.Dense(1),
                    ]
                ),
                "dense_32": tf.keras.Sequential(
                    [
                        tf.keras.layers.Input(shape=(input_size,)),
                        tf.keras.layers.Dense(32, activation="relu"),
                        tf.keras.layers.Dense(1),
                    ]
                ),
            }
            results[window_s, window_start_s] = evaluate_baselines(cells)
            results[window_s, window_start_s].update(train_models(models, cells))
            for name in models:
                folds = results[window_s, window_start_s][name]
                score = float(np.mean([fold.mae for fold in folds.values()]))
                if best is None or score < best.score:
                    held_out = min(folds, key=lambda cell: folds[cell].mae)
                    model = folds[held_out].model
                    assert model is not None
                    best = BestModel(
                        name, model, cells, held_out, window_s, window_start_s, score
                    )
            plot_predictions(
                window_s, window_start_s, cells, results[window_s, window_start_s]
            )
    print_summary(results)
    if best is None:
        raise ValueError("No neural models were evaluated")


if __name__ == "__main__":
    main()

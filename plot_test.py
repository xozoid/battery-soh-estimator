"""Plot UConn SOH estimates and response latency recorded by test.py."""

import argparse
import csv
import shutil
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def flash_sections(elf: Path) -> dict[str, int]:
    """Read allocated flash sections from a PlatformIO firmware ELF."""
    size_tool = shutil.which("arm-none-eabi-size")
    if size_tool is None:
        bundled = (
            Path.home()
            / ".platformio/packages/toolchain-gccarmnoneeabi/bin/arm-none-eabi-size"
        )
        if bundled.is_file():
            size_tool = str(bundled)
    if size_tool is None:
        raise FileNotFoundError(
            "arm-none-eabi-size is required to read the firmware ELF"
        )
    output = subprocess.run(
        [size_tool, "-A", str(elf)], check=True, capture_output=True, text=True
    ).stdout
    sections = {}
    for line in output.splitlines():
        fields = line.split()
        if len(fields) == 3 and fields[0].startswith(".") and fields[1].isdigit():
            sections[fields[0]] = int(fields[1])
    if ".text" not in sections or ".rodata" not in sections or ".data" not in sections:
        raise ValueError(f"Missing expected sections in {elf}")
    return {
        "Code": sections[".text"],
        "Constants": sections[".rodata"],
        "Initialized data": sections[".data"],
        "Vectors and metadata": sum(
            sections.get(name, 0)
            for name in (
                ".isr_vector",
                ".ARM",
                ".ARM.extab",
                ".preinit_array",
                ".init_array",
                ".fini_array",
            )
        ),
    }


def flash_by_stage(elf: Path) -> dict[str, int]:
    """Attribute named linked symbols to stages; leave shared code unassigned."""
    total = sum(flash_sections(elf).values())
    nm_tool = shutil.which("arm-none-eabi-nm")
    if nm_tool is None:
        bundled = (
            Path.home()
            / ".platformio/packages/toolchain-gccarmnoneeabi/bin/arm-none-eabi-nm"
        )
        if bundled.is_file():
            nm_tool = str(bundled)
    if nm_tool is None:
        raise FileNotFoundError("arm-none-eabi-nm is required for stage attribution")
    output = subprocess.run(
        [nm_tool, "-S", "-C", "--defined-only", str(elf)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    groups = {
        "Scalars": ("extract_pulse_features(", "::resistance_mohm("),
        "Curve fits": ("fit_pulse_curves(", "::fit_segment(", "tau_candidates_"),
        "Normalization": ("make_model_input(", "soh_input_mean", "soh_input_std"),
        "Inference": ("soh_predict(", "soh_weights_", "soh_bias_"),
    }
    parts = {name: 0 for name in groups}
    seen_predict = False
    waveform_input = False
    for line in output.splitlines():
        fields = line.split(maxsplit=3)
        if len(fields) != 4:
            continue
        address, size, kind, symbol = fields
        if kind not in "tTrR" or not 0x08000000 <= int(address, 16) < 0x10000000:
            continue
        waveform_input |= (
            symbol.startswith("make_model_input(SerialSample const&, float")
            and "[101]" in symbol
        )
        for name, prefixes in groups.items():
            if any(prefix in symbol for prefix in prefixes):
                parts[name] += int(size, 16)
                seen_predict |= "soh_predict(" in symbol
                break
    required = ("Normalization", "Inference") if waveform_input else tuple(groups)
    if not seen_predict or any(not parts[name] for name in required):
        raise ValueError("ELF lacks stage profiling symbols; rebuild the firmware")
    if sum(parts.values()) > total:
        raise ValueError("Stage symbols exceed total linked flash")
    parts["Shared / other"] = total - sum(parts.values())
    return parts


def plot_resources(rows: list[dict[str, str]], elf: Path, output: Path) -> None:
    """Plot measured pipeline time, RAM watermark, and linked flash sections."""
    stages = (
        ("scalars_us", "Scalars"),
        ("curves_us", "Curve fits"),
        ("normalize_us", "Normalization"),
        ("inference_us", "Inference"),
    )
    completed = [
        row
        for row in rows
        if all(row.get(key, "") for key, _ in stages) and row.get("processing_us")
    ]
    bars = []
    if completed:
        times = {
            label: float(np.mean([float(row[key]) for row in completed]))
            for key, label in stages
        }
        total = float(np.mean([float(row["processing_us"]) for row in completed]))
        overhead = max(0.0, total - sum(times.values()))
        if overhead > 0:
            times["Shared / other"] = overhead
        bars.append(("Time", times, f"{total:.1f} µs mean"))
    else:
        bars.append(("Time", {}, "No completed timing data"))
    stack_stages = (
        ("scalars_stack_extra_bytes", "Scalars"),
        ("curves_stack_extra_bytes", "Curve fits"),
        ("normalize_stack_extra_bytes", "Normalization"),
        ("inference_stack_extra_bytes", "Inference"),
    )
    stack_parts = {
        label: max((int(row[key]) for row in rows if row.get(key, "") != ""), default=0)
        for key, label in stack_stages
    }
    if sum(stack_parts.values()):
        bars.append(("RAM", stack_parts, "Relative stage stack peaks*"))
    else:
        bars.append(("RAM", {}, "No stage stack measurements"))
    if elf.is_file():
        try:
            flash = flash_by_stage(elf)
        except ValueError as exc:
            print(f"Flash attribution unavailable: {exc}")
            total_flash = sum(flash_sections(elf).values())
            bars.append(
                (
                    "Flash",
                    {"Shared / other": total_flash},
                    f"{total_flash:,} bytes linked; unattributed",
                )
            )
        else:
            bars.append(("Flash", flash, f"{sum(flash.values()):,} bytes linked"))
    else:
        bars.append(("Flash", {}, "Firmware ELF not found"))

    fig, axes = plt.subplots(1, 3, figsize=(12, 6), sharey=True, layout="constrained")
    colors = dict(
        zip(
            ("Scalars", "Curve fits", "Normalization", "Inference", "Shared / other"),
            plt.get_cmap("tab10").colors,
        )
    )
    for ax, (title, parts, total_label) in zip(axes, bars):
        total = sum(parts.values())
        bottom = 0.0
        for label, value in parts.items():
            if value <= 0 or total <= 0:
                continue
            percent = 100 * value / total
            ax.bar(
                0,
                percent,
                bottom=bottom,
                width=0.55,
                color=colors[label],
            )
            if percent >= 8:
                ax.text(
                    0,
                    bottom + percent / 2,
                    f"{percent:.1f}%",
                    ha="center",
                    va="center",
                    color="white",
                    fontweight="bold",
                )
            bottom += percent
        if not parts:
            ax.text(0, 50, "Unavailable", ha="center", va="center")
        ax.set_title(f"{title}\n{total_label}")
        ax.set_xticks([])
        ax.set_ylim(0, 100)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Relative share (%)")
    from matplotlib.patches import Patch

    fig.legend(
        handles=[Patch(color=color, label=name) for name, color in colors.items()],
        loc="outside upper center",
        ncol=5,
        frameon=False,
    )
    fig.supxlabel(
        "* RAM shows independent stack increases, normalized by their sum; peaks overlap. Shared flash includes serial and runtime.",
        fontsize="small",
    )
    fig.savefig(output, dpi=150)
    plt.close(fig)
    print(f"Saved {output}")


def main() -> None:
    """Read UConn test results and save a plot."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input",
        nargs="?",
        type=Path,
        default=Path("uconn_soh.csv"),
        help="test results CSV (default: uconn_soh.csv)",
    )
    parser.add_argument("--cell", help="plot only this UConn cell, for example 05")
    parser.add_argument("--output", type=Path, help="output image path")
    parser.add_argument(
        "--elf",
        type=Path,
        default=Path(__file__).resolve().parent
        / "stm32/.pio/build/nucleo_l496zg/firmware.elf",
        help="firmware ELF for the flash breakdown",
    )
    parser.add_argument(
        "--resources-output", type=Path, help="resource chart image path"
    )
    args = parser.parse_args()

    output_path = args.output or args.input.with_suffix(".png")
    with args.input.open(newline="") as file:
        rows = list(csv.DictReader(file))
    if args.cell:
        cell = args.cell.zfill(2)
        rows = [row for row in rows if row["cell"].zfill(2) == cell]
    if not rows:
        parser.error(f"{args.input} contains no matching samples")

    resource_rows = rows
    errors_by_cell: dict[str, list[float]] = {}
    for row in rows:
        if not row["estimated_soh"]:
            continue
        actual_soh = float(row["actual_soh"])
        estimated_soh = float(row["estimated_soh"])
        if np.isfinite(actual_soh) and actual_soh != 0 and np.isfinite(estimated_soh):
            errors_by_cell.setdefault(row["cell"], []).append(
                abs((estimated_soh - actual_soh) / actual_soh)
            )
    if not errors_by_cell:
        parser.error(f"{args.input} contains no valid SOH estimates for MAPE")
    mape_by_cell = {
        name: 100 * float(np.mean(errors)) for name, errors in errors_by_cell.items()
    }
    ranked = sorted(mape_by_cell, key=lambda name: (mape_by_cell[name], name))
    selected = {ranked[0], ranked[-1]}
    rows = [row for row in rows if row["cell"] in selected]

    actual = np.asarray([float(row["actual_soh"]) for row in rows])
    estimated = np.asarray(
        [
            float(row["estimated_soh"]) if row["estimated_soh"] else np.nan
            for row in rows
        ]
    )
    valid = np.isfinite(estimated) & np.isfinite(actual)
    soc = np.asarray([float(row["soc"]) for row in rows])

    fig = plt.figure(figsize=(12, 10), layout="constrained")
    grid = fig.add_gridspec(2, 2)
    soh_ax = fig.add_subplot(grid[0, :])
    error_ax = fig.add_subplot(grid[1, 0])
    scatter_ax = fig.add_subplot(grid[1, 1])
    cells = [ranked[0]] if len(selected) == 1 else [ranked[0], ranked[-1]]
    for name in cells:
        indices = [i for i, row in enumerate(rows) if row["cell"] == name]
        indices.sort(key=lambda i: int(rows[i]["pulse"]))
        pulses = [int(rows[i]["pulse"]) for i in indices]
        rank = "Best" if name == ranked[0] else "Worst"
        line = soh_ax.plot(
            pulses,
            actual[indices],
            label=f"{rank}: {name} ({mape_by_cell[name]:.2f}% MAPE)",
        )[0]
        soh_ax.plot(
            pulses,
            estimated[indices],
            linestyle="--",
            color=line.get_color(),
            alpha=0.8,
        )
    soh_ax.set_title("SOH by cell and pulse (solid: actual; dashed: estimated)")
    soh_ax.set_xlabel("Slow charge pulse number within cell")
    soh_ax.set_ylabel("SOH")
    soh_ax.legend(fontsize="x-small", ncol=2)

    error_ax.hist(estimated[valid] - actual[valid], bins=40)
    error_ax.set_title("SOH error distribution")
    error_ax.set_xlabel("SOH error (estimated - actual)")
    error_ax.set_ylabel("Pulses")

    points = scatter_ax.scatter(
        actual[valid], estimated[valid], c=soc[valid], cmap="viridis", alpha=0.6, s=16
    )
    values = np.concatenate((actual[valid], estimated[valid]))
    lower, upper = (
        (float(values.min()), float(values.max())) if values.size else (0.0, 1.0)
    )
    margin = (upper - lower) * 0.05 or 0.05
    limits = (lower - margin, upper + margin)
    scatter_ax.plot(limits, limits, color="black", alpha=0.5, linestyle="--")
    scatter_ax.set(
        xlim=limits,
        ylim=limits,
        xlabel="Actual SOH",
        ylabel="Estimated SOH",
        title="Estimated vs. actual SOH",
    )
    scatter_ax.set_aspect("equal", adjustable="box")
    fig.colorbar(points, ax=scatter_ax, label="SOC (%)")
    for ax in (soh_ax, error_ax, scatter_ax):
        ax.grid(alpha=0.3)

    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Saved {output_path}")
    resources_output = args.resources_output or output_path.with_name(
        f"{output_path.stem}_resources.png"
    )
    plot_resources(resource_rows, args.elf, resources_output)


if __name__ == "__main__":
    main()

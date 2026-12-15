# Embedded battery state-of-health estimator

Source and measurements for an FP32 battery state-of-health (SOH) estimator on
an STM32 Nucleo-L496ZG. The selected pooled UConn model uses 13 pulse-derived
features and state of charge (SOC). It fits each pulse segment with a fixed time
constant calculated from training cells and uses a five-layer, eight-unit tanh
network.

The saved held-out evaluation contains 1,512 UConn pulse records. The fixed-tau
model achieved a cell-macro MAE of 0.01483 and a mean processing time of
1.238 ms. Processing time excludes pulse acquisition and serial communication.
The evaluated SOC levels were 20%, 50%, and 90%.

## Contents

- `data_uconn.py`, `data_uconn_training.py`, `explore_uconn.py`, and
  `train_uconn.py`: UConn loading, pulse preparation, curve fitting, and model
  training and evaluation.
- `data_nasa.py`, `data_um.py`, and `train_nasa.py`: loaders and preliminary
  NASA battery experiments.
- `export.py` and `stm32/`: model export, STM32 firmware, and PlatformIO build
  configuration. The included `stm32/src/soh_model.h` contains the deployed
  model weights and normalization constants.
- `test.py` and `analyze_evaluation.py`: serial evaluation and analysis of a
  board log against desktop predictions. `plot_test.py`, `plot_uconn_cell.py`,
  and `plot_nasa_cell.py` produce plots.
- `baselines/waveform_101/`: waveform-baseline training, export, and firmware
  snapshot; see its README for reconstruction instructions.
- `results/`: fixed-tau hardware predictions and metrics, waveform hardware
  logs, training summaries, and model architecture and metadata files for the
  fixed-tau, earlier feature, and waveform experiments.

The repository includes UConn cycling parameters and dataset descriptions, but
not the datasets or model checkpoint files. The generated firmware headers
contain weights for the measured deployments. Power and energy were not
measured.

## Setup and datasets

Use Python 3.12 and a virtual environment. The requirements specify CPU
TensorFlow 2.19.1; the original training used TensorFlow ROCm 2.19.1 on an AMD
Radeon RX 7900 XTX. GPU execution and training times may differ by platform.

```sh
python3.12 -m venv .venv312
. .venv312/bin/activate
python --version  # Should be Python 3.12.x
python -m pip install -r requirements.txt
```

If an existing `.venv` uses another Python version, create a Python 3.12
environment. With uv, use `uv venv --python 3.12 .venv312` and
`uv pip install --python .venv312/bin/python -r requirements.txt`.

Download the [UConn-ISU-ILCC LFP/Gr dataset](https://digitalcommons.lib.uconn.edu/reil_datasets/1/)
and extract the RPT CSV partitions as
`data/uconn/rpt_data/rpt_cell_*_part*.csv`. The included
`data/uconn/CyclingParameters.csv` supplies cycling parameters. For the NASA
experiments, download the [NASA battery aging dataset](https://data.nasa.gov/dataset/li-ion-battery-aging-datasets)
and place its `.mat` files under `data/nasa/`. Dataset terms apply.

## Build and evaluate the firmware

Install PlatformIO Core, connect the Nucleo-L496ZG through ST-LINK, and run:

```sh
platformio run -d stm32
platformio run -d stm32 -t upload
python test.py --port /dev/ttyACM0 \
  --metadata results/uconn_fixed_tau_models/aabdfab21b7a4e50b1f1848b13df45fb/soc_all/dense_5x8_tanh.json \
  --output new_stm32_results.csv
```

Choose the serial port for your system. The current firmware and host tools use
115200 baud. The protocol and units are documented in `test.py` and
`stm32/src/serial_sample.cpp`.

The saved fixed-tau measurements are in
`results/uconn_fixed_tau_hardware_aabdfab21b7a4e50b1f1848b13df45fb/`.
`predictions.csv` contains individual records and `metrics.json` contains
aggregate and per-cell metrics, timing, and observed memory usage.

## Retraining and export

```sh
python train_uconn.py
python export.py --run-id <new-run-id>
```

Training writes run-specific metadata, architecture, and weights under
`results/uconn_fixed_tau_models/` and appends to
`results/uconn_fixed_tau_summary.csv`. It can take substantial time. The
exporter uses the newly written summary and checkpoint to generate
`stm32/src/soh_model.h`.

The historical `.weights.npz` checkpoints and fixed-tau training summary are
not included, so the saved historical model cannot be re-exported or its
desktop predictions reconstructed from the metadata alone. The checked-in
firmware header can be built without re-exporting. Analysis of a new board log
requires its matching dataset, metadata, architecture, and weights.

## Measurement limitations

Cell-level MAE, RMSE, and MAPE are macro-averaged across held-out cells. Peak
stack and RAM are observed high-water marks. The serial stream does not identify
firmware, so model-to-log attribution relies on the recorded build and upload
procedure. The data loader may discard records before pulse extraction, and
warm-up was not documented for the saved timing runs.

# Historical 101-input waveform baseline

This is a source snapshot from the waveform-baseline experiment. It provides
the baseline-specific training, preprocessing, exporter, and STM32 source
files for the 100 voltage samples plus SOC input. Shared data loaders, serial
code, and other firmware files remain in the repository root.

To rebuild the historical workflow, make a separate copy of the repository and
overlay these files at the corresponding paths. Retraining creates new model
weights; saved checkpoints are deliberately excluded. The generated baseline
firmware header contains the weights for the measured deployment. The saved
waveform STM32 CSVs are in the root `results/` directory. The dense 5x8 tanh
baseline provides the same hidden architecture as the fixed-tau model. The
waveform run's validation-selected model was a separate 5x32 architecture.

This snapshot predates the fixed-tau implementation and its interface; do not
mix individual baseline and current files without checking their interfaces.
The baseline trains on quantized waveforms and SOC without curve-fit validity
checks. Retraining therefore may use a different set of pulses than the
historical run. The baseline PlatformIO configuration excludes the shared
curve-fitting and pulse-feature sources when the files are overlaid.

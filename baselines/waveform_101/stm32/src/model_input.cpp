#include "model_input.h"

#include <math.h>

static_assert(SOH_INPUT_COUNT == 101, "Waveform model needs 100 samples and SOC");

int make_model_input(const SerialSample &sample, float (&input)[SOH_INPUT_COUNT]) {
  for (unsigned i = 0; i < SOH_INPUT_COUNT; ++i) {
    const float raw = i < 100 ? sample.voltage_samples[i] * 0.25f : sample.soc * 0.5f;
    input[i] = (raw - soh_input_mean[i]) / soh_input_std[i];
    if (!isfinite(input[i]))
      return static_cast<int>(i);
  }
  return -1;
}

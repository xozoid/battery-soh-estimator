#include "model_input.h"

#include <math.h>

static_assert(SOH_INPUT_COUNT == 14,
              "Export a fixed-tau 14-input model before building");

int make_model_input(const SerialSample &sample, const PulseFeatures &features,
                     const CurveFits &fits, float (&input)[SOH_INPUT_COUNT]) {
  const float raw[SOH_INPUT_COUNT] = {features.r0_high_mohm,
                                      features.r0_rest_mohm,
                                      features.mean_voltage_uv / 1000.0f,
                                      features.energy_uj / 1000.0f,
                                      features.final_voltage_uv / 1000.0f,
                                      fits.low.b,
                                      fits.low.m,
                                      fits.low.a,
                                      fits.high.b,
                                      fits.high.m,
                                      fits.high.a,
                                      fits.rest.b,
                                      fits.rest.a,
                                      sample.soc * 0.5f};
  for (unsigned i = 0; i < SOH_INPUT_COUNT; ++i) {
    if (!isfinite(raw[i]))
      return static_cast<int>(i);
    input[i] = (raw[i] - soh_input_mean[i]) / soh_input_std[i];
    if (!isfinite(input[i]))
      return static_cast<int>(i);
  }
  return -1;
}

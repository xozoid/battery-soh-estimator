#pragma once

#include <stdint.h>

#include "serial_sample.h"

// Voltage means are in microvolts and energy is in microjoules. Resistances
// are in milliohms; NaN denotes a missing current step.
struct PulseFeatures {
  float r0_high_mohm;
  float r0_rest_mohm;
  // Index of the second sample in each step; 0 means no step was found.
  uint8_t high_start_index;
  uint8_t rest_start_index;
  uint32_t mean_voltage_uv;
  uint64_t energy_uj;
  uint32_t final_voltage_uv;
};

// The two largest absolute current changes provide the R0 slopes in time order.
// The 100 samples are spaced one second apart, from 0 through 99 seconds.
PulseFeatures extract_pulse_features(const SerialSample &sample);

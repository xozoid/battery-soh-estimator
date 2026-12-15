#include "pulse_features.h"

#include <math.h>

namespace {
constexpr uint64_t kVoltageMicrovoltsPerCount = 250;
constexpr uint64_t kCurrentMicroampsPerCount = 100;
constexpr uint64_t kMicroPerUnit = 1000000;
constexpr uint64_t kMilliohmsPerOhm = 1000;
constexpr uint64_t kTrapezoidWeight = 2;
constexpr uint64_t kPulseIntervals = 99;
constexpr uint64_t kFinalIntervals = 5;
// At 1 Hz, one voltage-count * current-count contributes 0.025 µJ.
constexpr uint64_t kPowerCountsPerMicrojoule =
    kMicroPerUnit / (kVoltageMicrovoltsPerCount * kCurrentMicroampsPerCount);
constexpr uint64_t kMeanWeight = kTrapezoidWeight * kPulseIntervals;
constexpr uint64_t kFinalWeight = kTrapezoidWeight * kFinalIntervals;
constexpr uint64_t kEnergyDivisor =
    kTrapezoidWeight * kPowerCountsPerMicrojoule;

float resistance_mohm(const SerialSample &sample, size_t index) {
  const int32_t di = static_cast<int32_t>(sample.current_samples[index]) -
                     static_cast<int32_t>(sample.current_samples[index - 1]);
  if (di == 0)
    return NAN;
  const int32_t dv = static_cast<int32_t>(sample.voltage_samples[index]) -
                     static_cast<int32_t>(sample.voltage_samples[index - 1]);
  return static_cast<float>(dv) * kVoltageMicrovoltsPerCount *
         kMilliohmsPerOhm /
         (static_cast<float>(di) * kCurrentMicroampsPerCount);
}
} // namespace

PulseFeatures extract_pulse_features(const SerialSample &sample) {
  uint64_t voltage_sum = 0;
  uint64_t power_sum = 0;
  size_t first_step = 0;
  size_t second_step = 0;
  uint32_t first_change = 0;
  uint32_t second_change = 0;
  for (size_t i = 0; i < 100; ++i) {
    const uint64_t weight = (i == 0 || i == 99) ? 1 : 2;
    const uint64_t voltage = sample.voltage_samples[i];
    voltage_sum += weight * voltage;
    power_sum += weight * voltage * sample.current_samples[i];
    if (i > 0) {
      const int32_t delta = static_cast<int32_t>(sample.current_samples[i]) -
                            static_cast<int32_t>(sample.current_samples[i - 1]);
      const uint32_t change = static_cast<uint32_t>(delta < 0 ? -delta : delta);
      if (change > first_change) {
        second_change = first_change;
        second_step = first_step;
        first_change = change;
        first_step = i;
      } else if (change > second_change) {
        second_change = change;
        second_step = i;
      }
    }
  }
  // Integrate the final five seconds, from sample 94 through sample 99.
  uint64_t final_sum =
      sample.voltage_samples[94] +
      2ULL * (static_cast<uint64_t>(sample.voltage_samples[95]) +
              sample.voltage_samples[96] + sample.voltage_samples[97] +
              sample.voltage_samples[98]) +
      sample.voltage_samples[99];
  if (first_step > second_step && second_step != 0) {
    const size_t temp = first_step;
    first_step = second_step;
    second_step = temp;
  }
  return {
      .r0_high_mohm = first_step ? resistance_mohm(sample, first_step) : NAN,
      .r0_rest_mohm = second_step ? resistance_mohm(sample, second_step) : NAN,
      .high_start_index = static_cast<uint8_t>(first_step),
      .rest_start_index = static_cast<uint8_t>(second_step),
      .mean_voltage_uv = static_cast<uint32_t>(
          (voltage_sum * kVoltageMicrovoltsPerCount + kMeanWeight / 2) /
          kMeanWeight),
      .energy_uj = (power_sum + kEnergyDivisor / 2) / kEnergyDivisor,
      .final_voltage_uv = static_cast<uint32_t>(
          (final_sum * kVoltageMicrovoltsPerCount + kFinalWeight / 2) /
          kFinalWeight)};
}

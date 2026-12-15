#include "curve_fit.h"

#include <math.h>

#include "soh_model.h"

namespace {
constexpr size_t kSamples = 100;
constexpr size_t kCandidates =
    sizeof(tau_candidates_low) / sizeof(tau_candidates_low[0]);
static_assert(kCandidates == 1,
              "Fixed-tau experiment needs one tau per segment");
constexpr float kMillivoltsPerCount = 0.25f;

SegmentFit fit_segment(const SerialSample &sample, size_t start, size_t end,
                       const float (&taus)[kCandidates], bool linear) {
  SegmentFit best = {NAN, NAN, NAN, NAN};
  const size_t columns = linear ? 3 : 2;
  if (end > kSamples || start >= end || end - start < (linear ? 5U : 4U))
    return best;

  const size_t count = end - start;
  float best_error = INFINITY;
  for (float tau : taus) {
    // Modified Gram-Schmidt QR avoids the conditioning loss of normal
    // equations.
    float q[3][kSamples] = {};
    float r[3][3] = {};
    float projected[3] = {};
    for (size_t i = 0; i < count; ++i) {
      const float t = static_cast<float>(i);
      const float exponential = expf(-t / tau);
      q[0][i] = 1.0f;
      q[1][i] = linear ? t : exponential;
      if (linear)
        q[2][i] = 1.0f - exponential;
    }
    bool valid = true;
    for (size_t col = 0; col < columns; ++col) {
      for (size_t prev = 0; prev < col; ++prev) {
        for (size_t i = 0; i < count; ++i)
          r[prev][col] += q[prev][i] * q[col][i];
        for (size_t i = 0; i < count; ++i)
          q[col][i] -= r[prev][col] * q[prev][i];
      }
      for (size_t i = 0; i < count; ++i)
        r[col][col] += q[col][i] * q[col][i];
      r[col][col] = sqrtf(r[col][col]);
      if (!(r[col][col] > 1e-6f)) {
        valid = false;
        break;
      }
      for (size_t i = 0; i < count; ++i) {
        q[col][i] /= r[col][col];
        projected[col] +=
            q[col][i] * sample.voltage_samples[start + i] * kMillivoltsPerCount;
      }
    }
    if (!valid)
      continue;
    float coefficients[3] = {};
    for (int col = static_cast<int>(columns) - 1; col >= 0; --col) {
      float value = projected[col];
      for (size_t j = static_cast<size_t>(col) + 1; j < columns; ++j)
        value -= r[col][j] * coefficients[j];
      coefficients[col] = value / r[col][col];
    }
    float error = 0.0f;
    for (size_t i = 0; i < count; ++i) {
      const float t = static_cast<float>(i);
      const float exponential = expf(-t / tau);
      const float predicted =
          linear ? coefficients[0] + coefficients[1] * t +
                       coefficients[2] * (1.0f - exponential)
                 : coefficients[0] + coefficients[1] * exponential;
      const float residual =
          predicted - sample.voltage_samples[start + i] * kMillivoltsPerCount;
      error += residual * residual;
    }
    if (isfinite(error) && error < best_error) {
      best_error = error;
      best = {.b = coefficients[0],
              .m = linear ? coefficients[1] : 0.0f,
              .a = coefficients[linear ? 2 : 1],
              .tau = tau};
    }
  }
  return best;
}
} // namespace

CurveFits fit_pulse_curves(const SerialSample &sample,
                           const PulseFeatures &features) {
  const size_t high_start = features.high_start_index;
  const size_t rest_start = features.rest_start_index;
  if (high_start == 0 || rest_start <= high_start || rest_start >= kSamples) {
    const SegmentFit missing = {NAN, NAN, NAN, NAN};
    return {.low = missing, .high = missing, .rest = missing};
  }
  return {.low = fit_segment(sample, 0, high_start, tau_candidates_low, true),
          .high = fit_segment(sample, high_start, rest_start,
                              tau_candidates_high, true),
          .rest = fit_segment(sample, rest_start, kSamples, tau_candidates_rest,
                              false)};
}

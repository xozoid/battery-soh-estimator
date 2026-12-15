#pragma once

#include "pulse_features.h"

// Voltage coefficients are in mV, the slope is in mV/s, and tau is in seconds.
// Low/high: b + m*t + a*(1-exp(-t/tau)); rest: b + a*exp(-t/tau).
struct SegmentFit {
  float b;
  float m;
  float a;
  float tau;
};

struct CurveFits {
  SegmentFit low;
  SegmentFit high;
  SegmentFit rest;
};

// Fits samples before, between, and after the detected current steps.
// An unavailable or underdetermined segment returns NaNs.
CurveFits fit_pulse_curves(const SerialSample &sample,
                           const PulseFeatures &features);

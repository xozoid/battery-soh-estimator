#pragma once

#include "curve_fit.h"
#include "soh_model.h"

// Normalize the model's 17 inputs. Return -1 on success, or the index of the
// first non-finite input; the output is valid only on success.
int make_model_input(const SerialSample &sample, const PulseFeatures &features,
                     const CurveFits &fits, float (&input)[SOH_INPUT_COUNT]);

#pragma once

#include "serial_sample.h"
#include "soh_model.h"

// Return -1 on success, or the index of the first non-finite input.
int make_model_input(const SerialSample &sample, float (&input)[SOH_INPUT_COUNT]);

#pragma once

#include <stdint.h>

struct RamUsage {
  uint32_t phase_stack_bytes;
  uint32_t stack_peak_bytes;
  uint32_t ram_peak_bytes;
  bool stack_capped;
  bool available;
};

// Start an 8 KiB stack watermark after serial initialization.
void init_ram_usage();
// Preserve the overall peak, then reset the watermark for the next phase.
void begin_ram_phase();
// Static RAM + highest observed heap extent + stack watermark; not a heap
// profiler.
RamUsage read_ram_usage();

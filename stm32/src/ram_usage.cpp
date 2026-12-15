#include "ram_usage.h"

#include <Arduino.h>
#include <stddef.h>
#include <stdint.h>

extern "C" char _sdata, _end, _estack;
extern "C" void *_sbrk(int increment);

namespace {
constexpr uintptr_t kStackWindowBytes = 8192;
constexpr uintptr_t kStackGuardBytes = 128;
constexpr uint8_t kWatermark = 0xA5;
uintptr_t stack_bottom = 0;
uintptr_t peak_heap_end = 0;
uint32_t peak_stack_bytes = 0;
bool peak_stack_capped = false;
} // namespace

void init_ram_usage() {
  const uintptr_t top = reinterpret_cast<uintptr_t>(&_estack);
  const uintptr_t heap = reinterpret_cast<uintptr_t>(_sbrk(0));
  const uintptr_t current_stack = __get_MSP();
  if (heap == UINTPTR_MAX || top < kStackWindowBytes ||
      current_stack <= top - kStackWindowBytes + kStackGuardBytes ||
      heap >= top - kStackWindowBytes)
    return;
  const uintptr_t bottom = top - kStackWindowBytes;
  const uintptr_t upper = current_stack - kStackGuardBytes;
  const uint32_t primask = __get_PRIMASK();
  __disable_irq();
  for (uintptr_t address = bottom; address < upper; ++address)
    *reinterpret_cast<volatile uint8_t *>(address) = kWatermark;
  if (!primask)
    __enable_irq();
  stack_bottom = bottom;
  peak_heap_end = heap;
}

RamUsage read_ram_usage() {
  const uintptr_t heap = reinterpret_cast<uintptr_t>(_sbrk(0));
  if (stack_bottom == 0 || heap == UINTPTR_MAX || heap >= stack_bottom)
    return {.phase_stack_bytes = 0,
            .stack_peak_bytes = 0,
            .ram_peak_bytes = 0,
            .stack_capped = false,
            .available = false};
  if (heap > peak_heap_end)
    peak_heap_end = heap;
  const uintptr_t top = reinterpret_cast<uintptr_t>(&_estack);
  uintptr_t address = stack_bottom;
  while (address < top &&
         *reinterpret_cast<volatile const uint8_t *>(address) == kWatermark)
    ++address;
  const uint32_t stack_peak = static_cast<uint32_t>(top - address);
  if (stack_peak > peak_stack_bytes)
    peak_stack_bytes = stack_peak;
  peak_stack_capped = peak_stack_capped || address == stack_bottom;
  const uintptr_t ram_start = reinterpret_cast<uintptr_t>(&_sdata);
  return {.phase_stack_bytes = stack_peak,
          .stack_peak_bytes = peak_stack_bytes,
          .ram_peak_bytes = static_cast<uint32_t>(peak_heap_end - ram_start +
                                                  peak_stack_bytes),
          .stack_capped = peak_stack_capped,
          .available = true};
}

void begin_ram_phase() {
  const RamUsage previous = read_ram_usage();
  if (!previous.available || previous.stack_capped)
    return;
  const uintptr_t current_stack = __get_MSP();
  if (current_stack <= stack_bottom + kStackGuardBytes)
    return;
  // The active frame is at and above MSP; repaint only unused stack below it.
  const uintptr_t upper = current_stack;
  const uint32_t primask = __get_PRIMASK();
  __disable_irq();
  for (uintptr_t address = stack_bottom; address < upper; ++address)
    *reinterpret_cast<volatile uint8_t *>(address) = kWatermark;
  if (!primask)
    __enable_irq();
}

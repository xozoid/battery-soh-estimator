#include <Arduino.h>
#include <math.h>

#include "model_input.h"
#include "ram_usage.h"
#include "serial_sample.h"
#include "serial_response.h"

SerialSampleParser parser;
constexpr unsigned kSerialChunkBytes = 32;
unsigned frame_bytes = 0;
bool receiving_frame = false;

void print_stack_extra(SerialResponse &out, const RamUsage &baseline, const RamUsage &peak) {
  if (!baseline.available || !peak.available || peak.stack_capped) {
    out.print('-');
    return;
  }
  out.print(peak.phase_stack_bytes > baseline.phase_stack_bytes
                   ? peak.phase_stack_bytes - baseline.phase_stack_bytes
                   : 0);
}


void setup() {
  Serial.begin(460800);
  init_ram_usage();
}

void loop() {
  while (Serial.available() > 0) {
    const char character = static_cast<char>(Serial.read());
    if (character == '^') {
      frame_bytes = 0;
      receiving_frame = true;
    }
    SerialSample sample;
    const bool complete = parser.push(character, sample);
    if (receiving_frame) {
      ++frame_bytes;
      if (character != '?' && frame_bytes % kSerialChunkBytes == 0)
        Serial.write('+');
    }
    if (character == '?') {
      receiving_frame = false;
      if (!complete) {
        SerialResponse out;
        out.print("ERR:invalid frame$0$0$0$0$-$-$-$-$-$-$-$-$-$-$-$-");
        out.finish();
        continue;
      }
    }
    if (!complete)
      continue;
    const unsigned long scalars_us = 0;
    const unsigned long curves_us = 0;
    const RamUsage scalar_base = {}, scalar_ram = {}, curve_base = {}, curve_ram = {};
    begin_ram_phase();
    const RamUsage normalize_base = read_ram_usage();
    float input[SOH_INPUT_COUNT];
    unsigned long normalize_started_us = micros();
    const int invalid_index = make_model_input(sample, input);
    const unsigned long normalize_us = micros() - normalize_started_us;
    const RamUsage normalize_ram = read_ram_usage();
    float estimate = 0.0f;
    unsigned long inference_us = 0;
    RamUsage inference_ram = {};
    RamUsage inference_base = {};
    if (invalid_index < 0) {
      begin_ram_phase();
      inference_base = read_ram_usage();
      const unsigned long started_us = micros();
      estimate = soh_predict(input);
      inference_us = micros() - started_us;
      inference_ram = read_ram_usage();
    }
    const RamUsage ram = read_ram_usage();
    SerialResponse out;
    if (invalid_index >= 0) {
      out.print("ERR:non-finite input ");
      out.print(invalid_index);
    } else if (!isfinite(estimate)) {
      out.print("ERR:non-finite prediction");
    } else {
      // Unsigned Q15 spans [0, 2); saturate predictions outside that range.
      const float scaled = estimate * 32768.0f;
      const uint16_t prediction = scaled <= 0.0f ? 0
                                  : scaled >= 65535.0f ? 65535
                                  : static_cast<uint16_t>(scaled + 0.5f);
      out.print_hex16(prediction);
    }
    out.print('$'); out.print(scalars_us + curves_us + normalize_us + inference_us);
    out.print('$'); out.print(scalars_us);
    out.print('$'); out.print(curves_us);
    out.print('$'); out.print(normalize_us);
    out.print('$');
    if (invalid_index < 0) out.print(inference_us);
    else out.print('-');
    out.print('$');
    if (ram.available) out.print(ram.stack_peak_bytes);
    else out.print('-');
    out.print('$');
    if (ram.available) out.print(ram.ram_peak_bytes);
    else out.print('-');
    out.print('$');
    if (ram.available) out.print(ram.stack_capped ? '1' : '0');
    else out.print('-');
    out.print('$');
    if (scalar_ram.available) out.print(scalar_ram.phase_stack_bytes); else out.print('-');
    out.print('$');
    if (curve_ram.available) out.print(curve_ram.phase_stack_bytes); else out.print('-');
    out.print('$');
    if (normalize_ram.available) out.print(normalize_ram.phase_stack_bytes); else out.print('-');
    out.print('$');
    if (invalid_index < 0 && inference_ram.available) out.print(inference_ram.phase_stack_bytes); else out.print('-');
    out.print('$'); print_stack_extra(out, scalar_base, scalar_ram);
    out.print('$'); print_stack_extra(out, curve_base, curve_ram);
    out.print('$'); print_stack_extra(out, normalize_base, normalize_ram);
    out.print('$');
    if (invalid_index < 0) print_stack_extra(out, inference_base, inference_ram); else out.print('-');
    out.finish();
  }
}

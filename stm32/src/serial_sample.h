#pragma once

#include <stddef.h>
#include <stdint.h>

struct SerialSample {
  uint16_t voltage_samples[100];
  uint16_t current_samples[100];
  uint16_t soc;

  // Retained for the unused NASA discharge feature extractor.
  float voltage;
  float current;
  float temperature;
  float discharge;
  float cycle;
};

// Parses ^, 201 hex values, two checksum hex digits, and ?. The checksum is
// XOR of the ASCII ^ and all value digits, excluding the checksum and ?.
class SerialSampleParser {
public:
  bool push(char character, SerialSample &sample);
  void reset();

private:
  static constexpr size_t kValueCount = 201;
  uint16_t values[kValueCount] = {};
  size_t digits = 0;
  uint8_t checksum = 0;
  uint8_t received_checksum = 0;
  bool active = false;
};

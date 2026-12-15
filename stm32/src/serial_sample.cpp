#include "serial_sample.h"

namespace {
int hex_digit(char character) {
  if (character >= '0' && character <= '9')
    return character - '0';
  if (character >= 'A' && character <= 'F')
    return character - 'A' + 10;
  if (character >= 'a' && character <= 'f')
    return character - 'a' + 10;
  return -1;
}
} // namespace

void SerialSampleParser::reset() {
  digits = 0;
  active = false;
}

bool SerialSampleParser::push(char character, SerialSample &sample) {
  if (character == '^') {
    digits = 0;
    checksum = static_cast<uint8_t>('^');
    received_checksum = 0;
    active = true;
    return false;
  }
  if (!active)
    return false;
  if (character == '?') {
    const bool complete =
        digits == 4 * kValueCount + 2 && checksum == received_checksum;
    if (complete) {
      for (size_t i = 0; i < 100; ++i) {
        sample.voltage_samples[i] = values[i];
        sample.current_samples[i] = values[100 + i];
      }
      sample.soc = values[200];
    }
    reset();
    return complete;
  }
  const int digit = hex_digit(character);
  if (digit < 0 || digits >= 4 * kValueCount + 2) {
    reset();
    return false;
  }
  if (digits < 4 * kValueCount) {
    checksum ^= static_cast<uint8_t>(character);
    if (digits % 4 == 0)
      values[digits / 4] = static_cast<uint16_t>(digit);
    else
      values[digits / 4] =
          static_cast<uint16_t>((values[digits / 4] << 4) | digit);
  } else {
    received_checksum = static_cast<uint8_t>((received_checksum << 4) | digit);
  }
  ++digits;
  return false;
}

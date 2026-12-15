#pragma once

#include <Arduino.h>

// XOR every ASCII body byte; append $ and two hex digits before the newline.
class SerialResponse {
public:
  void print(char character) {
    checksum ^= static_cast<uint8_t>(character);
    Serial.write(static_cast<uint8_t>(character));
  }
  void print(const char *text) {
    while (*text)
      print(*text++);
  }
  template <typename T> void print(T value) {
    unsigned long number = static_cast<unsigned long>(value);
    char digits[10];
    unsigned count = 0;
    do {
      digits[count++] = static_cast<char>('0' + number % 10);
      number /= 10;
    } while (number);
    while (count)
      print(digits[--count]);
  }
  void print_hex16(uint16_t value) {
    for (int shift = 12; shift >= 0; shift -= 4)
      print(hex_digit((value >> shift) & 0xf));
  }
  void finish() {
    Serial.write('$');
    Serial.write(hex_digit(checksum >> 4));
    Serial.write(hex_digit(checksum & 0xf));
    Serial.write('\n');
  }

private:
  static char hex_digit(unsigned value) { return "0123456789ABCDEF"[value]; }
  uint8_t checksum = 0;
};

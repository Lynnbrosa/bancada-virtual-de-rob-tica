#include "protocol.h"

#include <string.h>

namespace bancada {

uint8_t crc8(const uint8_t* data, int length) {
  uint8_t crc = 0;
  for (int i = 0; i < length; ++i) {
    crc ^= data[i];
    for (int bit = 0; bit < 8; ++bit) {
      crc = (crc & 0x80) ? static_cast<uint8_t>((crc << 1) ^ 0x07) : static_cast<uint8_t>(crc << 1);
    }
  }
  return crc;
}

int encode_frame(uint8_t type, const uint8_t* payload, int length, uint8_t* out) {
  if (length < 0 || length > kMaxPayload) return 0;
  out[0] = kSync;
  out[1] = type;
  out[2] = static_cast<uint8_t>(length);
  if (length > 0) memcpy(out + 3, payload, static_cast<size_t>(length));
  out[3 + length] = crc8(out + 1, length + 2);
  return length + 4;
}

void put_u16(uint8_t* p, uint16_t v) {
  p[0] = static_cast<uint8_t>(v);
  p[1] = static_cast<uint8_t>(v >> 8);
}

void put_u32(uint8_t* p, uint32_t v) {
  for (int i = 0; i < 4; ++i) p[i] = static_cast<uint8_t>(v >> (8 * i));
}

void put_i32(uint8_t* p, int32_t v) { put_u32(p, static_cast<uint32_t>(v)); }

void put_f32(uint8_t* p, float v) {
  uint32_t bits;
  memcpy(&bits, &v, sizeof bits);
  put_u32(p, bits);
}

uint16_t get_u16(const uint8_t* p) { return static_cast<uint16_t>(p[0] | (p[1] << 8)); }

uint32_t get_u32(const uint8_t* p) {
  uint32_t v = 0;
  for (int i = 0; i < 4; ++i) v |= static_cast<uint32_t>(p[i]) << (8 * i);
  return v;
}

float get_f32(const uint8_t* p) {
  uint32_t bits = get_u32(p);
  float v;
  memcpy(&v, &bits, sizeof v);
  return v;
}

bool FrameParser::feed(uint8_t byte) {
  switch (state_) {
    case kWaitSync:
      if (byte == kSync) state_ = kWaitType;
      return false;
    case kWaitType:
      type = byte;
      state_ = kWaitLength;
      return false;
    case kWaitLength:
      if (byte > kMaxPayload) {
        // Tamanho impossivel: o que veio antes era lixo. Este byte pode ser o
        // inicio de um quadro de verdade, entao nao e jogado fora.
        state_ = byte == kSync ? kWaitType : kWaitSync;
        ++crc_errors;
        return false;
      }
      length = byte;
      received_ = 0;
      state_ = length ? kWaitPayload : kWaitCrc;
      return false;
    case kWaitPayload:
      payload[received_++] = byte;
      if (received_ == length) state_ = kWaitCrc;
      return false;
    case kWaitCrc: {
      state_ = kWaitSync;
      uint8_t header[2] = {type, length};
      uint8_t crc = crc8(header, 2);
      // Continua o CRC sobre a carga: mesmo resultado de crc8(tipo, tamanho, carga).
      for (int i = 0; i < length; ++i) {
        crc ^= payload[i];
        for (int bit = 0; bit < 8; ++bit) {
          crc = (crc & 0x80) ? static_cast<uint8_t>((crc << 1) ^ 0x07)
                             : static_cast<uint8_t>(crc << 1);
        }
      }
      if (crc == byte) return true;
      ++crc_errors;
      return false;
    }
  }
  return false;
}

}  // namespace bancada

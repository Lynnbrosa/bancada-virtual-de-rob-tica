// Software in the loop: o firmware compilado como biblioteca para o PC. O Python
// (src/bancada/firmware/sil.py) escreve os sensores, avanca o tempo e le o PWM.
// O estado mora num bloco de memoria que o chamador aloca: nao ha heap aqui.
#include <new>

#include <string.h>

#include "../core/control.h"
#include "../core/hil.h"

#if defined(_WIN32)
#define BANCADA_API extern "C" __declspec(dllexport)
#else
#define BANCADA_API extern "C" __attribute__((visibility("default")))
#endif

namespace {

using namespace bancada;

constexpr int kBufferBytes = 1024;

// Fila de bytes de tamanho fixo. Se encher, os bytes novos sao descartados.
struct ByteQueue {
  uint8_t data[kBufferBytes];
  int head = 0;
  int count = 0;

  int push(const uint8_t* bytes, int n) {
    int written = 0;
    while (written < n && count < kBufferBytes) {
      data[(head + count) % kBufferBytes] = bytes[written++];
      ++count;
    }
    return written;
  }
  int pop(uint8_t* out, int max) {
    int read = 0;
    while (read < max && count > 0) {
      out[read++] = data[head];
      head = (head + 1) % kBufferBytes;
      --count;
    }
    return read;
  }
};

class SilHal final : public Hal {
 public:
  uint32_t micros() override { return time_us; }
  int32_t encoder_counts(int channel) override { return counts[channel]; }
  uint16_t adc_read(int channel) override { return adc[channel]; }
  void pwm_write(int channel, float value) override {
    duty[channel] = quantize_duty(value, pwm_steps);
  }
  int comm_read(uint8_t* buffer, int max) override { return to_firmware.pop(buffer, max); }
  void comm_write(const uint8_t* bytes, int n) override { to_pc.push(bytes, n); }

  uint32_t time_us = 0;
  uint32_t pwm_steps = 0;
  int32_t counts[kMaxMotors] = {};
  uint16_t adc[kMaxAdc] = {};
  float duty[kMaxMotors] = {};
  ByteQueue to_firmware;
  ByteQueue to_pc;
};

struct Sil {
  SilHal hal;
  Firmware firmware;
};

Sil* sil(void* memory) { return static_cast<Sil*>(memory); }
HilDevice* device(void* memory) { return static_cast<HilDevice*>(memory); }

bool valid(int channel, int limit) { return channel >= 0 && channel < limit; }

}  // namespace

// Versao da interface binaria. O Python confere antes de usar a biblioteca.
BANCADA_API int bancada_abi_version() { return 1; }
BANCADA_API int bancada_max_motors() { return kMaxMotors; }
BANCADA_API int bancada_max_adc() { return kMaxAdc; }
BANCADA_API int bancada_config_bytes() { return kConfigBytes; }
BANCADA_API int bancada_max_frame() { return kMaxFrame; }

BANCADA_API uint8_t bancada_crc8(const uint8_t* data, int length) { return crc8(data, length); }

// --- firmware em simulacao -------------------------------------------------
BANCADA_API int bancada_sil_size() { return static_cast<int>(sizeof(Sil)); }

// `config` e a carga de kMsgConfig (kConfigBytes). Devolve 1 se a configuracao vale.
BANCADA_API int bancada_sil_init(void* memory, const uint8_t* config, uint32_t pwm_steps) {
  Config parsed;
  if (!decode_config(config, kConfigBytes, &parsed)) return 0;
  Sil* s = new (memory) Sil();
  s->hal.pwm_steps = pwm_steps;
  s->firmware.init(parsed);
  return 1;
}

BANCADA_API void bancada_sil_set_time(void* memory, uint32_t time_us) {
  sil(memory)->hal.time_us = time_us;
}
BANCADA_API void bancada_sil_set_encoder(void* memory, int channel, int32_t counts) {
  if (valid(channel, kMaxMotors)) sil(memory)->hal.counts[channel] = counts;
}
BANCADA_API void bancada_sil_set_adc(void* memory, int channel, uint16_t raw) {
  if (valid(channel, kMaxAdc)) sil(memory)->hal.adc[channel] = raw;
}
BANCADA_API void bancada_sil_poll(void* memory) { sil(memory)->firmware.poll(sil(memory)->hal); }

BANCADA_API float bancada_sil_duty(void* memory, int channel) {
  return valid(channel, kMaxMotors) ? sil(memory)->hal.duty[channel] : 0.0f;
}
BANCADA_API float bancada_sil_speed(void* memory, int channel) {
  return valid(channel, kMaxMotors) ? sil(memory)->firmware.speed(channel) : 0.0f;
}
BANCADA_API uint32_t bancada_sil_ticks(void* memory) { return sil(memory)->firmware.ticks(); }
BANCADA_API uint32_t bancada_sil_timeouts(void* memory) { return sil(memory)->firmware.timeouts(); }
BANCADA_API uint32_t bancada_sil_crc_errors(void* memory) {
  return sil(memory)->firmware.crc_errors();
}
BANCADA_API int bancada_sil_mode(void* memory) { return sil(memory)->firmware.mode(); }

// Bytes do PC para o firmware e de volta. Devolvem quantos bytes passaram.
BANCADA_API int bancada_sil_write(void* memory, const uint8_t* bytes, int n) {
  return sil(memory)->hal.to_firmware.push(bytes, n);
}
BANCADA_API int bancada_sil_read(void* memory, uint8_t* out, int max) {
  return sil(memory)->hal.to_pc.pop(out, max);
}

// --- placa virtual de hardware in the loop ---------------------------------
BANCADA_API int bancada_hil_size() { return static_cast<int>(sizeof(HilDevice)); }

BANCADA_API int bancada_hil_init(void* memory, const uint8_t* config) {
  Config parsed;
  if (!decode_config(config, kConfigBytes, &parsed)) return 0;
  HilDevice* d = new (memory) HilDevice();
  d->init(parsed, nullptr);
  return 1;
}

// Entrega `n` bytes a placa virtual e copia para `out` o que ela respondeu.
BANCADA_API int bancada_hil_exchange(void* memory, const uint8_t* bytes, int n, uint8_t* out,
                                     int max) {
  int written = 0;
  uint8_t frame[kMaxFrame];
  for (int i = 0; i < n; ++i) {
    int length = device(memory)->on_byte(bytes[i], frame);
    if (length > 0 && written + length <= max) {
      memcpy(out + written, frame, static_cast<size_t>(length));
      written += length;
    }
  }
  return written;
}

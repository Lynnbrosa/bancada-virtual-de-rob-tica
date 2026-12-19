// Hardware in the loop: o firmware roda no microcontrolador de verdade, mas os
// sensores chegam do simulador pela serial e o PWM volta para ele. Passo travado:
// um quadro de sensores, um passo de controle, um quadro de atuadores.
//
// Este arquivo e compilado no ESP32 (esp32/src/main.cpp, com BANCADA_HIL) e na
// biblioteca de simulacao, onde serve de placa virtual para testar o lado do PC
// sem hardware.
#pragma once

#include "control.h"

namespace bancada {

class HilHal final : public Hal {
 public:
  uint32_t micros() override { return time_us; }
  int32_t encoder_counts(int channel) override { return counts[channel]; }
  uint16_t adc_read(int channel) override { return adc[channel]; }
  void pwm_write(int channel, float value) override { duty[channel] = value; }
  int comm_read(uint8_t*, int) override { return 0; }
  void comm_write(const uint8_t*, int) override {}

  uint32_t time_us = 0;
  int32_t counts[kMaxMotors] = {};
  uint16_t adc[kMaxAdc] = {};
  float duty[kMaxMotors] = {};
};

class HilDevice {
 public:
  // `clock` devolve o tempo real em microssegundos (no ESP32, micros()). Serve so
  // para medir quanto o passo de controle levou; pode ser nulo.
  void init(const Config& config, uint32_t (*clock)()) {
    firmware_.init(config);
    clock_ = clock;
  }

  // Entrega um byte recebido. Se ele fecha um quadro de sensores, roda um passo e
  // escreve o quadro de resposta em `out` (kMaxFrame bytes); devolve o tamanho da
  // resposta, ou 0 se nao ha resposta.
  int on_byte(uint8_t byte, uint8_t* out) {
    if (!parser_.feed(byte)) return 0;
    if (parser_.type != kMsgHilSensors) {
      firmware_.handle_frame(hal_, parser_);
      return 0;
    }
    const uint8_t* p = parser_.payload;
    if (parser_.length < 7) return 0;
    uint8_t n = p[6];
    if (n > kMaxMotors || parser_.length != 7 + 4 * n + 2 * kMaxAdc) return 0;
    uint16_t seq = get_u16(p);
    hal_.time_us = get_u32(p + 2);
    for (int i = 0; i < n; ++i) hal_.counts[i] = static_cast<int32_t>(get_u32(p + 7 + 4 * i));
    for (int i = 0; i < kMaxAdc; ++i) hal_.adc[i] = get_u16(p + 7 + 4 * n + 2 * i);

    uint32_t start = clock_ ? clock_() : 0;
    firmware_.control_step(hal_, hal_.time_us);
    uint32_t elapsed = clock_ ? static_cast<uint32_t>(clock_() - start) : 0;

    uint8_t payload[kMaxPayload];
    put_u16(payload, seq);
    put_u32(payload + 2, elapsed);
    payload[6] = n;
    for (int i = 0; i < n; ++i) put_f32(payload + 7 + 4 * i, hal_.duty[i]);
    return encode_frame(kMsgHilActuators, payload, 7 + 4 * n, out);
  }

  const Firmware& firmware() const { return firmware_; }

 private:
  Firmware firmware_;
  HilHal hal_;
  FrameParser parser_;
  uint32_t (*clock_)() = nullptr;
};

}  // namespace bancada

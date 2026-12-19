// HAL unica do firmware. O controle (control.cpp) so fala com o mundo por aqui.
// Ha tres implementacoes:
//   - sil/sil.cpp    simulacao: o Python escreve sensores e le o PWM;
//   - core/hil.h     hardware in the loop: sensores chegam do PC pela serial;
//   - esp32/src/     hardware: perifericos do ESP32-S3.
// Codigo restrito: C++17, sem heap, sem excecoes, sem RTTI.
#pragma once

#include <stdint.h>

namespace bancada {

constexpr int kMaxMotors = 8;
constexpr int kMaxAdc = 4;

class Hal {
 public:
  // Tempo em microssegundos. Da a volta em 2^32 us (71,6 min); o controle so usa
  // diferencas sem sinal, que continuam certas na volta.
  virtual uint32_t micros() = 0;
  // Contagem acumulada do encoder em quadratura do canal (pode dar a volta).
  virtual int32_t encoder_counts(int channel) = 0;
  // Leitura bruta do conversor analogico-digital.
  virtual uint16_t adc_read(int channel) = 0;
  // Ciclo de trabalho com sinal, de -1 a 1. A implementacao arredonda para a
  // resolucao do PWM dela.
  virtual void pwm_write(int channel, float duty) = 0;
  // Comunicacao com o PC: bytes crus. comm_read devolve quantos bytes leu (0 se nada).
  virtual int comm_read(uint8_t* buffer, int max) = 0;
  virtual void comm_write(const uint8_t* data, int length) = 0;

 protected:
  ~Hal() = default;
};

// Arredonda o ciclo de trabalho para um PWM de `steps` niveis por sentido
// (steps = 2^bits - 1). steps = 0 significa sem arredondamento.
inline float quantize_duty(float duty, uint32_t steps) {
  if (duty > 1.0f) duty = 1.0f;
  if (duty < -1.0f) duty = -1.0f;
  if (steps == 0) return duty;
  float scaled = duty * static_cast<float>(steps);
  // Arredondamento para o inteiro mais proximo, sem depender de <math.h>.
  int32_t level = static_cast<int32_t>(scaled >= 0.0f ? scaled + 0.5f : scaled - 0.5f);
  return static_cast<float>(level) / static_cast<float>(steps);
}

}  // namespace bancada

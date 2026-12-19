// O controle do robo: velocidade das rodas em malha fechada. Este arquivo e o
// control.cpp sao o codigo que roda igual na simulacao e no microcontrolador.
#pragma once

#include <stdint.h>

#include "hal.h"
#include "pid.h"
#include "protocol.h"

namespace bancada {

enum Mode : uint8_t {
  kModeIdle = 0,   // PWM em zero
  kModeDuty = 1,   // alvo = ciclo de trabalho, malha aberta
  kModeSpeed = 2,  // alvo = velocidade do eixo de saida em rad/s, malha fechada
};

// Configuracao do controle. Nenhum destes numeros e do firmware: vem do arquivo
// de controle do robo (ganhos, periodo) e das pecas (contagens do encoder).
// Na mensagem kMsgConfig os campos vao nesta ordem, sem enchimento (kConfigBytes).
struct Config {
  uint8_t motors = 0;
  float counts_per_rad = 0.0f;      // contagens do encoder por radiano do eixo de saida
  uint32_t period_us = 0;           // periodo do laco de controle
  float kp = 0.0f;                  // ciclo de trabalho por (rad/s) de erro
  float ki = 0.0f;                  // ciclo de trabalho por (rad/s * s)
  float kd = 0.0f;                  // ciclo de trabalho por (rad/s / s)
  float kff = 0.0f;                 // ciclo de trabalho por (rad/s) de alvo
  uint32_t command_timeout_us = 0;  // sem comando por este tempo: para. 0 desliga a protecao
  uint16_t telemetry_every = 0;     // um quadro de telemetria a cada N passos. 0 = nunca
};
constexpr int kConfigBytes = 1 + 4 + 4 + 4 + 4 + 4 + 4 + 4 + 2;

bool decode_config(const uint8_t* payload, int length, Config* out);

class Firmware {
 public:
  void init(const Config& config);

  // Chamado sem parar pelo laco principal: le a comunicacao e, quando o periodo
  // venceu, roda um passo de controle.
  void poll(Hal& hal);
  // Um passo de controle no instante `now`. Publico porque o hardware in the loop
  // chama direto, em passo travado com o simulador.
  void control_step(Hal& hal, uint32_t now);
  // Trata um quadro ja validado (alvo ou configuracao).
  void handle_frame(Hal& hal, const FrameParser& frame);

  const Config& config() const { return config_; }
  Mode mode() const { return mode_; }
  uint32_t ticks() const { return ticks_; }
  uint32_t timeouts() const { return timeouts_; }
  float speed(int motor) const { return speed_[motor]; }
  float duty(int motor) const { return duty_[motor]; }
  uint32_t crc_errors() const { return parser_.crc_errors; }
  bool twin_telemetry() const { return twin_telemetry_; }

 private:
  void send_telemetry(Hal& hal, uint32_t now, uint16_t adc0);
  // Quadro kMsgTwinTelemetry. Devolve false se nao cabe (motores demais).
  bool send_twin_telemetry(Hal& hal, uint32_t now, uint16_t adc0);

  Config config_;
  Mode mode_ = kModeIdle;
  float target_[kMaxMotors] = {};
  float speed_[kMaxMotors] = {};
  float duty_[kMaxMotors] = {};
  int32_t prev_counts_[kMaxMotors] = {};
  Pid pid_[kMaxMotors];
  FrameParser parser_;
  // Escolhido por kMsgTelemetrySelect; nao e desfeito por kMsgConfig (o divisor que
  // veio junto e: kMsgConfig troca a configuracao inteira).
  bool twin_telemetry_ = false;
  bool started_ = false;
  uint32_t last_tick_ = 0;
  uint32_t last_command_ = 0;
  uint32_t ticks_ = 0;
  uint32_t timeouts_ = 0;
};

}  // namespace bancada

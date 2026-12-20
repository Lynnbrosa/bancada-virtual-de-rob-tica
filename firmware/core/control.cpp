#include "control.h"

namespace bancada {

bool decode_config(const uint8_t* p, int length, Config* out) {
  if (length != kConfigBytes) return false;
  Config c;
  c.motors = p[0];
  c.counts_per_rad = get_f32(p + 1);
  c.period_us = get_u32(p + 5);
  c.kp = get_f32(p + 9);
  c.ki = get_f32(p + 13);
  c.kd = get_f32(p + 17);
  c.kff = get_f32(p + 21);
  c.command_timeout_us = get_u32(p + 25);
  c.telemetry_every = get_u16(p + 29);
  if (c.motors > kMaxMotors || c.period_us == 0 || !(c.counts_per_rad > 0.0f)) return false;
  *out = c;
  return true;
}

void Firmware::init(const Config& config) {
  config_ = config;
  mode_ = kModeIdle;
  started_ = false;
  ticks_ = 0;
  timeouts_ = 0;
  for (int i = 0; i < kMaxMotors; ++i) {
    target_[i] = 0.0f;
    speed_[i] = 0.0f;
    duty_[i] = 0.0f;
    prev_counts_[i] = 0;
    pid_[i] = Pid();
    pid_[i].kp = config.kp;
    pid_[i].ki = config.ki;
    pid_[i].kd = config.kd;
  }
}

void Firmware::poll(Hal& hal) {
  uint8_t buffer[32];
  int n;
  while ((n = hal.comm_read(buffer, sizeof buffer)) > 0) {
    for (int i = 0; i < n; ++i) {
      if (parser_.feed(buffer[i])) handle_frame(hal, parser_);
    }
  }
  uint32_t now = hal.micros();
  // Diferenca sem sinal: continua certa quando micros() da a volta.
  if (!started_ || static_cast<uint32_t>(now - last_tick_) >= config_.period_us) {
    control_step(hal, now);
  }
}

void Firmware::handle_frame(Hal& hal, const FrameParser& frame) {
  if (frame.type == kMsgTarget) {
    if (frame.length < 2) return;
    uint8_t mode = frame.payload[0];
    uint8_t count = frame.payload[1];
    if (mode > kModeSpeed || count > config_.motors || frame.length != 2 + 4 * count) return;
    if (mode != mode_) {
      for (int i = 0; i < config_.motors; ++i) pid_[i].reset();
    }
    mode_ = static_cast<Mode>(mode);
    for (int i = 0; i < count; ++i) target_[i] = get_f32(frame.payload + 2 + 4 * i);
    last_command_ = hal.micros();
  } else if (frame.type == kMsgConfig) {
    Config config;
    if (decode_config(frame.payload, frame.length, &config)) init(config);
  } else if (frame.type == kMsgTelemetrySelect) {
    if ((frame.length != 1 && frame.length != 3) || frame.payload[0] > 1) return;
    twin_telemetry_ = frame.payload[0] == 1;
    // A placa sobe com telemetry_every = 0 (nenhum quadro). Com o divisor aqui o PC
    // liga a telemetria sem ter que mandar a configuracao inteira.
    if (frame.length == 3) config_.telemetry_every = get_u16(frame.payload + 1);
  }
}

void Firmware::control_step(Hal& hal, uint32_t now) {
  // No primeiro passo nao ha intervalo medido: so guarda a referencia do encoder.
  float dt = started_ ? static_cast<float>(static_cast<uint32_t>(now - last_tick_)) * 1e-6f : 0.0f;

  for (int i = 0; i < config_.motors; ++i) {
    int32_t counts = hal.encoder_counts(i);
    // Subtracao sem sinal e conversao para com sinal: certa mesmo se o contador
    // der a volta, desde que ande menos de 2^31 contagens por passo.
    int32_t delta = static_cast<int32_t>(static_cast<uint32_t>(counts) -
                                         static_cast<uint32_t>(prev_counts_[i]));
    prev_counts_[i] = counts;
    // Velocidade pela diferenca de contagens no intervalo medido:
    //   w = (contagens / contagens_por_rad) / dt
    speed_[i] = dt > 0.0f ? static_cast<float>(delta) / (config_.counts_per_rad * dt) : 0.0f;
  }

  if (mode_ != kModeIdle && config_.command_timeout_us != 0 &&
      static_cast<uint32_t>(now - last_command_) > config_.command_timeout_us) {
    mode_ = kModeIdle;
    ++timeouts_;
    for (int i = 0; i < config_.motors; ++i) pid_[i].reset();
  }

  for (int i = 0; i < config_.motors; ++i) {
    float duty = 0.0f;
    if (mode_ == kModeDuty) {
      duty = target_[i];
      if (duty > 1.0f) duty = 1.0f;
      if (duty < -1.0f) duty = -1.0f;
    } else if (mode_ == kModeSpeed && dt > 0.0f) {
      duty = pid_[i].step(target_[i] - speed_[i], dt, config_.kff * target_[i]);
    } else if (mode_ == kModeSpeed) {
      duty = duty_[i];
    }
    duty_[i] = duty;
    hal.pwm_write(i, duty);
  }

  uint16_t adc0 = hal.adc_read(0);
  started_ = true;
  last_tick_ = now;
  ++ticks_;
  if (config_.telemetry_every != 0 && ticks_ % config_.telemetry_every == 0) {
    // Sem espaco para o quadro do gemeo (mais de 7 motores), vai o da Fase 3.
    if (!twin_telemetry_ || !send_twin_telemetry(hal, now, adc0)) send_telemetry(hal, now, adc0);
  }
}

bool Firmware::send_twin_telemetry(Hal& hal, uint32_t now, uint16_t adc0) {
  int n = config_.motors;
  int length = kTwinFixedBytes + kTwinBytesPerMotor * n;
  if (length > kMaxPayload) return false;
  uint8_t payload[kMaxPayload] = {};
  put_u32(payload, now);
  payload[4] = static_cast<uint8_t>(n);
  // Esta HAL so tem encoder, PWM e o ADC do barramento. Corrente e IMU ficam sem o
  // bit (e zeradas) ate existir sensor na HAL: nada e inventado aqui.
  payload[5] = kTwinEncoder | kTwinDuty | kTwinBusAdcRaw;
  // As contagens sao as do ultimo passo de controle (prev_counts_), lidas no
  // mesmo instante `now` do quadro.
  for (int i = 0; i < n; ++i) put_i32(payload + 6 + 4 * i, prev_counts_[i]);
  for (int i = 0; i < n; ++i) put_f32(payload + 6 + 4 * n + 4 * i, duty_[i]);
  put_f32(payload + 6 + 8 * n, static_cast<float>(adc0));
  uint8_t frame[kMaxFrame];
  int size = encode_frame(kMsgTwinTelemetry, payload, length, frame);
  if (size <= 0) return false;
  hal.comm_write(frame, size);
  return true;
}

void Firmware::send_telemetry(Hal& hal, uint32_t now, uint16_t adc0) {
  uint8_t payload[kMaxPayload];
  int n = config_.motors;
  put_u32(payload, now);
  payload[4] = mode_;
  payload[5] = static_cast<uint8_t>(n);
  for (int i = 0; i < n; ++i) put_f32(payload + 6 + 4 * i, duty_[i]);
  for (int i = 0; i < n; ++i) put_f32(payload + 6 + 4 * n + 4 * i, speed_[i]);
  put_u16(payload + 6 + 8 * n, adc0);
  uint8_t frame[kMaxFrame];
  int length = encode_frame(kMsgTelemetry, payload, 8 + 8 * n, frame);
  if (length > 0) hal.comm_write(frame, length);
}

}  // namespace bancada

// Ponto de entrada no ESP32-S3. Dois modos, escolhidos na compilacao:
//   BANCADA_HIL   os sensores chegam do PC e o PWM volta para ele (core/hil.h);
//   sem a opcao   perifericos de verdade (este arquivo implementa a HAL).
#include <Arduino.h>

#include "board_config.h"
#include "control.h"
#include "hil.h"

namespace {

bancada::Config default_config() {
  bancada::Config config;
  config.motors = board::kMotors;
  config.counts_per_rad = board::kCountsPerRad;
  config.period_us = board::kPeriodUs;
  config.command_timeout_us = board::kCommandTimeoutUs;
  return config;
}

}  // namespace

#if defined(BANCADA_HIL)

namespace {
bancada::HilDevice device;
uint32_t real_micros() { return micros(); }
}  // namespace

void setup() {
  Serial.begin(board::kBaud);
  device.init(default_config(), real_micros);
}

void loop() {
  uint8_t reply[bancada::kMaxFrame];
  while (Serial.available() > 0) {
    int length = device.on_byte(static_cast<uint8_t>(Serial.read()), reply);
    if (length > 0) Serial.write(reply, static_cast<size_t>(length));
  }
}

#else  // hardware de verdade

namespace {

volatile int32_t encoder_count[board::kMotors] = {};
volatile uint8_t encoder_state[board::kMotors] = {};

// Decodificacao de quadratura por tabela: o indice e (estado anterior << 2) | estado
// novo, com estado = (A << 1) | B. Transicoes validas valem +1 ou -1; as invalidas
// (os dois canais mudando juntos) valem 0.
const int8_t kQuadrature[16] = {0, 1, -1, 0, -1, 0, 0, 1, 1, 0, 0, -1, 0, -1, 1, 0};

void IRAM_ATTR on_encoder(void* arg) {
  int i = static_cast<int>(reinterpret_cast<intptr_t>(arg));
  uint8_t now = static_cast<uint8_t>((digitalRead(board::kPinEncA[i]) << 1) |
                                     digitalRead(board::kPinEncB[i]));
  encoder_count[i] += kQuadrature[(encoder_state[i] << 2) | now];
  encoder_state[i] = now;
}

class Esp32Hal final : public bancada::Hal {
 public:
  void begin() {
    Serial.begin(board::kBaud);
    for (int i = 0; i < board::kMotors; ++i) {
      pinMode(board::kPinInA[i], OUTPUT);
      pinMode(board::kPinInB[i], OUTPUT);
      // A API do LEDC mudou no core Arduino 3: antes era por canal, agora e por pino.
#if ESP_ARDUINO_VERSION_MAJOR >= 3
      ledcAttach(board::kPinPwm[i], board::kPwmHz, board::kPwmBits);
#else
      ledcSetup(i, board::kPwmHz, board::kPwmBits);
      ledcAttachPin(board::kPinPwm[i], i);
#endif
      pinMode(board::kPinEncA[i], INPUT_PULLUP);
      pinMode(board::kPinEncB[i], INPUT_PULLUP);
      encoder_state[i] = static_cast<uint8_t>((digitalRead(board::kPinEncA[i]) << 1) |
                                              digitalRead(board::kPinEncB[i]));
      void* arg = reinterpret_cast<void*>(static_cast<intptr_t>(i));
      attachInterruptArg(board::kPinEncA[i], on_encoder, arg, CHANGE);
      attachInterruptArg(board::kPinEncB[i], on_encoder, arg, CHANGE);
    }
  }

  uint32_t micros() override { return ::micros(); }

  int32_t encoder_counts(int channel) override {
    noInterrupts();
    int32_t value = encoder_count[channel];
    interrupts();
    return value;
  }

  uint16_t adc_read(int channel) override {
    return channel == 0 ? static_cast<uint16_t>(analogRead(board::kPinAdc[0])) : 0;
  }

  void pwm_write(int channel, float duty) override {
    const uint32_t steps = (1u << board::kPwmBits) - 1u;
    float level = bancada::quantize_duty(duty, steps) * static_cast<float>(steps);
    bool forward = level >= 0.0f;
    digitalWrite(board::kPinInA[channel], forward ? HIGH : LOW);
    digitalWrite(board::kPinInB[channel], forward ? LOW : HIGH);
    uint32_t compare = static_cast<uint32_t>(forward ? level : -level);
#if ESP_ARDUINO_VERSION_MAJOR >= 3
    ledcWrite(board::kPinPwm[channel], compare);
#else
    ledcWrite(channel, compare);
#endif
  }

  int comm_read(uint8_t* buffer, int max) override {
    int n = 0;
    while (n < max && Serial.available() > 0) buffer[n++] = static_cast<uint8_t>(Serial.read());
    return n;
  }

  void comm_write(const uint8_t* data, int length) override {
    Serial.write(data, static_cast<size_t>(length));
  }
};

Esp32Hal hal;
bancada::Firmware firmware;

}  // namespace

void setup() {
  hal.begin();
  firmware.init(default_config());
}

void loop() { firmware.poll(hal); }

#endif

// Ligacoes e valores da placa. SUBSTITUA pelos da sua montagem: os pinos abaixo sao
// marcadores, nao uma pinagem conferida. Nada daqui foi testado em hardware.
#pragma once

#include <stdint.h>

namespace board {

// Velocidade da serial com o PC (UART0, a porta "UART" da ESP32-S3-DevKitC-1).
constexpr uint32_t kBaud = 921600;

constexpr int kMotors = 4;

// Ponte VNH5019: dois pinos de sentido (INA, INB) e um de PWM por motor.
constexpr int kPinInA[kMotors] = {4, 6, 15, 17};
constexpr int kPinInB[kMotors] = {5, 7, 16, 18};
constexpr int kPinPwm[kMotors] = {9, 10, 11, 12};
// Encoder em quadratura: canais A e B por motor.
constexpr int kPinEncA[kMotors] = {35, 37, 39, 41};
constexpr int kPinEncB[kMotors] = {36, 38, 40, 42};
// Entrada analogica 0: tensao do barramento por divisor resistivo.
constexpr int kPinAdc[1] = {1};

// PWM: o VNH5019 aceita ate 20 kHz (datasheet ST, tabela de caracteristicas de
// chaveamento). Com o relogio de 80 MHz do LEDC, 20 kHz deixa 80e6 / 20e3 = 4000
// niveis, ou seja, 11 bits inteiros.
constexpr uint32_t kPwmHz = 20000;
constexpr uint8_t kPwmBits = 11;

// Configuracao de partida do controle. O PC manda a de verdade por kMsgConfig.
constexpr float kCountsPerRad = 509.2958f;  // 3200 contagens por volta / (2 pi)
constexpr uint32_t kPeriodUs = 5000;
constexpr uint32_t kCommandTimeoutUs = 500000;

}  // namespace board
